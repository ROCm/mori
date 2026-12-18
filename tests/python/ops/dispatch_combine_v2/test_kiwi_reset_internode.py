# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""reset() test for the EPv2 kiwi family (internode_kernel="kiwi").

Combine posts its cross-rank barrier without waiting for the other ranks', so a
barrier write can still be in flight when reset() zeroes the arena. reset() keeps
the epoch and seeds the barrier cells with it; this checks that every round
after a reset is still correct, in the orders most likely to break it.

Each round dispatches random tokens, combines the received rows unchanged
(identity expert) and checks, on every rank:
  - the received row count against the routing all ranks agreed on;
  - combine's output against input * (distinct destination ranks of the token).

Launch through tools/run_internode_test.sh --nproc-per-node 8 --entry
tests/python/ops/dispatch_combine_v2/test_kiwi_reset_internode.py.
"""

import argparse
import os
import sys
import time

import torch
import torch.distributed as dist


def build(args, rank, world_size):
    from mori.cco import Communicator
    from mori.ops.dispatch_combine_v2 import (
        EpDispatchCombineConfig,
        EpDispatchCombineOp,
    )

    uid = [Communicator.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    win_bytes = world_size * args.max_tokens * args.hidden_dim * 4 * 2 + (1 << 24)
    comm_ctx = Communicator.init(
        world_size, rank, uid[0], per_rank_vmm=2 * win_bytes + (1 << 28)
    )
    comm = comm_ctx.__enter__()
    cfg = EpDispatchCombineConfig(
        rank=rank,
        world_size=world_size,
        hidden_dim=args.hidden_dim,
        max_num_inp_token_per_rank=args.max_tokens,
        num_experts_per_rank=args.num_experts_per_rank,
        num_experts_per_token=args.topk,
        data_type=torch.bfloat16,
        scale_dim=0,
        scale_type_size=0,
        gpu_per_node=int(os.environ.get("LOCAL_WORLD_SIZE", "8")),
        num_qp_per_pe=args.num_qp,
        internode_kernel="kiwi",
        kernel_backend="hip",
    )
    op = EpDispatchCombineOp(cfg, comm)
    comm.barrier()
    return op, comm_ctx


class Checker:
    def __init__(self, op, args, rank, world_size, device):
        self.op, self.args, self.rank, self.world = op, args, rank, world_size
        self.device = device
        self.steps = 0
        self.failures = []

    def inputs(self, num_tokens, seed):
        gen = torch.Generator(device="cpu").manual_seed(seed * 131 + self.rank)
        num_experts = self.args.num_experts_per_rank * self.world
        tokens = torch.randn((num_tokens, self.args.hidden_dim), generator=gen).to(
            torch.bfloat16
        )
        indices = torch.stack(
            [
                torch.randperm(num_experts, generator=gen)[: self.args.topk]
                for _ in range(num_tokens)
            ]
        ).to(torch.int32)
        weights = torch.rand(
            (num_tokens, self.args.topk), generator=gen, dtype=torch.float32
        )
        return tokens.to(self.device), weights.to(self.device), indices.to(self.device)

    def expected(self, num_tokens, indices):
        dest = (indices.long() // self.args.num_experts_per_rank).clamp(
            max=self.world - 1
        )
        onehot = torch.zeros(
            (num_tokens, self.world), dtype=torch.int64, device=self.device
        )
        onehot.scatter_(1, dest, 1)
        sent = onehot.sum(0).cpu()
        dist.all_reduce(sent)
        return onehot.sum(1), int(sent[self.rank])

    def dispatch(self, num_tokens, seed):
        tokens, weights, indices = self.inputs(num_tokens, seed)
        out = self.op.dispatch(
            tokens,
            weights,
            None,
            indices,
            return_routing=True,
            max_num_inp_token_across_ranks=num_tokens,
        )
        return tokens, indices, out

    def combine(self, out):
        return self.op.combine(out[0].clone(), None, routing=out[5])[0]

    def verify(self, label, num_tokens, tokens, indices, out, combined):
        torch.cuda.synchronize()
        unique, want_recv = self.expected(num_tokens, indices)
        got_recv = int(out[4][0].item())
        want = tokens.float() * unique.unsqueeze(1).float()
        got = combined[:num_tokens].float()
        bound = want.abs() * 2.0**-7 + 1e-6
        ok_rows = got_recv == want_recv
        ok_vals = bool(((got - want).abs() <= bound).all())
        self.record(
            label,
            ok_rows and ok_vals,
            f"recv {got_recv}/{want_recv} values_ok={ok_vals}",
        )

    def record(self, label, ok, detail):
        self.steps += 1
        flag = torch.tensor([1 if ok else 0])
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        bad = torch.tensor([0 if ok else 1])
        dist.all_reduce(bad)
        if not ok:
            print(f"# rank {self.rank} FAIL {label}: {detail}", flush=True)
        if int(flag[0]) == 0:
            self.failures.append(label)
        if self.rank == 0:
            state = "PASS" if int(flag[0]) else f"FAIL ({int(bad[0])} ranks)"
            print(f"# {label}: {state}", flush=True)

    def round(self, label, num_tokens, seed):
        tokens, indices, out = self.dispatch(num_tokens, seed)
        combined = self.combine(out)
        self.verify(label, num_tokens, tokens, indices, out, combined)

    def reset(self, label):
        before = (
            int(self.op.cross_device_flag.item())
            if hasattr(self.op, "cross_device_flag")
            else -1
        )
        self.op.reset()
        after = (
            int(self.op.cross_device_flag.item())
            if hasattr(self.op, "cross_device_flag")
            else -1
        )
        self.record(
            f"{label} epoch kept", after >= before, f"epoch {before} -> {after}"
        )


def skew(rank, world, step, seconds):
    if rank == step % world:
        time.sleep(seconds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=7168)
    parser.add_argument("--num-experts-per-rank", type=int, default=32)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--num-qp", type=int, default=2)
    args, _ = parser.parse_known_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", local_rank)
    op, comm_ctx = build(args, rank, world)
    c = Checker(op, args, rank, world, device)
    cap = args.max_tokens
    seed = 0

    def nxt():
        nonlocal seed
        seed += 1
        return seed

    c.round("warmup", 8, nxt())

    # 1. reset right after combine: its barrier writes may still be in flight.
    for i in range(12):
        c.round(f"s1.{i} round", 4, nxt())
        c.reset(f"s1.{i} reset")
    c.round("s1 after", 4, nxt())

    # 2. reset after a dispatch with no combine, then a full round.
    for i in range(4):
        c.dispatch(8, nxt())
        torch.cuda.synchronize()
        c.reset(f"s2.{i} reset after dispatch")
        c.round(f"s2.{i} round", 8, nxt())

    # 3. back-to-back resets.
    c.reset("s3 reset a")
    c.reset("s3 reset b")
    c.reset("s3 reset c")
    c.round("s3 round", 16, nxt())

    # 4. one rank late into each reset and each round.
    for i in range(8):
        skew(rank, world, i, 0.05)
        c.reset(f"s4.{i} skewed reset")
        skew(rank, world, i + 3, 0.05)
        c.round(f"s4.{i} skewed round", 2, nxt())

    # 5. token counts (so grids and the polled queue prefix) change across resets.
    for i, t in enumerate([1, cap, 1, 32, 2, cap, 4, 1]):
        c.round(f"s5.{i} T={t}", t, nxt())
        if i % 2:
            c.reset(f"s5.{i} reset")
        c.round(f"s5.{i} T={t} again", t, nxt())

    # 6. graph replays before and after a reset.
    t = 8
    tokens, weights, indices = c.inputs(t, nxt())
    holder = {}

    def run_dispatch():
        holder["out"] = op.dispatch(
            tokens,
            weights,
            None,
            indices,
            return_routing=True,
            max_num_inp_token_across_ranks=t,
        )

    run_dispatch()
    torch.cuda.synchronize()
    comb_in = holder["out"][0].clone()
    holder["comb"] = op.combine(comb_in, None, routing=holder["out"][5])[0]
    dispatch_graph, combine_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(dispatch_graph):
        run_dispatch()
    with torch.cuda.graph(combine_graph):
        holder["comb"] = op.combine(comb_in, None, routing=holder["out"][5])[0]
    for phase in ("before", "after"):
        if phase == "after":
            c.reset("s6 reset between replays")
        for i in range(5):
            dispatch_graph.replay()
            comb_in.copy_(holder["out"][0])
            combine_graph.replay()
            c.verify(
                f"s6 replay {phase}.{i}",
                t,
                tokens,
                indices,
                holder["out"],
                holder["comb"],
            )
    del dispatch_graph, combine_graph

    c.round("final", 8, nxt())
    dist.barrier()
    if rank == 0:
        verdict = "ALL PASS" if not c.failures else f"FAILED: {c.failures}"
        print(f"# RESET_TEST {verdict} steps={c.steps}", flush=True)
    op.close()
    comm_ctx.__exit__(None, None, None)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if not c.failures else 1


if __name__ == "__main__":
    sys.exit(main())
