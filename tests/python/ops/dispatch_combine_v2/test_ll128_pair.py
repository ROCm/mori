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
"""The LL128 pair combine: ranks 2p and 2p+1 hold the same rows, each dispatches its half,
and combine returns all of them to both, equal to the two halves' own combines in rank order.

    torchrun --standalone --nproc_per_node 8 test_ll128_pair.py
    EPR=24 M=2048 torchrun --nnodes 2 ... test_ll128_pair.py
"""
import os
import sys

import torch
import torch.distributed as dist

import mori.cco as cco
from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp

HIDDEN = 7168
TOPK = int(os.environ.get("TOPK", 8))
EPR = int(os.environ.get("EPR", 48))
M = int(os.environ.get("M", 4096))
PAIR = 2


def group_rows(i, group, n, experts):
    g = torch.Generator().manual_seed(7919 * i + group)
    x = (torch.randn(n, HIDDEN, generator=g) * 0.5).to(torch.bfloat16)
    # Every third call draws from few experts, so the ranks receive uneven rows; every
    # fourth has padded rows, which route nowhere.
    hot = max(TOPK, experts // 16) if i % 3 == 2 else experts
    idx = torch.stack([torch.randperm(hot, generator=g)[:TOPK] for _ in range(n)])
    if i % 4 == 3:
        idx[n - n // 3 :] = -1
    return x, idx.to(torch.int32), torch.rand(n, TOPK, generator=g)


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dev = torch.device("cuda", torch.cuda.current_device())
    obj = [cco.Communicator.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(obj, src=0)
    vmm = 2 * (world * M * HIDDEN * 2 * 2 + (16 << 20)) + (1 << 30)
    comm = cco.Communicator.init(world, rank, obj[0], vmm)
    cfg = EpDispatchCombineConfig(
        rank=rank,
        world_size=world,
        hidden_dim=HIDDEN,
        max_num_inp_token_per_rank=M,
        num_experts_per_rank=EPR,
        num_experts_per_token=TOPK,
        data_type=torch.bfloat16,
        kernel_backend="hip",
        quant_type="none",
    )
    op = EpDispatchCombineOp(cfg, comm)
    lim = op.pair_combine_rows(PAIR)
    if lim == 0:
        if rank == 0:
            print("# LL128PAIR: SKIP (no LL128 combine for this shape)")
        op.close()
        comm.destroy()
        dist.destroy_process_group()
        return
    me, group = rank % PAIR, rank // PAIR
    checks = {}

    def check(name, ok):
        checks[name] = checks.get(name, True) and bool(ok)

    def sync():
        torch.cuda.synchronize()
        comm.barrier()

    def half(n):
        base, extra = divmod(n, PAIR)
        lo = me * base + min(me, extra)
        return slice(lo, lo + base + int(me < extra))

    def call(x, idx, w, paired):
        h = half(x.shape[0])
        out, _, _, _, _, routing = op.dispatch(
            x[h],
            w[h],
            None,
            idx[h],
            return_routing=True,
            max_num_inp_token_across_ranks=x.shape[0],
        )
        kw = dict(pair_size=PAIR, pair_indices=idx) if paired else {}
        return op.combine(out, routing=routing, **kw)[0].clone()

    sizes = [1, 2, 3, 4, 5, 8, 12, 16, lim // 2, lim - 1, lim, 7, 1, lim]
    args = [
        tuple(t.to(dev) for t in group_rows(i, group, n, world * EPR))
        for i, n in enumerate(sizes)
    ]
    refs = []
    for a in args:
        own = call(*a, False)
        sync()
        parts = [None] * world
        dist.all_gather_object(parts, own.cpu())
        refs.append(torch.cat(parts[group * PAIR : (group + 1) * PAIR]).to(dev))

    for i, a in enumerate(args):
        got = call(*a, True)
        sync()
        check("synced", torch.equal(got, refs[i]))
    got = [(call(*a, True), call(*a, False)) for a in args]
    sync()
    check("eager_back_to_back", all(torch.equal(g[0], r) for g, r in zip(got, refs)))
    check(
        "between_plain_combines",
        all(torch.equal(g[1], r[half(r.shape[0])]) for g, r in zip(got, refs)),
    )

    pool, graphs = torch.cuda.graph_pool_handle(), {}
    for n in dict.fromkeys(sizes):
        st = tuple(t.clone() for t in args[sizes.index(n)])
        so = torch.empty(n, HIDDEN, dtype=torch.bfloat16, device=dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            so.copy_(call(*st, True))
        graphs[n] = (g, st, so)
    sync()
    got = []
    for n, a in zip(sizes, args):
        g, st, so = graphs[n]
        for d, t in zip(st, a):
            d.copy_(t)
        g.replay()
        got.append(so.clone())
    sync()
    check("graph_back_to_back", all(map(torch.equal, got, refs)))

    # A misuse is refused before anything launches, so the op stays usable.
    x, idx, w = args[3]
    h = half(x.shape[0])
    for name, peak, kw in (
        ("no_peak", None, dict(pair_size=PAIR, pair_indices=idx)),
        ("int64_ids", x.shape[0], dict(pair_size=PAIR, pair_indices=idx.long())),
        ("not_my_half", x.shape[0], dict(pair_size=PAIR, pair_indices=idx[:2])),
    ):
        out, _, _, _, _, routing = op.dispatch(
            x[h],
            w[h],
            None,
            idx[h],
            return_routing=True,
            max_num_inp_token_across_ranks=peak,
        )
        try:
            op.combine(out, routing=routing, **kw)
            refused = False
        except ValueError:
            refused = True
        op.combine(out, routing=routing)
        sync()
        check(f"refuses_{name}", refused)
    check("after_refusals", torch.equal(call(*args[3], True), refs[3]))
    sync()

    failures = 0
    for name, ok in checks.items():
        bad = torch.tensor([0 if ok else 1], dtype=torch.int32)
        dist.all_reduce(bad)
        failures += int(bad.item() != 0)
        if rank == 0:
            print(
                f"# LL128PAIR {name}: {'PASS' if bad.item() == 0 else 'FAIL'}",
                flush=True,
            )
    if rank == 0:
        print(f"# total ll128 pair failures: {failures}", flush=True)
    op.close()
    comm.destroy()
    dist.destroy_process_group()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
