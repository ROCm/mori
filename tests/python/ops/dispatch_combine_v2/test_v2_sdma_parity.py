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
"""intranode_kernel="v2_sdma" vs the v2 intranode kernels (flydsl and hip) on the same
inputs: the received rows and maps must agree byte for byte.

    MORI_ENABLE_SDMA=1 torchrun --standalone --nproc_per_node=8 test_v2_sdma_parity.py

SHAPE=v4|k3 and DISP=bf16|fp8 pick the problem; KERNELS lists the ops to build.

Per token count, for a dispatch and for a replay of its routing with new tokens,
weights and scales (REPLAY_IDX=other replays with other indices, which "v2" does not
take): total_recv, the returned views' shapes/dtypes, the received rows (hidden bytes,
indices, weights, scales) and the reverse map compared byte for byte in source-token
order (the kernels place tokens in different slots), and the combine output of an
identity expert bit for bit (each token's rows are equal, so the sum does not depend
on the order) with the weight fold to 1e-5. Some ids are -1 (dropped) and at T=64 rank 1 has no
tokens. An op in KERNELS that does not build, or has no replay, fails the run.
"""

import os
import sys

import torch
import torch.distributed as dist

import mori.cco as cco
from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp
from mori.ops.dispatch_combine_v2.v2_sdma_regions import v2sdma_per_rank_vmm

SHAPE = os.environ.get("SHAPE", "v4")  # v4 | k3
DISP = os.environ.get("DISP", "bf16")  # bf16 | fp8
HIDDEN, TOPK, EPR, SCALE_DIM = {"v4": (7168, 6, 48, 224), "k3": (3584, 16, 112, 112)}[
    SHAPE
]
SWEEP = [int(x) for x in os.environ.get("SWEEP", "1,8,64,256,1024,4096").split(",")]
M = max(SWEEP)
KERNELS = os.environ.get("KERNELS", "flydsl,hip,v2_sdma").split(",")
REPLAY_IDX = os.environ.get("REPLAY_IDX", "same")  # same | other


def make_cfg(kernel, rank, world):
    extra = {}
    if DISP == "fp8":
        extra.update(
            dispatch_data_type=torch.float8_e4m3fn, combine_data_type=torch.bfloat16
        )
    if kernel == "v2_sdma":
        extra["intranode_kernel"] = "v2_sdma"
    else:
        extra["kernel_backend"] = kernel
    return EpDispatchCombineConfig(
        rank=rank,
        world_size=world,
        hidden_dim=HIDDEN,
        max_num_inp_token_per_rank=M,
        num_experts_per_rank=EPR,
        num_experts_per_token=TOPK,
        data_type=torch.bfloat16,
        scale_dim=SCALE_DIM,
        scale_type_size=1,
        **extra,
    )


def collect(op, n, outs, routing):
    """What a dispatch returned, in source-token order, then the identity expert's
    combine with the weight fold."""
    out, out_w, out_s, out_i, total_t = outs
    torch.cuda.synchronize()
    dist.barrier()
    total = int(total_t.cpu().item())
    shapes = tuple((tuple(t.shape), str(t.dtype)) for t in (out, out_w, out_s, out_i))
    # The arena's reverse map: the handle caches its first read, and a replay rewrites it.
    src, encode = routing._reverse_src_view, routing._reverse_encode
    rev = (src.clone() if encode is None else encode(src))[:total].cpu().to(torch.int64)
    got = dict(
        x=out[:total].contiguous().view(torch.uint8).cpu(),
        w=out_w[:total].cpu(),
        s=out_s[:total].contiguous().view(torch.uint8).cpu()[:, :SCALE_DIM],
        i=out_i[:total].cpu(),
    )
    order = torch.argsort(rev, stable=True)
    got = {k: v[order] for k, v in got.items()}
    got["rev"] = rev[order]
    # Identity expert, written where the op wants its combine input; any weights
    # request the fold.
    stage = op.combine_in_view()[:total]
    stage.copy_(out[:total].to(stage.dtype))
    cout, cw = op.combine(stage, out_w[:1], routing=routing)
    torch.cuda.synchronize()
    dist.barrier()
    return total, shapes, got, cout[:n].float().cpu(), cw[:n].cpu()


def run(op, ct, n, first, second, idx, idx2):
    """A dispatch of `first` and, replaying its routing, one of `second` with indices
    `idx2` (None when the op has no replay); each with its combine."""
    inp, wts, scales = first
    *outs, routing = op.dispatch(
        inp[:n],
        wts[:n],
        scales[:n],
        idx[:n],
        return_routing=True,
        max_num_inp_token_across_ranks=ct,
    )
    a = collect(op, n, outs, routing)
    inp, wts, scales = second
    try:
        outs = op.dispatch(
            inp[:n],
            wts[:n],
            scales[:n],
            idx2[:n],
            routing=routing,
            max_num_inp_token_across_ranks=ct,
        )
    except NotImplementedError:
        return a, None
    return a, collect(op, n, outs, routing)


def compare(a, b, n):
    """Failed checks between two collect() results, and the combine's max |diff|."""
    checks = {"total": a[0] == b[0], "shapes": a[1] == b[1]}
    for f in ("rev", "x", "i", "w", "s"):
        checks[f] = a[2][f].shape == b[2][f].shape and torch.equal(a[2][f], b[2][f])
    diff = (a[3] - b[3]).abs().max().item() if n else 0.0
    checks["combine"] = torch.equal(a[3], b[3])
    checks["fold"] = torch.allclose(a[4], b[4], atol=1e-5, rtol=1e-5)
    return [c for c, ok in checks.items() if not ok], diff


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    obj = [cco.Communicator.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(obj, src=0)

    g = torch.Generator(device="cpu").manual_seed(4321 + rank)
    inp = torch.randn(M, HIDDEN, generator=g).to(torch.bfloat16)
    if DISP == "fp8":
        inp = inp.to(torch.float8_e4m3fn)
    inp = inp.to(dev)
    wts = torch.rand(M, TOPK, generator=g).to(dev)
    idx = torch.stack(
        [torch.randperm(world * EPR, generator=g)[:TOPK] for _ in range(M)]
    )
    drop = torch.rand(M, TOPK, generator=g) < 0.03  # dropped slots
    idx = torch.where(drop, torch.full_like(idx, -1), idx).to(torch.int32).to(dev)
    scales = torch.randint(0, 255, (M, SCALE_DIM), generator=g, dtype=torch.uint8).to(
        dev
    )

    def payload():
        x = torch.randn(M, HIDDEN, generator=g).to(torch.bfloat16)
        if DISP == "fp8":
            x = x.to(torch.float8_e4m3fn)
        w = torch.rand(M, TOPK, generator=g).to(dev)
        sc = torch.randint(0, 255, (M, SCALE_DIM), generator=g, dtype=torch.uint8)
        return x.to(dev), w, sc.to(dev)

    second = payload()
    idx2 = idx
    if REPLAY_IDX == "other":
        idx2 = (
            torch.stack(
                [torch.randperm(world * EPR, generator=g)[:TOPK] for _ in range(M)]
            )
            .to(torch.int32)
            .to(dev)
        )

    cfgs = {k: make_cfg(k, rank, world) for k in KERNELS}
    # The intranode arenas come from compiled plans: sized as test_ep_backend_parity does.
    vmm = sum(
        (
            v2sdma_per_rank_vmm(c)
            if k == "v2_sdma"
            else 2 * (world * M * HIDDEN * 2 * 2 + (16 << 20))
        )
        for k, c in cfgs.items()
    ) + (2 << 30)
    comm = cco.Communicator.init(world, rank, obj[0], vmm)
    ops, fails = {}, 0
    for k, c in cfgs.items():
        try:
            ops[k] = EpDispatchCombineOp(c, comm)
        except Exception as e:  # report, compare the rest, fail the run
            fails += 1
            print(f"[rank {rank}] {k}: not built: {e}", flush=True)
    torch.cuda.synchronize()
    dist.barrier()

    for ct in SWEEP:
        n = 0 if (ct == 64 and rank == 1) else ct
        res = {
            k: run(op, ct, n, (inp, wts, scales), second, idx, idx2)
            for k, op in ops.items()
        }
        for k in ("flydsl", "hip"):
            if k not in res or "v2_sdma" not in res:
                continue
            for r, label in ((0, "dispatch"), (1, "replay")):
                a, b = res[k][r], res["v2_sdma"][r]
                if a is None or b is None:
                    fails += 1
                    none = k if a is None else "v2_sdma"
                    print(
                        f"[rank {rank}] T={ct} {label}: {none} has no replay",
                        flush=True,
                    )
                    continue
                bad, diff = compare(a, b, n)
                fails += bool(bad)
                exact = n == 0 or torch.equal(a[3], b[3])
                line = (
                    f"T={ct} {label} {k} vs v2_sdma: total {a[0]}/{b[0]}, combine "
                    f"max|diff| {diff:.3g} ({'bitwise' if exact else 'not bitwise'})"
                    + (
                        f", MISMATCH {bad}"
                        if bad
                        else ", rows/indices/weights/scales/reverse map/fold equal"
                    )
                )
                if bad:
                    print(f"[rank {rank}] {line}; shapes {a[1]} vs {b[1]}", flush=True)
                elif rank == 0:
                    print(f"# {line}", flush=True)
    total = torch.tensor([fails])
    dist.all_reduce(total)
    if rank == 0:
        print(
            f"# parity {SHAPE}/{DISP}: {'PASS' if total.item() == 0 else 'FAIL'} "
            f"({int(total.item())} rank-checks failed)",
            flush=True,
        )
    for op in ops.values():
        op.close()
    comm.destroy()
    dist.destroy_process_group()
    sys.exit(1 if total.item() else 0)


if __name__ == "__main__":
    main()
