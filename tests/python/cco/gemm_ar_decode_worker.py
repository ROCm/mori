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
"""GemmAllReduceDecodeOp on real ranks (torchrun --nproc_per_node=4).

Every plan boundary of the op, at DeepSeek-V4.1-Flash wo_b's TP4 shape, with two
activation sets per M, copied in place before each call:
- **accuracy,** element by element, on each set's eager call:
  - the GEMM's BF16 output (read back from the op's buffer) against fp32 math on the
    dequantised operands, within a BF16 step and fp32 accumulation error (gemm_bound);
  - y against the fp32 sum of the ranks' GEMM outputs, within the plan's wire bound
    (gemm_ar_decode_reference.wire_bound);
  - y against fp32 math with aiter's gates: mean relative error <= 0.003, and isclose
    at rtol = atol = 1e-2 on >= 95% of the elements;
- **the quant:** y_fp8 and y_scale are aiter's dynamic_mxfp8_quant of y, bit for bit;
- **agreement:**
  - every rank returns the same y;
  - repeated calls, graph replays and the calls after a 2^32 counter preset, each fed
    the other set than the call before, repeat the eager bytes of their own set;
  - garbage padding rows never reach valid rows.

Prints ``RESULT_JSON {...}`` on rank 0 and exits non-zero on any failure.
"""

import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

from gemm_ar_decode_reference import wire_bound

FP8, E8M0, FP8_MAX = torch.float8_e4m3fn, torch.float8_e8m0fnu, 448.0
MS = (1, 6, 7, 48, 96, 102, 103, 192, 383, 384, 385, 768)
# Two sets, not three: a Lamport inbox comes back every third call, and with three sets
# a unit left from its previous round would hold the same bytes as the new one.
SETS = 2


def _exponent(amax):
    e = torch.ceil(torch.log2(amax.clamp_min(2.0**-126) / FP8_MAX))
    return e.clamp(-127, 127)


def quant_1x32(x):
    m, k = x.shape
    g = x.float().view(m, k // 32, 32)
    e = _exponent(g.abs().amax(dim=2))
    q = (g / torch.exp2(e)[..., None]).clamp(-FP8_MAX, FP8_MAX).to(FP8).view(m, k)
    return q, (e + 127).to(torch.uint8).view(E8M0)


def quant_32x32(w):
    n, k = w.shape
    b = w.float().view(n // 32, 32, k // 32, 32)
    e = _exponent(b.abs().amax(dim=(1, 3)))
    q = (
        (b / torch.exp2(e)[:, None, :, None])
        .clamp(-FP8_MAX, FP8_MAX)
        .to(FP8)
        .view(n, k)
    )
    return q, (e + 127).to(torch.uint8).view(E8M0)


def _scale(s):
    return torch.exp2(s.view(torch.uint8).float() - 127.0)


def dequant_1x32(q, s):
    m, k = q.shape
    return (q.float().view(m, k // 32, 32) * _scale(s)[..., None]).view(m, k)


def dequant_32x32(q, s):
    n, k = q.shape
    return (
        q.float().view(n // 32, 32, k // 32, 32) * _scale(s)[:, None, :, None]
    ).view(n, k)


def _bits(t):
    return t.contiguous().view(torch.uint8)


def _same(outs, ref):
    return all(torch.equal(_bits(a), _bits(b)) for a, b in zip(outs, ref))


def gemm_bound(t, g, k):
    """A bound on ``|x - t|`` per element, for a GEMM's BF16 output ``x`` of the fp32
    math ``t = a @ w.T`` on the dequantised operands, with ``g = |a| @ |w|.T``.

    The products of fp8 values and e8m0 scales are exact in fp32, so what is left is
    the accumulation, in any order, under ``k * 2^-24 * g`` for the GEMM and the same
    again for the reference, and the BF16 rounding, under ``2^-7`` of the value (one
    BF16 step, whichever way the kernel rounds). Then 5%, and ``2^-120`` for zeros.
    """
    acc = k * 2.0**-23 * g
    return 1.05 * (2.0**-7 * (t.abs() + acc) + acc) + 2.0**-120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=5120)
    ap.add_argument("-k", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from mori.ops.gemm_ar_decode import GemmAllReduceDecodeOp, preshuffle_w
    from aiter.ops.triton.quant import dynamic_mxfp8_quant

    torch.backends.cuda.matmul.allow_tf32 = False  # the fp32 reference in full fp32
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    gloo = dist.new_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    n, k, m_max = args.n, args.k, max(MS)

    g = torch.Generator(device=dev).manual_seed(args.seed * 1000 + rank)
    w, w_scale = quant_32x32(torch.randn(n, k, device=dev, generator=g) * 0.05)
    w_deq = dequant_32x32(w, w_scale)
    w_sh = preshuffle_w(w)
    sets = {
        m: [quant_1x32(torch.randn(m, k, device=dev, generator=g)) for _ in range(SETS)]
        for m in MS
    }
    # What the calls read: a set is copied in before each call, so graph replays see it.
    a_in = {m: torch.empty_like(sets[m][0][0]) for m in MS}
    s_in = {m: torch.empty_like(sets[m][0][1]) for m in MS}

    op = GemmAllReduceDecodeOp(gloo, n=n, k=k, m_max=m_max)
    fails = []
    worst = {"y_rel32": 0.0, "y_ratio": 0.0, "gemm_bound": 0.0, "wire_bound": 0.0}

    def load(m, j):
        a_in[m].copy_(sets[m][j][0])
        s_in[m].copy_(sets[m][j][1])

    def call(m, a=None):
        a, s = (a_in[m], s_in[m]) if a is None else a
        return tuple(t.clone() for t in op(a, w_sh, s, w_scale))

    def over(key, err, bound):
        """Elements of ``err`` beyond ``bound``; the largest ratio goes to worst[key]."""
        use = err / bound
        worst[key] = max(worst[key], use.max().item())
        return int((use > 1).sum())

    def check(m, j, out):
        """Set j's eager call at M = m, synchronised."""
        y, q, qs = out
        p = op.plan(m)
        # the GEMM against fp32 math: its output is still in the op's buffer (white box)
        x = (op._y_uc if p.uncached else op._y_in)[:m].clone()
        a_deq = dequant_1x32(*sets[m][j])
        t = a_deq @ w_deq.T
        bound = gemm_bound(t, a_deq.abs() @ w_deq.abs().T, k)
        bad = over("gemm_bound", (x.float() - t).abs(), bound)
        if bad:
            fails.append(f"M={m} set {j}: {bad} GEMM outputs beyond the GEMM bound")
        # the all-reduce against the sum of the ranks' GEMM outputs, on the plan's wire
        xs = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(xs, x)
        xs = torch.stack(xs)
        err = (y.double() - xs.float().sum(0).double()).abs()
        bad = over("wire_bound", err, wire_bound(xs, p.ar))
        if bad:
            fails.append(f"M={m} set {j}: {bad} elements of y beyond the {p.ar} bound")
        # aiter's gates against fp32 math: a small error on every element passes the
        # bounds above but not these
        dist.all_reduce(t)
        yf = y.float()
        rel32 = ((yf - t).abs().mean() / t.abs().mean().clamp_min(1e-30)).item()
        ratio = 1.0 - torch.isclose(yf, t, rtol=1e-2, atol=1e-2).float().mean().item()
        worst["y_rel32"] = max(worst["y_rel32"], rel32)
        worst["y_ratio"] = max(worst["y_ratio"], ratio)
        if not rel32 <= 3e-3 or not ratio <= 0.05:
            fails.append(
                f"M={m} set {j}: y_rel32 {rel32:.5f}, isclose miss {ratio:.4f}"
            )
        # the quant is aiter's, of the op's own y
        q2, s2 = dynamic_mxfp8_quant(y)
        if not (torch.equal(_bits(q), _bits(q2)) and torch.equal(_bits(qs), _bits(s2))):
            fails.append(f"M={m}: y_fp8 / y_scale differ from dynamic_mxfp8_quant(y)")
        # every rank the same y
        ys = [torch.empty_like(y) for _ in range(world)]
        dist.all_gather(ys, y)
        if any(not torch.equal(_bits(yr), _bits(ys[0])) for yr in ys):
            fails.append(f"M={m}: the ranks' y differ")

    eager = {}
    for m in MS:
        eager[m] = []
        for j in range(SETS):
            load(m, j)
            eager[m].append(call(m))
            torch.cuda.synchronize()
            check(m, j, eager[m][j])
        # repeated calls, the sets alternating (every Lamport buffer with each set)
        for i in range(3 * SETS):
            load(m, i % SETS)
            if not _same(call(m), eager[m][i % SETS]):
                fails.append(f"M={m}: repeated call {i} differs from eager")

    # graph replay: one graph holding a call per M (every plan), the sets rotated
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call(MS[0])  # warm the capture stream
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outs = {m: call(m) for m in MS}
    torch.cuda.current_stream().wait_stream(stream)
    for rep in range(2 * SETS):
        for m in MS:
            load(m, rep % SETS)
        graph.replay()
        torch.cuda.synchronize()
        for m in MS:
            if not _same(outs[m], eager[m][rep % SETS]):
                fails.append(f"M={m}: graph replay {rep} differs from eager")

    # garbage padding rows: rows < v must not depend on rows >= v
    for m in (7, 48, 192, 768):
        v = m - 5
        a, s = sets[m][0]
        a2, s2 = a.clone(), s.clone()
        a2[v:] = torch.randint(0, 256, (m - v, k), device=dev, dtype=torch.uint8).view(
            FP8
        )
        s2[v:] = torch.randint(
            0, 255, (m - v, k // 32), device=dev, dtype=torch.uint8
        ).view(E8M0)
        got = call(m, (a2, s2))
        if any(
            not torch.equal(_bits(x[:v]), _bits(e[:v]))
            for x, e in zip(got, eager[m][0])
        ):
            fails.append(f"M={m}: garbage padding rows reached valid rows")

    # counters across a 2^32 wrap
    op._debug_preset_counters(2**32 - 3)
    for i in range(6):
        for m in (6, 48, 192, 768):
            load(m, i % SETS)
            if not _same(call(m), eager[m][i % SETS]):
                fails.append(f"M={m}: call {i} after the counter preset differs")
    torch.cuda.synchronize()
    del graph
    op.close()

    every = [None] * world
    dist.all_gather_object(every, (fails, worst))
    fails = [f"rank {r}: {f}" for r, (fs, _) in enumerate(every) for f in fs]
    if rank == 0:
        result = {
            "world": world,
            "n": n,
            "k": k,
            "ms": list(MS),
            "sets": SETS,
            "gemm_bound_use_max": max(wt["gemm_bound"] for _, wt in every),
            "wire_bound_use_max": max(wt["wire_bound"] for _, wt in every),
            "y_rel32_max": max(wt["y_rel32"] for _, wt in every),
            "y_ratio_max": max(wt["y_ratio"] for _, wt in every),
            "fails": fails,
        }
        print("RESULT_JSON " + json.dumps(result), flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
