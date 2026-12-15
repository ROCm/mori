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

Every plan boundary of the op, at DeepSeek-V4.1-Flash wo_b's TP4 shape:
- **accuracy:** y against fp32 math on the dequantised operands, with aiter's gates
  (mean relative error <= 0.003, isclose at rtol = atol = 1e-2 on >= 95%);
- **the quant:** y_fp8 and y_scale are aiter's dynamic_mxfp8_quant of y, bit for bit;
- **agreement:**
  - every rank returns the same y;
  - repeated calls and graph replays repeat the eager bytes;
  - garbage padding rows never reach valid rows;
  - the outputs survive a 2^32 wrap of the counters.

Prints ``RESULT_JSON {...}`` on rank 0 and exits non-zero on any failure.
"""

import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

FP8, E8M0, FP8_MAX = torch.float8_e4m3fn, torch.float8_e8m0fnu, 448.0
MS = (1, 6, 7, 48, 96, 102, 103, 192, 383, 384, 385, 768)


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
    acts = {m: quant_1x32(torch.randn(m, k, device=dev, generator=g)) for m in MS}

    op = GemmAllReduceDecodeOp(gloo, n=n, k=k, m_max=m_max)
    fails, worst = [], {"y_rel32": 0.0, "y_ratio": 0.0}

    def call(m, a=None):
        a, s = acts[m] if a is None else a
        return tuple(t.clone() for t in op(a, w_sh, s, w_scale))

    eager = {}
    for m in MS:
        y, q, qs = call(m)
        torch.cuda.synchronize()
        eager[m] = (y, q, qs)
        # accuracy against fp32 math on the dequantised operands
        y32 = dequant_1x32(*acts[m]) @ w_deq.T
        dist.all_reduce(y32)
        yf = y.float()
        rel32 = ((yf - y32).abs().mean() / y32.abs().mean().clamp_min(1e-30)).item()
        ratio = 1.0 - torch.isclose(yf, y32, rtol=1e-2, atol=1e-2).float().mean().item()
        worst["y_rel32"] = max(worst["y_rel32"], rel32)
        worst["y_ratio"] = max(worst["y_ratio"], ratio)
        if not rel32 <= 3e-3 or not ratio <= 0.05:
            fails.append(f"M={m}: y_rel32 {rel32:.5f}, isclose miss {ratio:.4f}")
        # the quant is aiter's, of the op's own y
        q2, s2 = dynamic_mxfp8_quant(y)
        if not (torch.equal(_bits(q), _bits(q2)) and torch.equal(_bits(qs), _bits(s2))):
            fails.append(f"M={m}: y_fp8 / y_scale differ from dynamic_mxfp8_quant(y)")
        # every rank the same y
        ys = [torch.empty_like(y) for _ in range(world)]
        dist.all_gather(ys, y)
        if any(not torch.equal(_bits(t), _bits(ys[0])) for t in ys):
            fails.append(f"M={m}: the ranks' y differ")
        # repeated calls (every Lamport buffer of the rotation)
        for i in range(3):
            if any(
                not torch.equal(_bits(a), _bits(b)) for a, b in zip(call(m), eager[m])
            ):
                fails.append(f"M={m}: call {i + 2} differs from the first")
                break

    # graph replay: one graph holding a call per M (every plan), replayed twice
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call(MS[0])  # warm the capture stream
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outs = {m: call(m) for m in MS}
    torch.cuda.current_stream().wait_stream(stream)
    for rep in range(2):
        graph.replay()
        torch.cuda.synchronize()
        for m in MS:
            if any(
                not torch.equal(_bits(a), _bits(b)) for a, b in zip(outs[m], eager[m])
            ):
                fails.append(f"M={m}: graph replay {rep + 1} differs from eager")

    # garbage padding rows: rows < v must not depend on rows >= v
    for m in (7, 48, 192, 768):
        v = m - 5
        a, s = acts[m]
        a2, s2 = a.clone(), s.clone()
        a2[v:] = torch.randint(0, 256, (m - v, k), device=dev, dtype=torch.uint8).view(
            FP8
        )
        s2[v:] = torch.randint(
            0, 255, (m - v, k // 32), device=dev, dtype=torch.uint8
        ).view(E8M0)
        got = call(m, (a2, s2))
        if any(
            not torch.equal(_bits(x[:v]), _bits(e[:v])) for x, e in zip(got, eager[m])
        ):
            fails.append(f"M={m}: garbage padding rows reached valid rows")

    # counters across a 2^32 wrap
    op.debug_preset_counters(2**32 - 3)
    for i in range(6):
        for m in (6, 48, 192, 768):
            if any(
                not torch.equal(_bits(a), _bits(b)) for a, b in zip(call(m), eager[m])
            ):
                fails.append(f"M={m}: call {i} after the counter preset differs")
    torch.cuda.synchronize()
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
