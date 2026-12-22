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
"""Time GemmAllReduceDecodeOp against aiter's chain, in the same launch.

aiter's chain is what the op replaces:
1. ``gemm_a8w8_blockscale_bpreshuffle``;
2. the custom all-reduce;
3. ``dynamic_mxfp8_quant``.

Each implementation is timed as decode runs it:
- ``--calls`` calls are captured in one CUDA graph;
- the calls cycle through ``--layers`` weights (64 layers of wo_b are 640 MiB per rank, so
  every call reads its weight cold);
- the graph is replayed ``--replays`` times.

The rounds interleave the implementations. A number is the median of the rounds, in µs
per call, and the maximum over the ranks.

    torchrun --standalone --nproc_per_node=4 \\
        benchmark/cco/gemm_ar_decode/bench_gemm_ar_decode.py -m 6,48,96,192,384,768
"""

import argparse
import json
import os
import statistics

import torch
import torch.distributed as dist

FP8, E8M0, FP8_MAX = torch.float8_e4m3fn, torch.float8_e8m0fnu, 448.0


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


class Chain:
    """aiter's chain: GEMM, custom all-reduce, quant."""

    def __init__(self, gloo, device, m_max, n):
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

        self.ca = CustomAllreduce(gloo, device)
        if self.ca.disabled:
            raise RuntimeError("aiter's custom all-reduce is disabled on this setup")
        self.y = torch.empty(m_max, n, dtype=torch.bfloat16, device=device)

    def __call__(self, a, w, a_scale, w_scale):
        import aiter
        from aiter.ops.triton.quant import dynamic_mxfp8_quant

        y = self.y[: a.shape[0]]
        aiter.gemm_a8w8_blockscale_bpreshuffle(a, w, a_scale, w_scale, out=y)
        r = self.ca.custom_all_reduce(y)
        q, qs = dynamic_mxfp8_quant(r)
        return r, q, qs

    def capture(self):
        return self.ca.capture()

    def close(self):
        close = getattr(self.ca, "close", None)
        if close is not None:
            close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-n", type=int, default=5120)
    ap.add_argument("-k", type=int, default=2048)
    ap.add_argument("-m", default="6,48,96,192,384,768", help="comma-separated M")
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--calls", type=int, default=64, help="calls per CUDA graph")
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--impl", default="chain,op", help="comma-separated: chain, op")
    args = ap.parse_args()
    ms = [int(x) for x in args.m.split(",")]
    impls = args.impl.split(",")

    from mori.ops.gemm_ar_decode import GemmAllReduceDecodeOp, preshuffle_w

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    gloo = dist.new_group(backend="gloo")
    rank = dist.get_rank()
    n, k, m_max = args.n, args.k, max(ms)

    g = torch.Generator(device=dev).manual_seed(1000 + rank)
    weights = []
    for _ in range(args.layers):
        w, s = quant_32x32(torch.randn(n, k, device=dev, generator=g) * 0.05)
        weights.append((preshuffle_w(w), s))

    ops = {}
    if "chain" in impls:
        ops["chain"] = Chain(gloo, dev, m_max, n)
    if "op" in impls:
        ops["op"] = GemmAllReduceDecodeOp(gloo, n=n, k=k, m_max=m_max)

    results = {}
    for m in ms:
        acts = [
            quant_1x32(torch.randn(m, k, device=dev, generator=g))
            for _ in range(args.calls)
        ]
        graphs = {}
        for name, op in ops.items():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for i in range(2):  # warm up eagerly (kernel builds, first-call setup)
                    w, s = weights[i % args.layers]
                    op(acts[i][0], w, acts[i][1], s)
                graph = torch.cuda.CUDAGraph()
                cap = op.capture() if hasattr(op, "capture") else None
                if cap is not None:
                    cap.__enter__()
                try:
                    with torch.cuda.graph(graph, stream=stream):
                        for i in range(args.calls):
                            w, s = weights[i % args.layers]
                            op(acts[i][0], w, acts[i][1], s)
                finally:
                    if cap is not None:
                        cap.__exit__(None, None, None)
            torch.cuda.current_stream().wait_stream(stream)
            graphs[name] = graph
        torch.cuda.synchronize()
        per = {name: [] for name in ops}
        for _ in range(args.rounds):
            for name, graph in graphs.items():
                graph.replay()  # warm
                dist.barrier()
                torch.cuda.synchronize()
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                for _ in range(args.replays):
                    graph.replay()
                t1.record()
                torch.cuda.synchronize()
                per[name].append(
                    t0.elapsed_time(t1) * 1e3 / (args.replays * args.calls)
                )
        row = {}
        for name, times in per.items():
            t = torch.tensor([statistics.median(times)], device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            row[name] = round(t.item(), 3)
        results[m] = row
        del graphs
        torch.cuda.synchronize()
        dist.barrier()

    if rank == 0:
        cols = list(ops)
        print(
            "| M | "
            + " | ".join(f"{c} (µs)" for c in cols)
            + (" | op vs chain |" if len(cols) == 2 else " |")
        )
        print("|---:|" + "---:|" * (len(cols) + (1 if len(cols) == 2 else 0)))
        for m, row in results.items():
            cells = [f"{row[c]:.2f}" for c in cols]
            if len(cols) == 2:
                cells.append(f"{(row['op'] / row['chain'] - 1) * 100:+.1f}%")
            print(f"| {m} | " + " | ".join(cells) + " |")
        print(
            "RESULT_JSON "
            + json.dumps(
                {"n": n, "k": k, "world": dist.get_world_size(), "us": results}
            ),
            flush=True,
        )
    for op in ops.values():
        op.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
