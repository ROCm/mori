#!/usr/bin/env python3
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
"""Ranks for ``test_gemm_ar_decode_gfx1250.py``: exercises
``GemmAllReduceDecodeGfx1250Op``.

Every case checks that the op's output is finite everywhere and compares it with an fp32
reference built from every rank's operands (each rank regenerates them from their
seeds) at up to ``SAMPLE_ROWS`` rows spread over M, computed on the CPU; it prints one
``RESULT_JSON`` line per row from rank 0 with the worst relative L2 error over ranks.

    torchrun --standalone --nproc_per_node=4 gemm_ar_decode_gfx1250_worker.py --case correct
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os

import torch
import torch.distributed as dist

from mori.cco import Communicator, UniqueId
from mori.ops.gemm_ar_gfx1250 import (
    DECODE_CONFIGS,
    GemmAllReduceDecodeGfx1250Op,
    preshuffle_w_scale,
    preshuffle_weight,
)
from mori.tensor_utils import from_gpu_ptr

SCALE_BK = 32
E8M0_BIAS = 127
#: output rows the fp32 reference checks, spread over M (every row up to this many)
SAMPLE_ROWS = 256
#: bf16 NaN in both halves of a word: never a call's flag in these cases
POISON = 0x7FC07FC0


def _setup():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return rank, world, UniqueId.from_bytes(payload[0])


def _operands(rank: int, m: int, n: int, k: int, salt: int = 0):
    """One rank's e4m3 operands and ue8m0 block scales, from its seed."""
    g = torch.Generator(device="cuda").manual_seed(
        1009 + 31 * rank + 7919 * salt + 104729 * m
    )
    a = (torch.randn(m, k, generator=g, device="cuda") / 4).to(torch.float8_e4m3fn)
    w = (torch.randn(n, k, generator=g, device="cuda") / 4).to(torch.float8_e4m3fn)
    a_scale = torch.randint(
        124, 131, (m, k // SCALE_BK), generator=g, device="cuda", dtype=torch.uint8
    )
    w_scale = torch.randint(
        124, 131, (n, k // SCALE_BK), generator=g, device="cuda", dtype=torch.uint8
    )
    return a, a_scale, w, w_scale


def _dequant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = torch.exp2(scale.float() - E8M0_BIAS).repeat_interleave(SCALE_BK, dim=1)
    return x.float() * s


def _rows(m: int) -> torch.Tensor:
    return torch.linspace(0, m - 1, min(SAMPLE_ROWS, m)).round().long().unique()


def _reference(world: int, m: int, n: int, k: int, salt: int = 0):
    """``(rows, [R, n])``: the fp32 sum over ranks at the sampled rows, on the CPU (a GPU
    fp32 GEMM, which goes to hipBLASLt, can fault in a process that built the op)."""
    rows = _rows(m)
    acc = torch.zeros(rows.numel(), n, dtype=torch.float32)
    for r in range(world):
        a, sa, w, sw = _operands(r, m, n, k, salt)
        idx = rows.to(a.device)
        acc += _dequant(a[idx].cpu(), sa[idx].cpu()) @ _dequant(w.cpu(), sw.cpu()).t()
    return rows, acc


def _rel_l2(got: torch.Tensor, ref) -> float:
    """Every element of ``got`` finite, then the relative L2 error at ``ref``'s rows."""
    if not torch.isfinite(got).all():
        return float("inf")
    rows, want = ref
    have = got[rows.to(got.device)].float().cpu()
    return (
        torch.linalg.vector_norm(have - want) / torch.linalg.vector_norm(want)
    ).item()


def _worst(err: float) -> float:
    t = torch.tensor([err], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def _poison(op: GemmAllReduceDecodeGfx1250Op) -> None:
    """NaN over the inbox, the flag format's flags and the output, so a line or a
    flag nobody wrote shows."""
    lay = op.layout
    base = op.win.local_ptr
    words = (lay.counters - lay.inbox) // 4
    from_gpu_ptr(base + lay.inbox, (words,), torch.int32).fill_(POISON)
    words = (lay.out - lay.dflags) // 4
    from_gpu_ptr(base + lay.dflags, (words,), torch.int32).fill_(POISON)
    from_gpu_ptr(base + lay.out, (op.m_max * op.n,), torch.bfloat16).fill_(float("nan"))
    torch.cuda.synchronize()
    op.comm.barrier()


def _op(comm, n, k, args):
    transport = None if args.transport < 0 else args.transport
    return GemmAllReduceDecodeGfx1250Op(
        comm,
        n=n,
        k=k,
        m_max=args.m_max,
        transport=transport,
        line_words=args.line_words or None,
    )


def _prepared(rank, m, n, k, salt=0):
    a, sa, w, sw = _operands(rank, m, n, k, salt)
    return a, sa, preshuffle_weight(w), preshuffle_w_scale(sw)


def _ms(args):
    return [int(v) for v in args.ms.split(",") if v]


def case_correct(comm, rank, world, args):
    """Every M of ``--ms`` on one instance, each after poisoning the window."""
    n, k = args.shape_n, args.shape_k
    rows = []
    with _op(comm, n, k, args) as op:
        for m in _ms(args):
            a, sa, wq, swq = _prepared(rank, m, n, k)
            _poison(op)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            err = _worst(_rel_l2(out, _reference(world, m, n, k)))
            rows.append({"m": m, "n": n, "k": k, "rel_l2": err})
            comm.barrier()
    return rows


def case_repeat(comm, rank, world, args):
    """Back-to-back calls with fresh operands, M changing bucket call after call."""
    n, k = args.shape_n, args.shape_k
    ms = _ms(args)
    worst = 0.0
    with _op(comm, n, k, args) as op:
        for call in range(args.calls):
            m = ms[call % len(ms)]
            a, sa, wq, swq = _prepared(rank, m, n, k, salt=call)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            worst = max(worst, _rel_l2(out, _reference(world, m, n, k, salt=call)))
    return [{"ms": ms, "calls": args.calls, "rel_l2": _worst(worst)}]


def case_mixed(comm, rank, world, args):
    """Buckets up to 64 rows in the LL format, 128 in the flag format, 256 in two
    stages: calls alternate formats over the same inbox regions and counters."""
    n, k = args.shape_n, args.shape_k
    ms = _ms(args)
    configs = {
        b: dataclasses.replace(c, transport=0 if b <= 64 else (1 if b <= 128 else 2))
        for b, c in DECODE_CONFIGS.items()
    }
    worst = 0.0
    with GemmAllReduceDecodeGfx1250Op(
        comm, n=n, k=k, m_max=args.m_max, configs=configs
    ) as op:
        for call in range(args.calls):
            m = ms[call % len(ms)]
            a, sa, wq, swq = _prepared(rank, m, n, k, salt=call)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            worst = max(worst, _rel_l2(out, _reference(world, m, n, k, salt=call)))
    return [{"ms": ms, "calls": args.calls, "rel_l2": _worst(worst)}]


def case_graph(comm, rank, world, args):
    """Calls captured once per M, replayed with new operands copied into the inputs."""
    n, k = args.shape_n, args.shape_k
    rows = []
    with _op(comm, n, k, args) as op:
        for m in _ms(args):
            worst = 0.0
            a, sa, wq, swq = _prepared(rank, m, n, k)
            out = op(a, sa, wq, swq)  # compile outside the capture
            torch.cuda.synchronize()
            comm.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = op(a, sa, wq, swq)
            for replay in range(1, args.calls + 1):
                na, nsa, nwq, nswq = _prepared(rank, m, n, k, salt=replay)
                for dst, src in ((a, na), (sa, nsa), (wq, nwq), (swq, nswq)):
                    dst.copy_(src)
                torch.cuda.synchronize()
                comm.barrier()
                graph.replay()
                torch.cuda.synchronize()
                ref = _reference(world, m, n, k, salt=replay)
                worst = max(worst, _rel_l2(out, ref))
            rows.append({"m": m, "replays": args.calls, "rel_l2": _worst(worst)})
            del graph
            comm.barrier()
    return rows


def case_wrap(comm, rank, world, args):
    """Every workgroup's counter set ``calls // 2`` calls short of wrapping past
    2**32: the calls on both sides of the wrap (where the flag skips 0) must agree."""
    n, k = args.shape_n, args.shape_k
    ms = _ms(args)
    worst = 0.0
    with _op(comm, n, k, args) as op:
        lay = op.layout
        start = (1 << 32) - 1 - args.calls // 2
        from_gpu_ptr(op.win.local_ptr + lay.counters, (lay.max_wg,), torch.int32).fill_(
            start - (1 << 32)
        )
        torch.cuda.synchronize()
        comm.barrier()
        for call in range(args.calls):
            m = ms[call % len(ms)]
            a, sa, wq, swq = _prepared(rank, m, n, k, salt=call)
            _poison(op)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            worst = max(worst, _rel_l2(out, _reference(world, m, n, k, salt=call)))
        # every workgroup a call used must have moved past the wrap
        counters = from_gpu_ptr(
            op.win.local_ptr + lay.counters, (lay.max_wg,), torch.int32
        )
        every_call = min(op.config(m).grid(m, n) for m in ms)
        wrapped = int((counters[:every_call] > 0).sum())
    return [
        {
            "ms": ms,
            "calls": args.calls,
            "rel_l2": _worst(worst),
            "wrapped": wrapped,
            "used_by_every_call": every_call,
        }
    ]


CASES = {
    "correct": case_correct,
    "mixed": case_mixed,
    "repeat": case_repeat,
    "graph": case_graph,
    "wrap": case_wrap,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--m-max", type=int, default=256)
    parser.add_argument("--ms", default="1,3,16,17,32,64,100,128,200,256")
    # not --n / --k: torchrun's own parser would take them for abbreviations of its options
    parser.add_argument("--shape-n", type=int, default=5120)
    parser.add_argument("--shape-k", type=int, default=2048)
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument(
        "--transport", type=int, default=-1, help="-1: the configs' own; 0 LL; 1 flag"
    )
    parser.add_argument(
        "--line-words", type=int, default=0, help="0: the configs' own; 2 or 3"
    )
    args = parser.parse_args()
    rank, world, uid = _setup()
    with Communicator.init(world, rank, uid, per_rank_vmm=1 << 32) as comm:
        rows = CASES[args.case](comm, rank, world, args)
        comm.barrier()
    if rank == 0:
        for row in rows:
            print(
                "RESULT_JSON " + json.dumps({"case": args.case, "world": world, **row}),
                flush=True,
            )
    # Skip interpreter teardown: the communicator is already closed.
    os._exit(0)


if __name__ == "__main__":
    main()
