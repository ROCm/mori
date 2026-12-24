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
"""Ranks for ``test_gemm_ar_gfx1250.py``: exercises ``GemmAllReduceGfx1250Op``.

Every case checks that the op's output is finite everywhere and compares it with an fp32
reference built from every rank's operands (each rank regenerates them from their
seeds) at up to ``SAMPLE_ROWS`` rows spread over M, computed on the CPU; it prints one
``RESULT_JSON`` line from rank 0 with the worst relative L2 error over ranks.

    torchrun --standalone --nproc_per_node=4 gemm_ar_gfx1250_worker.py --case correct
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.distributed as dist

from mori.cco import Communicator, UniqueId
from mori.ops.gemm_ar_gfx1250 import (
    GemmAllReduceGfx1250Op,
    GemmConfig,
    preshuffle_w_scale,
    preshuffle_weight,
)
from mori.ops.gemm_ar_gfx1250.layout import BARRIERS, MAX_WORLD
from mori.tensor_utils import from_gpu_ptr

SCALE_BK = 32
E8M0_BIAS = 127
#: output rows the fp32 reference checks, spread over M (every row up to this many)
SAMPLE_ROWS = 256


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
    g = torch.Generator(device="cuda").manual_seed(1009 + 31 * rank + 7919 * salt)
    a = (torch.randn(m, k, generator=g, device="cuda") / 4).to(torch.float8_e4m3fn)
    w = (torch.randn(n, k, generator=g, device="cuda") / 4).to(torch.float8_e4m3fn)
    # exponents around 2**0, a few binades either way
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


def _poison(op: GemmAllReduceGfx1250Op) -> None:
    """NaN over the staging slots and the output, so a byte nobody wrote shows."""
    lay = op.layout
    span = (lay.out + op.m_max * op.n * 2 - lay.stage) // 2
    from_gpu_ptr(op.win.local_ptr + lay.stage, (span,), torch.bfloat16).fill_(
        float("nan")
    )
    torch.cuda.synchronize()
    op.comm.barrier()


def _prepared(rank, m, n, k, salt=0):
    a, sa, w, sw = _operands(rank, m, n, k, salt)
    return a, sa, preshuffle_weight(w), preshuffle_w_scale(sw)


def case_correct(comm, rank, world, args):
    """Several M on one instance, each after poisoning the window."""
    n, k = args.shape_n or 512 * world, args.shape_k or 1024
    rows = []
    with GemmAllReduceGfx1250Op(comm, n=n, k=k, m_max=args.m_max) as op:
        for m in (op.m_max, op.m_max // 2, op.padded_m(1)):
            a, sa, wq, swq = _prepared(rank, m, n, k)
            _poison(op)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            err = _worst(_rel_l2(out, _reference(world, m, n, k)))
            rows.append({"m": m, "n": n, "k": k, "rel_l2": err})
            comm.barrier()
    return rows


def case_repeat(comm, rank, world, args):
    """Fresh operands every call: the barrier rounds advance call after call."""
    n, k, m = args.shape_n or 512 * world, args.shape_k or 512, args.m_max
    worst = 0.0
    with GemmAllReduceGfx1250Op(comm, n=n, k=k, m_max=m) as op:
        for call in range(args.calls):
            a, sa, wq, swq = _prepared(rank, m, n, k, salt=call)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            worst = max(worst, _rel_l2(out, _reference(world, m, n, k, salt=call)))
    return [{"m": m, "n": n, "k": k, "calls": args.calls, "rel_l2": _worst(worst)}]


def case_graph(comm, rank, world, args):
    """Calls captured once, replayed with new operands copied into the inputs."""
    n, k, m = args.shape_n or 512 * world, args.shape_k or 512, args.m_max
    worst = 0.0
    with GemmAllReduceGfx1250Op(comm, n=n, k=k, m_max=m) as op:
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
            worst = max(worst, _rel_l2(out, _reference(world, m, n, k, salt=replay)))
    return [{"m": m, "n": n, "k": k, "replays": args.calls, "rel_l2": _worst(worst)}]


def _as_i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def case_wrap(comm, rank, world, args):
    """Barrier state set as if all but ``calls // 2`` calls before the arrival
    counters wrap had run: the calls on both sides of the wrap must still sync.

    Each barrier's counter grows by ``tail_blocks`` a call and the round is the
    counter's bits above ``log2(tail_blocks)``, so after ``done`` calls the counter
    holds ``done * tail_blocks`` and every rank has published round ``done``.
    """
    n, k, m = args.shape_n or 512 * world, args.shape_k or 512, args.m_max
    worst = 0.0
    with GemmAllReduceGfx1250Op(comm, n=n, k=k, m_max=m) as op:
        lay, blocks = op.layout, op.tail_blocks
        period = 1 << (32 - (blocks.bit_length() - 1))  # rounds before the wrap
        done = period - args.calls // 2
        base = op.win.local_ptr
        from_gpu_ptr(base + lay.counters, (BARRIERS,), torch.int32).fill_(
            _as_i32(done * blocks)
        )
        from_gpu_ptr(base + lay.signals, (BARRIERS * MAX_WORLD,), torch.int32).fill_(
            _as_i32(done)
        )
        torch.cuda.synchronize()
        comm.barrier()
        for call in range(args.calls):
            a, sa, wq, swq = _prepared(rank, m, n, k, salt=call)
            _poison(op)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            worst = max(worst, _rel_l2(out, _reference(world, m, n, k, salt=call)))
    return [{"m": m, "n": n, "k": k, "calls": args.calls, "rel_l2": _worst(worst)}]


def case_configs(comm, rank, world, args):
    """Every GEMM profile the op accepts, with its default cluster shape."""
    n, k = args.shape_n or 512 * world, args.shape_k or 1024
    rows = []
    for cfg in (
        GemmConfig(),
        GemmConfig(num_buffers=4),
        GemmConfig(tile_m=256, num_buffers=2, cluster_m=2, cluster_n=2),
        GemmConfig(tile_m=256, num_buffers=4, cluster_m=2, cluster_n=1),
    ):
        with GemmAllReduceGfx1250Op(comm, n=n, k=k, m_max=args.m_max, config=cfg) as op:
            m = op.m_max
            a, sa, wq, swq = _prepared(rank, m, n, k)
            _poison(op)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            err = _worst(_rel_l2(out, _reference(world, m, n, k)))
            rows.append({"config": repr(cfg), "m": m, "rel_l2": err})
            comm.barrier()
    return rows


CASES = {
    "correct": case_correct,
    "repeat": case_repeat,
    "graph": case_graph,
    "wrap": case_wrap,
    "configs": case_configs,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--m-max", type=int, default=1024)
    # not --n / --k: torchrun's own parser would take them for abbreviations of its options
    parser.add_argument("--shape-n", type=int, default=0, help="0: 512 * world_size")
    parser.add_argument("--shape-k", type=int, default=0, help="0: the case's default")
    parser.add_argument("--calls", type=int, default=8)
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
