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
"""Ranks for ``test_gemm_a2a_gfx1250.py``: exercises ``GemmA2AGfx1250Op``.

Every rank holds its own activation and the same weight (each regenerated from a seed by
every rank). A rank's result is checked against an fp32 reference computed on the CPU
from the dequantised operands, for rows sampled from every source's block and every
column of this rank's block (no GPU matmul). Rank 0 prints one ``RESULT_JSON`` line per
check with the worst relative L2 error over ranks.

    torchrun --standalone --nproc_per_node=4 gemm_a2a_gfx1250_worker.py --case correct
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist

from mori.cco import Communicator, UniqueId
from mori.ops.gemm_a2a_gfx1250 import GemmA2AGfx1250Op
from mori.ops.gemm_ar_gfx1250 import preshuffle_w_scale, preshuffle_weight
from mori.ops.gemm_ar_gfx1250._gfx1250_common import (
    A2A_CREDIT_LINES,
    A2A_CTRL_CREDIT,
    A2A_CTRL_FLAG,
    A2A_CTRL_SIG,
    A2A_LINE,
)
from mori.tensor_utils import from_gpu_ptr

SCALE_BK = 32
E8M0_BIAS = 127
SAMPLE_ROWS = 64


def _setup():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return rank, world, UniqueId.from_bytes(payload[0])


def _weight(n: int, k: int):
    """The weight and its ue8m0 block scales, the same on every rank."""
    g = torch.Generator(device="cuda").manual_seed(4242)
    w = (torch.randn(n, k, generator=g, device="cuda") / 4).to(torch.float8_e4m3fn)
    w_scale = torch.randint(
        124, 131, (n, k // SCALE_BK), generator=g, device="cuda", dtype=torch.uint8
    )
    return w, w_scale


def _activation(rank: int, m: int, k: int, salt: int = 0, valid: int | None = None):
    """One rank's e4m3 activation and scales; rows from ``valid`` on are zero (padding)."""
    g = torch.Generator(device="cuda").manual_seed(1009 + 31 * rank + 7919 * salt)
    a = (torch.randn(m, k, generator=g, device="cuda") / 4).to(torch.float8_e4m3fn)
    a_scale = torch.randint(
        124, 131, (m, k // SCALE_BK), generator=g, device="cuda", dtype=torch.uint8
    )
    if valid is not None and valid < m:
        a[valid:] = 0
    return a, a_scale


def _dequant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = torch.exp2(scale.float() - E8M0_BIAS).repeat_interleave(SCALE_BK, dim=1)
    return x.float() * s


def _rows(m: int, valid: int | None = None) -> torch.Tensor:
    top = (valid or m) - 1
    return torch.linspace(0, top, min(SAMPLE_ROWS, top + 1)).round().long().unique()


def _reference(world, rank, m, n, k, rows, salt=0, valid=None) -> torch.Tensor:
    """fp32 ``[W, R, s]`` on the CPU: this rank's block at the sampled rows of every source."""
    s = n // world
    w, w_scale = _weight(n, k)
    wd = _dequant(
        w[rank * s : (rank + 1) * s].cpu(), w_scale[rank * s : (rank + 1) * s].cpu()
    )
    out = []
    for src in range(world):
        a, sa = _activation(src, m, k, salt, valid)
        out.append(_dequant(a[rows.cuda()].cpu(), sa[rows.cuda()].cpu()) @ wd.t())
    return torch.stack(out)


def _rel_l2(out: torch.Tensor, ref: torch.Tensor, world: int, m: int, rows) -> float:
    s = out.shape[1]
    got = out.view(world, m, s)[:, rows.cuda(), :].float().cpu()
    if not torch.isfinite(got).all():
        return float("inf")
    return (torch.linalg.vector_norm(got - ref) / torch.linalg.vector_norm(ref)).item()


def _worst(err: float) -> float:
    t = torch.tensor([err], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def _prepared(rank, m, n, k, salt=0, valid=None):
    a, sa = _activation(rank, m, k, salt, valid)
    w, sw = _weight(n, k)
    return a, sa, preshuffle_weight(w), preshuffle_w_scale(sw)


def _poison(op: GemmA2AGfx1250Op) -> None:
    """NaN over the receive buffer, so a byte nobody wrote shows."""
    lay = op.layout
    from_gpu_ptr(op.win.local_ptr + lay.recv, (op.m_max * op.n,), torch.bfloat16).fill_(
        float("nan")
    )
    torch.cuda.synchronize()
    op.comm.barrier()


def _shape(args, world):
    return args.shape_n or 512 * world, args.shape_k or 1024


def _op(comm, args, n, k, m_max, **kw):
    """The op under test, with the launch-map and persistence switches of the run."""
    return GemmA2AGfx1250Op(
        comm,
        n=n,
        k=k,
        m_max=m_max,
        skew=args.skew,
        persistent=args.persistent,
        own_front=args.own_front,
        **kw,
    )


def case_correct(comm, rank, world, args):
    """Several M on one instance (both buckets, padded rows), each after poisoning."""
    n, k = _shape(args, world)
    rows_out = []
    with _op(comm, args, n, k, args.m_max) as op:
        logical = [op.m_max, 4096, 1024, 1, 700] if not args.ms else args.ms
        for valid in logical:
            if valid > op.m_max:
                continue
            m = op.padded_m(valid)
            a, sa, wq, swq = _prepared(rank, m, n, k, valid=valid)
            _poison(op)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            rows = _rows(m, valid)
            err = _rel_l2(
                out, _reference(world, rank, m, n, k, rows, valid=valid), world, m, rows
            )
            pad_ok = True
            if valid < m:
                pad_ok = bool((out.view(world, m, -1)[:, valid:, :] == 0).all())
            ok = torch.tensor([0.0 if pad_ok else 1.0], dtype=torch.float64)
            dist.all_reduce(ok, op=dist.ReduceOp.MAX)
            rows_out.append(
                {
                    "m": valid,
                    "m_padded": m,
                    "n": n,
                    "k": k,
                    "config": repr(op.config(m)),
                    "rel_l2": _worst(err),
                    "padding_zero": ok.item() == 0.0,
                }
            )
            comm.barrier()
    return rows_out


def case_repeat(comm, rank, world, args):
    """Fresh operands every call, M switching between the buckets."""
    n, k = _shape(args, world)
    worst = 0.0
    with _op(comm, args, n, k, args.m_max) as op:
        ms = [op.m_max, op.padded_m(1024)]
        for call in range(args.calls):
            m = ms[call % len(ms)]
            a, sa, wq, swq = _prepared(rank, m, n, k, salt=call)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            rows = _rows(m)
            ref = _reference(world, rank, m, n, k, rows, salt=call)
            worst = max(worst, _rel_l2(out, ref, world, m, rows))
    return [{"n": n, "k": k, "calls": args.calls, "rel_l2": _worst(worst)}]


def case_graph(comm, rank, world, args):
    """A call captured once, replayed with new operands copied into the inputs."""
    n, k = _shape(args, world)
    worst = 0.0
    with _op(comm, args, n, k, args.m_max) as op:
        m = op.m_max
        a, sa, wq, swq = _prepared(rank, m, n, k)
        out = op(a, sa, wq, swq)  # compile outside the capture
        torch.cuda.synchronize()
        comm.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = op(a, sa, wq, swq)
        rows = _rows(m)
        for replay in range(1, args.calls + 1):
            na, nsa, _, _ = _prepared(rank, m, n, k, salt=replay)
            a.copy_(na)
            sa.copy_(nsa)
            _poison(op)
            graph.replay()
            torch.cuda.synchronize()
            ref = _reference(world, rank, m, n, k, rows, salt=replay)
            worst = max(worst, _rel_l2(out, ref, world, m, rows))
            comm.barrier()
    return [{"m": m, "n": n, "k": k, "replays": args.calls, "rel_l2": _worst(worst)}]


def _as_i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def case_wrap(comm, rank, world, args):
    """The call counter, the barrier flags and the credits set ``calls // 2`` calls short
    of wrapping past 2**32: the calls on both sides of the wrap must still sync."""
    n, k = _shape(args, world)
    worst = 0.0
    with _op(comm, args, n, k, args.m_max) as op:
        m = op.padded_m(1024)
        done = _as_i32((1 << 32) - args.calls // 2)
        ctrl = op.win.local_ptr + op.layout.ctrl
        from_gpu_ptr(ctrl + A2A_CTRL_FLAG, (1,), torch.int32).fill_(done)
        from_gpu_ptr(ctrl + A2A_CTRL_SIG, (8,), torch.int32).fill_(done)
        credits = A2A_CREDIT_LINES * A2A_LINE // 4
        from_gpu_ptr(ctrl + A2A_CTRL_CREDIT, (credits,), torch.int32).fill_(done)
        torch.cuda.synchronize()
        comm.barrier()
        rows = _rows(m)
        for call in range(args.calls):
            a, sa, wq, swq = _prepared(rank, m, n, k, salt=call)
            _poison(op)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            ref = _reference(world, rank, m, n, k, rows, salt=call)
            worst = max(worst, _rel_l2(out, ref, world, m, rows))
    return [{"m": m, "n": n, "k": k, "calls": args.calls, "rel_l2": _worst(worst)}]


def _sleep_cycles(ms: float) -> int:
    """``torch.cuda._sleep`` cycles for about ``ms`` milliseconds (calibrated here)."""
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    ev[0].record()
    torch.cuda._sleep(2_000_000)
    ev[1].record()
    torch.cuda.synchronize()
    per_ms = 2_000_000 / max(ev[0].elapsed_time(ev[1]), 1e-3)
    return int(per_ms * ms)


def case_race(comm, rank, world, args):
    """The last rank reads call 1's result late (behind a sleep on its stream) while its
    peers run call 2. With the credit their stores wait for it; ``--no-credit`` is the
    negative control and must corrupt what it reads."""
    n, k = _shape(args, world)
    victim = world - 1
    m = 1024
    with _op(comm, args, n, k, m, war_credit=not args.no_credit) as op:
        ops_in = [_prepared(rank, m, n, k, salt=s) for s in (0, 1, 2)]
        op(*ops_in[0])  # compile and warm up
        torch.cuda.synchronize()
        comm.barrier()
        cycles = _sleep_cycles(args.late_ms)
        comm.barrier()
        out = op(*ops_in[1])
        late = None
        if rank == victim:
            torch.cuda._sleep(cycles)
            late = out.clone()
        out2 = op(*ops_in[2])
        torch.cuda.synchronize()
        time.sleep(0.01)
        rows = _rows(m)
        if rank == victim:
            err = _rel_l2(
                late, _reference(world, rank, m, n, k, rows, salt=1), world, m, rows
            )
        else:
            err = _rel_l2(
                out2, _reference(world, rank, m, n, k, rows, salt=2), world, m, rows
            )
        errs = [torch.zeros(1, dtype=torch.float64) for _ in range(world)]
        dist.all_gather(errs, torch.tensor([err], dtype=torch.float64))
    return [
        {
            "m": m,
            "credit": not args.no_credit,
            "victim_rel_l2": errs[victim].item(),
            "others_rel_l2": max(e.item() for i, e in enumerate(errs) if i != victim),
        }
    ]


CASES = {
    "correct": case_correct,
    "repeat": case_repeat,
    "graph": case_graph,
    "wrap": case_wrap,
    "race": case_race,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--m-max", type=int, default=4608)
    # not --n / --k: torchrun's own parser would take them for abbreviations of its options
    parser.add_argument("--shape-n", type=int, default=0, help="0: 512 * world_size")
    parser.add_argument("--shape-k", type=int, default=0, help="0: 1024")
    parser.add_argument("--rows", default="", help="correct: the logical M to call")
    parser.add_argument("--calls", type=int, default=6)
    parser.add_argument("--no-credit", action="store_true")
    parser.add_argument(
        "--skew", type=int, default=1, help="the op's skew (layout.column_tile)"
    )
    parser.add_argument(
        "--persistent", type=int, default=1, help="the op's column tiles per workgroup"
    )
    parser.add_argument(
        "--own-front",
        type=int,
        default=None,
        help="the op's own column tiles first (default: the op's default)",
    )
    parser.add_argument("--late-ms", type=float, default=50.0)
    args = parser.parse_args()
    args.ms = [int(x) for x in args.rows.split(",") if x]
    rank, world, uid = _setup()
    with Communicator.init(world, rank, uid, per_rank_vmm=1 << 33) as comm:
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
