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
"""Ranks for ``test_gemm_ar_auto_gfx1250.py``: exercises
``GemmAllReduceAutoGfx1250Op``, the decode op below the crossover and the prefill
op above it behind one object.

Operands, the fp32 reference and the error measure are the decode worker's
(``gemm_ar_decode_gfx1250_worker.py``); every case prints one ``RESULT_JSON`` line
per row from rank 0 with the worst relative L2 error over ranks.

    torchrun --standalone --nproc_per_node=4 gemm_ar_auto_gfx1250_worker.py --case correct
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from gemm_ar_decode_gfx1250_worker import (
    _operands,
    _reference,
    _rel_l2,
    _setup,
    _worst,
)

from mori.cco import Communicator
from mori.ops.gemm_ar_gfx1250 import (
    GemmAllReduceAutoGfx1250Op,
    preshuffle_w_scale,
    preshuffle_weight,
)

#: ue8m0 1.0: the scale of the rows added by padding (their values are zero)
E8M0_ONE = 127


def _op(comm, args):
    kw = {} if args.crossover <= 0 else {"crossover": args.crossover}
    return GemmAllReduceAutoGfx1250Op(
        comm, n=args.shape_n, k=args.shape_k, m_max=args.m_max, **kw
    )


def _prepared(op, rank, m, salt=0):
    """One rank's operands for ``m`` logical rows, the activation padded to
    ``op.padded_m(m)`` rows of zeros."""
    n, k = op.n, op.k
    a, sa, w, sw = _operands(rank, m, n, k, salt)
    rows = op.padded_m(m)
    if rows != m:
        ap = torch.zeros(rows, k, dtype=a.dtype, device=a.device)
        sap = torch.full(
            (rows, sa.shape[1]), E8M0_ONE, dtype=sa.dtype, device=sa.device
        )
        ap[:m], sap[:m] = a, sa
        a, sa = ap, sap
    return a, sa, preshuffle_weight(w), preshuffle_w_scale(sw)


def _side(op, m):
    return "decode" if op.route(op.padded_m(m)) is op.decode else "prefill"


def _ms(args):
    return [int(v) for v in args.ms.split(",") if v]


def case_correct(comm, rank, world, args):
    """Every M of ``--ms`` on one instance, each after filling both outputs with NaN."""
    rows = []
    with _op(comm, args) as op:
        for m in _ms(args):
            a, sa, wq, swq = _prepared(op, rank, m)
            for side in (op.decode, op.prefill):
                if side is not None:
                    side.output(side.m_max).fill_(float("nan"))
            torch.cuda.synchronize()
            comm.barrier()
            out = op(a, sa, wq, swq)[:m].clone()
            torch.cuda.synchronize()
            err = _worst(_rel_l2(out, _reference(world, m, op.n, op.k)))
            same = bool(torch.equal(out, op.output(m)))
            rows.append({"m": m, "op": _side(op, m), "rel_l2": err, "output": same})
            comm.barrier()
    return rows


def case_repeat(comm, rank, world, args):
    """Back-to-back calls with fresh operands, switching op call after call."""
    ms = _ms(args)
    worst = 0.0
    with _op(comm, args) as op:
        for call in range(args.calls):
            m = ms[call % len(ms)]
            a, sa, wq, swq = _prepared(op, rank, m, salt=call)
            out = op(a, sa, wq, swq)[:m].clone()
            torch.cuda.synchronize()
            ref = _reference(world, m, op.n, op.k, salt=call)
            worst = max(worst, _rel_l2(out, ref))
    return [{"ms": ms, "calls": args.calls, "rel_l2": _worst(worst)}]


def case_graph(comm, rank, world, args):
    """One graph holding a call of every M of ``--ms`` (both ops), replayed with new
    operands copied into the inputs and both outputs filled with NaN first."""
    ms = _ms(args)
    worst = {m: 0.0 for m in ms}
    with _op(comm, args) as op:
        ins = {m: _prepared(op, rank, m) for m in ms}
        for m in ms:  # compile outside the capture
            op(*ins[m])
        torch.cuda.synchronize()
        comm.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = {m: op(*ins[m])[:m] for m in ms}
        for replay in range(1, args.calls + 1):
            for m in ms:
                for dst, src in zip(ins[m], _prepared(op, rank, m, salt=replay)):
                    dst.copy_(src)
                outs[m].fill_(float("nan"))
            torch.cuda.synchronize()
            comm.barrier()
            graph.replay()
            torch.cuda.synchronize()
            for m in ms:
                ref = _reference(world, m, op.n, op.k, salt=replay)
                worst[m] = max(worst[m], _rel_l2(outs[m], ref))
        del graph
        sides = {m: _side(op, m) for m in ms}
    return [
        {"m": m, "op": sides[m], "replays": args.calls, "rel_l2": _worst(worst[m])}
        for m in ms
    ]


CASES = {"correct": case_correct, "repeat": case_repeat, "graph": case_graph}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--m-max", type=int, default=1536)
    parser.add_argument("--crossover", type=int, default=0, help="0: the default")
    parser.add_argument("--ms", default="1,256,768,769,1024")
    # not --n / --k: torchrun's own parser would take them for abbreviations of its options
    parser.add_argument("--shape-n", type=int, default=5120)
    parser.add_argument("--shape-k", type=int, default=2048)
    parser.add_argument("--calls", type=int, default=4)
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
