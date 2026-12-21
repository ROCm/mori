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
"""Ranks for ``test_ag_gemm_gfx1250.py``: exercises ``AgGemmGfx1250Op``.

Every rank holds its own rows (each source's rows and scales regenerated from a seed by
every rank) and its own weight shard. A rank's result (every source's rows times its own
shard) is checked against an fp32 reference computed on the CPU from the dequantised
operands, for sampled rows of every source and every column (no GPU matmul). Rank 0 prints
one ``RESULT_JSON`` line per check with the worst relative L2 error over ranks.

    torchrun --standalone --nproc_per_node=4 ag_gemm_gfx1250_worker.py --case correct
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os

import flydsl.expr as fx
import torch
import torch.distributed as dist

# the signal probe and the counter preset are the all-to-all + GEMM's: the same control
# region (each kernel's annotations resolve in its own module)
from a2a_gemm_gfx1250_worker import (
    PROBE_POLLS,
    _build_counter_preset,
    _build_signal_probe,
)
from mori.cco import Communicator, UniqueId
from mori.ops.ag_gemm_gfx1250 import AgGemmGfx1250Op
from mori.ops.ag_gemm_gfx1250.layout import (
    CTRL_FLAG,
    CTRL_SIG,
    CTRL_SIGBASE,
    bands,
    default_buckets,
)
from mori.ops.gemm_ar_gfx1250 import preshuffle_w_scale, preshuffle_weight
from mori.ops.gemm_ar_gfx1250.op import _raw_stream
from mori.tensor_utils import from_gpu_ptr

SCALE_BK = 32
E8M0_BIAS = 127
#: sampled rows of each source's
SAMPLE_ROWS = 32
#: bf16 elements after the caller's output (``--out``) that no call may write
OUT_GUARD = 4096
#: 0xFF bytes: NaN in e4m3, in ue8m0 and in bf16
POISON = 0xFF


def _setup():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return rank, world, UniqueId.from_bytes(payload[0])


def _weight(rank: int, n: int, k: int):
    """Rank ``rank``'s weight shard and its ue8m0 block scales."""
    g = torch.Generator(device="cuda").manual_seed(4242 + 101 * rank)
    w = (torch.randn(n, k, generator=g, device="cuda") / 4).to(torch.float8_e4m3fn)
    w_scale = torch.randint(
        124, 131, (n, k // SCALE_BK), generator=g, device="cuda", dtype=torch.uint8
    )
    return w, w_scale


def _rows_of(src: int, m: int, k: int, salt: int = 0, valid=None):
    """Source ``src``'s e4m3 rows ``[m, k]`` and their scales; rows from ``valid`` on
    are zero (padding)."""
    g = torch.Generator(device="cuda").manual_seed(1009 + 31 * src + 7919 * salt)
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


def _rows(world: int, m: int, valid: int | None = None) -> torch.Tensor:
    """Sampled rows of the result: some of every source's valid rows."""
    top = (valid or m) - 1
    local = torch.linspace(0, top, min(SAMPLE_ROWS, top + 1)).round().long().unique()
    return torch.cat([s * m + local for s in range(world)])


_WDQ = {}


def _wdq(rank, n, k):
    """This rank's dequantised shard, fp32 ``[k, n]`` on the CPU (cached)."""
    key = (rank, n, k)
    if key not in _WDQ:
        w, w_scale = _weight(rank, n, k)
        _WDQ.clear()
        _WDQ[key] = _dequant(w.cpu(), w_scale.cpu()).t().contiguous()
    return _WDQ[key]


def _reference(rank, world, m, n, k, rows, salt=0, valid=None) -> torch.Tensor:
    """fp32 ``[R, n]`` on the CPU: the sampled rows of every source times this rank's
    shard."""
    parts = []
    for src in range(world):
        a, sa = _rows_of(src, m, k, salt, valid)
        idx = rows[(rows >= src * m) & (rows < (src + 1) * m)] - src * m
        parts.append(_dequant(a[idx.cuda()].cpu(), sa[idx.cuda()].cpu()))
    return torch.cat(parts) @ _wdq(rank, n, k)


def _rel_l2(out: torch.Tensor, ref: torch.Tensor, rows) -> float:
    got = out[rows.cuda()].float().cpu()
    if not torch.isfinite(got).all():
        return float("inf")
    return (torch.linalg.vector_norm(got - ref) / torch.linalg.vector_norm(ref)).item()


def _worst(err: float) -> float:
    t = torch.tensor([err], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def _prepared(rank, m, n, k, salt=0, valid=None):
    a, sa = _rows_of(rank, m, k, salt, valid)
    w, sw = _weight(rank, n, k)
    return a, sa, preshuffle_weight(w), preshuffle_w_scale(sw)


def _pitched(out: torch.Tensor, pitch: int) -> torch.Tensor:
    """The whole ``[W*m, pitch]`` buffer a ``[W*m, n]`` result with rows ``pitch``
    elements apart is a view of (its columns past ``n`` included)."""
    return out.as_strided((out.shape[0], pitch), (pitch, 1))


def _poison(op: AgGemmGfx1250Op, m: int) -> None:
    """``POISON`` bytes over the gathered operand and its scales and over the op's output
    buffer, its rows' padding included, so a byte nobody wrote (or one written where
    nothing may be) shows."""
    lay, ws = op.layout, op.world_size
    base = op.win.local_ptr
    for off, nbytes in ((lay.a(m), ws * m * op.k), (lay.a_s(m), ws * m * lay.ks)):
        from_gpu_ptr(base + off, (nbytes,), torch.uint8).fill_(POISON)
    _pitched(op.output(m), op.row_pitch).view(torch.uint8).fill_(POISON)
    torch.cuda.synchronize()
    op.comm.barrier()


def _shape(args):
    return args.shape_n or 1024, args.shape_k or 2048


def _buckets(args):
    """The default buckets for ``n`` with the options given applied to each: ``--bands
    B0:B`` (band 0 of ``B0`` row tiles, then ``B``; ``0:0`` one band) and ``--zslices R``
    (z-slices of ``R`` row tiles, 0 per call); an option not given keeps each bucket's
    own."""
    zs = getattr(args, "zslices", None)
    if not args.bands and zs is None:
        return None
    kw = {}
    if args.bands:
        b0, b = (int(x) for x in args.bands.split(":"))
        kw.update(band0=b0, band=b)
    if zs is not None:
        kw["run"] = zs
    return tuple(dataclasses.replace(x, **kw) for x in default_buckets(_shape(args)[0]))


def _op(comm, args, **kw):
    n, k = _shape(args)
    return AgGemmGfx1250Op(
        comm, n=n, k=k, m_max=args.m_max, buckets=_buckets(args), **kw
    )


def case_signals(comm, rank, world, args):
    """The puts and the closing barrier without the GEMM: per call the post kernel, a
    host barrier, a bounded probe of every source's signal counter (it must count
    exactly the call's bands), the closing barrier; then every source's rows and scales
    must have arrived as sent. Calls switch between buckets (other band counts) and
    repeat, so a wrong count kept by the closing barrier shows in the next call's
    probe."""
    n, k = _shape(args)
    probe = _build_signal_probe(world)
    rows_out = []
    with _op(comm, args) as op:
        lay = op.layout
        got = torch.zeros(8, dtype=torch.int32, device="cuda")
        stream = fx.Stream(_raw_stream(torch.cuda.current_device()))
        plan = [op.m_max, op.padded_m(2048), op.m_max, op.padded_m(1)]
        for call, valid in enumerate(plan[: max(args.calls, 1)]):
            m = op.padded_m(valid)
            b = op.bucket(m)
            nb = len(bands(m, b))
            a, sa = _rows_of(rank, m, k, salt=call)
            _poison(op, m)
            mine, mine_s = op.local_rows(m)
            mine.view(torch.uint8).copy_(a.view(torch.uint8))
            mine_s.copy_(sa)
            got.fill_(-1)
            torch.cuda.synchronize()
            comm.barrier()
            op._post(m, b)((), op.win.handle, rank, lay.oper, op._dc_ptr, stream)
            # the probe bounds the puts' landing, not the post kernel's first-call
            # JIT: start it once every rank has queued its puts (PROBE_POLLS)
            comm.barrier()
            probe(
                op.win.handle,
                rank,
                lay.ctrl,
                got.data_ptr(),
                nb,
                PROBE_POLLS,
                stream=stream,
            )
            op._done((), op.win.handle, rank, lay.ctrl, op._dc_ptr, stream)
            torch.cuda.synchronize()
            counts = got[:world].tolist()
            bad_count = [
                (src, c) for src, c in enumerate(counts) if src != rank and c != nb
            ]
            ga, gs = op.gathered(m)
            bad_data = []
            for src in range(world):
                a_src, s_src = _rows_of(src, m, k, salt=call)
                rows = slice(src * m, (src + 1) * m)
                if not torch.equal(ga[rows], a_src.view(torch.uint8)):
                    bad_data.append(("data", src))
                if not torch.equal(gs[rows], s_src):
                    bad_data.append(("scales", src))
            bad = torch.tensor(
                [float(len(bad_count) + len(bad_data))], dtype=torch.float64
            )
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if bad_count or bad_data:
                print(
                    f"rank {rank} call {call} m={m} bands={nb}: counts {counts}, "
                    f"wrong {bad_data}",
                    flush=True,
                )
            rows_out.append(
                {
                    "call": call,
                    "m": m,
                    "bands": nb,
                    "rel_l2": 0.0 if bad.item() == 0 else float("inf"),
                }
            )
            comm.barrier()
    return rows_out


def case_selftest(comm, rank, world, args):
    """``self_test`` passes, and a call after it is right (the counters it left)."""
    n, k = _shape(args)
    with _op(comm, args) as op:
        op.self_test()
        m = op.m_max
        a, sa, wq, swq = _prepared(rank, m, n, k)
        _poison(op, m)
        out = op(a, sa, wq, swq).clone()
        torch.cuda.synchronize()
        rows = _rows(world, m)
        err = _rel_l2(out, _reference(rank, world, m, n, k, rows), rows)
    return [{"m": m, "n": n, "k": k, "rel_l2": _worst(err)}]


def case_refuse(comm, rank, world, args):
    """Run with ``MORI_ENABLE_SDMA=0``: the constructor must refuse the device
    communicator (no copy-engine queue), and close what it made."""
    msg = ""
    try:
        with _op(comm, args):
            pass
    except RuntimeError as e:
        msg = str(e)
    ok = torch.tensor([1.0 if "SDMA" in msg else 0.0], dtype=torch.float64)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return [{"refused": ok.item() == 1.0, "message": msg[:200]}]


def _refuses_other_layouts(op, a, sa, wq, swq, buf, rows: int) -> bool:
    """The call refuses an ``out`` of the right shape whose rows are not ``row_pitch``
    apart (column major; contiguous where the pitch is padded), and one of the right
    layout whose start is not 16-byte aligned, before it launches."""
    n, pitch = op.n, op.row_pitch
    wrong = [buf[: rows * n].view(n, rows).t()]
    if pitch != n:
        wrong.append(buf[: rows * n].view(rows, n))
    wrong.append(buf[1 : 1 + rows * pitch].view(rows, pitch)[:, :n])
    for t in wrong:
        try:
            op(a, sa, wq, swq, out=t)
        except ValueError:
            continue
        return False
    return True


def _all_ranks(ok: bool) -> bool:
    t = torch.tensor([0.0 if ok else 1.0], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item() == 0.0


def case_correct(comm, rank, world, args):
    """Several M on one instance (every bucket, padded rows), each after poisoning;
    ``--inplace`` quantises into the window's rows (``local_rows``, no copy); ``--out``
    passes the caller's output tensor (rows ``row_pitch`` apart), with ``OUT_GUARD`` NaN
    elements after it that must stay NaN (no store past the result, e.g. past N in a
    partial last column tile), and checks that an ``out`` of another layout is refused.
    The columns past N of every row (a padded row pitch), in the op's buffer or the
    caller's tensor, must stay NaN too."""
    n, k = _shape(args)
    rows_out = []
    with _op(comm, args) as op:
        # the size a caller gives the communicator's VMM is what the op allocates
        assert (
            AgGemmGfx1250Op.window_bytes_for(
                world, n=n, k=k, m_max=args.m_max, buckets=_buckets(args)
            )
            == op.layout.total
        ), "window_bytes_for differs from the window"
        pitch = op.row_pitch
        logical = [op.m_max, 4096, 2048, 1024, 1, 700] if not args.ms else args.ms
        for valid in logical:
            if valid > op.m_max:
                continue
            m = op.padded_m(valid)
            a, sa, wq, swq = _prepared(rank, m, n, k, valid=valid)
            _poison(op, m)
            if args.inplace:
                mine, mine_s = op.local_rows(m)
                mine.view(torch.uint8).copy_(a.view(torch.uint8))
                mine_s.copy_(sa)
                a, sa = mine, mine_s
            out, guard, refused = None, None, None
            if args.out:
                # the caller's tensor, rows pitch apart, with NaN guard elements right
                # after it: a store past the result (past N in the last row) shows there
                buf = torch.full(
                    (world * m * pitch + OUT_GUARD,),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                out = buf[: world * m * pitch].view(world * m, pitch)[:, :n]
                guard = buf[world * m * pitch :]
                refused = _refuses_other_layouts(op, a, sa, wq, swq, buf, world * m)
            res = op(a, sa, wq, swq, out=out)
            torch.cuda.synchronize()
            got = res.clone()
            # the columns past N of every row (none where the pitch is N), the op's
            # buffer's or the caller's
            row_pad = _pitched(res, pitch)[:, n:]
            row_pad_ok = bool(torch.isnan(row_pad).all())
            guard_ok = guard is None or bool(torch.isnan(guard).all())
            rows = _rows(world, m, valid)
            err = _rel_l2(
                got, _reference(rank, world, m, n, k, rows, valid=valid), rows
            )
            pad_ok = True
            if valid < m:
                pad_ok = bool((got.reshape(world, m, n)[:, valid:] == 0).all())
            b = op.bucket(m)
            rows_out.append(
                {
                    "m": valid,
                    "m_padded": m,
                    "n": n,
                    "k": k,
                    "row_pitch": pitch,
                    "strides": list(res.stride()),
                    "bands": len(bands(m, b)),
                    "config": repr(b.config),
                    "inplace": bool(args.inplace),
                    "out": bool(args.out),
                    "output_below_window": res.data_ptr() < op.win.local_ptr,
                    "rel_l2": _worst(err),
                    "padding_zero": _all_ranks(pad_ok),
                    "row_pad_untouched": _all_ranks(row_pad_ok),
                    "guard_untouched": _all_ranks(guard_ok),
                    "refuses_other_layouts": (
                        None if refused is None else _all_ranks(refused)
                    ),
                }
            )
            comm.barrier()
    return rows_out


def case_repeat(comm, rank, world, args):
    """Fresh rows every call, M switching between the buckets."""
    n, k = _shape(args)
    worst = 0.0
    with _op(comm, args) as op:
        ms = [op.m_max, op.padded_m(1024)]
        for call in range(args.calls):
            m = ms[call % len(ms)]
            a, sa, wq, swq = _prepared(rank, m, n, k, salt=call)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            rows = _rows(world, m)
            ref = _reference(rank, world, m, n, k, rows, salt=call)
            worst = max(worst, _rel_l2(out, ref, rows))
    return [{"n": n, "k": k, "calls": args.calls, "rel_l2": _worst(worst)}]


def case_graph(comm, rank, world, args):
    """A call captured once, replayed with new rows copied into its inputs."""
    n, k = _shape(args)
    worst = 0.0
    with _op(comm, args) as op:
        m = op.m_max
        a, sa, wq, swq = _prepared(rank, m, n, k)
        out = op(a, sa, wq, swq)  # compile outside the capture
        torch.cuda.synchronize()
        comm.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = op(a, sa, wq, swq)
        rows = _rows(world, m)
        for replay in range(1, args.calls + 1):
            na, nsa, _, _ = _prepared(rank, m, n, k, salt=replay)
            a.copy_(na)
            sa.copy_(nsa)
            _poison(op, m)
            graph.replay()
            torch.cuda.synchronize()
            ref = _reference(rank, world, m, n, k, rows, salt=replay)
            worst = max(worst, _rel_l2(out, ref, rows))
            comm.barrier()
    return [{"m": m, "n": n, "k": k, "replays": args.calls, "rel_l2": _worst(worst)}]


def _as_i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def case_wrap(comm, rank, world, args):
    """The finished-call count, the barrier flags and every source's copy-engine signal
    counter (with the count the op holds for it) set ``calls // 2`` calls short of
    wrapping past 2**32: the calls on both sides of the wrap must still sync."""
    n, k = _shape(args)
    worst = 0.0
    with _op(comm, args) as op:
        m = op.padded_m(1024)
        done = _as_i32((1 << 32) - args.calls // 2)
        ctrl = op.win.local_ptr + op.layout.ctrl
        from_gpu_ptr(ctrl + CTRL_FLAG, (1,), torch.int32).fill_(done)
        from_gpu_ptr(ctrl + CTRL_SIG, (8,), torch.int32).fill_(done)
        stream = fx.Stream(_raw_stream(torch.cuda.current_device()))
        _build_counter_preset(world)(op._dc_ptr, rank, done, stream=stream)
        from_gpu_ptr(ctrl + CTRL_SIGBASE, (world,), torch.int32).fill_(done)
        torch.cuda.synchronize()
        comm.barrier()
        rows = _rows(world, m)
        for call in range(args.calls):
            a, sa, wq, swq = _prepared(rank, m, n, k, salt=call)
            _poison(op, m)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            ref = _reference(rank, world, m, n, k, rows, salt=call)
            worst = max(worst, _rel_l2(out, ref, rows))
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


def case_skew(comm, rank, world, args):
    """Back-to-back calls with no host sync between them, one rank (a different one each
    call) held on its stream before its call: a rank a call ahead must not overwrite rows
    a held rank still reads, nor read rows that have not landed. ``--mixed``: the calls
    alternate between ``m_max`` and 1024 rows (two buckets, other bands)."""
    n, k = _shape(args)
    worst = 0.0
    with _op(comm, args) as op:
        ms = [op.padded_m(args.m_max)]
        if args.mixed:
            ms.append(op.padded_m(1024))
        calls = [ms[c % len(ms)] for c in range(args.calls)]
        ins = [_prepared(rank, m, n, k, salt=c) for c, m in enumerate(calls)]
        for m in ms:  # compile and warm up
            op(*_prepared(rank, m, n, k))
        torch.cuda.synchronize()
        comm.barrier()
        cycles = _sleep_cycles(args.late_ms)
        comm.barrier()
        outs = []
        for call in range(args.calls):
            if rank == call % world:
                torch.cuda._sleep(cycles)
            outs.append(op(*ins[call]).clone())
        torch.cuda.synchronize()
        for call, (m, out) in enumerate(zip(calls, outs)):
            rows = _rows(world, m)
            ref = _reference(rank, world, m, n, k, rows, salt=call)
            worst = max(worst, _rel_l2(out, ref, rows))
        buckets = len({op.bucket(m) for m in ms})
    return [
        {
            "m": ms,
            "n": n,
            "k": k,
            "calls": args.calls,
            "buckets": buckets,
            "rel_l2": _worst(worst),
        }
    ]


CASES = {
    "signals": case_signals,
    "selftest": case_selftest,
    "refuse": case_refuse,
    "correct": case_correct,
    "repeat": case_repeat,
    "graph": case_graph,
    "wrap": case_wrap,
    "skew": case_skew,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--m-max", type=int, default=4096)
    # not --n / --k: torchrun's own parser would take them for abbreviations of its options
    parser.add_argument("--shape-n", type=int, default=0, help="0: 1024")
    parser.add_argument("--shape-k", type=int, default=0, help="0: 2048")
    parser.add_argument("--rows", default="", help="correct: the logical M to call")
    parser.add_argument("--calls", type=int, default=6)
    parser.add_argument("--inplace", action="store_true")
    parser.add_argument("--out", action="store_true", help="correct: pass out=")
    parser.add_argument("--late-ms", type=float, default=50.0)
    parser.add_argument(
        "--mixed", action="store_true", help="skew: alternate m_max and 1024 rows"
    )
    parser.add_argument("--bands", default="", help="B0:B, every bucket's bands")
    # not --run: torchrun's parser would take it for its --run-path
    parser.add_argument(
        "--zslices", type=int, default=None, help="every bucket's z-slices (row tiles)"
    )
    parser.add_argument(
        "--vmm-gib", type=int, default=8, help="the communicator's VMM a rank, GiB"
    )
    args = parser.parse_args()
    args.ms = [int(x) for x in args.rows.split(",") if x]
    rank, world, uid = _setup()
    with Communicator.init(world, rank, uid, per_rank_vmm=args.vmm_gib << 30) as comm:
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
