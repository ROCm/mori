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
"""Ranks for ``test_a2a_gemm_gfx1250.py``: exercises ``A2aGemmGfx1250Op``.

Every rank holds every token's rows for its own head shard (each source's shard and its
scales regenerated from a seed by every rank) and the same weight. A rank's result (its
own tokens over all of K) is checked against an fp32 reference computed on the CPU from
the dequantised operands, for sampled rows and every column (no GPU matmul). Rank 0
prints one ``RESULT_JSON`` line per check with the worst relative L2 error over ranks.

    torchrun --standalone --nproc_per_node=4 a2a_gemm_gfx1250_worker.py --case correct
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, scf
from flydsl.expr.typing import Int64

import mori.cco.device.flydsl as cco
from mori.cco import Communicator, UniqueId
from mori.ops.a2a_gemm_gfx1250 import A2aGemmGfx1250Op
from mori.ops.a2a_gemm_gfx1250.kernels import _ctrl
from mori.ops.a2a_gemm_gfx1250.layout import (
    CTRL_BYTES,
    CTRL_FLAG,
    CTRL_PUSH,
    CTRL_SIG,
    CTRL_SIGADDR,
    CTRL_SIGBASE,
    DEFAULT_BUCKETS,
    SDMA_QUEUE,
    bands,
)
from mori.ops.gemm_ar._compat import (
    _llvm_d,
    i32_type,
    local_store_u32,
    signal_ptr,
    signal_store_u32,
)
from mori.ops.gemm_ar_gfx1250 import preshuffle_w_scale, preshuffle_weight
from mori.ops.gemm_ar_gfx1250._gfx1250_common import load_u32_plain, load_u64_plain
from mori.ops.gemm_ar_gfx1250.op import _raw_stream
from mori.tensor_utils import from_gpu_ptr

# The kernels below take their parameter types from their annotations, which FlyDSL
# resolves in this module's globals (``from __future__ import annotations`` makes them
# strings): every name they use must be imported here, at module level. An unresolved
# annotation ("is not a DSL value type") passes the argument wrong: a window handle
# arrived truncated, and the kernel faulted.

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


def _shard(src: int, world: int, m: int, k: int, salt: int = 0, valid=None):
    """Source ``src``'s e4m3 head shard ``[W * m, k / W]`` and its scales; in every
    destination's rows, those from ``valid`` on are zero (padding)."""
    ks = k // world
    g = torch.Generator(device="cuda").manual_seed(1009 + 31 * src + 7919 * salt)
    a = (torch.randn(world * m, ks, generator=g, device="cuda") / 4).to(
        torch.float8_e4m3fn
    )
    a_scale = torch.randint(
        124,
        131,
        (world * m, ks // SCALE_BK),
        generator=g,
        device="cuda",
        dtype=torch.uint8,
    )
    if valid is not None and valid < m:
        a.view(world, m, ks)[:, valid:] = 0
    return a, a_scale


def _dequant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = torch.exp2(scale.float() - E8M0_BIAS).repeat_interleave(SCALE_BK, dim=1)
    return x.float() * s


def _rows(m: int, valid: int | None = None) -> torch.Tensor:
    top = (valid or m) - 1
    return torch.linspace(0, top, min(SAMPLE_ROWS, top + 1)).round().long().unique()


def _reference(rank, world, m, n, k, rows, salt=0, valid=None) -> torch.Tensor:
    """fp32 ``[R, n]`` on the CPU: this rank's tokens at the sampled rows, over every
    source's shard, times the weight."""
    w, w_scale = _weight(n, k)
    wd = _dequant(w.cpu(), w_scale.cpu())
    idx = (rank * m + rows).cuda()
    parts = []
    for src in range(world):
        a, sa = _shard(src, world, m, k, salt, valid)
        parts.append(_dequant(a[idx].cpu(), sa[idx].cpu()))
    return torch.cat(parts, dim=1) @ wd.t()


def _rel_l2(out: torch.Tensor, ref: torch.Tensor, rows) -> float:
    got = out[rows.cuda()].float().cpu()
    if not torch.isfinite(got).all():
        return float("inf")
    return (torch.linalg.vector_norm(got - ref) / torch.linalg.vector_norm(ref)).item()


def _worst(err: float) -> float:
    t = torch.tensor([err], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def _prepared(rank, world, m, n, k, salt=0, valid=None):
    a, sa = _shard(rank, world, m, k, salt, valid)
    w, sw = _weight(n, k)
    return a, sa, preshuffle_weight(w), preshuffle_w_scale(sw)


def _poison(op: A2aGemmGfx1250Op, m: int) -> None:
    """NaN bytes over the receive slabs, the split path's operands and the output, so a
    byte nobody wrote shows."""
    lay = op.layout
    base = op.win.local_ptr
    rows = min(m, lay.split_m)
    for off, nbytes in (
        (lay.recv(m), op.world_size * m * lay.ks),
        (lay.recv_s(m), op.world_size * m * lay.ss),
        (lay.split, rows * op.k),
        (lay.split_s, rows * (op.k // 32)),
        (lay.out, m * op.n * 2),
    ):
        if nbytes:
            from_gpu_ptr(base + off, (nbytes,), torch.uint8).fill_(0xFF)
    torch.cuda.synchronize()
    op.comm.barrier()


def _shape(args):
    return args.shape_n or 1024, args.shape_k or 2048


def _buckets(args):
    """The default buckets with the options given applied to each: ``--bands B0:B`` (band
    0 of ``B0`` row tiles, then ``B``; ``0:0`` one band), ``--zslices R`` (z-slices of
    ``R`` row tiles, 0 none) and ``--split-upto M`` (the buckets up to ``M`` rows on the
    split path, the others on the fused path; -1 every bucket split, 0 none); an option
    not given keeps each bucket's own."""
    zs = getattr(args, "zslices", None)
    upto = getattr(args, "split_upto", None)
    if not args.bands and zs is None and upto is None:
        return None
    kw = {}
    if args.bands:
        b0, b = (int(x) for x in args.bands.split(":"))
        kw.update(band0=b0, band=b)
    if zs is not None:
        kw["run"] = zs
    out = []
    for x in DEFAULT_BUCKETS:
        path = {}
        if upto is not None:
            split = upto < 0 or (x.hi is not None and x.hi <= upto)
            path["path"] = "split" if split else "fused"
        out.append(dataclasses.replace(x, **kw, **path))
    return tuple(out)


#: The signal probe's polls per source before it gives up. That can be less than the
#: spread of the ranks' first calls of a shape: each compiles the post kernel there, and
#: the ranks' compiles can run one after another, so the cases start the probe after a
#: host barrier.
PROBE_POLLS = 1 << 22


def _build_signal_probe(world: int):
    """``run(win, rank, ctrl, out, target, polls, stream)``: one block; lane ``t`` (a
    source other than this rank) polls source ``t``'s copy-engine counter, at the address
    and from the count the op keeps in its control region, at system scope as the GEMM's
    waits do, until it has counted ``target`` signals or for ``polls`` polls, and stores
    the count it reached into ``out[t]`` (a u32). Bounded: a missing signal shows as a
    short count, not as a hang."""

    def _ir(v):
        return v.ir_value() if hasattr(v, "ir_value") else v

    def load_sys(ptr):
        return _llvm_d.load(
            i32_type(),
            ptr,
            alignment=4,
            ordering=_llvm_d.AtomicOrdering.monotonic,
            syncscope="",
        )

    def spin(ptr, target, polls):
        i32 = i32_type()
        loop = scf.WhileOp([i32, i32], [_ir(load_sys(ptr)), _ir(fx.Int32(0))])
        cond = ir.Block.create_at_start(loop.before, [i32, i32])
        body = ir.Block.create_at_start(loop.after, [i32, i32])
        with ir.InsertionPoint(cond):
            cur, n = fx.Int32(cond.arguments[0]), fx.Int32(cond.arguments[1])
            behind = _ir((cur - fx.Int32(target)) < fx.Int32(0))
            more = arith.AndIOp(behind, _ir(n < fx.Int32(polls))).result
            scf.ConditionOp(more, [cond.arguments[0], cond.arguments[1]])
        with ir.InsertionPoint(body):
            n = _ir(fx.Int32(body.arguments[1]) + fx.Int32(1))
            scf.YieldOp([_ir(load_sys(ptr)), n])
        return fx.Int32(loop.results[0])

    def probe(base, stride, rank, ctrl, out, target, polls, tid):
        addr = fx.Int64(
            load_u64_plain(_ctrl(base, stride, rank, ctrl, CTRL_SIGADDR, tid, 8))
        )
        start = fx.Int32(
            load_u32_plain(_ctrl(base, stride, rank, ctrl, CTRL_SIGBASE, tid, 4))
        )
        got = spin(signal_ptr(addr), start + fx.Int32(target), polls) - start
        local_store_u32(signal_ptr(fx.Int64(out) + fx.Int64(tid) * fx.Int64(4)), got)

    @flyc.kernel(
        name=f"a2a_gemm_gfx1250_test_signal_probe_w{world}",
        known_block_size=[64, 1, 1],
    )
    def k_probe(
        win: Int64,
        rank: fx.Int32,
        ctrl: Int64,
        out: Int64,
        target: fx.Int32,
        polls: fx.Int32,
    ):
        tid = fx.thread_idx.x
        w = cco.CachedWindow(win)
        base, stride = w.base, w.stride
        if tid < world:
            if fx.Int32(tid) != rank:
                probe(base, stride, rank, ctrl, out, target, polls, tid)

    @flyc.jit
    def run(
        win: Int64,
        rank: fx.Int32,
        ctrl: Int64,
        out: Int64,
        target: fx.Int32,
        polls: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        k_probe(win, rank, ctrl, out, target, polls).launch(
            grid=(1, 1, 1), block=[64, 1, 1], stream=stream
        )

    return run


def _build_counter_preset(world: int):
    """``run(dev_comm, rank, value, stream)``: every source's copy-engine signal counter
    on this rank set to ``value`` (the low word; the high word 0) by system-scope stores,
    which no cache of this GPU holds back from the engines. Only with nothing in flight.
    """

    def preset(dev_comm, tid, value):
        slot = fx.Int64(
            cco.DevComm(dev_comm).sdma().signal_slot(fx.Int32(tid), SDMA_QUEUE)
        )
        signal_store_u32(signal_ptr(slot), value)
        signal_store_u32(signal_ptr(slot + fx.Int64(4)), fx.Int32(0))

    @flyc.kernel(
        name=f"a2a_gemm_gfx1250_test_counter_preset_w{world}",
        known_block_size=[64, 1, 1],
    )
    def k_preset(dev_comm: Int64, rank: fx.Int32, value: fx.Int32):
        tid = fx.thread_idx.x
        if tid < world:
            if fx.Int32(tid) != rank:
                preset(dev_comm, tid, value)

    @flyc.jit
    def run(
        dev_comm: Int64,
        rank: fx.Int32,
        value: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        k_preset(dev_comm, rank, value).launch(
            grid=(1, 1, 1), block=[64, 1, 1], stream=stream
        )

    return run


def case_signals(comm, rank, world, args):
    """The puts and the closing barrier without the GEMM: per call the post kernel, a
    host barrier, a bounded probe of every source's signal counter (it must count
    exactly the call's bands), the closing barrier; then every receive slab and its
    scales must hold what its source sent. Calls switch between buckets (other band
    counts) and repeat, so a wrong count kept by the closing barrier shows in the next
    call's probe."""
    n, k = _shape(args)
    probe = _build_signal_probe(world)
    rows_out = []
    with A2aGemmGfx1250Op(
        comm, n=n, k=k, m_max=args.m_max, buckets=_buckets(args)
    ) as op:
        lay = op.layout
        got = torch.zeros(8, dtype=torch.int32, device="cuda")
        stream = fx.Stream(_raw_stream(torch.cuda.current_device()))
        plan = [op.m_max, op.padded_m(1024), op.m_max, op.padded_m(1)]
        for call, valid in enumerate(plan[: max(args.calls, 1)]):
            m = op.padded_m(valid)
            b = op.bucket(m)
            nb = len(bands(m, b))
            a, sa = _shard(rank, world, m, k, salt=call)
            _poison(op, m)
            send, send_s = op.send_buffers(m)
            send.view(torch.uint8).copy_(a.view(torch.uint8))
            send_s.copy_(sa)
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
            base = op.win.local_ptr
            recv = from_gpu_ptr(base + lay.recv(m), (world, m, lay.ks), torch.uint8)
            recv_s = from_gpu_ptr(base + lay.recv_s(m), (world, m, lay.ss), torch.uint8)
            bad_data = []
            for src in range(world):
                if src == rank:
                    continue
                sa_src, ss_src = _shard(src, world, m, k, salt=call)
                rows = slice(rank * m, (rank + 1) * m)
                if not torch.equal(recv[src], sa_src.view(torch.uint8)[rows]):
                    bad_data.append(("data", src))
                if not torch.equal(recv_s[src], ss_src[rows]):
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


def case_refuse(comm, rank, world, args):
    """Run with ``MORI_ENABLE_SDMA=0``: the constructor must refuse the device
    communicator (no copy-engine queue), and close what it made."""
    n, k = _shape(args)
    msg = ""
    try:
        with A2aGemmGfx1250Op(comm, n=n, k=k, m_max=args.m_max, buckets=_buckets(args)):
            pass
    except RuntimeError as e:
        msg = str(e)
    ok = torch.tensor([1.0 if "SDMA" in msg else 0.0], dtype=torch.float64)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return [{"refused": ok.item() == 1.0, "message": msg[:200]}]


def case_correct(comm, rank, world, args):
    """Several M on one instance (every bucket, padded rows), each after poisoning;
    ``--inplace`` quantises into the op's send buffers (no copy)."""
    n, k = _shape(args)
    rows_out = []
    with A2aGemmGfx1250Op(
        comm, n=n, k=k, m_max=args.m_max, buckets=_buckets(args)
    ) as op:
        # the size a caller gives the communicator's VMM is what the op allocates
        assert (
            A2aGemmGfx1250Op.window_bytes_for(
                world, n=n, k=k, m_max=args.m_max, buckets=_buckets(args)
            )
            == op.layout.total
        ), "window_bytes_for differs from the window"
        logical = [op.m_max, 4096, 1024, 1, 700] if not args.ms else args.ms
        for valid in logical:
            if valid > op.m_max:
                continue
            m = op.padded_m(valid)
            a, sa, wq, swq = _prepared(rank, world, m, n, k, valid=valid)
            _poison(op, m)
            if args.inplace:
                send, send_s = op.send_buffers(m)
                send.view(torch.uint8).copy_(a.view(torch.uint8))
                send_s.copy_(sa)
                a, sa = send, send_s
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            rows = _rows(m, valid)
            err = _rel_l2(
                out, _reference(rank, world, m, n, k, rows, valid=valid), rows
            )
            pad_ok = True
            if valid < m:
                pad_ok = bool((out[valid:] == 0).all())
            ok = torch.tensor([0.0 if pad_ok else 1.0], dtype=torch.float64)
            dist.all_reduce(ok, op=dist.ReduceOp.MAX)
            b = op.bucket(m)
            rows_out.append(
                {
                    "m": valid,
                    "m_padded": m,
                    "n": n,
                    "k": k,
                    "path": b.path,
                    "config": repr(b.config),
                    "inplace": bool(args.inplace),
                    "rel_l2": _worst(err),
                    "padding_zero": ok.item() == 0.0,
                }
            )
            comm.barrier()
    return rows_out


def case_repeat(comm, rank, world, args):
    """Fresh operands every call, M switching between the buckets."""
    n, k = _shape(args)
    worst = 0.0
    with A2aGemmGfx1250Op(
        comm, n=n, k=k, m_max=args.m_max, buckets=_buckets(args)
    ) as op:
        ms = [op.m_max, op.padded_m(1024)]
        for call in range(args.calls):
            m = ms[call % len(ms)]
            a, sa, wq, swq = _prepared(rank, world, m, n, k, salt=call)
            out = op(a, sa, wq, swq).clone()
            torch.cuda.synchronize()
            rows = _rows(m)
            ref = _reference(rank, world, m, n, k, rows, salt=call)
            worst = max(worst, _rel_l2(out, ref, rows))
    return [{"n": n, "k": k, "calls": args.calls, "rel_l2": _worst(worst)}]


def case_graph(comm, rank, world, args):
    """A call captured once, replayed with new shards copied into its inputs."""
    n, k = _shape(args)
    worst = 0.0
    with A2aGemmGfx1250Op(
        comm, n=n, k=k, m_max=args.m_max, buckets=_buckets(args)
    ) as op:
        m = op.m_max
        a, sa, wq, swq = _prepared(rank, world, m, n, k)
        out = op(a, sa, wq, swq)  # compile outside the capture
        torch.cuda.synchronize()
        comm.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = op(a, sa, wq, swq)
        rows = _rows(m)
        for replay in range(1, args.calls + 1):
            na, nsa, _, _ = _prepared(rank, world, m, n, k, salt=replay)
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
    """The finished-call count, the barrier flags, every source's copy-engine signal
    counter (with the count the op holds for it) and the push's counts, credits and flags
    set ``calls // 2`` calls short of wrapping past 2**32: the calls on both sides of the
    wrap must still sync."""
    n, k = _shape(args)
    worst = 0.0
    with A2aGemmGfx1250Op(
        comm, n=n, k=k, m_max=args.m_max, buckets=_buckets(args)
    ) as op:
        m = op.padded_m(1024)
        done = _as_i32((1 << 32) - args.calls // 2)
        ctrl = op.win.local_ptr + op.layout.ctrl
        from_gpu_ptr(ctrl + CTRL_FLAG, (1,), torch.int32).fill_(done)
        from_gpu_ptr(ctrl + CTRL_SIG, (8,), torch.int32).fill_(done)
        # the split path's push: every block's call count, credit and flag words
        push_words = (CTRL_BYTES - CTRL_PUSH) // 4
        from_gpu_ptr(ctrl + CTRL_PUSH, (push_words,), torch.int32).fill_(done)
        stream = fx.Stream(_raw_stream(torch.cuda.current_device()))
        _build_counter_preset(world)(op._dc_ptr, rank, done, stream=stream)
        from_gpu_ptr(ctrl + CTRL_SIGBASE, (world,), torch.int32).fill_(done)
        torch.cuda.synchronize()
        comm.barrier()
        rows = _rows(m)
        for call in range(args.calls):
            a, sa, wq, swq = _prepared(rank, world, m, n, k, salt=call)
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
    call) held on its stream before its call: a rank a call ahead must not write a slab
    a held rank still reads, nor read one it has not written. ``--mixed``: the calls
    alternate between ``m_max`` and 1024 rows (two buckets, e.g. the fused and the split
    path with ``--split-upto``)."""
    n, k = _shape(args)
    worst = 0.0
    with A2aGemmGfx1250Op(
        comm, n=n, k=k, m_max=args.m_max, buckets=_buckets(args)
    ) as op:
        ms = [op.padded_m(args.m_max)]
        if args.mixed:
            ms.append(op.padded_m(1024))
        calls = [ms[c % len(ms)] for c in range(args.calls)]
        ins = [_prepared(rank, world, m, n, k, salt=c) for c, m in enumerate(calls)]
        for m in ms:  # compile and warm up
            op(*_prepared(rank, world, m, n, k))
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
            ref = _reference(rank, world, m, n, k, _rows(m), salt=call)
            worst = max(worst, _rel_l2(out, ref, _rows(m)))
        paths = sorted({op.bucket(m).path for m in ms})
    return [
        {
            "m": ms,
            "n": n,
            "k": k,
            "calls": args.calls,
            "paths": paths,
            "rel_l2": _worst(worst),
        }
    ]


CASES = {
    "refuse": case_refuse,
    "signals": case_signals,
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
        "--split-upto",
        type=int,
        default=None,
        help="the buckets up to this M on the split path, the others fused (-1: every "
        "bucket split, 0: none; not given: the buckets' own)",
    )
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
