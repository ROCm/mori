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
"""SDMA all-reduce in FlyDSL: reduce-scatter push, local reduce, all-gather push.

Same algorithm and the same window as ``kernels_lsa``'s 2-stage, and the same
``2(P-1)/P`` bytes on the wire. The only difference is who moves them: here the
copy engines do, so the CUs are free for compute during the transfers. That is
the property the GEMM fusion in step 3 is after -- raw bandwidth is not expected
to beat LSA.

Three kernels rather than one, because both transfers need a *device-wide*
ordering point (every block must see the landed data), and a kernel boundary is
the only one that is free and graph-capturable:

    1. scatter  lane p pushes my rows of peer p's slice into p's recv slot,
                drains queue p, then bumps p's `start[0][rank]` flag
    2. reduce   fp32-sum my own slice plus the P-1 landed slices into
                `output + rank*slice`
    3. gather   lane p pushes my reduced slice into peer p's output at the same
                offset, drains, then bumps p's `end[0][rank]` flag

Rank-to-rank arrival is signalled over LSA, not SDMA, because FlyDSL's ``Sdma``
exposes no ``wait_signal`` and its ``put`` wrapper hard-codes ``remoteSignal =
false`` (``src/cco/device/cco_device_wrapper.cpp:140``), so a peer cannot observe
an SDMA signal at all. This is the ``opus_sdma_a2a_quiet_notify_kernel`` pattern
from gcnasm: no per-PUT signal, ``quiet_queue`` on the sender, then an LSA atomic
into the peer's flag. The flags, their monotonic epoch and the spin loop are all
reused verbatim from ``kernels_lsa`` -- only row 0 of the signal array is used,
since the pushes are issued by one warp.

Transfer sizing follows the copy engine's one real lever: bytes per op. Each peer
gets exactly one ``put`` of ``slice_bytes``, never split across queues -- one peer
is one xGMI link, so splitting only pays the ~2us per-packet cost again. At
[4096, 7168] bf16 a slice is 7.3MB (~59 GB/s territory); at [64, 7168] it is
114KB, below the ~256KB knee, so decode sizes are expected to lose to LSA.
cco's own chunking is not a factor: ``CCO_SDMA_MAX_COPY_BYTES`` is 1GB, so every
slice we push is a single packet.

Measured on 8x MI355X, [M, 7168] bf16, against the LSA kernel (full table in
``bench_ar.py``): within 5% of LSA for M >= 2048, and faster than aiter at
M = 8192. What is left is mostly a fixed ~40us floor -- two transfer phases times
the engine's ~6us dispatch -- so decode sizes still lose by ~1.5x, as expected
for 114KB slices.

Getting there needed one non-obvious thing: the reduce kernel must **not** share
the LSA all-reduce's grid. Its loads are local HBM, not xGMI, so the cap that
throttles outstanding xGMI requests starves it instead -- 24 blocks left it at
1.11 TB/s on an ~8 TB/s part. Sized independently it runs at 4.9 TB/s, worth 48us
at M=4096 (342 -> 294) and turning a 1.20x deficit against LSA into 1.03x. See
``SDMA_REDUCE_BLOCK_CAP``.

The other reason this backend exists is that its transfers occupy one warp of one
block instead of the whole grid, which is what makes an in-GEMM epilogue possible
in step 3.
"""

from __future__ import annotations

import os
import hashlib


import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import gpu as fgpu
from flydsl.expr.typing import Int64

import mori.cco.device.flydsl as cco
from mori.cco.device.flydsl import _bindings as raw_cco

from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm_d
from flydsl._mlir.dialects import scf

from ._compat import (
    CM_CACHED,
    CM_SC0_SC1,
    CM_SC1,
    atomic_add_u32,
    atomic_store_u32,
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
    i32_type,
    local_load_u32,
    local_store_u32,
    signal_load_u32,
    signal_ptr,
    signal_store_u32,
    wave_uniform_i64,
)
from .kernels_lsa import _spin_until
from ._gemm_a8w8_8wave import wait_barrier
from .layout import MAX_WORLD, PACK_BYTES, PIPE_TICKETS, pipe_counter_slots
from .kernels_fused import _acquire_peer_lock

#: e4m3's largest finite magnitude. ``scale = amax / FP8_E4M3_MAX`` puts a row's
#: biggest element exactly at the top of the range.
FP8_E4M3_MAX = 448.0

#: Grid for the LSA pull gather. See the sweep at its use site; it is
#: deliberately not LSA_BLOCK_CAP.
PULL_BLOCKS = 64


#: Wave width, and the width of the amax butterfly below (2**6).
WAVE = 64
WAVE_LOG2 = 6

#: Elements one lane converts per chunk. 16, so that the *fp8* side is a full
#: 16B access (one dwordx4) rather than 8B: at 8 the dequantise read was half
#: width while its bf16 write was full width, and the kernel ran at 3.4 TB/s
#: against roughly 8 TB/s of HBM. The bf16 side is then 32B, issued as two
#: dwordx4. Both stay contiguous across the wave.
#:
#: The conversion helpers still work 8 at a time -- that is the width of
#: `v_cvt_pk_fp8_f32`'s natural grouping here -- so a chunk is two of them.
CHUNK_ELEMS = 16
CVT_ELEMS = 8


def _raw_value(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _bpermute_f32(value, src_lane):
    """``ds_bpermute`` on an f32, through its i32 bit pattern. Byte-addressed."""
    i32 = ir.IntegerType.get_signless(32)
    raw = fx.rocdl.ds_bpermute(
        i32,
        _raw_value(fx.Int32(src_lane) * fx.Int32(4)),
        _raw_value(value.bitcast(fx.Int32)),
    )
    return fx.Int32(raw).bitcast(fx.Float32)


def _pack8_fp8(v8):
    """Eight scaled f32 -> eight e4m3 bytes, as a ``vector<2xi32>``.

    ``v_cvt_pk_fp8_f32`` rather than the one-shot ``pk8`` form: the latter is
    gfx1250, and this has to run on gfx950. Four instructions instead of one,
    which is nothing in a kernel this memory-bound. Note that
    ``arith.truncf`` to fp8 is *not* an option -- it has no LLVM lowering and
    fails in the translation pass, not at trace time.

    ``old`` threads the two halves of a dword through one register: word_sel=0
    writes the low 16 bits, word_sel=1 the high.
    """
    i32 = ir.IntegerType.get_signless(32)
    poison = fx.Int32(0)
    words = []
    for half in range_constexpr(2):
        acc = _raw_value(poison)
        for pair in range_constexpr(2):
            i = half * 4 + pair * 2
            acc = fx.rocdl.cvt_pk_fp8_f32(
                i32,
                _raw_value(v8[i]),
                _raw_value(v8[i + 1]),
                acc,
                pair == 1,
            )
        words.append(fx.Int32(acc))
    return fx.Vector.from_elements(words, fx.Int32)


def _unpack8_fp8(v2i32):
    """Eight e4m3 bytes in a ``vector<2xi32>`` -> eight f32. The inverse."""
    f32x2 = ir.VectorType.get([2], ir.F32Type.get())
    out = []
    for half in range_constexpr(2):
        word = _raw_value(v2i32[half])
        for sel in range_constexpr(2):
            pair = fx.Vector(fx.rocdl.cvt_pk_f32_fp8(f32x2, word, sel == 1))
            out.append(pair[0])
            out.append(pair[1])
    return out


def _wave_amax(value, lane):
    """Max of ``value`` over the wave, as a butterfly -- no LDS, no barrier.

    Every lane ends with the same result, which is what lets each of them scale
    its own chunk without a second broadcast.
    """
    acc = value
    for k in range_constexpr(WAVE_LOG2):
        acc = acc.maximumf(_bpermute_f32(acc, lane ^ fx.Int32(1 << k)))
    return acc


#: The push warp. One lane per peer, each on its own queue, so the lanes post in
#: parallel (cco's ccoSdmaThreadIndependent shape). 64 is the wave size; only the
#: first `world_size` lanes do anything.
PUSH_THREADS = 64


#: How long reduce_pipe's block 0 sees its peers' signals stand still before it
#: kicks one of this rank's own queues, and then between kicks:
#: CCO_SDMA_KICK_TICKS, 1 ms of the 100 MHz steady counter, the drain's
#: threshold (``ccoSdmaDrainQueue``).
PIPE_KICK_TICKS = 100_000


def _steady_clock():
    """The 100 MHz steady counter (``s_memrealtime`` on gfx9), as the drain reads it."""
    i64 = ir.IntegerType.get_signless(64)
    return fx.Int64(_llvm_d.call_intrinsic(i64, "llvm.readsteadycounter", [], [], []))


def _spin_reach(rsrcs, flags, *, kick, kicker, kick_ticks):
    """Block until the u32 at every ``rsrcs[i]`` has reached ``flags[i]``.

    For the pipe's signal totals, which run on: compared as
    ``(int32)(cur - flag) < 0``, so it holds across the wrap at 2^32, where a
    plain unsigned ``cur < flag`` passes at once while ``flag`` has wrapped and
    ``cur`` has not, or waits for good once ``cur`` has wrapped past it.
    ``>=`` rather than ``==`` so an increment can never be missed. One loop polls
    them all, so it has one place to kick from.

    Where ``kicker`` holds, once none of the values has moved for
    ``kick_ticks``, and every ``kick_ticks`` after that, ``kick(nth)`` emits the
    kick (``nth`` counts them from 0), as ``ccoSdmaDrainQueue`` re-rings a queue
    that stops draining. Values already there read no clock; each poll after
    that reads it once.
    """
    if not rsrcs:
        return
    i32, i64 = i32_type(), ir.IntegerType.get_signless(64)
    # Carried: the values' sum at the last poll, when it last moved (0 before
    # the first poll, which starts the clock) and the kicks so far.
    loop = scf.WhileOp(
        [i32, i32, i64, i32],
        [fx.Int32(0).ir_value(), fx.Int64(0).ir_value(), fx.Int32(0).ir_value()],
    )
    cond = ir.Block.create_at_start(loop.before, [i32, i64, i32])
    body = ir.Block.create_at_start(loop.after, [i32, i32, i64, i32])
    with ir.InsertionPoint(cond):
        behind, total = None, None
        for rsrc, flag in zip(rsrcs, flags):
            cur = fx.Int32(signal_load_u32(rsrc))
            late = (cur - fx.Int32(flag)) < fx.Int32(0)
            behind = late if behind is None else behind | late
            total = cur if total is None else total + cur
        scf.ConditionOp(behind.ir_value(), [total.ir_value(), *list(cond.arguments)])
    with ir.InsertionPoint(body):
        total, seen = fx.Int32(body.arguments[0]), fx.Int32(body.arguments[1])
        since, nth = fx.Int64(body.arguments[2]), fx.Int32(body.arguments[3])
        now = _steady_clock()
        moved = (total != seen) | (since == fx.Int64(0))
        since = moved.select(now, since)
        stalled = ((now - since) > fx.Int64(kick_ticks)) & kicker
        kick_if = scf.IfOp(stalled.ir_value())
        with ir.InsertionPoint(kick_if.then_block):
            kick(nth)
            scf.YieldOp([])
        since = stalled.select(now, since)
        nth = stalled.select(nth + fx.Int32(1), nth)
        scf.YieldOp([total.ir_value(), since.ir_value(), nth.ir_value()])


def build_sdma_phases(
    cfg,
    rank: int,
    *,
    queues: int = 8,
    signal: bool = False,
    reduce_blocks=None,
    reduce_self_from_recv: bool = False,
    recv_uncached: bool = False,
    fuse_quantize: bool = False,
    fuse_reduce_push: bool = False,
    publish: str = "writethrough",
    pipe_groups: int = 0,
    pipe_kick_ticks: int = PIPE_KICK_TICKS,
):
    """Compile the phases separately, so the fused GEMM can reuse the tail.

    Returns ``{"scatter", "drain", "reduce", "gather"}``, each a launcher taking
    ``(dev_comm, win, stream=...)``. ``scatter`` pushes *and* drains; ``drain``
    only drains and barriers, and exists for the fused path, where the pushes
    were already issued from inside the GEMM epilogue. The sequences to run
    them in ride along under ``order``/``fused_order`` (all-reduce) and
    ``rs_order``/``fused_rs_order`` (reduce-scatter only).

    ``queues`` must match ``reqs.sdma_queue_count``. Queue ids are taken modulo
    it, and the hardware queues are per **(source, destination) pair**, so even
    ``queues=1`` still gives every peer its own queue -- which is all this
    pipeline needs, since one destination is one xGMI link and cco's rule is
    about concurrently-issuing *warps* per queue, of which there is one.

    Prefer ``queues=1`` when sharing the process with something else. With
    ``queues=world_size`` a rank creates ``world_size`` hardware queues per peer
    and touches exactly one of them: 56 queues to use 7. Standalone that is
    merely wasteful, but inside a server that already holds SDMA engines for its
    own copies, ``hsaKmtCreateQueueExt`` starts failing
    (``anvil.cpp:237``).

    ``signal`` selects ``put``'s trailing local ATOMIC. It is off by default:
    ``quiet``/``quietQueue`` drain the queue's read pointer and are documented as
    "independent of the signals" (``include/mori/cco/cco.hpp:1707``), and nothing
    here polls a signal, so the packet would be pure overhead. Exposed because
    FlyDSL's own ``Sdma._xfer`` docstring claims the opposite -- that a no-signal
    put "cannot be drained by quiet" -- and that claim is worth being able to
    disprove by measurement rather than by reading.

    ``pipe_kick_ticks`` is how long ``reduce_pipe`` waits on a signal that does
    not move before it rings this rank's queues again (``PIPE_KICK_TICKS``); a
    test sets 0 to ring one on every poll that finds nothing has moved.
    """
    cfg.validate()
    ws = cfg.world_size
    specialization = hashlib.sha256(
        repr(
            (
                cfg,
                rank,
                queues,
                signal,
                reduce_blocks,
                reduce_self_from_recv,
                recv_uncached,
                fuse_quantize,
                fuse_reduce_push,
                publish,
                pipe_groups,
                pipe_kick_ticks,
            )
        ).encode()
    ).hexdigest()[:16]
    if cfg.recv_slots < ws:
        raise ValueError(
            f"SDMA needs a landing slot per peer: build the ArConfig with "
            f"recv_slots={ws} (got {cfg.recv_slots})"
        )
    if queues < 1:
        raise ValueError(f"queues must be >= 1, got {queues}")
    if pipe_groups and (cfg.fp8_gather or cfg.fp8_scatter or fuse_reduce_push):
        raise ValueError(
            "pipe_groups is for the BF16 wire, and replaces fuse_reduce_push"
        )
    if pipe_groups and (pipe_groups > PIPE_TICKETS or cfg.packs_per_rank % pipe_groups):
        raise ValueError(
            f"pipe_groups={pipe_groups} must be <= {PIPE_TICKETS} and divide the "
            f"slice's packs"
        )
    if pipe_groups and cfg.gather_bands < pipe_counter_slots(ws):
        # The group tickets and the posted counts live in the gather's band
        # counters (pg_ctr_off below), as compile_fused_gemm_scatter checks too.
        raise ValueError(
            "pipe_groups keeps its counters in the gather's band counters: "
            f"gather_bands must be >= {pipe_counter_slots(ws)} at world_size {ws}, "
            f"got {cfg.gather_bands}"
        )
    if cfg.fp8_scatter and (fuse_quantize or fuse_reduce_push):
        # These fused reducers still consume BF16 receive data. FP8 decoding
        # and scale application are implemented in the separate reduce only.
        raise NotImplementedError("FP8 scatter requires the separate reduce")

    threads = cfg.threads
    # The reduce is a *local HBM* kernel, so it must not inherit the grid the LSA
    # all-reduce uses. LSA_BLOCK_CAP is small on purpose -- it caps the number of
    # outstanding xGMI requests -- but here every load is local, and 24x512
    # threads x 8 packs is only 1.6MB in flight, about a fifth of what it takes to
    # cover HBM latency. Sized independently, and swept by bench_ar.py.
    red_blocks = reduce_blocks if reduce_blocks else cfg.reduce_blocks
    red_stride = red_blocks * threads
    elem_dtype = fx.BFloat16 if cfg.elem_bytes == 2 else fx.Float32
    part = cfg.packs_per_rank
    slice_bytes = cfg.slice_bytes

    start_off, end_off, flag_off = cfg.start_off, cfg.end_off, cfg.flag_off
    lock_off = cfg.lock_off
    in_off, out_off = cfg.input_off, cfg.output_off
    # Constant-folded because `rank` is a Python int: the slice I own, and the
    # slot I occupy in every peer's recv region.
    my_slice_off = rank * slice_bytes
    my_recv_slot = cfg.recv_slot_off(rank)

    I32_PER_PACK = 4  # a 16B pack always moves as 4 x i32, whatever the payload

    def _next_flag(w, bid):
        """``_flag[block] + 1`` -- monotonic, never reset (graph-replay safe)."""
        base = fx.Int64(w.lsa_ptr(rank, flag_off)) + fx.Int64(bid) * fx.Int64(4)
        rsrc = signal_ptr(base)
        return fx.Int32(local_load_u32(rsrc)) + fx.Int32(1), rsrc

    def _publish(w, arr_off, flag, tid):
        """Store ``flag`` in this rank's slot of peer ``tid``'s row 0 at ``arr_off``.

        A closure, like ``_signal_and_wait``, rather than inline in the kernel's
        ``if``: a ``CachedWindow`` is three MLIR values, and FlyDSL's scf.if
        state capture raises ``Cannot extract IR values from CachedWindow``.
        """
        peer_arr = fx.Int64(w.lsa_ptr(tid, arr_off))
        signal_store_u32(signal_ptr(peer_arr + fx.Int64(rank * 4)), flag)

    def _signal_and_wait(w, arr_off, flag, tid):
        """Row-0 barrier: publish to peer ``tid``, then wait on ``tid``'s slot."""
        _publish(w, arr_off, flag, tid)
        self_arr = fx.Int64(w.lsa_ptr(rank, arr_off))
        _spin_until(signal_ptr(self_arr + fx.Int64(tid) * fx.Int64(4)), flag)

    def _push_kernel(
        arr_off,
        dst_off_of_peer=None,
        src_off_expr=None,
        nbytes=None,
        extra=None,
        refresh_off=None,
    ):
        """A push phase: one put per peer, drain, then the cross-rank barrier.

        ``dst_off_of_peer`` is a constant byte offset *in the destination's*
        window; ``src_off_expr(tid)`` builds the offset in mine, which may depend
        on which peer the lane is serving. Passing neither emits a drain-only
        kernel -- the pushes are assumed already issued elsewhere.

        ``extra`` is an optional second ``(dst_off, src_off_expr, nbytes)`` put on
        the same queue, for the fp8 wire's scales. It rides the same queue rather
        than its own so it cannot overtake the payload, and it is ~8 KiB against
        14 MiB -- about 2us of packet cost, against the ~210us the halved payload
        saves.

        ``refresh_off`` is a second barrier row the kernel brings up to its flag
        after the barrier, without waiting on it: ``pipe_drain``'s start row,
        which nothing else in a pipelined call writes.
        """
        pushes = dst_off_of_peer is not None
        put_bytes = slice_bytes if nbytes is None else nbytes
        refresh = "" if refresh_off is None else f"_r{refresh_off}"

        @flyc.kernel(
            name=f"mori_sdma_push_{specialization}_{arr_off}_{int(pushes)}_b{put_bytes}_s{int(extra is not None)}{refresh}",
            known_block_size=[PUSH_THREADS, 1, 1],
        )
        def push(dev_comm: Int64, win: Int64):
            tid = fx.thread_idx.x
            w = cco.CachedWindow(win)
            sdma = cco.DevComm(dev_comm).sdma()

            flag, flag_rsrc = _next_flag(w, 0)
            if tid < ws:
                if tid != rank:
                    if const_expr(pushes):
                        # Lane `tid` owns peer `tid` and queue `tid`: distinct
                        # queues per lane, so the posts do not serialise on one
                        # commit chain.
                        sdma.put(
                            tid,
                            win,
                            (
                                dst_off_of_peer(tid)
                                if callable(dst_off_of_peer)
                                else fx.Int64(dst_off_of_peer)
                            ),
                            win,
                            src_off_expr(tid),
                            fx.Int64(put_bytes),
                            tid % fx.Int32(queues),
                            coop=cco.CoopScope.THREAD,
                            signal=signal,
                        )
                        if const_expr(extra is not None):
                            sdma.put(
                                tid,
                                win,
                                fx.Int64(extra[0]),
                                win,
                                extra[1](tid),
                                fx.Int64(extra[2]),
                                tid % fx.Int32(queues),
                                coop=cco.CoopScope.THREAD,
                                signal=signal,
                            )
                    sdma.quiet_queue(tid, tid % fx.Int32(queues))
                # Release before publishing arrival. The bytes were moved by the
                # copy engine rather than by this CU, so there is nothing of ours
                # to flush; the fence is here to keep the flag store from being
                # hoisted above the drain, which is the one ordering the receiver
                # depends on.
                raw_cco.cco_system_fence(fx.Int32(0))
                _signal_and_wait(w, arr_off, flag, tid)
                if const_expr(refresh_off is not None):
                    # The same store on the other row, and no wait on it.
                    # Without it a row that only the default sequence's drain
                    # writes could fall 2^31 behind over pipelined calls, and
                    # that drain's signed wait would pass at once. Every rank
                    # moves _flag[0] the same way per call, so a peer a call
                    # ahead waits there for a higher flag than this one; and the
                    # wait above saw `tid`'s end-row store, so `tid` is in this
                    # call's pipe_drain, past every earlier wait on the row.
                    _publish(w, refresh_off, flag, tid)
            fgpu.barrier()
            if tid == 0:
                local_store_u32(flag_rsrc, flag)

        return push

    # Scatter. Peer p owns slice p, so what p needs from me is *p's* slice range
    # of my input -- the source offset moves with the lane. It lands in the slot p
    # reserves for me, which is at the same byte offset in every rank's window.
    scatter_dst = my_recv_slot
    if getattr(cfg, "compact_recv", False):

        def scatter_dst(peer):
            return fx.Int64(cfg.recv_off) + fx.Int64(
                (fx.Int32(rank) < peer).select(fx.Int32(rank), fx.Int32(rank - 1))
            ) * fx.Int64(cfg._cap.scatter_slice_bytes)

    scatter = _push_kernel(
        start_off,
        dst_off_of_peer=scatter_dst,
        src_off_expr=lambda tid: fx.Int64(in_off)
        + fx.Int64(tid) * fx.Int64(cfg.scatter_slice_bytes),
        nbytes=cfg.scatter_slice_bytes,
        # The split scatter (also used by the public self-test) must carry
        # the same payload/scales as the fused epilogue. Source slices follow
        # this call's M; only receive-slot bases use the window capacity.
        extra=(
            (
                cfg.recv_scale_slot_off(rank),
                lambda tid: fx.Int64(cfg.input_scale_off)
                + fx.Int64(tid) * fx.Int64(cfg.scatter_scale_slice_bytes),
                cfg.scatter_scale_slice_bytes,
            )
            if cfg.fp8_scatter
            else None
        ),
    )

    @flyc.kernel(
        name=f"mori_sdma_reduce_{specialization}", known_block_size=[threads, 1, 1]
    )
    def sdma_reduce(dev_comm: Int64, win: Int64):
        """Sum my own slice plus the P-1 landed slices into my part of output.

        Peer order is ``(rank + j) % ws`` to match ``kernels_lsa``'s 2-stage, so
        the two backends are bitwise identical and the test can assert
        ``rel_l2 == 0`` rather than a tolerance.
        """
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        w = cco.CachedWindow(win)

        # j=0 is my own contribution. Normally it is still sitting in my input
        # region; with the Direct-LSA fused GEMM the epilogue wrote it into my own
        # recv slot instead, along with everyone else's.
        self_off = (
            cfg.recv_slot_off(rank) if reduce_self_from_recv else in_off + my_slice_off
        )
        if const_expr(cfg.fp8_scatter):
            self_off = in_off + rank * cfg.scatter_slice_bytes
        srcs = [
            create_buffer_resource_from_addr(
                wave_uniform_i64(w.lsa_ptr(rank, self_off))
            )
        ] + [
            create_buffer_resource_from_addr(
                wave_uniform_i64(w.lsa_ptr(rank, cfg.recv_slot_off((rank + j) % ws)))
            )
            for j in range(1, ws)
        ]
        out = create_buffer_resource_from_addr(
            wave_uniform_i64(w.lsa_ptr(rank, out_off + my_slice_off))
        )
        scale_srcs = None
        if const_expr(cfg.fp8_scatter):
            scale_srcs = [
                create_buffer_resource_from_addr(
                    wave_uniform_i64(
                        w.lsa_ptr(
                            rank,
                            cfg.input_scale_off + rank * cfg.scatter_scale_slice_bytes,
                        )
                    )
                )
            ] + [
                create_buffer_resource_from_addr(
                    wave_uniform_i64(
                        w.lsa_ptr(rank, cfg.recv_scale_slot_off((rank + j) % ws))
                    )
                )
                for j in range(1, ws)
            ]
        gtid = bid * threads + tid
        for pk in range(gtid, part, red_stride):
            i32_off = pk * I32_PER_PACK
            acc = None
            for j in range_constexpr(ws):
                # recv is filled by a *peer*. When the copy engine wrote it the
                # lines are coherent, but when a peer's CUs stored into it over
                # xGMI our own L2 is never invalidated, so a cached load here can
                # return the previous iteration's bytes. SC1 skips L2 for those.
                if const_expr(cfg.fp8_scatter):
                    raw = fx.Vector(
                        buffer_load(srcs[j], pk * 2, vec_width=2, dtype=i32_type())
                    )
                    scale = fx.Float32(
                        buffer_load(
                            scale_srcs[j],
                            pk * 8 // cfg.scatter_scale_n,
                            vec_width=1,
                            dtype=fx.Float32,
                        )
                    )
                    v = fx.Vector.from_elements(
                        [x * scale for x in _unpack8_fp8(raw)], fx.Float32
                    )
                else:
                    raw = fx.Vector(
                        buffer_load(
                            srcs[j],
                            i32_off,
                            vec_width=4,
                            dtype=i32_type(),
                            cache_modifier=CM_SC1 if recv_uncached else CM_CACHED,
                        )
                    )
                    v = (
                        raw.bitcast(fx.Float32)
                        if elem_dtype is fx.Float32
                        else raw.bitcast(elem_dtype).to(fx.Float32)
                    )
                acc = v if acc is None else acc + v
            packed = (
                acc.bitcast(fx.Int32)
                if elem_dtype is fx.Float32
                else acc.to(elem_dtype).bitcast(fx.Int32)
            )
            buffer_store(packed, out, i32_off, cache_modifier=CM_CACHED)

    # --- reduce with the gather's puts fired from inside it -------------------
    #
    # The gather push sends *my own* reduced slice, so unlike the pull it has no
    # cross-rank dependency: nothing outside this rank has to happen before the
    # bytes can leave. That makes it the same shape as the GEMM's fused scatter
    # -- produce a contiguous range, elect one block, hand it to a copy engine --
    # and it reuses that machinery: the submit lock and a counter the band's last
    # block puts back to zero.
    #
    # The traversal is band-major rather than flat grid-strided, and that is the
    # whole trick. Under a flat stride every block touches every band, so no
    # band's counter fills until the kernel is nearly done and there is nothing
    # to publish early. Sweeping band by band keeps the *inner* map -- and so the
    # coalescing -- exactly as it was, and only reorders which region the grid
    # covers first.
    #
    # Cost of election is one atomic per (block, band), i.e. red_blocks *
    # gather_bands per launch, plus one per band for the reset. Counting per pack
    # instead would be ~1.8M atomics.

    if fuse_reduce_push:
        if publish not in ("fence", "writethrough"):
            raise ValueError(f"publish must be fence or writethrough, got {publish!r}")
        if cfg.fp8_gather:
            raise ValueError(
                "fuse_reduce_push is for the bf16 gather. The fp8 gather either "
                "pushes from `gout` after a separate quantise, or is an LSA pull "
                "reading peers -- neither is this shape."
            )
        if part % cfg.gather_bands:
            raise ValueError(
                f"gather_bands={cfg.gather_bands} must divide the {part} packs "
                f"per rank"
            )
        packs_per_band = part // cfg.gather_bands
        band_bytes = packs_per_band * PACK_BYTES
        gather_counter_off = cfg.gather_counter_off

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def sdma_reduce_push(dev_comm: Int64, win: Int64):
        """`sdma_reduce`, publishing each band to the copy engines as it lands.

        Identical arithmetic and identical output to `sdma_reduce`; the only
        difference is when the bytes start moving. The following `gather` phase
        becomes drain-only.

        **Off by default: it reaches parity, not a win.** At [16384, 7168]
        K=2048 on 8 ranks, whole fused layer, against 1148.7us unfused:

            bands              1       4       8      16      32
            publish=wt    1162.1  1157.2  1160.3  1190.1  1323.5
            publish=fence 1227.3  1380.1  1630.3  2137.2  3026.7

        The interesting part is the gap between those two rows, because it is
        not what it first looks like.

        Handing a range to a copy engine needs a release: the engine reads over
        the fabric, not through a CU's cache, so `s_waitcnt vmcnt(0)` alone is
        not enough -- that only retires the stores as far as *this XCD's* L2.
        But there are two ways to pay for it:

          publish="fence"        leave the bytes in L2 and release to system
                                 scope afterwards. That is L2 writeback work
                                 charged once per block per band -- 256 x bands
                                 of it, ~61us per band, and the reduce is only
                                 42us in total, so it can never be repaid.
          publish="writethrough" store with sc0+sc1 so the bytes never stop in
                                 L1 or L2, and the waitcnt above *is* the
                                 release.

        Write-through is free here, measured on its own: applying that store
        policy to the plain unfused reduce moves it 1153.4 -> 1148.7us, i.e.
        nothing. This output is written once and nothing local reads it again
        before the gather, so holding it in L2 was buying nothing.

        What is left after that fix is small on both sides and nearly cancels.
        At bands=1 the publish happens only after the whole slice is done, so it
        carries the mechanism's cost with none of its benefit: 1162.1 against
        1148.7, about 13us for the per-band 256-block `wait_barrier`, the
        counter atomic and the elected block's locked puts. Going to 4 bands
        buys back about 5us of overlap and then the sync cost takes over again.

        Dropping the release entirely is not an option even though it briefly
        looks like one: with cached stores and no fence the kernel reaches
        1157.9us, but at 32 bands it produced relL2 1.8e-2 against the 2.35e-3
        floor, differing per rank. The same 32 bands are exact under either
        correct publish mode, which is what rules out an indexing bug.

        Why the GEMM's fused scatter wins where this does not: there the
        publish is amortised against a 437us transfer hidden behind a
        compute-bound GEMM, here against 42us of bandwidth-saturated reduce.
        The mechanism pays when what is hidden is much larger than the cost of
        publishing it.
        """
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        w = cco.CachedWindow(win)
        sdma = cco.DevComm(dev_comm).sdma()

        self_off = (
            cfg.recv_slot_off(rank) if reduce_self_from_recv else in_off + my_slice_off
        )
        srcs = [
            create_buffer_resource_from_addr(
                wave_uniform_i64(w.lsa_ptr(rank, self_off))
            )
        ] + [
            create_buffer_resource_from_addr(
                wave_uniform_i64(w.lsa_ptr(rank, cfg.recv_slot_off((rank + j) % ws)))
            )
            for j in range(1, ws)
        ]
        out = create_buffer_resource_from_addr(
            wave_uniform_i64(w.lsa_ptr(rank, out_off + my_slice_off))
        )

        # Hoisted above the band loop, and out of the `if tid == 0` below: both
        # are rank-local at a constant offset, so they are invariant across bands
        # and identical on every thread. It also keeps the window out of the if's
        # captured state, which FlyDSL requires to be single MLIR values.
        ctr_base = fx.Int64(w.lsa_ptr(rank, gather_counter_off))
        lock_base = fx.Int64(w.lsa_ptr(rank, lock_off))

        gtid = bid * threads + tid
        for band in range_constexpr(cfg.gather_bands):
            base = band * packs_per_band
            for pk in range(gtid + base, base + packs_per_band, red_stride):
                i32_off = pk * I32_PER_PACK
                acc = None
                for j in range_constexpr(ws):
                    raw = fx.Vector(
                        buffer_load(
                            srcs[j],
                            i32_off,
                            vec_width=4,
                            dtype=i32_type(),
                            cache_modifier=CM_SC1 if recv_uncached else CM_CACHED,
                        )
                    )
                    v = (
                        raw.bitcast(fx.Float32)
                        if elem_dtype is fx.Float32
                        else raw.bitcast(elem_dtype).to(fx.Float32)
                    )
                    acc = v if acc is None else acc + v
                packed = (
                    acc.bitcast(fx.Int32)
                    if elem_dtype is fx.Float32
                    else acc.to(elem_dtype).bitcast(fx.Int32)
                )
                buffer_store(
                    packed,
                    out,
                    i32_off,
                    cache_modifier=(
                        CM_SC0_SC1 if publish == "writethrough" else CM_CACHED
                    ),
                )

            # `wait_barrier(0)` is s_waitcnt vmcnt(0) + s_barrier: it retires
            # this block's stores, where a bare s_barrier would only prove they
            # were issued. But "retired" means reached the coherence point the
            # store's own cache policy targets, and for an ordinary cached store
            # that is just *this XCD's* L2 -- which a copy engine, reading over
            # the fabric rather than through a CU's cache, cannot see.
            #
            # Two ways to close that gap, and they cost very differently:
            #
            #   "fence"        leave the bytes in L2 and release to system scope
            #                  afterwards. That is L2 writeback work, and it is
            #                  charged once per block per band.
            #   "writethrough" store with sc0+sc1 so they never stop in L1 or L2,
            #                  and the waitcnt above is then the whole release.
            #
            # Writethrough should be the right shape here: this output is
            # written once and nothing local reads it again before the gather,
            # so holding it in L2 buys nothing to begin with.
            wait_barrier(0)
            if const_expr(publish == "fence"):
                raw_cco.cco_system_fence(fx.Int32(0))
            if tid == fx.Int32(0):
                ctr = signal_ptr(ctr_base + fx.Int64(band) * fx.Int64(4))
                seq = fx.Int32(atomic_add_u32(ctr, 1)) + fx.Int32(1)
                # The last block of this band puts the ticket back to zero, so
                # every launch -- a graph replay too -- starts from zero and the
                # count never wraps (a modulo test on a count left to run on
                # elects the wrong block once it does).
                if seq == fx.Int32(red_blocks):
                    atomic_add_u32(ctr, -red_blocks)
                    for j in range_constexpr(1, ws):
                        dest = (rank + j) % ws
                        # Two bands can be elected at nearly the same moment and
                        # would then post to the same per-destination queue.
                        lock = signal_ptr(lock_base + fx.Int64(dest) * fx.Int64(4))
                        _acquire_peer_lock(lock)
                        sdma.put(
                            dest,
                            win,
                            fx.Int64(out_off + my_slice_off + band * band_bytes),
                            win,
                            fx.Int64(out_off + my_slice_off + band * band_bytes),
                            fx.Int64(band_bytes),
                            dest % fx.Int32(queues),
                            coop=cco.CoopScope.THREAD,
                            signal=signal,
                        )
                        atomic_store_u32(lock, 0)

    # --- fp8 wire: the two conversions that bracket the gather ---------------
    #
    # quantise runs after the reduce on my own slice; dequantise runs after the
    # gather on everybody else's. My own rows never travel, so they stay the
    # exact bf16 the reduce produced -- only the 7/8 that cross a link are
    # rounded, and each of them exactly once.

    QUANT_WAVES = 4  # waves per block; one wave owns one row
    QUANT_THREADS = QUANT_WAVES * WAVE

    if cfg.fp8_gather:
        if cfg.n % (CHUNK_ELEMS * WAVE):
            raise ValueError(
                f"the fp8 wire gives one wave one row and converts "
                f"{CHUNK_ELEMS} elements per lane per chunk, so n={cfg.n} must "
                f"be a multiple of {CHUNK_ELEMS * WAVE}"
            )
        chunks_per_row = cfg.n // (CHUNK_ELEMS * WAVE)
        slice_rows = cfg.slice_rows
        quant_blocks = max(1, min(1024, (slice_rows + QUANT_WAVES - 1) // QUANT_WAVES))
        # The pull gets its own, much smaller grid. These are *xGMI* reads, so
        # the grid throttles outstanding remote requests rather than covering
        # HBM latency -- the opposite of what quantize wants, which is why that
        # one keeps the big grid.
        #
        # Swept at [16384, 7168] on 8 ranks, whole fused layer:
        #
        #     blocks   16     24     32     48     64     80    128    256
        #     us     1261   1091   1006    962    959    963   1018   1138
        #
        # Flat from 48 to 80 and steep either side: 512 blocks (the quantize
        # grid) costs 1184, and 16 costs 1261. Note this is *not*
        # LSA_BLOCK_CAP's 24 -- that cap is for a kernel moving bf16 with no
        # arithmetic, while this one moves half the bytes and dequantises them,
        # so it needs more waves in flight to keep the links fed.
        pull_blocks = max(
            1,
            min(
                int(os.environ.get("MORI_GEMM_AR_PULL_BLOCKS", 0)) or PULL_BLOCKS,
                quant_blocks,
            ),
        )

        def _row_addr_at(w, peer, byte_off):
            return create_buffer_resource_from_addr(
                wave_uniform_i64(w.lsa_ptr(peer, byte_off))
            )

        def _row_addr(w, byte_off):
            return create_buffer_resource_from_addr(
                wave_uniform_i64(w.lsa_ptr(rank, byte_off))
            )

        @flyc.kernel(known_block_size=[QUANT_THREADS, 1, 1])
        def sdma_reduce_quant(dev_comm: Int64, win: Int64):
            """The reduce, with the fp8 narrowing folded in.

            Same arithmetic as `sdma_reduce` followed by `quantize_gather`, and
            the same numbers out -- it quantises from the bf16 it just wrote, so
            the rounding is identical. What it saves is reading that bf16 back
            out of memory, 28 MiB a layer at the model's shape, plus a kernel.

            The per-row amax is why this needs a different thread map from
            `sdma_reduce`: that one is flat and grid-strided, so a row is spread
            over many blocks and no single block can take its maximum. Here a
            wave owns a row, which makes the amax a butterfly (below) and keeps
            every lane's own 112 elements addressable.

            Those 112 are held in registers between the two passes, as bf16
            packed into 56 i32 rather than 112 f32. That is the whole reason
            this fits without LDS: at f32 it would not.

            **This loses, and is off by default.** At [16384, 7168] on 8 ranks,
            whole fused layer with the LSA pull gather:

                split reduce + quantize     957.4us
                fused, row stashed in regs  977.1us
                fused, row re-read          982.0us

            It is not register pressure -- the re-reading variant, which keeps
            no stash at all, is no better. It is the thread map. `sdma_reduce`
            walks packs with a flat grid stride, so a block streams straight
            through all 8 source slices at once; one-wave-per-row confines a
            wave to 14 KiB at a time and scatters the block's footprint across
            the slice. The reduce loses more to that map than folding the
            narrowing in saves by skipping the 28 MiB re-read.

            Kept, off, because the shape of the idea is right and the reason it
            fails is not visible from reading it.
            """
            tid = fx.thread_idx.x
            bid = fx.block_idx.x
            w = cco.CachedWindow(win)
            lane = tid % fx.Int32(WAVE)
            wave = tid // fx.Int32(WAVE)

            self_off = (
                cfg.recv_slot_off(rank)
                if reduce_self_from_recv
                else in_off + my_slice_off
            )
            srcs = [_row_addr(w, self_off)] + [
                _row_addr(w, cfg.recv_slot_off((rank + j) % ws)) for j in range(1, ws)
            ]
            out = _row_addr(w, out_off + my_slice_off)
            gdst = _row_addr(w, cfg.gout_off + rank * cfg.slice_rows * cfg.n)
            gsca = _row_addr(w, cfg.gout_scale_slice_off(rank))

            for row in range(
                bid * QUANT_WAVES + wave, slice_rows, quant_blocks * QUANT_WAVES
            ):
                local = fx.Float32(0.0)
                stash = []
                for c in range_constexpr(chunks_per_row):
                    off = row * cfg.n + (c * WAVE + lane) * CHUNK_ELEMS
                    for h in range_constexpr(2):
                        i32_off = off // 2 + h * 4
                        acc = None
                        for j in range_constexpr(ws):
                            # recv is filled by a peer. A cached load can return
                            # the previous iteration's bytes when the peer's CUs
                            # wrote it, since our L2 is never invalidated by a
                            # remote store; SC1 skips L2 for those.
                            raw = fx.Vector(
                                buffer_load(
                                    srcs[j],
                                    i32_off,
                                    vec_width=4,
                                    dtype=i32_type(),
                                    cache_modifier=(
                                        CM_SC1 if recv_uncached else CM_CACHED
                                    ),
                                )
                            )
                            v = raw.bitcast(fx.BFloat16).to(fx.Float32)
                            acc = v if acc is None else acc + v
                        for e in range_constexpr(CVT_ELEMS):
                            a = acc[e]
                            local = local.maximumf((-a).maximumf(a))
                        packed = acc.to(fx.BFloat16).bitcast(fx.Int32)
                        buffer_store(packed, out, i32_off, cache_modifier=CM_CACHED)
                        stash.append(packed)

                amax = _wave_amax(local, lane)
                is_zero = amax == fx.Float32(0.0)
                scale = is_zero.select(
                    fx.Float32(1.0), amax * fx.Float32(1.0 / FP8_E4M3_MAX)
                )
                inv = is_zero.select(fx.Float32(1.0), fx.Float32(FP8_E4M3_MAX) / amax)
                if lane == fx.Int32(0):
                    buffer_store(scale, gsca, row, cache_modifier=CM_CACHED)

                for c in range_constexpr(chunks_per_row):
                    off = row * cfg.n + (c * WAVE + lane) * CHUNK_ELEMS
                    words = []
                    for h in range_constexpr(2):
                        v = (
                            fx.Vector(stash[c * 2 + h])
                            .bitcast(fx.BFloat16)
                            .to(fx.Float32)
                        )
                        scaled = v * inv
                        q = _pack8_fp8([scaled[e] for e in range_constexpr(CVT_ELEMS)])
                        words += [q[0], q[1]]
                    buffer_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        gdst,
                        off // 4,
                        cache_modifier=CM_CACHED,
                    )

        @flyc.kernel(known_block_size=[QUANT_THREADS, 1, 1])
        def quantize_gather(dev_comm: Int64, win: Int64):
            """My reduced slice, bf16 -> fp8 + one fp32 scale per row.

            Reads `output + my_slice` (what the reduce just wrote) and writes
            `gout + my_slice` plus `gout_scale`. Two passes over the row rather than
            holding it in registers: 112 fp32 per lane would not fit, and the row is
            14 KiB and still in L2 from the reduce.
            """
            tid = fx.thread_idx.x
            bid = fx.block_idx.x
            w = cco.CachedWindow(win)
            lane = tid % fx.Int32(WAVE)
            wave = tid // fx.Int32(WAVE)

            src = _row_addr(w, out_off + my_slice_off)
            dst = _row_addr(w, cfg.gout_off + rank * cfg.slice_rows * cfg.n)
            sca = _row_addr(w, cfg.gout_scale_slice_off(rank))

            for row in range(
                bid * QUANT_WAVES + wave, slice_rows, quant_blocks * QUANT_WAVES
            ):
                # pass 1: this row's amax, over the whole wave
                local = fx.Float32(0.0)
                for c in range_constexpr(chunks_per_row):
                    off = row * cfg.n + (c * WAVE + lane) * CHUNK_ELEMS
                    for h in range_constexpr(2):
                        v = (
                            fx.Vector(
                                buffer_load(
                                    src,
                                    off // 2 + h * 4,
                                    vec_width=4,
                                    dtype=i32_type(),
                                    cache_modifier=CM_CACHED,
                                )
                            )
                            .bitcast(fx.BFloat16)
                            .to(fx.Float32)
                        )
                        for e in range_constexpr(CVT_ELEMS):
                            a = v[e]
                            local = local.maximumf((-a).maximumf(a))
                amax = _wave_amax(local, lane)

                # A row of exact zeros would divide by zero; 1.0 keeps it exact.
                is_zero = amax == fx.Float32(0.0)
                scale = is_zero.select(
                    fx.Float32(1.0), amax * fx.Float32(1.0 / FP8_E4M3_MAX)
                )
                inv = is_zero.select(fx.Float32(1.0), fx.Float32(FP8_E4M3_MAX) / amax)
                if lane == fx.Int32(0):
                    buffer_store(scale, sca, row, cache_modifier=CM_CACHED)

                # pass 2: scale and narrow
                for c in range_constexpr(chunks_per_row):
                    off = row * cfg.n + (c * WAVE + lane) * CHUNK_ELEMS
                    words = []
                    for h in range_constexpr(2):
                        v = (
                            fx.Vector(
                                buffer_load(
                                    src,
                                    off // 2 + h * 4,
                                    vec_width=4,
                                    dtype=i32_type(),
                                    cache_modifier=CM_CACHED,
                                )
                            )
                            .bitcast(fx.BFloat16)
                            .to(fx.Float32)
                        )
                        scaled = v * inv
                        q = _pack8_fp8([scaled[e] for e in range_constexpr(CVT_ELEMS)])
                        words += [q[0], q[1]]
                    # One dwordx4 out, matching the dequantise side.
                    buffer_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        dst,
                        off // 4,
                        cache_modifier=CM_CACHED,
                    )

        @flyc.kernel(known_block_size=[QUANT_THREADS, 1, 1])
        def dequantize_gather(dev_comm: Int64, win: Int64):
            """Every peer's gathered slice, fp8 * scale -> bf16 into `output`.

            Skips my own slice: it was never quantised and is already in `output`.
            """
            tid = fx.thread_idx.x
            bid = fx.block_idx.x
            w = cco.CachedWindow(win)
            lane = tid % fx.Int32(WAVE)
            wave = tid // fx.Int32(WAVE)

            for j in range_constexpr(1, ws):
                peer = (rank + j) % ws
                src = _row_addr(w, cfg.gout_off + peer * cfg.slice_rows * cfg.n)
                sca = _row_addr(w, cfg.gout_scale_slice_off(peer))
                dst = _row_addr(w, out_off + peer * cfg.slice_rows * cfg.n * 2)

                for row in range(
                    bid * QUANT_WAVES + wave, slice_rows, quant_blocks * QUANT_WAVES
                ):
                    # Written by a peer's copy engine. SC1 for the same reason the
                    # reduce uses it on `recv`: our L2 is never invalidated by a
                    # remote store, so a cached load can return stale bytes.
                    scale = fx.Float32(
                        buffer_load(
                            sca,
                            row,
                            vec_width=1,
                            dtype=fx.Float32,
                            cache_modifier=CM_SC1,
                        )
                    )
                    for c in range_constexpr(chunks_per_row):
                        off = row * cfg.n + (c * WAVE + lane) * CHUNK_ELEMS
                        # One dwordx4: 16 fp8. At 8 this was a half-width read
                        # against a full-width write, and the kernel sat at
                        # 3.4 TB/s.
                        packed = fx.Vector(
                            buffer_load(
                                src,
                                off // 4,
                                vec_width=4,
                                dtype=i32_type(),
                                cache_modifier=CM_SC1,
                            )
                        )
                        for h in range_constexpr(2):
                            half = fx.Vector.from_elements(
                                [packed[2 * h], packed[2 * h + 1]], fx.Int32
                            )
                            wide = [e * scale for e in _unpack8_fp8(half)]
                            v = fx.Vector.from_elements(wide, fx.Float32)
                            buffer_store(
                                v.to(fx.BFloat16).bitcast(fx.Int32),
                                dst,
                                off // 2 + h * 4,
                                cache_modifier=CM_CACHED,
                            )

        @flyc.kernel(known_block_size=[QUANT_THREADS, 1, 1])
        def lsa_pull_gather(dev_comm: Int64, win: Int64):
            """Pull every peer's fp8 slice over xGMI and widen it on the way in.

            The alternative to `gather` + `dequantize_gather`. A copy engine has
            no ALU, so an SDMA push can never scale anything and the widening
            has to be a second kernel reading the landed fp8 back out of local
            HBM. A CU pull has the bytes in registers already, so that read --
            98 MiB a layer at the model's shape -- simply does not happen.

            What it costs is CU time during the transfer, which SDMA does not
            spend. Whether that trade pays is a measurement, which is why both
            transports are kept.

            Two things here are load-bearing, and `kernels_lsa.ar_2stage`
            learned both the hard way:

            * the acquire fence. The barrier before this kernel orders, but does
              not invalidate, so without it we can read our own stale L2 lines
              for a peer's gout. Belt and braces with SC1 below, which also
              costs nothing here: peer bytes are read exactly once, so there is
              no reuse for L2 to capture.
            * the loop nesting. Every peer's load is issued before any store, so
              all 7 links stream at once. Draining one peer at a time pins the
              whole gather to a single link -- measured there as ~133us against
              ~660us, and it is invisible in the output.
            """
            tid = fx.thread_idx.x
            bid = fx.block_idx.x
            w = cco.CachedWindow(win)
            lane = tid % fx.Int32(WAVE)
            wave = tid // fx.Int32(WAVE)

            raw_cco.cco_system_fence(fx.Int32(0))

            # Peer p reduced slice p, so slice p is read out of p's own window.
            peers = [(rank + j) % ws for j in range(1, ws)]
            srcs = [
                _row_addr_at(w, p, cfg.gout_off + p * cfg.slice_rows * cfg.n)
                for p in peers
            ]
            scas = [_row_addr_at(w, p, cfg.gout_scale_slice_off(p)) for p in peers]
            # One descriptor for the destination, not one per peer: the slices
            # are contiguous in my own output, so the peer index folds into the
            # offset and 7 SGPR quads stay free.
            out = _row_addr(w, out_off)

            for row in range(
                bid * QUANT_WAVES + wave, slice_rows, pull_blocks * QUANT_WAVES
            ):
                scales = [
                    fx.Float32(
                        buffer_load(
                            scas[i],
                            row,
                            vec_width=1,
                            dtype=fx.Float32,
                            cache_modifier=CM_SC1,
                        )
                    )
                    for i in range_constexpr(ws - 1)
                ]
                for c in range_constexpr(chunks_per_row):
                    off = row * cfg.n + (c * WAVE + lane) * CHUNK_ELEMS
                    vals = [
                        buffer_load(
                            srcs[i],
                            off // 4,
                            vec_width=4,
                            dtype=i32_type(),
                            cache_modifier=CM_SC1,
                        )
                        for i in range_constexpr(ws - 1)
                    ]
                    for i in range_constexpr(ws - 1):
                        packed = fx.Vector(vals[i])
                        base = peers[i] * cfg.slice_rows * cfg.n + off
                        for h in range_constexpr(2):
                            half = fx.Vector.from_elements(
                                [packed[2 * h], packed[2 * h + 1]], fx.Int32
                            )
                            wide = [e * scales[i] for e in _unpack8_fp8(half)]
                            v = fx.Vector.from_elements(wide, fx.Float32)
                            buffer_store(
                                v.to(fx.BFloat16).bitcast(fx.Int32),
                                out,
                                base // 2 + h * 4,
                                cache_modifier=CM_CACHED,
                            )

    # Gather. My reduced slice goes to the same offset in every peer's window.
    # On the bf16 wire that offset is in `output` and there is nothing to stage;
    # on the fp8 wire it is `gout`, which `quantize_gather` filled, and the
    # scales ride along on the same queue.
    if cfg.fp8_gather:
        my_gout_off = cfg.gout_off + rank * cfg.slice_rows * cfg.n
        my_gscale_off = cfg.gout_scale_slice_off(rank)
        gather = _push_kernel(
            end_off,
            dst_off_of_peer=my_gout_off,
            src_off_expr=lambda tid: fx.Int64(my_gout_off),
            nbytes=cfg.gather_slice_bytes,
            extra=(
                my_gscale_off,
                lambda tid: fx.Int64(my_gscale_off),
                cfg.gather_scale_slice_bytes,
            ),
        )
    else:
        gather = _push_kernel(
            end_off,
            dst_off_of_peer=out_off + my_slice_off,
            src_off_expr=lambda tid: fx.Int64(out_off + my_slice_off),
        )

    # --- the reduce and the gather behind the scatter (``pipe_groups``) ------------
    #
    # The fused GEMM (compile_fused_gemm_scatter's ``pipe_groups``) posts each
    # destination's chunks in chunk order and puts a remote signal on every group's
    # last chunk, so signal_slot(src, 0) here counts the groups of my slice that
    # ``src`` has landed. This kernel runs right after the GEMM: for each group it
    # waits for every peer's signal, reduces those rows of my slice (write-through),
    # and the block completing the group posts their gather to every peer on the same
    # queue as the scatter. Each link goes from scatter bytes to gather bytes with no
    # idle gap, no drain kernel and no barrier between the legs. The running signal
    # totals are kept in ``consumed[src]`` (row 1 of the ``start`` array, which the
    # push kernels leave alone) and advanced by the block that completes the last
    # group. Both run on, since the copy engine writes the signal, so the wait
    # compares them as a signed difference (``_spin_reach``); the group tickets go
    # back to zero. The end barrier (quiet, fence, flags) follows as its own kernel.
    #
    # Nothing here drains a queue before it waits, and a remote signal behind a
    # doorbell the engine lost lands only once its queue is rung again (cco.hpp's
    # ``waitSignal``): two ranks whose last scatter doorbells toward each other were
    # both lost would wait on each other for good. So block 0, once its peers'
    # signals have stood still for ``pipe_kick_ticks``, rings this rank's own queues
    # again (``kick_queue``, the drain's kick), one peer's per kick in turn until
    # they move. Each rank kicking all of its own queues also breaks a longer cycle.
    # Block 0 is enough: the signals only grow and every block waits for them in the
    # same order, so while any block waits, block 0 waits too or gets there with
    # nothing left to wait for from another rank.
    if pipe_groups:
        pg_packs = part // pipe_groups
        pg_bytes = pg_packs * PACK_BYTES
        pg_ctr_off = cfg.gather_counter_off
        consumed_off = start_off + 1 * MAX_WORLD * 4

        def _kick_own_queue(sdma, nth):
            # Kick nth goes to peer rank + 1 + nth mod (ws - 1), so successive kicks
            # walk every peer, on the queue its scatter and gather use.
            step = (nth & fx.Int32(0x7FFFFFFF)) % fx.Int32(ws - 1)
            dest = (fx.Int32(rank + 1) + step) % fx.Int32(ws)
            sdma.kick_queue(dest, dest % fx.Int32(queues))

        @flyc.kernel(
            name=f"mori_sdma_reduce_pipe_{specialization}",
            known_block_size=[threads, 1, 1],
        )
        def reduce_pipe(dev_comm: Int64, win: Int64):
            tid = fx.thread_idx.x
            bid = fx.block_idx.x
            w = cco.CachedWindow(win)
            sdma = cco.DevComm(dev_comm).sdma()
            srcs = [
                create_buffer_resource_from_addr(
                    wave_uniform_i64(w.lsa_ptr(rank, in_off + my_slice_off))
                )
            ] + [
                create_buffer_resource_from_addr(
                    wave_uniform_i64(
                        w.lsa_ptr(rank, cfg.recv_slot_off((rank + j) % ws))
                    )
                )
                for j in range(1, ws)
            ]
            out = create_buffer_resource_from_addr(
                wave_uniform_i64(w.lsa_ptr(rank, out_off + my_slice_off))
            )
            ctr_base = fx.Int64(w.lsa_ptr(rank, pg_ctr_off))
            lock_base = fx.Int64(w.lsa_ptr(rank, lock_off))
            cons_base = fx.Int64(w.lsa_ptr(rank, consumed_off))
            # A sender posts to this rank on its queue rank % queues (the scatter's
            # dest % sdma_queues), so its remote signals land in that queue's slot.
            sig_addrs = [
                fx.Int64(
                    sdma.signal_slot(fx.Int32((rank + j) % ws), fx.Int32(rank % queues))
                )
                for j in range(1, ws)
            ]
            cons_ptrs = [
                signal_ptr(cons_base + fx.Int64(((rank + j) % ws) * 4))
                for j in range(1, ws)
            ]
            kicker = bid == fx.Int32(0)
            gtid = bid * threads + tid
            for g in range_constexpr(pipe_groups):
                if tid == fx.Int32(0):
                    _spin_reach(
                        [signal_ptr(sig_addrs[j]) for j in range(ws - 1)],
                        [
                            fx.Int32(local_load_u32(cons_ptrs[j])) + fx.Int32(g + 1)
                            for j in range(ws - 1)
                        ],
                        kick=lambda nth: _kick_own_queue(sdma, nth),
                        kicker=kicker,
                        kick_ticks=pipe_kick_ticks,
                    )
                fgpu.barrier()
                base = g * pg_packs
                for pk in range(gtid + base, base + pg_packs, red_blocks * threads):
                    i32_off = pk * I32_PER_PACK
                    acc = None
                    for j in range_constexpr(ws):
                        raw = fx.Vector(
                            buffer_load(
                                srcs[j],
                                i32_off,
                                vec_width=4,
                                dtype=i32_type(),
                                # landed during this kernel: skip this GPU's L2
                                cache_modifier=CM_CACHED if j == 0 else CM_SC1,
                            )
                        )
                        v = (
                            raw.bitcast(fx.Float32)
                            if elem_dtype is fx.Float32
                            else raw.bitcast(elem_dtype).to(fx.Float32)
                        )
                        acc = v if acc is None else acc + v
                    packed = (
                        acc.bitcast(fx.Int32)
                        if elem_dtype is fx.Float32
                        else acc.to(elem_dtype).bitcast(fx.Int32)
                    )
                    buffer_store(packed, out, i32_off, cache_modifier=CM_SC0_SC1)
                wait_barrier(0)
                if tid == fx.Int32(0):
                    ctr = signal_ptr(ctr_base + fx.Int64(g) * fx.Int64(4))
                    seq = fx.Int32(atomic_add_u32(ctr, 1)) + fx.Int32(1)
                    # The group's last block puts its ticket back to zero, so every
                    # call -- a graph replay too -- starts from zero.
                    if seq == fx.Int32(red_blocks):
                        atomic_add_u32(ctr, -red_blocks)
                        for j in range_constexpr(1, ws):
                            dest = (rank + j) % ws
                            lock = signal_ptr(lock_base + fx.Int64(dest) * fx.Int64(4))
                            _acquire_peer_lock(lock)
                            sdma.put(
                                dest,
                                win,
                                fx.Int64(out_off + my_slice_off + g * pg_bytes),
                                win,
                                fx.Int64(out_off + my_slice_off + g * pg_bytes),
                                fx.Int64(pg_bytes),
                                dest % fx.Int32(queues),
                                coop=cco.CoopScope.THREAD,
                                signal=False,
                            )
                            atomic_store_u32(lock, 0)
                        if const_expr(g == pipe_groups - 1):
                            # Every block read consumed[] before its first group;
                            # advance the totals for the next call.
                            for j in range_constexpr(ws - 1):
                                atomic_add_u32(cons_ptrs[j], pipe_groups)

    # Barrier on the gather's signal row, no puts. The LSA pull needs every
    # peer's quantise to have landed before it reads, and a push kernel with no
    # puts is exactly that barrier.
    gather_barrier = _push_kernel(end_off)

    # Drain-only twin of `scatter`: same barrier, no puts. The fused GEMM issues
    # the puts from its epilogue, but still has to drain the queues and tell the
    # peers their slices landed.
    drain = _push_kernel(start_off)

    def _phase(kern, grid, blk):
        phase_specialization = f"{specialization}:{kern._name}:{grid}:{blk}"

        @flyc.jit
        def go(dev_comm: Int64, win: Int64, stream=fx.Stream(None)):
            # Factory configuration objects are not scalar closure captures.
            # Keep the complete specialization in the persisted JIT identity.
            assert const_expr(len(phase_specialization) > 0)
            kern(dev_comm, win).launch(
                grid=(grid, 1, 1), block=[blk, 1, 1], stream=stream
            )

        return go

    phases = {
        "scatter": _phase(scatter, 1, PUSH_THREADS),
        "drain": _phase(drain, 1, PUSH_THREADS),
        "reduce": _phase(sdma_reduce, red_blocks, threads),
        "gather": _phase(gather, 1, PUSH_THREADS),
    }
    if pipe_groups:
        phases["reduce_pipe"] = _phase(reduce_pipe, red_blocks, threads)
        # The gather's puts are already out: drain them and run the end barrier.
        # A pipelined call has no drain on the start row, so this kernel brings
        # that row up to its flag as well (``refresh_off``).
        phases["pipe_drain"] = _phase(
            _push_kernel(end_off, refresh_off=start_off), 1, PUSH_THREADS
        )
    if fuse_reduce_push:
        phases["reduce_push"] = _phase(sdma_reduce_push, red_blocks, threads)
        # The puts are already out; this only drains the queues and runs the
        # cross-rank barrier that tells peers their slices landed.
        phases["gather_drain"] = _phase(_push_kernel(end_off), 1, PUSH_THREADS)
    if cfg.fp8_gather:
        # `quantize` has to follow the reduce and precede whichever transport
        # moves the bytes -- unless it is folded into the reduce, which is the
        # default, in which case there is no separate phase at all.
        phases["quantize"] = _phase(quantize_gather, quant_blocks, QUANT_THREADS)
        phases["reduce_quant"] = _phase(sdma_reduce_quant, quant_blocks, QUANT_THREADS)
        if cfg.lsa_gather:
            # Pull: barrier first (the peers must have finished quantising),
            # then one kernel that transfers and widens together.
            phases["gather_barrier"] = _phase(gather_barrier, 1, PUSH_THREADS)
            phases["pull"] = _phase(lsa_pull_gather, pull_blocks, QUANT_THREADS)
        else:
            # Push: the copy engine cannot widen, so that is a second kernel,
            # and it runs after the barrier the push ends with.
            phases["dequantize"] = _phase(
                dequantize_gather, quant_blocks, QUANT_THREADS
            )
    # The order a caller must run them in. Carried with the phases rather than
    # left to each caller to hardcode: the fp8 wire adds two, and a caller that
    # kept its own ("scatter", "reduce", "gather") list would silently skip them
    # and all-reduce into zeros.
    if cfg.fp8_gather:
        # Folding the narrowing into the reduce replaces two phases with one.
        # `fuse_quantize=False` keeps them split, which is how the two are
        # compared.
        head = ("reduce_quant",) if fuse_quantize else ("reduce", "quantize")
        tail = head + (
            ("gather_barrier", "pull") if cfg.lsa_gather else ("gather", "dequantize")
        )
    elif fuse_reduce_push:
        tail = ("reduce_push", "gather_drain")
    else:
        tail = ("reduce", "gather")
    phases["order"] = ("scatter",) + tail
    #: The same sequence for the fused GEMM, which issued the scatter's puts from
    #: its own epilogue and only has to drain them.
    phases["fused_order"] = ("drain",) + tail
    if pipe_groups:
        # The scatter's drain and barrier are gone: the GEMM's signals replace them.
        phases["fused_order"] = ("reduce_pipe", "pipe_drain")
    #: Reduce-scatter only: stop once my slice is reduced into
    #: ``output + rank*slice``. That slice is row band ``rank`` of the sum, which
    #: is what a sequence-parallel layer keeps, so the gather -- and with it any
    #: fp8 gather leg -- has nothing to do. Always the plain ``reduce``:
    #: ``reduce_push`` and ``reduce_quant`` exist to feed a gather.
    #:
    #: The trailing barrier is not optional, and it is the one thing the gather
    #: was doing for free. ``reduce`` reads the recv slots the *peers* fill, so
    #: until every rank has finished reading, no rank may start its next call --
    #: whose epilogue pushes straight into those slots. The all-reduce gets that
    #: from the gather's ``end`` barrier; without it a rank one call ahead
    #: overwrote half of a slower peer's band (relL2 0.71 on the second call of
    #: an instance alternating M=512/1024 at 2 ranks).
    phases["rs_barrier"] = _phase(_push_kernel(end_off), 1, PUSH_THREADS)
    phases["rs_order"] = ("scatter", "reduce", "rs_barrier")
    phases["fused_rs_order"] = ("drain", "reduce", "rs_barrier")
    return phases


def build_sdma_ar(cfg, rank: int, *, queues: int = 8, signal: bool = False):
    """Compile a whole SDMA all-reduce for ``cfg`` on ``rank``.

    Returns ``(run, stage)``; ``stage`` is always 2 -- there is no 1-stage SDMA
    variant, since a copy engine gains nothing from broadcasting the whole
    payload to every peer.
    """
    parts = build_sdma_phases(cfg, rank, queues=queues, signal=signal)
    # On the fp8 wire this is five kernels, not three: the reduced slice has to
    # be narrowed before the push and widened after it, and each needs its own
    # device-wide ordering point for the same reason the original three do.
    seq = [parts[k] for k in parts["order"]]

    def run(dev_comm, win, stream=fx.Stream(None)):
        for phase in seq:
            phase(dev_comm, win, stream=stream)

    return run, 2


__all__ = ["build_sdma_ar", "build_sdma_phases", "PUSH_THREADS"]
