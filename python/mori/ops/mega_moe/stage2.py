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
"""The return half of the layer: the stage2 cco window, the comm waves' SDMA helpers and the
combine phase.

GEMM2 (``gemm2.py``) writes its rows to a local send buffer ``S`` grouped by origin rank, so one
contiguous run per peer can be moved by a copy engine::

    S = [ origin rank 0: rows... | origin rank 1: rows... | ... ]   (exact counts, packed)

Within a rank's run rows are in sorted-row order, i.e. expert-major, so a prefix of every run is
finished as soon as the first experts are. That is what lets GEMM2 ship chunks while it is still
computing.

Everything lives in ONE cco window, so ``put`` names the same window for source and destination
and only the byte offsets differ::

    [ S | R | inv | sig | flags | done | counter ]

``inv[slot]`` is the landing row of the row for token slot ``slot`` (``origin_lid*topk + k``), or
-1. The SENDER writes it -- GEMM2's comm waves (direct stores into the peer's window) -- so no
index travels with the data and the receiver builds no table. ``sig`` is scratch for the 4-byte
put that carries the completion signal.

``flags[src]`` says "src's data for call n has landed". ``done[dst]`` says "dst has finished
reading call n": a sender waits for it before overwriting that peer's ``R`` and ``inv`` with call
n+1, which keeps a fast rank from running into a slow one. ``counter`` is the call number; only
the combine advances it, after every reader of it has run.

A row's *landing row* is its row index counted from the start of ``S``: ``S`` rows are ``[0,
send_rows)`` and ``R`` rows ``[send_rows, send_rows + recv_rows)``. My own run never travels; it is
read from ``S`` in place. ``R`` holds what one rank gets back, at most ``max_tok * topk`` rows, so it
never overflows. ``S`` holds what one rank sends -- everything it received in the dispatch, which
skewed routing can make several times the even share -- and is sized ``send_slack`` times
``max_tok * topk`` (capped by the buffer-resource range). A row past its end takes the P2P
fallback: GEMM2 stores it into the origin rank's ``comb_inp[slot]`` (a second region of the same
window, reached through ``lsa_ptr``), and the combine reads it from there.

Rows are transported as fp8 with one e8m0 scale per 32 values, payload then scales, inline, so one
contiguous put still carries a whole row.

``build_combine(opt=True)``: the combine without its per-block release before the counter atomic
(the inv resets are write-through stores, waited for before the atomic), with the block's inv slots
loaded once and reset in one batch after the token loop, and with the last block's done stores
relaxed after its one system release.

From example 11 (``examples/cco/python/11_flydsl_mega_moe_sdma/mega_moe_gemm2_with_sdma.py``), the
parts the one-launch layer uses.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cvt_pk_f32_fp8
from flydsl.expr.typing import T

from ._vendor import comm_ops
from ._vendor.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from ._vendor.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)


#: i32 slots between consecutive chunk-completion counters. Every unit of a
#: chunk bumps its counter, so packing them adjacent puts all of a launch's
#: atomics on one or two cache lines: 128 B apart instead is worth ~8% of the
#: GEMM2 kernel at bs=4096. Spreading a chunk's count over several counters on
#: top of this buys nothing -- the atomic itself is not the cost.
CDONE_STRIDE = 32


#: Rows per lane per loop trip when a comm wave pushes inv entries to a peer.
PUSH_U = 8


#: ``out_row`` of a valid row past the end of ``S``, under the P2P fallback:
#: GEMM2 writes it straight into the origin rank's ``comb_inp[slot]``.
OUT_ROW_P2P = -2


#: ``inv`` of a slot whose row is in this rank's ``comb_inp`` (the P2P fallback).
INV_P2P = -2


BLOCK = 256


WAVE = 64


BAR_STRIDE = 32  # ints per tree_barrier counter: one 128 B cache line


MIN_SBM = 16


_ALIGN = 128


def _align(n):
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


@dataclass(frozen=True)
class ArenaLayout:
    """Byte offsets inside the cco window; identical on every rank."""

    npes: int
    send_rows: int
    recv_rows: int
    row_bytes: int
    slot_cap: int

    @property
    def off_s(self):
        return 0

    @property
    def off_r(self):
        return self.off_s + self.send_rows * self.row_bytes

    @property
    def off_inv(self):
        return self.off_r + self.recv_rows * self.row_bytes

    @property
    def off_sig(self):
        return self.off_inv + _align(self.slot_cap * 4)

    @property
    def off_flags(self):
        return self.off_sig + _align(self.npes * 4)

    @property
    def off_done(self):
        return self.off_flags + _align(self.npes * 4)

    @property
    def off_counter(self):
        return self.off_done + _align(self.npes * 4)

    @property
    def total_bytes(self):
        return self.off_counter + _ALIGN

    def check(self):
        # The reduce addresses S and R through one 32-bit buffer-resource offset.
        if self.off_inv >= 1 << 32:
            raise ValueError("S+R exceed the 4 GiB buffer-resource range")


def sdma_wait_consumed(w, peer, phase, *, layout, rank):
    """Block until ``peer`` has finished reading the previous call's data from my sends."""
    comm_ops.spin_until_ge_i32_system(
        fx.Int64(w.lsa_ptr(rank, layout.off_done)) + fx.Int64(peer) * fx.Int64(4),
        phase - fx.Int32(1),
        acquire=True,
    )


def sdma_put_run(
    sdma,
    win,
    peer,
    queue,
    *,
    layout,
    send_base,
    land_off,
    lo,
    hi,
    cco,
    remote_signal=False,
):
    """Ship rows ``[lo, hi)`` of my run for ``peer`` (``S`` row ``send_base`` on) to
    ``peer``'s ``R`` row ``land_off`` on.

    No local signal: a put that names none keeps cco's old default, a trailing
    ATOMIC into our own signal pool, and nothing here waits on it -- completion
    is the peer's remote signal or ``quiet_queue``. Dropping it is one packet
    less per put (-3.6% stage2+combine at 2048 tokens/rank, -0.5% at 8192).
    ``remote_signal`` hangs the completion signal on this put instead (see
    ``sdma_finish_peer``).

    One put for the whole run. Puts are asynchronous -- each reserves a slot,
    writes the copy descriptor and rings the doorbell -- but a queue is a ring
    its engine drains in order, so splitting a run across channels only buys
    parallelism if those channels sit on different engines. KFD recommends a
    single SDMA engine per peer link on this topology (one bit per link in
    ``recommended_sdma_engine_id_mask``), so they do not: splitting a 1.44 MB run
    in two measured 3% slower, rotating whole runs across two channels 2%.
    """
    rb = layout.row_bytes
    sdma.put(
        peer,
        win,
        fx.Int64(layout.off_r) + (fx.Int64(land_off) + fx.Int64(lo)) * fx.Int64(rb),
        win,
        fx.Int64(layout.off_s) + (fx.Int64(send_base) + fx.Int64(lo)) * fx.Int64(rb),
        fx.Int64(hi - lo) * fx.Int64(rb),
        queue,
        coop=cco.CoopScope.THREAD,
        local_signal=False,
        remote_signal=remote_signal,
    )


def sdma_signal_peer(sdma, win, peer, queue, *, layout, rank, cco):
    """A 4-byte put that only carries the completion signal (``remote`` mode, for a
    peer whose last chunk was empty)."""
    sdma.put(
        peer,
        win,
        fx.Int64(layout.off_sig + rank * 4),
        win,
        fx.Int64(layout.off_sig + peer * 4),
        fx.Int64(4),
        queue,
        coop=cco.CoopScope.THREAD,
        remote_signal=True,
    )


def publish_flag(w, peer, phase, *, layout, rank):
    """``flags[rank]`` on ``peer`` = call number (``remote`` mode: the data itself is
    covered by the SDMA signal)."""
    comm_ops.store_i32_global_system_release(
        fx.Int64(w.lsa_ptr(peer, layout.off_flags)) + fx.Int64(rank * 4), phase
    )


def _dev_stamp(addr, idx):
    """DEV-ONLY: ``((int64*)addr)[idx]`` = the 100 MHz clock (as ``gemm2.memrealtime``)."""
    from flydsl._mlir.dialects import llvm as _llvm

    ptr_buf_tensor(fx.Int64(addr), fx.Int64)[idx] = fx.Int64(_llvm.InlineAsmOp(
        T.i64, [], "s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", has_side_effects=True).res)


def _dev_stamp_tok(addr, bid, k, first):
    """DEV-ONLY: the clock into word [8 bid + k] by the thread for which ``first`` holds (thread 0, the block's
    first token); every other thread stores into the block's spare word [8 bid + 7]. No branch: the loads around
    it stay in one basic block."""
    from flydsl._mlir.dialects import llvm as _llvm

    ptr_buf_tensor(fx.Int64(addr), fx.Int64)[fx.Int32(bid) * fx.Int32(8) + first.select(fx.Int32(k), fx.Int32(7))] = (
        fx.Int64(_llvm.InlineAsmOp(T.i64, [], "s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", has_side_effects=True).res))


def _uniform_i64(x):
    """A wave-uniform i64 (SGPR) copy of ``x``, as a buffer-resource base needs."""
    return fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(x).ir_value()))


@dataclass(frozen=True)
class CommSpec:
    """Compile-time description of the fused SDMA comm workgroups.

    ``comm_wgs`` workgroups of 4 waves each; one wave per peer needs
    ``comm_wgs * 4 >= npes``. ``queues`` is the SDMA channels reserved per
    (src, dst) pair; peer ``p`` uses channel ``p % queues`` for everything it
    sends, so a chunk is never split across channels -- splitting measured
    slower, and on this topology KFD recommends one engine per peer link
    anyway, which makes extra channels pure overhead.
    """

    layout: ArenaLayout
    rank: int
    queues: int
    chunk_tiles: int
    comm_wgs: int = 1
    #: How a sender tells a peer its rows have landed; see
    #: ``sdma_finish_peer``. "remote" needs the signal to ride
    #: the channel the data went out on, which ``queues`` already guarantees.
    signal_mode: str = "remote"
    #: Rows past the end of S go to the origin rank's ``comb_inp`` (fp8 rows,
    #: aiter's P2P layout) instead of being dropped; needs the fields below.
    p2p_fallback: bool = False
    topk: int = 0
    max_tok: int = 0
    #: Bytes of one rank's ``comb_inp``: the bound of the direct stores.
    comb_bytes: int = 0


def build_combine(
    *,
    layout,
    rank,
    hidden,
    topk,
    quant="none",
    signal_mode="remote",
    p2p_fallback=False,
    opt=False,
    shared_add=False,
    dev_addr=0,
    fast=0,
):
    """Kernel 3: finish the transfer and reduce.

    One launch, in phases:

      A. wait for every peer's flag for this call (acquire);
      B. ``out[t] = sum_k row[inv[t*topk+k]]`` in f32, one block per token in turn. A slot's
         ``inv`` entry is reset to -1 once read, so it starts clean next call and nothing
         has to refill it; slots no route filled stay -1 and contribute zero;
      C. the last block to finish publishes ``done`` to every peer and advances ``counter``.

    ``p2p_fallback``: a slot whose ``inv`` is ``INV_P2P`` is read from this rank's
    ``comb_inp[slot]`` (``arg_comb_inp``), where GEMM2 put a row past the end of ``S``.
    ``opt`` (example 11's ``--combine-opt``; at most ``2 * WAVE`` inv slots per block): load the
    block's inv slots once (lane j holds slot j, read back per token) and reset them after one barrier
    at the end with write-through stores, so no inv line is dirty in L2 and no per-block release is
    needed before the counter atomic; the last block computes the peers' done addresses once and
    stores them relaxed after its one system release.
    ``shared_add``: ``arg_shared`` is a bf16 ``[tokens, hidden]`` (the shared expert's rows); the output
    is ``bf16(f32(bf16(sum)) + f32(shared))``, bit for bit the bf16 sum of the routed output and it.
    ``fast`` (``MegaMoeOp.combine_fast``; needs ``opt``, fp8 rows, the remote signal and at most ``WAVE`` inv
    slots per block), a sum of: 1 = phase A in parallel lanes: lane p reads peer p's flag and its signal level
    together (one window read for every address), one acquire, one barrier, and a block with no token waits for
    nothing; 2 = phase B issues every load of a token (all chunks, all rows, the shared row) before its first wait,
    and the slot reset moves behind phase C's barrier (one barrier less).
    The f32 sum keeps its order (k = 0 .. topk - 1), so the output bits are the same.
    (Measured, under 1 %, removed: only block 0 reads the flags and the others follow one word; no acquire in
    phase A on an uncached window; the addresses and a first read of the flags before handoff B; a thread takes
    consecutive units.)
    ``dev_addr`` (DEV-ONLY): the address of ``gemm1.DEV_P1_CMB``'s words; thread 0 of block v stamps [8 v + 0]
    after phase A, [+ 1] after phase B, [+ 2] after its ``fin`` atomic, [+ 3] (the last block out) after the
    ``done`` stores; for its first token [+ 4] the first row load is issued (the slots are known), [+ 5] the
    first chunk is stored, [+ 6] the last chunk is stored.
    """
    import mori.cco.device.flydsl as cco

    P6S = bool(opt)
    DEV_CMB = int(dev_addr)
    FAST = int(fast)
    FAST_A, FAST_B = bool(FAST & 1), bool(FAST & 2)
    if FAST:
        assert not FAST & ~3, f"combine fast: {FAST}"
        assert P6S and quant == "fp8_blockwise_1x32" and signal_mode == "remote", "combine fast: opt, fp8, remote signal"
    SHARED = bool(shared_add)
    if hidden % 8:
        raise ValueError(f"hidden must be a multiple of 8, got {hidden}")
    quant_fp8 = quant == "fp8_blockwise_1x32"
    if quant not in ("none", "fp8_blockwise_1x32"):
        raise ValueError(f"unsupported quant={quant!r}")
    if quant_fp8 and hidden % 32:
        raise ValueError(f"fp8_blockwise_1x32 needs hidden % 32 == 0, got {hidden}")
    if p2p_fallback and not quant_fp8:
        raise ValueError(
            "the P2P fallback reads aiter's fp8 comb_inp rows: needs fp8_blockwise_1x32"
        )
    npes = layout.npes
    units = hidden // 8
    chunks = (units + BLOCK - 1) // BLOCK
    SLOW_CHUNKS = 0 if FAST_B else chunks   # the chunk loop that loads and waits chunk by chunk
    row_bytes = layout.row_bytes

    # fmt: off
    @flyc.kernel(name=f"mega_combine_p{npes}_s{layout.send_rows}r{layout.recv_rows}_h{hidden}_k{topk}_{quant}_{signal_mode}"
                 f"_f{int(p2p_fallback)}_r{rank}{'_p6s' if P6S else ''}{'_sh' if SHARED else ''}"
                 f"{'_dv' if DEV_CMB else ''}{f'_cf{FAST}' if FAST else ''}",
                 known_block_size=[BLOCK, 1, 1])
    def combine(win: fx.Int64, arg_inv: fx.Int64, arg_out: fx.Int64, arg_comb_inp: fx.Int64,
        arg_fin: fx.Int64, arg_dev_comm: fx.Int64,
        i32_nblocks: fx.Int32, i32_tokens: fx.Int32, arg_shared: fx.Int64):
    # fmt: on
        _ = SHARED
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        w = cco.Window(win)
        if const_expr(FAST_A):
            # one read of the window for every address of this rank's part
            s_base = _uniform_i64(w.lsa_ptr(rank, layout.off_s))
            rsrc_counter = create_buffer_resource_from_addr(s_base + fx.Int64(layout.off_counter - layout.off_s))
            flags_base = s_base + fx.Int64(layout.off_flags - layout.off_s)
            # Advanced only by the last block below, after every block has read it.
            phase = fx.Int32(buffer_load(rsrc_counter, 0, vec_width=1, dtype=T.i32)) + fx.Int32(1)
        else:
            rsrc_counter = create_buffer_resource_from_addr(
                _uniform_i64(w.lsa_ptr(rank, layout.off_counter))
            )
            # Advanced only by the last block below, after every block has read it.
            phase = fx.Int32(buffer_load(rsrc_counter, 0, vec_width=1, dtype=T.i32)) + fx.Int32(1)
            flags_base = fx.Int64(w.lsa_ptr(rank, layout.off_flags))

        def landed_lanes(f_addr, s_addr):
            """``fast``: this lane's peer has published its flag and its last put has landed (both read each try)."""
            f_cur = fx.Int32(comm_ops.load_i32_global_system(f_addr))
            s_cur = fx.Int32(fx.Int64(comm_ops.load_i64_acquire(s_addr)))
            while ((f_cur - phase) < fx.Int32(0)) | ((s_cur - phase) < fx.Int32(0)):
                rocdl.s_sleep(1)
                f_cur = fx.Int32(comm_ops.load_i32_global_system(f_addr))
                s_cur = fx.Int32(fx.Int64(comm_ops.load_i64_acquire(s_addr)))

        # A. the peers' data has landed
        if const_expr(FAST_A):
            # Lane p: peer p's flag and its signal level, read together and compared with the call number (wrap
            # safe); one acquire once every lane has both. A block with no token reads nothing of the peers: it
            # waits for nothing (its ``fin`` atomic below still comes after its read of ``counter``).
            has_tok = fx.Int32(bid) < i32_tokens
            if (tid < fx.Int32(npes)) & (tid != fx.Int32(rank)) & has_tok:
                landed_lanes(flags_base + fx.Int64(tid) * fx.Int64(4),
                             fx.Int64(cco.DevComm(arg_dev_comm).sdma().signal_slot(tid, 0)))
                comm_ops.fence_system_acquire()
        else:
            if tid < fx.Int32(npes):
                if tid != fx.Int32(rank):
                    # The flag is the call number (and, under "quiet", data-readiness too).
                    comm_ops.spin_until_ge_i32_system(
                        flags_base + fx.Int64(tid) * fx.Int64(4), phase, acquire=True
                    )
                    if const_expr(signal_mode == "remote"):
                        # The sender did not drain its queue; its copy engine bumps
                        # this counter once per call when the last put lands. One
                        # signal per (src, queue) per call, so the running total is
                        # the call number.
                        cco.DevComm(arg_dev_comm).sdma().wait_signal(
                            tid, 0, fx.Int64(phase)
                        )
                        comm_ops.fence_system_acquire()
        fx.barrier()
        if const_expr(DEV_CMB):
            if tid == fx.Int32(0):
                _dev_stamp(DEV_CMB, fx.Int32(bid) * fx.Int32(8))

        inv_buf = ptr_buf_tensor(arg_inv, fx.Int32)
        if const_expr(P6S):
            # Every inv slot of this block's tokens, slot j in lane j % 64 of pv[j // 64] (<= 128 slots, checked on
            # the host); a token reads its slots back with readlane instead of loading them.
            inv_rsrc = create_buffer_resource_from_addr(_uniform_i64(arg_inv))
            lane = fx.Int32(tid) % fx.Int32(WAVE)
            ntok = (i32_tokens - fx.Int32(bid) + i32_nblocks - fx.Int32(1)) // i32_nblocks
            nslot = (ntok > fx.Int32(0)).select(ntok, fx.Int32(0)) * fx.Int32(topk)

            def slot_index(j):
                i = j // fx.Int32(topk)
                return (fx.Int32(bid) + i * i32_nblocks) * fx.Int32(topk) + (j - i * fx.Int32(topk))

            pv = []
            for h in range_constexpr(2):
                j = lane + fx.Int32(h * WAVE)
                ok = j < nslot
                pv.append(ok.select(fx.Int32(inv_buf[slot_index(ok.select(j, fx.Int32(0)))]), fx.Int32(-1)))

        # B. top-k reduce
        if const_expr(not FAST_A):
            s_base = _uniform_i64(w.lsa_ptr(rank, layout.off_s))
        if const_expr(quant_fp8):
            # Payload is 8 fp8 bytes (2 i32) per thread; the 32-value block they
            # fall in is u // 4, so each thread reads its own scale byte rather
            # than electing a leader and broadcasting.
            rows = ptr_buf_tensor(s_base, fx.Int32, unit_elems=2)
            scales = ptr_buf_tensor(s_base, fx.Int8)
            if const_expr(p2p_fallback):
                c_base = _uniform_i64(arg_comb_inp)
                c_rows = ptr_buf_tensor(c_base, fx.Int32, unit_elems=2)
                c_scales = ptr_buf_tensor(c_base, fx.Int8)
        else:
            rows = ptr_buf_tensor(s_base, fx.BFloat16, unit_elems=8)
        out = ptr_buf_tensor(arg_out, fx.BFloat16, unit_elems=8)
        if const_expr(SHARED):
            shared_rows = ptr_buf_tensor(_uniform_i64(arg_shared), fx.BFloat16, unit_elems=8)
        v2f32 = T.vec(2, T.f32)

        def fp8_load(rows_t, scales_t, row0, u):
            """The loads of unit ``u`` of the fp8 row at byte ``row0``: its 8 fp8 bytes and its scale byte."""
            raw = fx.Vector(
                buf_copy_load(
                    rows_t, (row0 + u * fx.Int32(8)) // fx.Int32(8),
                    fx.Int32, unit_elems=2,
                )
            )
            sc = scales_t[row0 + fx.Int32(hidden) + u // fx.Int32(4)]
            return raw, sc

        def fp8_vals(raw, sc):
            """8 dequantised values and their block scale from ``fp8_load``'s pair."""
            scale = (
                fx.Uint8(sc).to(fx.Uint32).bitcast(fx.Int32)
                << fx.Int32(23)
            ).bitcast(fx.Float32)
            parts = []
            for word in range_constexpr(2):
                lo = cvt_pk_f32_fp8(res=v2f32, src=raw[word], word_sel=False)
                hi = cvt_pk_f32_fp8(res=v2f32, src=raw[word], word_sel=True)
                parts.append(lo.shuffle(hi, [0, 1, 2, 3]))
            vals = fx.Vector(parts[0]).shuffle(
                fx.Vector(parts[1]), [0, 1, 2, 3, 4, 5, 6, 7]
            )
            return fx.Vector(vals), scale

        def fp8_row(rows_t, scales_t, row0, u):
            """8 dequantised values of unit ``u`` of the fp8 row at byte ``row0``, and
            their block scale."""
            raw, sc = fp8_load(rows_t, scales_t, row0, u)
            return fp8_vals(raw, sc)

        for tok in range(bid, i32_tokens, i32_nblocks):
            slots = []
            if const_expr(P6S):
                it = (tok - fx.Int32(bid)) // i32_nblocks
                for k in range_constexpr(topk):
                    idx = it * fx.Int32(topk) + fx.Int32(k)
                    vlo = fx.Int32(rocdl.readlane(T.i32, pv[0], idx & fx.Int32(WAVE - 1)))
                    vhi = fx.Int32(rocdl.readlane(T.i32, pv[1], idx & fx.Int32(WAVE - 1)))
                    slots.append((idx < fx.Int32(WAVE)).select(vlo, vhi))
            else:
                for k in range_constexpr(topk):
                    slots.append(inv_buf[tok * fx.Int32(topk) + fx.Int32(k)])
            if const_expr(FAST_B):
                # Every load of the token first (all chunks, all rows, the shared row), so the waves wait for
                # memory once; a thread past the row's end reads unit 0 again and stores nothing. (No name of this
                # block is one the chunk loop below assigns inside its dynamic if.)
                f_row0, f_keep = [], []
                for k in range_constexpr(topk):
                    f_ok = slots[k] >= fx.Int32(0)
                    f_row0.append(f_ok.select(slots[k], fx.Int32(0)) * fx.Int32(row_bytes))
                    f_keep.append(f_ok.select(fx.Float32(1.0), fx.Float32(0.0)))
                f_u, f_in, f_raw, f_sh = [], [], [], []
                for chunk in range_constexpr(chunks):
                    f_uc = fx.Int32(chunk * BLOCK) + tid
                    f_inc = f_uc < fx.Int32(units)
                    f_in.append(f_inc)
                    f_u.append(f_inc.select(f_uc, fx.Int32(0)))
                    for k in range_constexpr(topk):
                        f_raw.append(fp8_load(rows, scales, f_row0[k], f_u[chunk]))
                        if const_expr(DEV_CMB and chunk == 0 and k == 0):
                            _dev_stamp_tok(DEV_CMB, bid, 4, (tid == fx.Int32(0)) & (fx.Int32(tok) == fx.Int32(bid)))
                    if const_expr(SHARED):
                        f_sh.append(buf_copy_load(shared_rows, tok * fx.Int32(units) + f_u[chunk], fx.BFloat16,
                                                  unit_elems=8))
                # the routed sums of every chunk (k = 0 .. topk - 1, as below), before any branch: every load above
                # has its use here
                f_acc = []
                for chunk in range_constexpr(chunks):
                    f_a = fx.Vector.filled(8, 0.0, fx.Float32)
                    for k in range_constexpr(topk):
                        f_pair = fp8_vals(f_raw[chunk * topk + k][0], f_raw[chunk * topk + k][1])
                        f_a = f_a + f_pair[0] * (f_pair[1] * f_keep[k])
                    f_acc.append(f_a)
                if const_expr(p2p_fallback):
                    f_direct = [slots[k] == fx.Int32(INV_P2P) for k in range_constexpr(topk)]
                    f_any = f_direct[0]
                    for k in range_constexpr(1, topk):
                        f_any = f_any | f_direct[k]
                for chunk in range_constexpr(chunks):
                    f_out = f_acc[chunk]
                    if const_expr(p2p_fallback):
                        if f_any:
                            for k in range_constexpr(topk):
                                f_slot = f_direct[k].select(
                                    tok * fx.Int32(topk) + fx.Int32(k), fx.Int32(0)
                                )
                                f_p = fp8_row(c_rows, c_scales, f_slot * fx.Int32(row_bytes), f_u[chunk])
                                f_kd = f_direct[k].select(fx.Float32(1.0), fx.Float32(0.0))
                                f_out = f_out + f_p[0] * (f_p[1] * f_kd)
                    if const_expr(SHARED):
                        f_out = f_out.to(fx.BFloat16).to(fx.Float32) + fx.Vector(f_sh[chunk]).to(fx.Float32)
                    if f_in[chunk]:
                        buf_copy_store(
                            out, tok * fx.Int32(units) + f_u[chunk], f_out.to(fx.BFloat16), fx.BFloat16, unit_elems=8
                        )
                        if const_expr(DEV_CMB and chunk in (0, chunks - 1)):
                            _dev_stamp_tok(DEV_CMB, bid, 5 if chunk == 0 else 6,
                                           (tid == fx.Int32(0)) & (fx.Int32(tok) == fx.Int32(bid)))
            for chunk in range_constexpr(SLOW_CHUNKS):
                u = fx.Int32(chunk * BLOCK) + tid
                if u < fx.Int32(units):
                    acc = fx.Vector.filled(8, 0.0, fx.Float32)
                    for k in range_constexpr(topk):
                        ok = slots[k] >= fx.Int32(0)
                        safe = ok.select(slots[k], fx.Int32(0))
                        keep = ok.select(fx.Float32(1.0), fx.Float32(0.0))
                        if const_expr(quant_fp8):
                            vals, scale = fp8_row(rows, scales, safe * fx.Int32(row_bytes), u)
                            acc = acc + vals * (scale * keep)
                            if const_expr(DEV_CMB and chunk == 0 and k == 0):
                                _dev_stamp_tok(DEV_CMB, bid, 4, (tid == fx.Int32(0)) & (fx.Int32(tok) == fx.Int32(bid)))
                        else:
                            raw = buf_copy_load(
                                rows, safe * fx.Int32(units) + u, fx.BFloat16, unit_elems=8
                            )
                            acc = acc + fx.Vector(raw).to(fx.Float32) * keep
                    if const_expr(p2p_fallback):
                        # Rare: rows past the end of S, in comb_inp[slot]. The
                        # slots are the same for the whole block, so this branch is uniform.
                        direct = [slots[k] == fx.Int32(INV_P2P) for k in range_constexpr(topk)]
                        any_direct = direct[0]
                        for k in range_constexpr(1, topk):
                            any_direct = any_direct | direct[k]
                        if any_direct:
                            for k in range_constexpr(topk):
                                slot = direct[k].select(
                                    tok * fx.Int32(topk) + fx.Int32(k), fx.Int32(0)
                                )
                                pvals, pscale = fp8_row(c_rows, c_scales, slot * fx.Int32(row_bytes), u)
                                keep = direct[k].select(fx.Float32(1.0), fx.Float32(0.0))
                                acc = acc + pvals * (pscale * keep)
                    if const_expr(SHARED):
                        # the routed sum rounded to bf16 first, as a bf16 add of the two tensors does
                        sh = buf_copy_load(shared_rows, tok * fx.Int32(units) + u, fx.BFloat16, unit_elems=8)
                        acc = acc.to(fx.BFloat16).to(fx.Float32) + fx.Vector(sh).to(fx.Float32)
                    buf_copy_store(
                        out, tok * fx.Int32(units) + u, acc.to(fx.BFloat16), fx.BFloat16, unit_elems=8
                    )
                    if const_expr(DEV_CMB and chunk in (0, chunks - 1)):
                        _dev_stamp_tok(DEV_CMB, bid, 5 if chunk == 0 else 6,
                                       (tid == fx.Int32(0)) & (fx.Int32(tok) == fx.Int32(bid)))
            if const_expr(not P6S):
                # Every thread has the slots in registers; only then may they be reset.
                fx.barrier()
                if tid < fx.Int32(topk):
                    inv_buf[tok * fx.Int32(topk) + tid] = fx.Int32(-1)
        if const_expr(P6S and not FAST_B):
            # Every slot of the block was read; reset them all, written through to memory so no inv line is dirty
            # in L2 when done goes out (the s_waitcnt below retires them before the counter atomic).
            fx.barrier()
            if fx.Int32(tid) < nslot:
                buffer_store(fx.Int32(-1), inv_rsrc, slot_index(fx.Int32(tid)), cache_modifier=1 | 16)  # sc0 sc1

        # C. the last block out tells the peers this call's data has been consumed
        if const_expr(FAST_B):
            # One barrier: every wave of the block has its slots in registers and has read its rows. Then the
            # reset (at most WAVE slots: the wave of thread 0 stores them all), in memory before its atomic.
            fx.barrier()
            if fx.Int32(tid) < nslot:
                buffer_store(fx.Int32(-1), inv_rsrc, slot_index(fx.Int32(tid)), cache_modifier=1 | 16)  # sc0 sc1
            if const_expr(DEV_CMB):
                if tid == fx.Int32(0):
                    _dev_stamp(DEV_CMB, fx.Int32(bid) * fx.Int32(8) + fx.Int32(1))
            rocdl.s_waitcnt(0)
        else:
            if const_expr(DEV_CMB):
                if tid == fx.Int32(0):
                    _dev_stamp(DEV_CMB, fx.Int32(bid) * fx.Int32(8) + fx.Int32(1))
            rocdl.s_waitcnt(0)
            fx.barrier()
        if tid == fx.Int32(0):
            if const_expr(not P6S):
                comm_ops.fence_agent_release()
            old = fx.Int32(comm_ops.atomic_add_agent(arg_fin, fx.Int32(1)))
            if const_expr(DEV_CMB):
                _dev_stamp(DEV_CMB, fx.Int32(bid) * fx.Int32(8) + fx.Int32(2))
            if (old + fx.Int32(1)) % i32_nblocks == fx.Int32(0):
                if const_expr(P6S):
                    # One read of the window, before the fences: the stores below then go out back to back.
                    done_addr = {}
                    for peer in range_constexpr(npes):
                        if peer != rank:
                            done_addr[peer] = fx.Int64(w.lsa_ptr(peer, layout.off_done)) + fx.Int64(rank * 4)
                comm_ops.fence_agent_acquire()
                buffer_store(phase, rsrc_counter, 0)
                comm_ops.fence_system_release()
                for peer in range_constexpr(npes):
                    if peer != rank:
                        if const_expr(P6S):
                            # The system release above already orders everything before these stores.
                            comm_ops.store_i32_global_system_monotonic(done_addr[peer], phase)
                        else:
                            comm_ops.store_i32_global_system_release(
                                fx.Int64(w.lsa_ptr(peer, layout.off_done)) + fx.Int64(rank * 4), phase
                            )
                if const_expr(DEV_CMB):
                    _dev_stamp(DEV_CMB, fx.Int32(bid) * fx.Int32(8) + fx.Int32(3))

    # fmt: off
    @flyc.jit
    def launch(win: fx.Int64, arg_inv: fx.Int64, arg_out: fx.Int64, arg_comb_inp: fx.Int64,
        arg_fin: fx.Int64, arg_dev_comm: fx.Int64,
        i32_nblocks: fx.Int32, i32_tokens: fx.Int32, arg_shared: fx.Int64, stream: fx.Stream):
    # fmt: on
        combine(win, arg_inv, arg_out, arg_comb_inp, arg_fin, arg_dev_comm,
                i32_nblocks, i32_tokens, arg_shared).launch(
            grid=(i32_nblocks, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch


def _torch_view(ptr, nbytes, dtype):
    import torch

    class _View:
        def __init__(self):
            self.__cuda_array_interface__ = {
                "data": (int(ptr), False),
                "shape": (int(nbytes),),
                "strides": None,
                "typestr": "|u1",
                "version": 3,
            }

    return torch.as_tensor(_View(), device=f"cuda:{torch.cuda.current_device()}").view(
        dtype
    )
