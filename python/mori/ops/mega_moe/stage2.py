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
    tel_ring_mask=0,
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
    """
    import mori.cco.device.flydsl as cco

    P6S = bool(opt)
    TEL_MASK = int(tel_ring_mask)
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
    row_bytes = layout.row_bytes

    # fmt: off
    @flyc.kernel(name=f"mega_combine_p{npes}_s{layout.send_rows}r{layout.recv_rows}_h{hidden}_k{topk}_{quant}_{signal_mode}"
                 f"_f{int(p2p_fallback)}_r{rank}{'_p6s' if P6S else ''}{f'_tel{TEL_MASK}' if TEL_MASK else ''}",
                 known_block_size=[BLOCK, 1, 1])
    def combine(win: fx.Int64, arg_inv: fx.Int64, arg_out: fx.Int64, arg_comb_inp: fx.Int64,
        arg_fin: fx.Int64, arg_dev_comm: fx.Int64,
        i32_nblocks: fx.Int32, i32_tokens: fx.Int32, arg_tel: fx.Int64):
    # fmt: on
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        w = cco.Window(win)
        rsrc_counter = create_buffer_resource_from_addr(
            _uniform_i64(w.lsa_ptr(rank, layout.off_counter))
        )
        # Advanced only by the last block below, after every block has read it.
        phase = fx.Int32(buffer_load(rsrc_counter, 0, vec_width=1, dtype=T.i32)) + fx.Int32(1)
        flags_base = fx.Int64(w.lsa_ptr(rank, layout.off_flags))

        # A. the peers' data has landed
        if const_expr(TEL_MASK > 0):
            from .dispatch import memrealtime
            from .telemetry import (
                TEL_HDR, TEL_SEQ, TEL_T_COMB_WAIT, TEL_T_END,
                TEL_T_RET_FLAG0, TEL_T_RET_SIG0, TEL_WORDS,
            )
            if bid == fx.Int32(0):
                tel_ = ptr_buf_tensor(arg_tel, fx.Int64)
                tb_ = fx.Int32(TEL_HDR) + fx.Int32(tel_[fx.Int32(0)] & fx.Int64(TEL_MASK)) * fx.Int32(TEL_WORDS)
                if tid == fx.Int32(0):
                    tel_[tb_ + fx.Int32(TEL_T_COMB_WAIT)] = memrealtime()
                if (tid < fx.Int32(npes)) & (tid != fx.Int32(rank)):
                    # Single-wave poll-and-stamp loop so each peer stamps immediately on
                    # arrival without waiting for slower peers in the same wavefront.
                    f_addr = flags_base + fx.Int64(tid) * fx.Int64(4)
                    s_addr = fx.Int64(cco.DevComm(arg_dev_comm).sdma().signal_slot(tid, 0))
                    f_done = fx.Int32(0)
                    s_done = fx.Int32(0) if const_expr(signal_mode == "remote") else fx.Int32(1)
                    while (f_done == fx.Int32(0)) | (s_done == fx.Int32(0)):
                        if f_done == fx.Int32(0):
                            fv = fx.Int32(comm_ops.load_i32_global_system(f_addr))
                            if (fv - phase) >= fx.Int32(0):
                                tel_[tb_ + fx.Int32(TEL_T_RET_FLAG0) + tid] = memrealtime()
                                f_done = fx.Int32(1)
                        if const_expr(signal_mode == "remote"):
                            if (f_done != fx.Int32(0)) & (s_done == fx.Int32(0)):
                                sv = fx.Int32(comm_ops.load_i64_acquire(s_addr))
                                if (sv - phase) >= fx.Int32(0):
                                    tel_[tb_ + fx.Int32(TEL_T_RET_SIG0) + tid] = memrealtime()
                                    s_done = fx.Int32(1)
                    comm_ops.fence_system_acquire()
            else:
                if tid < fx.Int32(npes):
                    if tid != fx.Int32(rank):
                        comm_ops.spin_until_ge_i32_system(
                            flags_base + fx.Int64(tid) * fx.Int64(4), phase, acquire=True
                        )
                        if const_expr(signal_mode == "remote"):
                            comm_ops.spin_until_signal_i32(
                                fx.Int64(cco.DevComm(arg_dev_comm).sdma().signal_slot(tid, 0)), phase
                            )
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
                        # (the slot's low 32 bits against the i32 call number, wrap-safe)
                        comm_ops.spin_until_signal_i32(
                            fx.Int64(cco.DevComm(arg_dev_comm).sdma().signal_slot(tid, 0)), phase
                        )
                        comm_ops.fence_system_acquire()
        fx.barrier()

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
        v2f32 = T.vec(2, T.f32)

        def fp8_row(rows_t, scales_t, row0, u):
            """8 dequantised values of unit ``u`` of the fp8 row at byte ``row0``, and
            their block scale."""
            raw = fx.Vector(
                buf_copy_load(
                    rows_t, (row0 + u * fx.Int32(8)) // fx.Int32(8),
                    fx.Int32, unit_elems=2,
                )
            )
            sc = scales_t[row0 + fx.Int32(hidden) + u // fx.Int32(4)]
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
            for chunk in range_constexpr(chunks):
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
                    buf_copy_store(
                        out, tok * fx.Int32(units) + u, acc.to(fx.BFloat16), fx.BFloat16, unit_elems=8
                    )
            if const_expr(not P6S):
                # Every thread has the slots in registers; only then may they be reset.
                fx.barrier()
                if tid < fx.Int32(topk):
                    inv_buf[tok * fx.Int32(topk) + tid] = fx.Int32(-1)
        if const_expr(P6S):
            # Every slot of the block was read; reset them all, written through to memory so no inv line is dirty
            # in L2 when done goes out (the s_waitcnt below retires them before the counter atomic).
            fx.barrier()
            if fx.Int32(tid) < nslot:
                buffer_store(fx.Int32(-1), inv_rsrc, slot_index(fx.Int32(tid)), cache_modifier=1 | 16)  # sc0 sc1

        # C. the last block out tells the peers this call's data has been consumed
        rocdl.s_waitcnt(0)
        fx.barrier()
        if tid == fx.Int32(0):
            if const_expr(not P6S):
                comm_ops.fence_agent_release()
            old = fx.Int32(comm_ops.atomic_add_agent(arg_fin, fx.Int32(1)))
            if (old + fx.Int32(1)) % i32_nblocks == fx.Int32(0):
                if const_expr(P6S):
                    # One read of the window, before the fences: the stores below then go out back to back.
                    done_addr = {}
                    for peer in range_constexpr(npes):
                        if peer != rank:
                            done_addr[peer] = fx.Int64(w.lsa_ptr(peer, layout.off_done)) + fx.Int64(rank * 4)
                comm_ops.fence_agent_acquire()
                if const_expr(TEL_MASK > 0):
                    tel_ = ptr_buf_tensor(arg_tel, fx.Int64)
                    seq_ = fx.Int64(tel_[fx.Int32(0)])
                    tb_ = fx.Int32(TEL_HDR) + fx.Int32(seq_ & fx.Int64(TEL_MASK)) * fx.Int32(TEL_WORDS)
                    tel_[tb_ + fx.Int32(TEL_T_END)] = memrealtime()
                buffer_store(phase, rsrc_counter, 0)
                comm_ops.fence_system_release()
                if const_expr(TEL_MASK > 0):
                    next_seq_ = seq_ + fx.Int64(1)
                    tel_[tb_ + fx.Int32(TEL_SEQ)] = next_seq_
                    tel_[fx.Int32(0)] = next_seq_
                for peer in range_constexpr(npes):
                    if peer != rank:
                        if const_expr(P6S):
                            # The system release above already orders everything before these stores.
                            comm_ops.store_i32_global_system_monotonic(done_addr[peer], phase)
                        else:
                            comm_ops.store_i32_global_system_release(
                                fx.Int64(w.lsa_ptr(peer, layout.off_done)) + fx.Int64(rank * 4), phase
                            )

    # fmt: off
    @flyc.jit
    def launch(win: fx.Int64, arg_inv: fx.Int64, arg_out: fx.Int64, arg_comb_inp: fx.Int64,
        arg_fin: fx.Int64, arg_dev_comm: fx.Int64,
        i32_nblocks: fx.Int32, i32_tokens: fx.Int32, stream: fx.Stream):
    # fmt: on
        combine(win, arg_inv, arg_out, arg_comb_inp, arg_fin, arg_dev_comm,
                i32_nblocks, i32_tokens, fx.Int64(0)).launch(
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
