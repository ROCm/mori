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
    fin_group=0,
    acq_pair=False,
    act_only=False,
    ld_first=0,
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
    ``quant="none"``: bf16 rows, summed in f32 in slot order ``k = 0 .. topk - 1`` wherever each
    row lives (``S``, ``R`` or ``comb_inp``), then rounded once to bf16.
    ``opt`` (example 11's ``--combine-opt``; at most ``2 * WAVE`` inv slots per block): load the
    block's inv slots once (lane j holds slot j, read back per token) and reset them after one barrier
    at the end with write-through stores, so no inv line is dirty in L2 and no per-block release is
    needed before the counter atomic; the last block computes the peers' done addresses once and
    stores them relaxed after its one system release.
    """
    import mori.cco.device.flydsl as cco

    P6S = bool(opt)
    # MM_FX bit 16: the blocks-done count in two levels (groups of ``fin_group`` blocks, each counter on its own
    # line, ``arg_fin`` = [top | group 0 | group 1 ...] at BAR_STRIDE ints), not 512 atomics on one line
    FING = int(fin_group)
    # MM_FX bit 32 (only inside the fused kernel: two 256-thread blocks per 512-thread workgroup): the flag spins
    # relaxed (an acquire load invalidates L1 + L2 at every poll), then ONE system acquire per workgroup
    ACQP = int(bool(acq_pair))
    # ``act_only``: only the blocks that own a token (block 0 at least) wait for the flags and count toward the
    # last-block-out; the call's active count varies, so the last one resets the counters it used.
    # 2: the resets after the done stores (off the critical tail), and one group (<= fin_group active
    # blocks) skips the top counter
    ACT = int(act_only)
    # ``ld_first`` (with ``opt``): every load of a token is issued before its math
    LDF = int(bool(ld_first))
    if LDF and not opt:
        raise ValueError("ld_first needs opt")
    if ACT not in (0, 1, 2):
        raise ValueError(f"act_only must be 0, 1 or 2, got {act_only}")
    if hidden % 8:
        raise ValueError(f"hidden must be a multiple of 8, got {hidden}")
    quant_fp8 = quant == "fp8_blockwise_1x32"
    if quant not in ("none", "fp8_blockwise_1x32"):
        raise ValueError(f"unsupported quant={quant!r}")
    if quant_fp8 and hidden % 32:
        raise ValueError(f"fp8_blockwise_1x32 needs hidden % 32 == 0, got {hidden}")
    if not quant_fp8 and layout.row_bytes != 2 * hidden:
        raise ValueError(
            f"bf16 rows need row_bytes {2 * hidden}, got {layout.row_bytes}"
        )
    npes = layout.npes
    units = hidden // 8
    chunks = (units + BLOCK - 1) // BLOCK
    row_bytes = layout.row_bytes

    # fmt: off
    @flyc.kernel(name=f"mega_combine_p{npes}_s{layout.send_rows}r{layout.recv_rows}_h{hidden}_k{topk}_{quant}_{signal_mode}"
                 f"_f{int(p2p_fallback)}_r{rank}{'_p6s' if P6S else ''}{f'_fg{FING}' if FING else ''}{'_ap' if ACQP else ''}"
                 f"{f'_act{ACT}' if ACT else ''}{f'_ldf{LDF}' if LDF else ''}",
                 known_block_size=[BLOCK, 1, 1])
    def combine(win: fx.Int64, arg_inv: fx.Int64, arg_out: fx.Int64, arg_comb_inp: fx.Int64,
        arg_fin: fx.Int64, arg_dev_comm: fx.Int64,
        i32_nblocks: fx.Int32, i32_tokens: fx.Int32):
    # fmt: on
        _ = FING
        _ = ACQP
        _ = ACT
        _ = LDF
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        w = cco.Window(win)
        rsrc_counter = create_buffer_resource_from_addr(
            _uniform_i64(w.lsa_ptr(rank, layout.off_counter))
        )
        # Advanced only by the last block below, after every block has read it.
        phase = fx.Int32(buffer_load(rsrc_counter, 0, vec_width=1, dtype=T.i32)) + fx.Int32(1)
        flags_base = fx.Int64(w.lsa_ptr(rank, layout.off_flags))

        # ``act_only``: blocks [0, nact) own a token (tokens strided over the blocks); the others skip A and C
        nact = (i32_tokens < i32_nblocks).select(i32_tokens, i32_nblocks)
        nact = (nact < fx.Int32(1)).select(fx.Int32(1), nact)
        active = (fx.Int32(bid) < nact) | (fx.Int32(ACT) == fx.Int32(0))
        # A. the peers' data has landed
        if (tid < fx.Int32(npes)) & active:
            if tid != fx.Int32(rank):
                # The flag is the call number (and, under "quiet", data-readiness too).
                comm_ops.spin_until_ge_i32_system(
                    flags_base + fx.Int64(tid) * fx.Int64(4), phase, acquire=not ACQP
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
                    if const_expr(not ACQP):
                        comm_ops.fence_system_acquire()
        fx.barrier()
        if const_expr(ACQP):
            # both blocks of the workgroup have seen every flag and signal: one invalidate for the CU and its L2
            if (fx.Int32(bid) % fx.Int32(2) == fx.Int32(0)) & (tid == fx.Int32(0)) & active:
                comm_ops.fence_system_acquire()
                rocdl.s_waitcnt(0)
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
            # bf16 rows: 16 bytes (8 values) a thread and unit
            rows = ptr_buf_tensor(s_base, fx.Int32, unit_elems=4)
            if const_expr(p2p_fallback):
                c_rows = ptr_buf_tensor(_uniform_i64(arg_comb_inp), fx.Int32, unit_elems=4)
        out = ptr_buf_tensor(arg_out, fx.BFloat16, unit_elems=8)
        v2f32 = T.vec(2, T.f32)

        def b16_load(rows_t, row, u):
            """Unit ``u`` of bf16 row ``row`` as 4 i32."""
            return fx.Vector(buf_copy_load(rows_t, row * fx.Int32(units) + u, fx.Int32, unit_elems=4))

        def b16_f32(words, use):
            """The 8 bf16 values of ``words`` in f32, zeros unless ``use``."""
            w = fx.Vector.from_elements([use.select(words[i], fx.Int32(0)) for i in range_constexpr(4)], fx.Int32)
            return w.bitcast(fx.BFloat16).to(fx.Float32)

        def b16_sum(sl, words, tok, u, direct=None):
            """f32 sum in slot order of a token's rows at unit ``u`` (``words[k]``: its S / R row); with
            ``direct``, a slot of the P2P fallback reads its row from comb_inp in its place."""
            acc = fx.Vector.filled(8, 0.0, fx.Float32)
            for k in range_constexpr(topk):
                ok = sl[k] >= fx.Int32(0)
                w = words[k]
                if const_expr(direct is not None):
                    d = direct[k]
                    wc = b16_load(c_rows, d.select(tok * fx.Int32(topk) + fx.Int32(k), fx.Int32(0)), u)
                    w = fx.Vector.from_elements([d.select(wc[i], w[i]) for i in range_constexpr(4)], fx.Int32)
                    ok = ok | d
                acc = acc + b16_f32(w, ok)
            return acc

        def b16_direct(sl):
            """(per-slot P2P flags, any of them): block-uniform."""
            direct = [sl[k] == fx.Int32(INV_P2P) for k in range_constexpr(topk)]
            any_direct = direct[0]
            for k in range_constexpr(1, topk):
                any_direct = any_direct | direct[k]
            return direct, any_direct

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
        if const_expr(LDF):
            # every load of a token (all chunks, all k) before its first convert / store; same sums, same order
            FULL = units % BLOCK == 0

            def tok_slots(tok):
                it = (tok - fx.Int32(bid)) // i32_nblocks
                sl = []
                for k in range_constexpr(topk):
                    idx = it * fx.Int32(topk) + fx.Int32(k)
                    vlo = fx.Int32(rocdl.readlane(T.i32, pv[0], idx & fx.Int32(WAVE - 1)))
                    vhi = fx.Int32(rocdl.readlane(T.i32, pv[1], idx & fx.Int32(WAVE - 1)))
                    sl.append((idx < fx.Int32(WAVE)).select(vlo, vhi))
                return sl

            def tok_loads(sl, u):
                per = []
                for k in range_constexpr(topk):
                    ok = sl[k] >= fx.Int32(0)
                    row0 = ok.select(sl[k], fx.Int32(0)) * fx.Int32(row_bytes)
                    raw = fx.Vector(buf_copy_load(rows, (row0 + u * fx.Int32(8)) // fx.Int32(8), fx.Int32, unit_elems=2))
                    sc = scales[row0 + fx.Int32(hidden) + u // fx.Int32(4)]
                    per.append((raw, sc, ok))
                return per

            def tok_reduce(per):
                acc = fx.Vector.filled(8, 0.0, fx.Float32)
                for k in range_constexpr(len(per)):
                    raw, sc, ok = per[k]
                    scale = (fx.Uint8(sc).to(fx.Uint32).bitcast(fx.Int32) << fx.Int32(23)).bitcast(fx.Float32)
                    parts = []
                    for word in range_constexpr(2):
                        lo = cvt_pk_f32_fp8(res=v2f32, src=raw[word], word_sel=False)
                        hi = cvt_pk_f32_fp8(res=v2f32, src=raw[word], word_sel=True)
                        parts.append(lo.shuffle(hi, [0, 1, 2, 3]))
                    vals = fx.Vector(fx.Vector(parts[0]).shuffle(fx.Vector(parts[1]), [0, 1, 2, 3, 4, 5, 6, 7]))
                    keep = ok.select(fx.Float32(1.0), fx.Float32(0.0))
                    acc = acc + vals * (scale * keep)
                return acc

            def tok_finish(tok, sl, per_chunks):
                for chunk in range_constexpr(chunks):
                    u = fx.Int32(chunk * BLOCK) + tid
                    acc = tok_reduce(per_chunks[chunk])
                    if const_expr(p2p_fallback):
                        direct = [sl[k] == fx.Int32(INV_P2P) for k in range_constexpr(topk)]
                        any_direct = direct[0]
                        for k in range_constexpr(1, topk):
                            any_direct = any_direct | direct[k]
                        if any_direct:
                            for k in range_constexpr(topk):
                                slot = direct[k].select(tok * fx.Int32(topk) + fx.Int32(k), fx.Int32(0))
                                pvals, pscale = fp8_row(c_rows, c_scales, slot * fx.Int32(row_bytes),
                                                        (u < fx.Int32(units)).select(u, fx.Int32(0)))
                                keep = direct[k].select(fx.Float32(1.0), fx.Float32(0.0))
                                acc = acc + pvals * (pscale * keep)
                    if const_expr(FULL):
                        buf_copy_store(out, tok * fx.Int32(units) + u, acc.to(fx.BFloat16), fx.BFloat16, unit_elems=8)
                    else:
                        if u < fx.Int32(units):
                            buf_copy_store(out, tok * fx.Int32(units) + u, acc.to(fx.BFloat16), fx.BFloat16,
                                           unit_elems=8)

            def b16_store(tok, u, acc):
                if const_expr(FULL):
                    buf_copy_store(out, tok * fx.Int32(units) + u, acc.to(fx.BFloat16), fx.BFloat16, unit_elems=8)
                else:
                    if u < fx.Int32(units):
                        buf_copy_store(out, tok * fx.Int32(units) + u, acc.to(fx.BFloat16), fx.BFloat16,
                                       unit_elems=8)

            def tok_finish_b16(tok, sl, per_chunks):
                if const_expr(p2p_fallback):
                    bdir, bany = b16_direct(sl)
                for chunk in range_constexpr(chunks):
                    u = fx.Int32(chunk * BLOCK) + tid
                    us = u if FULL else (u < fx.Int32(units)).select(u, fx.Int32(0))
                    if const_expr(p2p_fallback):
                        if bany:
                            b16_store(tok, u, b16_sum(sl, per_chunks[chunk], tok, us, bdir))
                        else:
                            b16_store(tok, u, b16_sum(sl, per_chunks[chunk], tok, us))
                    else:
                        b16_store(tok, u, b16_sum(sl, per_chunks[chunk], tok, us))

            for tok in range(bid, i32_tokens, i32_nblocks):
                sl = tok_slots(tok)
                per_chunks = []
                for chunk in range_constexpr(chunks):
                    u = fx.Int32(chunk * BLOCK) + tid
                    if const_expr(not FULL):
                        u = (u < fx.Int32(units)).select(u, fx.Int32(0))
                    if const_expr(quant_fp8):
                        per_chunks.append(tok_loads(sl, u))
                    else:
                        per_chunks.append(
                            [b16_load(rows, (sl[k] >= fx.Int32(0)).select(sl[k], fx.Int32(0)), u)
                             for k in range_constexpr(topk)]
                        )
                if const_expr(quant_fp8):
                    tok_finish(tok, sl, per_chunks)
                else:
                    tok_finish_b16(tok, sl, per_chunks)
        else:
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
                if const_expr(not quant_fp8 and p2p_fallback):
                    # own names: the fp8 branch below assigns direct / any_direct inside a dynamic if
                    bdir, bany = b16_direct(slots)
                for chunk in range_constexpr(chunks):
                    u = fx.Int32(chunk * BLOCK) + tid
                    if const_expr(not quant_fp8):
                        if u < fx.Int32(units):
                            words = [b16_load(rows, (slots[k] >= fx.Int32(0)).select(slots[k], fx.Int32(0)), u)
                                     for k in range_constexpr(topk)]
                            if const_expr(p2p_fallback):
                                if bany:
                                    acc = b16_sum(slots, words, tok, u, bdir)
                                    buf_copy_store(out, tok * fx.Int32(units) + u, acc.to(fx.BFloat16),
                                                   fx.BFloat16, unit_elems=8)
                                else:
                                    acc = b16_sum(slots, words, tok, u)
                                    buf_copy_store(out, tok * fx.Int32(units) + u, acc.to(fx.BFloat16),
                                                   fx.BFloat16, unit_elems=8)
                            else:
                                acc = b16_sum(slots, words, tok, u)
                                buf_copy_store(out, tok * fx.Int32(units) + u, acc.to(fx.BFloat16), fx.BFloat16,
                                               unit_elems=8)
                    else:
                        if u < fx.Int32(units):
                            acc = fx.Vector.filled(8, 0.0, fx.Float32)
                            for k in range_constexpr(topk):
                                ok = slots[k] >= fx.Int32(0)
                                safe = ok.select(slots[k], fx.Int32(0))
                                keep = ok.select(fx.Float32(1.0), fx.Float32(0.0))
                                vals, scale = fp8_row(rows, scales, safe * fx.Int32(row_bytes), u)
                                acc = acc + vals * (scale * keep)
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
        if (tid == fx.Int32(0)) & active:
            if const_expr(not P6S):
                comm_ops.fence_agent_release()
            # ACT: counted over the active blocks; every counter used is reset by its last arrival
            if const_expr(ACT):
                ncnt = nact
            else:
                ncnt = i32_nblocks
            if const_expr(FING):
                grp = fx.Int32(bid) // fx.Int32(FING)
                n_grp = (ncnt + fx.Int32(FING - 1)) // fx.Int32(FING)
                gsz = ncnt - grp * fx.Int32(FING)
                gsz = (gsz < fx.Int32(FING)).select(gsz, fx.Int32(FING))
                g_addr = fx.Int64(arg_fin) + fx.Int64(grp + fx.Int32(1)) * fx.Int64(BAR_STRIDE * 4)
                og = fx.Int32(comm_ops.atomic_add_agent(g_addr, fx.Int32(1)))
                glast = (og + fx.Int32(1)) % gsz == fx.Int32(0)
                lastf = fx.Int32(0)
                if const_expr(ACT == 2):
                    lastf = (glast & (n_grp == fx.Int32(1))).select(fx.Int32(1), fx.Int32(0))
                    if glast & (n_grp > fx.Int32(1)):
                        ot = fx.Int32(comm_ops.atomic_add_agent(arg_fin, fx.Int32(1)))
                        lastf = ((ot + fx.Int32(1)) % n_grp == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                else:
                    if glast:
                        if const_expr(ACT):
                            comm_ops.atomic_add_agent(g_addr, fx.Int32(0) - gsz)
                        ot = fx.Int32(comm_ops.atomic_add_agent(arg_fin, fx.Int32(1)))
                        lastf = ((ot + fx.Int32(1)) % n_grp == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                n_top = n_grp
            else:
                old = fx.Int32(comm_ops.atomic_add_agent(arg_fin, fx.Int32(1)))
                lastf = ((old + fx.Int32(1)) % ncnt == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                n_top = ncnt
            if lastf != fx.Int32(0):
                if const_expr(ACT == 1):
                    comm_ops.atomic_add_agent(arg_fin, fx.Int32(0) - n_top)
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
            if const_expr(ACT == 2):
                # every arrival of this call is in: zero what this block used (the next call is the next launch)
                if const_expr(FING):
                    if glast:
                        comm_ops.atomic_add_agent(g_addr, fx.Int32(0) - gsz)
                    if (lastf != fx.Int32(0)) & (n_grp > fx.Int32(1)):
                        comm_ops.atomic_add_agent(arg_fin, fx.Int32(0) - n_top)
                else:
                    if lastf != fx.Int32(0):
                        comm_ops.atomic_add_agent(arg_fin, fx.Int32(0) - n_top)

    # fmt: off
    @flyc.jit
    def launch(win: fx.Int64, arg_inv: fx.Int64, arg_out: fx.Int64, arg_comb_inp: fx.Int64,
        arg_fin: fx.Int64, arg_dev_comm: fx.Int64,
        i32_nblocks: fx.Int32, i32_tokens: fx.Int32, stream: fx.Stream):
    # fmt: on
        combine(win, arg_inv, arg_out, arg_comb_inp, arg_fin, arg_dev_comm,
                i32_nblocks, i32_tokens).launch(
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
