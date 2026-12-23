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
#
# This file is vendored from aiter, where it carries the notice below. It is
# reproduced here as the upstream attribution; the MIT grant above is mori's,
# and does not restate or replace it.
#
#     SPDX-License-Identifier: Apache-2.0
#     Copyright (c) 2025 FlyDSL Project Contributors
#
# Modified from aiter 095b681f9 aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py (kernel part; its
# SmallMRuntime is replaced by mori.ops.mega_moe.internode.small): the internode relay, return, streaming,
# relayed-first, warm-up, n-block and overlap changes applied as fixed source, the half last row chunk and the
# per-network prefetch ring / claim spread as compile arguments.
# ruff: noqa: SIM102
"""The node layer's small-input kernel of the internode op: quant, dispatch, GEMM1, GEMM2 and combine in one
launch over the 8 ranks of a node, plus the rail relay (the peer node's rows read from the wire as they land) and
the return of the relayed rows' sums (posted from the combine).

Dispatch publishes each route into its expert's fixed slot on the destination rank; the row itself goes once
per token and destination into a token-row region. The runtime (``internode.small``) owns the windows, the
protocol words and the dispatch table.
"""

import functools
from enum import IntEnum

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cvt_pk_f32_fp8
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..small import comm_ops
from ..small.fused_gemm import AddrBuffer, load_at, store_at
from ..small.gemm_ring import (
    gemm1_ring_lds_bytes,
    gemm2_ring_lds_bytes,
    make_ring_gemm1,
    make_ring_gemm2,
)
from ..small.kernels_common import ceildiv
from ..small.mxfp4_gemm_common import lds_typed_ptr
from ..small.scatter import (
    _SC0_SC1_CACHE,
    Stage2Meta,
    p2p_scatter_epilog,
)
from ..small.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from ..small.waveops import _wave_inclusive_scan_i32, _wave_reduce_max_i32

SMALL_M_MAX_MTPR = 512


def v41_shared_units(model_dim, inter_dim, g1_cols, g2_cols):
    """(GEMM1 units, GEMM2 units) of one shared-expert m-tile (aiter's; unused: no shared expert here)."""
    return inter_dim // g1_cols, model_dim // g2_cols


def _no_shared(*_a, **_k):
    raise NotImplementedError("the node kernel has no shared expert")


v41_shared_in_layout = v41_shared_lds_bytes = make_v41_shared_gemm1 = (
    make_v41_shared_gemm2
) = _no_shared


def _e8m0_round_up(local_max, max_pos_inv_bits):
    """aiter quant_utils.emit_mx_e8m0_scale(mode=RoundUp), inlined as is."""
    local_max = fx.Float32(local_max)
    inv_max_pos_f32 = fx.Int32(max_pos_inv_bits).bitcast(fx.Float32)
    working = local_max * inv_max_pos_f32
    working_i32 = working.bitcast(fx.Int32)
    mantissa = working_i32 & 0x7FFFFF
    biased_exp = (working_i32 >> 23) & 0xFF
    mant_nonzero = mantissa != 0
    exp_field = mant_nonzero.select(biased_exp + 1, biased_exp)
    return fx.min(fx.max(exp_field, 0), 0xFF).ir_value()


__all__ = ["DISPATCH_TABLE_SIZE", "DispatchSlot", "compile_mega_moe_stage1"]


class DispatchSlot(IntEnum):
    P2P_TOKEN = 0
    P2P_SCALE = 1
    P2P_WEIGHT = 2
    P2P_SRCMAP = 3
    P2P_RUNNING = 4
    P2P_COUNT_DONE = 5
    RUNNING = 9
    COUNT_DONE = 10
    LAUNCH_EPOCH = 12  # i32 epoch of the last launch, at index entry_slot
    WORK_HEAD = 13
    GROUP_DONE = 14
    # GEMM2 and combine.
    G2_AQ = 16
    G2_ASCALE = 17
    G2_BQ = 18
    G2_BSCALE = 19
    G2_STIDS = 21
    G2_SWEIGHTS = 22
    G2_P2P_COMB_INP = 24
    G2_CNT = 25
    G2_READY = 26
    FC_CNT = 28
    FC_XDB = 29
    FC_P2P_XDB = 30
    FC_INP = 31
    FC_OUT = 32
    FC_TRECV = 33
    PLAN_NV = 34  # i64 (launch_epoch << 32 | row-count bits | num_valid): plan flag that carries num_valid
    FC_XDB_OFF = 35  # byte offset of this rank's word in every peer's FC_XDB (rank * 8)
    # Byte offsets of the token-row regions (one row per source rank and token) from the payload rows
    # and from their scales; the same on every rank (symmetric heap).
    TOKEN_ROWS = 36
    TOKEN_SCALES = 37
    # Byte offset (the same on every rank) from FC_INP to the per-token GEMM2 completion counters: two
    # parity halves of mtpr i32 (tok_done).
    TOK_DONE_OFF = 38
    # V4.1-Flash shared_in (v41_shared kernels only; rank-local): the sync words (claim head, per m-tile GEMM1 counts
    # and ready epochs, _SH_*), and the shared expert's MXFP8 activation and its scales.
    SH_SYNC = 39
    SH_ACT = 40
    SH_ACT_SCALE = 41
    # local_counts: this rank's per-expert send counters (one i32 per global expert, and one more that counts the
    # experts with routes past _LOCAL_COUNT_ROUTE_ADDS).
    SEND_CNT = 42
    # the relay descriptor (int64 [32]): relay words 0..8, return words 16..31
    RELAY_DESC = 52
    # return streaming: group counts (rank-local), group tags (window), the peers' tag words
    RS_CNT = 53
    RS_XDB = 54
    RS_P2P_XDB = 55
    # front_split: the producers' counts, one i32 a column part, 128 B apart (rank-local)
    FS_CNT = 56


DISPATCH_TABLE_SIZE = max(DispatchSlot) + 1
# Words of the SH_SYNC area (int32): the GEMM1 and GEMM2 unit claim heads, then one GEMM1 count and one ready epoch
# per 32-row m-tile.
_SH_HEAD = 0
_SH_HEAD2 = 1
# GEMM1 units stay on the producer-free CUs' CTAs while those CTAs take them all in this many turns each.
_SH_FREE_ROUNDS = 2
_SH_CNT = 16
_SH_READY = _SH_CNT + SMALL_M_MAX_MTPR // 32
_SH_SYNC_WORDS = _SH_READY + SMALL_M_MAX_MTPR // 32


def _quantize_row_mx(row_rsrc, lane, chunks, fz_scale_n_i32, fp4=False, dim=None):
    """Quantize one bf16 row per wave to MXFP8 (MXFP4 with ``fp4``) in the fixed-slot payload layout.

    Chunk c of lane l holds elements [c*1024 + l*16, +16) as one i32x4 of FP8 (i32x2 of FP4), so a 32-element
    scale group is a lane pair. Lane w < fz_scale_n_i32 returns packed scale word w (groups 4w..4w+3), matching the
    [token, n/32] u8 scales. Matches quant.per_1x32_mx_quant for finite inputs.
    """
    # dim: row values; a last half chunk (dim % 1024 == 512) reads past the row bound (row_rsrc): zeros, unused
    dim = chunks * 1024 if dim is None else dim
    assert (
        fz_scale_n_i32 * 4 == dim // 32 and chunks == (dim + 1023) // 1024
    ), "1x32 scales must cover the row"
    raw = [
        load_at(row_rsrc, lane * fx.Int32(8) + fx.Int32(c * 512 + h * 4), fx.Int32, 4)
        for c in range(chunks)
        for h in range(2)
    ]
    row_values = []
    e8m0_chunks = []
    for c in range_constexpr(len(raw) // 2):
        values = [
            fx.Vector(raw[2 * c + h]).bitcast(fx.BFloat16).to(fx.Float32)
            for h in range(2)
        ]
        act = [values[h][e] for h in range(2) for e in range(8)]
        local_max = fx.Float32(1e-10)
        for v in act:
            local_max = local_max.maximumf(v.maximumf(fx.Float32(0.0) - v))
        group_max = local_max.maximumf(local_max.shuffle_xor(fx.Int32(1), fx.Int32(64)))
        # 1/max_pos bits of FP4_E2M1 / FP8_E4M3 (aiter quant_utils._DTYPE_CFG)
        e8m0 = fx.Int32(_e8m0_round_up(group_max, 0x3E2AAAAB if fp4 else 0x3B124925))
        if const_expr(fp4):
            raise NotImplementedError("a4w4 rows are not vendored")
        else:
            words = []
            quant_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
            scaled = [v * quant_scale for v in act]
            for word in range_constexpr(4):
                base = word * 4
                packed = fx.rocdl.cvt_pk_fp8_f32(
                    T.i32, scaled[base], scaled[base + 1], fx.Int32(0), 0
                )
                packed = fx.rocdl.cvt_pk_fp8_f32(
                    T.i32, scaled[base + 2], scaled[base + 3], packed, 1
                )
                words.append(packed)
        row_values.append(fx.Vector.from_elements(words, fx.Int32))
        e8m0_chunks.append(e8m0)
    # Scale word w = groups 4w..4w+3 = chunk w//8, pair lanes 8*(w%8) + 2k.
    word_chunk = lane >> fx.Int32(3)
    scale = fx.Int32(0)
    for c in range_constexpr(len(e8m0_chunks)):
        word = fx.Int32(0)
        for k in range_constexpr(4):
            source_lane = (lane & fx.Int32(7)) * fx.Int32(8) + fx.Int32(2 * k)
            byte = fx.Int32(
                fx.rocdl.ds_bpermute(T.i32, source_lane * fx.Int32(4), e8m0_chunks[c])
            )
            word = word | (byte << fx.Int32(8 * k))
        scale = (word_chunk == fx.Int32(c)).select(word, scale)
    return row_values, scale


def _dispatch_tables(addr_disp, uniform):
    """The dispatch table pointers the producers use, and the table loader (SGPRs when ``uniform``)."""
    disp = ptr_buf_tensor(addr_disp, fx.Int64)

    def dp(i):
        v = disp[fx.Int32(int(i))]
        return fx.Int64(comm_ops.wave_uniform_i64(v)) if const_expr(uniform) else v

    tables = {
        "rx": dp(DispatchSlot.P2P_TOKEN),
        "sc": dp(DispatchSlot.P2P_SCALE),
        "wts": dp(DispatchSlot.P2P_WEIGHT),
        "sm": dp(DispatchSlot.P2P_SRCMAP),
        "running": dp(DispatchSlot.P2P_RUNNING),
        "source_done": dp(DispatchSlot.P2P_COUNT_DONE),
        "producer_done": dp(DispatchSlot.GROUP_DONE),
    }
    return tables, dp


def _readlane_i64(v, lane):
    """The i64 ``v`` of lane ``lane``, wave-uniform."""
    # Raw v_readlane: FlyDSL has no lane-read API with a scalar result (fx.gpu.shuffle_idx is a ds_bpermute into a
    # VGPR, which would put every remote pointer the producer sends through back in VGPRs).
    lo = fx.Uint32(fx.rocdl.readlane(T.i32, fx.Uint32(fx.Uint64(v)), lane))
    hi = fx.Uint32(fx.rocdl.readlane(T.i32, fx.Uint32(fx.Uint64(v) >> 32), lane))
    return fx.Int64((fx.Uint64(hi) << 32) | fx.Uint64(lo))


# A launch of at most this many tokens a rank spreads each token over every wave of its producer CTA
# (_spread_token): the waves send to the destinations of their own top-k slots, so a token's rows leave from all of
# them instead of one wave.
_SPREAD_MAX_TOKENS = 4


def _spread_token(i32_cur_tok, dispatch_blocks):
    """Whether the producers spread each token over their waves (few tokens: one a producer CTA)."""
    return i32_cur_tok <= fx.Int32(min(_SPREAD_MAX_TOKENS, dispatch_blocks))


# smrelay (internode relay, ``forward(relay=True)``): tokens [first, rows) land from the rail during the launch. Descriptor
# (i64 words at RELAY_DESC's address, ``SmallMRuntime.set_relay``): the first relayed token, part 0's (ids / wts) flag
# words and generations, part 1's (fp8 rows) flag words and generations, the wire's fp8 payload and e8m0 scale planes
# (row t = token t), the flag words a part (QPs; QP q carries relayed rows [q c, q c + c), c = ceil(relayed / QPs)),
# 1 = wait for every word (0: the token's QP's only).
SMR_VER = 1
_SMR_RL = 1  # the kernel's relay tag (name ``_rl<tag>``): SMR_VER
_SMR_FIRST, _SMR_F0, _SMR_G0, _SMR_F1, _SMR_G1, _SMR_XQ, _SMR_XS, _SMR_NQ, _SMR_ALL = (
    range(9)
)
# the landing check (the words can be seen before the bytes written ahead of them): the index offset of a relayed token's
# weights, the counter of late reads
_SMR_WO, _SMR_LATE = 9, 10
# the index offset of a relayed token's ids: they land past every call's own ids, which the reducers still read when the
# peer, done with this call, sends the next one's
_SMR_IO = 11
_SMR_WORDS = (*range(12), 31)  # (31: the peer's live word)


def _smr_word(rl, i):
    """Word ``i`` of the relay descriptor at ``rl`` (or of its words loaded ahead: _smr_desc)."""
    if isinstance(rl, tuple):
        return rl[_SMR_WORDS.index(i)]
    return fx.Int64(ptr_buf_tensor(rl, fx.Int64)[fx.Int32(i)])


def _smr_desc(rl):
    """The relay words, loaded in one round (wave-uniform): none is loaded behind the landing."""
    words = [_smr_word(rl, i) for i in _SMR_WORDS]
    return tuple(fx.Int64(comm_ops.wave_uniform_i64(v)) for v in words)


def _smr_tag(seen, at):
    """The ids' tag from lane ``at``'s part 0 generation."""
    at = fx.Int32(rocdl.readfirstlane(T.i32, at))
    return _smret_fuse.id_tag(fx.Int32(rocdl.readlane(T.i32, seen, at)))


@flyc.jit
def _smr_wait(rl, source_token, lane, i32_cur_tok, lean=False):
    """A relayed token's wave spins until its flag words reach this rank's own generations (the peer posts once a
    call; lanes 0-31: part 0's words, 32-63: part 1's), then one system acquire orders its reads of the token.
    Returns the tag of its ids (_smret_fuse.id_tag; 0: an own token).
    """
    tag = fx.Int32(0)
    first = fx.Int32(_smr_word(rl, _SMR_FIRST))
    if source_token >= first:
        nq = fx.Int32(_smr_word(rl, _SMR_NQ))
        c = (i32_cur_tok - first + nq - fx.Int32(1)) // nq
        every = _smr_word(rl, _SMR_ALL) != fx.Int64(0)
        k = lane & fx.Int32(31)
        p1 = lane >= fx.Int32(32)
        seen = fx.Int32(0)
        if k < every.select(nq, fx.Int32(1)):
            word = fx.Int64(every.select(k, (source_token - first) // c)) * fx.Int64(8)
            flag = p1.select(_smr_word(rl, _SMR_F1), _smr_word(rl, _SMR_F0)) + word
            gen = fx.Int64(
                comm_ops.load_i64_global(
                    p1.select(_smr_word(rl, _SMR_G1), _smr_word(rl, _SMR_G0)) + word
                )
            )
            _smr_spin(flag, gen)
            if const_expr(not lean):  # (its reads bypass the caches)
                comm_ops.fence_system_acquire()
            seen = fx.Int32(gen)
        tag = _smr_tag(seen, every.select((source_token - first) // c, fx.Int32(0)))
    return tag


_LV_SPIN = 1 << 16  # land lv: polls before a mistagged L is taken as is (no hang)


@flyc.jit
def _lv_tag(addr, v, fv, cnt):
    """land lv: the peer's L word ``v`` (at ``addr``) holds (generation << 32) | L and its generation word
    (value ``fv``) can be seen first: re-read it system-coherent (s_sleep polls, bounded) until its tag is fv's low 32
    bits; ``cnt`` (one lane a wave) counts such a read at the word 63 words on (the window's lv words).
    """
    m32 = fx.Int64(0xFFFFFFFF)
    want = fv & m32
    if ((v >> fx.Int64(32)) & m32) != want:
        polls = fx.Int32(0)
        go = fx.Int32(1)
        while go != fx.Int32(0):
            fx.rocdl.s_sleep(1)
            v = fx.Int64(comm_ops.load_i64_acquire(addr))
            polls = polls + fx.Int32(1)
            go = (
                (polls < fx.Int32(_LV_SPIN)) & (((v >> fx.Int64(32)) & m32) != want)
            ).select(fx.Int32(1), fx.Int32(0))
        if cnt:
            comm_ops.atomic_add_agent(addr + fx.Int64(8 * 63), fx.Int32(1))
    return v


@flyc.jit
def _smr_wait_xs(rl, source_token, lane, i32_cur_tok):
    """A relayed token's wave spins until its flag words reach this rank's own generations (the peer posts once a
    call; lanes 0-31: part 0's words, 32-63: part 1's), then one system acquire orders its reads of the token.
    Returns the tag of its ids (_smret_fuse.id_tag; 0: an own token).
    """
    tag = fx.Int32(0)
    first = fx.Int32(_smr_word(rl, _SMR_FIRST))
    if source_token >= first:
        nq = fx.Int32(_smr_word(rl, _SMR_NQ))
        c = (i32_cur_tok - first + nq - fx.Int32(1)) // nq
        every = _smr_word(rl, _SMR_ALL) == fx.Int64(1)
        xs_ls = _smr_word(rl, _SMR_ALL) == fx.Int64(
            2
        )  # ret xs: chunks of the peer's live split
        k = lane & fx.Int32(31)
        p1 = lane >= fx.Int32(32)
        seen = fx.Int32(0)
        if k < every.select(
            p1.select(nq * fx.Int32(4), nq), fx.Int32(1)
        ):  # ret xs: part 1's chunk words
            word = fx.Int64(every.select(k, (source_token - first) // c)) * fx.Int64(8)
            xs_t = source_token - first  # ret xs: part 1's chunk word
            xs_c = c
            xs_pad = fx.Int32(0) != fx.Int32(0)
            if xs_ls & p1:  # the live split: L landed with part 0 QP 0's word
                xs_fv = _smr_spin(
                    _smr_word(rl, _SMR_F0),
                    fx.Int64(comm_ops.load_i64_global(_smr_word(rl, _SMR_G0))),
                )
                xs_r = i32_cur_tok - first
                xs_v = fx.Int64(comm_ops.load_i64_acquire(_smr_word(rl, 31)))
                xs_v = _lv_tag(
                    _smr_word(rl, 31), xs_v, xs_fv, lane == fx.Int32(32)
                )  # land lv: L's tag
                xs_lv = fx.Int32(xs_v)
                xs_lv = (xs_lv > fx.Int32(0)).select(xs_lv, fx.Int32(0))
                xs_lv = (xs_lv < xs_r).select(xs_lv, xs_r)
                xs_c = (xs_r + nq - fx.Int32(1)) // nq
                xs_c = (xs_c > fx.Int32(1)).select(xs_c, fx.Int32(1))
                xs_na = (xs_r + xs_c - fx.Int32(1)) // xs_c
                xs_na = (xs_na > fx.Int32(1)).select(xs_na, fx.Int32(1))
                xs_c = (xs_lv + xs_na - fx.Int32(1)) // xs_na
                xs_c = (xs_c > fx.Int32(1)).select(xs_c, fx.Int32(1))
                xs_pad = xs_t >= xs_lv
            xs_q = xs_t // xs_c
            xs_cc = (xs_c + fx.Int32(3)) // fx.Int32(4)
            xs_i = every.select(k, xs_q * fx.Int32(4) + (xs_t - xs_q * xs_c) // xs_cc)
            xs_w = fx.Int64(xs_i) * fx.Int64(8)
            xs_g = fx.Int64(xs_i // fx.Int32(4)) * fx.Int64(8)
            flag = p1.select(
                _smr_word(rl, _SMR_F1) + xs_w, _smr_word(rl, _SMR_F0) + word
            )
            gen = fx.Int64(
                comm_ops.load_i64_global(
                    p1.select(
                        _smr_word(rl, _SMR_G1) + xs_g, _smr_word(rl, _SMR_G0) + word
                    )
                )
            )
            gen = (xs_pad & p1).select(fx.Int64(0), gen)  # a pad row: no part 1 wait
            _smr_spin(flag, gen)
            comm_ops.fence_system_acquire()
            seen = fx.Int32(gen)
        tag = _smr_tag(seen, every.select((source_token - first) // c, fx.Int32(0)))
    return tag


_LV_SPIN = 1 << 16  # land lv: polls before a mistagged L is taken as is (no hang)


@flyc.jit
def _lv_tag(addr, v, fv, cnt):
    """land lv: the peer's L word ``v`` (at ``addr``) holds (generation << 32) | L and its generation word
    (value ``fv``) can be seen first: re-read it system-coherent (s_sleep polls, bounded) until its tag is fv's low 32
    bits; ``cnt`` (one lane a wave) counts such a read at the word 63 words on (the window's lv words).
    """
    m32 = fx.Int64(0xFFFFFFFF)
    want = fv & m32
    if ((v >> fx.Int64(32)) & m32) != want:
        polls = fx.Int32(0)
        go = fx.Int32(1)
        while go != fx.Int32(0):
            fx.rocdl.s_sleep(1)
            v = fx.Int64(comm_ops.load_i64_acquire(addr))
            polls = polls + fx.Int32(1)
            go = (
                (polls < fx.Int32(_LV_SPIN)) & (((v >> fx.Int64(32)) & m32) != want)
            ).select(fx.Int32(1), fx.Int32(0))
        if cnt:
            comm_ops.atomic_add_agent(addr + fx.Int64(8 * 63), fx.Int32(1))
    return v


@flyc.jit
def _smr_spin(addr_i64, val):
    """comm_ops.spin_until_ge_i64 with s_sleep(1) a poll."""
    cur = fx.Int64(comm_ops.load_i64_acquire(addr_i64))
    if fx.const_expr(0 > 0):
        polls = fx.Int32(0)
        while cur < fx.Int64(val):
            polls = polls + fx.Int32(1)
            if polls >= fx.Int32(0):
                comm_ops._device_trap()
            fx.rocdl.s_sleep(1)
            cur = fx.Int64(comm_ops.load_i64_acquire(addr_i64))
    else:
        while cur < fx.Int64(val):
            fx.rocdl.s_sleep(1)
            cur = fx.Int64(comm_ops.load_i64_acquire(addr_i64))
    return cur


def _smr_any(cond):
    """Whether ``cond`` holds in a lane of the wave (wave-uniform)."""
    return fx.Int64(rocdl.ballot(T.i64, cond)) != fx.Int64(0)


def _id16(v):
    """An exchanged id (its tag in the high half) or an own one, sign-extended."""
    return (fx.Int32(v) << fx.Int32(16)) >> fx.Int32(16)


@flyc.jit
def _smr_ids(rl, addr, route, on, tag):
    """Lane ``on``'s id at ``route``; a relayed token's is read until it holds ``tag`` (bounded; a late one counts)."""
    ids = AddrBuffer(addr)
    v = fx.Int32(load_at(ids, route, fx.Int32, 1, _SC0_SC1_CACHE))
    if (tag != fx.Int32(0)) & _smr_any(on & ((v >> fx.Int32(16)) != tag)):
        polls = fx.Int32(0)
        go = fx.Int32(1)
        while go != fx.Int32(0):
            fx.rocdl.s_sleep(1)
            v = fx.Int32(load_at(ids, route, fx.Int32, 1, _SC0_SC1_CACHE))
            polls = polls + fx.Int32(1)
            go = (
                _smr_any(on & ((v >> fx.Int32(16)) != tag))
                & (polls < fx.Int32(_smret_fuse.LAND_SPIN))
            ).select(fx.Int32(1), fx.Int32(0))
        if on & (tag != fx.Int32(0)):
            if fx.Int32(fx.thread_idx.x) % fx.Int32(64) == fx.Int32(0):
                comm_ops.atomic_add_agent(_smr_word(rl, _SMR_LATE), fx.Int32(1))
    return _id16(v)


def _smr_qrow(rl, source_token, fz_dim, dim):
    """The token's fp8 row in the wire plane; a half last chunk (``dim``, sm_half.half_src: k3) bounded at the row."""
    addr = _smr_word(rl, _SMR_XQ) + fx.Int64(source_token) * fx.Int64(fz_dim)
    return (
        AddrBuffer(addr, fx.Int32(fz_dim))
        if dim is not None and dim % 1024
        else AddrBuffer(addr)
    )


def _smr_quant(row_rsrc, lane, chunks, fz_scale_n_i32, dim):
    if dim is None:
        return _quantize_row_mx(row_rsrc, lane, chunks, fz_scale_n_i32)
    return _quantize_row_mx(row_rsrc, lane, chunks, fz_scale_n_i32, dim=dim)


def _smr_ks_part(rl, tok, first, rows, fz_dim, cuts, part):
    return AddrBuffer(_smr_ks_at(rl, tok, first, rows, fz_dim, cuts, part))


def _smr_ks_at(rl, tok, first, rows, fz_dim, cuts, part):
    """front_split: the address of a relayed token's bytes in column part ``part`` of the wire (legs._poster_ks: a QP's rows part by
    part, cut at the 1024-value chunks ``cuts``)."""
    nq = fx.Int32(_smr_word(rl, _SMR_NQ))
    nrel = rows - first
    c = (nrel + nq - fx.Int32(1)) // nq
    rel = tok - first
    r0 = (rel // c) * c
    n = nrel - r0
    n = (n < c).select(n, c)
    ends = [v * 1024 for v in (0, *cuts)] + [fz_dim]
    return (
        _smr_word(rl, _SMR_XQ)
        + fx.Int64(first + r0) * fx.Int64(fz_dim)
        + fx.Int64(n) * fx.Int64(ends[part])
        + fx.Int64(rel - r0) * fx.Int64(ends[part + 1] - ends[part])
    )


@flyc.jit
def _smr_wait_part(rl, tok, lane, rows, part):
    """front_split: the wave of relayed token ``tok`` spins until its QP's column part ``part`` landed."""
    first = fx.Int32(_smr_word(rl, _SMR_FIRST))
    nq = fx.Int32(_smr_word(rl, _SMR_NQ))
    c = (rows - first + nq - fx.Int32(1)) // nq
    q = fx.Int64((tok - first) // c) * fx.Int64(8)
    if lane == fx.Int32(0):
        gen = fx.Int64(comm_ops.load_i64_global(_smr_word(rl, _SMR_G1) + q))
        _smr_spin(_smr_word(rl, _SMR_F1) + q + fx.Int64(nq) * fx.Int64(8 * part), gen)


def _smr_wire(ctx, lane, chunks, fz_scale_n_i32, dim):
    """The wave's relayed token in the wire planes: its fp8 row (i32x4 a chunk; front_split: of its first column part,
    zeros past it) and scale words."""
    rl, source_token, fz_dim, fs, n_rows = ctx
    zeros = [Vec.filled(4, 0, fx.Int32) for _ in range_constexpr(chunks)]
    if const_expr(len(fs) > 0):
        first = fx.Int32(_smr_word(rl, _SMR_FIRST))
        q_row = _smr_ks_part(rl, source_token, first, n_rows, fz_dim, fs, 0)
        chunks = fs[0]
    else:
        q_row = _smr_qrow(rl, source_token, fz_dim, dim)
    s_row = AddrBuffer(
        _smr_word(rl, _SMR_XS) + fx.Int64(source_token) * fx.Int64(fz_dim // 32)
    )
    rows = [
        fx.Vector(
            load_at(
                q_row,
                lane * fx.Int32(4) + fx.Int32(c * 256),
                fx.Int32,
                4,
                _SC0_SC1_CACHE,
            )
        )
        for c in range_constexpr(chunks)
    ]
    scale = load_at(
        s_row,
        (lane < fx.Int32(fz_scale_n_i32)).select(lane, fx.Int32(0)),
        fx.Int32,
        1,
        _SC0_SC1_CACHE,
    )
    return rows + zeros[len(rows) :], fx.Int32(scale)


def _smr_unset(rows, scale, wt):
    """Whether a word of the lane still holds the landing sentinel (all ones: no finite value's)."""
    bad = (scale == fx.Int32(-1)) | (wt == fx.Int32(-1))
    for v in rows:
        for i in range_constexpr(4):
            bad = bad | (fx.Int32(v[i]) == fx.Int32(-1))
    return bad


@flyc.jit
def _smr_landed(ctx, land, lane, rows, scale, wt, chunks, fz_scale_n_i32, dim):
    """A relayed token's row, scales and weights, read again while a word holds the sentinel (bounded; a late one
    counts). ``land``: the weights' (address, index)."""
    rl, source_token = ctx[:2]
    if (source_token >= fx.Int32(_smr_word(rl, _SMR_FIRST))) & _smr_any(
        _smr_unset(rows, scale, wt)
    ):
        polls = fx.Int32(0)
        go = fx.Int32(1)
        while go != fx.Int32(0):
            fx.rocdl.s_sleep(1)
            rows, scale = _smr_wire(ctx, lane, chunks, fz_scale_n_i32, dim)
            wt = fx.Int32(
                load_at(AddrBuffer(land[0]), land[1], fx.Int32, 1, _SC0_SC1_CACHE)
            )
            polls = polls + fx.Int32(1)
            go = (
                _smr_any(_smr_unset(rows, scale, wt))
                & (polls < fx.Int32(_smret_fuse.LAND_SPIN))
            ).select(fx.Int32(1), fx.Int32(0))
        if lane == fx.Int32(0):
            comm_ops.atomic_add_agent(_smr_word(rl, _SMR_LATE), fx.Int32(1))
    return rows, scale, wt


@flyc.jit
def _smr_reset(land, lane, on, fz_dim, fz_k, fz_scale_n_i32, fs=()):
    """The sentinel back into a relayed token's row, scales and weights, once every wave has read them. The peer writes
    them next in the call after this one's return, which waits for this rank's source flags: the stores complete first.
    """
    relayed, q_row, s_row, addr_wts, route = land
    if on & (relayed != fx.Int32(0)):
        ones = Vec.filled(4, -1, fx.Int32)
        row = ptr_buf_tensor(q_row, fx.Int32, unit_elems=4)
        for c in range_constexpr(fs[0] if fs else (fz_dim + 1023) // 1024):
            if lane < fx.Int32(64 if (c + 1) * 1024 <= fz_dim else 32):
                buf_copy_store(
                    row,
                    lane + fx.Int32(c * 64),
                    ones,
                    fx.Int32,
                    unit_elems=4,
                    cache_modifier=_SC0_SC1_CACHE,
                )
        if lane < fx.Int32(fz_scale_n_i32):
            buf_copy_store(
                ptr_buf_tensor(s_row, fx.Int32),
                lane,
                fx.Int32(-1),
                fx.Int32,
                cache_modifier=_SC0_SC1_CACHE,
            )
        if lane < fx.Int32(fz_k):
            buf_copy_store(
                ptr_buf_tensor(addr_wts, fx.Int32),
                route,
                fx.Int32(-1),
                fx.Int32,
                cache_modifier=_SC0_SC1_CACHE,
            )


@flyc.jit
def _smr_row(ctx, row_rsrc, lane, chunks, fz_scale_n_i32, fp4=False, dim=None):
    """``_quantize_row_mx``'s result for the wave's token: a relayed token's straight from the wire planes (chunk c of
    lane l = fp8 values [c*1024 + l*16, +16), scale word w = bytes [4w, 4w + 4) of its scale row), others quantized.
    ``dim`` (sm_half.half_src): a half last chunk's lanes >= 32 read zeros (not stored).
    """
    rl, source_token, fz_dim, _, _ = ctx
    assert not fp4, "relay: fp8 rows"
    first = fx.Int32(_smr_word(rl, _SMR_FIRST))
    row_values = [Vec.filled(4, 0, fx.Int32) for _ in range_constexpr(chunks)]
    scale = fx.Int32(0)
    if source_token >= first:
        row_values, scale = _smr_wire(ctx, lane, chunks, fz_scale_n_i32, dim)
    else:
        row_values, scale = _smr_quant(row_rsrc, lane, chunks, fz_scale_n_i32, dim)
    return row_values, scale


# smret (``forward(relay=2)``): the reducers of relayed tokens write the return's fp8 wire, the last
# reducer workgroup of a QP posts it. Descriptor words [16, 31) of RELAY_DESC (``SmallMRuntime.set_ret``).
from ...internode import post as _smret_fuse  # noqa: E402
from ..small.buffer_ops import buffer_store as _smret_bst  # noqa: E402
from ..small.buffer_ops import (  # noqa: E402
    create_buffer_resource_from_addr as _smret_rsrc,
)

_SMRET_DBG = 0  # (debug: 0)
_SMRET_BF = 1  # the relayed rows' bf16 sums on the wire (one plane)
_SMRET_LB = (
    1  # relayed rows below the peer's live count L only (word 31: L's landed word)
)
_SMRET_LS = (
    1  # the QPs with capacity rows split the live relayed rows (fuse._live_split)
)
_SMRET_LT = (
    1  # land lv: L's word holds (generation << 32) | L, the tag checked (_lv_tag)
)
(
    _RT_FIRST,
    _RT_NQ,
    _RT_RQ,
    _RT_RS,
    _RT_CNT,
    _RT_GEN,
    _RT_REQ,
    _RT_FDESC,
    _RT_DC,
    _RT_OQ,
    _RT_DQ,
    _RT_OS,
    _RT_DS,
    _RT_FLAG,
    _RT_BF,
    _RT_LV,
) = range(16, 32)
_RT_CNT_STRIDE = 128  # bytes between the QPs' counters


def _smret_rows(first, rows, nq, q):
    """QP q's first relayed row (relative to ``first``) and its rows: c = ceil((rows - first) / nq) a QP."""
    nrel = rows - first
    c = (nrel + nq - fx.Int32(1)) // nq
    left = nrel - q * c
    left = (left > fx.Int32(0)).select(left, fx.Int32(0))
    return q * c, (left < c).select(left, c)


def _smret_items(w, i0, i1, nw):
    """Items of [i0, i1) that worker ``w`` reduces (items w, w + nw, ...)."""
    j0 = (i0 > w).select((i0 - w + nw - fx.Int32(1)) // nw, fx.Int32(0))
    j1 = (i1 > w).select((i1 - w + nw - fx.Int32(1)) // nw, fx.Int32(0))
    return j1 - j0


def _smret_end(rd, first, rows, lane):
    """_SMRET_LB: the end of the live relayed tokens: all of them (every rank runs its call's n rows live). Not the
    peer's landed count: a reducer that starts late could read the one of the peer's next call.
    """
    return rows


def _smret_live(first, end, r0, n):
    """A QP's live rows: its rows [r0, r0 + n) (relative to ``first``) below ``end``."""
    nl = end - first - r0
    nl = (nl > fx.Int32(0)).select(nl, fx.Int32(0))
    return (nl < n).select(nl, n)


def _smret_lrows(first, rows, end, nq, q):
    """_SMRET_LB: QP q's live rows (r0 relative to ``first``, n): its capacity rows cut at ``end``; _SMRET_LS: the
    split of the live rows themselves (fuse._live_split, as the peer's retw adds them).
    """
    if _SMRET_LS:
        return _smret_fuse._live_split(end - first, rows - first, nq, q)
    r0, n = _smret_rows(first, rows, nq, q)
    return r0, _smret_live(first, end, r0, n)


def _smret_nd(nl, nr):
    """_fpost's ``nd`` (_SMRET_LB): a QP without live rows posts its generation word only."""
    return (nl > fx.Int32(0)).select(fx.Int32(nr), fx.Int32(0)) if _SMRET_LB else None


def _smret_setup(rd, lane, rows):
    """Before the reducer loop: the first relayed token, the sent planes' resources, whether the relayed bf16 rows
    are stored (checks), lane q's QP tokens [lo, hi) (empty for q >= QPs; _SMRET_LB: live ones), the live end.
    """
    first = fx.Int32(_smr_word(rd, _RT_FIRST))
    if not _SMRET_LB:
        r0, n = _smret_rows(first, rows, fx.Int32(_smr_word(rd, _RT_NQ)), lane)
        return (
            first,
            _smret_rsrc(_smr_word(rd, _RT_RQ)),
            _smret_rsrc(_smr_word(rd, _RT_RS)),
            _smr_word(rd, _RT_BF) != fx.Int64(0),
            first + r0,
            first + r0 + n,
            rows,
        )
    end = _smret_end(rd, first, rows, lane)
    r0, n = _smret_lrows(first, rows, end, fx.Int32(_smr_word(rd, _RT_NQ)), lane)
    return (
        first,
        _smret_rsrc(_smr_word(rd, _RT_RQ)),
        _smret_rsrc(_smr_word(rd, _RT_RS)),
        _smr_word(rd, _RT_BF) != fx.Int64(0),
        first + r0,
        first + r0 + n,
        end,
    )


@flyc.jit
def _smret_row(first, rq, rs, acc, tok, col, n_out):
    """Relayed token ``tok``: the lane's 8 values (bf16 of ``acc``, i32 ``col`` of the row) as the fp8 wire, row
    tok - first of the sent planes ``rq`` / ``rs``, written through."""
    if tok >= first:
        r = tok - first
        if const_expr(_SMRET_BF):
            if const_expr(not _SMRET_DBG & 2):
                _smret_bst(
                    acc.to(fx.BFloat16).bitcast(fx.Int32),
                    rq,
                    r * fx.Int32(2 * n_out) + col * fx.Int32(4),
                    cache_modifier=_smret_fuse.WT,
                    offset_is_bytes=True,
                )
        else:
            words, e8m0 = _smret_fuse._quant_vals(
                acc.to(fx.BFloat16).bitcast(fx.Int32).ir_value()
            )
            if const_expr(not _SMRET_DBG & 2):
                _smret_bst(
                    fx.Vector.from_elements(words, fx.Int32),
                    rq,
                    r * fx.Int32(n_out) + col * fx.Int32(2),
                    cache_modifier=_smret_fuse.WT,
                    offset_is_bytes=True,
                )
                _smret_bst(
                    e8m0.to(fx.Int8),
                    rs,
                    r * fx.Int32(n_out // 32) + col // fx.Int32(16),
                    cache_modifier=_smret_fuse.WT,
                    offset_is_bytes=True,
                )


@flyc.jit
def _smret_arrive(rd, lane, wave, widx, nred, rows, end, chunks, n_out, first, mine):
    """After reducer workgroup ``widx``'s items: each wave's count of QP q's items (lane q, ``mine``, counted in the
    loop) must equal the item-stride arithmetic (else trap); a workgroup with relayed items waits for its wire
    stores, then wave 0 adds its 4 waves' items to the QPs' counters (an agent atomic a QP) and posts the QPs it
    completes."""
    nq = fx.Int32(_smr_word(rd, _RT_NQ))
    nw = nred * fx.Int32(4)
    w0 = widx * fx.Int32(4)
    if const_expr(_SMRET_LB):  # its live rows
        r0, n = _smret_lrows(first, rows, end, nq, lane)
    else:
        r0, n = _smret_rows(first, rows, nq, lane)
    i0 = (first + r0) * fx.Int32(chunks)
    i1 = i0 + n * fx.Int32(chunks)
    if const_expr(_SMRET_DBG & 8):
        mine = mine + fx.Int32(1)
    if (
        _smret_items(w0 + wave, i0, i1, nw) != mine
    ):  # aiter's reducer loop is not the stride counted here
        _smret_fuse._trap()
    rel = fx.Int32(0)  # this workgroup's relayed items (workgroup-uniform)
    for v in range_constexpr(4):
        rel = rel + _smret_items(
            w0 + fx.Int32(v), first * fx.Int32(chunks), end * fx.Int32(chunks), nw
        )
    if const_expr(not _SMRET_DBG & 4):
        if rel > fx.Int32(0):
            _smret_fuse._vm_wait()  # this wave's wire stores (written through) completed
            fx.barrier()
            if wave == fx.Int32(0):
                k = fx.Int32(0)
                for v in range_constexpr(4):
                    k = k + _smret_items(w0 + fx.Int32(v), i0, i1, nw)
                tot = n * fx.Int32(chunks)
                hit = fx.Int32(0)
                if (lane < nq) & (k > fx.Int32(0)):
                    old = fx.Int32(
                        comm_ops.atomic_add_agent(
                            _smr_word(rd, _RT_CNT)
                            + fx.Int64(lane) * fx.Int64(_RT_CNT_STRIDE),
                            k,
                        )
                    )
                    if (
                        old + k > tot
                    ):  # a counter left over (aborted call) or counted twice
                        _smret_fuse._trap()
                    hit = (old + k == tot).select(fx.Int32(1), fx.Int32(0))
                mask = fx.Int64(rocdl.ballot(T.i64, hit != fx.Int32(0)))
                if mask != fx.Int64(0):
                    for q in range(fx.Int32(0), nq, fx.Int32(1)):
                        if ((mask >> fx.Int64(q)) & fx.Int64(1)) != fx.Int64(0):
                            _smret_post(rd, lane, q, first, rows, end, nq, n_out)
    if const_expr(
        _SMRET_LB and not _SMRET_DBG & 4
    ):  # QPs with rows but no live row: their word only, once
        if (widx == fx.Int32(0)) & (wave == fx.Int32(0)):
            for q in range(fx.Int32(0), nq, fx.Int32(1)):
                rz0, nz = _smret_rows(first, rows, nq, q)
                rl0, nl = _smret_lrows(first, rows, end, nq, q)
                if (nz > fx.Int32(0)) & (nl == fx.Int32(0)):
                    _smret_post(rd, lane, q, first, rows, end, nq, n_out)


@flyc.jit
def _smret_post(rd, lane, q, first, rows, end, nq, n_out):
    """QP q's post (wave 0): rows [r0, r0 + n) of rq / rs and the generation word, as fuse.build_ret's poster; no
    CQ drain here (credit False: the fast post's tail drains)."""
    slot = fx.Int64(q) * fx.Int64(8)
    gen = _smr_word(rd, _RT_GEN) + slot
    g = fx.Int64(comm_ops.load_i64_global(gen)) + fx.Int64(1)
    if const_expr(_SMRET_LB):
        r0, n = _smret_lrows(first, rows, end, nq, q)
    else:
        r0, n = _smret_rows(first, rows, nq, q)
    if const_expr(_SMRET_BF):
        regs = [(_smr_word(rd, _RT_OQ), _smr_word(rd, _RT_DQ), fx.Int64(2 * n_out))]
    else:
        regs = [
            (_smr_word(rd, _RT_OQ), _smr_word(rd, _RT_DQ), fx.Int64(n_out)),
            (_smr_word(rd, _RT_OS), _smr_word(rd, _RT_DS), fx.Int64(n_out // 32)),
        ]
    req = fx.Int64(0)
    if const_expr(not _SMRET_DBG & 1):
        req = _smret_fuse._fpost(
            None,
            _smr_word(rd, _RT_FDESC),
            q,
            lane,
            n,
            r0,
            regs,
            _smr_word(rd, _RT_FLAG) + slot,
            g,
            False,
            fx.Int64(0),
            g,
            credit=False,
            nd=_smret_nd(n, len(regs)),
        )
    if lane == fx.Int32(0):
        comm_ops.store_i64_global(_smr_word(rd, _RT_REQ) + slot, fx.Int64(req))
        comm_ops.store_i64_global(gen, g)
        comm_ops.store_i32_global_system_monotonic(
            _smr_word(rd, _RT_CNT) + fx.Int64(q) * fx.Int64(_RT_CNT_STRIDE), fx.Int32(0)
        )


# rs (rs_patch): return streaming. RS_XDB (i64 [16], symmetric): byte p of word g = peer p's tag of
# group g (_rs_tag << 1 | its fp8 rows bit). RS_CNT (i32 [16]): GEMM2 units done a group (zeroed by the last ticket).
from ..small.buffer_ops import buffer_store as _rs_bst  # noqa: E402
from ..small.buffer_ops import (  # noqa: E402
    create_buffer_resource_from_addr as _rs_rsrc,
)

RS_STREAM = 3  # bits: 1 streaming reducers, 2 chunk-major return + group posts
RS_STAMP = 0  # device clock stamps (_rs_stamp)
RS_SPIN = 0  # debug: an RS spin traps after this many polls (0: unbounded)
RS_DBG = 0  # measurement: 1 = GEMM2's counts / tags only (the plain reducers), 2 = no drain before a count, 4 = S2
RS_GW = 0  # GEMM2: each wave counts its own stores (no barrier)
RS_MIN = 128  # rs min: smallest fz_mtpr with rs
_RS_CNT0 = 256  # i32 index of the stamp counters
_RS_CHK = -72340172838076674  # RS_XDB word bits compared (the tags of 8 peers)


def _rs_tag(epoch):
    """The launch's group tag (7 bits, never 0)."""
    return (epoch & fx.Int32(0x3F)) | fx.Int32(0x40)


def _rs_stamp(st, w):
    comm_ops.store_i64_global(st + fx.Int64(w) * fx.Int64(8), comm_ops.memrealtime())


@flyc.jit
def _rs_cnt_stamp(st, j, total, word, word0):
    """Stamps: counter j + 1; the first add stamps ``word0`` (>= 0), the one that reaches ``total`` ``word`` (rewinds)."""
    cnt = st + fx.Int64(4 * _RS_CNT0) + fx.Int64(j) * fx.Int64(4)
    old = fx.Int32(comm_ops.atomic_add_agent(cnt, fx.Int32(1)))
    if (old == fx.Int32(0)) & (fx.Int32(word0) >= fx.Int32(0)):
        _rs_stamp(st, word0)
    if old + fx.Int32(1) == fx.Int32(total):
        _rs_stamp(st, word)
        comm_ops.atomic_add_agent(cnt, fx.Int32(0) - fx.Int32(total))


def _rs_tag_peers(p2p, off, val, npes):
    """``val``'s low byte at byte ``off`` of every node peer's RS_XDB (system coherent)."""
    for p in range_constexpr(npes):
        peer = fx.Int64(ptr_buf_tensor(p2p, fx.Int64)[fx.Int32(p)])
        _rs_bst(
            val.to(fx.Int8),
            _rs_rsrc(peer),
            off,
            cache_modifier=17,
            offset_is_bytes=True,
        )


@flyc.jit
def _rs_grp_done(cnt, p2p, xb, g, total, val, npes, st):
    """GEMM2 thread 0, a unit of group ``g`` over (its stores completed): the add that completes the group (``total``
    units) tags byte ``xb`` of word g of every node peer's RS_XDB with ``val``. The last ticket zeroes the counts
    (RS_DBG 1: the completing add rewinds them)."""
    c = cnt + fx.Int64(g) * fx.Int64(4)
    old = fx.Int32(comm_ops.atomic_add_agent(c, fx.Int32(1)))
    if old + fx.Int32(1) > total:  # a count left over (aborted launch)
        comm_ops._device_trap()
    if (
        old + fx.Int32(1) == total
    ):  # rows in the uncached heap: their stores' completion made them visible (no L2 writeback)
        _rs_tag_peers(p2p, g * fx.Int32(8) + xb, val, npes)
        if const_expr(RS_DBG & 1):
            comm_ops.atomic_add_agent(c, fx.Int32(0) - total)
        if const_expr(RS_STAMP):
            _rs_stamp(st, fx.Int32(8) + g)


def _rs_off(c, g, tb, nred):
    """CTA c's first token block of group g (the blocks [g tb, g tb + tb) dealt round robin over nred CTAs); < tb:
    the CTA has items of g."""
    d = (g * tb) % nred
    return (c - d + nred) % nred


@flyc.jit
def _rs_pick(xdb, lane, todo, tg, npes, nch, pick):
    """Wave 0 of a reducer CTA: spin until groups of ``todo`` hold every peer's tag ``tg``; drop the CU's L1 and
    store their mask | the peers' fp8 bits << 16 (a peer's bit is the same in every group) at LDS ``pick``.
    """
    inl = lane < fx.Int32(nch)
    addr = xdb + fx.Int64(inl.select(lane, fx.Int32(0))) * fx.Int64(8)
    want = (fx.Int64(tg) << fx.Int64(1)) * fx.Int64(0x0101010101010101)
    chk = fx.Int64(_RS_CHK)
    w = fx.Int64(comm_ops.load_i64_acquire(addr))
    av = (
        fx.Int32(
            fx.Int64(rocdl.ballot(T.i64, (((w ^ want) & chk) == fx.Int64(0)) & inl))
        )
        & todo
    )
    polls = fx.Int32(0)
    while av == fx.Int32(0):
        fx.rocdl.s_sleep(2)
        if const_expr(RS_SPIN > 0):
            polls = polls + fx.Int32(1)
            if polls >= fx.Int32(RS_SPIN):
                comm_ops._device_trap()
        w = fx.Int64(comm_ops.load_i64_acquire(addr))
        av = (
            fx.Int32(
                fx.Int64(rocdl.ballot(T.i64, (((w ^ want) & chk) == fx.Int64(0)) & inl))
            )
            & todo
        )
    g = _rs_low(av, nch)
    fb = fx.Int32(0)
    for p in range_constexpr(npes):
        bp = fx.Int64(
            rocdl.ballot(T.i64, ((w >> fx.Int64(8 * p)) & fx.Int64(1)) != fx.Int64(0))
        )
        fb = fb | (fx.Int32((bp >> fx.Int64(g)) & fx.Int64(1)) << fx.Int32(p))
    comm_ops.invalidate_l1()
    if lane == fx.Int32(0):
        fx.ptr_store(av | (fb << fx.Int32(16)), pick)


def _rs_low(m, nch):
    """The lowest set bit of ``m`` (< nch bits; 0 if none)."""
    g = fx.Int32(0)
    for i in range_constexpr(nch):
        g = (((m >> fx.Int32(nch - 1 - i)) & fx.Int32(1)) != fx.Int32(0)).select(
            fx.Int32(nch - 1 - i), g
        )
    return g


_RS_AK = 0  # LDS bytes of the S2 arrival slots [2][4 waves][8 QPs] i32 (the GEMM2 compute slab: free in the combine)


def _rs_qp0(rd, first, rows, end):
    """rs S2: QP 0's rows c0 (>= 1; a relayed token's QP is rel // c0) and the relayed rows the QPs carry."""
    nq = fx.Int32(_smr_word(rd, _RT_NQ))
    if const_expr(_SMRET_LB):
        r0, c0 = _smret_lrows(first, rows, end, nq, fx.Int32(0))
    else:
        r0, c0 = _smret_rows(first, rows, nq, fx.Int32(0))
    return (c0 > fx.Int32(1)).select(c0, fx.Int32(1)), end - first


@flyc.jit
def _rs_row(first, rq, acc, tok, col, n_out, c0, nt):
    """smret's bf16 wire of a relayed token, chunk-major in its QP's rows: [r0, r0 + n) hold [group][row][1 KB]."""
    if tok >= first:
        rel = tok - first
        r0 = (rel // c0) * c0
        n = nt - r0
        n = (n < c0).select(n, c0)
        g = col // fx.Int32(256)
        off = (
            r0 * fx.Int32(2 * n_out)
            + g * n * fx.Int32(1024)
            + (rel - r0) * fx.Int32(1024)
            + (col - g * fx.Int32(256)) * fx.Int32(4)
        )
        if const_expr(not _SMRET_DBG & 2):
            _smret_bst(
                acc.to(fx.BFloat16).bitcast(fx.Int32),
                rq,
                off,
                cache_modifier=_smret_fuse.WT,
                offset_is_bytes=True,
            )


@flyc.jit
def _rs_arrive(rd, lane, wave, g, k, lo, hi, ab):
    """rs S2, after a reducer CTA's items of group g: each wave waits for its wire stores and leaves its items of QP q
    (lane q, ``k``) in LDS buffer ``ab``; wave 0 adds the CTA's sum to the (QP, group) count, one agent atomic a QP
    (trap past the QP's rows). Returns the other buffer."""
    nb = ab
    if const_expr(not _SMRET_DBG & 4):
        if fx.Int64(rocdl.ballot(T.i64, k > fx.Int32(0))) != fx.Int64(0):
            if const_expr(not RS_DBG & 4):
                _smret_fuse._vm_wait()
        if lane < fx.Int32(8):
            fx.ptr_store(
                k,
                lds_typed_ptr(
                    fx.Int32(_RS_AK)
                    + ((ab * fx.Int32(4) + wave) * fx.Int32(8) + lane) * fx.Int32(4),
                    T.i32,
                    align=4,
                ),
            )
        fx.barrier()
        if (wave == fx.Int32(0)) & (lane < fx.Int32(8)):
            t = fx.Int32(0)
            for v in range_constexpr(4):
                t = t + fx.Int32(
                    fx.ptr_load(
                        lds_typed_ptr(
                            fx.Int32(_RS_AK)
                            + ((ab * fx.Int32(4) + fx.Int32(v)) * fx.Int32(8) + lane)
                            * fx.Int32(4),
                            T.i32,
                            align=4,
                        )
                    ).ir_value()
                )
            if t > fx.Int32(0):
                c = (
                    _smr_word(rd, _RT_CNT)
                    + fx.Int64(lane) * fx.Int64(_RT_CNT_STRIDE)
                    + fx.Int64(g) * fx.Int64(4)
                )
                old = fx.Int32(comm_ops.atomic_add_agent(c, t))
                if old + t > hi - lo:
                    _smret_fuse._trap()
        nb = fx.Int32(1) - ab
    return nb


@flyc.jit
def _rs_poster(rd, lane, wave, ticket, rows, n_out, nch, st):
    """rs S2: wave ``wave`` of poster ticket ``ticket`` owns QP q = 4 ticket + wave (its context's only poster): each
    group of its rows [r0, r0 + n) as its (QP, group) count completes (a WRITE of n KB at r0 2H + g n KB; the groups
    complete at one poll in one post), then the
    generation word (RC order: after every group); then the request / generation, the counts zeroed. A QP with
    capacity rows but no live row (_SMRET_LB) posts its word only."""
    q = ticket * fx.Int32(4) + wave
    nq = fx.Int32(_smr_word(rd, _RT_NQ))
    if const_expr(_SMRET_DBG & 4):  # debug: no arrivals, no posts
        nq = fx.Int32(0)
    if q < nq:
        first = fx.Int32(_smr_word(rd, _RT_FIRST))
        end = rows
        if const_expr(_SMRET_LB):
            end = _smret_end(rd, first, rows, lane)
            r0, n = _smret_lrows(first, rows, end, nq, q)
        else:
            r0, n = _smret_rows(first, rows, nq, q)
        rz0, nz = _smret_rows(first, rows, nq, q)
        if (nz > fx.Int32(0)) | (n > fx.Int32(0)):
            slot = fx.Int64(q) * fx.Int64(8)
            gen = _smr_word(rd, _RT_GEN) + slot
            gv = fx.Int64(comm_ops.load_i64_global(gen)) + fx.Int64(1)
            inl = lane < fx.Int32(nch)
            ca = (
                _smr_word(rd, _RT_CNT)
                + fx.Int64(q) * fx.Int64(_RT_CNT_STRIDE)
                + fx.Int64(inl.select(lane, fx.Int32(0))) * fx.Int64(4)
            )
            base = fx.Int64(r0) * fx.Int64(2 * n_out)
            todo = (n > fx.Int32(0)).select(fx.Int32((1 << nch) - 1), fx.Int32(0))
            polls = fx.Int32(0)
            while todo != fx.Int32(0):
                cv = fx.Int32(comm_ops.load_i32_global_agent(ca))
                rdy = fx.Int32(fx.Int64(rocdl.ballot(T.i64, (cv == n) & inl))) & todo
                gl = fx.Int32(
                    0
                )  # lane i: the i-th complete group (a WRITE each, one post)
                nr = fx.Int32(0)
                for i in range_constexpr(nch):
                    b = ((rdy >> fx.Int32(i)) & fx.Int32(1)) != fx.Int32(0)
                    gl = (b & (nr == lane)).select(fx.Int32(i), gl)
                    nr = nr + b.select(fx.Int32(1), fx.Int32(0))
                off = base + fx.Int64(gl) * fx.Int64(n) * fx.Int64(1024)
                if rdy == fx.Int32(0):
                    fx.rocdl.s_sleep(1)
                    if const_expr(RS_SPIN > 0):
                        polls = polls + fx.Int32(1)
                        if polls >= fx.Int32(RS_SPIN):
                            comm_ops._device_trap()
                else:
                    if const_expr(not _SMRET_DBG & 1):
                        _smret_fuse._fpost(
                            None,
                            _smr_word(rd, _RT_FDESC),
                            q,
                            lane,
                            n,
                            fx.Int32(0),
                            [
                                (
                                    _smr_word(rd, _RT_OQ) + off,
                                    _smr_word(rd, _RT_DQ) + off,
                                    fx.Int64(1024),
                                )
                            ],
                            _smr_word(rd, _RT_FLAG) + slot,
                            gv,
                            False,
                            fx.Int64(0),
                            gv,
                            credit=False,
                            nd=nr,
                            tail=False,
                        )
                    if const_expr(RS_STAMP):
                        if (lane < nr) & (q == fx.Int32(0)):
                            _rs_stamp(st, fx.Int32(56) + gl)
                    todo = todo & (fx.Int32(-1) ^ rdy)
            req = fx.Int64(0)
            if const_expr(not _SMRET_DBG & 1):
                req = _smret_fuse._fpost(
                    None,
                    _smr_word(rd, _RT_FDESC),
                    q,
                    lane,
                    fx.Int32(0),
                    fx.Int32(0),
                    [
                        (
                            _smr_word(rd, _RT_OQ),
                            _smr_word(rd, _RT_DQ),
                            fx.Int64(2 * n_out),
                        )
                    ],
                    _smr_word(rd, _RT_FLAG) + slot,
                    gv,
                    False,
                    fx.Int64(0),
                    gv,
                    credit=False,
                    nd=fx.Int32(0),
                )
            if lane == fx.Int32(0):
                comm_ops.store_i64_global(_smr_word(rd, _RT_REQ) + slot, fx.Int64(req))
                comm_ops.store_i64_global(gen, gv)
                if const_expr(RS_STAMP):
                    if q == fx.Int32(0):
                        _rs_stamp(st, 72)
            if inl:
                comm_ops.store_i32_global_system_monotonic(ca, fx.Int32(0))


# dsa warm (dsa_patch): an LDS read another wave writes (no hoist / merge)
from flydsl._mlir.dialects import llvm as _dsa_llvm  # noqa: E402


def _dsa_peek_i32(addr_i32):
    return fx.Int32(
        _dsa_llvm.InlineAsmOp(
            T.i32,
            [fx.Int32(addr_i32).ir_value()],
            "ds_read_b32 $0, $1\ns_waitcnt lgkmcnt(0)",
            "=v,v",
            has_side_effects=True,
        ).result
    )


# rg (rg_patch): per-unit GEMM2 stamps in the RS stamp buffer
RG_UST = 0
_RG_MT0 = 256  # word of m-tile 0's GEMM1 ready
_RG_U0 = 320  # word of CTA 0's first GEMM2 claim (8 claims a CTA, 4 words each)


def _rg_st(st, w):
    comm_ops.store_i64_global(st + fx.Int64(w) * fx.Int64(8), comm_ops.memrealtime())


def _rg_slot(cta, k):
    kk = (k < fx.Int32(8)).select(k, fx.Int32(7))
    return fx.Int32(_RG_U0) + (cta * fx.Int32(8) + kk) * fx.Int32(4)


RG_Z = 264  # rg z: CTAs below it take no GEMM2 unit
_RG_ZT = {}  # dec zt: {fz_mtpr: reducers} of Z runtimes with fewer reducers
_RG_ZPAD = 4  # dec zt: reducer-only CTAs past the reducers (the posters' tickets, ceil(qps / 4))
_RG_ZQ = {
    512: 232
}  # rg zq: {fz_mtpr: pct}: Z / E only on ranks with padded rows <= pct % of routed rows
_RG_ZA = {256: 25}  # dec za: {fz_mtpr: n}: Z / E only on ranks with at most n m-tiles
RG_G1W = 0  # rg g1w: GEMM2 waits for the XCD's (1) / rank's (2) GEMM1
RG_LAG = 0  # rg lag: a unit of group g waits for group g - RG_LAG
RG_E = 264  # rg e: CTAs below it leave GEMM2 after one unit
_RG_EMIN = 256  # rg e min
_RG_MIN = 512  # rg min: Z / LAG / G1W from this fz_mtpr
_RG_MAX = 512  # rg max: Z / LAG in non-RF RS kernels of fz_mtpr <= it


@flyc.jit
def _rg_g1w(ready, m0, m1, epoch):
    """rg g1w: poll until the GEMM2 ready epochs of m-tiles [m0, m1) are ``epoch``."""
    m = m0
    while m < m1:
        got = fx.Int32(comm_ops.load_i32_acquire(ready + fx.Int64(m) * fx.Int64(4)))
        while got != epoch:
            fx.rocdl.s_sleep(2)
            got = fx.Int32(comm_ops.load_i32_acquire(ready + fx.Int64(m) * fx.Int64(4)))
        m = m + fx.Int32(1)


@flyc.jit
def _rg_wait(xdb, g, rank, val, limit):
    """rg lag: spin (at most ``limit`` ticks) until this rank's tag byte of group ``g`` (RS_XDB word g) is ``val``."""
    addr = xdb + fx.Int64(g) * fx.Int64(8)
    sh = fx.Int64(rank) * fx.Int64(8)
    t0 = fx.Int64(comm_ops.memrealtime())
    now = t0
    w = fx.Int64(comm_ops.load_i64_acquire(addr))
    while ((((w >> sh) ^ fx.Int64(val)) & fx.Int64(0xFE)) != fx.Int64(0)) & (
        now - t0 < fx.Int64(limit)
    ):
        fx.rocdl.s_sleep(2)
        w = fx.Int64(comm_ops.load_i64_acquire(addr))
        now = fx.Int64(comm_ops.memrealtime())


def prefetch_direct_fixed_slot_token(
    *,
    fz_k,
    fz_epr,
    fz_total_experts,
    fz_dim,
    fz_scale_n_i32,
    addr_disp,
    addr_in_tok,
    addr_in_idx,
    addr_in_wts,
    i32_cur_tok,
    dispatch_blocks,
    producer_slot,
    token_offset=0,
    uniform=False,
    fz_fp4=False,
    relay=False,
    xs=False,
    lean=False,
    fs=(),
):
    """Load what the token of this wave needs ahead of the payload loop, its row quantized once to MXFP8, or MXFP4
    with fz_fp4 (1x32 E8M0 scales, bit-identical to quant.per_1x32_mx_quant).

    The wave's token is producer_slot + dispatch_blocks * warp + token_offset (one wave a CTA first), or with few
    tokens (_spread_token) producer_slot + token_offset on every wave of the CTA; lane j < fz_k holds the token's
    route j: its expert, the destination's remote pointers and its weight. ``send``: the lane is the token's first
    route to its destination, which sends the row to the destination's token-row region.
    Straight-line (no device branches) so it can run ahead of the payload loop; the token is clamped so waves
    without one read valid memory. ``uniform``: the table and remote pointers move to SGPRs, so their buffer stores
    need no waterfall loop.
    """
    assert fz_k <= 64, "one lane a route"
    tables, dp = _dispatch_tables(addr_disp, uniform)
    in_idx = ptr_buf_tensor(addr_in_idx, fx.Int32)
    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    spread = _spread_token(i32_cur_tok, dispatch_blocks)
    token = spread.select(
        producer_slot, producer_slot + fx.Int32(dispatch_blocks) * warp
    ) + fx.Int32(token_offset)
    source_token = (token < i32_cur_tok).select(token, fx.Int32(0))
    relay_ctx = None
    if (
        relay
    ):  # smrelay: a relayed token's wave waits for its flag words before it reads the token
        relay_ctx = (
            _smr_desc(dp(DispatchSlot.RELAY_DESC)),
            source_token,
            fz_dim,
            fs,
            i32_cur_tok,
        )
        id_tag = (_smr_wait_xs if xs else _smr_wait)(
            relay_ctx[0],
            source_token,
            lane,
            i32_cur_tok,
            **({} if xs else {"lean": lean}),
        )
    route = source_token * fx.Int32(fz_k) + (lane < fx.Int32(fz_k)).select(
        lane, fx.Int32(0)
    )
    global_expert = (
        in_idx[route]
        if relay_ctx is None
        else _smr_ids(
            relay_ctx[0],
            addr_in_idx,
            route
            + (id_tag != fx.Int32(0)).select(
                fx.Int32(_smr_word(relay_ctx[0], _SMR_IO)), fx.Int32(0)
            ),
            lane < fx.Int32(fz_k),
            id_tag,
        )
    )
    valid_expert = (
        (lane < fx.Int32(fz_k))
        & (global_expert >= fx.Int32(0))
        & (global_expert < fx.Int32(fz_total_experts))
    )
    destination = valid_expert.select(global_expert, fx.Int32(0)) // fx.Int32(fz_epr)
    remote = {
        name: ptr_buf_tensor(tables[name], fx.Int64)[destination]
        for name in ("rx", "sc", "wts", "sm", "running")
    }
    send = valid_expert
    lane_destination = valid_expert.select(destination, fx.Int32(-1))
    for j in range_constexpr(fz_k - 1):
        # Raw v_readlane (scalar result), as _readlane_i64.
        dj = fx.Int32(fx.rocdl.readlane(T.i32, lane_destination, j))
        send = send & ~((fx.Int32(j) < lane) & (dj == destination))
    assert fz_dim % 512 == 0, "rows must be whole 512-value half chunks"
    # A half last chunk: the row's bound zero-fills its lanes >= 32 (the payload loop does not store them).
    half = fz_dim % 1024 != 0
    row_values, scale = (
        _quantize_row_mx
        if relay_ctx is None
        else functools.partial(_smr_row, relay_ctx)
    )(
        AddrBuffer(
            addr_in_tok + fx.Int64(source_token) * fx.Int64(2 * fz_dim),
            fx.Int32(2 * fz_dim) if half else None,
        ),
        lane,
        (fz_dim + 1023) // 1024,
        fz_scale_n_i32,
        fz_fp4,
        dim=fz_dim,
    )
    if relay_ctx is None:
        weight = load_at(AddrBuffer(addr_in_wts), route, fx.Float32, 1, 0)
        land = None
    else:
        rl = relay_ctx[0]
        relayed = source_token >= fx.Int32(_smr_word(rl, _SMR_FIRST))
        route_w = route + relayed.select(fx.Int32(_smr_word(rl, _SMR_WO)), fx.Int32(0))
        weight = fx.Int32(
            load_at(AddrBuffer(addr_in_wts), route_w, fx.Int32, 1, _SC0_SC1_CACHE)
        )
        row_values, scale, weight = _smr_landed(
            relay_ctx,
            (addr_in_wts, route_w),
            lane,
            row_values,
            scale,
            weight,
            (fz_dim + 1023) // 1024,
            fz_scale_n_i32,
            fz_dim,
        )
        weight = weight.bitcast(fx.Float32)
        tok = fx.Int64(source_token)
        land = (
            relayed.select(fx.Int32(1), fx.Int32(0)),
            (
                _smr_word(rl, _SMR_XQ) + tok * fx.Int64(fz_dim)
                if not fs
                else _smr_ks_at(
                    rl,
                    source_token,
                    fx.Int32(_smr_word(rl, _SMR_FIRST)),
                    i32_cur_tok,
                    fz_dim,
                    fs,
                    0,
                )
            ),
            _smr_word(rl, _SMR_XS) + tok * fx.Int64(fz_dim // 32),
            addr_in_wts,
            route_w,
        )
    return {
        "tables": tables,
        "land": land,
        "global_expert": global_expert,
        "valid_expert": valid_expert,
        "send": send.select(fx.Int32(1), fx.Int32(0)),
        "remote": remote,
        "row_values": row_values,
        "scale": scale,
        "weight": weight,
        "token_rows": dp(DispatchSlot.TOKEN_ROWS),
        "token_scales": dp(DispatchSlot.TOKEN_SCALES),
    }


# fmt: off
def _fs_load(part, lane, n, nb):
    """``n`` chunks of a column part ``nb`` bytes from the row's end (a half last chunk: zeros in its upper lanes)."""
    v = [
        fx.Vector(load_at(part, lane * fx.Int32(4) + fx.Int32(c * 256), fx.Int32, 4, _SC0_SC1_CACHE))
        for c in range_constexpr(n)
    ]
    bad = fx.Int32(0) != fx.Int32(0)
    for c in range_constexpr(n):
        for i in range_constexpr(4):
            b = fx.Int32(v[c][i]) == fx.Int32(-1)
            bad = bad | (b if (c + 1) * 1024 <= nb else b & (lane < fx.Int32(32)))
    return v, bad


@flyc.jit
def _fs_landed(rl, part, lane, n, nb):
    """_smr_landed of a later column part."""
    v, bad = _fs_load(part, lane, n, nb)
    if _smr_any(bad):
        polls = fx.Int32(0)
        go = fx.Int32(1)
        while go != fx.Int32(0):
            fx.rocdl.s_sleep(1)
            v, bad = _fs_load(part, lane, n, nb)
            polls = polls + fx.Int32(1)
            go = (_smr_any(bad) & (polls < fx.Int32(_smret_fuse.LAND_SPIN))).select(fx.Int32(1), fx.Int32(0))
        if lane == fx.Int32(0):
            comm_ops.atomic_add_agent(_smr_word(rl, _SMR_LATE), fx.Int32(1))
    return v


@flyc.jit
def _fs_reset(at, lane, n, nb, on):
    """_smr_reset of a later column part."""
    row = ptr_buf_tensor(at, fx.Int32, unit_elems=4)
    for c in range_constexpr(n):
        if on & (lane < fx.Int32(64 if (c + 1) * 1024 <= nb else 32)):
            buf_copy_store(row, lane + fx.Int32(c * 64), Vec.filled(4, -1, fx.Int32), fx.Int32, unit_elems=4,
                cache_modifier=_SC0_SC1_CACHE)


@flyc.jit
def _fs_parts(rpf, lane, warp, warp_u, spread, *, num_waves, fz_npes, fz_k, fz_mtpr, rank, fz_nbytes, i32_cur_tok,
    dispatch_blocks, producer_slot, parity, expected, store_cm, p_source_done, fs, rl, sync):
    """front_split: after the counts, slots, own rows and the relayed rows' first column part, then after each further
    part: drain, and the rank's last producer raises its source flag (_fs_flag); the last part's is the source flag."""
    rl = _smr_desc(rl)
    first = fx.Int32(_smr_word(rl, _SMR_FIRST))
    token = spread.select(producer_slot, producer_slot + fx.Int32(dispatch_blocks) * warp)
    ends = (*fs, (fz_nbytes + 1023) // 1024)
    token_row = fx.Int64(rank * fx.Int32(fz_mtpr) + token)
    for i in range_constexpr(len(fs)):
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        if warp == fx.Int32(0):
            arrived = fx.Int32(-1)
            cnt = sync + fx.Int64(128 * i)
            if lane == fx.Int32(0):
                if const_expr(not store_cm):
                    comm_ops.fence_system_release()
                arrived = fx.Int32(comm_ops.atomic_add_agent(cnt, fx.Int32(1)))
            arrived = fx.Int32(fx.rocdl.readlane(T.i32, arrived, 0))
            if arrived == fx.Int32(dispatch_blocks - 1):
                if const_expr(not store_cm):
                    comm_ops.fence_agent_acquire()
                if lane < fx.Int32(fz_npes):
                    remote_done = load_at(AddrBuffer(p_source_done), lane, fx.Int64, 1)
                    at = parity * fx.Int32(fz_npes) + rank
                    if const_expr(store_cm):  # every producer drained its written-through stores before its count
                        comm_ops.store_i32_global_system_monotonic(
                            fx.Int64(remote_done) + fx.Int64(at) * fx.Int64(4), _fs_flag(expected, i))
                    else:
                        comm_ops.store_i32_system(remote_done, at, _fs_flag(expected, i))
                if lane == fx.Int32(0):
                    comm_ops.store_i32_global_system_monotonic(cnt, fx.Int32(0))
        if (token < i32_cur_tok) & (token >= first):
            _smr_wait_part(rl, token, lane, i32_cur_tok, i + 1)
            part = _smr_ks_part(rl, token, first, i32_cur_tok, fz_nbytes, fs, i + 1)
            vals = _fs_landed(rl, part, lane, ends[i + 1] - ends[i], fz_nbytes - ends[i] * 1024)
            if spread:  # every wave of the producer has read the part
                fx.barrier()
            _fs_reset(_smr_ks_at(rl, token, first, i32_cur_tok, fz_nbytes, fs, i + 1), lane, ends[i + 1] - ends[i],
                fz_nbytes - ends[i] * 1024, ~spread | (warp == fx.Int32(0)))
            for j in range_constexpr(fz_k):
                send_j = fx.Int32(fx.rocdl.readlane(T.i32, rpf["send"], j)) != fx.Int32(0)
                if send_j & (~spread | (warp_u == fx.Int32(j % num_waves))):
                    row = ptr_buf_tensor(_readlane_i64(rpf["remote"]["rx"], j) + rpf["token_rows"]
                        + token_row * fx.Int64(fz_nbytes), fx.Int32, unit_elems=4)
                    for c in range_constexpr(ends[i], ends[i + 1]):
                        if const_expr((c + 1) * 1024 <= fz_nbytes):
                            buf_copy_store(row, lane + fx.Int32(c * 64), vals[c - ends[i]], fx.Int32, unit_elems=4,
                                cache_modifier=store_cm)
                        else:
                            if lane < fx.Int32(32):
                                buf_copy_store(row, lane + fx.Int32(c * 64), vals[c - ends[i]], fx.Int32,
                                    unit_elems=4, cache_modifier=store_cm)


def _fs_flag(expected, part):
    """A source's flag once parts 0..part are in place, parts to come: past the flag of the last launch of this parity
    (expected - npes), below ``expected``."""
    return expected - fx.Int32(7 - part)


@flyc.jit
def _fs_wait_ge(addr_i64, need):
    """front_split: spin until a source flag reaches ``need`` (wrap-safe)."""
    cur = fx.Int32(comm_ops.load_i32_acquire(addr_i64))
    while cur - need < fx.Int32(0):
        cur = fx.Int32(comm_ops.load_i32_acquire(addr_i64))
    return cur


def _fs_count(cur, need, npes):
    n = fx.Int32(0)
    for p in range_constexpr(npes):
        n = n + (fx.Int32(fx.rocdl.readlane(T.i32, cur, p)) - need >= fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
    return n


@flyc.jit
def _fs_wait_all(addr_lane, need, npes):
    """front_split: lane p < npes polls source p's flag (``addr_lane``) until each one reached ``need``."""
    cur = fx.Int32(comm_ops.load_i32_acquire(addr_lane))
    while _fs_count(cur, need, npes) != fx.Int32(npes):
        fx.rocdl.s_sleep(1)
        cur = fx.Int32(comm_ops.load_i32_acquire(addr_lane))
    return cur


# fmt: off
@flyc.jit
def emit_direct_fixed_slot_payload(
    *, num_waves, fz_npes, fz_epr, fz_k, fz_cap, fz_mtpr, rank, fz_nbytes, fz_scale_n_i32, fz_enable_scales,
    i32_cur_tok, dispatch_blocks, producer_slot, parity, expected, prefetched, route_rounds, prefetch_args,
    direct_done=0, running_half=None, send_cnt=None, done_word=None, rf=None, lean=False,
    fs=(), fs_ctx=None,
):
# fmt: on
    """Allocate and publish routes directly into destination fixed slots: each token's row once to every
    destination of its routes, into the token-row region there.

    ``running_half``: the destinations' expert counters are two halves of fz_epr; the routes count into this one,
    and their srcmap and weight go to the same half of the destinations' two halves of fz_epr * fz_cap slots.

    ``send_cnt`` (the address of this rank's per-expert send counters): a route takes its place among this rank's
    routes to its expert from a local counter, and its slot is fz_mtpr * rank + that place inside the expert's
    fz_cap = fz_npes * fz_mtpr slots. The destinations' counters are then one per expert and source rank
    (running_half: two halves of fz_epr * fz_npes): a route whose place is below _LOCAL_COUNT_ROUTE_ADDS adds one
    to its counter (without waiting for the result), and the last producer adds the rest of every expert's
    count, or with direct_done each route adds one, before the source flag. ``done_word``: an LDS word free while the producers run.
    """
    # prefetch_direct_fixed_slot_token loaded this wave's first len(prefetched) tokens ahead of the loop.
    # lean (without send_cnt): every store to a destination is written through and drained before the source flag
    assert not lean or (send_cnt is None and not direct_done), "lean: global counts"
    store_cm = _SC0_SC1_CACHE if lean else 0
    p_source_done = prefetched[0]["tables"]["source_done"]
    a_producer_done = prefetched[0]["tables"]["producer_done"]

    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)

    # A wave owns tokens (see prefetch_direct_fixed_slot_token) in route_rounds rounds; each round is a loop of at
    # most one trip, and rounds past the prefetched ones load their token in the loop.
    # Few tokens (_spread_token): every wave of the producer takes its token and sends, counts and publishes
    # the routes of its own top-k slots (slot j: wave j % num_waves).
    spread = _spread_token(i32_cur_tok, dispatch_blocks)
    warp_u = fx.Int32(fx.rocdl.readfirstlane(T.i32, warp))
    own_lane = ~spread | ((lane % fx.Int32(num_waves)) == warp)
    local_counts = send_cnt is not None
    assert not local_counts or (running_half is not None and fz_cap == fz_npes * fz_mtpr)
    half_counts = fz_epr * (fz_npes if local_counts else 1)
    # send_cnt with direct_done: the few producers of such a launch count each route at its destination.
    route_counts = fx.Int32(0) == fx.Int32(1)
    if const_expr(local_counts and direct_done):
        active_producers = (i32_cur_tok < fx.Int32(dispatch_blocks)).select(i32_cur_tok, fx.Int32(dispatch_blocks))
        route_counts = active_producers <= fx.Int32(direct_done)
    if const_expr(rf is not None):
        def _rf_own():
            # rf: the wave's own tokens are sent and counted; the last of the producers' waves adds the own counts
            # past _LOCAL_COUNT_ROUTE_ADDS and publishes own done
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            rf_old = fx.Int32(0)
            if lane == fx.Int32(0):
                comm_ops.fence_system_release()
                rf_old = fx.Int32(comm_ops.atomic_add_agent(
                    send_cnt + fx.Int64(2 * (fz_npes * fz_epr + 1) * 4), fx.Int32(1)))
            rf_old = fx.Int32(fx.rocdl.readlane(T.i32, rf_old, 0))
            if rf_old + fx.Int32(1) == fx.Int32(dispatch_blocks * num_waves):
                comm_ops.fence_agent_acquire()
                rf_run = prefetched[0]["tables"]["running"]
                for rf_i in range_constexpr((fz_npes * fz_epr + 63) // 64):
                    rf_ex = lane + fx.Int32(rf_i * 64)
                    rf_ok = rf_ex < fx.Int32(fz_npes * fz_epr)
                    rf_sx = rf_ok.select(rf_ex, fx.Int32(0))
                    rf_n = fx.Int32(comm_ops.atomic_add_agent(send_cnt + fx.Int64(rf_sx) * fx.Int64(4),
                        fx.Int32(0))) - fx.Int32(_LOCAL_COUNT_ROUTE_ADDS)
                    rf_d = rf_sx // fx.Int32(fz_epr)
                    rf_sl = (rf_sx - rf_d * fx.Int32(fz_epr)) * fx.Int32(fz_npes) + rank + running_half * fx.Int32(
                        2 * half_counts)
                    if rf_ok & (rf_n > fx.Int32(0)):
                        rf_rr = ptr_buf_tensor(rf_run, fx.Int64)[rf_d]
                        comm_ops.atomic_add_system(rf_rr + fx.Int64(rf_sl) * fx.Int64(4), rf_n)
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                comm_ops.fence_system_release()
                if lane < fx.Int32(fz_npes):
                    rf_rd = load_at(AddrBuffer(p_source_done), lane, fx.Int64, 1)
                    comm_ops.store_i32_system(rf_rd, (parity + fx.Int32(2)) * fx.Int32(fz_npes) + rank, expected)
    for rr in range_constexpr(route_rounds):
        token = spread.select(producer_slot, producer_slot + fx.Int32(dispatch_blocks) * warp) + fx.Int32(
            rr * dispatch_blocks * num_waves)
        if const_expr(rf is not None):  # rf: the wave's first relayed token ends its own tokens
            rf_cross = token >= rf[0]
            if const_expr(rr > 0):
                rf_cross = rf_cross & (token - fx.Int32(dispatch_blocks * num_waves) < rf[0])
            if rf_cross:
                _rf_own()
        for source_token in range(token, i32_cur_tok, fx.Int32(fz_mtpr)):
            if const_expr(rr < len(prefetched) and "row_values" in prefetched[rr]):  # ret oe
                rpf = prefetched[rr]
            else:
                rpf = prefetch_direct_fixed_slot_token(**prefetch_args, token_offset=rr * dispatch_blocks * num_waves)
            if const_expr(rpf["land"] is not None):  # (first: the stores drain under the sends)
                if spread:  # every wave of the producer has read the token
                    fx.barrier()
                _smr_reset(rpf["land"], lane, ~spread | (warp == fx.Int32(0)), fz_nbytes, fz_k, fz_scale_n_i32, fs)
            # The token row goes once to each destination, into its token-row region; its place does not depend
            # on the expert offsets, so it is sent before the counter atomics and overlaps their round trip.
            token_row = fx.Int64(rank * fx.Int32(fz_mtpr) + source_token)
            # A lane's payload words per 1024-value chunk (FP8: 4, FP4: 2).
            lane_i32 = len(rpf["row_values"][0])
            # Chunks wholly inside the row; a chunk past them is a half one (lanes < 32 only).
            full_chunks = fz_nbytes // (256 * lane_i32)
            for j in range_constexpr(fz_k):
                # Raw v_readlane (scalar result, a uniform branch), as _readlane_i64.
                send_j = fx.Int32(fx.rocdl.readlane(T.i32, rpf["send"], j)) != fx.Int32(0)
                if send_j & (~spread | (warp_u == fx.Int32(j % num_waves))):
                    destination_row = ptr_buf_tensor(
                        _readlane_i64(rpf["remote"]["rx"], j) + rpf["token_rows"] + token_row * fx.Int64(fz_nbytes),
                        fx.Int32, unit_elems=lane_i32)
                    for i in range_constexpr(len(rpf["row_values"])):
                        if const_expr(len(fs) > 0 and i >= fs[0]):  # a relayed token's later parts go in _fs_parts
                            if source_token < fx.Int32(_smr_word(fs_ctx[0], _SMR_FIRST)):
                                if lane < fx.Int32(64 if i < full_chunks else 32):
                                    buf_copy_store(destination_row, lane + fx.Int32(i * 64), rpf["row_values"][i],
                                        fx.Int32, unit_elems=lane_i32, cache_modifier=store_cm)
                        elif const_expr(i < full_chunks):
                            buf_copy_store(destination_row, lane + fx.Int32(i * 64), rpf["row_values"][i], fx.Int32,
                                unit_elems=lane_i32, cache_modifier=store_cm)
                        else:
                            if lane < fx.Int32(32):
                                buf_copy_store(destination_row, lane + fx.Int32(i * 64), rpf["row_values"][i],
                                    fx.Int32, unit_elems=lane_i32, cache_modifier=store_cm)
                    if const_expr(fz_enable_scales):
                        if lane < fx.Int32(fz_scale_n_i32):
                            buf_copy_store(ptr_buf_tensor(_readlane_i64(rpf["remote"]["sc"], j) + rpf["token_scales"]
                                + token_row * fx.Int64(fz_scale_n_i32 * 4), fx.Int32), lane, rpf["scale"], fx.Int32,
                                cache_modifier=store_cm)
            # Lane j counts and publishes route j.
            valid_expert = rpf["valid_expert"]
            safe_expert = valid_expert.select(rpf["global_expert"], fx.Int32(0))
            destination = safe_expert // fx.Int32(fz_epr)
            local_expert = safe_expert - destination * fx.Int32(fz_epr)
            rf_sc = send_cnt
            if const_expr(rf is not None):  # rf: the token's class (relayed: token >= first)
                rf_cls = (source_token >= rf[0]).select(fx.Int32(1), fx.Int32(0))
                rf_sc = send_cnt + fx.Int64(rf_cls * fx.Int32(fz_npes * fz_epr + 1)) * fx.Int64(4)
            running_slot = local_expert
            if const_expr(local_counts):
                running_slot = local_expert * fx.Int32(fz_npes) + rank
            if const_expr(running_half is not None):
                running_slot = running_slot + running_half * fx.Int32(half_counts)
            if const_expr(rf is not None):  # rf: a half holds both classes' counters
                running_slot = running_slot + (running_half + rf_cls) * fx.Int32(half_counts)
            expert_offset = fx.Int32(0)
            if const_expr(local_counts):
                if valid_expert & own_lane:
                    expert_offset = fx.Int32(
                        comm_ops.atomic_add_agent(rf_sc + fx.Int64(safe_expert) * fx.Int64(4), fx.Int32(1)))
                    if route_counts | (expert_offset < fx.Int32(_LOCAL_COUNT_ROUTE_ADDS)):
                        comm_ops.atomic_add_system(
                            rpf["remote"]["running"] + fx.Int64(running_slot) * fx.Int64(4), fx.Int32(1))
                    if expert_offset == fx.Int32(_LOCAL_COUNT_ROUTE_ADDS):
                        # The first route past them marks the rank: its last producer has counts to add.
                        comm_ops.atomic_add_agent(
                            rf_sc + fx.Int64(fz_npes * fz_epr * 4), fx.Int32(1))
            else:
                if valid_expert & own_lane:
                    expert_offset = fx.Int32(
                        comm_ops.atomic_add_system(
                            rpf["remote"]["running"] + fx.Int64(running_slot) * fx.Int64(4), fx.Int32(1)
                        )
                    )
            rf_place = expert_offset
            if const_expr(rf is not None):  # rf: a relayed row's place from the top of its source's range
                rf_place = (rf_cls != fx.Int32(0)).select(fx.Int32(fz_mtpr - 1) - expert_offset, expert_offset)
            meta_row = local_expert * fx.Int32(fz_cap) + rf_place
            slot_cap = fz_cap
            if const_expr(local_counts):
                meta_row = meta_row + rank * fx.Int32(fz_mtpr)
                slot_cap = fz_mtpr
            if const_expr(running_half is not None):
                meta_row = meta_row + running_half * fx.Int32(fz_epr * fz_cap)
            if valid_expert & own_lane & (expert_offset < fx.Int32(slot_cap)):
                weight_bits = fx.Vector.from_elements([rpf["weight"]], fx.Float32).bitcast(fx.Int32)[0]
                source_encoding = (rank * fx.Int32(fz_mtpr) + source_token) | (lane << fx.Int32(24))
                store = comm_ops.store_i32_global_system_monotonic if const_expr(lean) else comm_ops.store_i32_global
                store(rpf["remote"]["wts"] + fx.Int64(meta_row) * fx.Int64(4), weight_bits)
                store(rpf["remote"]["sm"] + fx.Int64(meta_row) * fx.Int64(4), source_encoding)
    if const_expr(rf is not None):  # rf: a wave of own tokens only
        rf_tl = spread.select(producer_slot, producer_slot + fx.Int32(dispatch_blocks) * warp) + fx.Int32(
            (route_rounds - 1) * dispatch_blocks * num_waves)
        if rf_tl < rf[0]:
            _rf_own()
    if const_expr(len(fs) > 0):
        _fs_parts(prefetched[0], lane, warp, warp_u, spread, num_waves=num_waves, fz_npes=fz_npes, fz_k=fz_k,
            fz_mtpr=fz_mtpr, rank=rank, fz_nbytes=fz_nbytes, i32_cur_tok=i32_cur_tok, dispatch_blocks=dispatch_blocks,
            producer_slot=producer_slot, parity=parity, expected=expected, store_cm=store_cm,
            p_source_done=p_source_done, fs=fs, rl=fs_ctx[0], sync=fs_ctx[1])
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    # direct_done: producers 0..active-1 carry every route; when there are few of them, each adds its share of
    # the source flag (active - 1 ones and a remainder, all positive, summing to _DIRECT_DONE_INC) to every
    # destination right after its drain.
    publish_last = warp == fx.Int32(0)
    rf_sc1 = send_cnt
    if const_expr(rf is not None):  # rf: the last producer adds the relayed class's counts
        rf_sc1 = send_cnt + fx.Int64((fz_npes * fz_epr + 1) * 4)
    if const_expr(direct_done):
        # A token on each producer's wave 0 first.
        active = (i32_cur_tok < fx.Int32(dispatch_blocks)).select(i32_cur_tok, fx.Int32(dispatch_blocks))
        active = (active > fx.Int32(1)).select(active, fx.Int32(1))
        direct = active <= fx.Int32(direct_done)
        if direct:
            if warp == fx.Int32(0):
                if producer_slot < active:
                    if lane < fx.Int32(fz_npes):
                        comm_ops.fence_system_release()
                        share = (producer_slot == fx.Int32(0)).select(
                            fx.Int32(_DIRECT_DONE_INC + 1) - active, fx.Int32(1))
                        remote_done = ptr_buf_tensor(p_source_done, fx.Int64)[lane]
                        done_index = parity * fx.Int32(fz_npes) + rank
                        comm_ops.atomic_add_system(remote_done + fx.Int64(done_index) * fx.Int64(4), share)
        publish_last = publish_last & ~direct
    # The last producer publishes; one lane per destination, so the remote release stores overlap.
    if const_expr(local_counts):
        # Every wave of the last producer takes part: wave 0 shares its place among the producers through LDS.
        place = fx.Int32(-1)
        if publish_last & (lane == fx.Int32(0)):
            comm_ops.fence_system_release()
            place = fx.Int32(comm_ops.atomic_add_agent(a_producer_done, fx.Int32(1)))
        if tid == fx.Int32(0):
            fx.ptr_store(place, done_word)
        fx.barrier()
        last = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(done_word).ir_value())) == fx.Int32(
            dispatch_blocks - 1)
        rest = fx.Int32(0)
        if last & (tid == fx.Int32(0)):
            rest = fx.Int32(comm_ops.atomic_add_agent(rf_sc1 + fx.Int64(fz_npes * fz_epr * 4), fx.Int32(0)))
            fx.ptr_store(rest, done_word)
        fx.barrier()
        rest = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(done_word).ir_value()))
        if last & (rest != fx.Int32(0)):
            # Every producer's routes are counted: the rest of this rank's count of each expert goes to its
            # destination.
            comm_ops.fence_agent_acquire()
            experts = fz_npes * fz_epr
            p_running = prefetched[0]["tables"]["running"]
            threads = num_waves * 64
            for i in range_constexpr((experts + threads - 1) // threads):
                expert = tid + fx.Int32(i * threads)
                in_range = expert < fx.Int32(experts)
                safe = in_range.select(expert, fx.Int32(0))
                count = fx.Int32(comm_ops.atomic_add_agent(rf_sc1 + fx.Int64(safe) * fx.Int64(4), fx.Int32(0)))
                # The routes counted their first _LOCAL_COUNT_ROUTE_ADDS themselves.
                count = count - fx.Int32(_LOCAL_COUNT_ROUTE_ADDS)
                destination = safe // fx.Int32(fz_epr)
                slot = (safe - destination * fx.Int32(fz_epr)) * fx.Int32(fz_npes) + rank
                slot = slot + running_half * fx.Int32(half_counts)
                if const_expr(rf is not None):
                    slot = slot + (running_half + fx.Int32(1)) * fx.Int32(half_counts)
                if in_range & (count > fx.Int32(0)):
                    remote_running = ptr_buf_tensor(p_running, fx.Int64)[destination]
                    comm_ops.atomic_add_system(remote_running + fx.Int64(slot) * fx.Int64(4), count)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        if last & (tid < fx.Int32(fz_npes)):
            remote_done = load_at(AddrBuffer(p_source_done), lane, fx.Int64, 1)
            done_index = parity * fx.Int32(fz_npes) + rank
            comm_ops.store_i32_system(remote_done, done_index, expected)
    else:
        if publish_last:
            done_lane = fx.Int32(0)
            if lane == fx.Int32(0):
                if const_expr(not lean):
                    comm_ops.fence_system_release()
                done_lane = fx.Int32(comm_ops.atomic_add_agent(a_producer_done, fx.Int32(1)))
            done = fx.Int32(fx.rocdl.readlane(T.i32, done_lane, 0))
            if done == fx.Int32(dispatch_blocks - 1):
                if const_expr(not lean):  # (lean: every producer drained its stores before its count)
                    comm_ops.fence_agent_acquire()
                if lane < fx.Int32(fz_npes):
                    remote_done = load_at(AddrBuffer(p_source_done), lane, fx.Int64, 1)
                    done_index = parity * fx.Int32(fz_npes) + rank
                    if const_expr(lean):
                        comm_ops.store_i32_global_system_monotonic(
                            fx.Int64(remote_done) + fx.Int64(done_index) * fx.Int64(4), expected)
                    else:
                        comm_ops.store_i32_system(remote_done, done_index, expected)

# local_counts: the routes of a rank to an expert that add to the destination's counter themselves; the last
# producer adds the count of the routes past them (only an expert most of the rank's tokens pick has any).
_LOCAL_COUNT_ROUTE_ADDS = 16


# Per-launch step of the expected source-flag value on a runtime whose buckets use direct_done (npes otherwise).
# direct_done reaches it with up to this many positive adds, so the flag equals the expected value only once all
# of them landed. Every bucket of such a runtime uses direct_done, as the ranks of a launch may run different
# buckets.
_DIRECT_DONE_INC = 64


def _plan_counts(a_running, lane, fz_epr, fz_cap, fz_tile_m, count_cm=0, sources=0, fz_mtpr=0):
    """Per-expert counts (one expert per lane and 64-expert chunk) and their tile scans; the scans carry across
    chunks. ``sources``: the counters are one per expert and source rank (at most fz_mtpr each), and each chunk
    also returns the counts of the sources before each source."""
    num_chunks = (fz_epr + 63) // 64
    chunks = []
    overflow_count = None
    for chunk in range_constexpr(num_chunks):
        last_lane = min(63, fz_epr - chunk * 64 - 1)
        expert = lane + fx.Int32(chunk * 64) if const_expr(chunk > 0) else lane
        valid_expert = lane < fx.Int32(last_lane + 1)
        safe_expert = valid_expert.select(expert, fx.Int32(0))
        before = []
        if const_expr(sources):
            parts = [
                buf_copy_load(ptr_buf_tensor(a_running, fx.Int32), safe_expert * fx.Int32(sources) + fx.Int32(src),
                    cache_modifier=count_cm)
                for src in range_constexpr(sources)
            ]
            count = fx.Int32(0)
            for part in parts:
                before.append(count)
                count = count + (part < fx.Int32(fz_mtpr)).select(part, fx.Int32(fz_mtpr))
        else:
            count = buf_copy_load(ptr_buf_tensor(a_running, fx.Int32), safe_expert, cache_modifier=count_cm)
        count = valid_expert.select(count, fx.Int32(0))
        overflow_flag = (count > fx.Int32(fz_cap)).select(fx.Int32(1), fx.Int32(0))
        overflow_prefix = _wave_inclusive_scan_i32(overflow_flag, lane)
        chunk_overflow = fx.Int32(fx.rocdl.readlane(T.i32, overflow_prefix, last_lane))
        overflow_count = chunk_overflow if overflow_count is None else overflow_count + chunk_overflow
        if const_expr(chunk == num_chunks - 1):
            no_overflow = overflow_count == fx.Int32(0)
        safe_count = (count <= fx.Int32(fz_cap)).select(count, fx.Int32(0))
        num_expert_tiles = (safe_count + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m)
        inclusive_tiles = _wave_inclusive_scan_i32(num_expert_tiles, lane)
        metadata_base = inclusive_tiles - num_expert_tiles
        chunk_tiles = fx.Int32(fx.rocdl.readlane(T.i32, inclusive_tiles, last_lane))
        chunk_rows = fx.Int32(fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(safe_count, lane), last_lane))
        chunk_max = _wave_reduce_max_i32(safe_count, lane)
        if const_expr(chunk == 0):
            total_tiles, routed_rows, max_count = chunk_tiles, chunk_rows, chunk_max
        else:
            metadata_base = metadata_base + total_tiles
            total_tiles = total_tiles + chunk_tiles
            routed_rows = routed_rows + chunk_rows
            max_count = (chunk_max > max_count).select(chunk_max, max_count)
        chunks.append((valid_expert, safe_expert, safe_count, num_expert_tiles, metadata_base, before))
    return chunks, total_tiles, routed_rows, max_count, overflow_count, no_overflow


def _plan_flag(no_overflow, total_tiles, hot_expert, routed_rows, fz_tile_m, fz_k, stream_w=False):
    """Low 32 bits of the plan word: num_valid, plus the row-count bits of _PLAN_CACHED_W_BIT /
    _PLAN_FP8_ROWS_BIT (``stream_w``: the routed rows never pick the cached-weight bodies, only a hot expert does)."""
    nv_flag = no_overflow.select(total_tiles * fx.Int32(fz_tile_m), fx.Int32(0))
    cached_w = hot_expert if stream_w else hot_expert | (routed_rows >= fx.Int32(_CACHED_W_MIN_ROWS))
    nv_flag = nv_flag | cached_w.select(fx.Int32(1 << _PLAN_CACHED_W_BIT), fx.Int32(0))
    return nv_flag | (hot_expert | (routed_rows >= fx.Int32(_fp8_rows_min_rows(fz_k)))).select(
        fx.Int32(1 << _PLAN_FP8_ROWS_BIT), fx.Int32(0)
    )


def _interleaved_rows(count, num_tiles):
    """Interleaved m-tiles of an expert with ``count`` rows in ``num_tiles`` m-tiles: m-tile t holds slots t,
    t + num_tiles, ... below count, i.e. q + (t < r) rows for ``(q, r)`` returned here."""
    q = count // (num_tiles > fx.Int32(0)).select(num_tiles, fx.Int32(1))
    return q, count - q * num_tiles


@flyc.jit
def emit_direct_fixed_slot_finalize(
    *, fz_npes, fz_epr, fz_cap, fz_tile_m, fz_k, addr_disp, parity, expected, plan_nv, uniform=False,
    running_half=None, stream_w=False, local_counts=False, fz_mtpr=0, rf=False, fs=(),
):
    """Publish this rank's plan flag as soon as every source published to it.

    ``plan_nv = (addr, epoch)``: the flag is one i64 ``epoch << 32 | _plan_flag`` store; the consumers build the plan
    itself in their own LDS. ``running_half``: the expert counters are two halves of fz_epr; this launch's routes
    counted into this one.
    """
    assert 0 < fz_epr <= 256, "direct fixed-slot finalize requires 1..256 experts per rank"
    disp = ptr_buf_tensor(addr_disp, fx.Int64)

    def dp(i):
        v = disp[fx.Int32(int(i))]
        if const_expr(uniform):
            v = fx.Int64(comm_ops.wave_uniform_i64(v))
        return v

    a_running = dp(DispatchSlot.RUNNING)
    if const_expr(running_half is not None):
        a_running = a_running + fx.Int64(running_half) * fx.Int64(fz_epr * (fz_npes if local_counts else 1) * 4)
        if const_expr(rf):  # rf: two classes a half
            a_running = a_running + fx.Int64(running_half) * fx.Int64(fz_epr * fz_npes * 4)
    a_source_done = dp(DispatchSlot.COUNT_DONE)

    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    if warp == fx.Int32(0):
        for source in range(lane, fz_npes, 64):
            done_index = parity * fx.Int32(fz_npes) + source
            if const_expr(len(fs) > 0):
                _fs_wait_ge(a_source_done + fx.Int64(done_index) * fx.Int64(4), _fs_flag(expected, 0))
            else:
                comm_ops.wait_i32_until_equals(a_source_done + fx.Int64(done_index) * fx.Int64(4), expected)
        comm_ops.fence_system_acquire()
        _chunks, total_tiles, routed_rows, max_count, _overflow, no_overflow = _plan_counts(
            a_running, lane, fz_epr, fz_cap, fz_tile_m, sources=fz_npes if local_counts else 0, fz_mtpr=fz_mtpr)
        hot_expert = max_count >= fx.Int32(_HOT_EXPERT_MIN_ROWS)
        if lane == fx.Int32(0):
            nv_flag = _plan_flag(no_overflow, total_tiles, hot_expert, routed_rows, fz_tile_m, fz_k, stream_w)
            comm_ops.store_i64_global_system(
                plan_nv[0], (fx.Int64(plan_nv[1]) << fx.Int64(32)) | fx.Int64(nv_flag))
    fx.barrier()


def _fc_store_row(acc, out_rsrc, index, shared):
    """Store one lane's 8 summed F32 values of a token row as BF16 at i32 ``index`` of ``out_rsrc``. ``shared``
    (None without shared_add): the row's shared-expert BF16 values; the BF16-rounded sum is added to them and
    rounded again, the two roundings of ``routed + shared`` on BF16 tensors."""
    res = acc.to(fx.BFloat16)
    if const_expr(shared is not None):
        res = (res.to(fx.Float32) + fx.Vector(shared).bitcast(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
    store_at(res.bitcast(fx.Int32).ir_value(), out_rsrc, index, 2)


def make_fused_combine_tail(*, lds_fc_off, reducers, npes, topk, total_experts, experts_per_rank, N_OUT,
    flag_is_value=False, l1_acquire=False, row_format=False, reset_running=0, reset_tok=0, tok_done=False,
    n_blocks=1, bf16_head_tokens=0, fp8_flat=False, shared_add=False, hot_reducers=0, rs=False, relay=False, ret=False, rf=0):
    """Combine after this WG's P2P scatter: grid ticket, cross-device flag, reduce by the last WGs.

    ``flag_is_value``: ``arg_flag`` is this launch's flag itself (identical on every rank) instead of the address
    of a counter the last WG advances.
    ``l1_acquire``: the reducers acquire the peers' rows by dropping only the CU's L1. Valid when the combine input
    lives in the uncached shmem heap (never held in L2) and the local rows were released by the last WG.
    ``reset_running``: the last WG zeroes the first reset_running expert counts at ``arg_running`` before it
    publishes (every CTA read them before its ticket; the peers' next producers add to them only after the flag,
    or, when tok_done reducers skip it, to the other half of the runtime's double-buffered counters).
    ``row_format``: each rank sent its rows as BF16 or FP8 (1x32 E8M0 scales after the values, BF16 row stride),
    as ``i32_fp8_rows`` says; the choice travels as the low bit of the published flag.
    ``reset_tok``: the last WG zeroes that many per-token counters at ``arg_inp + arg_tok_reset`` (the previous
    launch's tok_done half: every add to it landed before that launch's reduce).
    ``tok_done``: a reducer takes a token once its counter at ``arg_inp + arg_tok_off`` reaches its valid routes x
    ``n_blocks`` (every sender then counted BF16 rows), or once every peer's flag is in.
    ``bf16_head_tokens`` (row_format): every sender sent the rows of the tokens below it as BF16 (see
    p2p_scatter_epilog); their reducers leave the rows poisoned (_ROW_POISON words).
    ``fp8_flat`` (row_format): a token with FP8 rows loads every route's row in both formats at once and selects
    by its sender's format, instead of one branch and load a route.
    ``retire(tx_i32)``: run by the last WG after it publishes (every CTA has taken its ticket).
    ``hot_reducers`` (row_format): the reducer count of a rank that sends FP8 rows.
    ``shared_add`` (not with tok_done): ``arg_out`` already holds this rank's shared-expert rows, written by its CTAs
    before their tickets; a reducer loads them with the routes' rows and adds the routed sum (see _fc_store_row).

    Matches ep_combine_intranode(skip_stage1=True, bf16): out[t] = bf16(sum_k f32(inp[t * topk + k])), where an
    invalid (-1) slot ``k`` of ``idx`` contributes zero.
    """
    assert not rf or (rs and ret), "rf: with rs and the return"

    def _rft(t0, v):  # rf: a token offset of the reducer's class
        return t0 + v if rf else v

    def _rfc(c, rel):  # rf: the relayed class only
        return c & rel if rf else c

    row_i32 = N_OUT * 2 // 4
    idx_cm = _SC0_SC1_CACHE if relay else 0  # smrelay: relayed ids landed
    chunks = row_i32 // 256
    assert row_i32 % 256 == 0
    assert flag_is_value or not row_format
    assert not bf16_head_tokens or row_format
    assert not (shared_add and tok_done), "shared_add needs the reducers to wait for every flag"
    assert not (ret and (tok_done or shared_add)), "smret: reducers after every flag, no shared rows"
    assert not hot_reducers or (row_format and not tok_done)
    assert not rs or (flag_is_value and l1_acquire and not tok_done and not shared_add), "rs"

    # fmt: off
    @flyc.jit
    def fused_combine_tail(tx_i32: fx.Int32, lane: fx.Int32, wave: fx.Int32, arg_cnt: fx.Int64, arg_flag: fx.Int64,
        arg_xdb: fx.Int64, arg_p2p_xdb: fx.Int64, arg_inp: fx.Int64, arg_out: fx.Int64, arg_trecv: fx.Int64,
        arg_idx: fx.Int64, i32_cur_tok: fx.Int32, i32_grid: fx.Int32, i32_fp8_rows: fx.Int32, arg_running: fx.Int64,
        arg_tok_off: fx.Int64, arg_tok_reset: fx.Int64, arg_xdb_off: fx.Int64, retire=None, rs_xdb=None, rs_st=None, rs_cnt=None, ret_desc=None):
    # fmt: on
        ticket_ptr = lds_typed_ptr(fx.Int32(lds_fc_off), T.i32, align=4)
        flag_ptr = lds_typed_ptr(fx.Int32(lds_fc_off + 8), T.i64, align=8)

        def fmt_ptr(peer):
            # One word per peer: its format bit, already shifted to the peer's position.
            return lds_typed_ptr(fx.Int32(lds_fc_off + 16) + peer * fx.Int32(4), T.i32, align=4)

        last = i32_grid - fx.Int32(1)
        # Every wave waits for its own P2P stores before the WG takes its ticket.
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        if tx_i32 == fx.Int32(0):
            if const_expr(flag_is_value):
                flag_lane = arg_flag
                if const_expr(row_format):
                    flag_lane = (arg_flag << fx.Int64(1)) | fx.Int64(i32_fp8_rows)
            else:
                flag_lane = fx.Int64(comm_ops.load_i64_global(arg_flag))
            # The P2P rows target the uncached shmem heap, so store completion makes them visible to peers
            # (a per-WG system release would write back L2 thousands of times). The publisher releases below.
            ticket_lane = fx.Int32(comm_ops.atomic_add_agent(arg_cnt, fx.Int32(1)))
            fx.ptr_store(ticket_lane, ticket_ptr)
            fx.ptr_store(flag_lane, flag_ptr)
        fx.barrier()
        ticket = rocdl.readfirstlane(T.i32, fx.ptr_load(ticket_ptr).ir_value())
        flag = fx.ptr_load(flag_ptr)
        if fx.Int32(ticket) == last:
            if const_expr(reset_running > 0):
                if const_expr(reset_running > 256):
                    for i in range_constexpr((reset_running + 255) // 256):
                        if tx_i32 + fx.Int32(i * 256) < fx.Int32(reset_running):
                            buf_copy_store(ptr_buf_tensor(arg_running, fx.Int32), tx_i32 + fx.Int32(i * 256),
                                fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
                else:
                    if tx_i32 < fx.Int32(reset_running):
                        buf_copy_store(ptr_buf_tensor(arg_running, fx.Int32), tx_i32, fx.Int32(0),
                            cache_modifier=_SC0_SC1_CACHE)
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                fx.barrier()
            if tx_i32 < fx.Int32(npes):
                # Every other WG's stores completed before its ticket; acquire them, then publish to peer tx.
                comm_ops.fence_system_acquire()
                comm_ops.fence_system_release()
                remote = load_at(AddrBuffer(arg_p2p_xdb), tx_i32, fx.Int64, 1)
                comm_ops.store_i64_global_system(fx.Int64(remote) + arg_xdb_off, flag)
            fx.barrier()
            if tx_i32 == fx.Int32(0):
                if const_expr(not flag_is_value):
                    comm_ops.store_i64_global(arg_flag, flag + fx.Int64(1))
                store_at(fx.Int32(0), AddrBuffer(arg_cnt), fx.Int32(0))
                if const_expr(rs):  # rs: the group counts, zero for the next launch
                    for g_ in range_constexpr(chunks):
                        store_at(fx.Int32(0), AddrBuffer(rs_cnt), fx.Int32(g_))
                    if const_expr(rf):  # rf: P2's group counts
                        for g_ in range_constexpr(chunks):
                            store_at(fx.Int32(0), AddrBuffer(rs_cnt), fx.Int32(16 + g_))
                store_at(fx.Int32(0), AddrBuffer(arg_trecv), fx.Int32(0))
            if const_expr(reset_tok > 0):
                tok_reset = ptr_buf_tensor(arg_inp + arg_tok_reset, fx.Int32)
                for i in range_constexpr((reset_tok + 255) // 256):
                    if tx_i32 + fx.Int32(i * 256) < fx.Int32(reset_tok):
                        buf_copy_store(tok_reset, tx_i32 + fx.Int32(i * 256), fx.Int32(0),
                            cache_modifier=_SC0_SC1_CACHE)
            if const_expr(retire is not None):
                retire(tx_i32)
        nred = (i32_grid < fx.Int32(reducers)).select(i32_grid, fx.Int32(reducers))
        if const_expr(hot_reducers):
            nred_hot = (i32_grid < fx.Int32(hot_reducers)).select(i32_grid, fx.Int32(hot_reducers))
            nred = (i32_fp8_rows != fx.Int32(0)).select(nred_hot, nred)
        first = i32_grid - nred
        rs_pick = lds_typed_ptr(fx.Int32(lds_fc_off + 4), T.i32, align=4)  # rs: a reducer CTA's group pick
        if const_expr(rs):  # rs: the first tickets reduce (S2: after the return's posters, a wave a QP)
            rs_np = fx.Int32(0)
            if const_expr(ret):
                rs_np = (fx.Int32(_smr_word(ret_desc, _RT_NQ)) + fx.Int32(3)) // fx.Int32(4)
                if fx.Int32(ticket) < rs_np:
                    _rs_poster(ret_desc, lane, wave, fx.Int32(ticket), i32_cur_tok, N_OUT, chunks, rs_st)
            nred = (i32_grid - rs_np < nred).select(i32_grid - rs_np, nred)
            first = rs_np
        rs_in = fx.Int32(ticket) >= first
        if const_expr(rs):
            rs_in = rs_in & (fx.Int32(ticket) < first + nred)
        if rs_in:
            # tok_done: each reducer wave waits for its own token below instead.
            if const_expr(not tok_done and not rs):
                if tx_i32 < fx.Int32(npes):
                    if const_expr(row_format):
                        # This launch's flag with either format bit (flag << 1 | fp8).
                        seen = fx.Int64(comm_ops.spin_until_shifted_eq_i64(
                            arg_xdb + fx.Int64(tx_i32) * fx.Int64(8), arg_flag, shift=1))
                        fx.ptr_store(fx.Int32(seen & fx.Int64(1)) << tx_i32, fmt_ptr(tx_i32))
                    else:
                        comm_ops.wait_i64_until_equals(arg_xdb + fx.Int64(tx_i32) * fx.Int64(8), flag)
                    if const_expr(l1_acquire):
                        comm_ops.invalidate_l1()
                    else:
                        comm_ops.fence_system_acquire()
            fx.barrier()
            fp8_peers = fx.Int32(0)
            if const_expr(row_format and not tok_done):
                for peer in range_constexpr(npes):
                    fp8_peers = fp8_peers | fx.Int32(fx.ptr_load(fmt_ptr(fx.Int32(peer)), result_type=T.i32))
            inp_rsrc = AddrBuffer(arg_inp)
            idx_rsrc = AddrBuffer(arg_idx)
            out_rsrc = AddrBuffer(arg_out)
            items = i32_cur_tok * fx.Int32(chunks)
            worker = (fx.Int32(ticket) - first) * fx.Int32(4) + wave
            _rt_n = fx.Int32(0)  # smret: lane q counts this wave's items of QP q
            if const_expr(ret):
                _rt_first, _rt_rq, _rt_rs, _rt_bf, _rt_lo, _rt_hi, _rt_end = _smret_setup(ret_desc, lane, i32_cur_tok)
                _rt_io = fx.Int32(_smr_word(ret_desc, _SMR_IO))
                if const_expr(_SMRET_LB):  # live relayed tokens only (own rows first)
                    items = _rt_end * fx.Int32(chunks)
            # rs: a CTA's items are token blocks of 4 (a token a wave), dealt block-major over the groups; it
            # reduces its groups as they complete (one trip of the plain loop without rs)
            rs_ng = fx.Int32(0)  # rs min: no trip without rs
            rs_todo = fx.Int32(0)
            rs_i0 = worker
            rs_step = nred * fx.Int32(4)
            rs_c = fx.Int32(ticket) - first
            rs_tb = (items // fx.Int32(chunks) + fx.Int32(3)) // fx.Int32(4)
            rs_nr = nred
            rf_t0 = None
            rf_rel = None
            rf_xdb = rs_xdb
            if const_expr(rf):  # rf: relayed tokens on P2's tags (the first rf_k reducers), own tokens on all tags
                rf_end = items // fx.Int32(chunks)
                rf_k = (_rt_first == fx.Int32(0)).select(nred, (rf_end <= _rt_first).select(fx.Int32(0), fx.Int32(rf)))
                rf_rel = rs_c < rf_k
                rf_t0 = rf_rel.select(_rt_first, fx.Int32(0))
                rf_nt = rf_rel.select(rf_end - _rt_first, _rt_first)
                rf_nt = (rf_nt > fx.Int32(0)).select(rf_nt, fx.Int32(0))
                rs_nr = rf_rel.select(rf_k, nred - rf_k)
                rs_c = rf_rel.select(rs_c, rs_c - rf_k)
                rs_tb = (rf_nt + fx.Int32(3)) // fx.Int32(4)
                items = (rf_t0 + rf_nt) * fx.Int32(chunks)
                rf_xdb = rf_rel.select(rs_xdb + fx.Int64(16 * 8), rs_xdb)
            rs_g = fx.Int32(0)
            if const_expr(rs):
                rs_ng = fx.Int32(0)
                rs_step = rs_nr * fx.Int32(4 * chunks)
                for g_ in range_constexpr(chunks):
                    rs_has = _rs_off(rs_c, fx.Int32(g_), rs_tb, rs_nr) < rs_tb
                    rs_todo = rs_todo | rs_has.select(fx.Int32(1 << g_), fx.Int32(0))
                    rs_ng = rs_ng + rs_has.select(fx.Int32(1), fx.Int32(0))
                if const_expr(ret):
                    rs_c0, rs_nt = _rs_qp0(ret_desc, _rt_first, i32_cur_tok, _rt_end)
            rs_rdy = fx.Int32(0)  # rs: groups seen ready, not yet reduced (wave-uniform)
            rs_ab = fx.Int32(0)  # rs S2: the arrival slots' LDS buffer
            if const_expr(not rs):  # rs min: the plain loop
                for item in range(worker, items, nred * fx.Int32(4)):
                    tok = item // fx.Int32(chunks)
                    if const_expr(ret):
                        _rt_n = _rt_n + ((tok >= _rt_lo) & (tok < _rt_hi)).select(fx.Int32(1), fx.Int32(0))
                    col = (item - tok * fx.Int32(chunks)) * fx.Int32(256) + lane * fx.Int32(4)
                    src = tok * fx.Int32(topk * row_i32) + col
                    # The id and row loads issue together; the row of an invalid (-1) slot is never written this
                    # launch, so it is zeroed after the load instead of gating the load on the id.
                    id0 = tok * fx.Int32(topk)
                    if const_expr(ret):  # a relayed token's ids
                        id0 = id0 + (tok >= _rt_first).select(_rt_io, fx.Int32(0))
                    eids = [load_at(idx_rsrc, id0 + fx.Int32(k), fx.Int32, 1, idx_cm) for k in range_constexpr(topk)]
                    eids = [_id16(v) for v in eids] if const_expr(relay) else eids
                    # Written through by this rank's CTAs before their tickets (another XCD's, possibly): read past the
                    # caches.
                    shared = load_at(out_rsrc, tok * fx.Int32(row_i32) + col, fx.Int32, 4, _SC0_SC1_CACHE) if const_expr(
                        shared_add) else None
                    if const_expr(tok_done):
                        nvalid = fx.Int32(0)
                        for k in range_constexpr(topk):
                            nvalid = nvalid + ((eids[k] >= fx.Int32(0)) & (eids[k] < fx.Int32(total_experts))).select(
                                fx.Int32(1), fx.Int32(0))
                        target = nvalid * fx.Int32(n_blocks)
                        cnt_addr = arg_inp + arg_tok_off + fx.Int64(tok) * fx.Int64(4)

                        def flag_bits():
                            # Bit npes: every peer's flag is in; bits 0..npes-1: their format bits.
                            bits = fx.Int32(1 << npes)
                            for peer in range_constexpr(npes):
                                seen = fx.Int64(comm_ops.load_i64_acquire(arg_xdb + fx.Int64(peer * 8)))
                                bits = bits & ((seen >> fx.Int64(1)) == arg_flag).select(fx.Int32(-1), fx.Int32(0))
                                bits = bits | (fx.Int32(seen & fx.Int64(1)) << fx.Int32(peer))
                            return bits

                        cnt = fx.Int32(comm_ops.load_i32_acquire(cnt_addr))
                        fbits = flag_bits()
                        while (cnt != target) & ((fbits >> fx.Int32(npes)) == fx.Int32(0)):
                            cnt = fx.Int32(comm_ops.load_i32_acquire(cnt_addr))
                            fbits = flag_bits()
                        fp8_peers = (cnt == target).select(fx.Int32(0), fbits & fx.Int32((1 << npes) - 1))
                        comm_ops.invalidate_l1()
                    fp8_tok = fp8_peers
                    if const_expr(bf16_head_tokens):
                        # The first tokens' rows are BF16 from every sender.
                        fp8_tok = (tok < fx.Int32(bf16_head_tokens)).select(fx.Int32(0), fp8_peers)
                    if fp8_tok == fx.Int32(0):
                        vals = [load_at(inp_rsrc, src + fx.Int32(k * row_i32), fx.Int32, 4, 2) for k in range_constexpr(topk)]
                        acc = Vec.filled(8, 0.0, fx.Float32)
                        for k in range_constexpr(topk):
                            valid = (eids[k] >= fx.Int32(0)) & (eids[k] < fx.Int32(total_experts))
                            words = fx.Vector(vals[k])
                            words = fx.Vector.from_elements(
                                [valid.select(words[w], fx.Int32(0)) for w in range_constexpr(4)], fx.Int32
                            )
                            acc = acc + words.bitcast(fx.BFloat16).to(fx.Float32)
                        if const_expr(ret):  # smret: a relayed token's wire; its bf16 row for the checks
                            _smret_row(_rt_first, _rt_rq, _rt_rs, acc, tok, col, N_OUT)
                            if (tok < _rt_first) | _rt_bf:
                                _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared)
                        else:
                            _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared)
                        if const_expr(bf16_head_tokens):
                            if tok < fx.Int32(bf16_head_tokens):
                                for k in range_constexpr(topk):
                                    store_at(Vec.filled(4, _ROW_POISON, fx.Int32), inp_rsrc,
                                        src + fx.Int32(k * row_i32))
                    else:
                        # Some peer sent FP8 rows: the lane's 8 values are 2 i32 of its FP8 row (byte col * 2) plus the
                        # scale byte of their 32-value block.
                        acc = Vec.filled(8, 0.0, fx.Float32)
                        sc_byte = col // fx.Int32(16)
                        flat = []
                        if const_expr(fp8_flat):
                            for k in range_constexpr(topk):
                                row_k = src - col + fx.Int32(k * row_i32)
                                flat.append((
                                    load_at(inp_rsrc, row_k + col, fx.Int32, 4, 2),
                                    load_at(inp_rsrc, row_k + col // fx.Int32(2), fx.Int32, 2, 2),
                                    load_at(inp_rsrc, row_k + fx.Int32(N_OUT // 4) + sc_byte // fx.Int32(4), fx.Int32, 1, 2),
                                ))
                        for k in range_constexpr(topk):
                            valid = (eids[k] >= fx.Int32(0)) & (eids[k] < fx.Int32(total_experts))
                            peer = valid.select(eids[k], fx.Int32(0)) // fx.Int32(experts_per_rank)
                            row_k = src - col + fx.Int32(k * row_i32)
                            contrib = Vec.filled(8, 0.0, fx.Float32)
                            if const_expr(fp8_flat):
                                flat_bf, flat_fp8, flat_sc = flat[k]
                                flat_scale = ((
                                    (flat_sc >> ((sc_byte & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
                                ) << fx.Int32(23)).bitcast(fx.Float32)
                                flat_quads = [
                                    cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=fx.Vector(flat_fp8)[w], word_sel=False).shuffle(
                                        cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=fx.Vector(flat_fp8)[w], word_sel=True),
                                        [0, 1, 2, 3]) * flat_scale
                                    for w in range_constexpr(2)
                                ]
                                from_fp8 = flat_quads[0].shuffle(flat_quads[1], [0, 1, 2, 3, 4, 5, 6, 7])
                                from_bf16 = fx.Vector(flat_bf).bitcast(fx.BFloat16).to(fx.Float32)
                                flat_fp8_row = ((fp8_tok >> peer) & fx.Int32(1)) != fx.Int32(0)
                                contrib = fx.Vector.from_elements([
                                    valid.select(flat_fp8_row.select(from_fp8[i], from_bf16[i]), fx.Float32(0.0))
                                    for i in range_constexpr(8)], fx.Float32)
                            if const_expr(not fp8_flat):
                                if valid:
                                    if ((fp8_tok >> peer) & fx.Int32(1)) != fx.Int32(0):
                                        words = fx.Vector(load_at(inp_rsrc, row_k + col // fx.Int32(2), fx.Int32, 2, 2))
                                        sc_word = load_at(inp_rsrc, row_k + fx.Int32(N_OUT // 4) + sc_byte // fx.Int32(4),
                                            fx.Int32, 1, 2)
                                        e8m0 = (sc_word >> ((sc_byte & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
                                        scale = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
                                        quads = []
                                        for w in range_constexpr(2):
                                            lo = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=words[w], word_sel=False)
                                            hi = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=words[w], word_sel=True)
                                            quads.append(lo.shuffle(hi, [0, 1, 2, 3]) * scale)
                                        contrib = quads[0].shuffle(quads[1], [0, 1, 2, 3, 4, 5, 6, 7])
                                    else:
                                        words = fx.Vector(load_at(inp_rsrc, row_k + col, fx.Int32, 4, 2))
                                        contrib = words.bitcast(fx.BFloat16).to(fx.Float32)
                            acc = acc + contrib
                        if const_expr(ret):  # smret: a relayed token's wire; its bf16 row for the checks
                            _smret_row(_rt_first, _rt_rq, _rt_rs, acc, tok, col, N_OUT)
                            if (tok < _rt_first) | _rt_bf:
                                _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared)
                        else:
                            _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared)
            for rs_k in range(fx.Int32(0), rs_ng, fx.Int32(1)):
                if const_expr(rs):
                    if rs_rdy == fx.Int32(0):  # a new pick: every wave read the last one
                        fx.barrier()
                        if wave == fx.Int32(0):
                            _rs_pick(rf_xdb, lane, rs_todo, _rs_tag(fx.Int32(arg_flag)), npes, chunks, rs_pick)
                        fx.barrier()
                        rs_w = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(rs_pick).ir_value()))
                        rs_rdy = rs_w & fx.Int32(0xFFFF)
                        if const_expr(row_format):
                            fp8_peers = (rs_w >> fx.Int32(16)) & fx.Int32(0xFF)
                    rs_g = _rs_low(rs_rdy, chunks)
                    rs_rdy = rs_rdy & (fx.Int32(-1) ^ (fx.Int32(1) << rs_g))
                    rs_todo = rs_todo & (fx.Int32(-1) ^ (fx.Int32(1) << rs_g))
                    rs_i0 = _rft(rf_t0, _rs_off(rs_c, rs_g, rs_tb, rs_nr) * fx.Int32(4) + wave) * fx.Int32(chunks) + rs_g
                    _rt_n = fx.Int32(0)
                for item in range(rs_i0, items, rs_step):
                    tok = item // fx.Int32(chunks)
                    if const_expr(ret):
                        _rt_n = _rt_n + ((tok >= _rt_lo) & (tok < _rt_hi)).select(fx.Int32(1), fx.Int32(0))
                    col = (item - tok * fx.Int32(chunks)) * fx.Int32(256) + lane * fx.Int32(4)
                    src = tok * fx.Int32(topk * row_i32) + col
                    # The id and row loads issue together; the row of an invalid (-1) slot is never written this
                    # launch, so it is zeroed after the load instead of gating the load on the id.
                    id0 = tok * fx.Int32(topk)
                    if const_expr(ret):  # a relayed token's ids
                        id0 = id0 + (tok >= _rt_first).select(_rt_io, fx.Int32(0))
                    eids = [load_at(idx_rsrc, id0 + fx.Int32(k), fx.Int32, 1, idx_cm) for k in range_constexpr(topk)]
                    eids = [_id16(v) for v in eids] if const_expr(relay) else eids
                    # Written through by this rank's CTAs before their tickets (another XCD's, possibly): read past the
                    # caches.
                    shared = load_at(out_rsrc, tok * fx.Int32(row_i32) + col, fx.Int32, 4, _SC0_SC1_CACHE) if const_expr(
                        shared_add) else None
                    if const_expr(tok_done):
                        nvalid = fx.Int32(0)
                        for k in range_constexpr(topk):
                            nvalid = nvalid + ((eids[k] >= fx.Int32(0)) & (eids[k] < fx.Int32(total_experts))).select(
                                fx.Int32(1), fx.Int32(0))
                        target = nvalid * fx.Int32(n_blocks)
                        cnt_addr = arg_inp + arg_tok_off + fx.Int64(tok) * fx.Int64(4)

                        def flag_bits():
                            # Bit npes: every peer's flag is in; bits 0..npes-1: their format bits.
                            bits = fx.Int32(1 << npes)
                            for peer in range_constexpr(npes):
                                seen = fx.Int64(comm_ops.load_i64_acquire(arg_xdb + fx.Int64(peer * 8)))
                                bits = bits & ((seen >> fx.Int64(1)) == arg_flag).select(fx.Int32(-1), fx.Int32(0))
                                bits = bits | (fx.Int32(seen & fx.Int64(1)) << fx.Int32(peer))
                            return bits

                        cnt = fx.Int32(comm_ops.load_i32_acquire(cnt_addr))
                        fbits = flag_bits()
                        while (cnt != target) & ((fbits >> fx.Int32(npes)) == fx.Int32(0)):
                            cnt = fx.Int32(comm_ops.load_i32_acquire(cnt_addr))
                            fbits = flag_bits()
                        fp8_peers = (cnt == target).select(fx.Int32(0), fbits & fx.Int32((1 << npes) - 1))
                        comm_ops.invalidate_l1()
                    fp8_tok = fp8_peers
                    if const_expr(bf16_head_tokens):
                        # The first tokens' rows are BF16 from every sender.
                        fp8_tok = (tok < fx.Int32(bf16_head_tokens)).select(fx.Int32(0), fp8_peers)
                    if fp8_tok == fx.Int32(0):
                        vals = [load_at(inp_rsrc, src + fx.Int32(k * row_i32), fx.Int32, 4, 2) for k in range_constexpr(topk)]
                        acc = Vec.filled(8, 0.0, fx.Float32)
                        for k in range_constexpr(topk):
                            valid = (eids[k] >= fx.Int32(0)) & (eids[k] < fx.Int32(total_experts))
                            words = fx.Vector(vals[k])
                            words = fx.Vector.from_elements(
                                [valid.select(words[w], fx.Int32(0)) for w in range_constexpr(4)], fx.Int32
                            )
                            acc = acc + words.bitcast(fx.BFloat16).to(fx.Float32)
                        if const_expr(ret):  # smret: a relayed token's wire; its bf16 row for the checks
                            if const_expr(rs):  # rs: chunk-major in its QP's rows
                                _rs_row(_rt_first, _rt_rq, acc, tok, col, N_OUT, rs_c0, rs_nt)
                            else:
                                _smret_row(_rt_first, _rt_rq, _rt_rs, acc, tok, col, N_OUT)
                            if (tok < _rt_first) | _rt_bf:
                                _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared)
                        else:
                            _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared)
                        if const_expr(bf16_head_tokens):
                            if tok < fx.Int32(bf16_head_tokens):
                                for k in range_constexpr(topk):
                                    store_at(Vec.filled(4, _ROW_POISON, fx.Int32), inp_rsrc,
                                        src + fx.Int32(k * row_i32))
                    else:
                        # Some peer sent FP8 rows: the lane's 8 values are 2 i32 of its FP8 row (byte col * 2) plus the
                        # scale byte of their 32-value block.
                        acc = Vec.filled(8, 0.0, fx.Float32)
                        sc_byte = col // fx.Int32(16)
                        flat = []
                        if const_expr(fp8_flat):
                            for k in range_constexpr(topk):
                                row_k = src - col + fx.Int32(k * row_i32)
                                flat.append((
                                    load_at(inp_rsrc, row_k + col, fx.Int32, 4, 2),
                                    load_at(inp_rsrc, row_k + col // fx.Int32(2), fx.Int32, 2, 2),
                                    load_at(inp_rsrc, row_k + fx.Int32(N_OUT // 4) + sc_byte // fx.Int32(4), fx.Int32, 1, 2),
                                ))
                        for k in range_constexpr(topk):
                            valid = (eids[k] >= fx.Int32(0)) & (eids[k] < fx.Int32(total_experts))
                            peer = valid.select(eids[k], fx.Int32(0)) // fx.Int32(experts_per_rank)
                            row_k = src - col + fx.Int32(k * row_i32)
                            contrib = Vec.filled(8, 0.0, fx.Float32)
                            if const_expr(fp8_flat):
                                flat_bf, flat_fp8, flat_sc = flat[k]
                                flat_scale = ((
                                    (flat_sc >> ((sc_byte & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
                                ) << fx.Int32(23)).bitcast(fx.Float32)
                                flat_quads = [
                                    cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=fx.Vector(flat_fp8)[w], word_sel=False).shuffle(
                                        cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=fx.Vector(flat_fp8)[w], word_sel=True),
                                        [0, 1, 2, 3]) * flat_scale
                                    for w in range_constexpr(2)
                                ]
                                from_fp8 = flat_quads[0].shuffle(flat_quads[1], [0, 1, 2, 3, 4, 5, 6, 7])
                                from_bf16 = fx.Vector(flat_bf).bitcast(fx.BFloat16).to(fx.Float32)
                                flat_fp8_row = ((fp8_tok >> peer) & fx.Int32(1)) != fx.Int32(0)
                                contrib = fx.Vector.from_elements([
                                    valid.select(flat_fp8_row.select(from_fp8[i], from_bf16[i]), fx.Float32(0.0))
                                    for i in range_constexpr(8)], fx.Float32)
                            if const_expr(not fp8_flat):
                                if valid:
                                    if ((fp8_tok >> peer) & fx.Int32(1)) != fx.Int32(0):
                                        words = fx.Vector(load_at(inp_rsrc, row_k + col // fx.Int32(2), fx.Int32, 2, 2))
                                        sc_word = load_at(inp_rsrc, row_k + fx.Int32(N_OUT // 4) + sc_byte // fx.Int32(4),
                                            fx.Int32, 1, 2)
                                        e8m0 = (sc_word >> ((sc_byte & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
                                        scale = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
                                        quads = []
                                        for w in range_constexpr(2):
                                            lo = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=words[w], word_sel=False)
                                            hi = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=words[w], word_sel=True)
                                            quads.append(lo.shuffle(hi, [0, 1, 2, 3]) * scale)
                                        contrib = quads[0].shuffle(quads[1], [0, 1, 2, 3, 4, 5, 6, 7])
                                    else:
                                        words = fx.Vector(load_at(inp_rsrc, row_k + col, fx.Int32, 4, 2))
                                        contrib = words.bitcast(fx.BFloat16).to(fx.Float32)
                            acc = acc + contrib
                        if const_expr(ret):  # smret: a relayed token's wire; its bf16 row for the checks
                            if const_expr(rs):  # rs: chunk-major in its QP's rows
                                _rs_row(_rt_first, _rt_rq, acc, tok, col, N_OUT, rs_c0, rs_nt)
                            else:
                                _smret_row(_rt_first, _rt_rq, _rt_rs, acc, tok, col, N_OUT)
                            if (tok < _rt_first) | _rt_bf:
                                _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared)
                        else:
                            _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared)
                if const_expr(rs):
                    if const_expr(ret):  # rs S2: this CTA's items of (QP, group), if any token is relayed
                        rs_b0 = _rs_off(rs_c, rs_g, rs_tb, rs_nr)
                        rs_bl = rs_b0 + ((rs_tb - fx.Int32(1) - rs_b0) // rs_nr) * rs_nr
                        if (_rft(rf_t0, rs_bl * fx.Int32(4)) + fx.Int32(4) > _rt_first) & (_rft(rf_t0, rs_b0 * fx.Int32(4)) < _rt_end):
                            rs_ab = _rs_arrive(ret_desc, lane, wave, rs_g, _rt_n, _rt_lo, _rt_hi, rs_ab)
            if const_expr(ret and not rs):  # smret: this workgroup's arrivals, the posts of the QPs it completes
                _smret_arrive(ret_desc, lane, wave, fx.Int32(ticket) - first, nred, i32_cur_tok, _rt_end,
                              chunks, N_OUT, _rt_first, _rt_n)

    return fused_combine_tail


def g2_lds_layout(*, BM, npes, compute_bytes):
    """Absolute LDS offsets of the GEMM2 tile past its ``compute_bytes`` compute slab (packed srcmap, weights, peer
    table, fc scratch)."""
    packed = compute_bytes
    weight = packed + BM * 4
    peer = weight + BM * 4
    fc = peer + npes * 8
    # fc: ticket (4 B), flag (8 B at +8), one format word per peer (at +16).
    return {"packed": packed, "weight": weight, "peer": peer, "fc": fc, "bytes": fc + 16 + npes * 4}


def _use_direct_fixed_slot(npes, experts_per_rank, max_tokens_per_rank, cap, tile_m):
    if tile_m <= 0 or max_tokens_per_rank <= 0:
        return False
    required_cap = ((npes * max_tokens_per_rank + tile_m - 1) // tile_m) * tile_m
    # 384 + R (0 <= R <= 64) experts over EP8 / EP4 / EP2, plus EP8 / 16, EP4 / 32 and the internode node
    # layouts (EP8, 8 / 24 / 56 experts a rank).
    family = npes in (8, 4, 2) and 0 <= npes * experts_per_rank - 384 <= 64
    listed = (npes, experts_per_rank) in ((8, 16), (4, 32), (8, 8), (8, 24), (8, 56))
    return (family or listed) and cap == required_cap


# fmt: off
@functools.cache
def compile_mega_moe_stage1(
    *, model_dim: int, inter_dim: int, experts_per_rank: int, fuse_npes: int, fuse_topk: int,
    fuse_cap: int, fuse_mtpr: int, fuse_scale_dim: int, fused: tuple, sort_block_m: int = 64,
    tile_n: int = 256, num_waves: int = 4, grid_mult: int = 2, waves_per_eu_hint: int = 2, num_cu: int = 256,
    bf16_rows_always: bool = False, en_order: int = 0,
    num_dispatch_cu: int = 32, b_nt: int = 3, swiglu_limit: float = 0.0,
    g2_early: tuple = (0, 0), head_uniform: bool = False, g2_epi_lean: int = 0, direct_done: int = 0,
    tok_done: bool = False, tok_counters: bool = False, bf16_head_tokens: int = 0, stream_w: bool = False,
    a_dtype: str = "fp8", act: str = "silu", situ_betas: tuple = (), v41_shared: int = 0, v41_shared_tile: tuple = (32, 128, 256),
    n_major: int = 0, comb_fp8_flat: bool = False,
    local_counts: bool = False, g1_pair: bool = False, g2_wide_fp8: bool = False,
    n_major_halves: bool = False, comb_hot_reducers: int = 0, sh_prod_xcd: bool = False,
    rgq_on: bool = False,
    rgp_off: bool = False,
    dsb_off: bool = False,
    dsa_off: bool = False,
    relay: int = 0,
    smret: int = 0,
    pf_ring: tuple = (),
    spread: bool = True,
    front=None,
    pair_plan: int = 0,
    pair_ring: tuple = (1, 3),
    front_split: tuple = (),
):
    # front (internode.shared.Roles): shared expert units before the wait for the peer's rows: on the producer-free
    # CUs, with rf on every CTA between the own rows' GEMM1 and P2's plan
    # pf_ring: GEMM1 / GEMM2 ring (pf1, nb1, pf2, nb2) of this kernel, () = aiter's; spread: the claim spread
    NUM_WAVES = int(num_waves)
    assert NUM_WAVES > 1, "planner needs one communication wave and at least one grouping wave"
    assert 1 <= waves_per_eu_hint <= 4
    # The ring GEMM cores: 32- or 64-row m-tiles, each wave 64 GEMM1 columns (32 intermediate) and 64 GEMM2 columns.
    # A 64-row m-tile of at most 32 rows runs the half-height bodies.
    assert sort_block_m in (32, 64) and tile_n == 64 * NUM_WAVES
    half_rows = sort_block_m // 2 if sort_block_m == 64 else 0
    assert (2 * inter_dim) % tile_n == 0, "2*inter_dim must tile evenly by tile_n"
    N_TILES = (2 * inter_dim) // tile_n
    GRID_MULT_VALUES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    assert grid_mult in GRID_MULT_VALUES, "grid_mult out of range"
    dispatch_blocks = int(num_dispatch_cu)
    assert 0 < dispatch_blocks < num_cu * grid_mult - 1, "num_dispatch_cu must leave consumers"
    assert dispatch_blocks % fuse_npes == 0, "num_dispatch_cu must be divisible by fuse_npes"
    planner_blocks = 1
    # Keep the fused grid on an exact CU multiple instead of appending control/producer CTAs as a tail.
    grid_x = num_cu * grid_mult - planner_blocks - dispatch_blocks
    assert grid_x > 0, "consumer grid must remain positive"
    launch_grid_x = planner_blocks + dispatch_blocks + grid_x
    assert launch_grid_x <= num_cu * 33 + 1

    assert a_dtype in ("fp8", "fp4")
    a_fp4 = a_dtype == "fp4"
    TOTAL_THREADS = NUM_WAVES * 64
    # v41_shared (0: none): the kernel also computes the V4.1-Flash shared expert of this rank's rows (shared_in,
    # v41_shared_expert's tiles, GEMM1 K split v41_shared) into its combine output, and the combine adds the routed
    # sum to it. v41_shared_tile: (m-tile rows, activation columns of a GEMM1 unit, hidden columns of a GEMM2
    # unit). Rank-local: the cross-rank protocol is the one without it. The GEMM1 units run from the kernel's entry
    # (they need no dispatch) on the CTAs of the CUs without a producer, the GEMM2 units after the routed work,
    # before the CTA's combine ticket; each kind is claimed from its own counter of the rank.
    assert v41_shared in (0, 1, 2)
    if v41_shared:
        assert swiglu_limit > 0 and not tok_done and NUM_WAVES == 4, "v41_shared: clamped SwiGLU, no tok_done"
        assert v41_shared_in_layout(fuse_npes, experts_per_rank, model_dim, inter_dim), "v41_shared: V4.1 layouts"
    sh_bm, sh_g1_cols, sh_g2_cols = (int(v) for v in v41_shared_tile)
    # 128-row m-tiles: the GEMM1 ring one weight step ahead over three stages, which fits the CTA's LDS.
    sh_ring = (1, 3, 2, 4) if sh_bm == 128 else None
    sh_n1, sh_n2 = v41_shared_units(model_dim, inter_dim, sh_g1_cols, sh_g2_cols)
    # sh_prod_xcd (v41_shared): the producers are the first-half workgroups of XCDs 1 .. sh_prod_xcds (workgroup b
    # runs on XCD b % 8, CU b // 8 of it), so the other XCDs' CUs, where the shared GEMM1 units run, hold none.
    SH_PROD_XCD = bool(sh_prod_xcd)
    sh_prod_xcds = int(num_dispatch_cu) // (num_cu // 8) if SH_PROD_XCD else 0
    assert not SH_PROD_XCD or (v41_shared and grid_mult == 2 and num_cu % 8 == 0 and 0 < sh_prod_xcds < 8
        and sh_prod_xcds * (num_cu // 8) == int(num_dispatch_cu))

    fz_npes, fz_epr, fz_k = int(fuse_npes), int(experts_per_rank), int(fuse_topk)
    fz_cap, fz_mtpr = int(fuse_cap), int(fuse_mtpr)
    if fz_npes * fz_mtpr > 1 << 24:
        raise ValueError("MegaMoE v2 source-token encoding exceeds 24 bits")
    if fz_k > 1 << 8:
        raise ValueError("MegaMoE v2 top-k slot encoding exceeds 8 bits")
    fz_tile_m = int(sort_block_m)
    assert fz_cap % fz_tile_m == 0, f"fuse_cap({fz_cap}) % tile_m({fz_tile_m}) != 0"
    if not _use_direct_fixed_slot(fz_npes, fz_epr, fz_mtpr, fz_cap, fz_tile_m):
        raise ValueError(
            "small-input stage1 needs an EP8 / EP4 / EP2 fixed-slot layout of 384 + R experts, EP8 / 16, EP4 / 32 "
            "or an EP8 node layout (8 / 24 / 56 experts a rank)"
        )
    fz_total_experts = fz_npes * fz_epr
    # local_counts: see emit_direct_fixed_slot_payload's send_cnt. An expert's slots are then grouped by source rank.
    LOCAL_COUNTS = bool(local_counts)
    assert not LOCAL_COUNTS or (tok_counters and fz_cap == fz_npes * fz_mtpr)
    half_counts = fz_epr * (fz_npes if LOCAL_COUNTS else 1)
    # Producers load their token (experts, remote pointers, row, scales, weights) ahead of the payload loop and
    # quantize the bf16 input row to MXFP8 (MXFP4 for a_dtype fp4) once; a producer wave sends pre_rounds tokens
    # (one per round) so that the mtpr tokens fit.
    pre_rounds = ceildiv(fz_mtpr, dispatch_blocks * NUM_WAVES)
    assert 0 <= direct_done <= _DIRECT_DONE_INC
    # Per-launch step of the expected source-flag value (see _DIRECT_DONE_INC); every bucket of a runtime and every
    # rank use the same direct_done setting, so they agree on it.
    done_step = _DIRECT_DONE_INC if direct_done else fz_npes
    assert not tok_done or tok_counters, "tok_done needs the runtime's per-token counters"
    # A tok_done rank leaves without the peers' flags, so its next launch's producers can add to a peer's expert
    # counters before that peer's combine zeroes them. A runtime with tok_done buckets (tok_counters) keeps two halves
    # of the counters by launch parity: launch N counts into half N & 1 and its last WG zeroes that half; the next
    # one a peer can add to it is launch N + 2, which needs this rank's launch N + 1 sources, so launch N is over.
    # The routes' srcmap and weight slots follow the same halves: the offsets restart at 0 in every launch, so a
    # rank's launch N + 1 routes would otherwise overwrite the slots of launch N routes a peer's GEMM1 / GEMM2 still
    # reads (that peer's sources are not done with launch N). The token rows, indexed by source token, are
    # single-buffered: a run-ahead launch would overwrite them as it did the srcmap.
    b_cache_modifier = int(b_nt)
    fz_nbytes = model_dim // (2 if a_fp4 else 1)
    fz_scale_bytes = int(fuse_scale_dim)
    fz_scale_n_i32 = (fz_scale_bytes + 3) // 4 if fz_scale_bytes > 0 else 0
    if fz_scale_n_i32 > 64:
        raise ValueError("direct fixed-slot dispatch supports at most 64 packed scale columns")
    fz_enable_scales = fz_scale_bytes > 0

    # fused = (BN, BK, recv_cap, fc_reducers): after its GEMM1 tiles every CTA runs GEMM2 + P2P scatter tiles
    # of its XCD's m-tiles (each gated on that m-tile's GEMM1 completion) and then the fused combine tail.
    # Each XCD drains a contiguous slice of the m-major work space.
    g2_bn, _g2_bk, g2_recv_cap, fused_reducers = fused
    assert fused_reducers > 0, "the fused combine needs reducers"
    assert model_dim % g2_bn == 0 and NUM_WAVES == 4 and fz_npes <= 47 and g2_bn == 256
    DSB_ON = DSB_MIN <= fz_mtpr <= DSB_MAX and not dsb_off  # dsb: GEMM2's n-block here
    if DSB_ON:
        g2_bn = DSB_BN
        assert model_dim % 512 == 0 and 512 % g2_bn == 0, "dsb: 512-column groups of n-blocks"
    g2_n_blocks = model_dim // g2_bn
    # The P2P row stores go to the uncached shmem heap; non-temporal stores there are slower (store_cm=0).
    # GEMM2 masks the padding rows of each tile itself, so the plan leaves their srcmap unwritten.
    # An expert's slots go round-robin over its m-tiles (slots arrive grouped by source rank, so contiguous m-tiles
    # would send each GEMM2 tile's rows to one or two ranks). GEMM1 and GEMM2 reach every slot through the srcmap
    # and the m-tile's rows from the CTA's local plan.
    assert fz_cap // fz_tile_m < 1 << 15, "the rows word keeps the m-tile count in its high half"
    # GEMM1 units and GEMM2 tiles run the gemm_ring cores: their weights pf 128-K steps ahead and their activation
    # rows through an nbuf-stage LDS DMA ring; each wave owns the m-tile's rows x 32 intermediate (GEMM1) or 64 hidden
    # (GEMM2) columns. At V4-Pro's model dim the GEMM2 weights go one step ahead (two spill).
    # front_split (chunks, ascending): the relayed rows land and go to their experts in column parts cut at these
    # 1024-value chunks; the plan waits for the first part, a GEMM1 unit for each later one before it loads its columns.
    # The producers' stores are written through then, without release fences (the later parts land beside the GEMMs).
    FRONT_SPLIT = tuple(int(v) for v in front_split)
    assert not FRONT_SPLIT or (relay and not LOCAL_COUNTS and not direct_done and pre_rounds == 1 and not a_fp4
        and len(FRONT_SPLIT) < fz_npes and list(FRONT_SPLIT) == sorted({v for v in FRONT_SPLIT if 0 < v < model_dim // 1024})
        ), "front_split: the relay kernels of one token a producer wave"
    fs_ring = {"gate_step": tuple(v * 8 for v in FRONT_SPLIT)} if FRONT_SPLIT else {}
    # pair_plan (mori's small kernel): an expert's m-tiles 2j and 2j + 1 are one GEMM1 work item a n-tile (128 rows, W1
    # read once); GEMM2 stays per m-tile. Bits: 1 on; 4 W1 through the cache; 16 / 32 the weight loads 1 / 2 / 4 MFMAs
    # apart; 64 a row tile's activations one ahead; 128 only when the rank's m-tiles exceed a round of the grid; 256 not
    # on a rank whose plan reads W1 cached. pair_ring: the pair body's (steps ahead, stages).
    PAIR_PLAN = int(pair_plan)
    assert not PAIR_PLAN or (PAIR_PLAN & 1 and not PAIR_PLAN & ~(1 | 4 | 16 | 32 | 64 | 128 | 256))
    assert not PAIR_PLAN or (sort_block_m == 64 and not g1_pair and not n_major and not en_order & 1
        and not LOCAL_COUNTS), "pair_plan: 64-row m-tiles, without the pair / order knobs"
    PAIR_WGAP = (0, 1, 2, 4)[(PAIR_PLAN >> 4) & 3]
    ring_pfp, ring_nbp = (int(v) for v in pair_ring)
    smk_pf = bool(pf_ring)
    ring_pf1, ring_nb1, ring_pf2, ring_nb2 = tuple(pf_ring) if smk_pf else (2, 4, (2 if model_dim <= 5120 else 1), 6)
    if DSB_ON:  # dsb: GEMM2's weight steps ahead at its n-block
        ring_pf2 = DSB_PF2
    g1_a_bytes = gemm1_ring_lds_bytes(a_fp4=a_fp4, model_dim=model_dim, bm=sort_block_m * (2 if g1_pair else 1),
        nw=NUM_WAVES, nbuf=ring_nb1)
    if PAIR_PLAN:
        g1_a_bytes = max(g1_a_bytes, gemm1_ring_lds_bytes(a_fp4=a_fp4, model_dim=model_dim, bm=2 * sort_block_m,
            nw=NUM_WAVES, nbuf=ring_nbp))
    g2_lay = g2_lds_layout(BM=sort_block_m, npes=int(fuse_npes), compute_bytes=max(sort_block_m * (g2_bn + 4) * 4,
        gemm2_ring_lds_bytes(inter_dim=inter_dim, bm=sort_block_m, nw=NUM_WAVES, nbuf=ring_nb2)))
    # The combine's last WG zeroes the expert counters one per thread.
    assert LOCAL_COUNTS or fz_epr <= TOTAL_THREADS, "the combine resets at most one expert counter per thread"
    # The combine input is in the uncached shmem heap: the reducers only need to drop their L1.
    RS_ON = bool(RS_STREAM & 1) and not tok_done and not v41_shared  # rs: streaming reducers
    RS_ON = RS_ON and fz_mtpr >= RS_MIN  # rs min: a smaller bucket builds the plain kernel
    # A rank leaves on the peers' group tags, before their last tickets zero the counters: its next launch needs the other half.
    assert not RS_ON or tok_counters, "rs: the counters by launch parity"
    _DSA_WARM = (6, 1, 4, 2, 0, 1)  # dsa warm
    DSA_WARM_ON = (not dsa_off and bool(relay) and fz_mtpr >= 64 and not v41_shared and tile_n == 256
                   and fz_mtpr < 1024)
    RF_ON = (bool(relay) and bool(smret) and RS_ON and not RS_DBG & 1 and LOCAL_COUNTS and bool(tok_counters)
             and (en_order & 3) == 3 and not n_major and not g1_pair and int(g2_early[0]) == 0
             and not direct_done and fz_epr <= 64 and fz_mtpr >= _RF_MIN)  # rf: relayed-first kernels
    RG_ZR = _RG_ZT.get(int(fz_mtpr), 0) if (RS_ON and not RF_ON and int(g2_early[0]) == 0) else 0  # dec zt
    RG_Z_ON = RG_ZR > 0 or (RG_Z > 0 and RS_ON and not RF_ON and _RG_MIN <= fz_mtpr <= _RG_MAX and int(g2_early[0]) == 0)  # rg z
    RG_Z_ON = RG_Z_ON and num_cu * grid_mult > (RG_ZR + _RG_ZPAD if RG_ZR > 0 else RG_Z)  # rg z: CTAs past it exist
    RG_ZC = RG_ZR + _RG_ZPAD if RG_ZR > 0 else RG_Z  # dec zt: the reducer-only CTAs
    RG_LAG_ON = RG_LAG > 0 and RS_ON and not RF_ON and _RG_MIN <= fz_mtpr <= _RG_MAX  # rg lag
    RG_G1W_ON = RG_G1W > 0 and RS_ON and not RF_ON and _RG_MIN <= fz_mtpr <= _RG_MAX  # rg g1w
    RG_E_ON = RG_E > 0 and RS_ON and not RF_ON and _RG_EMIN <= fz_mtpr <= _RG_MAX  # rg e
    RG_E_ON = RG_E_ON and num_cu * grid_mult > RG_E  # rg e: CTAs past it exist
    RG_ZAN = _RG_ZA.get(int(fz_mtpr), 0) if (RG_Z_ON or RG_E_ON) else 0  # dec za
    RG_ZQP = _RG_ZQ.get(int(fz_mtpr), 0) if (RG_Z_ON or RG_E_ON) and rgq_on else 0  # rg zq
    RET_OE_ON = RF_ON and (_RET_OE_MAX == 0 or fz_mtpr <= _RET_OE_MAX)  # ret oe
    RET_P1_ON = RF_ON and fz_mtpr >= _RET_P1_MIN  # ret p1x / p1b
    RET_XS_ON = bool(relay) and fz_mtpr >= _RET_XS_MIN  # ret xs (t1k: per runtime)
    RET_G2W_ON = RF_ON and fz_mtpr >= _RET_G2W_MIN and not rgp_off  # ret g2w (t1k: per runtime)
    _RF_KR = _RF_K2 if fz_mtpr >= _RF_K2_MIN and not rgp_off else _RF_K  # rf K per runtime (t1k)
    _RF_A_RT = _RF_P1A if fz_mtpr >= _RF_P1A_MIN else 256  # rf P1a (t1k: per runtime; 256: no P1b)
    assert not RS_ON or (model_dim % 512 == 0 and fz_npes == 8), "rs: 512-column groups, 8 peers"
    fused_combine_tail = make_fused_combine_tail(rs=RS_ON and not RS_DBG & 1, lds_fc_off=g2_lay["fc"], reducers=fused_reducers,
        npes=int(fuse_npes), topk=int(fuse_topk), total_experts=fz_total_experts,
        experts_per_rank=fz_epr, N_OUT=model_dim, flag_is_value=True, l1_acquire=True, row_format=True,
        reset_running=half_counts * (2 if RF_ON else 1), reset_tok=fz_mtpr if tok_counters else 0, tok_done=tok_done,
        n_blocks=g2_n_blocks, bf16_head_tokens=bf16_head_tokens, fp8_flat=comb_fp8_flat,
        shared_add=bool(v41_shared), hot_reducers=int(comb_hot_reducers), relay=bool(relay),
        ret=bool(smret), rf=(_RF_KR if RF_ON else 0))
    # The GEMM2 scratch words (the claim result, the plan word) are written while GEMM1 runs: past its A buffers.
    g2_scratch_off = max(g2_lay["bytes"], g1_a_bytes)
    lds_pool_bytes = max(g1_a_bytes, (g2_scratch_off + 16 + 15) // 16 * 16)
    # The shared units run before and after the routed work, in the pool.
    if v41_shared:
        lds_pool_bytes = max(lds_pool_bytes, v41_shared_lds_bytes(model_dim=model_dim, inter_dim=inter_dim,
            bm=sh_bm, g1_cols=sh_g1_cols, ring=sh_ring))
    if front is not None:
        lds_pool_bytes = max(lds_pool_bytes, front.lds_bytes)
    # The combine reducers spin until every CTA has taken its ticket, so no CTA may still be waiting for a
    # slot: the whole grid must be co-resident (2 CTAs per CU: <= 256 VGPRs and half the 160 KiB LDS, the
    # SharedStorage below).
    plan_chunks = (fz_epr + 63) // 64
    plan_src_words = plan_chunks * 64 * fz_npes if LOCAL_COUNTS else 4
    if PAIR_PLAN:  # per expert slot its inclusive work-item tiles
        plan_src_words = plan_chunks * 64
    lds_bytes = lds_pool_bytes + 16 + 2 * plan_chunks * 64 * 4 + (plan_src_words * 4 if LOCAL_COUNTS or PAIR_PLAN else 0)
    if RF_ON:  # rf: P2's tables
        lds_bytes += (2 * 64 + 64 * fz_npes) * 4
    assert grid_mult <= 2 and (grid_mult if PAIR_PLAN else 2) * lds_bytes <= 160 * 1024, (grid_mult, lds_bytes)
    assert grid_mult == 1 or waves_per_eu_hint >= 2, "two CTAs a CU need two waves a SIMD"
    # Every launch ends in a cross-rank exchange, so a rank can only enter launch N+1 after every peer has
    # entered launch N (its plan waits for all sources) and finished launch N-1. All cross-rank buffers a launch
    # writes before its own plan are parity double-buffered, so there is no launch handshake:
    #  - the roles go by block id, and no CTA waits at entry: the previous launch's last WG (the combine's last
    #    ticket, when every CTA is past its reads of them) zeroed the counters and left its epoch, parity and
    #    expected words, which every CTA reads past L2 and advances itself (stream order puts that launch's stores
    #    before this launch's loads);
    #  - every CTA waits for the sources and builds the plan in its own LDS; the plan CTA's flag is one i64
    #    (launch_epoch << 32 | num_valid).
    # Launches of every grid size share one epoch word: the plan, G2-ready and combine flags compare epochs, and
    # per-grid-size epochs would let a flag left by a launch of the other grid size pass (or block) the wait.
    entry_slot = len(GRID_MULT_VALUES)

    # g2_early = (K, P): one CTA in K (by in-XCD workgroup index) leaves GEMM1 for GEMM2 after a unit claimed past
    # P/16 of its XCD's GEMM1 slice, so the GEMM2 scatter uses the XGMI links the finished dispatch left idle while
    # GEMM1 still runs. GEMM2 units then take their own claim word (word 3 of the XCD's line) instead of following
    # the GEMM1 units on the GEMM1 counter.
    G2_EARLY_K, G2_EARLY_P = (int(v) for v in g2_early)
    # n_major: a rank with a hot expert (_HOT_EXPERT_MIN_ROWS rows, so several m-tiles) claims the
    # whole m-tiles of each XCD slice column by column, so the units of one weight stripe run together and read
    # it from the XCD's L2 (1: GEMM1; 2: GEMM2 too).
    N_MAJOR = int(n_major)
    assert N_MAJOR in (0, 1, 2)
    N_MAJOR_HALVES = bool(n_major_halves)
    assert not N_MAJOR_HALVES or N_MAJOR
    # g1_pair (with n_major): such a rank claims two GEMM1 units at a time, and two that are the same column of
    # consecutive m-tiles of one expert run as one unit of twice the rows, which loads the weight stripe once.
    G1_PAIR = bool(g1_pair)
    assert not G1_PAIR or (N_MAJOR and G2_EARLY_K > 0 and sort_block_m == 64)
    assert G2_EARLY_K == 0 or (G2_EARLY_K >= 2 and 0 < G2_EARLY_P < 16)
    # en_order (FusedStage1Knobs.en_order): bit 1 runs the GEMM1 units, bit 2 the GEMM2 units, of the run of one
    # expert's m-tiles that lies wholly inside an XCD's slice in (expert, n)-major order, so the m-tiles of the run
    # read each weight tile at about the same time (same L2) instead of a row of n-tiles apart; bit 4 reads the
    # weights of such grouped units through the cache. A reordering of the units: every tile computes as before.
    # bf16_rows_always (FusedStage1Knobs.bf16_rows_always): every rank sends BF16 GEMM2 rows.
    assert 0 <= en_order < 8, "en_order takes bits 1, 2 and 4"

    @fx.struct
    class SharedStorage:
        pool: fx.Array[fx.Int8, lds_pool_bytes, 16]
        # Work-unit broadcast word, kept out of the pool: a fast wave's next ring copy must not race the slower
        # waves' read of the unit it starts.
        work_word: fx.Array[fx.Int8, 16, 16]
        # Per expert slot (64-expert chunks): its inclusive tile count and its row count.
        plan_incl: fx.Array[fx.Int32, plan_chunks * 64, 16]
        plan_count: fx.Array[fx.Int32, plan_chunks * 64, 16]
        # local_counts: per expert slot and source rank, the expert's rows from the ranks before it.
        plan_src: fx.Array[fx.Int32, plan_src_words, 16]
        if RF_ON:  # rf: P2's tables (inclusive m-tiles, relayed counts, relayed source prefixes)
            rf_incl2: fx.Array[fx.Int32, 64, 16]
            rf_cnt2: fx.Array[fx.Int32, 64, 16]
            rf_src2: fx.Array[fx.Int32, 64 * fz_npes, 16]

    swiglu_suffix = "" if swiglu_limit <= 0 else f"_sl{str(float(swiglu_limit)).replace('.', 'p')}"
    kernel_name = (
        f"megamoe_small_stage1_v6_w{NUM_WAVES}_gm{grid_mult}_dcu{dispatch_blocks}_wpe{waves_per_eu_hint}"
        f"_bnt{b_cache_modifier}{swiglu_suffix}{'' if act == 'silu' else '_' + act}"
        f"_fused{'_'.join(str(v) for v in fused)}"
        f"{f'_g2l{g2_epi_lean}' if g2_epi_lean else ''}"
        f"{'_hu' if head_uniform else ''}{f'_dn{direct_done}' if direct_done else ''}"
        f"{'_td' if tok_done else ''}"
        f"{'_b16ra' if bf16_rows_always else ''}{f'_en{en_order}' if en_order else ''}"
        f"{f'_ek{G2_EARLY_K}p{G2_EARLY_P}' if G2_EARLY_K else ''}"
        f"{'_stw' if stream_w else ''}"
        f"{f'_nm{n_major}' if n_major else ''}{'_cff' if comb_fp8_flat else ''}{'_lc' if local_counts else '_tc' if tok_counters else ''}{'_gp' if g1_pair else ''}{'_wf8' if g2_wide_fp8 else ''}{'_nh' if n_major_halves else ''}"
        f"{f'_hr{comb_hot_reducers}' if comb_hot_reducers else ''}"
        f"{'_afp4' if a_fp4 else ''}"
        f"{f'_dbn{g2_bn}p{ring_pf2}' if DSB_ON else ''}"
        f"{'_sp' if spread else ''}"
        f"{'_fs' + 'k'.join(map(str, FRONT_SPLIT)) if FRONT_SPLIT else ''}"
        f"{'_pf' if smk_pf else ''}{f'_pp{PAIR_PLAN}r{ring_pfp}{ring_nbp}' if PAIR_PLAN else ''}"
        f"{'_px' if sh_prod_xcd else ''}"
        f"{'_rgp' if rgp_off else ''}"
        f"{'_rgz264' if RG_Z_ON else ''}{f'_rga{RG_ZAN}' if RG_ZAN > 0 else ''}{f'_rgq{RG_ZQP}' if RG_ZQP > 0 else ''}{'_rgl0' if RG_LAG_ON else ''}{'_rgw0' if RG_G1W_ON else ''}{'_rge264' if RG_E_ON else ''}"
        f"{f'_rf{_RF_K}' if RF_ON else ''}"
        f"{'' if RF_ON else ''}{'_pol' if RET_P1_ON else ''}{'_oe' if RET_OE_ON else ''}{'_xs4lt' if RET_XS_ON else ''}{'_gw1r' if RET_G2W_ON else ''}"
        f"{f'_k{_RF_KR}' if RF_ON and _RF_KR != _RF_K else ''}"
        f"{f'_a{_RF_A_RT}' if RF_ON else ''}"
        f"{'_e' if RF_ON else ''}"
        f"{'_rst3' if RS_ON else ''}"
        f"{'_rso' if fz_mtpr >= _RS_ORD_MIN else ''}"
        f"{f'_v41sh{v41_shared}m{sh_bm}n{sh_g1_cols}x{sh_g2_cols}' if v41_shared else ''}"
        f"{f'_rl{relay}' if relay else ''}"
        f"{''}{'_dw6s1b4v2c0d1m64' if DSA_WARM_ON else ''}"
        f"{f'_rt{smret}' if smret else ''}"
        f"{front.s.tag() if front is not None else ''}"
    )
    assert not relay or (not a_fp4 and not v41_shared), "relay: fp8 rows, no shared_in"
    assert not smret or relay, "smret: with the relay"

    @flyc.jit
    def stage1_body(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32, sh_args,
    ):
        # The kernel body; sh_args: v41_shared's six addresses (x, its scales, gate_up and its scales, down and
        # its scales), None without it.
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        disp_t = ptr_buf_tensor(addr_disp, fx.Int64)
        parity_t = ptr_buf_tensor(addr_parity, fx.Int32)
        expected_t = ptr_buf_tensor(addr_expected, fx.Int32)

        def _disp_ptr(slot):
            v = disp_t[fx.Int32(int(slot))]
            if const_expr(head_uniform):
                v = fx.Int64(comm_ops.wave_uniform_i64(v))
            return v

        def _sgpr_ptr(slot):
            # A pointer the consumer loops hold across the GEMMs: in SGPRs, as a VGPR pair it spills the K loops.
            return fx.Int64(comm_ops.wave_uniform_i64(_disp_ptr(slot)))

        a_work_head = _sgpr_ptr(DispatchSlot.WORK_HEAD)
        token_offsets = (_disp_ptr(DispatchSlot.TOKEN_ROWS), _disp_ptr(DispatchSlot.TOKEN_SCALES))

        # Roles by block id. The previous launch's last WG left the entry state (_retire): its epoch, parity and
        # expected source value, read past L2 here, and zeroed work and producer counters.
        cta = fx.Int32(fx.block_idx.x)
        old_epoch = buf_copy_load(ptr_buf_tensor(_disp_ptr(DispatchSlot.LAUNCH_EPOCH), fx.Int32), fx.Int32(entry_slot),
            cache_modifier=_SC0_SC1_CACHE)
        launch_epoch = fx.Int32(rocdl.readfirstlane(T.i32, old_epoch)) + fx.Int32(1)

        def _next_epoch():
            # This launch's parity and expected source value: the previous launch's, advanced.
            old_parity = buf_copy_load(parity_t, fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
            old_expected0 = buf_copy_load(expected_t, fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
            old_expected1 = buf_copy_load(expected_t, fx.Int32(1), cache_modifier=_SC0_SC1_CACHE)
            parity = old_parity ^ fx.Int32(1)
            return parity, (parity == fx.Int32(0)).select(old_expected0, old_expected1) + fx.Int32(done_step)

        payload_parity, payload_expected = _next_epoch()
        owner = cta == fx.Int32(0)
        producer = (cta > fx.Int32(0)) & (cta <= fx.Int32(dispatch_blocks))
        producer_slot = cta - fx.Int32(1)
        if const_expr(SH_PROD_XCD):
            prod_xcd = cta & fx.Int32(7)
            producer = (cta < fx.Int32(num_cu)) & (prod_xcd >= fx.Int32(1)) & (prod_xcd <= fx.Int32(sh_prod_xcds))
            producer_slot = (cta >> fx.Int32(3)) * fx.Int32(sh_prod_xcds) + prod_xcd - fx.Int32(1)
        # tok_counters: this launch's half of the expert counters (every rank's launch has the same entry epoch).
        running_half = launch_epoch & fx.Int32(1) if const_expr(tok_counters) else None
        # tok_counters: byte offset of this launch's half of the srcmap and weight slots.
        meta_half = fx.Int64(running_half) * fx.Int64(fz_epr * fz_cap * 4) if const_expr(tok_counters) else None

        def _slot_meta_ptr(slot):
            v = _disp_ptr(slot)
            return v + meta_half if const_expr(tok_counters) else v

        def _retire(tx):
            # The last WG of the launch (every CTA read the entry state and took its last work, G2 and producer
            # counts before its combine ticket) leaves the next launch its entry state; the kernel boundary
            # orders these stores before that launch's entry loads. The parity and expected words are reloaded
            # (still this launch's entry values) rather than held through the launch.
            if tx < fx.Int32(8):
                # The XCD's work counter and its counts of its own GEMM1 units in the m-tiles cut at its slice ends.
                work_head_t = ptr_buf_tensor(_disp_ptr(DispatchSlot.WORK_HEAD), fx.Int32)
                for word in range_constexpr(4 if G2_EARLY_K > 0 else 3):
                    buf_copy_store(work_head_t, tx * fx.Int32(16) + fx.Int32(word), fx.Int32(0),
                        cache_modifier=_SC0_SC1_CACHE)
                if const_expr(RG_Z_ON):  # rg z: the GEMM2 claim word
                    buf_copy_store(work_head_t, tx * fx.Int32(16) + fx.Int32(9), fx.Int32(0),
                        cache_modifier=_SC0_SC1_CACHE)
                if const_expr(RF_ON):  # rf: phase 1's cut counts and claim word
                    for word in range_constexpr(4, 9):
                        buf_copy_store(work_head_t, tx * fx.Int32(16) + fx.Int32(word), fx.Int32(0),
                            cache_modifier=_SC0_SC1_CACHE)
            if const_expr(LOCAL_COUNTS):
                send_t = ptr_buf_tensor(_disp_ptr(DispatchSlot.SEND_CNT), fx.Int32)
                # The counters and the word past them (routes past _LOCAL_COUNT_ROUTE_ADDS).
                for i in range_constexpr(ceildiv(fz_total_experts + 1, TOTAL_THREADS)):
                    if tx + fx.Int32(i * TOTAL_THREADS) < fx.Int32(fz_total_experts + 1):
                        buf_copy_store(send_t, tx + fx.Int32(i * TOTAL_THREADS), fx.Int32(0),
                            cache_modifier=_SC0_SC1_CACHE)
            if const_expr(RF_ON):  # rf: the relayed class's counters and the own-token count
                send_t2 = ptr_buf_tensor(_disp_ptr(DispatchSlot.SEND_CNT), fx.Int32)
                for i in range_constexpr(ceildiv(fz_total_experts + 2, TOTAL_THREADS)):
                    if tx + fx.Int32(i * TOTAL_THREADS) < fx.Int32(fz_total_experts + 2):
                        buf_copy_store(send_t2, tx + fx.Int32(i * TOTAL_THREADS + fz_total_experts + 1),
                            fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
            if tx == fx.Int32(0):
                parity, expected = _next_epoch()
                buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.GROUP_DONE), fx.Int32), fx.Int32(0),
                    fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(expected_t, parity, expected, cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(parity_t, fx.Int32(0), parity, cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.LAUNCH_EPOCH), fx.Int32), fx.Int32(entry_slot),
                    launch_epoch, cache_modifier=_SC0_SC1_CACHE)
                if const_expr(v41_shared):
                    # Every CTA made its last shared claims before its ticket.
                    for head in range_constexpr(_SH_HEAD, _SH_HEAD2 + 1):
                        buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.SH_SYNC), fx.Int32), fx.Int32(head),
                            fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)

        if producer:
            prefetch_args = dict(  # noqa: C408
                fz_k=fz_k, fz_epr=fz_epr, fz_total_experts=fz_total_experts, fz_dim=model_dim,
                fz_scale_n_i32=fz_scale_n_i32, addr_disp=addr_disp, addr_in_tok=addr_in_tok,
                addr_in_idx=addr_in_idx, addr_in_wts=addr_in_wts, i32_cur_tok=i32_cur_tok,
                dispatch_blocks=dispatch_blocks, producer_slot=producer_slot, uniform=head_uniform, fz_fp4=a_fp4,
                relay=bool(relay),
                xs=RET_XS_ON,
                lean=bool(FRONT_SPLIT),
                fs=FRONT_SPLIT,
            )
            # Only the first round loads ahead; the payload loop loads the later rounds itself.
            prefetched = None
            if const_expr(not RET_OE_ON):
                prefetched = [prefetch_direct_fixed_slot_token(**prefetch_args)]
            if const_expr(RET_OE_ON):  # ret oe: round 0 in the loop
                prefetched = [{"tables": _dispatch_tables(addr_disp, head_uniform)[0]}]
            rf_arg = None
            if const_expr(RF_ON):  # rf: the first relayed token
                rf_arg = (fx.Int32(_smr_word(_disp_ptr(DispatchSlot.RELAY_DESC), _SMR_FIRST)),)
            emit_direct_fixed_slot_payload(
                num_waves=NUM_WAVES, fz_npes=fz_npes, fz_epr=fz_epr, fz_k=fz_k, fz_cap=fz_cap,
                fz_mtpr=fz_mtpr, rank=i32_rank, fz_nbytes=fz_nbytes, fz_scale_n_i32=fz_scale_n_i32,
                fz_enable_scales=fz_enable_scales, i32_cur_tok=i32_cur_tok, dispatch_blocks=dispatch_blocks,
                producer_slot=producer_slot, parity=payload_parity, expected=payload_expected,
                prefetched=prefetched, route_rounds=pre_rounds, prefetch_args=prefetch_args,
                direct_done=direct_done, running_half=running_half,
                send_cnt=_disp_ptr(DispatchSlot.SEND_CNT) if LOCAL_COUNTS else None,
                done_word=lds_typed_ptr(fx.Int32(g2_scratch_off + 12), T.i32, align=4) if LOCAL_COUNTS else None,
                rf=rf_arg,
                lean=bool(FRONT_SPLIT),
                fs=FRONT_SPLIT,
                fs_ctx=(_disp_ptr(DispatchSlot.RELAY_DESC), _disp_ptr(DispatchSlot.FS_CNT)) if FRONT_SPLIT else None,
            )
        if owner:
            emit_direct_fixed_slot_finalize(
                fz_npes=fz_npes, fz_epr=fz_epr, fz_cap=fz_cap, fz_tile_m=fz_tile_m, fz_k=fz_k, addr_disp=addr_disp,
                parity=payload_parity, expected=payload_expected,
                plan_nv=(_disp_ptr(DispatchSlot.PLAN_NV), launch_epoch), uniform=head_uniform,
                running_half=running_half, stream_w=stream_w, local_counts=LOCAL_COUNTS, fz_mtpr=fz_mtpr,
                rf=RF_ON,
                fs=FRONT_SPLIT,
            )
        # The rows sit in the token-row region (row source rank * mtpr + token) and GEMM1 maps its tile rows through
        # the srcmap; the region offsets are read past the plan. A constant bound keeps the A buffer resource scalar.
        x_bytes = fx.Int32(_TOKEN_REGION_END)
        # i32 LDS bases of the plan tables; plan_ptr addresses their entries.
        incl_base = fx.Int32(fx.ptrtoint(lds.plan_incl.ptr))
        count_base = fx.Int32(fx.ptrtoint(lds.plan_count.ptr))
        src_base = fx.Int32(fx.ptrtoint(lds.plan_src.ptr))
        if const_expr(RF_ON):  # rf: P2's tables
            rf_i2_base = fx.Int32(fx.ptrtoint(lds.rf_incl2.ptr))
            rf_c2_base = fx.Int32(fx.ptrtoint(lds.rf_cnt2.ptr))
            rf_s2_base = fx.Int32(fx.ptrtoint(lds.rf_src2.ptr))

        def plan_ptr(base, i):
            return lds_typed_ptr(base + i * fx.Int32(4), T.i32, align=4)

        def expert_ballot(base, index, low16=False):
            # The number of experts whose inclusive count (the LDS table at base) is <= index: one lane an
            # expert slot, a ballot per 64 slots. Raw ballot / readfirstlane: FlyDSL has no wave vote API.
            # low16 (pair_plan): the count is the low half of the word.
            lane = tid & fx.Int32(63)
            if const_expr(PAIR_PLAN):
                # index >= 0, so this adds 0: the table addresses are computed per lookup, not held across the
                # pair unit (which has no register for them).
                lane = lane + (index < fx.Int32(0)).select(index, fx.Int32(0))
            expert = fx.Int32(0)
            for chunk in range_constexpr(plan_chunks):
                incl = fx.ptr_load(plan_ptr(base, fx.Int32(chunk * 64) + lane))
                if const_expr(low16):
                    incl = incl & fx.Int32(0xFFFF)
                mask = rocdl.ballot(T.i64, incl <= index)
                expert = expert + fx.Int32(fx.Int64(fx.math.ctpop(mask)))
            return fx.Int32(rocdl.readfirstlane(T.i32, expert))

        def plan_lookup(m_tile):
            # The tile's expert = the experts whose inclusive tile count is <= m_tile; the finalize's interleaved
            # m-tile: its first slot, rows and slot stride.
            expert = expert_ballot(incl_base, m_tile)
            incl_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(incl_base, expert))))
            count_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(count_base, expert))))
            tiles_e = (count_e + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m)
            tile = m_tile - incl_e + tiles_e
            rows_q, rows_r = _interleaved_rows(count_e, tiles_e)
            rows = rows_q + (tile < rows_r).select(fx.Int32(1), fx.Int32(0))
            slot_of = None
            before = []
            if const_expr(LOCAL_COUNTS):
                before = [
                    fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                        plan_ptr(src_base, expert * fx.Int32(fz_npes) + fx.Int32(src)))))
                    for src in range_constexpr(1, fz_npes)
                ]

            def place_slot(place):
                # The slot of the expert's row ``place``; local_counts: inside its source rank's group.
                slot = expert * fx.Int32(fz_cap) + place
                if const_expr(LOCAL_COUNTS):
                    place = (place < count_e).select(place, count_e - fx.Int32(1))
                    source = fx.Int32(0)
                    first = fx.Int32(0)
                    for bound in before:
                        past = place >= bound
                        source = source + past.select(fx.Int32(1), fx.Int32(0))
                        first = past.select(bound, first)
                    slot = expert * fx.Int32(fz_cap) + source * fx.Int32(fz_mtpr) + place - first
                return slot

            if const_expr(LOCAL_COUNTS):

                def slot_of(row):
                    return place_slot(tile + row * tiles_e)

            pair = None
            if const_expr(G1_PAIR or PAIR_PLAN):
                # Rows fz_tile_m.. of a pair unit are the next m-tile's.

                def pair_slot(row):
                    return place_slot(tile + (row >> fx.Int32(6)) + (row & fx.Int32(63)) * tiles_e)

                def pair_ok(row):
                    sub_rows = rows_q + ((tile + (row >> fx.Int32(6))) < rows_r).select(fx.Int32(1), fx.Int32(0))
                    return ((row & fx.Int32(63)) < sub_rows) & (row < fx.Int32(2 * fz_tile_m))

                pair = (pair_slot, pair_ok, m_tile + fx.Int32(1) < incl_e)
            return expert, expert * fx.Int32(fz_cap) + tile, rows, tiles_e, slot_of, pair

        def expert_span(m_tile):
            # [first m-tile, end m-tile) of the expert holding m_tile (the plan_lookup ballot).
            expert = expert_ballot(incl_base, m_tile)
            incl_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(incl_base, expert))))
            count_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(count_base, expert))))
            tiles_e = (count_e + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m)
            return incl_e - tiles_e, incl_e

        def item_m0(pt):
            # pair_plan: (first m-tile, paired) of work-item tile pt. The expert's first p item tiles (p: the plan
            # word's high half) are its m-tile pairs 2j, 2j + 1, the others its remaining m-tiles alone.
            expert = expert_ballot(src_base, pt, low16=True)
            expert = (expert < fx.Int32(fz_epr)).select(expert, fx.Int32(fz_epr - 1))
            word = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(src_base, expert))))
            incl_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(incl_base, expert))))
            count_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(count_base, expert))))
            tiles_e = (count_e + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m)
            pairs_e = word >> fx.Int32(16)
            j = pt - (word & fx.Int32(0xFFFF)) + tiles_e - pairs_e
            two = j < pairs_e
            return incl_e - tiles_e + j + two.select(j, pairs_e), two

        def _rf_tiles(m_tile):
            # rf: the expert of m_tile (P1 below rf_n1, else P2), its table's inclusive count and its counts
            in2 = m_tile >= rf_n1
            base_i = in2.select(rf_i2_base, incl_base)
            expert = expert_ballot(base_i, m_tile)
            incl_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(base_i, expert))))
            cnt_b = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(count_base, expert))))
            cnt_a = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(rf_c2_base, expert))))
            f = cnt_b // fx.Int32(fz_tile_m)
            if const_expr(RET_P1_ON):  # ret p1b: P1's f
                rb_e = (expert > fx.Int32(0)).select(expert - fx.Int32(1), fx.Int32(0))
                f = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(incl_base, expert)))) - (
                    expert > fx.Int32(0)).select(fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(
                        incl_base, rb_e)))), fx.Int32(0))
            lrest = cnt_b - f * fx.Int32(fz_tile_m)
            rr = lrest + cnt_a
            tiles_e = in2.select((rr + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m), f)
            return in2, expert, incl_e, cnt_b, cnt_a, f, lrest, rr, tiles_e

        def _rf_src(place, bounds):
            source = fx.Int32(0)
            first = fx.Int32(0)
            for bound in bounds:
                past = place >= bound
                source = source + past.select(fx.Int32(1), fx.Int32(0))
                first = past.select(bound, first)
            return source, first

        def _rf_lookup(m_tile):
            # rf: an expert's P1 m-tiles interleave its own places [0, 64 f); its P2 m-tiles interleave its other own
            # places, then its relayed rows (m-tile t: slots t, t + tiles, ... as the finalize's)
            in2, expert, incl_e, cnt_b, cnt_a, f, lrest, rr, tiles_e = _rf_tiles(m_tile)
            tile = m_tile - incl_e + tiles_e
            rows_q, rows_r = _interleaved_rows(rr, tiles_e)
            rows = in2.select(rows_q + (tile < rows_r).select(fx.Int32(1), fx.Int32(0)), fx.Int32(fz_tile_m))
            bb = [fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(src_base, expert * fx.Int32(fz_npes)
                  + fx.Int32(s))))) for s in range_constexpr(1, fz_npes)]
            ba = [fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(rf_s2_base, expert * fx.Int32(fz_npes)
                  + fx.Int32(s))))) for s in range_constexpr(1, fz_npes)]

            def slot_of(row):
                q = tile + row * tiles_e
                q2 = (q < rr).select(q, rr - fx.Int32(1))
                own2 = q2 < lrest
                po = in2.select(f * fx.Int32(fz_tile_m) + q2, q)
                pr = q2 - lrest
                pr = (pr > fx.Int32(0)).select(pr, fx.Int32(0))
                so, fo = _rf_src(po, bb)
                sr, fr = _rf_src(pr, ba)
                own_slot = expert * fx.Int32(fz_cap) + so * fx.Int32(fz_mtpr) + po - fo
                rel_slot = expert * fx.Int32(fz_cap) + sr * fx.Int32(fz_mtpr) + fx.Int32(fz_mtpr - 1) - (pr - fr)
                return (in2 & ~own2).select(rel_slot, own_slot)

            return expert, expert * fx.Int32(fz_cap) + tile, rows, tiles_e, slot_of, None

        def _rf_span(m_tile):
            in2, expert, incl_e, cnt_b, cnt_a, f, lrest, rr, tiles_e = _rf_tiles(m_tile)
            return incl_e - tiles_e, incl_e

        if const_expr(RF_ON):  # rf: the two regions' lookups
            plan_lookup = _rf_lookup
            expert_span = _rf_span

        def en_remap(w, lo_flat, hi_flat, n_per_m):
            # en_order: (expert, n)-major order inside the run of one expert's m-tiles that lies wholly in the
            # slice [lo_flat, hi_flat) of the m-major unit space (n_per_m units an m-tile). A bijection on the
            # run's units: the slice owns the same units and the m-tiles its ends cut keep their place.
            # Returns (unit, m-tiles in the run or 1 outside one).
            m = w // fx.Int32(n_per_m)
            e_lo, e_hi = expert_span(m)
            full_lo = (lo_flat + fx.Int32(n_per_m - 1)) // fx.Int32(n_per_m)
            full_hi = hi_flat // fx.Int32(n_per_m)
            a = (e_lo > full_lo).select(e_lo, full_lo)
            b = (e_hi < full_hi).select(e_hi, full_hi)
            g = b - a
            inside = (m >= a) & (m < b) & (g >= fx.Int32(2))
            gs = inside.select(g, fx.Int32(1))
            ab = inside.select(a, m)
            p = w - ab * fx.Int32(n_per_m)
            n2 = p // gs
            m2 = ab + p - n2 * gs
            return inside.select(m2 * fx.Int32(n_per_m) + n2, w), gs

        fs_gate_kw = {}
        if const_expr(len(FRONT_SPLIT) > 0):
            # A GEMM1 unit's gate (gemm_ring GATE_AHEAD): lane p < npes of each wave loads source p's flag a few K steps
            # ahead, past L2; before the loads of a later column part the wave goes on once every one holds it.
            fs_done_a = _sgpr_ptr(DispatchSlot.COUNT_DONE)
            fs_par = fx.Int32(rocdl.readfirstlane(T.i32, payload_parity))
            fs_exp = fx.Int32(rocdl.readfirstlane(T.i32, payload_expected))

            def _fs_index():  # (computed per use: held across the K loop it spills the pair unit)
                ones, zero = fx.Int32(-1).ir_value(), fx.Int32(0).ir_value()
                fs_lane = fx.Int32(rocdl.mbcnt_hi(T.i32, ones, rocdl.mbcnt_lo(T.i32, ones, zero)))
                return fs_par * fx.Int32(fz_npes) + (fs_lane < fx.Int32(fz_npes)).select(fs_lane, fx.Int32(fz_npes - 1))

            def _fs_gate_pre():
                return fx.Int32(buf_copy_load(ptr_buf_tensor(fs_done_a, fx.Int32), _fs_index(),
                    cache_modifier=_SC0_SC1_CACHE))

            def _fs_gate_check(v, i):
                need = _fs_flag(fs_exp, i + 1) if i + 1 < len(FRONT_SPLIT) else fs_exp
                if _fs_count(v, need, fz_npes) != fx.Int32(fz_npes):
                    _fs_wait_all(fs_done_a + fx.Int64(_fs_index()) * fx.Int64(4), need, fz_npes)

            fs_gate_kw = {"gate": (_fs_gate_pre, _fs_gate_check)}
        ring_g1 = {cm: make_ring_gemm1(a_fp4=a_fp4, model_dim=model_dim, inter_dim=inter_dim, tile_n=tile_n,
            nw=NUM_WAVES, bm=sort_block_m, pf=ring_pf1, nbuf=ring_nb1, w_cm=cm, swiglu_limit=swiglu_limit,
            act=act, situ_betas=situ_betas, **fs_ring)
            for cm in {b_cache_modifier, 0}}
        # An m-tile of at most half the rows is its expert's only one: its half-height bodies stream the weights.
        ring_g1_half = make_ring_gemm1(a_fp4=a_fp4, model_dim=model_dim, inter_dim=inter_dim, tile_n=tile_n,
            nw=NUM_WAVES, bm=half_rows, pf=ring_pf1, nbuf=ring_nb1, w_cm=b_cache_modifier,
            swiglu_limit=swiglu_limit, act=act, situ_betas=situ_betas, tile_rows=sort_block_m, **fs_ring) if half_rows else None
        ring_g1_pair = make_ring_gemm1(a_fp4=a_fp4, model_dim=model_dim, inter_dim=inter_dim, tile_n=tile_n,
            nw=NUM_WAVES, bm=2 * sort_block_m, pf=ring_pfp if PAIR_PLAN else ring_pf1,
            nbuf=ring_nbp if PAIR_PLAN else ring_nb1, w_cm=b_cache_modifier if PAIR_PLAN and not PAIR_PLAN & 4 else 0,
            swiglu_limit=swiglu_limit, act=act, situ_betas=situ_betas, tile_rows=sort_block_m, **fs_ring,
            **({"w_gap": PAIR_WGAP} if PAIR_WGAP else {}),
            **({"a_ahead": True} if PAIR_PLAN & 64 else {})) if G1_PAIR or PAIR_PLAN else None
        ring_g2_start, ring_g2_run = make_ring_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=sort_block_m,
            bn=g2_bn, nw=NUM_WAVES, pf=ring_pf2, nbuf=ring_nb2)
        ring_g2_run_half = make_ring_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=half_rows, bn=g2_bn,
            nw=NUM_WAVES, pf=ring_pf2, nbuf=ring_nb2, tile_rows=sort_block_m)[1] if half_rows else None
        ring_srcmap = ptr_buf_tensor(fx.Int64(comm_ops.wave_uniform_i64(_slot_meta_ptr(DispatchSlot.G2_STIDS))),
            fx.Int32)
        lds_i8 = fx.recast_iter(fx.Int8, lds.pool.ptr)

        a_g2_cnt = _sgpr_ptr(DispatchSlot.G2_CNT)
        a_g2_ready = _sgpr_ptr(DispatchSlot.G2_READY)
        g2_lane = tid % fx.Int32(64)
        g2_wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.pool.ptr))
        g2_scratch = lds_typed_ptr(fx.Int32(g2_scratch_off), T.i32, align=4)

        first_local = fx.Int32(0)
        nv_ptr = lds_typed_ptr(fx.Int32(g2_scratch_off + 4), T.i32, align=4)

        if const_expr(v41_shared):
            # The shared expert of this rank's rows. A GEMM1 unit's activation goes past L2 (its GEMM2 units may run
            # on another XCD); the m-tile's last GEMM1 unit raises its ready epoch and rewinds its count. A GEMM2
            # unit waits for that epoch and writes its BF16 rows into the combine output, past L2, before the CTA's
            # combine ticket (the reducers add the routed sum after every flag, this rank's last).
            sh_g1 = make_v41_shared_gemm1(model_dim=model_dim, inter_dim=inter_dim, ksplit=v41_shared,
                swiglu_limit=swiglu_limit, bm=sh_bm, g1_cols=sh_g1_cols, out_cm=_SC0_SC1_CACHE,
                **({"pf": sh_ring[0], "nbuf": sh_ring[1]} if sh_ring else {}))
            sh_g2 = make_v41_shared_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=sh_bm, g2_cols=sh_g2_cols,
                **({"pf": sh_ring[2], "nbuf": sh_ring[3]} if sh_ring else {}))
            lds_f32 = fx.recast_iter(fx.Float32, lds.pool.ptr)
            sh_tiles = (i32_cur_tok + fx.Int32(sh_bm - 1)) // fx.Int32(sh_bm)
            sh_g1_units = sh_tiles * fx.Int32(sh_n1)
            sh_g2_units = sh_tiles * fx.Int32(sh_n2)
            sh_word = fx.recast_iter(fx.Int32, lds.work_word.ptr)
            sh_word_view = fx.make_view(sh_word, fx.make_layout(1, 1))

            def _sh_claim(head):
                if tid == fx.Int32(0):
                    sh_claim = fx.Int32(comm_ops.atomic_add_agent(
                        _sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(head * 4), fx.Int32(1)))
                    fx.ptr_store(Vec.from_elements([sh_claim], fx.Int32), sh_word)
                fx.barrier()
                return fx.Int32(rocdl.readfirstlane(T.i32, Vec(sh_word_view.load())[0]))

            def _sh_g1_unit(sh_u):
                sh_x, sh_xs, sh_gu, sh_gus = (fx.Int64(comm_ops.wave_uniform_i64(a)) for a in sh_args[:4])
                sh_sync = _sgpr_ptr(DispatchSlot.SH_SYNC)
                sh_m1 = sh_u // fx.Int32(sh_n1)
                sh_g1(lds_base=lds_base_i32, lds_i8=lds_i8, lds_f32=lds_f32, x=sh_x, xs=sh_xs, w=sh_gu, sw=sh_gus,
                    q=_sgpr_ptr(DispatchSlot.SH_ACT), qs=_sgpr_ptr(DispatchSlot.SH_ACT_SCALE), m_tile=sh_m1,
                    n_tile=sh_u - sh_m1 * fx.Int32(sh_n1), rows=i32_cur_tok)
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                fx.barrier()
                if tid == fx.Int32(0):
                    sh_cnt = sh_sync + fx.Int64(_SH_CNT * 4) + fx.Int64(sh_m1) * fx.Int64(4)
                    if fx.Int32(comm_ops.atomic_add_agent(sh_cnt, fx.Int32(1))) == fx.Int32(sh_n1 - 1):
                        comm_ops.store_i32_global_agent_release(
                            sh_sync + fx.Int64(_SH_READY * 4) + fx.Int64(sh_m1) * fx.Int64(4), launch_epoch)
                        comm_ops.atomic_add_agent(sh_cnt, fx.Int32(-sh_n1))

            def _sh_g2_unit(sh_v):
                sh_dn, sh_dns = (fx.Int64(comm_ops.wave_uniform_i64(a)) for a in sh_args[4:])
                sh_m2 = sh_v // fx.Int32(sh_n2)
                if tid == fx.Int32(0):
                    comm_ops.wait_i32_until_equals(_sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(_SH_READY * 4)
                        + fx.Int64(sh_m2) * fx.Int64(4), launch_epoch)
                fx.barrier()
                # The activation went past L2 before the epoch: only this CU's L1 can be stale.
                comm_ops.invalidate_l1()
                sh_g2(lds_base=lds_base_i32, lds_i8=lds_i8, q=_sgpr_ptr(DispatchSlot.SH_ACT),
                    qs=_sgpr_ptr(DispatchSlot.SH_ACT_SCALE), w=sh_dn, sw=sh_dns, out=_sgpr_ptr(DispatchSlot.FC_OUT),
                    m_tile=sh_m2, n_tile=sh_v - sh_m2 * fx.Int32(sh_n2), rows=i32_cur_tok, out_cm=_SC0_SC1_CACHE)
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)

            def _sh_gemm1():
                sh_active = fx.Int32(1) == fx.Int32(1)
                while sh_active:
                    sh_u = _sh_claim(_SH_HEAD)
                    if sh_u < sh_g1_units:
                        _sh_g1_unit(sh_u)
                    fx.barrier()
                    sh_active = sh_u < sh_g1_units

            def _sh_gemm2():
                sh_active = fx.Int32(1) == fx.Int32(1)
                while sh_active:
                    sh_v = _sh_claim(_SH_HEAD2)
                    if sh_v < sh_g2_units:
                        _sh_g2_unit(sh_v)
                    fx.barrier()
                    sh_active = sh_v < sh_g2_units

            # Workgroups b and b + grid / 2 share a CU. A GEMM1 unit on a producer's CU slows its sends, and the
            # source flag waits for the slowest producer: the units go to the CTAs of the CUs without a producer,
            # or to every CTA when those would need more than _SH_FREE_ROUNDS turns each.
            sh_half = launch_grid_x // 2
            sh_free_ctas = 2 * (sh_half - planner_blocks - dispatch_blocks) if grid_mult == 2 else 0
            if const_expr(sh_free_ctas > 0):
                sh_mate = (cta < fx.Int32(sh_half)).select(cta + fx.Int32(sh_half), cta - fx.Int32(sh_half))
                sh_free = (cta > fx.Int32(dispatch_blocks)) & (sh_mate > fx.Int32(dispatch_blocks))
                if const_expr(SH_PROD_XCD):
                    sh_lo = (cta < fx.Int32(sh_half)).select(cta, sh_mate)
                    sh_xcd = sh_lo & fx.Int32(7)
                    sh_free = ((sh_xcd == fx.Int32(0)) | (sh_xcd > fx.Int32(sh_prod_xcds))) & (sh_lo != fx.Int32(0))
                if sh_free | (sh_g1_units > fx.Int32(_SH_FREE_ROUNDS * sh_free_ctas)):
                    _sh_gemm1()
            else:
                _sh_gemm1()

        # dsa warm (dsa_patch): LDS word 1 of the work word = the launch epoch once wave 0 has seen
        # the sources (stops the warm-up)
        dsa_ww = fx.Int32(fx.ptrtoint(lds.work_word.ptr)) + fx.Int32(4)

        def _dsa_warm():
            # K-step k of W1 block b (16 rows, 1 KiB a step) at dword b * model_dim * 2 + k * 256; its pair's scales
            # (32-row scale block b // 2, 256 B a step pair) at dword (b // 2) * (model_dim // 4) + (k // 2) * 64.
            # A unit u (one m-tile an expert: expert u // N_TILES) owns blocks 16 u .. 16 u + 15; the XCD's slice
            # = units [pos_lo, pos_hi) as the claims cut it. Work item q: step p = q // (9 nb), line j: W (8 a block)
            # then scales (2 a scale block).
            wk, ws, wb, wv, wcm, wdesc = _DSA_WARM
            cut = 4 if const_expr(N_TILES % 4 == 0) else 2
            u_all = fz_epr * N_TILES
            nst = min(wk, (model_dim // 128 + ws - 1) // ws)
            n_warm = launch_grid_x - 1 - dispatch_blocks
            per_x = max(n_warm // 8, 1)
            lanes = per_x * 64 * wv
            oob = fx.Int32(0x3FFFFFF0)
            w_bytes = fz_epr * 2 * inter_dim * model_dim // 2
            wbuf = ptr_buf_tensor(w, fx.Int32, num_records_bytes=w_bytes)
            swbuf = ptr_buf_tensor(scale_w, fx.Int32, num_records_bytes=w_bytes // 16)
            xcd = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
            u_lo = ((xcd * fx.Int32(u_all)) // fx.Int32(8)) & fx.Int32(-cut)
            u_hi = (((xcd + fx.Int32(1)) * fx.Int32(u_all)) // fx.Int32(8)) & fx.Int32(-cut)
            nb = (u_hi - u_lo) * fx.Int32(16)
            b_lo = u_lo * fx.Int32(16)
            step_lines = nb * fx.Int32(9)
            total = step_lines * fx.Int32(nst)
            wi = cta - fx.Int32(dispatch_blocks + 1)
            ci = wi >> fx.Int32(3)
            g = ci * fx.Int32(64 * wv) + tid - fx.Int32(64)
            mine = (cta > fx.Int32(dispatch_blocks)) & (ci < fx.Int32(per_x))
            acc = fx.Int32(0)
            kb = fx.Int32(0)
            seen = fx.Int32(rocdl.readfirstlane(T.i32, _dsa_peek_i32(dsa_ww)))
            go = seen != launch_epoch
            while go:
                for r in range_constexpr(wb):
                    q = (kb * fx.Int32(wb) + fx.Int32(r)) * fx.Int32(lanes) + g
                    p = q // step_lines
                    j = q - p * step_lines
                    # desc: the last step first, so L2 keeps the first steps the units read
                    kk = ((fx.Int32(nst - 1) - p) if const_expr(wdesc) else p) * fx.Int32(ws)
                    is_w = j < nb * fx.Int32(8)
                    on = mine & (q < total)
                    w_idx = (b_lo + (j >> fx.Int32(3))) * fx.Int32(model_dim * 2) + kk * fx.Int32(256) + (
                        j & fx.Int32(7)) * fx.Int32(32)
                    si = j - nb * fx.Int32(8)
                    s_idx = ((b_lo >> fx.Int32(1)) + (si >> fx.Int32(1))) * fx.Int32(model_dim // 4) + (
                        kk >> fx.Int32(1)) * fx.Int32(64) + (si & fx.Int32(1)) * fx.Int32(32)
                    acc = acc ^ buf_copy_load(wbuf, (on & is_w).select(w_idx, oob), cache_modifier=wcm)
                    acc = acc ^ buf_copy_load(swbuf, (on & ~is_w).select(s_idx, oob), cache_modifier=wcm)
                fx.rocdl.s_waitcnt(vmcnt=0)
                kb = kb + fx.Int32(1)
                seen = fx.Int32(rocdl.readfirstlane(T.i32, _dsa_peek_i32(dsa_ww)))
                go = (kb * fx.Int32(wb * lanes) < total) & (seen != launch_epoch) & (
                    fx.Int32(rocdl.readfirstlane(T.i32, acc)) != fx.Int32(0x5EED0E1F))

        def _local_plan():
            # Wave 0: wait for every source as the plan CTA does, then build this CTA's plan table in LDS. The
            # counts are final once the sources are done; they are read past L2 (the last WG of the launch
            # that used them before zeroed them). Returns the plan word's low half.
            lane = tid & fx.Int32(63)
            a_done = _disp_ptr(DispatchSlot.COUNT_DONE)
            for source in range(lane, fz_npes, 64):
                done_index = payload_parity * fx.Int32(fz_npes) + source
                if const_expr(len(FRONT_SPLIT) > 0):  # the source's counts are final, its first part in place
                    _fs_wait_ge(a_done + fx.Int64(done_index) * fx.Int64(4), _fs_flag(payload_expected, 0))
                else:
                    comm_ops.wait_i32_until_equals(a_done + fx.Int64(done_index) * fx.Int64(4), payload_expected)
            if const_expr(DSA_WARM_ON):  # dsa warm: stop
                if tid == fx.Int32(0):
                    fx.ptr_store(launch_epoch, lds_typed_ptr(dsa_ww, T.i32, align=4))
            comm_ops.invalidate_l1()
            a_running = _disp_ptr(DispatchSlot.RUNNING)
            if const_expr(tok_counters):
                a_running = a_running + fx.Int64(running_half) * fx.Int64(half_counts * 4)
            chunks, total_tiles, routed_rows, max_count, _overflow, no_overflow = _plan_counts(
                a_running, lane, fz_epr, fz_cap, fz_tile_m, count_cm=_SC0_SC1_CACHE,
                sources=fz_npes if LOCAL_COUNTS else 0, fz_mtpr=fz_mtpr)
            hot_expert = max_count >= fx.Int32(_HOT_EXPERT_MIN_ROWS)
            plan_low = _plan_flag(no_overflow, total_tiles, hot_expert, routed_rows, fz_tile_m, fz_k, stream_w)
            if const_expr(N_MAJOR):
                plan_low = plan_low | hot_expert.select(fx.Int32(1 << _PLAN_SKEW_BIT), fx.Int32(0))
            item_carry = fx.Int32(0) if const_expr(PAIR_PLAN) else None
            for chunk in range_constexpr(plan_chunks):
                _valid, _expert, safe_count, num_expert_tiles, metadata_base, before = chunks[chunk]
                slot = fx.Int32(chunk * 64) + lane
                fx.ptr_store(metadata_base + num_expert_tiles, plan_ptr(incl_base, slot))
                fx.ptr_store(safe_count, plan_ptr(count_base, slot))
                if const_expr(PAIR_PLAN):
                    # pair_plan: per expert (inclusive work-item tiles) | (its m-tile pairs << 16).
                    pairs = num_expert_tiles >> fx.Int32(1)
                    if const_expr(PAIR_PLAN & 128):
                        pairs = (total_tiles > fx.Int32(launch_grid_x // N_TILES)).select(pairs, fx.Int32(0))
                    if const_expr(PAIR_PLAN & 256):
                        cw = (plan_low >> fx.Int32(_PLAN_CACHED_W_BIT)) & fx.Int32(1)
                        pairs = (cw == fx.Int32(0)).select(pairs, fx.Int32(0))
                    item_scan = _wave_inclusive_scan_i32(num_expert_tiles - pairs, lane)
                    fx.ptr_store((item_scan + item_carry) | (pairs << fx.Int32(16)), plan_ptr(src_base, slot))
                    item_carry = item_carry + fx.Int32(fx.rocdl.readlane(T.i32, item_scan, 63))
                if const_expr(LOCAL_COUNTS):
                    for src in range_constexpr(1, fz_npes):
                        fx.ptr_store(before[src], plan_ptr(src_base, slot * fx.Int32(fz_npes) + fx.Int32(src)))
            return plan_low
        def _rf_plan1():
            # rf: wave 0 waits for every source's own rows, then P1's tables (an expert's whole own m-tiles)
            lane = tid & fx.Int32(63)
            a_done = _disp_ptr(DispatchSlot.COUNT_DONE)
            for source in range(lane, fz_npes, 64):
                done_index = (payload_parity + fx.Int32(2)) * fx.Int32(fz_npes) + source
                comm_ops.wait_i32_until_equals(a_done + fx.Int64(done_index) * fx.Int64(4), payload_expected)
            comm_ops.invalidate_l1()
            a_run = _disp_ptr(DispatchSlot.RUNNING) + fx.Int64(running_half) * fx.Int64(2 * half_counts * 4)
            chunks, _tt, rows_b, max_b, _of, ok_b = _plan_counts(a_run, lane, fz_epr, fz_cap, fz_tile_m,
                count_cm=_SC0_SC1_CACHE, sources=fz_npes, fz_mtpr=fz_mtpr)
            _v, _e, cnt_b, _nt, _mb, before = chunks[0]
            f = ok_b.select(cnt_b // fx.Int32(fz_tile_m), fx.Int32(0))
            if const_expr(RET_P1_ON):  # ret p1b (runtimes >= _RET_P1_MIN)
                rb_c = (f > fx.Int32(0)).select(fx.Int32(8) + f * fx.Int32(3), fx.Int32(0))
                rb_b = fx.Int32(_smr_word(_disp_ptr(DispatchSlot.RELAY_DESC), _T1K_POL_W) & fx.Int64(0xFFFF))
                rb_b = (rb_b == fx.Int32(0)).select(fx.Int32(0x7FFFFFFF), rb_b)  # t1k pol: 0 = all
                f = (_wave_inclusive_scan_i32(rb_c, lane) <= rb_b).select(f, fx.Int32(0))
            incl = _wave_inclusive_scan_i32(f, lane)
            n1 = fx.Int32(fx.rocdl.readlane(T.i32, incl, 63))
            fx.ptr_store(incl, plan_ptr(incl_base, lane))
            fx.ptr_store(cnt_b, plan_ptr(count_base, lane))
            for src in range_constexpr(1, fz_npes):
                fx.ptr_store(before[src], plan_ptr(src_base, lane * fx.Int32(fz_npes) + fx.Int32(src)))
            hot = max_b >= fx.Int32(_HOT_EXPERT_MIN_ROWS)
            return _plan_flag(ok_b, n1, hot, rows_b, fz_tile_m, fz_k, stream_w)

        def _rf_plan2():
            # rf: wave 0 waits for every source (the relayed rows landed), then P2's tables
            lane = tid & fx.Int32(63)
            a_done = _disp_ptr(DispatchSlot.COUNT_DONE)
            for source in range(lane, fz_npes, 64):
                done_index = payload_parity * fx.Int32(fz_npes) + source
                comm_ops.wait_i32_until_equals(a_done + fx.Int64(done_index) * fx.Int64(4), payload_expected)
            comm_ops.invalidate_l1()
            a_run = (_disp_ptr(DispatchSlot.RUNNING) + fx.Int64(running_half) * fx.Int64(2 * half_counts * 4)
                     + fx.Int64(half_counts * 4))
            chunks, _tt, rows_a, _mx, _of, ok_a = _plan_counts(a_run, lane, fz_epr, fz_cap, fz_tile_m,
                count_cm=_SC0_SC1_CACHE, sources=fz_npes, fz_mtpr=fz_mtpr)
            _v, _e, cnt_a, _nt, _mb, before = chunks[0]
            cnt_b = fx.Int32(fx.ptr_load(plan_ptr(count_base, lane)).ir_value())
            n1 = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(incl_base, fx.Int32(63)))))
            f = cnt_b // fx.Int32(fz_tile_m)
            if const_expr(RET_P1_ON):  # ret p1b (runtimes >= _RET_P1_MIN)
                rb_c = (f > fx.Int32(0)).select(fx.Int32(8) + f * fx.Int32(3), fx.Int32(0))
                rb_b = fx.Int32(_smr_word(_disp_ptr(DispatchSlot.RELAY_DESC), _T1K_POL_W) & fx.Int64(0xFFFF))
                rb_b = (rb_b == fx.Int32(0)).select(fx.Int32(0x7FFFFFFF), rb_b)  # t1k pol: 0 = all
                f = (_wave_inclusive_scan_i32(rb_c, lane) <= rb_b).select(f, fx.Int32(0))
            fs = fx.Int32(fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(f, lane), 63))
            f = (fs == n1).select(f, fx.Int32(0))
            rest = cnt_b - f * fx.Int32(fz_tile_m) + cnt_a
            t2 = ok_a.select((rest + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m), fx.Int32(0))
            incl2 = _wave_inclusive_scan_i32(t2, lane) + n1
            n12 = fx.Int32(fx.rocdl.readlane(T.i32, incl2, 63))
            fx.ptr_store(incl2, plan_ptr(rf_i2_base, lane))
            fx.ptr_store(cnt_a, plan_ptr(rf_c2_base, lane))
            for src in range_constexpr(1, fz_npes):
                fx.ptr_store(before[src], plan_ptr(rf_s2_base, lane * fx.Int32(fz_npes) + fx.Int32(src)))
            rows_b = fx.Int32(fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(cnt_b, lane), 63))
            hot = _wave_reduce_max_i32(cnt_a + cnt_b, lane) >= fx.Int32(_HOT_EXPERT_MIN_ROWS)
            return _plan_flag(fx.Int32(1) == fx.Int32(1), n12, hot, rows_a + rows_b, fz_tile_m, fz_k, stream_w)

        if const_expr(front is not None and not RF_ON):
            front.front(lds, cta, tid, launch_grid_x, dispatch_blocks, *sh_args)

        # smk spread: a CU's second CTA (b >= num_cu) claims after the plan wait
        smk_late = cta < fx.Int32(0)
        if const_expr(grid_mult == 2 and spread):
            smk_late = cta >= fx.Int32(num_cu)
        if tid == fx.Int32(0):
            xcd = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
            # The previous launch left the counters zeroed: the first work fetch overlaps the plan wait.
            if ~smk_late:
                first_local = fx.Int32(
                    comm_ops.atomic_add_agent(a_work_head + fx.Int64(xcd) * fx.Int64(64), fx.Int32(1)))
        if tid < fx.Int32(64):
            plan_low_local = (_rf_plan1 if RF_ON else _local_plan)()
            if tid == fx.Int32(0):
                fx.ptr_store(plan_low_local, nv_ptr)
        if const_expr(DSA_WARM_ON):  # dsa warm
            if (tid >= fx.Int32(64)) & (tid < fx.Int32(192)) & (cta > fx.Int32(dispatch_blocks)):
                _dsa_warm()
        if (tid == fx.Int32(0)) & smk_late:
            xcd2 = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
            first_local = fx.Int32(
                comm_ops.atomic_add_agent(a_work_head + fx.Int64(xcd2) * fx.Int64(64), fx.Int32(1)))
        fx.barrier()
        plan_low = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(nv_ptr).ir_value()))
        num_valid = plan_low & fx.Int32((1 << (_PLAN_SKEW_BIT if N_MAJOR else _PLAN_CACHED_W_BIT)) - 1)
        # n_major: the rank has a hot expert (its CTAs' own plan bit); every other rank runs the m-tile order.
        skew = (plan_low >> fx.Int32(_PLAN_SKEW_BIT)) & fx.Int32(1) if N_MAJOR else fx.Int32(0)
        x_token = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(token_offsets[0])))
        scale_token = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(token_offsets[1] // fx.Int64(16))))
        cached_w = (plan_low >> fx.Int32(_PLAN_CACHED_W_BIT)) & fx.Int32(1)
        num_m_tiles = ceildiv(num_valid, fx.Int32(sort_block_m))
        rf_n1 = num_m_tiles  # rf: P1's m-tiles
        rf_n1a = (rf_n1 * fx.Int32(_RF_A_RT)) >> fx.Int32(8)  # rf P1a: P1's m-tiles before P2
        if const_expr(RF_ON and _RF_A_RT < 256):  # t1k pol: P1a's share from the call's policy word (bits 16..24)
            rf_pa = fx.Int32((_smr_word(_disp_ptr(DispatchSlot.RELAY_DESC), _T1K_POL_W) >> fx.Int64(16)) & fx.Int64(0x1FF))
            rf_n1a = (rf_pa == fx.Int32(0)).select(rf_n1a, (rf_n1 * rf_pa) >> fx.Int32(8))
        if const_expr(RF_ON):
            # rf: phase 0 = P1's GEMM1 units, phase 1 = P2's (after P2's plan); each phase its own XCD slices
            for rf_ph in range_constexpr(3):
                if const_expr(rf_ph == 1):
                    if const_expr(front is not None):
                        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        fx.barrier()
                        front.front(lds, cta, tid, launch_grid_x, None, *sh_args)
                    fx.barrier()
                    if tid < fx.Int32(64):
                        rf_low2 = _rf_plan2()
                        if tid == fx.Int32(0):
                            fx.ptr_store(rf_low2, nv_ptr)
                    fx.barrier()
                    plan_low = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(nv_ptr).ir_value()))
                    num_valid = plan_low & fx.Int32((1 << _PLAN_CACHED_W_BIT) - 1)
                    cached_w = (plan_low >> fx.Int32(_PLAN_CACHED_W_BIT)) & fx.Int32(1)
                    num_m_tiles = ceildiv(num_valid, fx.Int32(sort_block_m))
                rf_mo = fx.Int32(0)
                rf_mt = rf_n1a
                if const_expr(rf_ph == 1):
                    rf_mo = rf_n1
                    rf_mt = num_m_tiles - rf_n1
                if const_expr(rf_ph == 2):
                    rf_mo = rf_n1a
                    rf_mt = rf_n1 - rf_n1a
                # The GEMM1 unit space: N_TILES units per m-tile.
                total_work = num_m_tiles * fx.Int32(N_TILES)

                # Control CTAs join the work pool after dispatch.
                consumer_active = fx.Int32(1) == fx.Int32(1)
                work_scratch = fx.recast_iter(fx.Int32, lds.work_word.ptr)
                work_scratch_view = fx.make_view(work_scratch, fx.make_layout(1, 1))
                work_shard = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
                # Equal slices of the unit space, so an m-tile count that is not a multiple of 8 does not leave one XCD a
                # whole m-tile behind. GEMM2 of an m-tile reads its GEMM1 output from the L2 of the XCD that wrote it,
                # except in the m-tiles cut by a slice end (see _count_tile). Slice ends fall on groups of 4 n-tiles,
                # whose output scales fill whole 256-byte blocks: no cache line of GEMM1 output is written by two XCDs.
                # (2 n-tiles of tile_n 256 cover the same 256 output columns when N_TILES is not a multiple of 4.)
                cut_tiles = 4 if const_expr(N_TILES % 4 == 0) else 2
                assert N_TILES % cut_tiles == 0 and tile_n * cut_tiles >= 512
                pos_lo = rf_mo * fx.Int32(N_TILES) + (((work_shard * rf_mt * fx.Int32(N_TILES)) // fx.Int32(8))
                    & fx.Int32(-cut_tiles))
                pos_hi = rf_mo * fx.Int32(N_TILES) + (((work_shard + fx.Int32(1)) * rf_mt * fx.Int32(N_TILES))
                    // fx.Int32(8) & fx.Int32(-cut_tiles))
                shard_base, shard_end = pos_lo, pos_hi
                shard_work = shard_end - shard_base

                # The m-tiles at this XCD slice's ends that the slice cuts (-1: the end is on an m-tile boundary).
                cut_lo = (shard_base % fx.Int32(N_TILES) != fx.Int32(0)).select(
                    shard_base // fx.Int32(N_TILES), fx.Int32(-1))
                cut_hi = (shard_end % fx.Int32(N_TILES) != fx.Int32(0)).select(
                    shard_end // fx.Int32(N_TILES), fx.Int32(-1))

                def _cut_own(m):
                    return (m == cut_lo) | (m == cut_hi)

                def _n_major_unit(unit, base, end, nt):
                    # The unit at position ``unit - base`` of the n-major order of [base, end) (nt units an m-tile): its
                    # whole m-tiles column by column, then the units of the m-tiles its ends cut.
                    m0 = (base + fx.Int32(nt - 1)) // fx.Int32(nt)
                    m1 = end // fx.Int32(nt)
                    full = m1 - m0
                    has_full = full > fx.Int32(0)
                    safe_full = has_full.select(full, fx.Int32(1))
                    pos = unit - base
                    if const_expr(N_MAJOR_HALVES):
                        # Two halves of the whole m-tiles, one after the other: the first is complete (GEMM2 can start on
                        # it) while the second still runs.
                        first = (full + fx.Int32(1)) >> fx.Int32(1)
                        second_pos = pos - first * fx.Int32(nt)
                        in_second = second_pos >= fx.Int32(0)
                        tiles = in_second.select(full - first, first)
                        tiles = (tiles > fx.Int32(0)).select(tiles, fx.Int32(1))
                        half_pos = in_second.select(second_pos, pos)
                        col = half_pos // tiles
                        in_full = (m0 + in_second.select(first, fx.Int32(0)) + half_pos - col * tiles) * fx.Int32(nt) + col
                    else:
                        col = pos // safe_full
                        in_full = m0 * fx.Int32(nt) + (pos - col * safe_full) * fx.Int32(nt) + col
                    rest = pos - full * fx.Int32(nt)
                    head = m0 * fx.Int32(nt) - base
                    in_rest = (rest < head).select(base + rest, m1 * fx.Int32(nt) + rest - head)
                    return has_full.select((rest < fx.Int32(0)).select(in_full, in_rest), unit)

                def _rs_unit(unit, base, end, nt):
                    # rs order: the unit at position unit - base of the column-major order of [base, end) (nt units an
                    # m-tile): column n holds the head m-tile from its first column on, the whole m-tiles, the tail below its end
                    pos = unit - base
                    m0 = base // fx.Int32(nt)
                    n_head = base - m0 * fx.Int32(nt)
                    m1 = (end - fx.Int32(1)) // fx.Int32(nt)
                    n_tail = end - m1 * fx.Int32(nt)
                    one = m0 == m1
                    full = one.select(fx.Int32(0), m1 - m0 - fx.Int32(1))

                    def before(n):  # units in the columns below n
                        hd = (n > n_head).select(n - n_head, fx.Int32(0))
                        tl = (n < n_tail).select(n, n_tail)
                        return n * full + hd + tl

                    col = fx.Int32(0)
                    for j in range_constexpr(1, nt):
                        col = col + (before(fx.Int32(j)) <= pos).select(fx.Int32(1), fx.Int32(0))
                    m = m0 + pos - before(col) + (col < n_head).select(fx.Int32(1), fx.Int32(0))
                    return one.select(unit, m * fx.Int32(nt) + col)

                # The pending unit's m-tile.
                pend_m = fx.Int32(-1)
                g1_fetch = fx.Int32(0)
                if const_expr(rf_ph == 1):
                    g1_fetch = fx.Int32(1)
                g1_leave = fx.Int32(0)
                early_thr = shard_work
                if const_expr(G2_EARLY_K > 0):
                    early_cta = ((fx.block_idx.x >> fx.Int32(3)) % fx.Int32(G2_EARLY_K)) == fx.Int32(0)
                    early_thr = early_cta.select(shard_work * fx.Int32(G2_EARLY_P) // fx.Int32(16), shard_work)
                    if const_expr(N_MAJOR):
                        # No m-tile is complete before the slice's last column: every CTA stays in GEMM1.
                        early_thr = (skew != fx.Int32(0)).select(shard_work, early_thr)

                def _count_tile(m):
                    # Count a finished tile of m-tile m (its stores completed before the loop-end barrier); the last of
                    # the m-tile's N_TILES tiles raises its GEMM2 ready epoch. A cut m-tile runs on two XCDs: each counts
                    # its part once, by its last own unit, after writing its L2 back for the other XCD's GEMM2 tiles.
                    inc = fx.Int32(1)
                    if _cut_own(m):
                        side = (m == cut_lo).select(fx.Int32(4 + 12 * rf_ph), fx.Int32(8 + 12 * rf_ph))
                        own_hi = (shard_end < (m + fx.Int32(1)) * fx.Int32(N_TILES)).select(
                            shard_end, (m + fx.Int32(1)) * fx.Int32(N_TILES))
                        own_lo = (shard_base > m * fx.Int32(N_TILES)).select(shard_base, m * fx.Int32(N_TILES))
                        old_own = fx.Int32(comm_ops.atomic_add_agent(
                            a_work_head + fx.Int64(work_shard) * fx.Int64(64) + fx.Int64(side), fx.Int32(1)))
                        inc = (old_own + fx.Int32(1) == own_hi - own_lo).select(own_hi - own_lo, fx.Int32(0))
                        if inc != fx.Int32(0):
                            comm_ops.fence_agent_release()
                    if inc != fx.Int32(0):
                        cnt_addr = a_g2_cnt + fx.Int64(m) * fx.Int64(4)
                        old_cnt = fx.Int32(comm_ops.atomic_add_agent(cnt_addr, inc))
                        if old_cnt + inc == fx.Int32(N_TILES):
                            # One writer per m-tile and launch; GEMM2 waits for equality, so the epoch may wrap
                            # (a max would stick at 0xffffffff).
                            comm_ops.store_i32_global_agent_release(a_g2_ready + fx.Int64(m) * fx.Int64(4), launch_epoch)
                            # All counts of this launch are in: rewind to 0 for the next launch.
                            comm_ops.atomic_add_agent(cnt_addr, fx.Int32(-N_TILES))

                def _run_tile(work, mate=None, use_cached=None):
                    # A GEMM1 unit of one m-tile: the half-height body (at most half the rows), else the streamed or
                    # (cached_w; en_order bit 4: use_cached) the cached-weight body. ``mate`` (g1_pair): the CTA also holds
                    # the next m-tile's unit of this column; when both are one expert's, one pair unit runs them (returns 1).
                    if const_expr(use_cached is None):
                        use_cached = cached_w
                    m_tile = fx.Int32(rocdl.readfirstlane(T.i32, work // fx.Int32(N_TILES)))
                    n_tile = fx.Int32(rocdl.readfirstlane(T.i32, work)) - m_tile * fx.Int32(N_TILES)
                    expert, tile_row_base, rows, row_stride, slot_of, pair = plan_lookup(m_tile)

                    def run(body, slot_of=slot_of, row_ok=None):
                        body(lds_base=lds_base_i32, lds_i8=lds_i8, x=x, sx=scale_x, w=w, sw=scale_w, q=out,
                            qs=out_scale, srcmap=ring_srcmap, x_token=x_token, scale_token=scale_token, x_bytes=x_bytes,
                            expert=expert, m_tile=m_tile, n_tile=n_tile, tile_row_base=tile_row_base, rows=rows,
                            row_stride=row_stride, slot_of=slot_of, row_ok=row_ok, **fs_gate_kw)

                    def run_full():
                        if const_expr(b_cache_modifier != 0):
                            if use_cached != fx.Int32(0):
                                run(ring_g1[0])
                            else:
                                run(ring_g1[b_cache_modifier])
                        else:
                            run(ring_g1[0])

                    def run_single():
                        if const_expr(half_rows):
                            if rows <= fx.Int32(half_rows):
                                run(ring_g1_half)
                            else:
                                run_full()
                        else:
                            run_full()

                    paired = fx.Int32(0)
                    if const_expr(G1_PAIR):
                        paired = (mate & pair[2]).select(fx.Int32(1), fx.Int32(0))
                        if paired != fx.Int32(0):
                            run(ring_g1_pair, slot_of=pair[0], row_ok=pair[1])
                        else:
                            run_single()
                    else:
                        run_single()
                    return paired

                if const_expr(rf_ph < 2):
                    # g1_pair: the second unit of a claim that did not run as a pair, and a pair's second m-tile to count.
                    carry = fx.Int32(-1)
                    pend_m2 = fx.Int32(-1)
                    work2_ptr = lds_typed_ptr(fx.Int32(g2_scratch_off + 8), T.i32, align=4)
                    while consumer_active:
                        if tid == fx.Int32(0):
                            local_work = first_local
                            if g1_fetch != fx.Int32(0):
                                if const_expr(G2_EARLY_K > 0):
                                    local_work = shard_work
                                    claim = g1_leave == fx.Int32(0)
                                    claim_units = fx.Int32(1)
                                    if const_expr(G1_PAIR):
                                        claim = claim & (carry < fx.Int32(0))
                                        claim_units = (skew != fx.Int32(0)).select(fx.Int32(2), fx.Int32(1))
                                    if claim:
                                        local_work = fx.Int32(comm_ops.atomic_add_agent(
                                            a_work_head + fx.Int64(work_shard) * fx.Int64(64), claim_units))
                                else:
                                    local_work = fx.Int32(
                                        comm_ops.atomic_add_agent(
                                            a_work_head + fx.Int64(work_shard) * fx.Int64(64) + fx.Int64(24 * rf_ph),
                                            fx.Int32(1)
                                        )
                                    )
                            # Count the previous tile of this CTA (its stores completed before the loop-end barrier)
                            # next to the work fetch, so the two atomics share one round trip.
                            if pend_m >= fx.Int32(0):
                                _count_tile(pend_m)
                            if const_expr(G1_PAIR):
                                if pend_m2 >= fx.Int32(0):
                                    _count_tile(pend_m2)
                            unit = shard_base + local_work
                            if const_expr(N_MAJOR):
                                # Only a rank with a hot expert pays for the reordering.
                                if skew != fx.Int32(0):
                                    unit = _n_major_unit(unit, shard_base, shard_end, N_TILES)
                            work = (local_work < shard_work).select(unit, total_work)
                            if const_expr(G1_PAIR):
                                # The claim's second unit (a 2-unit claim past the first fetch), or the carried one alone.
                                second = fx.Int32(-1)
                                if (skew != fx.Int32(0)) & (g1_fetch != fx.Int32(0)) & (carry < fx.Int32(0)) & (
                                        local_work + fx.Int32(1) < shard_work):
                                    second = _n_major_unit(
                                        shard_base + local_work + fx.Int32(1), shard_base, shard_end, N_TILES)
                                work = (carry >= fx.Int32(0)).select(carry, work)
                                fx.ptr_store(second, work2_ptr)
                            # The shard's GEMM2 units follow its GEMM1 units on the same counter: the fetch that ends
                            # GEMM1 is this CTA's first GEMM2 unit.
                            fx.ptr_store(local_work - shard_work, g2_scratch)
                            fx.ptr_store(Vec.from_elements([work], fx.Int32), work_scratch)
                        fx.barrier()
                        work = Vec(work_scratch_view.load())[0]
                        has_work = (work < total_work).select(fx.Int32(1), fx.Int32(0))
                        g1_cached = None
                        if const_expr(en_order & 1):
                            # (A CTA without work looks up a unit of its slice and keeps its own.)
                            work_r, g1_grp = en_remap((has_work != fx.Int32(0)).select(work, shard_base), shard_base,
                                shard_end, N_TILES)
                            en_work = has_work != fx.Int32(0)
                            if const_expr(N_MAJOR):
                                # A rank with a hot expert keeps its n_major order.
                                en_work = en_work & (skew == fx.Int32(0))
                            work = en_work.select(work_r, work)
                            if const_expr(en_order & 4):
                                g1_cached = cached_w | (g1_grp >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
                        # Same-XCD handoff: store completion puts the tile in the shared L2; the next work fetch
                        # counts it and the last of the m-tile's N_TILES CTAs raises its ready epoch.
                        if const_expr(G1_PAIR):
                            paired = fx.Int32(0)
                            work2 = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(work2_ptr).ir_value()))
                            if has_work != fx.Int32(0):
                                paired = _run_tile(work, work2 == work + fx.Int32(N_TILES), g1_cached)
                                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                                fx.barrier()
                            pend_m2 = (paired != fx.Int32(0)).select(work // fx.Int32(N_TILES) + fx.Int32(1), fx.Int32(-1))
                            carry = ((has_work != fx.Int32(0)) & (paired == fx.Int32(0))).select(work2, fx.Int32(-1))
                        else:
                            if has_work != fx.Int32(0):
                                _run_tile(work, use_cached=g1_cached)
                                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                                fx.barrier()
                        pend_m = (has_work != fx.Int32(0)).select(work // fx.Int32(N_TILES), fx.Int32(-1))
                        consumer_active = has_work != fx.Int32(0)
                        g1_fetch = fx.Int32(1)
                        if const_expr(G2_EARLY_K > 0):
                            g1_leave = ((has_work != fx.Int32(0)) & (work - shard_base >= early_thr)).select(
                                fx.Int32(1), fx.Int32(0))

                if const_expr(rf_ph == 0):
                    rf_p1lo = pos_lo
                    rf_p1hi = pos_hi
                if const_expr(rf_ph == 1):
                    rf_p2lo = pos_lo
                    rf_p2hi = pos_hi
                    rf_sw2 = shard_work
        else:
            # The GEMM1 unit space: N_TILES units per m-tile.
            total_work = num_m_tiles * fx.Int32(N_TILES)
            if const_expr(PAIR_PLAN):
                # pair_plan: N_TILES work items per item tile (none when the plan overflowed).
                total_items = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(src_base,
                    fx.Int32(plan_chunks * 64 - 1))))) & fx.Int32(0xFFFF)
                total_work = (num_m_tiles > fx.Int32(0)).select(total_items * fx.Int32(N_TILES), fx.Int32(0))

            # Control CTAs join the work pool after dispatch.
            consumer_active = fx.Int32(1) == fx.Int32(1)
            work_scratch = fx.recast_iter(fx.Int32, lds.work_word.ptr)
            work_scratch_view = fx.make_view(work_scratch, fx.make_layout(1, 1))
            work_shard = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
            # Equal slices of the unit space, so an m-tile count that is not a multiple of 8 does not leave one XCD a
            # whole m-tile behind. GEMM2 of an m-tile reads its GEMM1 output from the L2 of the XCD that wrote it,
            # except in the m-tiles cut by a slice end (see _count_tile). Slice ends fall on groups of 4 n-tiles,
            # whose output scales fill whole 256-byte blocks: no cache line of GEMM1 output is written by two XCDs.
            # (2 n-tiles of tile_n 256 cover the same 256 output columns when N_TILES is not a multiple of 4.)
            cut_tiles = 4 if const_expr(N_TILES % 4 == 0) else 2
            assert N_TILES % cut_tiles == 0 and tile_n * cut_tiles >= 512
            pos_lo = ((work_shard * total_work) // fx.Int32(8)) & fx.Int32(-cut_tiles)
            pos_hi = ((work_shard + fx.Int32(1)) * total_work) // fx.Int32(8) & fx.Int32(-cut_tiles)
            shard_base, shard_end = pos_lo, pos_hi
            shard_work = shard_end - shard_base

            # The m-tiles at this XCD slice's ends that the slice cuts (-1: the end is on an m-tile boundary).
            cut_lo = (shard_base % fx.Int32(N_TILES) != fx.Int32(0)).select(
                shard_base // fx.Int32(N_TILES), fx.Int32(-1))
            cut_hi = (shard_end % fx.Int32(N_TILES) != fx.Int32(0)).select(
                shard_end // fx.Int32(N_TILES), fx.Int32(-1))

            def _cut_own(m):
                return (m == cut_lo) | (m == cut_hi)

            def _n_major_unit(unit, base, end, nt):
                # The unit at position ``unit - base`` of the n-major order of [base, end) (nt units an m-tile): its
                # whole m-tiles column by column, then the units of the m-tiles its ends cut.
                m0 = (base + fx.Int32(nt - 1)) // fx.Int32(nt)
                m1 = end // fx.Int32(nt)
                full = m1 - m0
                has_full = full > fx.Int32(0)
                safe_full = has_full.select(full, fx.Int32(1))
                pos = unit - base
                if const_expr(N_MAJOR_HALVES):
                    # Two halves of the whole m-tiles, one after the other: the first is complete (GEMM2 can start on
                    # it) while the second still runs.
                    first = (full + fx.Int32(1)) >> fx.Int32(1)
                    second_pos = pos - first * fx.Int32(nt)
                    in_second = second_pos >= fx.Int32(0)
                    tiles = in_second.select(full - first, first)
                    tiles = (tiles > fx.Int32(0)).select(tiles, fx.Int32(1))
                    half_pos = in_second.select(second_pos, pos)
                    col = half_pos // tiles
                    in_full = (m0 + in_second.select(first, fx.Int32(0)) + half_pos - col * tiles) * fx.Int32(nt) + col
                else:
                    col = pos // safe_full
                    in_full = m0 * fx.Int32(nt) + (pos - col * safe_full) * fx.Int32(nt) + col
                rest = pos - full * fx.Int32(nt)
                head = m0 * fx.Int32(nt) - base
                in_rest = (rest < head).select(base + rest, m1 * fx.Int32(nt) + rest - head)
                return has_full.select((rest < fx.Int32(0)).select(in_full, in_rest), unit)

            def _rs_unit(unit, base, end, nt):
                # rs order: the unit at position unit - base of the column-major order of [base, end) (nt units an
                # m-tile): column n holds the head m-tile from its first column on, the whole m-tiles, the tail below its end
                pos = unit - base
                m0 = base // fx.Int32(nt)
                n_head = base - m0 * fx.Int32(nt)
                m1 = (end - fx.Int32(1)) // fx.Int32(nt)
                n_tail = end - m1 * fx.Int32(nt)
                one = m0 == m1
                full = one.select(fx.Int32(0), m1 - m0 - fx.Int32(1))

                def before(n):  # units in the columns below n
                    hd = (n > n_head).select(n - n_head, fx.Int32(0))
                    tl = (n < n_tail).select(n, n_tail)
                    return n * full + hd + tl

                col = fx.Int32(0)
                for j in range_constexpr(1, nt):
                    col = col + (before(fx.Int32(j)) <= pos).select(fx.Int32(1), fx.Int32(0))
                m = m0 + pos - before(col) + (col < n_head).select(fx.Int32(1), fx.Int32(0))
                return one.select(unit, m * fx.Int32(nt) + col)

            # The pending unit's m-tile.
            pend_m = fx.Int32(-1)
            g1_fetch = fx.Int32(0)
            g1_leave = fx.Int32(0)
            early_thr = shard_work
            if const_expr(G2_EARLY_K > 0):
                early_cta = ((fx.block_idx.x >> fx.Int32(3)) % fx.Int32(G2_EARLY_K)) == fx.Int32(0)
                early_thr = early_cta.select(shard_work * fx.Int32(G2_EARLY_P) // fx.Int32(16), shard_work)
                if const_expr(N_MAJOR):
                    # No m-tile is complete before the slice's last column: every CTA stays in GEMM1.
                    early_thr = (skew != fx.Int32(0)).select(shard_work, early_thr)

            def _bump_ready(m, inc):
                # pair_plan: _count_tile's count of m-tile m (the epoch is formed at the store, not held).
                cnt_addr = a_g2_cnt + fx.Int64(m) * fx.Int64(4)
                old_cnt = fx.Int32(comm_ops.atomic_add_agent(cnt_addr, inc))
                if old_cnt + inc == fx.Int32(N_TILES):
                    epoch = launch_epoch + ((m * (m + fx.Int32(1))) & fx.Int32(1))
                    comm_ops.store_i32_global_agent_release(a_g2_ready + fx.Int64(m) * fx.Int64(4), epoch)
                    comm_ops.atomic_add_agent(cnt_addr, fx.Int32(-N_TILES))

            def _count_tile(m, pair_m=None):
                # Count a finished tile of m-tile m (its stores completed before the loop-end barrier); the last of
                # the m-tile's N_TILES tiles raises its GEMM2 ready epoch. A cut m-tile runs on two XCDs: each counts
                # its part once, by its last own unit, after writing its L2 back for the other XCD's GEMM2 tiles.
                # pair_plan: m is the work-item tile, pair_m its (first m-tile, second m-tile or -1).
                inc = fx.Int32(1)
                if _cut_own(m):
                    side = (m == cut_lo).select(fx.Int32(4), fx.Int32(8))
                    own_hi = (shard_end < (m + fx.Int32(1)) * fx.Int32(N_TILES)).select(
                        shard_end, (m + fx.Int32(1)) * fx.Int32(N_TILES))
                    own_lo = (shard_base > m * fx.Int32(N_TILES)).select(shard_base, m * fx.Int32(N_TILES))
                    old_own = fx.Int32(comm_ops.atomic_add_agent(
                        a_work_head + fx.Int64(work_shard) * fx.Int64(64) + fx.Int64(side), fx.Int32(1)))
                    inc = (old_own + fx.Int32(1) == own_hi - own_lo).select(own_hi - own_lo, fx.Int32(0))
                    if inc != fx.Int32(0):
                        comm_ops.fence_agent_release()
                if const_expr(pair_m is not None):
                    if inc != fx.Int32(0):
                        _bump_ready(pair_m[0], inc)
                        if pair_m[1] >= fx.Int32(0):
                            _bump_ready(pair_m[1], inc)
                    inc = fx.Int32(0)
                if inc != fx.Int32(0):
                    cnt_addr = a_g2_cnt + fx.Int64(m) * fx.Int64(4)
                    old_cnt = fx.Int32(comm_ops.atomic_add_agent(cnt_addr, inc))
                    if old_cnt + inc == fx.Int32(N_TILES):
                        # One writer per m-tile and launch; GEMM2 waits for equality, so the epoch may wrap
                        # (a max would stick at 0xffffffff).
                        comm_ops.store_i32_global_agent_release(a_g2_ready + fx.Int64(m) * fx.Int64(4), launch_epoch)
                        # All counts of this launch are in: rewind to 0 for the next launch.
                        comm_ops.atomic_add_agent(cnt_addr, fx.Int32(-N_TILES))

            def _run_tile(work, mate=None, use_cached=None, item=None):
                # A GEMM1 unit of one m-tile: the half-height body (at most half the rows), else the streamed or
                # (cached_w; en_order bit 4: use_cached) the cached-weight body. ``mate`` (g1_pair): the CTA also holds
                # the next m-tile's unit of this column; when both are one expert's, one pair unit runs them (returns 1).
                # ``item`` (pair_plan): work is a work item, of item tile (pt, its first m-tile, paired).
                if const_expr(use_cached is None):
                    use_cached = cached_w
                m_tile = fx.Int32(rocdl.readfirstlane(T.i32, work // fx.Int32(N_TILES)))
                n_tile = fx.Int32(rocdl.readfirstlane(T.i32, work)) - m_tile * fx.Int32(N_TILES)
                if const_expr(item is not None):
                    m_tile = item[1]
                expert, tile_row_base, rows, row_stride, slot_of, pair = plan_lookup(m_tile)

                def run(body, slot_of=slot_of, row_ok=None):
                    body(lds_base=lds_base_i32, lds_i8=lds_i8, x=x, sx=scale_x, w=w, sw=scale_w, q=out,
                        qs=out_scale, srcmap=ring_srcmap, x_token=x_token, scale_token=scale_token, x_bytes=x_bytes,
                        expert=expert, m_tile=m_tile, n_tile=n_tile, tile_row_base=tile_row_base, rows=rows,
                        row_stride=row_stride, slot_of=slot_of, row_ok=row_ok, **fs_gate_kw)

                def run_full():
                    if const_expr(b_cache_modifier != 0):
                        if use_cached != fx.Int32(0):
                            run(ring_g1[0])
                        else:
                            run(ring_g1[b_cache_modifier])
                    else:
                        run(ring_g1[0])

                def run_single():
                    if const_expr(half_rows):
                        if rows <= fx.Int32(half_rows):
                            run(ring_g1_half)
                        else:
                            run_full()
                    else:
                        run_full()

                paired = fx.Int32(0)
                if const_expr(G1_PAIR or item is not None):
                    paired = (item[2] if const_expr(item is not None) else mate & pair[2]).select(fx.Int32(1), fx.Int32(0))
                    if paired != fx.Int32(0):
                        run(ring_g1_pair, slot_of=pair[0], row_ok=pair[1])
                    else:
                        run_single()
                else:
                    run_single()
                return paired

            # g1_pair: the second unit of a claim that did not run as a pair, and a pair's second m-tile to count.
            carry = fx.Int32(-1)
            pend_m2 = fx.Int32(-1)
            work2_ptr = lds_typed_ptr(fx.Int32(g2_scratch_off + 8), T.i32, align=4)
            while consumer_active:
                if tid == fx.Int32(0):
                    local_work = first_local
                    if g1_fetch != fx.Int32(0):
                        if const_expr(G2_EARLY_K > 0):
                            local_work = shard_work
                            claim = g1_leave == fx.Int32(0)
                            claim_units = fx.Int32(1)
                            if const_expr(G1_PAIR):
                                claim = claim & (carry < fx.Int32(0))
                                claim_units = (skew != fx.Int32(0)).select(fx.Int32(2), fx.Int32(1))
                            if claim:
                                local_work = fx.Int32(comm_ops.atomic_add_agent(
                                    a_work_head + fx.Int64(work_shard) * fx.Int64(64), claim_units))
                        else:
                            local_work = fx.Int32(
                                comm_ops.atomic_add_agent(
                                    a_work_head + fx.Int64(work_shard) * fx.Int64(64), fx.Int32(1)
                                )
                            )
                    # Count the previous tile of this CTA (its stores completed before the loop-end barrier)
                    # next to the work fetch, so the two atomics share one round trip.
                    if pend_m >= fx.Int32(0):
                        if const_expr(PAIR_PLAN):  # carry / pend_m2: the pending item's m-tiles (pend_m2 -1: alone)
                            _count_tile(pend_m, (carry, pend_m2))
                        else:
                            _count_tile(pend_m)
                    if const_expr(G1_PAIR):
                        if pend_m2 >= fx.Int32(0):
                            _count_tile(pend_m2)
                    unit = shard_base + local_work
                    if const_expr(N_MAJOR):
                        # Only a rank with a hot expert pays for the reordering.
                        if skew != fx.Int32(0):
                            unit = _n_major_unit(unit, shard_base, shard_end, N_TILES)
                    work = (local_work < shard_work).select(unit, total_work)
                    if const_expr(G1_PAIR):
                        # The claim's second unit (a 2-unit claim past the first fetch), or the carried one alone.
                        second = fx.Int32(-1)
                        if (skew != fx.Int32(0)) & (g1_fetch != fx.Int32(0)) & (carry < fx.Int32(0)) & (
                                local_work + fx.Int32(1) < shard_work):
                            second = _n_major_unit(
                                shard_base + local_work + fx.Int32(1), shard_base, shard_end, N_TILES)
                        work = (carry >= fx.Int32(0)).select(carry, work)
                        fx.ptr_store(second, work2_ptr)
                    # The shard's GEMM2 units follow its GEMM1 units on the same counter: the fetch that ends
                    # GEMM1 is this CTA's first GEMM2 unit.
                    fx.ptr_store(local_work - shard_work, g2_scratch)
                    fx.ptr_store(Vec.from_elements([work], fx.Int32), work_scratch)
                fx.barrier()
                work = Vec(work_scratch_view.load())[0]
                has_work = (work < total_work).select(fx.Int32(1), fx.Int32(0))
                g1_cached = None
                if const_expr(en_order & 1):
                    # (A CTA without work looks up a unit of its slice and keeps its own.)
                    work_r, g1_grp = en_remap((has_work != fx.Int32(0)).select(work, shard_base), shard_base,
                        shard_end, N_TILES)
                    en_work = has_work != fx.Int32(0)
                    if const_expr(N_MAJOR):
                        # A rank with a hot expert keeps its n_major order.
                        en_work = en_work & (skew == fx.Int32(0))
                    work = en_work.select(work_r, work)
                    if const_expr(en_order & 4):
                        g1_cached = cached_w | (g1_grp >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
                # Same-XCD handoff: store completion puts the tile in the shared L2; the next work fetch
                # counts it and the last of the m-tile's N_TILES CTAs raises its ready epoch.
                if const_expr(G1_PAIR):
                    paired = fx.Int32(0)
                    work2 = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(work2_ptr).ir_value()))
                    if has_work != fx.Int32(0):
                        paired = _run_tile(work, work2 == work + fx.Int32(N_TILES), g1_cached)
                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        fx.barrier()
                    pend_m2 = (paired != fx.Int32(0)).select(work // fx.Int32(N_TILES) + fx.Int32(1), fx.Int32(-1))
                    carry = ((has_work != fx.Int32(0)) & (paired == fx.Int32(0))).select(work2, fx.Int32(-1))
                elif const_expr(PAIR_PLAN):
                    # The item's m-tiles, looked up by every lane (a CTA without work looks up a clamped one).
                    item_pt = fx.Int32(rocdl.readfirstlane(T.i32, work // fx.Int32(N_TILES)))
                    item_m, item_two = item_m0(item_pt)
                    if has_work != fx.Int32(0):
                        _run_tile(work, use_cached=g1_cached, item=(item_pt, item_m, item_two))
                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        fx.barrier()
                    carry = item_m
                    pend_m2 = item_two.select(item_m + fx.Int32(1), fx.Int32(-1))
                else:
                    if has_work != fx.Int32(0):
                        _run_tile(work, use_cached=g1_cached)
                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        fx.barrier()
                pend_m = (has_work != fx.Int32(0)).select(work // fx.Int32(N_TILES), fx.Int32(-1))
                consumer_active = has_work != fx.Int32(0)
                g1_fetch = fx.Int32(1)
                if const_expr(G2_EARLY_K > 0):
                    g1_leave = ((has_work != fx.Int32(0)) & (work - shard_base >= early_thr)).select(
                        fx.Int32(1), fx.Int32(0))

        if tid < fx.Int32(fz_npes):
            g2_peer_base = ptr_buf_tensor(_disp_ptr(DispatchSlot.G2_P2P_COMB_INP), fx.Int64)[tid]
            fx.ptr_store(g2_peer_base, lds_typed_ptr(fx.Int32(g2_lay["peer"]) + tid * fx.Int32(8), T.i64, align=8))
        # The XCD's slice of the GEMM2 unit space, at the same place in the m-tiles as its GEMM1 slice: an m-tile
        # that GEMM1 did not cut keeps its GEMM2 on the XCD whose L2 holds its GEMM1 output (an independent
        # equal split could move the first units of such an m-tile to the previous XCD when the GEMM1 slice end
        # was rounded down to an m-tile boundary).
        g2_active = fx.Int32(1) == fx.Int32(1)
        g2_fetch = fx.Int32(0)
        if const_expr(RF_ON):
            # rf: this XCD's GEMM2 units: P2's, then P1b's GEMM1 units, then P1a's and P1b's GEMM2 units
            g2_lo1 = (rf_p1lo * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
            g2_hi1 = (rf_p1hi * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
            g2_lo2 = (rf_p2lo * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
            g2_hi2 = (rf_p2hi * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
            g2_lo3 = (pos_lo * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
            g2_hi3 = (pos_hi * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
            rf_u1 = g2_hi1 - g2_lo1
            rf_u2 = g2_hi2 - g2_lo2
            rf_u3 = g2_hi3 - g2_lo3
            rf_b1 = rf_u2 + shard_work
            g2_base = g2_lo2
            g2_units = rf_b1 + rf_u1 + rf_u3
            g2_head = a_work_head + fx.Int64(work_shard) * fx.Int64(64) + fx.Int64(24)
            g2_active = fx.Int32(1) == fx.Int32(1)
            g2_fetch = fx.Int32(0)
            g2_claim_base = rf_sw2
            rf_res = cta < fx.Int32(_RF_KR + 2 if _RF_KR > 0 else 0)  # rf: at most one unit past P2's, then the early tickets
        else:
            g2_lo, g2_hi = pos_lo, pos_hi
            if const_expr(PAIR_PLAN):
                # pair_plan: the slice ends in the m-tile unit space: work item (pt, n) of a pair sits at 2n of its
                # first m-tile, so an item tile wholly in the GEMM1 slice keeps its m-tiles' GEMM2 on this XCD.
                def _m_pos(p):
                    pt = p // fx.Int32(N_TILES)
                    m0, two = item_m0(pt)
                    at = m0 * fx.Int32(N_TILES) + (p - pt * fx.Int32(N_TILES)) * two.select(fx.Int32(2), fx.Int32(1))
                    return (p < total_work).select(at, num_m_tiles * fx.Int32(N_TILES))

                g2_lo, g2_hi = _m_pos(pos_lo), _m_pos(pos_hi)
            g2_base = (g2_lo * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
            g2_units = (g2_hi * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES) - g2_base
            g2_head = a_work_head + fx.Int64(work_shard) * fx.Int64(64)
            g2_active = fx.Int32(1) == fx.Int32(1)
            g2_fetch = fx.Int32(0)
            g2_claim_base = shard_work
            if const_expr(G2_EARLY_K > 0):
                g2_head = g2_head + fx.Int64(12)
                g2_fetch = fx.Int32(1)
                g2_claim_base = fx.Int32(0)
            if const_expr(RG_ZQP > 0):  # rg zq: this rank's routed rows (the plan's counts)
                rg_ln = tid & fx.Int32(63)
                rg_rows = fx.Int32(0)
                for rg_c in range_constexpr(plan_chunks):
                    rg_cnt = fx.Int32(fx.ptr_load(plan_ptr(count_base, fx.Int32(rg_c * 64) + rg_ln)).ir_value())
                    rg_rows = rg_rows + fx.Int32(fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(rg_cnt, rg_ln), 63))
                rg_zq_keep = num_m_tiles * fx.Int32(fz_tile_m * 100) > rg_rows * fx.Int32(RG_ZQP)
            if const_expr(RG_Z_ON):  # rg z: CTAs below RG_Z only reduce; the others claim from word 9
                g2_head = a_work_head + fx.Int64(work_shard) * fx.Int64(64) + fx.Int64(36)
                g2_fetch = fx.Int32(1)
                g2_claim_base = fx.Int32(0)
                g2_active = cta >= fx.Int32(RG_ZC)
                if const_expr(RG_ZAN > 0):  # dec za: a rank with more m-tiles keeps every CTA in GEMM2
                    g2_active = g2_active | (num_m_tiles > fx.Int32(RG_ZAN))
                if const_expr(RG_ZQP > 0):  # rg zq: a GEMM2-bound rank keeps every CTA in GEMM2
                    g2_active = g2_active | rg_zq_keep
        # A rank that receives many rows sends its GEMM2 rows as FP8: they halve the traffic it would otherwise
        # spend most of its GEMM2 sending; the other ranks keep BF16 rows.
        fp8_rows = (plan_low >> fx.Int32(_PLAN_FP8_ROWS_BIT)) & fx.Int32(1)
        if const_expr(tok_done or bf16_rows_always):
            # bf16_rows_always: every rank returns BF16 rows (the layout's staged route's return).
            fp8_rows = fx.Int32(0)
        tok_off = tok_reset = fx.Int64(0)
        if const_expr(tok_counters):
            # tok_done counters: this launch's half and the previous launch's (by the parity of the shared epoch).
            tok_base = _disp_ptr(DispatchSlot.TOK_DONE_OFF)
            tok_par = fx.Int64(launch_epoch & fx.Int32(1))
            tok_off = tok_base + tok_par * fx.Int64(fz_mtpr * 4)
            tok_reset = tok_base + (fx.Int64(1) - tok_par) * fx.Int64(fz_mtpr * 4)
        # The other GEMM2 pointers in SGPRs, loaded past GEMM1: held through its K loop, they spill it.
        g2_ring_args = (*(_sgpr_ptr(slot) for slot in (DispatchSlot.G2_AQ, DispatchSlot.G2_ASCALE, DispatchSlot.G2_BQ,
            DispatchSlot.G2_BSCALE)), *(fx.Int64(comm_ops.wave_uniform_i64(_slot_meta_ptr(slot))) for slot in (
            DispatchSlot.G2_STIDS, DispatchSlot.G2_SWEIGHTS)), a_g2_ready)

        def _g2_tail(g2_m, g2_n, ctx, w_ring, rows, packed, weight, w_cm, half=False):
            aq_u, ascale_u = g2_ring_args[:2]
            acc = (ring_g2_run_half if const_expr(half) else ring_g2_run)(ctx, w_ring, lds_base=lds_base_i32,
                lds_i8=lds_i8, m_tile=g2_m, aq=aq_u, ascale=ascale_u, w_cm=w_cm)
            if const_expr(half):
                acc = acc + [[fx.full(4, 0.0, fx.Float32) for _ in acc[0]] for _ in acc]
            if tid < fx.Int32(sort_block_m):
                packed = (tid < rows).select(packed, fx.Int32(fz_npes * fz_mtpr))
                fx.ptr_store(packed, lds_typed_ptr(fx.Int32(g2_lay["packed"]) + tid * fx.Int32(4), T.i32, align=4))
                fx.ptr_store(weight, lds_typed_ptr(fx.Int32(g2_lay["weight"]) + tid * fx.Int32(4), T.f32, align=4))
            # fmt: off
            p2p_scatter_epilog(lds_base_i32, acc, g2_n, g2_wave, g2_lane, N_OUT=model_dim, BM=sort_block_m,
                BN=g2_bn, npes=fz_npes, topk=fz_k, log2_max_tok=fz_mtpr.bit_length() - 1,
                mask_max_tok=fz_mtpr - 1, recv_cap=int(g2_recv_cap),
                comb_inp_nbytes=fz_mtpr * fz_k * model_dim * 2,
                meta=Stage2Meta(lds_base_i32, g2_lay["packed"], g2_lay["weight"], g2_lay["peer"]),
                p2p_quant_type="dynamic", store_cm=0, fp8_store_cm=2, fp8_rows=fp8_rows, elem_view_stores=True,
                lean=g2_epi_lean, tok_off=tok_off if const_expr(tok_done) else None,
                bf16_head_tokens=bf16_head_tokens, wide_bf16=not g2_epi_lean and not tok_done, acc_t=True,
                wide_fp8=g2_wide_fp8)
            # fmt: on

        def _run_g2(g2_m, g2_n, g2_cw=None):
            if const_expr(g2_cw is None):
                g2_cw = cached_w
            g2_m = fx.Int32(rocdl.readfirstlane(T.i32, g2_m))
            g2_n = fx.Int32(rocdl.readfirstlane(T.i32, g2_n))
            expert, tile_row_base, rows, row_stride, slot_of, _pair = plan_lookup(g2_m)
            # The m-tile's GEMM1 output is complete at its ready epoch. Thread 0's first read of it goes ahead of
            # the first weight steps (streamed in both bodies), which do not depend on it: a plain load past the
            # caches whose value differs per lane (the other lanes read out of bounds), so neither a volatile /
            # atomic access nor a scalar copy waits for it at once. The rows' route ids and weights are loaded
            # ahead too and reach LDS after the K loop.
            _aq, _ascale, bq_u, bscale_u, stids_u, sweights_u, ready_u = g2_ring_args
            got = buf_copy_load(ptr_buf_tensor(ready_u, fx.Int32, num_records_bytes=1 << 30),
                (tid == fx.Int32(0)).select(g2_m, fx.Int32(1 << 28)), cache_modifier=_SC0_SC1_CACHE)
            pos = tile_row_base + (tid & fx.Int32(sort_block_m - 1)) * row_stride
            if const_expr(LOCAL_COUNTS):
                pos = slot_of(tid & fx.Int32(sort_block_m - 1))
            packed = ptr_buf_tensor(stids_u, fx.Int32)[pos]
            weight = ptr_buf_tensor(sweights_u, fx.Float32)[pos]
            ctx, w_ring = ring_g2_start(expert=expert, n_block=g2_n,
                unit_zero=(g2_m < fx.Int32(0)).select(g2_m, fx.Int32(0)), w=bq_u, sw=bscale_u, w_cm=2)
            # The wait's first compare (and so the wait for the first read) stays below the weight loads.
            rocdl.sched_barrier(0)
            if (tid == fx.Int32(0)) & (got != launch_epoch):
                comm_ops.spin_from_until_eq_i32(a_g2_ready + fx.Int64(g2_m) * fx.Int64(4), launch_epoch, got)
            fx.barrier()
            # As in GEMM1, a rank that receives many rows reads W2 through the cache.
            def run_full():
                if g2_cw != fx.Int32(0):
                    _g2_tail(g2_m, g2_n, ctx, w_ring, rows, packed, weight, 0)
                else:
                    _g2_tail(g2_m, g2_n, ctx, w_ring, rows, packed, weight, 2)

            if const_expr(half_rows):
                if rows <= fx.Int32(half_rows):
                    _g2_tail(g2_m, g2_n, ctx, w_ring, rows, packed, weight, 2, half=True)
                else:
                    run_full()
            else:
                run_full()

        rs_val = None
        if const_expr(RS_ON):  # rs: this launch's tag byte (tag << 1 | fp8 rows)
            rs_val = (_rs_tag(launch_epoch) << fx.Int32(1)) | fp8_rows
        # GEMM2 waits for the plan CTA's flag (its first unit drops the L1 after its ready wait).
        if tid == fx.Int32(0):
            comm_ops.spin_until_shifted_eq_i64(_disp_ptr(DispatchSlot.PLAN_NV), launch_epoch, shift=32)
        if const_expr(RF_ON):
            while g2_active:
                fx.barrier()
                if tid == fx.Int32(0):
                    if g2_fetch != fx.Int32(0):
                        if const_expr(RET_G2W_ON):  # ret g2w (t1k: per runtime)
                            if smk_late & (num_m_tiles > rf_n1) & (cta >= fx.Int32(num_cu + _RF_KR + 2)):  # ret g2w: after P2's first groups (g2wr: not on a reserved CU)
                                _ret_g2w(_disp_ptr(DispatchSlot.RS_XDB), i32_rank, rs_val, 20000)
                        fx.ptr_store(fx.Int32(comm_ops.atomic_add_agent(g2_head, fx.Int32(1))) - g2_claim_base,
                            g2_scratch)
                    # GEMM1 wrote the unit's m-tile through this XCD's L2 (a cut m-tile: the other XCD wrote it back
                    # to memory): only the CU's L1 can be stale, and no load of this CU reaches the m-tile before its
                    # ready epoch, so the L1 is dropped here, before the unit's loads.
                    comm_ops.invalidate_l1()
                fx.barrier()
                g2_local = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(g2_scratch).ir_value()))
                if g2_local < g2_units:
                    rf_g1 = (g2_local >= rf_u2) & (g2_local < rf_b1)
                    if rf_g1:  # rf P1a: a P1b GEMM1 unit (this XCD's phase 2 slice), counted at once
                        rf_w = shard_base + g2_local - rf_u2
                        rf_c = None
                        if const_expr(en_order & 1):
                            rf_w, rf_gg = en_remap(rf_w, shard_base, shard_end, N_TILES)
                            if const_expr(en_order & 4):
                                rf_c = cached_w | (rf_gg >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
                        _run_tile(rf_w, use_cached=rf_c)
                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        fx.barrier()
                        if tid == fx.Int32(0):
                            _count_tile(rf_w // fx.Int32(N_TILES))
                    else:
                        rf_in2 = g2_local < rf_u2
                        rf_l = g2_local - rf_b1
                        rf_in1 = rf_l < rf_u1
                        rf_glo = rf_in2.select(g2_lo2, rf_in1.select(g2_lo1, g2_lo3))
                        rf_ghi = rf_in2.select(g2_hi2, rf_in1.select(g2_hi1, g2_hi3))
                        g2_u = rf_glo + rf_in2.select(g2_local, rf_in1.select(rf_l, rf_l - rf_u1))
                        g2_cw = None
                        g2_pos = g2_u
                        if const_expr(N_MAJOR > 1):
                            if skew != fx.Int32(0):
                                g2_u = _n_major_unit(g2_pos, rf_glo, rf_ghi, g2_n_blocks)
                        if const_expr(en_order & 2):
                            g2_en, g2_grp = en_remap(g2_pos, rf_glo, rf_ghi, g2_n_blocks)
                            if const_expr(N_MAJOR > 1):
                                # A rank with a hot expert keeps its n_major order.
                                g2_u = (skew != fx.Int32(0)).select(g2_u, g2_en)
                            else:
                                g2_u = g2_en
                            if const_expr(en_order & 4):
                                g2_cw = cached_w | (g2_grp >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
                        if const_expr(fz_mtpr >= _RS_ORD_MIN):  # rs order: column-major claims
                            g2_u = _rs_unit(g2_pos, rf_glo, rf_ghi, g2_n_blocks)
                            if const_expr(en_order & 4):
                                _rs_w, _rs_grp = en_remap(g2_u, rf_glo, rf_ghi, g2_n_blocks)
                                g2_cw = cached_w | (_rs_grp >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
                        g2_m = g2_u // fx.Int32(g2_n_blocks)
                        _run_g2(g2_m, g2_u - g2_m * fx.Int32(g2_n_blocks), g2_cw)
                        if const_expr(RS_ON):  # rs: the unit's stores completed; its group's count
                            if const_expr(not RS_DBG & 2):
                                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                            rs_cw = fx.Int32(512 // g2_bn)  # counts a group: 512 // bn n-blocks x m-tiles (RS_GW: x waves)
                            rs_cl = tid == fx.Int32(0)
                            if const_expr(RS_GW):  # each wave counts its own stores
                                rs_cw = fx.Int32((512 // g2_bn) * (TOTAL_THREADS // 64))
                                rs_cl = (tid & fx.Int32(63)) == fx.Int32(0)
                            else:
                                fx.barrier()
                            if rs_cl:
                                _rs_grp_done(_disp_ptr(DispatchSlot.RS_CNT), _disp_ptr(DispatchSlot.RS_P2P_XDB), i32_rank,
                                    (g2_u - g2_m * fx.Int32(g2_n_blocks)) // fx.Int32(512 // g2_bn), num_m_tiles * rs_cw, rs_val,
                                    fz_npes, None)
                                if const_expr(_RF_KR > 0):
                                    if g2_m >= rf_n1:  # rf: P2's count of the group
                                        _rf_grp_done(_disp_ptr(DispatchSlot.RS_CNT), _disp_ptr(DispatchSlot.RS_P2P_XDB),
                                            i32_rank, (g2_u - g2_m * fx.Int32(g2_n_blocks)) // fx.Int32(512 // g2_bn),
                                            (num_m_tiles - rf_n1) * rs_cw, rs_val, fz_npes,
                                            None)
                g2_active = (g2_local < g2_units) & ~rf_res  # rf early: reserved CTAs after one unit
                g2_fetch = fx.Int32(1)

            if const_expr(RS_ON):  # rs: a rank without m-tiles tags every group at once
                if (num_m_tiles == fx.Int32(0)) & (cta == fx.Int32(0)) & (tid == fx.Int32(0)):
                    comm_ops.fence_system_release()
                    for g_ in range_constexpr(model_dim // 512):
                        _rs_tag_peers(_disp_ptr(DispatchSlot.RS_P2P_XDB), fx.Int32(g_ * 8) + i32_rank, rs_val,
                                      fz_npes)
            if const_expr(RS_ON and _RF_KR > 0):  # rf: a rank without P2 m-tiles tags P2's groups at once
                if (num_m_tiles == rf_n1) & (cta == fx.Int32(0)) & (tid == fx.Int32(0)):
                    comm_ops.fence_system_release()
                    for g_ in range_constexpr(model_dim // 512):
                        _rs_tag_peers(_disp_ptr(DispatchSlot.RS_P2P_XDB), fx.Int32((g_ + 16) * 8) + i32_rank,
                                      rs_val, fz_npes)
        else:
            if const_expr(RG_G1W_ON):  # rg g1w: GEMM2 after every m-tile of the XCD's slice (1) / the rank (2)
                if (tid == fx.Int32(0)) & g2_active:  # (rg z: not the reducer-only CTAs)
                    if const_expr(RG_G1W == 1):
                        _rg_g1w(a_g2_ready, pos_lo // fx.Int32(N_TILES),
                                (pos_hi + fx.Int32(N_TILES - 1)) // fx.Int32(N_TILES), launch_epoch)
                    else:
                        _rg_g1w(a_g2_ready, fx.Int32(0), num_m_tiles, launch_epoch)
                fx.barrier()
            while g2_active:
                fx.barrier()
                if tid == fx.Int32(0):
                    if g2_fetch != fx.Int32(0):
                        fx.ptr_store(fx.Int32(comm_ops.atomic_add_agent(g2_head, fx.Int32(1))) - g2_claim_base,
                            g2_scratch)
                    # GEMM1 wrote the unit's m-tile through this XCD's L2 (a cut m-tile: the other XCD wrote it back
                    # to memory): only the CU's L1 can be stale, and no load of this CU reaches the m-tile before its
                    # ready epoch, so the L1 is dropped here, before the unit's loads.
                    comm_ops.invalidate_l1()
                fx.barrier()
                g2_local = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(g2_scratch).ir_value()))
                if g2_local < g2_units:
                    g2_u = g2_base + g2_local
                    g2_cw = None
                    g2_pos = g2_u
                    if const_expr(N_MAJOR > 1):
                        if skew != fx.Int32(0):
                            g2_u = _n_major_unit(g2_pos, g2_base, g2_base + g2_units, g2_n_blocks)
                    if const_expr(en_order & 2):
                        g2_en, g2_grp = en_remap(g2_pos, g2_base, g2_base + g2_units, g2_n_blocks)
                        if const_expr(N_MAJOR > 1):
                            # A rank with a hot expert keeps its n_major order.
                            g2_u = (skew != fx.Int32(0)).select(g2_u, g2_en)
                        else:
                            g2_u = g2_en
                        if const_expr(en_order & 4):
                            g2_cw = cached_w | (g2_grp >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
                    if const_expr(fz_mtpr >= _RS_ORD_MIN):  # rs order: column-major claims
                        g2_u = _rs_unit(g2_pos, g2_base, g2_base + g2_units, g2_n_blocks)
                        if const_expr(en_order & 4):
                            _rs_w, _rs_grp = en_remap(g2_u, g2_base, g2_base + g2_units, g2_n_blocks)
                            g2_cw = cached_w | (_rs_grp >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
                    g2_m = g2_u // fx.Int32(g2_n_blocks)
                    if const_expr(RG_LAG_ON):  # rg lag: a unit of group g >= RG_LAG waits for group g - RG_LAG
                        rg_g = (g2_u - g2_m * fx.Int32(g2_n_blocks)) // fx.Int32(512 // g2_bn)
                        if (rg_g >= fx.Int32(RG_LAG)) & (tid == fx.Int32(0)):
                            _rg_wait(_disp_ptr(DispatchSlot.RS_XDB), rg_g - fx.Int32(RG_LAG), i32_rank, rs_val, 10000)
                        fx.barrier()
                    _run_g2(g2_m, g2_u - g2_m * fx.Int32(g2_n_blocks), g2_cw)
                    if const_expr(RS_ON):  # rs: the unit's stores completed; its group's count
                        if const_expr(not RS_DBG & 2):
                            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        rs_cw = fx.Int32(512 // g2_bn)  # counts a group: 512 // bn n-blocks x m-tiles (RS_GW: x waves)
                        rs_cl = tid == fx.Int32(0)
                        if const_expr(RS_GW):  # each wave counts its own stores
                            rs_cw = fx.Int32((512 // g2_bn) * (TOTAL_THREADS // 64))
                            rs_cl = (tid & fx.Int32(63)) == fx.Int32(0)
                        else:
                            fx.barrier()
                        if rs_cl:
                            _rs_grp_done(_disp_ptr(DispatchSlot.RS_CNT), _disp_ptr(DispatchSlot.RS_P2P_XDB), i32_rank,
                                (g2_u - g2_m * fx.Int32(g2_n_blocks)) // fx.Int32(512 // g2_bn), num_m_tiles * rs_cw, rs_val,
                                fz_npes, None)
                g2_active = g2_local < g2_units
                if const_expr(RG_E_ON):  # rg e: CTAs below RG_E leave GEMM2 after one unit
                    if const_expr(RG_ZAN > 0):  # dec za: a rank with more m-tiles keeps every CTA in GEMM2
                        g2_active = g2_active & ((cta >= fx.Int32(RG_E)) | (num_m_tiles > fx.Int32(RG_ZAN)))
                    else:
                        g2_active = g2_active & (cta >= fx.Int32(RG_E))
                    if const_expr(RG_ZQP > 0):  # rg zq: a GEMM2-bound rank keeps every CTA in GEMM2
                        g2_active = g2_active | ((g2_local < g2_units) & rg_zq_keep)
                g2_fetch = fx.Int32(1)

            if const_expr(RS_ON):  # rs: a rank without m-tiles tags every group at once
                if (num_m_tiles == fx.Int32(0)) & (cta == fx.Int32(0)) & (tid == fx.Int32(0)):
                    comm_ops.fence_system_release()
                    for g_ in range_constexpr(model_dim // 512):
                        _rs_tag_peers(_disp_ptr(DispatchSlot.RS_P2P_XDB), fx.Int32(g_ * 8) + i32_rank, rs_val,
                                      fz_npes)
        def reset_running_addr():
            a_running = _disp_ptr(DispatchSlot.RUNNING)
            if const_expr(tok_counters):
                # The combine's last WG zeroes this launch's half of the expert counters.
                a_running = a_running + fx.Int64(running_half) * fx.Int64(half_counts * 4)
            if const_expr(RF_ON):  # rf: two classes a half
                a_running = a_running + fx.Int64(running_half) * fx.Int64(half_counts * 4)
            return a_running

        if const_expr(v41_shared):
            # The shared GEMM2 units, once the CTA's routed work is over (its last waves may still read LDS).
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            _sh_gemm2()

        # The launch epoch is the same on every rank; the high bit keeps it apart from the combine op's own flag
        # values in the shared xdb slots.
        fc_flag = fx.Int64(launch_epoch) + fx.Int64(1 << 40)
        fused_combine_tail(tid, g2_lane, g2_wave, _disp_ptr(DispatchSlot.FC_CNT), fc_flag,
            _disp_ptr(DispatchSlot.FC_XDB), _disp_ptr(DispatchSlot.FC_P2P_XDB), _disp_ptr(DispatchSlot.FC_INP),
            _disp_ptr(DispatchSlot.FC_OUT), _disp_ptr(DispatchSlot.FC_TRECV), addr_in_idx, i32_cur_tok,
            fx.Int32(launch_grid_x), fp8_rows, reset_running_addr(), tok_off, tok_reset,
            _disp_ptr(DispatchSlot.FC_XDB_OFF), retire=_retire, rs_xdb=_disp_ptr(DispatchSlot.RS_XDB) if RS_ON else None,
            rs_cnt=_disp_ptr(DispatchSlot.RS_CNT) if RS_ON else None,
            rs_st=None,
            ret_desc=_disp_ptr(DispatchSlot.RELAY_DESC) if smret else None)

    value_attrs = {
        "rocdl.waves_per_eu": waves_per_eu_hint,
        "rocdl.flat_work_group_size": f"{TOTAL_THREADS},{TOTAL_THREADS}",
        # No AGPRs: with them the registers split 128 / 128 and the ring K loops spill their VGPRs or copy
        # operands between the halves.
        "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]],
    }
    if v41_shared:

        @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
        def kernel_sh(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, addr_sh_x: fx.Int64, addr_sh_xs: fx.Int64, addr_sh_gu: fx.Int64,
            addr_sh_gus: fx.Int64, addr_sh_dn: fx.Int64, addr_sh_dns: fx.Int64,
        ):
            stage1_body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank,
                (addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus, addr_sh_dn, addr_sh_dns))

        @flyc.jit
        def launch_sh(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, addr_sh_x: fx.Int64, addr_sh_xs: fx.Int64, addr_sh_gu: fx.Int64,
            addr_sh_gus: fx.Int64, addr_sh_dn: fx.Int64, addr_sh_dns: fx.Int64, stream: fx.Stream,
        ):
            kernel_sh(
                out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus,
                addr_sh_dn, addr_sh_dns, value_attrs=value_attrs,
            ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

        return launch_sh

    if front is not None:

        @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
        def kernel_front(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, sh_n: fx.Int32, sh_b: fx.Int64, sh_w: fx.Int64, sh_s: fx.Int64,
        ):
            stage1_body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, (sh_n, sh_b, sh_w, sh_s))

        @flyc.jit
        def launch_front(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, sh_n: fx.Int32, sh_b: fx.Int64, sh_w: fx.Int64, sh_s: fx.Int64, stream: fx.Stream,
        ):
            kernel_front(
                out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, sh_n, sh_b, sh_w, sh_s, value_attrs=value_attrs,
            ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

        return launch_front

    @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
    def kernel(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32,
    ):
        stage1_body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
            addr_in_wts, addr_parity, addr_expected, i32_rank, None)

    @flyc.jit
    def launch(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts,
            addr_parity, addr_expected, i32_rank, value_attrs=value_attrs,
        ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

    return launch
# fmt: on


# Combine reducer CTAs of the single kernel.
_COMBINE_REDUCERS = 256
# Routed rows a rank receives (before tile padding) from which the streaming GEMM1 / GEMM2 bodies give way to
# cached-weight ones, whose experts then span enough m-tiles to reuse their weights. Measured: cached loads
# cost uniform routing at 384 tokens (2304 rows) and gain from 448 (2688).
_CACHED_W_MIN_ROWS = 2560


# Routed rows a rank receives from which its GEMM2 sends FP8 rows (1x32 E8M0 scales, the numerics of the main
# path) to the combine instead of BF16: 512 rows above uniform routing at 512 tokens.
def _fp8_rows_min_rows(topk: int) -> int:
    return 512 * (int(topk) + 1)


# Rows of a rank's largest expert from which the rank also takes both of the above: its rows sit in a few experts
# (skewed routing), far above the 64-row average of uniform routing at 512 tokens.
_HOT_EXPERT_MIN_ROWS = 256
# Bits of the plan word's low half that carry the two decisions above (num_valid < 2^29).
_PLAN_CACHED_W_BIT = 29
# n_major: bit of a CTA's own plan word that says the rank has a hot expert (_HOT_EXPERT_MIN_ROWS).
_PLAN_SKEW_BIT = 28
_PLAN_FP8_ROWS_BIT = 30
# The word the combine leaves in the rows of the bf16_head_tokens tokens (FusedStage1Knobs) once it summed them.
_ROW_POISON = -1
# Byte offset (from the payload / scale buffer base) that the token-row regions end below.
_TOKEN_REGION_END = (1 << 31) - (1 << 16)


_SM_HALF_SRC = True  # sm_half.half_src applied

_SMK_ON = True  # smk_patch.msm_apply applied

SMRET_VER = 2  # smret_patch.apply applied
SMRET_DBG = 0
SMRET_BF = 1
SMRET_LB = 1
SMRET_LS = 1
SMRET_LT = 1

_RS_ORD_MIN = 128  # rs order min
RS_ORD_MIN = 128

RS_VER = 8  # rs_patch.apply applied_rst3_rso_rsm128

_RF_K2 = 128  # rf K on runtimes >= _RF_K2_MIN (t1k)
_RF_K2_MIN = 1024


_RF = 1  # rf_patch
_RET_G2W = 0  # ret g2w: the P2 group a CU's second CTA waits for before GEMM2


@flyc.jit
def _ret_g2w(xdb, rank, val, limit):
    """ret g2w: spin (at most ``limit`` ticks) until this rank's P2 group _RET_G2W tag byte (RS_XDB word 16 +
    _RET_G2W, byte ``rank``) is ``val`` (the fp8 bit aside)."""
    addr = xdb + fx.Int64((16 + _RET_G2W) * 8)
    sh = fx.Int64(rank) * fx.Int64(8)
    t0 = fx.Int64(comm_ops.memrealtime())
    now = t0
    w = fx.Int64(comm_ops.load_i64_acquire(addr))
    while ((((w >> sh) ^ fx.Int64(val)) & fx.Int64(0xFE)) != fx.Int64(0)) & (
        now - t0 < fx.Int64(limit)
    ):
        fx.rocdl.s_sleep(2)
        w = fx.Int64(comm_ops.load_i64_acquire(addr))
        now = fx.Int64(comm_ops.memrealtime())


_RF_K = 64  # rf: relayed reducer CTAs
_RF_P1A = 96  # rf: P1a's share of P1's m-tiles in 1/256 (0: all P1 before P2)
_RF_MIN = 1024  # rf min: the smallest fz_mtpr with rf


@flyc.jit
def _rf_grp_done(cnt, p2p, xb, g, total, val, npes, st):
    """rf: GEMM2 thread 0, a P2 unit of group ``g``: the add that completes P2's count tags word 16 + g of every node
    peer's RS_XDB."""
    c = cnt + fx.Int64(16 * 4) + fx.Int64(g) * fx.Int64(4)
    old = fx.Int32(comm_ops.atomic_add_agent(c, fx.Int32(1)))
    if old + fx.Int32(1) > total:
        comm_ops._device_trap()
    if old + fx.Int32(1) == total:
        _rs_tag_peers(p2p, (g + fx.Int32(16)) * fx.Int32(8) + xb, val, npes)
        if const_expr(RS_STAMP):
            _rs_stamp(st, fx.Int32(88) + g)


RF_IMPL = 64  # rf_patch.apply applied
RF_P1A = 96
RF_MIN = 1024
_RF_P1A_MIN = 2048  # rf P1a min (t1k)
_T1K_POL_W = 15  # t1k pol: RELAY_DESC word
RF_EARLY = 1

RET_IMPL = 1  # ret_patch.apply applied
RET_TAG = "_pol_oe_gw1_xs4lt"
_RET_OE_MAX = 1024  # ret oe max
_RET_P1_MIN = 2048  # ret p1x min
_RET_XS_MIN = 1024  # ret xs min (t1k)
_RET_G2W_MIN = 1024  # ret g2w min (t1k)

DSA_VER = 1
DSA_TAG = "_dw6s1b4v2c0d1m64"
DSA_SKIP = ("pre", "post", "split", "kin")

DSB_BN = 128  # dsb_patch applied
DSB_MIN = 128
DSB_MAX = 4096
DSB_PF2 = 3
DSB_VER = 1
DSB_SKIP = ("post",)

RG_VER = 8  # rg_patch applied
RG_TAG = "_rgz264_rge264_rgp_rga256m25_rgq512m232psplit"
