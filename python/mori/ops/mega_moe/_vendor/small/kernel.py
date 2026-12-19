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
# reproduced here unchanged as the upstream attribution; the MIT grant above is
# mori's, and does not restate or replace it.
#
#     SPDX-License-Identifier: Apache-2.0
#     Copyright (c) 2025 FlyDSL Project Contributors
#
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py (lines 1-2179: SmallMRuntime dropped).

# ruff: noqa: SIM102
"""MegaMoEV2 small-input path: quant, dispatch, GEMM1, GEMM2 and combine fused into one kernel.

Dispatch publishes each route into its expert's fixed slot on the destination rank; the row itself goes once
per token and destination into a token-row region. The runtime serves up to 512
tokens per rank (1024 for the SMALL_M_LAYOUT_MAX_MTPR layouts) and owns its protocol state and combine output; inside MegaMoEV2 its payload,
GEMM1-output and combine-input storage are views of the instance's shared arenas.
"""

import functools
from enum import IntEnum

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cvt_pk_f32_fp8
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import comm_ops
from .kernels_common import ceildiv
from .mxfp4_gemm_common import lds_typed_ptr
from .tensor_shim import (
    _preload_compiled,  # noqa: F401  (re-exported: aiter's launch helpers)
    _run_compiled,  # noqa: F401
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from .waveops import _wave_inclusive_scan_i32, _wave_reduce_max_i32
from .gemm_ring import (
    gemm1_ring_lds_bytes,
    gemm2_ring_lds_bytes,
    make_ring_gemm1,
    make_ring_gemm2,
)
from .fused_gemm import AddrBuffer, load_at, store_at
from .scatter import (
    _SC0_SC1_CACHE,
    RowMerge,
    Stage2Meta,
    p2p_scatter_epilog,
)
from .shared_expert import (
    make_shared_gemm1,
    make_shared_gemm2,
    make_shared_xquant,
    shared_in_layout,
    shared_lds_bytes,
    shared_units,
)

__all__ = [
    "DispatchSlot",
    "DISPATCH_TABLE_SIZE",
    "SMALL_VER",
    "compile_mega_moe_stage1",
]

# mori: aiter mega_moe_config.SMALL_M_MAX_MTPR.
SMALL_M_MAX_MTPR = 512
# mori: kernel-name prefix (names identify the code in profiles; FlyDSL 0.5.5 keys its cache on the traced IR).
SMALL_VER = 1
# mori test-only stamps (compile kwarg stamps=1, kernel-name suffix _st<STAMP_VER>): the low 32 bits of the 100 MHz
# clock at phase points, thread 0 of each CTA, into a rank-local i32 buffer at dispatch-table word STAMP_SLOT.
# Layout: STAMP_CTA_WORDS words per CTA (ST), then a GEMM1 and a GEMM2 unit log of STAMP_MAX_UNITS rows of 4
# words each: (cta + 1, start, end, 0) / (cta + 1, start, ready seen, end), one row per unit id.
STAMP_VER = 4
STAMP_SLOT = 43
STAMP_CTA_WORDS = 32
STAMP_MAX_CTAS = 512
STAMP_MAX_UNITS = 16384
STAMP_G1_LOG = STAMP_MAX_CTAS * STAMP_CTA_WORDS
STAMP_G2_LOG = STAMP_G1_LOG + 4 * STAMP_MAX_UNITS
STAMP_WORDS = STAMP_G2_LOG + 4 * STAMP_MAX_UNITS
ST = dict(
    entry=0,
    xcc=1,
    mt0=2,
    prod=3,
    fin=4,
    src=5,
    plan=6,
    g1x=7,
    pnv=8,
    g2x=9,
    tix=10,
    ticket=11,
    red=12,
    pub=13,
    end=14,
    mt1=15,
    prow=16,
    pslot=17,
    pflag=18,
    pent=19,
    pdrn=20,
    sh1s=21,
    sh1q=22,
    sh1e=23,
    sh2s=24,
    sh2e=25,
    fs1=26,
    fs2=27,
    fsw=28,
    fsx=29,
    fsv=30,
    rec=31,
)
# mori plan_fast bit 0: per-XCD plan records (one i64 per expert: launch epoch << 32 | count) at this byte stride in
# the buffer at dispatch-table word SH_SYNC (unused without v41_shared).
PLAN_REC_STRIDE = 4096
PLAN_REC_BYTES = 8 * PLAN_REC_STRIDE
# mori shared expert: the records start this many bytes into the buffer, past the shared sync words.
PLAN_REC_SHARED_OFF = 4096
SH_SYNC_BYTES = PLAN_REC_SHARED_OFF + PLAN_REC_BYTES
# mori prod_ptr: peer p's small-window base at dispatch-table word PEER_BASE_SLOTS[p] (past STAMP_SLOT).
PEER_BASE_SLOTS = tuple(range(STAMP_SLOT + 1, STAMP_SLOT + 9))
# mori sdma_tail: table words of the decode dev_comm, the decode words (uncached) and their window handle.
DC_COMM_SLOT, DC_WORD_SLOT, DC_WIN_SLOT = range(STAMP_SLOT + 9, STAMP_SLOT + 12)
DC_SLOTS = (DC_COMM_SLOT, DC_WORD_SLOT, DC_WIN_SLOT)
# The tail's SDMA queue (a pair's odd engine) and the queues a peer the op's first dev_comm asks for.
TAIL_Q, DC_QUEUES = 3, 4
# mori split_in: table word of the split dispatch region (split_layout), the queues of a source's stage, scales
# and rows (one signalled put each), header bytes and the slow-wait mark (2 s). With ret_merge a staged id carries its
# route's merge field in bits SPLIT_MF_SHIFT.. (_merge_field's, from the dispatch kernel).
SPLIT_SLOT, SPLIT_QS, SPLIT_HDR = STAMP_SLOT + 13, (1, 2, TAIL_Q), 16
SPLIT_SLOW_TICKS = 200_000_000
SPLIT_MF_SHIFT = 27
# split_in bit 4 (pack): a peer gets only its tokens' rows and scales, packed in token order; a staged valid id carries
# its token's place among them in bits SPLIT_POS_SHIFT.. (an invalid one is -1), and GEMM1 takes its rows through
# the row map at table word SPLIT_MAP_SLOT (srcmap's layout, row source * mtpr + place) while GEMM2 keeps the srcmap.
SPLIT_POS_SHIFT, SPLIT_MAP_SLOT = 12, STAMP_SLOT + 14
# Split words (byte offsets past split_layout's "words"): the last epoch, the ticket, the count of source waits past
# SPLIT_SLOW_TICKS; then the test-only clocks (split_in bit 2): dispatch entry / last CTA / posted, compute entry, stage
# seen, flag stored and slots written a source, drained.
SPLIT_W_EPOCH, SPLIT_W_TICKET, SPLIT_W_SLOW, SPLIT_W_ST = 0, 4, 8, 64
SPLIT_ST = dict(kd0=0, kd_last=1, kd_post=2, kf0=3, landed=4, flag=12, drain=20, ing=21)
# Decode words (i64 index; error bit 4: a gate gave up, 8: a drain gave up); u32 x 8 a peer from DC_W_POSTED.
DC_W_GATE, DC_W_TVAL, DC_W_LOCK, DC_W_KICKT, DC_W_ERR, DC_W_KICK, DC_W_POSTS = range(7)
DC_W_POSTED, DC_W_DONE, DC_W_SINK = 8, 12, 16
DC_W_TPOST, DC_W_TDRN, DC_W_TCNT = 24, 32, 40
DC_WORDS = 48
# tail_ctl bit 2 counters: gate checks, waited, stall ticks, last land, this call's checks, poster entry.
TC_GATES, TC_WAITED, TC_STALL, TC_LAND, TC_CALL, TC_ENTRY = range(6)
# 1 ms / 1 s of the 100 MHz clock: re-ring the own tail queues (at most once a ms a rank) / give up (error bit).
DC_KICK_TICKS, DC_BOUND_TICKS = 100_000, 100_000_000
# direct_done of every bucket of a runtime with a tail: partial sums keep d out of a tail plan's [32 + S, 47].
DC_DIRECT_MAX = 16
# mori g1_sk: K-split of the GEMM1 units past one per CTA of an XCD slice (the second round). Scratch at
# dispatch-table word G1_SK_SLOT (an unused slot; rank-local, zeroed once): G1_SK_CNT_BYTES of arrival counters
# (one i32 per XCD and overflow unit), then fp32 partials, G1_SK_PIECE_BYTES a piece, S pieces an overflow unit.
G1_SK_SLOT = 27
G1_SK_MAXO = 16
G1_SK_CNT_BYTES = 4096
G1_SK_PIECE_BYTES = 32 * 256 * 4
# mori ret_merge (MM_RET_MERGE on the small path): the rank-local merge arena at dispatch-table word MERGE_SLOT
# (zeroed once): per token the slots the combine skips, an arrival counter a unit and GEMM2 n-block, then R staged
# BF16 rows a unit; a unit = (source rank past this one, token).
MERGE_SLOT = STAMP_SLOT + 12


def merge_layout(npes: int, mtpr: int, R: int, model_dim: int, n_blocks: int) -> dict:
    """Byte offsets of the merge arena's regions (``mask``, ``cnt``, ``rows``) and their sizes; ``bytes``: the total."""
    units = (npes - 1) * mtpr
    lay, off = {}, 0
    for name, n in (
        ("mask", 4 * mtpr),
        ("cnt", 4 * units * n_blocks),
        ("rows", 2 * units * R * model_dim),
    ):
        lay[name], lay[name + "_bytes"] = off, n
        off += -(-n // 256) * 256
    lay["bytes"] = off
    return lay


def split_layout(world: int, cap: int, topk: int) -> dict:
    """Byte offsets of the split dispatch region: stages [parity][source] of ``sb`` bytes (epoch, tokens, then an
    (id, weight) pair a route), then the split words."""
    sb = -(-(SPLIT_HDR + 8 * cap * topk) // 256) * 256
    return dict(sb=sb, words=2 * world * sb, total=2 * world * sb + 256)


def g1_sk_scratch_bytes(g1_sk: int) -> int:
    """Bytes of the g1_sk scratch for split factor ``g1_sk`` (0 / 1: none)."""
    return (
        0
        if int(g1_sk) <= 1
        else G1_SK_CNT_BYTES + 8 * G1_SK_MAXO * int(g1_sk) * G1_SK_PIECE_BYTES
    )


def _clock_lo(op="s_memrealtime"):
    """mori stamps: the low 32 bits of s_memrealtime (100 MHz) or s_memtime (shader clock)."""
    v = fx.Int64(
        _llvm.InlineAsmOp(
            T.i64, [], f"{op} $0\ns_waitcnt lgkmcnt(0)", "=s", has_side_effects=True
        ).result
    )
    return fx.Int32(v & fx.Int64(0xFFFFFFFF))


def _load_i64_agent(addr_i64):
    """mori plan_fast: volatile agent-scope i64 load (misses L1; the XCD's L2 may serve it)."""
    return fx.Int64(
        fx.generic_load(
            comm_ops._to_ptr_global(addr_i64, fx.Int64, 8),
            volatile=True,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=fx.rocdl.SyncScope.AgentOneAs,
        )
    )


def _store_i64_system(addr_i64, val):
    """mori comb_lean: monotonic system-scope i64 store (written through), no release fence."""
    fx.generic_store(
        comm_ops._to_ptr_global(addr_i64, fx.Int64, 8),
        fx.Int64(val),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope="one-as",
    )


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
    # local_counts: this rank's per-expert send counters (one i32 per global expert, and a spare word; the experts
    # with routes past _LOCAL_COUNT_ROUTE_ADDS are counted in the high half of the producer count, GROUP_DONE).
    SEND_CNT = 42


DISPATCH_TABLE_SIZE = max(DispatchSlot) + 1
# Words of the SH_SYNC area (int32): the GEMM1 and GEMM2 unit claim heads, then one GEMM1 count and one ready epoch
# per 32-row m-tile.
_SH_HEAD = 0
_SH_HEAD2 = 1
# mori shared expert: the x quant's claim head (4 rows a claim) and its count of rows written.
_SH_XQ = 2
_SH_XQ_DONE = 3
# GEMM1 units stay on the producer-free CUs' CTAs while those CTAs take them all in this many turns each.
_SH_FREE_ROUNDS = 2
_SH_CNT = 16
_SH_READY = _SH_CNT + SMALL_M_MAX_MTPR // 32
_SH_SYNC_WORDS = _SH_READY + SMALL_M_MAX_MTPR // 32


def _e8m0_round_up(local_max, max_pos_inv_bits):
    # mori: aiter quant_utils.emit_mx_e8m0_scale(mode=RoundUp), inlined as is.
    local_max = fx.Float32(local_max)
    inv_max_pos_f32 = fx.Int32(max_pos_inv_bits).bitcast(fx.Float32)
    working = local_max * inv_max_pos_f32
    working_i32 = working.bitcast(fx.Int32)
    mantissa = working_i32 & 0x7FFFFF
    biased_exp = (working_i32 >> 23) & 0xFF
    mant_nonzero = mantissa != 0
    exp_field = mant_nonzero.select(biased_exp + 1, biased_exp)
    return fx.min(fx.max(exp_field, 0), 0xFF).ir_value()


def _row_loads(row_rsrc, lane, chunks):
    """The bf16 row's loads of _quantize_row_mx (lane l: 16 B at c * 1024 + l * 16 values, two halves)."""
    return [
        load_at(row_rsrc, lane * fx.Int32(8) + fx.Int32(c * 512 + h * 4), fx.Int32, 4)
        for c in range(chunks)
        for h in range(2)
    ]


def _quantize_row_mx(
    row_rsrc, lane, chunks, fz_scale_n_i32, fp4=False, raw=None, chunk_ids=None
):
    """Quantize one bf16 row per wave to MXFP8 (MXFP4 with ``fp4``) in the fixed-slot payload layout.

    Chunk c of lane l holds elements [c*1024 + l*16, +16) as one i32x4 of FP8 (i32x2 of FP4), so a 32-element
    scale group is a lane pair. Lane w < fz_scale_n_i32 returns packed scale word w (groups 4w..4w+3), matching the
    [token, n/32] u8 scales. Matches quant.per_1x32_mx_quant for finite inputs.
    """
    assert fz_scale_n_i32 * 4 == chunks * 32, "1x32 scales must cover the row"
    # chunk_ids (mori prod_early bit 4): raw holds these chunks of the row (two loads each), not chunks 0..n-1.
    # mori: 1/max_pos bits of FP4_E2M1 / FP8_E4M3 (aiter quant_utils._DTYPE_CFG).
    max_pos_inv_bits = 0x3E2AAAAB if fp4 else 0x3B124925
    if const_expr(raw is None):
        raw = _row_loads(row_rsrc, lane, chunks)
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
        e8m0 = fx.Int32(_e8m0_round_up(group_max, max_pos_inv_bits))
        if const_expr(fp4):
            raise NotImplementedError(
                "mori: a4w4 rows (pack_mx_fp4_words) are not vendored"
            )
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
        if const_expr(chunk_ids is None):
            scale = (word_chunk == fx.Int32(c)).select(word, scale)
        else:
            scale = (word_chunk == chunk_ids[c]).select(word, scale)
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


def _spread_token(i32_cur_tok, dispatch_blocks, spread_max=0):
    """Whether the producers spread each token over their waves (few tokens: one a producer CTA).

    ``spread_max`` (mori prod_spread): spread up to this many tokens (0: _SPREAD_MAX_TOKENS).
    """
    return i32_cur_tok <= fx.Int32(
        min(spread_max or _SPREAD_MAX_TOKENS, dispatch_blocks)
    )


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
    peer_off=None,
    uniform_tok=False,
    spread_max=0,
    qsplit_waves=0,
):
    """Load what the token of this wave needs ahead of the payload loop, its row quantized once to MXFP8, or MXFP4
    with fz_fp4 (1x32 E8M0 scales, bit-identical to quant.per_1x32_mx_quant).

    The wave's token is producer_slot + dispatch_blocks * warp + token_offset (one wave a CTA first), or with few
    tokens (_spread_token) producer_slot + token_offset on every wave of the CTA; lane j < fz_k holds the token's
    route j: its expert, the destination's remote pointers and its weight. ``send``: the lane is the token's first
    route to its destination, which sends the row to the destination's token-row region.
    Straight-line (no device branches) so it can run ahead of the payload loop; the token is clamped so waves
    without one read valid memory. ``uniform``: the table and remote pointers move to SGPRs, so their buffer stores
    need no waterfall loop. ``peer_off`` (mori prod_ptr): {region: byte offset in the small window}; lane p < npes
    loads peer p's window base from the dispatch table (PEER_BASE_SLOTS) and a route's remote pointers are its
    destination's base (lane permute) plus the offsets, one load level instead of two.
    ``uniform_tok`` (mori prod_early): the wave index through readfirstlane, so the token row's buffer resource
    is scalar (no waterfall loop around each row load).
    """
    assert fz_k <= 64, "one lane a route"
    tables, dp = _dispatch_tables(addr_disp, uniform)
    in_idx = ptr_buf_tensor(addr_in_idx, fx.Int32)
    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    if const_expr(uniform_tok):
        warp = fx.Int32(fx.rocdl.readfirstlane(T.i32, warp))
    spread = _spread_token(i32_cur_tok, dispatch_blocks, spread_max)
    if const_expr(qsplit_waves):
        # prod_early bit 4: every wave of the producer takes the CTA's token (the launch has at most
        # dispatch_blocks tokens a rank).
        spread = fx.Int32(1) == fx.Int32(1)
    token = spread.select(
        producer_slot, producer_slot + fx.Int32(dispatch_blocks) * warp
    ) + fx.Int32(token_offset)
    source_token = (token < i32_cur_tok).select(token, fx.Int32(0))
    raw = None
    chunk_ids = chunk_ok = None
    if const_expr(qsplit_waves):
        # prod_early bit 4: wave w loads and quantizes chunks w, w + num_waves, ... of the row (a clamped duplicate
        # where past the row) and sends them to every destination.
        n_chunks = fz_dim // 1024
        chunk_ids, chunk_ok = [], []
        for i in range_constexpr(ceildiv(n_chunks, qsplit_waves)):
            cid = warp + fx.Int32(i * qsplit_waves)
            ok = cid < fx.Int32(n_chunks)
            chunk_ok.append(ok)
            chunk_ids.append(ok.select(cid, warp))
        row_rsrc = AddrBuffer(
            addr_in_tok + fx.Int64(source_token) * fx.Int64(2 * fz_dim)
        )
        raw = [
            load_at(
                row_rsrc,
                lane * fx.Int32(8) + cid * fx.Int32(512) + fx.Int32(h * 4),
                fx.Int32,
                4,
            )
            for cid in chunk_ids
            for h in range(2)
        ]
        token_regions = (dp(DispatchSlot.TOKEN_ROWS), dp(DispatchSlot.TOKEN_SCALES))
    if const_expr(uniform_tok and not qsplit_waves):
        # The row's loads go out first (they need only the token index), ahead of the routes' loads.
        row_rsrc = AddrBuffer(
            addr_in_tok + fx.Int64(source_token) * fx.Int64(2 * fz_dim)
        )
        raw = _row_loads(row_rsrc, lane, fz_dim // 1024)
        token_regions = (dp(DispatchSlot.TOKEN_ROWS), dp(DispatchSlot.TOKEN_SCALES))
    route = source_token * fx.Int32(fz_k) + (lane < fx.Int32(fz_k)).select(
        lane, fx.Int32(0)
    )
    global_expert = in_idx[route]
    valid_expert = (
        (lane < fx.Int32(fz_k))
        & (global_expert >= fx.Int32(0))
        & (global_expert < fx.Int32(fz_total_experts))
    )
    destination = valid_expert.select(global_expert, fx.Int32(0)) // fx.Int32(fz_epr)
    peer_base = None
    if const_expr(peer_off is not None):
        slot = fx.Int32(PEER_BASE_SLOTS[0])
        for p in range_constexpr(1, len(PEER_BASE_SLOTS)):
            slot = (lane == fx.Int32(p)).select(fx.Int32(PEER_BASE_SLOTS[p]), slot)
        peer_base = ptr_buf_tensor(addr_disp, fx.Int64)[slot]
        src = destination * fx.Int32(4)
        lo = fx.Uint32(
            fx.rocdl.ds_bpermute(T.i32, src, fx.Uint32(fx.Uint64(peer_base)))
        )
        hi = fx.Uint32(
            fx.rocdl.ds_bpermute(T.i32, src, fx.Uint32(fx.Uint64(peer_base) >> 32))
        )
        dest_base = fx.Int64((fx.Uint64(hi) << 32) | fx.Uint64(lo))
        remote = {
            name: dest_base + fx.Int64(peer_off[name])
            for name in ("rx", "sc", "wts", "sm", "running")
        }
    else:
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
    assert fz_dim % 1024 == 0, "rows must be whole 1024-value wave chunks"
    if const_expr(not uniform_tok and not qsplit_waves):
        row_rsrc = AddrBuffer(
            addr_in_tok + fx.Int64(source_token) * fx.Int64(2 * fz_dim)
        )
    row_values, scale = _quantize_row_mx(
        row_rsrc,
        lane,
        fz_dim // 1024,
        fz_scale_n_i32,
        fz_fp4,
        raw=raw,
        chunk_ids=chunk_ids,
    )
    out = {
        "tables": tables,
        "global_expert": global_expert,
        "valid_expert": valid_expert,
        "send": send.select(fx.Int32(1), fx.Int32(0)),
        "remote": remote,
        "row_values": row_values,
        "scale": scale,
        "weight": load_at(AddrBuffer(addr_in_wts), route, fx.Float32, 1),
    }
    if const_expr(uniform_tok or qsplit_waves):
        out["token_rows"], out["token_scales"] = token_regions
    if const_expr(qsplit_waves):
        out["chunk_ids"], out["chunk_ok"] = chunk_ids, chunk_ok
    else:
        out["token_rows"] = dp(DispatchSlot.TOKEN_ROWS)
        out["token_scales"] = dp(DispatchSlot.TOKEN_SCALES)
    if const_expr(peer_off is not None):
        out["peer"] = peer_base
    return out


# fmt: off
@flyc.jit
def _send_token_rows(rpf, source_token, lane, spread, warp_u, *, num_waves, fz_k, fz_mtpr, rank, fz_nbytes,
    fz_scale_n_i32, fz_enable_scales, store_cm=0, phase=0, fs=0, tail_own=None):
    """Store a prefetched token's row (and scales) once to each of its destinations.

    mori front_split ``fs`` > 0: ``phase`` 1 stores the row's 1024-value chunks 0..fs-1 and the scales, phase 2 the
    chunks fs.. (0: all). ``tail_own`` (mori sdma_tail, phase 1): this rank's row base; chunks fs.. also go to the
    own row, which the copy engine sends."""
    assert phase in (0, 1, 2) and (phase == 0) == (fs == 0)
    n_rows = len(rpf["row_values"])

    def _chunk_in_phase(chunk):
        # A (wave-uniform) chunk index's phase test; True without the split.
        if const_expr(phase == 1):
            return chunk < fx.Int32(fs)
        if const_expr(phase == 2):
            return chunk >= fx.Int32(fs)
        return fx.Int32(1) == fx.Int32(1)

    # The token row goes once to each destination, into its token-row region; its place does not depend
    # on the expert offsets, so it is sent before the counter atomics and overlaps their round trip.
    token_row = fx.Int64(rank * fx.Int32(fz_mtpr) + source_token)
    # A lane's payload words per 1024-value chunk (FP8: 4, FP4: 2).
    lane_i32 = len(rpf["row_values"][0])
    for j in range_constexpr(fz_k):
        # Raw v_readlane (scalar result, a uniform branch), as _readlane_i64.
        send_j = fx.Int32(fx.rocdl.readlane(T.i32, rpf["send"], j)) != fx.Int32(0)
        if const_expr("chunk_ids" in rpf):
            # prod_early bit 4: this wave's chunks of the row (and their scale words) to every destination.
            if send_j:
                destination_row = ptr_buf_tensor(
                    _readlane_i64(rpf["remote"]["rx"], j) + rpf["token_rows"] + token_row * fx.Int64(fz_nbytes),
                    fx.Int32, unit_elems=lane_i32)
                for i in range_constexpr(len(rpf["row_values"])):
                    if rpf["chunk_ok"][i] & _chunk_in_phase(rpf["chunk_ids"][i]):
                        buf_copy_store(destination_row, lane + rpf["chunk_ids"][i] * fx.Int32(64), rpf["row_values"][i],
                            fx.Int32, unit_elems=lane_i32, cache_modifier=store_cm)
                if const_expr(fz_enable_scales and phase != 2):
                    mine = (lane >> fx.Int32(3)) == rpf["chunk_ids"][0]
                    for i in range_constexpr(1, len(rpf["chunk_ids"])):
                        mine = mine | (rpf["chunk_ok"][i] & ((lane >> fx.Int32(3)) == rpf["chunk_ids"][i]))
                    if mine & (lane < fx.Int32(fz_scale_n_i32)):
                        buf_copy_store(ptr_buf_tensor(_readlane_i64(rpf["remote"]["sc"], j) + rpf["token_scales"]
                            + token_row * fx.Int64(fz_scale_n_i32 * 4), fx.Int32), lane, rpf["scale"],
                            cache_modifier=store_cm)
        if const_expr("chunk_ids" not in rpf):
            if send_j & (~spread | (warp_u == fx.Int32(j % num_waves))):
                destination_row = ptr_buf_tensor(
                    _readlane_i64(rpf["remote"]["rx"], j) + rpf["token_rows"] + token_row * fx.Int64(fz_nbytes),
                    fx.Int32, unit_elems=lane_i32)
                for i in range_constexpr(n_rows):
                    if const_expr(phase == 0 or (i < fs) == (phase == 1)):
                        buf_copy_store(destination_row, lane + fx.Int32(i * 64), rpf["row_values"][i], fx.Int32,
                            unit_elems=lane_i32, cache_modifier=store_cm)
                if const_expr(fz_enable_scales and phase != 2):
                    if lane < fx.Int32(fz_scale_n_i32):
                        if const_expr(store_cm):
                            # mori coh >= 1: written through.
                            buf_copy_store(ptr_buf_tensor(_readlane_i64(rpf["remote"]["sc"], j) + rpf["token_scales"]
                                + token_row * fx.Int64(fz_scale_n_i32 * 4), fx.Int32), lane, rpf["scale"],
                                cache_modifier=store_cm)
                        else:
                            ptr_buf_tensor(_readlane_i64(rpf["remote"]["sc"], j) + rpf["token_scales"]
                                + token_row * fx.Int64(fz_scale_n_i32 * 4), fx.Int32)[lane] = rpf["scale"]
    if const_expr(tail_own is not None):
        # sdma_tail: the phase-2 chunks to the own row.
        own_row = ptr_buf_tensor(tail_own + rpf["token_rows"] + token_row * fx.Int64(fz_nbytes), fx.Int32,
            unit_elems=lane_i32)
        if const_expr("chunk_ids" in rpf):
            for i in range_constexpr(n_rows):
                if rpf["chunk_ok"][i] & (rpf["chunk_ids"][i] >= fx.Int32(fs)):
                    buf_copy_store(own_row, lane + rpf["chunk_ids"][i] * fx.Int32(64), rpf["row_values"][i],
                        fx.Int32, unit_elems=lane_i32, cache_modifier=store_cm)
        if const_expr("chunk_ids" not in rpf):
            if ~spread | (warp_u == fx.Int32(0)):
                for i in range_constexpr(fs, n_rows):
                    buf_copy_store(own_row, lane + fx.Int32(i * 64), rpf["row_values"][i], fx.Int32,
                        unit_elems=lane_i32, cache_modifier=store_cm)
# fmt: on


@flyc.jit
def _wait_fs_tagged(addr_i64, expected, s_min):
    """mori sdma_tail: spin until a source flag is ``expected`` or a phase-1 flag (expected - _FS_FLAG_OFF - S) of a
    source with S >= ``s_min`` (a smaller S has not sent the chunks this rank's GEMM1 reads ungated).
    """
    cur = fx.Int32(comm_ops.load_i32_acquire(addr_i64))
    d = fx.Int32(expected) - cur
    while (d != fx.Int32(0)) & (
        (d < fx.Int32(_FS_FLAG_OFF + s_min)) | (d > fx.Int32(_FS_FLAG_OFF + _FS_CHUNKS))
    ):
        cur = fx.Int32(comm_ops.load_i32_acquire(addr_i64))
        d = fx.Int32(expected) - cur
    return cur


@flyc.jit
def _wait_i32_either(addr_i64, a, b):
    """mori front_split: spin until an i32 flag equals ``a`` or ``b``."""
    cur = fx.Int32(comm_ops.load_i32_acquire(addr_i64))
    while (cur != fx.Int32(a)) & (cur != fx.Int32(b)):
        cur = fx.Int32(comm_ops.load_i32_acquire(addr_i64))
    return cur


@flyc.jit
def _fs_wait_final(addr_lane, expected, npes):
    """mori front_split: lane p < npes polls source p's flag (``addr_lane``) until each one equals ``expected``.
    Returns 1 (it waited)."""
    cur = fx.Int32(comm_ops.load_i32_acquire(addr_lane))
    while _fs_count(cur, expected, npes) != fx.Int32(npes):
        fx.rocdl.s_sleep(1)
        cur = fx.Int32(comm_ops.load_i32_acquire(addr_lane))
    return fx.Int32(1)


def _fs_count(cur, expected, npes):
    n = fx.Int32(0)
    for p in range_constexpr(npes):
        n = n + (
            fx.Int32(fx.rocdl.readlane(T.i32, cur, p)) == fx.Int32(expected)
        ).select(fx.Int32(1), fx.Int32(0))
    return n


# mori front_split: the phase-1 source-flag value is expected - _FS_FLAG_OFF. direct_done's partial sums stay within
# _DIRECT_DONE_INC / 8 of expected (at most 8 direct producers), so they never equal it.
_FS_FLAG_OFF = 32
# mori front_split: the rank-local producer barrier, i32 words at these offsets into the plan-record buffer (dispatch
# table word SH_SYNC; past XCD 0's routed-only record and the shared mode's sync words): the arrival count (the last
# producer zeroes it) and the go word (expected * 2 + parity of the launch that passed).
FS_SYNC_CNT = 512
FS_SYNC_GO = 640
# mori front_split = chunks | _FS_NOWAIT: the phase-1 chunks; with _FS_NOWAIT a producer starts its phase 2 when it
# has arrived, without waiting for the last one (whose phase-1 flag then follows the others' phase-2 rows).
_FS_CHUNKS = 15
_FS_NOWAIT = 16


# fmt: off
@flyc.jit
def _front_split_phase2(rpf, lane, warp, warp_u, spread, *, num_waves, fz_npes, fz_k, fz_mtpr, rank, fz_nbytes,
    fz_scale_n_i32, fz_enable_scales, i32_cur_tok, dispatch_blocks, producer_slot, parity, expected, direct_done,
    store_cm, lean_done, p_source_done, front_split, fs_sync, stamp, tail=None):
# fmt: on
    """mori front_split: drain phase 1, meet the rank's other producers, flag it (the last one), then send phase 2.
    ``tail`` (mori sdma_tail): (posted, gate(tag)); the phase-1 flag carries S (expected - _FS_FLAG_OFF - S); when
    posted the last one opens the gate after its flags and nobody sends phase 2 (the copy engine does)."""
    fs_off = _FS_FLAG_OFF + (front_split & _FS_CHUNKS if tail is not None else 0)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if const_expr(stamp is not None):
        stamp(ST["fs1"])
    sync_t = ptr_buf_tensor(fs_sync, fx.Int32)
    tag = expected * fx.Int32(2) + parity
    # The flag goes only where no direct_done producer adds shares to it (never in a bucket of more tokens).
    active = (i32_cur_tok < fx.Int32(dispatch_blocks)).select(i32_cur_tok, fx.Int32(dispatch_blocks))
    flagged = active > fx.Int32(direct_done)
    has_token = producer_slot < i32_cur_tok
    if warp == fx.Int32(0):
        arrived = fx.Int32(-1)
        if lane == fx.Int32(0):
            if const_expr(lean_done is None):
                comm_ops.fence_system_release()
            arrived = fx.Int32(comm_ops.atomic_add_agent(fs_sync + fx.Int64(FS_SYNC_CNT), fx.Int32(1)))
        arrived = fx.Int32(fx.rocdl.readlane(T.i32, arrived, 0))
        if arrived == fx.Int32(dispatch_blocks - 1):
            # Every producer drained its phase 1 before its arrival.
            if flagged & (lane < fx.Int32(fz_npes)):
                done_index = parity * fx.Int32(fz_npes) + rank
                if const_expr(lean_done is not None):
                    comm_ops.store_i32_global_system_monotonic(lean_done + fx.Int64(done_index) * fx.Int64(4),
                        expected - fx.Int32(fs_off))
                else:
                    comm_ops.fence_agent_acquire()
                    remote_done = load_at(AddrBuffer(p_source_done), lane, fx.Int64, 1)
                    comm_ops.store_i32_system(remote_done, done_index, expected - fx.Int32(fs_off))
            if const_expr(tail is not None):
                if tail[0]:
                    # The phase-1 flags land before the engine's final ones.
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    if lane == fx.Int32(0):
                        tail[1](tag)
            if lane == fx.Int32(0):
                buf_copy_store(sync_t, fx.Int32(FS_SYNC_CNT // 4), fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(sync_t, fx.Int32(FS_SYNC_GO // 4), tag, cache_modifier=_SC0_SC1_CACHE)
        else:
            if const_expr(not front_split & _FS_NOWAIT):
                fs_wait = has_token & (lane == fx.Int32(0))
                if const_expr(tail is not None):
                    fs_wait = fs_wait & ~tail[0]
                if fs_wait:
                    go_addr = fs_sync + fx.Int64(FS_SYNC_GO)
                    seen = fx.Int32(comm_ops.load_i32_global_agent(go_addr))
                    while seen != tag:
                        fx.rocdl.s_sleep(1)
                        seen = fx.Int32(comm_ops.load_i32_global_agent(go_addr))
    fx.barrier()
    if const_expr(stamp is not None):
        stamp(ST["fs2"])
    token = spread.select(producer_slot, producer_slot + fx.Int32(dispatch_blocks) * warp)
    fs_send = token < i32_cur_tok
    if const_expr(tail is not None):
        fs_send = fs_send & ~tail[0]
    if fs_send:
        _send_token_rows(rpf, token, lane, spread, warp_u, num_waves=num_waves, fz_k=fz_k, fz_mtpr=fz_mtpr,
            rank=rank, fz_nbytes=fz_nbytes, fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales,
            store_cm=store_cm, phase=2, fs=front_split & _FS_CHUNKS)


# fmt: off
@flyc.jit
def emit_direct_fixed_slot_payload(
    *, num_waves, fz_npes, fz_epr, fz_k, fz_cap, fz_mtpr, rank, fz_nbytes, fz_scale_n_i32, fz_enable_scales,
    i32_cur_tok, dispatch_blocks, producer_slot, parity, expected, prefetched, route_rounds, prefetch_args,
    direct_done=0, running_half=None, send_cnt=None, done_word=None, cnt_first=False, store_cm=0, lean=False,
    stamp=None, front_split=0, fs_sync=None, tail=None, merge=None,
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
    The first route of an expert past them adds _LOCAL_COUNT_MARK to the rank's producer count.
    ``cnt_first`` (send_cnt): a token's routes count and publish before its rows are sent, so the local counter's
    result does not wait behind the remote row stores.
    ``lean`` (mori prod_lean, store_cm != 0): every store to a destination is written through and drained before the
    source flag, so the flag needs no release fence; the destinations' flag pointers load before the drain.
    ``stamp`` (mori stamps): stamp(word) of thread 0 after the first token's rows, its slots, and the flag.
    ``front_split`` S > 0 (mori; ``fs_sync``: the rank-local barrier words FS_SYNC_CNT / FS_SYNC_GO): phase 1 sends
    the rows' 1024-value chunks 0..S-1 with every scale, count and slot; the producers drain and meet, and the last
    one stores expected - _FS_FLAG_OFF into every destination's source flag (counts final, phase-1 bytes landed);
    then phase 2 sends chunks S.., and the source flag ends at expected as without the split. One token a wave
    (route_rounds 1). ``tail`` (mori sdma_tail, with front_split): {"own": this rank's row base, "gate": gate(tag),
    "err": the decode error word}: the producers also store chunks S.. to the own rows; a launch that flags phase 1
    with no error bit set opens the gate of its parked tail puts instead of sending phase 2, and publishes only its
    own final flag (the copy engine stores the peers').
    ``merge`` (mori ret_merge: (R, the rank-local per-token skip words)): each route's srcmap word carries its
    return-merge field (_merge_field) and the token's skip word the slots of its units' other members.
    """
    assert not lean or (store_cm and send_cnt is None), "prod_lean: written-through stores, global counts"
    assert not front_split or (route_rounds == 1 and not cnt_first and send_cnt is None and fs_sync is not None)
    fs_rows = {"phase": 1, "fs": front_split & _FS_CHUNKS} if front_split else {}
    tail_posted = None
    if const_expr(tail is not None):
        fs_rows["tail_own"] = tail["own"]
        tail_ok = fx.Int32(comm_ops.load_i32_global_system(tail["err"])) == fx.Int32(0)
    # prefetch_direct_fixed_slot_token loaded this wave's first len(prefetched) tokens ahead of the loop.
    p_source_done = prefetched[0]["tables"]["source_done"]
    a_producer_done = prefetched[0]["tables"]["producer_done"]

    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)

    # A wave owns tokens (see prefetch_direct_fixed_slot_token) in route_rounds rounds; each round is a loop of at
    # most one trip, and rounds past the prefetched ones load their token in the loop.
    # Few tokens (_spread_token): every wave of the producer takes its token and sends, counts and publishes
    # the routes of its own top-k slots (slot j: wave j % num_waves).
    spread = _spread_token(i32_cur_tok, dispatch_blocks, prefetch_args.get("spread_max", 0))
    if const_expr(prefetch_args.get("qsplit_waves", 0)):
        # prod_early bit 4 (every wave on the CTA's token): a launch of more tokens than producers is outside its
        # contract (the kernel of a bucket of at most dispatch_blocks tokens).
        spread = fx.Int32(1) == fx.Int32(1)
        if i32_cur_tok > fx.Int32(dispatch_blocks):
            comm_ops._device_trap()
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
    for rr in range_constexpr(route_rounds):
        token = spread.select(producer_slot, producer_slot + fx.Int32(dispatch_blocks) * warp) + fx.Int32(
            rr * dispatch_blocks * num_waves)
        for source_token in range(token, i32_cur_tok, fx.Int32(fz_mtpr)):
            if const_expr(rr < len(prefetched)):
                rpf = prefetched[rr]
            else:
                rpf = prefetch_direct_fixed_slot_token(**prefetch_args, token_offset=rr * dispatch_blocks * num_waves)
            # cnt_first: the routes' counts and slots go ahead of the token's rows.
            if const_expr(not cnt_first):
                _send_token_rows(rpf, source_token, lane, spread, warp_u, num_waves=num_waves, fz_k=fz_k, fz_mtpr=fz_mtpr,
                    rank=rank, fz_nbytes=fz_nbytes, fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales,
                    store_cm=store_cm, **fs_rows)
                if const_expr(stamp is not None and rr == 0):
                    stamp(ST["prow"])
            # Lane j counts and publishes route j.
            valid_expert = rpf["valid_expert"]
            safe_expert = valid_expert.select(rpf["global_expert"], fx.Int32(0))
            destination = safe_expert // fx.Int32(fz_epr)
            local_expert = safe_expert - destination * fx.Int32(fz_epr)
            running_slot = local_expert
            if const_expr(local_counts):
                running_slot = local_expert * fx.Int32(fz_npes) + rank
            if const_expr(running_half is not None):
                running_slot = running_slot + running_half * fx.Int32(half_counts)
            expert_offset = fx.Int32(0)
            if const_expr(local_counts):
                if valid_expert & own_lane:
                    expert_offset = fx.Int32(
                        comm_ops.atomic_add_agent(send_cnt + fx.Int64(safe_expert) * fx.Int64(4), fx.Int32(1)))
                    if route_counts | (expert_offset < fx.Int32(_LOCAL_COUNT_ROUTE_ADDS)):
                        comm_ops.atomic_add_system(
                            rpf["remote"]["running"] + fx.Int64(running_slot) * fx.Int64(4), fx.Int32(1))
                    if expert_offset == fx.Int32(_LOCAL_COUNT_ROUTE_ADDS):
                        # The first route past them marks the rank (the high half of its producer count): its
                        # last producer has counts to add.
                        comm_ops.atomic_add_agent(a_producer_done, fx.Int32(_LOCAL_COUNT_MARK))
            else:
                if valid_expert & own_lane:
                    expert_offset = fx.Int32(
                        comm_ops.atomic_add_system(
                            rpf["remote"]["running"] + fx.Int64(running_slot) * fx.Int64(4), fx.Int32(1)
                        )
                    )
            meta_row = local_expert * fx.Int32(fz_cap) + expert_offset
            slot_cap = fz_cap
            if const_expr(local_counts):
                meta_row = meta_row + rank * fx.Int32(fz_mtpr)
                slot_cap = fz_mtpr
            if const_expr(running_half is not None):
                meta_row = meta_row + running_half * fx.Int32(fz_epr * fz_cap)
            mg_field = None
            if const_expr(merge is not None):
                mg_field, mg_away = _merge_field(valid_expert, rpf["global_expert"], lane, fz_k, fz_epr, rank, merge[0])
                mg_skip = fx.Int32(fx.Int64(rocdl.ballot(T.i64, mg_away)) & fx.Int64(0xFF))
                if lane == fx.Int32(0):
                    comm_ops.store_i32_global_system_monotonic(merge[1] + fx.Int64(source_token) * fx.Int64(4), mg_skip)
            if valid_expert & own_lane & (expert_offset < fx.Int32(slot_cap)):
                weight_bits = fx.Vector.from_elements([rpf["weight"]], fx.Float32).bitcast(fx.Int32)[0]
                source_encoding = (rank * fx.Int32(fz_mtpr) + source_token) | (lane << fx.Int32(24))
                if const_expr(mg_field is not None):
                    source_encoding = source_encoding | (mg_field << fx.Int32(27))
                if const_expr(store_cm):
                    # mori coh >= 1: system monotonic stores (sc0 sc1, written through).
                    comm_ops.store_i32_global_system_monotonic(
                        rpf["remote"]["wts"] + fx.Int64(meta_row) * fx.Int64(4), weight_bits)
                    comm_ops.store_i32_global_system_monotonic(
                        rpf["remote"]["sm"] + fx.Int64(meta_row) * fx.Int64(4), source_encoding)
                else:
                    comm_ops.store_i32_global(rpf["remote"]["wts"] + fx.Int64(meta_row) * fx.Int64(4), weight_bits)
                    comm_ops.store_i32_global(rpf["remote"]["sm"] + fx.Int64(meta_row) * fx.Int64(4), source_encoding)
            if const_expr(stamp is not None and rr == 0):
                stamp(ST["pslot"])
            if const_expr(cnt_first):
                _send_token_rows(rpf, source_token, lane, spread, warp_u, num_waves=num_waves, fz_k=fz_k, fz_mtpr=fz_mtpr,
                    rank=rank, fz_nbytes=fz_nbytes, fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales,
                    store_cm=store_cm)
    lean_done = None
    if const_expr(lean):
        # The destinations' flag pointers load with the drain (prod_ptr: lane p holds peer p's window base).
        if const_expr("peer" in prefetched[0]):
            lean_done = prefetched[0]["peer"] + fx.Int64(prefetch_args["peer_off"]["source_done"])
        else:
            lean_done = ptr_buf_tensor(p_source_done, fx.Int64)[(lane < fx.Int32(fz_npes)).select(lane, fx.Int32(0))]
    if const_expr(tail is not None):
        # As the posters' (a launch that flags phase 1, no error bit).
        tail_act = (i32_cur_tok < fx.Int32(dispatch_blocks)).select(i32_cur_tok, fx.Int32(dispatch_blocks))
        tail_posted = (tail_act > fx.Int32(direct_done)) & (fx.Int32(fx.rocdl.readfirstlane(T.i32, tail_ok.select(
            fx.Int32(1), fx.Int32(0)))) != fx.Int32(0))
    if const_expr(front_split):
        _front_split_phase2(prefetched[0], lane, warp, warp_u, spread, num_waves=num_waves, fz_npes=fz_npes, fz_k=fz_k,
            fz_mtpr=fz_mtpr, rank=rank, fz_nbytes=fz_nbytes, fz_scale_n_i32=fz_scale_n_i32,
            fz_enable_scales=fz_enable_scales, i32_cur_tok=i32_cur_tok, dispatch_blocks=dispatch_blocks,
            producer_slot=producer_slot, parity=parity, expected=expected, direct_done=direct_done, store_cm=store_cm,
            lean_done=lean_done, p_source_done=p_source_done, front_split=front_split, fs_sync=fs_sync, stamp=stamp,
            tail=(tail_posted, tail["gate"]) if const_expr(tail is not None) else None)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if const_expr(stamp is not None):
        stamp(ST["pdrn"])
    # direct_done: producers 0..active-1 carry every route; when there are few of them, each adds its share of
    # the source flag (active - 1 ones and a remainder, all positive, summing to _DIRECT_DONE_INC) to every
    # destination right after its drain.
    publish_last = warp == fx.Int32(0)
    if const_expr(direct_done):
        # A token on each producer's wave 0 first.
        active = (i32_cur_tok < fx.Int32(dispatch_blocks)).select(i32_cur_tok, fx.Int32(dispatch_blocks))
        active = (active > fx.Int32(1)).select(active, fx.Int32(1))
        direct = active <= fx.Int32(direct_done)
        if direct:
            if warp == fx.Int32(0):
                if producer_slot < active:
                    if lane < fx.Int32(fz_npes):
                        if const_expr(not lean):
                            comm_ops.fence_system_release()
                        share = (producer_slot == fx.Int32(0)).select(
                            fx.Int32(_DIRECT_DONE_INC + 1) - active, fx.Int32(1))
                        remote_done = lean_done if const_expr(lean) else ptr_buf_tensor(p_source_done, fx.Int64)[lane]
                        done_index = parity * fx.Int32(fz_npes) + rank
                        comm_ops.atomic_add_system(remote_done + fx.Int64(done_index) * fx.Int64(4), share)
                    if const_expr(stamp is not None):
                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        stamp(ST["pflag"])
        publish_last = publish_last & ~direct
    # The last producer publishes; one lane per destination, so the remote release stores overlap.
    if const_expr(local_counts):
        # Every wave of the last producer takes part: wave 0 shares its place among the producers through LDS.
        # The place comes with the marks of the producers before it (each drained its routes before its place).
        place = fx.Int32(-1)
        if publish_last & (lane == fx.Int32(0)):
            comm_ops.fence_system_release()
            place = fx.Int32(comm_ops.atomic_add_agent(a_producer_done, fx.Int32(1)))
        if tid == fx.Int32(0):
            fx.ptr_store(place, done_word)
        fx.barrier()
        place = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(done_word).ir_value()))
        last = (place & fx.Int32(_LOCAL_COUNT_MARK - 1)) == fx.Int32(dispatch_blocks - 1)
        rest = place >> fx.Int32(16)
        if last & (rest != fx.Int32(0)):
            # Every producer's routes are counted (their atomics returned before its place): the rest of this
            # rank's count of each expert goes to its destination. The counts are read past the caches, as the
            # counters are zeroed.
            experts = fz_npes * fz_epr
            p_running = prefetched[0]["tables"]["running"]
            threads = num_waves * 64
            for i in range_constexpr((experts + threads - 1) // threads):
                expert = tid + fx.Int32(i * threads)
                in_range = expert < fx.Int32(experts)
                safe = in_range.select(expert, fx.Int32(0))
                count = buf_copy_load(ptr_buf_tensor(send_cnt, fx.Int32), safe, cache_modifier=_SC0_SC1_CACHE)
                # The routes counted their first _LOCAL_COUNT_ROUTE_ADDS themselves.
                count = count - fx.Int32(_LOCAL_COUNT_ROUTE_ADDS)
                destination = safe // fx.Int32(fz_epr)
                slot = (safe - destination * fx.Int32(fz_epr)) * fx.Int32(fz_npes) + rank
                slot = slot + running_half * fx.Int32(half_counts)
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
                if const_expr(lean):
                    # The other producers drained their written-through stores before their count.
                    if _pub_lane(lane, fz_npes, rank, tail_posted):
                        done_index = parity * fx.Int32(fz_npes) + rank
                        comm_ops.store_i32_global_system_monotonic(
                            lean_done + fx.Int64(done_index) * fx.Int64(4), expected)
                else:
                    comm_ops.fence_agent_acquire()
                    if _pub_lane(lane, fz_npes, rank, tail_posted):
                        remote_done = load_at(AddrBuffer(p_source_done), lane, fx.Int64, 1)
                        done_index = parity * fx.Int32(fz_npes) + rank
                        comm_ops.store_i32_system(remote_done, done_index, expected)
                if const_expr(stamp is not None):
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    stamp(ST["pflag"])


def _merge_field(valid, gexp, lane, fz_k, fz_epr, rank, R):
    """mori ret_merge: lane k's return-merge field of route k (srcmap bits 27-31) and whether the combine skips
    slot k. A unit = the token's first R routes to one other rank, at least 2, with a unique largest expert (its
    anchor); field = anchor << 4 | (members - 1) << 2 | its place among them (slot order), 0 outside a unit."""
    d = valid.select(gexp // fx.Int32(fz_epr), fx.Int32(-1))
    g = valid.select(gexp, fx.Int32(-1))
    cnt = fx.Int32(0)
    place = fx.Int32(0)
    best = fx.Int32(-1)
    nbest = fx.Int32(0)
    for j in range_constexpr(fz_k):
        dj = fx.Int32(fx.rocdl.readlane(T.i32, d, j))
        gj = fx.Int32(fx.rocdl.readlane(T.i32, g, j))
        same = dj == d
        inm = same & (cnt < fx.Int32(R))
        place = place + (inm & (lane > fx.Int32(j))).select(fx.Int32(1), fx.Int32(0))
        gt = inm & (gj > best)
        nbest = gt.select(fx.Int32(1), nbest + (inm & (gj == best)).select(fx.Int32(1), fx.Int32(0)))
        best = gt.select(gj, best)
        cnt = cnt + same.select(fx.Int32(1), fx.Int32(0))
    n = (cnt < fx.Int32(R)).select(cnt, fx.Int32(R))
    unit = valid & (d != rank) & (place < fx.Int32(R)) & (n >= fx.Int32(2)) & (nbest == fx.Int32(1))
    anchor = g == best
    field = anchor.select(fx.Int32(16), fx.Int32(0)) | ((n - fx.Int32(1)) << fx.Int32(2)) | place
    return unit.select(field, fx.Int32(0)), unit & ~anchor


def _pub_lane(lane, npes, rank, tail_posted):
    # Lanes that store the final flag (sdma_tail posted: the own one only; the engine stores the peers').
    pub = lane < fx.Int32(npes)
    if const_expr(tail_posted is not None):
        pub = pub & (~tail_posted | (lane == rank))
    return pub


# local_counts: the routes of a rank to an expert that add to the destination's counter themselves; the last
# producer adds the count of the routes past them (only an expert most of the rank's tokens pick has any).
_LOCAL_COUNT_ROUTE_ADDS = 16
# The step of the marks such routes leave in the rank's producer count.
_LOCAL_COUNT_MARK = 1 << 16


# Per-launch step of the expected source-flag value on a runtime whose buckets use direct_done (npes otherwise).
# direct_done reaches it with up to this many positive adds, so the flag equals the expected value only once all
# of them landed. Every bucket of such a runtime uses direct_done, as the ranks of a launch may run different
# buckets.
_DIRECT_DONE_INC = 64


def _plan_counts(a_running, lane, fz_epr, fz_cap, fz_tile_m, count_cm=0, sources=0, fz_mtpr=0, count_in=None):
    """Per-expert counts (one expert per lane and 64-expert chunk) and their tile scans; the scans carry across
    chunks. ``sources``: the counters are one per expert and source rank (at most fz_mtpr each), and each chunk
    also returns the counts of the sources before each source. ``count_in`` (mori plan_fast, one chunk): the
    lane's count, already read."""
    num_chunks = (fz_epr + 63) // 64
    assert count_in is None or (num_chunks == 1 and not sources)
    chunks = []
    overflow_count = None
    for chunk in range_constexpr(num_chunks):
        last_lane = min(63, fz_epr - chunk * 64 - 1)
        expert = lane + fx.Int32(chunk * 64) if const_expr(chunk > 0) else lane
        valid_expert = lane < fx.Int32(last_lane + 1)
        safe_expert = valid_expert.select(expert, fx.Int32(0))
        before = []
        if const_expr(sources):
            if const_expr(sources % 4 == 0):
                # Four sources a load.
                quads = [
                    fx.Vector(load_at(AddrBuffer(a_running), safe_expert * fx.Int32(sources) + fx.Int32(q * 4),
                        fx.Int32, 4, count_cm))
                    for q in range_constexpr(sources // 4)
                ]
                parts = [quads[src // 4][src % 4] for src in range_constexpr(sources)]
            else:
                parts = [
                    buf_copy_load(ptr_buf_tensor(a_running, fx.Int32),
                        safe_expert * fx.Int32(sources) + fx.Int32(src), cache_modifier=count_cm)
                    for src in range_constexpr(sources)
                ]
            count = fx.Int32(0)
            for part in parts:
                before.append(count)
                count = count + (part < fx.Int32(fz_mtpr)).select(part, fx.Int32(fz_mtpr))
        elif const_expr(count_in is not None):
            count = count_in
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
    running_half=None, stream_w=False, local_counts=False, fz_mtpr=0,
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
    a_source_done = dp(DispatchSlot.COUNT_DONE)

    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    if warp == fx.Int32(0):
        for source in range(lane, fz_npes, 64):
            done_index = parity * fx.Int32(fz_npes) + source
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


def _fc_store_row(acc, out_rsrc, index, shared, err=None):
    """Store one lane's 8 summed F32 values of a token row as BF16 at i32 ``index`` of ``out_rsrc``. ``shared``
    (None without shared_add): the row's shared-expert BF16 values; the BF16-rounded sum is added to them and
    rounded again, the two roundings of ``routed + shared`` on BF16 tensors. ``err`` (mori sdma_tail): the decode
    error word; non-zero stores NaN rows."""
    res = acc.to(fx.BFloat16)
    if const_expr(shared is not None):
        res = (res.to(fx.Float32) + fx.Vector(shared).bitcast(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
    words = res.bitcast(fx.Int32)
    if const_expr(err is not None):
        bad = (err != fx.Int32(0)).select(fx.Int32(0x7FC07FC0), fx.Int32(0))
        words = fx.Vector.from_elements([fx.Int32(words[i]) | bad for i in range(4)], fx.Int32)
    store_at(words.ir_value(), out_rsrc, index, 2)


def make_fused_combine_tail(*, lds_fc_off, reducers, npes, topk, total_experts, experts_per_rank, N_OUT,
    flag_is_value=False, l1_acquire=False, row_format=False, reset_running=0, reset_tok=0, tok_done=False,
    n_blocks=1, bf16_head_tokens=0, fp8_flat=False, shared_add=False, shared_ext=False, hot_reducers=0,
    flag_first=False, poison_cm=0, lean=False, tail_err=False, merge_skip=False):
    """Combine after this WG's P2P scatter: grid ticket, cross-device flag, reduce by the last WGs.

    ``lean`` (mori comb_lean, every store to a peer written through): each WG loads the peers' flag pointers
    before its ticket, and the last WG publishes without system fences (every WG drained its stores before its
    ticket).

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
    ``flag_first`` (double-buffered counters only): the last WG publishes before it zeroes the expert counts; the
    peers' next producers add to the other half, and this half is next used two launches on.
    ``shared_add`` (not with tok_done): ``arg_out`` already holds this rank's shared-expert rows, written by its CTAs
    before their tickets; a reducer loads them with the routes' rows and adds the routed sum (see _fc_store_row).
    ``shared_ext`` (mori split_in bit 8): the fused_combine_tail call's ``shared_rows`` hold them instead (bf16,
    ``arg_out``'s layout, written before the launch, so tok_done may stay).
    ``tail_err`` (mori sdma_tail / dc_err; ``err_word``: the decode words): a reducer loads the error word after the flags
    and stores NaN rows when it is set (a tail wait gave up on some rank).
    ``merge_skip`` (mori ret_merge, BF16 rows; ``skip_word``: the per-token skip words): a slot whose bit is set is
    a merged-away member of a unit (its unit returns at the anchor's slot) and adds nothing.

    Matches ep_combine_intranode(skip_stage1=True, bf16): out[t] = bf16(sum_k f32(inp[t * topk + k])), where an
    invalid (-1) slot ``k`` of ``idx`` contributes zero.
    """
    row_i32 = N_OUT * 2 // 4
    chunks = row_i32 // 256
    assert row_i32 % 256 == 0
    assert flag_is_value or not row_format
    assert not bf16_head_tokens or row_format
    assert not (shared_add and tok_done and not shared_ext), "shared_add needs the reducers to wait for every flag"
    assert not hot_reducers or (row_format and not tok_done)
    assert not merge_skip or not tok_done

    # fmt: off
    @flyc.jit
    def fused_combine_tail(tx_i32: fx.Int32, lane: fx.Int32, wave: fx.Int32, arg_cnt: fx.Int64, arg_flag: fx.Int64,
        arg_xdb: fx.Int64, arg_p2p_xdb: fx.Int64, arg_inp: fx.Int64, arg_out: fx.Int64, arg_trecv: fx.Int64,
        arg_idx: fx.Int64, i32_cur_tok: fx.Int32, i32_grid: fx.Int32, i32_fp8_rows: fx.Int32, arg_running: fx.Int64,
        arg_tok_off: fx.Int64, arg_tok_reset: fx.Int64, arg_xdb_off: fx.Int64, retire=None, stamp=None,
        err_word=None, skip_word=None, shared_rows=None):
    # fmt: on
        # mori stamp(word, value=None): test-only phase stamps (compile kwarg stamps=1), None otherwise.
        ticket_ptr = lds_typed_ptr(fx.Int32(lds_fc_off), T.i32, align=4)
        flag_ptr = lds_typed_ptr(fx.Int32(lds_fc_off + 8), T.i64, align=8)

        def fmt_ptr(peer):
            # One word per peer: its format bit, already shifted to the peer's position.
            return lds_typed_ptr(fx.Int32(lds_fc_off + 16) + peer * fx.Int32(4), T.i32, align=4)

        last = i32_grid - fx.Int32(1)
        lean_remote = None
        if const_expr(lean):
            lean_remote = load_at(AddrBuffer(arg_p2p_xdb), (tx_i32 < fx.Int32(npes)).select(tx_i32, fx.Int32(0)),
                fx.Int64, 1)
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
        if const_expr(stamp is not None):
            stamp(ST["tix"])
            stamp(ST["ticket"], fx.Int32(ticket))

        def reset_counts():
            if const_expr(reset_running > 256):
                for i in range_constexpr((reset_running + 255) // 256):
                    if tx_i32 + fx.Int32(i * 256) < fx.Int32(reset_running):
                        buf_copy_store(ptr_buf_tensor(arg_running, fx.Int32), tx_i32 + fx.Int32(i * 256),
                            fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
            else:
                if tx_i32 < fx.Int32(reset_running):
                    buf_copy_store(ptr_buf_tensor(arg_running, fx.Int32), tx_i32, fx.Int32(0),
                        cache_modifier=_SC0_SC1_CACHE)

        if fx.Int32(ticket) == last:
            if const_expr(reset_running > 0 and not flag_first):
                reset_counts()
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                fx.barrier()
            if tx_i32 < fx.Int32(npes):
                if const_expr(lean):
                    _store_i64_system(fx.Int64(lean_remote) + arg_xdb_off, flag)
                else:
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
                store_at(fx.Int32(0), AddrBuffer(arg_trecv), fx.Int32(0))
            if const_expr(reset_running > 0 and flag_first):
                reset_counts()
            if const_expr(reset_tok > 0):
                tok_reset = ptr_buf_tensor(arg_inp + arg_tok_reset, fx.Int32)
                for i in range_constexpr((reset_tok + 255) // 256):
                    if tx_i32 + fx.Int32(i * 256) < fx.Int32(reset_tok):
                        buf_copy_store(tok_reset, tx_i32 + fx.Int32(i * 256), fx.Int32(0),
                            cache_modifier=_SC0_SC1_CACHE)
            if const_expr(retire is not None):
                retire(tx_i32)
            if const_expr(stamp is not None):
                stamp(ST["pub"])
        nred =(i32_grid < fx.Int32(reducers)).select(i32_grid, fx.Int32(reducers))
        if const_expr(hot_reducers):
            nred_hot = (i32_grid < fx.Int32(hot_reducers)).select(i32_grid, fx.Int32(hot_reducers))
            nred = (i32_fp8_rows != fx.Int32(0)).select(nred_hot, nred)
        first = i32_grid - nred
        if fx.Int32(ticket) >= first:
            # tok_done: each reducer wave waits for its own token below instead.
            if const_expr(not tok_done):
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
            if const_expr(stamp is not None):
                stamp(ST["red"])
            red_err = None
            if const_expr(tail_err):
                # sdma_tail: a sticky error (a tail wait gave up on some rank) turns the rows into NaN.
                red_err = load_at(AddrBuffer(err_word), fx.Int32(DC_W_ERR * 2), fx.Int32, 1, _SC0_SC1_CACHE)
            fp8_peers = fx.Int32(0)
            if const_expr(row_format and not tok_done):
                for peer in range_constexpr(npes):
                    fp8_peers = fp8_peers | fx.Int32(fx.ptr_load(fmt_ptr(fx.Int32(peer)), result_type=T.i32))
            inp_rsrc = AddrBuffer(arg_inp)
            idx_rsrc = AddrBuffer(arg_idx)
            out_rsrc = AddrBuffer(arg_out)
            sh_rsrc = out_rsrc if const_expr(shared_rows is None) else AddrBuffer(shared_rows)
            items = i32_cur_tok * fx.Int32(chunks)
            worker = (fx.Int32(ticket) - first) * fx.Int32(4) + wave
            for item in range(worker, items, nred * fx.Int32(4)):
                tok = item // fx.Int32(chunks)
                col = (item - tok * fx.Int32(chunks)) * fx.Int32(256) + lane * fx.Int32(4)
                src = tok * fx.Int32(topk * row_i32) + col
                # The id and row loads issue together; the row of an invalid (-1) slot is never written this
                # launch, so it is zeroed after the load instead of gating the load on the id.
                eids = [load_at(idx_rsrc, tok * fx.Int32(topk) + fx.Int32(k), fx.Int32, 1) for k in range_constexpr(topk)]
                if const_expr(merge_skip):
                    # written through by this rank's producers before their tickets: read past the caches
                    skip = load_at(AddrBuffer(skip_word), tok, fx.Int32, 1, _SC0_SC1_CACHE)
                # Written through by this rank's CTAs before their tickets (another XCD's, possibly): read past the
                # caches.
                shared = load_at(sh_rsrc, tok * fx.Int32(row_i32) + col, fx.Int32, 4, _SC0_SC1_CACHE) if const_expr(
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
                    if const_expr(l1_acquire):
                        comm_ops.invalidate_l1()
                    else:
                        # mori coh 2: system acquire after the counter wait.
                        comm_ops.fence_system_acquire()
                fp8_tok = fp8_peers
                if const_expr(bf16_head_tokens):
                    # The first tokens' rows are BF16 from every sender.
                    fp8_tok = (tok < fx.Int32(bf16_head_tokens)).select(fx.Int32(0), fp8_peers)
                if fp8_tok == fx.Int32(0):
                    vals = [load_at(inp_rsrc, src + fx.Int32(k * row_i32), fx.Int32, 4, 2) for k in range_constexpr(topk)]
                    acc = Vec.filled(8, 0.0, fx.Float32)
                    for k in range_constexpr(topk):
                        valid = (eids[k] >= fx.Int32(0)) & (eids[k] < fx.Int32(total_experts))
                        if const_expr(merge_skip):
                            valid = valid & (((skip >> fx.Int32(k)) & fx.Int32(1)) == fx.Int32(0))
                        words = fx.Vector(vals[k])
                        words = fx.Vector.from_elements(
                            [valid.select(words[w], fx.Int32(0)) for w in range_constexpr(4)], fx.Int32
                        )
                        acc = acc + words.bitcast(fx.BFloat16).to(fx.Float32)
                    _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared, red_err)
                    if const_expr(bf16_head_tokens):
                        if tok < fx.Int32(bf16_head_tokens):
                            for k in range_constexpr(topk):
                                store_at(Vec.filled(4, _ROW_POISON, fx.Int32), inp_rsrc,
                                    src + fx.Int32(k * row_i32), cache_modifier=poison_cm)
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
                    _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared, red_err)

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
    # 384 + R (0 <= R <= 64) experts over EP8 / EP4 / EP2, plus the EP8 / 16-expert draft layout and the
    # EP4 / 32-expert MiniMax-M3.1 layout.
    family = npes in (8, 4, 2) and 0 <= npes * experts_per_rank - 384 <= 64
    return (family or (npes, experts_per_rank) in ((8, 16), (4, 32))) and cap == required_cap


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
    a_dtype: str = "fp8", act: str = "silu", v41_shared: int = 0, v41_shared_tile: tuple = (32, 128, 256), v41_sh_free: int = 2,
    v41_sh_ring: tuple = (), sh_qgroup: int = 32,
    n_major: int = 0, comb_fp8_flat: bool = False,
    local_counts: bool = False, g1_pair: bool = False, g2_wide_fp8: bool = False,
    n_major_halves: bool = False, comb_hot_reducers: int = 0, sh_prod_xcd: bool = False, g2_steal: bool = False,
    comb_flag_first: bool = False, g2_spread: bool = False, prod_cnt_first: bool = False, epi_tight: int = 0, g1_pair_first: bool = False,
    sh_slice_w: int = 0, g1_cache_follow: bool = False,
    swiglu_alpha: float = 1.702, coh: int = 0, w2_args: bool = False, wide_wt: int = -1, stamps: int = 0,
    skew_rows: int = 0, g1_pf: int = 0, g2_pf: int = 0, g1_sk: int = 0, g1_sk_alt: bool = False,
    pair_plan: int = 0, plan_fast: int = 0, prod_lean: bool = False, comb_lean: bool = False, prod_ptr: tuple = (),
    prod_early: int = 0, prod_spread: int = 0, g1_rev: int = 0, w1_touch: int = 0, w2s_touch: int = 0, pg_touch: int = 0, sh_wcm: int = 0,
    g_deal: int = 0, g1_hand: int = 0, front_split: int = 0, sh_rec: bool = False, sdma_tail: int = 0,
    tail_ctl: int = 0, dc_err: bool = False, ret_merge: int = 0, split_in: int = 0, sh_xq_fix: bool = False,
):
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch != "gfx950":
        raise RuntimeError(f"MegaMoE stage1 requires gfx950, got {arch}")
    # mori: coh 0 = aiter's cache scope; 1 = every store into the small window written through; 2 = 1 plus system
    # acquires after the plan and combine waits. w2_args: W2, its scale and the output are launch arguments, not
    # table slots.
    assert coh in (0, 1, 2)
    # mori stamps (test only): see STAMP_VER.
    STAMPS = bool(stamps)
    # mori experiment: skew_rows > 0 sets the n_major skew bit (and so g1_pair) from that many rows of the
    # rank's largest expert instead of _HOT_EXPERT_MIN_ROWS (the cached-weight / FP8-row decisions keep theirs).
    SKEW_ROWS = int(skew_rows)
    assert SKEW_ROWS == 0 or n_major
    # mori fixed per-call costs, coh >= 1 for the lean ones (every store into the window written through):
    # plan_fast bit 0: per XCD one CTA (its first claim is unit 0) waits for the sources and reads the expert counts,
    # the XCD's other CTAs read them from its record; bit 1: no plan CTA flag (finalize) and no GEMM2 wait for it.
    # prod_lean: no release fences before the source flags. comb_lean: none before the combine flags.
    # comb_lean bit 0: the fences; bit 1: the last WG's retire takes the entry's parity / expected words from LDS
    # instead of loading them again past L2 (the kernel ends that much earlier).
    PLAN_FAST, PROD_LEAN, COMB_LEAN = int(plan_fast), bool(prod_lean), int(comb_lean)
    # mori ret_merge R (MM_RET_MERGE): a token's first R BF16 rows to one other rank return as one row (summed in f32
    # in slot order on the expert's rank, rounded once); the merge arena at MERGE_SLOT (merge_layout).
    RM = int(ret_merge)
    assert RM in (0, 2, 3, 4)
    assert not RM or (bf16_rows_always and not tok_done and not g2_epi_lean and int(fuse_topk) <= 8), (
        "ret_merge: BF16 rows, the wide row stores, flag-gated reducers, topk <= 8")
    assert PLAN_FAST in (0, 1, 2, 3) and COMB_LEAN in (0, 1, 2, 3) and (coh or not (PROD_LEAN or COMB_LEAN & 1))
    assert not PLAN_FAST & 1 or (not local_counts and experts_per_rank <= 64)
    # prod_ptr: the producers' remote pointers from the peers' window bases (dispatch table, PEER_BASE_SLOTS) plus
    # the regions' offsets in the window (its value: mori small.peer_offsets; one load level less), and the counter
    # half from the parity word (= epoch & 1).
    PROD_PTR = bool(prod_ptr)
    peer_off = None
    if PROD_PTR:
        assert isinstance(prod_ptr, tuple) and len(prod_ptr) == 6, "prod_ptr: (rows, scales, wts, srcmap, running, done)"
        assert fuse_npes <= len(PEER_BASE_SLOTS) and tok_counters and not local_counts and not sh_prod_xcd
        peer_off = dict(zip(("rx", "sc", "wts", "sm", "running", "source_done"), (int(v) for v in prod_ptr)))
    # mori prod_early: bit 1: the producer CTAs send their tokens before the entry state's loads (epoch,
    # parity, expected: a chain of past-L2 round trips), loading the parity / expected they need themselves, with
    # a scalar token-row resource; bit 2: the entry state's loads issued together (epoch pointer in SGPRs, then
    # parity / expected), so their round trips overlap.
    PROD_EARLY = int(prod_early)
    assert PROD_EARLY in (0, 1, 2, 3, 5, 7)
    # bit 4 (with bit 1): every wave of a producer takes its CTA's token and quantizes and sends its share of the
    # row's chunks (wave w: chunks w, w + num_waves, ...); route j counts on wave j % num_waves. Only for a bucket
    # of at most num_dispatch_cu tokens (a launch of more traps).
    assert not PROD_EARLY & 1 or (PROD_PTR and not local_counts and not sh_prod_xcd)
    # mori prod_spread: a launch of at most this many tokens a rank spreads each token over the waves of its
    # producer CTA (route j's row and count on wave j % num_waves; 0: _SPREAD_MAX_TOKENS), so a route's counter
    # fetch-add returns behind one row of its wave instead of all the token's rows.
    PROD_SPREAD = int(prod_spread)
    assert PROD_SPREAD >= 0
    # mori g1_rev: the first G1_REV claims of an XCD slice take its first-round positions in reverse
    # order. The producers claim last (after their sends), and a producer CTA is the older one of its CU, whose
    # weight stream runs ~1.5x faster than its sibling's: reversed, they take the slice's first m-tiles whole, so
    # those m-tiles' GEMM2 can start a round earlier. (A permutation of the claims: every unit runs as before.)
    G1_REV = int(g1_rev)
    assert G1_REV >= 0
    # mori w1_touch (name _w1t{N}): while wave 0 waits for the plan, the other waves load the first
    # W1_TOUCH & 31 128-K steps of W1 (and their scales) of the CTA's first GEMM1 unit into L2, one dword a 128 B
    # line, so the unit's first steps hit L2. The unit is the claim's position with every local expert one m-tile
    # (no counts needed); a wrong guess only costs the touch's bandwidth. Bit 32: the producer CTAs (which claim
    # after their sends, near the plan) do not touch. With v41_shared a CTA's shared GEMM1 units run first, so it
    # claims (and touches) after them; the shared units use the pool and work word 0, the touch word 1.
    W1_TOUCH, W1_STEPS = int(w1_touch), int(w1_touch) & 31
    assert W1_TOUCH & ~63 == 0 and W1_STEPS <= min(16, model_dim // 128) and (not W1_TOUCH or (W1_STEPS > 0
        and num_waves > 1 and not (n_major or g1_pair or en_order or int(g1_sk) > 1 or sh_slice_w
        or sh_prod_xcd))), "w1_touch: plain m-major claims only"
    # mori pg_touch (name _pgt{N}): while wave 0 waits for the plan, waves 1-3 of the first PG_CTAS
    # claimers of each XCD load one dword every 64 KiB (bit 3: 2 MiB) of weights read later in the call, so their
    # pages' translations (and lines) are warm: bit 0 the shared down weight and its scales, bit 1 the shared
    # gate_up and its scales, bit 2 the routed W2 and its scale. Bit 4: one dword a 128 B line of the shared gate_up
    # and its scales, each XCD a 1/8 share, over its first PG_LCTAS claimers (into the memory-side cache for the
    # shared GEMM1 units). Bits 8-11: PG_CTAS (0: 8); bits 12-17: PG_LCTAS (0: 48).
    PG_TOUCH = int(pg_touch)
    PG_CTAS = (PG_TOUCH >> 8) & 15 or 8
    PG_LCTAS = (PG_TOUCH >> 12) & 63 or 48
    assert PG_TOUCH & ~((1 << 18) - 1) == 0 and (not PG_TOUCH & 19 or v41_shared) and num_waves > 1, "pg_touch"
    # mori sh_wcm (name _swc{N}): the shared GEMM1 / GEMM2 weight loads' cache policy (bits 0-4 / 8-12;
    # 0: the default, as before).
    SH_WCM1, SH_WCM2 = int(sh_wcm) & 31, (int(sh_wcm) >> 8) & 31
    assert not sh_wcm or v41_shared, "sh_wcm: shared mode only"
    # mori sdma_tail S (name _dt{S}): front_split S whose chunks S.. a copy engine sends once the gate opens
    SDMA_TAIL, TAIL_CTL = int(sdma_tail), int(tail_ctl)
    assert not (SDMA_TAIL and int(front_split)), "sdma_tail S is its own front_split"
    # mori dc_err (name _de): a bucket without the tail in a runtime with one also stores NaN rows on the error bit.
    assert not (dc_err and SDMA_TAIL), "dc_err: the buckets without sdma_tail"
    DC_ERR = bool(dc_err) or bool(SDMA_TAIL)
    # mori split_in (name _spi): the split dispatch kernel (dc_kernels) quantized the rows and its copy engines
    # brought every source's rows, scales, ids and weights (split_layout); producer s waits for source s, takes its
    # routes' slots in this rank's counters, writes their srcmap / weights and flags the source; the last CTAs drain
    # this rank's split posts. Bit 2: test clocks (name 2); bit 4: packed rows (name p, SPLIT_POS_SHIFT); bit 8 (name
    # a): the x argument is the caller's shared-expert rows (bf16, the output's layout), which the reducers add to the
    # routed sum as shared_add does (ready at launch, so tok_done stays).
    SPLIT_IN, SPLIT_STAMPS, SPLIT_PACK = bool(split_in), bool(int(split_in) & 2), bool(int(split_in) & 4)
    SPLIT_ADD = bool(int(split_in) & 8)
    assert not SPLIT_IN or (not SDMA_TAIL and not int(front_split) and not v41_shared and not sh_prod_xcd
        and int(num_dispatch_cu) >= int(fuse_npes) and int(fuse_npes) <= 8), "split_in: routed, no tail / front_split"
    # tail_ctl (test, name y{N}): 1 GEMM1 ignores the tail, 2 gates give up at once, 4 counters, 8 gate shut
    assert 0 <= SDMA_TAIL <= _FS_CHUNKS and TAIL_CTL & ~15 == 0 and (not TAIL_CTL or SDMA_TAIL)
    # mori front_split (name _fs{S}): the producers send the rows' 1024-value chunks 0..S-1 (with every
    # scale, count and slot) first, meet at a rank-local barrier and flag the destinations (source flag = expected -
    # _FS_FLAG_OFF), then the chunks S..; the plan waits for that flag, and a GEMM1 unit waits for the final source
    # flags only before its activation loads of K step 8 * S. Routed-only, one token a producer wave.
    FRONT_SPLIT = int(front_split) or SDMA_TAIL
    assert FRONT_SPLIT & ~(_FS_CHUNKS | _FS_NOWAIT) == 0 and (FRONT_SPLIT & _FS_CHUNKS) < model_dim // 1024
    assert (FRONT_SPLIT == 0) == (FRONT_SPLIT & _FS_CHUNKS == 0)
    FS_GATE_STEP = (FRONT_SPLIT & _FS_CHUNKS) * (1024 // 128)
    assert not FRONT_SPLIT or (not local_counts and not prod_cnt_first and (not v41_shared or SDMA_TAIL)
        and not int(g1_sk) > 1
        and not sh_prod_xcd and ceildiv(fuse_mtpr, int(num_dispatch_cu) * int(num_waves)) == 1), \
        "front_split: routed-only, global counters, one token a producer wave"
    assert not FRONT_SPLIT or int(direct_done) <= _FS_FLAG_OFF, "front_split: direct_done sums must stay below the phase-1 flag"
    assert not SDMA_TAIL or int(direct_done) <= DC_DIRECT_MAX, "sdma_tail: direct_done sums must miss the tagged window"
    assert not (FRONT_SPLIT and int(g1_hand)), "front_split and g1_hand are untested together"
    # mori w2s_touch (name _w2s{N}): GEMM2 reads the W2 scales through L2 (default policy; the weights are
    # nt), so a cold call misses them in every K step. While wave 0 waits for the plan, waves 1-3 of the chosen CTAs
    # load one dword of every 128 B line of the W2 scales of their XCD's predicted GEMM2 experts (as w1_touch: every
    # local expert one m-tile). N bit 0: the consumer CTAs, bit 1: the producers (after their sends).
    W2S = int(w2s_touch)
    assert W2S & ~3 == 0 and (not W2S or (num_waves == 4 and (model_dim * inter_dim) % 4096 == 0 and not (
        n_major or g1_pair or en_order or int(g1_sk) > 1 or v41_shared or sh_slice_w or sh_prod_xcd))), (
        "w2s_touch: plain m-major claims only")
    assert not STAMPS or num_cu * grid_mult <= STAMP_MAX_CTAS
    # mori: coh >= 1 wide BF16 (and FP8) scatter store: 0 plain, 1 8 B system stores (slow), 2 (default) 16 B sc0 sc1
    assert wide_wt in (-1, 0, 1, 2)
    wide_mode = (2 if wide_wt < 0 else wide_wt) if coh else 0
    assert coh == 0 or not g2_wide_fp8 or wide_mode, "coh >= 1: the wide FP8 row stores must be written through"
    win_cm = _SC0_SC1_CACHE if coh else 0
    NUM_WAVES = int(num_waves)
    assert NUM_WAVES > 1, "planner needs one communication wave and at least one grouping wave"
    assert not PROD_EARLY & 4 or model_dim // 1024 >= NUM_WAVES, "prod_early bit 4: a 1024-value chunk per wave"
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
    assert v41_shared in (0, 1, 2, 4)
    # mori sh_rec (name _shr): a routed-only variant in a shared-mode runtime keeps its plan_fast records past the
    # shared sync words, as the shared variants do.
    SH_REC = bool(sh_rec) and not v41_shared and bool(PLAN_FAST & 1)
    if v41_shared:
        # mori: the shared expert of MiniMax M3 (swigluoai) and DeepSeek V4 (silu; sh_qgroup 128 for V4 Pro's group-128
        # x and activation quant, name _q128), per-row 1x32 weight scales (shared_expert.py); its x is quantized in the
        # kernel (make_shared_xquant) into the buffer of sh_args[0:2]. K split 4: V4.1 Flash's K-wave gate_up rows.
        assert swiglu_limit > 0 and not tok_done and NUM_WAVES == 4, "v41_shared: clamped act, no tok_done"
        assert act in ("swigluoai", "silu") and sh_qgroup in (32, 128), "v41_shared: act / quant group"
        assert shared_in_layout(fuse_npes, experts_per_rank, model_dim, inter_dim), "v41_shared: tile layout"
    # g1_pair 2: the pair unit only in the kernel with the shared expert.
    g1_pair = bool(v41_shared) if g1_pair == 2 else bool(g1_pair)
    sh_bm, sh_g1_cols, sh_g2_cols = (int(v) for v in v41_shared_tile)
    # 128-row m-tiles: the GEMM1 ring one weight step ahead over three stages, which fits the CTA's LDS.
    sh_ring = (1, 3, 2, 4) if sh_bm == 128 else None
    # mori v41_sh_ring (pf1, nbuf1, pf2, nbuf2): the GEMM1 / GEMM2 rings' weight steps in flight and A stages.
    sh_ring = tuple(int(v) for v in v41_sh_ring) or sh_ring
    sh_n1, sh_n2 = shared_units(model_dim, inter_dim, sh_g1_cols, sh_g2_cols)
    # sh_prod_xcd (v41_shared): the producers are the first-half workgroups of XCDs 1 .. sh_prod_xcds (workgroup b
    # runs on XCD b % 8, CU b // 8 of it), so the other XCDs' CUs, where the shared GEMM1 units run, hold none.
    SH_PROD_XCD = bool(sh_prod_xcd)
    sh_prod_xcds = int(num_dispatch_cu) // (num_cu // 8) if SH_PROD_XCD else 0
    assert not SH_PROD_XCD or (v41_shared and grid_mult == 2 and num_cu % 8 == 0 and 0 < sh_prod_xcds < 8
        and sh_prod_xcds * (num_cu // 8) == int(num_dispatch_cu))
    # mori sh_xq_fix (v41_shared): x's rows by the free CTA's index, no claims (claimed rows: 12-17 us at T 256).
    SH_XQ_FIX = bool(v41_shared) and bool(sh_xq_fix)
    assert not SH_XQ_FIX or (not SH_PROD_XCD and launch_grid_x // 2 > dispatch_blocks + 1)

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
            "small-input stage1 needs an EP8 / EP4 / EP2 fixed-slot layout of 384 + R experts, the EP8 / 16-expert "
            "or the EP4 / 32-expert one"
        )
    fz_total_experts = fz_npes * fz_epr
    # local_counts: see emit_direct_fixed_slot_payload's send_cnt. An expert's slots are then grouped by source rank.
    LOCAL_COUNTS = bool(local_counts)
    assert not LOCAL_COUNTS or (tok_counters and fz_cap == fz_npes * fz_mtpr)
    # prod_cnt_first (FusedStage1Knobs): see emit_direct_fixed_slot_payload's cnt_first.
    PROD_CNT_FIRST = bool(prod_cnt_first) and LOCAL_COUNTS
    # epi_tight (FusedStage1Knobs): bits 0-1 the GEMM1 epilogue (bit 0 with the clamped SiLU only; bit 4: with the
    # in-kernel shared expert only), bit 3 the FP8 row scatter.
    G1_TIGHT = int(epi_tight) & 3 if swiglu_limit > 0 and act == "silu" else int(epi_tight) & 2
    G1_TIGHT = 0 if epi_tight & 16 and not v41_shared else G1_TIGHT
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
    ring_pf1, ring_nb1, ring_pf2, ring_nb2 = 2, 4, (2 if model_dim <= 5120 else 1), 6
    # mori: g1_pf / g2_pf > 0 = W1 / W2 128-K steps in flight (0: the defaults above); ring stages follow.
    G1_PF, G2_PF = int(g1_pf), int(g2_pf)
    if G1_PF:
        ring_pf1, ring_nb1 = G1_PF, max(ring_nb1, G1_PF + 2)
    if G2_PF:
        ring_pf2, ring_nb2 = G2_PF, max(ring_nb2, G2_PF + 2)
    # mori: g1_sk = S in (2, 4): an XCD slice's GEMM1 units past its CTAs run as S K-pieces each when the
    # pieces fit one round over its CTAs (see G1_SK_SLOT); 0 = off.
    G1_SK = int(g1_sk) if int(g1_sk) > 1 else 0
    assert G1_SK in (0, 2, 4)
    assert not (G1_SK and G1_REV), "g1_rev: the claims of a g1_sk slice are not positions"
    # g1_sk_alt: odd XCD slices split their first units (the m-tile they share with the even slice before them, so
    # one m-tile per slice pair waits for pieces) and start GEMM2 past those m-tiles.
    G1_SK_ALT = bool(g1_sk_alt) and bool(G1_SK)
    assert not G1_SK_ALT or g2_n_blocks == N_TILES, "g1_sk_alt: GEMM2 slices in GEMM1 unit space"
    assert not G1_SK or (sort_block_m == 32 and tile_n == 256 and not a_fp4 and not g1_pair and not n_major
        and not g2_early[0] and not en_order and not g2_steal and not sh_slice_w
        and b_nt != 0), "g1_sk: bm 32 streamed GEMM1 only, no reordering / pairing / early / steal knobs"
    # The FP8 pair unit's ring (twice the rows, twice the bytes a row) fits the pool with 3 stages, weights 1 step ahead.
    ring_pfp, ring_nbp = (ring_pf1, ring_nb1) if a_fp4 else (1, 3)
    # mori pair_plan (bit 1): the GEMM1 unit space is planned: an expert's m-tiles 2j and 2j + 1 are one work item
    # per n-tile (the pair body, W1 read once), claimed singly; GEMM2 stays per m-tile. Bit 4: the pair body reads W1
    # through the cache; bit 8: only as many pairs (first experts first) as bring the rank's GEMM1 units down to one
    # round of the grid.
    PAIR_PLAN = int(pair_plan)
    # bits 16 / 32: the pair body issues a step's weight loads 1 / 2 / 4 (bits 1 / 2 / 3) MFMAs apart from the
    # step's head instead of spread over it (gemm_ring w_gap).
    PAIR_WGAP = (0, 1, 2, 4)[(PAIR_PLAN >> 4) & 3]
    assert PAIR_PLAN & 1 or not PAIR_PLAN, "pair_plan: bit 1 (GEMM1 pairing) with every other bit"
    assert PAIR_PLAN & ~(1 | 4 | 8 | 16 | 32 | 64 | 128 | 256) == 0
    # bit 256: no pairs on a rank whose plan reads W1 cached (cached_w: a hot expert or many rows).
    # bit 128 (not with 8): every expert's m-tiles paired when the rank's m-tiles exceed one round of the grid, else none.
    assert not (PAIR_PLAN & 8 and PAIR_PLAN & 128), "pair_plan: bits 8 and 128 are two budgets"
    # bit 64: the pair body reads a row tile's activations one row tile ahead (gemm_ring a_ahead). en_order bits 2 / 4
    # (GEMM2 only) keep their meaning: GEMM2 stays in the m-tile unit space.
    assert not PAIR_PLAN or (sort_block_m == 64 and not g1_pair and not n_major and not en_order & 1 and not g2_steal
        and not local_counts), "pair_plan: 64-row m-tiles, without the pair / order knobs"
    # mori g1_hand (name _gh{N}): bit 16 deals an XCD slice of 32 < U <= 48 GEMM1 units statically when W1
    # streams: CTA j = b >> 3 of the XCD runs unit j (none when j >= U) and claims no more. Under round-robin dispatch
    # (CTA b's XCD is (b - 1) % 8 in every stamped replay; any fixed offset gives each XCD j = 0..63 once) j (older)
    # and j + 32 (younger) share CU c = j & 31: 2 units on U - 32 CUs, 1 on the rest, none idle (the claims, at
    # T 128: 163 CUs ran 2 units, 58 ran 1, 35 none). A CTA off that dispatch would leave a unit unclaimed. A
    # permutation of the units: bit-identical. Other slices claim as before. (A K hand-off between the CTAs of a CU
    # does not pay: a CU's older CTA streams ~2x its younger sibling's rate, so a half unit waits on or ends with its
    # sibling's whole unit.)
    # Bit 32 (with 16; name _gh48) drops the dispatch premise: a CTA claims its position in the XCD's position mask
    # (atomic OR at entry, one winner a position), and a CTA without a won unit, and every CTA past its unit, sweeps
    # the mask for unclaimed units of the slice (one read when the deal held), so every unit runs exactly once
    # whatever the CTA -> XCD dispatch. A CTA with no static unit waits (<= GH_WAIT_TICKS) for the late static claims
    # (producers claim past their dispatch) before it sweeps. Bits 64 / 128 (test only) fault the positions: 64
    # moves position 8k + 5 to 8k + 4 (8 collisions and 8 holes an XCD), 128 gives CTA b position
    # ((b & 7) << 3) | (b >> 6) (8 positions an XCD, 8 claimers each).
    G1_HAND = int(g1_hand)
    assert G1_HAND in (0, 16, 48, 112, 176), "g1_hand: 16, 48 (safe), 112 / 176 (48 + a test fault)"
    GH_SAFE = bool(G1_HAND & 32)
    GH_WAIT_TICKS = 2000
    assert not G1_HAND or (fuse_npes == 8 and num_cu * grid_mult == 512 and sort_block_m == 64 and tile_n == 256
        and not a_fp4 and not G1_SK and not G1_REV and not PAIR_PLAN and not g1_pair and not n_major
        and not en_order and not v41_shared and not W1_TOUCH and not g2_steal and not sh_slice_w
        and not local_counts), "g1_hand: EP8 m-major claims only (no g1_sk / g1_rev / pair / order / shared knobs)"
    g1_a_bytes = gemm1_ring_lds_bytes(a_fp4=a_fp4, model_dim=model_dim, bm=sort_block_m, nw=NUM_WAVES, nbuf=ring_nb1)
    if g1_pair or PAIR_PLAN:
        g1_a_bytes = max(g1_a_bytes, gemm1_ring_lds_bytes(a_fp4=a_fp4, model_dim=model_dim, bm=2 * sort_block_m,
            nw=NUM_WAVES, nbuf=ring_nbp))
    g2_lay = g2_lds_layout(BM=sort_block_m, npes=int(fuse_npes), compute_bytes=max(sort_block_m * (g2_bn + 4) * 4,
        gemm2_ring_lds_bytes(inter_dim=inter_dim, bm=sort_block_m, nw=NUM_WAVES, nbuf=ring_nb2)))
    # The combine's last WG zeroes the expert counters one per thread.
    assert LOCAL_COUNTS or fz_epr <= TOTAL_THREADS, "the combine resets at most one expert counter per thread"
    TAIL_COL = (FRONT_SPLIT & _FS_CHUNKS) * (fz_nbytes // (model_dim // 1024))
    assert not SDMA_TAIL or (coh and not tok_done and fz_npes <= 8 and launch_grid_x - fz_npes + 1 > dispatch_blocks
        and (not PLAN_FAST & 1 or SH_REC or v41_shared or 8 * fz_epr <= FS_SYNC_CNT)), \
        "sdma_tail: written-through rows, no tok_done, posters past the producers, barrier words past the records"
    dc_cco = None
    if SDMA_TAIL or SPLIT_IN:
        import mori.cco.device.flydsl as dc_cco
    # The combine input is in the uncached shmem heap: the reducers only need to drop their L1.
    fused_combine_tail = make_fused_combine_tail(lds_fc_off=g2_lay["fc"], reducers=fused_reducers,
        npes=int(fuse_npes), topk=int(fuse_topk), total_experts=fz_total_experts,
        experts_per_rank=fz_epr, N_OUT=model_dim, flag_is_value=True, l1_acquire=coh < 2, row_format=True,
        reset_running=half_counts, reset_tok=fz_mtpr if tok_counters else 0, tok_done=tok_done,
        n_blocks=g2_n_blocks, bf16_head_tokens=bf16_head_tokens, fp8_flat=comb_fp8_flat,
        shared_add=bool(v41_shared) or SPLIT_ADD, shared_ext=SPLIT_ADD, hot_reducers=int(comb_hot_reducers),
        flag_first=bool(comb_flag_first) and tok_counters, poison_cm=win_cm, lean=bool(COMB_LEAN & 1),
        tail_err=DC_ERR, merge_skip=bool(RM))
    mg_lay = merge_layout(fz_npes, fz_mtpr, RM, model_dim, g2_n_blocks) if RM else None
    # The GEMM2 scratch words (the claim result, the plan word) are written while GEMM1 runs: past its A buffers.
    g2_scratch_off = max(g2_lay["bytes"], g1_a_bytes)
    # g2_steal: one more scratch word (at +16), the stolen unit: (XCD offset << 16 | unit in that XCD's slice), so a
    # rank's GEMM2 units (g2_n_blocks a sorted m-tile; an expert's rows pad to whole m-tiles) stay below 2^16.
    G2_STEAL = bool(g2_steal)
    max_m_tiles = (fz_npes * fz_mtpr * min(fz_k, fz_epr) + sort_block_m - 1) // sort_block_m + fz_epr
    assert not G2_STEAL or max_m_tiles * g2_n_blocks < 1 << 16
    # g1_hand bit 32: the static claim's result at +16 (g2_steal and g1_sk are off there).
    g2_scratch_words = 6 if G1_SK else 5 if G2_STEAL or GH_SAFE else 4
    lds_pool_bytes = max(g1_a_bytes, (g2_scratch_off + 4 * g2_scratch_words + 15) // 16 * 16)
    # The shared units run before and after the routed work, in the pool.
    if v41_shared:
        lds_pool_bytes = max(lds_pool_bytes, shared_lds_bytes(model_dim=model_dim, inter_dim=inter_dim,
            bm=sh_bm, g1_cols=sh_g1_cols, ring=sh_ring))
    # The combine reducers spin until every CTA has taken its ticket, so no CTA may still be waiting for a
    # slot: the whole grid must be co-resident (2 CTAs per CU: <= 256 VGPRs and half the 160 KiB LDS, the
    # SharedStorage below).
    plan_chunks = (fz_epr + 63) // 64
    plan_src_words = plan_chunks * 64 * fz_npes if LOCAL_COUNTS else 4
    # pair_plan (no local_counts): plan_src holds per expert slot its inclusive work-item tile count.
    plan_src_words = plan_chunks * 64 if PAIR_PLAN else plan_src_words
    # mori g_deal (name _gd1): when every local expert is one m-tile, the XCD slices take the m-tiles
    # dealt by row count (most rows first, snake order over the 8 XCDs) instead of in expert order, so no XCD holds
    # most of the full-height m-tiles. A permutation of the m-tiles: every unit computes as before. The table
    # (virtual m-tile -> m-tile) sits past the GEMM2 scratch words.
    G_DEAL = int(g_deal)
    assert G_DEAL in (0, 1) and (not G_DEAL or (fz_epr % 8 == 0 and fz_epr <= 64 and sort_block_m == 64 and not (
        g2_steal or n_major or g1_pair or en_order or G1_SK or v41_shared or sh_slice_w or sh_prod_xcd))), \
        "g_deal: routed, m-major claims, 64-row m-tiles"
    assert not (G_DEAL and G1_HAND), "g_deal and g1_hand both deal the GEMM1 units: one of them"
    DEAL_OFF = (g2_scratch_off + 24 + 15) // 16 * 16
    if G_DEAL:
        lds_pool_bytes = max(lds_pool_bytes, DEAL_OFF + 4 * fz_epr)
    lds_bytes = lds_pool_bytes + (48 if W2S else 16) + 2 * plan_chunks * 64 * 4 + (plan_src_words * 4 if LOCAL_COUNTS or PAIR_PLAN else 0)
    assert grid_mult <= 2 and 2 * lds_bytes <= 160 * 1024, (grid_mult, lds_bytes)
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
    # g1_pair_first (the kernel with the shared expert): such a rank's CTAs claim their first units two at a time
    # too, from its own counter word.
    G1_PAIR_FIRST = bool(g1_pair_first) and G1_PAIR and bool(v41_shared)
    # sh_slice_w (sh_prod_xcd): on a rank without a hot expert the XCDs whose CTAs run the shared GEMM1 units
    # take sh_slice_w / 64 of a producer XCD's slice of the routed units.
    SH_SLICE_W = int(sh_slice_w) if SH_PROD_XCD else 0
    assert 0 <= SH_SLICE_W <= 64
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
        work_word: fx.Array[fx.Int8, 48 if W2S else 16, 16]
        # Per expert slot (64-expert chunks): its inclusive tile count and its row count.
        plan_incl: fx.Array[fx.Int32, plan_chunks * 64, 16]
        plan_count: fx.Array[fx.Int32, plan_chunks * 64, 16]
        # local_counts: per expert slot and source rank, the expert's rows from the ranks before it.
        plan_src: fx.Array[fx.Int32, plan_src_words, 16]

    sp_lay = split_layout(fz_npes, fz_mtpr, fz_k)
    assert not SPLIT_PACK or (fz_npes * fz_epr < 1 << SPLIT_POS_SHIFT and fz_mtpr < 1 << SPLIT_POS_SHIFT)
    swiglu_suffix = "" if swiglu_limit <= 0 else f"_sl{str(float(swiglu_limit)).replace('.', 'p')}"
    kernel_name = (
        f"mori_small{SMALL_VER}_megamoe_small_stage1_bm{sort_block_m}_w{NUM_WAVES}_gm{grid_mult}_dcu{dispatch_blocks}_wpe{waves_per_eu_hint}"
        f"_bnt{b_cache_modifier}{swiglu_suffix}{'' if act == 'silu' else '_' + act}"
        f"_fused{'_'.join(str(v) for v in fused)}"
        f"{f'_g2l{g2_epi_lean}' if g2_epi_lean else ''}"
        f"{'_hu' if head_uniform else ''}{f'_dn{direct_done}' if direct_done else ''}"
        f"{'_td' if tok_done else ''}"
        f"{'_b16ra' if bf16_rows_always else ''}{f'_en{en_order}' if en_order else ''}"
        f"{f'_ek{G2_EARLY_K}p{G2_EARLY_P}' if G2_EARLY_K else ''}"
        f"{'_stw' if stream_w else ''}"
        f"{f'_nm{n_major}' if n_major else ''}{'_cff' if comb_fp8_flat else ''}{'_lc' if local_counts else ''}{'_gp' if g1_pair else ''}{'_gpf' if g1_pair_first else ''}{f'_sw{sh_slice_w}' if sh_slice_w else ''}{'_gcf' if g1_cache_follow else ''}{'_wf8' if g2_wide_fp8 else ''}{'_nh' if n_major_halves else ''}"
        f"{f'_hr{comb_hot_reducers}' if comb_hot_reducers else ''}{'_gs' if g2_steal else ''}"
        f"{'_afp4' if a_fp4 else ''}"
        f"{'_px' if sh_prod_xcd else ''}{'_xf' if v41_shared and sh_xq_fix else ''}{'_ff' if comb_flag_first else ''}{'_gs' if g2_spread else ''}"
        f"{'_pc' if PROD_CNT_FIRST else ''}{f'_et{epi_tight}' if epi_tight else ''}"
        f"{f'_v41sh{v41_shared}m{sh_bm}n{sh_g1_cols}x{sh_g2_cols}' if v41_shared else ''}"
        f"{f'_q{sh_qgroup}' if v41_shared and sh_qgroup != 32 else ''}"
        f"{f'f{v41_sh_free}' if v41_shared and v41_sh_free != _SH_FREE_ROUNDS else ''}"
        f"{'r' + ''.join(str(int(v)) for v in v41_sh_ring) if v41_shared and v41_sh_ring else ''}"
        f"_a{str(float(swiglu_alpha)).replace('.', 'p')}_c{coh}{'_w2o' if w2_args else ''}{({0: '_ww0', 1: '', 2: '_wt16'}[wide_mode]) if coh else ''}"
        f"{f'_st{STAMP_VER}' if STAMPS else ''}{f'_sk{SKEW_ROWS}' if SKEW_ROWS else ''}"
        f"{f'_g1pf{G1_PF}' if G1_PF else ''}{f'_g2pf{G2_PF}' if G2_PF else ''}{f'_g1sk{G1_SK}' if G1_SK else ''}"
        f"{'a' if G1_SK_ALT else ''}"
        f"{f'_pp{PAIR_PLAN}' if PAIR_PLAN else ''}"
        f"{f'_pf{PLAN_FAST}' if PLAN_FAST else ''}{'_pl' if PROD_LEAN else ''}{f'_cl{COMB_LEAN}' if COMB_LEAN > 1 else '_cl' if COMB_LEAN else ''}"
        f"{'_ptr' if PROD_PTR else ''}{f'_pe{PROD_EARLY}' if PROD_EARLY else ''}{f'_ps{PROD_SPREAD}' if PROD_SPREAD else ''}"
        f"{f'_g1r{G1_REV}' if G1_REV else ''}{f'_w1t{W1_TOUCH}' if W1_TOUCH else ''}{f'_w2s{W2S}' if W2S else ''}"
        f"{f'_pgt{PG_TOUCH}' if PG_TOUCH else ''}{f'_swc{int(sh_wcm)}' if sh_wcm else ''}{f'_gd{G_DEAL}' if G_DEAL else ''}"
        f"{f'_gh{G1_HAND}' if G1_HAND else ''}"
        f"{f'_fs{int(front_split)}' if int(front_split) else ''}{'_shr' if SH_REC else ''}"
        f"{f'_dt{SDMA_TAIL}' if SDMA_TAIL else ''}{f'y{TAIL_CTL}' if TAIL_CTL else ''}{'_de' if dc_err else ''}"
        f"{f'_rm{RM}' if RM else ''}"
        f"{'_spi' if SPLIT_IN else ''}{'2' if SPLIT_STAMPS else ''}{'p' if SPLIT_PACK else ''}"
        f"{'a' if SPLIT_ADD else ''}"
    )

    @flyc.jit
    def stage1_body(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32, sh_args,
        w2_ptrs,
    ):
        # The kernel body; sh_args: v41_shared's six addresses (x, its scales, gate_up and its scales, down and
        # its scales), None without it.
        tid = fx.thread_idx.x
        if const_expr(STAMPS):
            st_entry = _clock_lo()
            st_mt0 = _clock_lo("s_memtime")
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

        if const_expr(STAMPS):
            st_t = ptr_buf_tensor(fx.Int64(comm_ops.wave_uniform_i64(_disp_ptr(STAMP_SLOT))), fx.Int32)
            st_cta = fx.Int32(fx.block_idx.x) * fx.Int32(STAMP_CTA_WORDS)

        def _stamp(word, value=None):
            # mori stamps: thread 0 stores the clock (or value) at this CTA's word.
            if const_expr(STAMPS):
                if const_expr(value is None):
                    v = _clock_lo()
                else:
                    v = value
                if tid == fx.Int32(0):
                    buf_copy_store(st_t, st_cta + fx.Int32(word), v)

        def _stamp_unit(log, unit, word):
            # mori stamps: the clock at a word of a GEMM1 / GEMM2 unit log row (word 1 also marks the row: cta + 1).
            if const_expr(STAMPS):
                v = _clock_lo()
                if tid == fx.Int32(0):
                    row = fx.Int32(log) + unit * fx.Int32(4)
                    if const_expr(word == 1):
                        buf_copy_store(st_t, row, fx.Int32(fx.block_idx.x) + fx.Int32(1))
                    buf_copy_store(st_t, row + fx.Int32(word), v)

        def _stamp_unit_vals(log, unit, start, end, flag):
            # mori stamps: a whole GEMM1 unit log row (g1_pair: flag 1 on the pair's first unit, 2 on its second).
            if const_expr(STAMPS):
                if tid == fx.Int32(0):
                    row = fx.Int32(log) + unit * fx.Int32(4)
                    buf_copy_store(st_t, row, fx.Int32(fx.block_idx.x) + fx.Int32(1))
                    buf_copy_store(st_t, row + fx.Int32(1), start)
                    buf_copy_store(st_t, row + fx.Int32(2), end)
                    buf_copy_store(st_t, row + fx.Int32(3), flag)

        if const_expr(STAMPS):
            _stamp(ST["entry"], st_entry)
            _stamp(ST["mt0"], st_mt0)
            _stamp(ST["xcc"], fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7))

        if const_expr(SDMA_TAIL):
            # mori sdma_tail (see SDMA_TAIL): the decode words, the tail posts, re-rings and bounded waits.
            tl_words = _sgpr_ptr(DC_WORD_SLOT)
            tl_bound = 0 if TAIL_CTL & 2 else DC_BOUND_TICKS

            def _tl_word(w, i=0):
                return tl_words + fx.Int64(w * 8) + fx.Int64(i) * fx.Int64(8)

            def _tl_u32(w, peer):
                return tl_words + fx.Int64(w * 8) + fx.Int64(peer) * fx.Int64(4)

            def _tl_load(addr):
                return fx.Int32(comm_ops.load_i32_global_system(addr))

            def _tl_sdma():
                return dc_cco.DevComm(_sgpr_ptr(DC_COMM_SLOT)).sdma()

            def _tl_peer(tl_i):
                return (i32_rank + fx.Int32(1) + tl_i) % fx.Int32(fz_npes)

            def _tl_flags():
                # A launch that flags phase 1 (no direct_done shares).
                tl_act = (i32_cur_tok < fx.Int32(dispatch_blocks)).select(i32_cur_tok, fx.Int32(dispatch_blocks))
                return tl_act > fx.Int32(direct_done)

            def _tl_ok():
                # As the producers': a launch that flags phase 1, no error bit set.
                return _tl_flags() & (_tl_load(_tl_word(DC_W_ERR)) == fx.Int32(0))

            def _tl_gate(tl_tag):
                # The last producer (its rows and flags drained) opens the parked tail posts.
                if const_expr(not TAIL_CTL & 8):
                    comm_ops.store_i32_global_system_monotonic(_tl_word(DC_W_GATE), tl_tag)
                if const_expr(TAIL_CTL & 4):
                    comm_ops.store_i64_global(_tl_word(DC_W_TPOST, i32_rank), comm_ops.memrealtime())

            def _tl_live(tl_peer, tl_tag):
                # A posted, opened tail whose done word is not in: the only queue a re-ring can help.
                return ((_tl_load(_tl_u32(DC_W_POSTED, tl_peer)) == tl_tag)
                    & (_tl_load(_tl_word(DC_W_GATE)) == tl_tag) & (_tl_load(_tl_u32(DC_W_DONE, tl_peer)) != tl_tag))

            def _tl_rering(tl_peer):
                # A 4-byte put to the sink rings the queue's doorbell again (any newer doorbell fixes a lost one).
                _tl_sdma().put_ptr(tl_peer, _tl_u32(DC_W_SINK, tl_peer), _tl_word(DC_W_GATE), fx.Int64(4), TAIL_Q)
                comm_ops.atomic_add_global_at(_tl_word(DC_W_KICK), fx.Int64(1))

            def _tl_post(tl_i, tl_parity, tl_expected):
                # Wave 1 lane 0 of poster CTA grid - 1 - tl_i: the tail to peer rank + 1 + tl_i, parked on the gate.
                tl_peer = _tl_peer(tl_i)
                if const_expr(TAIL_CTL & 4):
                    if tl_i == fx.Int32(0):
                        comm_ops.store_i64_global(_tl_word(DC_W_TCNT, TC_ENTRY), comm_ops.memrealtime())
                        comm_ops.store_i64_global(_tl_word(DC_W_TCNT, TC_CALL), fx.Int64(0))
                if _tl_ok():
                    tl_sdma = _tl_sdma()
                    tl_tag = tl_expected * fx.Int32(2) + tl_parity
                    tl_val = _tl_word(DC_W_TVAL) + fx.Int64(tl_parity) * fx.Int64(4)
                    comm_ops.store_i32_global_system_monotonic(tl_val, tl_expected)
                    comm_ops.store_i32_global_system_monotonic(_tl_u32(DC_W_POSTED, tl_peer), tl_tag)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    tl_rx = ptr_buf_tensor(_disp_ptr(DispatchSlot.P2P_TOKEN), fx.Int64)
                    tl_off = _disp_ptr(DispatchSlot.TOKEN_ROWS) + fx.Int64(i32_rank * fx.Int32(fz_mtpr)) * fx.Int64(
                        fz_nbytes) + fx.Int64(TAIL_COL)
                    tl_flag = ptr_buf_tensor(_disp_ptr(DispatchSlot.P2P_COUNT_DONE), fx.Int64)[tl_peer] + fx.Int64(
                        tl_parity * fx.Int32(fz_npes) + i32_rank) * fx.Int64(4)
                    tl_sdma.post_wait_mem(tl_peer, TAIL_Q, _sgpr_ptr(DC_WIN_SLOT), fx.Int64(DC_W_GATE * 8),
                        fx.Int64(tl_tag), aggregate=True)
                    tl_sdma.put2d_ptr(tl_peer, tl_rx[tl_peer] + tl_off, fx.Int32(fz_nbytes), tl_rx[i32_rank] + tl_off,
                        fx.Int32(fz_nbytes), fx.Int32(fz_nbytes - TAIL_COL), i32_cur_tok, TAIL_Q, aggregate=True)
                    tl_sdma.put_ptr(tl_peer, tl_flag, tl_val, fx.Int64(4), TAIL_Q, aggregate=True)
                    tl_sdma.put_ptr(tl_peer, _tl_u32(DC_W_DONE, tl_peer), _tl_word(DC_W_GATE), fx.Int64(4), TAIL_Q,
                        aggregate=True)
                    tl_sdma.commit(tl_peer, TAIL_Q)
                    if const_expr(TAIL_CTL & 4):
                        comm_ops.store_i64_global(_tl_word(DC_W_TPOST, tl_peer), comm_ops.memrealtime())
                        comm_ops.atomic_add_global_at(_tl_word(DC_W_POSTS), fx.Int64(1))

            def _tl_fail(tl_bit):
                # A sticky error bit here and at every peer (lane p: peer p's decode words).
                tl_l = tid & fx.Int32(63)
                if tl_l < fx.Int32(fz_npes):
                    tl_mine = disp_t[fx.Int32(PEER_BASE_SLOTS[0]) + i32_rank]
                    tl_theirs = disp_t[fx.Int32(PEER_BASE_SLOTS[0]) + tl_l]
                    comm_ops.atomic_or_global_at(_tl_word(DC_W_ERR) + (tl_theirs - tl_mine), tl_bit)

            def _tl_fail_one(tl_bit):
                # One lane: the error bit here and at every peer.
                tl_mine = disp_t[fx.Int32(PEER_BASE_SLOTS[0]) + i32_rank]
                for tl_q in range_constexpr(fz_npes):
                    tl_theirs = disp_t[fx.Int32(PEER_BASE_SLOTS[tl_q])]
                    comm_ops.atomic_or_global_at(_tl_word(DC_W_ERR) + (tl_theirs - tl_mine), tl_bit)

            def _tl_heal(tl_peer, tl_parity, tl_expected):
                # The peer's final source flag from this CU, after the error bits (its reducers read them later).
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                comm_ops.fence_system_release()
                tl_fl = ptr_buf_tensor(_disp_ptr(DispatchSlot.P2P_COUNT_DONE), fx.Int64)[tl_peer] + fx.Int64(
                    tl_parity * fx.Int32(fz_npes) + i32_rank) * fx.Int64(4)
                comm_ops.store_i32_global_system_monotonic(tl_fl, tl_expected)

            def _tl_drain(tl_i, tl_parity, tl_expected):
                # a poster waits for its done word (re-ring once a ms, error bit 8 after 1 s); without it the launch stores the final flag
                tl_peer = _tl_peer(tl_i)
                tl_tag = tl_expected * fx.Int32(2) + tl_parity
                tl_mine = _tl_load(_tl_u32(DC_W_POSTED, tl_peer)) == tl_tag
                tl_got = tl_tag + fx.Int32(1)
                if tl_mine:
                    tl_got = _tl_load(_tl_u32(DC_W_DONE, tl_peer))
                    if tl_got != tl_tag:
                        # Polls the done word; the gate word only once the error word is set.
                        tl_t0 = comm_ops.memrealtime()
                        tl_tk = tl_t0
                        tl_now = tl_t0
                        tl_go = tl_got != tl_tag
                        while tl_go:
                            fx.rocdl.s_sleep(2)
                            tl_now = comm_ops.memrealtime()
                            tl_due = tl_now - tl_tk > fx.Int64(DC_KICK_TICKS)
                            if tl_due:
                                if _tl_live(tl_peer, tl_tag):
                                    _tl_rering(tl_peer)
                            tl_tk = tl_due.select(tl_now, tl_tk)
                            tl_got = _tl_load(_tl_u32(DC_W_DONE, tl_peer))
                            tl_open = _tl_load(_tl_word(DC_W_ERR)) == fx.Int32(0)
                            if ~tl_open:
                                tl_open = _tl_load(_tl_word(DC_W_GATE)) == tl_tag
                            tl_go = (tl_got != tl_tag) & (tl_now - tl_t0 < fx.Int64(DC_BOUND_TICKS)) & tl_open
                        if tl_got != tl_tag:
                            _tl_fail_one(fx.Int32(8))
                    if const_expr(TAIL_CTL & 4):
                        comm_ops.store_i64_global(_tl_word(DC_W_TDRN, tl_peer), comm_ops.memrealtime())
                if _tl_flags() & ~(tl_mine & (tl_got == tl_tag)):
                    _tl_heal(tl_peer, tl_parity, tl_expected)

            def _tl_kick(tl_tag):
                # One kicker a rank, at most once a ms, re-rings this rank's live tail queues.
                if (tid & fx.Int32(63)) == fx.Int32(0):
                    tl_held = fx.Int32(comm_ops.atomic_add_agent(_tl_word(DC_W_LOCK), fx.Int32(1)))
                    if tl_held == fx.Int32(0):
                        tl_now = comm_ops.memrealtime()
                        if tl_now - fx.Int64(comm_ops.load_i64_acquire(_tl_word(DC_W_KICKT))) > fx.Int64(DC_KICK_TICKS):
                            comm_ops.store_i64_global(_tl_word(DC_W_KICKT), tl_now)
                            for tl_q in range_constexpr(fz_npes - 1):
                                if _tl_live(_tl_peer(fx.Int32(tl_q)), tl_tag):
                                    _tl_rering(_tl_peer(fx.Int32(tl_q)))
                    comm_ops.atomic_add_agent(_tl_word(DC_W_LOCK), fx.Int32(-1))

            def _tl_need():
                # tail_ctl bit 2: a gate check (the first of the call stamps its clock at TDRN[rank]).
                if (tid & fx.Int32(63)) == fx.Int32(0):
                    tl_n = fx.Int64(comm_ops.atomic_add_global_at(_tl_word(DC_W_TCNT, TC_CALL), fx.Int64(1)))
                    if tl_n == fx.Int64(0):
                        comm_ops.store_i64_global(_tl_word(DC_W_TDRN, i32_rank), comm_ops.memrealtime())
                    comm_ops.atomic_add_global_at(_tl_word(DC_W_TCNT, TC_GATES), fx.Int64(1))

            def _tl_wait_final(tl_addr, tl_expected, tl_tag):
                # Lane p polls source p until final; kicks once a ms; error bit 4 (every rank) after 1 s or on an error.
                tl_t0 = comm_ops.memrealtime()
                tl_tk = tl_t0
                tl_now = tl_t0
                tl_cur = fx.Int32(comm_ops.load_i32_acquire(tl_addr))
                tl_pend = (_fs_count(tl_cur, tl_expected, fz_npes) != fx.Int32(fz_npes)) & (
                    fx.Int64(tl_bound) > fx.Int64(0))
                while tl_pend:
                    fx.rocdl.s_sleep(1)
                    tl_cur = fx.Int32(comm_ops.load_i32_acquire(tl_addr))
                    tl_now = comm_ops.memrealtime()
                    tl_due = tl_now - tl_tk > fx.Int64(DC_KICK_TICKS)
                    if tl_due:
                        _tl_kick(tl_tag)
                    tl_tk = tl_due.select(tl_now, tl_tk)
                    tl_pend = (_fs_count(tl_cur, tl_expected, fz_npes) != fx.Int32(fz_npes)) & (
                        tl_now - tl_t0 < fx.Int64(tl_bound)) & (fx.Int32(fx.rocdl.readfirstlane(T.i32, _tl_load(
                        _tl_word(DC_W_ERR)))) == fx.Int32(0))
                if _fs_count(tl_cur, tl_expected, fz_npes) != fx.Int32(fz_npes):
                    _tl_fail(fx.Int32(4))
                if const_expr(TAIL_CTL & 4):
                    if (tid & fx.Int32(63)) == fx.Int32(0):
                        comm_ops.atomic_add_global_at(_tl_word(DC_W_TCNT, TC_WAITED), fx.Int64(1))
                        comm_ops.atomic_add_global_at(_tl_word(DC_W_TCNT, TC_STALL), tl_now - tl_t0)
                        comm_ops.store_i64_global(_tl_word(DC_W_TCNT, TC_LAND), tl_now)
                return fx.Int32(1)

        def _epoch_words():
            # The previous launch's parity and expected source values (past L2).
            return (buf_copy_load(parity_t, fx.Int32(0), cache_modifier=_SC0_SC1_CACHE),
                buf_copy_load(expected_t, fx.Int32(0), cache_modifier=_SC0_SC1_CACHE),
                buf_copy_load(expected_t, fx.Int32(1), cache_modifier=_SC0_SC1_CACHE))

        def _epoch_vals(words):
            parity = words[0] ^ fx.Int32(1)
            return parity, (parity == fx.Int32(0)).select(words[1], words[2]) + fx.Int32(done_step)

        def _next_epoch():
            # This launch's parity and expected source value: the previous launch's, advanced.
            return _epoch_vals(_epoch_words())

        def _producer_work(parity, expected, running_half, slot, uniform_tok):
            # The producer CTA's dispatch: its tokens' rows, counts and slots, then the source flags.
            prefetch_args = dict(  # noqa: C408
                fz_k=fz_k, fz_epr=fz_epr, fz_total_experts=fz_total_experts, fz_dim=model_dim,
                fz_scale_n_i32=fz_scale_n_i32, addr_disp=addr_disp, addr_in_tok=addr_in_tok,
                addr_in_idx=addr_in_idx, addr_in_wts=addr_in_wts, i32_cur_tok=i32_cur_tok,
                dispatch_blocks=dispatch_blocks, producer_slot=slot, uniform=head_uniform, fz_fp4=a_fp4,
                **({"peer_off": peer_off} if PROD_PTR else {}),
                **({"uniform_tok": True} if uniform_tok else {}),
                **({"qsplit_waves": NUM_WAVES} if uniform_tok and PROD_EARLY & 4 else {}),
                **({"spread_max": PROD_SPREAD} if PROD_SPREAD else {}),
            )
            # Only the first round loads ahead; the payload loop loads the later rounds itself.
            prefetched = [prefetch_direct_fixed_slot_token(**prefetch_args)]
            if const_expr(parity is None):
                # prod_early: this producer's own parity / expected, loaded behind its token's loads.
                parity, expected = _next_epoch()
                running_half = parity
            emit_direct_fixed_slot_payload(
                num_waves=NUM_WAVES, fz_npes=fz_npes, fz_epr=fz_epr, fz_k=fz_k, fz_cap=fz_cap,
                fz_mtpr=fz_mtpr, rank=i32_rank, fz_nbytes=fz_nbytes, fz_scale_n_i32=fz_scale_n_i32,
                fz_enable_scales=fz_enable_scales, i32_cur_tok=i32_cur_tok, dispatch_blocks=dispatch_blocks,
                producer_slot=slot, parity=parity, expected=expected,
                prefetched=prefetched, route_rounds=pre_rounds, prefetch_args=prefetch_args,
                direct_done=direct_done, running_half=running_half,
                send_cnt=_disp_ptr(DispatchSlot.SEND_CNT) if LOCAL_COUNTS else None,
                done_word=lds_typed_ptr(fx.Int32(g2_scratch_off + 12), T.i32, align=4) if LOCAL_COUNTS else None,
                cnt_first=PROD_CNT_FIRST, store_cm=win_cm, lean=PROD_LEAN, stamp=_stamp if STAMPS else None,
                **({"front_split": FRONT_SPLIT, "fs_sync": fx.Int64(comm_ops.wave_uniform_i64(
                    _disp_ptr(DispatchSlot.SH_SYNC)))} if FRONT_SPLIT else {}),
                **({"tail": {"own": fx.Int64(comm_ops.wave_uniform_i64(ptr_buf_tensor(_disp_ptr(
                    DispatchSlot.P2P_TOKEN), fx.Int64)[i32_rank])), "gate": _tl_gate, "err": _tl_word(DC_W_ERR)}}
                    if SDMA_TAIL else {}),
                **({"merge": (RM, _sgpr_ptr(MERGE_SLOT) + fx.Int64(mg_lay["mask"]))} if RM else {}),
            )
            _stamp(ST["prod"])

        def _ingest_work(parity, expected, running_half, s):
            # split_in: producer s takes source s's routes to this rank from its split stage (see SPLIT_IN).
            sp = _sgpr_ptr(SPLIT_SLOT)
            sp_words = sp + fx.Int64(sp_lay["words"])

            def _sp_stamp(i):
                # test-only clock (split_in bit 2), thread 0
                if const_expr(SPLIT_STAMPS):
                    if tid == fx.Int32(0):
                        comm_ops.store_i32_global_system_monotonic(sp_words + fx.Int64(SPLIT_W_ST) + fx.Int64(
                            i) * fx.Int64(4), fx.Int32(comm_ops.memrealtime() & fx.Int64(0xFFFFFFFF)))

            if s == fx.Int32(0):
                _sp_stamp(fx.Int32(SPLIT_ST["kf0"]))
            ep = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(comm_ops.load_i32_global_system(
                sp_words + fx.Int64(SPLIT_W_EPOCH)))))
            stage = sp + fx.Int64((ep & fx.Int32(1)) * fx.Int32(fz_npes) + s) * fx.Int64(sp_lay["sb"])
            sp_sdma = dc_cco.DevComm(_sgpr_ptr(DC_COMM_SLOT)).sdma()
            peer_src = s != i32_rank

            def _sp_wait(addr, want):
                # Spin (one thread) until the i32 at addr is ``want`` or later, as long as the source takes (a peer
                # can start the call seconds late); counts a wait past SPLIT_SLOW_TICKS.
                sp_t0 = comm_ops.memrealtime()
                sp_now = sp_t0
                sp_cur = fx.Int32(comm_ops.load_i32_global_system(addr, acquire=True))
                while (sp_cur - want) < fx.Int32(0):
                    fx.rocdl.s_sleep(1)
                    sp_cur = fx.Int32(comm_ops.load_i32_global_system(addr, acquire=True))
                    sp_now = comm_ops.memrealtime()
                if sp_now - sp_t0 >= fx.Int64(SPLIT_SLOW_TICKS):
                    comm_ops.atomic_add_agent(sp_words + fx.Int64(SPLIT_W_SLOW), fx.Int32(1))

            if (tid == fx.Int32(0)) & peer_src:
                # The source's stage put has signalled this call (its count is the epoch).
                _sp_wait(fx.Int64(sp_sdma.signal_slot(s, SPLIT_QS[0])), ep)
            _sp_stamp(fx.Int32(SPLIT_ST["landed"]) + s)
            fx.barrier()
            # Per local expert in LDS (the plan's, free until the plan): the routes, then the next slot.
            cnt = fx.Int64(fx.Int32(fx.ptrtoint(lds.plan_incl.ptr)))
            ti = fx.Int32(tid)
            if ti < fx.Int32(fz_epr):
                comm_ops.store_i32_lds(cnt + fx.Int64(ti) * fx.Int64(4), fx.Int32(0))
            # The token count and a thread's routes j = ti + i * TOTAL_THREADS (pairs past it unused), loaded at once
            # (the stage is uncached).
            st_t = ptr_buf_tensor(stage, fx.Int32)
            n_ld = buf_copy_load(st_t, fx.Int32(1), cache_modifier=_SC0_SC1_CACHE)
            e0 = i32_rank * fx.Int32(fz_epr)
            sp_n = ceildiv(fz_mtpr * fz_k, TOTAL_THREADS)
            sp_j, sp_le, sp_on, sp_w, sp_mf, sp_pos = [], [], [], [], [], []
            for i in range_constexpr(sp_n):
                sp_j.append(ti + fx.Int32(i * TOTAL_THREADS))
                sp_safe = (sp_j[i] < fx.Int32(fz_mtpr * fz_k)).select(sp_j[i], fx.Int32(0))
                sp_id = buf_copy_load(st_t, sp_safe * fx.Int32(2) + fx.Int32(SPLIT_HDR // 4),
                    cache_modifier=_SC0_SC1_CACHE)
                if const_expr(RM):
                    # ret_merge: the id's merge field (bits SPLIT_MF_SHIFT..; 0 for -1, kept out of range)
                    sp_mf.append((sp_id >> fx.Int32(SPLIT_MF_SHIFT)) & fx.Int32(31))
                    sp_id = sp_id & fx.Int32((1 << SPLIT_MF_SHIFT) - 1)
                if const_expr(SPLIT_PACK):
                    # pack: the token's place among the source's rows to this rank (-1: out of every range)
                    sp_pos.append((sp_id >> fx.Int32(SPLIT_POS_SHIFT)) & fx.Int32((1 << SPLIT_POS_SHIFT) - 1))
                    sp_id = sp_id & fx.Int32((1 << SPLIT_POS_SHIFT) - 1)
                sp_le.append(sp_id - e0)
                sp_w.append(buf_copy_load(st_t, sp_safe * fx.Int32(2) + fx.Int32(SPLIT_HDR // 4 + 1),
                    cache_modifier=_SC0_SC1_CACHE))
            n_rt = fx.Int32(rocdl.readfirstlane(T.i32, n_ld)) * fx.Int32(fz_k)
            for i in range_constexpr(sp_n):
                sp_on.append((sp_j[i] < n_rt) & (sp_le[i] >= fx.Int32(0)) & (sp_le[i] < fx.Int32(fz_epr)))
            fx.barrier()
            for i in range_constexpr(sp_n):
                if sp_on[i]:
                    comm_ops.atomic_add_lds(cnt + fx.Int64(sp_le[i]) * fx.Int64(4), fx.Int32(1))
            fx.barrier()
            a_run = _disp_ptr(DispatchSlot.RUNNING)
            if ti < fx.Int32(fz_epr):
                c = fx.Int32(comm_ops.load_i32_lds(cnt + fx.Int64(ti) * fx.Int64(4)))
                first = fx.Int32(0)
                run_slot = ti * fx.Int32(fz_npes) + s if const_expr(LOCAL_COUNTS) else ti
                if const_expr(running_half is not None):
                    run_slot = run_slot + running_half * fx.Int32(half_counts)
                if c > fx.Int32(0):
                    if const_expr(LOCAL_COUNTS):
                        # The source's own counter: no other producer adds to it.
                        comm_ops.store_i32_global_system_monotonic(a_run + fx.Int64(run_slot) * fx.Int64(4), c)
                    else:
                        first = fx.Int32(comm_ops.atomic_add_system(a_run + fx.Int64(run_slot) * fx.Int64(4), c))
                comm_ops.store_i32_lds(cnt + fx.Int64(ti) * fx.Int64(4), first)
            fx.barrier()
            a_sm = _disp_ptr(DispatchSlot.G2_STIDS)
            a_wt = _disp_ptr(DispatchSlot.G2_SWEIGHTS)
            if const_expr(SPLIT_PACK):
                a_map = _disp_ptr(SPLIT_MAP_SLOT)
            for i in range_constexpr(sp_n):
                j, le = sp_j[i], sp_le[i]
                if sp_on[i]:
                    place = fx.Int32(comm_ops.atomic_add_lds(cnt + fx.Int64(le) * fx.Int64(4), fx.Int32(1)))
                    meta_row = le * fx.Int32(fz_cap) + place
                    if const_expr(LOCAL_COUNTS):
                        meta_row = meta_row + s * fx.Int32(fz_mtpr)
                    if const_expr(running_half is not None):
                        meta_row = meta_row + running_half * fx.Int32(fz_epr * fz_cap)
                    if place < fx.Int32(fz_mtpr if LOCAL_COUNTS else fz_cap):
                        t = j // fx.Int32(fz_k)
                        enc = (s * fx.Int32(fz_mtpr) + t) | ((j - t * fx.Int32(fz_k)) << fx.Int32(24))
                        if const_expr(RM):
                            enc = enc | (sp_mf[i] << fx.Int32(27))
                        comm_ops.store_i32_global_system_monotonic(a_wt + fx.Int64(meta_row) * fx.Int64(4), sp_w[i])
                        comm_ops.store_i32_global_system_monotonic(a_sm + fx.Int64(meta_row) * fx.Int64(4), enc)
                        if const_expr(SPLIT_PACK):
                            # GEMM1's row: a peer's packed place, this rank's own token row
                            row = s * fx.Int32(fz_mtpr) + peer_src.select(sp_pos[i], t)
                            comm_ops.store_i32_global_system_monotonic(a_map + fx.Int64(meta_row) * fx.Int64(4), row)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            _sp_stamp(fx.Int32(SPLIT_ST["ing"]) + s)
            if (ti < fx.Int32(2)) & peer_src:
                # The source's scales and rows have landed too (a lane each).
                _sp_wait(fx.Int64(sp_sdma.signal_slot(s, (ti == fx.Int32(0)).select(fx.Int32(SPLIT_QS[1]),
                    fx.Int32(SPLIT_QS[2])))), ep)
            if ti == fx.Int32(0):
                if const_expr(not PROD_LEAN):
                    comm_ops.fence_system_release()
                comm_ops.store_i32_system(_disp_ptr(DispatchSlot.COUNT_DONE), parity * fx.Int32(fz_npes) + s, expected)
            _sp_stamp(fx.Int32(SPLIT_ST["flag"]) + s)

        if const_expr(PROD_EARLY & 1 and not SPLIT_IN):
            # prod_early bit 1: the producers first (see PROD_EARLY); the entry state is read after their flags.
            pe_cta = fx.Int32(fx.block_idx.x)
            if (pe_cta > fx.Int32(0)) & (pe_cta <= fx.Int32(dispatch_blocks)):
                _stamp(ST["pent"])
                _producer_work(None, None, None, pe_cta - fx.Int32(1), True)

        if const_expr(PROD_EARLY & 2):
            # prod_early bit 2: the table loads, then the parity / expected loads, before any of them is waited on.
            pe_epoch_ptr = disp_t[fx.Int32(int(DispatchSlot.LAUNCH_EPOCH))]
            pe_work_head = disp_t[fx.Int32(int(DispatchSlot.WORK_HEAD))]
            token_offsets = (_disp_ptr(DispatchSlot.TOKEN_ROWS), _disp_ptr(DispatchSlot.TOKEN_SCALES))
            pe_words = _epoch_words()
            a_work_head = fx.Int64(comm_ops.wave_uniform_i64(pe_work_head))
            cta = fx.Int32(fx.block_idx.x)
            old_epoch = buf_copy_load(ptr_buf_tensor(fx.Int64(comm_ops.wave_uniform_i64(pe_epoch_ptr)), fx.Int32),
                fx.Int32(entry_slot), cache_modifier=_SC0_SC1_CACHE)
            launch_epoch = fx.Int32(rocdl.readfirstlane(T.i32, old_epoch)) + fx.Int32(1)
            payload_parity, payload_expected = _epoch_vals(pe_words)
        else:
            a_work_head = _sgpr_ptr(DispatchSlot.WORK_HEAD)
            token_offsets = (_disp_ptr(DispatchSlot.TOKEN_ROWS), _disp_ptr(DispatchSlot.TOKEN_SCALES))

            # Roles by block id. The previous launch's last WG left the entry state (_retire): its epoch, parity and
            # expected source value, read past L2 here, and zeroed work and producer counters.
            cta = fx.Int32(fx.block_idx.x)
            old_epoch = buf_copy_load(ptr_buf_tensor(_disp_ptr(DispatchSlot.LAUNCH_EPOCH), fx.Int32),
                fx.Int32(entry_slot), cache_modifier=_SC0_SC1_CACHE)
            launch_epoch = fx.Int32(rocdl.readfirstlane(T.i32, old_epoch)) + fx.Int32(1)
            payload_parity, payload_expected = _next_epoch()
        if const_expr(COMB_LEAN & 2):
            # Words 2 and 3 of the work word (word 0 is the work broadcast): this launch's parity and expected.
            entry_words = fx.Int32(fx.ptrtoint(lds.work_word.ptr))
            if tid == fx.Int32(0):
                fx.ptr_store(payload_parity, lds_typed_ptr(entry_words + fx.Int32(8), T.i32, align=4))
                fx.ptr_store(payload_expected, lds_typed_ptr(entry_words + fx.Int32(12), T.i32, align=4))
        owner = cta == fx.Int32(0)
        producer = (cta > fx.Int32(0)) & (cta <= fx.Int32(dispatch_blocks))
        producer_slot = cta - fx.Int32(1)
        if const_expr(SH_PROD_XCD):
            prod_xcd = cta & fx.Int32(7)
            producer = (cta < fx.Int32(num_cu)) & (prod_xcd >= fx.Int32(1)) & (prod_xcd <= fx.Int32(sh_prod_xcds))
            producer_slot = (cta >> fx.Int32(3)) * fx.Int32(sh_prod_xcds) + prod_xcd - fx.Int32(1)
        # tok_counters: this launch's half of the expert counters (every rank's launch has the same entry epoch).
        running_half = launch_epoch & fx.Int32(1) if const_expr(tok_counters) else None
        if const_expr(PROD_PTR):
            # The parity word flips with the epoch in every launch: the same half, one load level earlier.
            running_half = payload_parity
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
                for word in range_constexpr(5 if G1_PAIR_FIRST else 4 if G2_EARLY_K > 0 or G1_HAND else 3):
                    buf_copy_store(work_head_t, tx * fx.Int32(16) + fx.Int32(word), fx.Int32(0),
                        cache_modifier=_SC0_SC1_CACHE)
                if const_expr(GH_SAFE):
                    # g1_hand bit 32: the XCD's GEMM1 position mask (words 128 + 16 x, 129 + 16 x).
                    for word in range_constexpr(2):
                        buf_copy_store(work_head_t, fx.Int32(128 + word) + tx * fx.Int32(16), fx.Int32(0),
                            cache_modifier=_SC0_SC1_CACHE)
            if const_expr(LOCAL_COUNTS):
                send_t = ptr_buf_tensor(_disp_ptr(DispatchSlot.SEND_CNT), fx.Int32)
                # The counters and the word past them (routes past _LOCAL_COUNT_ROUTE_ADDS).
                for i in range_constexpr(ceildiv(fz_total_experts + 1, TOTAL_THREADS)):
                    if tx + fx.Int32(i * TOTAL_THREADS) < fx.Int32(fz_total_experts + 1):
                        buf_copy_store(send_t, tx + fx.Int32(i * TOTAL_THREADS), fx.Int32(0),
                            cache_modifier=_SC0_SC1_CACHE)
            if tx == fx.Int32(0):
                if const_expr(COMB_LEAN & 2):
                    parity = fx.Int32(fx.ptr_load(lds_typed_ptr(entry_words + fx.Int32(8), T.i32, align=4)))
                    expected = fx.Int32(fx.ptr_load(lds_typed_ptr(entry_words + fx.Int32(12), T.i32, align=4)))
                else:
                    parity, expected = _next_epoch()
                buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.GROUP_DONE), fx.Int32), fx.Int32(0),
                    fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(expected_t, parity, expected, cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(parity_t, fx.Int32(0), parity, cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.LAUNCH_EPOCH), fx.Int32), fx.Int32(entry_slot),
                    launch_epoch, cache_modifier=_SC0_SC1_CACHE)
                if const_expr(v41_shared):
                    # Every CTA made its last shared claims before its ticket.
                    for head in range_constexpr(_SH_HEAD, _SH_XQ_DONE + 1):
                        buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.SH_SYNC), fx.Int32), fx.Int32(head),
                            fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)

        if const_expr(SPLIT_IN):
            if producer & (producer_slot < fx.Int32(fz_npes)):
                _ingest_work(payload_parity, payload_expected, running_half, producer_slot)
                _stamp(ST["prod"])
        elif const_expr(not PROD_EARLY & 1):
            if producer:
                if const_expr(STAMPS):
                    _stamp(ST["pent"])
                _producer_work(payload_parity, payload_expected, running_half, producer_slot, False)
        if const_expr(not PLAN_FAST & 2):
            if owner:
                emit_direct_fixed_slot_finalize(
                    fz_npes=fz_npes, fz_epr=fz_epr, fz_cap=fz_cap, fz_tile_m=fz_tile_m, fz_k=fz_k, addr_disp=addr_disp,
                    parity=payload_parity, expected=payload_expected,
                    plan_nv=(_disp_ptr(DispatchSlot.PLAN_NV), launch_epoch), uniform=head_uniform,
                    running_half=running_half, stream_w=stream_w, local_counts=LOCAL_COUNTS, fz_mtpr=fz_mtpr,
                )
                _stamp(ST["fin"])
        # The rows sit in the token-row region (row source rank * mtpr + token) and GEMM1 maps its tile rows through
        # the srcmap; the region offsets are read past the plan. A constant bound keeps the A buffer resource scalar.
        x_bytes = fx.Int32(_TOKEN_REGION_END)
        # i32 LDS bases of the plan tables; plan_ptr addresses their entries.
        incl_base = fx.Int32(fx.ptrtoint(lds.plan_incl.ptr))
        count_base = fx.Int32(fx.ptrtoint(lds.plan_count.ptr))
        src_base = fx.Int32(fx.ptrtoint(lds.plan_src.ptr))

        def plan_ptr(base, i):
            return lds_typed_ptr(base + i * fx.Int32(4), T.i32, align=4)

        def expert_ballot(base, index, low16=False):
            # The number of experts whose inclusive count (the LDS table at base) is <= index: one lane an
            # expert slot, a ballot per 64 slots. Raw ballot / readfirstlane: FlyDSL has no wave vote API.
            # low16 (pair_plan): the count is the low half of the word.
            lane = tid & fx.Int32(63)
            if const_expr((G1_PAIR or PAIR_PLAN) and not a_fp4):
                # index >= 0, so this adds 0: the table addresses are computed per lookup, not held across the
                # FP8 pair unit (which has no register for them).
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

        def _g1_cm(w_cm):
            # g1_cache_follow: the output through the cache, the weight scales by the body's weight policy.
            return {"q_cm": 0, "sw_cm": 3 if w_cm else 0} if g1_cache_follow else {}

        ring_g1 = {cm: make_ring_gemm1(gate_step=FS_GATE_STEP, a_fp4=a_fp4, model_dim=model_dim, inter_dim=inter_dim, tile_n=tile_n,
            nw=NUM_WAVES, bm=sort_block_m, pf=ring_pf1, nbuf=ring_nb1, w_cm=cm, swiglu_limit=swiglu_limit,
            act=act, tight=G1_TIGHT, swiglu_alpha=swiglu_alpha, **_g1_cm(cm))
            for cm in {b_cache_modifier, 0}}
        # An m-tile of at most half the rows is its expert's only one: its half-height bodies stream the weights.
        ring_g1_half = make_ring_gemm1(gate_step=FS_GATE_STEP, a_fp4=a_fp4, model_dim=model_dim, inter_dim=inter_dim, tile_n=tile_n,
            nw=NUM_WAVES, bm=half_rows, pf=ring_pf1, nbuf=ring_nb1, w_cm=b_cache_modifier,
            swiglu_limit=swiglu_limit, act=act, tile_rows=sort_block_m, tight=G1_TIGHT, swiglu_alpha=swiglu_alpha,
            **_g1_cm(b_cache_modifier)) if half_rows else None
        ring_g1_sk = make_ring_gemm1(a_fp4=a_fp4, model_dim=model_dim, inter_dim=inter_dim, tile_n=tile_n,
            nw=NUM_WAVES, bm=sort_block_m, pf=ring_pf1, nbuf=ring_nb1, w_cm=b_cache_modifier,
            swiglu_limit=swiglu_limit, act=act, tight=G1_TIGHT, swiglu_alpha=swiglu_alpha, k_split=G1_SK,
            **_g1_cm(b_cache_modifier)) if G1_SK else None
        # pair_plan: the pair body streams W1 as the single bodies do (bit 4: through the cache).
        pair_cm = b_cache_modifier if PAIR_PLAN and not PAIR_PLAN & 4 else 0
        ring_g1_pair = make_ring_gemm1(gate_step=FS_GATE_STEP, a_fp4=a_fp4, model_dim=model_dim, inter_dim=inter_dim, tile_n=tile_n,
            nw=NUM_WAVES, bm=2 * sort_block_m, pf=ring_pfp, nbuf=ring_nbp, w_cm=pair_cm, swiglu_limit=swiglu_limit,
            act=act, tile_rows=sort_block_m, tight=G1_TIGHT, swiglu_alpha=swiglu_alpha,
            **_g1_cm(pair_cm), **({"w_gap": PAIR_WGAP} if PAIR_WGAP else {}),
            **({"a_ahead": True} if PAIR_PLAN & 64 else {})) if G1_PAIR or PAIR_PLAN else None
        ring_g2_start, ring_g2_run = make_ring_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=sort_block_m,
            bn=g2_bn, nw=NUM_WAVES, pf=ring_pf2, nbuf=ring_nb2)
        ring_g2_run_half = make_ring_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=half_rows, bn=g2_bn,
            nw=NUM_WAVES, pf=ring_pf2, nbuf=ring_nb2, tile_rows=sort_block_m)[1] if half_rows else None
        ring_srcmap = ptr_buf_tensor(fx.Int64(comm_ops.wave_uniform_i64(_slot_meta_ptr(
            SPLIT_MAP_SLOT if SPLIT_PACK else DispatchSlot.G2_STIDS))), fx.Int32)
        lds_i8 = fx.recast_iter(fx.Int8, lds.pool.ptr)

        a_g2_cnt = _sgpr_ptr(DispatchSlot.G2_CNT)
        a_g2_ready = _sgpr_ptr(DispatchSlot.G2_READY)
        g2_lane = tid % fx.Int32(64)
        g2_wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.pool.ptr))
        g2_scratch = lds_typed_ptr(fx.Int32(g2_scratch_off), T.i32, align=4)

        first_local = fx.Int32(0)
        nv_ptr = lds_typed_ptr(fx.Int32(g2_scratch_off + 4), T.i32, align=4)
        fs_gate_kw = {}
        if const_expr(FRONT_SPLIT):
            # front_split: a GEMM1 unit's gate (gemm_ring GATE_AHEAD): lane p < npes of each wave loads source p's
            # flag a few K steps ahead, past L2 (a plain load: no wait follows it); before the activation loads of
            # the phase-2 chunks the wave goes on if every one is final, else spins (volatile) until they are.
            fs_done_a = _sgpr_ptr(DispatchSlot.COUNT_DONE)
            fs_done_t = ptr_buf_tensor(fs_done_a, fx.Int32)

            fs_lane = tid & fx.Int32(63)
            fs_index = payload_parity * fx.Int32(fz_npes) + (fs_lane < fx.Int32(fz_npes)).select(
                fs_lane, fx.Int32(fz_npes - 1))

            def _fs_gate_pre():
                return fx.Int32(buf_copy_load(fs_done_t, fs_index, cache_modifier=_SC0_SC1_CACHE))

            def _fs_gate_check(v):
                if const_expr(TAIL_CTL & 4):
                    _tl_need()
                if _fs_count(v, payload_expected, fz_npes) != fx.Int32(fz_npes):
                    if const_expr(STAMPS):
                        _stamp(ST["fsw"])
                    if const_expr(SDMA_TAIL):
                        waited = _tl_wait_final(fs_done_a + fx.Int64(fs_index) * fx.Int64(4), payload_expected,
                            payload_expected * fx.Int32(2) + payload_parity)
                    else:
                        waited = _fs_wait_final(fs_done_a + fx.Int64(fs_index) * fx.Int64(4), payload_expected,
                            fz_npes)
                    if const_expr(STAMPS):
                        _stamp(ST["fsx"])
                        _stamp(ST["fsv"], waited)

            def _fs_gate_skip(v):
                # tail_ctl bit 0 (test): GEMM1 does not wait for the tail.
                pass

            fs_gate_kw = {"gate": (_fs_gate_pre, _fs_gate_skip if const_expr(TAIL_CTL & 1) else _fs_gate_check)}
        if const_expr(W1_TOUCH or PG_TOUCH):
            # Word 1 of the work word: the CTA's first claim, for the touch waves.
            wt_word = lds_typed_ptr(fx.Int32(fx.ptrtoint(lds.work_word.ptr)) + fx.Int32(4), T.i32, align=4)

        if const_expr(PG_TOUCH):

            def _pg_touch(claim):
                # The regions (address, bytes) and one dword a stride of each, over the touch threads of the XCD's
                # first PG_CTAS claimers.
                regions = []
                if const_expr(PG_TOUCH & 1):
                    regions += [(sh_args[4], model_dim * inter_dim), (sh_args[5], model_dim * inter_dim // 32)]
                if const_expr(PG_TOUCH & 2):
                    regions += [(sh_args[2], 2 * inter_dim * model_dim),
                        (sh_args[3], 2 * inter_dim * model_dim // 32)]
                if const_expr(PG_TOUCH & 4):
                    w2_addr = (_disp_ptr(DispatchSlot.G2_BQ), _disp_ptr(DispatchSlot.G2_BSCALE)) if const_expr(
                        w2_ptrs is None) else w2_ptrs[:2]
                    regions += [(w2_addr[0], fz_epr * model_dim * inter_dim // 2),
                        (w2_addr[1], fz_epr * model_dim * inter_dim // 32)]
                stride = (2 << 20) if PG_TOUCH & 8 else (64 << 10)
                nt = (NUM_WAVES - 1) * 64
                t = claim * fx.Int32(nt) + tid - fx.Int32(64)
                acc = fx.Int32(0)
                if claim < fx.Int32(PG_CTAS):
                    for base, nbytes in regions:
                        n = ceildiv(nbytes, stride)
                        buf = ptr_buf_tensor(fx.Int64(comm_ops.wave_uniform_i64(base)), fx.Int32)
                        for i in range_constexpr(ceildiv(n, PG_CTAS * nt)):
                            q = t + fx.Int32(i * PG_CTAS * nt)
                            q = (q < fx.Int32(n)).select(q, fx.Int32(n - 1))
                            acc = acc ^ buf_copy_load(buf, q * fx.Int32(stride // 4))
                if const_expr(PG_TOUCH & 16):
                    # Lines of the shared gate_up (and scales): XCD x touches its eighth, one dword a 128 B line.
                    xcd = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
                    if claim < fx.Int32(PG_LCTAS):
                        for base, nbytes in ((sh_args[2], 2 * inter_dim * model_dim),
                                (sh_args[3], 2 * inter_dim * model_dim // 32)):
                            n8 = ceildiv(ceildiv(nbytes, 128), 8)
                            buf = ptr_buf_tensor(fx.Int64(comm_ops.wave_uniform_i64(base)), fx.Int32)
                            for i in range_constexpr(ceildiv(n8, PG_LCTAS * nt)):
                                q = t + fx.Int32(i * PG_LCTAS * nt)
                                q = (q < fx.Int32(n8)).select(q, fx.Int32(n8 - 1))
                                line = xcd * fx.Int32(n8) + q
                                line = (line < fx.Int32(ceildiv(nbytes, 128))).select(line,
                                    fx.Int32(ceildiv(nbytes, 128) - 1))
                                acc = acc ^ buf_copy_load(buf, line * fx.Int32(32))
                # The loads feed a store that never runs (no launch has this epoch), so they stay.
                if (acc == fx.Int32(0x5EED5EED)) & (launch_epoch == fx.Int32(-0x7FFFFFFF)):
                    fx.ptr_store(acc, wt_word)

        if const_expr(W1_TOUCH):

            def _w1_touch(claim):
                # The predicted first unit (see W1_TOUCH): the claim's position in its XCD's slice of
                # fz_epr * N_TILES units, g1_rev applied.
                spec = fz_epr * N_TILES
                cut = 4 if N_TILES % 4 == 0 else 2
                shard = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
                lo = ((shard * fx.Int32(spec)) // fx.Int32(8)) & fx.Int32(-cut)
                hi = (((shard + fx.Int32(1)) * fx.Int32(spec)) // fx.Int32(8)) & fx.Int32(-cut)
                pos = claim
                if const_expr(G1_REV):
                    rev_n = (hi - lo < fx.Int32(G1_REV)).select(hi - lo, fx.Int32(G1_REV))
                    pos = (claim < rev_n).select(rev_n - fx.Int32(1) - claim, claim)
                unit = lo + pos
                e = unit // fx.Int32(N_TILES)
                n = unit - e * fx.Int32(N_TILES)
                blk = e * fx.Int32(2 * inter_dim // 16) + n * fx.Int32(tile_n // 16)
                t = tid - fx.Int32(64)
                nt = (NUM_WAVES - 1) * 64
                # W1: tile_n / 16 blocks of 16 rows, 1 KiB a block a step (256 dwords), 8 lines of 128 B.
                lines = W1_STEPS * (tile_n // 16) * 8
                wt = ptr_buf_tensor(w, fx.Int32)
                acc = fx.Int32(0)
                if claim < hi - lo:
                    for i in range_constexpr(ceildiv(lines, nt)):
                        q = t + fx.Int32(i * nt)
                        q = (q < fx.Int32(lines)).select(q, q - fx.Int32(lines))
                        r = q & fx.Int32(tile_n // 16 * 8 - 1)
                        idx = (blk + (r >> fx.Int32(3))) * fx.Int32(2 * model_dim) + (
                            q // fx.Int32(tile_n // 16 * 8)) * fx.Int32(256) + (r & fx.Int32(7)) * fx.Int32(32)
                        acc = acc ^ buf_copy_load(wt, idx)
                    # Scales: tile_n / 32 blocks of 32 rows, 256 B a block a step pair (2 lines).
                    s_lines = ceildiv(W1_STEPS, 2) * (tile_n // 32) * 2
                    if t < fx.Int32(s_lines):
                        r = t & fx.Int32(tile_n // 32 * 2 - 1)
                        idx = ((blk >> fx.Int32(1)) + (r >> fx.Int32(1))) * fx.Int32(model_dim // 4) + (
                            t // fx.Int32(tile_n // 32 * 2)) * fx.Int32(64) + (r & fx.Int32(1)) * fx.Int32(32)
                        acc = acc ^ buf_copy_load(ptr_buf_tensor(scale_w, fx.Int32), idx)
                # The loads feed a store that never runs (no launch has this epoch), so they stay.
                if (acc == fx.Int32(0x5EED5EED)) & (launch_epoch == fx.Int32(-0x7FFFFFFF)):
                    fx.ptr_store(acc, wt_word)

        if const_expr(W2S):
            # Words 4-9 of the work word: W2, its scale and the output pointer (w2_args; else the scale only), which
            # GEMM2 and the combine reload from there. Read at the front, the launch arguments would otherwise stay
            # in SGPRs through GEMM1 (its K loop rescheduled).
            def _w2s_word(i):
                return lds_typed_ptr(fx.Int32(fx.ptrtoint(lds.work_word.ptr)) + fx.Int32(16 + 8 * i), T.i64, align=8)

            def _w2s_late(i):
                return fx.Int64(comm_ops.wave_uniform_i64(fx.Int64(fx.ptr_load(_w2s_word(i)))))

            def _w2s_touch(sw_ptr):
                # The XCD's GEMM1 slice as in w1_touch; its experts' W2 scales are contiguous (model_dim / 32 rows of
                # inter_dim bytes an expert). The chosen CTAs of an XCD share its lines by their index wi >> 3.
                spec = fz_epr * N_TILES
                cut = 4 if N_TILES % 4 == 0 else 2
                shard = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
                lo = ((shard * fx.Int32(spec)) // fx.Int32(8)) & fx.Int32(-cut)
                hi = (((shard + fx.Int32(1)) * fx.Int32(spec)) // fx.Int32(8)) & fx.Int32(-cut)
                e_lo = lo // fx.Int32(N_TILES)
                e_lines = model_dim * inter_dim // 4096
                n_lines = ((hi + fx.Int32(N_TILES - 1)) // fx.Int32(N_TILES) - e_lo) * fx.Int32(e_lines)
                if const_expr(W2S == 3):
                    wi, n_pf = cta, launch_grid_x
                elif const_expr(W2S == 1):
                    wi, n_pf = cta - fx.Int32(dispatch_blocks + 1), launch_grid_x - 1 - dispatch_blocks
                else:
                    wi, n_pf = cta - fx.Int32(1), dispatch_blocks
                per_x = max(n_pf // 8, 1)
                lanes = per_x * (NUM_WAVES - 1) * 64
                ci = wi >> fx.Int32(3)
                g = ci * fx.Int32((NUM_WAVES - 1) * 64) + tid - fx.Int32(64)
                swb = ptr_buf_tensor(sw_ptr, fx.Int32, num_records_bytes=fz_epr * model_dim * inter_dim // 32)
                base = e_lo * fx.Int32(e_lines * 32)
                acc = fx.Int32(0)
                if (wi >= fx.Int32(0)) & (ci < fx.Int32(per_x)):
                    for r in range_constexpr(ceildiv((ceildiv(fz_epr, 8) + 1) * e_lines, lanes)):
                        q = g + fx.Int32(r * lanes)
                        acc = acc ^ buf_copy_load(swb, (q < n_lines).select(base + q * fx.Int32(32),
                            fx.Int32(0x3FFFFFF0)))
                # The loads feed a store that never runs (no launch has this epoch), so they stay.
                if (acc == fx.Int32(0x5EED5EED)) & (launch_epoch == fx.Int32(-0x7FFFFFFF)):
                    fx.ptr_store(acc, g2_scratch)

        if const_expr(v41_shared):
            # The shared expert of this rank's rows. A GEMM1 unit's activation goes past L2 (its GEMM2 units may run
            # on another XCD); the m-tile's last GEMM1 unit raises its ready epoch and rewinds its count. A GEMM2
            # unit waits for that epoch and writes its BF16 rows into the combine output, past L2, before the CTA's
            # combine ticket (the reducers add the routed sum after every flag, this rank's last).
            sh_g1 = make_shared_gemm1(model_dim=model_dim, inter_dim=inter_dim, ksplit=v41_shared,
                swiglu_limit=swiglu_limit, swiglu_alpha=swiglu_alpha, bm=sh_bm, g1_cols=sh_g1_cols,
                out_cm=_SC0_SC1_CACHE, **({"pf": sh_ring[0], "nbuf": sh_ring[1]} if sh_ring else {}),
                **({"w_cm": SH_WCM1} if SH_WCM1 else {}),
                **({"act": act} if act != "swigluoai" else {}), **({"qgroup": sh_qgroup} if sh_qgroup != 32 else {}))
            sh_g2 = make_shared_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=sh_bm, g2_cols=sh_g2_cols,
                **({"pf": sh_ring[2], "nbuf": sh_ring[3]} if sh_ring else {}),
                **({"w_cm": SH_WCM2} if SH_WCM2 else {}))
            # mori: x's MXFP8 rows for GEMM1, quantized here (4 rows a claim, a wave a row), past L2.
            sh_xq_row = make_shared_xquant(model_dim=model_dim, out_cm=_SC0_SC1_CACHE,
                **({"group": sh_qgroup} if sh_qgroup != 32 else {}))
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

            def _sh_xquant():
                # mori: claim 4 rows at a time, a wave quantizes a row; the CTA counts its rows once they are stored.
                xq_active = fx.Int32(1) == fx.Int32(1)
                while xq_active:
                    xq_base = _sh_claim(_SH_XQ) * fx.Int32(NUM_WAVES)
                    if xq_base < i32_cur_tok:
                        xq_row = xq_base + fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
                        if xq_row < i32_cur_tok:
                            sh_xq_row(
                                x=fx.Int64(addr_in_tok) + fx.Int64(xq_row) * fx.Int64(model_dim * 2),
                                xq=fx.Int64(comm_ops.wave_uniform_i64(sh_args[0])) + fx.Int64(xq_row)
                                * fx.Int64(model_dim),
                                xs=fx.Int64(comm_ops.wave_uniform_i64(sh_args[1])) + fx.Int64(xq_row)
                                * fx.Int64(model_dim // 32),
                                lane=tid & fx.Int32(63))
                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        fx.barrier()
                        if tid == fx.Int32(0):
                            xq_left = i32_cur_tok - xq_base
                            comm_ops.atomic_add_agent(_sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(_SH_XQ_DONE * 4),
                                (xq_left < fx.Int32(NUM_WAVES)).select(xq_left, fx.Int32(NUM_WAVES)))
                    fx.barrier()
                    xq_active = xq_base < i32_cur_tok

            def _sh_xquant_fixed():
                # mori sh_xq_fix: free CTA f (low half first by CU) quantizes rows 4 (f + k n_free) + wave.
                xq_half = launch_grid_x // 2
                xq_cta = fx.Int32(fx.block_idx.x)
                xq_hi = xq_cta >= fx.Int32(xq_half)
                xq_lo = xq_hi.select(xq_cta - fx.Int32(xq_half), xq_cta)
                n_free = 2 * (xq_half - dispatch_blocks - 1)
                if xq_lo > fx.Int32(dispatch_blocks):
                    xq_f = (xq_lo - fx.Int32(dispatch_blocks + 1)) * fx.Int32(2) + xq_hi.select(fx.Int32(1), fx.Int32(0))
                    xq_w = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
                    xq_n = fx.Int32(0)
                    for k in range_constexpr(ceildiv(fz_mtpr, NUM_WAVES * n_free)):
                        xq_base = (xq_f + fx.Int32(k * n_free)) * fx.Int32(NUM_WAVES)
                        xq_row = xq_base + xq_w
                        if xq_row < i32_cur_tok:
                            sh_xq_row(
                                x=fx.Int64(addr_in_tok) + fx.Int64(xq_row) * fx.Int64(model_dim * 2),
                                xq=fx.Int64(comm_ops.wave_uniform_i64(sh_args[0])) + fx.Int64(xq_row)
                                * fx.Int64(model_dim),
                                xs=fx.Int64(comm_ops.wave_uniform_i64(sh_args[1])) + fx.Int64(xq_row)
                                * fx.Int64(model_dim // 32),
                                lane=tid & fx.Int32(63))
                        xq_left = i32_cur_tok - xq_base
                        xq_left = (xq_left < fx.Int32(0)).select(fx.Int32(0), xq_left)
                        xq_n = xq_n + (xq_left < fx.Int32(NUM_WAVES)).select(xq_left, fx.Int32(NUM_WAVES))
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    if (tid == fx.Int32(0)) & (xq_n > fx.Int32(0)):
                        comm_ops.atomic_add_agent(_sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(_SH_XQ_DONE * 4), xq_n)

            def _sh_g1_unit(sh_u):
                sh_x, sh_xs, sh_gu, sh_gus = (fx.Int64(comm_ops.wave_uniform_i64(a)) for a in sh_args[:4])
                sh_sync = _sgpr_ptr(DispatchSlot.SH_SYNC)
                sh_m1 = sh_u // fx.Int32(sh_n1)
                # mori: every row of x quantized (written past L2) before the unit's loads.
                if tid == fx.Int32(0):
                    comm_ops.wait_i32_until_equals(sh_sync + fx.Int64(_SH_XQ_DONE * 4), i32_cur_tok)
                fx.barrier()
                comm_ops.invalidate_l1()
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
                sh_out = _sgpr_ptr(DispatchSlot.FC_OUT) if const_expr(w2_ptrs is None) else fx.Int64(
                    comm_ops.wave_uniform_i64(w2_ptrs[2]))
                sh_g2(lds_base=lds_base_i32, lds_i8=lds_i8, q=_sgpr_ptr(DispatchSlot.SH_ACT),
                    qs=_sgpr_ptr(DispatchSlot.SH_ACT_SCALE), w=sh_dn, sw=sh_dns, out=sh_out,
                    m_tile=sh_m2, n_tile=sh_v - sh_m2 * fx.Int32(sh_n2), rows=i32_cur_tok, out_cm=_SC0_SC1_CACHE)
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)

            def _sh_gemm1():
                _stamp(ST["sh1s"])
                if const_expr(SH_XQ_FIX):
                    _sh_xquant_fixed()
                else:
                    _sh_xquant()
                _stamp(ST["sh1q"])
                sh_active = fx.Int32(1) == fx.Int32(1)
                while sh_active:
                    sh_u = _sh_claim(_SH_HEAD)
                    if sh_u < sh_g1_units:
                        _sh_g1_unit(sh_u)
                    fx.barrier()
                    sh_active = sh_u < sh_g1_units
                _stamp(ST["sh1e"])

            def _sh_gemm2():
                _stamp(ST["sh2s"])
                sh_active = fx.Int32(1) == fx.Int32(1)
                while sh_active:
                    sh_v = _sh_claim(_SH_HEAD2)
                    if sh_v < sh_g2_units:
                        _sh_g2_unit(sh_v)
                    fx.barrier()
                    sh_active = sh_v < sh_g2_units
                _stamp(ST["sh2e"])

            # Workgroups b and b + grid / 2 share a CU. A GEMM1 unit on a producer's CU slows its sends, and the
            # source flag waits for the slowest producer: the units go to the CTAs of the CUs without a producer,
            # or to every CTA when those would need more than v41_sh_free (_SH_FREE_ROUNDS) turns each.
            if const_expr(SDMA_TAIL):
                # The tail posts go before the poster CTAs' shared GEMM1 units.
                if (tid == fx.Int32(64)) & (fx.Int32(fx.block_idx.x) >= fx.Int32(launch_grid_x - fz_npes + 1)):
                    _tl_post(fx.Int32(launch_grid_x - 1) - fx.Int32(fx.block_idx.x), payload_parity, payload_expected)
            sh_half = launch_grid_x // 2
            sh_free_ctas = 2 * (sh_half - planner_blocks - dispatch_blocks) if grid_mult == 2 else 0
            if const_expr(sh_free_ctas > 0):
                sh_mate = (cta < fx.Int32(sh_half)).select(cta + fx.Int32(sh_half), cta - fx.Int32(sh_half))
                sh_free = (cta > fx.Int32(dispatch_blocks)) & (sh_mate > fx.Int32(dispatch_blocks))
                if const_expr(SH_PROD_XCD):
                    sh_lo = (cta < fx.Int32(sh_half)).select(cta, sh_mate)
                    sh_xcd = sh_lo & fx.Int32(7)
                    sh_free = ((sh_xcd == fx.Int32(0)) | (sh_xcd > fx.Int32(sh_prod_xcds))) & (sh_lo != fx.Int32(0))
                if sh_free | (sh_g1_units > fx.Int32(v41_sh_free * sh_free_ctas)):
                    _sh_gemm1()
            else:
                _sh_gemm1()

        def _local_plan(first_claim):
            # Wave 0: wait for every source as the plan CTA does, then build this CTA's plan table in LDS. The
            # counts are final once the sources are done; they are read past L2 (the last WG of the launch
            # that used them before zeroed them). Returns the plan word's low half.
            lane = tid & fx.Int32(63)

            def _running_addr():
                a_running = _disp_ptr(DispatchSlot.RUNNING)
                if const_expr(tok_counters):
                    a_running = a_running + fx.Int64(running_half) * fx.Int64(half_counts * 4)
                return a_running

            def _sources_acquire():
                a_done = _disp_ptr(DispatchSlot.COUNT_DONE)
                for source in range(lane, fz_npes, 64):
                    done_index = payload_parity * fx.Int32(fz_npes) + source
                    if const_expr(SDMA_TAIL):
                        # sdma_tail: a phase-1 flag only from a source whose S covers this rank's ungated chunks.
                        _wait_fs_tagged(a_done + fx.Int64(done_index) * fx.Int64(4), payload_expected, SDMA_TAIL)
                    elif const_expr(FRONT_SPLIT):
                        # front_split: the source's phase-1 flag (counts final) or its final one.
                        _wait_i32_either(a_done + fx.Int64(done_index) * fx.Int64(4), payload_expected,
                            payload_expected - fx.Int32(_FS_FLAG_OFF))
                    else:
                        comm_ops.wait_i32_until_equals(a_done + fx.Int64(done_index) * fx.Int64(4), payload_expected)
                _stamp(ST["src"])
                if const_expr(coh >= 2):
                    # mori coh 2: system acquire after the source-flag wait.
                    comm_ops.fence_system_acquire()
                else:
                    comm_ops.invalidate_l1()

            count_in = None
            if const_expr(PLAN_FAST & 1):
                # mori plan_fast: the XCD's first claimer waits for the sources and leaves the counts, tagged with
                # the launch epoch, in its XCD's record (written through); the XCD's other CTAs read the record.
                safe = (lane < fx.Int32(fz_epr)).select(lane, fx.Int32(0))
                rec = fx.Int64(comm_ops.wave_uniform_i64(_disp_ptr(DispatchSlot.SH_SYNC))) + fx.Int64(
                    fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)) * fx.Int64(PLAN_REC_STRIDE)
                if const_expr(v41_shared or SH_REC):
                    rec = rec + fx.Int64(PLAN_REC_SHARED_OFF)
                count_in = fx.Int32(0)
                if fx.Int32(rocdl.readfirstlane(T.i32, first_claim)) == fx.Int32(0):
                    _sources_acquire()
                    count_in = fx.Int32(buf_copy_load(ptr_buf_tensor(_running_addr(), fx.Int32), safe,
                        cache_modifier=_SC0_SC1_CACHE))
                    if lane < fx.Int32(fz_epr):
                        buf_copy_store(ptr_buf_tensor(rec, fx.Int64), lane, (fx.Int64(launch_epoch) << fx.Int64(32))
                            | (fx.Int64(count_in) & fx.Int64(0xFFFFFFFF)), fx.Int64, cache_modifier=_SC0_SC1_CACHE)
                    _stamp(ST["rec"])
                else:
                    rec_addr = rec + fx.Int64(safe) * fx.Int64(8)
                    seen = _load_i64_agent(rec_addr)
                    while fx.Int32(seen >> fx.Int64(32)) != launch_epoch:
                        seen = _load_i64_agent(rec_addr)
                    _stamp(ST["src"])
                    if const_expr(coh >= 2):
                        comm_ops.fence_system_acquire()
                    else:
                        comm_ops.invalidate_l1()
                    count_in = fx.Int32(seen & fx.Int64(0xFFFFFFFF))
                a_running = None
            else:
                _sources_acquire()
                a_running = _running_addr()
            chunks, total_tiles, routed_rows, max_count, _overflow, no_overflow = _plan_counts(
                a_running, lane, fz_epr, fz_cap, fz_tile_m, count_cm=_SC0_SC1_CACHE,
                sources=fz_npes if LOCAL_COUNTS else 0, fz_mtpr=fz_mtpr, count_in=count_in)
            hot_expert = max_count >= fx.Int32(_HOT_EXPERT_MIN_ROWS)
            plan_low = _plan_flag(no_overflow, total_tiles, hot_expert, routed_rows, fz_tile_m, fz_k, stream_w)
            if const_expr(N_MAJOR):
                if const_expr(SKEW_ROWS):
                    hot_expert = max_count >= fx.Int32(SKEW_ROWS)
                plan_low = plan_low | hot_expert.select(fx.Int32(1 << _PLAN_SKEW_BIT), fx.Int32(0))
            item_carry = fx.Int32(0) if const_expr(PAIR_PLAN) else None
            pair_carry = fx.Int32(0) if const_expr(PAIR_PLAN & 8) else None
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
                    if const_expr(PAIR_PLAN & 8):
                        # Pairs from the first experts on, as many as take the units to one round.
                        pair_scan = _wave_inclusive_scan_i32(pairs, lane)
                        need = total_tiles - fx.Int32(launch_grid_x // N_TILES) - pair_carry - pair_scan + pairs
                        need = (need > fx.Int32(0)).select(need, fx.Int32(0))
                        pair_carry = pair_carry + fx.Int32(fx.rocdl.readlane(T.i32, pair_scan, 63))
                        pairs = (need < pairs).select(need, pairs)
                    item_scan = _wave_inclusive_scan_i32(num_expert_tiles - pairs, lane)
                    fx.ptr_store((item_scan + item_carry) | (pairs << fx.Int32(16)), plan_ptr(src_base, slot))
                    item_carry = item_carry + fx.Int32(fx.rocdl.readlane(T.i32, item_scan, 63))
                if const_expr(LOCAL_COUNTS):
                    for src in range_constexpr(1, fz_npes):
                        fx.ptr_store(before[src], plan_ptr(src_base, slot * fx.Int32(fz_npes) + fx.Int32(src)))
            return plan_low
        def _gh_addr():
            # g1_hand bit 32: this XCD's position mask (work-head words 128 + 16 x, off the counters' lines; zeroed by
            # _retire).
            return a_work_head + fx.Int64(fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)) * fx.Int64(64) + fx.Int64(512)

        def _gh_or(bits):
            # (fetch-or: the claims)
            ptr = comm_ops._to_ptr_global(_gh_addr(), fx.Int64, 8)
            return fx.Int64(fx.atomic_or(ptr, fx.Int64(bits), syncscope=fx.rocdl.SyncScope.Agent))

        def _gh_pos():
            # g1_hand: the CTA's static position (bits 64 / 128: test faults, see G1_HAND).
            gb = fx.Int32(fx.block_idx.x)
            gj = gb >> fx.Int32(3)
            if const_expr(G1_HAND & 64):
                gj = ((gj & fx.Int32(7)) == fx.Int32(5)).select(gj - fx.Int32(1), gj)
            if const_expr(G1_HAND & 128):
                gj = ((gb & fx.Int32(7)) << fx.Int32(3)) | (gb >> fx.Int32(6))
            return gj

        if tid == fx.Int32(0):
            xcd = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
            # The previous launch left the counters zeroed: the first work fetch overlaps the plan wait.
            first_local = fx.Int32(
                comm_ops.atomic_add_agent(a_work_head + fx.Int64(xcd) * fx.Int64(64), fx.Int32(1)))
            if const_expr(W1_TOUCH or PG_TOUCH):
                fx.ptr_store(first_local, wt_word)
        if const_expr(GH_SAFE):
            # g1_hand bit 32, the static claim (wave 1, off wave 0's plan path; positions 48+ never hold a unit): the
            # first CTA of this XCD to set the position's bit owns its unit. Read past the plan barrier.
            gh_won_ptr = lds_typed_ptr(fx.Int32(g2_scratch_off + 16), T.i32, align=4)
            if (tid == fx.Int32(64)) & (_gh_pos() < fx.Int32(launch_grid_x * 3 // 32)):
                gh_bit = fx.Int64(1) << fx.Int64(_gh_pos())
                fx.ptr_store(((_gh_or(gh_bit) & gh_bit) == fx.Int64(0)).select(fx.Int32(1), fx.Int32(0)), gh_won_ptr)
            elif tid == fx.Int32(64):
                fx.ptr_store(fx.Int32(0), gh_won_ptr)
        if const_expr(SDMA_TAIL and not v41_shared):
            if (tid == fx.Int32(64)) & (fx.Int32(fx.block_idx.x) >= fx.Int32(launch_grid_x - fz_npes + 1)):
                _tl_post(fx.Int32(launch_grid_x - 1) - fx.Int32(fx.block_idx.x), payload_parity, payload_expected)
        if const_expr(W1_TOUCH):
            fx.barrier()
            wt_go = tid >= fx.Int32(64)
            if const_expr(W1_TOUCH & 32):
                wt_go = wt_go & ((cta < fx.Int32(1)) | (cta > fx.Int32(dispatch_blocks)))
            if wt_go:
                _w1_touch(fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(wt_word).ir_value())))
        if const_expr(PG_TOUCH):
            if const_expr(not W1_TOUCH):
                fx.barrier()
            if tid >= fx.Int32(64):
                _pg_touch(fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(wt_word).ir_value())))
        if const_expr(W2S):
            w2s_ptrs = (None, _sgpr_ptr(DispatchSlot.G2_BSCALE), None) if const_expr(w2_ptrs is None) else tuple(
                fx.Int64(comm_ops.wave_uniform_i64(ptr)) for ptr in w2_ptrs[:3])
            if tid == fx.Int32(0):
                for i in range_constexpr(3):
                    if const_expr(w2s_ptrs[i] is not None):
                        fx.ptr_store(w2s_ptrs[i], _w2s_word(i))
            if tid >= fx.Int32(64):
                _w2s_touch(w2s_ptrs[1])
        if tid < fx.Int32(64):
            plan_low_local = _local_plan(first_local)
            if tid == fx.Int32(0):
                fx.ptr_store(plan_low_local, nv_ptr)
        fx.barrier()
        _stamp(ST["plan"])
        plan_low = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(nv_ptr).ir_value()))
        num_valid = plan_low & fx.Int32((1 << (_PLAN_SKEW_BIT if N_MAJOR else _PLAN_CACHED_W_BIT)) - 1)
        # n_major: the rank has a hot expert (its CTAs' own plan bit); every other rank runs the m-tile order.
        skew = (plan_low >> fx.Int32(_PLAN_SKEW_BIT)) & fx.Int32(1) if N_MAJOR else fx.Int32(0)
        x_token = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(token_offsets[0])))
        scale_token = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(token_offsets[1] // fx.Int64(16))))
        cached_w = (plan_low >> fx.Int32(_PLAN_CACHED_W_BIT)) & fx.Int32(1)
        num_m_tiles = ceildiv(num_valid, fx.Int32(sort_block_m))
        # The GEMM1 unit space: N_TILES units per m-tile.
        total_work = num_m_tiles * fx.Int32(N_TILES)
        if const_expr(PAIR_PLAN):
            # pair_plan: N_TILES work items per item tile (none when the plan overflowed).
            total_items = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(src_base,
                fx.Int32(plan_chunks * 64 - 1))))) & fx.Int32(0xFFFF)
            total_work = (num_m_tiles > fx.Int32(0)).select(total_items * fx.Int32(N_TILES), fx.Int32(0))

        def _deal_setup():
            # g_deal: on when every expert is one m-tile (rows 1..64); wave 1 writes the table, which the G1 loop's
            # first barrier publishes.
            dl_lane = tid & fx.Int32(63)
            dl_valid = dl_lane < fx.Int32(fz_epr)
            dl_cnt = dl_valid.select(fx.Int32(fx.ptr_load(plan_ptr(count_base, dl_valid.select(dl_lane, fx.Int32(0))))),
                fx.Int32(1))
            dl_bad = rocdl.ballot(T.i64, (dl_cnt < fx.Int32(1)) | (dl_cnt > fx.Int32(sort_block_m)))
            if (tid >> fx.Int32(6)) == fx.Int32(1):
                dl_rank = fx.Int32(0)
                for dj in range_constexpr(fz_epr):
                    dl_cj = fx.Int32(fx.rocdl.readlane(T.i32, dl_cnt, dj))
                    dl_before = (dl_cj > dl_cnt) | ((dl_cj == dl_cnt) & (dl_lane > fx.Int32(dj)))
                    dl_rank = dl_rank + dl_before.select(fx.Int32(1), fx.Int32(0))
                dl_k = dl_rank >> fx.Int32(3)
                dl_j = dl_rank & fx.Int32(7)
                dl_x = ((dl_k & fx.Int32(1)) != fx.Int32(0)).select(fx.Int32(7) - dl_j, dl_j)
                if dl_valid:
                    fx.ptr_store(dl_lane, lds_typed_ptr(fx.Int32(DEAL_OFF) + (dl_x * fx.Int32(fz_epr // 8) + dl_k)
                        * fx.Int32(4), T.i32, align=4))
            return (fx.Int32(fx.Int64(fx.math.ctpop(dl_bad))) == fx.Int32(0)) & (num_m_tiles == fx.Int32(fz_epr))

        deal_on = fx.Int32(1) == fx.Int32(1)
        if const_expr(G_DEAL):
            deal_on = _deal_setup()

        def _deal_tile(m):
            # The m-tile dealt to virtual m-tile m (wave-uniform; clamped).
            m = (m < fx.Int32(fz_epr - 1)).select(m, fx.Int32(fz_epr - 1))
            return fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lds_typed_ptr(fx.Int32(DEAL_OFF) + m * fx.Int32(4),
                T.i32, align=4))))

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
        if const_expr(SH_SLICE_W):
            slice_total = SH_SLICE_W * (8 - sh_prod_xcds) + 64 * sh_prod_xcds

            def _slice_cum(x):
                prod = x - fx.Int32(1)
                prod = (prod > fx.Int32(0)).select(prod, fx.Int32(0))
                prod = (prod < fx.Int32(sh_prod_xcds)).select(prod, fx.Int32(sh_prod_xcds))
                return (x - prod) * fx.Int32(SH_SLICE_W) + prod * fx.Int32(64)

            w_lo = ((_slice_cum(work_shard) * total_work) // fx.Int32(slice_total)) & fx.Int32(-cut_tiles)
            w_hi = ((_slice_cum(work_shard + fx.Int32(1)) * total_work) // fx.Int32(slice_total)) & fx.Int32(
                -cut_tiles)
            pos_lo = (skew != fx.Int32(0)).select(pos_lo, w_lo)
            pos_hi = (skew != fx.Int32(0)).select(pos_hi, w_hi)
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
            # Add inc finished tiles to m-tile m; the last of its N_TILES tiles raises its GEMM2 ready epoch.
            cnt_addr = a_g2_cnt + fx.Int64(m) * fx.Int64(4)
            old_cnt = fx.Int32(comm_ops.atomic_add_agent(cnt_addr, inc))
            if old_cnt + inc == fx.Int32(N_TILES):
                # One writer per m-tile and launch; GEMM2 waits for equality, so the epoch may wrap
                # (a max would stick at 0xffffffff).
                epoch = launch_epoch
                if const_expr((G1_PAIR or PAIR_PLAN) and not a_fp4):
                    # m * (m + 1) is even: adds 0, so the epoch is formed at the store instead of held in a register.
                    epoch = launch_epoch + ((m * (m + fx.Int32(1))) & fx.Int32(1))
                comm_ops.store_i32_global_agent_release(a_g2_ready + fx.Int64(m) * fx.Int64(4), epoch)
                # All counts of this launch are in: rewind to 0 for the next launch.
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
            if inc != fx.Int32(0):
                if const_expr(pair_m is None):
                    _bump_ready(m, inc)
                else:
                    _bump_ready(pair_m[0], inc)
                    if pair_m[1] >= fx.Int32(0):
                        _bump_ready(pair_m[1], inc)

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

        if const_expr(G1_SK):
            sk_last_ptr = lds_typed_ptr(fx.Int32(g2_scratch_off + 20), T.i32, align=4)

            def _sk_sum(acc, epilogue, cnt_addr, slots, piece, S):
                # A K-piece's end: its fp32 partial goes to its scratch slot; the last of the S pieces (arrival
                # counter; all on one XCD, the partials meet in its L2) sums the S slots in piece order and runs
                # the epilogue.
                def part(p):
                    return ptr_buf_tensor(slots + fx.Int64(p) * fx.Int64(G1_SK_PIECE_BYTES), fx.Float32,
                        unit_elems=4)

                flat = [(mi, c) for mi in range(len(acc)) for c in range(len(acc[mi]))]
                mine = part(piece)
                for i, (mi, c) in enumerate(flat):
                    buf_copy_store(mine, fx.Int32(i * TOTAL_THREADS) + tid, acc[mi][c], fx.Float32, 4)
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()
                if tid == fx.Int32(0):
                    old = fx.Int32(comm_ops.atomic_add_agent(cnt_addr, fx.Int32(1)))
                    last = (old == fx.Int32(S - 1)).select(fx.Int32(1), fx.Int32(0))
                    fx.ptr_store(last, sk_last_ptr)
                    if last != fx.Int32(0):
                        comm_ops.atomic_add_agent(cnt_addr, fx.Int32(-S))
                        comm_ops.invalidate_l1()
                fx.barrier()
                is_last = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(sk_last_ptr).ir_value()))
                if is_last != fx.Int32(0):
                    tot = None
                    for p in range_constexpr(S):
                        src = part(fx.Int32(p))
                        v = [buf_copy_load(src, fx.Int32(i * TOTAL_THREADS) + tid, fx.Float32, 4)
                            for i in range(len(flat))]
                        tot = v if tot is None else [a + b for a, b in zip(tot, v)]
                    n_mma = len(acc[0])
                    epilogue([[tot[mi * n_mma + c] for c in range(n_mma)] for mi in range(len(acc))])

        # The claims of the slice: its units, or with g1_sk (one round of units over the slice's CTAs, at most
        # G1_SK_MAXO left, streamed weights, their pieces one round) the first sk_ctas units whole and S pieces of
        # each other unit.
        v_work = shard_work
        if const_expr(G1_SK):
            sk_ctas = launch_grid_x // 8
            sk_o = shard_work - fx.Int32(sk_ctas)
            sk_on = (sk_o > fx.Int32(0)) & (sk_o <= fx.Int32(G1_SK_MAXO)) & (cached_w == fx.Int32(0)) & (
                sk_o * fx.Int32(G1_SK) <= fx.Int32(sk_ctas))
            v_work = sk_on.select(fx.Int32(sk_ctas) + sk_o * fx.Int32(G1_SK), shard_work)
            # (offsets in the slice of the first split unit and of the first whole unit; GEMM2's claim rotation)
            sk_ov0, sk_w0, sk_rot = fx.Int32(sk_ctas), fx.Int32(0), fx.Int32(0)
            if const_expr(G1_SK_ALT):
                sk_head = sk_on & ((work_shard & fx.Int32(1)) == fx.Int32(1))
                sk_ov0 = sk_head.select(fx.Int32(0), fx.Int32(sk_ctas))
                sk_w0 = sk_head.select(sk_o, fx.Int32(0))
                rot = ((shard_base + sk_o - fx.Int32(1)) // fx.Int32(N_TILES) + fx.Int32(1)) * fx.Int32(N_TILES)
                rot = rot - shard_base
                sk_rot = sk_head.select((rot < shard_work).select(rot, fx.Int32(0)), fx.Int32(0))
            sk_piece_ptr = lds_typed_ptr(fx.Int32(g2_scratch_off + 16), T.i32, align=4)
            sk_base = _sgpr_ptr(G1_SK_SLOT)

            def _run_piece(work, piece):
                # One K-piece of an overflow unit; its end is _sk_sum (scratch slot and counter of the unit).
                m_tile = fx.Int32(rocdl.readfirstlane(T.i32, work // fx.Int32(N_TILES)))
                n_tile = fx.Int32(rocdl.readfirstlane(T.i32, work)) - m_tile * fx.Int32(N_TILES)
                expert, tile_row_base, rows, row_stride, slot_of, _pair = plan_lookup(m_tile)
                ou = work_shard * fx.Int32(G1_SK_MAXO) + (work - shard_base - sk_ov0)
                cnt_addr = sk_base + fx.Int64(ou) * fx.Int64(4)
                slots = sk_base + fx.Int64(G1_SK_CNT_BYTES) + fx.Int64(ou) * fx.Int64(G1_SK * G1_SK_PIECE_BYTES)
                ring_g1_sk(lds_base=lds_base_i32, lds_i8=lds_i8, x=x, sx=scale_x, w=w, sw=scale_w, q=out,
                    qs=out_scale, srcmap=ring_srcmap, x_token=x_token, scale_token=scale_token, x_bytes=x_bytes,
                    expert=expert, m_tile=m_tile, n_tile=n_tile, tile_row_base=tile_row_base, rows=rows,
                    row_stride=row_stride, slot_of=slot_of, k_base=piece * fx.Int32(model_dim // 128 // G1_SK),
                    finish=lambda acc, epilogue: _sk_sum(acc, epilogue, cnt_addr, slots, piece, G1_SK))

        if const_expr(G1_HAND):
            # g1_hand, a static slice (32 < U <= 48 units, W1 streamed): the first claim is CTA j = b >> 3's own
            # position j (none when j >= U), and g1_fetch 2 / 3 (first / later pass) instead of 0 / 1 marks the slice.
            gh_r = shard_work - fx.Int32(launch_grid_x // 16)
            gh_on = (gh_r > fx.Int32(0)) & (gh_r <= fx.Int32(launch_grid_x // 32)) & (cached_w == fx.Int32(0))
            if const_expr(GH_SAFE):
                # (bit 32: a lost or no claim has no static unit, position 64)
                gh_won = fx.Int32(fx.ptr_load(gh_won_ptr))
                first_local = gh_on.select((gh_won != fx.Int32(0)).select(_gh_pos(), fx.Int32(64)), first_local)
            else:
                first_local = gh_on.select(fx.Int32(fx.block_idx.x) >> fx.Int32(3), first_local)
            g1_fetch = gh_on.select(fx.Int32(2), g1_fetch)

        def _gh_sweep(m, wait):
            # g1_hand bit 32: claim the lowest unclaimed position < U of the slice (mask m read past this CTA's last
            # unit or its lost / empty static claim); shard_work when none is left. ``wait`` (no static unit): first
            # let the static claims in, up to GH_WAIT_TICKS.
            full = (fx.Int64(1) << fx.Int64(shard_work)) - fx.Int64(1)
            if wait:
                t0 = comm_ops.memrealtime()
                pend = (m & full) != full
                while pend:
                    fx.rocdl.s_sleep(2)
                    m = _load_i64_agent(_gh_addr())
                    pend = ((m & full) != full) & (comm_ops.memrealtime() - t0 < fx.Int64(GH_WAIT_TICKS))
            pos = shard_work
            free = (m ^ fx.Int64(-1)) & full
            while free != fx.Int64(0):
                low = free & (fx.Int64(0) - free)
                old = _gh_or(low)
                won = (old & low) == fx.Int64(0)
                pos = won.select(fx.Int32(fx.Int64(fx.math.ctpop(low - fx.Int64(1)))), pos)
                free = won.select(fx.Int64(0), ((old | low) ^ fx.Int64(-1)) & full)
            return pos

        # g1_pair: the second unit of a claim that did not run as a pair, and a pair's second m-tile to count.
        carry = fx.Int32(-1)
        pend_m2 = fx.Int32(-1)
        # pair_plan: pend_m is the pending work item's item tile, carry / pend_m2 its m-tiles (pend_m2 -1: alone).
        work2_ptr = lds_typed_ptr(fx.Int32(g2_scratch_off + 8), T.i32, align=4)
        while consumer_active:
            if tid == fx.Int32(0):
                local_work = first_local
                g1_refetch = g1_fetch != fx.Int32(0)
                if const_expr(G1_HAND):
                    g1_refetch = g1_fetch == fx.Int32(1)
                g1_head = a_work_head + fx.Int64(work_shard) * fx.Int64(64)
                if const_expr(G1_PAIR_FIRST):
                    g1_refetch = g1_refetch | (skew != fx.Int32(0))
                    g1_head = g1_head + fx.Int64((skew != fx.Int32(0)).select(fx.Int32(16), fx.Int32(0)))
                gh_sweep = fx.Int32(0)
                gh_m = fx.Int64(0)
                if const_expr(GH_SAFE):
                    # bit 32: past a unit, or without a static one, read the position mask (a load, waited on past
                    # the count's atomic: one round trip for both).
                    gh_sweep = ((g1_fetch == fx.Int32(3)) | ((g1_fetch == fx.Int32(2)) & (local_work >= shard_work))
                        ).select(fx.Int32(1), fx.Int32(0))
                    if gh_sweep != fx.Int32(0):
                        gh_m = _load_i64_agent(_gh_addr())
                if g1_refetch:
                    if const_expr(G2_EARLY_K > 0):
                        local_work = shard_work
                        claim = g1_leave == fx.Int32(0)
                        claim_units = fx.Int32(1)
                        if const_expr(G1_PAIR):
                            claim = claim & (carry < fx.Int32(0))
                            claim_units = (skew != fx.Int32(0)).select(fx.Int32(2), fx.Int32(1))
                        if claim:
                            local_work = fx.Int32(comm_ops.atomic_add_agent(g1_head, claim_units))
                    else:
                        local_work = fx.Int32(
                            comm_ops.atomic_add_agent(
                                a_work_head + fx.Int64(work_shard) * fx.Int64(64), fx.Int32(1)
                            )
                        )
                # Count the previous tile of this CTA (its stores completed before the loop-end barrier)
                # next to the work fetch, so the two atomics share one round trip.
                if pend_m >= fx.Int32(0):
                    if const_expr(PAIR_PLAN):
                        _count_tile(pend_m, (carry, pend_m2))
                    else:
                        _count_tile(pend_m)
                if const_expr(G1_PAIR):
                    if pend_m2 >= fx.Int32(0):
                        _count_tile(pend_m2)
                if const_expr(GH_SAFE):
                    # A static slice: past the CTA's own position, only units no one claimed.
                    if gh_sweep != fx.Int32(0):
                        local_work = _gh_sweep(gh_m, g1_fetch == fx.Int32(2))
                elif const_expr(G1_HAND):
                    # A static slice: no GEMM1 work past the CTA's own position.
                    local_work = (g1_fetch == fx.Int32(3)).select(shard_work, local_work)
                unit = shard_base + local_work
                if const_expr(G1_REV):
                    rev_n = (shard_work < fx.Int32(G1_REV)).select(shard_work, fx.Int32(G1_REV))
                    unit = shard_base + (local_work < rev_n).select(rev_n - fx.Int32(1) - local_work, local_work)
                if const_expr(N_MAJOR):
                    # Only a rank with a hot expert pays for the reordering.
                    if skew != fx.Int32(0):
                        unit = _n_major_unit(unit, shard_base, shard_end, N_TILES)
                work = (local_work < shard_work).select(unit, total_work)
                if const_expr(G1_SK):
                    # Claims past the slice's CTAs: S pieces of each remaining unit.
                    sk_p = local_work - fx.Int32(sk_ctas)
                    sk_is = sk_on & (sk_p >= fx.Int32(0))
                    sk_u = sk_is.select(sk_ov0 + (sk_p >> fx.Int32(G1_SK.bit_length() - 1)), local_work + sk_w0)
                    work = (local_work < v_work).select(shard_base + sk_u, total_work)
                    fx.ptr_store(sk_is.select(sk_p & fx.Int32(G1_SK - 1), fx.Int32(-1)), sk_piece_ptr)
                if const_expr(G1_PAIR):
                    # The claim's second unit (a 2-unit claim past the first fetch), or the carried one alone.
                    second = fx.Int32(-1)
                    pair_fetch = g1_fetch != fx.Int32(0)
                    if const_expr(G1_PAIR_FIRST):
                        pair_fetch = pair_fetch | (skew != fx.Int32(0))
                    if (skew != fx.Int32(0)) & pair_fetch & (carry < fx.Int32(0)) & (
                            local_work + fx.Int32(1) < shard_work):
                        second = _n_major_unit(
                            shard_base + local_work + fx.Int32(1), shard_base, shard_end, N_TILES)
                    work = (carry >= fx.Int32(0)).select(carry, work)
                    fx.ptr_store(second, work2_ptr)
                # The shard's GEMM2 units follow its GEMM1 units on the same counter: the fetch that ends
                # GEMM1 is this CTA's first GEMM2 unit.
                fx.ptr_store(local_work - v_work, g2_scratch)
                fx.ptr_store(Vec.from_elements([work], fx.Int32), work_scratch)
            fx.barrier()
            work = Vec(work_scratch_view.load())[0]
            has_work = (work < total_work).select(fx.Int32(1), fx.Int32(0))
            if const_expr(G_DEAL):
                dw_m = fx.Int32(rocdl.readfirstlane(T.i32, work)) // fx.Int32(N_TILES)
                work = (deal_on & (has_work != fx.Int32(0))).select(
                    work + (_deal_tile(dw_m) - dw_m) * fx.Int32(N_TILES), work)
            if const_expr(G1_SK):
                sk_piece = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(sk_piece_ptr).ir_value()))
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
                    if const_expr(STAMPS):
                        st_s = _clock_lo()
                    paired = _run_tile(work, work2 == work + fx.Int32(N_TILES), g1_cached)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    if const_expr(STAMPS):
                        st_e = _clock_lo()
                        _stamp_unit_vals(STAMP_G1_LOG, work, st_s, st_e, paired)
                        if paired != fx.Int32(0):
                            _stamp_unit_vals(STAMP_G1_LOG, work + fx.Int32(N_TILES), st_s, st_e, fx.Int32(2))
                pend_m2 = (paired != fx.Int32(0)).select(work // fx.Int32(N_TILES) + fx.Int32(1), fx.Int32(-1))
                carry = ((has_work != fx.Int32(0)) & (paired == fx.Int32(0))).select(work2, fx.Int32(-1))
            elif const_expr(PAIR_PLAN):
                # The item's m-tiles, looked up by every lane (a CTA without work looks up a clamped one).
                item_pt = fx.Int32(rocdl.readfirstlane(T.i32, work // fx.Int32(N_TILES)))
                item_m, item_two = item_m0(item_pt)
                if has_work != fx.Int32(0):
                    if const_expr(STAMPS):
                        st_s = _clock_lo()
                    _run_tile(work, use_cached=g1_cached, item=(item_pt, item_m, item_two))
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    if const_expr(STAMPS):
                        # Logged by m-space unit id; flag 1 / 2 on a pair's two m-tiles.
                        st_e = _clock_lo()
                        st_u = item_m * fx.Int32(N_TILES) + work - item_pt * fx.Int32(N_TILES)
                        _stamp_unit_vals(STAMP_G1_LOG, st_u, st_s, st_e, item_two.select(fx.Int32(1), fx.Int32(0)))
                        if item_two:
                            _stamp_unit_vals(STAMP_G1_LOG, st_u + fx.Int32(N_TILES), st_s, st_e, fx.Int32(2))
                carry = item_m
                pend_m2 = item_two.select(item_m + fx.Int32(1), fx.Int32(-1))
            else:
                if has_work != fx.Int32(0):
                    # (stamps: a piece logs at row STAMP_MAX_UNITS / 2 + unit * 8 + piece)
                    st_row = work
                    if const_expr(G1_SK and STAMPS):
                        st_row = (sk_piece >= fx.Int32(0)).select(
                            fx.Int32(STAMP_MAX_UNITS // 2) + work * fx.Int32(8) + sk_piece, work)
                    _stamp_unit(STAMP_G1_LOG, st_row, 1)
                    if const_expr(G1_SK):
                        if sk_piece >= fx.Int32(0):
                            _run_piece(work, sk_piece)
                        else:
                            _run_tile(work, use_cached=g1_cached)
                    else:
                        _run_tile(work, use_cached=g1_cached)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    _stamp_unit(STAMP_G1_LOG, st_row, 2)
            if const_expr(G1_SK):
                # A split unit counts toward its m-tile once, by its last piece.
                sk_last = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(sk_last_ptr).ir_value()))
                sk_count = (sk_piece < fx.Int32(0)) | (sk_last != fx.Int32(0))
                pend_m = ((has_work != fx.Int32(0)) & sk_count).select(work // fx.Int32(N_TILES), fx.Int32(-1))
            else:
                pend_m = (has_work != fx.Int32(0)).select(work // fx.Int32(N_TILES), fx.Int32(-1))
            consumer_active = has_work != fx.Int32(0)
            if const_expr(G1_HAND):
                g1_fetch = (g1_fetch >= fx.Int32(2)).select(fx.Int32(3), fx.Int32(1))
            else:
                g1_fetch = fx.Int32(1)
            if const_expr(G2_EARLY_K > 0):
                g1_leave = ((has_work != fx.Int32(0)) & (work - shard_base >= early_thr)).select(
                    fx.Int32(1), fx.Int32(0))

        _stamp(ST["g1x"])
        if tid < fx.Int32(fz_npes):
            g2_peer_base = ptr_buf_tensor(_disp_ptr(DispatchSlot.G2_P2P_COMB_INP), fx.Int64)[tid]
            fx.ptr_store(g2_peer_base, lds_typed_ptr(fx.Int32(g2_lay["peer"]) + tid * fx.Int32(8), T.i64, align=8))
        # The XCD's slice of the GEMM2 unit space, at the same place in the m-tiles as its GEMM1 slice: an m-tile
        # that GEMM1 did not cut keeps its GEMM2 on the XCD whose L2 holds its GEMM1 output (an independent
        # equal split could move the first units of such an m-tile to the previous XCD when the GEMM1 slice end
        # was rounded down to an m-tile boundary).
        g2_lo, g2_hi = pos_lo, pos_hi
        if const_expr(PAIR_PLAN):
            # pair_plan: the slice ends in the m-tile unit space: work item (pt, n) of a pair sits at 2n of its first
            # m-tile, so an item tile wholly in the GEMM1 slice keeps its m-tiles' GEMM2 on this XCD.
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
        g2_claim_base = v_work
        if const_expr(G2_EARLY_K > 0):
            g2_head = g2_head + fx.Int64(12)
            g2_fetch = fx.Int32(1)
            g2_claim_base = fx.Int32(0)
        elif const_expr(G1_HAND):
            # A static g1_hand slice made no GEMM1 claim: its GEMM2 claims count from 0 on word 3 (as g2_early).
            gh_on = (g1_fetch >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
            g2_head = g2_head + fx.Int64(gh_on * fx.Int32(12))
            g2_fetch = gh_on
            g2_claim_base = (gh_on != fx.Int32(0)).select(fx.Int32(0), g2_claim_base)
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
        if const_expr(w2_ptrs is None):
            g2_ring_args = (*(_sgpr_ptr(slot) for slot in (DispatchSlot.G2_AQ, DispatchSlot.G2_ASCALE, DispatchSlot.G2_BQ,
                DispatchSlot.G2_BSCALE)), *(fx.Int64(comm_ops.wave_uniform_i64(_slot_meta_ptr(slot))) for slot in (
                DispatchSlot.G2_STIDS, DispatchSlot.G2_SWEIGHTS)), a_g2_ready)
        else:
            # mori w2_args: W2 and its scale from the launch arguments, in place of G2_BQ / G2_BSCALE.
            g2_ring_args = (*(_sgpr_ptr(slot) for slot in (DispatchSlot.G2_AQ, DispatchSlot.G2_ASCALE)),
                *(fx.Int64(comm_ops.wave_uniform_i64(ptr)) for ptr in w2_ptrs[:2]),
                *(fx.Int64(comm_ops.wave_uniform_i64(_slot_meta_ptr(slot))) for slot in (
                DispatchSlot.G2_STIDS, DispatchSlot.G2_SWEIGHTS)), a_g2_ready)
        if const_expr(W2S):
            g2_ring_args = (*g2_ring_args[:2], g2_ring_args[2] if const_expr(w2_ptrs is None) else _w2s_late(0),
                _w2s_late(1), *g2_ring_args[4:])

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
                p2p_quant_type="dynamic", store_cm=win_cm, fp8_store_cm=2 | win_cm, fp8_rows=fp8_rows, elem_view_stores=True,
                lean=g2_epi_lean, tok_off=tok_off if const_expr(tok_done) else None,
                bf16_head_tokens=bf16_head_tokens, wide_bf16=not g2_epi_lean and not tok_done, acc_t=True,
                wide_fp8=g2_wide_fp8, wide_spread=bool(g2_spread), wide_tight=bool(epi_tight & 8), wide_wt=wide_mode,
                row_merge=RowMerge(rows=_sgpr_ptr(MERGE_SLOT) + fx.Int64(mg_lay["rows"]), rows_bytes=mg_lay["rows_bytes"],
                    cnt=_sgpr_ptr(MERGE_SLOT) + fx.Int64(mg_lay["cnt"]), cnt_bytes=mg_lay["cnt_bytes"], R=RM,
                    rank=i32_rank, mtpr=fz_mtpr) if const_expr(RM) else None)
            # fmt: on

        def _run_g2(g2_m, g2_n, g2_cw=None, stolen=None):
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
            _stamp_unit(STAMP_G2_LOG, g2_m * fx.Int32(g2_n_blocks) + g2_n, 2)
            if const_expr(stolen is not None):
                # Another XCD wrote the m-tile's GEMM1 output (its ready store released it past that XCD's L2):
                # this XCD's L2 may hold stale lines of it.
                if (tid == fx.Int32(0)) & (stolen != fx.Int32(0)):
                    comm_ops.fence_agent_acquire()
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

        # GEMM2 waits for the plan CTA's flag (its first unit drops the L1 after its ready wait).
        if const_expr(not PLAN_FAST & 2):
            if tid == fx.Int32(0):
                comm_ops.spin_until_shifted_eq_i64(_disp_ptr(DispatchSlot.PLAN_NV), launch_epoch, shift=32)
        _stamp(ST["pnv"])
        def _g2_slice(shard):
            # (first unit, units, claim word, claim base) of XCD ``shard``'s GEMM2 slice (see g2_base above).
            lo = ((shard * total_work) // fx.Int32(8)) & fx.Int32(-cut_tiles)
            hi = ((shard + fx.Int32(1)) * total_work) // fx.Int32(8) & fx.Int32(-cut_tiles)
            base = (lo * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
            head = a_work_head + fx.Int64(shard) * fx.Int64(64)
            claim_base = hi - lo
            if const_expr(G2_EARLY_K > 0):
                head = head + fx.Int64(12)
                claim_base = fx.Int32(0)
            return base, (hi * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES) - base, head, claim_base

        steal_word = lds_typed_ptr(fx.Int32(g2_scratch_off + 16), T.i32, align=4) if G2_STEAL else None

        def _steal():
            # Thread 0: claim the next GEMM2 unit of the first other XCD (in XCD order from this one) whose GEMM1
            # units are all claimed and whose GEMM2 slice has units left; (k << 16 | unit in its slice) for XCD
            # work_shard + k, or -1. The counter reads go out together; one fetch-add claims.
            cands = []
            for k in range_constexpr(1, 8):
                _base, units, head, claim_base = _g2_slice((work_shard + fx.Int32(k)) & fx.Int32(7))
                cands.append((units, head, claim_base,
                    fx.Int32(comm_ops.load_i32_global_agent(head)) - claim_base))
            res = fx.Int32(-1)
            for k in range_constexpr(1, 8):
                units, head, claim_base, seen = cands[k - 1]
                if (res < fx.Int32(0)) & (seen >= fx.Int32(0)) & (seen < units):
                    got = fx.Int32(comm_ops.atomic_add_agent(head, fx.Int32(1))) - claim_base
                    res = (got < units).select(fx.Int32(k << 16) | got, fx.Int32(-1))
            return res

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
                if const_expr(G2_STEAL):
                    stolen_unit = fx.Int32(-1)
                    if fx.ptr_load(g2_scratch) >= g2_units:
                        stolen_unit = _steal()
                    fx.ptr_store(stolen_unit, steal_word)
            fx.barrier()
            g2_local = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(g2_scratch).ir_value()))
            u_base, u_units, u_local, u_stolen = g2_base, g2_units, g2_local, None
            if const_expr(G2_STEAL):
                s_word = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(steal_word).ir_value()))
                u_stolen = (s_word >= fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                v_base, v_units, _head, _cb = _g2_slice((work_shard + (s_word >> fx.Int32(16))) & fx.Int32(7))
                u_base = (u_stolen != fx.Int32(0)).select(v_base, g2_base)
                u_units = (u_stolen != fx.Int32(0)).select(v_units, g2_units)
                u_local = (u_stolen != fx.Int32(0)).select(s_word & fx.Int32(0xFFFF), g2_local)
            if u_local < u_units:
                g2_u = u_base + u_local
                if const_expr(G1_SK_ALT):
                    g2_r = u_local + sk_rot
                    g2_u = u_base + (g2_r >= u_units).select(g2_r - u_units, g2_r)
                g2_cw = None
                g2_pos = g2_u
                if const_expr(N_MAJOR > 1):
                    if skew != fx.Int32(0):
                        g2_u = _n_major_unit(g2_pos, u_base, u_base + u_units, g2_n_blocks)
                if const_expr(en_order & 2):
                    g2_en, g2_grp = en_remap(g2_pos, u_base, u_base + u_units, g2_n_blocks)
                    if const_expr(N_MAJOR > 1):
                        # A rank with a hot expert keeps its n_major order.
                        g2_u = (skew != fx.Int32(0)).select(g2_u, g2_en)
                    else:
                        g2_u = g2_en
                    if const_expr(en_order & 4):
                        g2_cw = cached_w | (g2_grp >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
                g2_m = g2_u // fx.Int32(g2_n_blocks)
                if const_expr(G_DEAL):
                    g2_dm = deal_on.select(_deal_tile(g2_m), g2_m)
                    g2_u = g2_u + (g2_dm - g2_m) * fx.Int32(g2_n_blocks)
                    g2_m = g2_dm
                _stamp_unit(STAMP_G2_LOG, g2_u, 1)
                _run_g2(g2_m, g2_u - g2_m * fx.Int32(g2_n_blocks), g2_cw, u_stolen)
                _stamp_unit(STAMP_G2_LOG, g2_u, 3)
            g2_active = u_local < u_units
            g2_fetch = fx.Int32(1)

        _stamp(ST["g2x"])

        def reset_running_addr():
            a_running = _disp_ptr(DispatchSlot.RUNNING)
            if const_expr(tok_counters):
                # The combine's last WG zeroes this launch's half of the expert counters.
                a_running = a_running + fx.Int64(running_half) * fx.Int64(half_counts * 4)
            return a_running

        if const_expr(v41_shared):
            # The shared GEMM2 units, once the CTA's routed work is over (its last waves may still read LDS).
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            _sh_gemm2()

        if const_expr(SDMA_TAIL):
            if (tid == fx.Int32(64)) & (fx.Int32(fx.block_idx.x) >= fx.Int32(launch_grid_x - fz_npes + 1)):
                _tl_drain(fx.Int32(launch_grid_x - 1) - fx.Int32(fx.block_idx.x), payload_parity, payload_expected)
        if const_expr(SPLIT_IN):
            # This rank's split posts to peer rank + 1 + i are done (the drain re-rings a lost doorbell).
            if (tid == fx.Int32(64)) & (fx.Int32(fx.block_idx.x) >= fx.Int32(launch_grid_x - fz_npes + 1)):
                sp_peer = (i32_rank + fx.Int32(launch_grid_x) - fx.Int32(fx.block_idx.x)) % fx.Int32(fz_npes)
                for q in range_constexpr(len(SPLIT_QS)):
                    dc_cco.DevComm(_sgpr_ptr(DC_COMM_SLOT)).sdma().quiet_queue(sp_peer, SPLIT_QS[q])
                if const_expr(SPLIT_STAMPS):
                    if fx.Int32(fx.block_idx.x) == fx.Int32(launch_grid_x - 1):
                        comm_ops.store_i32_global_system_monotonic(_sgpr_ptr(SPLIT_SLOT) + fx.Int64(sp_lay["words"]
                            + SPLIT_W_ST + 4 * SPLIT_ST["drain"]), fx.Int32(comm_ops.memrealtime() & fx.Int64(
                            0xFFFFFFFF)))
        # The launch epoch is the same on every rank; the high bit keeps it apart from the combine op's own flag
        # values in the shared xdb slots.
        fc_flag = fx.Int64(launch_epoch) + fx.Int64(1 << 40)
        fused_combine_tail(tid, g2_lane, g2_wave, _disp_ptr(DispatchSlot.FC_CNT), fc_flag,
            _disp_ptr(DispatchSlot.FC_XDB), _disp_ptr(DispatchSlot.FC_P2P_XDB), _disp_ptr(DispatchSlot.FC_INP),
            _disp_ptr(DispatchSlot.FC_OUT) if const_expr(w2_ptrs is None) else _w2s_late(2) if const_expr(
                W2S) else fx.Int64(w2_ptrs[2]),
            _disp_ptr(DispatchSlot.FC_TRECV), addr_in_idx, i32_cur_tok,
            fx.Int32(launch_grid_x), fp8_rows, reset_running_addr(), tok_off, tok_reset,
            _disp_ptr(DispatchSlot.FC_XDB_OFF), retire=_retire, stamp=_stamp if STAMPS else None,
            err_word=_sgpr_ptr(DC_WORD_SLOT) if const_expr(DC_ERR) else None,
            skip_word=_sgpr_ptr(MERGE_SLOT) + fx.Int64(mg_lay["mask"]) if const_expr(RM) else None,
            shared_rows=addr_in_tok if const_expr(SPLIT_ADD) else None)
        if const_expr(STAMPS):
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            _stamp(ST["end"])
            _stamp(ST["mt1"], _clock_lo("s_memtime"))

    value_attrs = {
        "rocdl.waves_per_eu": waves_per_eu_hint,
        "rocdl.flat_work_group_size": f"{TOTAL_THREADS},{TOTAL_THREADS}",
        # No AGPRs: with them the registers split 128 / 128 and the ring K loops spill their VGPRs or copy
        # operands between the halves.
        "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]],
    }
    if v41_shared and w2_args:
        # mori: the shared expert's six addresses (x's MXFP8 buffer, its scales, gate_up and its scales, down and
        # its scales), then W2, its scale and the output.

        @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
        def kernel_shw2(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, addr_sh_x: fx.Int64, addr_sh_xs: fx.Int64, addr_sh_gu: fx.Int64,
            addr_sh_gus: fx.Int64, addr_sh_dn: fx.Int64, addr_sh_dns: fx.Int64, addr_w2: fx.Int64,
            addr_w2_scale: fx.Int64, addr_out: fx.Int64,
        ):
            stage1_body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank,
                (addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus, addr_sh_dn, addr_sh_dns),
                (addr_w2, addr_w2_scale, addr_out))

        @flyc.jit
        def launch_shw2(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, addr_sh_x: fx.Int64, addr_sh_xs: fx.Int64, addr_sh_gu: fx.Int64,
            addr_sh_gus: fx.Int64, addr_sh_dn: fx.Int64, addr_sh_dns: fx.Int64, addr_w2: fx.Int64,
            addr_w2_scale: fx.Int64, addr_out: fx.Int64, stream: fx.Stream,
        ):
            kernel_shw2(
                out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus,
                addr_sh_dn, addr_sh_dns, addr_w2, addr_w2_scale, addr_out, value_attrs=value_attrs,
            ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

        return launch_shw2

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
                (addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus, addr_sh_dn, addr_sh_dns), None)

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

    if w2_args:

        @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
        def kernel_w2(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, addr_w2: fx.Int64, addr_w2_scale: fx.Int64, addr_out: fx.Int64,
        ):
            stage1_body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, None, (addr_w2, addr_w2_scale, addr_out))

        @flyc.jit
        def launch_w2(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, addr_w2: fx.Int64, addr_w2_scale: fx.Int64, addr_out: fx.Int64, stream: fx.Stream,
        ):
            kernel_w2(
                out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, addr_w2, addr_w2_scale, addr_out,
                value_attrs=value_attrs,
            ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

        return launch_w2

    @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
    def kernel(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32,
    ):
        stage1_body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
            addr_in_wts, addr_parity, addr_expected, i32_rank, None, None)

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


def _kernel_knobs(config) -> dict:
    """compile_mega_moe_stage1's fused-kernel knobs of a config."""
    k1, k2 = config.fused_stage1, config.fused_stage2
    # fmt: off
    return dict(
        g2_early=(k2.early_k, k2.early_p if k2.early_k else 0), head_uniform=k1.head_uniform,
        g2_epi_lean=k1.g2_epi_lean, direct_done=k1.direct_done, tok_done=k1.tok_done, tok_counters=k1.tok_counters,
        bf16_head_tokens=k1.bf16_head_tokens, stream_w=k1.stream_w, n_major=k1.n_major,
        comb_fp8_flat=k2.comb_fp8_flat, local_counts=k1.local_counts, g1_pair=k1.g1_pair,
        g2_wide_fp8=k2.wide_fp8, n_major_halves=k1.n_major_halves, comb_hot_reducers=k2.comb_hot_reducers,
        **({"comb_flag_first": True} if k2.comb_flag_first else {}),
        **({"g2_spread": True} if k2.g2_spread else {}),
        **({"prod_cnt_first": True} if k1.prod_cnt_first else {}),
        **({"g1_pair_first": True} if k1.g1_pair_first else {}),
        **({"sh_slice_w": k1.sh_slice_w} if k1.sh_slice_w else {}),
        **({"g1_cache_follow": True} if k1.g1_cache_follow else {}),
        **({"epi_tight": k1.epi_tight} if k1.epi_tight else {}),
        # (Passed only when set: the other configs keep their kernels' cache keys.)
        **({"g2_steal": True} if k1.g2_steal else {}),
        **({"bf16_rows_always": True} if k1.bf16_rows_always else {}),
        **({"en_order": k1.en_order} if k1.en_order else {}),
    )
    # fmt: on
