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
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py (its arrive, w_reuse and tile16 parts
# from b5d9d1bac9), cut to the settings of mori.ops.mega_moe.small_config. mori's: the plan records, prod_early,
# g2_pf, split_k, pairs, the weight touches, side, the shared expert next to the MXFP4 experts.
"""The small-input MegaMoE kernel: quant, dispatch, GEMM1, GEMM2 and combine in one launch.

Workgroup 0 sends this rank's route counts, workgroups 1 .. ``producers`` its tokens' rows (``producer``). Every
workgroup then builds the plan (the rows of each local expert, cut into m-tiles) in its own LDS and claims GEMM1
units (an m-tile x TILE_N columns) from its XCD's slice, then GEMM2 units (an m-tile x ``g2_cols`` hidden columns),
each behind the m-tile's GEMM1 units; GEMM2 scatters its rows to their tokens' ranks (``combine``), and the last
workgroups sum them (``combine``).

A rank enters launch N + 1 only once every peer has entered launch N (its plan waits for all sources) and finished
launch N - 1. All words a launch writes in a peer's window before its own plan have two halves by launch parity (the
token rows, by source token, one copy), so there is no launch handshake: the last workgroup of a launch zeroes the
counters and leaves its epoch, parity and expected source-flag value, which every workgroup of the next one reads
past L2 and advances itself. Every store to a window is written through; the windows are uncached memory, so a
reader only drops its L1.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ....dispatch_combine_v2 import _call_record_fx as CR
from ....dispatch_combine_v2 import flydsl_prims as P
from ...shared_small import (
    make_shared_gemm1,
    make_shared_gemm2,
    make_shared_xquant,
    shared_lds_bytes,
    shared_units,
)
from .. import comm_ops
from ..kernels_common import ceildiv
from ..mxfp4_gemm_common import lds_typed_ptr
from ..tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor
from ..waveops import _wave_inclusive_scan_i32, _wave_reduce_max_i32
from .combine import (
    _SC0_SC1_CACHE,
    Stage2Meta,
    combine_lds_bytes,
    make_combine,
    p2p_scatter_epilog,
)
from .gemm_ring import (
    NUM_WAVES,
    TILE_N,
    make_ring_gemm1,
    make_ring_gemm2,
    ring_lds_bytes,
)
from .producer import (
    _HDR_COUNT_BITS,
    SOURCE_DONE_STEP,
    Dispatch,
    Inputs,
    load_token,
    read_count_headers,
    send_count_headers,
    send_tokens,
    wait_rows,
)
from .table import (
    EPOCH_WORD,
    G1_SK_CNT_BYTES,
    G1_SK_MAXO,
    G1_SK_PIECE_BYTES,
    PEER_BASE_SLOTS,
    PLAN_REC_SHARED_OFF,
    PLAN_REC_STRIDE,
    SH_CNT,
    SH_HEAD,
    SH_HEAD2,
    SH_READY,
    SH_XQ,
    SH_XQ_DONE,
    SIDE_DONE1,
    SIDE_HEAD1,
    SIDE_HEAD2,
    SIDE_OUT,
    SIDE_WORDS,
    DispatchSlot,
)

NUM_CU = 256
_THREADS = NUM_WAVES * 64
# Rows of a rank's largest expert from which its rows sit in a few experts: no GEMM1 pairs, FP8 rows.
HOT_EXPERT_MIN_ROWS = 256
# Bit of the plan word past the rows (num_valid): the rank returns FP8 rows.
_PLAN_FP8_ROWS_BIT = 30
# The token-row regions end below this byte offset.
_TOKEN_REGION_END = (1 << 31) - (1 << 16)
# sh_touch: workgroups an XCD that load the shared gate_up ahead.
_TOUCH_CTAS = 48


def fp8_rows_min_rows(topk: int) -> int:
    """Routed rows a rank receives from which it returns FP8 rows: 512 above uniform routing at 512 tokens."""
    return 512 * (topk + 1)


# fmt: off
def _plan_counts(a_running, lane, epr, slots, tile_m, count_in=None):
    """Per-expert row counts and their m-tile scans (one expert per lane and 64-expert chunk; the scans carry across
    chunks). ``count_in`` (one chunk): the lane's count, already read."""
    num_chunks = (epr + 63) // 64
    assert count_in is None or num_chunks == 1
    chunks = []
    overflow_count = None
    for chunk in range_constexpr(num_chunks):
        last_lane = min(63, epr - chunk * 64 - 1)
        expert = lane + fx.Int32(chunk * 64) if const_expr(chunk > 0) else lane
        valid_expert = lane < fx.Int32(last_lane + 1)
        safe_expert = valid_expert.select(expert, fx.Int32(0))
        if const_expr(count_in is not None):
            count = count_in
        else:
            count = buf_copy_load(ptr_buf_tensor(a_running, fx.Int32), safe_expert, cache_modifier=_SC0_SC1_CACHE)
        count = valid_expert.select(count, fx.Int32(0))
        overflow_flag = (count > fx.Int32(slots)).select(fx.Int32(1), fx.Int32(0))
        overflow_prefix = _wave_inclusive_scan_i32(overflow_flag, lane)
        chunk_overflow = fx.Int32(rocdl.readlane(T.i32, overflow_prefix, last_lane))
        overflow_count = chunk_overflow if overflow_count is None else overflow_count + chunk_overflow
        if const_expr(chunk == num_chunks - 1):
            no_overflow = overflow_count == fx.Int32(0)
        safe_count = (count <= fx.Int32(slots)).select(count, fx.Int32(0))
        tiles = (safe_count + fx.Int32(tile_m - 1)) // fx.Int32(tile_m)
        inclusive_tiles = _wave_inclusive_scan_i32(tiles, lane)
        tiles_before = inclusive_tiles - tiles
        chunk_tiles = fx.Int32(rocdl.readlane(T.i32, inclusive_tiles, last_lane))
        chunk_rows = fx.Int32(rocdl.readlane(T.i32, _wave_inclusive_scan_i32(safe_count, lane), last_lane))
        chunk_max = _wave_reduce_max_i32(safe_count, lane)
        if const_expr(chunk == 0):
            total_tiles, routed_rows, max_count = chunk_tiles, chunk_rows, chunk_max
        else:
            tiles_before = tiles_before + total_tiles
            total_tiles = total_tiles + chunk_tiles
            routed_rows = routed_rows + chunk_rows
            max_count = (chunk_max > max_count).select(chunk_max, max_count)
        chunks.append((safe_count, tiles, tiles_before))
    return chunks, total_tiles, routed_rows, max_count, no_overflow


def _plan_word(no_overflow, total_tiles, hot_expert, routed_rows, tile_m, topk):
    """The plan word: num_valid with the FP8-row bit."""
    word = no_overflow.select(total_tiles * fx.Int32(tile_m), fx.Int32(0))
    return word | (hot_expert | (routed_rows >= fx.Int32(fp8_rows_min_rows(topk)))).select(
        fx.Int32(1 << _PLAN_FP8_ROWS_BIT), fx.Int32(0))


def _interleaved_rows(count, num_tiles):
    """``(q, r)``: m-tile t of an expert with ``count`` rows holds slots t, t + num_tiles, ... below count, q + (t <
    r) of them (slots arrive grouped by source rank, so contiguous m-tiles would send a GEMM2 unit's rows to one or
    two ranks)."""
    q = count // (num_tiles > fx.Int32(0)).select(num_tiles, fx.Int32(1))
    return q, count - q * num_tiles


@functools.cache
def compile_small_kernel(
    *,
    # the layer and the call
    npes: int, epr: int, topk: int, model_dim: int, inter_dim: int, max_tok: int, act: str, swiglu_limit: float,
    swiglu_alpha: float, situ_betas: tuple, bf16_rows: bool, peer_off: tuple,
    # the token bucket's settings (mori.ops.mega_moe.small_config)
    most_tok: int, tile_m: int, grid_mult: int, producers: int, prod_early: int, own_rows: bool, head_uniform: bool,
    w_reuse: bool, tile16: bool, split_k: int, pairs: bool, expert_major: bool, g2_cols: int, g2_pf: int, g2_early: int,
    g2_steal: bool, w2s_touch: int, g2_lean: bool, tok_done: bool, fp8_wide: bool, reducers: int,
    # the shared expert
    sh_ksplit: int, sh_fp4: bool, sh_group: int, sh_tile: tuple, sh_ring: tuple, sh_turns: int, sh_stream_w: bool,
    sh_touch: bool, sh_rec: bool = False,
    # a second output
    side=None, side_take: tuple | None = None,
    # call records: (the world size of their layout, sampled tokens), mori.ops.dispatch_combine_v2._call_record_fx
    record: tuple | None = None,
):
    """The kernel's launcher for one layout, capacity (``max_tok`` tokens a rank) and token bucket (at most ``most_tok``
    on this rank).

    ``bf16_rows``: every rank returns BF16 rows, else one that receives many returns FP8 ones. ``peer_off``:
    (region, byte offset) of a window's regions that peers write.

    ``sh_ksplit`` 1, 2 or 4: also this rank's shared expert (``shared_small``), at that GEMM1 K split; the combine
    adds the routed sum to it. Rank-local: the protocol between ranks is the one without it. ``sh_rec``: a routed
    kernel of an op with a shared expert (its plan records are behind the shared expert's words).

    ``side`` (``shared_bf16.SideSpec``): also a second output's two GEMMs over this rank's rows. ``side_take`` (a,
    b): a workgroup that is no producer takes ``a`` GEMM1 units before its plan wait, and with ``b`` one out of
    routed GEMM1 units takes what is left; GEMM2's units follow the combine. None: no claims, the last workgroups
    take one GEMM1 unit each before the plan wait, by their index, then past its count one of GEMM2; without a GEMM1
    (a launch before this one) GEMM2's at once."""
    peer_off = dict(peer_off)
    slots = npes * max_tok
    # Plan records (the first claimer of an XCD reads the counts, the XCD's other workgroups its record), count
    # headers and arrival words: one lane an expert.
    ARRIVE = "headers" in peer_off
    own_rows = own_rows and ARRIVE
    assert not ARRIVE or (epr <= 64 and max_tok * topk < 1 << _HDR_COUNT_BITS)
    grid = NUM_CU * grid_mult
    early = prod_early > 0

    # GEMM1 units: an m-tile of tile_m rows x TILE_N columns; an m-tile of at most half the rows runs half-height
    # bodies.
    assert tile_m in (32, 64) and (2 * inter_dim) % TILE_N == 0 and slots % tile_m == 0
    N_TILES = 2 * inter_dim // TILE_N
    half_rows = tile_m // 2 if tile_m == 64 else 0
    # GEMM2 units: g2_cols hidden columns. Weight steps in flight and activation stages of the rings.
    assert g2_cols in (128, 256) and model_dim % g2_cols == 0
    g2_n_blocks = model_dim // g2_cols
    g1_pf, g1_nbuf, pair_pf, pair_nbuf, g2_nbuf = 2, 4, 1, 3, 6

    # The settings that reorder or share the units exclude each other.
    assert grid_mult in (1, 2)
    assert 0 < producers < grid - 1 and producers % npes == 0
    assert prod_early < 2 or ceildiv(model_dim, 1024) >= NUM_WAVES
    assert not (tok_done or split_k) or not own_rows
    assert not w_reuse or not tok_done
    assert not tile16 or (bf16_rows and tile_m == 32 and not g2_lean and not split_k)
    assert not split_k or (g2_n_blocks == N_TILES and tile_m == 32 and not (expert_major or g2_steal))
    assert not pairs or (tile_m == 64 and not g2_steal)
    assert not g2_early or pairs
    assert not w2s_touch or not (split_k or sh_ksplit)
    # A stolen unit is (XCD offset << 16 | unit of that XCD's slice).
    max_m_tiles = ceildiv(slots * min(topk, epr), tile_m) + epr
    assert not g2_steal or max_m_tiles * g2_n_blocks < 1 << 16

    sh_bm, sh_g1_cols, sh_g2_cols = sh_tile
    sh_n1, sh_n2 = shared_units(model_dim, inter_dim, sh_g1_cols, sh_g2_cols)
    # MXFP4: bytes of an x row, values a weight byte.
    sh_xrow, sh_wv = (model_dim // 2, 2) if sh_fp4 else (model_dim, 1)
    if sh_ksplit:
        assert swiglu_limit > 0 and not tok_done
        assert not sh_fp4 or sh_ksplit == 1
        assert grid_mult == 1 or grid // 2 - 1 - producers >= 8
    SIDE, SIDE_FRONT = side is not None and side_take is not None, side is not None and side_take is None
    assert side is None or not (sh_ksplit or ARRIVE)

    # LDS: the GEMMs' rings and scales, GEMM2's route metadata and the combine's words; past GEMM1's buffers, which
    # GEMM2's words may not overlap while GEMM1 runs, the scratch words: GEMM2's claim, the plan word, then a stolen
    # unit or split_k's two.
    g1_bytes = ring_lds_bytes(model_dim, tile_m, g1_nbuf)
    if pairs:
        g1_bytes = max(g1_bytes, ring_lds_bytes(model_dim, 2 * tile_m, pair_nbuf))
    lds_packed = max(tile_m * (g2_cols + 4) * 4, ring_lds_bytes(inter_dim, tile_m, g2_nbuf))
    lds_weight = lds_packed + tile_m * 4
    lds_peer = lds_weight + tile_m * 4
    lds_combine = lds_peer + npes * 8
    lds_scratch = max(lds_combine + combine_lds_bytes(npes), g1_bytes)
    scratch_words = 4 if split_k else 3 if g2_steal else 2
    lds_pool_bytes = max(g1_bytes, (lds_scratch + 4 * scratch_words + 15) // 16 * 16)
    if sh_ksplit:
        lds_pool_bytes = max(lds_pool_bytes, shared_lds_bytes(model_dim=model_dim, inter_dim=inter_dim,
            bm=sh_bm, g1_cols=sh_g1_cols, ring=sh_ring))
    if side is not None:
        lds_pool_bytes = max(lds_pool_bytes, side.lds_bytes)
    plan_chunks = ceildiv(epr, 64)
    plan_words = plan_chunks * 64
    work_word_bytes = 96 if SIDE else 48 if w2s_touch else 16
    # The reducers spin until every workgroup has its ticket: the whole grid is resident at once, two workgroups a CU.
    lds_bytes = lds_pool_bytes + work_word_bytes + 2 * plan_words * 4 + (plan_words * 4 if pairs else 0)
    assert 2 * lds_bytes <= 160 * 1024, lds_bytes

    @fx.struct
    class SharedStorage:
        pool: fx.Array[fx.Int8, lds_pool_bytes, 16]
        # The claimed unit, out of the pool: a fast wave's next ring copy must not race the slower waves' read of it.
        work_word: fx.Array[fx.Int8, work_word_bytes, 16]
        # Per expert (64-expert chunks): its inclusive m-tile count and its row count.
        plan_incl: fx.Array[fx.Int32, plan_words, 16]
        plan_count: fx.Array[fx.Int32, plan_words, 16]
        # pairs: per expert its inclusive work-item count | m-tile pairs << 16.
        plan_items: fx.Array[fx.Int32, plan_words if pairs else 4, 16]

    dispatch = Dispatch(npes, epr, topk, max_tok, most_tok, model_dim, producers, peer_off, split=prod_early == 2,
        uniform=head_uniform)
    combine = make_combine(lds_off=lds_combine, reducers=reducers, npes=npes, topk=topk, epr=epr, max_tok=max_tok,
        dim=model_dim, g2_units=g2_n_blocks, tok_done=tok_done, bf16_rows=bf16_rows, fp8_flat=fp8_wide,
        shared_add=sh_ksplit > 0)

    @flyc.jit
    def body(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32, w2_ptrs, more,
    ):
        # w2_ptrs: W2, its scales, the output. more: the shared expert's six addresses (x's quantized rows and their
        # scales, gate_up and its scales, down and its scales) or the second output's (x, W1, activation, W2,
        # output, partial sums).
        tid = fx.thread_idx.x
        if const_expr(record is not None):
            rec_t0 = P.realtime()
            layer = i32_rank >> fx.Int32(8)  # the caller's tag rides on the rank
            i32_rank = i32_rank & fx.Int32(0xFF)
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

        def _epoch_words():
            # The previous launch's parity and expected source values (past L2).
            return (buf_copy_load(parity_t, fx.Int32(0), cache_modifier=_SC0_SC1_CACHE),
                buf_copy_load(expected_t, fx.Int32(0), cache_modifier=_SC0_SC1_CACHE),
                buf_copy_load(expected_t, fx.Int32(1), cache_modifier=_SC0_SC1_CACHE))

        def _epoch_vals(words):
            parity = words[0] ^ fx.Int32(1)
            return parity, (parity == fx.Int32(0)).select(words[1], words[2]) + fx.Int32(SOURCE_DONE_STEP)

        def _next_epoch():
            # This launch's parity and expected source value: the previous launch's, advanced.
            return _epoch_vals(_epoch_words())

        def _epoch_at(addr):
            return buf_copy_load(ptr_buf_tensor(addr, fx.Int32), fx.Int32(EPOCH_WORD), cache_modifier=_SC0_SC1_CACHE)

        def _produce(slot, state=None):
            # A producer's dispatch. ``state``: the launch's (parity, expected, epoch); None: read here, behind the
            # loads of the producer's token.
            inputs = Inputs(addr_disp, addr_in_tok, addr_in_idx, addr_in_wts, i32_cur_tok)
            epoch_ptr = disp_t[fx.Int32(int(DispatchSlot.LAUNCH_EPOCH))] if ARRIVE and state is None else None
            first = load_token(dispatch, inputs, slot, early=state is None)
            if const_expr(state is None):
                parity, expected = _next_epoch()
                epoch = None
                if const_expr(ARRIVE):
                    epoch = fx.Int32(_epoch_at(fx.Int64(comm_ops.wave_uniform_i64(epoch_ptr)))) + fx.Int32(1)
            else:
                parity, expected, epoch = state
            send_tokens(dispatch, inputs, slot, early=state is None, first=first, rank=i32_rank, parity=parity,
                expected=expected, arrive_epoch=epoch if ARRIVE else None)

        cta = fx.Int32(fx.block_idx.x)
        if const_expr(early):
            # The producers send before the entry state is read: the state's chain of past-L2 loads costs round trips.
            if (cta > fx.Int32(0)) & (cta <= fx.Int32(producers)):
                _produce(cta - fx.Int32(1))
            # The table's loads, then the parity / expected loads, before any of them is waited on.
            epoch_ptr = disp_t[fx.Int32(int(DispatchSlot.LAUNCH_EPOCH))]
            work_head_ptr = disp_t[fx.Int32(int(DispatchSlot.WORK_HEAD))]
            epoch_words = _epoch_words()
            a_work_head = fx.Int64(comm_ops.wave_uniform_i64(work_head_ptr))
            old_epoch = _epoch_at(fx.Int64(comm_ops.wave_uniform_i64(epoch_ptr)))
        else:
            a_work_head = _sgpr_ptr(DispatchSlot.WORK_HEAD)
            old_epoch = _epoch_at(_disp_ptr(DispatchSlot.LAUNCH_EPOCH))
        if const_expr(ARRIVE):
            if cta == fx.Int32(0):
                send_count_headers(lds_base=fx.Int32(fx.ptrtoint(lds.pool.ptr)), addr_disp=addr_disp,
                    hdr_off=peer_off["headers"], addr_in_idx=addr_in_idx, i32_cur_tok=i32_cur_tok, npes=npes, epr=epr,
                    topk=topk, rank=i32_rank, most_tok=most_tok, old_epoch=old_epoch)
        launch_epoch = fx.Int32(rocdl.readfirstlane(T.i32, old_epoch)) + fx.Int32(1)
        # The parity flips with the epoch: the half of the counters, slots and flags this launch uses.
        parity, expected = _epoch_vals(epoch_words if early else _epoch_words())
        # Words 2 and 3 of the work word (word 0: the claimed unit): this launch's parity and expected.
        entry_words = fx.Int32(fx.ptrtoint(lds.work_word.ptr))
        if tid == fx.Int32(0):
            fx.ptr_store(parity, lds_typed_ptr(entry_words + fx.Int32(8), T.i32, align=4))
            fx.ptr_store(expected, lds_typed_ptr(entry_words + fx.Int32(12), T.i32, align=4))
        producer = (cta > fx.Int32(0)) & (cta <= fx.Int32(producers))
        meta_half = fx.Int64(parity) * fx.Int64(epr * slots * 4)

        def _slot_meta_ptr(slot):
            return _disp_ptr(slot) + meta_half

        def _retire(tx):
            # The launch's last workgroup, once every workgroup has its ticket (and so is through with these words),
            # leaves the next launch its entry state; the kernel boundary orders these stores before its loads.
            if tx < fx.Int32(8):
                # The XCD's claims and its counts of its own GEMM1 units in the m-tiles cut at its slice's ends.
                work_head_t = ptr_buf_tensor(_disp_ptr(DispatchSlot.WORK_HEAD), fx.Int32)
                for word in range_constexpr(5 if sh_ksplit else 4 if g2_early else 3):
                    buf_copy_store(work_head_t, tx * fx.Int32(16) + fx.Int32(word), fx.Int32(0),
                        cache_modifier=_SC0_SC1_CACHE)
            if tx == fx.Int32(0):
                last_parity = fx.Int32(fx.ptr_load(lds_typed_ptr(entry_words + fx.Int32(8), T.i32, align=4)))
                last_expected = fx.Int32(fx.ptr_load(lds_typed_ptr(entry_words + fx.Int32(12), T.i32, align=4)))
                buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.GROUP_DONE), fx.Int32), fx.Int32(0),
                    fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(expected_t, last_parity, last_expected, cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(parity_t, fx.Int32(0), last_parity, cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.LAUNCH_EPOCH), fx.Int32), fx.Int32(EPOCH_WORD),
                    launch_epoch, cache_modifier=_SC0_SC1_CACHE)
                if const_expr(sh_ksplit):
                    for head in range_constexpr(SH_HEAD, SH_XQ_DONE + 1):
                        buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.SH_SYNC), fx.Int32), fx.Int32(head),
                            fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)

        if const_expr(not early):
            if producer:
                _produce(cta - fx.Int32(1), (parity, expected, launch_epoch))
        # GEMM1 maps its rows through the srcmap to the token rows. A constant bound keeps the A buffer resource
        # scalar.
        x_bytes = fx.Int32(_TOKEN_REGION_END)
        # i32 LDS bases of the plan tables; plan_ptr addresses their entries.
        incl_base = fx.Int32(fx.ptrtoint(lds.plan_incl.ptr))
        count_base = fx.Int32(fx.ptrtoint(lds.plan_count.ptr))
        items_base = fx.Int32(fx.ptrtoint(lds.plan_items.ptr))

        def plan_ptr(base, i):
            return lds_typed_ptr(base + i * fx.Int32(4), T.i32, align=4)

        def expert_ballot(base, index, low16=False):
            # The experts whose inclusive count (the LDS table at base; low16: its low half) is <= index: one lane
            # an expert, a ballot per 64. Raw ballot / readfirstlane: FlyDSL has no wave vote API.
            lane = tid & fx.Int32(63)
            if const_expr(pairs):
                # index >= 0, so this adds 0: the table addresses are formed per lookup, not held across the pair
                # unit (which has no register for them).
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
            # An m-tile's expert, first slot, rows and slot stride (the expert's m-tiles), and with pairs what a
            # pair unit from it on needs: (slot of row r, whether r is a row, the rows of the expert's next m-tile).
            expert = expert_ballot(incl_base, m_tile)
            incl_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(incl_base, expert))))
            count_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(count_base, expert))))
            tiles_e = (count_e + fx.Int32(tile_m - 1)) // fx.Int32(tile_m)
            tile = m_tile - incl_e + tiles_e
            rows_q, rows_r = _interleaved_rows(count_e, tiles_e)
            rows = rows_q + (tile < rows_r).select(fx.Int32(1), fx.Int32(0))
            pair = None
            if const_expr(pairs):

                def pair_slot(row):
                    return expert * fx.Int32(slots) + (tile + (row >> fx.Int32(6)) + (row & fx.Int32(63)) * tiles_e)

                def pair_ok(row):
                    sub_rows = rows_q + ((tile + (row >> fx.Int32(6))) < rows_r).select(fx.Int32(1), fx.Int32(0))
                    return ((row & fx.Int32(63)) < sub_rows) & (row < fx.Int32(2 * tile_m))

                pair = (pair_slot, pair_ok, rows_q + (tile + fx.Int32(1) < rows_r).select(fx.Int32(1), fx.Int32(0)))
            return expert, expert * fx.Int32(slots) + tile, rows, tiles_e, pair

        def expert_span(m_tile):
            # [first m-tile, end m-tile) of the expert holding m_tile (the plan_lookup ballot).
            expert = expert_ballot(incl_base, m_tile)
            incl_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(incl_base, expert))))
            count_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(count_base, expert))))
            tiles_e = (count_e + fx.Int32(tile_m - 1)) // fx.Int32(tile_m)
            return incl_e - tiles_e, incl_e

        def item_m0(pt):
            # pairs: (first m-tile, paired) of item tile pt. An expert's first p item tiles (p: the high half of
            # its word) are its m-tile pairs 2 j, 2 j + 1, the others its remaining m-tiles.
            expert = expert_ballot(items_base, pt, low16=True)
            expert = (expert < fx.Int32(epr)).select(expert, fx.Int32(epr - 1))
            word = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(items_base, expert))))
            incl_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(incl_base, expert))))
            count_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(count_base, expert))))
            tiles_e = (count_e + fx.Int32(tile_m - 1)) // fx.Int32(tile_m)
            pairs_e = word >> fx.Int32(16)
            j = pt - (word & fx.Int32(0xFFFF)) + tiles_e - pairs_e
            two = j < pairs_e
            return incl_e - tiles_e + j + two.select(j, pairs_e), two

        def _expert_major(w, lo_flat, hi_flat, n_per_m):
            # The (expert, n)-major order in the run of one expert's m-tiles that lies wholly in the slice [lo_flat,
            # hi_flat) of the unit space (n_per_m units an m-tile), so the run's m-tiles read a weight tile at about
            # the same time: a bijection on the slice's units.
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
            return inside.select(m2 * fx.Int32(n_per_m) + n2, w)

        def _ring_g1(w_cm, bm=tile_m, pf=g1_pf, nbuf=g1_nbuf, **kw):
            # The output goes through the cache, the weight scales by the weights' policy. own_rows: the slot words
            # past the caches (a line can hold some that land later).
            return make_ring_gemm1(model_dim=model_dim, inter_dim=inter_dim, bm=bm, tile_rows=tile_m, pf=pf, nbuf=nbuf,
                w_cm=w_cm, sw_cm=w_cm, q_cm=0, swiglu_limit=swiglu_limit, act=act, swiglu_alpha=swiglu_alpha,
                situ_betas=situ_betas, map_cm=_SC0_SC1_CACHE if own_rows else None, **kw)

        def _ring_g2(bm=tile_m, **kw):
            return make_ring_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=bm, tile_rows=tile_m, bn=g2_cols,
                pf=g2_pf, nbuf=g2_nbuf, **kw)

        # GEMM1 bodies by weight policy: streamed, with w_reuse also cached; the half-height one streams. tile16: an
        # m-tile of at most 16 rows runs the 32-row ring with one active row tile.
        w1_cms = (3, 0) if w_reuse else (3,)
        ring_g1 = {cm: _ring_g1(cm) for cm in w1_cms}
        ring_g1_half = _ring_g1(3, bm=half_rows) if half_rows else None
        ring_g1_t16 = {cm: _ring_g1(cm, act_rows=16) for cm in w1_cms} if tile16 else None
        ring_g1_sk = _ring_g1(3, k_split=split_k) if split_k else None
        # The pair unit reads its activations one row tile ahead.
        ring_g1_pair = _ring_g1(3, bm=2 * tile_m, pf=pair_pf, nbuf=pair_nbuf, w_gap=1, a_ahead=True) if (
            pairs) else None
        ring_g2_start, ring_g2_run = _ring_g2()
        ring_g2_run_half = _ring_g2(bm=half_rows)[1] if half_rows else None
        ring_g2_run_t16 = _ring_g2(act_rows=16)[1] if tile16 else None
        ring_srcmap = ptr_buf_tensor(fx.Int64(comm_ops.wave_uniform_i64(_slot_meta_ptr(DispatchSlot.G2_STIDS))),
            fx.Int32)
        lds_i8 = fx.recast_iter(fx.Int8, lds.pool.ptr)

        a_g2_cnt = _sgpr_ptr(DispatchSlot.G2_CNT)
        a_g2_ready = _sgpr_ptr(DispatchSlot.G2_READY)
        if const_expr(own_rows):
            own_win = fx.Int64(comm_ops.wave_uniform_i64(disp_t[fx.Int32(PEER_BASE_SLOTS[0]) + i32_rank]))
            a_arrived = fx.Int64(comm_ops.wave_uniform_i64(own_win + fx.Int64(peer_off["arrived"]) + meta_half))
        g2_lane = tid % fx.Int32(64)
        g2_wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.pool.ptr))
        g2_scratch = lds_typed_ptr(fx.Int32(lds_scratch), T.i32, align=4)

        first_local = fx.Int32(0)

        def _keep_loads(acc, word):
            # A store that never runs (no launch has this epoch) keeps the touches' loads.
            if (acc == fx.Int32(0x5EED5EED)) & (launch_epoch == fx.Int32(-0x7FFFFFFF)):
                fx.ptr_store(acc, word)

        plan_word_ptr = lds_typed_ptr(fx.Int32(lds_scratch + 4), T.i32, align=4)
        if const_expr(sh_touch):
            claim_word = lds_typed_ptr(fx.Int32(fx.ptrtoint(lds.work_word.ptr)) + fx.Int32(4), T.i32, align=4)

            def _touch_shared_weights(claim):
                # While wave 0 waits for the plan: a dword of every 128 B line of the shared gate_up and its scales
                # (into the memory-side cache), an eighth an XCD, over its first claimers.
                gate_up = ((more[2], 2 * inter_dim * model_dim // sh_wv), (more[3], 2 * inter_dim * model_dim // 32))
                nt = (NUM_WAVES - 1) * 64
                ctas = min(_TOUCH_CTAS, grid // 8)
                t = claim * fx.Int32(nt) + tid - fx.Int32(64)
                acc = fx.Int32(0)
                xcd = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
                if claim < fx.Int32(ctas):
                    for base, nbytes in gate_up:
                        lines = ceildiv(nbytes, 128)
                        n8 = ceildiv(lines, 8)
                        buf = ptr_buf_tensor(fx.Int64(comm_ops.wave_uniform_i64(base)), fx.Int32)
                        for i in range_constexpr(ceildiv(n8, ctas * nt)):
                            q = t + fx.Int32(i * ctas * nt)
                            q = (q < fx.Int32(n8)).select(q, fx.Int32(n8 - 1))
                            line = xcd * fx.Int32(n8) + q
                            line = (line < fx.Int32(lines)).select(line, fx.Int32(lines - 1))
                            acc = acc ^ buf_copy_load(buf, line * fx.Int32(32))
                _keep_loads(acc, claim_word)

        if const_expr(w2s_touch):
            # Words 4-9 of the work word: W2, its scale and the output pointer, which GEMM2 and the combine reload
            # from there: read at the front, the launch arguments would otherwise stay in SGPRs through GEMM1 (its K
            # loop rescheduled).
            def _w2_word(i):
                return lds_typed_ptr(fx.Int32(fx.ptrtoint(lds.work_word.ptr)) + fx.Int32(16 + 8 * i), T.i64, align=8)

            def _w2_late(i):
                return fx.Int64(comm_ops.wave_uniform_i64(fx.Int64(fx.ptr_load(_w2_word(i)))))

            def _touch_w2_scales(sw_ptr):
                # GEMM2 reads the W2 scales through L2, and a cold call misses them in every K step: while wave 0
                # waits for the plan, load a dword of every 128 B line of the scales of the XCD's experts, taken as
                # one m-tile each. By the producers (after their sends), w2s_touch 2: by every workgroup.
                spec = epr * N_TILES
                cut = 4 if N_TILES % 4 == 0 else 2
                shard = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
                lo = ((shard * fx.Int32(spec)) // fx.Int32(8)) & fx.Int32(-cut)
                hi = (((shard + fx.Int32(1)) * fx.Int32(spec)) // fx.Int32(8)) & fx.Int32(-cut)
                e_lo = lo // fx.Int32(N_TILES)
                e_lines = model_dim * inter_dim // 4096
                n_lines = ((hi + fx.Int32(N_TILES - 1)) // fx.Int32(N_TILES) - e_lo) * fx.Int32(e_lines)
                wi, n_ctas = (cta, grid) if w2s_touch == 2 else (cta - fx.Int32(1), producers)
                per_x = max(n_ctas // 8, 1)
                lanes = per_x * (NUM_WAVES - 1) * 64
                ci = wi >> fx.Int32(3)
                g = ci * fx.Int32((NUM_WAVES - 1) * 64) + tid - fx.Int32(64)
                scales = ptr_buf_tensor(sw_ptr, fx.Int32, num_records_bytes=epr * model_dim * inter_dim // 32)
                base = e_lo * fx.Int32(e_lines * 32)
                acc = fx.Int32(0)
                if (wi >= fx.Int32(0)) & (ci < fx.Int32(per_x)):
                    for i in range_constexpr(ceildiv((ceildiv(epr, 8) + 1) * e_lines, lanes)):
                        q = g + fx.Int32(i * lanes)
                        acc = acc ^ buf_copy_load(scales, (q < n_lines).select(base + q * fx.Int32(32),
                            fx.Int32(0x3FFFFFF0)))
                _keep_loads(acc, g2_scratch)

        if const_expr(sh_ksplit):
            # The shared expert of this rank's rows, apart from the routed work: its GEMM1 units from the kernel's
            # entry, its GEMM2 units before the combine ticket, each claimed from a counter of the rank. x is
            # quantized here. An m-tile's last GEMM1 unit raises its ready epoch and rewinds its count; a GEMM2 unit
            # waits for it and writes its BF16 rows into the output. All of it is stored past L2: the next reader
            # may be on another XCD.
            sh_g1 = make_shared_gemm1(model_dim=model_dim, inter_dim=inter_dim, ksplit=sh_ksplit, act=act,
                swiglu_limit=swiglu_limit, swiglu_alpha=swiglu_alpha, bm=sh_bm, g1_cols=sh_g1_cols, pf=sh_ring[0],
                nbuf=sh_ring[1], w_cm=3 if sh_stream_w else 0, group=sh_group, fp4=sh_fp4)
            sh_g2 = make_shared_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=sh_bm, g2_cols=sh_g2_cols,
                pf=sh_ring[2], nbuf=sh_ring[3], w_cm=2 if sh_stream_w else 0, fp4=sh_fp4)
            sh_xq_row = make_shared_xquant(model_dim=model_dim, out_cm=_SC0_SC1_CACHE, group=sh_group, fp4=sh_fp4)
            lds_f32 = fx.recast_iter(fx.Float32, lds.pool.ptr)
            sh_tiles = (i32_cur_tok + fx.Int32(sh_bm - 1)) // fx.Int32(sh_bm)
            sh_g1_units = sh_tiles * fx.Int32(sh_n1)
            sh_g2_units = sh_tiles * fx.Int32(sh_n2)
            sh_word = fx.recast_iter(fx.Int32, lds.work_word.ptr)
            sh_word_view = fx.make_view(sh_word, fx.make_layout(1, 1))

            def _sh_claim(head):
                if tid == fx.Int32(0):
                    if const_expr(grid_mult == 2 and head == SH_HEAD):
                        # eight claim words: ticket t of shard s (word 4 of an XCD's work line) is unit 8 t + s
                        shard = cta & fx.Int32(7)
                        sh_claim = fx.Int32(comm_ops.atomic_add_agent(a_work_head + fx.Int64(shard) * fx.Int64(64)
                            + fx.Int64(16), fx.Int32(1))) * fx.Int32(8) + shard
                    else:
                        sh_claim = fx.Int32(comm_ops.atomic_add_agent(
                            _sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(head * 4), fx.Int32(1)))
                    fx.ptr_store(Vec.from_elements([sh_claim], fx.Int32), sh_word)
                fx.barrier()
                return fx.Int32(rocdl.readfirstlane(T.i32, Vec(sh_word_view.load())[0]))

            def _sh_x_row(row):
                sh_xq_row(x=fx.Int64(addr_in_tok) + fx.Int64(row) * fx.Int64(model_dim * 2),
                    xq=fx.Int64(comm_ops.wave_uniform_i64(more[0])) + fx.Int64(row) * fx.Int64(sh_xrow),
                    xs=fx.Int64(comm_ops.wave_uniform_i64(more[1])) + fx.Int64(row) * fx.Int64(model_dim // 32),
                    lane=tid & fx.Int32(63))

            def _sh_xquant():
                # Claim NUM_WAVES rows at a time, a wave a row; count them once they are stored.
                xq_active = fx.Int32(1) == fx.Int32(1)
                while xq_active:
                    xq_base = _sh_claim(SH_XQ) * fx.Int32(NUM_WAVES)
                    if xq_base < i32_cur_tok:
                        xq_row = xq_base + fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
                        if xq_row < i32_cur_tok:
                            _sh_x_row(xq_row)
                        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        fx.barrier()
                        if tid == fx.Int32(0):
                            xq_left = i32_cur_tok - xq_base
                            comm_ops.atomic_add_agent(_sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(SH_XQ_DONE * 4),
                                (xq_left < fx.Int32(NUM_WAVES)).select(xq_left, fx.Int32(NUM_WAVES)))
                    fx.barrier()
                    xq_active = xq_base < i32_cur_tok

            def _sh_xquant_fixed():
                # No claims: the f-th workgroup of the CUs without a producer (CU by CU, its low half first)
                # quantizes rows NUM_WAVES (f + k n_free) + wave.
                xq_half = grid // 2
                xq_hi = cta >= fx.Int32(xq_half)
                xq_lo = xq_hi.select(cta - fx.Int32(xq_half), cta)
                n_free = 2 * (xq_half - producers - 1)
                if xq_lo > fx.Int32(producers):
                    xq_f = (xq_lo - fx.Int32(producers + 1)) * fx.Int32(2) + xq_hi.select(fx.Int32(1), fx.Int32(0))
                    xq_w = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
                    xq_n = fx.Int32(0)
                    for k in range_constexpr(ceildiv(most_tok, NUM_WAVES * n_free)):
                        xq_base = (xq_f + fx.Int32(k * n_free)) * fx.Int32(NUM_WAVES)
                        xq_row = xq_base + xq_w
                        if xq_row < i32_cur_tok:
                            _sh_x_row(xq_row)
                        xq_left = i32_cur_tok - xq_base
                        xq_left = (xq_left < fx.Int32(0)).select(fx.Int32(0), xq_left)
                        xq_n = xq_n + (xq_left < fx.Int32(NUM_WAVES)).select(xq_left, fx.Int32(NUM_WAVES))
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    if (tid == fx.Int32(0)) & (xq_n > fx.Int32(0)):
                        comm_ops.atomic_add_agent(_sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(SH_XQ_DONE * 4), xq_n)

            def _sh_g1_unit(sh_u):
                sh_x, sh_xs, sh_gu, sh_gus = (fx.Int64(comm_ops.wave_uniform_i64(a)) for a in more[:4])
                sh_sync = _sgpr_ptr(DispatchSlot.SH_SYNC)
                sh_m1 = sh_u // fx.Int32(sh_n1)
                # Every row of x is quantized before the unit's loads.
                if tid == fx.Int32(0):
                    comm_ops.wait_i32_until_equals(sh_sync + fx.Int64(SH_XQ_DONE * 4), i32_cur_tok)
                fx.barrier()
                comm_ops.invalidate_l1()
                sh_g1(lds_base=lds_base_i32, lds_i8=lds_i8, lds_f32=lds_f32, x=sh_x, xs=sh_xs, w=sh_gu, sw=sh_gus,
                    q=_sgpr_ptr(DispatchSlot.SH_ACT), qs=_sgpr_ptr(DispatchSlot.SH_ACT_SCALE), m_tile=sh_m1,
                    n_tile=sh_u - sh_m1 * fx.Int32(sh_n1), rows=i32_cur_tok)
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                fx.barrier()
                if tid == fx.Int32(0):
                    sh_cnt = sh_sync + fx.Int64(SH_CNT * 4) + fx.Int64(sh_m1) * fx.Int64(4)
                    if fx.Int32(comm_ops.atomic_add_agent(sh_cnt, fx.Int32(1))) == fx.Int32(sh_n1 - 1):
                        comm_ops.store_i32_global_agent_release(
                            sh_sync + fx.Int64(SH_READY * 4) + fx.Int64(sh_m1) * fx.Int64(4), launch_epoch)
                        comm_ops.atomic_add_agent(sh_cnt, fx.Int32(-sh_n1))

            def _sh_g2_unit(sh_v):
                sh_dn, sh_dns = (fx.Int64(comm_ops.wave_uniform_i64(a)) for a in more[4:])
                sh_m2 = sh_v // fx.Int32(sh_n2)
                if tid == fx.Int32(0):
                    comm_ops.wait_i32_until_equals(_sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(SH_READY * 4)
                        + fx.Int64(sh_m2) * fx.Int64(4), launch_epoch)
                fx.barrier()
                comm_ops.invalidate_l1()
                sh_out = fx.Int64(comm_ops.wave_uniform_i64(w2_ptrs[2]))
                sh_g2(lds_base=lds_base_i32, lds_i8=lds_i8, q=_sgpr_ptr(DispatchSlot.SH_ACT),
                    qs=_sgpr_ptr(DispatchSlot.SH_ACT_SCALE), w=sh_dn, sw=sh_dns, out=sh_out,
                    m_tile=sh_m2, n_tile=sh_v - sh_m2 * fx.Int32(sh_n2), rows=i32_cur_tok)
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)

            def _sh_gemm1():
                if const_expr(grid_mult == 2):
                    _sh_xquant_fixed()
                else:
                    _sh_xquant()
                sh_active = fx.Int32(1) == fx.Int32(1)
                while sh_active:
                    sh_u = _sh_claim(SH_HEAD)
                    if sh_u < sh_g1_units:
                        _sh_g1_unit(sh_u)
                    fx.barrier()
                    sh_active = sh_u < sh_g1_units

            def _sh_gemm2():
                sh_active = fx.Int32(1) == fx.Int32(1)
                while sh_active:
                    sh_v = _sh_claim(SH_HEAD2)
                    if sh_v < sh_g2_units:
                        _sh_g2_unit(sh_v)
                    fx.barrier()
                    sh_active = sh_v < sh_g2_units

            # Workgroups b and b + grid / 2 share a CU. A GEMM1 unit on a producer's CU slows its sends, and the
            # source flag waits for the slowest producer: the units go to the workgroups of the CUs without one, or
            # to all when those would need more than sh_turns turns each.
            sh_half = grid // 2
            sh_free_ctas = 2 * (sh_half - 1 - producers) if grid_mult == 2 else 0
            if const_expr(sh_free_ctas > 0):
                sh_mate = (cta < fx.Int32(sh_half)).select(cta + fx.Int32(sh_half), cta - fx.Int32(sh_half))
                sh_free = (cta > fx.Int32(producers)) & (sh_mate > fx.Int32(producers))
                if sh_free | (sh_g1_units > fx.Int32(sh_turns * sh_free_ctas)):
                    _sh_gemm1()
            else:
                _sh_gemm1()

        if const_expr(SIDE):
            # The second output's five addresses wait in words 12-21 of the work word.
            sd_g1, sd_g2 = side.runner(True, _SC0_SC1_CACHE), side.runner(False)
            sd_n1, sd_n2 = side.count(True, i32_cur_tok), side.count(False, i32_cur_tok)
            sd_base = fx.Int32(fx.ptrtoint(lds.work_word.ptr))
            sd_lds, sd_i8 = fx.Int32(fx.ptrtoint(lds.pool.ptr)), lds.pool.ptr

            # Read once: a readfirstlane right before the wait's loop would miss the wait states its load needs.
            sd_sync = _sgpr_ptr(DispatchSlot.SH_SYNC)

            def _sd_word(i):
                return sd_sync + fx.Int64(i * 4)

            def _sd_addr(i):
                return fx.Int64(comm_ops.wave_uniform_i64(fx.Int64(fx.ptr_load(
                    lds_typed_ptr(sd_base + fx.Int32(48 + 8 * i), T.i64, align=8)))))

            sd_unit = lds_typed_ptr(sd_base + fx.Int32(88), T.i32, align=4)

            def _sd_claim(word):
                if tid == fx.Int32(0):
                    fx.ptr_store(fx.Int32(comm_ops.atomic_add_agent(_sd_word(word), fx.Int32(1))), sd_unit)
                fx.barrier()
                return fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(sd_unit).ir_value()))

            def _sd_gemm1(limit):
                # At most ``limit`` units (0: until none is left).
                sd_left = fx.Int32(limit if limit else 1 << 30)
                while sd_left > fx.Int32(0):
                    sd_u = _sd_claim(SIDE_HEAD1)
                    sd_left = (sd_u < sd_n1).select(sd_left - fx.Int32(1), fx.Int32(0))
                    if sd_u < sd_n1:
                        sd_g1(sd_lds, sd_i8, _sd_addr(0), _sd_addr(1), _sd_addr(2), i32_cur_tok, sd_u)
                        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        fx.barrier()
                        if tid == fx.Int32(0):
                            comm_ops.atomic_add_agent(_sd_word(SIDE_DONE1), fx.Int32(1))
                    fx.barrier()

            def _sd_gemm2():
                sd_more = fx.Int32(1) == fx.Int32(1)
                while sd_more:
                    sd_v = _sd_claim(SIDE_HEAD2)
                    sd_more = sd_v < sd_n2
                    if sd_more:
                        if tid == fx.Int32(0):
                            comm_ops.wait_i32_until_equals(_sd_word(SIDE_DONE1), sd_n1)
                            comm_ops.invalidate_l1()
                        fx.barrier()
                        sd_g2(sd_lds, sd_i8, _sd_addr(2), _sd_addr(3), _sd_addr(4), i32_cur_tok, sd_v)
                        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()

            def _sd_leave():
                # The last workgroup out clears the words for the next launch.
                if tid == fx.Int32(0):
                    if fx.Int32(comm_ops.atomic_add_agent(_sd_word(SIDE_OUT), fx.Int32(1))) == fx.Int32(grid - 1):
                        for i in range_constexpr(SIDE_WORDS):
                            buf_copy_store(ptr_buf_tensor(_sd_word(0), fx.Int32), fx.Int32(i), fx.Int32(0),
                                cache_modifier=_SC0_SC1_CACHE)

            if tid == fx.Int32(0):
                for i in range_constexpr(5):
                    fx.ptr_store(more[i], lds_typed_ptr(sd_base + fx.Int32(48 + 8 * i), T.i64, align=8))
            fx.barrier()
            if const_expr(side_take[0]):
                if ~producer:
                    _sd_gemm1(side_take[0])

        if const_expr(SIDE_FRONT):
            # Unit u of n is workgroup grid - n + u's.
            sd_lds, sd_i8 = fx.Int32(fx.ptrtoint(lds.pool.ptr)), lds.pool.ptr
            sd_done, sd_out = (_sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(i * 4) for i in (SIDE_DONE1, SIDE_OUT))
            sd_n2 = side.count(False, i32_cur_tok)
            sd_u2 = cta - (fx.Int32(grid) - sd_n2)
            if const_expr(side.g1 is not None):
                sd_n1 = side.count(True, i32_cur_tok)
                sd_u1 = cta - (fx.Int32(grid) - sd_n1)
                if sd_u1 >= fx.Int32(0):
                    side.runner(True, _SC0_SC1_CACHE)(sd_lds, sd_i8, *more[:3], i32_cur_tok, sd_u1, more[5])
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    if tid == fx.Int32(0):
                        comm_ops.atomic_add_agent(sd_done, fx.Int32(1))
                if (sd_u2 >= fx.Int32(0)) & (tid == fx.Int32(0)):
                    # The last one here clears the words.
                    comm_ops.wait_i32_until_equals(sd_done, sd_n1)
                    comm_ops.invalidate_l1()
                    if fx.Int32(comm_ops.atomic_add_agent(sd_out, fx.Int32(1))) == sd_n2 - fx.Int32(1):
                        for word in (sd_done, sd_out):
                            buf_copy_store(ptr_buf_tensor(word, fx.Int32), fx.Int32(0), fx.Int32(0),
                                cache_modifier=_SC0_SC1_CACHE)
                fx.barrier()
            if sd_u2 >= fx.Int32(0):
                side.runner(False)(sd_lds, sd_i8, *more[2:5], i32_cur_tok, sd_u2, more[5])
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                fx.barrier()

        def _local_plan(first_claim):
            # Wave 0: wait for the sources, then build this workgroup's plan tables in LDS. The counts are final
            # once the sources are done; they are read past L2 (the last workgroup of an earlier launch zeroed
            # them). Returns the plan word.
            lane = tid & fx.Int32(63)
            a_running = None

            def _wait_sources():
                a_done = _disp_ptr(DispatchSlot.COUNT_DONE)
                for source in range(lane, npes, 64):
                    done_index = parity * fx.Int32(npes) + source
                    comm_ops.wait_i32_until_equals(a_done + fx.Int64(done_index) * fx.Int64(4), expected)
                comm_ops.invalidate_l1()

            def _running():
                return _disp_ptr(DispatchSlot.RUNNING) + fx.Int64(parity) * fx.Int64(epr * 4)

            def _source_counts(safe):
                # The rows of the lane's expert, from the count headers or, once every source is done, its counter.
                if const_expr(own_rows):
                    counts = read_count_headers(own_win + fx.Int64(peer_off["headers"]), parity, lane, npes, epr,
                        launch_epoch)
                    comm_ops.invalidate_l1()
                    return counts
                _wait_sources()
                return fx.Int32(buf_copy_load(ptr_buf_tensor(_running(), fx.Int32), safe,
                    cache_modifier=_SC0_SC1_CACHE))

            count_in = None
            if const_expr(ARRIVE):
                # An XCD's first claimer reads the counts and leaves them, tagged with the launch's epoch, in the
                # XCD's record; its other workgroups read the record.
                safe = (lane < fx.Int32(epr)).select(lane, fx.Int32(0))
                rec = fx.Int64(comm_ops.wave_uniform_i64(_disp_ptr(DispatchSlot.SH_SYNC))) + fx.Int64(
                    fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)) * fx.Int64(PLAN_REC_STRIDE)
                if const_expr(sh_ksplit or sh_rec):
                    rec = rec + fx.Int64(PLAN_REC_SHARED_OFF)
                count_in = fx.Int32(0)
                if fx.Int32(rocdl.readfirstlane(T.i32, first_claim)) == fx.Int32(0):
                    count_in = _source_counts(safe)
                    if lane < fx.Int32(epr):
                        buf_copy_store(ptr_buf_tensor(rec, fx.Int64), lane, (fx.Int64(launch_epoch) << fx.Int64(32))
                            | (fx.Int64(count_in) & fx.Int64(0xFFFFFFFF)), fx.Int64, cache_modifier=_SC0_SC1_CACHE)
                        if const_expr("phys_cnt" in peer_off):
                            if (fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)) == fx.Int32(0):
                                pc_stride = ((epr * 8 + 127) // 128) * 128
                                pc_slot = launch_epoch & fx.Int32(15)
                                pc_win = fx.Int64(comm_ops.wave_uniform_i64(disp_t[fx.Int32(PEER_BASE_SLOTS[0]) + i32_rank]))
                                pc_base = pc_win + fx.Int64(peer_off["phys_cnt"]) + fx.Int64(pc_slot * fx.Int32(pc_stride))
                                comm_ops.store_i64_global_system_monotonic(
                                    pc_base + fx.Int64(lane) * fx.Int64(8),
                                    (fx.Int64(launch_epoch) << fx.Int64(32))
                                    | (fx.Int64(count_in) & fx.Int64(0xFFFFFFFF)),
                                )
                else:
                    rec_addr = rec + fx.Int64(safe) * fx.Int64(8)
                    seen = comm_ops.load_i64_global_agent(rec_addr)
                    while fx.Int32(seen >> fx.Int64(32)) != launch_epoch:
                        seen = comm_ops.load_i64_global_agent(rec_addr)
                    comm_ops.invalidate_l1()
                    count_in = fx.Int32(seen & fx.Int64(0xFFFFFFFF))
            else:
                _wait_sources()
                a_running = _running()
                if const_expr("phys_cnt" in peer_off):
                    if (fx.Int32(rocdl.readfirstlane(T.i32, first_claim)) == fx.Int32(0)) & (
                        (fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)) == fx.Int32(0)
                    ):
                        pc_stride = ((epr * 8 + 127) // 128) * 128
                        pc_slot = launch_epoch & fx.Int32(15)
                        pc_win = fx.Int64(comm_ops.wave_uniform_i64(disp_t[fx.Int32(PEER_BASE_SLOTS[0]) + i32_rank]))
                        pc_base = pc_win + fx.Int64(peer_off["phys_cnt"]) + fx.Int64(pc_slot * fx.Int32(pc_stride))
                        run_t = ptr_buf_tensor(a_running, fx.Int32)
                        for chunk in range_constexpr(plan_chunks):
                            e_idx = fx.Int32(chunk * 64) + lane
                            if e_idx < fx.Int32(epr):
                                c_e = fx.Int32(buf_copy_load(run_t, e_idx, cache_modifier=_SC0_SC1_CACHE))
                                comm_ops.store_i64_global_system_monotonic(
                                    pc_base + fx.Int64(e_idx) * fx.Int64(8),
                                    (fx.Int64(launch_epoch) << fx.Int64(32))
                                    | (fx.Int64(c_e) & fx.Int64(0xFFFFFFFF)),
                                )
            chunks, total_tiles, routed_rows, max_count, no_overflow = _plan_counts(
                a_running, lane, epr, slots, tile_m, count_in=count_in)
            if const_expr(own_rows):
                # More rows than slots (repeated ids): no unit waits for the routes, and a late one would count after the
                # combine zeroed the counters, which blocks a later launch.
                if ~no_overflow:
                    _wait_sources()
            hot_expert = max_count >= fx.Int32(HOT_EXPERT_MIN_ROWS)
            plan = _plan_word(no_overflow, total_tiles, hot_expert, routed_rows, tile_m, topk)
            item_carry = fx.Int32(0) if const_expr(pairs) else None
            for chunk in range_constexpr(plan_chunks):
                count, tiles, tiles_before = chunks[chunk]
                slot = fx.Int32(chunk * 64) + lane
                fx.ptr_store(tiles_before + tiles, plan_ptr(incl_base, slot))
                fx.ptr_store(count, plan_ptr(count_base, slot))
                if const_expr(pairs):
                    # Every expert's m-tiles pair where the rank's m-tiles exceed one round of the grid, but none on a
                    # rank with a hot expert, where the long units end late.
                    n_two = tiles >> fx.Int32(1)
                    n_two = (total_tiles > fx.Int32(grid // N_TILES)).select(n_two, fx.Int32(0))
                    n_two = hot_expert.select(fx.Int32(0), n_two)
                    item_scan = _wave_inclusive_scan_i32(tiles - n_two, lane)
                    fx.ptr_store((item_scan + item_carry) | (n_two << fx.Int32(16)), plan_ptr(items_base, slot))
                    item_carry = item_carry + fx.Int32(rocdl.readlane(T.i32, item_scan, 63))
            return plan

        if tid == fx.Int32(0):
            xcd = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
            # The first claim overlaps the plan wait.
            first_local = fx.Int32(
                comm_ops.atomic_add_agent(a_work_head + fx.Int64(xcd) * fx.Int64(64), fx.Int32(1)))
            if const_expr(sh_touch):
                fx.ptr_store(first_local, claim_word)
        if const_expr(sh_touch):
            fx.barrier()
            if tid >= fx.Int32(64):
                _touch_shared_weights(fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(claim_word).ir_value())))
        if const_expr(w2s_touch):
            w2_sgprs = tuple(fx.Int64(comm_ops.wave_uniform_i64(ptr)) for ptr in w2_ptrs)
            if tid == fx.Int32(0):
                for i in range_constexpr(3):
                    fx.ptr_store(w2_sgprs[i], _w2_word(i))
            if tid >= fx.Int32(64):
                _touch_w2_scales(w2_sgprs[1])
        if const_expr(record is not None):
            # A wave of the last workgroup, while its first one waits for the sources: the last call, from the counts it left
            # in its window.
            if (cta == fx.Int32(grid - 1)) & (tid >= fx.Int32(64)) & (tid < fx.Int32(128)):
                rec_at = _disp_ptr(DispatchSlot.CALL_RECORD)
                pc_at = fx.Int64(disp_t[fx.Int32(PEER_BASE_SLOTS[0]) + i32_rank]) + fx.Int64(peer_off["phys_cnt"])
                pc_at = pc_at + fx.Int64((launch_epoch & fx.Int32(15)) * fx.Int32(((epr * 8 + 127) // 128) * 128))
                CR.report(rec_at, record[0], 0, i32_cur_tok, layer, fx.Int32(0), tid & fx.Int32(63), rec_t0,
                    record[1], topk, addr_in_idx, (pc_at, epr))
        if tid < fx.Int32(64):
            wave_plan = _local_plan(first_local)
            if tid == fx.Int32(0):
                fx.ptr_store(wave_plan, plan_word_ptr)
        fx.barrier()
        plan = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_word_ptr).ir_value()))
        num_valid = plan & fx.Int32((1 << _PLAN_FP8_ROWS_BIT) - 1)
        num_m_tiles = ceildiv(num_valid, fx.Int32(tile_m))
        # The GEMM1 units: N_TILES an m-tile; with pairs, of items: an m-tile pair or a lone m-tile.
        total_work = num_m_tiles * fx.Int32(N_TILES)
        if const_expr(pairs):
            total_items = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(items_base,
                fx.Int32(plan_words - 1))))) & fx.Int32(0xFFFF)
            total_work = (num_m_tiles > fx.Int32(0)).select(total_items * fx.Int32(N_TILES), fx.Int32(0))

        consumer_active = fx.Int32(1) == fx.Int32(1)
        work_scratch = fx.recast_iter(fx.Int32, lds.work_word.ptr)
        work_scratch_view = fx.make_view(work_scratch, fx.make_layout(1, 1))
        work_shard = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
        # The XCDs take equal slices of the units. A slice ends on a group of 4 n-tiles, whose output scales fill
        # whole 256-byte blocks, so no cache line of GEMM1's output is written by two XCDs (2 n-tiles cover the same
        # columns when N_TILES is no multiple of 4). GEMM2 reads GEMM1's output from the L2 of the XCD that wrote
        # it, but for the m-tiles a slice's end cuts (_count_tile).
        cut_tiles = 4 if N_TILES % 4 == 0 else 2
        assert N_TILES % cut_tiles == 0
        shard_base = ((work_shard * total_work) // fx.Int32(8)) & fx.Int32(-cut_tiles)
        shard_end = ((work_shard + fx.Int32(1)) * total_work) // fx.Int32(8) & fx.Int32(-cut_tiles)
        shard_work = shard_end - shard_base

        def _work_line(shard):
            # XCD ``shard``'s claim words: GEMM1's (then GEMM2's) claims, its own units in the two cut m-tiles,
            # GEMM2's claims with g2_early, the shared GEMM1 claims.
            return a_work_head + fx.Int64(shard) * fx.Int64(64)

        # The m-tiles the slice's ends cut (-1: none).
        cut_lo = (shard_base % fx.Int32(N_TILES) != fx.Int32(0)).select(
            shard_base // fx.Int32(N_TILES), fx.Int32(-1))
        cut_hi = (shard_end % fx.Int32(N_TILES) != fx.Int32(0)).select(
            shard_end // fx.Int32(N_TILES), fx.Int32(-1))

        def _cut_own(m):
            return (m == cut_lo) | (m == cut_hi)

        g1_fetch = fx.Int32(0)
        g1_leave = fx.Int32(0)
        early_thr = shard_work
        if const_expr(g2_early):
            # Every second workgroup leaves GEMM1 for GEMM2 after a unit claimed past g2_early / 16 of the slice, so
            # rows go back over the links while GEMM1 still runs.
            early_cta = ((fx.block_idx.x >> fx.Int32(3)) % fx.Int32(2)) == fx.Int32(0)
            early_thr = early_cta.select(shard_work * fx.Int32(g2_early) // fx.Int32(16), shard_work)
            # A rank without pairs runs column by column: no m-tile is complete before the slice's last units.
            early_thr = (total_work == num_m_tiles * fx.Int32(N_TILES)).select(shard_work, early_thr)

        def _bump_ready(m, inc):
            # Add inc finished units to m-tile m; the last of its N_TILES raises its ready epoch.
            cnt_addr = a_g2_cnt + fx.Int64(m) * fx.Int64(4)
            old_cnt = fx.Int32(comm_ops.atomic_add_agent(cnt_addr, inc))
            if old_cnt + inc == fx.Int32(N_TILES):
                epoch = launch_epoch
                if const_expr(pairs):
                    # m * (m + 1) is even: adds 0, so the epoch is formed at the store instead of held in a register.
                    epoch = launch_epoch + ((m * (m + fx.Int32(1))) & fx.Int32(1))
                comm_ops.store_i32_global_agent_release(a_g2_ready + fx.Int64(m) * fx.Int64(4), epoch)
                # Rewind the count for the next launch.
                comm_ops.atomic_add_agent(cnt_addr, fx.Int32(-N_TILES))

        def _count_tile(m, pair_m=None):
            # Count a finished unit of m-tile m. A cut m-tile runs on two XCDs: each counts its part once, by its
            # last own unit, after writing its L2 back for the other XCD's GEMM2 units. pairs: m is an item tile,
            # pair_m its (first m-tile, second m-tile or -1).
            inc = fx.Int32(1)
            if _cut_own(m):
                side = (m == cut_lo).select(fx.Int32(4), fx.Int32(8))
                own_hi = (shard_end < (m + fx.Int32(1)) * fx.Int32(N_TILES)).select(
                    shard_end, (m + fx.Int32(1)) * fx.Int32(N_TILES))
                own_lo = (shard_base > m * fx.Int32(N_TILES)).select(shard_base, m * fx.Int32(N_TILES))
                old_own = fx.Int32(comm_ops.atomic_add_agent(
                    _work_line(work_shard) + fx.Int64(side), fx.Int32(1)))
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

        def _run_tile(work, item=None):
            # A GEMM1 unit: the half-height body, else the full one. ``item`` (pairs): the (first m-tile, paired) of
            # the unit's item tile.
            m_tile = fx.Int32(rocdl.readfirstlane(T.i32, work // fx.Int32(N_TILES)))
            n_tile = fx.Int32(rocdl.readfirstlane(T.i32, work)) - m_tile * fx.Int32(N_TILES)
            if const_expr(item is not None):
                m_tile = item[0]
            expert, tile_row_base, rows, row_stride, pair = plan_lookup(m_tile)

            def _wait_rows(waves):
                # The unit's first weight loads are out: wave 0 (and wave 1 for a pair's second m-tile) waits for
                # its rows, then the L1 goes (a line can hold tokens' scales that land later).
                def wait():
                    if tid < fx.Int32(64 * waves):
                        sub = tid >> fx.Int32(6)
                        sub_rows = rows if const_expr(waves == 1) else (sub == fx.Int32(0)).select(rows, pair[2])
                        base = tile_row_base if const_expr(waves == 1) else tile_row_base + sub
                        wait_rows(a_arrived, base, row_stride, sub_rows, tid & fx.Int32(63), launch_epoch)
                        comm_ops.invalidate_l1()
                    fx.barrier()

                return wait

            def run(unit, waves=1, **kw):
                if own_rows:
                    kw["pre_rows"] = _wait_rows(waves)
                unit(lds_base=lds_base_i32, lds_i8=lds_i8, x=x, sx=scale_x, w=w, sw=scale_w, q=out, qs=out_scale,
                    srcmap=ring_srcmap, x_bytes=x_bytes, expert=expert, m_tile=m_tile, n_tile=n_tile,
                    tile_row_base=tile_row_base, rows=rows, row_stride=row_stride, **kw)

            def run_by_cache(bodies):
                # w_reuse: weights through the cache iff the expert has another m-tile, which reads them again.
                if const_expr(w_reuse):
                    if row_stride > fx.Int32(1):
                        run(bodies[0])
                    else:
                        run(bodies[3])
                else:
                    run(bodies[3])

            def run_full():
                run_by_cache(ring_g1)

            def run_single():
                if const_expr(half_rows):
                    if rows <= fx.Int32(half_rows):
                        run(ring_g1_half)
                    else:
                        run_full()
                elif const_expr(tile16):
                    if rows <= fx.Int32(16):
                        run_by_cache(ring_g1_t16)
                    else:
                        run_full()
                else:
                    run_full()

            if const_expr(item is not None):
                if item[1].select(fx.Int32(1), fx.Int32(0)) != fx.Int32(0):
                    run(ring_g1_pair, waves=2, slot_of=pair[0], row_ok=pair[1])
                else:
                    run_single()
            else:
                run_single()

        if const_expr(split_k):
            sk_last_ptr = lds_typed_ptr(fx.Int32(lds_scratch + 12), T.i32, align=4)

            def _sk_sum(acc, epilogue, cnt_addr, parts, piece):
                # A K piece's end: its fp32 partial goes to the scratch; the unit's last piece (all on one XCD, the
                # partials meet in its L2) sums the partials in piece order and runs the epilogue.
                def part(p):
                    return ptr_buf_tensor(parts + fx.Int64(p) * fx.Int64(G1_SK_PIECE_BYTES), fx.Float32,
                        unit_elems=4)

                flat = [(mi, c) for mi in range(len(acc)) for c in range(len(acc[mi]))]
                mine = part(piece)
                for i, (mi, c) in enumerate(flat):
                    buf_copy_store(mine, fx.Int32(i * _THREADS) + tid, acc[mi][c], fx.Float32, 4)
                rocdl.s_waitcnt(vmcnt=0)
                fx.barrier()
                if tid == fx.Int32(0):
                    old = fx.Int32(comm_ops.atomic_add_agent(cnt_addr, fx.Int32(1)))
                    last = (old == fx.Int32(split_k - 1)).select(fx.Int32(1), fx.Int32(0))
                    fx.ptr_store(last, sk_last_ptr)
                    if last != fx.Int32(0):
                        comm_ops.atomic_add_agent(cnt_addr, fx.Int32(-split_k))
                        comm_ops.invalidate_l1()
                fx.barrier()
                is_last = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(sk_last_ptr).ir_value()))
                if is_last != fx.Int32(0):
                    tot = None
                    for p in range_constexpr(split_k):
                        src = part(fx.Int32(p))
                        v = [buf_copy_load(src, fx.Int32(i * _THREADS) + tid, fx.Float32, 4)
                            for i in range(len(flat))]
                        tot = v if tot is None else [a + b for a, b in zip(tot, v)]
                    n_mma = len(acc[0])
                    epilogue([[tot[mi * n_mma + c] for c in range(n_mma)] for mi in range(len(acc))])

        # The slice's claims: its units, or with split_k the first sk_ctas units (one a workgroup of the XCD) whole
        # and split_k K pieces of each other unit, where at most G1_SK_MAXO are left and the pieces fit one round.
        v_work = shard_work
        if const_expr(split_k):
            sk_ctas = grid // 8
            sk_o = shard_work - fx.Int32(sk_ctas)
            sk_on = (sk_o > fx.Int32(0)) & (sk_o <= fx.Int32(G1_SK_MAXO)) & (
                sk_o * fx.Int32(split_k) <= fx.Int32(sk_ctas))
            v_work = sk_on.select(fx.Int32(sk_ctas) + sk_o * fx.Int32(split_k), shard_work)
            # Odd XCDs split their first units, so the m-tile they share with the XCD before waits for pieces in one
            # place, and start GEMM2 past them. In the slice: the first split unit, the first whole one, GEMM2's
            # first m-tile.
            sk_head = sk_on & ((work_shard & fx.Int32(1)) == fx.Int32(1))
            sk_ov0 = sk_head.select(fx.Int32(0), fx.Int32(sk_ctas))
            sk_w0 = sk_head.select(sk_o, fx.Int32(0))
            rot = ((shard_base + sk_o - fx.Int32(1)) // fx.Int32(N_TILES) + fx.Int32(1)) * fx.Int32(N_TILES)
            rot = rot - shard_base
            sk_rot = sk_head.select((rot < shard_work).select(rot, fx.Int32(0)), fx.Int32(0))
            sk_piece_ptr = lds_typed_ptr(fx.Int32(lds_scratch + 8), T.i32, align=4)
            sk_base = _sgpr_ptr(DispatchSlot.G1_SK)

            def _run_piece(work, piece):
                # One K piece of a split unit.
                m_tile = fx.Int32(rocdl.readfirstlane(T.i32, work // fx.Int32(N_TILES)))
                n_tile = fx.Int32(rocdl.readfirstlane(T.i32, work)) - m_tile * fx.Int32(N_TILES)
                expert, tile_row_base, rows, row_stride, _pair = plan_lookup(m_tile)
                ou = work_shard * fx.Int32(G1_SK_MAXO) + (work - shard_base - sk_ov0)
                cnt_addr = sk_base + fx.Int64(ou) * fx.Int64(4)
                parts = sk_base + fx.Int64(G1_SK_CNT_BYTES) + fx.Int64(ou) * fx.Int64(split_k * G1_SK_PIECE_BYTES)
                ring_g1_sk(lds_base=lds_base_i32, lds_i8=lds_i8, x=x, sx=scale_x, w=w, sw=scale_w, q=out,
                    qs=out_scale, srcmap=ring_srcmap, x_bytes=x_bytes, expert=expert, m_tile=m_tile, n_tile=n_tile,
                    tile_row_base=tile_row_base, rows=rows, row_stride=row_stride,
                    k_base=piece * fx.Int32(model_dim // 128 // split_k),
                    finish=lambda acc, epilogue: _sk_sum(acc, epilogue, cnt_addr, parts, piece))

        # The unit to count at the next claim: pend_m its m-tile, or with pairs its item tile, of m-tiles carry and
        # pend_m2 (-1: alone).
        pend_m = carry = pend_m2 = fx.Int32(-1)
        while consumer_active:
            if tid == fx.Int32(0):
                local_work = first_local
                g1_refetch = g1_fetch != fx.Int32(0)
                early_line = _work_line(work_shard) if g2_early else None
                if g1_refetch:
                    if const_expr(g2_early):
                        local_work = shard_work
                        if g1_leave == fx.Int32(0):
                            local_work = fx.Int32(comm_ops.atomic_add_agent(early_line, fx.Int32(1)))
                    else:
                        local_work = fx.Int32(comm_ops.atomic_add_agent(_work_line(work_shard), fx.Int32(1)))
                # The count of the unit before (its stores completed before the loop-end barrier) shares the claim's
                # round trip.
                if pend_m >= fx.Int32(0):
                    if const_expr(pairs):
                        _count_tile(pend_m, (carry, pend_m2))
                    else:
                        _count_tile(pend_m)
                unit = shard_base + local_work
                work = (local_work < shard_work).select(unit, total_work)
                if const_expr(split_k):
                    sk_p = local_work - fx.Int32(sk_ctas)
                    sk_is = sk_on & (sk_p >= fx.Int32(0))
                    sk_u = sk_is.select(sk_ov0 + (sk_p >> fx.Int32(split_k.bit_length() - 1)), local_work + sk_w0)
                    work = (local_work < v_work).select(shard_base + sk_u, total_work)
                    fx.ptr_store(sk_is.select(sk_p & fx.Int32(split_k - 1), fx.Int32(-1)), sk_piece_ptr)
                # The slice's GEMM2 units follow its GEMM1 units on the same counter: the claim that ends GEMM1 is
                # this workgroup's first GEMM2 unit.
                fx.ptr_store(local_work - v_work, g2_scratch)
                fx.ptr_store(Vec.from_elements([work], fx.Int32), work_scratch)
            fx.barrier()
            work = Vec(work_scratch_view.load())[0]
            has_work = (work < total_work).select(fx.Int32(1), fx.Int32(0))
            if const_expr(split_k):
                sk_piece = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(sk_piece_ptr).ir_value()))
            if const_expr(expert_major):
                in_order = has_work != fx.Int32(0)
                if const_expr(pairs):  # only on a rank that has none
                    in_order = in_order & (total_work == num_m_tiles * fx.Int32(N_TILES))
                if in_order:
                    work = _expert_major(work, shard_base, shard_end, N_TILES)
            if const_expr(pairs):
                item_pt = fx.Int32(rocdl.readfirstlane(T.i32, work // fx.Int32(N_TILES)))
                item_m, item_two = item_m0(item_pt)
                if has_work != fx.Int32(0):
                    _run_tile(work, item=(item_m, item_two))
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                carry = item_m
                pend_m2 = item_two.select(item_m + fx.Int32(1), fx.Int32(-1))
            else:
                if has_work != fx.Int32(0):
                    if const_expr(split_k):
                        if sk_piece >= fx.Int32(0):
                            _run_piece(work, sk_piece)
                        else:
                            _run_tile(work)
                    else:
                        _run_tile(work)
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
            if const_expr(split_k):
                # A split unit counts toward its m-tile once, by its last piece.
                sk_last = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(sk_last_ptr).ir_value()))
                sk_count = (sk_piece < fx.Int32(0)) | (sk_last != fx.Int32(0))
                pend_m = ((has_work != fx.Int32(0)) & sk_count).select(work // fx.Int32(N_TILES), fx.Int32(-1))
            else:
                pend_m = (has_work != fx.Int32(0)).select(work // fx.Int32(N_TILES), fx.Int32(-1))
            consumer_active = has_work != fx.Int32(0)
            g1_fetch = fx.Int32(1)
            if const_expr(g2_early):
                g1_leave = ((has_work != fx.Int32(0)) & (work - shard_base >= early_thr)).select(
                    fx.Int32(1), fx.Int32(0))

        if const_expr(SIDE and side_take[1]):
            # The side units' ring may cover the GEMM2 claim that the last GEMM1 claim left.
            sd_keep = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(g2_scratch).ir_value()))
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            _sd_gemm1(0)
            if tid == fx.Int32(0):
                fx.ptr_store(sd_keep, g2_scratch)
        if tid < fx.Int32(npes):
            g2_peer_base = ptr_buf_tensor(_disp_ptr(DispatchSlot.G2_P2P_COMB_INP), fx.Int64)[tid]
            fx.ptr_store(g2_peer_base, lds_typed_ptr(fx.Int32(lds_peer) + tid * fx.Int32(8), T.i64, align=8))
        # The XCD's GEMM2 units, at the same place in the m-tiles as its GEMM1 units: an m-tile that GEMM1 did not
        # cut keeps its GEMM2 on the XCD whose L2 holds its GEMM1 output.
        g2_lo, g2_hi = shard_base, shard_end
        if const_expr(pairs):
            # In m-tile units: item (pt, n) of a pair sits at 2 n of its first m-tile.
            def _m_pos(p):
                pt = p // fx.Int32(N_TILES)
                m0, two = item_m0(pt)
                at = m0 * fx.Int32(N_TILES) + (p - pt * fx.Int32(N_TILES)) * two.select(fx.Int32(2), fx.Int32(1))
                return (p < total_work).select(at, num_m_tiles * fx.Int32(N_TILES))

            g2_lo, g2_hi = _m_pos(shard_base), _m_pos(shard_end)
        g2_base = (g2_lo * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
        g2_units = (g2_hi * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES) - g2_base
        g2_head = _work_line(work_shard)
        g2_active = fx.Int32(1) == fx.Int32(1)
        g2_fetch = fx.Int32(0)
        g2_claim_base = v_work
        if const_expr(g2_early):
            # GEMM2 has its own claim word (word 3 of the XCD's line).
            g2_head = g2_head + fx.Int64(12)
            g2_fetch = fx.Int32(1)
            g2_claim_base = fx.Int32(0)
        # A rank that receives many rows returns them as FP8, half the traffic.
        fp8_rows = (plan >> fx.Int32(_PLAN_FP8_ROWS_BIT)) & fx.Int32(1)
        if const_expr(tok_done or bf16_rows):
            fp8_rows = fx.Int32(0)
        # The per-token counts: this launch's half, and the other one, which the combine zeroes.
        tok_base = _disp_ptr(DispatchSlot.TOK_DONE_OFF)
        tok_par = fx.Int64(launch_epoch & fx.Int32(1))
        tok_off = tok_base + tok_par * fx.Int64(max_tok * 4)
        tok_reset = tok_base + (fx.Int64(1) - tok_par) * fx.Int64(max_tok * 4)
        # GEMM2's pointers in SGPRs, loaded past GEMM1: held through its K loop, they would spill it.
        g2_aq, g2_ascale = (_sgpr_ptr(slot) for slot in (DispatchSlot.G2_AQ, DispatchSlot.G2_ASCALE))
        g2_w, g2_sw = (fx.Int64(comm_ops.wave_uniform_i64(ptr)) for ptr in w2_ptrs[:2])
        g2_srcmap, g2_wts = (fx.Int64(comm_ops.wave_uniform_i64(_slot_meta_ptr(slot))) for slot in (
            DispatchSlot.G2_STIDS, DispatchSlot.G2_SWEIGHTS))
        if const_expr(w2s_touch):
            g2_w, g2_sw = _w2_late(0), _w2_late(1)

        def _g2_tail(g2_n, ctx, w_ring, m_tile, rows, packed, weight, w_cm, run, act_rows):
            # A unit past its first weight steps: the K loop of body ``run`` (its accumulators cover act_rows rows),
            # the route metadata to LDS, the scatter.
            acc = run(ctx, w_ring, lds_base=lds_base_i32, lds_i8=lds_i8, m_tile=m_tile, aq=g2_aq, ascale=g2_ascale,
                w_cm=w_cm)
            if const_expr(act_rows == half_rows):
                acc = acc + [[fx.full(4, 0.0, fx.Float32) for _ in acc[0]] for _ in acc]
            if tid < fx.Int32(tile_m):
                packed = (tid < rows).select(packed, fx.Int32(slots))
                fx.ptr_store(packed, lds_typed_ptr(fx.Int32(lds_packed) + tid * fx.Int32(4), T.i32, align=4))
                fx.ptr_store(weight, lds_typed_ptr(fx.Int32(lds_weight) + tid * fx.Int32(4), T.f32, align=4))
            p2p_scatter_epilog(lds_base_i32, acc, g2_n, g2_wave, g2_lane, N_OUT=model_dim,
                BM=16 if act_rows == 16 else tile_m, BN=g2_cols, npes=npes, topk=topk, max_tok=max_tok,
                meta=Stage2Meta(lds_base_i32, lds_packed, lds_weight, lds_peer), fp8_rows=fp8_rows, lean=g2_lean,
                tok_off=tok_off if tok_done else None, wide_fp8=fp8_wide)

        def _run_g2(g2_m, g2_n, stolen=None):
            # A GEMM2 unit; weights as GEMM1's.
            g2_m = fx.Int32(rocdl.readfirstlane(T.i32, g2_m))
            g2_n = fx.Int32(rocdl.readfirstlane(T.i32, g2_n))
            expert, tile_row_base, rows, row_stride, _pair = plan_lookup(g2_m)
            # Thread 0's first read of the m-tile's ready epoch goes ahead of the first weight steps (always
            # streamed), which do not depend on it: a plain load past the caches whose value differs per lane (the
            # other lanes read out of bounds), so neither a volatile access nor a scalar copy waits for it at once.
            got = buf_copy_load(ptr_buf_tensor(a_g2_ready, fx.Int32, num_records_bytes=1 << 30),
                (tid == fx.Int32(0)).select(g2_m, fx.Int32(1 << 28)), cache_modifier=_SC0_SC1_CACHE)
            pos = tile_row_base + (tid & fx.Int32(tile_m - 1)) * row_stride
            if const_expr(not own_rows):
                packed = ptr_buf_tensor(g2_srcmap, fx.Int32)[pos]
                weight = ptr_buf_tensor(g2_wts, fx.Float32)[pos]
            ctx, w_ring = ring_g2_start(expert=expert, n_block=g2_n,
                unit_zero=(g2_m < fx.Int32(0)).select(g2_m, fx.Int32(0)), w=g2_w, sw=g2_sw, w_cm=2)
            # The wait's first compare (and so the wait for the first read) stays below the weight loads.
            rocdl.sched_barrier(0)
            if (tid == fx.Int32(0)) & (got != launch_epoch):
                comm_ops.spin_from_until_eq_i32(a_g2_ready + fx.Int64(g2_m) * fx.Int64(4), launch_epoch, got)
            if const_expr(stolen is not None):
                # Another XCD wrote the m-tile's GEMM1 output (its ready store released it past that XCD's L2):
                # this XCD's L2 may hold stale lines of it.
                if (tid == fx.Int32(0)) & (stolen != fx.Int32(0)):
                    comm_ops.fence_agent_acquire()
            fx.barrier()
            if const_expr(own_rows):
                # The slots landed before the m-tile's GEMM1 units ran: read them past the caches (a line can hold
                # slots that land later).
                packed = buf_copy_load(ptr_buf_tensor(g2_srcmap, fx.Int32), pos, cache_modifier=_SC0_SC1_CACHE)
                weight = fx.Vector.from_elements([buf_copy_load(ptr_buf_tensor(g2_wts, fx.Int32), pos,
                    cache_modifier=_SC0_SC1_CACHE)], fx.Int32).bitcast(fx.Float32)[0]
            tail = (g2_n, ctx, w_ring, g2_m, rows, packed, weight)

            def run_by_cache(run, act_rows):
                if const_expr(w_reuse):
                    if row_stride > fx.Int32(1):
                        _g2_tail(*tail, 0, run, act_rows)
                    else:
                        _g2_tail(*tail, 2, run, act_rows)
                else:
                    _g2_tail(*tail, 2, run, act_rows)

            if const_expr(half_rows):
                if rows <= fx.Int32(half_rows):
                    _g2_tail(*tail, 2, ring_g2_run_half, half_rows)
                else:
                    run_by_cache(ring_g2_run, tile_m)
            elif const_expr(tile16):
                if rows <= fx.Int32(16):
                    run_by_cache(ring_g2_run_t16, 16)
                else:
                    run_by_cache(ring_g2_run, tile_m)
            else:
                run_by_cache(ring_g2_run, tile_m)

        def _g2_slice(shard):
            # (first unit, units, claim word, claim base) of XCD ``shard``'s GEMM2 units.
            lo = ((shard * total_work) // fx.Int32(8)) & fx.Int32(-cut_tiles)
            hi = ((shard + fx.Int32(1)) * total_work) // fx.Int32(8) & fx.Int32(-cut_tiles)
            base = (lo * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
            head = _work_line(shard)
            claim_base = hi - lo
            if const_expr(g2_early):
                head = head + fx.Int64(12)
                claim_base = fx.Int32(0)
            return base, (hi * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES) - base, head, claim_base

        steal_word = lds_typed_ptr(fx.Int32(lds_scratch + 8), T.i32, align=4) if g2_steal else None

        def _steal():
            # Thread 0: the next GEMM2 unit of the first other XCD (in XCD order from this one) whose GEMM1 units
            # are all claimed and which has units left: (k << 16 | unit in its slice) for XCD work_shard + k, or -1.
            # The counter reads go out together; one fetch-add claims.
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
                # No load of this CU reaches the unit's m-tile before its ready epoch: the L1 goes here.
                comm_ops.invalidate_l1()
                if const_expr(g2_steal):
                    stolen_unit = fx.Int32(-1)
                    if fx.ptr_load(g2_scratch) >= g2_units:
                        stolen_unit = _steal()
                    fx.ptr_store(stolen_unit, steal_word)
            fx.barrier()
            g2_local = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(g2_scratch).ir_value()))
            u_base, u_units, u_local, u_stolen = g2_base, g2_units, g2_local, None
            if const_expr(g2_steal):
                s_word = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(steal_word).ir_value()))
                u_stolen = (s_word >= fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                v_base, v_units, _head, _cb = _g2_slice((work_shard + (s_word >> fx.Int32(16))) & fx.Int32(7))
                u_base = (u_stolen != fx.Int32(0)).select(v_base, g2_base)
                u_units = (u_stolen != fx.Int32(0)).select(v_units, g2_units)
                u_local = (u_stolen != fx.Int32(0)).select(s_word & fx.Int32(0xFFFF), g2_local)
            if u_local < u_units:
                g2_u = u_base + u_local
                if const_expr(split_k):
                    g2_r = u_local + sk_rot
                    g2_u = u_base + (g2_r >= u_units).select(g2_r - u_units, g2_r)
                if const_expr(expert_major):
                    g2_u = _expert_major(g2_u, u_base, u_base + u_units, g2_n_blocks)
                g2_m = g2_u // fx.Int32(g2_n_blocks)
                _run_g2(g2_m, g2_u - g2_m * fx.Int32(g2_n_blocks), u_stolen)
            g2_active = u_local < u_units
            g2_fetch = fx.Int32(1)

        if const_expr(sh_ksplit):
            # The workgroup's last waves may still read LDS.
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            _sh_gemm2()

        # This launch's flag: its epoch, the same on every rank.
        flag = fx.Int64(launch_epoch) + fx.Int64(1 << 40)
        combine(tid, g2_lane, g2_wave, _disp_ptr(DispatchSlot.FC_CNT), flag, _disp_ptr(DispatchSlot.FC_XDB),
            _disp_ptr(DispatchSlot.FC_P2P_XDB), _disp_ptr(DispatchSlot.FC_INP),
            _w2_late(2) if w2s_touch else fx.Int64(w2_ptrs[2]), addr_in_idx, i32_cur_tok, fx.Int32(grid), fp8_rows,
            _disp_ptr(DispatchSlot.RUNNING) + fx.Int64(parity) * fx.Int64(epr * 4), tok_off, tok_reset,
            _disp_ptr(DispatchSlot.FC_XDB_OFF), _retire)
        if const_expr(SIDE):
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            _sd_gemm1(0)
            _sd_gemm2()
            _sd_leave()
        if const_expr(record is not None):
            if cta % fx.Int32(8) == fx.Int32(0):
                fx.barrier()
                if tid == fx.Int32(0):
                    CR.over(_disp_ptr(DispatchSlot.CALL_RECORD), record[0], (cta // fx.Int32(8)) & fx.Int32(127))

    value_attrs = {
        "rocdl.waves_per_eu": grid_mult,
        "rocdl.flat_work_group_size": f"{_THREADS},{_THREADS}",
        # No AGPRs: with them the registers split 128 / 128, and the ring K loops spill or copy operands between the
        # halves.
        "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]],
    }
    name = f"mega_moe_small_p{npes}_h{model_dim}_c{max_tok}_m{tile_m}" + ("_shared" if sh_ksplit or side else "")
    launch_args = dict(grid=(grid, 1, 1), block=(_THREADS, 1, 1))

    if sh_ksplit or side is not None:

        @flyc.kernel(name=name, known_block_size=[_THREADS, 1, 1])
        def kernel_more(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
            addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
            addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32, m0: fx.Int64,
            m1: fx.Int64, m2: fx.Int64, m3: fx.Int64, m4: fx.Int64, m5: fx.Int64, addr_w2: fx.Int64,
            addr_w2_scale: fx.Int64, addr_out: fx.Int64,
        ):
            body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts,
                addr_parity, addr_expected, i32_rank, (addr_w2, addr_w2_scale, addr_out), (m0, m1, m2, m3, m4, m5))

        @flyc.jit
        def launch_more(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
            addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
            addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32, m0: fx.Int64,
            m1: fx.Int64, m2: fx.Int64, m3: fx.Int64, m4: fx.Int64, m5: fx.Int64, addr_w2: fx.Int64,
            addr_w2_scale: fx.Int64, addr_out: fx.Int64, stream: fx.Stream,
        ):
            kernel_more(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, m0, m1, m2, m3, m4, m5, addr_w2, addr_w2_scale,
                addr_out, value_attrs=value_attrs).launch(stream=stream, **launch_args)

        return launch_more

    @flyc.kernel(name=name, known_block_size=[_THREADS, 1, 1])
    def kernel(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32, addr_w2: fx.Int64,
        addr_w2_scale: fx.Int64, addr_out: fx.Int64,
    ):
        body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts,
            addr_parity, addr_expected, i32_rank, (addr_w2, addr_w2_scale, addr_out), None)

    @flyc.jit
    def launch(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32, addr_w2: fx.Int64,
        addr_w2_scale: fx.Int64, addr_out: fx.Int64, stream: fx.Stream,
    ):
        kernel(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts,
            addr_parity, addr_expected, i32_rank, addr_w2, addr_w2_scale, addr_out, value_attrs=value_attrs,
        ).launch(stream=stream, **launch_args)

    return launch
# fmt: on
