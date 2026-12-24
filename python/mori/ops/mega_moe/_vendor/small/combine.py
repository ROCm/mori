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
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage2.py: the row scatter, cut to the settings the
# small-path kernel uses, its stores written through (mori).

# ruff: noqa: B023
"""The rows' way back on the small path: the weighted cross-rank scatter of a GEMM2 tile's rows (from
``mega_moe_stage2.py``), and the combine: the last workgroups to finish GEMM2 sum each token's rows, wherever they came from.

``out[t] = bf16(sum_k f32(rows[t * topk + k]))``, an invalid (-1) slot adding zero."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.protocol import construct_from_ir_values, extract_to_ir_values
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cvt_pk_f32_fp8
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .. import comm_ops
from ..mxfp4_gemm_common import _fabs_f32 as fabs_f32
from ..mxfp4_gemm_common import lds_typed_ptr, lds_vec_load
from ..tensor_shim import buf_copy_store, ptr_buf_tensor
from ..waveops import load_at, quad_umax_f32, store_at
from .gemm_ring import NUM_WAVES

# --- the scatter ------------------------------------------------------------------------------------


# sc0 sc1 (system coherent): a store is written through to memory, visible to other CUs and peers; and nt with it.
_SC0_SC1_CACHE, _SC0_SC1_NT = 17, 19
# The rows of a rank's first tokens return as BF16 from every sender.
BF16_HEAD_TOKENS = 4


@flyc.jit
def _fp8_scale_for_leader(is_leader, local_max):
    e8m0 = fx.Int32(0)
    if is_leader:
        max_bits = local_max.bitcast(fx.Int32)
        working_bits = (local_max * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(
            fx.Int32
        )
        mantissa = working_bits & fx.Int32(0x7FFFFF)
        biased_exp = (working_bits >> fx.Int32(23)) & fx.Int32(0xFF)
        e8m0 = (mantissa != fx.Int32(0)).select(biased_exp + fx.Int32(1), biased_exp)
        e8m0 = (e8m0 > fx.Int32(0xFF)).select(fx.Int32(0xFF), e8m0)
        e8m0 = (max_bits == fx.Int32(0)).select(fx.Int32(0), e8m0)
    return e8m0


def _inv_e8m0_scale(e8m0):
    """1 / 2^(e8m0 - 127) as an f32: the exact power of two 2^(127 - e8m0), for E8M0 scales in [0, 254]."""
    return ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)


def _pack_fp8_e4m3(vals, e8m0):
    """Pack ``vals / 2^(e8m0 - 127)`` as E4M3 bytes, four per i32 word (RNE, as v_cvt_scalef32_pk_fp8_f32).

    Multiplying by the exact power-of-two inverse scale first (one v_pk_mul_f32 per pair) matches the scaled
    convert bit for bit for finite inputs. The first convert of a word seeds its tied destination with the
    scaled value it consumes (the word_sel=True convert then overwrites the other half), so no zero seed is
    materialized.
    """
    scaled = fx.Vector.from_elements(vals, fx.Float32) * _inv_e8m0_scale(e8m0)
    words = []
    for word in range_constexpr(len(vals) // 4):
        v = [fx.Float32(scaled[word * 4 + q]) for q in range_constexpr(4)]
        lo = fx.rocdl.cvt_pk_fp8_f32(T.i32, v[0], v[1], v[0].bitcast(fx.Int32), False)
        words.append(fx.Int32(fx.rocdl.cvt_pk_fp8_f32(T.i32, v[2], v[3], lo, True)))
    return fx.Vector.from_elements(words, fx.Int32)


def _fp8_quant_1x32(vals, lane):
    """Quantize this lane's ``vals`` to FP8 with one E8M0 scale per 32-wide lane group.

    The ``32 // len(vals)`` adjacent lanes of a group share the |max|; the group's first
    lane, its leader, derives the scale and broadcasts it.  Returns the E8M0
    scale, the packed FP8 words and the leader predicate.
    """
    scatter_vec = len(vals)
    local_max = fabs_f32(vals[0])
    for q in range_constexpr(1, scatter_vec):
        local_max = local_max.maximumf(fabs_f32(vals[q]))
    scale_group_lanes = 32 // scatter_vec
    # Lowers to v_mov_b32_dpp quad_perm (xor 1, 2) + v_maximum3: no ds_bpermute address VGPRs or lgkmcnt waits.
    local_max = fx.coop.warp_max(local_max, width=scale_group_lanes)
    leader_lane = lane & fx.Int32(~(scale_group_lanes - 1))
    is_leader = (lane & fx.Int32(scale_group_lanes - 1)) == fx.Int32(0)
    leader_e8m0 = _fp8_scale_for_leader(is_leader, local_max)
    e8m0 = fx.Int32(fx.shuffle_idx(leader_e8m0, leader_lane, 64))
    packed_words = _pack_fp8_e4m3(vals, e8m0)
    return e8m0, packed_words, is_leader


def _fp8_quant_1x32_lean(vals):
    """_fp8_quant_1x32 for 8 values a lane without LDS round trips: the 4-lane |max| by DPP, and every lane derives
    the E8M0 scale itself (the mantissa carry rounds the exponent up, and a zero max gives 0). Returns the scale and
    the packed words."""
    assert len(vals) == 8
    local_max = fabs_f32(vals[0])
    for q in range_constexpr(1, 8):
        local_max = local_max.maximumf(fabs_f32(vals[q]))
    local_max = quad_umax_f32(local_max)
    working_bits = (local_max * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(
        fx.Uint32
    )
    e8m0 = (working_bits + fx.Uint32(0x7FFFFF)) >> fx.Uint32(23)
    e8m0 = (e8m0 > fx.Uint32(0xFF)).select(fx.Uint32(0xFF), e8m0).bitcast(fx.Int32)
    return e8m0, _pack_fp8_e4m3(vals, e8m0)


class _LdsTable:
    """One typed table of Stage2Meta: ``t[i]`` loads row ``i``, ``t + i`` is its pointer (for ``fx.ptr_store``).

    Addresses are i32 byte arithmetic from the pool base, as the GEMM2 helpers address LDS, so the backend
    folds the table offset into the ``ds_*`` immediate and pairs neighbouring tables (``ds_read2``); a typed
    ``add_offset`` chain off the pool pointer does not (it splits those reads and adds SALU work).
    """

    def __init__(self, base_i32, byte_off, elem_ty, align):
        self._base, self._off, self._ty, self._align = (
            base_i32,
            byte_off,
            elem_ty,
            align,
        )
        self._bytes = elem_ty.width // 8

    def at_byte(self, byte_off):
        """Pointer at a byte offset into the table."""
        return lds_typed_ptr(
            self._base + fx.Int32(self._off) + byte_off, self._ty, align=self._align
        )

    def __add__(self, i):
        return self.at_byte(fx.Int32(i) * fx.Int32(self._bytes))

    def __getitem__(self, i):
        return fx.ptr_load(self + i)


class Stage2Meta:
    """Typed LDS views of the Stage2 epilogue's route metadata, which follows the GEMM2 compute region of
    one LDS pool: ``packed`` route ids (i32) and ``weight`` (f32) per tile row, and the ``peer`` combine-input
    base table (i64 per rank).

    The views hang off the pool's own base address (``ptrtoint`` of its SharedAllocator pointer), so no
    access assumes the pool sits at LDS address 0. That i32 is the only IR value, so a Stage2Meta crosses
    rewritten ``if``/loop regions like a scalar.
    """

    def __init__(self, pool_base_i32, packed_off, weight_off, peer_off):
        self._base = fx.Int32(pool_base_i32)
        self._offs = (packed_off, weight_off, peer_off)

    def __extract_to_ir_values__(self):
        return extract_to_ir_values(self._base)

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        obj = object.__new__(cls)
        obj._base = construct_from_ir_values(
            type(exemplar._base), exemplar._base, values
        )
        obj._offs = exemplar._offs
        return obj

    @property
    def packed(self):
        return _LdsTable(self._base, self._offs[0], T.i32, 4)

    @property
    def weight(self):
        return _LdsTable(self._base, self._offs[1], T.f32, 4)

    @property
    def peer(self):
        return _LdsTable(self._base, self._offs[2], T.i64, 8)

    def peer_pair(self, pe):
        """Peer ``pe``'s base as its (lo, hi) i32 words, one 8-byte LDS read."""
        v = fx.Vector(
            lds_vec_load(
                self._base,
                fx.Int32(self._offs[2]) + pe * fx.Int32(8),
                fx.Vector.make_type(2, fx.Int32),
                fx.Int32,
                align=8,
            )
        )
        return fx.Int32(v[0]), fx.Int32(v[1])


# fmt: off
def _store_i8_wt(addr_i64, val):
    # System monotonic byte store, sc0 sc1.
    fx.generic_store(comm_ops._to_ptr_global(addr_i64, fx.Int8, 1), val,
        memory_order=fx.AtomicOrdering.Monotonic, syncscope=fx.rocdl.SyncScope.OneAs)


def _store_v4_wt(addr_i64, pk):
    # 16 B store, sc0 sc1 (no LLVM form); s_nop 1: gfx950's 2 wait states after a >8 B store. SIInsertWaitcnts does
    # not see it: a later release must issue its own s_waitcnt vmcnt(0).
    llvm.InlineAsmOp(None, [fx.Int64(addr_i64).ir_value(), pk.bitcast(fx.Int32).ir_value()],
                     "global_store_dwordx4 $0, $1, off sc0 sc1\ns_nop 1", "v,v,~{memory}", has_side_effects=True)


def _route_slot(p):
    # Slots 8..15 set bit 31, so decode the high byte as unsigned.
    return p.shrui(fx.Int32(24)) & fx.Int32(0xFF)


def _wide_rows(lds_base, wave, lane, *, BM, BN, npes, topk, max_tok, meta):
    """The rows whose 8 columns a lane of the wide scatters stores: ``(row_lane, col, rows)``, ``rows`` a generator of
    (valid, peer base, destination token, top-k slot, the 8 weighted values) a pass.

    Lane l of wave w takes row ``it * NUM_WAVES * rpw + w * rpw + l // (BN // 8)`` in pass ``it``: a store covers
    ``rpw = 64 // (BN // 8)`` rows (two at BN 256), where the per-wave scatter covers one with ``BN // 8`` lanes.
    The rows of a store may go to different peers, hence global stores through each lane's own peer address (a
    buffer store needs one resource a wave); invalid rows are masked off."""
    tpr = BN // 8
    rpw = 64 // tpr
    rows_per_pass = NUM_WAVES * rpw
    assert 64 % tpr == 0 and BM % rows_per_pass == 0, (BM, BN)
    row_lane = lane % fx.Int32(tpr)
    col = row_lane * fx.Int32(8)
    row0 = wave * fx.Int32(rpw) + lane // fx.Int32(tpr)

    def rows():
        for it in range(BM // rows_per_pass):
            row = row0 + fx.Int32(it * rows_per_pass)
            p = meta.packed[row]
            weight = meta.weight[row]
            t = p & fx.Int32(0x00FFFFFF)
            s = _route_slot(p)
            dest_pe = t >> fx.Int32(max_tok.bit_length() - 1)
            dest_lid = t & fx.Int32(max_tok - 1)
            valid = (t < fx.Int32(npes * max_tok)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
            peer_lo, peer_hi = meta.peer_pair(valid.select(dest_pe, fx.Int32(0)))
            peer_base = fx.Int64((fx.Uint64(fx.Uint32(peer_hi)) << 32) | fx.Uint64(fx.Uint32(peer_lo)))
            v8 = fx.Vector(lds_vec_load(lds_base, (row * fx.Int32(BN + 4) + col) * fx.Int32(4),
                fx.Vector.make_type(8, fx.Float32), fx.Float32, align=16))
            yield valid, peer_base, dest_lid, s, [v8[i] * weight for i in range(8)]

    return row_lane, col, rows()


def _scatter_bf16_rows_wide(lds_base, n_block, wave, lane, *, row_bytes, BN, topk, **kw):
    """The tile staged in LDS as weighted BF16 rows to their peers, every lane storing 16 bytes. Each element is
    ``f32(acc) * f32(weight)`` rounded once, as in the per-wave scatter."""
    _, col, rows = _wide_rows(lds_base, wave, lane, BN=BN, topk=topk, **kw)
    col_off = n_block * fx.Int32(BN * 2) + col * fx.Int32(2)
    # Every pass's LDS reads go out before the first (masked) store.
    stores = []
    for valid, peer_base, dest_lid, s, vals in rows:
        pk = fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16)
        off = (dest_lid * fx.Int32(topk) + s) * fx.Int32(row_bytes) + col_off
        stores.append((valid, peer_base + fx.Int64(off), pk))

    for valid, addr, pk in stores:

        @flyc.jit
        def store_valid_row():
            if valid:
                _store_v4_wt(addr, pk)

        store_valid_row()


def _scatter_fp8_rows_wide(lds_base, n_block, wave, lane, *, row_bytes, BN, topk, N_OUT, **kw):
    """_scatter_bf16_rows_wide for FP8 rows (1x32 E8M0 scales after the values, BF16 row stride). The rows of
    destination tokens below BF16_HEAD_TOKENS stay BF16. Every lane derives its group's scale itself (no leader branch
    and broadcast)."""
    row_lane, col, rows = _wide_rows(lds_base, wave, lane, BN=BN, topk=topk, **kw)
    stores = []
    for valid, peer_base, dest_lid, s, vals in rows:
        e8m0, payload = _fp8_quant_1x32_lean(vals)
        leader = (lane & fx.Int32(3)) == fx.Int32(0)
        row = peer_base + fx.Int64((dest_lid * fx.Int32(topk) + s) * fx.Int32(row_bytes))
        head = dest_lid < fx.Int32(BF16_HEAD_TOKENS)
        fp8 = row + fx.Int64(n_block * fx.Int32(BN) + col)
        scale = row + fx.Int64(fx.Int32(N_OUT) + n_block * fx.Int32(BN // 32) + row_lane // fx.Int32(4))
        bf16 = row + fx.Int64(n_block * fx.Int32(BN * 2) + col * fx.Int32(2))
        pk = fx.Vector.from_elements(vals, fx.Float32)
        stores.append((valid, head, fp8, payload, leader, scale, e8m0, bf16, pk))

    for valid, head, fp8, payload, leader, scale, e8m0, bf16, pk in stores:

        @flyc.jit
        def store_valid_row():
            if valid:
                if head:
                    _store_v4_wt(bf16, pk.to(fx.BFloat16))
                else:
                    comm_ops.store_i64_global_system_monotonic(fp8, payload.bitcast(fx.Int64)[0])
                    if leader:
                        _store_i8_wt(scale, e8m0.to(fx.Int8))

        store_valid_row()


def p2p_scatter_epilog(lds_base, accm, n_block, wave, lane, *, N_OUT, BM, BN, npes, topk, max_tok, meta, fp8_rows,
    lean, tok_off, wide_fp8):
    """Stage one GEMM2 tile in LDS and scatter its weighted rows to their peers' combine inputs (BF16 row stride).

    ``accm[i][J]`` holds row ``16 i + lane % 16``, columns ``16 J + 4 (lane // 16)`` .. + 3 of the wave's ``BN //
    NUM_WAVES`` (the weights are the MFMA's operand A); the LDS rows are ``BN + 4`` floats apart. ``meta``
    (Stage2Meta): the tile's route rows and peer bases. ``fp8_rows`` (wave-uniform, run time): FP8 (1x32 E8M0) rows,
    but for the destination tokens below BF16_HEAD_TOKENS, else BF16 ones.

    ``lean`` (small tiles): wave w stores rows ``w + NUM_WAVES * i`` one a store; lane l reads row ``w + NUM_WAVES *
    l``'s route, weight and peer base once. Else every lane stores (_scatter_bf16_rows_wide; the FP8 rows too with
    ``wide_fp8``). ``tok_off`` (with ``lean``): the byte offset from a peer's combine input to
    this launch's per-token counters; each wave adds one to its rows' tokens there once its stores landed.
    """
    row_bytes = N_OUT * 2
    comb_bytes = max_tok * topk * row_bytes
    # The lane-fed peer bases decode the top-k slot as topk <= 8 does.
    assert tok_off is None or (lean and topk <= 8)
    log2_max_tok, mask_max_tok, recv_cap = max_tok.bit_length() - 1, max_tok - 1, npes * max_tok
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16

    def store_peer(peer_base, byte_off, value, elem, unit_elems, cache_modifier):
        # The units overlap at element stride: the index counts elements.
        size = elem.width // 8
        buf_copy_store(
            ptr_buf_tensor(peer_base, elem, unit_elems=unit_elems, num_records_bytes=comb_bytes, unit_stride=1),
            byte_off if const_expr(size == 1) else byte_off // fx.Int32(size), value, elem, unit_elems=unit_elems,
            cache_modifier=cache_modifier)

    fx.barrier()
    for i in range_constexpr(BM // 16):
        for J in range_constexpr(BN // NUM_WAVES // 16):
            col = wave * fx.Int32(BN // NUM_WAVES) + J * 16 + lane_div_16 * 4
            fx.ptr_store(fx.Vector(accm[i][J]), lds_typed_ptr(lds_base, T.f32, align=16,
                byte_offset=((fx.Int32(i * 16) + lane_mod_16) * fx.Int32(BN + 4) + col) * fx.Int32(4)))
    fx.barrier()

    if const_expr(lean):
        p_lanes_off = (wave + (lane % fx.Int32(BM // NUM_WAVES)) * fx.Int32(NUM_WAVES)) * fx.Int32(4)
        p_lanes = fx.ptr_load(meta.packed.at_byte(p_lanes_off))
        w_lanes = fx.ptr_load(meta.weight.at_byte(p_lanes_off)).bitcast(fx.Int32)
        t_l = p_lanes & fx.Int32(0x00FFFFFF)
        pe_l = t_l >> fx.Int32(log2_max_tok)
        valid_l = ((t_l < fx.Int32(recv_cap)) & ((p_lanes >> fx.Int32(24)) < fx.Int32(topk))
            & (pe_l < fx.Int32(npes)))
        peer_lo_l, peer_hi_l = meta.peer_pair(valid_l.select(pe_l, fx.Int32(0)))

    def scatter_rows_by_wave():
        # Wave w scatters rows w, w + NUM_WAVES, ...: one row a store, BN // 8 lanes active.
        for row_iter in range_constexpr(BM // NUM_WAVES):
            row = wave + fx.Int32(row_iter * NUM_WAVES)
            if const_expr(lean):
                p = fx.Int32(rocdl.readlane(T.i32, p_lanes, row_iter))
                weight = fx.Int32(rocdl.readlane(T.i32, w_lanes, row_iter)).bitcast(fx.Float32)
            else:
                p = meta.packed[row]
                weight = meta.weight[row]
                p = fx.Int32(rocdl.readfirstlane(T.i32, p))
                weight = fx.Float32(rocdl.readfirstlane(T.f32, weight))
            t = p & fx.Int32(0x00FFFFFF)
            s = p >> fx.Int32(24) if const_expr(topk <= 8 and lean) else _route_slot(p)
            dest_pe = t >> fx.Int32(log2_max_tok)
            dest_lid = t & fx.Int32(mask_max_tok)
            valid = (t < fx.Int32(recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
            dest_pe_safe = valid.select(dest_pe, fx.Int32(0))
            if const_expr(lean):
                lo = fx.Uint32(rocdl.readlane(T.i32, peer_lo_l, row_iter))
                hi = fx.Uint32(rocdl.readlane(T.i32, peer_hi_l, row_iter))
                peer_base = fx.Int64((fx.Uint64(hi) << 32) | fx.Uint64(lo))
            else:
                peer_base = fx.Int64(rocdl.readfirstlane(T.i64, meta.peer[dest_pe_safe]))
            row_base = (dest_lid * fx.Int32(topk) + s) * fx.Int32(row_bytes)

            # Inactive lanes read safe LDS and issue a bounded OOB store.
            active = lane < fx.Int32(BN // 8)
            col = active.select(lane * fx.Int32(8), fx.Int32(0))
            v8 = fx.Vector(lds_vec_load(lds_base, (row * fx.Int32(BN + 4) + col) * fx.Int32(4),
                fx.Vector.make_type(8, fx.Float32), fx.Float32, align=16))
            weighted = fx.Vector.from_elements([v8[i] * weight for i in range_constexpr(8)], fx.Float32)

            def store_fp8(row_off):
                e8m0, payload, leader = _fp8_quant_1x32([weighted[i] for i in range_constexpr(8)], lane)
                leader = active & leader
                store_peer(peer_base, (valid & active).select(row_off + col, fx.Int32(comb_bytes)), payload, fx.Int32,
                    2, _SC0_SC1_NT)

                @flyc.jit
                def store_scale_if_leader():
                    if leader:
                        scale_off = valid.select(row_base + fx.Int32(N_OUT) + n_block * fx.Int32(BN // 32)
                            + lane // fx.Int32(4), fx.Int32(comb_bytes))
                        store_peer(peer_base, scale_off, e8m0.to(fx.Int8), fx.Int8, 1, _SC0_SC1_NT)

                store_scale_if_leader()

            def store_bf16(row_off, pk):
                off = (valid & active).select(row_off + col * fx.Int32(2), fx.Int32(comb_bytes))
                store_peer(peer_base, off, pk, fx.BFloat16, 8, _SC0_SC1_CACHE)

            @flyc.jit
            def store_row():
                if (fp8_rows != fx.Int32(0)) & (dest_lid >= fx.Int32(BF16_HEAD_TOKENS)):
                    store_fp8(row_base + n_block * fx.Int32(BN))
                else:
                    store_bf16(row_base + n_block * fx.Int32(BN * 2), weighted.to(fx.BFloat16))

            store_row()

    if const_expr(lean):
        scatter_rows_by_wave()
    else:
        wide = dict(row_bytes=row_bytes, BM=BM, BN=BN, npes=npes, topk=topk, max_tok=max_tok, meta=meta)

        @flyc.jit
        def scatter_rows():
            if fp8_rows != fx.Int32(0):
                if const_expr(wide_fp8):
                    _scatter_fp8_rows_wide(lds_base, n_block, wave, lane, N_OUT=N_OUT, **wide)
                else:
                    scatter_rows_by_wave()
            else:
                _scatter_bf16_rows_wide(lds_base, n_block, wave, lane, **wide)

        scatter_rows()

    if const_expr(tok_off is not None):

        @flyc.jit
        def count_rows():
            # A row is stored by one wave only, and the heap is uncached: once this wave's stores completed its
            # rows are visible on their destinations.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            if valid_l & (lane < fx.Int32(BM // NUM_WAVES)):
                peer_l = fx.Int64(fx.Vector.from_elements([peer_lo_l, peer_hi_l], fx.Int32).bitcast(fx.Int64)[0])
                lid_l = t_l & fx.Int32(mask_max_tok)
                comm_ops.atomic_add_system(peer_l + tok_off + fx.Int64(lid_l) * fx.Int64(4), fx.Int32(1))

        count_rows()
# fmt: on

# --- the combine ------------------------------------------------------------------------------------


# fmt: off
def combine_lds_bytes(npes: int) -> int:
    """LDS bytes of the combine: ticket (4 B), flag (8 B at +8), one format word per peer (at +16)."""
    return 16 + npes * 4


def _store_row(acc, out, index, shared):
    """A lane's 8 summed values of a token row as BF16 at i32 ``index``. ``shared`` (or None): the row's
    shared-expert BF16 values, added to the BF16-rounded sum and rounded again (``routed + shared`` on BF16
    tensors)."""
    res = acc.to(fx.BFloat16)
    if const_expr(shared is not None):
        res = (res.to(fx.Float32) + fx.Vector(shared).bitcast(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
    store_at(res.bitcast(fx.Int32).ir_value(), out, index, 2)


def _fp8_values(words, scale_word, scale_byte):
    """8 FP8 values (2 words) times their group's E8M0 scale, byte ``scale_byte & 3`` of ``scale_word``."""
    e8m0 = (scale_word >> ((scale_byte & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
    scale = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
    quads = []
    for w in range_constexpr(2):
        lo = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=words[w], word_sel=False)
        hi = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=words[w], word_sel=True)
        quads.append(lo.shuffle(hi, [0, 1, 2, 3]) * scale)
    return quads[0].shuffle(quads[1], [0, 1, 2, 3, 4, 5, 6, 7])


def make_combine(*, lds_off, reducers, npes, topk, epr, max_tok, dim, g2_units, tok_done, bf16_rows, fp8_flat,
    shared_add):
    """The combine as a function of the kernel, called by every workgroup after its last GEMM2 unit.

    A workgroup takes a ticket once its row stores have landed. The last one tells the peers (this launch's flag <<
    1 | its rows' format), zeroes this launch's half of the expert counters and the other half of the per-token
    counts (both are next used two launches on), and runs ``retire``. The last ``reducers`` ones wait for
    every peer's flag and sum; the rows are in uncached memory, so they only drop their L1.

    ``tok_done``: a reducer takes a token once its count reaches its valid routes x ``g2_units`` (every sender
    counted BF16 rows), or once every flag is in. ``bf16_rows``: no rank sends FP8 rows. ``fp8_flat``: a token with
    FP8 rows loads every route's row in both formats at once and selects by its sender's, instead of a branch and a
    load a route. ``shared_add``: ``arg_out`` holds this rank's shared-expert rows, written before the tickets; the
    routed sum is added to them."""
    row_i32 = dim // 2
    chunks = row_i32 // 256
    assert row_i32 % 256 == 0
    assert not (tok_done and shared_add), "tok_done reducers do not wait for every flag"

    @flyc.jit
    def combine(tid: fx.Int32, lane: fx.Int32, wave: fx.Int32, arg_cnt: fx.Int64, arg_flag: fx.Int64,
        arg_xdb: fx.Int64, arg_p2p_xdb: fx.Int64, arg_inp: fx.Int64, arg_out: fx.Int64, arg_idx: fx.Int64,
        i32_cur_tok: fx.Int32, i32_grid: fx.Int32, i32_fp8_rows: fx.Int32, arg_running: fx.Int64,
        arg_tok_off: fx.Int64, arg_tok_reset: fx.Int64, arg_xdb_off: fx.Int64, retire):
        ticket_ptr = lds_typed_ptr(fx.Int32(lds_off), T.i32, align=4)
        flag_ptr = lds_typed_ptr(fx.Int32(lds_off + 8), T.i64, align=8)

        def fmt_ptr(peer):
            # A peer's format bit, shifted to its position.
            return lds_typed_ptr(fx.Int32(lds_off + 16) + peer * fx.Int32(4), T.i32, align=4)

        def zero(addr, n):
            words = ptr_buf_tensor(addr, fx.Int32)

            @flyc.jit
            def run():
                for i in range_constexpr((n + 255) // 256):
                    if tid + fx.Int32(i * 256) < fx.Int32(n):
                        buf_copy_store(words, tid + fx.Int32(i * 256), fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)

            run()

        def is_valid(eid):
            return (eid >= fx.Int32(0)) & (eid < fx.Int32(npes * epr))

        last = i32_grid - fx.Int32(1)
        peer_flag = load_at(arg_p2p_xdb, (tid < fx.Int32(npes)).select(tid, fx.Int32(0)), fx.Int64, 1)
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        if tid == fx.Int32(0):
            flag_lane = (arg_flag << fx.Int64(1)) | fx.Int64(i32_fp8_rows)
            ticket_lane = fx.Int32(comm_ops.atomic_add_agent(arg_cnt, fx.Int32(1)))
            fx.ptr_store(ticket_lane, ticket_ptr)
            fx.ptr_store(flag_lane, flag_ptr)
        fx.barrier()
        ticket = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(ticket_ptr).ir_value()))
        flag = fx.ptr_load(flag_ptr)

        if ticket == last:
            if tid < fx.Int32(npes):
                comm_ops.store_i64_global_system_monotonic(fx.Int64(peer_flag) + arg_xdb_off, flag)
            fx.barrier()
            if tid == fx.Int32(0):
                store_at(fx.Int32(0), arg_cnt, fx.Int32(0))
            zero(arg_running, epr)
            zero(arg_inp + arg_tok_reset, max_tok)
            retire(tid)
        nred = (i32_grid < fx.Int32(reducers)).select(i32_grid, fx.Int32(reducers))
        first = i32_grid - nred
        if ticket >= first:
            if const_expr(not tok_done):
                if tid < fx.Int32(npes):
                    seen = fx.Int64(comm_ops.spin_until_shifted_eq_i64(
                        arg_xdb + fx.Int64(tid) * fx.Int64(8), arg_flag, shift=1))
                    if const_expr(not bf16_rows):
                        fx.ptr_store(fx.Int32(seen & fx.Int64(1)) << tid, fmt_ptr(tid))
                    comm_ops.invalidate_l1()
            fx.barrier()
            fp8_peers = fx.Int32(0)
            if const_expr(not (tok_done or bf16_rows)):
                for peer in range_constexpr(npes):
                    fp8_peers = fp8_peers | fx.Int32(fx.ptr_load(fmt_ptr(fx.Int32(peer)), result_type=T.i32))
            inp = arg_inp
            idx = arg_idx
            out = arg_out
            items = i32_cur_tok * fx.Int32(chunks)
            worker = (ticket - first) * fx.Int32(4) + wave
            for item in range(worker, items, nred * fx.Int32(4)):
                tok = item // fx.Int32(chunks)
                col = (item - tok * fx.Int32(chunks)) * fx.Int32(256) + lane * fx.Int32(4)
                src = tok * fx.Int32(topk * row_i32) + col
                # The id and row loads go out together: an invalid slot's row is zeroed after the load.
                eids = [load_at(idx, tok * fx.Int32(topk) + fx.Int32(k), fx.Int32, 1) for k in range_constexpr(topk)]
                shared = load_at(out, tok * fx.Int32(row_i32) + col, fx.Int32, 4, _SC0_SC1_CACHE) if const_expr(
                    shared_add) else None
                if const_expr(tok_done):
                    nvalid = fx.Int32(0)
                    for k in range_constexpr(topk):
                        nvalid = nvalid + is_valid(eids[k]).select(fx.Int32(1), fx.Int32(0))
                    target = nvalid * fx.Int32(g2_units)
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
                    if const_expr(not bf16_rows):
                        fp8_peers = (cnt == target).select(fx.Int32(0), fbits & fx.Int32((1 << npes) - 1))
                    comm_ops.invalidate_l1()

                def sum_bf16():
                    vals = [load_at(inp, src + fx.Int32(k * row_i32), fx.Int32, 4, 2) for k in range_constexpr(topk)]
                    acc = Vec.filled(8, 0.0, fx.Float32)
                    for k in range_constexpr(topk):
                        valid = is_valid(eids[k])
                        words = fx.Vector(vals[k])
                        words = fx.Vector.from_elements(
                            [valid.select(words[w], fx.Int32(0)) for w in range_constexpr(4)], fx.Int32)
                        acc = acc + words.bitcast(fx.BFloat16).to(fx.Float32)
                    _store_row(acc, out, tok * fx.Int32(row_i32) + col, shared)

                @flyc.jit
                def sum_mixed(fp8_tok):
                    # Rows of both formats (fp8_tok: the peers whose are FP8). FP8: the lane's 8 values are 2 words at
                    # byte col * 2, their scale's byte is past the values.
                    acc = Vec.filled(8, 0.0, fx.Float32)
                    sc_byte = col // fx.Int32(16)

                    def row_bf16(row):
                        return load_at(inp, row + col, fx.Int32, 4, 2)

                    def row_fp8(row):
                        return load_at(inp, row + col // fx.Int32(2), fx.Int32, 2, 2)

                    def row_scale(row):
                        return load_at(inp, row + fx.Int32(dim // 4) + sc_byte // fx.Int32(4), fx.Int32, 1, 2)

                    flat = []
                    if const_expr(fp8_flat):
                        for k in range_constexpr(topk):
                            row = src - col + fx.Int32(k * row_i32)
                            flat.append((row_bf16(row), row_fp8(row), row_scale(row)))
                    for k in range_constexpr(topk):
                        valid = is_valid(eids[k])
                        peer = valid.select(eids[k], fx.Int32(0)) // fx.Int32(epr)
                        row = src - col + fx.Int32(k * row_i32)
                        contrib = Vec.filled(8, 0.0, fx.Float32)
                        if const_expr(fp8_flat):
                            bf16, fp8, scale = flat[k]
                            fp8 = _fp8_values(fx.Vector(fp8), scale, sc_byte)
                            bf16 = fx.Vector(bf16).bitcast(fx.BFloat16).to(fx.Float32)
                            is_fp8 = ((fp8_tok >> peer) & fx.Int32(1)) != fx.Int32(0)
                            contrib = fx.Vector.from_elements([valid.select(is_fp8.select(fp8[i], bf16[i]),
                                fx.Float32(0.0)) for i in range_constexpr(8)], fx.Float32)
                        else:
                            if valid:
                                if ((fp8_tok >> peer) & fx.Int32(1)) != fx.Int32(0):
                                    words = fx.Vector(row_fp8(row))
                                    contrib = _fp8_values(words, row_scale(row), sc_byte)
                                else:
                                    contrib = fx.Vector(row_bf16(row)).bitcast(fx.BFloat16).to(fx.Float32)
                        acc = acc + contrib
                    _store_row(acc, out, tok * fx.Int32(row_i32) + col, shared)

                if const_expr(bf16_rows):
                    sum_bf16()
                else:
                    fp8_tok = (tok < fx.Int32(BF16_HEAD_TOKENS)).select(fx.Int32(0), fp8_peers)
                    if fp8_tok == fx.Int32(0):
                        sum_bf16()
                    else:
                        sum_mixed(fp8_tok)

    return combine
# fmt: on
