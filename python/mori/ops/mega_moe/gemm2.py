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
"""MegaMoEV2 GEMM2 on an 8-wave 256x256 A8W4 main loop, for the SDMA Stage2.

Example 11's ``gemm2_8wave`` as example 14 runs it: plan-free on the stage1 layout's
counts, its items in GEMM1's tail (``lever2``); the same main loop as aiter's opt-in
``MegaMoEV2(stage2_sdma=True)`` path (ROCm/aiter#7196).

``out = act(A) @ w2[expert].T`` for the Stage1 output rows, weighted by the routing
weight and quantised to fp8 1x32, then written to the local send buffer ``S`` at
the plan kernel's ``out_row``; workgroup 0 ships finished chunks of ``S`` to the
peers with SDMA (see ``stage2``).

Inputs are MegaMoEV2's Stage2 inputs as they are:

* A    Stage1 output, fp8 ``[rows, K]`` in sorted-row (expert-major) order.
* A-s  Stage1 output scale ``_s1_osd``: ``shuffle_scale`` layout over rows padded to 256.
* B    w2, ``shuffle_weight_a16w4(w2, 16, False)``: per 16-row group and 128-K step a
       contiguous 1 KB block ``[k_lane 4][n 16][16 B]``, copied to LDS as is and read
       conflict-free -- lane (g, n) at ``g*256 + n*16``, 32 contiguous K of fp4.
* B-s  w2 scale, ``shuffle_scale_a16w4``: the same super-row layout as A-s.

Main loop: the 8-wave mxfp8 pipeline of ``mxfp8_gemm_8wave`` (2 x 4 waves, BK=128,
A and B through LDS with cur/next double buffers), grouped by expert and with an
fp4 B operand. A 256-row tile never straddles experts: each expert's SBM-padded
segment is split into 256-row tiles, found in-kernel from ``expert_tile_end``.

Epilogue: a wave's 32 columns of an N-half are exactly one fp8 1x32 group, so rows
are weighted and quantised in registers (group max over 16 lanes x 2 tiles) -- the
bytes the default Stage2 writes. fp8 rows and e8m0 go to a dedicated LDS stage,
then two rows per store (lanes 0-31 / 32-63) are written through (sc0|sc1) to
``S``; a row the plan marked ``OUT_ROW_P2P`` goes to the origin rank's
``comb_inp[slot]`` instead. Each finished work item counts once per sort tile
toward its chunk's completion counter.

F5: the quant's group max is 4 DPP max steps (no ds_swizzle round trips), its e8m0
takes 3 integer ops and its fp8 pack needs no zeroed register: fewer VALU, same bits.

Persistent: one workgroup per CU; workgroup 0 is the comm workgroup, the others
walk the (tile, N-block) work items.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith as fxa
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float4E2M1FN, T
from flydsl.expr.typing import Vector as Vec

from ._vendor import comm_ops
from ._vendor.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from ..gemm_ar._gemm_a8w8_8wave import (
    G2SLoader,
    S2RLoader,
    compute_global_swizzle,
    make_fp8_buffer_tensor,
    wait_barrier,
)
from ._vendor.kernels_common import set_slp_vectorize_once_used
from ._vendor.mxfp4_gemm_common import _fabs_f32 as fabs_f32
from ._vendor.mxfp4_gemm_common import (
    global_typed_ptr,
    lds_typed_ptr,
    lds_vec_load,
)
from ._vendor.tensor_shim import ptr_buf_tensor
from ._vendor.dispatch import (
    _wave_inclusive_scan_i32,
    _wave_reduce_max_i32,
)
from .lever2 import l2_add, l2_poll
from .lever2 import off_done as l2_off_done
from .lever2 import off_head as l2_off_head
from .stage2 import (
    CDONE_STRIDE,
    INV_P2P,
    OUT_ROW_P2P,
    PUSH_U,
    publish_flag,
    sdma_put_run,
    sdma_signal_peer,
    sdma_wait_consumed,
)

__all__ = ["compile_gemm2_8wave_sdma"]

#: MM_RET_MERGE: ``out_row`` of a row summed into its unit's anchor (staged in the merge arena, not in S)
MERGE_ROW = -3

#: F3: per built launcher (``id``), its kernel function, LDS struct and launch attributes (``fused`` calls
#: its body)
BUILT = {}
#: in the kernel name: bump when a module-level helper the kernel calls changes (``epi_quant_half``, ``e8m0_of``):
#: FlyDSL's cache key sees the kernel's own source and closure scalars, not the helpers' (as dispatch.PHASES_VER)
G2_VER = 9
#: F4 stamps per workgroup (int64) and items stamped per workgroup; F5: item k's epilogue steps at
#: [G2_TR_EPI + 8 k + j] (j: entry, row descriptors + S guard, quant 0, stores 0, quant 1, stores 1,
#: vmcnt(0) + barrier, atomics)
G2_TR_W, G2_TR_ITEMS, G2_TR_EPI = 256, 18, 38
#: F6: block 0 (comm WG) keeps per peer the last ``G2_TR_CHUNK_RING`` chunks it put, ``G2_TR_CHUNK_F`` int64 each
#: from [G2_TR_CHUNK]: (chunk, publish-complete time, put-issue time, lo, hi, land offset); [G2_TR_W - 2] of block 0 =
#: the R rows this rank expects (written by the host), of block 1 = the GEMM2 items of the call; the landing buffer
#: holds one time per block of G2_LAND_NB R rows (its last row's)
G2_TR_CHUNK, G2_TR_CHUNK_RING, G2_TR_CHUNK_F = 2, 4, 6
G2_LAND_NB = 16
#: F6 (addendum, pipeline pricing): past the 256 workgroups' rows of the stamp buffer, every chunk's record (peer p,
#: chunk ci < G2_TR_CH_MAX: [G2_TR_CH0 + (p G2_TR_CH_MAX + ci) G2_TR_CHUNK_F + f], the ring's fields), and per
#: lever-2 ticket t < G2_TR_TK_MAX: [G2_TR_TK0 + G2_TR_TK_F t + f] = (loop top, item start, item end, workgroup,
#: row base, valid rows)
G2_TR_CH0, G2_TR_CH_MAX = 256 * G2_TR_W, 64
G2_TR_TK0, G2_TR_TK_MAX, G2_TR_TK_F = G2_TR_CH0 + 4096, 16384, 6


def memrealtime():
    """The 100 MHz wall clock (as example 13's ``sdma_dispatch.memrealtime``), for the F4 stamps."""
    return fx.Int64(
        _llvm.InlineAsmOp(
            T.i64,
            [],
            "s_memrealtime $0\ns_waitcnt lgkmcnt(0)",
            "=s",
            has_side_effects=True,
        ).res
    )


#: Plan-free section table in LDS (``plan_free=True``), int32 words: ``REC[expert][pe]`` =
#: {rows for pe in all sections before the expert's normal section, exclusive pe-prefix of the
#: normal section's counts, the normal section's count for pe, -}; ``PE[pe]`` = {group rows from
#: pe, exclusive pe-prefix of them, avail, send_base, n_send, -, -, -}; ``MISC`` = {pair expert a,
#: pair expert b, pair enabled, SBM-padded group section, members, -, -, -}.
PF_REC_W = 4
PF_PE_W = 8
PF_MISC_W = 8


@flyc.jit
def _spin_ge_from(addr_i64, cur0, val):
    """Spin until the system-scope i32 at ``addr_i64`` reaches ``val``; ``cur0`` is a first
    reading already loaded. Relaxed loads, no acquire (an acquire is a whole-L2 invalidate).
    Compared as a signed difference: the call counters it waits on wrap at 2^31.
    """
    cur = fx.Int32(cur0)
    while (cur - fx.Int32(val)) < fx.Int32(0):
        rocdl.s_sleep(1)
        cur = fx.Int32(comm_ops.load_i32_global_system(addr_i64))
    return cur


def _st_i32(addr_i64, idx, v):
    """``((int32*)addr_i64)[idx] = v``. Stores go through these helpers: a subscript store whose target
    names a kernel closure variable inside control flow makes FlyDSL's AST rewriter treat that name as
    a local of the enclosing function."""
    global_typed_ptr(addr_i64, T.i32)[idx] = fx.Int32(v)


def _st_i64(addr_i64, idx, v):
    """F4 stamps: ``((int64*)addr_i64)[idx] = v`` (a helper for the same reason as ``_st_i32``)."""
    global_typed_ptr(addr_i64, T.i64, 8)[idx] = fx.Int64(v)


def _box_set(box, v):
    """F5 stamps: ``box[0] = v`` at trace time (the item index the epilogue stamps under), a helper for
    the same reason as ``_st_i32``."""
    box[0] = v


def _st_lds_i32(base_i32, idx, v):
    lds_typed_ptr(base_i32, T.i32)[idx] = fx.Int32(v)


def opaque_i64(v):
    """``v`` (wave-uniform i64) through an identity the compiler cannot see through, so an
    address derived from a kernel argument is formed where it is used instead of being hoisted
    out of the persistent loop (and kept live across the K loop)."""
    return fx.Int64(
        _llvm.inline_asm(
            res=T.i64,
            operands_=[fx.Int64(v).ir_value()],
            asm_string="s_mov_b64 $0, $1",
            constraints="=s,s",
            has_side_effects=True,
        )
    )


BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 128
#: MM_G2_SHAPE: the item shapes the kernel builds (rows x columns; the same 2 x 4 waves, MFMA count and LDS bytes)
G2_SHAPES = ((256, 256), (128, 512))
#: in the kernel name of a non-default shape: bump when its code path changes
G2_SHAPE_VER = 1
LDS_LIMIT_BYTES = 160 * 1024
#: Send-buffer stores: sc0|sc1, write-through to memory, so retiring them is the
#: release the copy engine needs (a system-scope release per item would instead
#: write back the whole L2).
SEND_CM = 1 | 16


class G2SLoaderCM(G2SLoader):
    """``MM_W2_NT``: a ``G2SLoader`` whose buffer -> LDS loads carry cache modifier ``cm`` (2 nt, 3 nt | sc0)."""

    def __init__(self, rsrc, cm, gl_offsets, n_load_steps, lds_dtype, wave_id):
        super().__init__(None, gl_offsets, n_load_steps, lds_dtype, wave_id)
        self.rsrc, self.cm = rsrc, int(cm)
        self.lds_i8_t = fx.PointerType.get(T.i8, fx.AddressSpace.Shared)

    def load_one(self, lds_dst, k_offset, step):
        step_off = self.wave_id * 1024 + step * (self.n_waves * 1024)
        lds_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr)) + fx.Int32(step_off)
        rocdl.raw_ptr_buffer_load_lds(
            self.rsrc,
            fx.to_llvm_ptr(fx.inttoptr(self.lds_i8_t, fx.Int64(lds_i32))),
            size=16,
            voffset=fx.Int32(self.gl_offsets[step]),
            soffset=fx.Int32(k_offset),
            offset=0,
            aux=self.cm,
        )

    def load(self, lds_dst, k_offset):
        for step in range_constexpr(self.n_load_steps):
            self.load_one(lds_dst, k_offset, step)


class ScalePreshuffledS2R:
    """Coalesced reader for ``shuffle_scale``-packed E8M0 -- no LDS staging."""

    def __init__(self, scale_arg, rows, K, n_tiles, lane):
        assert n_tiles % 2 == 0, "the shuffled scale layout pairs tiles two at a time"
        self.n_pairs = n_tiles // 2
        self.k1_stride = K // 256  # i32 groups of 64 per 32-row super-row
        self.lane = lane
        t_i8 = fx.rocdl.make_buffer_tensor(
            scale_arg,
            max_size=False,
            num_records_bytes=fx.Int64(rows) * fx.Int64(K // 32),
        )
        i32_ptr = fx.PointerType.get(
            elem_ty=fx.Int32.ir_type,
            address_space=rocdl.TargetAddressSpace.BufferDesc,
            alignment=4,
        )
        iter_i32 = fx.recast_iter(i32_ptr, fx.get_iter(t_i8))
        n_i32 = fx.Int32(rows) * fx.Int32(K // 128)
        self.g_div = fx.logical_divide(
            fx.Tensor(fx.make_view(iter_i32, fx.make_layout(n_i32, 1))),
            fx.make_layout(1, 1),
        )
        self.atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        # Two register sets: the next K-pair is prefetched while the current one
        # still feeds MFMAs.
        self.regs = [
            [
                fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                for _ in range_constexpr(self.n_pairs)
            ]
            for _ in range_constexpr(2)
        ]

    def read(self, row_base16, k):
        """``n_tiles`` scale operands for K-step ``k``; tiles of a pair share one word."""
        k1 = k // 2  # compile-time; k % 2 is the k_pack the opsel encodes
        regs = self.regs[k1 % 2]
        words = []
        for p in range_constexpr(self.n_pairs):
            # row_base16 is even (wave offsets are multiples of 32 rows), so the
            # 32-row super-row is row_base16 // 2 + p and the tile parity picks the byte.
            n1 = row_base16 // 2 + p
            base = rocdl.readfirstlane(
                fx.Int32.ir_type, (n1 * self.k1_stride + k1) * 64
            )
            fx.copy(
                self.atom,
                fx.slice(self.g_div, (None, fx.Int32(base) + self.lane)),
                regs[p],
            )
            w = fx.Int32(regs[p].load()[0])
            words += [w, w]
        return words


class S2RF4G:
    """fp4 B operands from the ``shuffle_weight_a16w4`` layout staged 1:1 in LDS.

    LDS holds 1 KB per 16-row group, ``[k_lane 4][n 16][16 B]``; lane (g, n) of tile
    ``i`` reads its 16 bytes (32 contiguous K, the fp4 MFMA operand) conflict-free.
    """

    def __init__(self, wave_idx, n_tiles, lane):
        self.lane_id = lane
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles

    def load(self, lds_src):
        frag = []
        for i in range_constexpr(self.n_tiles):
            group = self.wave_idx * self.n_tiles + i
            offset = (
                group * 1024 + (self.lane_id // 16) * 256 + (self.lane_id % 16) * 16
            )
            ptr_off = fx.add_offset(lds_src.ptr, fx.make_int_tuple(offset))
            view = fx.make_view(
                fx.recast_iter(fx.Uint8, ptr_off), fx.make_layout(16, 1)
            )
            frag.append(view.load().bitcast(fx.Int32))
        return frag


class MxMfma:
    """n_tiles_a x n_tiles_b scaled 16x16x128 fp8 x fp4 MFMAs; a scale word's byte is
    ``k_pack * 2 + tile parity``."""

    def __init__(self, n_tiles_a, n_tiles_b):
        self.atoms = {
            (osa, osb): fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16, 16, 128, fx.Float8E4M3FN, Float4E2M1FN, opsel_a=osa, opsel_b=osb
                )
            )
            for osa in range(4)
            for osb in range(4)
        }
        self.zero_value = fx.full(4, 0.0, fx.Float32)
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def _frag(self, value, n, dtype):
        frag = fx.make_rmem_tensor(n, dtype)
        frag.store(Vec(value))
        return frag

    def call(self, a, b, c, sa, sb, *, k_pack, set_prio=True):
        a_frags = [self._frag(v, 8, fx.Int32) for v in a]
        b_frags = [self._frag(v, 4, fx.Int32) for v in b]
        c_frags = [self._frag(v, 4, fx.Float32) for v in c]
        if const_expr(set_prio):
            rocdl.s_setprio(1)
        for i in range_constexpr(self.n_tiles_a):
            for j in range_constexpr(self.n_tiles_b):
                cf = c_frags[self.idx(i, j)]
                fx.gemm(
                    self.atoms[(k_pack * 2 + i % 2, k_pack * 2 + j % 2)],
                    cf,
                    a_frags[i],
                    b_frags[j],
                    cf,
                    scale_a=sa[i],
                    scale_b=sb[j],
                )
        if const_expr(set_prio):
            rocdl.s_setprio(0)
            rocdl.s_barrier()
        return [cf.load().ir_value() for cf in c_frags]


# --- 256-row tiles of the expert segments --------------------------------------------


def table_width(experts):
    """Words of one row of the per-expert LDS tables: 64, or 128 for 65-128 experts."""
    return 64 if experts <= 64 else 128


def tile_table(tile_end, lane_id, *, SBM, experts, bm=256):
    """Per-lane 256-row (``bm``-row) tile counts of the local experts (lane e: expert e), from
    Prepare's cumulative SBM-tile ends. Returns the per-lane values and the tile total.
    """
    if experts > 64:
        return _tile_table2(tile_end, lane_id, SBM=SBM, experts=experts, bm=bm)
    ends = global_typed_ptr(tile_end, T.i32)
    ok = lane_id < fx.Int32(experts)
    li = ok.select(lane_id, fx.Int32(0))
    end_l = ends[li]
    prev_l = (ok & (lane_id > fx.Int32(0))).select(
        ends[(li > fx.Int32(0)).select(li - fx.Int32(1), fx.Int32(0))], fx.Int32(0)
    )
    seg_l = ok.select((end_l - prev_l) * fx.Int32(SBM), fx.Int32(0))
    tiles_l = (seg_l + fx.Int32(bm - 1)) >> fx.Int32(bm.bit_length() - 1)
    cum_l = _wave_inclusive_scan_i32(tiles_l, lane_id)
    total = fx.Int32(
        rocdl.readfirstlane(
            T.i32, fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), cum_l))
        )
    )
    return (prev_l, seg_l, tiles_l, cum_l), total


def _tile_table2(tile_end, lane_id, *, SBM, experts, bm):
    """``tile_table`` for 65-128 experts: lane l holds experts l and 64 + l, each value a pair, the scan
    carried from the first to the second."""
    ends = global_typed_ptr(tile_end, T.i32)
    vals, carry = [], fx.Int32(0)
    for c in range(2):
        e = lane_id + fx.Int32(64 * c)
        ok = e < fx.Int32(experts)
        li = ok.select(e, fx.Int32(0))
        end_l = ends[li]
        prev_l = (ok & (e > fx.Int32(0))).select(
            ends[(li > fx.Int32(0)).select(li - fx.Int32(1), fx.Int32(0))], fx.Int32(0)
        )
        seg_l = ok.select((end_l - prev_l) * fx.Int32(SBM), fx.Int32(0))
        tiles_l = (seg_l + fx.Int32(bm - 1)) >> fx.Int32(bm.bit_length() - 1)
        cum_l = _wave_inclusive_scan_i32(tiles_l, lane_id) + carry
        carry = fx.Int32(
            rocdl.readfirstlane(
                T.i32, fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), cum_l))
            )
        )
        vals.append((prev_l, seg_l, tiles_l, cum_l))
    return tuple(zip(*vals)), carry


def tile_table_to_lds(values, tab_lds, lane_id):
    """Park the per-lane table in LDS (every wave writes the same values), so the
    persistent loop does not keep it in VGPRs. Pairs (65-128 experts): rows of 128, expert e at word e.
    """
    p = lds_typed_ptr(tab_lds, T.i32)
    for i, v in enumerate(values):
        if isinstance(v, tuple):
            p[fx.Int32(i * 128) + lane_id] = v[0]
            p[fx.Int32(i * 128 + 64) + lane_id] = v[1]
        else:
            p[fx.Int32(i * 64) + lane_id] = v


def tile_find2(tab_lds, j, lane_id, *, SBM, experts, bm, rows=4):
    """``tile_find`` over the 128-word rows of 65-128 experts; with ``rows`` 5, also the expert's fifth-row word."""
    p = lds_typed_ptr(tab_lds, T.i32)
    best = fx.Int32(0)
    for c in range(2):
        e_l = lane_id + fx.Int32(64 * c)
        cum_c = fx.Int32(p[fx.Int32(3 * 128 + 64 * c) + lane_id])
        best = ((e_l < fx.Int32(experts)) & (cum_c <= j)).select(
            e_l + fx.Int32(1), best
        )
    e = fx.Int32(rocdl.readfirstlane(T.i32, _wave_reduce_max_i32(best, lane_id)))
    e = (e < fx.Int32(experts)).select(e, fx.Int32(experts - 1))
    prev_e, seg_e, tiles_e, cum_e = [
        fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(p[fx.Int32(i * 128) + e])))
        for i in range(4)
    ]
    t_in = j - (cum_e - tiles_e)
    row_base = prev_e * fx.Int32(SBM) + t_in * fx.Int32(bm)
    left = seg_e - t_in * fx.Int32(bm)
    valid = (left > fx.Int32(bm)).select(
        fx.Int32(bm), (left > fx.Int32(0)).select(left, fx.Int32(0))
    )
    if rows == 5:
        flag = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(p[fx.Int32(4 * 128) + e])))
        return row_base, e, valid, left, flag
    return row_base, e, valid


def tile_find(tab_lds, j, lane_id, *, SBM, experts, bm=256):
    """(row_base, expert, valid_rows) of 256-row (``bm``-row) tile ``j`` -- LDS and wave ops only."""
    if experts > 64:
        return tile_find2(tab_lds, j, lane_id, SBM=SBM, experts=experts, bm=bm)
    p = lds_typed_ptr(tab_lds, T.i32)
    prev_l, seg_l, tiles_l, cum_l = [
        fx.Int32(p[fx.Int32(i * 64) + lane_id]) for i in range(4)
    ]
    ok = lane_id < fx.Int32(experts)
    before = _wave_reduce_max_i32(
        (ok & (cum_l <= j)).select(lane_id + fx.Int32(1), fx.Int32(0)), lane_id
    )
    e = fx.Int32(rocdl.readfirstlane(T.i32, before))
    e = (e < fx.Int32(experts)).select(e, fx.Int32(experts - 1))

    def from_lane(v):
        return fx.Int32(
            rocdl.readfirstlane(
                T.i32, fx.Int32(rocdl.ds_bpermute(T.i32, e * fx.Int32(4), v))
            )
        )

    t_in = j - from_lane(cum_l - tiles_l)
    row_base = from_lane(prev_l * fx.Int32(SBM)) + t_in * fx.Int32(bm)
    left = from_lane(seg_l) - t_in * fx.Int32(bm)
    valid = (left > fx.Int32(bm)).select(
        fx.Int32(bm), (left > fx.Int32(0)).select(left, fx.Int32(0))
    )
    return row_base, e, valid


# --- Small helpers -------------------------------------------------------------------


def opaque_i32(v):
    """``v`` through an identity the compiler cannot see through.

    In the persistent loop, lane-derived addresses would otherwise be hoisted out of
    it as loop invariants and spilled (the main loop leaves no VGPRs for them), and a
    scratch reload counts in vmcnt like the epilogue's stores.
    """
    return fx.Int32(
        _llvm.inline_asm(
            res=T.i32,
            operands_=[fx.Int32(v).ir_value()],
            asm_string="v_mov_b32 $0, $1",
            constraints="=v,v",
            has_side_effects=True,
        )
    )


def lds_barrier():
    """Workgroup barrier for LDS only: unlike ``fx.barrier`` it never waits on vmcnt."""
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="s_waitcnt lgkmcnt(0)\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


def e8m0_of(amax):
    """The fp8 1x32 block exponent of a group's absolute max (the default Stage2's rule): the biased
    exponent of ``amax / 448``, plus 1 if its mantissa is not 0, at most 255; 0 for ``amax`` 0.

    F5: in 3 integer ops. ``amax`` is a max of absolute values, so the working value's sign bit is 0 and
    ``(bits + 0x7FFFFF) >> 23`` = exponent + (mantissa != 0) exactly (bits 0 -> 0, no separate test).
    """
    working_bits = (amax * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(fx.Int32)
    e8m0 = (working_bits + fx.Int32(0x7FFFFF)).shrui(fx.Int32(23))
    return (e8m0 > fx.Int32(0xFF)).select(fx.Int32(0xFF), e8m0)


#: DPP controls of the 16-lane max: quad_perm [1,0,3,2] and [2,3,0,1] (the quad's max), row_half_mirror (lane i
#: <- 7 - i in its half row: the other quad), row_mirror (lane i <- 15 - i: the other half row)
_DPP_MAX16 = (0xB1, 0x4E, 0x141, 0x140)


def _dpp_max(a, ctrl):
    """F5: max(a, a of the lane DPP ``ctrl`` picks in the 16-lane row). Full row / bank masks, bound_ctrl and an
    undef ``old`` (every source lane is inside the row, so neither matters), which is what lets LLVM's DPP combiner
    fold the move into ``v_max_f32_dpp``; maxnum with no-NaN (the operands are finite absolute values >= +0, so
    the max is the one the NaN-propagating maximum gives)."""
    src = fx.Int32(a.bitcast(fx.Int32)).ir_value()
    nb = fx.Int32(
        rocdl.update_dpp(T.i32, _llvm.mlir_undef(T.i32), src, ctrl, 0xF, 0xF, True)
    ).bitcast(fx.Float32)
    return fx.Float32(
        fxa.maxnumf(a, nb, fastmath=_ir.Attribute.parse("#arith.fastmath<nnan>"))
    )


def _dpp_mov(a_i32, ctrl):
    """MM_G2_EPI_LR: the i32 of the lane DPP ``ctrl`` picks (full row / bank masks, bound_ctrl, undef ``old``)."""
    return fx.Int32(
        rocdl.update_dpp(
            T.i32,
            _llvm.mlir_undef(T.i32),
            fx.Int32(a_i32).ir_value(),
            ctrl,
            0xF,
            0xF,
            True,
        )
    )


def epi_quant_half(
    frags_n0,
    frags_n1,
    *,
    h_m,
    wave_m,
    wave_n,
    lane_id,
    mfma_idx,
    n_tiles_a,
    wts_lds,
    stage_lds,
    scale_lds,
    n_tiles_b=2,
    rh=128,
    lr=False,
):
    """Weight and fp8 1x32-quantise one 128-row half in registers; bytes and e8m0 to LDS.

    A wave's 32 columns of an N-half are exactly one quant group: per row the group
    max spans the 16 lanes of a lane-quarter and its two 16-column tiles.

    MM_G2_SHAPE: ``n_tiles_b`` 16-column tiles per wave and N-half (``n_tiles_b // 2`` quant groups), ``rh`` rows
    per half; the stage holds ``rh`` rows of ``n_tiles_b * 128`` columns. The defaults are the 256x256 item.
    ``lr`` (MM_G2_EPI_LR): a 16-row tile's four row scales in one pass (the same bytes).
    """
    st_p = lds_typed_ptr(stage_lds, T.i8, align=1)
    sc_p = lds_typed_ptr(scale_lds, T.i8, align=1)
    pk_ty = T.vec(2, T.i16)
    # F6: the lane's part of each address once; the (tile, row, N-half) part is a constant the LDS access takes as
    # its offset (row r = r_lane + 16 ti + i; the same addresses as before)
    bn = n_tiles_b * 128  # the item's columns
    npair = n_tiles_b // 2  # quant groups of a wave per N-half
    r_lane = wave_m * (n_tiles_a * 16) + (lane_id // 16) * 4
    w_base = fx.Int32(h_m * rh) + r_lane
    st_base = r_lane * bn + wave_n * (n_tiles_b * 16) + lane_id % 16
    # F6: a group's e8m0 is the same in its 16 lanes; lanes 0-7 store N-half 0's, lanes 8-15 N-half 1's (one byte
    # store per row instead of two, and no 2 x i8 pack and shift-out)
    if const_expr(npair == 1):
        hi8 = (lane_id // 8) % 2
        sc_base = r_lane * 8 + wave_n + hi8 * 4
        hi_lane = hi8 == fx.Int32(1)
    else:
        # 2 * npair groups per wave and row: lane quarter-of-16 q stores group q (N-half q // npair, pair q % npair)
        assert npair == 2
        q4 = (lane_id // 4) % 4
        sc_base = r_lane * (bn // 32) + wave_n * npair + (q4 // 2) * (bn // 64) + q4 % 2
    if const_expr(lr):
        # MM_G2_EPI_LR (example 14 round 7 "g2k"): the e8m0 / block scale of a tile's four rows in ONE pass, row c
        # of a lane's four in lane c of each quad: per group the quad max of each row (2 DPP max x 4 rows), lane c
        # keeps row c's, the max over the row's four quads with the lane position kept (row_ror 4 / 8), one e8m0 /
        # scale, then a quad broadcast hands register i its row's scale. The same maxima of the same values (max
        # is exact), the same e8m0 rule, the same pack with the same scale: the same bytes. Lane (quad q, c)
        # stores group q's e8m0 of row c (one byte store per 16-row tile, not one per row). 256x256 (two groups a
        # wave and row, at bytes wave_n and wave_n + 4 of the row's 8): quads 0 / 2 store group 0's, 1 / 3 group 1's
        # (2 / 3 repeat 0 / 1: the same byte, the same value, as the default's 8 lanes a byte).
        lc = lane_id % 4
        lc0, lc1, lc2 = lc == fx.Int32(0), lc == fx.Int32(1), lc == fx.Int32(2)
        if const_expr(npair == 1):
            q4 = (lane_id // 4) % 4
            q_hi = (q4 % 2) == fx.Int32(1)
            sc_lr = r_lane * 8 + wave_n + (q4 % 2) * 4 + lc * 8
        else:
            q0, q1, q2 = q4 == fx.Int32(0), q4 == fx.Int32(1), q4 == fx.Int32(2)
        for ti in range_constexpr(n_tiles_a):
            wv = Vec(
                lds_vec_load(
                    wts_lds,
                    (w_base + fx.Int32(ti * 16)) * fx.Int32(4),
                    Vec.make_type(4, fx.Float32),
                    fx.Float32,
                    align=16,
                )
            )
            fw = [
                [Vec(frags[mfma_idx(ti, j)]) * wv for j in range(n_tiles_b)]
                for frags in (frags_n0, frags_n1)
            ]
            e8 = []
            for h_n in range_constexpr(2):
                for jp in range_constexpr(npair):
                    t0, t1 = fw[h_n][2 * jp], fw[h_n][2 * jp + 1]
                    qm = []
                    for i in range_constexpr(4):
                        am = fabs_f32(t0[i]).maximumf(fabs_f32(t1[i]))
                        am = _dpp_max(
                            _dpp_max(am, 0xB1), 0x4E
                        )  # the quad's max of row i
                        qm.append(fx.Int32(am.bitcast(fx.Int32)))
                    rowmax = lc0.select(
                        qm[0], lc1.select(qm[1], lc2.select(qm[2], qm[3]))
                    ).bitcast(fx.Float32)
                    # the row's other three quads, lane position kept: row_ror 4, row_ror 8
                    rowmax = _dpp_max(_dpp_max(rowmax, 0x124), 0x128)
                    e8m0 = e8m0_of(rowmax)
                    scale_bits = e8m0 << 23
                    c0 = (ti * 16) * bn + h_n * (bn // 2) + jp * 32
                    for i in range_constexpr(4):
                        block_scale = _dpp_mov(scale_bits, i * 0x55).bitcast(
                            fx.Float32
                        )  # row i's, in every lane
                        pkw = rocdl.cvt_scalef32_pk_fp8_f32(
                            pk_ty,
                            _llvm.mlir_undef(pk_ty),
                            t0[i].ir_value(),
                            t1[i].ir_value(),
                            block_scale.ir_value(),
                            0,
                        )
                        word = fx.Vector(pkw).bitcast(fx.Int32)[0]
                        st_p[st_base + fx.Int32(c0 + i * bn)] = (
                            word & fx.Int32(0xFF)
                        ).to(fx.Int8)
                        st_p[st_base + fx.Int32(c0 + i * bn + 16)] = (
                            (word >> fx.Int32(8)) & fx.Int32(0xFF)
                        ).to(fx.Int8)
                    e8.append(e8m0)
            if const_expr(npair == 1):
                sc_p[sc_lr + fx.Int32(ti * 16 * 8)] = q_hi.select(e8[1], e8[0]).to(
                    fx.Int8
                )
            else:
                e_sel = q0.select(e8[0], q1.select(e8[1], q2.select(e8[2], e8[3])))
                sc_p[
                    sc_base + lc * fx.Int32(bn // 32) + fx.Int32((ti * 16) * (bn // 32))
                ] = e_sel.to(fx.Int8)
        return
    for ti in range_constexpr(n_tiles_a):
        # F6: the tile's 4 rows' weights in one 16-byte read; a fragment (rows 0-3 of the lane) times them is two
        # v_pk_mul on its own register pairs (no v_mov pairing); the same products as before
        wv = Vec(
            lds_vec_load(
                wts_lds,
                (w_base + fx.Int32(ti * 16)) * fx.Int32(4),
                Vec.make_type(4, fx.Float32),
                fx.Float32,
                align=16,
            )
        )
        fw = [
            [Vec(frags[mfma_idx(ti, j)]) * wv for j in range(n_tiles_b)]
            for frags in (frags_n0, frags_n1)
        ]
        for i in range_constexpr(4):
            rc = ti * 16 + i  # the row's constant part
            e8 = []
            for h_n in range_constexpr(2):
                for jp in range_constexpr(npair):
                    v0 = fw[h_n][2 * jp][i]
                    v1 = fw[h_n][2 * jp + 1][i]
                    amax = fabs_f32(v0).maximumf(fabs_f32(v1))
                    for (
                        ctrl
                    ) in (
                        _DPP_MAX16
                    ):  # the max over the 16 lanes of the group (was: 4 xor ds_swizzle steps)
                        amax = _dpp_max(amax, ctrl)
                    e8m0 = e8m0_of(amax)
                    block_scale = (e8m0 << 23).bitcast(fx.Float32)
                    # F5: the pack writes word 0 and keeps word 1 of ``old``; only the low 16 bits are stored below,
                    # so an undef ``old`` (no zeroed register per pack) gives the same bytes
                    pkw = rocdl.cvt_scalef32_pk_fp8_f32(
                        pk_ty,
                        _llvm.mlir_undef(pk_ty),
                        v0.ir_value(),
                        v1.ir_value(),
                        block_scale.ir_value(),
                        0,
                    )
                    word = fx.Vector(pkw).bitcast(fx.Int32)[0]
                    c0 = (
                        rc * bn + h_n * (bn // 2) + jp * 32
                    )  # the group's first column in the staged row
                    st_p[st_base + fx.Int32(c0)] = (word & fx.Int32(0xFF)).to(fx.Int8)
                    st_p[st_base + fx.Int32(c0 + 16)] = (
                        (word >> fx.Int32(8)) & fx.Int32(0xFF)
                    ).to(fx.Int8)
                    e8.append(e8m0)
            if const_expr(npair == 1):
                sc_p[sc_base + fx.Int32(rc * 8)] = hi_lane.select(e8[1], e8[0]).to(
                    fx.Int8
                )
            else:
                e_sel = (q4 == fx.Int32(0)).select(
                    e8[0],
                    (q4 == fx.Int32(1)).select(
                        e8[1], (q4 == fx.Int32(2)).select(e8[2], e8[3])
                    ),
                )
                sc_p[sc_base + fx.Int32(rc * (bn // 32))] = e_sel.to(fx.Int8)


# --- The kernel ------------------------------------------------------------------------


def compile_gemm2_8wave_sdma(
    *,
    K: int,
    N: int,
    experts: int,
    topk: int,
    npes: int,
    max_tok: int,
    recv_cap: int,
    SBM: int,
    rank: int,
    layout,
    chunk_tiles: int,
    grid_ctas: int,
    comb_bytes: int,
    waves_per_eu: int = 2,
    plan_free: bool = False,
    total_segments: int = 0,
    inv_pipe: bool = False,
    trace_addr: int = 0,
    l2_state: int = 0,
    l2_bmx: int = 0,
    l2_nowait: bool = False,
    land_addr: int = 0,
    hold_us: int = 0,
    hold_comm_us: int = 0,
    hold_last: bool = False,
    pad_skip: bool = False,
    a_skip: bool = False,
    w2_cm: int = 0,
    block_m: int = BLOCK_M,
    block_n: int = BLOCK_N,
    epi_lr: int = 0,
    half_k: int = 0,
    b16_rows: bool = False,
    ret_merge: int = 0,
):
    """Build the launcher of the 8-wave GEMM2 + SDMA comm kernel.

    ``block_m`` x ``block_n`` (MM_G2_SHAPE): the item's rows x columns, 256x256 or 128x512 (the same MFMAs per
    item; a row tile is ``block_m`` rows and has ``N // block_n`` items). ``epi_lr`` (MM_G2_EPI_LR, either shape):
    the epilogue quant computes a 16-row tile's four row scales in one pass. ``half_k`` (MM_G2_HK, 128x512 only):
    1 = a row tile whose valid rows all lie in its first LDS half (n_valid <= 64: the 64-row sort grid) runs a half
    item (the K loop of the first half only, its epilogue); 3 = also an expert's last row tile whose row 64 is a
    padding entry of the sorted source map (plan-free builds, any sort grid). Same bytes.

    ``layout``: the ``mega_moe_gemm2_with_sdma.ArenaLayout`` of the cco window; ``chunk_tiles``: sort
    tiles per shipped chunk; ``grid_ctas``: one per CU, workgroup 0 being the comm
    workgroup; ``comb_bytes``: size of a rank's ``comb_inp`` (rows past the end of ``S``).

    ``plan_free``: no plan kernel runs before this one. Every workgroup builds the section table
    of aiter's compact layout (``total_segments`` = bigcnt's row length) in LDS in its prologue;
    the epilogue computes ``out_row`` in closed form, and the comm workgroup the offsets, the
    chunk bounds, the inverse map for the inv push, this rank's own inv entries, the overflow
    count and the cdone reset. The plan's outputs are not read, so their argument slots carry
    the plan-free inputs: ``out_row`` = bigcnt, ``tile_base`` = fanout_pair_config, ``cursor`` =
    stage1 epoch parity, ``idx_send`` = int32 counters [overflow rows, layout mismatches].

    ``inv_pipe`` (plan-free only): when a peer's comm wave pushes its inv entries. ``False``: all of
    them before the first put. ``True``: chunk c+1's entries after chunk c's put, chunk 0's before
    the first chunk is ready. Either way every entry is complete before the signal-carrying put (and
    before the flag), and none is written before the peer has consumed the last call.

    ``a_skip``: a lane whose A row of the tile is padding (past the tile's valid rows) loads from
    past the end of A's buffer, which reads no memory, so an expert's last 256-row tile fetches its
    valid rows only (-30 us at 4096 tokens per rank). The valid rows get the same bytes.

    ``b16_rows`` (``comb_rows="bf16"``): each row leaves as bf16, ``bf16(f32(acc) * f32(weight))``, no scales
    (``layout.row_bytes == 2 * N``); the epilogue stages one N-half of a half at a time.

    ``ret_merge`` R (MM_RET_MERGE, plan-free): a token's first R rows to the same rank (at least 2) leave as ONE row,
    their bf16 rows summed in f32 in slot order, at the slot of the unit's anchor (the member of the largest expert,
    so of the latest row tile), rounded once (bf16 rows: to bf16; fp8 rows: the sum is quantised 1x32 as any row
    is). The other members (srcmap field 1..3, kept by the layout at the end of their (expert, source) cell,
    ``out_row`` MERGE_ROW) store their bf16 rows to the merge arena (``p2p[npes]``: [peer - rank - 1][token][R - 1]
    rows), the anchor its own row to its target. No waits: at the end of the item each member arrives on its unit's
    i64 counter (``p2p[npes + 1]``: [.. token][N-block], zero between calls; the anchor adds its target, merge
    field and item); the last to arrive folds the unit into the anchor's target and resets the counter. An item
    whose anchors others fold leaves its chunk count to the last of them (pending words ``p2p[npes + 2]``: [sort
    tile][N-block] {pending, rows}). bf16 rows: the members leave from the stage (row-major); the fold re-reads the
    anchor's row from its target. fp8 rows: every member's bf16 row goes to the arena first thing in the epilogue
    (fragment order; the anchor's to the arena's [peer - rank - 1][token] rows behind the members'); the fold
    quantises the sum 1x32 as the epilogue does. The return run of a peer holds the kept rows only (``pf`` kept counts).
    """
    BLOCK_M, BLOCK_N = int(block_m), int(block_n)  # shadow the module defaults
    assert (
        BLOCK_M,
        BLOCK_N,
    ) in G2_SHAPES, f"item shape {BLOCK_M}x{BLOCK_N} not in {G2_SHAPES}"
    assert K % 256 == 0 and N % BLOCK_N == 0, f"K={K} needs % 256, N={N} % {BLOCK_N}"
    assert BLOCK_M % SBM == 0, f"SBM={SBM} must divide {BLOCK_M}"
    assert npes <= 8, "the comm workgroup has one wave per peer"
    B16 = int(bool(b16_rows))
    assert layout.row_bytes == (2 * N if B16 else N + N // 32)
    plan_free = bool(plan_free)
    RM = int(ret_merge)
    if RM and not (2 <= RM <= 4 and plan_free):
        raise ValueError("ret_merge: R in 2..4, plan-free builds only")
    # srcmap word: token | slot << 24 (| merge field << 27)
    SMASK = 0x7 if RM else 0xFF
    NB = N // BLOCK_N
    # the merge arena: [peer - rank - 1][token][R - 1] bf16 rows, with fp8 rows then the anchors' own bf16 rows
    # [peer - rank - 1][token] at M_BYTES (buffer offsets are 32-bit)
    M_BYTES = (npes - 1) * max_tok * (RM - 1) * 2 * N if RM else 0
    A_BYTES = M_BYTES + (0 if B16 or not RM else (npes - 1) * max_tok * 2 * N)
    if A_BYTES + 2 * N >= 1 << 31:
        raise ValueError(
            f"ret_merge: the merge arena is {A_BYTES} bytes, over 2 GiB (lower the pass size)"
        )
    TE = npes * experts
    TS = total_segments
    if plan_free:
        # A comm wave spins on every chunk before the comm workgroup resets cdone.
        assert npes >= 2, "plan_free needs a peer"
        assert experts <= 128, "the section table holds two experts per lane"
        assert TS == TE + npes, f"bigcnt rows hold {TS} segments, expected {TE + npes}"
    inv_pipe = bool(inv_pipe)
    assert plan_free or not inv_pipe, "inv_pipe needs plan_free"
    PF_REC = 0
    PF_PE = experts * npes * PF_REC_W
    PF_MISC = PF_PE + npes * PF_PE_W
    pf_bytes = (PF_MISC + PF_MISC_W) * 4 if plan_free else 0
    send_rows = layout.send_rows
    # Window offsets from the start of S (the ``send_base`` argument is my window's S).
    rel_done = layout.off_done - layout.off_s
    rel_counter = layout.off_counter - layout.off_s
    rel_inv = layout.off_inv - layout.off_s

    K_ITERS = K // BLOCK_K
    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    B_ROW_BYTES = BLOCK_K // 2  # fp4: one K step of a B row is 64 bytes
    N_LDS_STEPS_B = LDS_BLOCK_N * B_ROW_BYTES // (8 * 1024)  # 16 B per lane, 8 waves
    assert N_LDS_STEPS_B == (1 if BLOCK_N == 256 else 2)
    # the epilogue's geometry (256x256: 128-row halves of 256 columns, two rows per 512-byte store, 8 e8m0 per row)
    EPI_RH = LDS_BLOCK_M  # rows of a half
    EPI_ROW_LANES = BLOCK_N // 8  # lanes that store one row (8 bytes each)
    EPI_RPS = 64 // EPI_ROW_LANES  # rows per store
    EPI_WAVE_ROWS = EPI_RH // 8  # rows of the half a wave copies
    EPI_STORES = EPI_WAVE_ROWS // EPI_RPS
    EPI_SC = BLOCK_N // 32  # e8m0 bytes of a row in one item
    assert EPI_RPS in (1, 2) and EPI_STORES == 8 and EPI_SC in (8, 16)
    assert (
        EPI_RH * BLOCK_N == 128 * 256 and EPI_RH * EPI_SC == 128 * 8
    )  # E_stage / E_scale sizes
    # b16_rows: a pass stages one N-half (BLOCK_N bytes a row) of the half's rows; 16 B a lane, B16_RPS rows a store
    B16_ROW_LANES = BLOCK_N // 16
    B16_RPS = 64 // B16_ROW_LANES
    B16_STORES = EPI_WAVE_ROWS // B16_RPS
    assert B16_STORES * B16_RPS == EPI_WAVE_ROWS and EPI_RH * BLOCK_N == 128 * 256
    # MM_RET_MERGE, bf16 rows: an anchor row's 16-byte chunks in an item; chunks a thread folds per pass
    MRG_CH, MRG_U = 2 * BLOCK_N // 16, 4
    assert not RM or ((npes - 1) * max_tok < 1 << 27 and layout.send_rows < 1 << 24)
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * B_ROW_BYTES
    A_GRP_ROWS = N_TILES_A * 16  # rows one wave_m owns inside one LDS half
    B_GRP_ROWS = N_TILES_B * 16
    B_K_STEP = 1024  # one 16-row group x 128 K of the a16w4 layout
    send_nbytes = layout.send_rows * layout.row_bytes
    row_bytes = layout.row_bytes
    gemm_ctas = grid_ctas - 1
    # F4 (U10): per-workgroup stamps of the compute role, written to a fixed buffer (its address is a closure scalar,
    # so it is in the key and needs no argument): [0] role entry, [1] first item can start (tables built), then per
    # item k < G2_TR_ITEMS its start / end at [2 + 2k] / [3 + 2k], [G2_TR_W - 1] role end; F5: its epilogue's
    # steps at [G2_TR_EPI + 8k + j] (``epi_stamp``; ``tr_box[0]``: the item index k, set before each item)
    TRACE_ADDR = int(trace_addr)
    tr_box = [None]
    tk_box = [
        None
    ]  # F6 (addendum): the lever-2 ticket of the item in flight (its record's row base)
    # F4 lever 2 (``lever2``; only inside the one-launch kernel): items by ticket; F7: in row order -- ticket t is
    # row tile t // n_blocks, waited for on its ``done`` word (set by GEMM1 when the row tile is published), so items
    # complete chunk by chunk. ``l2_nowait`` (must-fail control): no wait, row tiles last-first
    L2_STATE, L2_BMX, L2_NOWAIT = int(l2_state), int(l2_bmx), int(bool(l2_nowait))
    # (with hold_us) hold the call's last ticket instead of WG 1's second item
    HOLD_LAST = int(bool(hold_last))
    PAD_SKIP = int(bool(pad_skip))
    A_SKIP = int(bool(a_skip))
    # MM_W2_NT: the cache modifier of the W2 buffer -> LDS loads (0 = the copy atom's loads)
    W2_CM = int(w2_cm)
    assert W2_CM in (0, 2, 3), "w2_cm: 0, 2 (nt) or 3 (nt | sc0)"
    # MM_G2_EPI_LR: either shape; MM_G2_HK: 128x512 items only (see the docstring)
    G2_EPI_LR, G2_HK = int(epi_lr), int(half_k)
    if G2_EPI_LR not in (0, 1):
        raise ValueError("epi_lr: 0 or 1")
    if G2_HK not in (0, 1, 3) or (G2_HK and (BLOCK_M, BLOCK_N) != (128, 512)):
        raise ValueError("half_k: 1 or 3, with 128x512 items only")
    if G2_HK == 3 and not plan_free:
        raise ValueError("half_k=3: plan-free builds only")
    # F6 (trace builds): the comm WG's chunk records (block 0's stamps, ``G2_TR_CHUNK``) and, with ``land_addr``, the
    # landing time of every R row this rank receives (one int64 per row, polled by the comm WG's spare wave).
    # ``hold_us`` / ``hold_comm_us`` (U17 control, with ``F14_SKIP_HANDOFF_B``): WG 1's second item, or every comm
    # wave's last put, held that long.
    LAND_ADDR, HOLD_US, HOLD_COMM_US = int(land_addr), int(hold_us), int(hold_comm_us)
    # the landing poller samples one row per LAND_NB (its last), LAND_K blocks per lane (a 64-bit seen mask)
    LAND_NB = G2_LAND_NB
    LAND_K = min(63, max(1, -(-int(layout.recv_rows) // (LAND_NB * 64))))
    log2_max_tok = max_tok.bit_length() - 1

    # per-expert LDS rows: one word an expert (65-128 experts: lane l holds experts l and 64 + l)
    TW = table_width(experts)
    WIDE = TW > 64
    epi_bytes = 128 * 256 + 128 * 8 + 3 * 256 * 4 + (5 if G2_HK == 3 else 4) * TW * 4
    assert 4 * (a_lds_size + b_lds_size) + epi_bytes + pf_bytes <= LDS_LIMIT_BYTES
    if plan_free:
        # WG 0 keeps one start-of-expert array per wave in a main-loop buffer it never uses.
        assert 8 * TW * 4 <= a_lds_size

    kname = (
        f"mega_moe_gemm2_n{N}_k{K}_e{experts}_t{topk}_p{npes}_m{max_tok}_s{SBM}"
        f"_s{layout.send_rows}r{layout.recv_rows}_ct{chunk_tiles}_g{grid_ctas}_v{G2_VER}_r{rank}"
        f"{'_pf' if plan_free else ''}{'_ip' if inv_pipe else ''}"
        f"{'_tr' if trace_addr else ''}{'_l2' if l2_state else ''}{'nw' if l2_nowait else ''}"
        f"{'_la' if land_addr else ''}{f'_h{hold_us}' if hold_us else ''}{f'_hc{hold_comm_us}' if hold_comm_us else ''}"
        f"{'_hl' if HOLD_LAST else ''}{'_ps' if PAD_SKIP else ''}{'_as' if A_SKIP else ''}"
        f"{f'_w2c{W2_CM}' if W2_CM else ''}"
        f"{'' if (BLOCK_M, BLOCK_N) == (256, 256) else f'_sh{BLOCK_M}x{BLOCK_N}v{G2_SHAPE_VER}'}"
        f"{f'_elr{G2_EPI_LR}' if G2_EPI_LR else ''}{f'_hk{G2_HK}' if G2_HK else ''}"
        f"{'_cb16' if B16 else ''}{f'_rm{RM}' if RM else ''}"
    )

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        # Epilogue, never aliased with the main loop's buffers.
        E_stage: fx.Array[
            fx.Float8E4M3FN, 128 * 256, 16
        ]  # fp8 rows of one 128-row half
        E_scale: fx.Array[fx.Float8E4M3FN, 128 * 8, 16]  # their e8m0, 8 per row
        E_orow: fx.Array[fx.Float8E4M3FN, 256 * 4, 16]  # out_row per tile row
        E_src: fx.Array[fx.Float8E4M3FN, 256 * 4, 16]  # packed srcmap word per tile row
        E_wts: fx.Array[fx.Float8E4M3FN, 256 * 4, 16]  # routing weight per tile row
        E_tab: fx.Array[
            fx.Float8E4M3FN, (5 if G2_HK == 3 else 4) * TW * 4, 16
        ]  # the tile table (HK=3: + flags)
        if plan_free:
            E_pf: fx.Array[fx.Float8E4M3FN, pf_bytes, 16]  # the section table
        if l2_state:
            E_l2: fx.Array[
                fx.Float8E4M3FN, 16, 16
            ]  # lever 2: the next ticket, the row tile

    @flyc.kernel(name=kname, known_block_size=[512, 1, 1])
    def kernel(
        A: fx.Tensor,
        B_T: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        tile_end: fx.Int64,
        stids: fx.Int64,
        sweights: fx.Int64,
        trb: fx.Int64,
        p2p: fx.Int64,
        num_valid: fx.Int64,
        out_row: fx.Int64,
        send_base: fx.Int64,
        dev_comm: fx.Int64,
        win: fx.Int64,
        cdone: fx.Int64,
        tile_base: fx.Int64,
        cursor: fx.Int64,
        idx_send: fx.Int64,
    ):
        import mori.cco.device.flydsl as cco

        F8_IR_t = fx.Float8E4M3FN.ir_type
        n_blocks = fx.Int32(N // BLOCK_N)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        def lds_addr(arr):
            return fx.Int32(fx.ptrtoint(arr.ptr))

        def lane_ids():
            # Recomputed per work item and per epilogue (see opaque_i32).
            tid = opaque_i32(fx.thread_idx.x)
            wave_id = tid // fx.Int32(64)
            return (
                tid,
                tid % fx.Int32(64),
                wave_id,
                wave_id // fx.Int32(4),
                wave_id % fx.Int32(4),
            )

        # --- Plan-free: the section table of aiter's compact layout ---------------------
        # Per local expert j: [group section G_j if j is a member of my rank's fanout pair |
        # normal section N_j], each ordered by source pe and padded to SBM. For pe:
        # cnt(G_j) = bigcnt[pe][TE + rank], cnt(N_j) = bigcnt[pe][rank*E + j].

        def pf_ld(idx):
            return fx.Int32(lds_typed_ptr(lds_addr(lds.E_pf), T.i32)[idx])

        def pf_st(idx, v):
            _st_lds_i32(lds_addr(lds.E_pf), idx, v)

        def pf_vec4(word):
            """Four int32 of the section table from word ``word`` (16-byte aligned)."""
            return Vec(
                lds_vec_load(
                    lds_addr(lds.E_pf),
                    word * fx.Int32(4),
                    Vec.make_type(4, fx.Int32),
                    fx.Int32,
                    align=16,
                )
            )

        def pf_issue():
            """The table's loads, issued together: one bigcnt count per thread (wave = pe,
            lane = local expert), the pe's group count, the pair entries of both parities and
            the parity (no dependent load)."""
            tid = fx.Int32(fx.thread_idx.x)
            wave = tid // fx.Int32(64)
            lane = tid % fx.Int32(64)
            okp = wave < fx.Int32(npes)
            okj = lane < fx.Int32(experts)
            pe = okp.select(wave, fx.Int32(0))
            j = okj.select(lane, fx.Int32(0))
            # F2: the layout's own counts ([pe][expert], written by the stage1 layout), no gathered bigcnt;
            # no fanout pairs, so no group section
            bc = global_typed_ptr(out_row, T.i32)
            cnt = fx.Int32(bc[pe * fx.Int32(experts) + j])
            gcol = fx.Int32(0)
            par = fx.Int32(comm_ops.load_i32_system(cursor, fx.Int32(0)))  # parity
            pc0 = fx.Int32(
                comm_ops.load_i32_system(tile_base, fx.Int32(rank))
            )  # pair_cfg
            pc1 = fx.Int32(comm_ops.load_i32_system(tile_base, fx.Int32(npes + rank)))
            if const_expr(RM):
                # the kept counts, behind the land_off words
                cntk = fx.Int32(bc[fx.Int32(TE + npes) + pe * fx.Int32(experts) + j])
                return okp, okj, wave, lane, cnt, gcol, par, pc0, pc1, cntk
            return okp, okj, wave, lane, cnt, gcol, par, pc0, pc1

        def pair_of(par, pc0, pc1):
            """(enabled, a, b, members) of a fanout_pair_config entry at the stage1 parity (0/1)."""
            packed = (par == fx.Int32(0)).select(pc0, pc1)
            enabled = (packed & fx.Int32(1 << 16)) != fx.Int32(0)
            a = packed & fx.Int32(0xFF)
            b = (packed >> fx.Int32(8)) & fx.Int32(0xFF)
            nmem = enabled.select(
                (a == b).select(fx.Int32(1), fx.Int32(2)), fx.Int32(0)
            )
            return enabled, a, b, nmem

        def pf_write(ld):
            """Pass 1 (wave = pe, lane = expert): rows for pe before each normal section, the
            counts, n_send, the pair. Needs an LDS barrier before ``pf_prefix``."""
            okp, okj, wave, lane, cnt, gcol, par, pc0, pc1 = ld[:9]
            cnt = (okp & okj).select(cnt, fx.Int32(0))
            # MM_RET_MERGE: the run holds the kept rows; the full count places the cell
            cnt_f = cnt
            if const_expr(RM):
                cnt = (okp & okj).select(ld[9], fx.Int32(0))
            gcol = okp.select(gcol, fx.Int32(0))
            enabled, a, b, nmem = pair_of(par, pc0, pc1)
            # members m <= j: G_m (m <= j) all come before N_j
            le = (a <= lane).select(fx.Int32(1), fx.Int32(0)) + (
                (b <= lane) & (b != a)
            ).select(fx.Int32(1), fx.Int32(0))
            nle = enabled.select(le, fx.Int32(0))
            incl = _wave_inclusive_scan_i32(cnt, lane)
            cum_n = incl - cnt + nle * gcol
            tot = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), incl))
                )
            )
            rec = fx.Int32(PF_REC) + (lane * fx.Int32(npes) + wave) * fx.Int32(PF_REC_W)
            if okp & okj:
                pf_st(rec, cum_n)
                pf_st(rec + fx.Int32(2), cnt)
                if const_expr(RM):
                    pf_st(rec + fx.Int32(3), cnt_f)
            if okp & (lane == fx.Int32(0)):
                pe_w = fx.Int32(PF_PE) + wave * fx.Int32(PF_PE_W)
                pf_st(pe_w, gcol)
                pf_st(pe_w + fx.Int32(4), tot + nmem * gcol)
            if (wave == fx.Int32(0)) & (lane == fx.Int32(0)):
                pf_st(fx.Int32(PF_MISC), a)
                pf_st(fx.Int32(PF_MISC + 1), b)
                pf_st(fx.Int32(PF_MISC + 2), enabled.select(fx.Int32(1), fx.Int32(0)))
                pf_st(fx.Int32(PF_MISC + 4), nmem)

        def pf_issue2():
            """``pf_issue`` for 65-128 experts: two counts a thread (experts lane and 64 + lane)."""
            tid = fx.Int32(fx.thread_idx.x)
            wave = tid // fx.Int32(64)
            lane = tid % fx.Int32(64)
            okp = wave < fx.Int32(npes)
            pe = okp.select(wave, fx.Int32(0))
            bc = global_typed_ptr(out_row, T.i32)
            okj, cnt, cntk = [], [], []
            for c in range_constexpr(2):
                jc = lane + fx.Int32(64 * c)
                ok_c = jc < fx.Int32(experts)
                okj.append(ok_c)
                cnt.append(
                    fx.Int32(bc[pe * fx.Int32(experts) + ok_c.select(jc, fx.Int32(0))])
                )
                if const_expr(RM):
                    cntk.append(
                        fx.Int32(
                            bc[
                                fx.Int32(TE + npes)
                                + pe * fx.Int32(experts)
                                + ok_c.select(jc, fx.Int32(0))
                            ]
                        )
                    )
            gcol = fx.Int32(0)
            par = fx.Int32(comm_ops.load_i32_system(cursor, fx.Int32(0)))
            pc0 = fx.Int32(comm_ops.load_i32_system(tile_base, fx.Int32(rank)))
            pc1 = fx.Int32(comm_ops.load_i32_system(tile_base, fx.Int32(npes + rank)))
            if const_expr(RM):
                return okp, okj, wave, lane, cnt, gcol, par, pc0, pc1, cntk
            return okp, okj, wave, lane, cnt, gcol, par, pc0, pc1

        def pf_write2(ld):
            """``pf_write`` for 65-128 experts: the expert scan over the two halves, carried."""
            okp, okj, wave, lane, cnt, gcol, par, pc0, pc1 = ld[:9]
            gcol = okp.select(gcol, fx.Int32(0))
            enabled, a, b, nmem = pair_of(par, pc0, pc1)
            tot = fx.Int32(0)
            for c in range_constexpr(2):
                jc = lane + fx.Int32(64 * c)
                ok_c = okp & okj[c]
                cnt_c = ok_c.select(cnt[c], fx.Int32(0))
                cnt_cf = cnt_c
                if const_expr(RM):
                    cnt_c = ok_c.select(ld[9][c], fx.Int32(0))
                le = (a <= jc).select(fx.Int32(1), fx.Int32(0)) + (
                    (b <= jc) & (b != a)
                ).select(fx.Int32(1), fx.Int32(0))
                nle = enabled.select(le, fx.Int32(0))
                incl = _wave_inclusive_scan_i32(cnt_c, lane) + tot
                cum_n = incl - cnt_c + nle * gcol
                tot = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), incl)),
                    )
                )
                rec = fx.Int32(PF_REC) + (jc * fx.Int32(npes) + wave) * fx.Int32(
                    PF_REC_W
                )
                if ok_c:
                    pf_st(rec, cum_n)
                    pf_st(rec + fx.Int32(2), cnt_c)
                    if const_expr(RM):
                        pf_st(rec + fx.Int32(3), cnt_cf)
            if okp & (lane == fx.Int32(0)):
                pe_w = fx.Int32(PF_PE) + wave * fx.Int32(PF_PE_W)
                pf_st(pe_w, gcol)
                pf_st(pe_w + fx.Int32(4), tot + nmem * gcol)
            if (wave == fx.Int32(0)) & (lane == fx.Int32(0)):
                pf_st(fx.Int32(PF_MISC), a)
                pf_st(fx.Int32(PF_MISC + 1), b)
                pf_st(fx.Int32(PF_MISC + 2), enabled.select(fx.Int32(1), fx.Int32(0)))
                pf_st(fx.Int32(PF_MISC + 4), nmem)

        def pf_prefix():
            """Pass 2: exclusive prefixes over pe (normal sections, group section, n_send ->
            send_base), avail, the padded group section. Needs an LDS barrier after."""
            tid = fx.Int32(fx.thread_idx.x)
            if tid < fx.Int32(experts):
                run = fx.Int32(0)
                for q in range_constexpr(npes):
                    i = fx.Int32(PF_REC) + (
                        tid * fx.Int32(npes) + fx.Int32(q)
                    ) * fx.Int32(PF_REC_W)
                    c = pf_ld(i + fx.Int32(3 if RM else 2))
                    pf_st(i + fx.Int32(1), run)
                    run = run + c
            if tid == fx.Int32(128 if WIDE else 64):
                g = fx.Int32(0)
                s = fx.Int32(0)
                for q in range_constexpr(npes):
                    base = PF_PE + q * PF_PE_W
                    gc = pf_ld(fx.Int32(base))
                    ns = pf_ld(fx.Int32(base + 4))
                    room = fx.Int32(send_rows) - s
                    room = (room > fx.Int32(0)).select(room, fx.Int32(0))
                    pf_st(fx.Int32(base + 1), g)
                    pf_st(fx.Int32(base + 2), (ns < room).select(ns, room))
                    pf_st(fx.Int32(base + 3), s)
                    g = g + gc
                    s = s + ns
                pf_st(
                    fx.Int32(PF_MISC + 3),
                    (g + fx.Int32(SBM - 1)) // fx.Int32(SBM) * fx.Int32(SBM),
                )

        def pf_misc():
            """(enabled, a, b, gpad), wave-uniform."""
            m = pf_vec4(fx.Int32(PF_MISC))
            return (
                fx.Int32(m[2]) != fx.Int32(0),
                fx.Int32(m[0]),
                fx.Int32(m[1]),
                fx.Int32(m[3]),
            )

        def pf_out_row(packed, grow, in_tile, row_base, lane_id):
            """out_row of the row at sorted position ``grow`` with srcmap word ``packed``, in
            closed form; and 1 for a valid row outside its predicted run (else 0)."""
            # The tile's expert: the segment that holds row_base (one ballot over the tile table).
            tabp = lds_typed_ptr(lds_addr(lds.E_tab), T.i32)
            if const_expr(WIDE):
                # a ballot per half; the first half's hit, else the second's
                ms = []
                for c in range_constexpr(2):
                    e_l = lane_id + fx.Int32(64 * c)
                    start_c = fx.Int32(tabp[e_l]) * fx.Int32(SBM)
                    seg_c = fx.Int32(tabp[fx.Int32(TW) + e_l])
                    hit_c = (
                        (e_l < fx.Int32(experts))
                        & (start_c <= row_base)
                        & (row_base < start_c + seg_c)
                    )
                    ms.append(fx.Int64(rocdl.ballot(T.i64, hit_c)))
                e = (ms[0] != fx.Int64(0)).select(
                    fx.Int32(fx.math.ctpop(ms[0] - fx.Int64(1))),
                    fx.Int32(64) + fx.Int32(fx.math.ctpop(ms[1] - fx.Int64(1))),
                )
                e = (e < fx.Int32(experts)).select(e, fx.Int32(0))
                seg0 = fx.Int32(
                    rocdl.readfirstlane(T.i32, fx.Int32(tabp[e]))
                ) * fx.Int32(SBM)
            else:
                start_l = fx.Int32(tabp[lane_id]) * fx.Int32(SBM)
                seg_l = fx.Int32(tabp[fx.Int32(64) + lane_id])
                hit = (
                    (lane_id < fx.Int32(experts))
                    & (start_l <= row_base)
                    & (row_base < start_l + seg_l)
                )
                mask = fx.Int64(rocdl.ballot(T.i64, hit))
                e = fx.Int32(fx.math.ctpop(mask - fx.Int64(1)))
                e = (e < fx.Int32(experts)).select(e, fx.Int32(0))
                seg0 = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        fx.Int32(rocdl.ds_bpermute(T.i32, e * fx.Int32(4), start_l)),
                    )
                )
            enabled, a, b, gpad = pf_misc()
            mem = enabled & ((e == a) | (e == b))
            # The row: section, offset in its (section, pe) run, place in my run for pe.
            t = packed & fx.Int32(0x00FFFFFF)
            s = packed.shrui(fx.Int32(24)) & fx.Int32(SMASK)
            pe = t >> fx.Int32(log2_max_tok)
            valid = (
                in_tile
                & (t < fx.Int32(recv_cap))
                & (s < fx.Int32(topk))
                & (pe < fx.Int32(npes))
            )
            pes = valid.select(pe, fx.Int32(0))
            rec = pf_vec4(
                fx.Int32(PF_REC) + (e * fx.Int32(npes) + pes) * fx.Int32(PF_REC_W)
            )
            per = pf_vec4(fx.Int32(PF_PE) + pes * fx.Int32(PF_PE_W))
            cum_n, pfx_n, cnt_n = fx.Int32(rec[0]), fx.Int32(rec[1]), fx.Int32(rec[2])
            gcol, pfx_g = fx.Int32(per[0]), fx.Int32(per[1])
            avail, sbase = fx.Int32(per[2]), fx.Int32(per[3])
            rel = grow - seg0
            is_g = mem & (rel < gpad)
            off = is_g.select(rel - pfx_g, rel - mem.select(gpad, fx.Int32(0)) - pfx_n)
            cnt = is_g.select(gcol, cnt_n)
            cum = is_g.select(cum_n - gcol, cum_n)
            inside = valid & (off >= fx.Int32(0)) & (off < cnt)
            place = cum + off
            fits = inside & (place < avail)
            orow = fits.select(
                sbase + place, inside.select(fx.Int32(OUT_ROW_P2P), fx.Int32(-1))
            )
            if const_expr(RM):
                # a merged-away row: past the cell's kept rows, inside its full count
                fm = packed.shrui(fx.Int32(27)) & fx.Int32(0xF)
                isc = (fm >= fx.Int32(1)) & (fm <= fx.Int32(3))
                contrib = valid & isc & (off >= cnt) & (off < fx.Int32(rec[3]))
                orow = contrib.select(fx.Int32(MERGE_ROW), orow)
                ok_row = (
                    inside & (isc.select(fx.Int32(1), fx.Int32(0)) == fx.Int32(0))
                ) | contrib
                bad = valid.select(ok_row.select(fx.Int32(0), fx.Int32(1)), fx.Int32(0))
            else:
                bad = valid.select(inside.select(fx.Int32(0), fx.Int32(1)), fx.Int32(0))
            return orow, bad

        def pf_peer_vals(p):
            """Wave-uniform per-pe values: (gcol, pfx_g, avail, send_base, n_send)."""
            v = pf_vec4(fx.Int32(PF_PE) + p * fx.Int32(PF_PE_W))
            return (
                fx.Int32(v[0]),
                fx.Int32(v[1]),
                fx.Int32(v[2]),
                fx.Int32(v[3]),
                pf_ld(fx.Int32(PF_PE + 4) + p * fx.Int32(PF_PE_W)),
            )

        def pf_tile_base(t, p, total_tiles, pv):
            """tile_base[t][p] of the plan in closed form: rows for p in sort tiles < t, capped
            by avail (per lane; ``t`` may differ per lane)."""
            gcol_p, pfx_g_p, avail_p, _, nsend_p = pv
            tabp = lds_typed_ptr(lds_addr(lds.E_tab), T.i32)
            # The expert whose segment holds tile t: the last one starting at or before it.
            lo = fx.Int32(0)
            for step in (64, 32, 16, 8, 4, 2, 1):
                if const_expr(step < experts):
                    cand = lo + fx.Int32(step)
                    okc = cand < fx.Int32(experts)
                    v = fx.Int32(tabp[okc.select(cand, fx.Int32(0))])
                    lo = (okc & (v <= t)).select(cand, lo)
            e = lo
            rel = t * fx.Int32(SBM) - fx.Int32(tabp[e]) * fx.Int32(SBM)
            enabled, a, b, gpad = pf_misc()
            mem = enabled & ((e == a) | (e == b))
            rec = pf_vec4(
                fx.Int32(PF_REC) + (e * fx.Int32(npes) + p) * fx.Int32(PF_REC_W)
            )
            cum_n, pfx_n, cnt_n = fx.Int32(rec[0]), fx.Int32(rec[1]), fx.Int32(rec[2])

            def clamp(x, hi):
                x = (x > fx.Int32(0)).select(x, fx.Int32(0))
                return (x < hi).select(x, hi)

            tb_g = cum_n - gcol_p + clamp(rel - pfx_g_p, gcol_p)
            tb_n = cum_n + clamp(rel - mem.select(gpad, fx.Int32(0)) - pfx_n, cnt_n)
            tb = (mem & (rel < gpad)).select(tb_g, tb_n)
            tb = (tb < avail_p).select(tb, avail_p)
            capped = (nsend_p < avail_p).select(nsend_p, avail_p)
            return (t >= total_tiles).select(capped, tb)

        def pf_row_of_place(j, p, st_p, pv):
            """Sorted position of the row at place ``j`` of my run for ``p`` (per lane): the
            inverse of the closed form. ``st_p``: LDS array of each expert's first place for p.
            """
            gcol_p, pfx_g_p = pv[0], pv[1]
            stp = lds_typed_ptr(st_p, T.i32)
            lo = fx.Int32(0)
            for step in (64, 32, 16, 8, 4, 2, 1):
                if const_expr(step < experts):
                    cand = lo + fx.Int32(step)
                    okc = cand < fx.Int32(experts)
                    v = fx.Int32(stp[okc.select(cand, fx.Int32(0))])
                    lo = (okc & (v <= j)).select(cand, lo)
            e = lo
            seg0 = fx.Int32(lds_typed_ptr(lds_addr(lds.E_tab), T.i32)[e]) * fx.Int32(
                SBM
            )
            enabled, a, b, gpad = pf_misc()
            mem = enabled & ((e == a) | (e == b))
            rec = pf_vec4(
                fx.Int32(PF_REC) + (e * fx.Int32(npes) + p) * fx.Int32(PF_REC_W)
            )
            cum_n, pfx_n = fx.Int32(rec[0]), fx.Int32(rec[1])
            g_grp = seg0 + pfx_g_p + j - (cum_n - gcol_p)
            g_nrm = seg0 + mem.select(gpad, fx.Int32(0)) + pfx_n + j - cum_n
            return (mem & (j < cum_n)).select(g_grp, g_nrm)

        def process_tile(block_m, block_n, tab_lds):
            _, lane_id, wave_id, wave_m, wave_n = lane_ids()
            a_cur0, a_cur1 = lds.A_lds_cur_0, lds.A_lds_cur_1
            a_next0, a_next1 = lds.A_lds_next_0, lds.A_lds_next_1
            b_cur0, b_cur1 = lds.B_lds_cur_0, lds.B_lds_cur_1
            b_next0, b_next1 = lds.B_lds_next_0, lds.B_lds_next_1
            row_base, expert, n_valid = tile_find(
                tab_lds, block_m, lane_id, SBM=SBM, experts=experts, bm=BLOCK_M
            )
            b_row_block = expert * n_blocks + block_n

            A0_gl_offset = row_base * K
            A1_gl_offset = (row_base + LDS_BLOCK_M) * K
            B0_gl_offset = (b_row_block * BLOCK_N) * (K // 2)
            B1_gl_offset = (b_row_block * BLOCK_N + LDS_BLOCK_N) * (K // 2)
            a_div = fx.logical_divide(
                make_fp8_buffer_tensor(A, F8_IR_t), fx.make_layout(1, 1)
            )
            b_div = fx.logical_divide(
                make_fp8_buffer_tensor(B_T, F8_IR_t), fx.make_layout(1, 1)
            )
            gl_off_a = compute_global_swizzle(
                lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False
            )
            # a16w4 layout: wave w copies 16-row group w's contiguous 1 KB of a K step.
            gl_off_b = [wave_id * (16 * (K // 2)) + lane_id * 16]
            for st_b in range_constexpr(
                1, N_LDS_STEPS_B
            ):  # MM_G2_SHAPE: step s is 16-row group 8 s + w
                gl_off_b.append(
                    (wave_id + fx.Int32(8 * st_b)) * (16 * (K // 2)) + lane_id * 16
                )

            mfma = MxMfma(N_TILES_A, N_TILES_B)
            a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            a_g2s1 = a_g2s
            if const_expr(A_SKIP):
                # ``a_skip``: a lane whose A row is padding (past n_valid) loads from past the end of A's
                # buffer: the load reads no memory (out of range returns 0), so a tail tile fetches its
                # valid rows only. Those rows' outputs are never stored; the valid rows are unchanged.
                far = fx.Int32(0x7FFFFF00)
                rows_a = [
                    lane_id // 8 + wave_id * 8 + r * 64
                    for r in range_constexpr(N_LDS_STEPS_A)
                ]
                a_g2s = G2SLoader(
                    a_div,
                    [
                        (rows_a[r] < n_valid).select(gl_off_a[r], far)
                        for r in range_constexpr(N_LDS_STEPS_A)
                    ],
                    N_LDS_STEPS_A,
                    F8_IR_t,
                    wave_id,
                )
                a_g2s1 = G2SLoader(
                    a_div,
                    [
                        (rows_a[r] + fx.Int32(LDS_BLOCK_M) < n_valid).select(
                            gl_off_a[r], far
                        )
                        for r in range_constexpr(N_LDS_STEPS_A)
                    ],
                    N_LDS_STEPS_A,
                    F8_IR_t,
                    wave_id,
                )
            b_g2s = (
                G2SLoaderCM(
                    fx.rocdl.get_buffer_rsrc(
                        fx.get_iter(fx.rocdl.make_buffer_tensor(B_T, max_size=False))
                    ),
                    W2_CM,
                    gl_off_b,
                    N_LDS_STEPS_B,
                    F8_IR_t,
                    wave_id,
                )
                if W2_CM
                else G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
            )
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            a_s2r.lane_id = lane_id
            b_s2r = S2RF4G(wave_n, N_TILES_B, lane_id)
            a_sc = ScalePreshuffledS2R(A_scale, c_m, K, N_TILES_A, lane_id)
            b_sc = ScalePreshuffledS2R(B_scale, experts * N, K, N_TILES_B, lane_id)
            # 16-row tile index of each wave's first row, per LDS half.
            a_base16 = [
                (row_base + h * LDS_BLOCK_M + wave_m * A_GRP_ROWS) // 16
                for h in range_constexpr(2)
            ]
            b_base16 = [
                (b_row_block * BLOCK_N + h * LDS_BLOCK_N + wave_n * B_GRP_ROWS) // 16
                for h in range_constexpr(2)
            ]
            # The wait_barrier counts below assume 6 scale loads per K-pair.
            assert 2 * (N_TILES_A // 2) + 2 * (N_TILES_B // 2) == 6

            def scale_prefetch(sc, k0):
                if const_expr(k0 >= K_ITERS or k0 // 2 in sc):
                    return sc
                words = {
                    w: (a_sc if w[0] == "a" else b_sc).read(
                        (a_base16 if w[0] == "a" else b_base16)[int(w[1])], k0
                    )
                    for w in ("a0", "a1", "b0", "b1")
                }
                return {**sc, k0 // 2: words}

            def scale_read(sc, k, which):
                return sc[k // 2][which]

            c00_frag = [mfma.zero_value] * N_ACCUMS
            c01_frag = [mfma.zero_value] * N_ACCUMS
            c10_frag = [mfma.zero_value] * N_ACCUMS
            c11_frag = [mfma.zero_value] * N_ACCUMS
            # F8 ``pad_skip``: a wave owns A_GRP_ROWS rows of each LDS half (h * LDS_BLOCK_M + wave_m * A_GRP_ROWS
            # ..); when all of them are past n_valid it skips its MFMAs on that half. The loads, LDS reads and
            # barriers stay, so every wait count holds; the valid rows get the same MFMAs in the same order
            # (bit-exact), and the skipped rows are never stored (their out row is -1). The branches cost a full
            # item ~5% (the step's wait insertion turns conservative at each block edge), so it pays only where
            # padded items are a large share (up to 2048 tokens per rank: ``op.pad_skip_for``).
            act0 = act1 = None
            if const_expr(PAD_SKIP):
                r0 = fx.Int32(rocdl.readfirstlane(T.i32, wave_m * fx.Int32(A_GRP_ROWS)))
                act0 = r0 < n_valid
                act1 = r0 + fx.Int32(LDS_BLOCK_M) < n_valid

            # (a plain name: FlyDSL carries the base object of a method call made inside a dynamic if as state)
            mfma_call = mfma.call

            def mma(act, a, b, c, sa, sb, k_pack):
                """``mfma.call`` (s_setprio around the MFMAs, then a barrier); with ``pad_skip`` the MFMAs only if
                ``act``."""
                if const_expr(not PAD_SKIP):
                    return mfma_call(a, b, c, sa, sb, k_pack=k_pack)
                rocdl.s_setprio(1)
                if act:
                    c = mfma_call(a, b, c, sa, sb, k_pack=k_pack, set_prio=False)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                return c

            sc_pf = scale_prefetch({}, 0)
            b_g2s.load(b_cur0, B0_gl_offset)
            a_g2s.load(a_cur0, A0_gl_offset)
            b_g2s.load(b_cur1, B1_gl_offset)
            a_g2s1.load(a_cur1, A1_gl_offset)
            # The wave_m == 1 group runs one barrier behind the other from here on.
            if wave_m == 1:
                rocdl.s_barrier()
            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
            b_g2s.load(b_next0, B0_gl_offset + B_K_STEP)
            a_g2s.load(a_next0, A0_gl_offset + BLOCK_K)
            b_g2s.load(b_next1, B1_gl_offset + B_K_STEP)
            wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

            for k in range_constexpr(K_ITERS - 2):
                if const_expr(k % 2 == 1):
                    sc_pf = scale_prefetch(sc_pf, k + 1)
                sa0 = scale_read(sc_pf, k, "a0")
                sb0 = scale_read(sc_pf, k, "b0")
                b0_frag = b_s2r.load(b_cur0)
                a0_frag = a_s2r.load(a_cur0)
                a_g2s1.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
                rocdl.s_barrier()

                c00_frag = mma(act0, a0_frag, b0_frag, c00_frag, sa0, sb0, k % 2)

                sb1 = scale_read(sc_pf, k, "b1")
                b1_frag = b_s2r.load(b_cur1)
                b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * B_K_STEP)
                rocdl.s_barrier()

                c01_frag = mma(act0, a0_frag, b1_frag, c01_frag, sa0, sb1, k % 2)

                sa1 = scale_read(sc_pf, k, "a1")
                a1_frag = a_s2r.load(a_cur1)
                a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
                # This barrier of the lagging group pairs with the other group's
                # end-of-step wait, after which that group reads step k + 1's
                # b_cur0 / a_cur0, loaded in step k - 1: drain everything but this
                # step's three loads and step k - 1's b_cur1.
                wait_barrier(2 * N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

                c10_frag = mma(act1, a1_frag, b0_frag, c10_frag, sa1, sb0, k % 2)

                b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * B_K_STEP)
                wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)

                c11_frag = mma(act1, a1_frag, b1_frag, c11_frag, sa1, sb1, k % 2)

                a_cur0, a_next0 = a_next0, a_cur0
                a_cur1, a_next1 = a_next1, a_cur1
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1

            # Step K_ITERS - 2: no loads left to overlap but the last A1 tile.
            k = K_ITERS - 2
            sa0 = scale_read(sc_pf, k, "a0")
            sb0 = scale_read(sc_pf, k, "b0")
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            # The lagging group loaded step K_ITERS - 1's tiles in step K_ITERS - 3:
            # drain them here, the barrier the other group's next reads pair with.
            wait_barrier(0)
            c00_frag = mma(act0, a0_frag, b0_frag, c00_frag, sa0, sb0, k % 2)
            sb1 = scale_read(sc_pf, k, "b1")
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            c01_frag = mma(act0, a0_frag, b1_frag, c01_frag, sa0, sb1, k % 2)
            sa1 = scale_read(sc_pf, k, "a1")
            a1_frag = a_s2r.load(a_cur1)
            a_g2s1.load(a_next1, A1_gl_offset + (K_ITERS - 1) * BLOCK_K)
            rocdl.s_barrier()
            c10_frag = mma(act1, a1_frag, b0_frag, c10_frag, sa1, sb0, k % 2)
            b0_frag = b_s2r.load(b_next0)
            rocdl.s_barrier()
            c11_frag = mma(act1, a1_frag, b1_frag, c11_frag, sa1, sb1, k % 2)
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

            # Step K_ITERS - 1
            k = K_ITERS - 1
            sa0 = scale_read(sc_pf, k, "a0")
            sb0 = scale_read(sc_pf, k, "b0")
            a0_frag = a_s2r.load(a_cur0)
            wait_barrier(0)
            c00_frag = mma(act0, a0_frag, b0_frag, c00_frag, sa0, sb0, k % 2)
            sb1 = scale_read(sc_pf, k, "b1")
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            c01_frag = mma(act0, a0_frag, b1_frag, c01_frag, sa0, sb1, k % 2)
            sa1 = scale_read(sc_pf, k, "a1")
            a1_frag = a_s2r.load(a_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            if const_expr(PAD_SKIP):
                if act1:
                    c10_frag = mfma_call(
                        a1_frag,
                        b0_frag,
                        c10_frag,
                        sa1,
                        sb0,
                        k_pack=k % 2,
                        set_prio=False,
                    )
                    c11_frag = mfma_call(
                        a1_frag,
                        b1_frag,
                        c11_frag,
                        sa1,
                        sb1,
                        k_pack=k % 2,
                        set_prio=False,
                    )
            else:
                c10_frag = mfma_call(
                    a1_frag, b0_frag, c10_frag, sa1, sb0, k_pack=k % 2, set_prio=False
                )
                c11_frag = mfma_call(
                    a1_frag, b1_frag, c11_frag, sa1, sb1, k_pack=k % 2, set_prio=False
                )
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            # Even the two groups' barrier counts again before the epilogue's barriers.
            if wave_m == 0:
                rocdl.s_barrier()

            epilogue(
                (c00_frag, c01_frag),
                (c10_frag, c11_frag),
                row_base,
                n_valid,
                block_n,
                mfma.idx,
            )

        def process_tile_half(block_m, block_n, tab_lds, tf):
            """MM_G2_HK (example 14 round 7 "g2k"): the item of a row tile whose valid (HK=3: real) rows are all in
            its first LDS half (``tf`` = its ``tile_find``). Per K step: the three tiles' LDS reads, barrier, c00's
            MFMAs (barrier), the three tiles of step k + 2 into the buffers just read, a wait for step k + 1's tiles
            (loaded a step ago) at the barrier, c01's MFMAs (barrier). The wave_m == 1 group runs one barrier behind,
            as in the full loop, so the two groups' MFMA phases alternate. A tile is read (both groups) only behind a
            wait + barrier of BOTH groups that drained its loads; a buffer is reloaded only behind a barrier both
            groups passed after issuing their reads of it (the full loop's b_cur0 pattern). The valid rows get the
            same MFMAs in the same order as in ``process_tile``: the same bytes."""
            _, lane_id, wave_id, wave_m, wave_n = lane_ids()
            a_cur0, a_next0 = lds.A_lds_cur_0, lds.A_lds_next_0
            b_cur0, b_cur1 = lds.B_lds_cur_0, lds.B_lds_cur_1
            b_next0, b_next1 = lds.B_lds_next_0, lds.B_lds_next_1
            row_base, expert, n_valid = tf
            b_row_block = expert * n_blocks + block_n
            A0_gl_offset = row_base * K
            B0_gl_offset = (b_row_block * BLOCK_N) * (K // 2)
            B1_gl_offset = (b_row_block * BLOCK_N + LDS_BLOCK_N) * (K // 2)
            a_div = fx.logical_divide(
                make_fp8_buffer_tensor(A, F8_IR_t), fx.make_layout(1, 1)
            )
            b_div = fx.logical_divide(
                make_fp8_buffer_tensor(B_T, F8_IR_t), fx.make_layout(1, 1)
            )
            gl_off_a = compute_global_swizzle(
                lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False
            )
            gl_off_b = [wave_id * (16 * (K // 2)) + lane_id * 16]
            for st_b in range_constexpr(1, N_LDS_STEPS_B):
                gl_off_b.append(
                    (wave_id + fx.Int32(8 * st_b)) * (16 * (K // 2)) + lane_id * 16
                )
            mfma = MxMfma(N_TILES_A, N_TILES_B)
            if const_expr(A_SKIP):
                # ``a_skip`` as in ``process_tile``: a padding row's lane loads from past the end of A's buffer
                far = fx.Int32(0x7FFFFF00)
                rows_a = [
                    lane_id // 8 + wave_id * 8 + r * 64
                    for r in range_constexpr(N_LDS_STEPS_A)
                ]
                a_g2s = G2SLoader(
                    a_div,
                    [
                        (rows_a[r] < n_valid).select(gl_off_a[r], far)
                        for r in range_constexpr(N_LDS_STEPS_A)
                    ],
                    N_LDS_STEPS_A,
                    F8_IR_t,
                    wave_id,
                )
            else:
                a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = (
                G2SLoaderCM(
                    fx.rocdl.get_buffer_rsrc(
                        fx.get_iter(fx.rocdl.make_buffer_tensor(B_T, max_size=False))
                    ),
                    W2_CM,
                    gl_off_b,
                    N_LDS_STEPS_B,
                    F8_IR_t,
                    wave_id,
                )
                if W2_CM
                else G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
            )
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            a_s2r.lane_id = lane_id
            b_s2r = S2RF4G(wave_n, N_TILES_B, lane_id)
            a_sc = ScalePreshuffledS2R(A_scale, c_m, K, N_TILES_A, lane_id)
            b_sc = ScalePreshuffledS2R(B_scale, experts * N, K, N_TILES_B, lane_id)
            a_base16 = (row_base + wave_m * A_GRP_ROWS) // 16
            b_base16 = [
                (b_row_block * BLOCK_N + h * LDS_BLOCK_N + wave_n * B_GRP_ROWS) // 16
                for h in range_constexpr(2)
            ]
            n_tile_loads = (
                N_LDS_STEPS_A + 2 * N_LDS_STEPS_B
            )  # a step's tile loads (one A half, two W2 halves)

            def scale_prefetch(sc, k0):
                if const_expr(k0 >= K_ITERS or k0 // 2 in sc):
                    return sc
                words = {
                    "a0": a_sc.read(a_base16, k0),
                    "b0": b_sc.read(b_base16[0], k0),
                    "b1": b_sc.read(b_base16[1], k0),
                }
                return {**sc, k0 // 2: words}

            c00_frag = [mfma.zero_value] * N_ACCUMS
            c01_frag = [mfma.zero_value] * N_ACCUMS
            mfma_call = mfma.call
            sc_pf = scale_prefetch({}, 0)
            b_g2s.load(b_cur0, B0_gl_offset)
            a_g2s.load(a_cur0, A0_gl_offset)
            b_g2s.load(b_cur1, B1_gl_offset)
            # The wave_m == 1 group runs one barrier behind the other from here on.
            if wave_m == 1:
                rocdl.s_barrier()
            wait_barrier(
                0
            )  # step 0's tiles (the lagging group's wait pairs with the leading group's next barrier)
            b_g2s.load(b_next0, B0_gl_offset + B_K_STEP)
            a_g2s.load(a_next0, A0_gl_offset + BLOCK_K)
            b_g2s.load(b_next1, B1_gl_offset + B_K_STEP)
            rocdl.s_barrier()
            for k in range_constexpr(K_ITERS):
                if const_expr(k % 2 == 1):
                    sc_pf = scale_prefetch(sc_pf, k + 1)
                w = sc_pf[k // 2]
                b0_frag = b_s2r.load(b_cur0)
                a0_frag = a_s2r.load(a_cur0)
                b1_frag = b_s2r.load(b_cur1)
                rocdl.s_barrier()
                c00_frag = mfma_call(
                    a0_frag, b0_frag, c00_frag, w["a0"], w["b0"], k_pack=k % 2
                )
                if const_expr(k + 2 < K_ITERS):
                    b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * B_K_STEP)
                    a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
                    b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * B_K_STEP)
                    # all but this step's tile loads: step k + 1's tiles (and an odd step's scale words) are in
                    wait_barrier(n_tile_loads)
                elif const_expr(k + 2 == K_ITERS):
                    wait_barrier(0)  # the last step's tiles, loaded a step ago
                else:
                    rocdl.s_barrier()
                c01_frag = mfma_call(
                    a0_frag, b1_frag, c01_frag, w["a0"], w["b1"], k_pack=k % 2
                )
                a_cur0, a_next0 = a_next0, a_cur0
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1
            # Even the two groups' barrier counts again before the epilogue's barriers.
            if wave_m == 0:
                rocdl.s_barrier()
            epilogue(
                (c00_frag, c01_frag),
                None,
                row_base,
                n_valid,
                block_n,
                mfma.idx,
                half0_only=True,
            )

        def hk_flags(values, tab_lds, lane_id):
            """MM_G2_HK=3: the tile table's fifth row: lane e = 1 when expert e's last row tile has no real row in
            its second LDS half (it is at most LDS_BLOCK_M rows of sort tiles, or its row LDS_BLOCK_M is a padding
            entry of the sorted source map: the epilogue's own validity test of a row's source word).
            """
            prev_l, seg_l, tiles_l, _ = values
            ok = (lane_id < fx.Int32(experts)) & (tiles_l > fx.Int32(0))
            last = ok.select(tiles_l - fx.Int32(1), fx.Int32(0))
            left = seg_l - last * fx.Int32(
                BLOCK_M
            )  # the last row tile's rows (whole sort tiles)
            probe = ok & (left > fx.Int32(LDS_BLOCK_M))
            grow = probe.select(
                prev_l * fx.Int32(SBM)
                + last * fx.Int32(BLOCK_M)
                + fx.Int32(LDS_BLOCK_M),
                fx.Int32(0),
            )
            sm_idx = global_typed_ptr(trb, T.i32)[
                grow // fx.Int32(SBM)
            ] + grow % fx.Int32(SBM)
            packed = fx.Int32(global_typed_ptr(stids, T.i32)[sm_idx])
            t = packed & fx.Int32(0x00FFFFFF)
            sct = packed.shrui(fx.Int32(24)) & fx.Int32(SMASK)
            real = (
                (t < fx.Int32(recv_cap))
                & (sct < fx.Int32(topk))
                & ((t >> fx.Int32(log2_max_tok)) < fx.Int32(npes))
            )
            flag = ok.select(
                probe.select(real.select(fx.Int32(0), fx.Int32(1)), fx.Int32(1)),
                fx.Int32(0),
            )
            lds_typed_ptr(tab_lds, T.i32)[fx.Int32(4 * 64) + lane_id] = flag

        def tile_find_hk(tab_lds, j, lane_id):
            """MM_G2_HK=3: ``tile_find`` + whether row tile ``j`` takes the half item (no valid row of sort tiles
            in its second half, or its expert's last row tile with ``hk_flags`` set)."""
            p = lds_typed_ptr(tab_lds, T.i32)
            prev_l, seg_l, tiles_l, cum_l, flag_l = [
                fx.Int32(p[fx.Int32(i * 64) + lane_id]) for i in range(5)
            ]
            ok = lane_id < fx.Int32(experts)
            before = _wave_reduce_max_i32(
                (ok & (cum_l <= j)).select(lane_id + fx.Int32(1), fx.Int32(0)), lane_id
            )
            e = fx.Int32(rocdl.readfirstlane(T.i32, before))
            e = (e < fx.Int32(experts)).select(e, fx.Int32(experts - 1))

            def from_lane(v):
                return fx.Int32(
                    rocdl.readfirstlane(
                        T.i32, fx.Int32(rocdl.ds_bpermute(T.i32, e * fx.Int32(4), v))
                    )
                )

            t_in = j - from_lane(cum_l - tiles_l)
            row_base = from_lane(prev_l * fx.Int32(SBM)) + t_in * fx.Int32(BLOCK_M)
            left = from_lane(seg_l) - t_in * fx.Int32(BLOCK_M)
            valid = (left > fx.Int32(BLOCK_M)).select(
                fx.Int32(BLOCK_M), (left > fx.Int32(0)).select(left, fx.Int32(0))
            )
            half = (valid <= fx.Int32(LDS_BLOCK_M)) | (
                (left <= fx.Int32(BLOCK_M)) & (from_lane(flag_l) != fx.Int32(0))
            )
            return row_base, e, valid, half

        def hk_flags2(values, tab_lds, lane_id):
            """``hk_flags`` for 65-128 experts (pairs, the fifth row at 4 * 128)."""
            for c in range_constexpr(2):
                prev_l, seg_l, tiles_l = values[0][c], values[1][c], values[2][c]
                e_l = lane_id + fx.Int32(64 * c)
                ok = (e_l < fx.Int32(experts)) & (tiles_l > fx.Int32(0))
                last = ok.select(tiles_l - fx.Int32(1), fx.Int32(0))
                left = seg_l - last * fx.Int32(BLOCK_M)
                probe = ok & (left > fx.Int32(LDS_BLOCK_M))
                grow = probe.select(
                    prev_l * fx.Int32(SBM)
                    + last * fx.Int32(BLOCK_M)
                    + fx.Int32(LDS_BLOCK_M),
                    fx.Int32(0),
                )
                sm_idx = global_typed_ptr(trb, T.i32)[
                    grow // fx.Int32(SBM)
                ] + grow % fx.Int32(SBM)
                packed = fx.Int32(global_typed_ptr(stids, T.i32)[sm_idx])
                t = packed & fx.Int32(0x00FFFFFF)
                sct = packed.shrui(fx.Int32(24)) & fx.Int32(SMASK)
                real = (
                    (t < fx.Int32(recv_cap))
                    & (sct < fx.Int32(topk))
                    & ((t >> fx.Int32(log2_max_tok)) < fx.Int32(npes))
                )
                flag = ok.select(
                    probe.select(real.select(fx.Int32(0), fx.Int32(1)), fx.Int32(1)),
                    fx.Int32(0),
                )
                _st_lds_i32(tab_lds, fx.Int32(4 * 128 + 64 * c) + lane_id, flag)

        def tile_find_hk2(tab_lds, j, lane_id):
            """``tile_find_hk`` for 65-128 experts."""
            row_base, e, valid, left, flag = tile_find2(
                tab_lds, j, lane_id, SBM=SBM, experts=experts, bm=BLOCK_M, rows=5
            )
            half = (valid <= fx.Int32(LDS_BLOCK_M)) | (
                (left <= fx.Int32(BLOCK_M)) & (flag != fx.Int32(0))
            )
            return row_base, e, valid, half

        def run_item(block_m, block_n, tab_lds):
            """MM_G2_HK: a row tile with no valid (HK=3: no real) row in its second LDS half takes the half item,
            else the full one (every wave of the workgroup finds the same)."""
            lane_o = opaque_i32(fx.thread_idx.x) % fx.Int32(64)
            if const_expr(G2_HK == 3):
                # the real rows decide (the item keeps the row tile's n_valid: its padding rows have no out row)
                rb, e, nv, one = (tile_find_hk2 if WIDE else tile_find_hk)(
                    tab_lds, block_m, lane_o
                )
            else:
                rb, e, nv = tile_find(
                    tab_lds, block_m, lane_o, SBM=SBM, experts=experts, bm=BLOCK_M
                )
                one = nv <= fx.Int32(LDS_BLOCK_M)
            kind = one.select(fx.Int32(1), fx.Int32(2))
            if kind == fx.Int32(1):
                process_tile_half(block_m, block_n, tab_lds, (rb, e, nv))
            if kind == fx.Int32(2):
                process_tile(block_m, block_n, tab_lds)

        def epi_stamp(j):
            """F5 (trace): the clock at epilogue step ``j`` of item ``tr_box[0]`` (thread 0)."""
            if const_expr(TRACE_ADDR):
                k = tr_box[0]
                if (fx.Int32(fx.thread_idx.x) == fx.Int32(0)) & (
                    k < fx.Int32(G2_TR_ITEMS)
                ):
                    _st_i64(
                        fx.Int64(TRACE_ADDR),
                        fx.Int32(fx.block_idx.x) * fx.Int32(G2_TR_W)
                        + fx.Int32(G2_TR_EPI)
                        + k * fx.Int32(8)
                        + fx.Int32(j),
                        memrealtime(),
                    )

        def mrg_ptrs():
            """MM_RET_MERGE: (merge arena, unit counters, pending words), wave-uniform, from behind the peers'
            comb_inp pointers."""
            pp = global_typed_ptr(p2p, T.i64, align=8)
            return [
                fx.Int64(rocdl.readfirstlane(T.i64, pp[fx.Int32(npes + k)]))
                for k in range(3)
            ]

        def mrg_unit(pw):
            """(unit = [peer - rank - 1][token], merge field) of srcmap word ``pw``."""
            t_ = pw & fx.Int32(0x00FFFFFF)
            d_ = (t_ >> fx.Int32(log2_max_tok)) - fx.Int32(rank + 1)
            d_ = (d_ < fx.Int32(0)).select(d_ + fx.Int32(npes), d_)
            return d_ * fx.Int32(max_tok) + (t_ & fx.Int32(max_tok - 1)), pw.shrui(
                fx.Int32(27)
            ) & fx.Int32(0xF)

        def bf16x8(v, n=4):
            """The 2 n bf16 of n i32 words as f32 (exact)."""
            f = []
            for i in range_constexpr(n):
                w = fx.Int32(v[i])
                f.append((w << fx.Int32(16)).bitcast(fx.Float32))
                f.append((w & fx.Int32(-65536)).bitcast(fx.Float32))
            return f

        def mrg_fold(own, cs, nc, pa, e):
            """Element ``e`` of a unit's f32 sum in slot order: the members ``cs`` (slot order) with ``own`` at index
            ``pa``, ``nc + 1`` terms."""
            # the first two terms commute: own + c0 (anchor first or second), else c0 + c1
            if const_expr(RM == 2):
                a = own[e] + cs[0][e]
            else:
                lo2 = pa <= fx.Int32(1)
                a = lo2.select(own[e], cs[0][e]) + lo2.select(cs[0][e], cs[1][e])
            for j in range_constexpr(2, RM):
                tj = (fx.Int32(j) < pa).select(
                    cs[j][e] if j < RM - 1 else cs[j - 1][e],
                    (fx.Int32(j) == pa).select(own[e], cs[j - 1][e]),
                )
                a = (fx.Int32(j) <= nc).select(a + tj, a)
            return a

        def mrg_words(arsrc, off, n, cm=0):
            """``n`` i32 words of the merge arena at word offset ``off`` (0 past its end)."""
            if const_expr(n == 1):
                return [
                    fx.Int32(
                        buffer_load(
                            arsrc, off, vec_width=1, dtype=T.i32, cache_modifier=cm
                        )
                    )
                ]
            v = Vec(
                buffer_load(arsrc, off, vec_width=n, dtype=T.i32, cache_modifier=cm)
            )
            return [fx.Int32(v[k]) for k in range_constexpr(n)]

        def mrg_lane(h_m, ti, block_n, wave_m, wave_n, lane_id):
            """The lane's first row of row tile ``ti`` of half ``h_m`` and its fragment-order byte offset in a
            merge-arena slot: the lane's 2 N_TILES_B values of a row ((N-half, tile) order) at (wave_n, lane % 16).
            """
            r0 = (
                fx.Int32(h_m * EPI_RH + ti * 16)
                + wave_m * fx.Int32(N_TILES_A * 16)
                + (lane_id // fx.Int32(16)) * fx.Int32(4)
            )
            pos_b = block_n * fx.Int32(2 * BLOCK_N) + (
                wave_n * fx.Int32(16) + lane_id % fx.Int32(16)
            ) * fx.Int32(4 * N_TILES_B)
            return r0, pos_b

        def mrg_pre(frags_h, h_m, block_n, wave_m, wave_n, lane_id, mfma_idx):
            """fp8 rows: the half's member rows, weighted and rounded to bf16, in fragment order (``mrg_lane``): a
            merged-away row to its unit's slot of the merge arena, an anchor to its unit's anchor row there.
            """
            arsrc = create_buffer_resource_from_addr(
                mrg_ptrs()[0], num_records_bytes=A_BYTES
            )
            # every tile's 4 rows of weights and arena places first (one LDS read each)
            lv = []
            for ti in range_constexpr(N_TILES_A):
                r0, pos_b = mrg_lane(h_m, ti, block_n, wave_m, wave_n, lane_id)
                lv.append(
                    [pos_b]
                    + [
                        Vec(
                            lds_vec_load(
                                lds_addr(a),
                                r0 * fx.Int32(4),
                                Vec.make_type(4, ty),
                                ty,
                                16,
                            )
                        )
                        for a, ty in ((lds.E_wts, fx.Float32), (lds.E_scale, fx.Int32))
                    ]
                )
            for ti in range_constexpr(N_TILES_A):
                pos_b, wv, av = lv[ti]
                fw = [
                    [Vec(frags[mfma_idx(ti, j)]) * wv for j in range(N_TILES_B)]
                    for frags in frags_h
                ]
                for i in range_constexpr(4):
                    words = (
                        Vec.from_elements(
                            [
                                fw[h][j][i]
                                for h in range_constexpr(2)
                                for j in range_constexpr(N_TILES_B)
                            ],
                            fx.Float32,
                        )
                        .to(fx.BFloat16)
                        .bitcast(fx.Int32)
                    )
                    buffer_store(
                        words,
                        arsrc,
                        fx.Int32(av[i]) + pos_b,
                        cache_modifier=SEND_CM,
                        offset_is_bytes=True,
                    )

        def mrg_members(arsrc, unit, fm, anc, pos_b, n, cm=0):
            """A unit's (other members, anchor's index, their ``n`` words at byte ``pos_b`` of each slot) from its
            anchor's merge field ``fm``; 0 words unless ``anc``."""
            nc = ((fm - fx.Int32(4)) >> fx.Int32(2)) + fx.Int32(1)
            sl = []
            for q in range_constexpr(RM - 1):
                off = (anc & (fx.Int32(q) < nc)).select(
                    ((unit * fx.Int32(RM - 1) + fx.Int32(q)) * fx.Int32(2 * N) + pos_b)
                    // fx.Int32(4),
                    fx.Int32(A_BYTES // 4),
                )
                sl.append(mrg_words(arsrc, off, n, cm))
            return nc, (fm - fx.Int32(4)) & fx.Int32(3), sl

        def mrg_fold16(own, sl, nc, pa):
            """bf16 rows: 16 bytes of a unit (4 i32 words): the f32 sum in slot order of the anchor's own ``own``
            and the other members ``sl``, rounded to bf16."""
            o = bf16x8(own)
            cs = [bf16x8(v) for v in sl]
            return (
                Vec.from_elements(
                    [mrg_fold(o, cs, nc, pa, e) for e in range_constexpr(8)],
                    fx.Float32,
                )
                .to(fx.BFloat16)
                .bitcast(fx.Int32)
            )

        def mrg_fix(n_s, n_p, block_n, m_arena, send, tid, wave_id, lane_id):
            """bf16 rows: the item's folds (E_stage, [target, unit | F << 27] a fold: ``n_s`` from the front, S row
            targets; ``n_p`` from the back, -1 - slot targets at the origin rank): the unit's 2 BLOCK_N bytes of the
            item, its anchor's own row re-read from the target, summed in slot order into the target.
            """
            jb = lds_typed_ptr(lds_addr(lds.E_stage), T.i32)
            arsrc = create_buffer_resource_from_addr(m_arena, num_records_bytes=A_BYTES)

            def job(j):
                w = fx.Int32(jb[fx.Int32(2) * j + fx.Int32(1)])
                return (
                    fx.Int32(jb[fx.Int32(2) * j]),
                    w & fx.Int32(0x07FFFFFF),
                    w.shrui(fx.Int32(27)) & fx.Int32(0xF),
                )

            tot = n_s * fx.Int32(MRG_CH)
            for base in range(fx.Int32(0), tot, fx.Int32(512 * MRG_U)):
                got = []
                for u in range_constexpr(MRG_U):
                    k = base + fx.Int32(u * 512) + tid
                    ok = k < tot
                    o, unit, fm = job(ok.select(k // fx.Int32(MRG_CH), fx.Int32(0)))
                    col_b = block_n * fx.Int32(2 * BLOCK_N) + (
                        k % fx.Int32(MRG_CH)
                    ) * fx.Int32(16)
                    s_off = ok.select(
                        o * fx.Int32(row_bytes) + col_b, fx.Int32(send_nbytes)
                    )
                    own = mrg_words(send, s_off // fx.Int32(4), 4, SEND_CM)
                    got.append(
                        (s_off, own)
                        + mrg_members(arsrc, unit, fm, ok, col_b, 4, SEND_CM)
                    )
                for s_off, own, nc, pa, sl in got:
                    buffer_store(
                        mrg_fold16(own, sl, nc, pa),
                        send,
                        s_off,
                        cache_modifier=SEND_CM,
                        offset_is_bytes=True,
                    )
            # targets past the end of S: one a wave at a time, at their origin rank
            for a in range(wave_id, n_p, fx.Int32(8)):
                o, unit, fm = job(fx.Int32(BLOCK_M - 1) - fx.Int32(a))
                o = fx.Int32(rocdl.readfirstlane(T.i32, o))
                unit = fx.Int32(rocdl.readfirstlane(T.i32, unit))
                fm = fx.Int32(rocdl.readfirstlane(T.i32, fm))
                dest = unit // fx.Int32(max_tok) + fx.Int32(rank + 1)
                dest = (dest >= fx.Int32(npes)).select(dest - fx.Int32(npes), dest)
                slot = (unit % fx.Int32(max_tok)) * fx.Int32(topk) + (fx.Int32(-1) - o)
                peer = fx.Int64(
                    rocdl.readfirstlane(
                        T.i64, global_typed_ptr(p2p, T.i64, align=8)[dest]
                    )
                )
                buf = create_buffer_resource_from_addr(
                    peer, num_records_bytes=comb_bytes
                )
                ok = lane_id < fx.Int32(MRG_CH)
                col_b = block_n * fx.Int32(2 * BLOCK_N) + lane_id * fx.Int32(16)
                p_off = ok.select(
                    slot * fx.Int32(row_bytes) + col_b, fx.Int32(comb_bytes)
                )
                own = mrg_words(buf, p_off // fx.Int32(4), 4, SEND_CM)
                nc, pa, sl = mrg_members(arsrc, unit, fm, ok, col_b, 4, SEND_CM)
                buffer_store(
                    mrg_fold16(own, sl, nc, pa),
                    buf,
                    p_off,
                    cache_modifier=SEND_CM,
                    offset_is_bytes=True,
                )

        def mrg_fix8(n_s, n_p, block_n, m_arena, send, tid, wave_id, lane_id):
            """fp8 rows, after the members are in: each fold (E_stage, as ``mrg_fix``) one wave, a lane the
            epilogue's fragment slot (wave column lane // 16, slot lane % 16): the anchor's own and the other
            members' bf16 values from the arenas, summed in slot order in f32, quantised 1x32 as the epilogue does
            (a group's max over its 16 lanes); bytes and e8m0 into the target (S, or the origin rank's
            ``comb_inp``)."""
            jb = lds_typed_ptr(lds_addr(lds.E_stage), T.i32)
            arsrc = create_buffer_resource_from_addr(m_arena, num_records_bytes=A_BYTES)
            pk_ty = T.vec(2, T.i16)
            wn = lane_id // fx.Int32(16)
            l16 = lane_id % fx.Int32(16)
            pos = block_n * fx.Int32(2 * BLOCK_N) + (
                wn * fx.Int32(16) + l16
            ) * fx.Int32(4 * N_TILES_B)

            def job(j):
                w = fx.Int32(jb[fx.Int32(2) * j + fx.Int32(1)])
                return (
                    fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(jb[fx.Int32(2) * j]))),
                    fx.Int32(rocdl.readfirstlane(T.i32, w & fx.Int32(0x07FFFFFF))),
                    fx.Int32(
                        rocdl.readfirstlane(
                            T.i32, w.shrui(fx.Int32(27)) & fx.Int32(0xF)
                        )
                    ),
                )

            def fold8(buf, base, lim, unit, fm):
                own = mrg_words(
                    arsrc,
                    (fx.Int32(M_BYTES) + unit * fx.Int32(2 * N) + pos) // fx.Int32(4),
                    N_TILES_B,
                    SEND_CM,
                )
                nc, pa, sl = mrg_members(
                    arsrc, unit, fm, fm >= fx.Int32(4), pos, N_TILES_B, SEND_CM
                )
                o = bf16x8(own, N_TILES_B)
                cs = [bf16x8(v, N_TILES_B) for v in sl]
                for h in range_constexpr(2):
                    for jp in range_constexpr(N_TILES_B // 2):
                        e0 = h * N_TILES_B + 2 * jp
                        v0 = mrg_fold(o, cs, nc, pa, e0)
                        v1 = mrg_fold(o, cs, nc, pa, e0 + 1)
                        amax = fabs_f32(v0).maximumf(fabs_f32(v1))
                        for ctrl in _DPP_MAX16:
                            amax = _dpp_max(amax, ctrl)
                        e8 = e8m0_of(amax)
                        pkw = rocdl.cvt_scalef32_pk_fp8_f32(
                            pk_ty,
                            _llvm.mlir_undef(pk_ty),
                            v0.ir_value(),
                            v1.ir_value(),
                            (e8 << 23).bitcast(fx.Float32).ir_value(),
                            0,
                        )
                        word = fx.Vector(pkw).bitcast(fx.Int32)[0]
                        g0 = fx.Int32(h * (BLOCK_N // 2) + jp * 32) + wn * fx.Int32(
                            16 * N_TILES_B
                        )
                        c0 = base + block_n * fx.Int32(BLOCK_N) + g0 + l16
                        for k in range_constexpr(2):
                            buffer_store(
                                ((word >> fx.Int32(8 * k)) & fx.Int32(0xFF)).to(
                                    fx.Int8
                                ),
                                buf,
                                c0 + fx.Int32(16 * k),
                                cache_modifier=SEND_CM,
                                offset_is_bytes=True,
                            )
                        buffer_store(
                            e8.to(fx.Int8),
                            buf,
                            (l16 == fx.Int32(0)).select(
                                base
                                + fx.Int32(N)
                                + block_n * fx.Int32(BLOCK_N // 32)
                                + g0 // fx.Int32(32),
                                lim,
                            ),
                            cache_modifier=SEND_CM,
                            offset_is_bytes=True,
                        )

            for a in range(wave_id, n_s, fx.Int32(8)):
                o, unit, fm = job(a)
                fold8(send, o * fx.Int32(row_bytes), fx.Int32(send_nbytes), unit, fm)
            # targets past the end of S: at their origin rank
            for a in range(wave_id, n_p, fx.Int32(8)):
                o, unit, fm = job(fx.Int32(BLOCK_M - 1) - fx.Int32(a))
                dest = unit // fx.Int32(max_tok) + fx.Int32(rank + 1)
                dest = (dest >= fx.Int32(npes)).select(dest - fx.Int32(npes), dest)
                slot = (unit % fx.Int32(max_tok)) * fx.Int32(topk) + (fx.Int32(-1) - o)
                peer = fx.Int64(
                    rocdl.readfirstlane(
                        T.i64, global_typed_ptr(p2p, T.i64, align=8)[dest]
                    )
                )
                fold8(
                    create_buffer_resource_from_addr(
                        peer, num_records_bytes=comb_bytes
                    ),
                    slot * fx.Int32(row_bytes),
                    fx.Int32(comb_bytes),
                    unit,
                    fm,
                )

        def mrg_arrive(
            row_base,
            n_valid,
            block_n,
            m_arena,
            m_pend,
            send,
            tid,
            wave_id,
            lane_id,
            in_tile,
            orow,
            packed,
            unit,
            fm,
            anc,
            ca,
        ):
            """The item's rows in (the stage free): each member row arrives on its unit's counter (the
            anchor with its target, merge field and item); the last of a unit folds it (``mrg_fix``), resets the
            counter and, the anchor in another item, credits that item's pending word; the item's own pending
            add goes out beside the credits. Returns (the item's anchors others fold, the old pending word) for
            ``publish``."""
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            st_me = row_base // fx.Int32(SBM)
            pw = m_pend + fx.Int64(st_me * fx.Int32(NB) + block_n) * fx.Int64(8)
            mem = (in_tile & (orow == fx.Int32(MERGE_ROW))) | anc
            # anchor info: F (bits 0-3), at the origin rank (4), its slot or S row (5-28), its item (29-)
            tgt = (orow == fx.Int32(OUT_ROW_P2P)).select(
                fx.Int32(16)
                | ((packed.shrui(fx.Int32(24)) & fx.Int32(SMASK)) << fx.Int32(5)),
                orow << fx.Int32(5),
            )
            info = fx.Int64(fm | tgt) | (fx.Int64(st_me) << fx.Int64(29))
            add = anc.select((info << fx.Int64(4)) | fx.Int64(1), fx.Int64(1))
            old = fx.Int64(0)
            if mem:
                old = fx.Int64(comm_ops.atomic_add_agent(ca, add))
            inf = anc.select(info, old >> fx.Int64(4))
            lo = fx.Int32(inf)
            f_u = lo & fx.Int32(0xF)
            last = (
                mem
                & (inf != fx.Int64(0))
                & (
                    fx.Int32(old & fx.Int64(0xF))
                    == ((f_u - fx.Int32(4)) >> fx.Int32(2)) + fx.Int32(1)
                )
            )
            if last:
                comm_ops.atomic_add_agent(ca, fx.Int64(0) - (old + add))
            at_o = (lo >> fx.Int32(4)) & fx.Int32(1)
            tv = lo.shrui(fx.Int32(5)) & fx.Int32(0xFFFFFF)
            j_s = last & (at_o == fx.Int32(0))
            j_p = last & (at_o != fx.Int32(0))
            last_i = last.select(fx.Int32(1), fx.Int32(0))
            anc_i = anc.select(fx.Int32(1), fx.Int32(0))
            ms = [
                fx.Int64(rocdl.ballot(T.i64, c))
                for c in (j_s, j_p, anc & (last_i == fx.Int32(0)))
            ]
            cw = lds_typed_ptr(lds_addr(lds.E_wts), T.i32)
            if (tid < fx.Int32(BLOCK_M)) & (lane_id == fx.Int32(0)):
                for c in range_constexpr(3):
                    _st_lds_i32(
                        lds_addr(lds.E_wts),
                        wave_id * fx.Int32(3) + fx.Int32(c),
                        fx.math.ctpop(ms[c]),
                    )
            lds_barrier()
            lt = (fx.Int64(1) << fx.Int64(lane_id)) - fx.Int64(1)
            pos = [fx.Int32(fx.math.ctpop(ms[c] & lt)) for c in range(2)]
            n_ = [fx.Int32(0)] * 3
            for w_ in range_constexpr(BLOCK_M // 64):
                for c in range_constexpr(3):
                    v = fx.Int32(cw[fx.Int32(3 * w_ + c)])
                    if const_expr(c < 2):
                        pos[c] = (fx.Int32(w_) < wave_id).select(pos[c] + v, pos[c])
                    n_[c] = n_[c] + v
            n_ = [fx.Int32(rocdl.readfirstlane(T.i32, v)) for v in n_]
            # the item's rows for whoever counts it (retired by the fold's wait)
            if (tid == fx.Int32(0)) & (n_[2] != fx.Int32(0)):
                comm_ops.store_i32_global_system_monotonic(pw + fx.Int64(4), n_valid)
            j_w = unit | (f_u << fx.Int32(27))
            if j_s:
                _st_lds_i32(lds_addr(lds.E_stage), fx.Int32(2) * pos[0], tv)
                _st_lds_i32(
                    lds_addr(lds.E_stage), fx.Int32(2) * pos[0] + fx.Int32(1), j_w
                )
            if j_p:
                jp = fx.Int32(BLOCK_M - 1) - pos[1]
                _st_lds_i32(lds_addr(lds.E_stage), fx.Int32(2) * jp, fx.Int32(-1) - tv)
                _st_lds_i32(lds_addr(lds.E_stage), fx.Int32(2) * jp + fx.Int32(1), j_w)
            lds_barrier()
            (mrg_fix if const_expr(B16) else mrg_fix8)(
                n_[0],
                n_[1],
                block_n,
                m_arena,
                send,
                tid,
                fx.Int32(rocdl.readfirstlane(T.i32, wave_id)),
                lane_id,
            )
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            old_d = fx.Int32(0)
            if (tid == fx.Int32(0)) & (n_[2] != fx.Int32(0)):
                old_d = fx.Int32(comm_ops.atomic_add_agent(pw, fx.Int32(0) - n_[2]))
            if last & (anc_i == fx.Int32(0)):
                st_a = fx.Int32(inf >> fx.Int64(29))
                pa_ = m_pend + fx.Int64(st_a * fx.Int32(NB) + block_n) * fx.Int64(8)
                if fx.Int32(comm_ops.atomic_add_agent(pa_, fx.Int32(1))) == fx.Int32(
                    -1
                ):
                    cdone_add(
                        st_a * fx.Int32(SBM),
                        fx.Int32(comm_ops.load_i32_global_agent(pa_ + fx.Int64(4))),
                    )
            return n_[2], old_d

        def epilogue(
            half0, half1, row_base, n_valid, block_n, mfma_idx, half0_only=False
        ):
            epi_stamp(0)
            tid, lane_id, wave_id, wave_m, wave_n = lane_ids()
            orow_lds, src_lds, wts_lds = (
                lds_addr(lds.E_orow),
                lds_addr(lds.E_src),
                lds_addr(lds.E_wts),
            )
            stage_lds, scale_lds = lds_addr(lds.E_stage), lds_addr(lds.E_scale)
            if const_expr(plan_free):
                # The S guard (the plan's spin, moved here): S is rewritten below, so every
                # peer must have consumed the last call (done[pe] >= my counter), which with
                # the copy engine's FIFO means my last call's puts have finished reading S.
                # Relaxed system-scope loads of my own window, in flight with the row
                # descriptors' loads; later epilogues pass at once.
                g_lane = (tid < fx.Int32(npes)) & (tid != fx.Int32(rank))
                win_s = fx.Int64(send_base)
                done_a = (
                    win_s
                    + opaque_i64(fx.Int64(rel_done))
                    + fx.Int64(g_lane.select(tid, fx.Int32(0))) * fx.Int64(4)
                )
                done_v = fx.Int32(comm_ops.load_i32_global_system(done_a))
                consumed = fx.Int32(
                    comm_ops.load_i32_global_system(
                        win_s + opaque_i64(fx.Int64(rel_counter))
                    )
                )

            # Row descriptors of the tile: out_row, srcmap word, weight.
            row = tid % fx.Int32(BLOCK_M)
            in_tile = (row < n_valid) & (tid < fx.Int32(BLOCK_M))
            grow = row_base + in_tile.select(row, fx.Int32(0))
            sm_idx = global_typed_ptr(trb, T.i32)[
                grow // fx.Int32(SBM)
            ] + grow % fx.Int32(SBM)
            if const_expr(plan_free):
                packed = fx.Int32(global_typed_ptr(stids, T.i32)[sm_idx])
                weight = fx.Float32(global_typed_ptr(sweights, T.f32)[sm_idx])
                orow, bad = pf_out_row(packed, grow, in_tile, row_base, lane_id)
                # Impossible under aiter's compact layout; the host raises on the count.
                if (bad != fx.Int32(0)) & (block_n == fx.Int32(0)):
                    comm_ops.atomic_add_agent(
                        fx.Int64(idx_send) + fx.Int64(4), fx.Int32(1)
                    )
            else:
                orow = in_tile.select(
                    fx.Int32(global_typed_ptr(out_row, T.i32)[grow]), fx.Int32(-1)
                )
                packed = fx.Int32(global_typed_ptr(stids, T.i32)[sm_idx])
                weight = fx.Float32(global_typed_ptr(sweights, T.f32)[sm_idx])
            if tid < fx.Int32(BLOCK_M):
                lds_typed_ptr(orow_lds, T.i32)[row] = orow
                lds_typed_ptr(src_lds, T.i32)[row] = packed
                lds_typed_ptr(wts_lds, T.f32)[row] = weight
            if const_expr(RM):
                m_arena, m_ctr, m_pend = mrg_ptrs()
                unit_a, fm_a = mrg_unit(packed)
                anc_a = in_tile & (fm_a >= fx.Int32(4)) & (orow != fx.Int32(-1))
                ca = m_ctr + fx.Int64(unit_a * fx.Int32(NB) + block_n) * fx.Int64(8)
                if const_expr(not B16):
                    # fp8 rows: the row's bf16 place in the merge arena (A_BYTES: none) for mrg_pre, in E_scale
                    # (free until the quant)
                    if tid < fx.Int32(BLOCK_M):
                        _st_lds_i32(
                            scale_lds,
                            row,
                            (orow == fx.Int32(MERGE_ROW)).select(
                                (unit_a * fx.Int32(RM - 1) + fm_a - fx.Int32(1))
                                * fx.Int32(2 * N),
                                anc_a.select(
                                    fx.Int32(M_BYTES) + unit_a * fx.Int32(2 * N),
                                    fx.Int32(A_BYTES),
                                ),
                            ),
                        )
            if const_expr(plan_free):
                if g_lane:
                    _spin_ge_from(done_a, done_v, consumed)
            lds_barrier()
            if const_expr(RM and not B16):
                # fp8 rows: every member's bf16 row to the arenas (fragment order) before the quant
                mrg_pre(half0, 0, block_n, wave_m, wave_n, lane_id, mfma_idx)
                if const_expr(not half0_only):
                    if n_valid > fx.Int32(LDS_BLOCK_M):
                        mrg_pre(half1, 1, block_n, wave_m, wave_n, lane_id, mfma_idx)
                lds_barrier()  # E_scale read before the quant
            epi_stamp(1)

            send = create_buffer_resource_from_addr(
                fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(send_base).ir_value())),
                num_records_bytes=send_nbytes,
            )
            orow_p = lds_typed_ptr(orow_lds, T.i32)
            if const_expr(EPI_RPS == 2):
                half = lane_id // fx.Int32(32)
                col = (lane_id % fx.Int32(32)) * fx.Int32(8)
                row_lead = (lane_id % fx.Int32(32)) == fx.Int32(0)
                sc_col = None
            else:
                # MM_G2_SHAPE (512 columns): a store is one row; lanes 0 / 1 store its 16 e8m0 bytes
                half = fx.Int32(0)
                col = lane_id * fx.Int32(8)
                row_lead = lane_id < fx.Int32(EPI_SC // 8)
                sc_col = row_lead.select(col, fx.Int32(0))

            def epi_half(h_m):
                if const_expr(h_m > 0):
                    lds_barrier()
                frags = half1 if h_m else half0
                epi_quant_half(
                    frags[0],
                    frags[1],
                    h_m=h_m,
                    wave_m=wave_m,
                    wave_n=wave_n,
                    lane_id=lane_id,
                    mfma_idx=mfma_idx,
                    n_tiles_a=N_TILES_A,
                    wts_lds=wts_lds,
                    stage_lds=stage_lds,
                    scale_lds=scale_lds,
                    **(
                        {}
                        if const_expr(BLOCK_N == 256)
                        else dict(n_tiles_b=N_TILES_B, rh=EPI_RH)
                    ),
                    **(dict(lr=True) if const_expr(G2_EPI_LR) else {}),
                )
                lds_barrier()
                epi_stamp(2 + 2 * h_m)
                # Each wave copies 16 rows of the half, two per store (lanes 0-31 / 32-63); 128x512: 8 rows, one a store
                for it in range_constexpr(EPI_STORES):
                    if const_expr(EPI_RPS == 2):
                        r = wave_id * fx.Int32(16) + fx.Int32(2 * it) + half
                    else:
                        r = wave_id * fx.Int32(EPI_WAVE_ROWS) + fx.Int32(it)
                    o = fx.Int32(orow_p[fx.Int32(h_m * EPI_RH) + r])
                    payload = Vec(
                        lds_vec_load(
                            stage_lds,
                            r * BLOCK_N + col,
                            Vec.make_type(2, fx.Int32),
                            fx.Int32,
                            align=8,
                        )
                    )
                    scales = Vec(
                        lds_vec_load(
                            scale_lds,
                            (
                                r * EPI_SC
                                if const_expr(sc_col is None)
                                else r * EPI_SC + sc_col
                            ),
                            Vec.make_type(2, fx.Int32),
                            fx.Int32,
                            align=8,
                        )
                    )
                    s_pair(
                        o,
                        it,
                        h_m,
                        wave_id,
                        half,
                        payload,
                        scales,
                        row_lead,
                        col,
                        block_n,
                        send,
                        sc_col,
                    )
                epi_stamp(3 + 2 * h_m)

            def b16_half(h_m):
                frags = half1 if h_m else half0
                for h_n in range_constexpr(2):
                    if const_expr(h_m > 0 or h_n > 0):
                        lds_barrier()
                    b16_stage(
                        frags[h_n],
                        h_m,
                        wave_m,
                        wave_n,
                        lane_id,
                        mfma_idx,
                        wts_lds,
                        stage_lds,
                    )
                    lds_barrier()
                    if const_expr(h_n == 0):
                        epi_stamp(2 + 2 * h_m)
                    b16_out(
                        h_m,
                        h_n,
                        wave_id,
                        lane_id,
                        block_n,
                        send,
                        stage_lds,
                        m_arena if const_expr(RM) else None,
                    )
                epi_stamp(3 + 2 * h_m)

            if const_expr(B16):
                b16_half(0)
                if const_expr(half0_only):
                    epi_stamp(4)
                    epi_stamp(5)
                elif const_expr(PAD_SKIP):
                    if n_valid > fx.Int32(LDS_BLOCK_M):
                        b16_half(1)
                    else:
                        epi_stamp(4)
                        epi_stamp(5)
                else:
                    b16_half(1)
            else:
                epi_half(0)
                if const_expr(
                    half0_only
                ):  # MM_G2_HK: the item has no valid row in its second half
                    epi_stamp(4)
                    epi_stamp(5)
                elif const_expr(PAD_SKIP):
                    # F8 ``pad_skip``: a tile with no valid row in its second half (n_valid <= 128) skips that half
                    if n_valid > fx.Int32(LDS_BLOCK_M):
                        epi_half(1)
                    else:
                        epi_stamp(4)
                        epi_stamp(5)
                else:
                    epi_half(1)
            if const_expr(RM):
                publish(
                    row_base,
                    n_valid,
                    block_n,
                    mrg_arrive(
                        row_base,
                        n_valid,
                        block_n,
                        m_arena,
                        m_pend,
                        send,
                        tid,
                        wave_id,
                        lane_id,
                        in_tile,
                        orow,
                        packed,
                        unit_a,
                        fm_a,
                        anc_a,
                        ca,
                    ),
                )
            else:
                publish(row_base, n_valid, block_n)

        def b16_stage(
            frags, h_m, wave_m, wave_n, lane_id, mfma_idx, wts_lds, stage_lds
        ):
            """b16_rows: one N-half of a half, weighted in f32 and rounded once to bf16, into the stage (rows of
            BLOCK_N bytes; a row's 32-byte units XOR-swizzled by (row // 4) % 4, the lane's 16-row group).
            """
            sp = lds_typed_ptr(stage_lds, T.bf16, align=2)
            g = lane_id // fx.Int32(16)  # (row // 4) % 4 of every row this lane writes
            r_lane = wave_m * fx.Int32(N_TILES_A * 16) + g * fx.Int32(4)
            w_base = fx.Int32(h_m * EPI_RH) + r_lane
            col = []
            for j in range_constexpr(N_TILES_B):
                ct = wave_n * fx.Int32(N_TILES_B) + fx.Int32(j)
                unit = (ct & fx.Int32(-4)) | ((ct ^ g) & fx.Int32(3))
                col.append(
                    r_lane * fx.Int32(BLOCK_N // 2)
                    + unit * fx.Int32(16)
                    + lane_id % fx.Int32(16)
                )
            for ti in range_constexpr(N_TILES_A):
                wv = Vec(
                    lds_vec_load(
                        wts_lds,
                        (w_base + fx.Int32(ti * 16)) * fx.Int32(4),
                        Vec.make_type(4, fx.Float32),
                        fx.Float32,
                        align=16,
                    )
                )
                for j in range_constexpr(N_TILES_B):
                    bv = (Vec(frags[mfma_idx(ti, j)]) * wv).to(fx.BFloat16)
                    for i in range_constexpr(4):
                        sp[col[j] + fx.Int32((ti * 16 + i) * (BLOCK_N // 2))] = bv[i]

        def b16_out(h_m, h_n, wave_id, lane_id, block_n, send, stage_lds, arena=None):
            """b16_rows: the wave's rows of the staged N-half into S at their plan places (16 B a lane, B16_RPS
            rows a store); rows past the end of S straight to the origin rank. ``arena`` (MM_RET_MERGE): merged-away
            rows to their unit's slot of the merge arena instead."""
            orow_p = lds_typed_ptr(lds_addr(lds.E_orow), T.i32)
            src_p = lds_typed_ptr(lds_addr(lds.E_src), T.i32)
            sub = lane_id // fx.Int32(B16_ROW_LANES)
            c = lane_id % fx.Int32(B16_ROW_LANES)
            col_b = (
                block_n * fx.Int32(2 * BLOCK_N)
                + fx.Int32(h_n * BLOCK_N)
                + c * fx.Int32(16)
            )
            for it in range_constexpr(B16_STORES):
                r = wave_id * fx.Int32(EPI_WAVE_ROWS) + fx.Int32(it * B16_RPS) + sub
                unit = c // fx.Int32(2)
                pu = (unit & fx.Int32(-4)) | (
                    (unit ^ ((r // fx.Int32(4)) % fx.Int32(4))) & fx.Int32(3)
                )
                payload = Vec(
                    lds_vec_load(
                        stage_lds,
                        r * fx.Int32(BLOCK_N)
                        + pu * fx.Int32(32)
                        + (c % fx.Int32(2)) * fx.Int32(16),
                        Vec.make_type(4, fx.Int32),
                        fx.Int32,
                        align=16,
                    )
                )
                o = fx.Int32(orow_p[fx.Int32(h_m * EPI_RH) + r])
                p_off = (o >= fx.Int32(0)).select(
                    o * fx.Int32(row_bytes) + col_b, fx.Int32(send_nbytes)
                )
                buffer_store(
                    payload, send, p_off, cache_modifier=SEND_CM, offset_is_bytes=True
                )
                if const_expr(arena is not None):
                    unit, fm = mrg_unit(fx.Int32(src_p[fx.Int32(h_m * EPI_RH) + r]))
                    buffer_store(
                        payload,
                        create_buffer_resource_from_addr(
                            arena, num_records_bytes=M_BYTES
                        ),
                        (o == fx.Int32(MERGE_ROW)).select(
                            (unit * fx.Int32(RM - 1) + fm - fx.Int32(1))
                            * fx.Int32(2 * N)
                            + col_b,
                            fx.Int32(M_BYTES),
                        ),
                        cache_modifier=SEND_CM,
                        offset_is_bytes=True,
                    )
                for h in range_constexpr(B16_RPS):
                    rh = (
                        fx.Int32(h_m * EPI_RH)
                        + wave_id * fx.Int32(EPI_WAVE_ROWS)
                        + fx.Int32(it * B16_RPS + h)
                    )
                    if fx.Int32(rocdl.readfirstlane(T.i32, orow_p[rh])) == fx.Int32(
                        OUT_ROW_P2P
                    ):
                        b16_direct(
                            fx.Int32(rocdl.readfirstlane(T.i32, src_p[rh])),
                            payload,
                            sub == fx.Int32(h),
                            c,
                            col_b,
                            block_n,
                            h_n,
                        )

        def b16_direct(p, payload, mine, c, col_b, block_n, h_n):
            """b16_rows: ``direct_row`` for a bf16 row's 16-byte chunk (lane chunk ``c``, byte ``col_b`` of the row)."""
            t = p & fx.Int32(0x00FFFFFF)
            s = p.shrui(fx.Int32(24)) & fx.Int32(SMASK)
            dest_pe = t >> fx.Int32(log2_max_tok)
            slot = (t & fx.Int32(max_tok - 1)) * fx.Int32(topk) + s
            peer = fx.Int64(
                rocdl.readfirstlane(
                    T.i64, global_typed_ptr(p2p, T.i64, align=8)[dest_pe]
                )
            )
            w = cco.Window(win)
            if dest_pe != fx.Int32(rank):
                rsrc_counter = create_buffer_resource_from_addr(
                    fx.Int64(w.lsa_ptr(rank, layout.off_counter))
                )
                phase = fx.Int32(
                    buffer_load(rsrc_counter, 0, vec_width=1, dtype=T.i32)
                ) + fx.Int32(1)
                sdma_wait_consumed(w, dest_pe, phase, layout=layout, rank=rank)
            buf = create_buffer_resource_from_addr(peer, num_records_bytes=comb_bytes)
            p_off = mine.select(
                slot * fx.Int32(row_bytes) + col_b, fx.Int32(comb_bytes)
            )
            buffer_store(
                payload, buf, p_off, cache_modifier=SEND_CM, offset_is_bytes=True
            )
            if const_expr(h_n == 0):
                if (block_n == fx.Int32(0)) & mine & (c == fx.Int32(0)):
                    comm_ops.store_i32_global_system_monotonic(
                        fx.Int64(w.lsa_ptr(dest_pe, layout.off_inv))
                        + fx.Int64(slot) * fx.Int64(4),
                        fx.Int32(INV_P2P),
                    )

        def s_pair(
            o,
            it,
            h_m,
            wave_id,
            half,
            payload,
            scales,
            row_lead,
            col,
            block_n,
            send,
            sc_col=None,
        ):
            """The store pair (rows r, r+1 of the wave's 16, lanes 0-31 / 32-63) into S at its plan places;
            rows past the end of S straight to the origin rank (F6's epilogue stores). ``sc_col`` (MM_G2_SHAPE,
            one row per store): the lane's byte offset in the row's e8m0 of this item.
            """
            orow_p = lds_typed_ptr(lds_addr(lds.E_orow), T.i32)
            src_p = lds_typed_ptr(lds_addr(lds.E_src), T.i32)
            base = o * fx.Int32(row_bytes)
            ok = o >= fx.Int32(0)
            p_off = ok.select(
                base + block_n * fx.Int32(BLOCK_N) + col, fx.Int32(send_nbytes)
            )
            buffer_store(
                payload, send, p_off, cache_modifier=SEND_CM, offset_is_bytes=True
            )
            if const_expr(sc_col is None):
                s_off = (ok & row_lead).select(
                    base + fx.Int32(N) + block_n * fx.Int32(8), fx.Int32(send_nbytes)
                )
            else:
                s_off = (ok & row_lead).select(
                    base + fx.Int32(N) + block_n * fx.Int32(EPI_SC) + sc_col,
                    fx.Int32(send_nbytes),
                )
            buffer_store(
                scales, send, s_off, cache_modifier=SEND_CM, offset_is_bytes=True
            )
            # Rows past the end of S go straight to the origin rank.
            for h in range_constexpr(EPI_RPS):
                rh = (
                    wave_id * fx.Int32(EPI_WAVE_ROWS)
                    + fx.Int32(EPI_RPS * it + h)
                    + fx.Int32(h_m * EPI_RH)
                )
                if fx.Int32(rocdl.readfirstlane(T.i32, orow_p[rh])) == fx.Int32(
                    OUT_ROW_P2P
                ):
                    direct_row(
                        fx.Int32(rocdl.readfirstlane(T.i32, src_p[rh])),
                        payload,
                        scales,
                        half == fx.Int32(h),
                        row_lead,
                        col,
                        block_n,
                        sc_col,
                    )

        def direct_row(p, payload, scales, mine, row_lead, col, block_n, sc_col=None):
            """Store one row's 256 (``BLOCK_N``) columns into ``comb_inp[slot]`` of its origin rank, as
            the default Stage2 does, and point that rank's ``inv[slot]`` at it."""
            t = p & fx.Int32(0x00FFFFFF)
            s = p.shrui(fx.Int32(24)) & fx.Int32(SMASK)
            dest_pe = t >> fx.Int32(log2_max_tok)
            slot = (t & fx.Int32(max_tok - 1)) * fx.Int32(topk) + s
            peer = fx.Int64(
                rocdl.readfirstlane(
                    T.i64, global_typed_ptr(p2p, T.i64, align=8)[dest_pe]
                )
            )
            w = cco.Window(win)
            # Like the comm waves: not before the origin rank has read the last call's
            # comb_inp and inv (its combine publishes done[] to this rank).
            if dest_pe != fx.Int32(rank):
                rsrc_counter = create_buffer_resource_from_addr(
                    fx.Int64(w.lsa_ptr(rank, layout.off_counter))
                )
                phase = fx.Int32(
                    buffer_load(rsrc_counter, 0, vec_width=1, dtype=T.i32)
                ) + fx.Int32(1)
                sdma_wait_consumed(w, dest_pe, phase, layout=layout, rank=rank)
            # Written through like S: retired stores are in the peer's memory before the
            # item publishes, with no system-scope release.
            buf = create_buffer_resource_from_addr(peer, num_records_bytes=comb_bytes)
            base = slot * fx.Int32(row_bytes)
            p_off = mine.select(
                base + block_n * fx.Int32(BLOCK_N) + col, fx.Int32(comb_bytes)
            )
            buffer_store(
                payload, buf, p_off, cache_modifier=SEND_CM, offset_is_bytes=True
            )
            if const_expr(sc_col is None):
                s_off = (mine & row_lead).select(
                    base + fx.Int32(N) + block_n * fx.Int32(8), fx.Int32(comb_bytes)
                )
                inv_lead = row_lead
            else:
                s_off = (mine & row_lead).select(
                    base + fx.Int32(N) + block_n * fx.Int32(EPI_SC) + sc_col,
                    fx.Int32(comb_bytes),
                )
                inv_lead = col == fx.Int32(0)  # one lane writes the row's inv entry
            buffer_store(
                scales, buf, s_off, cache_modifier=SEND_CM, offset_is_bytes=True
            )
            if (block_n == fx.Int32(0)) & mine & inv_lead:
                comm_ops.store_i32_global_system_monotonic(
                    fx.Int64(w.lsa_ptr(dest_pe, layout.off_inv))
                    + fx.Int64(slot) * fx.Int64(4),
                    fx.Int32(INV_P2P),
                )

        def cdone_add(row_base, n_valid):
            """Count each sort tile of the item at ``row_base`` once toward its chunk."""
            st0 = row_base // fx.Int32(SBM)
            n_st = n_valid // fx.Int32(SBM)
            for i in range_constexpr(BLOCK_M // SBM):
                if fx.Int32(i) < n_st:
                    comm_ops.atomic_add_agent(
                        fx.Int64(cdone)
                        + fx.Int64((st0 + fx.Int32(i)) // fx.Int32(chunk_tiles))
                        * fx.Int64(CDONE_STRIDE * 4),
                        fx.Int32(1),
                    )

        def publish(row_base, n_valid, block_n=None, defer=None):
            """Every wave's rows have retired (written through); count each sort tile
            of the item once toward its chunk. ``defer`` (MM_RET_MERGE): (anchors of the item other items fold, the
            pending word before the item's add): the last of them or the item counts it.
            """
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            epi_stamp(6)
            if fx.thread_idx.x == fx.Int32(0):
                if const_expr(defer is None):
                    cdone_add(row_base, n_valid)
                else:
                    n_d, old_d = defer
                    if (n_d == fx.Int32(0)) | (old_d == n_d):
                        cdone_add(row_base, n_valid)
            epi_stamp(7)
            if const_expr(
                TRACE_ADDR and tk_box[0] is not None
            ):  # F6 (addendum): the lever-2 ticket's rows
                t = tk_box[0]
                if (fx.Int32(fx.thread_idx.x) == fx.Int32(0)) & (
                    t < fx.Int32(G2_TR_TK_MAX)
                ):
                    _st_i64(
                        fx.Int64(TRACE_ADDR),
                        fx.Int32(G2_TR_TK0) + t * fx.Int32(G2_TR_TK_F) + fx.Int32(4),
                        fx.Int64(row_base),
                    )
                    _st_i64(
                        fx.Int64(TRACE_ADDR),
                        fx.Int32(G2_TR_TK0) + t * fx.Int32(G2_TR_TK_F) + fx.Int32(5),
                        fx.Int64(n_valid),
                    )

        def comm_role():
            """One wave per peer: fill the peer's ``inv`` for the rows I send it, put
            each finished chunk of my run for it, then signal it."""
            lane = fx.thread_idx.x % fx.Int32(64)
            peer = fx.Int32(rocdl.readfirstlane(T.i32, fx.thread_idx.x // fx.Int32(64)))
            is_lane0 = lane == fx.Int32(0)
            queue = fx.Int32(0)  # one SDMA channel per peer
            lay = layout
            if (peer < fx.Int32(npes)) & (peer != fx.Int32(rank)):
                w = cco.Window(win)
                sdma = cco.DevComm(dev_comm).sdma()
                rsrc_counter = create_buffer_resource_from_addr(
                    fx.Int64(w.lsa_ptr(rank, lay.off_counter))
                )
                # Read-only here: the combine advances it after the call.
                phase = fx.Int32(
                    buffer_load(rsrc_counter, 0, vec_width=1, dtype=T.i32)
                ) + fx.Int32(1)
                tile_base_buf = ptr_buf_tensor(tile_base, fx.Int32)
                idx_buf = ptr_buf_tensor(idx_send, fx.Int32)
                # Do not overwrite the peer's landing rows or inv before it has read the last call's.
                if is_lane0:
                    sdma_wait_consumed(w, peer, phase, layout=lay, rank=rank)
                # inv entries go out while the GEMM computes its first chunk; they must be
                # visible before any put or signal of mine, hence the vmcnt wait.
                # The plan's exact offsets: rows in my run for peer, the run's base in S,
                # and where it lands in peer's R.
                cursor_buf = ptr_buf_tensor(cursor, fx.Int32)
                cnt = cursor_buf[peer]
                run0 = fx.Int32(
                    rocdl.readfirstlane(T.i32, cursor_buf[fx.Int32(npes) + peer])
                )
                land_run0 = fx.Int32(
                    rocdl.readfirstlane(T.i32, cursor_buf[fx.Int32(2 * npes) + peer])
                )
                inv_peer = fx.Int64(w.lsa_ptr(peer, lay.off_inv))
                land0 = fx.Int32(lay.send_rows) + land_run0
                for base in range(fx.Int32(0), cnt, fx.Int32(64 * PUSH_U)):
                    ok, js, slots = [], [], []
                    for u in range_constexpr(PUSH_U):
                        j = base + fx.Int32(u * 64) + lane
                        in_run = j < cnt
                        ok.append(in_run)
                        js.append(j)
                        slots.append(idx_buf[run0 + in_run.select(j, fx.Int32(0))])
                    for u in range_constexpr(PUSH_U):
                        if ok[u]:
                            comm_ops.store_i32_global_system_monotonic(
                                inv_peer + fx.Int64(slots[u]) * fx.Int64(4),
                                land0 + js[u],
                            )
                rocdl.s_waitcnt(vmcnt=0)

                total_tiles = (
                    global_typed_ptr(num_valid, T.i32)[0] + fx.Int32(SBM - 1)
                ) // fx.Int32(SBM)
                n_chunks = (total_tiles + fx.Int32(chunk_tiles - 1)) // fx.Int32(
                    chunk_tiles
                )
                last = n_chunks - fx.Int32(1)
                for c in range(fx.Int32(0), n_chunks, fx.Int32(1)):
                    ci = fx.Int32(c)
                    t0 = ci * fx.Int32(chunk_tiles)
                    t1 = t0 + fx.Int32(chunk_tiles)
                    t1 = (t1 < total_tiles).select(t1, total_tiles)
                    # Every (sort tile, N-block) of this chunk has stored.
                    if is_lane0:
                        comm_ops.spin_until_ge_i32_agent(
                            fx.Int64(cdone) + fx.Int64(ci) * fx.Int64(CDONE_STRIDE * 4),
                            (t1 - t0) * n_blocks,
                        )
                    comm_ops.fence_agent_acquire()
                    lo = tile_base_buf[t0 * fx.Int32(npes) + peer]
                    hi = tile_base_buf[t1 * fx.Int32(npes) + peer]
                    if (hi > lo) & is_lane0:
                        # The last chunk's put carries the completion signal.
                        if ci == last:
                            sdma_put_run(
                                sdma,
                                win,
                                peer,
                                queue,
                                layout=lay,
                                send_base=run0,
                                land_off=land_run0,
                                lo=lo,
                                hi=hi,
                                cco=cco,
                                remote_signal=True,
                            )
                        else:
                            sdma_put_run(
                                sdma,
                                win,
                                peer,
                                queue,
                                layout=lay,
                                send_base=run0,
                                land_off=land_run0,
                                lo=lo,
                                hi=hi,
                                cco=cco,
                            )
                if is_lane0:
                    t_last = last * fx.Int32(chunk_tiles)
                    t_last = (t_last > fx.Int32(0)).select(t_last, fx.Int32(0))
                    lo_l = tile_base_buf[t_last * fx.Int32(npes) + peer]
                    hi_l = tile_base_buf[total_tiles * fx.Int32(npes) + peer]
                    # A peer whose last chunk was empty (or with no chunks) still needs the signal.
                    if (n_chunks <= fx.Int32(0)) | (hi_l <= lo_l):
                        sdma_signal_peer(
                            sdma, win, peer, queue, layout=lay, rank=rank, cco=cco
                        )
                    publish_flag(w, peer, phase, layout=lay, rank=rank)

        def pf_land_off(p, lane, par):
            """Rows the ranks below me other than ``p`` send ``p`` (where my run lands in its R),
            as the plan's offsets: lane = expert, dst-major loads, one wave sum."""
            # F2: the token owner p published it (with its scount, before its stage1 flag); the stage1
            # layout copied it behind the counts
            bc = global_typed_ptr(out_row, T.i32)
            v = fx.Int32(bc[fx.Int32(npes * experts) + p])
            return fx.Int32(rocdl.readfirstlane(T.i32, v))

        def pf_push(p, lo, hi, pv, st_p, inv_base, value0, sbase_p):
            """inv[slot] = value0 + place for every place in [lo, hi) of my run for ``p``, the
            slot read from the srcmap word of the row at that place (the inverse map).
            """
            lane = fx.Int32(fx.thread_idx.x) % fx.Int32(64)
            for base in range(lo, hi, fx.Int32(64 * PUSH_U)):
                ok, js, gs = [], [], []
                for u in range_constexpr(PUSH_U):
                    j = base + fx.Int32(u * 64) + lane
                    in_run = j < hi
                    jj = in_run.select(j, fx.Int32(0))
                    ok.append(in_run)
                    js.append(jj)
                    gs.append(pf_row_of_place(jj, p, st_p, pv))
                sms = [
                    fx.Int32(global_typed_ptr(trb, T.i32)[g // fx.Int32(SBM)])
                    + g % fx.Int32(SBM)
                    for g in gs
                ]
                words = [fx.Int32(global_typed_ptr(stids, T.i32)[sm]) for sm in sms]
                for u in range_constexpr(PUSH_U):
                    wd = words[u]
                    slot = (wd & fx.Int32(max_tok - 1)) * fx.Int32(topk) + (
                        wd.shrui(fx.Int32(24)) & fx.Int32(SMASK)
                    )
                    if ok[u]:
                        comm_ops.store_i32_global_system_monotonic(
                            inv_base + fx.Int64(slot) * fx.Int64(4), value0 + js[u]
                        )

        def hold(us):
            """U17 control: spin ``us`` microseconds (the 100 MHz clock)."""
            t_h = memrealtime()
            t_n = memrealtime()
            while t_n - t_h < fx.Int64(us * 100):
                rocdl.s_sleep(10)
                t_n = memrealtime()

        def chunk_rec(p, ci, f, v):
            """F6 (trace, lane 0 of peer ``p``'s wave): field ``f`` of chunk ``ci``'s record (every chunk, past the
            workgroups' stamps; chunks from G2_TR_CH_MAX - 1 on share the last record).
            """
            cc = (ci < fx.Int32(G2_TR_CH_MAX)).select(ci, fx.Int32(G2_TR_CH_MAX - 1))
            _st_i64(
                fx.Int64(TRACE_ADDR),
                fx.Int32(G2_TR_CH0)
                + (p * fx.Int32(G2_TR_CH_MAX) + cc) * fx.Int32(G2_TR_CHUNK_F)
                + fx.Int32(f),
                v,
            )

        def tk_rec(t, f, v):
            """F6 (trace, thread 0): field ``f`` of lever-2 ticket ``t``'s record."""
            if (fx.Int32(fx.thread_idx.x) == fx.Int32(0)) & (
                t < fx.Int32(G2_TR_TK_MAX)
            ):
                _st_i64(
                    fx.Int64(TRACE_ADDR),
                    fx.Int32(G2_TR_TK0) + t * fx.Int32(G2_TR_TK_F) + fx.Int32(f),
                    v,
                )

        def land_poll(lane):
            """F6 (trace): when each block of LAND_NB R rows of this call landed. R is poisoned with 0x55 bytes before
            the call; the call's rows are the first n (block 0's [G2_TR_W - 2], written by the host). Wave ``rank`` of
            the comm WG (it has no peer to serve) samples the last dword of each block's last row: LAND_K blocks per
            lane, all loads of a pass issued together (relaxed system scope, so one round trip per pass), the seen
            blocks kept as a bit mask; a block's time goes to [block] of the landing buffer. Until every block has
            changed, or 2 ms."""
            n_exp = fx.Int32(
                global_typed_ptr(fx.Int64(TRACE_ADDR), T.i64, 8)[fx.Int32(G2_TR_W - 2)]
            )
            n_blk = (n_exp + fx.Int32(LAND_NB - 1)) // fx.Int32(LAND_NB)
            r0 = fx.Int64(cco.Window(win).lsa_ptr(rank, layout.off_r)) + fx.Int64(
                row_bytes - 4
            )
            n_last = (n_exp > fx.Int32(0)).select(n_exp - fx.Int32(1), fx.Int32(0))
            addrs = []
            valid = fx.Int64(0)
            for k in range_constexpr(LAND_K):
                b = lane + fx.Int32(64 * k)
                row = b * fx.Int32(LAND_NB) + fx.Int32(LAND_NB - 1)
                row = (row < n_last).select(row, n_last)
                addrs.append(r0 + fx.Int64(row) * fx.Int64(row_bytes))
                valid = valid | (b < n_blk).select(fx.Int64(1 << k), fx.Int64(0))
            t_start = memrealtime()
            t_now = t_start
            seen = fx.Int64(0)
            left = fx.Int32(1)
            while (left > fx.Int32(0)) & (t_now - t_start < fx.Int64(200000)):
                vs = [
                    fx.Int32(comm_ops.load_i32_global_system(addrs[k]))
                    for k in range_constexpr(LAND_K)
                ]
                t_now = memrealtime()
                for k in range_constexpr(LAND_K):
                    new_k = (
                        ((seen >> fx.Int64(k)) & fx.Int64(1) == fx.Int64(0))
                        & ((valid >> fx.Int64(k)) & fx.Int64(1) != fx.Int64(0))
                        & (vs[k] != fx.Int32(0x55555555))
                    )
                    if new_k:
                        _st_i64(fx.Int64(LAND_ADDR), lane + fx.Int32(64 * k), t_now)
                    seen = seen | new_k.select(fx.Int64(1 << k), fx.Int64(0))
                left = _wave_reduce_max_i32(
                    fx.Int32(
                        ((valid & ~seen) != fx.Int64(0)).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    ),
                    lane,
                )

        def comm_role_pf():
            """Plan-free comm workgroup: the plan's offsets, chunk bounds and inverse map in
            closed form from the section table; wave p < npes serves peer p (wave ``rank``
            fills this rank's own inv entries); then the overflow count and the cdone reset.
            """
            tid = fx.Int32(fx.thread_idx.x)
            lane = tid % fx.Int32(64)
            wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
            is_lane0 = lane == fx.Int32(0)
            queue = fx.Int32(0)  # one SDMA channel per peer
            lay = layout
            tab_lds = lds_addr(lds.E_tab)
            ld = (pf_issue2 if WIDE else pf_issue)()
            values, _ = tile_table(tile_end, lane, SBM=SBM, experts=experts, bm=BLOCK_M)
            tile_table_to_lds(values, tab_lds, lane)
            (pf_write2 if WIDE else pf_write)(ld)
            lds_barrier()
            pf_prefix()
            lds_barrier()
            par = ld[6]
            total_tiles = (
                global_typed_ptr(num_valid, T.i32)[0] + fx.Int32(SBM - 1)
            ) // fx.Int32(SBM)
            n_chunks = (total_tiles + fx.Int32(chunk_tiles - 1)) // fx.Int32(
                chunk_tiles
            )
            # Rows past the end of S go through the P2P fallback; count them as the plan did.
            if tid == fx.Int32(0):
                over = fx.Int32(0)
                for q in range_constexpr(npes):
                    _, _, av, _, ns = pf_peer_vals(fx.Int32(q))
                    d = ns - av
                    over = over + (d > fx.Int32(0)).select(d, fx.Int32(0))
                if over > fx.Int32(0):
                    comm_ops.atomic_add_agent(fx.Int64(idx_send), over)
            if wave < fx.Int32(npes):
                p = wave
                pv = pf_peer_vals(p)
                gcol_p, _, avail_p, sbase_p, nsend_p = pv
                cnt_p = (nsend_p < avail_p).select(nsend_p, avail_p)
                land_p = pf_land_off(p, lane, par)
                # Each expert's first place for p (the inverse search), in a main-loop
                # buffer this workgroup never uses, one array per wave.
                st_p = lds_addr(lds.A_lds_cur_0) + wave * fx.Int32(TW * 4)
                enabled, a, b, _ = pf_misc()
                okj = lane < fx.Int32(experts)
                cum_l = pf_ld(
                    fx.Int32(PF_REC)
                    + (okj.select(lane, fx.Int32(0)) * fx.Int32(npes) + p)
                    * fx.Int32(PF_REC_W)
                )
                mem_l = enabled & ((lane == a) | (lane == b))
                _st_lds_i32(
                    st_p,
                    lane,
                    okj.select(
                        cum_l - mem_l.select(gcol_p, fx.Int32(0)), fx.Int32(0x7FFFFFFF)
                    ),
                )
                if const_expr(WIDE):
                    j1 = lane + fx.Int32(64)
                    ok1 = j1 < fx.Int32(experts)
                    cum1 = pf_ld(
                        fx.Int32(PF_REC)
                        + (ok1.select(j1, fx.Int32(0)) * fx.Int32(npes) + p)
                        * fx.Int32(PF_REC_W)
                    )
                    mem1 = enabled & ((j1 == a) | (j1 == b))
                    _st_lds_i32(
                        st_p,
                        j1,
                        ok1.select(
                            cum1 - mem1.select(gcol_p, fx.Int32(0)),
                            fx.Int32(0x7FFFFFFF),
                        ),
                    )
                if p != fx.Int32(rank):
                    w = cco.Window(win)
                    sdma = cco.DevComm(dev_comm).sdma()
                    rsrc_counter = create_buffer_resource_from_addr(
                        fx.Int64(w.lsa_ptr(rank, lay.off_counter))
                    )
                    # Read-only here: the combine advances it after the call.
                    phase = fx.Int32(
                        buffer_load(rsrc_counter, 0, vec_width=1, dtype=T.i32)
                    ) + fx.Int32(1)
                    # Do not overwrite the peer's landing rows or inv before it has read the last call's.
                    if is_lane0:
                        sdma_wait_consumed(w, p, phase, layout=lay, rank=rank)
                    if const_expr(not inv_pipe):
                        # inv entries go out while the GEMM computes its first chunk; they must be
                        # visible before any put or signal of mine, hence the vmcnt wait.
                        pf_push(
                            p,
                            fx.Int32(0),
                            cnt_p,
                            pv,
                            st_p,
                            fx.Int64(w.lsa_ptr(p, lay.off_inv)),
                            fx.Int32(send_rows) + land_p,
                            sbase_p,
                        )
                        rocdl.s_waitcnt(vmcnt=0)
                    else:
                        # The entries go out between the puts instead. The peer reads them only
                        # after my flag and my signal, and every entry is complete before both:
                        # the vmcnt wait before the signal-carrying put (the put also waits
                        # before its doorbell) and the flag's release.
                        inv_p = fx.Int64(w.lsa_ptr(p, lay.off_inv))
                        land0 = fx.Int32(send_rows) + land_p
                        # Chunk 0's entries while the GEMM computes chunk 0.
                        t1_0 = (total_tiles < fx.Int32(chunk_tiles)).select(
                            total_tiles, fx.Int32(chunk_tiles)
                        )
                        pf_push(
                            p,
                            fx.Int32(0),
                            pf_tile_base(t1_0, p, total_tiles, pv),
                            pv,
                            st_p,
                            inv_p,
                            land0,
                            sbase_p,
                        )
                    last = n_chunks - fx.Int32(1)
                    for c in range(fx.Int32(0), n_chunks, fx.Int32(1)):
                        ci = fx.Int32(c)
                        t0 = ci * fx.Int32(chunk_tiles)
                        t1 = t0 + fx.Int32(chunk_tiles)
                        t1 = (t1 < total_tiles).select(t1, total_tiles)
                        # The chunk's bounds come from LDS: ready before its spin ends.
                        lo = pf_tile_base(t0, p, total_tiles, pv)
                        hi = pf_tile_base(t1, p, total_tiles, pv)
                        # Every (sort tile, N-block) of this chunk has stored.
                        if is_lane0:
                            comm_ops.spin_until_ge_i32_agent(
                                fx.Int64(cdone)
                                + fx.Int64(ci) * fx.Int64(CDONE_STRIDE * 4),
                                (t1 - t0) * n_blocks,
                            )
                            if const_expr(
                                TRACE_ADDR
                            ):  # F6: the chunk is complete (every item published)
                                chunk_rec(p, ci, 0, ci)
                                chunk_rec(p, ci, 1, memrealtime())
                                chunk_rec(p, ci, 3, lo)
                                chunk_rec(p, ci, 4, hi)
                                chunk_rec(p, ci, 5, land_p)
                        comm_ops.fence_agent_acquire()
                        if const_expr(HOLD_COMM_US):
                            if ci == last:
                                hold(HOLD_COMM_US)
                        if const_expr(inv_pipe):
                            is_last = ci == last
                            if is_last:
                                # Every inv entry of this call is complete.
                                rocdl.s_waitcnt(vmcnt=0)
                        if (hi > lo) & is_lane0:
                            # The last chunk's put carries the completion signal.
                            if ci == last:
                                sdma_put_run(
                                    sdma,
                                    win,
                                    p,
                                    queue,
                                    layout=lay,
                                    send_base=sbase_p,
                                    land_off=land_p,
                                    lo=lo,
                                    hi=hi,
                                    cco=cco,
                                    remote_signal=True,
                                )
                            else:
                                sdma_put_run(
                                    sdma,
                                    win,
                                    p,
                                    queue,
                                    layout=lay,
                                    send_base=sbase_p,
                                    land_off=land_p,
                                    lo=lo,
                                    hi=hi,
                                    cco=cco,
                                )
                        if const_expr(TRACE_ADDR):  # F6: the put is issued
                            if is_lane0:
                                chunk_rec(p, ci, 2, memrealtime())
                        if const_expr(inv_pipe):
                            # The next chunk's entries while the copy engine moves this one
                            # (none after the last chunk).
                            t2 = t1 + fx.Int32(chunk_tiles)
                            t2 = (t2 < total_tiles).select(t2, total_tiles)
                            pf_push(
                                p,
                                hi,
                                pf_tile_base(t2, p, total_tiles, pv),
                                pv,
                                st_p,
                                inv_p,
                                land0,
                                sbase_p,
                            )
                    if const_expr(inv_pipe):
                        # Before the signal-only put below (no chunk put carried the signal).
                        rocdl.s_waitcnt(vmcnt=0)
                    if is_lane0:
                        t_last = last * fx.Int32(chunk_tiles)
                        t_last = (t_last > fx.Int32(0)).select(t_last, fx.Int32(0))
                        lo_l = pf_tile_base(t_last, p, total_tiles, pv)
                        hi_l = pf_tile_base(total_tiles, p, total_tiles, pv)
                        # A peer whose last chunk was empty (or with no chunks) still needs the signal.
                        if (n_chunks <= fx.Int32(0)) | (hi_l <= lo_l):
                            sdma_signal_peer(
                                sdma, win, p, queue, layout=lay, rank=rank, cco=cco
                            )
                        publish_flag(w, p, phase, layout=lay, rank=rank)
                else:
                    # My own run stays in S; the combine finds its rows through inv (what the
                    # plan wrote). Its last readers ran before this kernel (stream order).
                    pf_push(
                        p,
                        fx.Int32(0),
                        cnt_p,
                        pv,
                        st_p,
                        fx.Int64(send_base) + fx.Int64(rel_inv),
                        sbase_p,
                        sbase_p,
                    )
                    if const_expr(LAND_ADDR):
                        land_poll(lane)
            # Every comm wave has passed every chunk's spin, so every increment of this call
            # has landed: zero this call's counters for the next one (the plan zeroed them at
            # the start of each call; the kernel boundary orders these stores before them).
            fx.barrier()
            for c in range(tid, n_chunks, fx.Int32(512)):
                _st_i32(
                    fx.Int64(cdone), fx.Int32(c) * fx.Int32(CDONE_STRIDE), fx.Int32(0)
                )

        def gemm_role():
            if const_expr(TRACE_ADDR):
                tr0 = fx.Int32(fx.block_idx.x) * fx.Int32(G2_TR_W)
                if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                    _st_i64(fx.Int64(TRACE_ADDR), tr0, memrealtime())
            tab_lds = lds_addr(lds.E_tab)
            lane = fx.thread_idx.x % fx.Int32(64)
            if const_expr(plan_free):
                ld = (pf_issue2 if WIDE else pf_issue)()
            values, n_tiles = tile_table(
                tile_end, lane, SBM=SBM, experts=experts, bm=BLOCK_M
            )
            tile_table_to_lds(values, tab_lds, lane)
            if const_expr(G2_HK == 3):
                (hk_flags2 if WIDE else hk_flags)(values, tab_lds, lane)
            if const_expr(plan_free):
                (pf_write2 if WIDE else pf_write)(ld)
            lds_barrier()
            if const_expr(plan_free):
                pf_prefix()
                lds_barrier()
            if const_expr(TRACE_ADDR):
                if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                    _st_i64(fx.Int64(TRACE_ADDR), tr0 + fx.Int32(1), memrealtime())
            if const_expr(L2_STATE):
                # lever 2: ticket t = (row tile t // n_blocks, column block t % n_blocks); thread 0 claims the next
                # ticket and waits for its row tile, both through LDS
                l2w = fx.Int64(fx.ptrtoint(lds.E_l2.ptr))
                n_items = n_tiles * n_blocks
                if const_expr(
                    TRACE_ADDR
                ):  # F6: the call's GEMM2 items on this rank (block 1's [G2_TR_W - 2])
                    if (fx.Int32(fx.block_idx.x) == fx.Int32(1)) & (
                        fx.Int32(fx.thread_idx.x) == fx.Int32(0)
                    ):
                        _st_i64(
                            fx.Int64(TRACE_ADDR), tr0 + fx.Int32(G2_TR_W - 2), n_items
                        )
                if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                    comm_ops.store_i32_lds(
                        l2w, l2_add(L2_STATE, l2_off_head(L2_BMX), 1)
                    )
                fx.barrier()
                t_ = fx.Int32(comm_ops.load_i32_lds(l2w))
                kk_ = fx.Int32(0)
                while t_ < n_items:
                    fx.barrier()
                    if const_expr(
                        TRACE_ADDR
                    ):  # F6 (addendum): ticket t_'s loop top (before its slot's spin)
                        tk_rec(t_, 0, memrealtime())
                    if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                        if const_expr(L2_NOWAIT):
                            # must-fail control: no wait, row tiles last-first (the first tickets reach row tiles
                            # GEMM1 has not finished)
                            comm_ops.store_i32_lds(
                                l2w + fx.Int64(4),
                                n_tiles - fx.Int32(1) - t_ // n_blocks,
                            )
                        else:
                            # F7: row tile t_ // n_blocks (row order), waited for on its ``done`` word (set by
                            # GEMM1 right after the counter's last add). No bound: giving up would compute on a row
                            # tile GEMM1 has not published (a long stall would return plausible wrong output)
                            v_ = l2_poll(
                                L2_STATE, fx.Int32(l2_off_done(L2_BMX)) + t_ // n_blocks
                            )
                            while v_ < fx.Int32(1):
                                rocdl.s_sleep(1)
                                v_ = l2_poll(
                                    L2_STATE,
                                    fx.Int32(l2_off_done(L2_BMX)) + t_ // n_blocks,
                                )
                            comm_ops.store_i32_lds(l2w + fx.Int64(4), t_ // n_blocks)
                        comm_ops.store_i32_lds(
                            l2w, l2_add(L2_STATE, l2_off_head(L2_BMX), 1)
                        )
                    fx.barrier()
                    bm_ = fx.Int32(comm_ops.load_i32_lds(l2w + fx.Int64(4)))
                    if const_expr(TRACE_ADDR):
                        _box_set(tr_box, kk_)
                        _box_set(tk_box, t_)
                        if (fx.Int32(fx.thread_idx.x) == fx.Int32(0)) & (
                            kk_ < fx.Int32(G2_TR_ITEMS)
                        ):
                            _st_i64(
                                fx.Int64(TRACE_ADDR),
                                tr0 + fx.Int32(2) + kk_ * fx.Int32(2),
                                memrealtime(),
                            )
                        tk_rec(t_, 1, memrealtime())
                        tk_rec(t_, 3, fx.Int64(fx.Int32(fx.block_idx.x)))
                    if const_expr(HOLD_US):  # U17 control: WG 1's second item held
                        if const_expr(HOLD_LAST):
                            # F7: the call's last ticket instead (its rows are the last to land)
                            if t_ == n_items - fx.Int32(1):
                                hold(HOLD_US)
                        else:
                            if (fx.Int32(fx.block_idx.x) == fx.Int32(1)) & (
                                kk_ == fx.Int32(1)
                            ):
                                hold(HOLD_US)
                    if const_expr(G2_HK):
                        run_item(bm_, t_ % n_blocks, tab_lds)
                    else:
                        process_tile(bm_, t_ % n_blocks, tab_lds)
                    if const_expr(TRACE_ADDR):
                        if (fx.Int32(fx.thread_idx.x) == fx.Int32(0)) & (
                            kk_ < fx.Int32(G2_TR_ITEMS)
                        ):
                            _st_i64(
                                fx.Int64(TRACE_ADDR),
                                tr0 + fx.Int32(3) + kk_ * fx.Int32(2),
                                memrealtime(),
                            )
                        tk_rec(t_, 2, memrealtime())
                    kk_ = kk_ + fx.Int32(1)
                    t_ = fx.Int32(comm_ops.load_i32_lds(l2w))
            else:
                for w in range(
                    fx.Int32(fx.block_idx.x) - fx.Int32(1),
                    n_tiles * n_blocks,
                    fx.Int32(gemm_ctas),
                ):
                    fx.barrier()
                    wr = fx.Int32(w)
                    if const_expr(TRACE_ADDR):
                        k_ = (
                            fx.Int32(w) - (fx.Int32(fx.block_idx.x) - fx.Int32(1))
                        ) // fx.Int32(gemm_ctas)
                        _box_set(tr_box, k_)
                        if (fx.Int32(fx.thread_idx.x) == fx.Int32(0)) & (
                            k_ < fx.Int32(G2_TR_ITEMS)
                        ):
                            _st_i64(
                                fx.Int64(TRACE_ADDR),
                                tr0 + fx.Int32(2) + k_ * fx.Int32(2),
                                memrealtime(),
                            )
                    if const_expr(G2_HK):
                        run_item(wr // n_blocks, wr % n_blocks, tab_lds)
                    else:
                        process_tile(wr // n_blocks, wr % n_blocks, tab_lds)
                    if const_expr(TRACE_ADDR):
                        if (fx.Int32(fx.thread_idx.x) == fx.Int32(0)) & (
                            k_ < fx.Int32(G2_TR_ITEMS)
                        ):
                            _st_i64(
                                fx.Int64(TRACE_ADDR),
                                tr0 + fx.Int32(3) + k_ * fx.Int32(2),
                                memrealtime(),
                            )
            if const_expr(TRACE_ADDR):
                if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                    _st_i64(
                        fx.Int64(TRACE_ADDR), tr0 + fx.Int32(G2_TR_W - 1), memrealtime()
                    )

        if fx.Int32(fx.block_idx.x) == fx.Int32(0):
            if const_expr(
                TRACE_ADDR
            ):  # F4: the comm workgroup's role entry / end, at block 0's slots
                if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                    _st_i64(fx.Int64(TRACE_ADDR), fx.Int32(0), memrealtime())
            if const_expr(plan_free):
                comm_role_pf()
            else:
                comm_role()
            if const_expr(TRACE_ADDR):
                if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
                    _st_i64(fx.Int64(TRACE_ADDR), fx.Int32(G2_TR_W - 1), memrealtime())
        else:
            gemm_role()

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B_T: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        tile_end: fx.Int64,
        stids: fx.Int64,
        sweights: fx.Int64,
        trb: fx.Int64,
        p2p: fx.Int64,
        num_valid: fx.Int64,
        out_row: fx.Int64,
        send_base: fx.Int64,
        dev_comm: fx.Int64,
        win: fx.Int64,
        cdone: fx.Int64,
        tile_base: fx.Int64,
        cursor: fx.Int64,
        idx_send: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            A,
            B_T,
            A_scale,
            B_scale,
            c_m,
            tile_end,
            stids,
            sweights,
            trb,
            p2p,
            num_valid,
            out_row,
            send_base,
            dev_comm,
            win,
            cdone,
            tile_base,
            cursor,
            idx_send,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(grid=(grid_ctas, 1, 1), block=(512, 1, 1), stream=stream)

    r = set_slp_vectorize_once_used(launch, False)
    BUILT[id(r)] = dict(
        kernel=kernel, storage=SharedStorage, waves_per_eu=waves_per_eu, grid=grid_ctas
    )
    return r
