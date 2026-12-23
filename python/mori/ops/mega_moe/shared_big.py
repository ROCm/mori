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
"""The shared expert of a big-path call (``MegaMoeOp(shared_inter=...)``), a phase of the one-launch kernel
(``fused``): MXFP8 weights with row-major 1x32 scales (DeepSeek V4's block scales expanded to them); swigluoai
(MiniMax M3) or the clamped SiLU-mul (DeepSeek V4), x and the activation quantized in groups of 32 (V4 Pro: 128).
MiniMax M3's MXFP4 checkpoint (``fp4``): E2M1 weights, x and activation (AITER's per_1x32 FP4 quant), the same tiles
with a 128-byte K step as two 128-K MFMAs an accumulator.

Workgroups 1.. take items by ticket after their GEMM2 phase, before handoff B: first the x quant items (one queue),
then the GEMM1 items from 8 queues, one per XCD (workgroup ``bid`` runs on XCD ``bid % 8``), its own first and the
others in turn after it (gemm1's ``xcd_order``), then the GEMM2 items from 8 such queues: GEMM1 queue ``x`` holds the
column tiles ``c % 8 == x``, GEMM2 queue ``x`` the tiles ``n % 8 == x``, row block major, so an XCD's L2 keeps its
slices of W1 / W2 and the row blocks its items share. Items:

  x quant  32 rows an item, a wave a row (``make_shared_xquant``), written through.
  GEMM1    SH_BM rows x 128 activation columns c: x times W1's gate rows ``128 c ..`` and up rows
           ``inter + 128 c ..`` (one SH_BM x 256 tile, B in two halves), then gate / up rounded to BF16 -> the
           activation (BF16) -> MXFP8, written through.
  GEMM2    SH_BM rows x 256 hidden columns: the activation times W2 -> BF16 rows into the call's output.

A GEMM1 item waits for its row block's quant items, a GEMM2 item for the block's GEMM1 items: per row block a
counter (thread 0 adds after every wave's stores retired; thread 0 of the waiting item spins on it with system-scope
loads; the lines are first read after it is complete, so no acquire). Every wait ends: quant items wait for nothing and
are taken first, GEMM1 items wait only for them, and a workgroup takes GEMM2 items only once it found every GEMM1
queue empty. While its queue has more than _PFQ / _PFX tickets left, an item takes the next one under its first loads;
near the end the workgroup takes one after the item, so the last items go to idle workgroups. The combine (after
handoff B) adds the routed sum to them: ``bf16(f32(routed) + f32(shared))``.

The GEMMs accumulate K ascending from zero in the 16x16x128 scaled MFMA (gemm_ar's 8-wave mxfp8 tile, its scales
staged through LDS), the activation and its quant are the small path's (``_swiglu_oai_bf16`` / ``_silu_mul_bf16``
with FP32 denormals flushed, ``_group_code``, ``_quant_words``): the framework's dense path (x quant -> MXFP8 GEMM ->
activation and quant -> MXFP8 GEMM) where its GEMMs are unsplit.

Per workgroup the kernel stores the call's x and token count at its entry (``entry``) and its output and shared
weights where the stage1 phase ends (``stash``, next to the GEMM2 table's loads), so the phase reads them back without
keeping kernel arguments live through GEMM1 and GEMM2. A rank launched with W1 = 0 has no rows in the phase: its output
holds the dense shared expert already (the op's ``shared_dense`` rows) and the combine adds to it.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects.fly_rocdl import TargetAddressSpace
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..gemm_ar._gemm_a8w8_8wave import (
    G2SLoader,
    Mfma16x16x128,
    S2RLoader,
    compute_global_swizzle,
    read_done_barrier,
    wait_barrier,
)
from ..gemm_ar._mxfp8_scale_lds import Mxfp8ScaleLds
from ._vendor import comm_ops
from ._vendor.kernels_common import set_slp_vectorize_once_used
from ._vendor.mxfp4_gemm_common import global_typed_ptr, lds_typed_ptr, lds_vec_load
from ._vendor.small.shared_expert import (
    _FP32_DENORM_KEPT,
    QUANT_GROUPS,
    _group_code,
    _pinned,
    _quant_words,
    _set_fp32_denormals,
    _silu_mul_bf16,
    _store_quant,
    _swiglu_oai_bf16,
    make_shared_xquant,
)
from ._vendor.tensor_shim import buf_copy_store, ptr_buf_tensor
from .gemm2 import opaque_i32
from .lever2 import WT_CM

#: in the kernel name (``fused``): bump when this module or a helper it calls changes
SH_VER = 12
#: rows of a GEMM item, of an x-quant item; activation columns of a GEMM1 item, hidden columns of a GEMM2 item
SH_BM, SH_QR, SH_N1, SH_N2 = 128, 32, 128, 256
#: rows of an A half, 16-row MFMA tiles of a wave in it
_HALF, _NTA = SH_BM // 2, SH_BM // 64
#: state (int32): [quant ticket, GEMM1 queues' tickets, GEMM2 queues' tickets | pad][quant items done per row
#: block][GEMM1 items done per row block]
_W0, _NX = 32, 8
#: an item prefetches its queue's next ticket while more than this many are left (the quant queue: every workgroup
#: takes from it; an XCD queue: about twice its XCD's workgroups)
_PFQ, _PFX = 256, 64
#: ctx (int64) per workgroup: x, tokens, out, w1, w1_scale, w2, w2_scale
CTX_W = 8


def sh_blocks(max_tok):
    return -(-int(max_tok) // SH_BM)


def sh_state_words(max_tok):
    return _W0 + 2 * sh_blocks(max_tok)


def sh_rows(max_tok):
    """Rows of the phase's buffers: whole row blocks (a tile's loads past the call's rows stay inside)."""
    return sh_blocks(max_tok) * SH_BM


def _f8_buf(addr, nbytes):
    """An fp8 buffer view of a raw address, ``nbytes`` readable (the rest reads as zero)."""
    t = ptr_buf_tensor(addr, fx.Int8, num_records_bytes=nbytes)
    it = fx.get_iter(t)
    ty = fx.PointerType.get(
        elem_ty=fx.Float8E4M3FN.ir_type,
        address_space=TargetAddressSpace.BufferDesc,
        alignment=fx.PointerType(it.type).alignment,
    )
    return fx.logical_divide(
        fx.Tensor(fx.make_view(fx.recast_iter(ty, it), fx.get_layout(t))),
        fx.make_layout(1, 1),
    )


def _u32(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))


def _u64(v):
    v = fx.Int64(v)
    lo = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v & fx.Int64(0xFFFFFFFF))))
    hi = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v >> fx.Int64(32))))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


class _ScaleLds(Mxfp8ScaleLds):
    """``Mxfp8ScaleLds`` on raw addresses: A's rows from ``a_row0`` (``a_bytes`` readable, the rest zero), B's as
    two runs of 128 rows from ``b_first`` (its 1x32 scales row-major, one row per weight row).
    """

    def __init__(
        self,
        a_scale,
        a_bytes,
        b_scale,
        b_bytes,
        K,
        a_row0,
        b_first,
        lane,
        wave_id,
        a_row,
        b_row,
        lds,
    ):
        row_bytes = K // 32
        self.n_tiles_a, self.n_tiles_b = _NTA, 2
        self.wave_id = wave_id
        self.lds = lds
        self.atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS32b(), 32)
        self.lds_ptr_t = fx.PointerType.get(fx.Float8E4M3FN.ir_type, 2, 512)
        self.srcs = []
        for arg, nbytes, firsts in (
            (a_scale, a_bytes, (a_row0, a_row0 + 128)),
            (b_scale, b_bytes, b_first),
        ):
            src = _f8_buf(arg, nbytes)
            offs = []
            for step in range_constexpr(2):
                word = wave_id * 64 + lane
                offs.append((firsts[step] + word // 4) * row_bytes + (word % 4) * 4)
            self.srcs.append((src, offs))
        lane_off = (lane % 16) * 16 + lane // 16
        self.bases = [
            fx.add_offset(lds.ptr, fx.make_int_tuple(a_row * 16 + lane_off)),
            fx.add_offset(
                lds.ptr, fx.make_int_tuple(self.ROWS * 16 + b_row * 16 + lane_off)
            ),
        ]

    def dma(self, chunk, slot):
        """``Mxfp8ScaleLds.dma`` with the slot given (``chunk`` may be a runtime value)."""
        base_i32 = fx.Int32(fx.ptrtoint(self.lds.ptr))
        for op in range_constexpr(2):
            src, offs = self.srcs[op]
            for step in range_constexpr(2):
                dst_off = (
                    slot * self.BYTES
                    + op * self.ROWS * 16
                    + step * 2048
                    + self.wave_id * 256
                )
                dst = fx.make_view(
                    fx.inttoptr(self.lds_ptr_t, base_i32 + fx.Int32(dst_off)),
                    fx.make_layout(1, 1),
                )
                fx.copy(
                    self.atom,
                    fx.slice(
                        src,
                        (None, fx.Int32(offs[step]) + fx.Int32(chunk) * fx.Int32(16)),
                    ),
                    dst,
                )


def _half_frag(v, h):
    """Words ``4 h .. 4 h + 3`` of an S2R fragment as an MFMA operand."""
    frag = fx.make_rmem_tensor(4, fx.Int32)
    w = Vec(v)
    frag.store(Vec.from_elements([w[4 * h + i] for i in range_constexpr(4)], fx.Int32))
    return frag


class _Mfma4(Mfma16x16x128):
    """``Mfma16x16x128`` on E2M1 operands: a lane's 32 bytes of a 128-byte K step (256 values) are two 128-K MFMAs,
    its first four words K [0, 128) of the step; every accumulator takes the first half before the second (K
    ascending). ``scale_a`` / ``scale_b``: per tile a (first half's, second half's) pair.
    """

    def __init__(self, n_tiles_a, n_tiles_b):
        super().__init__(n_tiles_a, n_tiles_b)
        self.atom = fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(
                16, 16, 128, fx.Float4E2M1FN, fx.Float4E2M1FN, opsel_a=0, opsel_b=0
            )
        )

    def call(self, a, b, c, *, set_prio=True, scale_a=None, scale_b=None):
        cf = [self._make_accum_frag(v) for v in c]
        if const_expr(set_prio):
            rocdl.s_setprio(1)
        for h in range_constexpr(2):
            af = [_half_frag(v, h) for v in a]
            bf = [_half_frag(v, h) for v in b]
            for i in range_constexpr(self.n_tiles_a):
                for j in range_constexpr(self.n_tiles_b):
                    f = cf[self.idx(i, j)]
                    fx.gemm(
                        self.atom,
                        f,
                        af[i],
                        bf[j],
                        f,
                        scale_a=scale_a[i][h],
                        scale_b=scale_b[j][h],
                    )
        if const_expr(set_prio):
            rocdl.s_setprio(0)
            rocdl.s_barrier()
        return [f.load().ir_value() for f in cf]


def _scales(msk, ks, fp4):
    """K step ``ks``'s scale operands (sa0, sa1, sb0, sb1); FP4: per tile a pair, the step's two 128-K halves."""
    if not fp4:
        return msk.step(None, None, ks, _HALF, 128)
    lo = msk.step(None, None, 2 * ks, _HALF, 128)
    hi = msk.step(None, None, 2 * ks + 1, _HALF, 128)
    return tuple(list(zip(a, b)) for a, b in zip(lo, hi))


def _lane():
    tid = opaque_i32(fx.thread_idx.x)
    wave = tid // fx.Int32(64)
    return tid, tid % fx.Int32(64), wave, wave // fx.Int32(4), wave % fx.Int32(4)


@comm_ops.traced
def _to_lds(wl, v):
    if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
        fx.ptr_store(fx.Int32(v), lds_typed_ptr(wl, T.i32))


@comm_ops.traced
def _tile(lds, a_div, b_div, msk, a0, a1, b0, b1, K, wl, nxt, fp4=False):
    """One SH_BM x 256 tile, K ascending from zero: gemm_ar's 8-wave mxfp8_raw pipeline (B (16, 16)-preshuffled),
    its steady steps rolled two scale chunks at a time. ``K``: bytes of a row; ``a0`` / ``a1`` / ``b0`` / ``b1``: byte
    offsets of the A and B halves' first rows; ``fp4``: E2M1 operands, a 128-byte step two MFMAs an accumulator (a
    staged scale chunk two steps). ``nxt`` (thread 0's next ticket) goes to LDS ``wl`` after the prologue's first
    wait. Returns (c00, c01, c10, c11), every wave past its last LDS read."""
    F8 = fx.Float8E4M3FN.ir_type
    BK, BKS, NA, NB = 128, 2048, _HALF // 64, 2
    KI = K // BK
    # K steps a staged scale chunk; steady steps a rolled iteration (LDS and scale slots back in place)
    SPC = Mxfp8ScaleLds.CHUNK // (2 if fp4 else 1)
    PER = 2 * SPC
    NCH = -(-KI // SPC)
    NIT = (KI - 2) // PER
    assert NIT >= 1
    _, lane_id, wave_id, wave_m, wave_n = _lane()
    mfma = _Mfma4(_NTA, 2) if fp4 else Mfma16x16x128(_NTA, 2)
    NACC = _NTA * 2
    a_g2s = G2SLoader(
        a_div,
        compute_global_swizzle(lane_id, wave_id, K, 2, preshuffled=False),
        NA,
        F8,
        wave_id,
    )
    b_g2s = G2SLoader(
        b_div,
        compute_global_swizzle(lane_id, wave_id, K, 2, preshuffled=True),
        NB,
        F8,
        wave_id,
    )
    a_s2r = S2RLoader(wave_m, _NTA)
    a_s2r.lane_id = lane_id
    b_s2r = S2RLoader(wave_n, 2)
    b_s2r.lane_id = lane_id

    def kstep(k, kk, accs, bufs, dma):
        # one steady step: ``k`` for the loads, ``kk`` (k mod PER, or k) for the scale slot; ``dma``: (chunk, slot)
        c00, c01, c10, c11 = accs
        a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1 = bufs
        sa0, sa1, sb0, sb1 = _scales(msk, kk, fp4)
        b0f = b_s2r.load(b_cur0, preshuffled=True)
        a0f = a_s2r.load(a_cur0)
        a_g2s.load(a_next1, a1 + (k + 1) * BK)
        read_done_barrier()
        if const_expr(dma is not None):
            msk.dma(dma[0], dma[1])
        c00 = mfma.call(a0f, b0f, c00, scale_a=sa0, scale_b=sb0)
        b1f = b_s2r.load(b_cur1, preshuffled=True)
        b_g2s.load(b_cur0, b0 + (k + 2) * BKS)
        rocdl.s_barrier()
        c01 = mfma.call(a0f, b1f, c01, scale_a=sa0, scale_b=sb1)
        a1f = a_s2r.load(a_cur1)
        a_g2s.load(a_cur0, a0 + (k + 2) * BK)
        rocdl.s_barrier()
        c10 = mfma.call(a1f, b0f, c10, scale_a=sa1, scale_b=sb0)
        b_g2s.load(b_cur1, b1 + (k + 2) * BKS)
        wait_barrier(min(2 * NA + NB, NA + 2 * NB))
        c11 = mfma.call(a1f, b1f, c11, scale_a=sa1, scale_b=sb1)
        return (c00, c01, c10, c11), (
            a_next0,
            a_next1,
            a_cur0,
            a_cur1,
            b_next0,
            b_next1,
            b_cur0,
            b_cur1,
        )

    bufs = (
        lds.A_lds_cur_0,
        lds.A_lds_cur_1,
        lds.A_lds_next_0,
        lds.A_lds_next_1,
        lds.B_lds_cur_0,
        lds.B_lds_cur_1,
        lds.B_lds_next_0,
        lds.B_lds_next_1,
    )
    a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1 = bufs
    # chunk 1 goes out in the first rolled step
    msk.dma(0, 0)
    b_g2s.load(b_cur0, b0)
    a_g2s.load(a_cur0, a0)
    b_g2s.load(b_cur1, b1)
    a_g2s.load(a_cur1, a1)
    if wave_m == fx.Int32(1):
        rocdl.s_barrier()
    wait_barrier(NA + NB)
    _to_lds(wl, nxt)
    b_g2s.load(b_next0, b0 + BKS)
    a_g2s.load(a_next0, a0 + BK)
    b_g2s.load(b_next1, b1 + BKS)
    wait_barrier(NA + 2 * NB)

    init = [mfma.zero_value for _ in range_constexpr(4 * NACC)]
    # an opaque trip count keeps the loop rolled
    for it, state in range(0, _u32(opaque_i32(fx.Int32(NIT))), 1, init=init):
        k0 = fx.Int32(it) * fx.Int32(PER)
        cs = [Vec(v) for v in state]
        accs = (
            cs[0:NACC],
            cs[NACC : 2 * NACC],
            cs[2 * NACC : 3 * NACC],
            cs[3 * NACC :],
        )
        lb = bufs
        for j in range_constexpr(PER):
            dma = None
            if const_expr(j % SPC == 0):
                dma = (
                    fx.Int32(it) * fx.Int32(2) + fx.Int32(j // SPC + 1),
                    (j // SPC + 1) % 2,
                )
            accs, lb = kstep(k0 + fx.Int32(j), j, accs, lb, dma)
        state = yield list(accs[0]) + list(accs[1]) + list(accs[2]) + list(accs[3])
    cs = [Vec(v) for v in state]
    accs = (cs[0:NACC], cs[NACC : 2 * NACC], cs[2 * NACC : 3 * NACC], cs[3 * NACC :])
    for k in range_constexpr(NIT * PER, KI - 2):
        dma = None
        if const_expr(k % SPC == 0 and k // SPC + 1 < NCH):
            dma = (k // SPC + 1, (k // SPC + 1) % 2)
        accs, bufs = kstep(k, k, accs, bufs, dma)
    c00, c01, c10, c11 = accs
    a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1 = bufs

    sa0, sa1, sb0, sb1 = _scales(msk, KI - 2, fp4)
    b0f = b_s2r.load(b_cur0, preshuffled=True)
    a0f = a_s2r.load(a_cur0)
    wait_barrier(0)
    c00 = mfma.call(a0f, b0f, c00, scale_a=sa0, scale_b=sb0)
    b1f = b_s2r.load(b_cur1, preshuffled=True)
    rocdl.s_barrier()
    c01 = mfma.call(a0f, b1f, c01, scale_a=sa0, scale_b=sb1)
    a1f = a_s2r.load(a_cur1)
    a_g2s.load(a_next1, a1 + (KI - 1) * BK)
    rocdl.s_barrier()
    c10 = mfma.call(a1f, b0f, c10, scale_a=sa1, scale_b=sb0)
    b0f = b_s2r.load(b_next0, preshuffled=True)
    rocdl.s_barrier()
    c11 = mfma.call(a1f, b1f, c11, scale_a=sa1, scale_b=sb1)
    a_cur0, a_next0 = a_next0, a_cur0
    a_cur1, a_next1 = a_next1, a_cur1
    b_cur0, b_next0 = b_next0, b_cur0
    b_cur1, b_next1 = b_next1, b_cur1

    sa0, sa1, sb0, sb1 = _scales(msk, KI - 1, fp4)
    a0f = a_s2r.load(a_cur0)
    wait_barrier(0)
    c00 = mfma.call(a0f, b0f, c00, scale_a=sa0, scale_b=sb0)
    b1f = b_s2r.load(b_cur1, preshuffled=True)
    rocdl.s_barrier()
    c01 = mfma.call(a0f, b1f, c01, scale_a=sa0, scale_b=sb1)
    a1f = a_s2r.load(a_cur1)
    rocdl.s_barrier()
    rocdl.s_setprio(1)
    c10 = mfma.call(a1f, b0f, c10, set_prio=False, scale_a=sa1, scale_b=sb0)
    c11 = mfma.call(a1f, b1f, c11, set_prio=False, scale_a=sa1, scale_b=sb1)
    rocdl.s_setprio(0)
    rocdl.s_barrier()
    # close the prologue's half-wave barrier pairing (gemm_ar kernels_fused)
    if wave_m == fx.Int32(0):
        rocdl.s_barrier()
    return c00, c01, c10, c11


def make_shared_phase(
    *,
    hidden,
    inter,
    swiglu_limit,
    swiglu_alpha,
    max_tok,
    state,
    ctx,
    xq,
    xs,
    aq,
    a_s,
    swiglu_beta=1.0,
    act="swigluoai",
    qgroup=32,
    fp4=False,
    plane=False,
):
    """The phase for one instance: ``state`` (``sh_state_words`` int32, zero between calls), ``ctx`` (``CTX_W``
    int64 a workgroup), ``xq`` / ``xs`` / ``aq`` / ``a_s`` (``sh_rows`` rows of x's and the activation's MXFP8 and
    their row-major E8M0 scales): device addresses. ``act``: "swigluoai" or "silu" (clamped at ``swiglu_limit``);
    ``qgroup``: the x / activation quant group (32, or 128 in four equal 1x32 scale bytes); ``fp4``: MXFP4 weights,
    x and activation (AITER's per_1x32 FP4 quant, group 32). ``plane``: rows, x and output of the caller's choice
    (``enter`` at the kernel's entry), nothing in the call's output. Returns ``storage`` (the
    phase's LDS struct), ``entry(bid, x, tokens)`` (thread 0, at the kernel's entry), ``stash(bid, out, w)``
    (thread 0, after the stage1 phase; ``w``: the call's w1, w1_scale, w2, w2_scale), ``run(lds, bid)`` (a workgroup
    >= 1, after its GEMM2 phase) and ``words`` (the state to zero after handoff B)."""
    H, NI = int(hidden), int(inter)
    assert H % 512 == 0 and H % SH_N2 == 0 and NI % SH_N1 == 0 and SH_BM % SH_QR == 0
    assert NI // SH_N1 >= _NX and H // SH_N2 >= _NX  # every XCD queue has column tiles
    assert (
        act in ("swigluoai", "silu") and qgroup in QUANT_GROUPS and SH_N1 % qgroup == 0
    )
    SILU, QG, FP4 = act == "silu", int(qgroup), bool(fp4)
    assert not FP4 or QG == 32
    NC1, NC2 = NI // SH_N1, H // SH_N2
    # bytes of an x row, of an activation row
    HB, IB = (H // 2, NI // 2) if FP4 else (H, NI)
    STATE, CTX, XQ, XS, AQ, AS = (int(v) for v in (state, ctx, xq, xs, aq, a_s))
    LIM, ALPHA, BETA = float(swiglu_limit), float(swiglu_alpha), float(swiglu_beta)
    xrow = make_shared_xquant(model_dim=H, out_cm=WT_CM, group=QG, fp4=FP4)
    A_LDS = 128 * 128
    BMX = sh_blocks(max_tok)

    @fx.struct
    class ShStorage:
        # first, so the scale reads' constant offsets fit the ds_read offset field
        S_lds: fx.Array[fx.Float8E4M3FN, 2 * Mxfp8ScaleLds.BYTES, 16]
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, A_LDS, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, A_LDS, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, A_LDS, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, A_LDS, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, A_LDS, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, A_LDS, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, A_LDS, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, A_LDS, 16]
        W_lds: fx.Array[fx.Int32, 4, 16]

    def _st64(idx, v):
        global_typed_ptr(fx.Int64(CTX), T.i64, align=8)[idx] = fx.Int64(v)

    def _stash(bid, k0, vals):
        b8 = fx.Int32(bid) * fx.Int32(CTX_W)
        for k, v in enumerate(vals):
            _st64(b8 + fx.Int32(k0 + k), fx.Int64(v))

    def entry(bid, x, tokens):
        _stash(bid, 0, (fx.Int64(x), fx.Int64(fx.Int32(tokens))))

    @comm_ops.traced
    def stash(bid, out, w):
        _stash(bid, 2, (fx.Int64(out), *w))
        # no shared weights (0): this rank's rows skip the phase
        if fx.Int64(w[0]) == fx.Int64(0):
            _st64(fx.Int32(bid) * fx.Int32(CTX_W) + fx.Int32(1), fx.Int64(0))

    def enter(bid, x_rows, out, w1, s1, w2, s2):
        """``plane``: every word of the phase (thread 0): ``x_rows`` = x | rows << 48, ``out`` bf16 rows."""
        rows = (fx.Int64(x_rows) >> fx.Int64(48)) & fx.Int64(0xFFFF)
        _stash(
            bid,
            0,
            (fx.Int64(x_rows) & fx.Int64((1 << 48) - 1), rows, out, w1, s1, w2, s2),
        )

    def _ctx(bid, k):
        return _u64(
            global_typed_ptr(fx.Int64(CTX), T.i64, align=8)[
                fx.Int32(bid) * fx.Int32(CTX_W) + fx.Int32(k)
            ]
        )

    def _tokens(bid):
        return fx.Int32(_ctx(bid, 1))

    def _w(bid, k):
        return _ctx(bid, 3 + k)

    def _cnt(word):
        return fx.Int64(STATE) + fx.Int64(word) * fx.Int64(4)

    @comm_ops.traced
    def _publish(word):
        # every wave's stores (written through) retired, then one add
        rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            comm_ops.atomic_add_agent(_cnt(word), fx.Int32(1))

    @comm_ops.traced
    def _wait(word, need):
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            comm_ops.spin_until_ge_i32_system(_cnt(word), need)
        fx.barrier()

    @comm_ops.traced
    def _next(word):
        # thread 0 takes the queue's next ticket (opaque address: no atomic optimizer)
        nxt_ = fx.Int32(0)
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            nxt_ = fx.Int32(
                comm_ops.atomic_add_agent(
                    fx.Int64(STATE)
                    + fx.Int64(opaque_i32(fx.Int32(word) * fx.Int32(4))),
                    fx.Int32(1),
                )
            )
        return nxt_

    @comm_ops.traced
    def _prefetch(word, pf):
        # an item's next ticket under its first loads while its queue has plenty left (``pf``); else none (the
        # workgroup takes one after the item, so the last tickets go to idle workgroups)
        nxt_ = fx.Int32(0)
        if pf:
            nxt_ = _next(word)
        return nxt_

    @comm_ops.traced
    def _xq_item(bid, q, wl, pf):
        nxt = _prefetch(0, pf)
        ntok = _tokens(bid)
        x = _ctx(bid, 0)
        _, lane, wave, _, _ = _lane()
        wave = _u32(wave)
        for j in range_constexpr(SH_QR // 8):
            row = q * fx.Int32(SH_QR) + fx.Int32(j * 8) + wave
            if row < ntok:
                xrow(
                    x=x + fx.Int64(row) * fx.Int64(H * 2),
                    xq=fx.Int64(XQ) + fx.Int64(row) * fx.Int64(HB),
                    xs=fx.Int64(XS) + fx.Int64(row) * fx.Int64(H // 32),
                    lane=lane,
                )
        _publish(fx.Int32(_W0) + q // fx.Int32(SH_BM // SH_QR))
        # after the publish's barrier: every wave has read this item's ticket
        _to_lds(wl, nxt)

    def _g1_epilogue(lds, accs, row0, c, ntok):
        """gate / up -> BF16 -> the activation (BF16) into an LDS tile (word (r // 2) * 128 + col: rows 2k, 2k+1),
        then a row pass: a lane 8 columns, a lane quad a 32-column group (a 16-lane row: 128) -> MXFP8, written
        through.
        """
        tid, lane, _, wave_m, wave_n = _lane()
        c00, c01, c10, c11 = accs
        mf = Mfma16x16x128(_NTA, 2)
        base = fx.Int32(fx.ptrtoint(lds.A_lds_cur_0.ptr))
        rnd = {}
        if const_expr(SILU):
            # gate / up rounded in the kernel's float mode, the rest with FP32 denormals flushed (the dense
            # activation kernel's) until the row pass is done
            for h, (g, u) in enumerate(((c00, c01), (c10, c11))):
                for ti in range_constexpr(_NTA):
                    for tj in range_constexpr(2):
                        rnd[(h, ti, tj)] = tuple(
                            _pinned(
                                Vec(v[mf.idx(ti, tj)]).to(fx.BFloat16).bitcast(fx.Int32)
                            )
                            for v in (g, u)
                        )
            _set_fp32_denormals(0)
            rnd = {k: (_pinned(a), _pinned(b)) for k, (a, b) in rnd.items()}
        for h, (g, u) in enumerate(((c00, c01), (c10, c11))):
            for ti in range_constexpr(_NTA):
                r0 = (
                    fx.Int32(h * _HALF + ti * 16)
                    + wave_m * fx.Int32(_NTA * 16)
                    + (lane // fx.Int32(16)) * fx.Int32(4)
                )
                for tj in range_constexpr(2):
                    col = (
                        wave_n * fx.Int32(32) + fx.Int32(tj * 16) + lane % fx.Int32(16)
                    )
                    if const_expr(SILU):
                        gw, uw = rnd[(h, ti, tj)]
                        aw = _silu_mul_bf16([gw[0], gw[1]], [uw[0], uw[1]], LIM)
                    else:
                        gw = Vec(g[mf.idx(ti, tj)]).to(fx.BFloat16).bitcast(fx.Int32)
                        uw = Vec(u[mf.idx(ti, tj)]).to(fx.BFloat16).bitcast(fx.Int32)
                        aw = _swiglu_oai_bf16(
                            [gw[0], gw[1]], [uw[0], uw[1]], LIM, ALPHA, BETA
                        )
                    for p in range_constexpr(2):
                        off = (
                            (r0 // fx.Int32(2) + fx.Int32(p)) * fx.Int32(128) + col
                        ) * fx.Int32(4)
                        fx.ptr_store(
                            fx.Int32(aw[p]), lds_typed_ptr(base, T.i32, byte_offset=off)
                        )
        fx.barrier()
        aq_t = ptr_buf_tensor(
            fx.Int64(AQ),
            fx.Int32,
            unit_elems=1 if FP4 else 2,
            num_records_bytes=ntok * fx.Int32(IB),
        )
        as_t = ptr_buf_tensor(
            fx.Int64(AS), fx.Int8, num_records_bytes=ntok * fx.Int32(NI // 32)
        )
        col0 = (tid % fx.Int32(16)) * fx.Int32(8)
        odd = ((tid // fx.Int32(16)) & fx.Int32(1)) == fx.Int32(1)
        writer = (tid & fx.Int32(3)) == fx.Int32(0)
        gcol = c * fx.Int32(SH_N1) + col0
        for p in range_constexpr(SH_BM // 32):
            r = fx.Int32(p * 32) + tid // fx.Int32(16)
            off = ((r // fx.Int32(2)) * fx.Int32(128) + col0) * fx.Int32(4)
            lo = Vec(lds_vec_load(base, off, T.vec(4, T.i32), fx.Int32, align=16))
            hi = Vec(
                lds_vec_load(
                    base, off + fx.Int32(16), T.vec(4, T.i32), fx.Int32, align=16
                )
            )
            v = [lo[i] for i in range_constexpr(4)] + [
                hi[i] for i in range_constexpr(4)
            ]
            half = [
                odd.select(
                    fx.Int32(w).shrui(fx.Int32(16)), fx.Int32(w) & fx.Int32(0xFFFF)
                )
                for w in v
            ]
            words = [
                half[2 * k] | (half[2 * k + 1] << fx.Int32(16))
                for k in range_constexpr(4)
            ]
            code = _group_code(words, QG, FP4)
            grow = row0 + r
            _store_quant(
                aq_t,
                (grow * fx.Int32(NI) + gcol) // fx.Int32(8),
                _quant_words(words, code, FP4),
                WT_CM,
            )
            sidx = grow * fx.Int32(NI // 32) + gcol // fx.Int32(32)
            buf_copy_store(as_t, writer.select(sidx, fx.Int32(0x7FFFFFF0)), fx.Int8(code), fx.Int8,
                           cache_modifier=WT_CM)  # fmt: skip
        if const_expr(SILU):
            _set_fp32_denormals(_FP32_DENORM_KEPT)

    @comm_ops.traced
    def _g1_item(lds, bid, r, c, wl, word, pf):
        ntok = _tokens(bid)
        row0 = r * fx.Int32(SH_BM)
        left = ntok - row0
        nr = (left < fx.Int32(SH_BM)).select(left, fx.Int32(SH_BM))
        _wait(fx.Int32(_W0) + r, (nr + fx.Int32(SH_QR - 1)) // fx.Int32(SH_QR))
        nxt = _prefetch(word, pf)
        w1, s1 = _w(bid, 0), _w(bid, 1)
        _, lane, wave_id, wave_m, wave_n = _lane()
        msk = _ScaleLds(
            fx.Int64(XS), ntok * fx.Int32(H // 32), s1, fx.Int32(2 * NI * (H // 32)), H, row0,
            (c * fx.Int32(SH_N1), fx.Int32(NI) + c * fx.Int32(SH_N1)), lane, wave_id,
            wave_m * fx.Int32(_NTA * 16), wave_n * fx.Int32(32), lds.S_lds,
        )  # fmt: skip
        accs = _tile(
            lds, _f8_buf(fx.Int64(XQ), ntok * fx.Int32(HB)), _f8_buf(w1, fx.Int32(2 * NI * HB)), msk,
            row0 * fx.Int32(HB), (row0 + fx.Int32(_HALF)) * fx.Int32(HB), c * fx.Int32(SH_N1 * HB),
            (fx.Int32(NI) + c * fx.Int32(SH_N1)) * fx.Int32(HB), HB, wl, nxt, FP4,
        )  # fmt: skip
        _g1_epilogue(lds, accs, row0, c, ntok)
        _publish(fx.Int32(_W0) + fx.Int32(BMX) + r)

    def _g2_epilogue(accs, out, row0, n, ntok):
        _, lane, _, wave_m, wave_n = _lane()
        mf = Mfma16x16x128(_NTA, 2)
        out_t = ptr_buf_tensor(
            out, fx.BFloat16, num_records_bytes=ntok * fx.Int32(H * 2)
        )
        for q, (rh, ch) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            for ti in range_constexpr(_NTA):
                row = (
                    row0
                    + fx.Int32(rh * _HALF + ti * 16)
                    + wave_m * fx.Int32(_NTA * 16)
                    + (lane // fx.Int32(16)) * fx.Int32(4)
                )
                for tj in range_constexpr(2):
                    col = (
                        n * fx.Int32(SH_N2)
                        + fx.Int32(ch * 128 + tj * 16)
                        + wave_n * fx.Int32(32)
                        + lane % fx.Int32(16)
                    )
                    v = Vec(accs[q][mf.idx(ti, tj)]).to(fx.BFloat16)
                    for i in range_constexpr(4):
                        buf_copy_store(
                            out_t,
                            (row + fx.Int32(i)) * fx.Int32(H) + col,
                            v[i],
                            fx.BFloat16,
                        )

    @comm_ops.traced
    def _g2_item(lds, bid, r, n, wl, word, pf):
        ntok = _tokens(bid)
        row0 = r * fx.Int32(SH_BM)
        _wait(fx.Int32(_W0) + fx.Int32(BMX) + r, fx.Int32(NC1))
        nxt = _prefetch(word, pf)
        w2, s2 = _w(bid, 2), _w(bid, 3)
        _, lane, wave_id, wave_m, wave_n = _lane()
        msk = _ScaleLds(
            fx.Int64(AS), ntok * fx.Int32(NI // 32), s2, fx.Int32(H * (NI // 32)), NI, row0,
            (n * fx.Int32(SH_N2), n * fx.Int32(SH_N2) + fx.Int32(128)), lane, wave_id,
            wave_m * fx.Int32(_NTA * 16), wave_n * fx.Int32(32), lds.S_lds,
        )  # fmt: skip
        accs = _tile(
            lds, _f8_buf(fx.Int64(AQ), ntok * fx.Int32(IB)), _f8_buf(w2, fx.Int32(H * IB)), msk,
            row0 * fx.Int32(IB), (row0 + fx.Int32(_HALF)) * fx.Int32(IB), n * fx.Int32(SH_N2 * IB),
            (n * fx.Int32(SH_N2) + fx.Int32(128)) * fx.Int32(IB), IB, wl, nxt, FP4,
        )  # fmt: skip
        _g2_epilogue(accs, _ctx(bid, 2), row0, n, ntok)

    def _tick(wl):
        return _u32(fx.ptr_load(lds_typed_ptr(wl, T.i32), result_type=T.i32))

    @comm_ops.traced
    def _take(wl, word):
        # the barrier first: every wave has read the last ticket
        fx.barrier()
        _to_lds(wl, _next(word))
        fx.barrier()
        return _tick(wl)

    @comm_ops.traced
    def run(lds, bid):
        ntok = _tokens(bid)
        nrb = (ntok + fx.Int32(SH_BM - 1)) // fx.Int32(SH_BM)
        nq = (ntok + fx.Int32(SH_QR - 1)) // fx.Int32(SH_QR)
        wl = fx.Int32(fx.ptrtoint(lds.W_lds.ptr))
        # an item prefetches its queue's next ticket while more than _PFQ / _PFX are left, else the workgroup takes
        # one after it
        t_ = _take(wl, 0)
        while t_ < nq:
            pf = nq - t_ > fx.Int32(_PFQ)
            _xq_item(bid, t_, wl, pf)
            fx.barrier()
            if pf:
                t_ = _tick(wl)
            else:
                t_ = _take(wl, 0)
        xcd = fx.Int32(bid) % fx.Int32(_NX)
        # GEMM1 queues, then GEMM2 queues: no GEMM2 item is taken while a GEMM1 item is untaken
        for k in range(0, _NX, 1):
            x = (xcd + fx.Int32(k)) % fx.Int32(_NX)
            # this queue's column tiles: x, x + 8, ..
            k1 = (fx.Int32(NC1 + _NX - 1) - x) // fx.Int32(_NX)
            word = fx.Int32(1) + x
            u_ = _take(wl, word)
            while u_ < nrb * k1:
                pf = nrb * k1 - u_ > fx.Int32(_PFX)
                r = u_ // k1
                _g1_item(lds, bid, r, x + (u_ - r * k1) * fx.Int32(_NX), wl, word, pf)
                fx.barrier()
                if pf:
                    u_ = _tick(wl)
                else:
                    u_ = _take(wl, word)
        for k in range(0, _NX, 1):
            x = (xcd + fx.Int32(k)) % fx.Int32(_NX)
            k2 = (fx.Int32(NC2 + _NX - 1) - x) // fx.Int32(_NX)
            word = fx.Int32(1 + _NX) + x
            v_ = _take(wl, word)
            while v_ < nrb * k2:
                pf = nrb * k2 - v_ > fx.Int32(_PFX)
                r = v_ // k2
                _g2_item(lds, bid, r, x + (v_ - r * k2) * fx.Int32(_NX), wl, word, pf)
                fx.barrier()
                if pf:
                    v_ = _tick(wl)
                else:
                    v_ = _take(wl, word)

    return SimpleNamespace(
        storage=ShStorage,
        entry=entry,
        stash=stash,
        enter=enter,
        plane=bool(plane),
        run=run,
        words=sh_state_words(max_tok),
        state=STATE,
        ver=f"{SH_VER}{'f4' if FP4 else ''}{'p' if plane else ''}",
        key=repr(
            (
                SH_VER,
                H,
                NI,
                BMX,
                LIM,
                ALPHA,
                BETA,
                SILU,
                QG,
                FP4,
                bool(plane),
                STATE,
                CTX,
                XQ,
                XS,
                AQ,
                AS,
            )
        ),
    )


def build_shared_launch(phase, num_cu):
    """The ``plane`` phase as a launch of its own: ``launch(x | rows << 48, out, w1, s1, w2, s2, stream)``. The state
    must be zero at its start; the caller zeroes it after the launch."""
    KEY = str(phase.key)

    @flyc.kernel(
        name=f"mega_moe_shared_c{num_cu}_sh{phase.ver}", known_block_size=[512, 1, 1]
    )
    def k(
        x_rows: fx.Int64,
        out: fx.Int64,
        w1: fx.Int64,
        s1: fx.Int64,
        w2: fx.Int64,
        s2: fx.Int64,
    ):
        _ = KEY
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        lds = fx.SharedAllocator().allocate(phase.storage).peek()
        if tid == fx.Int32(0):
            phase.enter(bid, x_rows, out, w1, s1, w2, s2)
            rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        phase.run(lds, bid)

    @flyc.jit
    def launch(
        x_rows: fx.Int64,
        out: fx.Int64,
        w1: fx.Int64,
        s1: fx.Int64,
        w2: fx.Int64,
        s2: fx.Int64,
        stream: fx.Stream,
    ):
        k(
            x_rows,
            out,
            w1,
            s1,
            w2,
            s2,
            value_attrs={
                "rocdl.waves_per_eu": 2,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(grid=(num_cu, 1, 1), block=(512, 1, 1), stream=stream)

    return set_slp_vectorize_once_used(launch, False)
