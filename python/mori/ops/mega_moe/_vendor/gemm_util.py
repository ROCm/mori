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

"""From aiter's ``aiter/ops/flydsl/kernels/mega_moe/gemm_util.py`` at bc55ab2cc: the definitions MegaMoE's GEMM1 uses,
for fp8 A rows, async copies and preshuffled weights only, and at 66f3ad1ee5 those of the small path. mori's: ``_silu4``,
the ``swigluoai`` and ``situv2`` activations.
"""

import flydsl.expr as fx
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import comm_ops as _comm_ops
from .act import situ_mul, swiglu_mul_batch, tanh_via_sigmoid_f32
from .kernels_common import LOG2E
from .tensor_shim import buf_copy_load

_PACK = (
    2  # rows, columns and K halves an E8M0 scale covers in one MFMA's operand select
)


@_comm_ops.traced
def _silu4(g0, g1, g2, g3):
    """``g / (1 + exp(-g))`` for 4 values with ``v_rcp_f32``, 1 ulp from the IEEE quotient (mori's: the division's
    fallback path spills VGPRs). ``g < -88.7`` gives -0, not NaN."""
    out = []
    for g in (g0, g1, g2, g3):
        b = fx.Float32(1.0) + fx.exp2(g * fx.Float32(-LOG2E), fastmath="afn")
        out.append(g * fx.Float32(rocdl.rcp(T.f32, b.ir_value())))
    return tuple(out)


def wait_lds_barrier(vmcnt=63):
    """Drain LDS writes and optionally older VMEM while preserving newer loads."""
    fx.rocdl.s_waitcnt(vmcnt=vmcnt, lgkmcnt=0)
    fx.barrier()


class BWeightLoader:
    """Per-K-step fp4 gate&up weights VMEM->reg (i32x8, 128b widened). shuffle_weight_w4 N-major layout."""

    def __init__(self, *, w_rsrc, num_acc_n, model_dim, cache_modifier=0):
        self._w_rsrc = w_rsrc
        self._num_acc_n = num_acc_n
        self._cache_modifier = int(cache_modifier)
        self._lane = fx.thread_idx.x % 64
        self._stride_nlane = 16
        self._stride_klane = 256
        self._stride_k0 = 1024
        self._stride_n0 = model_dim * 8

    def _load_pack(self, row_base_i32, ni, kstep_i32, ksub):
        lane_row = fx.Int32(self._lane % 16)
        lane_k = fx.Int32(self._lane // 16)
        n_blk = (row_base_i32 // fx.Int32(16)) + fx.Int32(ni)
        k0 = kstep_i32 * fx.Int32(2) + fx.Int32(ksub)
        byte = (
            n_blk * fx.Int32(self._stride_n0)
            + k0 * fx.Int32(self._stride_k0)
            + lane_k * fx.Int32(self._stride_klane)
            + lane_row * fx.Int32(self._stride_nlane)
        )
        return buf_copy_load(
            self._w_rsrc,
            byte // fx.Int32(16),
            fx.Int32,
            unit_elems=4,
            cache_modifier=self._cache_modifier,
        )

    def load_step(self, row_base_i32, kstep_i32):
        """list[num_acc_n] of [ksub0_i32x4, ksub1_i32x4] for this K-step."""
        return [
            self.load_ni(row_base_i32, ni, kstep_i32)
            for ni in range_constexpr(self._num_acc_n)
        ]

    def load_ni(self, row_base_i32, ni, kstep_i32):
        """One N-group's [ksub0, ksub1] fp4 packs (per-ni so the pipe can interleave one next-tile B load)."""
        return [
            self._load_pack(row_base_i32, ni, kstep_i32, ks)
            for ks in range_constexpr(_PACK)
        ]


class BScaleLoader:
    """Preshuffled per-1x32 E8M0 B scales; one packed i32 (4 e8m0) per K-step per 32-row pack-group."""

    def __init__(self, *, scale_rsrc, num_acc_n, model_dim):
        assert num_acc_n % _PACK == 0
        self._rsrc = scale_rsrc
        self._n_groups = num_acc_n // _PACK
        self._row_stride = (model_dim // 256) * 64
        lane = fx.thread_idx.x % 64
        self._lane_off = lane

    def load_step(self, base_row_i32, kstep_i32):
        base_group = base_row_i32 // fx.Int32(32)
        kterm = kstep_i32 * fx.Int32(64)
        lane = fx.Int32(self._lane_off)
        out = []
        for g in range_constexpr(self._n_groups):
            off = (base_group + fx.Int32(g)) * fx.Int32(self._row_stride) + kterm + lane
            out.append(self._rsrc[off])
        return out


class MfmaScaleGU:
    """Gate/up scaled-MFMA atoms for FP8 A x FP4 B."""

    def __init__(self, *, num_acc_n):
        self._num_acc_n = num_acc_n
        self._atoms = {
            (osa, osb): fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16,
                    16,
                    128,
                    fx.Float8E4M3FN,
                    fx.Float4E2M1FN,
                    opsel_a=osa,
                    opsel_b=osb,
                )
            )
            for osa in range(4)
            for osb in range(4)
        }
        self.zero_value = fx.full(4, 0.0, fx.Float32)

    def idx(self, mi, ni):
        return mi * self._num_acc_n + ni

    def _mfma(self, a_op, b_op, acc, sa_v, sb_v, ksub, ia, jb):
        opsel_a = ksub * _PACK + ia
        opsel_b = ksub * _PACK + jb
        a_frag = fx.make_rmem_tensor(8, fx.Int32)
        b_frag = fx.make_rmem_tensor(4, fx.Int32)
        c_frag = fx.make_rmem_tensor(4, fx.Float32)
        a_frag.store(Vec(a_op))
        b_frag.store(Vec(b_op))
        c_frag.store(Vec(acc))
        fx.gemm(
            self._atoms[(opsel_a, opsel_b)],
            c_frag,
            a_frag,
            b_frag,
            c_frag,
            scale_a=sa_v,
            scale_b=sb_v,
        )
        return c_frag.load()


def _group_absmax(vals, shuffle_offs, c64):
    """|max| over ``vals`` and over the lanes ``lane ^ off`` for each offset."""
    m = vals[0].maximumf(fx.Float32(0.0) - vals[0])
    for v in vals[1:]:
        m = m.maximumf(v.maximumf(fx.Float32(0.0) - v))
    for off in shuffle_offs:
        m = m.maximumf(m.shuffle_xor(fx.Int32(off), c64))
    return m


def _e8m0_scale(amax):
    """E8M0 exponent of a 1x32 group's |max| and the matching FP8 quant multiplier."""
    max_rounded = (amax.bitcast(fx.Int32) + fx.Int32(0x400000)) & fx.Int32(0xFF800000)
    e = (max_rounded >> fx.Int32(23)) - fx.Int32(8)
    e8m0 = (e > fx.Int32(0)).select(e, fx.Int32(0))
    quant_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
    return e8m0, quant_scale


class GatedAct:
    """act(gate) * up of a tile's accumulators, which alternate gate and up: from aiter's ``SiluQuantEpilogue``."""

    def __init__(self, *, act, swiglu_limit, swiglu_alpha, situ_betas):
        self._act = act
        self._swiglu_limit = float(swiglu_limit)
        self._swiglu_alpha = float(swiglu_alpha)
        self._situ_betas = situ_betas

    def __call__(self, acc):
        return [self._act_mul(acc[i], acc[i + 1]) for i in range(0, len(acc), 2)]

    def _act_mul(self, gate_v4, up_v4):
        gv = Vec(gate_v4)
        uv = Vec(up_v4)
        lanes = range(4)
        if self._act != "silu":
            kw = dict(alpha=self._swiglu_alpha, situ_betas=self._situ_betas)
            elems = [
                gated_act_f32(gv[i], uv[i], self._act, self._swiglu_limit, **kw)
                for i in lanes
            ]
        elif self._swiglu_limit <= 0:
            sil = _silu4(*[gv[i] for i in lanes])
            elems = [sil[i] * uv[i] for i in lanes]
        else:
            limit = fx.Float32(self._swiglu_limit)
            sil = _silu4(*[-(-gv[i]).maximumf(-limit) for i in lanes])
            elems = [sil[i] * fx.clampf(uv[i], -limit, limit) for i in lanes]
        return Vec.from_elements(elems, fx.Float32)


def _silu_f32(g):
    emu = (g * fx.Float32(-LOG2E)).exp2()
    return g * (fx.Float32(1.0) / (fx.Float32(1.0) + emu))


def silu_mul_f32(g, u, swiglu_limit=0.0):
    """silu(g) * u; with ``swiglu_limit`` > 0, g is clamped above and u to +-swiglu_limit first."""
    if swiglu_limit <= 0:
        return _silu_f32(g) * u
    limit = fx.Float32(swiglu_limit)
    return _silu_f32(-(-g).maximumf(-limit)) * fx.clampf(u, -limit, limit)


def gated_act_f32(g, u, act, swiglu_limit=0.0, alpha=1.702, situ_betas=()):
    """``act`` of gate g and up u: silu_mul_f32, SwiGLU-OAI ("swigluoai": g clamped above and u to
    +-swiglu_limit, then g * sigmoid(alpha * g) * (u + 1)), or mori's "situv2" (``situ_betas``: ``situ_mul``, unclamped).
    """
    if act == "situv2":
        b, lb = situ_betas
        return situ_mul(
            g,
            u,
            *(fx.Float32(v) for v in (b, 1.0 / b, lb, 1.0 / lb)),
            tanh=tanh_via_sigmoid_f32,
        )
    if act == "swigluoai":
        return swiglu_mul_batch([g], [u], fx.Float32(-swiglu_limit), alpha)[0]
    assert act == "silu", f"unsupported gated act {act!r}"
    return silu_mul_f32(g, u, swiglu_limit)
