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
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/gemm_util.py (only the definitions the small kernel uses: _e8m0_scale, _group_absmax, gated_act_f32).

"""A8W4/A4W4 GEMM utilities for MegaMoE v2 Stage1."""

import flydsl.expr as fx
from flydsl.expr import const_expr
from ..act import situ_mul, tanh_via_sigmoid_f32
from .act import sigmoid_f32, swiglu_mul_batch
from .kernels_common import LOG2E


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


def _silu_f32(g, fast=False, afn=False):
    if const_expr(fast):
        return g * sigmoid_f32(g)
    # afn: no denormal-result path around the exp2 (same bits for arguments above -126).
    emu = (g * fx.Float32(-LOG2E)).exp2(fastmath="afn" if afn else None)
    return g * (fx.Float32(1.0) / (fx.Float32(1.0) + emu))


def silu_mul_f32(g, u, swiglu_limit=0.0, fast=False, afn=False):
    """silu(g) * u; with ``swiglu_limit`` > 0, g is clamped above and u to +-swiglu_limit first."""
    if swiglu_limit <= 0:
        return _silu_f32(g, fast) * u
    assert not afn or swiglu_limit < 80
    limit = fx.Float32(swiglu_limit)
    return _silu_f32(-(-g).maximumf(-limit), fast, afn) * fx.clampf(u, -limit, limit)


def gated_act_f32(
    g, u, act, swiglu_limit=0.0, fast=False, afn=False, alpha=1.702, situ_betas=()
):
    """``act`` of gate g and up u: silu_mul_f32, SwiGLU-OAI ("swigluoai": g clamped above and u to
    +-swiglu_limit, then g * sigmoid(1.702 * g) * (u + 1)), or mori "situv2" (``situ_betas``: the big path's
    ``situ_mul``, unclamped)."""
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
    return silu_mul_f32(g, u, swiglu_limit, fast, afn)
