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
#     Copyright (C) 2025-2026 FlyDSL Project Contributors
#
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/dpp_utils.py (only the definitions the small kernel uses: quad_umax_f32, swap_max_f32).

import flydsl.expr as fx


def update_dpp_i32(
    old,
    src,
    dpp_ctrl: int,
    row_mask: int = 0xF,
    bank_mask: int = 0xF,
    bound_ctrl: bool = False,
    **kw,
):
    """Wrapper for ``llvm.amdgcn.update.dpp.i32``.

    DPP controls are immediate operands. Common CDNA values:
    280/264 for row xor-8, 276/260 for row xor-4, 78 for xor-2,
    and 177 for xor-1 within a 16-lane row.
    """
    return fx.rocdl.update_dpp(
        fx.Int32.ir_type,
        fx.Int32(old).ir_value(),
        fx.Int32(src).ir_value(),
        dpp_ctrl,
        row_mask,
        bank_mask,
        bound_ctrl,
        **kw,
    )


def quad_umax_f32(m):
    """max over each lane quad of a non-negative f32, as an unsigned max whose DPP moves fold into it."""
    m = fx.Float32(m).bitcast(fx.Uint32)
    for ctrl in (177, 78):
        d = fx.Uint32(update_dpp_i32(fx.Int32(0), m, ctrl, 0xF, 0xF, True))
        m = (m > d).select(m, d)
    return m.bitcast(fx.Float32)


def swap_max_f32(m):
    """max of ``m`` over the lanes ``lane ^ 16`` and ``lane ^ 32``: both halves of a permlane swap of two copies."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm as _llvm
    from flydsl.expr.typing import T

    pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
    for permlane_swap in (fx.rocdl.permlane16_swap, fx.rocdl.permlane32_swap):
        v = fx.Float32(m).bitcast(fx.Int32).ir_value()
        swap = permlane_swap(pair, v, v, False, False)
        a = fx.Int32(_llvm.extractvalue(T.i32, swap, [0])).bitcast(fx.Float32)
        b = fx.Int32(_llvm.extractvalue(T.i32, swap, [1])).bitcast(fx.Float32)
        m = a.maximumf(b)
    return m
