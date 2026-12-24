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
# From aiter 66f3ad1ee5 aiter/ops/flydsl/kernels/mega_moe/mega_moe_fused_gemm.py (only load_at and store_at, on an address).
"""Copied from aiter, only what the operator uses: the wave scans and reductions of
``aiter/ops/flydsl/kernels/mega_moe/dispatch.py`` (bc55ab2cc), DPP moves of ``kernels/dpp_utils.py`` and loads and stores at a
raw address of ``kernels/mega_moe/mega_moe_fused_gemm.py`` (66f3ad1ee5)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import T

from .tensor_shim import _fx_value_elem, buf_copy_load, buf_copy_store, ptr_buf_tensor


@flyc.jit
def _wave_inclusive_scan_i32(value, lane):
    value_raw = value.ir_value()
    zero_raw = fx.Int32(0).ir_value()
    for shift, dpp in ((1, 0x111), (2, 0x112), (4, 0x114), (8, 0x118)):
        remote = fx.rocdl.update_dpp(T.i32, zero_raw, value_raw, dpp, 0xF, 0xF, True)
        value = (lane >= fx.Int32(shift)).select(value + fx.Int32(remote), value)
        value_raw = value.ir_value()
    source16 = (lane & fx.Int32(0x30)) - fx.Int32(1)
    remote16 = fx.rocdl.ds_bpermute(T.i32, source16 * fx.Int32(4), value)
    value = (lane >= fx.Int32(16)).select(value + fx.Int32(remote16), value)
    source32 = (lane & fx.Int32(0x30)) - fx.Int32(17)
    remote32 = fx.rocdl.ds_bpermute(T.i32, source32 * fx.Int32(4), value)
    return (lane >= fx.Int32(32)).select(value + fx.Int32(remote32), value)


@flyc.jit
def _wave_reduce_max_i32(value, lane):
    for distance in (1, 2, 4, 8, 16, 32):
        peer = fx.Int32(
            fx.rocdl.ds_bpermute(
                T.i32, (lane ^ fx.Int32(distance)) * fx.Int32(4), value
            )
        )
        value = (peer > value).select(peer, value)
    return value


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


def _view(addr, elem, width):
    # unit_stride=1: a wide access may start at any element offset.
    return ptr_buf_tensor(addr, elem, unit_elems=width, unit_stride=1)


def load_at(addr, index, elem=fx.Int32, width=1, cache_modifier=0):
    """Load ``width`` x ``elem`` at element ``index``."""
    return buf_copy_load(_view(addr, elem, width), index, elem, width, cache_modifier)


def store_at(value, addr, index, cache_modifier=0):
    """Store ``value`` (scalar or vector) at element ``index``."""
    elem, width = _fx_value_elem(value)
    buf_copy_store(_view(addr, elem, width), index, value, elem, width, cache_modifier)
