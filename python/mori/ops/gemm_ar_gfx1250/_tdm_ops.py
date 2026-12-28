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
#     Copyright (c) 2026 FlyDSL Project Contributors
#     Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""gfx1250 TDM descriptor helpers of the vendored GEMM (``_gemm.py``).

Vendored unchanged from aiter ``aiter/ops/flydsl/kernels/tdm_ops_gfx1250.py``: thin
wrappers over ``flydsl.expr.rocdl.tdm_ops`` that accept a Fly shared view where
FlyDSL expects a memref, and rewrite single fields of a built descriptor.
"""

from __future__ import annotations

import contextlib

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import memref as memref_dialect
from flydsl.expr.meta import dsl_loc_tracing
from flydsl.expr.rocdl import tdm_ops as _tdm_ops
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.typing import as_ir_value

TDMDescriptor2D = _tdm_ops.TDMDescriptor2D
tensor_load_2d = _tdm_ops.tensor_load_2d
tensor_wait = _tdm_ops.tensor_wait
update_tensor_descriptor_2d_addr64 = _tdm_ops.update_tensor_descriptor_2d_addr64

compute_padding_encoding = _tdm_ops.compute_padding_encoding
compute_warp_distribution = _tdm_ops.compute_warp_distribution

__all__ = [
    "TDMDescriptor2D",
    "clamp_tensor_descriptor_2d_inner_extent",
    "make_tensor_descriptor_2d",
    "tensor_load_2d",
    "tensor_wait",
    "update_tensor_descriptor_2d_addr64",
    "update_tensor_descriptor_2d_lds_addr",
    "update_tensor_descriptor_2d_pred",
]


def _fly_lds_base_index(raw: ir.Value) -> ir.Value:
    """Extract a Fly shared pointer / view as an LDS byte index."""
    ptr = fx.Pointer(raw) if isinstance(raw.type, fx.PointerType) else fx.get_iter(raw)
    return fx.Index(fx.ptrtoint(ptr)).ir_value()


class _FlyAwareMemrefDialect:
    """``memref`` dialect proxy whose pointer extraction also accepts Fly values."""

    def __getattr__(self, name):
        return getattr(memref_dialect, name)

    @staticmethod
    def extract_aligned_pointer_as_index(source):
        raw = as_ir_value(source)
        try:
            ir.MemRefType(raw.type)
        except ValueError:
            return _fly_lds_base_index(raw)
        return memref_dialect.extract_aligned_pointer_as_index(raw)


@contextlib.contextmanager
def _fly_aware_lds_extraction():
    """Let ``tdm_ops`` take a Fly shared view where it expects a memref."""
    saved = _tdm_ops.memref_dialect
    _tdm_ops.memref_dialect = _FlyAwareMemrefDialect()
    try:
        yield
    finally:
        _tdm_ops.memref_dialect = saved


_DIM0_LO_SGPR = 1  # GROUP1 sgpr1[31:16] holds tensor_dim0[15:0]
_DIM0_HI_SGPR = 2  # GROUP1 sgpr2[15:0]  holds tensor_dim0[31:16]


def _clamp_inner_extent(desc: TDMDescriptor2D, bound) -> TDMDescriptor2D:
    """Rewrite a built descriptor's ``tensor_dim0`` to ``max(0, bound)``."""
    g1 = Vec(desc.dgroup1)
    b = fx.Int32(bound)
    dim0 = (b > 0).select(b, fx.Int32(0))
    dim0 = fx.Uint32(dim0)
    lanes = [fx.Uint32(g1[i]) for i in range(8)]
    lanes[_DIM0_LO_SGPR] = (lanes[_DIM0_LO_SGPR] & 0xFFFF) | ((dim0 & 0xFFFF) << 16)
    lanes[_DIM0_HI_SGPR] = (lanes[_DIM0_HI_SGPR] & fx.Uint32(0xFFFF0000)) | (dim0 >> 16)
    return TDMDescriptor2D(
        dgroup0=desc.dgroup0,
        dgroup1=Vec.from_elements(lanes, fx.Uint32).ir_value(),
    )


def clamp_tensor_descriptor_2d_inner_extent(
    desc: TDMDescriptor2D, bound, predicate=None
) -> TDMDescriptor2D:
    """Limit a 2-D load after advancing its global address along dim0."""
    if predicate is not None:
        g1 = Vec(desc.dgroup1)
        old = (fx.Uint32(g1[_DIM0_LO_SGPR]) >> 16) | (
            (fx.Uint32(g1[_DIM0_HI_SGPR]) & 0xFFFF) << 16
        )
        bound = predicate.select(fx.Int32(bound), fx.Int32(old))
    return _clamp_inner_extent(desc, bound)


def make_tensor_descriptor_2d(*args, oob_inner_bound=None, **kwargs) -> TDMDescriptor2D:
    """``tdm_ops.make_tensor_descriptor_2d`` accepting a Fly ``lds_memref``."""
    with _fly_aware_lds_extraction():
        desc = _tdm_ops.make_tensor_descriptor_2d(*args, **kwargs)
    if oob_inner_bound is None:
        return desc
    assert (
        kwargs.get("num_warps", 1) == 1
    ), "oob_inner_bound does not subtract a per-warp inner offset"
    assert (
        kwargs.get("global_offset", (0, 0))[1] == 0
    ), "oob_inner_bound is relative to the descriptor start, so inner_off must be 0"
    return _clamp_inner_extent(desc, oob_inner_bound)


@dsl_loc_tracing
def update_tensor_descriptor_2d_lds_addr(
    desc: TDMDescriptor2D,
    new_lds_addr,
) -> TDMDescriptor2D:
    """Return a 2-D descriptor with its LDS address replaced."""
    g0 = Vec(desc.dgroup0)
    return TDMDescriptor2D(
        dgroup0=Vec.from_elements(
            [g0[0], new_lds_addr, g0[2], g0[3]], fx.Int32
        ).ir_value(),
        dgroup1=desc.dgroup1,
    )


@dsl_loc_tracing
def update_tensor_descriptor_2d_pred(desc: TDMDescriptor2D, pred) -> TDMDescriptor2D:
    """Enable one wave's TDM load only when its panel needs refilling."""
    g0 = Vec(desc.dgroup0)
    return TDMDescriptor2D(
        dgroup0=Vec.from_elements([pred, g0[1], g0[2], g0[3]], fx.Int32).ir_value(),
        dgroup1=desc.dgroup1,
    )
