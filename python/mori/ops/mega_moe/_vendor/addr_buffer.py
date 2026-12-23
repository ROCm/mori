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

"""Typed loads and stores at a raw device address, at any element offset."""

import flydsl.expr as fx

from .tensor_shim import _fx_value_elem, buf_copy_load, buf_copy_store, ptr_buf_tensor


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
