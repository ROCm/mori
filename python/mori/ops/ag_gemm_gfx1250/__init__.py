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
"""All-gather + mxfp8 GEMM for gfx1250 (a column-parallel projection after sequence
parallelism). See ``README.md``.

The layout helpers import without a GPU or FlyDSL's gfx1250 support; the op and the
kernels load on first use. The weight preshuffles are ``gemm_ar_gfx1250``'s.
"""

import importlib

from .layout import (
    MAX_RUN,
    ROW_ALIGN,
    SDMA_QUEUES,
    Bucket,
    WindowLayout,
    bands,
    bucket_for,
    call_run,
    column_tiles,
    default_buckets,
    granule,
    padded_m,
    padded_rows,
    resolve_buckets,
    row_pitch,
    shape_problem,
    window_layout,
)

_LAZY = {
    "AgGemmGfx1250Op": "op",
    "build_post": "kernels",
    "build_wait": "kernels",
}

__all__ = [
    "MAX_RUN",
    "ROW_ALIGN",
    "SDMA_QUEUES",
    "AgGemmGfx1250Op",
    "Bucket",
    "WindowLayout",
    "bands",
    "bucket_for",
    "build_post",
    "build_wait",
    "call_run",
    "column_tiles",
    "default_buckets",
    "granule",
    "padded_m",
    "padded_rows",
    "resolve_buckets",
    "row_pitch",
    "shape_problem",
    "window_layout",
]


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{mod}", __name__), name)
