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
"""Fused mxfp8 GEMM + all-gather for gfx1250. See ``README.md``.

The layout helpers import without a GPU or FlyDSL's gfx1250 support; the op and the
kernels load on first use. The weight preshuffles are ``gemm_ar_gfx1250``'s.
"""

import importlib

from .layout import (
    DEFAULT_BUCKETS,
    SDMA_QUEUES,
    TRANSPORTS,
    Bucket,
    WindowLayout,
    bucket_for,
    chunk_m_tiles,
    chunks,
    padded_m,
    padded_rows,
    resolve_buckets,
    shape_problem,
    window_layout,
)

_LAZY = {
    "GemmAgGfx1250Op": "op",
    "build_done": "kernels_done",
    "build_gather": "kernels_gather",
}

__all__ = [
    "DEFAULT_BUCKETS",
    "SDMA_QUEUES",
    "TRANSPORTS",
    "Bucket",
    "GemmAgGfx1250Op",
    "WindowLayout",
    "bucket_for",
    "build_done",
    "build_gather",
    "chunk_m_tiles",
    "chunks",
    "padded_m",
    "padded_rows",
    "resolve_buckets",
    "shape_problem",
    "window_layout",
]


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{mod}", __name__), name)
