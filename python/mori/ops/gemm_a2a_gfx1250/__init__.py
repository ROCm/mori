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
"""Fused mxfp8 GEMM + all-to-all for gfx1250. See ``README.md``.

The layout helpers import without a GPU or FlyDSL's gfx1250 support; the op and the
kernels load on first use. The weight preshuffles are ``gemm_ar_gfx1250``'s.
"""

import importlib

from .layout import (
    DEFAULT_CONFIGS,
    DEFAULT_OWN_FRONT,
    WindowLayout,
    column_tile,
    config_for,
    dest_of,
    granule,
    padded_m,
    resolve_own_front,
    shape_problem,
    window_layout,
)

_LAZY = {
    "GemmA2AGfx1250Op": "op",
    "build_done": "kernels_done",
}

__all__ = [
    "DEFAULT_CONFIGS",
    "DEFAULT_OWN_FRONT",
    "GemmA2AGfx1250Op",
    "WindowLayout",
    "build_done",
    "column_tile",
    "config_for",
    "dest_of",
    "granule",
    "padded_m",
    "resolve_own_front",
    "shape_problem",
    "window_layout",
]


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{mod}", __name__), name)
