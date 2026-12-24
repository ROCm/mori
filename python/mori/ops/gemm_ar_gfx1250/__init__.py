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
"""Fused mxfp8 GEMM + all-reduce for gfx1250. See ``README.md``.

The layout helpers and the operand preshuffles import without a GPU or FlyDSL's
gfx1250 support; the op and the kernels load on first use.
"""

import importlib

from ._shuffle import preshuffle_w_scale, preshuffle_weight
from .decode_layout import (
    DEFAULT_CONFIGS as DECODE_CONFIGS,
)
from .decode_layout import (
    DecodeConfig,
    DecodeWindowLayout,
    decode_window_layout,
)
from .layout import (
    GemmConfig,
    WindowLayout,
    column_tile,
    owner_of,
    shape_problem,
    slot_tile,
    window_layout,
)

_LAZY = {
    "GemmAllReduceAutoGfx1250Op": "auto",
    "GemmAllReduceDecodeGfx1250Op": "decode",
    "GemmAllReduceGfx1250Op": "op",
    "device_arch": "op",
    "supports": "op",
    "build_tail": "kernels_tail",
}

__all__ = [
    "DECODE_CONFIGS",
    "DecodeConfig",
    "DecodeWindowLayout",
    "GemmAllReduceAutoGfx1250Op",
    "GemmAllReduceDecodeGfx1250Op",
    "GemmAllReduceGfx1250Op",
    "GemmConfig",
    "WindowLayout",
    "build_tail",
    "column_tile",
    "decode_window_layout",
    "device_arch",
    "owner_of",
    "preshuffle_w_scale",
    "preshuffle_weight",
    "shape_problem",
    "slot_tile",
    "supports",
    "window_layout",
]


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
