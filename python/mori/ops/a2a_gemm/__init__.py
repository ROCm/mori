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
# All-to-all fused into the fp8 or bf16 GEMM that consumes it: Ulysses'
# head-to-token exchange straight into the o-projection. See kernels.py,
# kernels_bf16.py and kernels_bf16_4w.py.
#
# `layout` is pure arithmetic and stays eagerly importable; the kernels need
# FlyDSL and resolve on first access, as in mori.ops.gemm_ar.
import importlib

from .layout import BLOCK_K, MAX_CHUNKS, MAX_WORLD, A2aGemmConfig

_LAZY = {
    "compile_a2a_gemm": "kernels",
    "compile_bf16_a2a_gemm": "kernels_bf16",
    "compile_bf16_a2a_gemm_4w": "kernels_bf16_4w",
    "build_phases": "kernels",
    "A2aGemmOp": "op",
    "BF16_CHUNKS": "op",
    "BF16_WAIT": "op",
    "bf16_bands": "op",
    "default_chunks": "op",
    "default_wait": "op",
}

__all__ = [
    "A2aGemmConfig",
    "A2aGemmOp",
    "BF16_CHUNKS",
    "BF16_WAIT",
    "BLOCK_K",
    "MAX_CHUNKS",
    "MAX_WORLD",
    "bf16_bands",
    "build_phases",
    "compile_a2a_gemm",
    "compile_bf16_a2a_gemm",
    "compile_bf16_a2a_gemm_4w",
    "default_chunks",
    "default_wait",
]


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
