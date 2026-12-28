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
# MXFP8 GEMM + all-reduce + MXFP8 quant for decode-sized M at TP4 on gfx950 (aiter's
# GEMM, HIP all-reduce kernels on narrow wires). See README.md for the design and the
# measurements.
from .op import (
    ARCH,
    GEMM_TABLES,
    WORLD_SIZES,
    DecodePlan,
    GemmAllReduceDecodeOp,
    plan,
    preshuffle_w,
    shape_constraint,
    supports,
)

__all__ = [
    "ARCH",
    "GEMM_TABLES",
    "WORLD_SIZES",
    "DecodePlan",
    "GemmAllReduceDecodeOp",
    "plan",
    "preshuffle_w",
    "shape_constraint",
    "supports",
]
