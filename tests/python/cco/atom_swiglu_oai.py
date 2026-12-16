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
# Vendored for the benchmark from ATOM (ROCm/ATOM) at ec10a0bca:
#   atom/model_ops/swiglu_oai.py             _swiglu_oai_mxfp8_kernel, swiglu_oai_split_mxfp8
#   atom/model_ops/blockscale_kernels/quantization.py   ceil_pow2_code, pow2_reciprocal, fp8_groups
# where they carry the notice below. Changes: OCP E4M3 (gfx950) fixed instead of aiter's dtypes.fp8, and the
# aiter TP / arch gate (swiglu_oai_mxfp8_fusable) left out; the kernel bodies are unchanged.
#
#     SPDX-License-Identifier: MIT
#     Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#     Copyright (c) 2026 ATOM Project Contributors

"""ATOM's MiniMax-M3 dense-MLP activation: SwiGLU-OAI of a split ``[gate | up]`` bf16 row, its bf16 rounding, then
native group32 MXFP8 (E4M3 values, row-major E8M0 scales) in one Triton kernel (the input of the MXFP8 down_proj).
"""

import torch
import triton
import triton.language as tl

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = tl.constexpr(torch.finfo(FP8_DTYPE).max)
FP8_TL_DTYPE = tl.constexpr(tl.float8e4nv)
AMAX_FLOOR = tl.constexpr(1e-10)


@triton.jit
def ceil_pow2_code(value):
    bits = value.to(tl.uint32, bitcast=True)
    return (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)


@triton.jit
def pow2_reciprocal(code):
    return (tl.maximum(254 - code.to(tl.int32), 0) << 23).to(tl.float32, bitcast=True)


@triton.jit
def fp8_groups(x):
    amax = tl.maximum(tl.max(tl.abs(x), 1), AMAX_FLOOR)
    code = ceil_pow2_code(amax * (1.0 / FP8_MAX))
    scale = (code << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(
        tl.maximum(x * pow2_reciprocal(code)[:, None], -FP8_MAX), FP8_MAX
    ).to(FP8_TL_DTYPE)
    return q, code, scale


@triton.jit
def _swiglu_oai_mxfp8_kernel(
    gate_up_ptr,
    out_ptr,
    scale_ptr,
    n_groups: tl.constexpr,
    stride_gm: tl.constexpr,
    stride_om: tl.constexpr,
    stride_sm: tl.constexpr,
    alpha,
    beta,
    limit,
    has_limit: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    alpha = tl.cast(alpha, tl.float32)
    beta = tl.cast(beta, tl.float32)
    limit = tl.cast(limit, tl.float32)

    row = tl.program_id(0)
    groups = tl.program_id(1) * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    group_mask = groups < n_groups
    mask = group_mask[:, None]
    n_inter = n_groups * 32
    gate = tl.load(gate_up_ptr + row * stride_gm + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    up = tl.load(
        gate_up_ptr + row * stride_gm + n_inter + cols, mask=mask, other=0.0
    ).to(tl.float32)
    if has_limit:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)

    activated = (gate * tl.sigmoid(alpha * gate) * (up + beta)).to(tl.bfloat16)
    quantized, scale_code, _ = fp8_groups(activated.to(tl.float32))
    tl.store(out_ptr + row * stride_om + cols, quantized, mask=mask)
    tl.store(
        scale_ptr + row * stride_sm + groups, scale_code.to(tl.uint8), mask=group_mask
    )


def swiglu_oai_split_mxfp8(gate_up, alpha, beta, limit):
    """``gate_up`` contiguous bf16 ``[M, 2I]`` (I % 32 == 0) -> (E4M3 ``[M, I]``, E8M0 ``[M, I / 32]`` row-major)."""
    rows, twice_intermediate = gate_up.shape
    intermediate = twice_intermediate // 2
    groups = intermediate // 32
    out = torch.empty((rows, intermediate), dtype=FP8_DTYPE, device=gate_up.device)
    scales = torch.empty((rows, groups), dtype=torch.uint8, device=gate_up.device)
    block_groups = 32 if groups >= 96 else 16
    _swiglu_oai_mxfp8_kernel[(rows, triton.cdiv(groups, block_groups))](
        gate_up,
        out,
        scales,
        groups,
        gate_up.stride(0),
        out.stride(0),
        scales.stride(0),
        float(alpha),
        float(beta),
        0.0 if limit is None else float(limit),
        has_limit=limit is not None,
        BLOCK_GROUPS=block_groups,
        num_warps=4,
    )
    return out, scales
