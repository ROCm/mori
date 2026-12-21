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
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's dense MiniMax M3 shared-expert path (MiniMaxM3MLP.forward), as the shared-mode reference.

The Triton kernels are copied from ATOM 5a35ba5b0 (atom/model_ops/blockscale_kernels/quantization.py
``fp8_groups`` / ``quantize_fp8_kernel``, atom/model_ops/swiglu_oai.py ``_swiglu_oai_kernel``); the GEMMs are
the AITER call ATOM's ``native_quant_linear`` makes for a (16, 16)-preshuffled MXFP8 1x32 weight.
"""

import torch
import triton
import triton.language as tl

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = tl.constexpr(448.0)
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
def quantize_fp8_kernel(X, Y, S, SIZE):
    groups = tl.program_id(0) * 32 + tl.arange(0, 32)
    offsets = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + offsets, offsets < SIZE, other=0).to(tl.float32)
    q, code, scale = fp8_groups(x)
    tl.store(Y + offsets, q, offsets < SIZE)
    tl.store(S + groups, code.to(tl.uint8), groups < SIZE // 32)


def quantize_fp8(x):
    """ATOM blockscale.quantize_fp8: E4M3 + row-major group-32 E8M0 codes (uint8)."""
    x = x.contiguous()
    out = torch.empty_like(x, dtype=FP8_DTYPE)
    scales = torch.empty(
        (*x.shape[:-1], x.shape[-1] // 32), device=x.device, dtype=torch.uint8
    )
    if x.numel():
        quantize_fp8_kernel[(triton.cdiv(x.numel(), 1024),)](x, out, scales, x.numel())
    return out, scales


@triton.jit
def _swiglu_oai_kernel(
    gate_up_ptr,
    out_ptr,
    n_inter: tl.constexpr,
    stride_gm: tl.constexpr,
    stride_gn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    alpha,
    beta,
    limit,
    has_limit: tl.constexpr,
    block_i: tl.constexpr,
):
    alpha = tl.cast(alpha, tl.float32)
    beta = tl.cast(beta, tl.float32)
    limit = tl.cast(limit, tl.float32)
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * block_i + tl.arange(0, block_i)
    mask = cols < n_inter
    gate = tl.load(
        gate_up_ptr + row * stride_gm + cols * stride_gn, mask=mask, other=0.0
    ).to(tl.float32)
    up = tl.load(
        gate_up_ptr + row * stride_gm + (n_inter + cols) * stride_gn,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    if has_limit:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    out = gate * tl.sigmoid(alpha * gate) * (up + beta)
    tl.store(
        out_ptr + row * stride_om + cols * stride_on,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def swiglu_oai_split(gate_up, alpha, beta, limit):
    """ATOM swiglu_oai.swiglu_oai_split: [M, 2I] split [gate | up] BF16 -> [M, I] BF16."""
    rows, two_i = gate_up.shape
    n_inter = two_i // 2
    out = torch.empty((rows, n_inter), dtype=gate_up.dtype, device=gate_up.device)
    block_i = 512 if n_inter >= 2048 else 256
    if rows:
        _swiglu_oai_kernel[(rows, triton.cdiv(n_inter, block_i))](
            gate_up, out, n_inter, gate_up.stride(0), gate_up.stride(1), out.stride(0), out.stride(1),
            float(alpha), float(beta), float(limit), has_limit=True, block_i=block_i, num_warps=4,
        )  # fmt: skip
    return out


def mxfp8_linear(x_q, x_s, w, w_s):
    """ATOM native_quant_linear for a (16, 16)-preshuffled MXFP8 1x32 weight: AITER's group-32 GEMM, BF16 out."""
    from aiter import dtypes, gemm_a8w8_blockscale

    e8 = torch.float8_e8m0fnu
    return gemm_a8w8_blockscale(
        x_q, w, x_s.view(e8), w_s.view(e8), dtype=dtypes.bf16, isBpreshuffled=True
    )


def shared_expert(x, w1, w1_s, w2, w2_s, *, alpha=1.702, beta=1.0, limit=7.0):
    """MiniMaxM3MLP.forward on gfx950 below TP4 (the split activation path): BF16 [T, H] -> BF16 [T, H].
    w1 / w2: E4M3 in the (16, 16) preshuffle; w1_s / w2_s: uint8 E8M0 [N, K / 32] row-major.
    """
    xq, xs = quantize_fp8(x)
    gate_up = mxfp8_linear(xq, xs, w1, w1_s)
    act = swiglu_oai_split(gate_up, alpha, beta, limit)
    aq, as_ = quantize_fp8(act)
    return mxfp8_linear(aq, as_, w2, w2_s)


def moe_out(routed, shared):
    """MiniMaxM3MoE.combine: routed_output.add_(shared_output) on BF16 tensors."""
    return routed.clone().add_(shared)
