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
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's dense shared experts on gfx950, the references of the shared-expert tests and the benchmark's dense chain.

MiniMax M3 (``shared_expert``, MiniMaxM3MLP.forward): ATOM's Triton quant and SwiGLU-OAI + MXFP8 quant kernels
(atom/model_ops/blockscale_kernels/quantization.py, atom/model_ops/swiglu_oai.py) around AITER's 1x32 MXFP8 GEMMs.
Its MXFP4 checkpoint (``shared_expert_fp4``): AITER's per_1x32 FP4 quant and ``gemm_a4w4``. Kimi K3
(``shared_expert_bf16``, KimiMLP.forward): AITER's tuned BF16 GEMMs around ATOM's situ kernel
(atom/model_ops/kimi_k3/activations.py).
"""

import functools

import torch
import triton
import triton.language as tl

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = tl.constexpr(448.0)
FP8_TL_DTYPE = tl.constexpr(tl.float8e4nv)
AMAX_FLOOR = tl.constexpr(1e-10)
#: a non-persistent F4GEMM kernel: K ascending in one accumulator, the fused tiles' order
F4_PLAIN = "_ZN5aiter41f4gemm_bf16_per1x32Fp4_BpreShuffle_32x128E"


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
    """E4M3 values and row-major group-32 E8M0 codes (uint8)."""
    x = x.contiguous()
    out = torch.empty_like(x, dtype=FP8_DTYPE)
    scales = torch.empty(
        (*x.shape[:-1], x.shape[-1] // 32), device=x.device, dtype=torch.uint8
    )
    if x.numel():
        quantize_fp8_kernel[(triton.cdiv(x.numel(), 1024),)](x, out, scales, x.numel())
    return out, scales


@triton.jit
def _swiglu_oai(gate, up, alpha, beta, limit, has_limit: tl.constexpr):
    if has_limit:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    return gate * tl.sigmoid(alpha * gate) * (up + beta)


@triton.jit
def _swiglu_oai_kernel(
    gate_up_ptr,
    out_ptr,
    n_inter: tl.constexpr,
    stride_gm: tl.constexpr,
    stride_om: tl.constexpr,
    alpha,
    beta,
    limit,
    has_limit: tl.constexpr,
    block_i: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * block_i + tl.arange(0, block_i)
    mask = cols < n_inter
    gate = tl.load(gate_up_ptr + row * stride_gm + cols, mask=mask, other=0.0)
    up = tl.load(gate_up_ptr + row * stride_gm + n_inter + cols, mask=mask, other=0.0)
    out = _swiglu_oai(
        gate.to(tl.float32),
        up.to(tl.float32),
        tl.cast(alpha, tl.float32),
        tl.cast(beta, tl.float32),
        tl.cast(limit, tl.float32),
        has_limit,
    )
    tl.store(
        out_ptr + row * stride_om + cols, out.to(out_ptr.dtype.element_ty), mask=mask
    )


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
    row = tl.program_id(0)
    groups = tl.program_id(1) * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    group_mask = groups < n_groups
    mask = group_mask[:, None]
    n_inter = n_groups * 32
    gate = tl.load(gate_up_ptr + row * stride_gm + cols, mask=mask, other=0.0)
    up = tl.load(gate_up_ptr + row * stride_gm + n_inter + cols, mask=mask, other=0.0)
    activated = _swiglu_oai(
        gate.to(tl.float32),
        up.to(tl.float32),
        tl.cast(alpha, tl.float32),
        tl.cast(beta, tl.float32),
        tl.cast(limit, tl.float32),
        has_limit,
    ).to(tl.bfloat16)
    quantized, scale_code, _ = fp8_groups(activated.to(tl.float32))
    tl.store(out_ptr + row * stride_om + cols, quantized, mask=mask)
    tl.store(
        scale_ptr + row * stride_sm + groups, scale_code.to(tl.uint8), mask=group_mask
    )


def swiglu_oai_split(gate_up, alpha, beta, limit):
    """Split ``[gate | up]`` BF16 ``[M, 2I]`` -> BF16 ``[M, I]``."""
    rows, two_i = gate_up.shape
    n_inter = two_i // 2
    out = torch.empty((rows, n_inter), dtype=gate_up.dtype, device=gate_up.device)
    block_i = 512 if n_inter >= 2048 else 256
    if rows:
        _swiglu_oai_kernel[(rows, triton.cdiv(n_inter, block_i))](
            gate_up, out, n_inter, gate_up.stride(0), out.stride(0), float(alpha), float(beta),
            float(limit), has_limit=True, block_i=block_i, num_warps=4,
        )  # fmt: skip
    return out


def swiglu_oai_split_mxfp8(gate_up, alpha, beta, limit):
    """Split ``[gate | up]`` BF16 ``[M, 2I]`` -> its BF16 activation as E4M3 ``[M, I]`` and row-major E8M0
    ``[M, I / 32]`` (uint8), in one kernel."""
    rows, two_i = gate_up.shape
    groups = two_i // 64
    out = torch.empty((rows, two_i // 2), dtype=FP8_DTYPE, device=gate_up.device)
    scales = torch.empty((rows, groups), dtype=torch.uint8, device=gate_up.device)
    block_groups = 32 if groups >= 96 else 16
    if rows:
        _swiglu_oai_mxfp8_kernel[(rows, triton.cdiv(groups, block_groups))](
            gate_up, out, scales, groups, gate_up.stride(0), out.stride(0), scales.stride(0),
            float(alpha), float(beta), float(limit), has_limit=True, BLOCK_GROUPS=block_groups,
            num_warps=4,
        )  # fmt: skip
    return out, scales


def mxfp8_linear(x_q, x_s, w, w_s):
    """AITER's group-32 GEMM on a (16, 16)-preshuffled MXFP8 1x32 weight, BF16 out."""
    from aiter import dtypes, gemm_a8w8_blockscale

    e8 = torch.float8_e8m0fnu
    return gemm_a8w8_blockscale(
        x_q, w, x_s.view(e8), w_s.view(e8), dtype=dtypes.bf16, isBpreshuffled=True
    )


def shared_expert(x, w1, w1_s, w2, w2_s, *, alpha=1.702, beta=1.0, limit=7.0):
    """MiniMax M3, BF16 ``[T, H]`` -> BF16 ``[T, H]``. ``w1`` / ``w2``: E4M3 in the (16, 16) preshuffle; ``w1_s`` /
    ``w2_s``: uint8 E8M0 ``[N, K / 32]`` row-major."""
    xq, xs = quantize_fp8(x)
    aq, as_ = swiglu_oai_split_mxfp8(mxfp8_linear(xq, xs, w1, w1_s), alpha, beta, limit)
    return mxfp8_linear(aq, as_, w2, w2_s)


def mxfp4_linear(x, w, w_s, kernel=""):
    """AITER's per_1x32 FP4 quant of ``x`` and ``gemm_a4w4`` on a (16, 16)-preshuffled MXFP4 weight with
    ``e8m0_shuffle``d 1x32 scales, into a 32-row padded BF16 buffer. ``kernel``: that F4GEMM kernel instead of
    AITER's pick."""
    from aiter import QuantType, dtypes, gemm_a4w4, gemm_a4w4_asm
    from aiter.ops.quant import get_hip_quant

    xq, xs = get_hip_quant(QuantType.per_1x32)(
        x, quant_dtype=dtypes.fp4x2, scale=None, shuffle=True
    )
    m = x.shape[0]
    y = torch.empty(
        ((m + 31) // 32 * 32, w.shape[0]), dtype=torch.bfloat16, device=x.device
    )
    if kernel:
        gemm_a4w4_asm(xq, w, xs, w_s, y, kernel, None, 1.0, 0.0, True, 0)
        return y[:m]
    return gemm_a4w4(xq, w, xs, w_s, y)[:m]


def shared_expert_fp4(
    x, w1, w1_s, w2, w2_s, *, alpha=1.702, beta=1.0, limit=7.0, kernel=""
):
    """MiniMax M3's MXFP4 checkpoint, BF16 ``[T, H]`` -> BF16 ``[T, H]`` (weights from :func:`atom_fp4_weights`).
    ``kernel``: both GEMMs on that F4GEMM kernel."""
    act = swiglu_oai_split(mxfp4_linear(x, w1, w1_s, kernel), alpha, beta, limit)
    return mxfp4_linear(act, w2, w2_s, kernel)


def atom_fp4_weights(w1, w1_s, w2, w2_s):
    """Row-major packed E2M1 weights and 1x32 scales as ATOM loads them for :func:`shared_expert_fp4`."""
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    w = [
        shuffle_weight(t.contiguous().view(dtypes.fp4x2), layout=(16, 16))
        for t in (w1, w2)
    ]
    s = [
        fp4_utils.e8m0_shuffle(t.contiguous().view(dtypes.fp8_e8m0))
        for t in (w1_s, w2_s)
    ]
    return w[0], s[0], w[1], s[1]


@triton.jit
def _situ_and_mul_kernel(
    x_ptr,
    y_ptr,
    D,
    stride_xm,
    stride_ym,
    beta,
    inv_beta,
    linear_beta,
    inv_linear_beta,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < D
    g = tl.load(x_ptr + row * stride_xm + col, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row * stride_xm + D + col, mask=mask, other=0.0).to(tl.float32)
    y = beta * (2.0 * tl.sigmoid(2.0 * g * inv_beta) - 1.0) * tl.sigmoid(g)
    y = y * (linear_beta * (2.0 * tl.sigmoid(2.0 * u * inv_linear_beta) - 1.0))
    tl.store(y_ptr + row * stride_ym + col, y.to(y_ptr.dtype.element_ty), mask=mask)


def situ_and_mul(x, beta=4.0, linear_beta=25.0):
    """``[M, 2D]`` (gate | up) -> ``[M, D]`` in ``x``'s dtype."""
    m, d = x.shape[0], x.shape[1] // 2
    y = torch.empty((m, d), dtype=x.dtype, device=x.device)
    b, lb = float(beta), float(linear_beta)
    _situ_and_mul_kernel[(m, triton.cdiv(d, 1024))](
        x, y, d, x.stride(0), y.stride(0), b, 1.0 / b, lb, 1.0 / lb, BLOCK=1024
    )
    return y


@functools.cache
def _tuned_bf16(m, n, k):
    """Gives ``m`` rows of an ``[n, k]`` BF16 GEMM AITER's tuned kernel for ``m``, else the one for the next larger row
    count (AITER would fall back to torch)."""
    from aiter import tuned_gemm as tg
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    bf16 = "torch.bfloat16"
    head = (get_gfx_runtime(), get_cu_num())
    tail = (n, k, False, bf16, bf16, False, False)
    cfg = tg.get_GEMM_A16W16_config_()
    rows = {q[2]: v for q, v in cfg.items() if q[:2] == head and q[3:] == tail}
    if rows:
        cfg.setdefault(
            (*head, m, *tail), rows[min((t for t in rows if t >= m), default=max(rows))]
        )


def bf16_linear(x, w):
    from aiter.tuned_gemm import tgemm

    _tuned_bf16(x.shape[0], *w.shape)
    return tgemm.mm(x, w, None, otype=torch.bfloat16)


def shared_expert_bf16(x, w1, w2, *, beta=4.0, linear_beta=25.0):
    """Kimi K3: BF16 ``x`` ``[T, hidden]``, ``w1`` ``[2 * inter, hidden]`` (gate | up), ``w2`` ``[hidden, inter]``."""
    return bf16_linear(situ_and_mul(bf16_linear(x, w1), beta, linear_beta), w2)
