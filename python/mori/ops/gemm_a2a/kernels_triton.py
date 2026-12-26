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
"""The fp8 GEMMs of the all-to-all in Triton, on the cco fusion hooks.

The Triton counterpart of the op's FlyDSL GEMM (``kernels_fused.py``): one
Triton kernel per quantisation the op takes, so a FlyDSL run and a Triton run of
the same ``quant`` multiply the same operands into the same BF16 C, staged the
same way, with the same tail.

==========  =================================  ======================
quant       Triton kernel                      scales (A, B)
==========  =================================  ======================
ptpc        ``_gemm_a8w8_kernel``              fp32 ``[M]``, ``[N]``
blockscale  ``_gemm_a8w8_blockscale_kernel``   fp32 1x128, 128x128
mxfp8       ``_gemm_afp8wfp8_kernel``          ue8m0 1x32, 32x32
==========  =================================  ======================

Each kernel is aiter 99211b6f4's (``ops/triton/_triton_kernels/gemm/basic/``),
copied unchanged except the lines marked ``[cco]``:

0. at entry, ``cco.fusion_credit_begin``: block 0 posts the recv-reuse credit
   to every peer;
1. the tile walk: ``cco.fusion_gemm_a2a_tile_m`` / ``_tile_n`` -- destinations
   rotated by rank, so every link streams from the start -- in place of the
   kernel's order, or with ``order="own"`` the kernel's order stays: the tail is
   keyed by the tile;
2. where C goes: with ``STAGED``, destination ``dest``'s ``[M, shard_n]`` slab of
   the staging region (``c_ptr`` is the window's base), or this rank's own recv
   slot for its own columns -- the op's ``[dst][M][shard_n]`` map;
3. the epilogue tail: ``cco.fusion_gemm_a2a_tile_done`` after the kernel's store: the
   count on ``(dest, chunk)`` over the chunk plan, then the chunk's put to
   ``dest`` behind ``dest``'s credit and submit lock. Fused, the store is
   write-through and the tail fences nothing by default on gfx942 and gfx950
   (``WRITE_THROUGH_ARCHS``), as the FlyDSL kernel's (``peer_uncached``,
   ``fence``), where the compiled C stores are checked before they run.

``FUSE=False`` with ``STAGED`` is the split path's GEMM; ``FUSE=False`` without
it compiles the kernel as shipped (GEMM only). B is the plain ``[N, K]`` weight
and the scales go in through their strides. The launch configuration is the
kernel's tuned one for the shape, or on gfx950 mori's ptpc tile where it fits
(``gemm_a2a_config``); the window's row tile (which the chunk plan counts in) is
whole ``BLOCK_SIZE_M`` tiles of it, and its ``BLOCK_SIZE_N`` has to divide
``shard_n``.
"""

import re
import warnings

import triton
import triton.language as tl

from mori.cco.device.fusion import MAX_PLAN_CHUNKS, PRODUCER_FENCES, chunk_plan_args
from mori.ir.triton import cco
from mori.ops.gemm_ar.kernels_triton_bf16 import (
    _check_stream,
    _num_xcds,
    pid_grid,
    remap_xcd,
)
from mori.ops.gemm_ar.kernels_triton_fp8 import MX_BLOCK, SCALE_BLOCK, fp8_config

#: The op's quantisations, each with the Triton kernel it runs.
QUANTS = ("ptpc", "blockscale", "mxfp8")


# ---- gemm_a8w8.py: copied unchanged except the [cco] lines ----
@triton.heuristics(
    {
        "EVEN_K": lambda args: (args["K"] % args["BLOCK_SIZE_K"] == 0)
        and (args["SPLITK_BLOCK_SIZE"] % args["BLOCK_SIZE_K"] == 0)
        and (args["K"] % args["SPLITK_BLOCK_SIZE"] == 0),
    }
)
@triton.jit
def _gemm_a8w8_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    a_scale_ptr,
    b_scale_ptr,
    bias_ptr,
    c_ptr,
    # Matrix dimensions
    M,
    N,
    K,
    # The stride variables represent how much to increase the ptr by when
    # moving by 1 element in a particular dimension. E.g. `stride_am` is
    # how much to increase `a_ptr` by to get the element one row down
    # (A has M rows).
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    dev_comm,  # [cco]
    win,  # [cco]
    # Meta-parameters
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    cache_modifier: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    # [cco] the fusion: A2aConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    CREDIT: tl.constexpr,
    STAGED: tl.constexpr,
    SELF_TO_RECV: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    NBP: tl.constexpr,
    N_STRIPE: tl.constexpr,
    SHARD_N: tl.constexpr,
    CHUNKS: tl.constexpr,
    PLAN0: tl.constexpr,
    PLAN1: tl.constexpr,
    PLAN2: tl.constexpr,
    PLAN3: tl.constexpr,
    ROW_TILE_BYTES: tl.constexpr,
    RECV_OFF: tl.constexpr,
    STAGING_OFF: tl.constexpr,
    CAP_SLAB_BYTES: tl.constexpr,
    COUNTER_OFF: tl.constexpr,
    LOCK_OFF: tl.constexpr,
    CREDIT_OFF: tl.constexpr,
    FLAG_OFF: tl.constexpr,
    QUEUES: tl.constexpr,
    EMIT_PUT: tl.constexpr,
    CTR_ACQ_REL: tl.constexpr,
    C_CACHE: tl.constexpr,
    FENCE: tl.constexpr,
):
    """
    Note: this is Triton jited function and not meant to be called directly. Call gemm_a8w8 instead.

    Computes the 8 bit matmul C = A x B, applies a conversion scale and optionally adds a bias to
    the result.
    The conversion scale is received in the form of two 1D tensors that are multiplied and form a
    2D one before being applied.

    Key parameters:
    - A: Matrix A with shape (M, K).
    - B: Matrix B with shape (K, N).
    - C: Matrix C with shape (M, N) if NUM_KSPLIT==1, (NUM_KSPLIT, M, N) otherwise.
    - A_scale: First scale tensor with shape (M, 1).
    - B_scale: Second scale tensor with shape (1, N).
    - Bias: Bias tensor with shape (1, N).
    """

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    grid_mn = num_pid_m * num_pid_n
    pid_unified = tl.program_id(axis=0)
    if FUSE and CREDIT:
        # [cco] hook 0: the recv-reuse credit; block 0 posts it to every peer.
        cco.fusion_credit_begin(
            win=win, rank=RANK, ws=WS, credit_off=CREDIT_OFF, flag_off=FLAG_OFF
        )
    if FUSE and not OWN_ORDER:
        pid_k = pid_unified % NUM_KSPLIT  # [cco]
        # [cco] hook 1: the destination-rotated walk (a stripe of a
        # destination's shard, then the next destination), in place of the
        # kernel's own order (NUM_KSPLIT is 1).
        pid_m = cco.fusion_gemm_a2a_tile_m(
            linear=pid_unified, nbp=NBP, ws=WS, rank=RANK, stripe=N_STRIPE
        )
        pid_n = cco.fusion_gemm_a2a_tile_n(
            linear=pid_unified, nbp=NBP, ws=WS, rank=RANK, stripe=N_STRIPE
        )
    else:  # [cco] the kernel's own order, below
        # remap so that XCDs get continous chunks of pids (of CHUNK_SIZE).
        pid_unified = remap_xcd(pid_unified, grid_mn * NUM_KSPLIT, NUM_XCDS=NUM_XCDS)

        pid_k = pid_unified % NUM_KSPLIT
        pid = pid_unified // NUM_KSPLIT

        if NUM_KSPLIT == 1:
            pid_m, pid_n = pid_grid(
                pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M
            )
        else:
            pid_m = pid // num_pid_n
            pid_n = pid % num_pid_n

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(pid_k >= 0)

    split_k_start = pid_k * SPLITK_BLOCK_SIZE
    if split_k_start < K:

        # Create pointers for first block of A and B input matrices
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        offs_k_split = split_k_start + offs_k
        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        a_ptrs = a_ptr + (
            offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak
        )
        b_ptrs = b_ptr + (
            offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        )

        # Create pointers for the scale tensors and load them
        a_scale = tl.load(a_scale_ptr + offs_am)
        b_scale = tl.load(b_scale_ptr + offs_bn)

        acc_dtype = tl.float32 if c_ptr.type.element_ty != tl.int8 else tl.int32
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)

        split_k_end = tl.minimum(split_k_start + SPLITK_BLOCK_SIZE, K)
        k_span = split_k_end - split_k_start
        num_k_iter = tl.cdiv(k_span, BLOCK_SIZE_K)

        for k in range(num_k_iter):
            if EVEN_K:
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs, cache_modifier=cache_modifier)
            else:
                a = tl.load(
                    a_ptrs, mask=offs_k[None, :] < k_span - k * BLOCK_SIZE_K, other=0.0
                )
                b = tl.load(
                    b_ptrs,
                    mask=offs_k[:, None] < k_span - k * BLOCK_SIZE_K,
                    other=0.0,
                    cache_modifier=cache_modifier,
                )

            accumulator += tl.dot(a, b)

            # Advance the ptrs to the next K block.
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        # Apply scale
        accumulator *= a_scale[:, None] * b_scale[None, :]

        # Add bias (only when not splitting K; bias is added after reduce)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_bn)
            accumulator = accumulator.to(bias_ptr.type.element_ty) + bias[None, :]

        c = accumulator.to(c_ptr.type.element_ty)

        # Write back the block of the output matrix C with masks.
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if STAGED:
            # [cco] where C goes: destination dest's [M, shard_n] slab of the
            # staging region -- or, for this rank's own columns, straight into
            # its recv slot -- with c_ptr the window's base. A tile never
            # straddles two destinations (shard_n is whole N tiles).
            dest = (pid_n * BLOCK_SIZE_N) // SHARD_N
            slab = STAGING_OFF // 2 + dest.to(tl.int64) * (CAP_SLAB_BYTES // 2)
            if SELF_TO_RECV:
                slab = tl.where(dest == RANK, RECV_OFF // 2, slab)
            c_ptrs = (
                c_ptr
                + slab
                + offs_cm[:, None].to(tl.int64) * SHARD_N
                + (offs_cn[None, :] - dest * SHARD_N)
            )
        else:  # [cco] the kernel's C, below
            c_ptrs = (
                c_ptr
                + stride_cm * offs_cm[:, None]
                + stride_cn * offs_cn[None, :]
                + pid_k.to(tl.int64) * stride_ck
            )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        # [cco] C_CACHE ".wt" when fused: write-through (sc0|sc1), so the
        # tail's vmcnt wait is the publication
        tl.store(c_ptrs, c, mask=c_mask, cache_modifier=C_CACHE)
        if FUSE:
            # [cco] hook 2: the epilogue tail. Block-cooperative -- every
            # thread calls it, after its stores of this tile: the count on
            # (dest, chunk) over the chunk plan, then the chunk's put to dest,
            # behind dest's credit and submit lock.
            cco.fusion_gemm_a2a_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                block_n=pid_n,
                rank=RANK,
                nbp=NBP,
                chunks=CHUNKS,
                plan0=PLAN0,
                plan1=PLAN1,
                plan2=PLAN2,
                plan3=PLAN3,
                row_tile_bytes=ROW_TILE_BYTES,
                recv_off=RECV_OFF,
                staging_off=STAGING_OFF,
                cap_slab_bytes=CAP_SLAB_BYTES,
                counter_off=COUNTER_OFF,
                lock_off=LOCK_OFF,
                credit_off=CREDIT_OFF,
                flag_off=FLAG_OFF,
                queues=QUEUES,
                credit=CREDIT,
                emit_put=EMIT_PUT,
                ctr_acq_rel=CTR_ACQ_REL,
                fence=FENCE,
            )


# ---- gemm_a8w8_blockscale.py: copied unchanged except the [cco] lines ----
@triton.heuristics(
    {
        "EVEN_K": lambda args: args["K"] % args["BLOCK_SIZE_K"] == 0,
        "EVEN_SPLITK": lambda args: args["NUM_KSPLIT"] * args["SPLITK_BLOCK_SIZE"]
        == args["K"],
    }
)
@triton.jit
def _gemm_a8w8_blockscale_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    # Matrix dimensions
    M,
    N,
    K,
    # The stride variables represent how much to increase the ptr by when
    # moving by 1 element in a particular dimension. E.g. `stride_am` is
    # how much to increase `a_ptr` by to get the element one row down
    # (A has M rows).
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    stride_ascale_m,
    stride_ascale_k,
    stride_bscale_k,
    stride_bscale_n,
    dev_comm,  # [cco]
    win,  # [cco]
    # Meta-parameters
    GROUP_K: tl.constexpr,
    GROUP_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_SPLITK: tl.constexpr,
    cache_modifier: tl.constexpr,
    num_stages: tl.constexpr,
    # [cco] the fusion: A2aConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    CREDIT: tl.constexpr,
    STAGED: tl.constexpr,
    SELF_TO_RECV: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    NBP: tl.constexpr,
    N_STRIPE: tl.constexpr,
    SHARD_N: tl.constexpr,
    CHUNKS: tl.constexpr,
    PLAN0: tl.constexpr,
    PLAN1: tl.constexpr,
    PLAN2: tl.constexpr,
    PLAN3: tl.constexpr,
    ROW_TILE_BYTES: tl.constexpr,
    RECV_OFF: tl.constexpr,
    STAGING_OFF: tl.constexpr,
    CAP_SLAB_BYTES: tl.constexpr,
    COUNTER_OFF: tl.constexpr,
    LOCK_OFF: tl.constexpr,
    CREDIT_OFF: tl.constexpr,
    FLAG_OFF: tl.constexpr,
    QUEUES: tl.constexpr,
    EMIT_PUT: tl.constexpr,
    CTR_ACQ_REL: tl.constexpr,
    C_CACHE: tl.constexpr,
    FENCE: tl.constexpr,
):
    """
    Note: this is Triton jited function and not meant to be called directly. Call gemm_a8w8_blockscale function
    below

    Computes the 8 bit matmul C = A x B using the block-scale quantization approach.

    Key parameters:
    - A: Matrix A with shape (M, K).
    - B: Matrix B with shape (K, N).
    - C: Matrix C with shape (M, N).
    - A_scale: Scale tensor for A with shape (M, *scale_k).
    - B_scale: Scale tensor for B with shape (*scale_k, **scale_n).

    *scale_k = (K + GROUP_K - 1) // GROUP_K
    **scale_n = (N + GROUP_N - 1) // GROUP_N

    For this kernel implementation, GROUP_K must equal BLOCK_K.
    """

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_ck > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)
    tl.assume(stride_ascale_m > 0)
    tl.assume(stride_ascale_k > 0)
    tl.assume(stride_bscale_k > 0)
    tl.assume(stride_bscale_n > 0)

    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    pid_unified = tl.program_id(axis=0)
    if FUSE and CREDIT:
        # [cco] hook 0: the recv-reuse credit; block 0 posts it to every peer.
        cco.fusion_credit_begin(
            win=win, rank=RANK, ws=WS, credit_off=CREDIT_OFF, flag_off=FLAG_OFF
        )
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if FUSE and not OWN_ORDER:  # [cco]
        # [cco] hook 1: the destination-rotated walk (a stripe of a
        # destination's shard, then the next destination), in place of the
        # kernel's own order (NUM_KSPLIT is 1).
        pid_m = cco.fusion_gemm_a2a_tile_m(
            linear=pid_unified, nbp=NBP, ws=WS, rank=RANK, stripe=N_STRIPE
        )
        pid_n = cco.fusion_gemm_a2a_tile_n(
            linear=pid_unified, nbp=NBP, ws=WS, rank=RANK, stripe=N_STRIPE
        )
    elif NUM_KSPLIT == 1:  # [cco] was: if
        pid_m, pid_n = pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M)
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(pid_k >= 0)

    if (pid_k * SPLITK_BLOCK_SIZE) < K:

        # SPLITK_BLOCK_SIZE = tl.cdiv(K, NUM_KSPLIT)
        num_k_iter = tl.cdiv(SPLITK_BLOCK_SIZE, BLOCK_SIZE_K)
        # ^ Number of K blocks within our split-K partition

        # Create pointers for first block of A and B input matrices
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        offs_k_split = pid_k * SPLITK_BLOCK_SIZE + offs_k
        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        a_ptrs = a_ptr + (
            offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak
        )
        b_ptrs = b_ptr + (
            offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        )

        # Create pointers for the scales
        offs_k_scale = (pid_k * SPLITK_BLOCK_SIZE) // GROUP_K
        a_scale_ptrs = (
            a_scale_ptr + offs_am * stride_ascale_m + offs_k_scale * stride_ascale_k
        )
        offs_b_scale_n = offs_bn // GROUP_N
        b_scale_ptrs = (
            b_scale_ptr
            + offs_k_scale * stride_bscale_k
            + offs_b_scale_n * stride_bscale_n
        )
        offs_ks_step = BLOCK_SIZE_K // GROUP_K

        acc_dtype = tl.float32 if c_ptr.type.element_ty != tl.int8 else tl.int32
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)

        k_end = (pid_k + 1) * num_k_iter
        if not EVEN_SPLITK:
            # SPLITK_BLOCK_SIZE is rounded up, so the last split can run past K
            k_end = tl.minimum(k_end, tl.cdiv(K, BLOCK_SIZE_K))
        for k in tl.range(pid_k * num_k_iter, k_end, num_stages=num_stages):
            # Load the next block of A and B, generate a mask by checking the K dimension.
            # If it is out of bounds, set it to 0.
            if EVEN_K:
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs, cache_modifier=cache_modifier)
            else:
                a = tl.load(
                    a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0
                )
                b = tl.load(
                    b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0
                )

            a_scale = tl.load(a_scale_ptrs)
            b_scale = tl.load(b_scale_ptrs)

            # Perform dot operation and apply scale
            accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]

            # Advance the ptrs to the next K block.
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

            a_scale_ptrs += offs_ks_step * stride_ascale_k
            b_scale_ptrs += offs_ks_step * stride_bscale_k

        c = accumulator.to(c_ptr.type.element_ty)

        # Write back the block of the output matrix C with masks.
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        if STAGED:
            # [cco] where C goes: destination dest's [M, shard_n] slab of the
            # staging region -- or, for this rank's own columns, straight into
            # its recv slot -- with c_ptr the window's base. A tile never
            # straddles two destinations (shard_n is whole N tiles).
            dest = (pid_n * BLOCK_SIZE_N) // SHARD_N
            slab = STAGING_OFF // 2 + dest.to(tl.int64) * (CAP_SLAB_BYTES // 2)
            if SELF_TO_RECV:
                slab = tl.where(dest == RANK, RECV_OFF // 2, slab)
            c_ptrs = (
                c_ptr
                + slab
                + offs_cm[:, None].to(tl.int64) * SHARD_N
                + (offs_cn[None, :] - dest * SHARD_N)
            )
        else:  # [cco] the kernel's C, below
            c_ptrs = (
                c_ptr
                + stride_cm * offs_cm[:, None]
                + stride_cn * offs_cn[None, :]
                + pid_k.to(tl.int64) * stride_ck
            )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        # [cco] C_CACHE ".wt" when fused: write-through (sc0|sc1), so the
        # tail's vmcnt wait is the publication
        tl.store(c_ptrs, c, mask=c_mask, cache_modifier=C_CACHE)
        if FUSE:
            # [cco] hook 2: the epilogue tail. Block-cooperative -- every
            # thread calls it, after its stores of this tile: the count on
            # (dest, chunk) over the chunk plan, then the chunk's put to dest,
            # behind dest's credit and submit lock.
            cco.fusion_gemm_a2a_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                block_n=pid_n,
                rank=RANK,
                nbp=NBP,
                chunks=CHUNKS,
                plan0=PLAN0,
                plan1=PLAN1,
                plan2=PLAN2,
                plan3=PLAN3,
                row_tile_bytes=ROW_TILE_BYTES,
                recv_off=RECV_OFF,
                staging_off=STAGING_OFF,
                cap_slab_bytes=CAP_SLAB_BYTES,
                counter_off=COUNTER_OFF,
                lock_off=LOCK_OFF,
                credit_off=CREDIT_OFF,
                flag_off=FLAG_OFF,
                queues=QUEUES,
                credit=CREDIT,
                emit_put=EMIT_PUT,
                ctr_acq_rel=CTR_ACQ_REL,
                fence=FENCE,
            )


# ---- gemm_afp8wfp8.py: copied unchanged except the [cco] lines ----
@triton.jit
def _tile_on_xcd(N: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, SPLITS: tl.constexpr):
    """(pid_m, pid_n, tile, split) of a 1D grid, all splits of a tile on one XCD.

    CTAs go to XCDs by pid % 8, a multiple of every gfx950 XCD count.
    """
    pid = tl.program_id(0)
    tile = (pid // 8 // SPLITS) * 8 + pid % 8
    grid_n: tl.constexpr = (N + BLOCK_SIZE_N - 1) // BLOCK_SIZE_N
    return tile // grid_n, tile % grid_n, tile, pid // 8 % SPLITS


@triton.jit
def _sum_splits_on_xcd(
    partial, c_ptrs, mask, slot, counter, split, SPLITS: tl.constexpr
):
    """The tile's last CTA to arrive sums its splits in split order.

    The splits share one XCD's L2, so a completed store is visible without an
    agent-scope release and its L2 writeback.
    """
    BM: tl.constexpr = partial.shape[0]
    BN: tl.constexpr = partial.shape[1]
    local = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
    tl.store(slot + split * BM * BN + local, partial)
    # debug_barrier is a bare s_barrier: drain this wave's stores first.
    tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)", "=v,v", [split], dtype=tl.int32, is_pure=False, pack=1
    )
    tl.debug_barrier()
    if tl.atomic_add(counter, 1, sem="acq_rel", scope="cta") == SPLITS - 1:
        total = tl.zeros((BM, BN), tl.float32)
        for s in tl.static_range(SPLITS):
            # .cv skips this CU's L1, which never saw the other splits.
            total += tl.load(slot + s * BM * BN + local, cache_modifier=".cv")
        tl.store(c_ptrs, total.to(c_ptrs.dtype.element_ty), mask)
        tl.store(counter, 0)


@triton.heuristics(
    {
        "EVEN_K": lambda args: (args["K"] % args["BLOCK_SIZE_K"] == 0),
        "BROADCAST_A": lambda args: args["M"] == 1,
    }
)
@triton.jit
def _gemm_afp8wfp8_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scales_ptr,
    b_scales_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bsn,
    stride_bsk,
    dev_comm,  # [cco]
    win,  # [cco]
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    A_SCALE_K_GROUP: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    BROADCAST_A: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr,
    waves_per_eu: tl.constexpr,
    matrix_instr_nonkdim: tl.constexpr,
    cache_modifier: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    # [cco] the fusion: A2aConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    CREDIT: tl.constexpr,
    STAGED: tl.constexpr,
    SELF_TO_RECV: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    NBP: tl.constexpr,
    N_STRIPE: tl.constexpr,
    SHARD_N: tl.constexpr,
    CHUNKS: tl.constexpr,
    PLAN0: tl.constexpr,
    PLAN1: tl.constexpr,
    PLAN2: tl.constexpr,
    PLAN3: tl.constexpr,
    ROW_TILE_BYTES: tl.constexpr,
    RECV_OFF: tl.constexpr,
    STAGING_OFF: tl.constexpr,
    CAP_SLAB_BYTES: tl.constexpr,
    COUNTER_OFF: tl.constexpr,
    LOCK_OFF: tl.constexpr,
    CREDIT_OFF: tl.constexpr,
    FLAG_OFF: tl.constexpr,
    QUEUES: tl.constexpr,
    EMIT_PUT: tl.constexpr,
    CTR_ACQ_REL: tl.constexpr,
    C_CACHE: tl.constexpr,
    FENCE: tl.constexpr,
    B_SCALE_N_GROUP: tl.constexpr = 128,
    B_SCALE_K_GROUP: tl.constexpr = 128,
    N_FIRST: tl.constexpr = False,
    FUSED_SPLITS: tl.constexpr = 1,
    ws_ptr=None,
    cnt_ptr=None,
):
    """
    Kernel for computing the matmul C = A x B.
    A and B inputs are FP8 e4m3 (1 byte per element).
    A_scales are e8m0 (uint8) with shape (M, K // A_SCALE_K_GROUP), where
    A_SCALE_K_GROUP is 32 for MX activations or 128 for blockscale activations;
    coarser-than-32 scales are broadcast to the 32-element groups tl.dot_scaled
    requires. The caller folds a transposed scale buffer into stride_asm /
    stride_ask, so both layouts are handled here identically.
    B_scales are stored compact e8m0 (uint8) with shape (ceil(N / B_SCALE_N_GROUP), K // B_SCALE_K_GROUP),
    representing configurable weight blocks. Broadcast inside kernel to (N, K // 32).
    A has shape (M, K), B has shape (K, N) and C has shape (M, N).
    Output dtype is determined by c_ptr (bf16, fp16, or fp32).
    When NUM_KSPLIT > 1, K is split into NUM_KSPLIT partitions of
    SPLITK_BLOCK_SIZE elements and the partial result for partition pid_k is
    written to c_ptr + pid_k * stride_ck; a downstream reduce kernel sums them.
    With FUSED_SPLITS > 1, the last CTA combines FP32 partials in this launch.
    """
    if FUSE:
        # [cco] the tail publishes the tile's own C store; FUSED_SPLITS > 1 stores
        # C in _sum_splits_on_xcd instead.
        tl.static_assert(FUSED_SPLITS == 1, "the fused tail needs FUSED_SPLITS == 1")

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)
    tl.assume(stride_asm > 0)
    tl.assume(stride_ask > 0)
    tl.assume(stride_bsk > 0)
    tl.assume(stride_bsn > 0)

    GRID_MN = tl.cdiv(M, BLOCK_SIZE_M) * tl.cdiv(N, BLOCK_SIZE_N)

    pid_unified = tl.program_id(axis=0)
    if FUSE and CREDIT:
        # [cco] hook 0: the recv-reuse credit; block 0 posts it to every peer.
        cco.fusion_credit_begin(
            win=win, rank=RANK, ws=WS, credit_off=CREDIT_OFF, flag_off=FLAG_OFF
        )
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if FUSE and not OWN_ORDER:  # [cco]
        # [cco] hook 1: the destination-rotated walk (a stripe of a
        # destination's shard, then the next destination), in place of the
        # kernel's own order (NUM_KSPLIT is 1).
        pid_m = cco.fusion_gemm_a2a_tile_m(
            linear=pid_unified, nbp=NBP, ws=WS, rank=RANK, stripe=N_STRIPE
        )
        pid_n = cco.fusion_gemm_a2a_tile_n(
            linear=pid_unified, nbp=NBP, ws=WS, rank=RANK, stripe=N_STRIPE
        )
    elif FUSED_SPLITS > 1:  # [cco] was: if
        pid_m, pid_n, tile, pid_k = _tile_on_xcd(N, BLOCK_SIZE_N, FUSED_SPLITS)
        if pid_m * BLOCK_SIZE_M >= M:
            return
    elif N_FIRST:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    elif NUM_KSPLIT == 1:
        pid = remap_xcd(pid, GRID_MN, NUM_XCDS=NUM_XCDS)
        pid_m, pid_n = pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M)
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(pid_k >= 0)

    # Scale group sizes
    SCALE_GROUP_SIZE: tl.constexpr = 32  # A: per 32 elements along K
    tl.static_assert(BLOCK_SIZE_K >= 64 and BLOCK_SIZE_K % 32 == 0)
    tl.static_assert(SPLITK_BLOCK_SIZE % BLOCK_SIZE_K == 0)

    if (pid_k * SPLITK_BLOCK_SIZE) < K:
        # K-block iteration range for this split (absolute block indices).
        num_k_iter = tl.cdiv(SPLITK_BLOCK_SIZE, BLOCK_SIZE_K)

        # Create pointers for first block of A and B input matrices. The K
        # offset is the absolute start of this split's K range.
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        offs_k_split = pid_k * SPLITK_BLOCK_SIZE + offs_k
        # Preserve the original M=1 broadcast layout; other tiles use masked
        # rows rather than runtime modulo, avoiding repeated padded loads.
        if BROADCAST_A:
            offs_am = tl.full((BLOCK_SIZE_M,), 0, tl.int32)
        else:
            offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        a_ptrs = a_ptr + (
            offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak
        )
        b_ptrs = b_ptr + (
            offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        )

        # A-scale row offsets. The K index is computed per-iteration below from
        # absolute K, so a scale group coarser than 32 is simply read by several
        # of the 32-element groups (and split-K addresses the right group).
        offs_asm = offs_am * stride_asm

        # Compact weight scales are broadcast by their logical N/K groups.
        # K indices are computed per-iteration below
        # using absolute K (so split-K naturally addresses the right b-scale block).
        offs_bsn = offs_bn // B_SCALE_N_GROUP  # (BLOCK_SIZE_N,)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        offs_scale_k_a = tl.arange(0, BLOCK_SIZE_K // SCALE_GROUP_SIZE)

        for k in range(
            pid_k * num_k_iter,
            tl.minimum((pid_k + 1) * num_k_iter, tl.cdiv(K, BLOCK_SIZE_K)),
        ):
            # K base for this iteration (in elements, absolute).
            k_base = k * BLOCK_SIZE_K

            # ---- Load A scales (BLOCK_SIZE_M, BLOCK_SIZE_K // 32) ----
            offs_ask = (k_base // SCALE_GROUP_SIZE + offs_scale_k_a) // (
                A_SCALE_K_GROUP // SCALE_GROUP_SIZE
            )  # (BLOCK_SIZE_K // 32,)
            a_scale_ptrs = (
                a_scales_ptr + offs_asm[:, None] + offs_ask[None, :] * stride_ask
            )
            if EVEN_K:
                a_scales = tl.load(a_scale_ptrs, mask=offs_am[:, None] < M, other=0)
            else:
                a_scale_mask = offs_scale_k_a[None, :] < (
                    K // SCALE_GROUP_SIZE - k * (BLOCK_SIZE_K // SCALE_GROUP_SIZE)
                )
                a_scales = tl.load(
                    a_scale_ptrs, mask=a_scale_mask & (offs_am[:, None] < M), other=0
                )

            # ---- Load and broadcast B scales (BLOCK_SIZE_N, BLOCK_SIZE_K // 32) ----
            offs_bsk = (k_base // SCALE_GROUP_SIZE + offs_scale_k_a) // (
                B_SCALE_K_GROUP // SCALE_GROUP_SIZE
            )  # (BLOCK_SIZE_K // 32,)
            b_scale_ptrs = (
                b_scales_ptr
                + offs_bsn[:, None] * stride_bsn
                + offs_bsk[None, :] * stride_bsk
            )
            if EVEN_K:
                b_scales = tl.load(
                    b_scale_ptrs,
                    mask=offs_bn[:, None] < N,
                    other=0,
                    cache_modifier=cache_modifier,
                )
            else:
                # OOB along K: load with the same mask as a-scales
                b_scale_mask = offs_scale_k_a[None, :] < (
                    K // SCALE_GROUP_SIZE - k * (BLOCK_SIZE_K // SCALE_GROUP_SIZE)
                )
                b_scales = tl.load(
                    b_scale_ptrs,
                    mask=b_scale_mask & (offs_bn[:, None] < N),
                    other=0,
                    cache_modifier=cache_modifier,
                )

            # ---- Load A, B data ----
            if EVEN_K:
                a = tl.load(a_ptrs, mask=offs_am[:, None] < M, other=0.0)
                b = tl.load(
                    b_ptrs,
                    mask=offs_bn[None, :] < N,
                    other=0.0,
                    cache_modifier=cache_modifier,
                )
            else:
                a = tl.load(
                    a_ptrs,
                    mask=(offs_k[None, :] < K - k * BLOCK_SIZE_K)
                    & (offs_am[:, None] < M),
                    other=0.0,
                )
                b = tl.load(
                    b_ptrs,
                    mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K)
                    & (offs_bn[None, :] < N),
                    other=0.0,
                    cache_modifier=cache_modifier,
                )

            accumulator = tl.dot_scaled(
                a, a_scales, "e4m3", b, b_scales, "e4m3", accumulator
            )

            # Advance the ptrs to the next K block (scale ptrs are rebuilt from
            # absolute K each iteration).
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        c = accumulator.to(c_ptr.type.element_ty)

        # Write back the block of the output matrix C with masks. For
        # NUM_KSPLIT > 1, each pid_k writes to a separate slab of c_ptr.
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        if STAGED:
            # [cco] where C goes: destination dest's [M, shard_n] slab of the
            # staging region -- or, for this rank's own columns, straight into
            # its recv slot -- with c_ptr the window's base. A tile never
            # straddles two destinations (shard_n is whole N tiles).
            dest = (pid_n * BLOCK_SIZE_N) // SHARD_N
            slab = STAGING_OFF // 2 + dest.to(tl.int64) * (CAP_SLAB_BYTES // 2)
            if SELF_TO_RECV:
                slab = tl.where(dest == RANK, RECV_OFF // 2, slab)
            c_ptrs = (
                c_ptr
                + slab
                + offs_cm[:, None].to(tl.int64) * SHARD_N
                + (offs_cn[None, :] - dest * SHARD_N)
            )
        else:  # [cco] the kernel's C, below
            c_ptrs = (
                c_ptr
                + stride_cm * offs_cm[:, None]
                + stride_cn * offs_cn[None, :]
                + pid_k.to(tl.int64) * stride_ck
            )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        if FUSED_SPLITS > 1:
            _sum_splits_on_xcd(
                accumulator,
                c_ptrs,
                c_mask,
                ws_ptr + tile * (FUSED_SPLITS * BLOCK_SIZE_M * BLOCK_SIZE_N),
                cnt_ptr + tile,
                pid_k,
                FUSED_SPLITS,
            )
        else:
            # [cco] C_CACHE ".wt" when fused: write-through (sc0|sc1), so the
            # tail's vmcnt wait is the publication
            tl.store(c_ptrs, c, mask=c_mask, cache_modifier=C_CACHE)
        if FUSE:
            # [cco] hook 2: the epilogue tail. Block-cooperative -- every
            # thread calls it, after its stores of this tile: the count on
            # (dest, chunk) over the chunk plan, then the chunk's put to dest,
            # behind dest's credit and submit lock.
            cco.fusion_gemm_a2a_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                block_n=pid_n,
                rank=RANK,
                nbp=NBP,
                chunks=CHUNKS,
                plan0=PLAN0,
                plan1=PLAN1,
                plan2=PLAN2,
                plan3=PLAN3,
                row_tile_bytes=ROW_TILE_BYTES,
                recv_off=RECV_OFF,
                staging_off=STAGING_OFF,
                cap_slab_bytes=CAP_SLAB_BYTES,
                counter_off=COUNTER_OFF,
                lock_off=LOCK_OFF,
                credit_off=CREDIT_OFF,
                flag_off=FLAG_OFF,
                queues=QUEUES,
                credit=CREDIT,
                emit_put=EMIT_PUT,
                ctr_acq_rel=CTR_ACQ_REL,
                fence=FENCE,
            )


def gemm_a2a_config(
    quant: str,
    M: int,
    N: int,
    K: int,
    *,
    world_size: int | None = None,
    n_stripe: int = 1,
) -> dict:
    """The tuned launch configuration for ``quant``'s GEMM of ``[M, K] x [N, K]^T``
    (``fp8_config``). Given ``world_size``, on gfx950 it is mori's ptpc tile where
    that tile is whole in a destination's ``N // world_size`` shard, ``n_stripe``
    (the hook walk's; 1 for the kernel's own order) divides the shard's N tiles
    and the tile is whole in ``M`` and ``K``."""
    if n_stripe < 1:
        raise ValueError(f"n_stripe must be 1 or more, got {n_stripe}")

    def fits(bm, bn, bk):
        if world_size is None or N % world_size:
            return False
        shard_n = N // world_size
        return not (shard_n % bn or shard_n // bn % n_stripe or M % bm or K % bk)

    return fp8_config(quant, M, N, K, fits=fits)


#: Where Triton compiles ``cache_modifier=".wt"`` stores to ``sc0 sc1``, which
#: write through to memory, so the fused GEMM's C stores alone publish C to the
#: copy engine: there ``peer_uncached`` defaults to True and ``fence`` to
#: ``"none"``. Checked in the fused kernels' AMDGCN, and in every compiled
#: kernel before it runs (``_stores_write_through``).
WRITE_THROUGH_ARCHS = ("gfx942", "gfx950")


def write_through_default() -> bool:
    """``peer_uncached``'s default: whether the current device is one of
    ``WRITE_THROUGH_ARCHS`` (False with no GPU, where nothing launches)."""
    try:
        target = triton.runtime.driver.active.get_current_target()
    except RuntimeError:  # no GPU driver, or no GPU
        return False
    arch = str(target.arch).split(":")[0]
    return target.backend == "hip" and arch in WRITE_THROUGH_ARCHS


def _stores_write_through(kernel) -> bool:
    """Whether every C store of the compiled fused ``kernel`` carries ``sc0 sc1``:
    with no fence they alone publish C. The kernel's own stores are its C
    stores; the tail's come from the linked bitcode, as global and flat stores.
    So every C store has to be a buffer store: a ``tt.store`` left in the TTGIR
    is a global one, which the AMDGCN cannot tell from the tail's. And every
    buffer store in the AMDGCN has to carry ``sc0 sc1``."""
    if re.search(r"\btt\.store\b", kernel.asm.get("ttgir", "tt.store")):
        return False
    stores = re.findall(r"^\s*buffer_store\S*[^\n]*", kernel.asm["amdgcn"], re.M)
    return bool(stores) and all(
        re.search(r"\bsc0\b", s) and re.search(r"\bsc1\b", s) for s in stores
    )


def _operand_key(t) -> tuple:
    """What of a launch operand can select the compiled kernel, and more: Triton
    specializes on its dtype, its address (alignment) and, on AMD, its storage
    size (a storage within 2 GB takes buffer ops); its shape and strides give
    the kernel's other arguments."""
    return (t.dtype, t.data_ptr(), t.untyped_storage().size(), t.shape, t.stride())


def compile_triton_gemm_a2a(
    cfg,
    rank: int,
    *,
    K: int,
    quant: str,
    fuse: bool = True,
    self_to_recv: bool = True,
    sdma_queues: int = 1,
    n_stripe: int = 1,
    war_credit: bool = True,
    emit_put: bool = True,
    ctr_order: str = "monotonic",
    config: dict | None = None,
    order: str = "hook",
    fence: str | None = None,
    peer_uncached: bool | None = None,
):
    """The Triton fp8 GEMM for ``quant``, with (``fuse=True``) or without the hooked
    all-to-all tail; staged into the window when ``cfg.staged``.

    Returns ``launch(A, B_T, C, A_scale, B_scale, c_m, c_n, dev_comm, win,
    stream=None)``, the FlyDSL kernel's signature, with ``launch.config``. ``C``
    is the window's base (a BF16 view of it) when ``cfg.staged``, else a plain
    ``[M, N]``. ``A`` / ``B_T`` are flat int8 views of fp8 ``[M, K]`` and the
    plain ``[N, K]`` weight; the scales are tensors in ``make_operands``' shapes.
    The kernel runs on torch's current stream; ``stream``, if given, has to be
    that one (``ValueError`` otherwise).
    The chunk plan is ``cfg.chunk_tiles``, counted in the window's row tiles
    (``cfg.block_m``, whole ``BLOCK_SIZE_M`` tiles of the config). ``config=None``
    is ``gemm_a2a_config``'s, with gfx950's tile only where ``cfg.block_m`` is
    whole tiles of it, staged or not. ``self_to_recv``, ``n_stripe``,
    ``war_credit``, ``ctr_order`` are the FlyDSL kernel's
    (``compile_fused_gemm_a2a``).

    ``peer_uncached`` and ``fence`` are the fused path's publication. On the
    ``WRITE_THROUGH_ARCHS`` (gfx942, gfx950) the defaults are the FlyDSL
    kernel's: C stored write-through (``cache_modifier=".wt"``, ``sc0 sc1``
    there) and no fence, the tail's ``s_waitcnt vmcnt(0)`` having waited for the
    stores to reach memory, where the copy engine reads them. Elsewhere, and
    with ``peer_uncached=False``, ``fence`` defaults to ``"leader"``: cached
    stores and thread 0's system fence on every tile, the publication before.
    ``fence`` takes ``cco_fusion_gemm_a2a_tile_done``'s other values
    (``PRODUCER_FENCES``) too; cached stores with ``fence="none"`` are correct
    only on an uncached window. ``fuse=False`` ignores both.

    Write-through, every compiled kernel's C stores are checked before it first
    runs, once per set of operands. Where they are not write-through and
    ``peer_uncached`` was not given, the launches fall back to cached stores,
    with a warning, and the fence given, or the leader fence; asked for
    (``peer_uncached=True``), or with ``fence="none"``, which needs it, they
    raise ``RuntimeError``. ``launch.publication`` is the
    ``(peer_uncached, fence)`` the next launch runs, fused, else None, and
    ``launch.publications`` the ones the launches ran, in the order they first
    ran: two where a fallback came after write-through launches.
    """
    import torch

    if quant not in QUANTS:
        raise ValueError(f"quant={quant!r} is not one of {QUANTS}")
    if order not in ("hook", "own"):
        raise ValueError(f"order={order!r} is not 'hook' or 'own'")
    if n_stripe < 1:
        raise ValueError(f"n_stripe must be 1 or more, got {n_stripe}")
    if ctr_order not in ("monotonic", "acq_rel"):
        raise ValueError(f"ctr_order must be monotonic or acq_rel, got {ctr_order!r}")
    # Where the C stores do not compile write-through, a defaulted write-through
    # falls back to cached stores with the fence given (none needs
    # write-through), or the leader fence.
    fallback = None
    if peer_uncached is None and fence != "none":
        fallback = fence or "leader"
    if peer_uncached is None:
        peer_uncached = fuse and write_through_default()
    if fence is None:
        fence = "none" if peer_uncached else "leader"
    if fence not in PRODUCER_FENCES:
        raise ValueError(
            f"fence must be one of {tuple(PRODUCER_FENCES)}, got {fence!r}"
        )
    if fuse and not cfg.staged:
        raise ValueError(
            "the fused path pushes from staging: build cfg with staged=True"
        )
    ws, M, N = cfg.world_size, cfg.m, cfg.n
    shard_n = cfg.shard_n
    if config is None:
        config = gemm_a2a_config(
            quant, M, N, K, world_size=ws, n_stripe=n_stripe if order == "hook" else 1
        )
        # cfg's row tile, staged or not: every mode of one cfg runs one tile
        if cfg.block_m % config["BLOCK_SIZE_M"]:
            config = gemm_a2a_config(quant, M, N, K)
    config = dict(config)
    BM, BN, BK = (config[k] for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"))
    if config.get("NUM_KSPLIT", 1) != 1 or config.get("FUSED_SPLITK"):
        raise ValueError(f"the config splits K ({config}); unsupported")
    if quant == "blockscale" and BK != SCALE_BLOCK:
        raise ValueError(f"the blockscale kernel needs BLOCK_SIZE_K=128, got {BK}")
    if shard_n % BN or K % BK or M % BM:
        raise ValueError(
            f"shard_n={shard_n}, K={K}, M={M} must be multiples of the config's "
            f"{BN}, {BK}, {BM}: a tile belongs to one destination's shard"
        )
    if cfg.staged and cfg.block_m % BM:
        raise ValueError(
            f"cfg.block_m={cfg.block_m} must be whole BLOCK_SIZE_M={BM} "
            f"tiles: the chunk plan counts the window's row tiles"
        )
    nbp = shard_n // BN
    if order == "hook" and fuse and nbp % n_stripe:
        raise ValueError(f"n_stripe={n_stripe} must divide the {nbp} N tiles per shard")
    # The plan in the kernel's row tiles: the window's, each cfg.block_m // BM of them.
    plan = tuple(t * (cfg.block_m // BM) for t in cfg.chunk_tiles) if fuse else ()
    if len(plan) > MAX_PLAN_CHUNKS:
        raise ValueError(f"a fused chunk plan has at most {MAX_PLAN_CHUNKS} chunks")
    p0, p1, p2, p3 = chunk_plan_args(plan) if fuse else (0, 0, 0, 0)
    hook = dict(
        FUSE=fuse,
        OWN_ORDER=order == "own",
        CREDIT=war_credit and fuse,
        STAGED=cfg.staged,
        SELF_TO_RECV=self_to_recv,
        RANK=rank,
        WS=ws,
        NBP=nbp,
        N_STRIPE=n_stripe,
        SHARD_N=shard_n,
        CHUNKS=len(plan) if fuse else 1,
        PLAN0=p0,
        PLAN1=p1,
        PLAN2=p2,
        PLAN3=p3,
        ROW_TILE_BYTES=BM * shard_n * 2,
        RECV_OFF=cfg.recv_slot_off(rank),
        STAGING_OFF=cfg.staging_off if cfg.staged else 0,
        CAP_SLAB_BYTES=cfg.cap_slab_bytes,
        COUNTER_OFF=cfg.counter_off,
        LOCK_OFF=cfg.lock_off,
        CREDIT_OFF=cfg.credit_off,
        FLAG_OFF=cfg.flag_off,
        QUEUES=sdma_queues,
        EMIT_PUT=1 if emit_put else 0,
        CTR_ACQ_REL=1 if ctr_order == "acq_rel" else 0,
        C_CACHE=".wt" if fuse and peer_uncached else "",
        FENCE=PRODUCER_FENCES[fence] if fuse else 0,
    )
    extern_libs = cco.get_extern_libs() if fuse else None
    num_xcds = _num_xcds()
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    kernel_config = {
        k: v
        for k, v in config.items()
        if k not in ("config_source", "GROUP_K", "GROUP_N")
    }
    launch_options = {
        k: config[k]
        for k in ("num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim")
        if k in config
    }
    kw = {} if extern_libs is None else {"extern_libs": extern_libs}
    checked = {}  # the compiled kernels whose C stores were checked, by id
    seen = set()  # the operand keys whose kernels were checked
    ran = []  # the publications the launches ran

    def _run(key, kernel, *args, **kwargs):
        # Write-through with no fence rests on the compiled C stores: check each
        # compiled kernel before it first runs. warmup finds (or compiles) the
        # kernel a call runs without launching it, at the cost of binding the
        # arguments a second time, so it runs once per key: the call's
        # operands, which fix the kernel's arguments, and so the kernel.
        if hook["C_CACHE"] and key not in seen:
            compiled = kernel.warmup(*args, grid=grid, **kwargs)
            if id(compiled) not in checked:
                if not _stores_write_through(compiled):
                    msg = (
                        "Triton did not compile the C stores write-through "
                        "(sc0 sc1) for this device"
                    )
                    if fallback is None:
                        raise RuntimeError(
                            f"{msg}: compile with peer_uncached=False and a fence"
                        )
                    warnings.warn(
                        f"{msg}: cached stores and fence {fallback!r} instead"
                    )
                    cached = dict(C_CACHE="", FENCE=PRODUCER_FENCES[fallback])
                    hook.update(cached)
                    kwargs.update(cached)
                    launch.publication = (False, fallback)
                else:
                    checked[id(compiled)] = compiled
            if len(seen) >= 1024:
                seen.clear()  # a long run on fresh operands starts over
            seen.add(key)
        kernel[grid](*args, **kwargs)
        if fuse and launch.publication not in ran:
            ran.append(launch.publication)

    def launch(A, B_T, C, A_scale, B_scale, c_m, c_n, dev_comm, win, stream=None):
        # Triton launches on torch's current stream, so the caller's has to be
        # it. Staged, C is the window's base and the [cco] store map ignores the
        # C strides passed below.
        _check_stream(stream)
        if c_m != M or c_n != N:
            raise ValueError(f"compiled for [{M}, {N}], called with [{c_m}, {c_n}]")
        key = None
        if hook["C_CACHE"]:
            operands = (A, B_T, C, A_scale, B_scale)
            key = (*map(_operand_key, operands), int(dev_comm), int(win))
        x = A.view(-1).view(torch.float8_e4m3fn).view(M, K)
        w = B_T.view(-1).view(torch.float8_e4m3fn).view(N, K)
        y = C.view(-1).view(torch.bfloat16)
        if not cfg.staged:
            y = y.view(M, N)
        scm, scn = (N, 1) if cfg.staged else (y.stride(0), y.stride(1))
        if quant == "ptpc":
            _run(
                key, _gemm_a8w8_kernel, x, w.T, A_scale, B_scale, None, y, M, N, K,
                x.stride(0), x.stride(1), w.stride(1), w.stride(0),
                0, scm, scn, int(dev_comm), int(win), False,
                **kernel_config, NUM_XCDS=num_xcds, **hook, **kw,
            )  # fmt: skip
        elif quant == "blockscale":
            ws_t = B_scale.T
            _run(
                key, _gemm_a8w8_blockscale_kernel, x, w.T, y, A_scale, ws_t, M, N, K,
                x.stride(0), x.stride(1), w.stride(1), w.stride(0),
                0, scm, scn,
                A_scale.stride(0), A_scale.stride(1), ws_t.stride(0), ws_t.stride(1),
                int(dev_comm), int(win),
                GROUP_K=triton.next_power_of_2(triton.cdiv(K, ws_t.shape[0])),
                GROUP_N=triton.next_power_of_2(triton.cdiv(N, ws_t.shape[1])),
                **kernel_config, **hook, **kw,
            )  # fmt: skip
        else:
            sa = A_scale.view(torch.uint8)
            sb = B_scale.view(torch.uint8)
            _run(
                key, _gemm_afp8wfp8_kernel, x, w.T, y, sa, sb, M, N, K,
                x.stride(0), x.stride(1), w.stride(1), w.stride(0),
                0, scm, scn,
                sa.stride(0), sa.stride(1), sb.stride(0), sb.stride(1),
                int(dev_comm), int(win),
                BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=BK,
                GROUP_SIZE_M=config.get("GROUP_SIZE_M", 1), NUM_KSPLIT=1,
                SPLITK_BLOCK_SIZE=-(-K // BK) * BK, N_FIRST=config.get("N_FIRST", False),
                FUSED_SPLITS=1, ws_ptr=y, cnt_ptr=y,
                cache_modifier=config.get("cache_modifier"), NUM_XCDS=num_xcds,
                A_SCALE_K_GROUP=MX_BLOCK, B_SCALE_N_GROUP=MX_BLOCK,
                B_SCALE_K_GROUP=MX_BLOCK, **launch_options, **hook, **kw,
            )  # fmt: skip

    launch.config = config
    launch.publication = (peer_uncached, fence) if fuse else None
    launch.publications = ran
    return launch


__all__ = ["compile_triton_gemm_a2a", "gemm_a2a_config", "QUANTS"]
