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
"""The GEMMs of the all-gather in Triton, on the cco fusion hooks.

The Triton counterpart of the op's FlyDSL GEMMs (``kernels_fused.py`` for fp8,
``_gemm_a16w16_8wave.py`` for BF16): one Triton kernel per input format the op
takes, so a FlyDSL run and a Triton run of the same format multiply the same
operands into the same C, in the same window, with the same tail.

==========  =================================  ======================  ============
format      Triton kernel                      scales (A, B)           C
==========  =================================  ======================  ============
ptpc        ``_gemm_a8w8_kernel``              fp32 ``[M]``, ``[N]``   BF16
blockscale  ``_gemm_a8w8_blockscale_kernel``   fp32 1x128, 128x128     BF16
mxfp8       ``_gemm_afp8wfp8_kernel``          ue8m0 1x32, 32x32       BF16
bf16        ``_gemm_a16_w16_kernel``           --                      BF16 or fp32
==========  =================================  ======================  ============

Each kernel is aiter 99211b6f4's (``ops/triton/_triton_kernels/gemm/basic/``),
copied unchanged except the lines marked ``[cco]``:

0. at entry, ``cco.fusion_credit_begin``: this call's epoch; block 0 posts the
   recv-reuse credit to every peer;
1. the tile walk: ``cco.fusion_rowmajor_tile_m`` / ``_tile_n`` -- chunk-major,
   since a tile goes to every peer -- in place of the kernel's own order, or with
   ``order="own"`` the kernel's order stays: the tail is keyed by the tile;
2. the epilogue tail: ``cco.fusion_gemm_ag_tile_done`` after the kernel's store of C:
   the producer fence, then each chunk's push to every peer, behind the peer's
   credit.

C is this rank's own recv slot (the host points it there), a plain row-major
``[M, N]``. ``FUSE=False`` compiles the kernel as shipped: the split and
GEMM-only control. B is the plain ``[N, K]`` weight -- the kernel reads it as
stored, not through ``preshuffle_b`` -- and the scales go in through their
strides. The launch configuration is the kernel's tuned one for the shape
(``gemm_ag_config``). The tail takes the FlyDSL kernel's options: the chunk count,
``post`` (lanes or serial), the producer fence and the credit.
"""

import triton
import triton.language as tl

from mori.cco.device.fusion import PRODUCER_FENCES
from mori.ir.triton import cco
from mori.ops.gemm_ar.kernels_triton_bf16 import (
    _check_stream,
    _num_xcds,
    bf16_config,
    pid_grid,
    remap_xcd,
)
from mori.ops.gemm_ar.kernels_triton_fp8 import MX_BLOCK, SCALE_BLOCK, fp8_config

#: The op's input formats, each with the Triton kernel it runs.
FORMATS = ("ptpc", "blockscale", "mxfp8", "bf16")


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
    # [cco] the fusion: AgConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    CREDIT: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    M_TILES_PER_CHUNK: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNK_BYTES: tl.constexpr,
    RECV_OFF: tl.constexpr,
    COUNTER_OFF: tl.constexpr,
    CREDIT_OFF: tl.constexpr,
    FLAG_OFF: tl.constexpr,
    LOCK_OFF: tl.constexpr,
    QUEUES: tl.constexpr,
    EMIT_PUT: tl.constexpr,
    FENCE: tl.constexpr,
    SERIAL: tl.constexpr,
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
        # [cco] hook 0: the recv-reuse credit -- this call's epoch; block 0
        # posts it to every peer.
        epoch = cco.fusion_credit_begin(
            win=win, rank=RANK, ws=WS, credit_off=CREDIT_OFF, flag_off=FLAG_OFF
        )
    else:
        epoch = 0  # [cco]
    if FUSE and not OWN_ORDER:
        pid_k = pid_unified % NUM_KSPLIT  # [cco]
        # [cco] hook 1: the row-major walk -- chunk-major already, since a
        # tile goes to every peer -- in place of the kernel's own order (NUM_KSPLIT is 1).
        pid_m = cco.fusion_rowmajor_tile_m(linear=pid_unified, n_blocks=num_pid_n)
        pid_n = cco.fusion_rowmajor_tile_n(linear=pid_unified, n_blocks=num_pid_n)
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
        c_ptrs = (
            c_ptr
            + stride_cm * offs_cm[:, None]
            + stride_cn * offs_cn[None, :]
            + pid_k.to(tl.int64) * stride_ck
        )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)
        if FUSE:
            # [cco] hook 2: the epilogue tail. Block-cooperative -- every
            # thread calls it, after its stores of this tile into this rank's
            # own recv slot: the producer fence, then the chunk's push to every
            # peer, behind each peer's credit.
            cco.fusion_gemm_ag_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                rank=RANK,
                ws=WS,
                m_tiles_per_chunk=M_TILES_PER_CHUNK,
                tiles_per_chunk=TILES_PER_CHUNK,
                chunk_bytes=CHUNK_BYTES,
                recv_off=RECV_OFF,
                counter_off=COUNTER_OFF,
                credit_off=CREDIT_OFF,
                queues=QUEUES,
                epoch=epoch,
                credit=CREDIT,
                emit_put=EMIT_PUT,
                fence=FENCE,
                serial=SERIAL,
                chunks=CHUNKS,
                lock_off=LOCK_OFF,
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
    # [cco] the fusion: AgConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    CREDIT: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    M_TILES_PER_CHUNK: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNK_BYTES: tl.constexpr,
    RECV_OFF: tl.constexpr,
    COUNTER_OFF: tl.constexpr,
    CREDIT_OFF: tl.constexpr,
    FLAG_OFF: tl.constexpr,
    LOCK_OFF: tl.constexpr,
    QUEUES: tl.constexpr,
    EMIT_PUT: tl.constexpr,
    FENCE: tl.constexpr,
    SERIAL: tl.constexpr,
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
        # [cco] hook 0: the recv-reuse credit -- this call's epoch; block 0
        # posts it to every peer.
        epoch = cco.fusion_credit_begin(
            win=win, rank=RANK, ws=WS, credit_off=CREDIT_OFF, flag_off=FLAG_OFF
        )
    else:
        epoch = 0  # [cco]
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if FUSE and not OWN_ORDER:  # [cco]
        # [cco] hook 1: the row-major walk -- chunk-major already, since a
        # tile goes to every peer -- in place of the kernel's own order (NUM_KSPLIT is 1).
        pid_m = cco.fusion_rowmajor_tile_m(linear=pid_unified, n_blocks=num_pid_n)
        pid_n = cco.fusion_rowmajor_tile_n(linear=pid_unified, n_blocks=num_pid_n)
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
        c_ptrs = (
            c_ptr
            + stride_cm * offs_cm[:, None]
            + stride_cn * offs_cn[None, :]
            + pid_k.to(tl.int64) * stride_ck
        )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)
        if FUSE:
            # [cco] hook 2: the epilogue tail. Block-cooperative -- every
            # thread calls it, after its stores of this tile into this rank's
            # own recv slot: the producer fence, then the chunk's push to every
            # peer, behind each peer's credit.
            cco.fusion_gemm_ag_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                rank=RANK,
                ws=WS,
                m_tiles_per_chunk=M_TILES_PER_CHUNK,
                tiles_per_chunk=TILES_PER_CHUNK,
                chunk_bytes=CHUNK_BYTES,
                recv_off=RECV_OFF,
                counter_off=COUNTER_OFF,
                credit_off=CREDIT_OFF,
                queues=QUEUES,
                epoch=epoch,
                credit=CREDIT,
                emit_put=EMIT_PUT,
                fence=FENCE,
                serial=SERIAL,
                chunks=CHUNKS,
                lock_off=LOCK_OFF,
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
    # [cco] the fusion: AgConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    CREDIT: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    M_TILES_PER_CHUNK: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNK_BYTES: tl.constexpr,
    RECV_OFF: tl.constexpr,
    COUNTER_OFF: tl.constexpr,
    CREDIT_OFF: tl.constexpr,
    FLAG_OFF: tl.constexpr,
    LOCK_OFF: tl.constexpr,
    QUEUES: tl.constexpr,
    EMIT_PUT: tl.constexpr,
    FENCE: tl.constexpr,
    SERIAL: tl.constexpr,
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
        # [cco] hook 0: the recv-reuse credit -- this call's epoch; block 0
        # posts it to every peer.
        epoch = cco.fusion_credit_begin(
            win=win, rank=RANK, ws=WS, credit_off=CREDIT_OFF, flag_off=FLAG_OFF
        )
    else:
        epoch = 0  # [cco]
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if FUSE and not OWN_ORDER:  # [cco]
        # [cco] hook 1: the row-major walk -- chunk-major already, since a
        # tile goes to every peer -- in place of the kernel's own order (NUM_KSPLIT is 1).
        pid_m = cco.fusion_rowmajor_tile_m(linear=pid_unified, n_blocks=num_pid_n)
        pid_n = cco.fusion_rowmajor_tile_n(linear=pid_unified, n_blocks=num_pid_n)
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
            tl.store(c_ptrs, c, mask=c_mask)
        if FUSE:
            # [cco] hook 2: the epilogue tail. Block-cooperative -- every
            # thread calls it, after its stores of this tile into this rank's
            # own recv slot: the producer fence, then the chunk's push to every
            # peer, behind each peer's credit.
            cco.fusion_gemm_ag_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                rank=RANK,
                ws=WS,
                m_tiles_per_chunk=M_TILES_PER_CHUNK,
                tiles_per_chunk=TILES_PER_CHUNK,
                chunk_bytes=CHUNK_BYTES,
                recv_off=RECV_OFF,
                counter_off=COUNTER_OFF,
                credit_off=CREDIT_OFF,
                queues=QUEUES,
                epoch=epoch,
                credit=CREDIT,
                emit_put=EMIT_PUT,
                fence=FENCE,
                serial=SERIAL,
                chunks=CHUNKS,
                lock_off=LOCK_OFF,
            )


# ---- gemm_a16w16.py: copied unchanged except the [cco] lines ----
@triton.heuristics(
    {
        "EVEN_K": lambda args: (args["K"] % (args["SPLITK_BLOCK_SIZE"]) == 0)
        and (args["SPLITK_BLOCK_SIZE"] % args["BLOCK_SIZE_K"] == 0),
        "EVEN_MN": lambda args: (args["M"] % args["BLOCK_SIZE_M"] == 0)
        and (args["N"] % args["BLOCK_SIZE_N"] == 0),
    }
)
@triton.jit(
    do_not_specialize=["M", "N"],
)
def _gemm_a16_w16_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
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
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_MN: tl.constexpr,
    cache_modifier: tl.constexpr,
    activation: tl.constexpr,
    use_activation: tl.constexpr,
    ADD_BIAS: tl.constexpr,
    SKIP_REDUCE: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    # [cco] the fusion: AgConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    CREDIT: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    M_TILES_PER_CHUNK: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNK_BYTES: tl.constexpr,
    RECV_OFF: tl.constexpr,
    COUNTER_OFF: tl.constexpr,
    CREDIT_OFF: tl.constexpr,
    FLAG_OFF: tl.constexpr,
    LOCK_OFF: tl.constexpr,
    QUEUES: tl.constexpr,
    EMIT_PUT: tl.constexpr,
    FENCE: tl.constexpr,
    SERIAL: tl.constexpr,
):
    """Kernel for computing the matmul C = A x B.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_ck > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    pid_unified = tl.program_id(axis=0)
    if FUSE and CREDIT:
        # [cco] hook 0: the recv-reuse credit -- this call's epoch; block 0
        # posts it to every peer.
        epoch = cco.fusion_credit_begin(
            win=win, rank=RANK, ws=WS, credit_off=CREDIT_OFF, flag_off=FLAG_OFF
        )
    else:
        epoch = 0  # [cco]
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    if FUSE and not OWN_ORDER:
        pid_k = pid_unified % NUM_KSPLIT  # [cco]
        # [cco] hook 1: the row-major walk -- chunk-major already, since a
        # tile goes to every peer -- in place of the kernel's own order (NUM_KSPLIT is 1).
        pid_m = cco.fusion_rowmajor_tile_m(linear=pid_unified, n_blocks=num_pid_n)
        pid_n = cco.fusion_rowmajor_tile_n(linear=pid_unified, n_blocks=num_pid_n)
    else:  # [cco] the kernel's own order, below
        pid_unified = remap_xcd(
            pid_unified, num_pid_m * num_pid_n * NUM_KSPLIT, NUM_XCDS=NUM_XCDS
        )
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
        if EVEN_MN:
            offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        else:
            offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
            offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N

        a_ptrs = a_ptr + (
            offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak
        )
        b_ptrs = b_ptr + (
            offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        )

        acc_dtype = tl.float32 if c_ptr.type.element_ty != tl.int8 else tl.int32
        if ADD_BIAS:
            if NUM_KSPLIT == 1 or (SKIP_REDUCE and pid_k == 0):
                accumulator = tl.load(bias_ptr + offs_bn).to(dtype=acc_dtype)
                accumulator = tl.broadcast_to(
                    accumulator[None, :], (BLOCK_SIZE_M, BLOCK_SIZE_N)
                )
            else:
                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)
        else:
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)

        split_k_end = tl.minimum(split_k_start + SPLITK_BLOCK_SIZE, K)
        k_span = split_k_end - split_k_start
        num_k_iter = tl.cdiv(k_span, BLOCK_SIZE_K)

        for k in range(num_k_iter):
            # Load the next block of A and B, generate a mask by checking the K dimension.
            # If it is out of bounds, set it to 0.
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
            accumulator = tl.dot(a, b, acc=accumulator)
            # Advance the ptrs to the next K block.
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        if use_activation and NUM_KSPLIT == 1:
            accumulator = activation(accumulator)

        # Write back the block of the output matrix C with masks.
        c = accumulator.to(c_ptr.type.element_ty)
        offs_cm = pid_m.to(tl.int64) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n.to(tl.int64) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = (
            c_ptr
            + stride_cm * offs_cm[:, None]
            + stride_cn * offs_cn[None, :]
            + pid_k.to(tl.int64) * stride_ck
        )
        if EVEN_MN:
            tl.store(c_ptrs, c)
        else:
            c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
            tl.store(c_ptrs, c, mask=c_mask)
        if FUSE:
            # [cco] hook 2: the epilogue tail. Block-cooperative -- every
            # thread calls it, after its stores of this tile into this rank's
            # own recv slot: the producer fence, then the chunk's push to every
            # peer, behind each peer's credit.
            cco.fusion_gemm_ag_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                rank=RANK,
                ws=WS,
                m_tiles_per_chunk=M_TILES_PER_CHUNK,
                tiles_per_chunk=TILES_PER_CHUNK,
                chunk_bytes=CHUNK_BYTES,
                recv_off=RECV_OFF,
                counter_off=COUNTER_OFF,
                credit_off=CREDIT_OFF,
                queues=QUEUES,
                epoch=epoch,
                credit=CREDIT,
                emit_put=EMIT_PUT,
                fence=FENCE,
                serial=SERIAL,
                chunks=CHUNKS,
                lock_off=LOCK_OFF,
            )


def gemm_ag_config(fmt: str, M: int, N: int, K: int) -> dict:
    """The tuned launch configuration for ``fmt``'s GEMM of ``[M, K] x [N, K]^T``
    (``bf16_config``, ``fp8_config``)."""
    if fmt == "bf16":
        return bf16_config(M, N, K)
    return fp8_config(fmt, M, N, K)


def compile_triton_gemm_ag(
    cfg,
    rank: int,
    *,
    K: int,
    fmt: str,
    out_dtype: str = "bf16",
    fuse: bool = True,
    chunks: int = 1,
    sdma_queues: int = 1,
    post: str = "lanes",
    fence: str = "leader",
    war_credit: bool = True,
    emit_put: bool = True,
    config: dict | None = None,
    order: str = "hook",
):
    """The Triton GEMM for ``fmt``, with (``fuse=True``) or without the hooked
    all-gather tail, storing C into this rank's recv slot.

    Returns the FlyDSL kernel's launcher signature: ``launch(A, B_T, C,
    A_scale, B_scale, c_m, c_n, dev_comm, win, stream=None)`` for an fp8
    ``fmt``, ``launch(A, B_T, C, c_m, c_n, dev_comm, win, stream=None)`` for
    ``"bf16"``; the configuration it runs is ``launch.config``. ``A`` / ``B_T``
    are flat int8 (fp8) or int16 (BF16) views of ``[M, K]`` and the plain
    ``[N, K]`` weight; the scales are tensors in ``make_operands``' shapes.
    The kernel runs on torch's current stream; ``stream``, if given, has to be
    that one (``ValueError`` otherwise). ``chunks``, ``post``, ``fence`` and
    ``war_credit`` are the FlyDSL kernel's (``compile_fused_gemm_ag``), with its
    rules.
    """
    import torch

    if fmt not in FORMATS:
        raise ValueError(f"fmt={fmt!r} is not one of {FORMATS}")
    if order not in ("hook", "own"):
        raise ValueError(f"order={order!r} is not 'hook' or 'own'")
    if post not in ("lanes", "serial"):
        raise ValueError(f"post must be lanes or serial, got {post!r}")
    if fence not in PRODUCER_FENCES:
        raise ValueError(f"invalid producer fence: {fence!r}")
    if out_dtype not in ("bf16", "fp32") or (out_dtype == "fp32" and fmt != "bf16"):
        raise ValueError(
            f"out_dtype={out_dtype!r}: fp8 GEMMs store BF16; BF16 stores either"
        )
    elem = 2 if out_dtype == "bf16" else 4
    if cfg.elem_bytes != elem:
        raise ValueError(f"out_dtype={out_dtype!r} needs cfg.elem_bytes={elem}")
    if fuse and post == "lanes" and chunks > 1 and sdma_queues < chunks:
        raise ValueError(
            f"post='lanes' with chunks={chunks} needs sdma_queues >= {chunks}: the "
            f"lane-parallel post has no submit lock"
        )
    if fuse and cfg.counter_chunks != chunks:
        raise ValueError(
            f"chunks={chunks} disagrees with cfg.counter_chunks={cfg.counter_chunks}"
        )
    ws, M, N = cfg.world_size, cfg.m, cfg.n
    config = dict(config) if config is not None else gemm_ag_config(fmt, M, N, K)
    BM, BN, BK = (config[k] for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"))
    if config.get("NUM_KSPLIT", 1) != 1 or config.get("FUSED_SPLITK"):
        raise ValueError(f"the config splits K ({config}); unsupported")
    if fmt == "blockscale" and BK != SCALE_BLOCK:
        raise ValueError(f"the blockscale kernel needs BLOCK_SIZE_K=128, got {BK}")
    if N % BN or K % BK:
        raise ValueError(f"N={N}, K={K} must be multiples of the config's {BN} x {BK}")
    rows = M // chunks if fuse else M
    if fuse and (M % chunks or rows % BM):
        raise ValueError(
            f"a chunk's {M}/{chunks} rows must be whole {BM}-row tiles of the config's"
        )
    m_tiles_per_chunk = rows // BM if fuse else 1
    hook = dict(
        FUSE=fuse,
        OWN_ORDER=order == "own",
        CREDIT=war_credit and fuse,
        RANK=rank,
        WS=ws,
        M_TILES_PER_CHUNK=m_tiles_per_chunk,
        TILES_PER_CHUNK=m_tiles_per_chunk * (N // BN),
        CHUNKS=chunks if fuse else 1,
        CHUNK_BYTES=rows * N * elem,
        RECV_OFF=cfg.recv_slot_off(rank),
        COUNTER_OFF=cfg.counter_off,
        CREDIT_OFF=cfg.credit_off,
        FLAG_OFF=cfg.flag_off,
        LOCK_OFF=cfg.lock_off,
        QUEUES=sdma_queues,
        EMIT_PUT=1 if emit_put else 0,
        FENCE=PRODUCER_FENCES[fence],
        SERIAL=1 if post == "serial" else 0,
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
    c_dtype = torch.bfloat16 if out_dtype == "bf16" else torch.float32
    kw = {} if extern_libs is None else {"extern_libs": extern_libs}

    def fp8_launch(A, B_T, C, A_scale, B_scale, c_m, c_n, dev_comm, win, stream=None):
        # Triton launches on torch's current stream, so the caller's has to be it.
        _check_stream(stream)
        if c_m != M or c_n != N:
            raise ValueError(f"compiled for [{M}, {N}], called with [{c_m}, {c_n}]")
        x = A.view(-1).view(torch.float8_e4m3fn).view(M, K)
        w = B_T.view(-1).view(torch.float8_e4m3fn).view(N, K)
        y = C.view(-1).view(c_dtype).view(M, N)
        if fmt == "ptpc":
            _gemm_a8w8_kernel[grid](
                x, w.T, A_scale, B_scale, None, y, M, N, K,
                x.stride(0), x.stride(1), w.stride(1), w.stride(0),
                0, y.stride(0), y.stride(1), int(dev_comm), int(win), False,
                **kernel_config, NUM_XCDS=num_xcds, **hook, **kw,
            )  # fmt: skip
        elif fmt == "blockscale":
            ws_t = B_scale.T
            _gemm_a8w8_blockscale_kernel[grid](
                x, w.T, y, A_scale, ws_t, M, N, K,
                x.stride(0), x.stride(1), w.stride(1), w.stride(0),
                0, y.stride(0), y.stride(1),
                A_scale.stride(0), A_scale.stride(1), ws_t.stride(0), ws_t.stride(1),
                int(dev_comm), int(win),
                GROUP_K=triton.next_power_of_2(triton.cdiv(K, ws_t.shape[0])),
                GROUP_N=triton.next_power_of_2(triton.cdiv(N, ws_t.shape[1])),
                **kernel_config, **hook, **kw,
            )  # fmt: skip
        else:
            sa = A_scale.view(torch.uint8)
            sb = B_scale.view(torch.uint8)
            _gemm_afp8wfp8_kernel[grid](
                x, w.T, y, sa, sb, M, N, K,
                x.stride(0), x.stride(1), w.stride(1), w.stride(0),
                0, y.stride(0), y.stride(1),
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

    def bf16_launch(A, B_T, C, c_m, c_n, dev_comm, win, stream=None):
        _check_stream(stream)
        if c_m != M or c_n != N:
            raise ValueError(f"compiled for [{M}, {N}], called with [{c_m}, {c_n}]")
        # As gemm_a16w16 calls it: w goes in transposed, (stride_bk, stride_bn) =
        # (1, K).
        _gemm_a16_w16_kernel[grid](
            A.view(-1).view(torch.bfloat16), B_T.view(-1).view(torch.bfloat16), None,
            C.view(-1).view(c_dtype), M, N, K, K, 1, 1, K, 0, N, 1,
            int(dev_comm), int(win), activation="", use_activation=False,
            ADD_BIAS=False, SKIP_REDUCE=False, **kernel_config, NUM_XCDS=num_xcds,
            **hook, **kw,
        )  # fmt: skip

    launch = bf16_launch if fmt == "bf16" else fp8_launch
    launch.config = config
    return launch


__all__ = ["compile_triton_gemm_ag", "gemm_ag_config", "FORMATS"]
