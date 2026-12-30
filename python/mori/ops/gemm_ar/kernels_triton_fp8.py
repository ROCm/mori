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
"""The fp8 GEMMs of the fused all-reduce scatter in Triton, on the cco fusion hooks.

The fp8 counterpart of ``kernels_triton_bf16.py``: one Triton kernel per
quantisation the FlyDSL kernel takes (``kernels_fused.py``), so a FlyDSL run and
a Triton run of the same ``quant`` multiply the same operands into the same BF16
C, in the same window, with the same tail.

================  ===============================  ====================  ======================
``quant``         Triton kernel                    A scale               B scale
================  ===============================  ====================  ======================
ptpc              ``_gemm_a8w8_kernel``            fp32 ``[M]``          fp32 ``[N]``
blockscale        ``_gemm_a8w8_blockscale_kernel`` fp32 1x128            fp32 128x128
                                                   ``[M, K/128]``        ``[N/128, K/128]``
mxfp8, mxfp8_raw  ``_gemm_afp8wfp8_kernel``        ue8m0 1x32            ue8m0 32x32
                  (A groups of 32, B blocks of     ``[M, K/32]``         ``[N/32, K/32]``
                  32x32)
================  ===============================  ====================  ======================

Each kernel is aiter 99211b6f4's (``ops/triton/_triton_kernels/gemm/basic/``),
copied unchanged except the lines marked ``[cco]``:

1. the tile walk: ``cco.fusion_gemm_ar_tile_m`` / ``_tile_n`` replace the kernel's
   tile order, so every destination's first chunk is ready early -- or, with
   ``order="own"``, the kernel's order stays: the tail is keyed by the tile;
2. the epilogue tail: ``cco.fusion_gemm_ar_tile_done`` after the kernel's store of C.

C itself is the third part of the contract and needs no call: the host points
``C`` at this rank's input region of the window. ``FUSE=False`` compiles the
kernel as shipped: the split and GEMM-only control. B is the plain ``[N, K]``
weight -- the kernel reads it as stored, not through ``preshuffle_b`` -- and the
scales go in through their strides, so the layouts ``make_operands`` builds
(blockscale's column-major A scale included) need no copy. The launch
configuration is the kernel's tuned one for the shape (``fp8_config``), or on
gfx950 mori's ptpc tile where it fits (``gemm_ar_fp8_config``).

The tail takes the FlyDSL kernel's options: the chunk count and
``chunk_bands`` (a short last chunk), ``relaxed_rows`` (with ``order="own"``:
the hook walk needs whole-tile slices), ``pipe_groups`` (with the hook walk,
which is chunk-major) and ``atomic_order``. Not here: the fp8 scatter wire,
which compresses C in the GEMM's epilogue, and the compact receive layout.
"""

import copy
import functools

import triton
import triton.language as tl

from mori.cco.device.fusion import COUNTER_ORDERS
from mori.ir.triton import cco

from .kernels_triton_bf16 import _check_stream, _num_xcds, _pinned, pid_grid, remap_xcd
from .layout import PIPE_TICKETS, pipe_counter_slots

#: The FlyDSL kernel's fp8 quantisations, each with the Triton kernel it runs.
QUANTS = ("ptpc", "blockscale", "mxfp8", "mxfp8_raw")
#: blockscale's groups: A 1x128, B 128x128.
SCALE_BLOCK = 128
#: The MX groups: A 1x32, B 32x32 (DeepSeek-V4.1-Flash), and the tuned config
#: family for them.
MX_BLOCK = 32
MX_CONFIG = "GEMM-AFP8WFP8_A32_W32X32"


# ---- ptpc (gemm_a8w8.py): copied unchanged except the [cco] lines ----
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
    # [cco] the fusion: ArConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    M_TILES_PER_PEER: tl.constexpr,
    M_TILES_PER_CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    SLICE_ROWS: tl.constexpr,
    CHUNK_BYTES: tl.constexpr,
    SLICE_BYTES: tl.constexpr,
    IN_OFF: tl.constexpr,
    RECV_OFF: tl.constexpr,
    COUNTER_OFF: tl.constexpr,
    LOCK_OFF: tl.constexpr,
    QUEUES: tl.constexpr,
    EMIT_PUT: tl.constexpr,
    CTR_ORDER: tl.constexpr,
    PIPE_GROUP_CHUNKS: tl.constexpr,
    POSTED_OFF: tl.constexpr,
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
    if FUSE and not OWN_ORDER:
        pid_k = pid_unified % NUM_KSPLIT  # [cco]
        # [cco] hook 1: the destination-rotated, chunk-major tile walk, in
        # place of the kernel's own order (the host keeps NUM_KSPLIT at 1).
        pid_m = cco.fusion_gemm_ar_tile_m(
            linear=pid_unified,
            n_blocks=num_pid_n,
            ws=WS,
            rank=RANK,
            m_tiles_per_peer=M_TILES_PER_PEER,
        )
        pid_n = cco.fusion_gemm_ar_tile_n(linear=pid_unified, n_blocks=num_pid_n)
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
            # thread calls it, after its stores of this tile.
            cco.fusion_gemm_ar_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                rank=RANK,
                m=M,
                slice_rows=SLICE_ROWS,
                block_rows=BLOCK_SIZE_M,
                n_blocks=num_pid_n,
                m_tiles_per_chunk=M_TILES_PER_CHUNK,
                chunks=CHUNKS,
                counter_off=COUNTER_OFF,
                lock_off=LOCK_OFF,
                queues=QUEUES,
                emit_put=EMIT_PUT,
                ctr_order=CTR_ORDER,
                pipe_group_chunks=PIPE_GROUP_CHUNKS,
                posted_off=POSTED_OFF,
                # segment 0, the chunk's C rows: this rank's input region (the
                # destination's slice) -> the destination's recv slot
                s0_src=IN_OFF,
                s0_src_peer=SLICE_BYTES,
                s0_dst=RECV_OFF,
                s0_chunk=CHUNK_BYTES,
                s0_width=CHUNK_BYTES,
            )


# ---- blockscale (gemm_a8w8_blockscale.py): copied unchanged except the [cco] lines ----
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
    # [cco] the fusion: ArConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    M_TILES_PER_PEER: tl.constexpr,
    M_TILES_PER_CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    SLICE_ROWS: tl.constexpr,
    CHUNK_BYTES: tl.constexpr,
    SLICE_BYTES: tl.constexpr,
    IN_OFF: tl.constexpr,
    RECV_OFF: tl.constexpr,
    COUNTER_OFF: tl.constexpr,
    LOCK_OFF: tl.constexpr,
    QUEUES: tl.constexpr,
    EMIT_PUT: tl.constexpr,
    CTR_ORDER: tl.constexpr,
    PIPE_GROUP_CHUNKS: tl.constexpr,
    POSTED_OFF: tl.constexpr,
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
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if FUSE and not OWN_ORDER:  # [cco]
        # [cco] hook 1: the destination-rotated, chunk-major tile walk, in
        # place of the kernel's own order (the host keeps NUM_KSPLIT at 1).
        pid_m = cco.fusion_gemm_ar_tile_m(
            linear=pid_unified,
            n_blocks=num_pid_n,
            ws=WS,
            rank=RANK,
            m_tiles_per_peer=M_TILES_PER_PEER,
        )
        pid_n = cco.fusion_gemm_ar_tile_n(linear=pid_unified, n_blocks=num_pid_n)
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
            # thread calls it, after its stores of this tile.
            cco.fusion_gemm_ar_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                rank=RANK,
                m=M,
                slice_rows=SLICE_ROWS,
                block_rows=BLOCK_SIZE_M,
                n_blocks=num_pid_n,
                m_tiles_per_chunk=M_TILES_PER_CHUNK,
                chunks=CHUNKS,
                counter_off=COUNTER_OFF,
                lock_off=LOCK_OFF,
                queues=QUEUES,
                emit_put=EMIT_PUT,
                ctr_order=CTR_ORDER,
                pipe_group_chunks=PIPE_GROUP_CHUNKS,
                posted_off=POSTED_OFF,
                # segment 0, the chunk's C rows: this rank's input region (the
                # destination's slice) -> the destination's recv slot
                s0_src=IN_OFF,
                s0_src_peer=SLICE_BYTES,
                s0_dst=RECV_OFF,
                s0_chunk=CHUNK_BYTES,
                s0_width=CHUNK_BYTES,
            )


# ---- mxfp8 (gemm_afp8wfp8.py): copied unchanged except the [cco] lines ----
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
    # [cco] the fusion: ArConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    M_TILES_PER_PEER: tl.constexpr,
    M_TILES_PER_CHUNK: tl.constexpr,
    CHUNKS: tl.constexpr,
    SLICE_ROWS: tl.constexpr,
    CHUNK_BYTES: tl.constexpr,
    SLICE_BYTES: tl.constexpr,
    IN_OFF: tl.constexpr,
    RECV_OFF: tl.constexpr,
    COUNTER_OFF: tl.constexpr,
    LOCK_OFF: tl.constexpr,
    QUEUES: tl.constexpr,
    EMIT_PUT: tl.constexpr,
    CTR_ORDER: tl.constexpr,
    PIPE_GROUP_CHUNKS: tl.constexpr,
    POSTED_OFF: tl.constexpr,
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
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if FUSE and not OWN_ORDER:  # [cco]
        # [cco] hook 1: the destination-rotated, chunk-major tile walk, in
        # place of the kernel's own order (the host keeps NUM_KSPLIT at 1).
        pid_m = cco.fusion_gemm_ar_tile_m(
            linear=pid_unified,
            n_blocks=num_pid_n,
            ws=WS,
            rank=RANK,
            m_tiles_per_peer=M_TILES_PER_PEER,
        )
        pid_n = cco.fusion_gemm_ar_tile_n(linear=pid_unified, n_blocks=num_pid_n)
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
            # thread calls it, after its stores of this tile.
            cco.fusion_gemm_ar_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                rank=RANK,
                m=M,
                slice_rows=SLICE_ROWS,
                block_rows=BLOCK_SIZE_M,
                n_blocks=num_pid_n,
                m_tiles_per_chunk=M_TILES_PER_CHUNK,
                chunks=CHUNKS,
                counter_off=COUNTER_OFF,
                lock_off=LOCK_OFF,
                queues=QUEUES,
                emit_put=EMIT_PUT,
                ctr_order=CTR_ORDER,
                pipe_group_chunks=PIPE_GROUP_CHUNKS,
                posted_off=POSTED_OFF,
                # segment 0, the chunk's C rows: this rank's input region (the
                # destination's slice) -> the destination's recv slot
                s0_src=IN_OFF,
                s0_src_peer=SLICE_BYTES,
                s0_dst=RECV_OFF,
                s0_chunk=CHUNK_BYTES,
                s0_width=CHUNK_BYTES,
            )


#: The tuned gfx950 GEMM-A8W8 DEFAULT.json of 99211b6f4 above M=512: what
#: fp8_config falls back to for ptpc when the installed tables cannot be read.
_PINNED_A8W8 = {
    None: dict(
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128, GROUP_SIZE_M=4,
        num_warps=8, num_stages=2, waves_per_eu=4, matrix_instr_nonkdim=16,
        cache_modifier=None, NUM_KSPLIT=1,
    ),
}  # fmt: skip

#: The same for blockscale: the GEMM-A8W8_BLOCKSCALE DEFAULT.json above M=512.
_PINNED_A8W8_BLOCKSCALE = {
    None: dict(
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=128, GROUP_SIZE_M=1,
        num_warps=4, num_stages=2, waves_per_eu=1, matrix_instr_nonkdim=16,
        cache_modifier=None, NUM_KSPLIT=1,
    ),
}  # fmt: skip

#: And for MX, whose DEFAULT.json has a single 16x32 tile that no fused copy has
#: run: the 128x128 one both tuned N=5120 files of 99211b6f4 give at M=1024 and
#: at M=4096, the tile the fused MX copies were checked with.
_PINNED_AFP8WFP8 = {
    None: dict(
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=256, GROUP_SIZE_M=1,
        num_warps=4, num_stages=1, waves_per_eu=0, matrix_instr_nonkdim=0,
        cache_modifier=None, NUM_KSPLIT=1, N_FIRST=True, REDUCE_BLOCK_SIZE_M=32,
        REDUCE_BLOCK_SIZE_N=32, FUSED_SPLITK=False,
    ),
}  # fmt: skip


#: mori's ptpc tile on gfx950: 256x256x128 on 8 waves. With LLVM's default split
#: of the 256 registers a lane has at 2 waves per SIMD (128 VGPRs, 128 AGPRs) it
#: spills 121 VGPRs; with the accumulators in VGPRs (amdgpu-agpr-alloc=0) and the
#: iterative ILP scheduler it spills none. The tables give 128x128 tiles here.
GFX950_PTPC_CONFIG = dict(
    BLOCK_SIZE_M=256, BLOCK_SIZE_N=256, BLOCK_SIZE_K=128, GROUP_SIZE_M=4,
    num_warps=8, num_stages=2, waves_per_eu=2, matrix_instr_nonkdim=16,
    cache_modifier=None, NUM_KSPLIT=1,
    llvm_fn_attrs="amdgpu-agpr-alloc=0,amdgpu-sched-strategy=iterative-ilp",
)  # fmt: skip

#: Where it is used. A CU runs one block of the tile at a time (8 waves at
#: waves_per_eu=2), so the tiles run in waves of the device's CU count, and a
#: last wave that is mostly empty costs a whole one. Measured on gfx950, the GEMM
#: alone over M 512-16384, N 2048-18432, K 1024-7168: wherever the tiles fill
#: their waves to 80 % or more and K is 1024 or more, the tile was faster than the
#: tables' (by 1-57 %, 14 % in the geometric mean); with emptier last waves it
#: was up to 19 % slower.
GFX950_PTPC_MIN_WAVE_FILL = 0.8
GFX950_PTPC_MIN_K = 1024


def _triton_takes_llvm_fn_attrs() -> bool:
    """Whether Triton's HIP backend takes ``llvm_fn_attrs``: without the
    attributes the tile spills, so it is not used."""
    try:
        from triton.backends.amd.compiler import HIPOptions
    except ImportError:  # a Triton without the AMD backend
        return False
    return "llvm_fn_attrs" in HIPOptions.__dataclass_fields__


def _gfx950_cus() -> int:
    """The current device's CU count if it is gfx950 and Triton takes
    ``llvm_fn_attrs``, else 0 (also on a host without a GPU). The ranks of a fused
    op have to run the same tile. Every rank of a node gets the same answer here,
    so a device query that fails raises: it never turns into a 0 on one rank."""
    if not _triton_takes_llvm_fn_attrs():
        return 0
    import torch

    if not torch.cuda.is_available():
        return 0
    return _gfx950_device_cus(torch.cuda.current_device())


@functools.lru_cache(maxsize=None)
def _gfx950_device_cus(device: int) -> int:
    """``_gfx950_cus`` of ``device``, the current device: queried once per device."""
    active = triton.runtime.driver.active
    target = active.get_current_target()
    if target.backend != "hip" or str(target.arch).split(":")[0] != "gfx950":
        return 0
    return int(active.utils.get_device_properties(device)["multiprocessor_count"])


def _gfx950_ptpc_config(M: int, N: int, K: int, fits) -> dict | None:
    """``GFX950_PTPC_CONFIG`` for a shape in its range whose layout takes its tile
    (``fits(BM, BN, BK)``), on gfx950 with ``llvm_fn_attrs``; else None."""
    bm, bn, bk = (GFX950_PTPC_CONFIG[f"BLOCK_SIZE_{d}"] for d in "MNK")
    # The device first: elsewhere the caller's fits is not asked at all.
    cus = _gfx950_cus()
    if not cus or K < GFX950_PTPC_MIN_K or not fits(bm, bn, bk):
        return None
    tiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    if tiles < GFX950_PTPC_MIN_WAVE_FILL * cus * triton.cdiv(tiles, cus):
        return None
    return dict(GFX950_PTPC_CONFIG, SPLITK_BLOCK_SIZE=K, config_source="gfx950")


def fp8_config(quant: str, M: int, N: int, K: int, *, fits=None) -> dict:
    """The tuned launch configuration for ``quant``'s fp8 GEMM of ``[M, K] x
    [N, K]^T``, looked up as the kernel's own entry point does in the installed
    aiter (``_get_config``, split-K normalized the way the entry point does).
    Without the installed tables, 99211b6f4's values for M above 512
    (``config_source`` says which): its DEFAULT.json for ptpc and blockscale, a
    tuned tile for MX (``_PINNED_AFP8WFP8``).

    An MX configuration that runs the packed-K kernel (small M) gives its
    unpacked fields here, and ``config_source`` says so: the packed kernel is
    not copied.

    ``fits(BM, BN, BK)`` is a caller's say on another tile: whether its layout
    takes one. With it, ptpc on gfx950 gets ``GFX950_PTPC_CONFIG``
    (``config_source`` "gfx950") where its tiles fill their waves to
    ``GFX950_PTPC_MIN_WAVE_FILL`` and K is ``GFX950_PTPC_MIN_K`` or more, when
    ``fits`` accepts the tile and Triton takes ``llvm_fn_attrs``.
    """
    if quant not in QUANTS:
        raise ValueError(f"quant={quant!r} is not one of {QUANTS}")
    if fits is not None and quant == "ptpc":
        config = _gfx950_ptpc_config(M, N, K, fits)
        if config is not None:
            return config
    try:
        if quant == "ptpc":
            from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a8w8 import (
                _get_config,
            )
        elif quant == "blockscale":
            from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a8w8_blockscale import (
                _get_config,
            )
            from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params
        else:
            from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8 import (
                _get_config,
            )
    except Exception as e:  # not installed, or fails to import
        if M <= 512:
            raise
        import warnings

        table, entry = {
            "ptpc": (_PINNED_A8W8, "gemm_a8w8"),
            "blockscale": (_PINNED_A8W8_BLOCKSCALE, "gemm_a8w8_blockscale"),
        }.get(quant, (_PINNED_AFP8WFP8, "gemm_afp8wfp8"))
        warnings.warn(
            f"the tuned {entry} configs are unavailable ({e!r}); using the pinned copy"
        )
        return dict(_pinned(table, M, K), config_source="pinned-99211b6f4")
    if quant == "ptpc":
        config, _ = _get_config(M, N, K)
        source = "tuned"
    elif quant == "blockscale":
        config, _ = _get_config(M, N, K)
        config = compute_splitk_params(copy.deepcopy(config), K)
        source = "tuned"
    else:
        config, _ = _get_config(M, N, K, config_name=MX_CONFIG)
        config = copy.deepcopy(config)
        source = "tuned"
        if config.pop("packed", None):
            source = "tuned, packed-K config (its unpacked fields)"
    return dict(config, config_source=source)


def gemm_ar_fp8_config(
    quant: str,
    M: int,
    N: int,
    K: int,
    *,
    world_size: int,
    counter_chunks: int = 1,
    chunk_bands: int = 0,
) -> dict:
    """``fp8_config`` for the scatter GEMM at ``world_size`` ranks: on gfx950,
    mori's ptpc tile where the hook's walk takes it -- N and K whole tiles, every
    peer's ``M / world_size`` rows whole row tiles, and ``counter_chunks`` chunks
    of those row bands as ``compile_triton_gemm_scatter_fp8`` counts them."""

    def fits(bm, bn, bk):
        if N % bn or K % bk or M % world_size or M // world_size % bm:
            return False
        bands = M // world_size // bm
        if chunk_bands:
            return counter_chunks == -(-bands // chunk_bands)
        return bands % counter_chunks == 0

    return fp8_config(quant, M, N, K, fits=fits)


def compile_triton_gemm_scatter_fp8(
    cfg,
    rank: int,
    *,
    K: int,
    quant: str,
    sdma_queues: int = 1,
    fuse: bool = True,
    emit_put: bool = True,
    config: dict | None = None,
    order: str = "hook",
    chunk_bands: int = 0,
    relaxed_rows: bool = False,
    pipe_groups: int = 0,
    atomic_order: str = "acq_rel",
):
    """The Triton fp8 GEMM for ``quant``, with (``fuse=True``) or without the
    hooked scatter tail.

    Returns ``launch(A, B_T, C, A_scale, B_scale, c_m, c_n, dev_comm, win,
    stream=None)`` -- the FlyDSL kernel's signature -- with the configuration it
    runs as ``launch.config``. ``A`` and ``B_T`` are flat int8 views of fp8
    ``[M, K]`` and of the plain ``[N, K]`` weight. ``A_scale`` and ``B_scale``
    are the scale tensors in ``make_operands``' shapes, read through their
    strides: ptpc ``[M]`` and ``[N]``; blockscale ``[M, K/128]`` (column-major
    is fine) and ``[N/128, K/128]``; mxfp8 / mxfp8_raw e8m0 bytes ``[M, K/32]``
    and ``[N/32, K/32]``. The kernel runs on torch's current stream; ``stream``,
    if given, has to be that one (``ValueError`` otherwise).

    ``fuse=False`` is the kernel unchanged: its own tile order, no tail.
    ``order="own"`` keeps the kernel's tile order with the tail. ``chunk_bands``,
    ``relaxed_rows``, ``pipe_groups`` and ``atomic_order`` are the FlyDSL
    kernel's (``compile_fused_gemm_scatter``), with its rules.
    """
    if quant not in QUANTS:
        raise ValueError(f"quant={quant!r} is not one of {QUANTS}")
    if order not in ("hook", "own"):
        raise ValueError(f"order={order!r} is not 'hook' or 'own'")
    if atomic_order not in COUNTER_ORDERS:
        raise ValueError(
            f"atomic_order={atomic_order!r} is not one of {COUNTER_ORDERS}"
        )
    if cfg.fp8_scatter or getattr(cfg, "compact_recv", False):
        raise ValueError(
            "the Triton fp8 GEMMs store BF16 C: the fp8 wire (it compresses C in "
            "the GEMM's epilogue) and the compact layout are the FlyDSL kernel's"
        )
    if cfg.elem_bytes != 2:
        raise ValueError(f"the Triton GEMMs store BF16 C; elem_bytes={cfg.elem_bytes}")
    ws, M, N = cfg.world_size, cfg.m, cfg.n
    if config is None:
        config = gemm_ar_fp8_config(
            quant,
            M,
            N,
            K,
            world_size=ws,
            # fused or not, so a split and a fused compile of one cfg run one tile
            counter_chunks=cfg.counter_chunks,
            chunk_bands=chunk_bands,
        )
    config = dict(config)
    BM, BN, BK = (config[k] for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"))
    if config.get("NUM_KSPLIT", 1) != 1 or config.get("FUSED_SPLITK"):
        # Split-K needs a reduce after the GEMM, and the tail would count
        # partial tiles.
        raise ValueError(f"the config splits K ({config}); unsupported")
    if quant == "blockscale" and BK != SCALE_BLOCK:
        raise ValueError(f"the blockscale kernel needs BLOCK_SIZE_K=128, got {BK}")
    if N % BN or K % BK:
        raise ValueError(f"N={N}, K={K} must be multiples of the config's {BN} x {BK}")
    slice_rows = M // ws
    whole = M % ws == 0 and slice_rows % BM == 0
    if fuse and relaxed_rows:
        if order != "own":
            raise ValueError(
                "relaxed rows need order='own': the hook walk needs whole-tile slices"
            )
        if not chunk_bands or slice_rows < BM:
            raise ValueError("relaxed rows need chunk_bands and a full tile per peer")
    elif fuse and not whole:
        raise ValueError(
            f"each peer's {M}/{ws} rows must be whole {BM}-row tiles (or relaxed_rows)"
        )
    m_tiles_per_peer = -(-slice_rows // BM)
    chunks = cfg.counter_chunks if fuse else 1
    if fuse and chunk_bands and chunks != -(-m_tiles_per_peer // chunk_bands):
        raise ValueError(
            f"chunk_bands={chunk_bands} makes {-(-m_tiles_per_peer // chunk_bands)} "
            f"chunks of the {m_tiles_per_peer} row bands, got counter_chunks={chunks}"
        )
    if fuse and not chunk_bands and m_tiles_per_peer % chunks:
        raise ValueError(
            f"counter_chunks={chunks} must divide the {m_tiles_per_peer} row bands"
        )
    m_tiles_per_chunk = (
        (chunk_bands or max(1, m_tiles_per_peer // chunks)) if fuse else 1
    )
    if pipe_groups:
        if not fuse or relaxed_rows or order != "hook":
            raise ValueError("pipe_groups needs the fused tail on the hook's walk")
        if pipe_groups > PIPE_TICKETS or chunks % pipe_groups:
            raise ValueError(
                f"pipe_groups={pipe_groups} must be <= {PIPE_TICKETS} and divide "
                f"chunks={chunks}"
            )
        if cfg.gather_bands < pipe_counter_slots(ws):
            raise ValueError(
                f"pipe_groups needs gather_bands >= {pipe_counter_slots(ws)} for its "
                f"counters at world_size {ws}, got {cfg.gather_bands}"
            )
    hook = dict(
        FUSE=fuse,
        OWN_ORDER=order == "own",
        RANK=rank,
        WS=ws,
        M_TILES_PER_PEER=m_tiles_per_peer,
        M_TILES_PER_CHUNK=m_tiles_per_chunk,
        CHUNKS=chunks,
        SLICE_ROWS=slice_rows,
        CHUNK_BYTES=m_tiles_per_chunk * BM * N * 2,
        SLICE_BYTES=cfg.scatter_slice_bytes,
        IN_OFF=cfg.input_off,
        RECV_OFF=cfg.recv_slot_off(rank) if cfg.recv_slots else 0,
        COUNTER_OFF=cfg.counter_off,
        LOCK_OFF=cfg.lock_off,
        QUEUES=sdma_queues,
        EMIT_PUT=1 if emit_put else 0,
        CTR_ORDER=COUNTER_ORDERS[atomic_order],
        # The pipe's counters sit in the gather's band counters, as the FlyDSL
        # kernel's: PIPE_TICKETS group tickets, then one posted-chunk count per
        # destination (pipe_counter_slots).
        PIPE_GROUP_CHUNKS=chunks // pipe_groups if pipe_groups else 0,
        POSTED_OFF=cfg.gather_counter_off + PIPE_TICKETS * 4 if pipe_groups else 0,
    )
    extern_libs = cco.get_extern_libs() if fuse else None
    num_xcds = _num_xcds()
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    # GROUP_K / GROUP_N are set from the scale shapes at launch, as the kernel's
    # entry point does (which also leaves them in its cached config).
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

    def launch(A, B_T, C, A_scale, B_scale, c_m, c_n, dev_comm, win, stream=None):
        # Triton launches on torch's current stream, so the caller's has to be it.
        _check_stream(stream)
        import torch

        if c_m != M or c_n != N:
            raise ValueError(f"compiled for [{M}, {N}], called with [{c_m}, {c_n}]")
        x = A.view(-1).view(torch.float8_e4m3fn).view(M, K)
        w = B_T.view(-1).view(torch.float8_e4m3fn).view(N, K)
        y = C.view(-1).view(M, N)
        kw = {} if extern_libs is None else {"extern_libs": extern_libs}
        if quant == "ptpc":
            # As gemm_a8w8 calls it: w goes in transposed, (stride_bk, stride_bn) =
            # (1, K); the scales are read per row and per column.
            _gemm_a8w8_kernel[grid](
                x, w.T, A_scale, B_scale, None, y, M, N, K,
                x.stride(0), x.stride(1), w.stride(1), w.stride(0),
                0, y.stride(0), y.stride(1), int(dev_comm), int(win), False,
                **kernel_config, NUM_XCDS=num_xcds, **hook, **kw,
            )  # fmt: skip
        elif quant == "blockscale":
            # As gemm_a8w8_blockscale calls it: w and its scale go in transposed;
            # GROUP_K / GROUP_N from the scale shapes.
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
            # As gemm_afp8wfp8 calls it, with 1x32 activation groups and 32x32
            # weight blocks, unsplit, on fp8 / byte pointers.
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

    launch.config = config
    return launch


__all__ = [
    "compile_triton_gemm_scatter_fp8",
    "fp8_config",
    "gemm_ar_fp8_config",
    "GFX950_PTPC_CONFIG",
    "QUANTS",
]
