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
"""The all-gather's consumer in Triton, on the cco fusion hooks.

The Triton counterpart of ``compile_ag_gemm`` (``kernels.py``, FlyDSL): the GEMM
reads its A rows out of the window as peers' copy engines land them, so it has to
wait for them, not just announce its own output. The kernel is the fp8 GEMM
``_gemm_a8w8_kernel`` of aiter 99211b6f4 (``ops/triton/_triton_kernels/gemm/
basic/gemm_a8w8.py``; per-token A scale, per-channel B scale), copied unchanged
except for the lines marked ``[cco]``:

1. ``cco.fusion_agg_epoch``: this call's epoch;
2. ``cco.fusion_agg_post``: the poster -- block 0 pushes this rank's rows and
   their scales (two segments) to every peer, band by band;
3. ``cco.fusion_agg_tile_m`` / ``_tile_n``: own rows first, then the bands in
   the order they arrive, in place of the kernel's XCD remap and grouped order;
4. ``cco.fusion_agg_wait_tile``: the gate, before the tile's first load of A or
   of its scale.

The gate is keyed by the row tile, not by the walk, so ``order="own"`` keeps the
kernel's own tile order instead (its XCD remap and grouped walk) and drops only
hook 3: the attach for a GEMM that will not give up its order.

``FUSE=False`` compiles the kernel as shipped: the split and GEMM-only control.
The launch configuration is the kernel's tuned one, by M bucket
(``ag_gemm_config``). The window, the epoch, the flags and the closing barrier
are ``kernels.py``'s (``AgGemmConfig``, ``build_phases``), and so is the launch
signature, except that ``B_T`` is the plain ``[N, K]`` weight -- the kernel reads
it as stored, not through ``preshuffle_b``.
"""

import triton
import triton.language as tl

from mori.cco.device.fusion import Segment, segment_args
from mori.ir.triton import cco
from mori.ops.gemm_ar.kernels_triton_bf16 import _num_xcds, _pinned, pid_grid, remap_xcd

from .layout import MAX_CHUNKS


# ---- the GEMM: copied unchanged except the [cco] lines ----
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
    # [cco] the fusion: AgGemmConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    GATE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    LOCAL_TILES: tl.constexpr,
    N_BLOCKS: tl.constexpr,
    M_TILES_PER_CHUNK: tl.constexpr,
    M_TILES_LOCAL: tl.constexpr,
    CHUNKS: tl.constexpr,
    EPOCH_OFF: tl.constexpr,
    FLAG_OFF: tl.constexpr,
    MAX_CHUNKS_: tl.constexpr,
    QUEUES: tl.constexpr,
    ROWS_OFF: tl.constexpr,
    ROWS_CHUNK: tl.constexpr,
    SCALES_OFF: tl.constexpr,
    SCALES_CHUNK: tl.constexpr,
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
    if FUSE:
        # [cco] hooks 1-2: this call's epoch, and the poster (block 0).
        epoch = cco.fusion_agg_epoch(win=win, rank=RANK, epoch_off=EPOCH_OFF)
        cco.fusion_agg_post(
            dc=dev_comm,
            win=win,
            rank=RANK,
            ws=WS,
            epoch=epoch,
            chunks=CHUNKS,
            flag_off=FLAG_OFF,
            max_chunks=MAX_CHUNKS_,
            queues=QUEUES,
            # the payload, as two segments: a band's rows, then its scales
            s0_src=ROWS_OFF,
            s0_dst=ROWS_OFF,
            s0_chunk=ROWS_CHUNK,
            s0_width=ROWS_CHUNK,
            s1_src=SCALES_OFF,
            s1_dst=SCALES_OFF,
            s1_chunk=SCALES_CHUNK,
            s1_width=SCALES_CHUNK,
        )
    if FUSE and not OWN_ORDER:
        # [cco] hook 3: the walk -- this rank's own rows first, then the bands
        # in arrival order -- in place of the remap below (the host keeps
        # NUM_KSPLIT at 1).
        pid_k = pid_unified % NUM_KSPLIT
        pid_m = cco.fusion_agg_tile_m(
            t=pid_unified,
            local_tiles=LOCAL_TILES,
            nb=N_BLOCKS,
            mtpc=M_TILES_PER_CHUNK,
            ws=WS,
            rank=RANK,
            mt_local=M_TILES_LOCAL,
        )
        pid_n = cco.fusion_agg_tile_n(
            t=pid_unified, local_tiles=LOCAL_TILES, nb=N_BLOCKS
        )
    else:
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
    if FUSE and GATE:
        # [cco] hook 4: the gate, keyed by the row tile, so it serves either
        # walk. Block-cooperative; a remote tile waits here for the band its
        # rows are in, before anything below reads A or its scale.
        cco.fusion_agg_wait_tile(
            win=win,
            rank=RANK,
            epoch=epoch,
            block_m=pid_m,
            mt_local=M_TILES_LOCAL,
            mtpc=M_TILES_PER_CHUNK,
            flag_off=FLAG_OFF,
            max_chunks=MAX_CHUNKS_,
        )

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


#: The tuned gfx950 GEMM-A8W8 DEFAULT.json of 99211b6f4 above M=512: the fallback
#: when the installed tables cannot be read.
_PINNED_A8W8 = {
    None: dict(
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128, GROUP_SIZE_M=4,
        num_warps=8, num_stages=2, waves_per_eu=4, matrix_instr_nonkdim=16,
        cache_modifier=None, NUM_KSPLIT=1,
    ),
}  # fmt: skip


def ag_gemm_config(M: int, N: int, K: int) -> dict:
    """The kernel's tuned launch configuration for an fp8 ``[M, K] x [N, K]^T``
    per-token / per-channel GEMM, looked up as its own entry point (aiter's
    ``gemm_a8w8``) does; without the installed tables, 99211b6f4's values for M
    above 512."""
    try:
        from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a8w8 import _get_config
    except Exception as e:  # not installed, or fails to import
        if M <= 512:
            raise
        import warnings

        warnings.warn(
            f"the tuned gemm_a8w8 configs are unavailable ({e!r}); using the pinned copy"
        )
        return dict(_pinned(_PINNED_A8W8, M, K), config_source="pinned-99211b6f4")
    config, _ = _get_config(M, N, K)
    return dict(config, config_source="tuned")


def compile_triton_ag_gemm(
    cfg,
    rank: int,
    *,
    N: int,
    fuse: bool = True,
    sdma_queues: int = 1,
    config: dict | None = None,
    gate: bool = True,
    order: str = "hook",
):
    """The Triton fp8 GEMM over the gathered window, as the all-gather's consumer
    (``fuse=True``, on the hooks) or over a window already gathered
    (``fuse=False``: the kernel unchanged).

    ``gate=False`` drops the wait -- a negative control that must fail
    validation, to show the check would see a missing or misplaced gate.
    ``order``: ``"hook"`` walks the hook's order (own rows first);
    ``"own"`` keeps the kernel's order and gates by tile.

    Returns ``launch(A, B_T, C, A_scale, B_scale, dev_comm, win, stream=...)``
    as ``compile_ag_gemm``'s, but ``B_T`` is the plain ``[N, K]`` fp8 weight;
    ``launch.config`` is the configuration it runs.
    """
    cfg.validate()
    if order not in ("hook", "own"):
        raise ValueError(f"order={order!r} is not 'hook' or 'own'")
    ws, K, M = cfg.world_size, cfg.k, cfg.m
    config = dict(config) if config is not None else ag_gemm_config(M, N, K)
    kernel_config = {k: v for k, v in config.items() if k != "config_source"}
    BM, BN = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]
    if config.get("NUM_KSPLIT", 1) != 1:
        raise ValueError(f"the config splits K ({config['NUM_KSPLIT']}); unsupported")
    if cfg.chunk_rows % BM:
        # A tile must sit inside one band to wait on exactly one flag.
        raise ValueError(
            f"a band's {cfg.chunk_rows} rows must be whole {BM}-row tiles of the config"
        )
    nb = (N + BN - 1) // BN
    mt_local = cfg.m_local // BM
    mtpc = cfg.chunk_rows // BM
    rows = Segment(
        src=cfg.recv_slot_off(rank),
        dst=cfg.recv_slot_off(rank),
        chunk=cfg.chunk_bytes,
        width=cfg.chunk_bytes,
    )
    scales = Segment(
        src=cfg.scale_slot_off(rank),
        dst=cfg.scale_slot_off(rank),
        chunk=cfg.chunk_scale_bytes,
        width=cfg.chunk_scale_bytes,
    )
    # The kernel spells the two segments out from these four; check that they
    # are the segments segment_args describes.
    seg = segment_args(rows, scales)
    assert seg == (
        rows.src, 0, rows.src, rows.chunk, rows.width, 1, 0,
        scales.src, 0, scales.src, scales.chunk, scales.width, 1, 0,
    )  # fmt: skip
    hook_consts = dict(
        FUSE=fuse,
        GATE=gate,
        OWN_ORDER=order == "own",
        RANK=rank,
        WS=ws,
        LOCAL_TILES=mt_local * nb,
        N_BLOCKS=nb,
        M_TILES_PER_CHUNK=mtpc,
        M_TILES_LOCAL=mt_local,
        CHUNKS=cfg.chunks,
        EPOCH_OFF=cfg.epoch_off,
        FLAG_OFF=cfg.flag_off,
        MAX_CHUNKS_=MAX_CHUNKS,
        QUEUES=sdma_queues,
        ROWS_OFF=rows.src,
        ROWS_CHUNK=rows.chunk,
        SCALES_OFF=scales.src,
        SCALES_CHUNK=scales.chunk,
    )
    extern_libs = cco.get_extern_libs() if fuse else None
    num_xcds = _num_xcds()
    grid = ((M // BM) * nb,)

    def launch(A, B_T, C, A_scale, B_scale, dev_comm, win, stream=None):
        # Triton launches on torch's current stream, the one the caller's
        # fx.Stream wraps.
        import torch

        kw = {} if extern_libs is None else {"extern_libs": extern_libs}
        # The original call: w is [N, K] and goes in transposed, (stride_bk, stride_bn)
        # = (1, K); C is [M, N].
        _gemm_a8w8_kernel[grid](
            A.view(-1).view(torch.float8_e4m3fn),
            B_T.view(-1).view(torch.float8_e4m3fn),
            A_scale.view(-1),
            B_scale.view(-1),
            None,
            C.view(-1),
            M,
            N,
            K,
            K,
            1,
            1,
            K,
            0,
            N,
            1,
            int(dev_comm),
            int(win),
            False,
            **kernel_config,
            NUM_XCDS=num_xcds,
            **hook_consts,
            **kw,
        )

    launch.config = config
    return launch


__all__ = ["compile_triton_ag_gemm", "ag_gemm_config"]
