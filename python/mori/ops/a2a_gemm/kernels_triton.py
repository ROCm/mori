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
"""The all-to-all's consumer in Triton, attached by the cco fusion hooks.

The Triton counterpart of ``compile_a2a_gemm`` (``kernels.py``, FlyDSL): ptpc, A
gathered along K from the peers -- source ``s`` owns columns ``[s*k_shard,
(s+1)*k_shard)`` -- and B the plain ``[N, K]`` weight. The kernel is the fp8 GEMM
``_gemm_a8w8_kernel`` of aiter 99211b6f4 (``ops/triton/_triton_kernels/gemm/
basic/gemm_a8w8.py``), copied unchanged except the lines marked ``[cco]``:

0. ``cco.fusion_a2a_gemm_post``: the poster -- block 0's lanes push this rank's
   ``send[p]`` into ``p``'s ``recv[rank]``, one put per band, with a trailing
   remote signal;
1. ``cco.fusion_a2a_gemm_tile_m`` / ``_tile_n``: row-major, block 0 on the last
   tile -- or, with ``order="own"``, the kernel's own order: the gates are keyed
   by the tile;
2. ``cco.fusion_a2a_gemm_wait_tile``: the gate before the mainloop, every peer's
   band of the tile's rows -- the FlyDSL kernel's ``wait="tile"``. Not its
   ``wait="segment"``: that gate sits inside the K loop, before a remote
   segment's first load, and Triton's software pipeliner issues a later
   iteration's loads before that iteration's body runs;
3. ``cco.fusion_a2a_gemm_drain`` after the store: the poster's deferred quiet.

The mainloop reads A one source segment at a time, as the FlyDSL kernel does:
this rank's own (in ``send``, never travelling) first, then the others
rank-rotated, so a tile starts before anything has arrived. The ``[cco]`` lines
at the top of the K loop re-point A at the segment's slot in the window and B at
its K columns. ``SEGMENTED=False`` is the kernel as shipped over a plain
``[M, K]`` A, which ``check_triton_kernels.py`` compares with the original. The
launch configuration is the kernel's tuned one for the shape (``fp8_config``), or
on gfx950 mori's ptpc tile where it fits (``a2a_gemm_config``).
"""

import triton
import triton.language as tl

from mori.ir.triton import cco
from mori.ops.gemm_ar.kernels_triton_bf16 import (
    _check_stream,
    _num_xcds,
    pid_grid,
    remap_xcd,
)
from mori.ops.gemm_ar.kernels_triton_fp8 import fp8_config

#: The gate, as compile_a2a_gemm's ``wait``: per tile only (see 2. above).
WAITS = ("tile",)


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
    # [cco] the fusion: A2aGemmConfig's layout, folded in as constants
    FUSE: tl.constexpr,
    SEGMENTED: tl.constexpr,
    POST: tl.constexpr,
    GATE: tl.constexpr,
    OWN_ORDER: tl.constexpr,
    ACQUIRE: tl.constexpr,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    K_SHARD: tl.constexpr,
    KS: tl.constexpr,
    OWN_SEG: tl.constexpr,
    RECV_REL: tl.constexpr,
    SLOT: tl.constexpr,
    TILES: tl.constexpr,
    NB: tl.constexpr,
    MTPC: tl.constexpr,
    CHUNKS: tl.constexpr,
    QUEUES: tl.constexpr,
    SIG_BASE_OFF: tl.constexpr,
    P_SRC: tl.constexpr,
    P_SRC_PEER: tl.constexpr,
    P_DST: tl.constexpr,
    P_CHUNK: tl.constexpr,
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
    if FUSE and POST:
        # [cco] hook 0: the poster. Block 0's lanes push this rank's send[p]
        # into p's recv[rank], one put per band, each with a trailing remote
        # signal; the quiet is deferred to the drain (hook 3).
        cco.fusion_a2a_gemm_post(
            dc=dev_comm,
            win=win,
            rank=RANK,
            ws=WS,
            chunks=CHUNKS,
            queues=QUEUES,
            s0_src=P_SRC,
            s0_src_peer=P_SRC_PEER,
            s0_dst=P_DST,
            s0_chunk=P_CHUNK,
            s0_width=P_CHUNK,
        )
    if FUSE and not OWN_ORDER:
        pid_k = pid_unified % NUM_KSPLIT  # [cco]
        # [cco] hook 1: the walk -- row-major, rotated by one so block 0 (the
        # poster) takes the last tile, which waits for the last band anyway --
        # in place of the kernel's own order (NUM_KSPLIT is 1).
        pid_m = cco.fusion_a2a_gemm_tile_m(t=pid_unified, tiles=TILES, nb=NB)
        pid_n = cco.fusion_a2a_gemm_tile_n(t=pid_unified, tiles=TILES, nb=NB)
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
        if FUSE and GATE:
            # [cco] hook 2: the gate per tile. Block-cooperative, before any A
            # load: every peer's band of this tile's rows.
            cco.fusion_a2a_gemm_wait_tile(
                dc=dev_comm,
                win=win,
                rank=RANK,
                ws=WS,
                chunk=pid_m // MTPC,
                qid=RANK % QUEUES,
                sig_base_off=SIG_BASE_OFF,
                acquire=ACQUIRE,
            )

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
            if SEGMENTED:
                # [cco] K step k reads source src's segment: this rank's own
                # first, then the others rank-rotated. A from wherever src's
                # [m_local, k_shard] segment lies in the window, B from src's K
                # columns.
                src = (RANK + k // KS) % WS
                kk = (k % KS) * BLOCK_SIZE_K
                seg = tl.where(src == RANK, OWN_SEG, RECV_REL + src.to(tl.int64) * SLOT)
                a_ptrs = (
                    a_ptr + seg + offs_am[:, None].to(tl.int64) * K_SHARD
                    + (kk + offs_k)[None, :]
                )  # fmt: skip
                b_ptrs = (
                    b_ptr + (src * K_SHARD + kk + offs_k)[:, None].to(tl.int64) * stride_bk
                    + offs_bn[None, :] * stride_bn
                )  # fmt: skip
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
        if FUSE and POST:
            # [cco] hook 3: the poster's deferred quiet, after block 0's own
            # tile. Block-cooperative.
            cco.fusion_a2a_gemm_drain(dc=dev_comm, rank=RANK, ws=WS, queues=QUEUES)


def a2a_gemm_config(
    M: int, N: int, K: int, *, k_shard: int | None = None, block_m: int | None = None
) -> dict:
    """``fp8_config``'s ptpc for the consumer GEMM of ``[M, K] x [N, K]^T``. Given
    ``k_shard``, on gfx950 it is mori's ptpc tile where that tile's K step is whole
    in ``K`` and in a source's ``k_shard``, and its rows whole in ``M`` and in the
    layout's ``block_m``-row tiles (``None``: no layout rows). A band is whole
    ``block_m`` tiles, so the chunk count never decides the tile."""

    def fits(bm, bn, bk):
        if k_shard is None or K % bk or k_shard % bk or M % bm:
            return False
        return block_m is None or block_m % bm == 0

    return fp8_config("ptpc", M, N, K, fits=fits)


def compile_triton_a2a_gemm(
    cfg,
    rank: int,
    *,
    N: int,
    fuse: bool = True,
    self_from_send: bool = True,
    sdma_queues: int = 1,
    wait: str = "tile",
    acquire: str = "inv",
    post: bool = True,
    gate: bool = True,
    segmented: bool = True,
    config: dict | None = None,
    order: str = "hook",
):
    """The Triton fp8 GEMM as the all-to-all's consumer (``fuse=True``, on the
    hooks) or over an already-filled ``recv`` (``fuse=False``); ``segmented=False``
    is the kernel unchanged over a plain ``[m_local, K]`` A.

    Returns ``launch(A, B_T, C, A_scale, B_scale, dev_comm, win, stream=None)``,
    ``compile_a2a_gemm``'s, but ``B_T`` is the plain ``[N, K]`` fp8 weight (a flat
    int8 view); ``launch.config`` is the configuration it runs. ``A`` is the
    window from ``send_off`` (segmented) or the plain ``[m_local, K]`` A, a flat
    int8 view either way. The kernel runs on torch's current stream;
    ``stream``, if given, has to be that one (``ValueError`` otherwise).
    ``self_from_send`` and ``acquire`` are ``compile_a2a_gemm``'s; ``wait`` is
    its ``"tile"`` only. ``gate=False`` drops the wait: a negative control that
    must fail validation.
    """
    import torch

    cfg.validate()
    if wait not in WAITS:
        raise ValueError(f"wait must be one of {WAITS}, got {wait!r}")
    if acquire not in ("inv", "none"):
        raise ValueError(f"acquire must be inv or none, got {acquire!r}")
    if order not in ("hook", "own"):
        raise ValueError(f"order={order!r} is not 'hook' or 'own'")
    if fuse and not (segmented and self_from_send):
        raise ValueError("the fused path pushes from send and reads its own from there")
    ws, K, M = cfg.world_size, cfg.k, cfg.m_local
    if config is None:
        # cfg's row tile, fused or not: every mode and chunk count of a shape
        # and block_m runs one tile
        config = a2a_gemm_config(M, N, K, k_shard=cfg.k_shard, block_m=cfg.block_m)
    config = dict(config)
    BM, BN, BK = (config[k] for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"))
    if config.get("NUM_KSPLIT", 1) != 1:
        raise ValueError(f"the config splits K ({config}); unsupported")
    if K % BK or cfg.k_shard % BK:
        raise ValueError(
            f"K={K} and k_shard={cfg.k_shard} must be whole {BK}-wide K steps"
        )
    if cfg.partial_m:
        raise ValueError(
            f"m_local={cfg.m_local} must be whole block_m={cfg.block_m} row tiles "
            f"here (a partial last tile is the FlyDSL bf16 GEMM's)"
        )
    band = cfg.chunk_rows  # the last band may be short (layout.py)
    if fuse and band % BM:
        # A tile waits on the band its rows are in: one band per tile.
        raise ValueError(
            f"a band's {band} rows must be whole {BM}-row tiles of the kernel's"
        )
    nb = triton.cdiv(N, BN)
    hook = dict(
        FUSE=fuse,
        SEGMENTED=segmented,
        POST=post,
        GATE=gate,
        OWN_ORDER=order == "own",
        ACQUIRE=1 if acquire == "inv" else 0,
        RANK=rank,
        WS=ws,
        K_SHARD=cfg.k_shard,
        KS=cfg.k_shard // BK,
        OWN_SEG=cfg.segment_off(rank, rank, self_from_send=self_from_send),
        RECV_REL=cfg.recv_off - cfg.send_off,
        SLOT=cfg.recv_slot_bytes,
        TILES=triton.cdiv(M, BM) * nb,
        NB=nb,
        MTPC=max(1, band // BM),
        CHUNKS=cfg.chunks,
        QUEUES=sdma_queues,
        SIG_BASE_OFF=cfg.sig_base_off,
        P_SRC=cfg.send_off,
        P_SRC_PEER=cfg.slab_bytes,
        P_DST=cfg.recv_slot_off(rank),
        P_CHUNK=cfg.chunk_bytes,
    )
    extern_libs = cco.get_extern_libs() if fuse else None
    kw = {} if extern_libs is None else {"extern_libs": extern_libs}
    num_xcds = _num_xcds()
    grid = (triton.cdiv(M, BM) * nb,)
    kernel_config = {k: v for k, v in config.items() if k != "config_source"}

    def launch(A, B_T, C, A_scale, B_scale, dev_comm, win, stream=None):
        # Triton launches on torch's current stream, so the caller's has to be
        # it. Segmented, the [cco] lines address A themselves; the strides below
        # only seed the kernel's first pointers.
        _check_stream(stream)
        x = A.view(-1).view(torch.float8_e4m3fn)
        sam, sak = (cfg.k_shard, 1) if segmented else (K, 1)
        if not segmented:
            x = x[: M * K]
        w = B_T.view(-1).view(torch.float8_e4m3fn).view(N, K)
        y = C.view(-1).view(torch.bfloat16).view(M, N)
        _gemm_a8w8_kernel[grid](
            x, w.T, A_scale, B_scale, None, y, M, N, K,
            sam, sak, w.stride(1), w.stride(0), 0, y.stride(0), y.stride(1),
            int(dev_comm), int(win), False,
            **kernel_config, NUM_XCDS=num_xcds, **hook, **kw,
        )  # fmt: skip

    launch.config = config
    return launch


__all__ = ["compile_triton_a2a_gemm", "a2a_gemm_config", "WAITS"]
