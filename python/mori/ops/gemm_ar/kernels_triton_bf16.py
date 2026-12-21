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
"""The BF16 GEMM of the fused all-reduce scatter in Triton, on the cco fusion hooks.

The Triton counterpart of ``compile_fused_gemm_scatter_bf16``
(``kernels_fused_bf16.py``, FlyDSL). The kernel below is the BF16 GEMM
``_gemm_a16_w16_kernel`` of aiter 99211b6f4 (``ops/triton/_triton_kernels/gemm/
basic/gemm_a16w16.py``) with its ``remap_xcd`` / ``pid_grid`` helpers, copied
unchanged except for the lines marked ``[cco]``:

1. the tile walk: ``cco.fusion_gemm_ar_tile_m`` / ``_tile_n`` replace the kernel's
   XCD remap and grouped order, so every destination's first chunk is ready early;
2. the epilogue tail: ``cco.fusion_gemm_ar_tile_done`` after the kernel's store of C.

C itself is the third part of the contract and needs no call: the host points
``c_ptr`` at this rank's input region of the window, as the other fused GEMMs do.

``FUSE=False`` compiles the kernel as shipped, which is the split and GEMM-only
control. The launch configuration is the kernel's tuned one for the shape
(``bf16_config``): the tile, pipelining and waves per EU its own entry point
runs. The window layout, counters and locks are ``kernels_fused_bf16.py``'s
(``ArConfig``), and so is the launch signature.
"""

import triton
import triton.language as tl

from mori.ir.triton import cco


# ---- the tile-order helpers (common/pid_preprocessing.py), unchanged ----
@triton.jit
def remap_xcd(pid, GRID_MN, NUM_XCDS: tl.constexpr = 8):
    # Legacy callers discard the result and rely on the default. Callers using
    # the remapped PID must pass the device's XCD count.
    ## pid remapping on xcds
    # Number of pids per XCD in the new arrangement
    pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
    # When GRID_MN cannot divide NUM_XCDS, some xcds will have
    # pids_per_xcd pids, the other will have pids_per_xcd - 1 pids.
    # We calculate the number of xcds that have pids_per_xcd pids as
    # tall_xcds
    tall_xcds = GRID_MN % NUM_XCDS
    if tall_xcds == 0:
        tall_xcds = tl.cast(NUM_XCDS, tall_xcds.type)
    # Compute current XCD and local pid within the XCD
    xcd = pid % NUM_XCDS
    local_pid = pid // NUM_XCDS
    # Calculate new pid based on the new grouping
    # Note that we need to consider the following two cases:
    # 1. the current pid is on a tall xcd
    # 2. the current pid is on a short xcd
    if xcd < tall_xcds:
        pid = xcd * pids_per_xcd + local_pid
    else:
        pid = (
            tall_xcds * pids_per_xcd
            + (xcd - tall_xcds) * (pids_per_xcd - 1)
            + local_pid
        )

    return pid


@triton.jit
def pid_grid(pid: int, num_pid_m: int, num_pid_n: int, GROUP_SIZE_M: tl.constexpr = 1):
    """
    Maps 1D pid to 2D grid coords (pid_m, pid_n).

    Args:
        - pid: 1D pid
        - num_pid_m: grid m size
        - num_pid_n: grid n size
        - GROUP_SIZE_M: tl.constexpr: default is 1
    """
    if GROUP_SIZE_M == 1:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        tl.assume(group_size_m >= 0)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    return pid_m, pid_n


# ---- the GEMM: copied unchanged except the [cco] lines ----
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
    # [cco] the fusion: ArConfig's layout, folded in as constants
    FUSE: tl.constexpr,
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
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    if FUSE:
        # [cco] hook 1: the destination-rotated, chunk-major tile walk, in
        # place of the remap below (the host keeps NUM_KSPLIT at 1).
        pid_k = pid_unified % NUM_KSPLIT
        pid_m = cco.fusion_gemm_ar_tile_m(
            linear=pid_unified,
            n_blocks=num_pid_n,
            ws=WS,
            rank=RANK,
            m_tiles_per_peer=M_TILES_PER_PEER,
        )
        pid_n = cco.fusion_gemm_ar_tile_n(linear=pid_unified, n_blocks=num_pid_n)
    else:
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
            # thread calls it, after its stores of this tile.
            cco.fusion_gemm_ar_tile_done(
                dc=dev_comm,
                win=win,
                block_m=pid_m,
                rank=RANK,
                m=WS * SLICE_ROWS,
                slice_rows=SLICE_ROWS,
                block_rows=BLOCK_SIZE_M,
                n_blocks=num_pid_n,
                m_tiles_per_chunk=M_TILES_PER_CHUNK,
                chunks=CHUNKS,
                counter_off=COUNTER_OFF,
                lock_off=LOCK_OFF,
                queues=QUEUES,
                emit_put=EMIT_PUT,
                ctr_order=3,  # acq_rel
                # segment 0, the chunk's C rows: this rank's input region (the
                # destination's slice) -> the destination's recv slot
                s0_src=IN_OFF,
                s0_src_peer=SLICE_BYTES,
                s0_dst=RECV_OFF,
                s0_chunk=CHUNK_BYTES,
                s0_width=CHUNK_BYTES,
            )


#: The tuned gfx950 GEMM-A16W16 DEFAULT.json of 99211b6f4, the buckets above M=512
#: (the tuned N=7168-K=1536 file stops at M=256): what bf16_config falls back
#: to when the installed tables cannot be read.
_PINNED_A16W16 = {
    2048: dict(
        BLOCK_SIZE_M=256, BLOCK_SIZE_N=256, BLOCK_SIZE_K=64, GROUP_SIZE_M=1,
        num_warps=8, num_stages=2, waves_per_eu=2, matrix_instr_nonkdim=16,
        cache_modifier=None, NUM_KSPLIT=1,
    ),
    None: dict(
        BLOCK_SIZE_M=256, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, GROUP_SIZE_M=8,
        num_warps=8, num_stages=3, waves_per_eu=2, matrix_instr_nonkdim=16,
        cache_modifier=None, NUM_KSPLIT=1,
    ),
}  # fmt: skip


def _pinned(table, M, K):
    for bound, config in table.items():
        if bound is not None and M <= bound:
            break
    else:
        config = table[None]
    return dict(config, SPLITK_BLOCK_SIZE=K)


def bf16_config(M: int, N: int, K: int) -> dict:
    """The kernel's tuned launch configuration for an ``[M, K] x [N, K]^T`` BF16 GEMM.

    The lookup its own entry point (aiter's ``gemm_a16w16``) makes: the tuned
    file for (N, K), else the arch default, by M bucket. Without the installed
    tables, 99211b6f4's values for M above 512 (``config_source`` says which).
    """
    try:
        from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w16 import (
            _get_config,
        )
    except Exception as e:  # not installed, or fails to import
        if M <= 512:
            raise
        import warnings

        warnings.warn(
            f"the tuned gemm_a16w16 configs are unavailable ({e!r}); using the pinned copy"
        )
        return dict(_pinned(_PINNED_A16W16, M, K), config_source="pinned-99211b6f4")
    config, _ = _get_config(M, N, K)
    return dict(config, config_source="tuned")


def _num_xcds() -> int:
    try:
        from aiter.ops.triton.utils.device_info import get_num_xcds
    except ImportError:
        return 8
    return get_num_xcds()


def _check_stream(stream) -> None:
    """Raise unless ``stream`` is the stream Triton will launch on: torch's
    current one. The launchers take ``stream`` for the FlyDSL launchers'
    signature -- None, or an ``fx.Stream`` or what one wraps (a torch stream, a
    raw handle, None for the null stream) -- and check it rather than switch
    torch's current stream to it on every call."""
    if stream is None:
        return
    import torch

    # Resolved as fx.Stream resolves it at a FlyDSL launch.
    raw = stream.value if hasattr(stream, "_is_stream_param") else stream
    raw = 0 if raw is None else getattr(raw, "cuda_stream", raw)
    # And the current stream as Triton's launcher looks it up.
    device = torch.cuda.current_device()
    try:
        current = torch._C._cuda_getCurrentRawStream(device)
    except AttributeError:
        current = torch.cuda.current_stream(device).cuda_stream
    if raw != current:
        raise ValueError(
            f"stream {raw!r} is not torch's current stream ({current!r}), which "
            f"Triton launches on: launch under torch.cuda.stream(...) instead"
        )


def compile_triton_gemm_scatter_bf16(
    cfg,
    rank: int,
    *,
    K: int,
    sdma_queues: int = 1,
    fuse: bool = True,
    emit_put: bool = True,
    config: dict | None = None,
):
    """The Triton BF16 GEMM with (``fuse=True``) or without the hooked scatter tail.

    Returns a launcher with ``compile_fused_gemm_scatter_bf16``'s signature and
    the configuration it runs (``launch.config``). ``fuse=False`` is the kernel
    unchanged: its own tile order and no tail. The kernel runs on torch's current
    stream; ``stream``, if given, has to be that one (``ValueError`` otherwise).
    """
    if cfg.fp8_scatter or getattr(cfg, "compact_recv", False):
        raise ValueError("the Triton GEMM supports only the plain BF16 scatter")
    if cfg.elem_bytes != 2:
        raise ValueError(f"the Triton GEMM stores BF16 C; elem_bytes={cfg.elem_bytes}")
    ws, M, N = cfg.world_size, cfg.m, cfg.n
    config = dict(config) if config is not None else bf16_config(M, N, K)
    kernel_config = {k: v for k, v in config.items() if k != "config_source"}
    BM, BN = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]
    if config.get("NUM_KSPLIT", 1) != 1:
        # Split-K needs the kernel's reduce pass after this one, and the fused
        # tail would count partial tiles.
        raise ValueError(f"the config splits K ({config['NUM_KSPLIT']}); unsupported")
    if M % BM or N % BN:
        raise ValueError(
            f"M={M}, N={N} must be multiples of the config's {BM} x {BN} tile"
        )
    slice_rows = M // ws
    if slice_rows % BM:
        raise ValueError(f"each peer's {slice_rows} rows must be whole {BM}-row tiles")
    n_blocks = N // BN
    m_tiles_per_peer = slice_rows // BM
    chunks = cfg.counter_chunks if fuse else 1
    if fuse and m_tiles_per_peer % chunks:
        raise ValueError(
            f"counter_chunks={chunks} must divide the {m_tiles_per_peer} row bands"
        )
    m_tiles_per_chunk = max(1, m_tiles_per_peer // chunks)
    hook_consts = dict(
        FUSE=fuse,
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
    )
    extern_libs = cco.get_extern_libs() if fuse else None
    num_xcds = _num_xcds()
    grid = ((M // BM) * n_blocks,)

    def launch(A, B_T, C, A_scale, B_scale, c_m, c_n, dev_comm, win, stream=None):
        # Triton launches on torch's current stream, so the caller's has to be
        # it; A_scale / B_scale are unread, as in BF16.
        _check_stream(stream)
        import torch

        if c_m != M or c_n != N:
            raise ValueError(f"compiled for [{M}, {N}], called with [{c_m}, {c_n}]")
        kw = {} if extern_libs is None else {"extern_libs": extern_libs}
        # The original call: w is [N, K] and goes in transposed, (stride_bk, stride_bn)
        # = (1, K).
        _gemm_a16_w16_kernel[grid](
            A.view(-1).view(torch.bfloat16),
            B_T.view(-1).view(torch.bfloat16),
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
            activation="",
            use_activation=False,
            ADD_BIAS=False,
            SKIP_REDUCE=False,
            **kernel_config,
            NUM_XCDS=num_xcds,
            **hook_consts,
            **kw,
        )

    launch.config = config
    return launch


__all__ = ["compile_triton_gemm_scatter_bf16", "bf16_config"]
