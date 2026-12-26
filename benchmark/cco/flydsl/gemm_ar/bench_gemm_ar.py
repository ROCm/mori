#!/usr/bin/env python3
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
"""GEMM + all-reduce at the DSV4-Pro ``wo_b`` shape: fused vs split.

    MORI_SOCKET_IFNAME=lo MORI_ENABLE_SDMA=1 \\
    torchrun --standalone --nproc_per_node=8 bench_gemm_ar.py \\
        --mode fused-sdma -m 4096 -n 7168 -k 1024

Modes, all measuring the same end state (``output`` holds the all-reduced GEMM
result on every rank):

    split-sdma   gemm -> scatter -> reduce -> gather   (4 kernels)
    fused-sdma   gemm+scatter -> drain -> reduce -> gather   (4 kernels)
    fused-lsa    gemm writing straight into the peers -> barrier -> reduce
                 -> gather. gcnasm's "Direct LSA" shape: no staging, no copy
                 engine, and nothing to publish mid-kernel
    split-lsa    gemm -> LSA 2-stage all-reduce        (2 kernels)
    split-rccl   gemm -> torch.distributed all_reduce / reduce_scatter_tensor
                 over RCCL, i.e. what a serving stack runs when nothing is fused
    gemm-only    the GEMM alone, to size the ceiling

``--collective rs`` stops every SDMA mode after the reduce (``rs_order`` /
``fused_rs_order``), so ``output`` holds only this rank's row band of the sum:
``[M/P, N]`` starting at row ``rank*M/P``. That is the reduce-scatter a
sequence-parallel layer runs after its RowParallelLinear.

``split-*`` uses the *same* kernel as ``fused-sdma`` with the epilogue tail
compiled out, so the two differ in one thing only. ``split-lsa`` is included
because LSA is the faster collective, and a fused SDMA path has to beat
``gemm + LSA``, not just ``gemm + SDMA``, to be worth anything.

Headline at the shape the model actually runs -- ``[16384, 7168]`` out, K=2048,
which is a ``--chunked-prefill-size 16384`` TP8 prefill chunk of DSV4-Pro
``wo_b`` (1792 tiles of 256x256 per rank). 8x MI355X, graph replay, median of
31, max over ranks, on an idle box, with the current defaults:

                          --quant ptpc   --quant blockscale
    fused-sdma  (chunks=8)      1114.5us          1146.2us
    split-sdma                  1261.7            1465.5
    split-lsa                   1262.4            1469.9
    fused-lsa   (n_stripe=2)    1365.6            1699.6
    gemm-only                    228.9             388.5

``blockscale`` is the quantisation the model actually runs -- A 1x128 and B
128x128 with fp32 scales -- and is the column to read. ``ptpc`` is the 8-wave
kernel's native per-token/per-channel form, kept because the swap_ab bitwise
test and every earlier measurement are on it.

For scale, the same layer in the running model costs 1491.3us (GEMM 348.0 +
NCCL 1143.3, medians over its 61 layers), and the collective on its own is
1043us for LSA / 1047 for SDMA against 1113 for NCCL. So at the model's own
quantisation ``fused-sdma`` is **21.8% under split and 23.1% under what the
model runs today**.

The margin *grows* with blockscale (11.7% -> 21.8%) for the reason the whole
exercise was about: the GEMM goes 228.9 -> 388.5us while the 489us of link time
does not move, so there is more compute to hide the transfer behind. Our blockscale
GEMM is *not* competitive standalone: 370.5us against CK's 300.4 for its fastest
blockscale instance (64x256, Intrawave v1) measured the same way. A port of
that shape reached CK's instruction mix and not its speed; see the closing
section of ``python/mori/ops/gemm_ar/README.md`` for what that ruled out.

Fusing over SDMA wins, and only because of ``--chunks``; see the table at its
definition in ``run()``. It was pinned to 1 while the GEMM's under-counted
``s_waitcnt`` made every chunked run intermittently wrong, and
with one chunk the fused path overlaps nothing at all. Fusing over LSA still
loses, though by much less since ``--n-stripe 2``: it spends 560us of its GEMM
pushing C over xGMI, where the copy engines move the same bytes in 499.

Read ``python/mori/ops/gemm_ar/kernels_fused.py`` before trusting any fused
number from this benchmark: several of its options are intermittently wrong, and a single
passing run proves nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import flydsl.expr as fx
import torch
import torch.distributed as dist
from mori.cco import (
    GDA_CONNECTION_NONE,
    CCODevCommRequirements,
    Communicator,
    UniqueId,
)
from mori.ops.gemm_ar import (
    ArConfig,
    build_lsa_ar,
    build_sdma_phases,
    compile_fused_gemm_scatter,
    preshuffle_a_scale,
    preshuffle_b,
)
from mori.ops.gemm_ar.kernels_fused_bf16 import compile_fused_gemm_scatter_bf16
from mori.ops.gemm_ar.layout import gather_bands_for
from mori.tensor_utils import from_gpu_ptr
from mori.cco.device.flydsl.launch import PinnedLaunch

VMM_SLACK = 512 * 1024 * 1024
#: Pushes per destination when --chunks is not given (why 8: in run(), above
#: where the count is computed).
DEFAULT_CHUNKS = 8


def _fused_chunks(requested: int, m: int, block_m: int, world_size: int) -> int:
    """The chunk count a fused run takes: ``requested``, halved until it divides
    a peer's row tiles of ``block_m`` rows, which at small M can be fewer than 8."""
    m_tiles_per_peer = max(1, (m + block_m - 1) // block_m // world_size)
    chunks = requested
    while chunks > 1 and m_tiles_per_peer % chunks:
        chunks //= 2
    return chunks


MODES = (
    "gemm-only",
    "split-sdma",
    "fused-sdma",
    "fused-lsa",
    "split-lsa",
    "split-rccl",
)


def _setup_distributed():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        # nccl (RCCL here) only for the split-rccl baseline; its communicator is
        # created on first use, so the other modes pay nothing for asking.
        dist.init_process_group(backend="cpu:gloo,cuda:nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return local_rank, rank, world_size, UniqueId.from_bytes(payload[0])


#: fp8 block-scale group size along K. Fixed by the model's quantiser
#: (``aiter_per1x128_quant``) and by the kernel, whose BLOCK_K is already 128.
SCALE_BK = 128

#: MXFP8 block size, along K for A and along both N and K for B. Fixed by the
#: scaled MFMA, which carries one ue8m0 scale per 32 K per row, and by
#: DeepSeek-V4.1-Flash's checkpoint (``weight_block_size [32, 32]``,
#: ``scale_fmt "ue8m0"``).
MXFP8_BK = 32


def _ue8m0_bytes(shape, g, lo=120, hi=123):
    """Random ue8m0 exponent bytes, i.e. scales 2**(byte-127) around 1e-2.

    ue8m0 *is* the exponent: there is no mantissa, so every scale is exactly a
    power of two and applying it is lossless. That is the whole reason the
    scaled MFMA can take it as an operand.
    """
    e = torch.randint(lo, hi, shape, generator=g, device="cuda", dtype=torch.int32)
    return e.to(torch.uint8)


def _ue8m0_value(e: torch.Tensor) -> torch.Tensor:
    """ue8m0 exponent bytes -> the fp32 powers of two they denote."""
    return torch.exp2(e.to(torch.float32) - 127.0)


def make_operands(rank: int, m: int, n: int, k: int, quant: str = "ptpc"):
    """Deterministic per-rank fp8 operands and their scales.

    Values are kept small so the fp8 rounding is the only error source and the
    all-reduce reference can be built on the host from the same recipe.

    ``quant="ptpc"`` is a8w8 per-token/per-channel: ``sa[M]``, ``sb[N]``, one
    scale for a whole row of A and a whole column of B.

    ``quant="blockscale"`` is what the model actually runs -- A quantised 1x128
    and B 128x128, so both scales vary along K: ``sa[M, K/128]`` and
    ``sb[N/128, K/128]``. The layouts match
    ``aiter.gemm_a8w8_blockscale_bpreshuffle`` so the two can be compared
    directly: **sa is column-major** (sglang's
    ``materialize_bpreshuffle_fp8_scale`` does ``t().contiguous().t()``) and sb
    is row-major. Established by sweeping the four combinations against that
    kernel: only (sa column-major, sb row-major) lands at the fp8 floor
    (1.66e-3); the other three give 0.17-0.32.
    """
    g = torch.Generator(device="cuda").manual_seed(1234 + rank)
    if quant == "bf16":
        # Kimi-K3's o_proj / shared experts: BF16 weights, no scales at all.
        a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.bfloat16)
        b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.bfloat16)
        return a, b, None, None
    a = (torch.randn(m, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, generator=g, device="cuda") / 8).to(torch.float8_e4m3fn)
    if quant == "ptpc":
        sa = (
            torch.rand(m, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
        )
        sb = (
            torch.rand(n, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
        )
        return a, b, sa, sb
    if quant in ("mxfp8", "mxfp8_raw"):
        # DeepSeek-V4.1-Flash's dense form: A per-32-K, B per-32x32, both ue8m0.
        # Scales stay as exponent bytes all the way to the MFMA, which is what
        # the instruction's scale operand reads.
        kb = k // MXFP8_BK
        sa = _ue8m0_bytes((m, kb), g)
        sb = _ue8m0_bytes((n // MXFP8_BK, kb), g)
        return a, b, sa.contiguous(), sb.contiguous()
    if quant != "blockscale":
        raise ValueError(
            f"quant must be ptpc, blockscale, mxfp8 or mxfp8_raw, got {quant!r}"
        )
    kb = k // SCALE_BK
    sa = (
        torch.rand(m, kb, generator=g, device="cuda", dtype=torch.float32) * 0.01 + 0.01
    )
    sb = (
        torch.rand(n // SCALE_BK, kb, generator=g, device="cuda", dtype=torch.float32)
        * 0.01
        + 0.01
    )
    return a, b, sa.t().contiguous().t(), sb.contiguous()


def reference_partial(a, b, sa, sb, quant: str) -> torch.Tensor:
    """One rank's fp32 GEMM reference, matching ``make_operands``' quantisation."""
    af, bf = a.float(), b.float()
    if quant == "bf16":
        return af @ bf.T
    if quant == "ptpc":
        return (af @ bf.T) * sa[:, None] * sb[None, :]
    if quant in ("mxfp8", "mxfp8_raw"):
        sav, sbv = _ue8m0_value(sa), _ue8m0_value(sb)
        out = torch.zeros(a.shape[0], b.shape[0], device=a.device, dtype=torch.float32)
        for i in range(a.shape[1] // MXFP8_BK):
            ks = slice(i * MXFP8_BK, (i + 1) * MXFP8_BK)
            out += (
                (af[:, ks] @ bf[:, ks].T)
                * sav[:, i][:, None]
                * sbv[:, i].repeat_interleave(MXFP8_BK)[None, :]
            )
        return out
    out = torch.zeros(a.shape[0], b.shape[0], device=a.device, dtype=torch.float32)
    for i in range(a.shape[1] // SCALE_BK):
        ks = slice(i * SCALE_BK, (i + 1) * SCALE_BK)
        out += (
            (af[:, ks] @ bf[:, ks].T)
            * sa[:, i][:, None]
            * sb[:, i].repeat_interleave(SCALE_BK)[None, :]
        )
    return out


def _median_us(fn, warmup: int, iters: int, *, graph: bool = True) -> float:
    # One call per graph capture, which on MI355X carries a ~13.4us replay
    # floor. Left alone because everything this file times is a whole fused
    # all-reduce at 300-1600us, where that is 1-4% and identical across the
    # modes being compared -- but do not copy this into a benchmark of a single
    # small kernel. `timing.py` is the one to use there; see the README's
    # "Measurement traps".
    if graph:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return _median_us(g.replay, warmup, iters, graph=False)

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(samples)


def run(args) -> int:
    # `build_lsa_ar` has no gather_dtype: the LSA 2-stage all-reduce moves bf16
    # and there is no fp8 leg in it. Asking for one used to run a bf16
    # collective and report it under the fp8 label. The two-sided validation
    # gate below did catch it -- relL2 landed at the bf16 floor, under the
    # 5e-3 lower bound that exists to assert the fp8 wire was taken -- but only
    # after paying for the run, and with an error that says "VALIDATION FAILED"
    # rather than what is actually wrong.
    if args.mode == "split-lsa" and args.gather_dtype == "fp8":
        raise SystemExit(
            "--mode split-lsa has no fp8 gather leg (build_lsa_ar takes no "
            "gather_dtype); use split-sdma or fused-sdma for --gather-dtype fp8"
        )
    rs = args.collective == "rs"
    if rs and args.mode == "split-lsa":
        raise SystemExit(
            "--collective rs has no split-lsa form: build_lsa_ar is one kernel "
            "with no point to stop at after the reduce"
        )
    if rs and args.gather_dtype == "fp8":
        raise SystemExit(
            "--collective rs has no gather leg, so --gather-dtype fp8 would be "
            "silently ignored"
        )
    if rs and args.fuse_reduce_push:
        raise SystemExit(
            "--collective rs always runs the plain reduce (reduce_push feeds a "
            "gather), so --fuse-reduce-push would be silently ignored"
        )
    if rs and args.scatter_dtype == "fp8":
        raise SystemExit(
            "--collective rs reduces a bf16 scatter only; GemmReduceScatterOp "
            "has no fp8 scatter leg"
        )
    if args.mode == "split-rccl" and args.gather_dtype == "fp8":
        raise SystemExit(
            "--mode split-rccl moves bf16; --gather-dtype fp8 is SDMA only"
        )
    # --no-put posts no chunk and no signal, so reduce_pipe would wait forever;
    # --stop-after scatter would time reduce_pipe (the pipe's first phase) without
    # pipe_drain and its end barrier, which is not the scatter.
    if args.pipe_groups and (
        args.mode != "fused-sdma"
        or rs
        or args.quant == "bf16"
        or args.gather_dtype != "bf16"
        or args.scatter_dtype != "bf16"
        or args.fuse_reduce_push
        or args.relaxed_rows
        or args.no_put
        or args.stop_after != "all"
    ):
        raise SystemExit(
            "--pipe-groups is for --mode fused-sdma, the all-reduce, an fp8 GEMM and "
            "BF16 on both wire legs (no --fuse-reduce-push, no --relaxed-rows), with "
            "the puts on (no --no-put) and the whole call timed (--stop-after all)"
        )
    local_rank, rank, world_size, uid = _setup_distributed()
    if args.scatter_dtype == "fp8" and args.mode != "fused-sdma":
        raise ValueError("FP8 scatter experiment is wired only through fused-sdma")
    # blockscale keeps a second fp32 accumulator for the per-K-block promotion,
    # which doubles the accumulator VGPRs; 256x256 needs 256 of them and the
    # kernel already runs at ~254 with zero spill, so the tile has to halve.
    if not args.block_m:
        args.block_m = 128 if args.quant == "blockscale" else 256
    # The Triton GEMMs: kernels_triton_bf16 for --quant bf16, kernels_triton_fp8
    # (one per fp8 --quant, BF16 C through the SDMA scatter, the FlyDSL kernel's
    # tail options) for the rest.
    use_triton = args.gemm_impl == "triton"
    triton_fp8 = use_triton and args.quant != "bf16"
    if args.triton_order != "hook" and not triton_fp8:
        raise SystemExit("--triton-order is for --gemm-impl triton with an fp8 --quant")
    if use_triton and (args.mode == "fused-lsa" or args.scatter_dtype == "fp8"):
        raise SystemExit(
            "the Triton GEMMs store BF16 C for the SDMA scatter: no fused-lsa, "
            "no fp8 scatter wire"
        )
    triton_cfg = None
    if use_triton:
        # The Triton GEMM runs its tuned tile for the shape (on gfx950, mori's ptpc
        # tile where it fits); the chunk count below is in units of its
        # BLOCK_SIZE_M, so take that before computing it.
        if triton_fp8:
            from mori.ops.gemm_ar.kernels_triton_fp8 import (
                fp8_config,
                gemm_ar_fp8_config,
            )

            # gfx950's tile has 256-row bands, half as many as the table's
            # 128-row ones. It is taken only where it runs the chunks the
            # table's tile runs, in every mode, so split and fused run one tile:
            # fewer would be another experiment, and could leave --pipe-groups
            # not dividing them. --chunk-bands counts the table's bands.
            table = fp8_config(args.quant, args.m, args.n, args.k)
            triton_cfg = table
            if not args.chunk_bands:
                runs = _fused_chunks(
                    args.chunks or DEFAULT_CHUNKS,
                    args.m,
                    table["BLOCK_SIZE_M"],
                    world_size,
                )
                triton_cfg = gemm_ar_fp8_config(
                    args.quant,
                    args.m,
                    args.n,
                    args.k,
                    world_size=world_size,
                    counter_chunks=runs,
                )
            if (
                rank == 0
                and triton_cfg.get("config_source") != "gfx950"
                and gemm_ar_fp8_config(
                    args.quant, args.m, args.n, args.k, world_size=world_size
                ).get("config_source")
                == "gfx950"
            ):
                why = (
                    "--chunk-bands counts the table's bands"
                    if args.chunk_bands
                    else f"the fused run's {runs} chunks run on it, fewer on the "
                    "gfx950 tile"
                )
                print(
                    f"note: the Triton GEMM keeps the table's tile: {why}", flush=True
                )
        else:
            from mori.ops.gemm_ar.kernels_triton_bf16 import bf16_config

            triton_cfg = bf16_config(args.m, args.n, args.k)
        args.block_m = triton_cfg["BLOCK_SIZE_M"]
        args.block_n = triton_cfg["BLOCK_SIZE_N"]
    if args.quant == "bf16" and args.mode == "fused-lsa":
        raise ValueError(
            "--quant bf16 supports gemm-only, split-sdma, fused-sdma, split-lsa"
        )
    direct_lsa = args.mode == "fused-lsa"
    fused = args.mode in ("fused-sdma", "fused-lsa")
    # fused-lsa still uses the SDMA reduce/gather tail, so it wants queues too.
    needs_sdma = args.mode in ("split-sdma", "fused-sdma", "fused-lsa")
    # Pushes per destination. This is the whole overlap mechanism: with one
    # chunk the tile counter only fires when a destination's entire slice is
    # done, which under the rotated tile order is the end of the GEMM, so
    # nothing overlaps at all -- measured, the drain then costs the same as the
    # split scatter (493.8 vs 499.0us). With eight, a destination's first chunk
    # leaves while the GEMM is still computing its later ones.
    #
    # Per-kernel medians at [16384, 7168] K=2048, 8x MI355X:
    #
    #     chunks   GEMM   drain  reduce  gather   total   end-to-end
    #          1  257.5   493.8    44.0   496.4  1291.7      1299.6
    #          2  266.5   379.4    44.2   496.4  1186.6      1194.9
    #          8  265.0   303.7    43.8   496.6  1109.1      1115.7
    #
    # The drain falls 38% while the GEMM grows 7.5us for the extra counter
    # atomics and the submit lock. 8 hides 190 of the 265us of GEMM it could
    # possibly hide. More is worse: at 8 each PUT is 3.5 MiB, and 16 (via
    # --block-m 128) drops that to 1.75 MiB, below the knee in the SDMA
    # bandwidth curve -- 1130.8us, slower than 8.
    #
    # This was pinned to 1 because >1 produced wrong output 3 runs in 10. That
    # was the aiter GEMM's under-counted s_waitcnt, not the chunk protocol:
    # since that fix, chunks 1/2/4/8 are 40/40 correct and chunks=8 alone is
    # 25/25, with no hang. Two hangs were seen at 8 ranks *before* the sweep
    # settled and never reproduced in 100+ runs after; the submit lock is a
    # plain test-and-set spin, so treat a hang as possible and use `timeout`
    # when sweeping.
    chunks = args.chunks if args.chunks else DEFAULT_CHUNKS
    if args.chunk_bands:
        bands = (args.m // world_size + args.block_m - 1) // args.block_m
        chunks = (bands + args.chunk_bands - 1) // args.chunk_bands
    elif fused:
        # Fall back rather than fail: chunks has to divide the M-tiles per
        # destination, which at small M can be fewer than 8.
        chunks = _fused_chunks(chunks, args.m, args.block_m, world_size)
    # 0 is the op's: the default, or with --pipe-groups enough for the pipe's
    # counters, which outgrow it above 4 ranks (12 at 8).
    gather_bands = args.gather_bands or gather_bands_for(args.pipe_groups, world_size)
    cfg = ArConfig(
        world_size=world_size,
        m=args.m,
        n=args.n,
        recv_slots=world_size if needs_sdma else 0,
        counter_chunks=chunks,
        gather_dtype=args.gather_dtype,
        gather_transport=args.gather_transport,
        gather_bands=gather_bands,
        scatter_dtype=args.scatter_dtype,
    )
    cfg.validate()

    a, b, sa, sb = make_operands(rank, args.m, args.n, args.k, args.quant)
    # The BF16 GEMM and the Triton ones read a plain row-major [N, K] B; only the
    # FlyDSL fp8 kernel's is preshuffled.
    b_shuf = b if args.quant == "bf16" or use_triton else preshuffle_b(b)

    vmm = max(4 * cfg.window_bytes + VMM_SLACK, VMM_SLACK)
    result = None

    with Communicator.init(world_size, rank, uid, per_rank_vmm=vmm) as comm:
        mem = comm.alloc_mem(cfg.window_bytes)
        win = comm.register_window(mem.ptr, mem.size)
        from_gpu_ptr(mem.ptr, (cfg.window_bytes,), torch.uint8).zero_()
        # C *is* the all-reduce's input region: the GEMM writes its partial
        # straight into the symmetric window, which is the whole host-side change
        # the SDMA fusion needs.
        c = from_gpu_ptr(
            mem.ptr + (cfg.output_off if cfg.fp8_scatter else cfg.input_off),
            (args.m, args.n),
            torch.bfloat16,
        )
        out = from_gpu_ptr(mem.ptr + cfg.output_off, (args.m, args.n), torch.bfloat16)
        # What each collective leaves behind, and where. The SDMA reduce writes
        # my band at output + rank*slice; RCCL wants an output tensor of its own.
        band = slice(rank * cfg.slice_rows, (rank + 1) * cfg.slice_rows)
        if args.mode == "split-rccl":
            result_t = (
                c
                if not rs
                else torch.empty(
                    cfg.slice_rows, args.n, device="cuda", dtype=torch.bfloat16
                )
            )
        else:
            result_t = out[band] if rs else out
        torch.cuda.synchronize()

        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_signal_count = 0
        reqs.gda_counter_count = 0
        if needs_sdma:
            reqs.sdma_queue_count = args.sdma_queues
        dc = comm.create_dev_comm(reqs)

        if triton_fp8:
            # The Triton fp8 GEMM for this --quant, on the hooks; the FlyDSL
            # kernel's tail options.
            from mori.ops.gemm_ar.kernels_triton_fp8 import (
                compile_triton_gemm_scatter_fp8,
            )

            gemm = compile_triton_gemm_scatter_fp8(
                cfg,
                rank,
                K=args.k,
                quant=args.quant,
                sdma_queues=args.sdma_queues,
                fuse=fused,
                emit_put=not args.no_put,
                config=triton_cfg,
                order=args.triton_order,
                chunk_bands=args.chunk_bands,
                relaxed_rows=args.relaxed_rows,
                pipe_groups=args.pipe_groups,
                atomic_order=args.atomic,
            )
        elif use_triton:
            # The Triton BF16 GEMM, on the hooks: the tile walk and the tail from
            # the same bitcode as the FlyDSL kernel's.
            from mori.ops.gemm_ar.kernels_triton_bf16 import (
                compile_triton_gemm_scatter_bf16,
            )

            gemm = compile_triton_gemm_scatter_bf16(
                cfg,
                rank,
                K=args.k,
                sdma_queues=args.sdma_queues,
                fuse=fused,
                emit_put=not args.no_put,
                config=triton_cfg,
            )
        elif args.quant == "bf16":
            gemm = compile_fused_gemm_scatter_bf16(
                cfg,
                rank,
                K=args.k,
                BLOCK_M=args.block_m,
                BLOCK_N=args.block_n,
                sdma_queues=args.sdma_queues,
                waves_per_eu=args.waves_per_eu,
                xcd_swizzle=args.xcd_swizzle,
                fuse=fused,
                rotated=(
                    None if args.tile_order == "auto" else args.tile_order == "rotated"
                ),
                n_stripe=args.n_stripe or None,
                emit_put=not args.no_put,
                atomic_order=args.atomic,
            )
        else:
            gemm = compile_fused_gemm_scatter(
                cfg,
                rank,
                K=args.k,
                BLOCK_M=args.block_m,
                BLOCK_N=args.block_n,
                b_preshuffled=True,
                quant=args.quant,
                sdma_queues=args.sdma_queues,
                waves_per_eu=args.waves_per_eu,
                xcd_swizzle=args.xcd_swizzle,
                fuse=fused,
                transport="lsa" if direct_lsa else "sdma",
                swap_ab=args.swap_ab,
                store_probe=args.store_probe,
                permlane=args.permlane,
                lane_transpose=args.lane_transpose,
                hoist_scales=args.hoist_scales,
                peer_uncached=args.peer_uncached,
                direct_fence=args.direct_fence,
                rotated=(
                    None if args.tile_order == "auto" else args.tile_order == "rotated"
                ),
                n_stripe=args.n_stripe or None,
                emit_put=not args.no_put,
                atomic_order=args.atomic,
                chunk_bands=args.chunk_bands,
                relaxed_rows=args.relaxed_rows,
                pipe_groups=args.pipe_groups,
            )
        if not args.raw_jit and not use_triton:
            gemm = PinnedLaunch(gemm)
        # The BF16 kernel takes int16 views (an int8 one would describe twice
        # as many bf16 elements as exist); fp8 takes int8.
        op_view = torch.int16 if args.quant == "bf16" else torch.int8
        a_i8 = a.contiguous().view(op_view).view(-1)
        b_i8 = b_shuf.contiguous().view(op_view).view(-1)
        c_flat = c.view(-1)

        # The kernel indexes both scale buffers linearly, so hand it the
        # *physical* element order as 1-D contiguous tensors. sa is logically
        # [M, K/128] but column-major (the layout aiter's blockscale GEMM
        # consumes), so its physical order is sa.t(); passing the 2-D
        # non-contiguous view through DLPack would give the kernel the wrong
        # strides.
        if triton_fp8:
            # The Triton kernels read the scales through their strides, in the
            # shapes make_operands built.
            sa_arg, sb_arg = sa, sb
        elif args.quant == "bf16":
            # Accepted and unread by the BF16 kernel; it keeps the fp8 signature.
            sa_arg = sb_arg = torch.zeros(1, dtype=torch.int32, device="cuda")
        elif args.quant == "blockscale":
            sa_arg = sa.t().reshape(-1).contiguous()
            sb_arg = sb.reshape(-1).contiguous()
        elif args.quant == "mxfp8":
            # ue8m0 exponent bytes widened to int32 with the byte in the low 8
            # bits: the MFMA's scale operand is a 32-bit register read at
            # op_sel 0, so this is what it wants, and it keeps the kernel on a
            # plain dword load.
            #
            # A goes through preshuffle_a_scale, which documents both moves it
            # makes and what each was worth. B stays K-block major [K/32, N/32]:
            # a 16-column tile never straddles a 32-column group, so its load is
            # already a broadcast and there is nothing to pack.
            sa_arg = preshuffle_a_scale(sa)
            sb_arg = sb.to(torch.int32).t().reshape(-1).contiguous()
        elif args.quant == "mxfp8_raw":
            # The quantiser's own row-major bytes; the kernel stages them
            # through LDS.
            sa_arg, sb_arg = sa.reshape(-1), sb.reshape(-1)
        else:
            sa_arg, sb_arg = sa, sb

        def run_gemm(stream):
            gemm(
                a_i8,
                b_i8,
                c_flat,
                sa_arg,
                sb_arg,
                args.m,
                args.n,
                dc.ptr,
                win.handle,
                stream=stream,
            )

        if needs_sdma:
            parts = build_sdma_phases(
                cfg,
                rank,
                queues=args.sdma_queues,
                reduce_self_from_recv=direct_lsa,
                recv_uncached=direct_lsa,
                fuse_quantize=args.fuse_quantize,
                fuse_reduce_push=args.fuse_reduce_push,
                publish=args.publish,
                pipe_groups=args.pipe_groups,
            )
            if not args.raw_jit:
                orders = ("order", "fused_order", "rs_order", "fused_rs_order")
                for phase in {name for o in orders for name in parts[o]}:
                    parts[phase] = PinnedLaunch(parts[phase])
        if args.mode == "split-lsa":
            lsa_ar, _ = build_lsa_ar(cfg, rank)
            if not args.raw_jit:
                lsa_ar = PinnedLaunch(lsa_ar)

        def once():
            stream = fx.Stream(torch.cuda.current_stream())
            run_gemm(stream)
            if args.mode == "gemm-only":
                return
            if args.mode == "split-lsa":
                lsa_ar(dc.ptr, win.handle, stream=stream)
                return
            if args.mode == "split-rccl":
                # In place for the all-reduce: the GEMM rewrites c every call.
                if rs:
                    dist.reduce_scatter_tensor(result_t, c)
                else:
                    dist.all_reduce(c)
                return
            # fused-sdma: the puts were issued from the epilogue, so only the
            # drain runs. fused-lsa: the epilogue already wrote into the peers,
            # so this is a pure cross-rank barrier (its quiet drains nothing).
            # split: the full scatter kernel.
            # parts["order"]/["fused_order"] rather than a literal list: the
            # fp8 gather inserts a quantise and a dequantise, and hardcoding the
            # three phases would skip them and all-reduce into zeros.
            order = parts[
                (
                    ("fused_rs_order" if fused else "rs_order")
                    if rs
                    else ("fused_order" if fused else "order")
                )
            ]
            parts[order[0]](dc.ptr, win.handle, stream=stream)
            if args.stop_after == "scatter":
                return
            for phase in order[1:]:
                parts[phase](dc.ptr, win.handle, stream=stream)

        comm.barrier()
        once()
        torch.cuda.synchronize()
        comm.barrier()

        rel_l2 = float("nan")
        validated = True
        if args.mode == "gemm-only" and not args.skip_validation:
            # The GEMM on its own, against this rank's partial. Without this
            # control a GEMM bug reads as an all-reduce bug: every other mode
            # validates the *sum*, so a corrupt partial and a corrupt collective
            # are indistinguishable from the reported relL2.
            ref = reference_partial(a, b, sa, sb, args.quant)
            diff = (c.float() - ref).norm().item()
            denom = ref.norm().item()
            rel_l2 = diff / denom if denom else diff
            validated = rel_l2 < 3e-3
            if not validated:
                print(
                    f"[rank {rank}] GEMM VALIDATION FAILED relL2={rel_l2:.3e}",
                    flush=True,
                )
            del ref
        elif (
            args.mode != "gemm-only"
            and args.stop_after == "all"
            and not args.skip_validation
        ):
            # Reference: every rank's partial, summed in fp32 on the host side.
            acc = torch.zeros(args.m, args.n, device="cuda", dtype=torch.float32)
            for r in range(world_size):
                ar, br, sar, sbr = make_operands(r, args.m, args.n, args.k, args.quant)
                acc += reference_partial(ar, br, sar, sbr, args.quant)
            if rs:
                acc = acc[band]
            diff = (result_t.float() - acc).norm().item()
            denom = acc.norm().item()
            rel_l2 = diff / denom if denom else diff
            # fp8 inputs, so this is quantization error, not a collective error;
            # the collective itself is checked bit-exactly in test_flydsl_ar.py.
            # 3e-3, not 5e-3. The fp8 quantisation floor for these inputs is
            # 2.35e-3 and the corruption this pipeline produces lands at
            # 4-9e-3, so a looser gate reports a corrupt run as validated -- one
            # did, at 3.97e-3, while the fused path was racing.
            #
            # --gather-dtype fp8 adds a second, much larger rounding on top: the
            # all-gather carries e4m3, which costs ~2.1e-2 on its own. Its gate
            # has to clear that, and is two-sided -- below 4e-2 says the kernel
            # is right (a broken one lands near 0.9), above 5e-3 says the fp8
            # wire was actually taken and not silently skipped.
            #
            # split-rccl sits above the 3e-3 gate for a reason that is not an
            # error: RCCL's ring adds the partials in bf16, rounding after every
            # hop, where the SDMA reduce accumulates in fp32 and rounds once --
            # 3.15e-3 against 2.37e-3 at [4096, 5120] K=2048 on 4 ranks. A
            # corrupt band still lands near 1.0, far above its own gate.
            if cfg.fp8_gather or cfg.fp8_scatter:
                validated = 5e-3 < rel_l2 < 4e-2
            elif args.mode == "split-rccl":
                validated = rel_l2 < 6e-3
            else:
                validated = rel_l2 < 3e-3
            if not validated:
                print(f"[rank {rank}] VALIDATION FAILED relL2={rel_l2:.3e}", flush=True)
            del acc

        if args.print_hash:
            import hashlib

            # One run's bytes per rank, for a bit-exact A/B between GEMM
            # implementations of the same arithmetic (--gemm-impl).
            digest = hashlib.sha256(
                result_t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            ).hexdigest()
            tag = f"{args.mode}-{args.gemm_impl}-m{args.m}"
            print(f"OUTHASH {tag} rank={rank} {digest}", flush=True)

        comm.barrier()
        elapsed_us = _median_us(once, args.warmup, args.iters, graph=not args.eager)
        comm.barrier()

        stats = torch.tensor([elapsed_us], dtype=torch.float64)
        gathered = [torch.zeros_like(stats) for _ in range(world_size)]
        dist.all_gather(gathered, stats)
        per_rank = [float(t[0]) for t in gathered]
        max_rank = max(range(world_size), key=lambda r: per_rank[r])

        ok = torch.tensor([1 if validated else 0], dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        validated = bool(ok.item())

        if rank == 0:
            result = {
                "mode": args.mode,
                "collective": args.collective,
                "world_size": world_size,
                "m": args.m,
                "n": args.n,
                "k": args.k,
                "quant": args.quant,
                "gemm_impl": args.gemm_impl,
                "triton_order": args.triton_order if triton_fp8 else None,
                "triton_config": triton_cfg,
                "block_m": args.block_m,
                "block_n": args.block_n,
                "chunks": chunks if fused else None,
                "chunk_bands": args.chunk_bands,
                "relaxed_rows": args.relaxed_rows,
                "tile_order": args.tile_order,
                "swap_ab": args.swap_ab,
                "permlane": args.permlane,
                "lane_transpose": args.lane_transpose,
                "stop_after": args.stop_after,
                # The wire and transport, which "mode" does not distinguish: an
                # fp8/lsa and an fp8/sdma run both say mode="fused-sdma", and a
                # record separated from its command line cannot say which ran.
                "gather_dtype": args.gather_dtype,
                "scatter_dtype": args.scatter_dtype,
                "gather_transport": args.gather_transport,
                "fuse_quantize": args.fuse_quantize,
                "fuse_reduce_push": args.fuse_reduce_push,
                "publish": args.publish,
                "pipe_groups": args.pipe_groups,
                "gather_bands": gather_bands,
                "sdma_queues": args.sdma_queues,
                "atomic_order": args.atomic,
                # "auto" resolves to the fused path's rotation
                # (kernels_fused: `rotated = fuse if rotated is None`), so record
                # what ran rather than the word that selected it.
                "resolved_tile_order": (
                    ("rotated" if fused else "linear")
                    if args.tile_order == "auto"
                    else args.tile_order
                ),
                "max_rank_time_us": per_rank[max_rank],
                "critical_rank": max_rank,
                "per_rank_time_us": per_rank,
                "rel_l2": rel_l2,
                "validated": validated,
                "timing": "eager" if args.eager else "graph",
            }
            print("RESULT_JSON " + json.dumps(result, sort_keys=True), flush=True)
            print(
                f"[gemm_ar] mode={args.mode} collective={args.collective} "
                f"m={args.m} n={args.n} k={args.k} "
                f"max_rank_time={per_rank[max_rank]:.2f}us "
                f"relL2={rel_l2:.2e} validated={validated}",
                flush=True,
            )
            if args.json_out:
                with open(args.json_out, "w") as fh:
                    json.dump(result, fh, indent=2, sort_keys=True)

    dist.barrier()
    return 0 if (result is None or result["validated"]) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, default="fused-sdma")
    p.add_argument(
        "--collective",
        choices=("ar", "rs"),
        default="ar",
        help="ar: every rank ends with the whole sum. rs: every rank ends with "
        "its own row band of it, [M/P, N] -- the sequence-parallel reduce-scatter",
    )
    p.add_argument("-m", type=int, default=4096)
    p.add_argument("-n", type=int, default=7168)
    p.add_argument("-k", type=int, default=1024)
    p.add_argument(
        "--quant",
        choices=("ptpc", "blockscale", "mxfp8", "mxfp8_raw", "bf16"),
        default="ptpc",
        help="a8w8 per-token/per-channel (the aiter 8wave kernel's native form) "
        "or the model's 1x128 / 128x128 block scale. blockscale applies the "
        "scales per K-block in the mainloop, which needs a second accumulator "
        "and therefore --block-m 128",
    )
    p.add_argument(
        "--block-m",
        type=int,
        default=0,
        help="0 = 256 for --quant ptpc, 128 for --quant blockscale",
    )
    p.add_argument("--block-n", type=int, default=256)
    p.add_argument(
        "--chunk-bands",
        type=int,
        default=0,
        help="experimental fixed bands per PUT, allowing a short final chunk",
    )
    p.add_argument("--relaxed-rows", action="store_true")
    p.add_argument(
        "--pipe-groups",
        type=int,
        default=0,
        help="fused-sdma, BF16 wire: pipeline the reduce and the gather behind the "
        "scatter in this many signal groups (GemmAllReduceOp's pipe_groups; 0 = off)",
    )
    p.add_argument("--waves-per-eu", type=int, default=2)
    p.add_argument("--xcd-swizzle", type=int, default=0)
    p.add_argument(
        "--chunks",
        type=int,
        default=0,
        help="pushes per destination (0 = the default 8, halved until it "
        "divides the M-tiles per destination). >1 is what produces the "
        "overlap, and requires the submit lock",
    )
    p.add_argument(
        "--n-stripe",
        type=int,
        default=0,
        help="with the rotated order: rotate the destination every N N-tiles "
        "instead of after a whole chunk (gcnasm opus_direct_stripe_tile). "
        "0 = per-mode default: 2 for fused-lsa, chunk-major elsewhere. 1 rotates "
        "the destination on every block",
    )
    p.add_argument(
        "--tile-order",
        choices=("auto", "rotated", "linear"),
        default="auto",
        help="auto = rotated when fusing, linear otherwise",
    )
    p.add_argument(
        "--stop-after",
        choices=("all", "scatter"),
        default="all",
        help="'scatter' stops after the reduce-scatter transfer has landed, "
        "which is the only phase fusion can affect; use it to attribute a "
        "fused-vs-split difference instead of inferring it from the total",
    )
    p.add_argument(
        "--no-put",
        action="store_true",
        help="keep the epilogue but drop the transfer, to price how much of its "
        "cost is the copy engine reading C while the GEMM writes it. Output is "
        "wrong by construction; use with --skip-validation",
    )
    p.add_argument(
        "--atomic",
        choices=("acq_rel", "acquire", "release", "monotonic"),
        default="acq_rel",
        help="ordering on the tile counter. The winner needs the acquire half to "
        "order the other blocks' releases before its put; 'monotonic' drops it "
        "and races",
    )
    # The three C-store stages are ON by default. They compose as a ladder --
    # each needs the one before it -- and measured together at [16384, 7168]
    # K=2048 on 8x MI355X they help every mode and change no output:
    # gemm-only -5.0%, fused-sdma -3.2%, fused-lsa -2.4%, split-lsa -0.9%,
    # split-sdma -0.7%, all still at relL2 2.350e-3. Turn one off with its
    # --no- form (and the ones above it in the ladder).
    #
    # Note where the win is: the stages coalesce the *store issue*, so they pay
    # off when C lands in local memory (fused-sdma's GEMM 297.3 -> 256.6 us)
    # and not when it goes straight to a peer (fused-lsa's GEMM 954.5 -> 952.1,
    # i.e. nothing -- that path is xGMI-bound, and ATT shows 99% of its store
    # time is stall, not issue).
    #
    # ``compile_fused_gemm_scatter`` still defaults them to False, so that
    # its default stays the stock pipeline and these stages are opt-in.
    p.add_argument(
        "--swap-ab",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="exchange the MFMA operands so each lane owns 4 consecutive N, "
        "letting C be stored 64 bits at a time instead of 16 "
        "(gcnasm mfma_adaptor_swap_ab). On by default",
    )
    p.add_argument(
        "--store-probe",
        action="store_true",
        help="PERF PROBE, output is wrong by construction: emit the 16B-per-lane "
        "store pattern the permlane stage would produce, without the shuffle, to "
        "price it before building it. Requires --swap-ab; use --skip-validation",
    )
    p.add_argument(
        "--permlane",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="with --swap-ab: two permlane16_swap per M-tile so each lane owns 16 "
        "contiguous bytes and each row gets 64. This is the real version of what "
        "--store-probe prices. On by default",
    )
    p.add_argument(
        "--lane-transpose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="with --swap-ab --permlane: one ds_bpermute per dword so adjacent "
        "lanes cover one C row (gcnasm kernel_template.hpp:491-510). On by "
        "default",
    )
    p.add_argument(
        "--hoist-scales",
        action="store_true",
        help="load each A/B scale once for the four half-tile stores instead of "
        "twice (needs --permlane)",
    )
    p.add_argument(
        "--peer-uncached",
        action="store_true",
        help="fused-lsa: store to the peer with sc0|sc1 so nothing is left dirty "
        "in a local L2 the barrier cannot reach",
    )
    p.add_argument(
        "--direct-fence",
        choices=("all", "leader"),
        default="leader",
        help="fused-lsa: whether every lane or only thread 0 publishes the "
        "block's peer stores. leader is legal because the barrier pair is closed "
        "and is worth 80us (355 vs 434)",
    )
    p.add_argument("--sdma-queues", type=int, default=8)
    p.add_argument(
        "--gather-bands",
        type=int,
        default=0,
        help="the reduce's publish bands for --fuse-reduce-push, which --pipe-groups "
        "keeps its counters in; 0 = the op's (8, or with --pipe-groups 4 + world size "
        "when that is more)",
    )
    p.add_argument(
        "--publish", choices=("fence", "writethrough"), default="writethrough"
    )
    p.add_argument(
        "--fuse-reduce-push",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="fire the gather's SDMA puts from inside the reduce, band by band, "
        "instead of from a separate kernel after it. bf16 gather only.",
    )
    p.add_argument(
        "--fuse-quantize",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="fold the fp8 narrowing into the reduce instead of running it as "
        "its own kernel. Costs ~23us at M=16384 despite saving a read of the "
        "bf16: off, matching build_sdma_phases' own default.",
    )
    p.add_argument(
        "--gather-transport",
        choices=("sdma", "lsa"),
        default="sdma",
        help="who moves the fp8 gather. sdma pushes with the copy engines and "
        "widens in a second kernel; lsa pulls over xGMI into registers and "
        "widens on the way in, one kernel, at the cost of CU time.",
    )
    p.add_argument(
        "--gather-dtype",
        choices=("bf16", "fp8"),
        default="bf16",
        help="what the all-gather leg carries. fp8 halves its bytes -- it is "
        "~40%% of a fused layer and runs at the xGMI ceiling -- at a cost of "
        "relL2 ~2.1e-2 against a bf16 wire that is exact.",
    )
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--scatter-dtype", choices=("bf16", "fp8"), default="bf16")
    p.add_argument(
        "--raw-jit", action="store_true", help="debug the unpinned JIT call path"
    )
    p.add_argument("--iters", type=int, default=51)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--skip-validation", action="store_true")
    p.add_argument(
        "--gemm-impl",
        choices=("flydsl", "triton"),
        default="flydsl",
        help="the GEMM's language; both fuse through the cco fusion hooks. flydsl: "
        "the FlyDSL kernel (any --quant; on the fp8 wire, C and its scales go as "
        "two segments). triton: the Triton GEMM for the --quant (bf16: "
        "_gemm_a16_w16; ptpc: _gemm_a8w8; blockscale: _gemm_a8w8_blockscale; "
        "mxfp8 / mxfp8_raw: _gemm_afp8wfp8 with 1x32 / 32x32 groups) and its tuned "
        "launch configuration (--block-m/--block-n are its; unfused modes run the "
        "kernel unchanged). The fp8 ones take --chunk-bands, --relaxed-rows (with "
        "--triton-order own), --pipe-groups and --atomic; not the fp8 wire.",
    )
    p.add_argument(
        "--triton-order",
        choices=("hook", "own"),
        default="hook",
        help="--gemm-impl triton, fp8 --quant, fused: the hook's tile walk "
        "(destination-rotated, chunk-major) or the kernel's own order (its XCD "
        "remap and grouped walk; the tail is keyed by the tile)",
    )
    p.add_argument(
        "--print-hash",
        action="store_true",
        help="print OUTHASH <mode>-<impl>-m<M> rank=<r> <sha256> of the result",
    )
    p.add_argument("--json-out")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
