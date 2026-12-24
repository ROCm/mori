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
"""fp8 GEMM + all-to-all on cco, by mode.

    gemm-only    the GEMM alone, to size the ceiling
    gemm-staging the staging GEMM alone -- what split-sdma/rccl subtract
    gemm-to-window  gemm-only's kernel, writing the window instead of a tensor
    split-sdma   the staging GEMM; then one SDMA push per destination
    split-rccl   the staging GEMM; then all_to_all_single
    fused-sdma   C staged per destination, pushed per chunk from the epilogue

The LSA transports (a copy kernel storing into the peers, or the epilogue doing
so itself) lost to SDMA on this operator and were removed; see the README.

Every rank holds its own ``A [M, K]`` and a **replicated** ``B [N, K]``,
computes the whole ``[M, N]``, and sends column block ``j`` to rank ``j``. That
B is replicated is the thing to keep in mind when reading this against
``bench_gemm_ar.py``: there, every rank holds a different K-shard of both
operands and the collective sums them. Here every rank computes the same
function of different rows, and the collective only moves bytes. So B is seeded
identically on every rank and A is not -- get that wrong and each rank validates
happily against its own wrong reference.

Shape to compare against gcnasm's ``opus_gemm_a2a_lsa`` (an LSA kernel):
``-m 2048 -n 18432 -k 8192`` at 8 ranks, giving ``shard_n = 2304``. Its numbers
are bf16; this is fp8, so only the *fused-vs-split ratio* is comparable between
the two, never the absolute times.

    mpirun/torchrun --nproc_per_node=8 bench_gemm_a2a.py --mode fused-sdma \\
      -m 2048 -n 18432 -k 8192 --warmup 10 --iters 30
"""

import argparse
import itertools
import json
import math
import os
import statistics
import sys
import time
from types import SimpleNamespace

import flydsl.expr as fx
import torch
import torch.distributed as dist

from mori.cco import (
    CCODevCommRequirements,
    Communicator,
    GDA_CONNECTION_NONE,
    UniqueId,
)
from mori.tensor_utils import from_gpu_ptr
from mori.cco.device.flydsl.launch import PinnedLaunch
from mori.cco.device.fusion import PRODUCER_FENCES

from mori.ops.gemm_ar import preshuffle_a_scale
from mori.ops.gemm_a2a import (
    a2a_config,
    build_sdma_phases,
    counter_chunks,
    preshuffle_b,
)
from mori.ops.gemm_a2a import timeline
from mori.ops.gemm_a2a.layout import (
    boundary_schedule,
    default_block_m,
    default_schedule,
    order_chunk_plan,
    waves_chunk_plan,
)
from mori.ops.gemm_a2a.kernels_fused import (
    compile_fused_gemm_a2a,
    compile_gemm_local,
)
from mori.ops.gemm_a2a.layout import DEFAULT_BLOCK_N

#: gemm-staging exists to make the split-sdma subtraction honest. Its GEMM
#: writes [dst][M][shard_n] and is a *different kernel* from gemm-only's
#: [M,N] one, so "split-sdma minus gemm-only" silently charges the transfer
#: for however much the two GEMMs differ.
MODES = (
    "gemm-only",
    "gemm-staging",
    "split-sdma",
    "fused-sdma",
    "split-rccl",
    "gemm-to-window",
)
NOT_YET = ()

#: fp8 block-scale group size along K. Fixed by the model's quantiser and by the
#: kernel, whose BLOCK_K is already 128.
SCALE_BK = 128

#: ue8m0 group, on both operands: A per 32 K, B per 32x32.
MXFP8_BK = 32


def _ue8m0_bytes(shape, g, lo=120, hi=123):
    """Random ue8m0 exponent bytes, i.e. scales 2**(byte-127) around 1e-2.

    ue8m0 *is* the exponent: there is no mantissa, so every scale is exactly a
    power of two and applying it is lossless. That is the whole reason the
    scaled MFMA can take it as an operand rather than as epilogue arithmetic.
    """
    e = torch.randint(lo, hi, shape, generator=g, device="cuda", dtype=torch.int32)
    return e.to(torch.uint8)


def _ue8m0_value(e: torch.Tensor) -> torch.Tensor:
    return torch.exp2(e.to(torch.float32) - 127.0)


def _setup_distributed():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        # gloo for the object broadcasts the bootstrap needs, nccl (RCCL here)
        # for the collective baseline. Asking for both up front is cheaper than
        # a second group later and costs nothing when the baseline is not run.
        dist.init_process_group(backend="cpu:gloo,cuda:nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return local_rank, rank, world_size, UniqueId.from_bytes(payload[0])


def make_operands(rank: int, m: int, n: int, k: int, quant: str = "ptpc"):
    """Per-rank A, **replicated** B, and their scales.

    The replication is load-bearing. Every rank computes the same ``B``, so a
    column block means the same thing on all of them and the receiver can
    concatenate contributions along M. Seeding B per-rank would still validate
    on each rank against its own reference and produce a meaningless collective.

    Values are kept small so the fp8 rounding is the only error source and the
    reference can be rebuilt on the host from the same recipe. Layout follows
    ``bench_gemm_ar.make_operands`` exactly, including that a blockscale ``sa``
    is column-major -- see its docstring for why that specific combination.
    """
    ga = torch.Generator(device="cuda").manual_seed(1234 + rank)
    gb = torch.Generator(device="cuda").manual_seed(9999)  # same on every rank
    if quant == "bf16":
        # bf16 A and B, no scales: the GEMM's own output rounding is the error.
        a = (torch.randn(m, k, generator=ga, device="cuda") / 8).to(torch.bfloat16)
        b = (torch.randn(n, k, generator=gb, device="cuda") / 8).to(torch.bfloat16)
        return a, b, None, None
    a = (torch.randn(m, k, generator=ga, device="cuda") / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, generator=gb, device="cuda") / 8).to(torch.float8_e4m3fn)
    if quant == "ptpc":
        sa = (
            torch.rand(m, generator=ga, device="cuda", dtype=torch.float32) * 0.01
            + 0.01
        )
        sb = (
            torch.rand(n, generator=gb, device="cuda", dtype=torch.float32) * 0.01
            + 0.01
        )
        return a, b, sa, sb
    if quant == "mxfp8":
        # A per-32-K, B per-32x32, both ue8m0. Scales stay as exponent bytes all
        # the way to the MFMA, which is what its scale operand reads. B is
        # replicated like the fp8 weight itself, so it takes the shared seed.
        kb = k // MXFP8_BK
        return (
            a,
            b,
            _ue8m0_bytes((m, kb), ga).contiguous(),
            _ue8m0_bytes((n // MXFP8_BK, kb), gb).contiguous(),
        )
    if quant != "blockscale":
        raise ValueError(
            f"quant must be ptpc, blockscale, mxfp8 or bf16, got {quant!r}"
        )
    kb = k // SCALE_BK
    sa = (
        torch.rand(m, kb, generator=ga, device="cuda", dtype=torch.float32) * 0.01
        + 0.01
    )
    sb = (
        torch.rand(n // SCALE_BK, kb, generator=gb, device="cuda", dtype=torch.float32)
        * 0.01
        + 0.01
    )
    return a, b, sa.t().contiguous().t(), sb.contiguous()


def reference_gemm(a, b, sa, sb, quant: str) -> torch.Tensor:
    """This rank's fp32 ``[M, N]``, matching ``make_operands``' quantisation."""
    af, bf = a.float(), b.float()
    if quant == "bf16":
        return af @ bf.T
    if quant == "ptpc":
        return (af @ bf.T) * sa[:, None] * sb[None, :]
    if quant == "mxfp8":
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


#: How a launch is timed. ``sync`` (default): its own event pair and a sync per
#: launch, which also charges it the host's submit gap. ``b2b`` (--b2b):
#: ``iters`` launches back to back under one event pair, five repeats, median
#: of the per-launch mean -- how aiter's sp_qkv standalone times its epochs.
#: ``stream``: launches back to back with an event between each, for about
#: ``MIN_SECONDS`` (a batch count every rank agrees on: ``_stream_batches``);
#: median of the per-launch gaps. The GPU never waits on the host, which is
#: what keeps a long sweep from looking idle.
B2B = False
TIMING = "sync"
MIN_SECONDS = 3.0


def _stream_batches(first_s: float, iters: int, min_seconds: float) -> int:
    """Batches of 50 launches a stream loop runs, agreed by every rank.

    Each fused call ends in a cross-rank barrier, so every rank has to launch
    the same number of calls. A loop that stops on each rank's own clock
    ("until MIN_SECONDS have passed") can stop one batch apart on two ranks
    when MIN_SECONDS falls between their clocks at a batch's end; the rank with
    the extra batch then waits in its barrier for peers that are waiting for it
    in comm.barrier(), for ever. So the count comes from the first batch's time
    and is the max over ranks.
    """
    n = max(-(-min_seconds // max(first_s, 1e-6)), -(-iters // 50), 1)
    if dist.is_initialized() and dist.get_world_size() > 1:
        t = torch.tensor([int(n)], dtype=torch.int64)  # a CPU tensor: gloo
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        n = int(t.item())
    return int(n)


def _stream_median_us(fn, iters: int, min_seconds: float) -> float:
    """Launches back to back with an event between each, ``_stream_batches``
    batches of 50; the median launch gap."""

    def batch():
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(51)]
        ev[0].record()
        for i in range(50):
            fn()
            ev[i + 1].record()
        ev[-1].synchronize()
        return [ev[i].elapsed_time(ev[i + 1]) * 1000.0 for i in range(50)]

    t0 = time.monotonic()
    gaps = batch()
    for _ in range(_stream_batches(time.monotonic() - t0, iters, min_seconds) - 1):
        gaps += batch()
    return statistics.median(gaps)


def _median_us(fn, warmup: int, iters: int, *, graph: bool = True) -> float:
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
    if TIMING == "stream":
        return _stream_median_us(fn, iters, MIN_SECONDS)
    if B2B or TIMING == "b2b":
        means = []
        for _ in range(5):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                fn()
            e1.record()
            e1.synchronize()
            means.append(e0.elapsed_time(e1) * 1000.0 / iters)
        return statistics.median(means)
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


def _validate_recv(recv, a, b, sa, sb, args, rank, world_size) -> tuple[float, bool]:
    """Check what *arrived*, rank by source rank.

    Reads the received buffer, never the local one. A transport that silently
    moves nothing -- a mori built without ``BUILD_CCO_SDMA``, a peer pointer that
    resolved to our own window -- leaves the local half correct and the other
    seven slots stale, so any check that looks at this rank's own contribution
    passes while seven eighths of the answer is wrong.
    """
    shard_n = args.n // world_size
    my_cols = slice(rank * shard_n, (rank + 1) * shard_n)
    worst = 0.0
    per_src = []
    for src in range(world_size):
        a_src, b_src, sa_src, sb_src = make_operands(
            src, args.m, args.n, args.k, args.quant
        )
        ref = reference_gemm(a_src, b_src, sa_src, sb_src, args.quant)[:, my_cols]
        got = recv[src * args.m : (src + 1) * args.m].float()
        denom = ref.norm().item()
        rel = (got - ref).norm().item() / denom if denom else float("inf")
        worst = max(worst, rel)
        per_src.append(rel)
        del a_src, b_src, sa_src, sb_src, ref
    if worst >= args.tolerance:
        # Per source, not just the worst. "Everything is missing" and "only my
        # own slab is missing" both report relL2 1.0 from the maximum, and they
        # are entirely different bugs -- the second means the transport works
        # and the local copy was forgotten.
        marks = " ".join(
            f"{i}{'*' if i == rank else ''}={r:.2e}" for i, r in enumerate(per_src)
        )
        print(f"[rank {rank}] per-source relL2: {marks}", flush=True)
    return worst, worst < args.tolerance


def _waves_plan(args, block_m: int, n_tile: int, world_size: int, num_cus: int):
    """--chunk-rule waves' plan for the rotated tile order: one chunk per wave of
    the GEMM, in the window's row tiles of ``block_m`` rows; ``n_tile`` is the
    GEMM's N tile."""
    m_tiles = -(-args.m // block_m)
    nbp = -(-(args.n // world_size) // args.block_n)
    n_blocks = world_size * nbp if n_tile == args.block_n else args.n // n_tile
    return waves_chunk_plan(m_tiles, n_blocks, num_cus)


def _chunking_holds(args, tile: dict, table: dict, world_size: int, num_cus: int):
    """Whether the Triton config ``tile`` (gfx950's) runs the chunking the
    table's config ``table`` runs, on the window's row tiles of each (whole
    tiles, whole 128-row granules): --chunk-plan sums to its row tiles; with
    --chunk-rule waves (fused-sdma), their waves cut the chunks at the same
    rows; else --chunks comes to the same count (counter_chunks rounds it down
    to a divisor of the row tiles)."""
    block_m = math.lcm(tile["BLOCK_SIZE_M"], 128)
    table_block_m = math.lcm(table["BLOCK_SIZE_M"], 128)
    m_tiles = -(-args.m // block_m)
    if args.chunk_plan:
        return sum(int(t) for t in args.chunk_plan.split(",")) == m_tiles
    if args.mode == "fused-sdma" and args.chunk_rule == "waves":

        def cuts(config, bm):
            plan = _waves_plan(args, bm, config["BLOCK_SIZE_N"], world_size, num_cus)
            return [min(end * bm, args.m) for end in itertools.accumulate(plan)]

        return cuts(tile, block_m) == cuts(table, table_block_m)
    table_tiles = -(-args.m // table_block_m)
    return counter_chunks(m_tiles, args.chunks) == counter_chunks(
        table_tiles, args.chunks
    )


def _plan_case(args, world_size: int, rank: int, local_rank: int):
    """Everything one case needs before any window exists."""
    # All three want the [dst][M][shard_n] slab; only two of them push it
    # with the copy engine.
    num_cus = torch.cuda.get_device_properties(local_rank).multi_processor_count
    use_triton = args.gemm_impl == "triton"
    if args.chunks < 1:
        raise SystemExit(f"--chunks must be 1 or more, got {args.chunks}")
    bf16 = args.quant == "bf16"
    # The publication's defaults are GemmA2AOp's, write-through and no fence,
    # except that the copy staging store cannot be write-through, and cached
    # stores take the leader fence unless --fence names another. The Triton GEMM
    # stores C itself (no --staging-store) and resolves what is not given
    # itself (compile_triton_gemm_a2a): write-through where its C stores
    # compile to it, which it checks; the record takes what ran.
    if not use_triton:
        if args.peer_uncached is None:
            args.peer_uncached = args.staging_store != "copy"
        if args.fence is None:
            args.fence = "none" if args.peer_uncached else "leader"
    if args.block_n == 0:
        # 256: the fp8 GEMM's only N tile, and the bf16 one's at a shard that is
        # not whole 256-wide tiles too (a ragged shard; --block-n 128 for the
        # narrow tile instead).
        args.block_n = DEFAULT_BLOCK_N
    triton_cfg = None
    n_tile = args.block_n
    if use_triton:
        # The Triton GEMM (kernels_triton.py) runs its tuned tile for the shape (on
        # gfx950, mori's ptpc tile where it fits): the window's row tile is its
        # BLOCK_SIZE_M, which the chunk plan counts in; its BLOCK_SIZE_N only has
        # to divide shard_n. No host-built order.
        from mori.ops.gemm_a2a.kernels_triton import gemm_a2a_config

        if args.schedule == "boundary":
            raise SystemExit("--schedule boundary is the FlyDSL kernel's")
        triton_cfg = gemm_a2a_config(
            args.quant,
            args.m,
            args.n,
            args.k,
            world_size=world_size,
            n_stripe=args.n_stripe if args.triton_order == "hook" else 1,
        )
        # gfx950's tile is 256 rows, so the window's row tiles are half as many
        # as at the table's 128: it is taken only where it runs the chunking
        # the table's tile runs, in every mode.
        if triton_cfg.get("config_source") == "gfx950":
            table = gemm_a2a_config(args.quant, args.m, args.n, args.k)
            if not _chunking_holds(args, triton_cfg, table, world_size, num_cus):
                triton_cfg = table
                if rank == 0:
                    if args.chunk_plan:
                        asked = "--chunk-plan"
                    elif args.mode == "fused-sdma" and args.chunk_rule == "waves":
                        asked = "--chunk-rule waves"
                    else:
                        asked = f"--chunks {args.chunks}"
                    print(
                        f"note: the Triton GEMM keeps the table's tile: {asked} "
                        f"would run another chunking on the gfx950 tile's row tiles",
                        flush=True,
                    )
        # The window's row tile: whole Triton tiles and whole 128-row granules;
        # the chunk plan counts in it and the GEMM scales it to its own tile.
        args.block_m = math.lcm(triton_cfg["BLOCK_SIZE_M"], 128)
        n_tile = triton_cfg["BLOCK_SIZE_N"]
    if args.block_m == 0:
        # mxfp8's 256 is a property of the packed A scale and bf16's is its
        # GEMMs' tile at every M, the 4-wave one's only tile; ptpc's is 128
        # when the call is link-bound, else the larger tile whenever there are
        # at least two waves of it -- GemmA2AOp's rule.
        args.block_m = default_block_m(
            args.m,
            args.n,
            args.quant,
            num_cus=num_cus,
            world_size=world_size,
            k=args.k,
        )
    needs_staging = args.mode in (
        "split-sdma",
        "fused-sdma",
        "gemm-staging",
        "split-rccl",
    )
    needs_sdma = args.mode in ("split-sdma", "fused-sdma")
    # Row tiles and N tiles per destination, the last of either partial or
    # shifted when the tile does not divide (the bf16 GEMM; A2aConfig).
    m_tiles = -(-args.m // args.block_m)
    nbp = -(-(args.n // world_size) // args.block_n)
    # A chunk is a run of row tiles; the count has to divide them, and the
    # request is rounded down rather than rejected so a sweep stays usable.
    chunks = counter_chunks(m_tiles, args.chunks) if needs_sdma else 1
    # An explicit plan is a requirement, not a preference: it is validated
    # rather than rounded, because a silently different plan is a different
    # experiment.
    # --schedule boundary: a host-built tile order where it applies (else the
    # kernel's own), written into the window by _run_case.
    order = None
    schedule = "rotated" if use_triton else args.schedule
    if schedule == "auto":
        schedule = default_schedule(
            m_tiles, world_size * nbp, world_size, args.k, num_cus
        )
    if args.mode == "fused-sdma" and schedule == "boundary":
        order = boundary_schedule(
            m_tiles,
            nbp,
            world_size,
            rank,
            num_cus,
        )
    plan = ()
    if needs_sdma and args.chunk_plan:
        plan = tuple(int(t) for t in args.chunk_plan.split(","))
        chunks = len(plan)
    elif args.mode == "fused-sdma" and args.chunk_rule == "waves":
        # GemmA2AOp's default: one chunk per GEMM wave, of the order it runs.
        if order is not None:
            plan = order_chunk_plan(
                order,
                m_tiles,
                nbp,
                world_size,
                rank,
                num_cus,
            )
        else:
            plan = _waves_plan(args, args.block_m, n_tile, world_size, num_cus)
        chunks = len(plan)
    cfg = a2a_config(
        world_size=world_size,
        m=args.m,
        n=args.n,
        block_m=args.block_m,
        block_n=args.block_n,
        staged=needs_staging,
        counter_chunks=chunks,
        chunk_plan=plan,
        sched_capacity=len(order) if order is not None else 0,
    )
    sched_codes = None
    if order is not None:
        sched_codes = torch.tensor(
            [bm * cfg.n_blocks + bn for bm, bn in order], dtype=torch.int32
        )
    a, b, sa, sb = make_operands(rank, args.m, args.n, args.k, args.quant)
    # Triton and the bf16 GEMM read the plain [N, K] weight; the preshuffle is
    # the fp8 FlyDSL kernel's.
    b_shuf = b if use_triton or bf16 else preshuffle_b(b)

    # --timeline: a stamp region after the window proper, rank-local, read back
    # after the timed replays so it holds the last replay's steady state.
    stamp_off = stamp_drain = 0
    alloc_bytes = cfg.window_bytes
    if args.timeline:
        if args.mode != "fused-sdma":
            raise SystemExit("--timeline instruments fused-sdma only")
        stamp_grid = cfg.m_tiles * cfg.n_blocks
        stamp_off = (cfg.window_bytes + 4095) // 4096 * 4096
        stamp_drain = timeline.drain_slot(stamp_grid, world_size, chunks)
        n_stamps = timeline.stamp_slots(stamp_grid, world_size, chunks)
        alloc_bytes = stamp_off + n_stamps * 8

    return SimpleNamespace(
        cfg=cfg,
        chunks=chunks,
        needs_staging=needs_staging,
        needs_sdma=needs_sdma,
        a=a,
        b=b,
        sa=sa,
        sb=sb,
        b_shuf=b_shuf,
        alloc_bytes=alloc_bytes,
        stamp_off=stamp_off,
        stamp_drain=stamp_drain,
        stamp_grid=stamp_grid if args.timeline else 0,
        n_stamps=n_stamps if args.timeline else 0,
        sched_codes=sched_codes,
        triton_cfg=triton_cfg,
    )


def _run_case(comm, mem, win, args, P, rank: int, world_size: int, dev_comm=None):
    """One case on an existing communicator, window and (optionally) dev-comm.

    Returns rank 0's result dict (``None`` on other ranks). ``sweep_inproc.py``
    calls this once per case on one communicator, so the GPUs never sit idle
    behind a process launch.
    """
    cfg, chunks = P.cfg, P.chunks
    needs_staging, needs_sdma = P.needs_staging, P.needs_sdma
    a, b, sa, sb, b_shuf = P.a, P.b, P.sa, P.sb, P.b_shuf
    alloc_bytes, stamp_off, stamp_drain = P.alloc_bytes, P.stamp_off, P.stamp_drain
    stamp_grid, n_stamps = P.stamp_grid, P.n_stamps
    # The caller's window, sized for the largest case it serves. Zeroed per
    # case: the election counters, flags and credits are read before they are
    # written, and a previous case's residue would elect on the wrong count.
    from_gpu_ptr(mem.ptr, (alloc_bytes,), torch.uint8).zero_()
    if P.sched_codes is not None:
        from_gpu_ptr(
            mem.ptr + cfg.sched_off, (P.sched_codes.numel(),), torch.int32
        ).copy_(P.sched_codes)
    recv = from_gpu_ptr(
        mem.ptr + cfg.recv_off,
        (world_size * args.m, cfg.shard_n),
        torch.bfloat16,
    )
    if args.mode == "gemm-to-window":
        # The control that separates "the staging GEMM's address map is
        # slower" from "writing cco's window is slower". recv is exactly
        # M*N*2 bytes, so gemm-only's kernel can target it unchanged: same
        # instructions, same address map, same descriptor size -- only the
        # memory differs. Its contents are then meaningless, so this mode
        # does not validate.
        c = from_gpu_ptr(mem.ptr + cfg.recv_off, (args.m, args.n), torch.bfloat16)
    else:
        c = torch.empty(args.m, args.n, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()

    reqs = CCODevCommRequirements()
    reqs.gda_connection_type = GDA_CONNECTION_NONE
    reqs.gda_signal_count = 0
    reqs.gda_counter_count = 0
    if needs_sdma:
        reqs.sdma_queue_count = args.sdma_queues
    dc = dev_comm if dev_comm is not None else comm.create_dev_comm(reqs)

    use_triton = args.gemm_impl == "triton"
    bf16 = args.quant == "bf16"
    if args.waves != 8 and (not bf16 or use_triton):
        raise SystemExit("--waves 4 is the FlyDSL bf16 GEMM's")
    if bf16 and not use_triton:
        # The bf16 GEMM (kernels_fused_bf16.py, or kernels_fused_bf16_4w.py on
        # four waves): the same walk, staging map and tail as the fp8 one; on
        # gemm-only's unstaged config, the plain GEMM. Its launch takes no scales.
        from mori.ops.gemm_a2a.kernels_fused_bf16 import compile_bf16_gemm_a2a
        from mori.ops.gemm_a2a.kernels_fused_bf16_4w import compile_bf16_gemm_a2a_4w

        if args.mode == "gemm-to-window" or args.staging_store != "buffer":
            raise SystemExit(
                "--quant bf16 takes neither gemm-to-window nor --staging-store copy"
            )
        if stamp_off:
            raise SystemExit("--quant bf16 has no --timeline")
        if args.waves == 4:
            compile_bf16, occupancy = compile_bf16_gemm_a2a_4w, {}
        else:
            compile_bf16 = compile_bf16_gemm_a2a
            occupancy = {"waves_per_eu": args.waves_per_eu}
        launch_bf16 = PinnedLaunch(
            compile_bf16(
                cfg,
                rank,
                K=args.k,
                BLOCK_M=args.block_m,
                BLOCK_N=args.block_n,
                **occupancy,
                xcd_swizzle=args.xcd_swizzle,
                rotated=args.rotated,
                n_stripe=args.n_stripe,
                fuse=args.mode == "fused-sdma",
                chunks=chunks,
                sdma_queues=args.sdma_queues,
                self_to_recv=args.mode != "split-rccl",
                war_credit=not args.no_war_credit,
                emit_put=not args.no_put,
                ctr_order=args.ctr_order,
                sched_off=cfg.sched_off if P.sched_codes is not None else 0,
                fence=args.fence,
                peer_uncached=args.peer_uncached,
            )
        )

        def gemm(A, B_T, C, _sa, _sb, c_m, c_n, dc_ptr, win_h, stream=None):
            launch_bf16(A, B_T, C, c_m, c_n, dc_ptr, win_h, stream=stream)

    elif use_triton:
        # The Triton fp8 GEMM on the hooks: the same walk, staging map and tail
        # as the FlyDSL kernel's, from the same bitcode. Unstaged it is the
        # kernel unchanged.
        from mori.ops.gemm_a2a.kernels_triton import compile_triton_gemm_a2a

        gemm = compile_triton_gemm_a2a(
            cfg,
            rank,
            K=args.k,
            quant=args.quant,
            fuse=args.mode == "fused-sdma",
            self_to_recv=args.mode != "split-rccl",
            sdma_queues=args.sdma_queues,
            n_stripe=args.n_stripe,
            war_credit=not args.no_war_credit,
            emit_put=not args.no_put,
            ctr_order=args.ctr_order,
            config=P.triton_cfg,
            order=args.triton_order,
            fence=args.fence,
            peer_uncached=args.peer_uncached,
        )
    elif needs_staging:
        # The same kernel for every staging mode, differing only in whether the
        # epilogue posts the puts. That is the point of a split baseline:
        # one changed thing, not two.
        gemm = compile_fused_gemm_a2a(
            cfg,
            rank,
            K=args.k,
            BLOCK_M=args.block_m,
            BLOCK_N=args.block_n,
            quant=args.quant,
            waves_per_eu=args.waves_per_eu,
            xcd_swizzle=args.xcd_swizzle,
            rotated=args.rotated,
            n_stripe=args.n_stripe,
            fuse=args.mode == "fused-sdma",
            chunks=chunks,
            sdma_queues=args.sdma_queues,
            # RCCL takes one input covering every destination,
            # self included, so the self-to-recv shortcut has to
            # be off or it reads a hole.
            self_to_recv=args.mode != "split-rccl",
            staging_store=args.staging_store,
            stamp_off=stamp_off,
            war_credit=not args.no_war_credit,
            emit_put=not args.no_put,
            ctr_order=args.ctr_order,
            sched_off=cfg.sched_off if P.sched_codes is not None else 0,
            fence=args.fence,
            peer_uncached=args.peer_uncached,
        )
    else:
        gemm = compile_gemm_local(
            cfg,
            rank,
            K=args.k,
            BLOCK_M=args.block_m,
            BLOCK_N=args.block_n,
            quant=args.quant,
            waves_per_eu=args.waves_per_eu,
            xcd_swizzle=args.xcd_swizzle,
            swap_ab=args.swap_ab,
            permlane=args.permlane,
        )
    # Cached stores with no fence publish only into uncached memory; as
    # GemmA2AOp, ask the window the kernel stores to. The Triton kernel resolves
    # its own defaults, so ask it what it compiled; its fallback keeps the fence.
    if args.mode == "fused-sdma":
        if use_triton:
            publication = gemm.publication
        else:
            publication = (args.peer_uncached, args.fence)
        if publication == (False, "none") and not mem.uncached:
            raise SystemExit(
                "--fence none with cached stores leaves the staged C in L2 on a "
                "cached window, where the copy engine cannot see it"
            )
    if not (use_triton or bf16):
        gemm = PinnedLaunch(gemm)  # an unpinned eager call re-traces on FlyDSL 0.5
    if use_triton and needs_staging:
        # The Triton kernel's staging map addresses the window from its base.
        c_for_gemm = from_gpu_ptr(mem.ptr, (alloc_bytes // 2,), torch.bfloat16)
    elif needs_staging and args.staging_store == "copy":
        # The copy path's descriptor is the staging region, so that is what
        # the kernel's C argument has to be.
        # staging and recv, as one contiguous descriptor: the store
        # selects between them by row offset rather than by base address.
        c_for_gemm = from_gpu_ptr(
            mem.ptr + cfg.staging_off,
            (2 * world_size * args.m, cfg.shard_n),
            torch.bfloat16,
        )
    else:
        c_for_gemm = c
    # bf16 goes in as int16 views (make_bf16_buffer_tensor), fp8 as int8.
    op_view = torch.int16 if bf16 else torch.int8
    a_i8 = a.contiguous().view(op_view).view(-1)
    b_i8 = b_shuf.contiguous().view(op_view).view(-1)
    c_flat = c_for_gemm.reshape(-1)
    # The kernel indexes both scale buffers linearly, so it needs the
    # *physical* element order. sa is logically [M, K/128] but column-major,
    # so its physical order is sa.t().
    if use_triton:
        # The Triton kernels read the scales through their strides, in the shapes
        # make_operands built.
        sa_arg, sb_arg = sa, sb
    elif args.quant == "blockscale":
        sa_arg = sa.t().reshape(-1).contiguous()
        sb_arg = sb.reshape(-1).contiguous()
    elif args.quant == "mxfp8":
        # Exponent bytes widened to int32 with the byte in the low 8 bits:
        # the MFMA's scale operand is a 32-bit register read at op_sel 0.
        # A goes through gemm_ar's preshuffle_a_scale; B stays K-block major
        # because a 16-column tile never straddles a 32-column group, so its
        # load is already a broadcast.
        sa_arg = preshuffle_a_scale(sa)
        sb_arg = sb.to(torch.int32).t().reshape(-1).contiguous()
    else:
        sa_arg, sb_arg = sa, sb

    parts = (
        {
            name: PinnedLaunch(fn)
            for name, fn in build_sdma_phases(
                cfg,
                rank,
                queues=args.sdma_queues,
                stamp_off=stamp_off,
                stamp_drain=stamp_drain,
                war_credit=not args.no_war_credit,
            ).items()
        }
        if needs_sdma
        else None
    )
    staging = (
        from_gpu_ptr(
            mem.ptr + cfg.staging_off,
            (world_size * args.m, cfg.shard_n),
            torch.bfloat16,
        )
        if needs_staging
        else None
    )
    rccl = args.mode == "split-rccl"

    def once():
        stream = fx.Stream(torch.cuda.current_stream())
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
        if rccl:
            # Same bytes, same layout, same GEMM as split-sdma: only the
            # transport differs. all_to_all_single splits the input along
            # dim 0 into world chunks and gives back the concatenation of
            # what each rank sent, which is exactly staging -> recv.
            dist.all_to_all_single(recv, staging)
        if parts is not None:
            # fused-sdma: the puts left from the epilogue, so only the drain
            # runs. split-sdma: the full scatter.
            phase = "drain" if args.mode == "fused-sdma" else "scatter"
            parts[phase](dc.ptr, win.handle, stream=stream)

    comm.barrier()
    once()
    torch.cuda.synchronize()
    comm.barrier()

    rel_l2 = float("nan")
    validated = True
    if args.no_put:
        # Nothing was transferred; the received buffer holds this
        # rank's own block and stale peer blocks. Timing only.
        rel_l2, validated = float("nan"), True
    elif not args.skip_validation:
        if args.mode == "gemm-to-window":
            # Writing [M,N] over the recv region does not produce the
            # all-to-all's answer, and is not meant to. Only the time
            # is of interest.
            rel_l2, validated = float("nan"), True
        elif args.mode == "gemm-staging":
            # Nothing is transferred, so recv is meaningless except for this
            # rank's own block, which the GEMM routes there directly. Check
            # that *and* the remote destinations' staging slabs: a timing of
            # a kernel that is not doing the work is worth nothing, and the
            # whole point of this mode is to be subtracted from another.
            ref = reference_gemm(a, b, sa, sb, args.quant)
            worst = 0.0
            for d in range(world_size):
                cols = slice(d * cfg.shard_n, (d + 1) * cfg.shard_n)
                want = ref[:, cols]
                if d == rank:
                    got = recv[rank * args.m : (rank + 1) * args.m]
                else:
                    got = staging[d * args.m : (d + 1) * args.m]
                den = want.norm().item()
                worst = max(
                    worst, (got.float() - want).norm().item() / den if den else 0.0
                )
            rel_l2, validated = worst, worst < args.tolerance
            del ref
        elif args.mode == "gemm-only":
            # The GEMM on its own. Without this control a GEMM bug reads as
            # a transport bug: every other mode validates what arrived, so a
            # corrupt C and a corrupt copy are indistinguishable.
            ref = reference_gemm(a, b, sa, sb, args.quant)
            denom = ref.norm().item()
            rel_l2 = (c.float() - ref).norm().item() / denom if denom else 0.0
            validated = rel_l2 < args.tolerance
            del ref
        else:
            rel_l2, validated = _validate_recv(
                recv, a, b, sa, sb, args, rank, world_size
            )
        if not validated:
            print(
                f"[rank {rank}] {args.mode} VALIDATION FAILED relL2={rel_l2:.3e}",
                flush=True,
            )

    if args.print_hash:
        got = c if args.mode == "gemm-only" else recv
        tag = f"{args.mode}{'-triton' if args.gemm_impl == 'triton' else ''}-m{args.m}"
        print(f"OUTHASH {tag} rank={rank} {_outhash(got)}", flush=True)
    us = _median_us(once, args.warmup, args.iters, graph=not args.no_graph)
    stamps = None
    if args.timeline:
        # Before the phase split, whose GEMM-only launches would overwrite
        # the block stamps without a matching drain.
        torch.cuda.synchronize()
        raw = from_gpu_ptr(mem.ptr + stamp_off, (n_stamps,), torch.int64).cpu().tolist()
        chunk_bytes = [t * args.block_m * cfg.shard_n * 2 for t in cfg.chunk_tiles]
        stamps = timeline.decode(
            raw,
            grid=stamp_grid,
            world=world_size,
            chunks=chunks,
            rank=rank,
            chunk_bytes=chunk_bytes,
        )
    # Same-run phase split, as gcnasm's strict_timing does. The headline
    # `us` stays the whole thing; these two are only for attribution, and
    # they exist because "mode E2E minus a separate gemm-only run" charges
    # the transfer for any difference between two process groups.
    phase_us = {}
    # Every communicating mode, rccl included -- it has neither `copy` nor
    # `parts` because the collective is a torch call.
    #
    # Order matters and is the same for all of them: the full thing first,
    # then the GEMM alone. Measuring the GEMM in a *separate run* gave
    # 324.4us where the same kernel measured here gives 297.3 -- 27us of
    # clock ramp, which a cross-run subtraction charges to the transport.
    # That is how split-sdma came to look like 94% of line rate when it is
    # 81%.
    if args.phase_split and (parts is not None or rccl):

        def _gemm_only():
            stream = fx.Stream(torch.cuda.current_stream())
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

        comm.barrier()
        phase_us["compute"] = _median_us(
            _gemm_only, args.warmup, args.iters, graph=not args.no_graph
        )
        comm.barrier()
        phase_us["comm"] = us - phase_us["compute"]
    comm.barrier()

    gathered = [None] * world_size
    dist.all_gather_object(
        gathered, {"rank": rank, "us": us, "ok": validated, "stamps": stamps}
    )
    if rank == 0 and args.timeline:
        with open(args.timeline, "w") as f:
            json.dump(
                {
                    "args": vars(args),
                    "chunk_plan": list(cfg.chunk_tiles),
                    "us": [g["us"] for g in gathered],
                    "ranks": [g["stamps"] for g in gathered],
                },
                f,
            )
    if args.mode != "fused-sdma":
        publication = None
    elif use_triton:
        # As the launches ran it: at the benchmark's fixed operands they run
        # one compiled kernel, so one publication.
        if len(gemm.publications) != 1:
            raise RuntimeError(f"the launches ran {gemm.publications}, not one")
        publication = gemm.publications[0]
    else:
        publication = (args.peer_uncached, args.fence)
    if rank == 0:
        result = {
            "mode": args.mode,
            "m": args.m,
            "n": args.n,
            "k": args.k,
            "quant": args.quant,
            "waves": args.waves,
            "gemm_impl": args.gemm_impl,
            "triton_order": args.triton_order if args.gemm_impl == "triton" else None,
            "gemm_config": P.triton_cfg,
            "world_size": world_size,
            "shard_n": cfg.shard_n,
            "block_m": args.block_m,
            "chunks": chunks,
            "chunk_plan": list(cfg.chunk_tiles) if needs_sdma else [],
            "chunk_rule": args.chunk_rule,
            "ctr_order": args.ctr_order,
            # The fused tail's publication.
            "fence": publication[1] if publication else None,
            "peer_uncached": publication[0] if publication else None,
            "schedule": "boundary" if P.sched_codes is not None else "rotated",
            "us": max(g["us"] for g in gathered),
            "rel_l2": rel_l2,
            "validated": all(g["ok"] for g in gathered),
            "remote_bytes_per_rank": cfg.remote_bytes_per_rank,
            **{f"phase_{k}": v for k, v in phase_us.items()},
        }
        print("RESULT_JSON " + json.dumps(result, sort_keys=True), flush=True)
        return result

    return None


def _outhash(t):
    """sha256 of a tensor's bytes, for a bit-exact A/B of two builds."""
    import hashlib

    return hashlib.sha256(
        t.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def run(args) -> int:
    local_rank, rank, world_size, uid = _setup_distributed()
    if args.mode in NOT_YET:
        if rank == 0:
            print(f"--mode {args.mode} is not implemented yet", file=sys.stderr)
        return 2
    P = _plan_case(args, world_size, rank, local_rank)
    # The window holds only what peers must reach: recv. C is local.
    vmm = 2 * P.alloc_bytes + (64 << 20)
    validated = True
    with Communicator.init(world_size, rank, uid, per_rank_vmm=vmm) as comm:
        mem = comm.alloc_mem(P.alloc_bytes)
        win = comm.register_window(mem.ptr, mem.size)
        res = _run_case(comm, mem, win, args, P, rank, world_size)
        ok = [None] * world_size
        dist.all_gather_object(ok, res["validated"] if res is not None else None)
        validated = ok[0]
        win.close()
        mem.close()
    dist.barrier()
    return 0 if validated else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES + NOT_YET, default="fused-sdma")
    p.add_argument("-m", type=int, default=2048)
    p.add_argument("-n", type=int, default=18432)
    p.add_argument("-k", type=int, default=8192)
    p.add_argument(
        "--quant",
        choices=("ptpc", "blockscale", "mxfp8", "bf16"),
        default="ptpc",
        help="the operands: fp8 with ptpc / blockscale / mxfp8 scales, or bf16 "
        "(kernels_fused_bf16.py; no scales)",
    )
    p.add_argument(
        "--block-m",
        type=int,
        default=0,
        help="0 picks the tile from the shape (layout.default_block_m)",
    )
    p.add_argument(
        "--block-n",
        type=int,
        default=0,
        help="0: 256, or 128 for --quant bf16 when n/world is not a multiple of 256",
    )
    p.add_argument(
        "--waves",
        type=int,
        choices=(8, 4),
        default=8,
        help="the GEMM's waves per block; 4 is --quant bf16's 4-wave GEMM "
        "(kernels_fused_bf16_4w.py, 256x256 only, which --block-m 0 picks), "
        "GemmA2AOp(waves=4)",
    )
    p.add_argument(
        "--waves-per-eu",
        type=int,
        default=2,
        help="the 8-wave GEMMs' occupancy hint; the 4-wave one runs one wave per SIMD",
    )
    p.add_argument("--xcd-swizzle", type=int, default=0)
    p.add_argument("--swap-ab", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--permlane", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--rotated", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--n-stripe", type=int, default=1)
    p.add_argument("--chunks", type=int, default=1)
    p.add_argument(
        "--chunk-plan",
        default="",
        help="row tiles per chunk, comma-separated, e.g. 1,3,8,3,1; must sum to "
        "the row tiles, ceil(m/block_m), and overrides --chunks",
    )
    p.add_argument(
        "--chunk-rule",
        choices=("", "waves"),
        default="",
        help="waves: one chunk per GEMM wave (layout.waves_chunk_plan), "
        "GemmA2AOp's default; fused-sdma only, overrides --chunks but not "
        "--chunk-plan",
    )
    p.add_argument(
        "--gemm-impl",
        choices=("flydsl", "triton"),
        default="flydsl",
        help="the GEMM's language; both fuse through the cco fusion hooks. triton: "
        "the Triton GEMM for the --quant (ptpc: _gemm_a8w8; blockscale: "
        "_gemm_a8w8_blockscale; mxfp8: _gemm_afp8wfp8, 1x32 / 32x32) and its tuned "
        "launch configuration, with the staging map (gemm-only: the kernel "
        "unchanged). --block-m is its; no --schedule boundary",
    )
    p.add_argument(
        "--triton-order",
        choices=("hook", "own"),
        default="hook",
        help="--gemm-impl triton, fused: the hook's destination-rotated walk or "
        "the kernel's own tile order (the tail is keyed by the tile)",
    )
    p.add_argument(
        "--schedule",
        choices=("rotated", "boundary", "auto"),
        default="rotated",
        help="fused-sdma's tile order: the kernel's own, layout.boundary_schedule "
        "where it applies, or auto (layout.default_schedule, GemmA2AOp's default); "
        "the result row says which ran",
    )
    p.add_argument(
        "--ctr-order",
        choices=("monotonic", "acq_rel"),
        default="monotonic",
        help="the chunk counter's ordering; acq_rel is the earlier default",
    )
    p.add_argument("--staging-store", choices=("buffer", "copy"), default="buffer")
    p.add_argument(
        "--fence",
        choices=tuple(PRODUCER_FENCES),
        default=None,
        help="fused-sdma's publication fence after the staged C stores "
        "(cco_fusion_gemm_a2a_tile_done's fence). Default: none with write-through, "
        "leader with cached stores, the publication before write-through. Cached "
        "stores with none are correct only on an uncached window: refused on a "
        "cached one, as GemmA2AOp refuses them, whether the cached stores were "
        "asked for or are --gemm-impl triton's default",
    )
    p.add_argument(
        "--peer-uncached",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="fused-sdma stores the staged C write-through (sc0|sc1), so no fence "
        "is needed; --no-peer-uncached stores it cached. Default: write-through, "
        "except with --staging-store copy, which stores through C and cannot be. "
        "--gemm-impl triton: write-through on gfx942 and gfx950, where the "
        "compiled C stores are checked and the default falls back to cached "
        "stores with --fence, or leader, if they are not write-through (with "
        "--peer-uncached or --fence none it stops instead); cached elsewhere",
    )
    p.add_argument("--sdma-queues", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument(
        "--b2b", action="store_true", help="time launches back to back (see B2B)"
    )
    p.add_argument("--timing", choices=("sync", "b2b", "stream"), default="sync")
    p.add_argument("--min-seconds", type=float, default=3.0)
    p.add_argument("--phase-split", action="store_true")
    p.add_argument(
        "--no-put",
        action="store_true",
        help="run the fused epilogue without posting; output is wrong "
        "by construction and validation is skipped",
    )
    p.add_argument("--skip-validation", action="store_true")
    p.add_argument(
        "--print-hash",
        action="store_true",
        help="print OUTHASH <tag> rank=<r> <sha256> of the validated output",
    )
    p.add_argument(
        "--no-war-credit",
        action="store_true",
        help="drop the recv-reuse credit (to price it; unsafe for real use)",
    )
    p.add_argument(
        "--timeline",
        default="",
        metavar="PATH",
        help="fused-sdma only: compile in device timestamps and write the last "
        "timed replay's per-rank timeline to PATH (JSON)",
    )
    #: fp8's own floor at these shapes is ~2e-3; 3e-3 leaves headroom for the
    #: accumulation order differing from the host reference without admitting a
    #: real error, which starts at 1e-2 and rises fast.
    p.add_argument("--tolerance", type=float, default=3e-3)
    return p


if __name__ == "__main__":
    _args = build_parser().parse_args()
    B2B = _args.b2b
    TIMING, MIN_SECONDS = _args.timing, _args.min_seconds
    sys.exit(run(_args))
