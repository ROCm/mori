# `mori.ops.gemm_ar` -- an fp8 GEMM, with or without the all-reduce fused in

Four operators over one mxfp8/blockscale GEMM kernel, for a tensor-parallel
attention block:

Current optimization targets are V4 Pro TP8 `wo_b` GEMM + AR (blockscale,
N=7168, K=2048), and V4.1 Flash TP4 `wo_b` GEMM + AR / standalone MXFP8 GEMM
(N=5120, K=2048) plus `wq_b` standalone MXFP8 GEMM (N=8192, K=1280).
Dimensions are per rank. Existing all-shape, GEMV and model-level results below
are historical records from `main`; the dated updates cover only these targets.

| op | for | what it does |
|---|---|---|
| `GemmAllReduceOp` (`op.py`) | a `RowParallelLinear` at prefill M | the GEMM with the all-reduce's scatter fused into its epilogue |
| `GemmReduceScatterOp` (`op.py`) | the same, under sequence parallelism | the same pipeline without the gather: each rank keeps its row band |
| `Mxfp8GemmOp` (`gemm.py`) | any mxfp8 linear at prefill M | the same GEMM, nothing fused, no communicator |
| `Mxfp8GemvOp` (`gemv.py`) | any mxfp8 linear at decode M (<= 32) | a skinny GEMM built for a handful of tokens |

Built for DeepSeek-V4-Pro's `wo_b` and measured there: **1146.2us against the
model's 1419.5us, -19.4%** at `[16384, 7168] K=2048` on 8x MI355X. On
DeepSeek-V4.1-Flash the same fusing is worth -25% -- but there **most of the win
is the multiply, not the overlap**, which is why the GEMM is also shipped on its
own. See [Measured results](#measured-results).

`kernels_fused.py`, `kernels_sdma.py`, `kernels_lsa.py` and `kernels_gemv.py`
hold the kernels, `layout.py` every window offset and count, and
`_gemm_a8w8_8wave.py` / `_shuffle.py` the two pieces vendored from aiter so mori
does not depend on it.

How to *run* the benchmarks is in [Benchmarks and tests](#benchmarks-and-tests),
how to reproduce the server numbers in
[Reproducing the end-to-end numbers](#reproducing-the-end-to-end-numbers), and a
summary of what they say opens [Measured results](#measured-results).

## Contents

- [What it does](#what-it-does)
- [Using it](#using-it)
  - [Fused GEMM + all-reduce](#fused-gemm--all-reduce)
  - [Fused GEMM + reduce-scatter](#fused-gemm--reduce-scatter)
  - [The GEMM without a collective](#the-gemm-without-a-collective)
  - [fp8 on the wire](#fp8-on-the-wire)
  - [Benchmarks and tests](#benchmarks-and-tests)
    - [Modes and quantisation](#modes-and-quantisation)
    - [The fp8 wire's knobs](#the-fp8-wires-knobs)
    - [The GEMM on its own, benchmarked](#the-gemm-on-its-own-benchmarked)
- [Measured results](#measured-results)
  - [Pipelined reduce and gather (2026-11-26)](#pipelined-reduce-and-gather-2026-11-26)
  - [Follow-up experiments (2026-09-30)](#follow-up-experiments-2026-09-30)
  - [Target operator update (2026-09-29)](#target-operator-update-2026-09-29)
  - [The mxfp8 GEMM, on its own](#the-mxfp8-gemm-on-its-own)
  - [The mxfp8 GEMM against SGLang, across every shape](#the-mxfp8-gemm-against-sglang-across-every-shape)
  - [DeepSeek-V4-Pro (blockscale, TP8)](#deepseek-v4-pro-blockscale-tp8)
  - [DeepSeek-V4.1-Flash (mxfp8, TP4)](#deepseek-v41-flash-mxfp8-tp4)
  - [Kimi-K3 (blockscale, TP8 and TP4)](#kimi-k3-blockscale-tp8-and-tp4)
    - [Below the crossover there is nothing to chunk](#below-the-crossover-there-is-nothing-to-chunk)
    - [An fp8 gather is worth more here than the fusing](#an-fp8-gather-is-worth-more-here-than-the-fusing)
  - [End to end, in SGLang](#end-to-end-in-sglang)
    - [Reproducing the end-to-end numbers](#reproducing-the-end-to-end-numbers)
  - [Measurement traps](#measurement-traps)
- [How it works](#how-it-works)
  - [Why the SDMA transport needs no epilogue change](#why-the-sdma-transport-needs-no-epilogue-change)
  - [Completion protocol](#completion-protocol)
  - [The chunks race: it was the GEMM, and it is gone](#the-chunks-race-it-was-the-gemm-and-it-is-gone)
  - [Mode comparison, once the chunks are unblocked](#mode-comparison-once-the-chunks-are-unblocked)
  - [The C store: three stages off gcnasm](#the-c-store-three-stages-off-gcnasm)
  - [What gcnasm does differently](#what-gcnasm-does-differently)
- [Negative results](#negative-results)
  - [A CK-shaped 4-wave GEMM](#a-ck-shaped-4-wave-gemm)
  - [Persistent tiles](#persistent-tiles)
  - [Direct LSA (`--mode fused-lsa`)](#direct-lsa---mode-fused-lsa)
  - [Folding the narrowing into the reduce](#folding-the-narrowing-into-the-reduce)
  - [Firing the gather's puts from inside the reduce](#firing-the-gathers-puts-from-inside-the-reduce)
  - [Hoisting the window geometry out of `lsa_ptr`](#hoisting-the-window-geometry-out-of-lsa_ptr)

## What it does

One GEMM kernel, compiled two ways. With the epilogue's tail switched on it
pushes each destination's slice as it is produced, which is `GemmAllReduceOp`;
with it off it is a plain GEMM that returns an ordinary tensor, which is
`Mxfp8GemmOp`. `Mxfp8GemvOp` is a *different* kernel for the token counts where
a 256-row tile has nothing to fill it.

The rest of this section, and all of [How it works](#how-it-works), is about the
fused one.

The target is DeepSeek-V4-Pro's `wo_b`: a RowParallelLinear whose per-rank GEMM
is `[M,2048] x [7168,2048]` fp8 -> `[M,7168]` bf16, immediately all-reduced.
Split, that is `gemm(); all_reduce()`. Fused, the GEMM's C lands directly in a
registered cco window and each destination's slice is pushed by the copy engine
as soon as its last tile is written, so the reduce-scatter transfer overlaps the
rest of the GEMM instead of following it.

Only the *scatter* half of the all-reduce is absorbed. The reduce and all-gather
phases still run as their own kernels, reused verbatim from `ar.kernels_sdma`
(`build_sdma_phases`), with `scatter` swapped for its drain-only twin.

The earlier K=1024 experiments below are historical kernel controls. Their
fused-vs-split comparisons do not establish performance at the current K=2048
target or model end-to-end acceleration.

## Using it

### Fused GEMM + all-reduce

Needs `MORI_ENABLE_SDMA=1` in the environment, and a mori built with
`BUILD_CCO_SDMA=ON` -- the default since this was turned on, but check it on an
older image. Setting the variable alone is not enough: a host library built
without the flag has no queues, so every put silently does nothing and the
all-reduce quietly produces zeros. (The two standalone ops below need neither --
they move no data between ranks.)

```python
import torch, torch.distributed as dist
from mori.cco import Communicator, UniqueId
from mori.ops.gemm_ar import GemmAllReduceOp, preshuffle_b

rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)

# The window comes out of the communicator's VMM reservation, so size that
# first -- the op cannot grow it later.
N, K, M_MAX = 7168, 2048, 16384
vmm = 2 * GemmAllReduceOp.window_bytes_for(world, m_max=M_MAX, n=N) + (64 << 20)

uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
dist.broadcast_object_list(uid, src=0)

# init takes the UniqueId wrapper, not the bytes that survive a broadcast.
with Communicator.init(
    world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=vmm
) as comm:
    with GemmAllReduceOp(comm, n=N, k=K, m_max=M_MAX) as op:
        b_shuffled = preshuffle_b(b_fp8)          # [N, K], once per weight

        m_pad = op.padded_m(x.shape[0])           # instance method: M only
        a_fp8, a_scale = quantize_per_1x128(op.pad_rows(x, m_pad))
        # The result aliases the window, which the `with` frees on exit --
        # so clone inside it, after the work it was issued behind has run.
        out = op(a_fp8, b_shuffled, a_scale, b_scale)[: x.shape[0]]
        torch.cuda.current_stream().synchronize()
        out = out.clone()
```

**Pad before quantising.** A padded row produces a zero output row, which the
caller slices off; quantising first and padding after would also have to extend
the scales, and in the layout below that is not a row append.

**Scales.** `a_scale` is the A 1x128 block scale as fp32. The kernel reads
element `(row, kb)` at `kb * M + row`, so three spellings are accepted because
each already *is* that order: flat 1-D, `[K/128, M]`, and `[M, K/128]`
**column-major** (stride `(1, M)`), which is transposed for free.

`[M, K/128]` **row-major is rejected** with a `ValueError`. It is not that the
op cannot transpose it -- it is that the two `[M, K/128]` tensors are
indistinguishable by shape, and they need opposite treatment: the column-major
one must be read flat, the row-major one must be transposed. Guessing gets one
of them silently wrong (relL2 0.26 either way). Pass `.reshape(-1)` or `.t()`
yourself to say which you have. `aiter_per1x128_quant(transpose_scale=True)`
returns the column-major one, so `.reshape(-1)` is right for it.

`b_scale` is `[N/128, K/128]` fp32 row-major.

**Shapes.** `supports(m, n, k, world_size)` answers whether a shape is
expressible. `K >= 256` and a multiple of 128; `N` a multiple of 256, and of
1024 if the gather is fp8; `world_size` in [2, 8] and dividing 512.

**Collective contract.** Every rank must construct the op and call it the same
number of times in the same order -- the phases carry device-side barriers.
Work is issued on the current stream and completes asynchronously, so the usual
stream rules apply to the result.

**The result aliases the window** and is overwritten by the next call; clone it
to keep it. `pad_rows` returns a reused buffer with the same caveat. One
instance is not usable concurrently.

**Distinct plans.** Each padded-M/chunk plan compiles its own kernel and takes
its own counter set, capped by `max_shapes`. The default reserves every legacy
M under `m_max`, plus the fitted plans when enabled. Two logical M values with
the same padding can need different counters. Warm each plan before graph capture.

**Cleanup.** `close()` (or the `with` above) releases the window and its memory
-- at the model shape about 700 MiB per rank. The communicator holds a strong
reference to each, so dropping the op is not enough. The dev-comm is
deliberately *not* destroyed here: its SDMA queues are communicator-scoped, and
tearing them down ahead of the communicator aborts the process. They go with the
communicator. Synchronise first if anything may still be in flight.

**dtype.** A and B must be `torch.float8_e4m3fn`. `float8_e4m3fnuz` is the same
width but a different exponent bias, and the MMA atom implements OCP's, so it is
rejected rather than silently returning a result 4x too large.

**Optional `wo_b` schedule.** `schedule="wo_b"` selects the measured MI355X
padding/chunk profile for Pro TP8 `(N=7168, K=2048, quant="blockscale")` and
Flash TP4 `(N=5120, K=2048, quant="mxfp8")`. The default is `"default"`.
Pass the original `logical_m` at launch; `padded_m()` does not save call state.
For Flash, on a TP4 communicator with MXFP8 weights:

```python
from mori.ops.gemm_ar import preshuffle_a_scale

settings = dict(n=5120, k=2048, m_max=16384, quant="mxfp8", schedule="wo_b")
window_bytes = GemmAllReduceOp.window_bytes_for(world, **settings)
# Use window_bytes when sizing the communicator's per_rank_vmm, then:
b_shuffled = preshuffle_b(w_fp8)
b_scale = w_exps.t().contiguous().to(torch.int32).reshape(-1)
with GemmAllReduceOp(comm, **settings) as op:
    logical_m = x.shape[0]
    a_fp8, a_exps = quantize_mxfp8(op.pad_rows(x, op.padded_m(logical_m)))
    out = op(a_fp8, b_shuffled, preshuffle_a_scale(a_exps), b_scale,
             logical_m=logical_m)[:logical_m]
    torch.cuda.synchronize()
    out = out.clone()
```

For BF16 communication, Pro selects band2 at logical M=8200 and band1 at
M=11264/13312; Flash selects align64/band1 at M=4200/8200 and band2 at
M=11264. Other M, weight shapes and quantizations retain the legacy policy.
This is a finite measured profile, not an interpolation rule.

`scatter_dtype="fp8"` explicitly enables lossy scatter with separate reduction.
On Flash TP4, the profile also selects align64/band1 at M=4200/8200 with BF16
gather or `gather_dtype="fp8", gather_transport="lsa"`. Other FP8 combinations
retain legacy scheduling. Pass identical settings to `window_bytes_for()` and
the constructor. FP8 scatter retains BF16 staging; see the error measurements
and limitations in the [follow-up results](#follow-up-experiments-2026-09-30).

### Fused GEMM + reduce-scatter

`GemmReduceScatterOp` is the same pipeline stopped before the gather, for a
sequence-parallel layer that keeps only its own rows after a RowParallelLinear.
Rank `r` gets `[M/P, N]`: rows `r*M/P` onward of the summed GEMM, the dim-0
split `torch.distributed.reduce_scatter_tensor` makes. Construction, operands,
padding, scales, the collective contract and `self_test` are all
`GemmAllReduceOp`'s; it has no wire options, because the scatter is its only
leg, and it takes neither `scatter_dtype="fp8"` nor `schedule="wo_b"`: the
scatter stays bf16 and `M` pads by the default rule, so the bands are even.

```python
vmm = 2 * GemmReduceScatterOp.window_bytes_for(
    world, m_max=M_MAX, n=N, k=K, quant="mxfp8"   # the constructor's settings
) + (64 << 20)
with GemmReduceScatterOp(comm, n=N, k=K, m_max=M_MAX, quant="mxfp8") as op:
    band = op(a_fp8, b_shuffled, a_scale, b_scale)   # [m_pad / world, N]
```

No kernel is new. After the GEMM it runs `fused_rs_order` -- drain, reduce, and
a barrier-only kernel, `rs_barrier`, that stands in for the one the gather used
to provide. That barrier is load-bearing: the reduce reads recv slots the peers
fill, and the next call's epilogue refills them, so without it a rank one call
ahead overwrites a slower peer's slot mid-reduce. It was intermittent in the
alternating-M test (relL2 0.71 on one call) and deterministic once one rank is
held between drain and reduce (0.99 and 1.01; 2.4e-3 with the barrier) --
which is what `test_reduce_scatter_survives_a_slow_reader` does. The test
counts the holds, so it cannot pass without holding anyone, and reruns the
same schedule without `rs_barrier` as a negative control that has to corrupt.

**The padding decides the bands.** `M` has to be a multiple of
`world_size * block_m` here as for the all-reduce, and the rows are split after
that padding. A caller whose own sequence-parallel split is over a smaller
granule (a multiple of `world_size` only) has to pad to this one *before* it
shards, or the two disagree on which rows each rank holds.

**Measured**, DeepSeek-V4.1-Flash `wo_b` (`[M, 5120]` K=2048, mxfp8) on 4x
MI355X (ROCm 7.2, FlyDSL 0.4.0), `bench_gemm_ar.py --collective rs
--sdma-queues 1`, graph replay, max over ranks, median of 3 interleaved rounds on
an idle box (spread <= 4.7% at M=2048, <= 2.7% above); `split-rccl` is the GEMM
followed by `reduce_scatter_tensor`, i.e. what a serving stack runs today:

| M | `gemm-only` | `split-rccl` | `split-sdma` | `fused-sdma` | vs rccl | vs split-sdma |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 39.6 | 161.7 | 152.8 | 156.6 (c2) | -3.2% | +2.5% |
| 4096 | 66.4 | 295.4 | 269.9 | **262.9** (c4) | -11.0% | -2.6% |
| 8192 | 104.4 | 540.5 | 484.2 | **460.2** (c8) | -14.9% | -5.0% |
| 16384 | 174.9 | 1065.3 | 917.3 | **834.5** (c8) | **-21.7%** | -9.0% |

Two separate effects. The copy engines alone beat RCCL by 5-14% (`split-sdma`
against `split-rccl`); fusing then hides about 83 of the 175us of GEMM at
M=16384. At M=2048 there are only two chunks per destination and fusing loses
to `split-sdma`; that split has no public op, though, and against the split a
caller actually has -- the GEMM then `reduce_scatter_tensor` -- the fused op is
ahead at every M measured, 2048 included. The link is
still the limit: the unfused transfer is ~740us at M=16384, about 170 GB/s per
rank over TP4's three links.

`split-rccl` validates at relL2 3.15e-3 against everything else's 2.37e-3, and
that is not an error: RCCL adds the partials in bf16 hop by hop, where the SDMA
reduce accumulates in fp32 and rounds once. Its gate in the benchmark is
correspondingly wider (6e-3).

### The GEMM without a collective

Neither of these takes a communicator, a window or a rank: the output is an
ordinary tensor. They exist because at DeepSeek-V4.1-Flash's shapes the GEMM is
worth more than the fusing, and because a `ColumnParallelLinear` has no
all-reduce to fuse with at all.

```python
from mori.ops.gemm_ar import (
    Mxfp8GemmOp, Mxfp8GemvOp, preshuffle_a_scale, preshuffle_b,
    supports_gemm, supports_gemv,
)

# Once per weight. w_exps is the checkpoint's [N/32, K/32] ue8m0 bytes.
b_shuffled = preshuffle_b(w_fp8)                            # [N, K]
b_scale = w_exps.t().contiguous().to(torch.int32).reshape(-1)   # K-block major

# Prefill. M only has to be a multiple of 64 -- the grid is ceildiv(M, BLOCK_M)
# and the tail block masks its stores.
assert supports_gemm(N, K)
op = Mxfp8GemmOp(n=N, k=K)
m_pad = op.padded_m(x.shape[0])
a_fp8, a_exps = quantize_mxfp8(op.pad_rows(x, m_pad))   # pad before quantising
out = op(a_fp8, b_shuffled, preshuffle_a_scale(a_exps), b_scale)[: x.shape[0]]

# Or with the scales exactly as the quantiser and the checkpoint have them --
# faster, any M, no shuffle. See "Row-major scales through LDS" below.
op_raw = Mxfp8GemmOp(n=N, k=K, quant="mxfp8_raw")
a_fp8, a_exps = quantize_mxfp8(x)
out = op_raw(a_fp8, b_shuffled, a_exps, w_exps)

# Decode. No padding and none needed; M is a runtime argument, and both scales
# go in as the checkpoint stores them -- w_exps itself, not b_scale.
assert supports_gemv(N, K)
gemv = Mxfp8GemvOp(n=N, k=K)
out = gemv(x_fp8, b_shuffled, x_exps, w_exps)
```

**They share the weight and, with `quant="mxfp8_raw"`, the scales too.**
`preshuffle_b` output serves both, so a server shuffles once. The default
`quant="mxfp8"` wants the A scale through `preshuffle_a_scale` -- K-block major,
four M tiles to a dword -- while `Mxfp8GemvOp` and `"mxfp8_raw"` take **both
scales exactly as the checkpoint stores them**,
row-major ue8m0 bytes, `[M, K/32]` and `[N/32, K/32]`. That is not an
inconsistency: the GEMM's sixteen lanes want sixteen *rows* of one K block and
have to be coalesced, where the GEMV's are sixteen *tokens*, M is at most 32, and
the whole A scale is under a kilobyte. See
[the layout results](#the-mxfp8-gemm-on-its-own).

**Shapes.** `supports_gemm(n, k)` and `supports_gemv(n, k)` answer whether a
shape is expressible -- K a multiple of 128, N a multiple of 256 for the GEMM
and of 32 for the GEMV. M is deliberately not an argument to either: any M is
*servable*, and whether it is *profitable* is the caller's call.

**Which M is profitable depends on the grid.** The wide GEMM tile is 256x256,
so `ceildiv(M, 256) * (N / 256)` is a useful descriptor. The
[historical all-shape study](#the-mxfp8-gemm-against-sglang-across-every-shape)
records earlier admission thresholds; use the current target measurements when
choosing a policy for `wo_b` or `wq_b`. Public dispatch defaults are unchanged.

**The GEMV's ceiling is 32 tokens**, because a token is an MFMA row and two tiles
of them is where the register file runs out. It picks a compile-time
configuration per M bucket from a tuned table in `gemv.py`; an untuned shape gets
a heuristic rather than an error. Between 32 and the GEMM's floor neither wins,
and the caller should use whatever it had.

### fp8 on the wire

`gather_dtype="fp8"` sends the all-gather leg as e4m3 with one fp32 scale per
row, halving its bytes. That leg is ~40% of a fused layer and already runs at
the xGMI ceiling (470 GB/s over 7 links), so halving the bytes halves the time.

Measured, fused-sdma at `[16384, 7168]` K=2048 on 8x MI355X:

| gather wire | us | relL2 |
|---|---:|---:|
| bf16 | 1151.5 | 2.35e-3 |
| fp8 | **1033.9** (-10.2%) | **2.49e-2** |

#### Who moves the fp8 gather

`gather_transport="lsa"` (the default for fp8) pulls each peer's slice over
xGMI into registers and widens it on the way to memory. `"sdma"` pushes with
the copy engines and widens in a second kernel -- a copy engine has no ALU, so
for SDMA those cannot be one step, and the second kernel has to read the landed
fp8 back out of local HBM (98 MiB a layer).

| gather | us |
|---|---:|
| bf16 / sdma | 1150.7 |
| fp8 / sdma | 1018.9 |
| **fp8 / lsa** | **957.3** |

The pull's grid is the whole story and is not obvious: these are xGMI reads, so
the grid throttles outstanding remote requests rather than covering HBM latency,
and it wants roughly a tenth of what the local conversion kernels want.

| blocks | 16 | 24 | 32 | 48 | 64 | 80 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| us | 1261 | 1091 | 1006 | 962 | **959** | 963 | 1018 | 1138 | 1184 |

The first version launched 512 -- the quantize grid -- and lost to SDMA by 17%.

### Benchmarks and tests

Needs a mori built with `BUILD_CCO_SDMA=ON`, which is the default -- worth
checking on an older image, because setting `MORI_ENABLE_SDMA` does not make up
for it: that only rebuilds the *device* bitcode, and a host library built
without the flag has no SDMA queues, so every put silently does nothing and the
all-reduce quietly produces zeros.

```bash
# numerics
BUILD_CCO_SDMA=ON MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  pytest tests/python/cco/test_gemm_ar.py tests/python/cco/test_flydsl_ar.py \
         tests/python/cco/test_gemm_ar_op.py tests/python/cco/test_gemm_ar_schedule.py

# DeepSeek-V4-Pro, TP8
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  torchrun --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_ar/bench_gemm_ar.py \
  --mode fused-sdma --quant blockscale -m 16384 -n 7168 -k 2048

# DeepSeek-V4.1-Flash, TP4, with the wire that wins there
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  torchrun --standalone --nproc_per_node=4 \
  benchmark/cco/flydsl/gemm_ar/bench_gemm_ar.py \
  --mode fused-sdma --quant mxfp8 -m 16384 -n 5120 -k 2048 \
  --gather-dtype fp8 --gather-transport lsa --no-fuse-quantize
```

Each run prints a `RESULT_JSON` line with `max_rank_time_us`, `rel_l2` and
`validated`, so a sweep can be parsed rather than eyeballed.

Matrices are presets of `sweep.py`, which runs one point per process, enforces
the `BUILD_CCO_SDMA` guard, records occupancy either side, and **exits non-zero
with the count of failed points**:

```bash
python benchmark/cco/flydsl/gemm_ar/sweep.py --list
python benchmark/cco/flydsl/gemm_ar/sweep.py fused          # the mode matrix
python benchmark/cco/flydsl/gemm_ar/sweep.py fused-wire     # the fp8 leg's knobs
python benchmark/cco/flydsl/gemm_ar/report.py fused.jsonl
```

`report.py` keys on every configuration field a row carries, so a matrix that
varies `gather_transport` or `fuse_quantize` renders as separate tables rather
than silently overwriting itself.

The public `wo_b` regression is `tests/python/cco/gemm_ar_schedule_worker.py`:
run with `torch.distributed.run --standalone --nproc_per_node=8` and
`--quant blockscale`, or TP4 and `--quant mxfp8`. Add `--schedule default` for
the legacy control, or `--scatter fp8 [--gather fp8]` for Flash's lossy paths.
It checks mixed-M graphs, changed inputs, guards and actual FP8 wire semantics.

Read [Measurement traps](#measurement-traps) before trusting a small-M number
from a harness of your own.

#### Modes and quantisation

`--mode` selects what is measured, all reaching the same end state:

| mode | what runs |
|---|---|
| `gemm-only` | the GEMM alone, to size the ceiling |
| `split-sdma` | `gemm` then a 4-kernel SDMA all-reduce |
| `fused-sdma` | GEMM with the scatter fused into its epilogue |
| `split-lsa` | `gemm` then the 2-kernel LSA all-reduce |
| `fused-lsa` | GEMM storing straight into peers |

`--quant` picks the operand contract, and it is per model -- `blockscale` for
V4-Pro (A 1x128, B 128x128, fp32 scales), `mxfp8` for V4.1-Flash (32-wide ue8m0
on both, int32). `mxfp8_raw` is the same quantisation with the scales as
row-major uint8 bytes, staged through LDS; it is the faster of the two cold
and at large M (see [the mxfp8 GEMM, on its own](#the-mxfp8-gemm-on-its-own)).
Two more exist and are not for use: `mxfp8_unpacked` and `mxfp8_row` are the
scale layouts `mxfp8` was chosen over, kept so the choice stays measurable.

> **Pin `--quant` when comparing anything against anything.** The benchmark
> defaults to `ptpc`, which is ~3% faster than `blockscale` and a different
> kernel again from `mxfp8`. Reading one against the other looks exactly like a
> machine that drifts overnight.

mxfp8 compiles at `BLOCK_M=256` where blockscale needs 128, so M pads to a
multiple of `world_size * 256`. That is not a tuning choice -- the packed scale
puts a lane's four M tiles in one dword, which is four tiles only at
`BLOCK_M//64 == 4`.

#### The fp8 wire's knobs

`--gather-dtype fp8` is [fp8 on the wire](#fp8-on-the-wire). The reduce still
accumulates in fp32 and the output is still bf16; only the wire changes. The
scatter leg is unchanged -- it carries partial sums that are then added across
every rank, so its error would compound rather than being a single rounding.

| flag | recommendation |
|---|---|
| `--gather-transport {sdma,lsa}` | **`lsa`**: CUs pull and widen on the way in, where SDMA has to land the fp8 and read it back out of local HBM |
| `--no-fuse-quantize` | **on**: folding the narrowing into the reduce costs 1-2% |
| `MORI_GEMM_AR_PULL_BLOCKS` | **48-80**; these are xGMI reads, so the grid throttles outstanding remote requests rather than covering HBM latency |

The pull grid is the single most important tuning parameter (the table under
[Who moves the fp8 gather](#who-moves-the-fp8-gather)). Sweep it with:

```bash
for b in 16 24 32 48 64 80 128 256; do
  MORI_GEMM_AR_PULL_BLOCKS=$b MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
    torchrun --standalone --nproc_per_node=8 \
    benchmark/cco/flydsl/gemm_ar/bench_gemm_ar.py --mode fused-sdma \
    --quant blockscale --gather-dtype fp8 --gather-transport lsa \
    -m 16384 -n 7168 -k 2048
  sleep 10
done
```

#### The GEMM on its own, benchmarked

Single process, no collective, so no `torchrun`. `bench_gemm.py` covers two
scopes, and they are different questions rather than two views of one.
`--scope kernel` takes operands that are already quantised and already padded,
which is what a tile or a scale layout is chosen on; `--scope linear` starts from
bf16 and puts quantisation, padding and the op's own tile dispatch inside the
measurement, which is what a layer costs.

```bash
B=benchmark/cco/flydsl/gemm_ar

# the multiply alone, either quantisation, any shape
python $B/bench_gemm.py -n 5120 -k 2048 -m 4096 --scope kernel --impl auto

# the layer, against SGLang. --impl gemm256,gemm128 pins mori's N tile so the
# dispatch can be measured rather than trusted
python $B/bench_gemm.py --shape wq_b -m 1024 --scope linear \
  --impl auto,gemm256,gemm128,sglang

# the skinny GEMM (M <= 32); --baseline none drops the SGLang import entirely
python $B/bench_gemv.py --shape wq_b -m 1 --sweep
```

The SGLang baseline is optional throughout -- mori's own numbers need nothing
installed but mori -- but `--scope linear` does need it, because the
quantisation inside the measurement is SGLang's quantiser.

Comparing against SGLang's own route needs its harness, which lives in the
SGLang tree because the baseline does
(`test/registered/perf/models/bench_mori_mxfp8_gemm.py`); it takes `-n`/`-k` for
any shape, or a name for any of V4.1-Flash's layers.

## Measured results

The original tables are historical MI355X (gfx950) measurements, with their
original scopes and timing methods. Their observed run-to-run spread was about
2%; this is not a universal noise threshold. The dated update below records a
separate operator retest and does not pool its numbers with the historical runs.

Two models are covered and **they do not reach the same conclusion**, so they
are kept apart rather than averaged:

| | DeepSeek-V4-Pro | DeepSeek-V4.1-Flash |
|---|---|---|
| `wo_b` per rank | `[M, 7168]` K=2048, TP8 | `[M, 5120]` K=2048, TP4 |
| quantisation | 1x128 / 128x128 fp8 block scale | **32-wide ue8m0 (mxfp8)** |
| `--quant` | `blockscale` | `mxfp8` |
| best configuration | `fused-sdma` + fp8 gather | `fused-sdma` + fp8 gather over LSA |
| at M=16384, against split-sdma/bf16 | **979.3 us against 1472.9, -33%** | **1192.1 us against 1592.5, -25%** |
| what dominates it | the overlap | the fp8 wire, then the GEMM |
| vs the model as it ships | 1419.5 us -> 979.3, **-31%** | see below |

The rows come from [DeepSeek-V4-Pro](#deepseek-v4-pro-blockscale-tp8) and
[DeepSeek-V4.1-Flash](#deepseek-v41-flash-mxfp8-tp4) below.

**On V4.1-Flash most of the win is not the fusing.** The GEMM is 178us against
1414us of communication, so hiding it entirely would be worth 11-15% and fusing
collects about half of that. The fp8 wire is worth -15.6% on its own and the
mxfp8 GEMM another -30.3% against the route SGLang would otherwise take. Reading
V4-Pro's conclusion across would set every threshold wrong.

The GEMM is also usable on its own, with no collective attached
(`Mxfp8GemmOp`, and `Mxfp8GemvOp` for decode's token counts). Against SGLang's
native mxfp8 linear across all twelve of V4.1-Flash's fp8 linear shapes, what
decides the outcome is the grid, `ceildiv(M,256) * (N/256)`
([the full study](#the-mxfp8-gemm-against-sglang-across-every-shape)):

| grid (workgroups) | median vs SGLang |
|---|---:|
| 1-32 | +246.7% |
| 33-64 | -0.7% |
| 65-128 | **-10.2%** |
| 129-256 | **-26.6%** |
| >256 | **-26.4%** |

End to end in a server ([End to end, in SGLang](#end-to-end-in-sglang)),
V4.1-Flash prefill throughput at batch sizes 4-16 is **+5.6% to +6.0%** on the
fp8 wire, **+2.2% to +2.5%** from the standalone GEMM with nothing fused, and
**+7.4% to +7.7%** with both enabled; V4-Pro is **-5.0% GPU busy** over a
profiled prefill. Per-layer wins are larger than end-to-end ones because `wo_b`
is about 12% of the profile, and the two SGLang-side results stack without
adding -- they split that layer by M rather than both working on it. One
`both`-enabled server out of nine hit an illegal memory access under sustained
load and has not reproduced; what has been ruled out is in that section.

### Pipelined reduce and gather (2026-11-26)

`pipe_groups=N` is opt-in and off by default. It runs the all-reduce's second half
behind the scatter, without the phases in between:
- **In the GEMM.** The epilogue posts every destination's chunks in chunk order. The last
  chunk of each of `N` groups carries a remote signal.
- **In one kernel after the GEMM** (`reduce_pipe`), for each group:
  1. wait for every peer's signal. The drain kernel is what re-rings a queue whose last
     doorbell was lost, so this wait does it instead: once the signals have stood still
     for 1 ms, block 0 rings this rank's own queues again, one peer's queue per kick;
  2. reduce those rows of the rank's slice;
  3. the block that completes the group posts the group's gather to every peer, on the
     same SDMA queue as the scatter.
- **After that kernel**, the usual end barrier.

What goes away:
- the drain kernel and its flag barrier;
- the exposed reduce;
- the link's idle time between the scatter's last byte and the gather's first.

**Settings.**

| | |
|---|---|
| `pipe_groups` | 2-4; 1 is refused, it pipelines nothing |
| Quantisation | an fp8 one; the BF16 GEMM has no pipe epilogue |
| Wire | BF16 on both legs |
| World size | Any. Its counters live in the gather's band counters: 4 group tickets, then one posted-chunk count per rank. Up to 4 ranks that is the default 8; above that a pipelined op widens them (12 at 8 ranks), and its window grows by those bytes. |

- **Per M.** Each M takes the largest group count ≤ `pipe_groups` that divides its chunks.
  An M whose plan cannot pipeline keeps the default schedule on the same instance: `wo_b`'s
  relaxed-row plans, chunk bands that do not divide, or a chunk count with no divisor from
  2 to `pipe_groups` (3, 5 or 7 chunks at `pipe_groups=2`; 1, 5 or 7 at any).
- **The window** is unchanged up to 4 ranks. Above that it grows by the extra counters' bytes,
  which `window_bytes_for` sizes.
- **The benchmark:** `bench_gemm_ar.py --pipe-groups N` (fused-sdma).

```python
op = GemmAllReduceOp(comm, n=5120, k=2048, m_max=16384, quant="mxfp8_raw", pipe_groups=2)
```

**Measured on DeepSeek-V4.1-Flash `wo_b`, TP4.**
- Shape: `[M, 5120]`, K=2048, `mxfp8_raw`, BF16 on both legs.
- Node: one MI355X node, 4 of its 8 GPUs.
- Timing: the harness case `gemm_ar_flash_prefill`'s op_harness, with 8 calls per graph, 21
  replays, 3 interleaved rounds with an A/A of the baseline, and the maximum over ranks.
- Baseline: the same op with `pipe_groups=0`.
- Without ROCm/mori#1083, the row is this op as merged. The prototype it was ported from
  (`gemm_ar_flash_prefill`'s fork) timed within 0.1 points of it in the same launches.
- With #1083 (SDMA packets back to back), the row is the prototype's: the same pipe code,
  with other kernel names and a relaxed poll on the submit lock.

| M | 2048 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|
| without #1083: baseline (µs) | 239.3 | 433.6 | 807.9 | 1541.8 |
| without #1083: `pipe_groups=2` | -3.01% | -2.61% | -2.25% | -2.27% |
| with #1083: baseline (µs) | 233.4 | 421.4 | 786.0 | 1519.8 |
| with #1083: `pipe_groups=2` | -2.02% | -2.19% | -1.99% | -2.17% |

`bench_gemm_ar.py --mode fused-sdma --quant mxfp8_raw --sdma-queues 1 -m 16384 -n 5120 -k 2048`,
which times one call per graph, agrees: 1547.4 µs with `--pipe-groups 0` and 1514.7 µs with
`--pipe-groups 2`.

The A/A noise was 0.02-0.10%. `pipe_groups=4` was worse than 2 at 4096-16384 (at 16384,
1517.8 against 1508.0). `pipe_groups=1` equals the baseline: it pipelines nothing, while it
still pays for the in-order posts and the remote signals. So the op refuses `pipe_groups=1`
and runs the default schedule at an M whose chunks would give one group.

**Measured on DeepSeek-V4-Pro `wo_b`, TP8 (2026-12-22).**
- Shape: `[M, 7168]`, K=2048, blockscale, BF16 on both legs, the default schedule.
- Node: one MI355X node, all 8 GPUs.
- Timing: one call per graph, 10 warmups, 51 replays with an event pair and a sync each, the
  median, the maximum over ranks; 3 rounds, each arm on its own op, the median of the rounds.
- Baseline: the same op with `pipe_groups=0`.

| M | 2048 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|
| baseline (µs) | 191.2 | 321.2 | 578.5 | 1101.8 |
| A/A | +2.4% | +0.4% | -0.5% | -0.1% |
| `pipe_groups=2` | -2.8% | -3.5% | -3.3% | -3.5% |
| `pipe_groups=4` | -3.4% | -0.3% | -2.6% | -2.5% |

Every output was bit-for-bit the baseline's on every rank: the pipe sums the peers in the
default reduce's order. `pipe_groups=0` with the wider counters alone, which moves the payload
by 0-256 bytes, was within 0.8% of the baseline.

At M=2048 the baseline is bimodal across op instances: 190.6-196.1 µs in the six baseline and
A/A runs, hence the A/A's +2.4%. Every pipelined run (184.3-187.6) was still faster than every
one of them. Two more rounds, where the baseline was not bimodal (190.7 µs both times, A/A
+0.0% and +0.4%), gave -3.8% and -3.3% at M=2048.

Two more savings were measured with the pipe and are not in the op:
- fewer scatter chunks at M=4096 and 8192;
- merging a destination's consecutive chunks into one put.

Both remove SDMA packets. Without #1083 they added about 1 point, at 2.5-3 µs of link time
per packet. With #1083 they added nothing (within ±0.15 points), because packets back to
back cost about 0.1 µs each.

The pipe's own two remote ATOMICs per link still cost a few µs.

Its CU-store alternatives lost on this shape:
- a reduce that stores the sum into every peer;
- a band-posted hybrid gather;
- CU stores for the scatter's tail.

Inside the operator the stores reach about 54 GB/s per link, against SDMA's 58.5.

### Follow-up experiments (2026-09-30)

The same two `wo_b` targets were evaluated on one MI355X node with isolated
prototype modules. The positive joint profile and relaxed-row FP8 scatter are now
available through the public op's opt-in settings above; defaults are unchanged.
All 27 experiment jobs and four strict finite-value rechecks passed their numerical/guard checks,
including post-graph output checks and mixed-M graph validations. Paired timings use 8 calls per graph and 21 replays:
3 alternating rounds, or 5 for the independent Pro tail confirmations and
macro-pipeline comparisons. No external GPU process was observed by the monitor.

| Direction | Target | Result |
|---|---|---|
| Joint padding/chunk selection | Pro TP8 | M=8200: original padding with `chunk_bands=2` measured **702.48 µs**, versus **707.30 µs** for align64/band1 and **728.82 µs** for the original policy |
| One-band short tails, independent confirmation | Pro TP8 | M=11264: **1074.35 → 819.42 µs** (−23.7%); M=13312: **1274.86 → 957.80 µs** (−24.9%). About **1.9% / 1.2%** faster than band2 in the same paired runs |
| FP8 scatter + reduced padding | Flash TP4 | Versus FP8 scatter with original padding, align64/band1 saved another **12.2% / 11.0%** at M=4200 and **4.5% / 2.3%** at M=8200, for BF16 / FP8 gather respectively |
| BF16 pull gather | Both, M=4096/16384 | No win over SDMA with 16/24/32/64/128 blocks; retain the existing gather path |
| Two macro partitions on two streams | Both, M=16384 | **10.1% slower** on Pro TP8 and **5.6% slower** on Flash TP4; serial splitting was already 8.5% / 4.0% slower |

The joint profile selects only among measured points, with a 2% margin
over baseline; this is not a general dispatch policy. Mixed-M, changed-input
and cached-graph checks passed with fixed window offsets, disjoint plan slots
and counter capacity 16 (the one-band Pro tails require 11/13 chunks).

The ragged FP8 prototype masks partial quantization tiles and transfers scales
with the same owner/chunk boundaries as the payload. Both actual communication
legs passed the existing wire checks. Rank-0 FP32-reference relL2 was about
2.62% with BF16 gather and 3.48% with both FP8 legs; every rank passed the gates.
This retains BF16 staging and does not implement register-direct quantization.

The pipeline result applies to the tested macro split with separate queue lanes
and joined streams; it does not evaluate receiver-ready reduction during one
monolithic GEMM launch. All timings exclude activation preparation and use equal
backing capacities with logical tail guards, as in the 2026-09-29 retest.

Public integration was checked separately on one MI355X node: 65 host checks and all
six TP8/TP4 public-op jobs passed, covering default/profile scheduling,
changed-input graph replay, guards, self-test and both FP8 communication legs.
The kernel timings above remain the prototype measurements; no new latency or
model-quality claim is added.

### Target operator update (2026-09-29)

Measured on one MI355X/gfx950 node, Torch 2.11 / ROCm 7.2.4 / FlyDSL 0.2.4,
using MORI `fd35a5ec79d8` and SGLang operator source `e29ebcd051`. The published
runs used GPU-process monitoring; the earlier run with background GPU work was
excluded. GEMV, model end-to-end and model-quality tests were not rerun.

The table summarizes the target operator results. Latencies are in µs;
negative Δ means faster. Prefill comparisons use prequantized operands and
8 calls per graph, 21 replays, 3 alternating rounds (5 for short tails).
They exclude activation quantization/padding, weight packing and compilation.

| Change | Target | Measured result |
|---|---|---|
| Short final chunk, `chunk_bands=2` | Pro TP8 `wo_b` | M=11264: **1074.44 → 835.64** (−22.2%); M=13312: **1273.25 → 969.71** (−23.8%) |
| Reduced padding, align64 | Flash TP4 `wo_b` | True M=4200: **533.56 → 460.27** (−13.7%); M=8200: **894.46 → 830.37** (−7.2%). Pro TP8 gains were only 0.6% / 2.9% |
| Workspace input/output alias | Both `wo_b` targets, M=16384 | Logical layout: **700.006 → 420.006 MiB/rank** (TP8), **520.006 → 280.006** (TP4); paired latency changed by −0.2% / −0.1% |
| FP8 scatter | Flash TP4 `wo_b`, M=16384 | **−21.1%** with BF16 gather, **−26.6%** with FP8/LSA gather; Pro TP8 was **3.0% / 2.5% slower** |
| Grouped reduce + quantize, 128/256/512 | Both `wo_b` targets, M=16384, FP8/LSA gather | Pro TP8 **4.2–4.3% slower**, Flash TP4 **2.4–2.5% slower**; retain separate phases |

Standalone MXFP8 linear GPU paths were also compared on Flash TP4 `wo_b` and
`wq_b`. At M=2048/4096/8192/16384, MORI auto was **25.4–32.2% / 28.7–40.9%**
faster than SGLang, respectively; M=64/256 remained slower. These cold timings
rotate 39 weight copies (390 MiB of FP8; SGLang also rotates its BF16 copy),
use 3 alternating rounds, and include GPU activation quantization and padding.
Python dispatch and graph construction are outside timed replay.

Short tails require matching completion counts. Reduced padding uses
`relaxed_rows=True`, positive `chunk_bands` and at least one full tile per rank.
These and workspace reuse remain low-level/harness options; public padding,
allocation and dispatch defaults are unchanged.

FP8 scatter is a lossy option: Flash TP4 relL2 against the FP32 reference was
**2.62%** with BF16 gather and **3.48%** with both FP8 legs. Independent reference,
repeated/changed-input and actual payload/scale checks passed. Existing
gather-only quality results do not validate FP8 scatter's model quality.

The feature harness uses equal backing capacities with guards beyond each
logical layout to avoid a multi-window registration failure in this runtime.
Separate fresh-process allocation checks measured **702 → 422 MiB/rank** for
TP8 and **522 → 282** for TP4. Those physical allocation deltas and the paired
latencies are separate measurements; full operator peaks and immediate physical
reclamation are not established.

These are operator microbenchmarks, not new model end-to-end speedups.

### The mxfp8 GEMM, on its own

CDNA4's `v_mfma_scale_f32_16x16x128_f8f6f4` takes e8m0 scales as instruction
operands, so a 32-wide ue8m0 GEMM needs no dequantisation arithmetic at all --
unlike `_BlockScaleK`'s promote/rescale chain, which exists precisely because a
128-wide block cannot be expressed that way. Two layout results came out of
making it fast, both about *addresses* rather than bytes.

**The scales must be K-block major.** Coalescing happens per quarter-wave, which
is exactly the sixteen lanes of one MFMA block group, and those sixteen want
sixteen consecutive rows of one K block. K-block major puts them at consecutive
addresses -- one access per instruction. The quantiser's own `[M, K/32]` row
major puts them `K/32` bytes apart:

| | K-block major | row major |
|---|---:|---:|
| `SQ_INSTS_VMEM` | 896,000 | 911,360 |
| `TCP_TOTAL_CACHE_ACCESSES` | 8,622,080 | **27,729,920** |
| GEMM, M=4096..16384 | — | **+50% to +67%** |

The same instruction count and 3.2x the cache accesses. Predicted +19,660,800
accesses (4 per instruction becoming 64), measured +19,107,840. Stripping the
byte-select arithmetic off the row-major path moved 117.4 -> 110.9us, so 41 of
the 47us is addresses. The data is 16 KB and fully L1-resident; the currency is
requests, not bytes.

**Four M tiles pack into one scale dword.** A lane's four A tiles differ only by
sixteen rows and share the K block, and `opsel_b` on the scaled MFMA is an
atom-time attribute naming which byte of the 32-bit scale operand to read. So
one load serves all four and the byte select is free:

| | unpacked | packed |
|---|---:|---:|
| `SQ_INSTS_VMEM` | 896,000 | **634,880** (-29.1%) |
| `SQ_INSTS_VALU` | 2,252,800 | 2,268,160 (+0.7%) |
| GEMM | — | **-5% to -7.5%** |

VALU flat is the check that matters: it confirms `opsel` really is free rather
than degrading to a shift and mask. CK does the same thing in
`preShuffleScaleBuffer_gfx950`; this packs all four M tiles rather than its
`MNXdlPack=2`, which fits opsel's two bits exactly and needs no cross-K-step
state, so the mainloop is untouched.

`preshuffle_a_scale` is that layout, and a quantiser can write it directly --
the permutation stays inside the 64 bytes one program already owns, so it is
address arithmetic rather than traffic, and measures slightly *faster* than the
stock kernel.

**At long K the scales are loaded one K step ahead.** At the same 256x256 tile
the mxfp8 GEMM measured 15-20% slower than ptpc, and none of that is the scaled
MFMA: with constant scales instead of loaded ones it runs at ptpc's speed (899
vs 905us at 16384x10240x8192). The cost is where the scale loads sit. They are
issued at the top of a K step, after the previous step's tile prefetches, and
the first MFMA waits for them with `s_waitcnt vmcnt(3)` -- which, because vmcnt
retires in issue order, also waits for those prefetches. Every step loses about
half a step of latency hiding. Issued one step earlier, the wait becomes
`vmcnt(17..20)` and stops blocking; loading them two steps earlier gains nothing
more.

It is not free at short K: six more VGPRs are live across a step, in a kernel
already at 256, and at K=2048 the 256x256 kernel spills 18 registers against
4 without it. At the K where it turns on the reverse holds -- at K=4096 and
8192 spills go from 6 (28 B of scratch) to 0. So `scale_prefetch` is on by
default only for `quant="mxfp8"` at `K >= SCALE_PREFETCH_MIN_K` (4096). GEMM only, 256x256, MI355X, FlyDSL 0.4.0,
CUDA-graph timed with B rotated past the LLC, median of two to three
interleaved rounds, relL2 1.66e-3 throughout:

| M x N x K | | off | on | |
|---|---|---:|---:|---:|
| 1024 x 5120 x 4096 | V4.1-Flash `wo_b`, TP2 | 49.6 | 44.4 | **-10.4%** |
| 4096 x 5120 x 4096 | V4.1-Flash `wo_b`, TP2 | 95.9 | 90.3 | **-5.8%** |
| 8192 x 5120 x 4096 | V4.1-Flash `wo_b`, TP2 | 151.5 | 146.8 | **-3.1%** |
| 16384 x 5120 x 4096 | V4.1-Flash `wo_b`, TP2 | 274.9 | 265.2 | **-3.5%** |
| 8192 x 7168 x 4096 | | 204.3 | 201.7 | -1.2% |
| 8192 x 5120 x 8192 | V4.1-Flash `wo_b`, TP1 | 281.5 | 271.4 | **-3.6%** |
| 16384 x 5120 x 8192 | V4.1-Flash `wo_b`, TP1 | 546.1 | 504.0 | **-7.7%** |
| 4096 x 10240 x 8192 | | 282.8 | 267.6 | **-5.4%** |
| 16384 x 10240 x 8192 | | 1099.5 | 989.2 | **-10.0%** |
| 2048 x 18432 x 16384 | | 590.1 | 527.7 | **-10.6%** |
| 8192 x 18432 x 16384 | | 1939.0 | 1835.8 | **-5.3%** |

Below 4096 it is shape-dependent rather than a win. Forced on, V4.1-Flash's
TP2 `wq_b` (16384 x 1280) is 0-5% slower from M=1024 to 8192 and level at
16384, and the 256x256 shapes at K = 512 and 1280-2048 measured 1-8% slower;
it was faster at K = 256, 640 and 1792 and on the 256x128 tile. 8192x7168x4096
is the one shape at the threshold that does not gain, and it is level hot
(+0.9%). `scale_prefetch=True/False` overrides the default.

This and `"mxfp8_raw"` below take the same `vmcnt` coupling apart two ways:
prefetch keeps the scales in global memory and issues their loads a step
earlier, `"mxfp8_raw"` moves them into LDS. They do not combine: a raw-mode
read one step ahead could cross into an LDS chunk not yet staged, so
`scale_prefetch=True` with `"mxfp8_raw"` is refused, and so is it with
`ptpc` or `blockscale`, which have no mxfp8 scales to prefetch.

Moving the scale loads also moved the wait that had been retiring `a_next1`.
The end-of-step `wait_barrier` was `2A + B` (A, B = A and B LDS steps), but
only `A + 2B` loads are issued after `a_next1`: equal at 256x256, one too many
on `Mxfp8GemmOp`'s 256x128 tile, where `a_next1`'s second load was covered
only by the wait for the next step's scales -- issued after it without the
prefetch, before it with. The wait is now `min(2A + B, A + 2B)`: `vmcnt(4)`
at 256x128, the same code at 256x256. It was never seen to corrupt (12,800
narrow-tile calls under a concurrent copy stream, all bit-identical); the
tests now compare prefetch on against off bitwise on both tiles.

**Row-major scales through LDS (`quant="mxfp8_raw"`) beat the packed and
unpacked layouts read from global without the prefetch, cold and at large M**
(the table below has where they do not; it was measured before the prefetch,
and raw has not been compared against packed-with-prefetch at K >= 4096). The packed
layout fixes the addresses but still reads from global once per K step, and that
costs in two ways the counters above do not show. The MFMA that consumes a scale
waits for it with `vmcnt`, which retires in issue order, so it also waits for
the tile prefetches issued before it: 63 `vmcnt` waits in the K=2048 kernel.
And the scale registers stay live across the step in a kernel already at 256
VGPRs, which spills 8 of them at K=512. `"mxfp8_raw"`, after aiter's
`ScaleRawLds`, has each wave copy its share of four K steps of scales into LDS
with `buffer_load ... lds`, double-buffered, and read them back with
`ds_read_u8`: 20 `vmcnt` waits, no spill at K=512. The row-major address problem
does not come back, because the copy moves 16 bytes of a row per lane and the
reads are LDS. GEMM only, MI355X, graph-timed, idle-gated, min of three passes
with the two alternating:

| M x N x K | tile | `mxfp8` cold | `mxfp8_raw` cold | | hot |
|---|---|---:|---:|---:|---:|
| 64 x 8192 x 1280 | 256x128 | 14.5 | 12.4 | -14.6% | +4.5% |
| 1024 x 8192 x 1280 | 256x128 | 19.6 | 17.8 | -9.2% | +0.1% |
| 64 x 5120 x 2048 | 256x128 | 18.8 | 16.7 | -11.4% | +6.0% |
| 1024 x 5120 x 2048 | 256x128 | 22.5 | 20.2 | -10.4% | -0.2% |
| 4096 x 5120 x 2048 | 256x256 | 51.6 | 48.5 | -5.9% | -5.8% |
| 16384 x 5120 x 2048 | 256x256 | 149.2 | 146.5 | -1.8% | -2.3% |
| 4096 x 7168 x 256 | 256x256 | 17.9 | 17.4 | -2.3% | -2.2% |
| 16384 x 7168 x 512 | 256x256 | 86.7 | 76.7 | -11.5% | -12.0% |
| 8192 x 7168 x 640 | 256x256 | 50.7 | 51.2 | +0.9% | +2.0% |
| 8192 x 7168 x 1280 | 256x256 | 78.6 | 77.0 | -2.1% | -2.5% |
| 4096 x 7168 x 2048 | 256x256 | 56.8 | 54.8 | -3.5% | -2.6% |
| 16384 x 7168 x 2048 | 256x256 | 209.1 | 201.7 | -3.5% | -2.9% |
| 32768 x 7168 x 1792 | 256x256 | 424.4 | 394.8 | -7.0% | -6.7% |
| 8192 x 7168 x 4096 | 256x256 | 194.2 | 191.8 | -1.2% | -0.8% |

Cold is the number a forward pass sees. The two places it loses are where the
staging is not amortised: K=640 is five K steps in two chunks, and hot at M=64
copies 256 rows of A scale for 64 real ones. It also takes any M, since there is
no packed group to pad to. `"mxfp8"` stays the default so that callers whose
quantiser writes the packed layout keep working; below K=4096 new callers
should take `"mxfp8_raw"`. At K >= 4096, where `"mxfp8"` prefetches its
scales, the two have not been compared.

**Against the alternatives**, bf16 in and bf16 out, the whole pipeline including
quantisation, M=16384:

| route | us |
|---|---:|
| bf16 (`fake_quant` + hipBLASLt bf16 GEMM) | 281.3 |
| SGLang's own mxfp8 (`tl.dot_scaled`) | 274.9 |
| **mori mxfp8** | **196.0** |

**-30.3%**, before any fusion. That is most of what the integration is worth,
and it is not the overlap.

> Those three came off a harness that predates `timing.py`: hot only, one call
> per graph. At M=16384 each route is 200-280us, so a 13.4us floor is ~5% on all
> three columns and the ratio is close to right -- `bench_gemm.py --scope linear`, on the
> fixed timer, puts the same comparison at -27%. The split between the two
> baseline routes is not reproducible from what is checked in; the mori-vs-best
> -baseline column is, and is the one to quote.

### The mxfp8 GEMM against SGLang, across every shape

The table above is two shapes and one kernel. This is every fp8 linear the
checkpoint has -- read off `layers.N.attn.*` and `layers.N.ffn.shared_experts.*`
and split by the parallelism each is declared with in SGLang's
`models/deepseek_v4.py`, at three TP degrees -- against **each of mori's tiles
separately**, rather than against whichever one its own dispatch picks. 120
points, `sweep.py gemm-full`, cold.

Baseline is `mxfp8_native_blockscaled_linear`, identical operands. Every cell is
the whole pipeline from bf16 with quantisation included, because that is what
the baseline does. Negative is mori faster.

> An earlier revision of these tables cooled only the fp8 weight. SGLang's route
> is `hipblaslt_bf16` on most of the large-M points and reads the *dequantised
> bf16* weight, which stayed pinned -- so the baseline was hot where mori was
> cold, and mori's margin was **understated** by up to 28 percentage points.
> `bench_gemm.py` now rotates every weight the chosen route may read, and the
> `gemv` and `dot_scaled` rows, which never read that tensor, are unchanged
> within a point either way.

**mori's GEMM on the 256x256 tile:**

| layer | N x K | M=64 | M=256 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
|---|---|---|---|---|---|---|---|---|
| `wq_b` (TP4) | 8192 x 1280 | +113% | +88% | +3% | **-28%** | **-30%** | **-32%** | **-43%** |
| `wo_b` (TP4) | 5120 x 2048 | +126% | +52% | **-5%** | **-34%** | **-26%** | **-31%** | **-27%** |
| `wq_a` (TP4) | 1280 x 5120 | +316% | +221% | +87% | +38% | +5% | **-19%** | **-15%** |
| `wkv` (TP4) | 512 x 5120 | +438% | +309% | +140% | +100% | +36% | +2% | **-21%** |
| `wqkv_a` (TP4) | 1792 x 5120 | +302% | +175% | +62% | +12% | **-16%** | **-28%** | **-24%** |
| `wo_a` (TP4) | 2048 x 4096 | +263% | +155% | +42% | +13% | **-41%** | **-25%** | **-22%** |
| `shared gate_up` (TP4) | 1152 x 5120 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `wq_b` (TP8) | 4096 x 1280 | +131% | +85% | +9% | **-14%** | **-22%** | **-25%** | **-27%** |
| `wo_b` (TP8) | 5120 x 1024 | +85% | +55% | **-8%** | **-28%** | **-23%** | **-26%** | **-26%** |
| `wo_a` (TP8) | 1024 x 4096 | +361% | +253% | +105% | +30% | +4% | **-39%** | **-31%** |
| `wq_b` (TP1) | 32768 x 1280 | +14% | **-22%** | **-34%** | **-34%** | **-31%** | **-23%** | **-17%** |
| `wo_b` (TP1) | 5120 x 8192 | +234% | +140% | +19% | **-19%** | **-25%** | **-31%** | **-21%** |

**mori's GEMM on the 256x128 tile:**

| layer | N x K | M=64 | M=256 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
|---|---|---|---|---|---|---|---|---|
| `wq_b` (TP4) | 8192 x 1280 | +85% | +77% | -1% | **-2%** | **-3%** | -1% | **-17%** |
| `wo_b` (TP4) | 5120 x 2048 | +91% | +41% | **-10%** | **-6%** | **-10%** | **-12%** | +0% |
| `wq_a` (TP4) | 1280 x 5120 | +243% | +178% | +60% | +20% | **-8%** | +11% | -1% |
| `wkv` (TP4) | 512 x 5120 | +349% | +256% | +111% | +75% | +20% | **-7%** | **-25%** |
| `wqkv_a` (TP4) | 1792 x 5120 | +238% | +141% | +41% | -2% | **-26%** | **-4%** | +1% |
| `wo_a` (TP4) | 2048 x 4096 | +201% | +123% | +25% | -0% | **-47%** | **-4%** | -1% |
| `shared gate_up` (TP4) | 1152 x 5120 | +243% | +185% | +71% | +30% | **-3%** | +12% | +1% |
| `wq_b` (TP8) | 4096 x 1280 | +93% | +70% | +3% | **-19%** | +4% | +2% | -1% |
| `wo_b` (TP8) | 5120 x 1024 | +58% | +49% | **-10%** | +2% | **-5%** | **-6%** | +2% |
| `wo_a` (TP8) | 1024 x 4096 | +282% | +207% | +87% | +20% | -1% | **-40%** | **-9%** |
| `wq_b` (TP1) | 32768 x 1280 | +0% | **-25%** | **-5%** | +2% | +8% | +33% | +47% |
| `wo_b` (TP1) | 5120 x 8192 | +175% | +102% | -0% | +15% | **-11%** | **-17%** | +19% |

#### Which tile, and where they cross

Comparing each tile against the *baseline* is the wrong way to read those two
tables -- it mixes in how fast the baseline happens to be on each shape.
Comparing them against **each other** is unambiguous, and the separation is
total: 110 points where both were measured, and not one on the wrong side of a
single threshold.

| wide-tile grid | points | 256 faster | 128 faster | mean 256/128 - 1 |
|---|---|---|---|---|
| 1-16 | 33 | 0 | 33 | +16.9% |
| 17-32 | 25 | 0 | 25 | +14.3% |
| 33-64 | 6 | 0 | 6 | +10.6% |
| 65-128 | 15 | 0 | 15 | +8.9% |
| 129-192 | 4 | 4 | 0 | -28.9% |
| >192 | 27 | 27 | 0 | -26.4% |

The narrow tile is worth a flat 9-17% below the crossover and costs 26-29% above
it, and the crossover is a step rather than a slope. `_WIDE_TILE_MIN_GRID = 140`
sits inside the gap; sweeping the threshold over this data gives **zero regret**
for anything in 129-192 and gets worse either side. This is the third data set
the constant has been re-derived on, including two with measurement bugs in
them, and it has not moved.

#### Which M is worth serving at all

Taking the better of the two tiles at each point:

| wide-tile grid | points | best mori vs baseline |
|---|---|---|
| 1-32 | 65 | +246.7% |
| 33-64 | 7 | -0.7% |
| 65-128 | 16 | -10.2% |
| 129-256 | 10 | -26.6% |
| >256 | 22 | -26.4% |

Scoring gate thresholds over the 77 points the gate actually decides -- M above
the GEMV's 32 tokens, and a shape `supports_gemm` accepts -- by the percentage
each gets wrong, losses served plus wins declined:

| gate | served and slower | wins forfeited | total |
|---|---|---|---|
| `grid >= 48` | 2.9% | 0.0% | **2.9%** |
| `grid >= 64` | 2.9% | 0.0% | **2.9%** |
| `grid >= 80` | 0.3% | 7.0% | 7.3% |
| `grid >= 128` | 0.3% | 60.7% | 60.9% |

**64, where an earlier revision of this said 80.** The move is the cold-baseline
fix: with SGLang measured as cold as mori, it is slower on the `hipblaslt_bf16`
rows, and mori starts winning at a smaller grid than it appeared to. 48 and 64
score identically because no measured point falls between them, so 64 is the
boundary of the evidence rather than a fitted optimum -- it is where the bin
below it ends.

A floor on M alone is a different matter and is wrong by an order of magnitude.
`M >= 1280`, read off `wq_b` and `wo_b`, served `wkv` at M=2048 for +100% and
`wq_a` for +38%.

#### `shared gate_up`, the one shape only the narrow tile can express

N=1152 is 4.5 tiles of 256 but nine of 128, so the wide tile cannot be built for
it at all and `supports_gemm` refuses the shape. Measured on the narrow tile
anyway, the answer is that it is not worth reaching: **+243% at M=64, +71% at
M=1024, +30% at M=2048, and never better than -3%** -- one point, at M=4096,
inside run-to-run noise. The GEMM's grid there is `ceildiv(M,256) * 4.5`, which
never leaves the starved region for any M a server produces. Relaxing
`supports_gemm` to accept it would buy nothing.

`bench_gemm.py` records this as `supported: false` rather than as a failure, so
a sweep over known-good shapes still exits zero and a real break is not buried
in ten expected declines.

The shared expert's *down* projection, `5120 x 576` at TP4, is absent from every
table above because **SGLang refuses it too** -- `native_route_supports` rejects
a K that is not a multiple of 128 -- so there is nothing to compare against and
no gate change on either side can reach it.

The routed experts are absent throughout for a different reason: they are fp4
(`expert_dtype` in the checkpoint's `quantization_config`), so they never take
an mxfp8 path at all.

#### The GEMV, and what its margin actually depends on

Against SGLang's own `mxfp8_gemv` on the **same fp8 bytes** -- no quantisation on
either side, which is the only form mori's is served in:

| layer | N x K | M=1 | M=8 | M=32 |
|---|---|---|---|---|
| `wq_b` (TP4) | 8192 x 1280 | **-4.7%** | **-2.7%** | **-4.9%** |
| `wo_b` (TP4) | 5120 x 2048 | **-7.6%** | **-6.0%** | **-7.8%** |
| `wo_b` (TP1) | 5120 x 8192 | **-5.3%** | **-5.9%** | **-6.5%** |
| `wo_b` (TP8) | 5120 x 1024 | **-4.3%** | +0.2% | +0.7% |
| `wq_a` (TP4) | 1280 x 5120 | -0.6% | -1.8% | +1.1% |
| `wkv` (TP4) | 512 x 5120 | -0.2% | -0.1% | +1.0% |
| `wqkv_a` (TP4) | 1792 x 5120 | +1.0% | -0.5% | +2.1% |
| `shared gate_up` (TP4) | 1152 x 5120 | -0.6% | -0.8% | +1.0% |
| `wq_b` (TP1) | 32768 x 1280 | +1.9% | +4.8% | +3.4% |
| `wq_b` (TP8) | 4096 x 1280 | -1.7% | +2.7% | **+13.8%** |
| `wo_a` (TP4) | 2048 x 4096 | +5.4% | **+11.7%** | **+16.1%** |
| `wo_a` (TP8) | 1024 x 4096 | +5.8% | **+13.8%** | **+16.1%** |

**The win is tuning, and it does not generalise.** `wq_b` and `wo_b` are the two
shapes `gemv.py`'s table was swept for, and they win at every M and every TP.
Everything else falls back to `_HEURISTIC`: six shapes land inside +-2%, which is
run-to-run noise, and **`wo_a` loses outright at both TP degrees, by 12-16% at
M=8 and above.** `wq_b` at TP8 joins it at M=32.

`wo_a` is the interesting one because it is not a tuning miss in the ordinary
sense -- it is the only shape here with N <= 2048 *and* K >= 4096, so the
heuristic's 4-wave 16x16 tile has both few N tiles to spread over and a long K to
walk. A shape that matters should be swept (`sweep.py gemv-tune`, 72 configs, about
two minutes a bucket) rather than assumed to inherit `wq_b`'s margin.

None of this reaches the deployed path: `wo_a` is applied through the model's own
batched absorb GEMM, not through the linear's quant method, so the hook never
sees it.

#### Why a bf16 activation is not simply worse

mori's GEMV takes fp8, so a bf16 caller pays a separate `mxfp8_e4m3_quantize`
launch. That pass is **1.9-2.2us on every shape**, near enough all of it launch,
since it moves at most 128 KB. It would follow that bf16 is always a loss --
SGLang's GEMV quantises inside the kernel and pays nothing.

It does not pay nothing. Subtracting SGLang's own fp8-in GEMV from its bf16 one
prices its in-kernel quantise, and that cost is not fixed at all (M=8):

| layer | N x K | SGLang's in-kernel quantise | mori's separate pass | bf16 pipeline |
|---|---|---|---|---|
| `wq_b` (TP4) | 8192 x 1280 | 0.31us | 1.97us | +32% |
| `wo_b` (TP4) | 5120 x 2048 | 0.36us | 1.99us | +25% |
| `wo_b` (TP8) | 5120 x 1024 | 0.44us | 1.90us | +35% |
| `wq_b` (TP8) | 4096 x 1280 | 0.83us | 1.94us | +27% |
| `wo_a` (TP8) | 1024 x 4096 | 1.99us | 2.00us | +10% |
| `wo_a` (TP4) | 2048 x 4096 | 2.01us | 2.09us | +10% |
| `wqkv_a` (TP4) | 1792 x 5120 | 2.51us | 2.07us | **-6%** |
| `wkv` (TP4) | 512 x 5120 | 2.64us | 2.09us | **-7%** |
| `wq_a` (TP4) | 1280 x 5120 | 2.65us | 2.02us | **-9%** |
| `shared gate_up` (TP4) | 1152 x 5120 | 2.66us | 2.06us | **-8%** |
| `wq_b` (TP1) | 32768 x 1280 | 4.70us | 2.10us | **-15%** |
| `wo_b` (TP1) | 5120 x 8192 | 5.31us | 2.17us | **-21%** |

The last column tracks the first two exactly: mori wins the bf16 pipeline at
every point where SGLang's in-kernel quantise costs more than one launch, and
loses at every point where it costs less. Nothing else is needed to explain it.

The reason SGLang's cost varies 17x is that **its fusion quantises the same
activation once per workgroup.** Each workgroup owns a different N tile and the
same tokens, so the work is redundant across the grid and grows with both N and
K; at `wq_b` TP1 (N=32768) it is 4.7us of the 15us kernel. mori's pass is run
once whatever the grid, which is why a separate launch can beat a free fusion.

**This is measured, not acted on.** The hook still declines every bf16 call
below 32 tokens, and that stays right for the layers it is enabled on -- `wq_b`
and `wo_b` are the four worst rows in the table. Turning it into a gate would
mean predicting SGLang's redundant quantise cost from the shape, and the
boundary is thin: `wo_a` TP4 sits at 2.01 against 2.09us, a 0.08us margin that
is inside run-to-run noise.

### DeepSeek-V4-Pro (blockscale, TP8)

`[M, 7168]` K=2048 on 8 ranks with `--chunked-prefill-size 16384`.
`--quant blockscale`, median of 11:

| M | `split-sdma` | `fused-sdma` | `fused-sdma` + fp8 gather |
|---|---:|---:|---:|
| 4096 | 398.1 us | 351.0 us | **329.5 us** |
| 8192 | 722.0 | 621.1 | **539.3** |
| 16384 | 1472.9 | 1148.8 | **979.3** |

Fusing is worth **-22%** at M=16384; the fp8 gather a further **-15%**. For
scale, the same layer as the model runs it today (a separate GEMM then an NCCL
all-reduce) measures **1419.5 us** at M=16384, and the GEMM alone is **369.4
us**.

**Where the time goes.** Per layer, captured in SGLang over one 20000-token
prefill -- the pipeline as the model drives it, not the standalone benchmark:

| phase | bf16 | fp8 / sdma | fp8 / lsa |
|---|---:|---:|---:|
| gemm | 441.9 us | 438.2 us | 441.3 us |
| drain | 180.2 | 170.9 | 204.8 |
| reduce | 41.7 | 42.5 | 43.1 |
| quantize | — | 11.8 | 11.9 |
| gather | 437.8 | 256.4 | 7.5 (barrier only) |
| dequantize | — | 61.0 | — |
| pull | — | — | 230.5 |
| **wo_b layer** | **1101.6** | **980.8** | **939.1** |
| | | -11.0% | **-14.7%** |

Two things to read out of the bf16 column. **`gather` is the bottleneck**, not
`drain`: it moves 196 MiB at 470 GB/s, which is 7 xGMI links flat out, so
halving its bytes halves its time. And **`drain`'s apparent 1140 GB/s is not a
bandwidth** -- seven links cannot do that. It is the tell that the scatter's
pushes already went out from the GEMM epilogue and the drain is only waiting for
the tail, which is why the scatter leg has far less to give than its byte count
suggests, and why it is still bf16.

**What fp8 costs, numerically.** relL2 against an fp32 host reference goes from
**2.35e-3** (bf16 wire, bitwise exact through the collective) to **2.49e-2**.
That is a floor, not a tuning problem -- e4m3 carries 3 mantissa bits, and scale
granularity barely moves it, measured in torch on a `[2048, 7168]` standard
normal payload:

| scale granularity | relL2 | scale bytes |
|---|---:|---:|
| per row (7168) | 2.646e-2 | 0.06% |
| per 512 | 2.631e-2 | 0.78% |
| per 256 | 2.609e-2 | 1.56% |
| per 128 | 2.572e-2 | 3.12% |
| per 32 | 2.399e-2 | 12.5% |

**200x the scale bytes buys 9%.** Per-row is therefore the right choice, and
~2.5e-2 is what fp8 costs.

**Whether that matters is a model-level question**, so it was measured in SGLang
on V4-Pro at TP8, with `SGLANG_DEBUG_FUSED_WO_B_AR=1` logging relL2 per layer
call during the very requests being scored. At the layer, against the unfused
path, 488 calls:

| wire | min | median | max |
|---|---:|---:|---:|
| bf16 | 3.706e-3 | — | 4.046e-3 |
| fp8 / sdma | 1.435e-2 | **2.505e-2** | 2.654e-2 |
| fp8 / lsa | 2.153e-2 | **2.496e-2** | 2.683e-2 |

At the model output it is not detectable. Scoring 10941 tokens of real source
text in a single prefill (mean logprob; lower is a worse model):

| run | mean logprob | ppl |
|---|---:|---:|
| bf16 | -1.184169 | 3.2680 |
| bf16, rerun | -1.182018 | 3.2609 |
| bf16, again | -1.180106 | 3.2547 |
| **fp8** | **-1.183895** | **3.2671** |
| fp8, with debug | -1.183358 | 3.2653 |

fp8 lands **inside the bf16 run-to-run band**. Paired per token against the same
bf16 run:

| pair | mean d | sd d | max abs d |
|---|---:|---:|---:|
| CONTROL bf16 rerun | +0.002151 | 0.229 | 3.42 |
| CONTROL bf16 again | +0.004063 | 0.230 | 4.05 |
| **TEST fp8** | **+0.000274** | **0.219** | **2.93** |

On every statistic, fp8 is closer to bf16 than bf16 is to itself. That band is
wide because **this model is already strongly non-deterministic**: two bf16 runs
disagree on ~48% of tokens by more than 0.01 logprob, and greedy decode diverges
within 10-20 tokens -- likely the MoE stage-2 epilogue, which accumulates with
`atomic_fadd`. So greedy token agreement is useless here; the bf16-vs-bf16
control is as divergent as bf16-vs-fp8 (35.9% / 15.6% against 28.1% / 23.4% at
~12k / ~24k tokens). Needle-in-a-haystack at 15140 tokens is 24/24 on both
wires -- saturated, so it bounds gross damage without resolving anything finer.

**What this does and does not say.** It says fp8 causes no gross degradation and
no measurable shift in next-token distribution on one scoring task. It does not
say quality is unaffected on long-chain reasoning, code or maths -- that needs a
task benchmark, which has not been run. Short prompts and decode never reach
this path at all (it engages only at M >= 4096), so only long-prefill workloads
are affected.

### DeepSeek-V4.1-Flash (mxfp8, TP4)

`[M, 5120]` K=2048 on 4 ranks. **The conclusion is not V4-Pro's.** There, fusing
is the whole story. Here the overlap is the *smallest* of three effects, and
reading the V4-Pro numbers across would set every threshold wrong.

**What fusing is worth**, `sweep.py fused` and `sweep.py fused-fp8`, max over
ranks:

| M | wire | `gemm-only` | `split-sdma` | `fused-sdma` | gain | ceiling |
|---|---|---:|---:|---:|---:|---:|
| 4096 | bf16 | 65.6 | 443.6 | 437.3 | +1.4% | 14.8% |
| 8192 | bf16 | 105.0 | 827.3 | 801.8 | +3.1% | 12.7% |
| 16384 | bf16 | 180.2 | 1593.5 | 1500.7 | +5.8% | 11.3% |
| 4096 | fp8 | 65.8 | 364.8 | 358.8 | +1.7% | 18.0% |
| 8192 | fp8 | 102.9 | 669.7 | 643.1 | +4.0% | 15.4% |
| 16384 | fp8 | 176.3 | 1309.2 | 1195.1 | +8.7% | 13.5% |

The fp8 rows at 4096 and 8192 are new; the rest reproduce an earlier run of the
same matrix to within 2.5% on every cell, with the gains and ceilings identical
to a tenth of a point.

> **The bf16 `fused-sdma` cell at 16384 does not reproduce on today's main: it
> measures 1548.2 µs, not 1500.7** (re-measured 2026-11-27).
>
> - **Setup:** ROCm 10.0.0, FlyDSL 0.4.2, 4 of 8 MI355X, 3 interleaved rounds.
> - **Command:** the sweep's own point, `bench_gemm_ar.py --mode fused-sdma --quant mxfp8
>   -m 16384 -n 5120 -k 2048`, with the bench's default of 8 SDMA queues.
>
> | Variant | µs |
> |---|---:|
> | the bench, as recorded (`mxfp8`, 8 queues) | 1548.2 |
> | the bench, `mxfp8`, 1 queue | 1548.0 |
> | the bench, `mxfp8_raw`, 8 queues | 1547.4 |
> | the bench, `mxfp8_raw`, 1 queue | 1547.8 |
> | the op at 8 calls per graph, 1 queue | 1542.7 |
> | the op at 8 calls per graph, 8 queues | 1542.9 |
>
> Neither the queue count nor the scale layout moves it by more than 0.05%. The
> [phase breakdown of 2026-09-30](#operator-phase-breakdown-2026-09-30) below already
> measured 1549.6 µs, so the difference arose between 2026-09-21 and 09-30, from the code
> or the software stack (then ROCm 7.2, FlyDSL 0.4.0). Which of the two is not
> established. Compare against today's numbers, not this cell. The other bf16 cells were
> not re-measured with the bench.

**The fp8 wire and the fusion are close to independent, and the wire is the
bigger of the two.** At M=16384 it is worth -17.8% on the split path on its own,
before anything is fused. It then *raises* what fusing is worth -- +5.8% to
+8.7% -- because shortening the collective makes the GEMM a larger share of the
layer, which is the same effect the ceiling column reports (11.3% -> 13.5%).
Together: **1195.1us against 1593.5 for split over the bf16 wire, -25.0%.**

The **ceiling** column is `gemm/split`: what fusing would be worth if it hid the
GEMM entirely. It is 11-18%, because the GEMM is ~180us against 1130-1410us of
communication -- between 1:6 and 1:8. Fusing collects about half of the ceiling.
Making the GEMM faster moved this number the wrong way, which is why V4-Pro's
+21% does not transfer.

**`fused-lsa` is negative everywhere**, on both TP splits, every M and both
wires: re-measured at TP4 it is 5.3-8.0% worse than `split-sdma` across the six
cells above. `split-lsa` is fine (427.0 against sdma's 443.6 at M=4096), so it
is the fusing that hurts, not the transport: direct-LSA moves the bytes with the
GEMM's own waves, and when the GEMM is 11% of the layer, spending its issue
slots on the transfer is a bad trade. Use `fused-sdma`. `chunks` wants more of
them as M grows (M=16384: c=1 1634.4 -> c=8 1503.6, -8%); lsa is flat and
marginally prefers c=1, and the existing default picks the winner at every point
measured.

**`split-lsa` has no fp8 leg, and asking for one used to be silent.**
`build_lsa_ar` takes no `gather_dtype` at all -- the LSA 2-stage all-reduce moves
bf16 and that is the whole of it. `--mode split-lsa --gather-dtype fp8` therefore
ran a bf16 collective and reported it under the fp8 label: same time as the bf16
wire to within 0.2%, and a relL2 at the bf16 quantisation floor rather than
fp8's. The validation gate is two-sided precisely for this -- its lower bound of
5e-3 exists to assert the fp8 wire was *taken*, not just requested -- so it
caught it, but only after paying for the run. `bench_gemm_ar.py` now refuses the
combination where it is asked for.

**Picking the fp8 gather's transport.** The fp8 leg is worth more than the
fusing here, so its own knobs matter. Three are real; two that look like knobs
are not -- `--gather-bands` and `--fuse-reduce-push` are read only by
`sdma_reduce_push`, which rejects `fp8_gather` outright. The historical table
below keeps BF16 scatter; the newer FP8 scatter prototype is measured separately
in the [target update](#target-operator-update-2026-09-29). TP4, M=16384, all 24
historical runs validated and all at relL2 2.31e-02 -- these knobs move time,
not numbers:

| | gather=sdma, fq off | fq on | **gather=lsa, fq off** | fq on |
|---|---:|---:|---:|---:|
| `fused-sdma` | 1222.5 | 1244.1 | **1192.1** | 1209.9 |
| `fused-lsa` | 1412.1 | 1433.0 | 1375.6 | 1398.7 |
| `split-sdma` | 1342.1 | 1358.9 | 1310.3 | 1326.8 |

Every cell says the same two things, at M=4096 as well. **Pull the gather**:
2.4-2.6% faster than pushing at M=16384, 3.6% at M=4096, in all three modes.
**Do not fuse the quantise**: 1.1-2.3% everywhere, +17.8us on the winning
combination. Note this is the opposite of the scatter leg, where `fused-lsa`
loses -- not a contradiction: the scatter runs *inside* the GEMM and competes
with the MFMA for issue slots, the gather runs after it.

Best: `fused-sdma` + `gather_dtype=fp8` + `gather_transport=lsa` +
`--no-fuse-quantize`. **1192.1us against 1592.5 for split/bf16, -25.1%**, of
which the fp8 wire alone is -15.6% (it needs no fusing) and fusing on top of it
a further -8.8%.

**Against what the model runs today.** The numbers above compare mori against
mori. The threshold question needs the path being replaced:
`mxfp8_native_blockscaled_linear` followed by an all-reduce, where
`native_route_plan` picks `dot_scaled` below M=8192 and `hipblaslt_bf16` above
it. One M per process, two runs:

| M | m_pad | fill | today | bf16 wire | fp8 wire |
|---|---:|---:|---:|---:|---:|
| 1024 | 1024 | 1.000 | 164.6 us | +16.4% | +10.3% |
| 2048 | 2048 | 1.000 | 283.3 | +1.8% | -8.8% |
| 4096 | 4096 | 1.000 | 482.8 | -0.9% | -15.4% |
| 4200 | 5120 | 0.820 | 506.1 | +17.0% | -2.3% |
| 4700 | 5120 | 0.918 | 548.3 | +8.4% | -9.3% |
| 5120 | 5120 | 1.000 | 601.5 | -5.8% | -20.7% |
| 7200 | 8192 | 0.879 | 1051.2 | -17.6% | -32.7% |
| 8192 | 8192 | 1.000 | 1042.5 | -19.4% | -34.1% |
| 8200 | 9216 | 0.890 | 1185.1 | -20.8% | -35.7% |
| 9200 | 9216 | 0.998 | 1157.5 | -19.2% | -34.2% |
| 13000 | 13312 | 0.977 | 1547.8 | -8.5% | -25.3% |
| 16384 | 16384 | 1.000 | 1851.3 | -16.2% | -32.9% |

Two things this settles that a coarser sweep would not. **The baseline is not
monotonic** -- it retunes per M bucket and swings ~20% between them (M=8200
costs 943us where M=8800 costs 1133), so a threshold has to be read off the
whole curve, not interpolated between two points. And **one `m_pad` is not one
answer**: the fused cost is fixed by the padded size while the baseline follows
the true M, so m_pad 5120 wins at fill 1.000 and loses at 0.918 and 0.820. No
fill threshold separates those from the *winning* low-fill points above (0.879
at m_pad 8192 wins -17.6%), which is why the floors in SGLang's
`mori_gemm_ar.py` are 8192 (bf16) and 2048 (fp8) rather than a single number
plus a fill guard.

> These numbers are only meaningful because `PinnedLaunch` exists -- see
> [Measurement traps](#measurement-traps).

#### Operator phase breakdown (2026-09-30)

Flash TP4 `wo_b`, **M=16384, N=5120, K=2048, MXFP8**, on one MI355X node using
Mori `f3bff0ae`. These are fresh operator measurements; the earlier Pro TP8
SGLang phase table describes a different workload. All configurations use
256x256 GEMM tiles, one SDMA queue per peer where applicable, eight fused
scatter chunks, and separate reduce/quantize.

BF16 gather in every column; only the last column uses FP8 scatter:

| Phase (µs) | split-LSA | split-SDMA | fused-SDMA | fused-SDMA, FP8 scatter |
|---|---:|---:|---:|---:|
| GEMM / GEMM+scatter | 184.0 | 149.9 | 202.2 | 257.1 |
| Scatter / drain | — | 728.0 | 587.3 | 211.4 |
| Reduce | — | 32.4 | 32.5 | 22.4 |
| SDMA gather | — | 727.8 | 727.7 | 728.6 |
| LSA AR (single kernel) | 1501.1 | — | — | — |
| Whole call, tracing off | **1686.4** | **1638.8** | **1549.6** | **1219.7** |

FP8 gather in every column below. `split` means split-SDMA, `fused` means
fused-SDMA; `/ SDMA` or `/ LSA` identifies the **gather** transport. Scatter
is BF16 except in the last column:

| Phase (µs) | split / SDMA | split / LSA | fused / SDMA | fused / LSA | fused, both FP8 / LSA |
|---|---:|---:|---:|---:|---:|
| GEMM / GEMM+scatter | 184.5 | 182.0 | 229.9 | 228.3 | 268.3 |
| Scatter / drain | 729.4 | 728.9 | 563.8 | 566.1 | 204.0 |
| Reduce | 32.9 | 32.2 | 33.6 | 32.4 | 22.3 |
| Quantize gather | 16.4 | 15.9 | 15.8 | 15.8 | 15.8 |
| SDMA gather | 373.6 | — | 373.5 | — | — |
| Gather barrier | — | 5.8 | — | 5.5 | 5.7 |
| Dequantize gather | 40.2 | — | 39.8 | — | — |
| LSA pull + dequantize | — | 388.0 | — | 386.4 | 385.2 |
| Whole call, tracing off | **1376.6** | **1353.4** | **1257.0** | **1234.9** | **901.4** |

The changes can be attributed as follows:

- BF16 split-SDMA → fused-SDMA: the GEMM grows by **52.3 µs**,
  while scatter/drain shrinks by **140.7 µs**. The combined
  GEMM+scatter prefix saves **88.4 µs**; reduce/gather are
  essentially unchanged. The whole call saves **89.2 µs**.
- Fused BF16 → FP8/LSA gather: gather including conversion and its barrier
  changes from **727.7 to 407.7 µs**, saving
  **319.9 µs**. The whole call saves **314.7 µs**.
- On top of FP8/LSA gather, FP8 scatter adds **40.0 µs** to the
  GEMM/epilogue, saves **362.2 µs** of drain and **10.1 µs**
  of reduce. The whole call saves another **333.5 µs**.

`—` means no separate kernel. Split-LSA performs its reduction and gather in
one `ar_2stage` kernel. Fused GEMM includes scatter submission and any scatter
quantization; drain is only the remaining transfer wait and synchronization.
GEMM times are measured inside each complete pipeline, whose preceding work
and cache state differ; a standalone GEMM time cannot be substituted here.

Phase entries are rocprofv3 kernel-duration means: each round uses all phases
from the same rank (selected by the largest median trace-on whole-call time),
then averages three rounds. Whole-call times are independently measured with
tracing off: 8 calls/graph, 21 replays/round, median of three rank-max rounds.
The two aggregations need not sum exactly. Trace-on total perturbation was
at most **0.12%** across these configurations.

All nine configurations passed independent FP32-reference, changed-input,
graph-replay and guard checks; FP8 scatter also passed the actual-wire checks.
Both FP8 legs give about **3.48% relL2**; model quality was not tested.

### Kimi-K3 (blockscale, TP8 and TP4)

A third model, and the first one here whose fused layer is an MLP `down_proj`
rather than attention's `wo_b`. K3's text config is hidden 7168, dense
intermediate 33792, `moe_intermediate` 3072 with 2 shared experts, and
`first_k_dense_replace=1` -- so of 93 layers exactly one is dense and 92 are
MoE. `down_proj` is `RowParallelLinear(intermediate, hidden)`, which puts
**N = 7168** and **K/rank = intermediate / TP** in front of this op:

| layer | count | TP8 K/rank | TP4 K/rank |
|---|---:|---:|---:|
| dense MLP `down_proj` | 1 | 4224 | 8448 |
| shared experts `down_proj` | 92 | 768 | 1536 |

All of them are expressible: 7168 is 28x256 and every K is a multiple of 128.
That is not automatic -- `gemm_ag`'s K3 shapes (the *input* projections, N=6288
and 3648) are not multiples of 128 and cannot be expressed at all. The
difference is which side of the layer the collective is on: `down_proj`'s N is
the hidden size, which is aligned by construction.

**The shared-expert row is the one that matters**, since it is 92 of the 93
layers, and it is also the hardest case: K/rank 768 at TP8 is a third of
DSV4.1-Flash's 2048, so there is correspondingly less GEMM to hide the
collective behind.

8x MI355X, `--quant blockscale`, N=7168, bf16 wire on both legs and every
opt-in path off, so this isolates fusing from everything else. Three
alternating repetitions per arm, min of per-arm medians; within-arm spread was
0.54% median and 3.49% worst. Negative is fused faster.

| layer | K/rank | M=1024 | 2048 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|---:|---:|
| TP8 shared | 768 | +2.7% | -0.5% | -3.5% | -5.1% | **-9.7%** |
| TP8 dense | 4224 | +2.4% | -6.8% | -11.0% | -11.6% | **-21.4%** |
| TP4 shared | 1536 | +4.0% | -1.4% | -5.7% | -7.7% | **-10.4%** |
| TP4 dense | 8448 | +2.0% | -10.5% | -16.8% | -22.6% | **-21.6%** |

The crossover is at M ~ 2048 and more K wins more, both as expected. All 120
runs validated at relL2 2.35e-3.

#### Below the crossover there is nothing to chunk

Fusing loses 2-4% at M=1024, and `--chunk-bands` does not rescue it. The
`chunks` each run reports says why: at M=1024 on TP8 a peer's slice is
`1024/8 = 128` rows, exactly one `BLOCK_M=128` band, so the finest setting
already produces one chunk. One chunk is one push after the GEMM, which is the
split path with extra bookkeeping.

| layer | M | split | fused | fused `--chunk-bands 1` | chunks |
|---|---:|---:|---:|---:|---|
| TP8 shared | 1024 | 120.1 | +2.6% | +2.9% | 1 -> 1 |
| TP8 shared | 2048 | 197.8 | -0.0% | -0.3% | 2 -> 2 |
| TP8 dense | 1024 | 157.0 | +2.9% | +1.6% | 1 -> 1 |
| TP8 dense | 2048 | 270.9 | -6.6% | -6.6% | 2 -> 2 |
| TP4 shared | 1024 | 187.0 | +3.3% | +2.7% | 2 -> 2 |
| TP4 dense | 2048 | 480.3 | -10.6% | -10.6% | 4 -> 4 |

`chunk_bands` is bands *per push*, so a smaller value means more chunks. A
first pass used 2 and made M=2048 worse: a peer's slice there is two bands, so
two bands per push collapses it to a single chunk and removes the overlap
(`chunks` went 2 -> 1, and the arm measured +5.5%). The short-tail option is
for shapes whose *default* chunking leaves a ragged tail, not for shapes that
are too small to chunk.

#### An fp8 gather is worth more here than the fusing

`--gather-dtype fp8 --gather-transport lsa`, against the same fused kernel with
a bf16 wire, at the M where fusing already wins:

| layer | M | bf16 | fp8/lsa | vs bf16 | vs split |
|---|---:|---:|---:|---:|---:|
| TP8 shared | 8192 | 607.1 | 497.8 | **-18.0%** | -22.5% |
| TP8 shared | 16384 | 1148.4 | 932.1 | **-18.8%** | -26.7% |
| TP8 dense | 8192 | 784.4 | 677.6 | -13.6% | -23.8% |
| TP8 dense | 16384 | 1493.7 | 1329.9 | -11.0% | -29.9% |
| TP4 shared | 8192 | 1106.3 | 883.8 | **-20.1%** | -26.3% |
| TP4 shared | 16384 | 2160.7 | 1713.0 | **-20.7%** | -29.0% |
| TP4 dense | 8192 | 1389.9 | 1219.5 | -12.3% | -32.1% |
| TP4 dense | 16384 | 2904.7 | 2406.5 | -17.2% | -35.1% |

The two stack in the convenient direction: the shared-expert rows gain least
from fusing and most from the fp8 wire, and they are 92 of the 93 layers.
Together they are -26.7% against the split baseline at TP8 and -29.0% at TP4.

This leg is lossy. relL2 goes from 2.35e-3 to 2.3-2.5e-2, an order of
magnitude, and no model-quality result backs it at these shapes.

> Three of the 120 runs in the second sweep were discarded, not averaged in:
> they measured 70-240x the rest with all eight ranks slow together, and they
> were the first runs after a `pkill -9` of an earlier sweep, which does not
> let the SDMA queues be reclaimed -- see the 20-second rule in
> [Benchmarks and tests](#benchmarks-and-tests). The remaining 117 were clean,
> at 0.69% median within-arm spread.

These are operator microbenchmarks against this op's own split path, which is
the comparison that isolates fusing. They are not an end-to-end claim, and the
baseline a framework would replace is its own collective (RCCL or AITER
QuickReduce), not this one.

### End to end, in SGLang

Prefill throughput, tok/s, `bench_one_batch_server`, TP4 on V4.1-Flash, one
server per variant with GSM8K in front of it.

**The fused wo_b**, three servers:

| bs | base | bf16 wire | | fp8 wire | |
|---|---:|---:|---:|---:|---:|
| 1 | 28148 | 28469 | +1.1% | 29107 | **+3.4%** |
| 4 | 34386 | 35356 | +2.8% | 36442 | **+6.0%** |
| 8 | 35153 | 35920 | +2.2% | 37217 | **+5.9%** |
| 16 | 35423 | 36084 | +1.9% | 37416 | **+5.6%** |

GSM8K 0.917 / 0.912 / 0.918, all three inside each other's noise, so the fp8
leg's relL2 2.3e-2 is below what 1319 questions resolve. That is not what the
gate is for: it catches a collective that moved nothing, which scores near zero
while still answering fluently.

**The two wires do not fuse at the same batch size, and an earlier revision of
this section had that wrong.** It called bs=1 a built-in control on the grounds
that M=4096 is below both floors -- but the floors are 8192 for bf16 and *2048*
for fp8. The shape log settles it: the bf16 wire's smallest served M is 7734,
the fp8 wire's is 1792. So bs=1 is a control for the bf16 column only, and the
fp8 column's +3.4% there is a real win rather than drift.

**The GEMM on its own**, a separate pair of servers with
`SGLANG_OPT_MORI_MXFP8_GEMM=1` and nothing fused:

| bs | base | mori GEMM | |
|---|---:|---:|---:|
| 1 | 28598 | 29313 | +2.5% |
| 4 | 34269 | 35047 | +2.3% |
| 8 | 35086 | 35865 | +2.2% |
| 16 | 35412 | 36232 | +2.3% |

GSM8K 0.920 / 0.928. Its shape log shows `wq_b`, `wo_b` and `wqkv_a` served and
`shared gate_up` declined, which is what the tables above predict.

**Both at once**, which is a fourth configuration rather than the sum of the
other two. Against the same session's base:

| bs | base | fp8 wire only | both | vs base | vs fp8 only |
|---|---:|---:|---:|---:|---:|
| 1 | 28148 | 29107 | 29504 | +4.8% | +1.4% |
| 4 | 34386 | 36442 | 37023 | **+7.7%** | +1.6% |
| 8 | 35153 | 37217 | 37870 | **+7.7%** | +1.8% |
| 16 | 35423 | 37416 | 38058 | **+7.4%** | +1.7% |

GSM8K 0.918.

**They stack, but they do not add.** The fp8 wire alone is +6.0% and the
standalone GEMM alone is +2.3%; together they are +7.7%, not +8.3%. At `wo_b`
the model calls `fused_wo_b` first and the linear only ever sees what it
declines, so the two divide that layer by M rather than both working on it.
What the GEMM adds on top is `wq_b` and `wqkv_a` -- column-parallel, no
collective to fuse with, so fusing could never have reached them.

> **One server out of nine hit an illegal memory access, and it has not
> reproduced.** It was a `both`-enabled run: it served GSM8K for 13 minutes at
> ~250 concurrent requests and then four ranks failed together with
> `hipErrorIllegalAddress`. Re-running the same variant with the same
> configuration completed cleanly -- 0.918, no faults -- and the numbers above
> are from that second run.
>
> **It is not established that the combination caused it**, and the evidence is
> thin in both directions: the combination is the only configuration that has
> ever shown it, and it has shown it once. What was ruled out, so it is not
> re-walked: the two paths do not share a FlyDSL `JitFunction` or `CallState`
> (two identical compiles return distinct objects); 30 rounds of interleaving
> the two paths on four ranks is clean; so is 40 rounds of driving one layer
> across the fusing threshold; `PinnedLaunch` (on FlyDSL 0.4) survives being
> pinned inside a CUDA graph and reused eagerly, replaying bit-identical to a fresh call; and
> memory is not it -- the two servers' pools are byte-identical and 31.7 GB was
> free at the fault. The standalone GEMM also served the same M distribution in
> the run that did not fault as in the one that did.
>
> `hipErrorIllegalAddress` is reported asynchronously, so the traceback points
> at the scheduler's next synchronisation rather than the faulting kernel.
> Pinning it down needs `AMD_SERIALIZE_KERNEL=3`, which is only worth spending
> on a repro that reproduces -- and serialising changes the timing a race
> depends on. Left open, to be re-tested under longer stress.

The decode column is not reported as evidence. `wo_b` never fuses at decode's M,
so the three variants should be identical, and they scatter -8.6% to +14.1% --
that is DSPARK's acceptance rate, not this change.

On V4-Pro, the same comparison as GPU busy time over one profiled prefill:

| | GPU busy | wall | vs unfused |
|---|---:|---:|---:|
| unfused (GEMM + NCCL) | 1096.0 ms | 1.1969 s | — |
| fused, bf16 wire | 1070.3 | 1.1728 | -2.3% |
| fused, fp8 / sdma | 1052.1 | 1.1455 | -4.0% |
| **fused, fp8 / lsa** | **1041.2** | **1.1385** | **-5.0%** |

An earlier capture of the same four read 1101.9 / 1077.2 / 1050.4 / 1048.2, so
this reproduces to about half a percent. The layer-level win is larger than the
end-to-end one because `wo_b` is about 12% of the profile.

#### Reproducing the end-to-end numbers

The SGLang numbers need the integration branch and a mori built with
`BUILD_CCO_SDMA=ON` on `PYTHONPATH`.

```bash
export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
export PYTHONPATH=/path/to/mori-with-sdma
export SGLANG_OPT_FUSED_WO_B_AR=1
export SGLANG_OPT_FUSED_WO_B_AR_FP8_GATHER=1     # optional, the fp8 wire
export SGLANG_OPT_MORI_MXFP8_GEMM=1              # optional, the GEMM alone
export SGLANG_DEBUG_FUSED_WO_B_AR=1              # optional, logs per-layer relL2

sglang serve --model-path <DeepSeek-V4-Pro> --tp 8 \
  --attention-backend dsv4 --page-size 256 --chunked-prefill-size 16384 \
  --mem-fraction-static 0.88 --kv-cache-dtype fp8_e4m3 \
  --enforce-shared-experts-fusion
```

V4.1-Flash is the verified MI350X low-latency cell plus mori's variables, at
TP4. `AITER_BF16_FP8_MOE_BOUND=0` is load-bearing and is *not* part of the
published cell: the checkpoint has `swiglu_limit=10.0`, so its MoE takes AITER's
clamped-SwiGLU INTERLEAVE path, where no `ck_moe_stage1` kernel exists for
(bf16 activation x fp4 weight) -- every M below the default bound of 256, which
is every decode step, raises "Unsupported kernel config for moe heuristic
dispatch".

```bash
export SGLANG_USE_AITER=1 SGLANG_MOE_PADDING=1
export AITER_FLYDSL_FORCE_REDUCE=1 ROCM_QUICK_REDUCE_QUANTIZATION=NONE
export AITER_BF16_FP8_MOE_BOUND=0

sglang serve --model-path <DeepSeek-V4.1-Flash> --tp 4 --ep-size 4 \
  --disable-radix-cache --mem-fraction-static 0.78 \
  --chunked-prefill-size 16384 \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 \
  --cuda-graph-max-bs 64 --cuda-graph-backend-prefill breakable \
  --cuda-graph-max-bs-prefill 4096
```

`--chunked-prefill-size` has to be at least the wire's floor or no prefill chunk
ever reaches it and the fused variants quietly measure the base path.

`--mem-fraction-static` has to leave room for the symmetric window, which is VMM
memory **outside** torch's allocator: 700 MiB on V4-Pro's bf16 wire and 812 MiB
on fp8, which needs the extra staging region; 163 MiB at V4.1-Flash's TP4 shape
with `m_max=5120`.

The capture protocol matters more than it looks. Profile a *different* prompt
than the one used to warm up, `flush_cache` between them, and compare the same
request on both sides -- an earlier A/B without those controls reported a **+8.3%
regression** that did not exist.

```python
warm = "Pack my box with five dozen liquor jugs. " * 2800
main = "The quick brown fox jumps over the lazy dog. " * 2800
gen(warm); post("/flush_cache"); post("/start_profile")
gen(main); post("/stop_profile")
```

### Measurement traps

Each of these produced a confident wrong number before being caught, and none is
about the kernel.

**A single-call CUDA-graph capture has a 13.40us floor on this box.** The same
do-nothing kernel amortised over 200 calls in one graph is 1.51us, so anything
under about 15us measured that way is mostly harness. It is invisible at
M=16384, which is why it survived several rounds. Two committed thresholds had
to be re-derived because of it, and one of them was not a win at all. Use
`benchmark/cco/flydsl/gemm_ar/timing.py`.

**A hot loop reads the weight out of LLC.** MI355X has 256 MB of it and a
`wq_b` weight is 10.5 MB: 4308 GB/s hot against 2561 GB/s with copies rotated
past the cache, a 1.7x overstatement. A forward pass reads each layer's weight
once, so **cold is the number that predicts a server**; report both.

**And rotating the copies is not enough on its own -- the graph has to be long
enough to reach them.** `cold_hot_us` sized its ring at 384 MB and then captured
`reps=32` calls, but the ring advances at *capture* time, so the graph bakes in
32 pointers and every replay revisits those same ones. The working set was
`min(reps, n)` copies, not `n`, which for seven of these twelve shapes is under
the LLC: `wkv`'s 2.5 MB weight gave 80 MB. Those columns were labelled cold and
were not.

The shapes that landed *on* 256 MB read worst of all, which is the tell. A
working set at exactly cache capacity thrashes, where one comfortably over it
just streams -- so `wo_a` (8 MB, 256 MB at 32 reps) measured +10% against
SGLang cold and -2% hot, and the two disagreeing in sign is what exposed this.
Fixed by taking `cold_reps = max(reps, n)`. The correction is not cosmetic: on
the GEMV it turned four apparent 9-14% wins into ties and made two losses
larger. Shapes whose weight already exceeded 8 MB -- `wq_b`, `wo_b`, both TP1
shapes -- moved by less than a point, which is how the diagnosis was confirmed.

**An eager layer benchmark is biased against the fused path.** It launches four
FlyDSL kernels per call where the baseline launches two Triton ones, and before
`PinnedLaunch` that was 181.6us of per-dispatch Python on the critical path
(`JitFunction.__call__` re-derived its cache key every launch -- an `inspect`
bind, a 35-global snapshot, a drift check -- 85.9us for the GEMM and 31.9us per
phase against 5.9us of actual `hipModuleLaunchKernel`). The server does not pay
it, since its prefill replays a CUDA graph, so the harness read the bf16 wire at
+11.0% where the server read -2.3%, and a threshold was set from the former. The
tell was arithmetic: 109us of "launch overhead" is impossible when a launch is
2-5us, and checking that rather than accepting it is what found it.

**Sweeping several M in one process contaminated one point.** M=4200 and M=4700
pad to the same 5120 and must therefore cost the same; in a multi-M process they
read 697us and 1083us. Isolated, both are 697. The mechanism was never
identified, which is the point -- one M per process is cheap insurance.

**A silent non-fusing path looks exactly like a slow one.** `layer.weight` is
rebound to its shuffled form `[N/16, K/128, 2048]` after
`prepare_mxfp8_native_weight`, so `shape[0]` is N/16; reading it as N turned
5120 into 320, `supports` rejected it for not being a multiple of `BLOCK_N`, and
the path fell back **without a word**. The server stayed correct and the profile
stayed plausible. Only a harness that asserts fusing *happened* catches this,
which is why both the correctness check and the end-to-end test now do. Both
integrations log the shapes they serve for this:
`SGLANG_OPT_FUSED_WO_B_AR_SHAPE_LOG=1` and `SGLANG_OPT_MORI_MXFP8_GEMM_SHAPE_LOG=1`.

**A threshold fitted on a coarse M grid is fitted to the gap.** `NARROW_N_BELOW_M`
was a bare `M < 2048`, measured on a grid that jumped 1024 -> 2048 and so never
looked between them. It was wrong on both shapes; at `wq_b` M=1280 correcting it
was +19.9% -> -12.8%.

**With `BUILD_CCO_SDMA=OFF` every put silently does nothing.** The all-reduce
returns mostly the local slice, the model still answers fluently, every mori
kernel still appears in the profile, and the fused path measures **faster** than
it is because it is not moving data -- -6.8% instead of -2.3%, with fp8/lsa
appearing *worst* of the three rather than best, since the pull is the one leg
that does not go through SDMA. Perplexity catches it and nothing cheaper does:
862511 against 3.26 on the same text. A short prompt cannot catch it either,
because fusing needs M >= 4096.

**Back-to-back 8-rank runs can fail to start.** They hit `hsaKmtCreateQueueExt`
failures (`anvil.cpp:237`) when a previous run's ranks have not released their
SDMA queues yet. About 10s between runs is enough; a leftover server holding
queues is not.

## How it works

The fused path, from the epilogue outwards. Everything here is about
`GemmAllReduceOp` -- the two standalone ops compile the same GEMM with this
tail switched off, so only the mainloop and the C store apply to them.

### Why the SDMA transport needs no epilogue change

`C` is an ordinary tensor argument, so pointing it at a cco window is a host-side
change; `StoreC` is untouched. That is the whole reason SDMA is the cheap
transport to fuse. The LSA alternative -- the epilogue storing straight into a
peer -- is implemented as `fused-lsa`, and it is the slower of the two for the
reason that was predicted: `StoreC._store_bf16` writes one bf16 at a time
through `BufferCopy16b`, and gcnasm measured that lane-scatter at 0.26x when
the destination is a peer. It spends ~560us of its GEMM pushing C over xGMI
where the copy engines move the same bytes in ~499.

### Completion protocol

One counter per (destination, chunk) in the window (`cfg.counter_off`).
Every block, after its four `store_c.store` calls:

    s_waitcnt vmcnt(0) ; s_barrier       -- this block's C tile has retired
    __threadfence_system()               -- ...and is visible to the copy engine
    thread 0: prev = atomic_add(counter[dest][chunk], 1)
    if prev + 1 == tiles_per_chunk       -- I am the last tile of that chunk
        counter[dest][chunk] -= tiles_per_chunk   -- back to zero
        sdma.put(dest, ...)              -- fire and forget, no quiet

The last tile puts the counter back to zero, so every launch starts from zero and
the kernel stays CUDA-graph-safe: a replay is a whole call in stream order. The
counters used to run on and be tested modulo `tiles_per_chunk`, which elects the
wrong tile once a count wraps at 2^32 (after 2^32 / `tiles_per_chunk` calls at one
M), unless `tiles_per_chunk` divides 2^32.

`quiet` is deliberately *not* called here: gcnasm measured fusing it into the
GEMM as a 1.8-10.7% regression, so the drain kernel does it afterwards. No
per-destination spin lock either -- gcnasm needed one because several CTAs could
submit for one destination, whereas the count elects exactly one.

Tiles are walked (chunk, destination, n) with the destination rotated by rank,
rather than in aiter's linear order. Linear order finishes destination 0's whole
slice, then 1's, and so on, so the last destination's link only starts at the end
of the GEMM and nothing overlaps. The rotation is gcnasm's
`opus_direct_stripe_tile` idea. It costs nothing: 49.72us against 49.80us for
the GEMM alone.

### The chunks race: it was the GEMM, and it is gone

`--chunks` > 1 produced wrong output about 3 runs in 10 and was pinned to 1
for that reason. The cause was not the chunk protocol at all: it was aiter's
8-wave GEMM under-counting one `s_waitcnt` in its main loop, which corrupted
output non-deterministically on large grids whatever the epilogue did (see the
comment at that `wait_barrier` below). Since that fix, at [16384, 7168]
K=2048 on 8 ranks:

* chunks 1/2/4/8, 10 runs each -- 40/40 correct, no hang;
* chunks=8 alone, 25 more runs -- 25/25 correct, no hang.

Two hangs were seen at 8 ranks while the sweep was still being set up and never
reproduced in the 100+ runs after. The submit lock is a plain test-and-set spin
(`_acquire_peer_lock`), so a hang is not impossible; use `timeout` when
sweeping and treat one as a finding rather than a flake.

Two things in this file survived that misdiagnosis and are worth keeping
straight:

* The half-wave barrier pairing (`if wave_m == 0: s_barrier()` before
  `store_c`) is still needed and still right -- gcnasm does it
  unconditionally at kernel_template.hpp:693. It took `--chunks 2` from
  1-in-3 failing to 3-in-10, which at the time read as "better but not fixed";
  the residual 3-in-10 was the GEMM.
* Two *other* diagnoses were wrong and are recorded so they are not retried.
  **A shared SDMA queue**: gcnasm's per-destination submit lock was ported and
  ISA-verified; it fixed nothing, and is kept only because cco's
  one-issuing-warp-per-queue rule still applies. **The counter atomic's
  ordering**: `acq_rel` appeared to beat `monotonic`, which is how the
  acquire half got justified; against a 1-in-3 intermittent failure that
  comparison was noise. `acq_rel` stays because release/acquire is right for
  a producer handing tiles to a consumer, not because it was measured -- and at
  chunks=1 it demonstrably orders nothing, since 20 runs of `monotonic` pass
  too.

Repeated runs are still the only way to judge any of this, and the gate has to
be tight: the corruption landed at 4-9e-3 against an fp8 floor of 2.35e-3, so a
5e-3 threshold reported a corrupt run as validated (it did, at 3.97e-3). The
bench gates at 3e-3, and `test_fused_is_stable_across_repeats` requires three
runs to be *identical* rather than each small.

### Mode comparison, once the chunks are unblocked

> These were taken in a different round from the
> [V4-Pro tables above](#deepseek-v4-pro-blockscale-tp8) -- before the fp8 wire
> existed -- and the absolute numbers do not line up with them (split-sdma reads
> 1261.7 here against 1472.9 there). What transfers is the *ordering* of the
> modes and the per-chunk breakdown, which is what this section is for.

8 ranks, [16384, 7168] K=2048 -- the real prefill shape -- graph replay, all
three C-store stages on (now the benchmark default), median of 31, max over
ranks:

    mode                        time
    fused-sdma  chunks=8      1114.1us   <- best
    split-sdma                1261.7
    split-lsa                 1262.4
    fused-lsa                 1571.4
    gemm-only                  228.9

Per-kernel, the overlap is visible directly:

    chunks   GEMM   drain  reduce  gather   total
         1  257.5   493.8    44.0   496.4  1291.7
         2  266.5   379.4    44.2   496.4  1186.6
         8  265.0   303.7    43.8   496.6  1109.1

The drain falls 38% while the GEMM grows 7.5us for the extra counter atomics
and the lock. Going finer is worse: at chunks=8 each PUT is 3.5 MiB, and 16
(via `--block-m 128`) halves that to 1.75 MiB, under the knee in the SDMA
bandwidth curve, for 1130.8us.

fused-lsa still loses, and for a reason that is not going away: it spends 730us
of its GEMM pushing C over xGMI where the copy engines move the same bytes in
499, and ATT shows 99% of that store time is *stall*, so coalescing the stores
(the three C-store stages) buys it nothing -- 954.5 -> 952.1us.

The remaining floor is the tail: reduce plus all-gather is 540us of the 1114,
and neither is touched by fusing the GEMM.

### The C store: three stages off gcnasm

`StoreC` emits 128 `buffer_store_short` per block -- one bf16 at a time --
because of the MFMA accumulator layout, not a missed vectorization. Lane `l`
holds `D[4*(l/16)+i][l%16]`: four consecutive *rows*, stride `c_cols`, so its
four values are 14336 bytes apart in a row-major C, and the eight bf16 that would
make a 16-byte store live in eight different lanes.

    stage                              GEMM kernel   store instrs   store cycles
    (aiter as-is)                        38.30us       128 short         14,608
    --swap-ab                            slower         32 dwordx2       32,720
    --swap-ab --permlane                 37.04us        16 dwordx4       14,604
    --swap-ab --permlane --lane-transpose 35.74us       16 dwordx4        3,852

Median of 42 dispatches, 8 ranks, [4096,7168] K=1024. Bit-identical to aiter at
[512,512,256], [1024,768,512] and wo_b (`test_swap_ab_is_bitwise_identical`),
and registers are unchanged throughout (VGPR 128 / SGPR 112 / 0 scratch).

**1. `--swap-ab`** -- `mfma_adaptor_swap_ab` (opus.hpp:2064, literally
`base::operator()(b, a, c)` with `dim_c()` redefined). Computing
`B^T A^T = (A B)^T` in the accumulator's own layout moves a lane to
`D[l%16][4*(l/16)+k]`: four consecutive *columns*, 8 contiguous bytes. Alone it
is *slower* -- a row still only gets 32 bytes, so the same 16 transactions are
squeezed onto a quarter as many instructions and per-instruction address fan-out
quadruples (1022 cycles each against 114).

**2. `--permlane`** -- two `v_permlane16_swap_b32` per M-tile. Semantics
measured rather than assumed: `vdst' = [X.r0, Y.r0, X.r2, Y.r2]`,
`vsrc' = [X.r1, Y.r1, X.r3, Y.r3]`, so::

    (A, B) = permlane16_swap(tile0.d0, tile1.d0)
    (C, D) = permlane16_swap(tile0.d1, tile1.d1)
    lane group g stores (A, C, B, D)

lands g = 0,1,2,3 on columns 0-7, 16-23, 8-15, 24-31 -- together columns 0..31
contiguously, 16 bytes per lane and 64 per row. No `ds_bpermute`, no LDS; the
column permutation is absorbed into the address.

This does **not** speed the store up (14,608 -> 14,604). What it pays for is
everything a 2-byte store drags along: 128 stores need 128 addresses, 128 bounds
predicates and 128 scalar multiplies, 16 need 16, and the swapped layout makes
B's scale a vec4 so the scaling packs into `v_pk_mul_f32`::

    v_mul_f32_e32   257 ->   1     v_lshlrev_b32_e32  159 -> 45
    v_pk_mul_f32      0 -> 128     v_add_u32_e32      133 -> 21
    v_cvt_pk_bf16_f32 128 -> 64    v_cndmask_b32_e64   96 ->  8

**3. `--lane-transpose`** -- gcnasm's second stage
(kernel_template.hpp:491-510), one `ds_bpermute` per dword. After the permlane
stage a row's four 8-column chunks sit in lanes 16 apart, so a 16-lane group
touches 16 rows at 16 bytes each. Transposing the lane index -- lane
`l' = 4r'+q'` pulls from the lane holding `(row r', chunk q')`, with
`g = q`'s two bits swapped, 0,1,2,3 -> 0,2,1,3 -- puts adjacent lanes on one
row, so lanes 0-3 write 64 contiguous bytes and a group covers 4 rows.

Same instructions, same 64 addresses, only which lane holds which. The store's
own latency falls **14,604 -> 3,852**, which is the coalescer being sensitive to
lane adjacency and not just to the address set -- exactly what gcnasm's
"pair-coalesced" comment is about. The 64 `ds_bpermute` cost 9,604 cycles.

#### `--hoist-scales`: a real redundancy that does not pay to remove

The epilogue calls `store_c.store` four times, and those calls share base rows
pairwise and base columns pairwise, so every scale is fetched twice. The
source-attributed thread trace counts it exactly: 16 `buffer_load_dwordx4` at
`gemm_a8w8_8wave.py:191` where only 8 addresses are distinct, and 8
`buffer_load_dword` at :199 where only 4 are -- 12 of 24 loads redundant, plus
12 redundant address computations, 4,276 cycles or 0.8% of the kernel. The
compiler cannot merge them because all four calls write the same `reg_f32_*`
register buffer, which makes them a chain of overwrites rather than pure loads.

`store_all` loads each scale once. It removes exactly the predicted loads --
A-scale 16 -> 8, B-scale 8 -> 4 -- and is slightly **slower**:

    variant                VGPR  scratch  instrs  dwordx4  dword    gemm
    --permlane --lane-transpose  254    0B     1581      72     16   33.32us
      + --hoist-scales           256    0B     1595      68      8   33.96us

Keeping both scale sets live across all four stores costs more in register
moves and re-materialised addresses than the twelve loads were worth, and it
spends the last 2 VGPRs of headroom (254 -> 256). Bit-exact either way.

Kept as a switch rather than deleted: the redundant fraction grows with
`N_TILES_B`, so a larger `BLOCK_N` would change the arithmetic, and if
register pressure ever loosens this flips sign. It is also cheaper to re-measure
a flag than to re-derive why it was rejected.

Two limits. **It is worth nothing on `fused-lsa`**, where the store goes to a
peer over xGMI rather than to local memory::

                        gemm    barrier  reduce  gather     sum
    fused-lsa          177.4us     5.4    11.1   135.3    329.1
    + all three        175.6us     7.8    11.1   135.0    329.4

against 39.0 -> 35.7us for the same three stages on the split path's local
store. Stage 3 buys the local memory pipeline's sensitivity to lane adjacency;
a peer store crosses the fabric instead, and that phase is limited by ~44 GB/s
of link bandwidth, which no amount of transaction shaping changes. (This was
first "measured" with only stages 1 and 2 wired into the direct path -- which
are exactly the two that do *not* speed the store up -- and the conclusion was
right by accident. The direct-LSA branch for stage 3 exists now, and the
argument-validation above is there so a missing branch fails loudly instead of
silently running a weaker variant.)

And 64 bytes is one wave's ceiling here, since a wave owns
`N_TILES_B * 16 = 32` columns; gcnasm reaches a full 128-byte line only by
having four `wave_id_n` waves tile adjacent 16-column runs.

All three stages are candidates to push back into aiter's `StoreC`: bit-exact,
no register cost, and the 6.7% is on the GEMM itself, independent of any
all-reduce.

### What gcnasm does differently

gcnasm's `opus_gemm_dist/opus_gemm_a2a_lsa` fuses a GEMM with an
all-to-all and gets 16-27% out of it. Reading it explains most of why this does
not, and one of its lessons was worth ~90us here.

1. **Its collective is one phase; this one is three.** An a2a scatters the GEMM
   output once. An all-reduce is scatter + reduce + all-gather, and fusion only
   touches the scatter -- reduce + gather is 150us of the 327us baseline, 46%,
   untouchable by construction.
2. **Its ratio is inverted.** M=2048 N=18432 K=8192 gives ~518us of GEMM against
   ~200us of comm, 2.6:1. wo_b is 39us against 137us per phase, 0.29:1. Overlap
   can hide at most the smaller of the two, so theirs hides most of the comm and
   this hides at most one GEMM.
3. **Its best mode has no producer/consumer handoff at all.** "Direct LSA" has
   the GEMM epilogue store *straight into the destination rank's buffer*. No
   staging, no copy engine, nothing to publish mid-kernel -- the only sync is the
   barrier at the end. The publication problem this file spends all its time on
   simply does not exist there.
4. **Its fused-SDMA path uses no cache fence.** `opus_chunk_sdma_submit` is
   `s_waitcnt vmcnt(0)`, `s_barrier`, an `__ATOMIC_ACQ_REL` counter, and a
   per-destination submit spin lock -- no `__threadfence_system`, no
   `buffer_wbl2`. That is the lesson that transferred: the acq_rel counter *is*
   the release, and the explicit fence added here was 90us of pure waste
   (fused 440us -> 350us on removing it). Its ISA shows the atomic already emits
   its own `buffer_wbl2`/`buffer_inv` pair, on thread 0 only.

## Negative results

Kept because each reads as obviously right and the reason it is not cannot be
seen from the source.

### A CK-shaped 4-wave GEMM

An earlier revision carried `kernels_preshuffle4w.py`, a port of CK's 4-wave
B-out-of-LDS shape, chasing a 22% gap between this GEMM and CK's at the same
shape. It reached CK's instruction mix and not its speed, and it was deleted
rather than carried (it needed ~1000 lines of further aiter vendoring to serve
a kernel nothing calls). What the investigation ruled out, since the same
ground should not be walked twice:

Ten hypotheses were falsified by measurement -- promote arithmetic, register
spill, store width, VALU scheduling groups, MFMA batch size, scale loads,
address hoisting, load-to-use distance, occupancy, and dependency structure.
Hardware counters (`rocprofv3 --pmc`) show *identical* `SQ_INSTS_MFMA`
(7,340,032) and `SQ_VALU_MFMA_BUSY_CYCLES` (234,881,024), VALU within 1%, and
`MemUnitStalled` at approximately zero -- but `SQ_WAIT_ANY` at 156.0M against
CK's 120.4M. A K-sweep puts the whole difference per-iteration: our fixed cost
is *lower* (51.6us against 66.0us), while each K-block costs 20.9us against
14.5us. The gap is wait, not work, and it is not in any of the places listed
above. See commits `cc696762`, `54fef960`, `9f990637`, `1dead3fc` for the
traces.

### Persistent tiles

gcnasm builds this kernel family both ways (`PERSISTENT=1|0`) and its README
has a tail-balance sweep: the win is entirely a function of the remainder after
whole 256-CTA batches -- +9.97% at remainder 8, +8.41% at 32, and only +0.77% at
192. wo_b is 16 x 28 = 448 tiles on 256 CUs, i.e. remainder **192**, the benign
end of that curve.

The tail itself is real here, and large. Sweeping N at M=4096, K=1024
(gemm-only, best of 3, 8 ranks):

    N       tiles  remainder   time
    4096      256      0      32.64us
    4352      272     16      45.88us     <- 6% more work, 40% more time
    4608      288     32      44.68
    5120      320     64      45.24
    6144      384    128      47.40
    7168      448    192      49.80

So it was implemented (one workgroup per CU, striding over tiles) and made
bit-exact. It is a ~2x regression, and the reason is a hard resource wall rather
than anything to do with scheduling. From the kernel metadata in the final ISA:

    variant                 VGPR  AGPR  SGPR  V-spill  scratch  instrs   gemm
    as committed             256     0    50        0       0B    2052  38.54us
      + 3-stage C store      254     0    51        0       0B    1573  35.74us
    body inside an scf.for   256     0    68       38     156B    2260  74.72us
    persistent, grid 256     256     0    67       38     156B    2264  72.22us

**The baseline already uses all 256 VGPRs with zero spill.** Wrapping the
pipeline in a runtime loop asks for 38 more -- the K pipeline's accumulators and
operand fragments die at the end of a tile in the flat version, but a loop makes
the compiler assume they may be live across the back-edge -- and there is nowhere
to put them. `--amdgpu-num-vgpr 256/512` changes nothing, because the cap was
never the constraint. Persistent and non-persistent spill identically, which
confirms the cost is `scf.for` itself and not the scheduling idea.

Note `fly-promote-regmem-to-vectorssa` is **not** the problem, contrary to what
an earlier version of this note claimed. It handles `scf::ForOp`, it promoted
all 451 register allocas here (zero left afterwards, zero `llvm.alloca` in the
final IR), and the emitted loop carries no `iter_args` at all. The 156 bytes
are ordinary register-allocator spill: `.vgpr_spill_count: 38`, 38
`scratch_store_dword` / 38 `scratch_load_dword`.

The pass does have one real inefficiency, just not one we hit: an alloca declared
*outside* a loop is carried as an `iter_arg` unconditionally, even when it is
fully overwritten every iteration, because `collectTouchedRegAllocaInRegion`
records on any load *or* store with no liveness test. Allocas declared *inside*
the loop are correctly materialised as `ub.poison` and not carried, and ours
are all inside.

Two bugs the attempt surfaced, worth knowing if anyone loops this pipeline:

* **The half-wave barrier does not survive a loop.** The prologue's
  `if wave_m == 1: rocdl.s_barrier()` deliberately runs the two half-waves one
  barrier out of phase. Fine once; in a loop the offset accumulates by one per
  tile, so from the second tile on the halves rendezvous at mismatched program
  points and the LDS double-buffering races -- silently, as partial corruption
  inside otherwise-correct tiles. A compensating `if wave_m == 0: s_barrier()`
  at the end of each tile fixes it exactly.
* **The LDS handles must be rebound per tile.** The pipeline swaps those Python
  bindings as it advances, so hoisting them makes eight shared-address-space
  pointers loop-carried, which fails to legalize.

And a FlyDSL gotcha: `range(...)` must appear literally in the `for`
statement or the AST rewriter does not see it and Python evaluates it eagerly
("dynamic 'ArithValue' has no Python integer representation"). Assigning it to a
variable first does not work, so a kernel cannot cheaply offer both a looped and
a flat form from one body.

Reviving this needs 38 VGPRs from somewhere. The 3-stage C store is the only
change measured to *reduce* pressure (256 -> 254, and 2052 -> 1573 instructions,
since 128 two-byte stores need 128 addresses and 128 predicates live at once),
and it is nowhere near enough. Halving BLOCK_M would free roughly 16 by halving
the accumulator count, but moves the tile count to 896 -- remainder 128, where
gcnasm measured +0.41%. There is no version of this that pays.

### Direct LSA (`--mode fused-lsa`)

gcnasm's best mode has the GEMM epilogue store *straight into the destination
rank's window*: no staging buffer, no copy engine, nothing to publish mid-kernel.
Ported here, the structural half is emphatic -- the scatter collapses from
136.8us to 10.1us, i.e. the transfer is entirely absorbed, which fused-sdma never
managed. And the un-coalesced store is nowhere near as bad as feared: 7.34MB per
link in 166.6us is ~44 GB/s, 82% of the SDMA scatter's 53.7, against the 0.26x
gcnasm measured for a lane-scatter pushed to a peer.

It was wrong for a long time, and the fix is one line in the right place. The LSA
2-stage all-reduce publishes from the kernel that produced the data --
`ar/kernels_lsa.py` fences right after its `tmp` stores, in every block.
Direct LSA's producer is the GEMM, and the only fence was in the *separate*
barrier kernel: one block, therefore one XCD's L2 out of eight. The other seven
kept the peer-homed lines dirty, and the LSA flag, being a system-scope atomic,
overtook them. Moving the fence into the GEMM fixes it: **10/10 runs bit-correct**
where it had been 2-3 in 6.

`--direct-fence leader` (thread 0 only, the default) rather than every lane is
worth 80us, 434 -> 355. It is legal only because the half-wave barrier pair is
now closed -- `wait_barrier(0)` really does mean every wave's stores have
retired into this CU's L2, so one wave writing it back covers all eight. Measured
as incorrect before that fix, which is what made a per-wave release look
mandatory.

Two things that did *not* work, and are worth not re-trying:

* **Uncached (sc0|sc1) peer stores**, so there would be nothing to publish. Wrong
  consistently, ~1.7e-2, at every store width. The first time this was tried the
  store was one bf16 and the explanation looked like partial-line writes losing
  updates over the fabric; with `--permlane --lane-transpose` making it 16
  bytes per lane and 64 contiguous per row it is *still* wrong, so that
  explanation was not it and the real one is unknown.
* An uncached recv load in the reduce. No effect, which is what rules out a stale
  read on the consumer side.

It does not beat the split path. Per-kernel (rocprofv3, 8 ranks, [4096,7168]
K=1024, with all three C-store stages):

    fused-lsa   gemm 189.4  barrier 10.1  reduce 10.9  gather 135.6   sum 346.0
    split-lsa   gemm  35.7  + one LSA all-reduce kernel                sum ~310

    end to end, median of 4:   split-lsa 318.8us     fused-lsa 359.0us

The 41us gap is structural, not tuning. LSA's 2-stage does read + reduce + write
in a single pass over the wire, so its reduce is free; Direct LSA writes to the
peer and then pays a separate 10.9us local reduce pass, its store rate is ~14%
under LSA's read rate, and it adds the publishing fence LSA gets from being
local. Absorbing the scatter completely still does not cover that.

### Folding the narrowing into the reduce

`fuse_quantize=True` makes the reduce write its bf16 and narrow to fp8 from the
same accumulators, saving a 28 MiB re-read and a launch. It is **off**, because
it costs 20 us rather than saving 12:

| | us |
|---|---:|
| split reduce + quantize | 957.4 |
| fused, row stashed in registers | 977.1 |
| fused, row re-read | 982.0 |

Not register pressure -- the re-reading variant keeps no stash and is no better.
It is the thread map: a per-row amax cannot be taken by a block holding only
part of a row, so fusing forces one-wave-per-row, where `sdma_reduce` walks
packs with a flat grid stride and streams a block through all 8 source slices at
once. Confining a wave to 14 KiB at a time costs the reduce more than the
re-read saves.

It is not free and the cost is not a tuning problem. e4m3 carries 3 mantissa
bits, so one rounding costs ~2.1e-2 on a normal payload whatever the scale
granularity -- per-row measures 2.65e-2 and per-32 measures 2.40e-2, 9% better
for 200x the scale bytes. Going from 2.35e-3 to 2.49e-2 is the price of the
10%, and whether that is payable is a model-level question, not a kernel one.

It also only pays at large M. The two conversion kernels are a fixed cost
against a transfer that shrinks with M, so on the standalone all-reduce it is
+2.4% at M=4096 and -11.2% at M=16384. Per phase at M=16384: quantize 12.4us,
dequantize 88.2us, against ~218us saved on the push.

The public operator defaults to BF16 scatter; `scatter_dtype="fp8"` opts into
FP8 fused-SDMA with separate reduction, including the measured relaxed-row
Flash plans. Compact receive storage, direct LSA scatter and fused
reduce/quantize or reduce-triggered gather remain unsupported with FP8 scatter.
Its additional quantization error needs separate evaluation; see the
[follow-up results](#follow-up-experiments-2026-09-30).

### Firing the gather's puts from inside the reduce

**Firing the gather's puts from inside the reduce** (`fuse_reduce_push=True`)
looked like the safest of the three: the push sends this rank's *own* slice, so
unlike the pull it has no cross-rank dependency, and SDMA is a copy engine so it
costs no CU time. It reaches parity and not a win — against 1148.7us unfused:

| bands | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| `publish="writethrough"` | 1162.1 | **1157.2** | 1160.3 | 1190.1 | 1323.5 |
| `publish="fence"` | 1227.3 | 1380.1 | 1630.3 | 2137.2 | 3026.7 |

The gap between those rows is the useful result, and it is a lesson about how to
pay for a release rather than whether to.

Handing a range to a copy engine *does* need one: the engine reads over the
fabric, not through a CU's cache, so `s_waitcnt vmcnt(0)` alone is not enough —
it only retires the stores as far as this XCD's L2. But the release can be paid
two ways. Releasing to system scope **after** the stores is L2-writeback work
charged once per block per band (256 x bands of it, ~61us per band, against a
reduce that is only 42us in total — unrepayable). Storing with `sc0+sc1` so the
bytes never stop in L1 or L2 makes the `waitcnt` itself the release, and that is
**free here**: applying the same store policy to the plain unfused reduce moves
it 1153.4 -> 1148.7us, i.e. nothing. This output is written once and nothing
local reads it again before the gather, so holding it in L2 bought nothing.

What remains after that fix is small on both sides and nearly cancels. At
bands=1 the publish carries the mechanism's cost with none of its benefit —
1162.1 vs 1148.7, about 13us for the per-band 256-block `wait_barrier`, the
counter atomic and the elected block's locked puts. Four bands buy back about
5us of overlap before the sync cost takes over again.

Dropping the release entirely is not an option even though it briefly looks like
one: with cached stores and no fence the kernel reaches 1157.9us, but at 32 bands
it produced relL2 1.8e-2 against the 2.35e-3 floor, differing per rank. The same
32 bands are exact under either correct publish mode, which rules out an indexing
bug.

The contrast with the GEMM's fused scatter is the transferable part: there the
publish is amortised against a 437us transfer hidden behind a compute-bound GEMM;
here against 42us of bandwidth-saturated reduce. The mechanism pays when what is
hidden is much larger than the cost of publishing it.

Re-measured after the window-geometry work below, with three alternating
repeats rather than a sweep, it is a clearer loss than the table suggests:
1128.4 us on against 1112.0 off, +16.4 us, against spreads of 2.2 and 1.5 us.

### Hoisting the window geometry out of `lsa_ptr`

**Hoisting the window geometry out of `lsa_ptr`.** `cco_lsa_ptr` is
`winBase + peer*stride + offset` and loads both fields on every call, through a
*generic* pointer -- which has to be a `flat_load`, since the compiler cannot
rule out LDS, so it counts against `lgkmcnt` as well as `vmcnt`. FlyDSL emits it
as an opaque extern call, and a kernel storing through addresses derived from
that base gives LLVM no way to prove the loads are not clobbered.

Reading the geometry once and doing the arithmetic in the DSL removes all of
that. It was tried four ways -- hoisting out the band loop, a `lsa_geometry()`
API, `global_load` accessors in C++ (`cco_lsa_win_base` / `cco_lsa_stride`, which
take an `address_space(1)` pointer so each is a single `global_load`), and
finally `cco.CachedWindow`, which reads both in its constructor so a kernel
changes by one line. All four measured nothing on `kernels_sdma` (21 call sites)
and `kernels_fused`, in every wire configuration.

It pays in exactly one place (`ptpc`, three alternating repeats):

| | Window | CachedWindow |
|---|---|---|
| `split-lsa` | 1264.69 1264.23 1264.85 | 1250.25 1256.85 1254.53 |
| `fused-sdma` | 1110.45 1109.77 1112.85 | 1110.53 1113.69 1112.61 |

-10.7 us on `split-lsa`, against a 0.6 us spread; nothing on `fused-sdma`.
`ar_1stage`/`ar_2stage` build nine peer addresses in *every block* of a short
kernel; everywhere else the addresses are built once per launch against a body
that runs for a millisecond. **Count address constructions per launch, not
`grep -c lsa_ptr`.**

The same holds against PR #662's branch in `blockscale`, two alternating
repeats: `split-lsa` 1463.6 -> 1455.6 us, while `split-sdma` (1461.2 -> 1459.9),
`fused-sdma` bf16 (1144.9 -> 1145.8) and fp8/lsa (949.2 -> 949.8) do not move.

Two things worth carrying. A `CachedWindow` cannot cross an `scf.if` -- FlyDSL
captures every variable an if body reads as state and requires single MLIR
values, which `Window` satisfies only by having exactly one field -- and the way
out is to compute the addresses before the branch, which is what the offsets
usually allow. And pin `--quant` when comparing against anything: the benchmark
defaults to `ptpc`, ~3% faster than the `blockscale` every blockscale number here is
quoted in, and reading one against the other looks exactly like a machine that
drifts overnight.
