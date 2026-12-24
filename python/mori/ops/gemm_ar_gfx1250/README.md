# gemm_ar_gfx1250 — fused mxfp8 GEMM + all-reduce for gfx1250

`out = all_reduce(a @ w.T)` over the ranks of a cco communicator, where every
rank holds its own `a` (activation) and `w` (weight shard) — the row-parallel
linear of a tensor-parallel layer. One call is two kernels on the current stream:

1. **the GEMM** (`_gemm.py`), whose epilogue stores every C tile straight into
   the staging slot of the rank that owns it — the reduce-scatter's transfer is
   done by the GEMM itself, while the remaining tiles are still being computed;
2. **the tail** (`kernels_tail.py`): a barrier, the reduction of the tiles this
   rank owns plus the all-gather of the result into every rank's `out`, and a
   second barrier.

```python
from mori.cco import Communicator
from mori.ops.gemm_ar_gfx1250 import (
    GemmAllReduceGfx1250Op, preshuffle_weight, preshuffle_w_scale,
)

wq, wsq = preshuffle_weight(w_fp8), preshuffle_w_scale(w_scale)   # once, at load
with GemmAllReduceGfx1250Op(comm, n=N, k=K, m_max=M_MAX) as op:
    m = op.padded_m(rows)                       # pad before quantising
    out = op(a_fp8, a_scale, wq, wsq)           # [m, N] bf16, a view of the window
    y = out[:rows].clone()                      # the next call overwrites it
```

## Operands

| | shape | dtype | layout |
|---|---|---|---|
| `a` | `[m, k]` | `torch.float8_e4m3fn` | row major |
| `a_scale` | `[m, k/32]` | ue8m0 (`uint8` or `float8_e8m0fnu`) | row major |
| `w` | `[n, k]` | `torch.float8_e4m3fn` | `preshuffle_weight` |
| `w_scale` | `[pad32(n), k/32]` | ue8m0 | `preshuffle_w_scale` |

The preshuffles are the same permutations as aiter's `shuffle_weight(w,
layout=(16, 16))` and `shuffle_mxfp8fp4_scale`, so weights prepared for aiter's
gfx1250 mxfp8 GEMM work unchanged.

Shape rules (`shape_problem` says which one a shape breaks): world size 2, 4 or
8; `m` a multiple of `tile_m * cluster_m` (`padded_m`); `n` a multiple of
`tile_n * world_size`; `k` a multiple of 128, at least 512, with whole K-tile
pairs for the chosen pipeline depth.

## How it works

**Ownership.** Tile `(tm, y)` (row tile, column tile) belongs to
`(tm + y + y // W) % W`. Inside each group of `W` column tiles the owners are a
permutation of the ranks, and the permutation rotates from group to group, so
the tiles a workgroup computes in turn, and the tiles neighbouring workgroups
compute at the same time, go to different ranks. That matters: with contiguous
column shards the GEMM's dispatch order makes every rank write to the same one
or two owners at a time.

**Staging.** Each rank's window has one slot per sender, tile-major
(`[m/tile_m][n/tile_n/W][tile_m][tile_n]`), so the epilogue writes one contiguous
run per tile row, and the whole tile is contiguous.

**The epilogue.** The GEMM is aiter's compute-bound gfx1250 WMMA kernel, vendored
(see the header of `_gemm.py` for exactly what differs). Upstream stages a C tile
in LDS and writes it with a TDM store. A remote TDM store holds the tile's LDS
and the wave's in-order tensor counter until it completes, and the next tile's
prologue needs both, so compute and transfer would take turns. The vendored
epilogue copies the staged tile out with 16-byte vector stores instead: the LDS
is free as soon as the data is in registers, and the stores drain while the next
tile computes. The kernel reads the window's geometry once, at its start, so the
owner's address in the epilogue is arithmetic rather than a load in front of the
first store.

**Barriers in the GEMM.** `gpu.barrier()` lowers with a workgroup release fence,
which waits for every outstanding store — including the remote stores the
epilogue leaves in flight on purpose. The kernel's workgroups only meet over LDS
(A and B arrive by TDM with explicit tensor-counter waits), so the vendored
kernel's barriers order LDS only.

**The tail's barrier.** One arrival counter per GPU and barrier: each block
drains its stores and increments it; the block completing the round writes back
L2 once and publishes the round to every rank; all blocks wait for the published
rounds. The tail grid must therefore be resident all at once (`tail_blocks` is
checked against the CU count). The value an increment returns says which
arrival it is (its low bits: the grid size is a power of two) and which round
(the bits above), and rounds are compared modulo the period of those bits, so
nothing breaks when the counter wraps. The first barrier only certifies that
the GEMM is done, which it was before the tail began, so the first block to
arrive publishes it. The increments are relaxed: a block's stores are complete
before it arrives, and the publisher's system-scope release writes back L2 for
every block before any rank is told. All barrier state lives in the window,
starts at zero and is never reset, which is what makes a call capturable in a
graph.

## Tuning knobs

`GemmConfig` picks the GEMM build: tile `128x256` or `256x256`, pipeline depth,
and the `cluster_m x cluster_n` workgroups that share A/B tiles by multicast
(2–16). The default is a 128x256 tile, three buffers, a 2x1 cluster. The tail's
grid is `tail_blocks x tail_threads`. Measure on the target before changing the
defaults; `GemmConfig` and the tail grid are the only knobs.

## Tests

`tests/python/cco/test_gemm_ar_gfx1250.py`. The host-only tests need neither a
GPU nor FlyDSL's gfx1250 support. The GPU tests need gfx1250 and at least two
GPUs; they run `gemm_ar_gfx1250_worker.py` under torchrun and compare against an
fp32 reference built from every rank's operands, after filling the staging slots
and the output with NaN.

```bash
pytest tests/python/cco/test_gemm_ar_gfx1250.py
```

## Decode: `GemmAllReduceDecodeGfx1250Op`

The same product at decode M (a handful to a few hundred rows per rank), in one
kernel per call, without padding M:

```python
from mori.ops.gemm_ar_gfx1250 import GemmAllReduceDecodeGfx1250Op

with GemmAllReduceDecodeGfx1250Op(comm, n=N, k=K, m_max=256) as op:
    out = op(a_fp8, a_scale, wq, wsq)            # [m, N] bf16, any 1 <= m <= m_max
```

The operands are the prefill op's (one `preshuffle_weight` / `preshuffle_w_scale`
serves both). The kernel (`_gemm_decode.py`) is aiter's synchronous WMMA mxfp8
GEMM, vendored, with a build per M bucket (`decode_layout.DEFAULT_CONFIGS`, the
smallest bucket that holds M; the buckets go up to 768 rows, where the prefill op
takes over, see below). Its epilogue all-reduces the tile it computed:

**The exchange.** Each workgroup stages its C tile in LDS, then stores every
4-value piece of the tile's valid rows into its slot of every peer's inbox as one
16-byte line `(v0v1, flag, v2v3, flag)`, at system scope. It then polls its own
inbox for the peers' lines of the same tile until both flags of each carry this
call's (up to the bucket's `poll_group` lines and all their peers in flight at
once, with 8-byte system-scope atomic loads), sums the partials in fp32 and
stores the bf16 result into its own `out`. The flags are the data's completion signal: no
barrier, no second kernel. Ranks may round the sum differently (the order of the
partials differs by rank).

A bucket's `DecodeConfig.transport` picks the format: `0`, the one-shot above;
`2`, the same lines in two rounds (each tile's columns split into one part per
rank; rank `p` receives part `p` from every rank, sums it, stores the sum and
sends it to every rank), half the bytes for a second round trip, used where the
bytes dominate; `1`, plain packs then one flag per sender after the packs are
stored (kept behind the switch, not a default). `plain_counter` reads and writes
the flag counters without waiting for them.

**The flags.** Workgroup `g` owns one inbox region per sender and bank and a
counter that only it touches; a call's flag is the counter plus one (never 0, a
cleared line), its bank the flag's parity. All ranks make the same calls, so
workgroup `g` counts alike everywhere, and a line left in a bank from an earlier
call carries an older flag. State starts at zero and only grows, so calls capture
in graphs; the counters may wrap.

**The grid** must be resident at once: a workgroup waits for its peers' copies of
its tile. The op checks a call's largest grid against the device's CUs.

Tests: `tests/python/cco/test_gemm_ar_decode_gfx1250.py` (host-only layout and
config tests; on gfx1250 with two or more GPUs, `gemm_ar_decode_gfx1250_worker.py`
under torchrun against an fp32 reference).

## Any M: `GemmAllReduceAutoGfx1250Op`

One object for every M up to `m_max`: calls of up to `crossover` rows go to the
decode op, larger ones to the prefill op (`auto.py`; the default crossover is the
measured one for the model shape, `auto.DEFAULT_CROSSOVER`). The decode op needs its
launch resident at once: where it would not be at the default crossover (a wide `n`),
the op lowers the crossover to the largest decode bucket whose launch is, and it
refuses a given `crossover` that does not fit.

```python
from mori.ops.gemm_ar_gfx1250 import GemmAllReduceAutoGfx1250Op

with GemmAllReduceAutoGfx1250Op(comm, n=N, k=K, m_max=16384) as op:
    rows = op.padded_m(m)                         # m up to the crossover, whole 256-row
    out = op(a_fp8, a_scale, wq, wsq)[:m]         # groups above it; a has `rows` rows
```

Both ops take the same operands, so one weight preparation serves both. A call
routes on `a.shape[0]`: pad the activation to `padded_m(m)` rows before
quantising (the decode op takes any row count, so nothing changes up to the
crossover). Each op keeps its own window (the decode op's sized for `crossover`
rows) and returns a view of it; calls to both can be captured in one graph. The
routing is a comparison on the host: a graph holds only the routed op's kernels.

Tests: `tests/python/cco/test_gemm_ar_auto_gfx1250.py` (host-only padding tests;
on gfx1250 with two or more GPUs, `gemm_ar_auto_gfx1250_worker.py`: both sides of
the crossover, a graph holding a call to each op, back-to-back calls switching
op).
