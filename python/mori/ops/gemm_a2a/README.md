# mori.ops.gemm_a2a — fp8 or bf16 GEMM fused with an all-to-all

Measurements for `mori.ops.gemm_a2a`, the column-sharded all-to-all fused into
the epilogue of mori's 8-wave fp8 GEMM (`GemmA2AOp`), and of its 8-wave bf16
GEMM (`compile_bf16_gemm_a2a`; see "BF16 — MiniMax-H3's QKV at P=8" below) or
4-wave one (`compile_bf16_gemm_a2a_4w`, `waves=4`; "BF16 on four waves").

## What the operator is

Every rank holds its own `A [M, K]` and a replicated `B [N, K]`, computes the
whole `C = A @ B.T`, and sends column block `j` to rank `j`. Rank `d` ends up
with `[world*M, shard_n]` bf16, source rank `r` at rows `[r*M, (r+1)*M)`.

The shape it is aimed at is a QKV projection under Ulysses sequence
parallelism: `K` is the hidden size, `N` the QKV width, `s = N/P` the per-rank
head shard, and **`M = S/P`** — so sweeping `M` is sweeping the sequence length.

| mode | what it does |
|---|---|
| `gemm-only` | the GEMM alone, to size the ceiling |
| `split-sdma` | `gemm()` into `[dst][M][shard_n]`; one SDMA push per destination |
| `split-rccl` | the same staging GEMM; then `all_to_all_single` |
| `fused-sdma` | C staged per destination, pushed by the copy engine per chunk |

`split-sdma`, `split-rccl` and `fused-sdma` share a GEMM byte for byte, so the
differences between them are transport and nothing else. Two LSA transports --
`split-lsa` (a copy kernel storing into the peers) and `fused-lsa` (the
epilogue doing so itself) -- were measured and removed: they lose to the copy
engines (below).

## Tile

`layout.default_block_m(m, n, quant, world_size=, k=)` picks the GEMM tile, and
the bench uses it unless `--block-m` is given:

* **mxfp8: 256x256**, always. The packed A scale puts a lane's four M tiles in
  one dword and picks the byte with the MFMA's `opsel`, which is four tiles only
  at `BLOCK_M=256`.
* **ptpc: 256x256 when that gives at least two waves of tiles, else 128x256.**
  256x256 moves a third less A+B per output element; below two waves its last
  wave runs on a fraction of the CUs and that costs more than the reuse saves.
  A link-bound call takes 128x256 up to 8 waves of 256x256 tiles (below:
  "A tile rule for link-bound calls").
* **bf16: 256x256**, always (`BF16_BLOCK_M`). Its 256x256 tile runs at
  hipBLASLt's speed and the 128-row one does not (below: "BF16 — MiniMax-H3's
  QKV at P=8"). The tile need not divide `m`: the last row tile may be partial.
* **blockscale: 128x256.** Its per-K-block promotion doubles the accumulators
  and 256x256 spills (`gemm_ar/op.py`).

The ptpc rule was measured, not assumed — every ptpc cell below was also run at
the tile the rule did *not* pick (`sweep_inproc.py --alt-tile`):

| model | M | waves at 256x256 | picked | gemm-only 128 | gemm-only 256 | best fused 128 | best fused 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 70B | 2048 | 1.25 | **128** | **151** | 159 (+5%) | **203** | 210 (+3%) |
| 70B | 4096 | 2.50 | 256 | 264 | 257 (-2%) | 349 | **328** (-6%) |
| 70B | 8192 | 5.00 | 256 | 524 | 451 (-14%) | 640 | **578** (-10%) |
| 70B | 16384 | 10.00 | 256 | 1359 | 918 (-32%) | 1737 | **1138** (-35%) |
| 405B | 2048 | 2.25 | 256 | 618 | 502 (-19%) | 729 | **568** (-22%) |
| 405B | 4096 | 4.50 | 256 | 1157 | 899 (-22%) | 1330 | **989** (-26%) |
| 405B | 8192 | 9.00 | 256 | 2301 | 1699 (-26%) | 2645 | **1858** (-30%) |
| 405B | 16384 | 18.00 | 256 | 4576 | 3383 (-26%) | 5307 | **3678** (-31%) |

The picked tile has the faster fused path in all eight cells. 128x256 was the
ptpc default before this table existed; it was inherited from `gemm_ar`'s
blockscale path, where it is a spill limit, and under ptpc it has no such
reason.

The rule was fitted at P=8 and does not carry over to P=4 unchanged: on
MiniMax-M3's QKV at P=4 ([below](#against-aiter-6689--minimax-m3-qkv-at-p4))
128x256 has the fastest fused arm at every M, 1–7% ahead of the 256x256 the
rule picks at M=4096 and 8192.

## Conditions

8x MI355X (gfx950), one node (`crsuse2-m2m-v3-095`, 2026-10-28), nothing else
on it, fp8 e4m3 in / bf16 out, FlyDSL 0.4.0, torch 2.12.0+rocm7.14.0.

**Timing.** Every case of a table runs in one process on one communicator
(`sweep_inproc.py`). A case replays its CUDA graph back to back, 50 launches
to a batch with an event between each, until at least 3 s (8 s for the last
ptpc round and the mxfp8 rounds) and 100 launches have run; the number is the
median launch-to-launch gap, max over ranks. The GPU never waits on the host,
so there is no per-launch submit gap in the number. That makes small-M cells a
few percent faster than in this file's earlier tables, which timed each launch
with its own sync; the fused-vs-split margins moved by at most two points.

**Three rounds per configuration, interleaved.** Every configuration is measured
once per round and the rounds repeat, alternating direction, so machine drift
lands inside each configuration's own samples where the spread shows it, rather
than between the things being compared.

Spread across rounds is 0.0–3.3% on every ptpc configuration, and all 192 ptpc
samples validated against a host reference on every source rank.

> **This protocol is not optional here, and the cost of skipping it was most of
> a day.** A neighbour on the box is worth 9% on a *pure GEMM* — a kernel that
> communicates nothing — and it is not a uniform slowdown: with company, 70B's
> best chunk count measured as 2 with a 4.3% margin; alone, it is 4 with a 9.2%
> margin. The ranking changes, so a contaminated table cannot be rescued by
> scaling it. Earlier sweeps in this file's history were grouped by
> configuration rather than interleaved, and one cell measured 5153us four
> times running and 3508us four times running with a byte-identical kernel and
> an identical config; nothing in the code explained it and nothing needed to.

## Results

### PTPC — Llama-3.1-70B / Qwen2.5-72B — `N=10240 K=8192` (s=1280)

| M | S | tile | gemm-only | split-sdma | split-rccl | best fused | vs split | vs rccl |
|---:|---:|---|---:|---:|---:|---|---:|---:|
| 2048 | 16k | 128×256 | 151 | 244 | 344 | **203** `c4` | 16.6% | 40.9% |
| 4096 | 32k | 256×256 | 257 | 441 | 513 | **328** `c8` | 25.5% | 36.0% |
| 8192 | 64k | 256×256 | 451 | 813 | 930 | **578** `c4` | 28.8% | 37.8% |
| 16384 | 128k | 256×256 | 918 | 1619 | 1824 | **1138** `c8` | **29.7%** | 37.6% |

### PTPC — Llama-3.1-405B — `N=18432 K=16384` (s=2304)

| M | S | tile | gemm-only | split-sdma | split-rccl | best fused | vs split | vs rccl |
|---:|---:|---|---:|---:|---:|---|---:|---:|
| 2048 | 16k | 256×256 | 502 | 681 | 738 | **568** `c8` | 16.6% | 23.1% |
| 4096 | 32k | 256×256 | 899 | 1204 | 1303 | **989** `c8` | 17.9% | 24.1% |
| 8192 | 64k | 256×256 | 1699 | 2280 | 2457 | **1858** `c8` | 18.5% | 24.4% |
| 16384 | 128k | 256×256 | 3383 | 4694 | 4998 | **3678** `c8` | **21.6%** | 26.4% |

All modes agree to the digit on relL2 — 1.66e-3, fp8's own floor at these
operands — so the transports write identical bytes and the numbers above are
comparing the same computation.

### MXFP8 — 256x256

Same node and run as the ptpc tables, two rounds, spread 0.0–2.3%, all 80
samples validated.

| M | S | gemm-only | split-sdma | split-rccl | best fused | vs split | vs rccl |
|---:|---:|---:|---:|---:|---|---:|---:|
| **70B** | | | | | | | |
| 2048 | 16k | 182 | 282 | 382 | **230** `c4` | 18.3% | 39.8% |
| 4096 | 32k | 289 | 465 | 560 | **369** `c4` | 20.6% | 34.1% |
| 8192 | 64k | 545 | 861 | 1001 | **651** `c4` | 24.4% | 35.0% |
| 16384 | 128k | 1121 | 1798 | 2000 | **1374** `c8` | **23.6%** | 31.3% |
| **405B** | | | | | | | |
| 2048 | 16k | 603 | 761 | 828 | **676** `c8` | 11.2% | 18.4% |
| 4096 | 32k | 1065 | 1333 | 1456 | **1174** `c8` | 11.9% | 19.3% |
| 8192 | 64k | 1989 | 2619 | 2792 | **2198** `c8` | 16.1% | 21.3% |
| 16384 | 128k | 4016 | 5332 | 5692 | **4395** `c8` | **17.6%** | 22.8% |

At the same 256x256 tile, mxfp8's GEMM is **13–22% slower** than ptpc's in
every cell (405B M=16384 gemm-only 4016 vs 3383us), and its best fused path
10–21% slower. An earlier version of this file read an mxfp8 table as "mxfp8 is
faster than ptpc at large M"; that comparison ran ptpc at 128x256 and mxfp8 at
256x256, so it was the tile, not the format. The gap is the scale loads
stalling the tile prefetch — loads retire in order, so a scale load issued
after the prefetch waits behind it. mori #857 prefetches the scales one K step
ahead in `gemm_ar`'s fused kernel; this operator's GEMM does not have that
yet, and this table is without it.

### The full mode table at one cell, `M=2048` — earlier run, 128x256

Taken on the earlier node with ptpc at 128x256; not re-measured. It is kept for
the modes the model tables do not carry: `c2`, and the two LSA transports, which
this table is the reason for removing.

| | 70B | | 405B | |
|---|---:|---:|---:|---:|
| | us | comm | us | comm |
| `gemm-only` | 180.4 | — | 686.9 | — |
| `fused-sdma --chunks 4` | **245.3** | 29.5 | 816.0 | 60.8 |
| `fused-sdma --chunks 8` | 256.2 | 36.1 | **802.0** | 37.0 |
| `fused-sdma --chunks 2` | 258.2 | 55.6 | 847.0 | 92.6 |
| `split-sdma` | 270.2 | 100.4 | 831.3 | 171.8 |
| `split-lsa` | 271.2 | 101.2 | 856.3 | 186.3 |
| `fused-lsa` | 288.2 | — | 915.0 | — |
| `split-rccl` | 298.4 | 126.5 | 890.6 | 230.2 |

"comm" is `total - gemm` **measured in the same run**. On the fused rows it is
the *unhidden tail*, not wire time — the transfer is inside the GEMM — so it is
comparable across fused configurations but not against the split ones.

## Against aiter #6689 — MiniMax-M3 QKV at P=4

aiter #6689 fuses the same operation for MiniMax-M3's QKV projection under
Ulysses SP4 (its `sp_qkv` large path): `K=6144`, and per destination either Q|K|V
(**dense**, 2304 columns, `N=9216`) or Q|K|V|IQ|IK (**indexer**, 2560 columns,
`N=10240`). aiter computes the indexer's IK once and sends it to every rank;
mori can only express that with IK's 128 weight rows replicated per destination,
so on the indexer case mori does 3.9% more GEMM work than aiter.

Measured against aiter's current head (474128f), whose shipped profile selects
its r13 kernels for every large row. aiter's side was timed through its public
plan API -- `SpQkvLarge.run` with the profile-selected parameters, i.e. its GEMM,
SDMA exchange and `quiet_ready` -- and mori's with `sweep_inproc.py --suite
minimax`. Both sides: CUDA graph replay, back to back with an event between
launches, median launch gap, max over ranks, GPUs 0-3 of one node, three
interleaved rounds (spread <= 0.4%), every result validated at 1.66e-3. These
numbers come from the review of this PR (8x MI355X, ROCm 7.14 CI image, FlyDSL
0.4.0); times in us:

| case | M | aiter r13 | mori, `GemmA2AOp` default | vs aiter | mori, best arm | vs aiter |
|---|---:|---:|---|---:|---|---:|
| dense | 2048 | 247.0 | 242.4 `128 c8` | -1.8% | **231.8** `128 c4` | -6.2% |
| dense | 4096 | 439.3 | 431.0 `256 c8` | -1.9% | **404.4** `128 c8` | -7.9% |
| dense | 8192 | 778.1 | 751.7 `256 c8` | -3.4% | **747.2** `128 c16` | -4.0% |
| indexer | 2048 | 289.6 | 259.5 `128 c8` | -10.4% | **248.6** `128 c4` | -14.2% |
| indexer | 4096 | 475.2 | 467.4 `256 c8` | -1.6% | **438.8** `128 c8` | -7.7% |
| indexer | 8192 | 870.6 | 825.4 `256 c8` | -5.2% | **814.9** `128 c16` | -6.4% |

"vs aiter" is negative where mori is faster. For scale, dense `gemm-only` is
117.5 / 195.7 / 336.0us and dense `split-rccl` 325.3 / 602.7 / 1131.3us at
M = 2048 / 4096 / 8192 (this file's own run).

mori is ahead in every cell, by 1.6-10.4% with the operator's own picks and
4.0-14.2% with the best arm, and that is with the indexer doing 3.9% more GEMM.
An earlier run here against aiter's r11 kernels, through a standalone harness
and the two configurations its profile listed per shape, agreed within about a
point. The defaults leave time on the table at P=4 -- up to 6.6% (dense and
indexer M=4096): 128x256 wins at every M (the tile rule was fitted at P=8), and
at M=2048 four chunks beat the eight that `default_chunks` picks. A
world-size-aware rule is left for a follow-up. (The tile part of it is below, "A
tile rule for link-bound calls".)

## One chunk per wave, and a relaxed chunk counter

The tables above ran the fused path with even chunks (`default_chunks`) and an
`acq_rel` chunk counter. Its defaults are now `chunk_rule="waves"` and
`ctr_order="monotonic"`. The earlier ones stay selectable:
`chunk_rule="even"` and `ctr_order="acq_rel"`. An explicit `chunks=` still
means that many even chunks, up to 16: a fused chunk plan holds no more
(`MAX_PLAN_CHUNKS`), so a larger request is capped there before it is rounded
down to a divisor of the row tiles.

**One chunk per wave.** The fused GEMM runs one block per CU, so its tiles start
`num_cus` at a time and, all running the same K loop, finish about together:
tiles complete in waves. The tile order is M-major (a row tile's `N/256` tiles,
every destination's, are consecutive), so when wave `w` ends, the first
`(w + 1) * num_cus // (N/256)` row tiles are complete for every destination. A
chunk is posted by its last tile to finish. An even split posts a chunk that
straddles a wave boundary one wave later, together with rows that were complete
a wave earlier. `layout.waves_chunk_plan` cuts the chunks where the waves end:
each chunk is the rows one wave completes, posted when that wave ends. Above 16
waves it merges the adjacent pair with the fewest rows, never the first chunk
(it sets when the first put leaves) or the last (its transfer is the tail the
GEMM cannot hide).

For example, 70B at M=2048 has 16 row tiles of 40 tiles each, so 640 tiles make
2.5 waves on 256 CUs:

| | wave 0 ends | wave 1 ends | wave 2 ends (the GEMM ends) |
|---|---|---|---|
| complete row tiles | 0-5 (6 straddles) | 0-11 | 0-15 |
| `default_chunks` (c4) posts | 0-3 | 4-11 (4-5 waited a wave) | 12-15 |
| the wave rule posts | 0-5 | 6-11 | 12-15 |

The chunk count is the wave count: fewer chunks than `default_chunks` at small
M (3-5 against 4-8), more at large M (9-16 against 8; the table's "chunks"
column). With one chunk per wave, no two chunks of one destination are elected
at the same moment.

**A relaxed chunk counter.** Each block's thread 0 issues the system fence
(`cco_system_fence(1)`, after `wait_barrier(0)`) and then increments its chunk's
counter, so the fence is the release for the increment, in program order. The
thread that brings a counter to its target reads none of the tiles it counted:
the copy engine reads them, after the doorbell that thread rings once its
increment has returned. `acq_rel` wrapped the increment in its own
`buffer_wbl2` / `buffer_inv` on every block, a second L2 writeback after the
fence's. (The fence has since gone too: the staged C is stored write-through,
"The publication" below.)

**Measured.** `sweep_inproc.py --arms ab` ran these arms, all at the op's tile:
- `default_chunks`' count with the `acq_rel` counter (before);
- the same count with the relaxed counter;
- the wave rule with the relaxed counter (after, the op's default).

Times are in us. Each is the median of three interleaved rounds, and every
sample was validated (relL2 1.66e-3).

| P | shape | M | tile | gemm-only | before | relaxed | after (chunks) | relaxed vs before | after vs relaxed | after vs before |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 70B | 2048 | 128 | 151.5 | 196.4 `c4` | 189.3 | 187.4 (3) | -3.6% | -1.0% | **-4.5%** |
| 8 | 70B | 4096 | 256 | 254.7 | 314.5 `c8` | 308.1 | 310.2 (3) | -2.0% | +0.7% | **-1.3%** |
| 8 | 70B | 8192 | 256 | 463.0 | 581.5 `c8` | 561.1 | 555.8 (5) | -3.5% | -0.9% | **-4.4%** |
| 8 | 70B | 16384 | 256 | 941.9 | 1117.2 `c8` | 1076.7 | 1071.6 (10) | -3.6% | -0.5% | **-4.1%** |
| 8 | 405B | 2048 | 256 | 503.7 | 563.8 `c8` | 554.6 | 552.1 (3) | -1.6% | -0.4% | **-2.1%** |
| 8 | 405B | 4096 | 256 | 918.9 | 996.4 `c8` | 981.6 | 978.9 (5) | -1.5% | -0.3% | **-1.8%** |
| 8 | 405B | 8192 | 256 | 1743.1 | 1875.1 `c8` | 1856.5 | 1851.7 (9) | -1.0% | -0.3% | **-1.2%** |
| 8 | 405B | 16384 | 256 | 3460.6 | 3718.0 `c8` | 3679.2 | 3624.7 (16) | -1.0% | -1.5% | **-2.5%** |
| 4 | M3 dense | 2048 | 128 | 115.8 | 221.5 `c8` | 218.0 | 218.4 (3) | -1.6% | +0.1% | **-1.4%** |
| 4 | M3 dense | 4096 | 256 | 193.4 | 410.4 `c8` | 407.0 | 407.8 (3) | -0.8% | +0.2% | **-0.6%** |
| 4 | M3 dense | 8192 | 256 | 337.2 | 730.3 `c8` | 727.7 | 727.4 (5) | -0.4% | 0.0% | **-0.4%** |
| 4 | M3 indexer | 2048 | 128 | 117.7 | 238.7 `c8` | 235.2 | 235.6 (3) | -1.5% | +0.2% | **-1.3%** |
| 4 | M3 indexer | 4096 | 256 | 196.7 | 446.6 `c8` | 443.8 | 444.0 (3) | -0.6% | 0.0% | **-0.6%** |
| 4 | M3 indexer | 8192 | 256 | 351.2 | 804.4 `c8` | 802.1 | 801.9 (5) | -0.3% | 0.0% | **-0.3%** |

- **The relaxed counter is most of the gain.** It is faster in every cell: by
  2.0-3.6% at 70B and 1.0-1.6% at 405B, whose blocks run twice as long
  (K=16384) per epilogue, and by 0.3-1.6% at P=4.
- **The wave rule adds up to 1.5%, and loses 0.7% at 70B M=4096.** There it
  posts the same rows at the same wave ends as `c8`, but in three puts instead
  of eight. The last, partial wave is one chunk of four row tiles, where `c8`
  posts two. The blocks of a wave start in dispatch order, so they finish a
  little apart, and `c8`'s first half of that wave leaves a few us earlier.
  The rule's model, a wave's blocks ending together, does not see this. The
  difference is the same in all three rounds (2.1-2.3us).
- **The largest wave gain is 405B M=16384 (-1.5%).** There the even split's
  last chunk is eight row tiles and the wave rule's is four, so the tail the
  GEMM cannot hide halves.
- **At P=4 the wave rule is level (within 0.2%).** The link is the bottleneck
  from the first wave on, and both rules post the first wave's rows when it
  ends; once the link is busy, when later rows become ready does not matter.

Conditions: one node of 8x MI355X, 2026-12-01, image
`rocm/mori-dev:sglang-0.5.24-rocm10-mi35x-k31pro-de0f491-umbp-v4-moripd-opt4r2-20261114`
(ROCm 10.0.0, torch 2.11.0+rocm10.0.0, FlyDSL 0.4.2). Timing is as in
Conditions above, three rounds of at least 3 s per arm; P=4 ran on GPUs 0-3.

The mori under the measurement had one more change, applied to the build only:
the lone-COPY fix for ROCm/mori#1083's back-to-back SDMA packets (cco.hpp posts
a put without signals as two COPY packets instead of one). Without it, a run of
one COPY packet that is rung within microseconds of the next run on the same
queue can wedge the copy engine. Even chunks do this whenever two chunks of one
destination are elected together; on #1083 without the fix, 70B M=2048 with
`--chunks 8` hung in 2 of 2 launches. The `before` and `relaxed` arms run even
chunks, so the measurement applied the fix. The wave rule elects one chunk per
destination per wave; without the fix it ran without a hang: 10 s per cell at
70B (P=8) and M3 dense (P=4), M=2048-8192, and two launches of 60 s each at 70B
M=2048 and 4096 and M3 dense M=2048.

With the fix, one launch of the P=4 sweep stopped making progress in
`M3 dense M=4096 c8` with the relaxed counter and was ended by its timeout after
70 minutes. That arm then completed in four fresh launches of 20 s each, as did
`c8 acq_rel` (four) and the wave rule (two), and the resumed sweep finished. The
cause was found later in the bench, not the operator: its stream timing stopped
on each rank's own clock, and once in a while one rank ran one batch more than
its peers and waited in a barrier for them ("The bench's stream timing", below).

## A tile rule for link-bound calls, and the boundary schedule

Two more of the fused path's defaults, both rules rather than per-shape picks.

**128x256 when the link bounds the call.**
- A row of C takes `2*n*k` FLOPs to compute and `n/world_size*2` bytes per link to
  send. So the call is link-bound when `world_size * k` is below the GEMM's FLOP
  rate over one link's SDMA rate: about 40000 on MI355X (`layout.LINK_BOUND_WK`,
  ~2.2 PFLOP/s over ~55 GB/s). MiniMax-M3 at P=4 is 24576, 70B at P=4 32768, and
  8B at P=8 32768.
- In such a call the link is the critical path from the first put on, and the
  first put waits for the GEMM's first wave, which a 128-row tile ends sooner.
- `default_block_m` therefore takes 128x256 for such a call up to 8 waves of
  256x256 tiles (`LINK_BOUND_MAX_WAVES`). Past that, the 128-row GEMM is slow
  enough, and long enough on the memory the copy engines share, that 256x256 wins.

**The boundary schedule.**
- In the kernel's order, XCD `x` computes destination slot `x % P`, so each XCD
  streams one destination's B. Its last wave usually ends mid-row, and the
  transfer of that wave's rows is the tail the GEMM cannot hide.
- `layout.boundary_schedule` keeps about half of the last wave's row tiles,
  whole, on the XCDs of each remote destination.
  - The tiles of the row that would straddle move into the own-destination XCDs'
    wave before the last.
  - As many own-destination tiles, which are never sent, take their place.
  - The chunk plan follows the order's waves (`layout.order_chunk_plan`).
- The order is a table in the window, one u32 per block, which the kernel reads
  once per block.
- `schedule="auto"`, the default, uses it where every measured cell gained:
  `world_size * k >= 60000` and at least 5 waves of tiles
  (`layout.default_schedule`). `"boundary"` and `"rotated"` force either order.
- The table is written on the first call of an M, so that call must not be under
  CUDA graph capture. The op raises if it is.

**Fitting the rules** (`sweep_inproc.py --arms tiles`). The sweep ran both tiles
with one chunk per wave, and the boundary schedule at the rule's tile, at
M=2048-16384, three interleaved rounds, all validated. First, the tile:

| P | shape | world*K | M=4096: 128 / 256 | M=8192 | M=16384 | 256x256 waves |
|---:|---|---:|---:|---:|---:|---|
| 4 | 70B | 32768 | **425.3** / 462.1 | **785.7** / 821.8 | 1662.7 / **1548.4** | 2.5 / 5 / 10 |
| 4 | M3 dense | 24576 | **378.2** / 407.0 | **698.6** / 727.4 | 1389.8 / **1380.7** | 2.25 / 4.5 / 9 |
| 4 | M3 indexer | 24576 | **414.9** / 443.7 | **770.5** / 801.3 | 1531.3 / **1522.1** | 2.5 / 5 / 10 |
| 8 | 8B | 32768 | **156.2** / 174.3 | **265.2** / 281.9 | **478.4** / 497.9 | 1.5 / 3 / 6 |
| 8 | Qwen3-32B | 40960 | **241.0** / 257.1 | 449.8 / **437.3** | 871.4 / **800.0** | 2.5 / 5 / 10 |

- 128 won up to 6 waves of 256x256 tiles, and lost or tied at 9-10; hence the cap
  of 8.
- Qwen3-32B at P=8 sits just above `LINK_BOUND_WK` and keeps the P=8 rule. That
  leaves its M=4096 cell 6.3% slower than 128 would be; catching it would take a
  per-M model, not a threshold.
- 70B and 405B at P=8, and 405B at P=4, are well above the threshold. There 256
  won from two waves on, as the P=8 rule says.

Second, the boundary schedule against the kernel's order, at the rule's tile:

| P | shape | world*K | M=2048 | M=4096 | M=8192 | M=16384 |
|---:|---|---:|---:|---:|---:|---:|
| 8 | 70B | 65536 | -2.5% | +1.0% | **-1.6%** | **-1.0%** |
| 8 | 405B | 131072 | — | -0.1% | **-1.3%** | **-0.7%** |
| 4 | 405B | 65536 | — | — | **-0.9%** | **-0.8%** |
| 8 | Qwen3-32B | 40960 | +3.3% | 0.0% | 0.0% | +0.1% |
| 8 | 8B | 32768 | — | — | +1.3% | +0.1% |
| 4 | 70B, M3 dense, M3 indexer (128x256) | 24576-32768 | +0.2..+0.3% | 0.0..+0.2% | +0.1..+0.6% | 0.0..+0.3% |

"—" means the schedule does not apply. The six bold cells are the rule's
region. Outside it the schedule is mixed, so `auto` does not use it there.

**Confirmed in a fresh launch** (`sweep_inproc.py --arms confirm`). The op's
fused defaults before this change (the P=8 tile rule, the kernel's order) and
after it, on the same eight shapes at M=2048-16384, three interleaved rounds:

| P | shape | M | before (us) | after (us) | change | what changed |
|---:|---|---:|---:|---:|---:|---|
| 4 | 70B | 4096 | 462.6 | 425.2 | **-8.1%** | 128x256 |
| 4 | 70B | 8192 | 821.4 | 793.2 | **-3.4%** | 128x256 |
| 4 | M3 dense | 4096 | 407.8 | 379.0 | **-7.1%** | 128x256 |
| 4 | M3 dense | 8192 | 728.6 | 699.5 | **-4.0%** | 128x256 |
| 4 | M3 indexer | 4096 | 443.1 | 414.4 | **-6.5%** | 128x256 |
| 4 | M3 indexer | 8192 | 802.3 | 770.4 | **-4.0%** | 128x256 |
| 8 | 8B | 8192 | 282.8 | 265.0 | **-6.3%** | 128x256 |
| 8 | 8B | 16384 | 498.4 | 479.7 | **-3.8%** | 128x256 |
| 8 | 70B | 8192 | 551.0 | 539.0 | **-2.2%** | boundary schedule |
| 8 | 70B | 16384 | 1089.7 | 1072.6 | **-1.6%** | boundary schedule |
| 8 | 405B | 8192 | 1847.4 | 1821.5 | **-1.4%** | boundary schedule |
| 8 | 405B | 16384 | 3609.7 | 3584.3 | **-0.7%** | boundary schedule |
| 4 | 405B | 8192 | 1885.0 | 1871.1 | **-0.7%** | boundary schedule |
| 4 | 405B | 16384 | 3641.2 | 3609.8 | **-0.9%** | boundary schedule |

- Every changed cell was faster in each of the three rounds.
- The other 18 cells run the same configuration before and after. Their medians
  differ by -0.28% to +0.04%, which is this table's noise.

Conditions: one node of 8x MI355X, 2026-12-02, with the image and timing of the
previous section, before and with this change. One launch of the fitting sweep
at P=8 stopped making progress in `8B M=4096 256x256`, under one chunk per wave
and the kernel's order, and was ended by its timeout. The resumed sweep ran that
arm first and finished, and the confirmation sweeps finished in one launch each.
This stall had the same cause as the previous section's (next section).

## The bench's stream timing

`--timing stream` (`sweep_inproc.py`'s mode) replays a case's graph in batches
of 50 launches, for about `MIN_SECONDS`. Until 2026-12-02 each rank stopped on
its own clock, after the first batch to end past `MIN_SECONDS`. That was wrong:
- every fused call ends in a cross-rank barrier, so every rank has to launch the
  same number of calls;
- when `MIN_SECONDS` fell between two ranks' elapsed times at a batch's end, one
  rank launched one batch more;
- that batch waited in its barrier for peers that had left the loop and were
  waiting for it in `comm.barrier()`, so the sweep stalled for good.

Both stalls above were this. The ranks' clocks agree to a few us at a batch's
end, with occasional jitter of a few hundred us, against batches of 6-250 ms. So
it took a few hundred to a few thousand cases to hit, most likely at the
shortest batches.

How the cause was confirmed, on 8x MI355X:
- **Forced.** One rank's `MIN_SECONDS` was raised by 0.5 s, on 70B M=2048. The
  sweep stalled every time:
  - that rank sat in its 316th batch's `synchronize`;
  - the other seven had run 315 batches and sat in `comm.barrier()`;
  - every SDMA queue was idle.
- **Ruled out.** Soaks of about 1700 cases, each pass compiling every kernel
  fresh, showed nothing else stalling.

`_stream_batches` now times the first batch and runs the maximum over the ranks
of the batch count each asks for (a gloo all_reduce), on every rank;
`a2a_gemm`'s bench does the same. With the same 0.5 s skew the case completes, and
a confirmation sweep on the fixed bench matched the earlier one (median +0.21%).

## The publication: write-through staging, no fence

A block counts its tile toward a chunk only once the tile's C is where the copy
engine reads it: memory, not the CU's L2. Until 2026-12-14 the staging stores
were cached, and thread 0 of every block ran a system fence before the count
(`cco_fusion_gemm_a2a_tile_done`, `__threadfence_system()`): on gfx950 a
`buffer_wbl2 sc0 sc1` and a `buffer_inv sc0 sc1` of the XCD's L2. The fused
kernel runs one tile per block, so that was one writeback and invalidate per
tile, or per 128-row granule when the last row tile is partial: 3,256 / 3,168 /
9,416 per call at MiniMax-H3's M = 4736 / 9216 / 13696 (5 / 10 / 15 s of
1344x768 video at Ulysses 8).

The default now stores the staged C write-through and fences nothing
(`peer_uncached=True, fence="none"`):
- The epilogue's 16 `buffer_store_dwordx4` per tile carry `sc0 sc1`.
- The `s_waitcnt vmcnt(0)` that retires the block's stores before thread 0
  counts the tile now waits until they are in memory.
- The block whose count completes the chunk rings the doorbell after its count
  returns, and the copy engine reads memory after the doorbell.
- A tile's tail is `s_waitcnt vmcnt(0)`, `s_barrier` and the relaxed counter
  add. That is how hipBLASLt's fused GemmA2A publishes its tiles too: `sc1`
  stores, a wait, a barrier, an atomic.
- The submit lock's agent-scope acquire and release (`buffer_inv sc1`,
  `buffer_wbl2 sc1`) stay. Only the block that posts a chunk runs them.

The earlier publication stays selectable: `peer_uncached=False,
fence="leader"`. `fence` takes the other `PRODUCER_FENCES` values too. Cached
stores with `fence="none"` are refused when the op's window is cached
(`CCO_UNCACHED_WINDOW=0`); write-through needs nothing from the window. The
Triton GEMM (`--gemm-impl triton`, `compile_triton_gemm_a2a`) takes the same
two options, with the same defaults on gfx942 and gfx950: its fused C store is
Triton's `.wt` store, `sc0 sc1` there. Each compiled kernel is checked before
it first runs: its C stores have to be buffer stores (no `tt.store` left in
its TTGIR) and every buffer store `sc0 sc1`. Where they are not, a defaulted
`peer_uncached` falls back to cached stores with the given fence, or the leader
fence, with a warning; `peer_uncached=True` or `fence="none"` raises. On other
GPUs it defaults to cached stores and the leader fence. The benchmark refuses
cached stores with `--fence none` on a cached window, as the op does, the
Triton GEMM's cached default included.

**Measured.** `sweep_inproc.py --arms publish` runs four arms at the op's tile,
chunk rule and schedule:
- the staging GEMM alone;
- the fenced publication (before);
- write-through (after);
- write-through with thread 0's system-scope release added (`wt + release`,
  `gemm_ag`'s default publication).

All four ran in one process per suite on one bare-metal node of 8x MI355X, on
2026-12-17: torch 2.11.0+rocm10.0.0 and FlyDSL 0.5.5. Timing is as in
Conditions. MiniMax-H3 (bf16) ran three interleaved rounds and the models
(ptpc) two. Values are medians in us; the derived columns are computed from the
rounded medians. The spread over rounds was at most 1.1%, and every sample
validated (relL2 1.66e-3).

| shape | M | tile, chunks | staging GEMM | before | after | wt + release | after vs before | tail over the GEMM, before -> after |
|---|---:|---|---:|---:|---:|---:|---:|---|
| H3 QKV (bf16) | 4736 | 256, 7 | 871.9 | 970.9 | 926.6 | 955.4 | **-44.3 (-4.6%)** | 99.0 -> 54.7 |
| | 9216 | 256, 13 | 1659.6 | 1763.5 | 1719.2 | 1751.0 | **-44.3 (-2.5%)** | 103.9 -> 59.6 |
| | 13696 | 256, 16 | 2445.6 | 2644.8 | 2531.7 | 2601.7 | **-113.1 (-4.3%)** | 199.2 -> 86.1 |
| 70B (ptpc) | 2048 | 128, 3 | 150.2 | 193.0 | 186.2 | 189.5 | **-6.8 (-3.5%)** | 42.8 -> 36.0 |
| | 4096 | 256, 3 | 258.3 | 321.4 | 314.1 | 318.8 | **-7.3 (-2.3%)** | 63.1 -> 55.8 |
| | 8192 | 256, 5 | 468.0 | 542.9 | 529.9 | 538.4 | **-13.0 (-2.4%)** | 74.9 -> 61.9 |
| | 16384 | 256, 10 | 945.1 | 1076.8 | 1035.3 | 1072.4 | **-41.5 (-3.9%)** | 131.7 -> 90.2 |
| 405B (ptpc) | 2048 | 256, 3 | 513.4 | 566.3 | 556.0 | 563.7 | **-10.3 (-1.8%)** | 52.9 -> 42.6 |
| | 4096 | 256, 5 | 908.8 | 979.6 | 966.7 | 977.1 | **-12.9 (-1.3%)** | 70.8 -> 57.9 |
| | 8192 | 256, 9 | 1704.7 | 1801.0 | 1783.5 | 1792.8 | **-17.5 (-1.0%)** | 96.3 -> 78.8 |
| | 16384 | 256, 16 | 3389.2 | 3553.5 | 3523.8 | 3530.6 | **-29.7 (-0.8%)** | 164.3 -> 134.6 |

- **After is faster in every cell:** by 2.5-4.6% on H3's bf16 QKV, 2.3-3.9% on
  70B and 0.8-1.8% on 405B. 405B's longer K loop (K=16384) puts fewer tile
  tails into each microsecond of GEMM.
- **What the fence cost is the operation.** `wt + release` writes back an L2
  with no dirty C lines in it, yet takes back 23-89% of the gain (62-72% on
  H3). Only dropping the writeback recovers it.
- **On H3 the gain follows the fence count:** 44, 44 and 113 us at 3,256, 3,168
  and 9,416 fences per call, 12-14 ns of the call per fence. The tail over the
  GEMM roughly halves (99-199 to 55-86 us). The fence was most of the gap the
  "BF16" section below finds between the fused path and its staged GEMM, and
  all of the fused path's gap to hipBLASLt's fused GemmA2A. On the same node
  and inputs, with back-to-back timing, write-through is level with hipBLASLt's
  kernel at 5 s of video and 2.1-2.4% faster at 10 s and 15 s, where the fenced
  publication was 3.9% and 0.8-0.9% slower. That kernel needs the 2688-column
  shard padded to its 256-column tile (2816 columns, 4.8% more work); at equal
  width an earlier diagnostic build of this publication was within 1.7% of it
  either way.

**On four waves.** The 4-wave bf16 GEMM (`waves=4`, "BF16 on four waves")
takes the same publication: its C store and tail are the 8-wave kernel's.
`sweep_inproc.py --suite h3 --arms publish --waves 4` ran it on another node
of the same kind on 2026-12-21, followed by the same sweep on 8 waves, three
rounds each. The spread over rounds was at most 1.1%, except in the fused arms
on 4 waves at M = 4736, 1.8-2.5%, whose first round was the fastest; there
write-through's gain was 6.4-7.3% in each round. Values are medians in us:

| M | waves | staging GEMM | before | after | wt + release | after vs before |
|---:|---:|---:|---:|---:|---:|---:|
| 4736 | 8 | 880.8 | 975.8 | 920.8 | 958.6 | -55.0 (-5.6%) |
| | 4 | 845.2 | 965.7 | 895.6 | 939.1 | **-70.1 (-7.3%)** |
| 9216 | 8 | 1648.4 | 1764.1 | 1717.9 | 1745.4 | -46.2 (-2.6%) |
| | 4 | 1587.8 | 1727.1 | 1665.1 | 1712.8 | **-62.0 (-3.6%)** |
| 13696 | 8 | 2432.8 | 2634.6 | 2527.7 | 2598.6 | -106.9 (-4.1%) |
| | 4 | 2337.7 | 2629.6 | 2466.6 | 2560.9 | **-163.0 (-6.2%)** |

- Write-through takes 62-163 us off the 4-wave call, more than off the 8-wave
  one in the same runs (46-107 us): the fenced tail over the 4-wave GEMM was
  longer, 120.5-291.9 us against 95.0-201.8.
- With write-through on both, the 4-wave call is 2.4-3.1% faster than the
  8-wave one at these rows, and keeps 25-61 us of its GEMM's 36-95 us; fenced,
  it was 0.2-2.1% faster in these runs.

**Checked.** A cached cco window (`CCO_UNCACHED_WINDOW=0`) is where a missing
publication shows: a cached store stays in the L2 until something writes it
back, so the copy engine reads the previous call's data. On it,
`tests/python/cco/test_gemm_a2a_op.py` runs the default publication through
400 back-to-back calls at H3's QKV (bf16, M=4736, on 8 and 4 waves) and 70B's
(ptpc, M=4096),
alternating two input sets and comparing every output bit for bit with its
set's first. Cached stores with no fence should fail it: that is the test's
negative control, in bf16, and it skips on a machine where they pass, since
there the stress cannot tell. In a diagnostic run of the same check they failed
on all eight ranks in bf16, 6-212 of the 400 calls per rank, and on six of the
eight in ptpc, 1-14 calls, where the plain correctness check had passed in
ptpc; write-through and the earlier fence failed none. On the default uncached
window cached stores with no fence passed both checks, so `GemmA2AOp` refuses
them only on a cached window. The tests also run the earlier publication
(`correct/fused/*/fenced`).

## Reading the tables

**Fusing wins in all eight cells, and the margin grows with sequence length
on both shapes.** 70B: 16.6% → 25.5% → 28.8% → 29.7%; 405B: 16.6% → 17.9% →
18.5% → 21.6%. At larger M there is more GEMM after the first chunk completes
for its PUT to overlap with. The 128x256 tables in this file's history had 70B
peak at S=64k and fall back at 128k; at 256x256 the curve is monotone, so that
fall-back was a property of the 128x256 kernel.

**The tile is worth more than the fusion at large M.** At 70B M=16384, moving
ptpc from 128x256 to 256x256 takes the fused path from 1737 to 1138us (-35%),
against the 29.7% that fusion itself buys over `split-sdma`. Two things move
together: the GEMM is 26–32% cheaper at large M, and with half the blocks the
epilogue's per-block release fence and completion counter cost half as much —
the fused kernel alone (`--phase-split` compute) is 3.5% above `gemm-only` at
405B M=16384 with 256x256 against 11.1% with 128x256, and 11% against 19% at
70B M=16384.

**The best chunk count is `c8` almost everywhere.** 405B wants `c8` at every M;
70B is within 1% between `c4` and `c8` at M=8192 and prefers `c4` at M=2048.
Each chunk is a run of row tiles, so at 256x256 `c8` at M=2048 is one row tile
per chunk; going further cannot start the first PUT earlier, because a chunk
cannot complete before the GEMM wave that computes it does. The op now cuts one
chunk per wave instead (above).

**RCCL is last in every cell**, 23–41% behind the best fused path and 6–29%
behind `split-sdma`. That comparison is clean: `split-rccl` and `split-sdma`
run the same GEMM over the same bytes in the same layout. RCCL on the crsuse2
nodes is slower at small M than on the node of the 128x256 mode table below
(70B M=2048: 344 vs 298us), so the "vs rccl" column is not comparable across
the two.

**Fusing nearly eliminates the exposed transfer, and that bounds the win.** At
405B/M=16384 the communication drops 1372us → 176us, −87%, yet end to end the
gain is 21.6%. The GEMM is 95% of the fused total, so there is very little left
to hide. Of the remaining tail, about 90us is the last wave's chunk on the wire
and the rest is rank-to-rank skew in GEMM speed (`--timeline`).

**LSA loses to SDMA on this operator, so it was removed.** `split-lsa` reached
only ~60% of the 76.8 GB/s line rate where the copy engines reach ~75%;
`fused-lsa` was the slowest mode at both shapes. Ruled out as causes: grid size (24/48/80 blocks
within 0.6%), cache policy (`sc0|sc1` worth 1.7%), local memory bandwidth
(10.6us of an 88us gap), and the read layout — `split-lsa-staged` reads a
compacted slab instead of a strided `[M,N]`, moves 12% fewer bytes, and takes
the same time, so LSA's cost is its peer stores alone. gcnasm's independent
measurement of the same kind of store puts it at 46.1 GB/s per link against our
48.3, and its ATT capture found 99% of that time was stall. (Measured at
128x256, before the LSA paths were removed.) Not measured: small M, where a
copy engine's per-put cost dominates and LSA may be the better transport --
aiter #6689 uses peer stores below 256 rows per rank. The removed kernels are in
this branch's history.

## BF16 — MiniMax-H3's QKV at P=8

`kernels_fused_bf16.compile_bf16_gemm_a2a` is the fused path on a bf16 GEMM:
`gemm_ag`'s 8-wave bf16 mainloop (bf16 `A [M, K]` and `B [N, K]` as stored, no
preshuffle, no scales) with this op's destination map, staging store and tail,
at 128x128, 128x256, 256x128 or 256x256. `GemmA2AOp(quant="bf16")` runs it at
256x256 with the fused defaults below: `op(a, b)`, bf16 `a [M, K]` and the
weight `b [N, K]` as stored, no scales, `M` padded to 128 rows (`padded_m`).
The bench's `--quant bf16` and `tests/python/cco/test_gemm_a2a.py` call
`compile_bf16_gemm_a2a` directly.

The shape it was built for is MiniMax-H3's DiT under Ulysses-8: `K = 5376`,
`N = 21504` (q|k|v, 56 heads of 128 each), so a rank's shard is 2688 columns,
and `M = 3968 / 7808 / 11520` tokens per rank (5 / 10 / 15 s of 768p video).
Neither is whole 256-wide tiles -- the shard is 10.5 of them, M 15.5 and 30.5
-- and the bf16 kernel takes both:

* **A ragged shard** (`cfg.ragged_n`). A destination gets
  `ceil(shard_n / BLOCK_N)` column tiles and the last is shifted back to end on
  the shard's last column, so it recomputes and stores its neighbour's last 128
  columns again -- the same bytes, since every tile accumulates the same K
  steps in the same order. 2688 columns take 11 tiles where 10.5 would do:
  4.8% more tiles, which cost the GEMM 1–4% here (below).
* **A partial last row tile** (`cfg.partial_m`). Its rows past `M` load zeros
  and are not stored, and the tail counts that tile in 128-row granules
  (`A2aConfig.granule_plan()`), so the last chunk's put moves exactly the rows
  that exist.

The shard must still be whole 128-column granules and `M` whole 128-row
granules (2688 = 21 x 128, 3968 = 31 x 128).

**The tile is most of it.** At 256x256 the FlyDSL bf16 GEMM runs close to
hipBLASLt; at smaller tiles it does not. The GEMM alone in plain memory at
M = 11520: hipBLASLt (`torch.mm`) 1866 us, FlyDSL 256x256 1932, 256x128 2367,
128x256 2976, 128x128 3133 us. A first cut at 128x128 put the fused path at
about 1290 us at M = 3968, against 835 us at 256x256 below.

Measured on one node of 8x MI355X (bare metal; torch 2.11.0+rocm10.0.0, FlyDSL
0.4.2; 2026-12-11), stream timing as above, two interleaved rounds, the better
one shown (spread 0.0–2.9%). Every case validated against an fp32 reference
(relL2 1.66e-3), and `split-rccl`, `split-sdma` and the fused path received the
same bytes on every rank. The **torch path** is what SGLang runs around this
projection under Ulysses: `torch.mm` (hipBLASLt) into `[M, N]`, a copy into
`[dst][M][shard]`, then `all_to_all_single` (`bench_torch_ulysses.py`; same
node, same timing, two runs within 0.7%). Times in us:

| M | torch path | its torch.mm | gemm-only | split-rccl | split-sdma | fused | vs torch path |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3968 | 1266 | 664 | 740 | 1216 | 1096 | **835** | -34.1% |
| 7808 | 2467 | 1324 | 1405 | 2310 | 2098 | **1554** | -37.0% |
| 11520 | 3648 | 1943 | 2021 | 3388 | 3103 | **2215** | -39.3% |

"fused" is the op's default chunk rule and schedule (`--chunk-rule waves
--schedule auto`): one chunk per GEMM wave, 6 / 11 / 16 chunks, and the rotated
schedule, which `auto` picks here (`world_size * K` is below the boundary
schedule's region).

What is left, in three parts:

* `gemm-only` (the GEMM with a plain `[M, N]` C) is 4–11% slower than
  hipBLASLt at these shapes, its partial row tile included.
* Staged per destination, as the split modes and the fused path store C, the
  ragged shard adds 1–4%. In one process, in another run on this node,
  `gemm-staging` took 760 / 1439 / 2105 us against `gemm-only`'s 740 / 1426 /
  2023 us.
* The fused path is 73–121 us over that staged GEMM (834 / 1560 / 2217 us in
  the same run). Most of it was the system fence every tile ran before it
  counted; "The publication" above stores the staged C write-through instead,
  which halves it.

## BF16 on four waves

`GemmA2AOp(quant="bf16", waves=4)`, and the bench's `--waves 4`, run the bf16
GEMM of `kernels_fused_bf16_4w.compile_bf16_gemm_a2a_4w`: four waves of
128x128 each on the 256x256 tile, the design aiter's asm bf16 kernel
(`bf16gemm_bf16_tn_256x256`) and hipBLASLt's tuned solutions share at these
shapes, around the 8-wave kernel's walk, staging map, store and tail. Every C
element's MFMAs run in the 8-wave kernel's order, so the two return the same
bytes (`test_gemm_a2a.py` checks it plain and fused, and on each of the
mainloop's K paths), and the operator keeps its chunks and schedules. 8 stays
the default. The mainloop is `gemm_ar/_gemm_a16w16_4wave.py`, whose docstring
has the design below.

Measured at MiniMax-H3's `N = 21504` and `K = 5376`, P=8, on one node of 8x
MI355X (bare metal; torch 2.11.0+rocm10.0.0, FlyDSL 0.5.5; 2026-12-18), with
stream timing and the op's fused defaults (`--chunk-rule waves --schedule
auto`, which keeps the rotated schedule at every M here) with the publication
before write-through, cached stores and the leader fence; "The publication"
has both GEMMs with write-through at M = 4736 to 13696. The 8- and 4-wave
runs were interleaved, and each cell is the mean of two passes, which
differed by at most 1.2%. Every case validated against an fp32 reference
(relL2 1.66e-3), and in every cell the 4-wave GEMM landed the 8-wave bytes on
all 8 ranks. Times in us:

| M | gemm-only, 8 waves | gemm-only, 4 waves | Δ | fused, 8 waves | fused, 4 waves | Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 98.6 | 92.8 | -5.8% | 132.6 | 126.5 | **-4.6%** |
| 640 | 128.3 | 122.4 | -4.6% | 228.7 | 220.7 | **-3.5%** |
| 1024 | 220.8 | 212.3 | -3.8% | 288.3 | 280.9 | **-2.5%** |
| 2048 | 368.8 | 352.5 | -4.4% | 453.4 | 443.1 | **-2.3%** |
| 3072 | 516.5 | 492.6 | -4.6% | 642.8 | 623.7 | **-3.0%** |
| 4736 | 854.0 | 815.9 | -4.5% | 965.6 | 946.2 | **-2.0%** |
| 9216 | 1552.3 | 1484.9 | -4.3% | 1757.1 | 1722.8 | **-2.0%** |
| 13696 | 2317.3 | 2216.5 | -4.4% | 2637.5 | 2604.7 | **-1.2%** |

Up to M = 1024 the fused path keeps all of the GEMM's gain, 6-8 us; at
M = 2048 and 3072 it keeps 10-19 us of 16-24 us, and from M = 4736 on 19-34 us
of 38-101 us. On the GEMM alone in plain memory, one process per GPU (other
runs, on other nodes of the same kind), the 4-wave GEMM was 2.2-3.3% faster
than the 8-wave one on the same tile walk before its copies went into the
MFMAs' asm, at M 4736, 9216 and 13696 and at 9216 x 5376 x 7168; the copies'
asm took another 0.8-1.2% off.

What it took, each step timed on the GEMM alone:

* **Copies spread over the K tile.** Each wave issues 16 direct-to-LDS copies
  per K tile. Issued eight at a time, one every other MFMA in two of the four
  phases, by all four waves of a CU at once, each copy stalled about 50 cycles
  at issue in a thread trace (`rocprofv3 --att`). Four per phase, after MFMAs
  16, 20, 24 and 28, with the same waits, took 2.4-3.2% off the GEMM; where in
  the phase they go moved it by 0.5% at most.
* **Waits LLVM can see.** The phase waits and barriers are the `s_waitcnt` and
  `s_barrier` intrinsics, so LLVM's wait insertion counts them and drops its
  own redundant waits; after inline asm it keeps them. 0.3-0.5%.
* **The wave index in an SGPR** (`readfirstlane`), so a copy's LDS address
  (M0) is scalar arithmetic, without a `v_readfirstlane` and its `s_nop` per
  copy: 1.8-2.1%.
* **Accumulators in AGPRs** and operands in VGPRs, through inline-asm MFMAs:
  asm's register split. Through LLVM's MFMA intrinsic the mainloop compiled
  with some 650 AGPR<->VGPR copies per 1024 MFMAs; this way it has none. 428
  registers, one wave per SIMD, no scratch.
* **Copies in the MFMAs' asm.** Each mainloop copy is in one inline-asm
  statement with the MFMA before it, M0 an `{m0}` operand. LLVM counts no wait
  states across inline asm, so after an inline-asm MFMA it padded an `s_nop`
  before each copy of its own; in the MFMA's statement the MFMA is the wait
  state the copy needs after M0's write. Each half's descriptor starts at the
  half's first row, as in asm, so `soffset` is the K offset alone: 17 fewer
  SALU instructions per two K tiles, besides the 24 `s_nop`. 0.8-1.2% on the
  GEMM alone, the `s_nop` about 0.3% of it; asm's even copy spacing, one
  every 8 MFMAs, gave most of it back.

What is left: on the GEMM alone the asm kernel is still 0.4-1.7% faster at
`N = 21504`, with the same tile walk; in the same runs the kernel was 1.4-2.4%
behind it before the copies' asm. A K scan at M = 9216 puts about half of the
rest in the mainloop (0.6% per K tile) and half in the fixed cost, the
prologue and epilogue (about 6 us). asm's walk, N in groups of 32 tiles and
M-major within a group, is itself 1.0-2.7% faster than mori's XCD walk there,
for either GEMM, but the fused path cannot take it: a chunk is a band of rows,
which needs every N tile.

## Shape constraints

`validate()` takes a shard of whole 128-column granules
(`n % (world_size * 128) == 0`), at least one tile wide, and an `m` of whole
128-row granules. What a kernel stores is narrower:

* **The fp8 kernel, and so `GemmA2AOp` with an fp8 `quant`, stores whole tiles:**
  `n % (world_size * 256) == 0`, which for P=8 means **N must be a multiple of
  2048**, and `m % block_m == 0`. That is not an arbitrary tile rule: a
  destination's column run has to be a whole number of GEMM tiles or a tile
  straddles two destinations and its store cannot stay contiguous. The op
  checks N before it allocates, and `compile_fused_gemm_a2a` refuses a ragged
  shard or a partial row tile.
* **The bf16 kernel also takes a ragged shard and a partial last row tile**
  (above), and so do its 4-wave twin and `GemmA2AOp(quant="bf16")` on either:
  N a multiple of `world_size * 128` with a shard at least 256 wide, M a
  multiple of 128.

Checked against real QKV widths at P=8:

| model | K | N | s | fp8 kernel | bf16 kernel, 256x256 (`quant="bf16"`) |
|---|---:|---:|---:|---|---|
| Llama-3.1-8B | 4096 | 6144 | 768 | ok | ok |
| Llama-3.1-70B | 8192 | 10240 | 1280 | ok | ok |
| Qwen2.5-72B | 8192 | 10240 | 1280 | ok | ok |
| Qwen3-32B | 5120 | 10240 | 1280 | ok | ok |
| Llama-3.1-405B | 16384 | 18432 | 2304 | ok | ok |
| Qwen3-235B-A22B | 4096 | 9216 | 1152 | **rejected** | ragged, 4.5 tiles |
| MiniMax-H3 (DiT) | 5376 | 21504 | 2688 | **rejected** | ragged, 10.5 tiles |

Qwen3-235B has 4 KV heads, so `N = (64 + 2*4) * 128 = 9216` and `9216 / 2048`
is not an integer. The deeper constraint is that it has fewer KV heads than
ranks, so Ulysses at P=8 would have to replicate KV — the layout rule is that
condition showing up in this kernel, not a separate limitation.

Head alignment is exact for the others and needs no padding: 70B's `s = 1280`
is 8 q heads + 1 k + 1 v at 128 each, which is one whole GQA group per rank.

For the fp8 kernel `m` must also be a multiple of `block_m`; for ptpc
`default_block_m` picks 256 only when it divides `m`. The bf16 kernel takes any
`m` of whole 128-row granules at either tile height; at its default 256 the
last row tile may be partial.

## Reproducing

From the repository root:

```bash
# one cell (tile picked from the shape; pass --block-m 128|256 to force one)
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_a2a/bench_gemm_a2a.py \
  --mode fused-sdma --chunks 8 -m 16384 -n 18432 -k 16384 \
  --warmup 30 --iters 21 --phase-split

# the ptpc tables and the tile table; the mxfp8 table
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_a2a/sweep_inproc.py --suite models --quant ptpc \
  --alt-tile --rounds 3 --out models.jsonl
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_a2a/sweep_inproc.py --suite models --quant mxfp8 \
  --rounds 2 --out mxfp8.jsonl

# mori's side of the aiter comparison, on four GPUs
HIP_VISIBLE_DEVICES=0,1,2,3 MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=4 \
  benchmark/cco/flydsl/gemm_a2a/sweep_inproc.py --suite minimax --rounds 3 \
  --out minimax.jsonl

# the mode/chunk sweep at one shape
python benchmark/cco/flydsl/gemm_a2a/sweep_a2a.py --out sweep.jsonl

# the wave rule and the relaxed counter against the earlier defaults
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_a2a/sweep_inproc.py --suite models --arms ab --out ab8.jsonl
HIP_VISIBLE_DEVICES=0,1,2,3 MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=4 \
  benchmark/cco/flydsl/gemm_a2a/sweep_inproc.py --suite minimax --arms ab --out ab4.jsonl

# the publication: fenced against write-through (and wt + release), H3 bf16 and the models
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_a2a/sweep_inproc.py --suite h3 --quant bf16 --arms publish \
  --out publish_h3.jsonl
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_a2a/sweep_inproc.py --suite models --arms publish --rounds 2 \
  --out publish_models.jsonl

# the tile rule and the boundary schedule: fitting, then the defaults before and after
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_a2a/sweep_inproc.py --suite models --arms tiles --out t8.jsonl
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_a2a/sweep_inproc.py --suite models --arms confirm --out c8.jsonl
# ... and with HIP_VISIBLE_DEVICES=0,1,2,3, --nproc_per_node=4 and --suite minimax at P=4

# bf16: one cell of the MiniMax-H3 table (--mode gemm-only | split-sdma |
# split-rccl for its other columns; --waves 4 for the 4-wave GEMM, "BF16 on four
# waves"), then the torch path around both projections
MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_a2a/bench_gemm_a2a.py --quant bf16 --block-m 256 \
  --block-n 256 -m 7808 -n 21504 -k 5376 --mode fused-sdma --chunk-rule waves \
  --schedule auto --timing stream
MORI_SOCKET_IFNAME=lo \
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
  benchmark/cco/flydsl/gemm_a2a/bench_torch_ulysses.py --out torch_path.jsonl
```

`sweep_inproc.py` skips the rows its `--out` already holds, so a sweep that was
stopped resumes where it was by running the same command again.

`BUILD_CCO_SDMA=ON` is required for the SDMA modes. Without it every put is a
silent no-op; that is caught here — the received slabs stay zero and validation
reports relL2 1.0 — but only because validation reads what arrived, per source
rank, rather than this rank's own block.

Launching one process per case (`sweep_models.py`, `sweep_a2a.py`) loses the
SDMA queue reclamation race (`anvil.cpp:237`) often enough that a bare loop
cannot finish a table; those drivers settle between launches and retry a lost
race rather than recording it. `sweep_inproc.py` keeps one communicator for
the whole sweep and did not hit it once in the runs behind these tables.

## Not measured

* `--quant blockscale`. `gemm_ar` found the fused margin *grew* under
  blockscale.
* `--chunks` past 8 at P=8, and `--chunks 2` anywhere but `M=2048`.
* The other validated shapes — 8B, Qwen3-32B.
* fp8 on the wire. The transfer is already 87% hidden at the large end, so this
  would help the small-M cells rather than the large ones.
* P other than 8, beyond the MiniMax-M3 comparison at P=4 — in particular, a
  tile rule fitted at P=4.
