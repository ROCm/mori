# What moved intranode latency, and what did not

Effect sizes are from EP8 on one node of 8 MI300X (gfx942) or 8 MI355X
(gfx950), hidden 7168, topk 8, 32 experts per rank, bf16 dispatch, graph mode;
"T" is tokens per rank. They tell you the order of magnitude to expect, not
what your shape will get -- re-measure.

## Levers that paid off

**Issue every load before using any.** A warp that loads one item, waits and
stores, then moves on, leaves the memory system idle; at small T that is the
whole cost.
- HIP scatter combine, stage 1 (quantize and write): two (row, 512-element
  step) items per pass, both loads issued first. Stage 3 (local sum): load
  every topk row of a token, then sum. MI300X fp8 1x128: T128 62.1 -> 55.4,
  T4096 746 -> 686 us.
- Four items per pass instead of two: no further gain.

**Grid size is the lever at large T, and a cost at small T.** The scatter
combine is throughput-bound from ~512 tokens and latency-bound below; each
extra block also lengthens the barrier.
- MI300X HIP scatter fp8, T4096: 80x4 1591 -> 256x4 786 us. T32: 64x8 27.4,
  256x8 53.2 us. So tables split at 32 / 128 / larger.
- FlyDSL quantized scatter, which used one geometry for every call: per-token
  buckets took MI300X T4096 1770 -> 1121 and MI355X 2845 -> 827 us, and
  improved T32/T128 too. Its cross-rank barrier counts calls, not blocks, so
  ranks and calls may use different grids.

**Local copy kernels want their own grid.** The StdMoE converts touch only
this rank's rows; the comm kernels' grids (64-128 blocks) leave most CUs idle
for them. Two 8-warp blocks per CU:
convert-combine at 21.7k rows on MI355X 913 -> 296 us.

**Count in LDS, add once.** `local_expert_count` with one global atomic per id
put every rank's ids on its 32 counters: 54-65 us at T4096. A per-block LDS
histogram with one add per expert per block: 2.7 us.

**A quantized wire pays from ~512 tokens.** Against the bf16 gather:
- MI300X HIP fp8 scatter: -7% at T512, -26% at T4096; 4-8 us slower at T<=128.
- MI355X: fp8 -8..-32%, fp4 -30..-56% from T512; within 1.3 us up to T128.
- 1x32 (E8M0) and 1x128 (f32) cost the same on HIP; on FlyDSL 1x32 is up to 7%
  faster (no divides).

**Re-tune per shape, per model.** The MI300X EP8 schedules for FlyDSL moved
-4..-42% across six shapes over the defaults they replaced; a table tuned on
MI355X does not transfer to MI300X or MI308X (different CU counts).

**Required, not a lever: one system release per block before the dispatch grid
barrier.** `s_waitcnt 0` only completes the block's stores into its own XCD's
L2. On a cached cco window (`CCO_UNCACHED_WINDOW=0`, or ROCm before 7.14) a peer
can then read stale rows (ROCm/mori#1315). Cost per dispatch: +0.3 to +13 us on
MI355X (FlyDSL, cached window), +11.6 us at T32 on MI300X.

## Levers that did not pay, or cost

- **The unquantized scatter as a speedup.** It moves the same bf16 bytes as
  the gather and adds a local reduction pass: T4096 MI300X 1092 vs 929 us,
  MI355X 774 vs 742 us. It exists for config parity with FlyDSL.
- **Large grids at small T.** MI355X FlyDSL scatter 256x16 is best from T512
  (T4096 826 us) but 18 us slower than 128x8 at T32.
- **Expecting the scatter to win at T<=128.** Two stages and a barrier have a
  floor (~55 us on MI300X, ~43 us on MI355X for fp8) that geometry does not
  move; the gather stays the faster choice there on one node.
