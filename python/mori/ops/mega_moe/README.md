# `mori.ops.mega_moe` -- an expert-parallel MoE layer in one launch

`MegaMoeOp` runs a whole EP MoE layer in one persistent kernel: dispatch,
GEMM1 + SwiGLU, GEMM2 and combine. Each rank owns `experts / world` experts.
A call takes this rank's tokens and their top-k routing, and returns

    out[t] = sum_k  w[t, k] * W2[e] @ SwiGLU(W1[e] @ x[t]),   e = ids[t, k]

in bf16. Weights are MX fp4. The layer quantises activations to 1x32 MX fp8
itself (a8w4). The SDMA copy engines move the tokens to the experts' ranks and
the expert rows back, over cco. GEMM work starts on rows that have landed, and
the return puts leave while GEMM2 still runs.

The operator is example 14 of `mori-harness` (the SDMA MegaMoE layer in one
launch) made into a library op. Its kernels are examples 13 and 11 of
`examples/cco/python` with that example's changes. The output is that of aiter's
`MegaMoEV2` (a8w4, fp8 return), except that GEMM1's SiLU uses `v_rcp_f32`
(1 ulp) in place of the IEEE division, so some fp8 roundings differ.

The package does not depend on aiter, and all communication is cco. The
helpers the kernels need from aiter (FlyDSL buffer ops, the MegaMoE GEMM1 tile,
the SiLU + quant epilogue, the activation quant) are copied into `_vendor/` from
aiter `bc55ab2cc`, unchanged except for black formatting. Each copy carries the
upstream license notice.

## Usage

```python
from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import MegaMoeOp, preshuffle_weights

vmm = MegaMoeOp.vmm_bytes_for(world, experts=E, topk=K, hidden=H, m_max=M)
with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
    layers = [preshuffle_weights(w1, w1s, w2, w2s) for (w1, w1s, w2, w2s) in experts_per_layer]
    with MegaMoeOp(comm, experts=E, topk=K, hidden=H, inter=I, m_max=M, swiglu_limit=10.0) as op:
        op.self_test()                           # collective; raises if the copy engines move nothing
        op.warmup(expert_weights=layers[0])      # collective; compiles every variant at load time
        for w in layers:                         # one instance serves every layer of this shape
            out = op(x, topk_weights, topk_ids, expert_weights=w)  # bf16 [T, H]; aliases the op's buffer
```

- `preshuffle_weights(w1, w1_scale, w2, w2_scale)` returns a `MegaMoeWeights`
  (this rank's experts of one layer). `w1`: `[E/world, 2*I, H/2]`, rows
  `[gate | up]`. `w2`: `[E/world, H, I/2]`. Both are MX fp4 with e8m0 scales,
  one per 32 values along K. The op takes weights only as `MegaMoeWeights`, so
  tensors that were never preshuffled are refused rather than read in the wrong
  order. The layout is aiter's `shuffle_weight_a16w4` / `shuffle_scale_a16w4`
  at aiter `bc55ab2cc`: wrap weights already shuffled for aiter's MegaMoE with
  `MegaMoeWeights.from_aiter(w1, w1_scale, w2, w2_scale)`, which checks the
  shapes.
- Weights are bound at construction (`expert_weights=`) or passed per call
  (`op(..., expert_weights=w)`), so one instance (two windows, two device
  communicators) can serve every MoE layer of a shape. In a given call every
  rank passes the same layer's weights; a mismatch is not detected and gives
  wrong output.
- Ids are physical expert slots: rank `r` owns experts
  `[r * E/world, (r+1) * E/world)` and its `MegaMoeWeights` hold exactly
  those, in order. With EPLB or redundant experts, map logical ids to physical
  slots before the call; `experts` is the physical count (at most 64 per
  rank).
- `x`: bf16 `[T, H]`. `topk_weights`: fp32 `[T, K]`. `topk_ids`: int32
  `[T, K]`, global expert ids. The argument order is aiter's
  `MegaMoEV2.forward(x, wts, topk_ids)`. All on the op's device, which must be
  the current device.
- `topk_ids == -1` is no expert: the slot adds nothing (a token of only `-1`
  gets zeros). Ids `>= experts` are undefined. There is no
  `routed_scaling_factor`: fold it into `topk_weights`.
- `swiglu_limit=L > 0` gives `silu(min(gate, L)) * clamp(up, -L, L)`, as in
  DeepSeek-V4; `None` (the default) is plain SwiGLU. The limit is compiled into
  the kernels, so it belongs to the instance.
- `m_max` must be a power of two. Every rank calls the op the same number of
  times. The token count may differ per rank and between calls (0 to
  `m_max`): a rank with no tokens still calls, with `T = 0`, because the call
  is collective. There is no padding.
- `out=`: a caller-owned bf16 `[T, H]` to write. Without it the result is a
  view of the op's buffer and the next call overwrites it. `stream=`: where to
  issue (default: the current stream).
- Calls must not overlap: not two calls of one instance, and not calls of two
  instances on different streams (each call is a persistent grid that waits
  for the peers' grids). Two-batch overlap of two layer calls is not possible.
- A failure is fatal for the communicator. The kernel waits for its peers
  without a time limit, so if one rank raises before its launch (a refused
  input, an OOM) or dies, the other ranks wait in the kernel for good, and
  nothing recovers the communicator. There is no peer-wait timeout yet.
- Up to four kernel variants (by token count: up to 1024, 2048, 4096, and
  above) compile at their first call. `warmup()` (collective) compiles all of
  the ones `m_max` can reach, at load time. After it, any token count and any
  `out=` buffer can be captured in a CUDA graph with no further call.
- `stats(reset=True)` returns counters since the last reset, over every layer
  the instance served, and waits for the device. `p2p_rows`: expert rows that
  did not fit the return send buffer and took a slower path (CU stores;
  nothing is lost). `misplaced_rows`: 0 unless the layout has a bug.
- `vmm_bytes_for(...)` is the `per_rank_vmm` one instance needs: its two
  windows plus its two device communicators' resources. Add the needs of every
  other operator on the communicator.
- The op creates two device communicators that ask for one SDMA queue per
  peer. A communicator's queue count is fixed by the first device communicator
  that asks for queues, so create an operator that needs more queues on the
  same communicator before this one.

## How it works

One grid, one 512-thread workgroup per CU. Workgroup 0 is the comm workgroup in
every phase.

1. **Prepare.** Every workgroup counts its tokens by (destination rank, first
   expert there). A token goes to a rank once, whatever the number of its
   experts there. Each token gets a row in the run for each destination. Then
   it is quantised to MX fp8 into the send buffer `S`, grouped by destination.
2. **Dispatch.** Workgroup 0 puts each destination's run in 256-row chunks. Each
   put carries a remote signal. The first chunks leave before GEMM1 starts,
   the rest during GEMM1.
3. **Layout.** Each receiver builds its expert-major tables from the route
   counts the senders published, so no host round trip is needed.
4. **GEMM1, ready first.** The tile scheduler hands out M tiles in the order
   their rows landed. Each tile does SwiGLU and MX fp8 quant, then publishes
   its GEMM2 row tile.
5. **GEMM2 in GEMM1's tail.** A workgroup whose GEMM1 tiles are done takes
   GEMM2 items by ticket. An item waits only for its own 256-row tile, not for
   the whole of GEMM1. Each row is weighted, quantised to fp8 1x32 and written
   to `S`. Workgroup 0 puts finished chunks back to the token owners with
   remote signals. A row past the end of `S` is stored by the CUs into the
   owner's `comb_inp` instead.
6. **Handoff.** One grid barrier, then the combine sums each token's top-k rows
   in fp32 and writes bf16.

The op owns two cco windows: the dispatch window and the return window, with
`comb_inp` behind it. Each window has its own device communicator, so the two
stages keep separate SDMA signal counters. The two stages share the per-peer
queue.

## Limits

- gfx950 only. 2 to 8 ranks in one node (one LSA domain). Measured on 8.
- At most 64 experts per rank. `topk` up to 16. `hidden` and `inter` must be
  multiples of 256.
- `m_max` is at most 32768. GEMM1's tile scheduler keeps one word per M tile
  of the receive capacity in the comm workgroup's LDS pool (128 KB at 128-row
  tiles; that workgroup runs no tile). For top-6 on 8 ranks it fits up to
  32768 for flash and v4_pro (tested to 16384); the constructor raises
  `ValueError` where it does not fit.
- Small calls on a large `m_max` cost more: some per-call work scales with the
  capacity, and if 64-row tiles of the capacity do not fit the scheduler's
  table (top-6 on 8 ranks: above 16384), small calls use 128-row tiles too.
  Size `m_max` to the largest batch you serve.
- The return is always fp8 1x32. aiter's default returns bf16 below a capacity
  of 1024 tokens per rank. In that range the outputs differ from aiter's
  default by the fp8 rounding of the expert rows (relL2 about 2.7e-2).
- NaN: when a 32-value group of GEMM2's output holds a NaN, aiter writes a NaN
  scale for the whole group. This kernel quantises the other values of the
  group, so only that element is NaN.
- The grid is persistent and has grid barriers. A kernel that waits on this
  one must not run at the same time.
- The shared expert is not in the launch.

## Changes from example 14

- One communicator with two device communicators, in place of two
  communicators. Timing is the same.
- The first call runs from zeroed state, with no setup call through the
  standalone kernels.
- There is no extra doorbell after each call. Main's SDMA drain re-rings a
  lost doorbell.
- One instance serves any token count up to `m_max`, and the count may differ
  per rank. Example 14 ran one token count per process.
- The 64 -> 128 tile fallback (above).
- Development switches that read the environment are gone: the land-offset
  skew control.

## Large token counts

Four changes after example 14, for large token counts per rank:

- GEMM1's SiLU is `g * v_rcp_f32(1 + exp2(-g log2 e))`. The IEEE division's
  fallback path caused VGPR spill reloads (126 -> 23 scratch loads).
- Prepare: the plan's reservation is the return value of its `hist` atomic
  (no cursor round). Each quant pass walks only its own tokens, from lists in
  LDS. The route staging is sorted by destination, with one 16-byte store per
  route.
- Layout: wave 0 of each block does the route-flag acquire, then a block
  barrier. The `hist` rendezvous (B1) has no acquire; `hist` is read with
  system-scope loads.
- GEMM1's tile scheduler keeps its table in the comm workgroup's LDS pool, not
  in its A-scale LDS. flash now fits `m_max` 16384 and 32768 (was 8192), and
  small calls on `m_max` 8192 and 16384 use 64-row tiles (flash, 128 tokens at
  `m_max` 8192: 346 -> 317 us).

flash, EP8, `m_max` 8192, one MI355X node. Layer time is the slowest rank's
median of 30 graph replays, 5 interleaved rounds. The table is for the first
three changes; with the fourth, these times are within run-to-run noise:

| tokens per rank | before (ms) | after (ms) | change (median of rounds) |
|---:|---:|---:|---:|
| 2048 | 0.668 | 0.660 | -10.2 us (-1.5 %), faster in 4 / 5 rounds |
| 4096 | 1.079 | 1.036 | -43.5 us (-4.0 %), 5 / 5 |
| 8192 | 1.930 | 1.823 | -108.0 us (-5.6 %), 5 / 5 |

## Validation

- `tests/python/cco/test_mega_moe_op.py` (8 ranks) checks against a torch
  reference that emulates the three MX fp8 rounding points:
  - one instance, token counts 1, 128, 777, 1024 and 4096;
  - graph replay with fresh inputs;
  - back-to-back calls with a late rank and a different token count per rank;
  - 16384 tokens per rank at `m_max=16384`;
  - the self-test;
  - what the constructor refuses, with SDMA on and off.

  Per-row relative error is at most 1.9 % (tolerance 8 %). relL2 is at most
  0.65 %, 0.35 % at 4096 tokens. The `v_rcp` SiLU does not change these
  figures. Before these changes it passed under FlyDSL 0.4.0, 0.4.1 and 0.5.5;
  with them it is tested under 0.5.0 only. The SiLU's `rocdl.rcp` was in use
  before too.
- With the IEEE-division SiLU, bit for bit against aiter `MegaMoEV2` (dev
  script, not shipped): flash and
  v4_pro, 1 to 8192 tokens, on `m_max` 256 to 8192. Each run covers:
  - several token counts in one process;
  - uneven counts per rank;
  - 4 calls back to back with no host sync, including 8192 / 256 / 1 mixed;
  - graph replay and a soak of 1000 replays of a 4-call graph;
  - example 14's boundary-crossing chain with a held rank.

  The weight preshuffle is checked against aiter's shuffles.

## Files

| file | |
|---|---|
| `op.py` | `MegaMoeOp`: windows, tables, builds, the call |
| `weights.py` | `preshuffle_weights` |
| `fused.py` | the one-launch kernel: stage1 phase, GEMM2 phase, handoff, combine |
| `dispatch.py` | prepare, SDMA dispatch, device-side arm, layout, tile scheduler |
| `gemm1.py`, `tile_hoist.py` | GEMM1 over the landed rows (ready-first, tile-loop changes) |
| `lever2.py` | GEMM2 row-tile readiness inside GEMM1's tail |
| `gemm2.py` | the 8-wave GEMM2 with SDMA return puts |
| `stage2.py` | the return window layout, the SDMA helpers, the combine |
| `_vendor/` | the aiter helpers, copied |
