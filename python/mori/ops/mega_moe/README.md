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
`examples/cco/python` with that example's changes. For finite inputs the output
is bit for bit that of aiter's `MegaMoEV2` (a8w4, fp8 return).

The package does not depend on aiter, and all communication is cco. The
helpers the kernels need from aiter (FlyDSL buffer ops, the MegaMoE GEMM1 tile,
the SiLU + quant epilogue, the activation quant) are copied into `_vendor/` from
aiter `bc55ab2cc`, unchanged except for black formatting. Each copy carries the
upstream license notice.

## Usage

```python
from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import MegaMoeOp, preshuffle_weights

vmm = MegaMoeOp.window_bytes_for(world, experts=E, topk=K, hidden=H, m_max=M) + (512 << 20)
with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
    w1, w1s, w2, w2s = preshuffle_weights(w1_fp4, w1_scale, w2_fp4, w2_scale)  # this rank's experts
    with MegaMoeOp(comm, experts=E, topk=K, hidden=H, inter=I, m_max=M,
                   w1=w1, w1_scale=w1s, w2=w2, w2_scale=w2s, swiglu_limit=10.0) as op:
        op.self_test()                      # collective; raises if the copy engines move nothing
        out = op(x, topk_ids, topk_weights)  # bf16 [T, H], T <= M; aliases the op's buffer
```

- `w1`: `[E/world, 2*I, H/2]`, rows `[gate | up]`. `w2`: `[E/world, H, I/2]`.
  Both are MX fp4 with e8m0 scales, one per 32 values along K.
  `preshuffle_weights` puts them in the layout the GEMMs read. That layout is
  aiter's `shuffle_weight_a16w4` / `shuffle_scale_a16w4`, so weights already
  shuffled for aiter's MegaMoE also work.
- `x`: bf16 `[T, H]`. `topk_ids`: int32 `[T, K]` (global expert ids).
  `topk_weights`: fp32 `[T, K]`.
- `swiglu_limit > 0` gives `silu(min(gate, L)) * clamp(up, -L, L)`, as in
  DeepSeek-V4.
- Every rank calls the op the same number of times. The token count may
  differ per rank and between calls (1 to `m_max`). There is no padding.
- Each GEMM1 tile height (64 or 128 rows), and `inv_pipe` above 4096 tokens,
  compiles once, at its first call. Each token count builds a small table
  once, with a host copy. Call every token count once before you capture a
  CUDA graph.
- `take_overflow_rows()` returns the expert rows that did not fit the return
  send buffer since the last check. Those rows take a slower path (CU stores);
  nothing is lost.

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

## Performance

8x MI355X, EP8, ROCm 10.0.0, torch 2.11, FlyDSL 0.4.1. One call per CUDA-graph
replay, sync and host barrier between replays. A round is the slowest rank's
median of 30 replays. The table shows the median of 4 rounds, interleaved with
aiter's `MegaMoEV2` in the same process, with aiter's stage2 config as
example 14 times it (aligned pair off). `m_max` is the op's capacity.

| network | `m_max` | tokens/rank | `MegaMoeOp` ms | aiter ms | speedup |
|---|---:|---:|---:|---:|---:|
| flash | 2048 | 128 | 0.346 | 0.392 | 1.13x |
| flash | 2048 | 1024 | 0.466 | 0.673 | 1.44x |
| flash | 2048 | 2048 | 0.692 | 1.073 | 1.55x |
| flash | 8192 | 4096 | 1.121 | 1.663 | 1.48x |
| flash | 8192 | 8192 | 1.987 | 2.933 | 1.48x |
| v4_pro | 2048 | 1024 | 0.697 | 0.947 | 1.36x |
| v4_pro | 2048 | 2048 | 1.072 | 1.588 | 1.48x |
| v4_pro | 8192 | 4096 | 1.831 | 2.527 | 1.38x |
| v4_pro | 8192 | 8192 | 3.258 | 4.572 | 1.40x |

flash: hidden 5120, inter 2304. v4_pro: hidden 7168, inter 3072. Both have
384 experts, top-6 and SwiGLU limit 10. These match example 14's one-launch
times (flash 2048: 0.689 ms in the same session).

**Small calls on a large `m_max`.** Some per-call work scales with the
capacity, not with the tokens. If 64-row tiles of the capacity do not fit
GEMM1's LDS table, small calls also use 128-row tiles. flash, 1 / 128 / 256
tokens per rank:

| `m_max` | 1 | 128 | 256 |
|---:|---:|---:|---:|
| 256 | 0.185 (aiter 0.183) | 0.343 (0.427) | 0.358 (0.471) |
| 1024 | 0.178 (0.185) | 0.347 (0.416) | - |
| 8192 | 0.226 (0.177) | 0.412 (0.390) | 0.426 (0.466) |

Size `m_max` to the largest batch you serve. Use a second instance for
decode-sized batches if the gap matters.

### `combine_fast` (off by default)

`op.combine_fast = True` builds the combine with `stage2.build_combine(fast=3)`.
The output bits are the same (the f32 sum keeps its order).

- Phase A: lane p of a block reads peer p's flag and its SDMA signal slot in one
  pass (one window read gives every address), then one acquire and one barrier.
  A block that holds no token waits for nothing.
- Phase B: every load of a token (3 chunks x 6 rows and scales, the shared row)
  is issued before the first wait. The inv-slot reset moves behind phase C's
  barrier (one barrier less).

Block time on 8 x MI355X, steady, us (whole MoE block with the router and the
shared expert; base = direct dispatch + `sched_fast`, with `ordered_landing`
from 256 tokens; 5 interleaved rounds, FlyDSL 0.4.0 image, 2026-12-15):

| tokens per rank | 1 | 4 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 121.6 | 190.8 | 282.4 | 288.1 | 294.1 | 310.5 | 310.1 | 355.5 | 458.8 |
| `combine_fast` | 113.3 | 182.5 | 274.4 | 280.3 | 285.8 | 302.1 | 306.1 | 353.1 | 453.7 |

The gain at 512 tokens is under 1 %. With every return landed, phase A takes
0.9 us in place of 7.1 us at 64 tokens (last block). Phase A alone gives -5.9
to -8.4 us up to 128 tokens; phase B alone gives -0.6 to -1.6 us. A block with
one token still takes 7.0 to 7.9 us in phase B (11.4 us before): about 4 us of
it is one wait at the first read of the token's rows, whatever the number of
loads in flight.

Measured, under 1 % each, and removed:

- only block 0 reads the flags and signals and the other blocks follow one
  word: -0.2 to +0.8 us against the per-block read;
- no acquire in phase A on an uncached window: -1.8 to +0.2 us;
- the combine's addresses and a first read of the flags before handoff B:
  -6.4 to +0.8 us (median -0.9 us over 18 comparisons);
- a thread takes consecutive units of a row: -0.2 to +1.6 us against the same
  form without it (+5.7 us at 1 token).

### `fc2_late_claim`, `fc1_one_list`, `fc2_half_tile`, `fc1_late_claim` (off by default)

Flags for the decode range. Each gives the same output bits, applies to
one-launch calls (`op(...)`), and can be set between calls.

- `op.fc2_late_claim = True`: a workgroup claims its next GEMM2 work item after
  the current one (`gemm2`'s `late_claim`). Before, it claimed the next ticket
  when an item started. With fewer items than workgroups (1 token per rank: 20
  to 220 items for 255 workgroups) one rank then ran a second round while
  workgroups were idle, and every rank waited for its return.
- `op.fc1_one_list = True`: GEMM1's work items go on one ticket list (`gemm1`
  without `xcd_order`) for calls of up to `op.fc1_one_list_max` tokens per rank
  (default 448). GEMM1 then ends at about the same time on every rank, and
  GEMM2 (which takes the experts in order) starts ~25 us sooner at 64 tokens.
  At 1 token use it with `fc2_late_claim`: alone it gives no gain.
- `op.fc2_half_tile = True`: a GEMM2 work item whose tile has at most 128 valid
  rows runs a K pipeline with one A half (`gemm2`'s `half_tile`): 4.8 barriers
  a K step in place of 7.8, 16 MFMAs in place of 32. The kernel chooses per
  item, so a call of any size can have both kinds. Only with 64-row sort tiles
  (up to 2048 tokens per rank).
- `op.fc1_late_claim = True` (with `fc1_one_list`; calls of up to
  `op.fc1_late_claim_max` tokens per rank, default 1): GEMM1 claims its next
  work item after the current K loop and holds none ahead (`gemm1`'s
  `late_claim`). A ticket held ahead kept a workgroup on a second item while
  others were idle.

Block time on 8 x MI355X, steady, us (whole MoE block, fixed routing; base =
`combine_fast` as above; 5 interleaved rounds, FlyDSL 0.4.0 image, 2026-12-15):

| tokens per rank | 1 | 4 | 16 | 32 | 64 | 128 | 256 | 384 | 448 | 512 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 110.5 | 183.2 | 274.5 | 279.2 | 286.3 | 300.4 | 307.5 | 323.7 | 342.6 | 355.6 | 454.3 |
| `fc2_late_claim` | 99.1 | 181.9 | 271.8 | 277.6 | 283.9 | 300.0 | 304.4 | 321.6 | 339.1 | 352.4 | 452.0 |
| `fc1_one_list` | 108.4 | 169.2 | 265.1 | 270.0 | 276.3 | 292.9 | 303.8 | 320.4 | 334.7 | - | - |
| `fc2_half_tile` | 105.2 | 179.7 | 265.4 | 271.0 | 275.7 | 291.3 | 300.4 | 316.2 | 332.5 | 346.5 | 448.8 |
| all three | 92.4 | 167.1 | 257.4 | 263.2 | 269.0 | 282.9 | 292.5 | 310.8 | 321.1 | 344.6 | 447.9 |

At 1024 tokens the difference (-4.9 to -6.4 us in three sessions) is at the
level of the rounds' spread. With the router inside the launch the three flags
give -13.7 to -17.6 us from 1 to 128 tokens.

At 1 and 4 tokens the block time depends on the routing (how many experts each
rank gets), and at 1 token the fixed routing's base is 100 to 113 us from
session to session (whether one rank runs a second round). Over 24 redrawn
routings (the end of the launch, latest rank, mean over the routings):

| tokens per rank | base | all three | routings lower |
|---|---:|---:|---:|
| 1 | 114.1 | 90.9 | 23 of 23 |
| 4 | 183.3 | 163.6 | 24 of 24 |

At 1 token, without the flags, one rank ran a second GEMM2 round in 17 to 19 of
23 routings and passed handoff B ~20 us after the others; with them the ranks
pass it within 2.6 us (median).

`fc1_late_claim` on top of the three flags, 1 token per rank, 23 redrawn
routings: the end of the launch is 1.3 to 2.8 us sooner (three sessions: 90.8
to 91.7 us without, 88.8 to 89.5 us with; 21 of 23 routings lower in each). At
2 and 4 tokens it gives nothing (+0.2 to +1.0 us: the claim's round trips are
then on every item's path), so it is active at 1 token only.

`fc1_one_list_max`: with the list forced at every size, the gain on top of the
two other flags is -6.1 to -13.0 us from 4 to 256 tokens, -4.0 to -5.4 us at
320, -3.5 to -4.5 us at 384 and -8.8 to -9.4 us at 448. At 512 it is under 1 %
(-0.9 to -1.9 us). From 640 the one list is a loss: +10 us at 640, +16 us at
768, +30 to +33 us at 1024 (the per-XCD lists keep an expert slice in one XCD's
L2).

Measured, no gain:

- the next GEMM2 ticket claimed ahead only while more than a round of tickets
  is left: +8.4 us at 4 tokens (early workgroups take a third item);
- `fc1_one_list` alone at 1 token: +1.3 us over 23 routings (GEMM2's second
  round stays); on the fixed routing +11 to +12 us in two sessions, -2.1 us in
  the one above;
- GEMM2's weights straight from memory to registers on the half-tile path
  (GEMM1's way; 0.9 barriers a K step in place of 4.8): an item's K loop is 1.6
  to 2.1 us longer at 64 tokens and the block +10 us from 16 to 128 tokens. At
  decode the four waves of padding rows copy half of the weights into LDS for
  the four waves that compute; with the weights in registers the computing
  waves load them all and wait for memory;
- the combine without its acquire (uncached window): a token block's wait
  before its first row load goes from 4.3 to 1.2 us at 64 tokens, but the block
  gains under 1 % (-0.1 to -1.9 us);
- every thread reads one word a page of the receive rows while the returns
  land: no change.

Not built: a GEMM2 pipeline for a 64-row tile. It removes half of the A traffic
of the half tile and none of its barriers; with no A traffic at all an item was
0.7 us shorter.

The return's last put of a peer takes 3.3 us at 64 tokens: 0.2 us for the two
addresses, the rest to place the copy and signal packets in the ring and ring
the doorbell (as its own call the doorbell takes 1.6 us). The flag store after
it takes 1.6 us.

## Limits

- gfx950 only. 2 to 8 ranks in one node (one LSA domain). Measured on 8.
- At most 64 experts per rank. `topk` up to 16. `hidden` and `inter` must be
  multiples of 256.
- `m_max` is limited by GEMM1's LDS table at 128-row tiles. The constructor
  raises `ValueError` beyond that limit. For top-6: flash up to 8192, v4_pro
  up to 16384.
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

## Validation

- `tests/python/cco/test_mega_moe_op.py` (8 ranks) checks against a torch
  reference that emulates the three MX fp8 rounding points:
  - one instance, token counts 1, 128, 777, 1024 and 4096;
  - graph replay with fresh inputs;
  - back-to-back calls with a late rank and a different token count per rank;
  - the self-test;
  - what the constructor refuses, with SDMA on and off.

  Per-row relative error is at most 1.8 % (tolerance 8 %). relL2 is 0.35 %.
  It passes under FlyDSL 0.4.0, 0.4.1 and 0.5.5.
- Bit for bit against aiter `MegaMoEV2` (dev script, not shipped): flash and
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
