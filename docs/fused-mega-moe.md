# Dispatch + MoE + combine

`MegaMoeOp` (`mori.ops.mega_moe`) runs an expert-parallel MoE layer in one
persistent kernel launch: dispatch, GEMM1 + SwiGLU, GEMM2 and combine. Each
rank passes its tokens `x [T, H]` and their top-k routing, and gets back
`[T, H]` in bf16: for each token, the top-k weighted sum of its experts'
outputs. The SDMA copy engines move the tokens to the experts' ranks and the
expert rows back. GEMM1 starts on rows that have landed, GEMM2 on row tiles
that GEMM1 has finished, and the return puts leave while GEMM2 still runs.

Unlike the GEMM + collective operators, this one quantises its own activations
(a8w4: MX fp8 activations, MX fp4 weights). It takes a token count per call
that can differ per rank and needs no padding.

## Table of Contents

- [Quick Reference](#quick-reference)
- [1. What it computes](#1-what-it-computes)
- [2. How it works](#2-how-it-works)
- [3. Requirements](#3-requirements)
- [4. Constructor](#4-constructor)
- [5. Calling the operator](#5-calling-the-operator)
- [6. Other methods](#6-other-methods)
- [7. Shapes and limits](#7-shapes-and-limits)
- [8. Integrating into a serving framework](#8-integrating-into-a-serving-framework)
- [9. Testing](#9-testing)
- [Further reading](#further-reading)

## Quick Reference

The snippet assumes the setup in
[What every operator has in common](MORI-CCO-FUSED-OPS-GUIDE.md#what-every-operator-has-in-common).

```python
from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import MegaMoeOp, preshuffle_weights

# rank, world and uid (a mori.cco.UniqueId) as in the guide
vmm = MegaMoeOp.vmm_bytes_for(world, experts=384, topk=6, hidden=5120, m_max=2048)
with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
    w = preshuffle_weights(w1_fp4, w1_scale, w2_fp4, w2_scale)  # this rank's experts, MegaMoeWeights
    with MegaMoeOp(comm, experts=384, topk=6, hidden=5120, inter=2304, m_max=2048,
                   swiglu_limit=10.0) as op:
        op.self_test()                       # collective; raises if no bytes move
        op.warmup(expert_weights=w)          # collective; compiles every kernel variant
        out = op(x, topk_weights, topk_ids, expert_weights=w)  # [T, 5120] bf16, 0 <= T <= 2048
```

| What | Import |
|---|---|
| the operator | `from mori.ops.mega_moe import MegaMoeOp` |
| the weight layout | `from mori.ops.mega_moe import MegaMoeWeights, preshuffle_weights` |

## 1. What it computes

For each token `t` of this rank:

    out[t] = sum_k  w[t, k] * W2[e] @ SwiGLU(W1[e] @ x[t]),   e = topk_ids[t, k]

`W1[e]` is `[2*I, H]` with rows `[gate | up]`. `W2[e]` is `[H, I]`.
`SwiGLU(g, u) = silu(g) * u`. With `swiglu_limit = L > 0`, it is
`silu(min(g, L)) * clamp(u, -L, L)`, as in DeepSeek-V4. With
`act="swigluoai"` (MiniMax M3, which needs `L`) it is
`g' * sigmoid(alpha * g') * (u' + 1)` with `g' = min(g, L)`,
`u' = clamp(u, -L, L)` and `alpha = swiglu_alpha`.

The layer rounds in three places:

- the input token, before dispatch: 1x32 MX fp8 (e4m3, e8m0 scales);
- the SwiGLU output: 1x32 MX fp8;
- each expert's weighted output, before the return: bf16 (`comb_rows="bf16"`,
  the default) or 1x32 MX fp8 (`comb_rows="fp8"`).

The combine sums in fp32 and writes bf16. For finite inputs the result with
`comb_rows="fp8"` is bit for bit that of aiter's `MegaMoEV2` with
`quant="a8w4"` and the fp8 return; with bf16 rows, at up to 512 tokens a rank,
that of its small route with `combine_wire="bf16"`.

## 2. How it works

One grid runs every phase: one 512-thread workgroup per CU, with workgroup 0 as
the comm workgroup.

1. Every workgroup counts and places its tokens per destination rank, then
   quantises them into a send buffer grouped by destination. A token goes to
   a rank once, whatever the number of its experts there.
2. Workgroup 0 puts each destination's run with SDMA, in 256-row chunks, each
   with a remote signal. The first chunks leave before GEMM1.
3. Each receiver lays out the landed rows expert-major from the counts the
   senders published. GEMM1 takes M tiles in the order their rows landed.
4. When a workgroup has no GEMM1 tiles left, it starts GEMM2 items. An item
   waits only for its own row tile. GEMM2 writes weighted rows (bf16, or
   fp8-quantised with `comb_rows="fp8"`) to a send buffer, and workgroup 0
   puts them back to the token owners.
5. After one grid barrier, the combine sums each token's rows.

The [README](https://github.com/ROCm/mori/blob/main/python/mori/ops/mega_moe/README.md)
has more detail and the measurements.

## 3. Requirements

- gfx950 (MI355X), FlyDSL, and SDMA, as for every
  [fused operator](MORI-CCO-FUSED-OPS-GUIDE.md#what-every-operator-has-in-common).
  The constructor refuses a communicator with no SDMA queues.
- 2 to 8 ranks in one node (one LSA domain).
- The op does not need aiter.

## 4. Constructor

```python
MegaMoeOp(comm, *, experts, topk, hidden, inter, m_max,
          expert_weights=None, swiglu_limit=None, send_slack=4.0,
          act="silu", swiglu_alpha=1.702, small=None, shared_inter=None,
          comb_rows="bf16")
```

| Argument | Meaning |
|---|---|
| `experts`, `topk` | global expert count (a multiple of the world size, at most 128 per rank, whose W1 of `experts / P * inter * hidden` bytes stays under 2 GiB) and top-k (1 to 16) |
| `hidden`, `inter` | `H` and `I`, multiples of 256 |
| `m_max` | the largest token count per rank and call, a power of two up to 32768; past what one pass holds (section 7) a call runs as several passes |
| `expert_weights` | this rank's experts (global ids `rank*E/P ...`) as a `MegaMoeWeights`; `None`: every call passes `expert_weights=` |
| `swiglu_limit` | `None`: plain SwiGLU; `L > 0`: the clamped form above. Compiled into the kernels, so it belongs to the instance |
| `send_slack` | the return send buffer holds this many times `m_max * topk` rows; rows past it take a slower CU-store path |
| `act`, `swiglu_alpha` | `"silu"` or `"swigluoai"` (section 1); `swiglu_alpha` is used by `"swigluoai"` |
| `small` | the small path's token capacity per rank (MiniMax M3 and DeepSeek V4 Pro / V4.1 Flash, at EP8 or EP4 only): `None` (auto: 256 / 512 when `m_max` <= 256 / 512 on a supported instance), `0` (off), `256` or `512` (on; `ValueError` when unsupported, or on a DeepSeek V4 layout with an `act` other than `"silu"`) |
| `shared_inter` | `None` / `0`: routed experts only. `inter` with a `swiglu_limit > 0` (MiniMax M3: 3072; DeepSeek V4.1 Flash / V4 Pro: 2304 / 3072): every small call also computes the shared expert and returns routed + shared (section 8); other values raise `ValueError` |
| `comb_rows` | the expert rows' precision on the way back (section 1): `"bf16"` (default) or `"fp8"`; env `MM_COMB_ROWS` wins; alike on every rank (`ValueError` otherwise). With bf16 rows a pass at EP4 holds half the tokens (section 7) |

`preshuffle_weights(w1, w1_scale, w2, w2_scale)` takes `w1 [E/P, 2*I, H/2]`
and `w2 [E/P, H, I/2]` in MX fp4 (two values per byte, lower K in the low
nibble) and their e8m0 scales `[E/P * rows, K/32]`. It returns a
`MegaMoeWeights` in the layout the GEMMs read, which is the same as aiter's
`shuffle_weight_a16w4` / `shuffle_scale_a16w4` at aiter `bc55ab2cc`. Wrap
weights already shuffled for aiter with
`MegaMoeWeights.from_aiter(w1, w1_scale, w2, w2_scale)`, which checks the
shapes. The op accepts weights only in this type.

Ids are physical expert slots: rank `r` owns experts `[r*E/P, (r+1)*E/P)`, and
its `MegaMoeWeights` hold exactly those, in order. With EPLB or redundant
experts, the caller maps logical ids to physical slots before the call, and
`experts` is the physical count.

`MegaMoeOp.vmm_bytes_for(world, *, experts, topk, hidden, m_max)` gives the
`per_rank_vmm` one instance needs: its two windows, three with the small path
(`window_bytes_for(...)`; pass the same `small=`), plus its device
communicators' resources (two; three with the decode tail). Add
the needs of every other operator on the communicator. Example: flash
(`hidden=5120`, top-6) at `m_max=2048` on 8 ranks has 539 MiB of windows.

The op creates two device communicators that ask for one SDMA queue per peer
(the first asks four with `MORI_MM_DECODE_COMM=engine`; an op with the decode
tail creates a third that asks four). A communicator's queue count is fixed by
the first device communicator that asks for queues, so create an operator that
needs more queues on the same communicator before this one.

## 5. Calling the operator

`op(x, topk_weights, topk_ids, *, expert_weights=None, out=None, stream=None, max_tokens=None)`: `x` is
bf16 `[T, H]`, `topk_weights` is fp32 `[T, topk]` and `topk_ids` is int32
`[T, topk]` (global expert ids), `0 <= T <= m_max`, all contiguous and on the
op's device, which must be the current device. This is the argument order of
aiter's `MegaMoEV2.forward`. The result is bf16 `[T, H]`.

- `expert_weights`: this call's layer, instead of the bound one. One instance
  can serve every MoE layer of a shape. Every rank passes the same layer's
  weights in a given call; a mismatch is not detected and gives wrong output.
- `out`: a caller-owned bf16 `[T, H]` to write. Without it the result aliases
  the operator's buffer, and the next call overwrites it.
- `stream`: where to issue; default: the current stream.
- `max_tokens`: the largest `T` any rank passes in this call, the same on
  every rank (`T <= max_tokens <= m_max`; a rank passing another value hangs
  the call). It only picks the path: the small path when the instance has one
  and `max_tokens` (`m_max` without it) fits its capacity.
- `topk_ids == -1` is no expert: the slot adds nothing, and a token of only
  `-1` gets zeros. Ids `>= experts` are undefined. There is no
  `routed_scaling_factor`: fold it into `topk_weights`.
- Every rank calls the op the same number of times, in the same order. A rank
  with no tokens calls with `T = 0`.
- `T` may differ per rank and between calls. This differs from the other
  fused operators.
- Calls must not overlap: not two calls of one instance, and not calls of two
  instances on different streams (each call is a persistent grid that waits
  for the peers' grids).
- A failure is fatal for the communicator. The kernel waits for its peers
  without a time limit: if one rank raises before its launch (a refused input,
  an OOM) or dies, the other ranks wait in the kernel for good, and nothing
  recovers the communicator. There is no peer-wait timeout yet.
- The first call in a token range compiles a kernel variant (about 10 s); the
  ranges follow the per-call choices in the README, and the small path has
  one variant per token bucket. Call `warmup()` at load time. After it, any token count and any `out` buffer can be
  captured in a CUDA graph with no earlier call.

## 6. Other methods

- `self_test()`: a collective that puts 64 bytes to every peer with SDMA and
  raises if they do not arrive. With `MORI_MM_DECODE_COMM=engine` it first
  releases the parked dispatch tail posts of every op on the device, so
  nothing may be in flight there (any op, any stream); it raises if one stays.
- `reset_decode_comm()`: after a decode-communication failure (NaN rows;
  README, "Decode communication"), a collective that releases the device's
  parked dispatch tail posts (every op's there) and re-bases the op's tail;
  nothing may be in flight on the device. True: later calls are correct
  again. False on every rank if a post stays (a warning only on the ranks
  whose device holds it): calls stay NaN. True at once on an op without the
  tail.
- `warmup(*, expert_weights=None)`: a collective that compiles every kernel
  variant `m_max` can reach (the small path's buckets included), with one call
  per variant that routes nothing (every id `-1`).
- `stats(reset=True)`: counters since the last reset, over every layer the
  instance served; waits for the device. `p2p_rows`: expert rows that went
  past the return send buffer and took the CU-store path (nothing is lost).
  `misplaced_rows`: 0 unless the layout has a bug.
- `close()` and `with`: these release the windows. Synchronise first; with
  `MORI_MM_DECODE_COMM=engine` (README, "Decode communication") the whole
  device (any op, any stream), since `close()` then also releases the parked
  dispatch tail posts of every op there when the op's own tail has an error
  bit or a post not done. The device communicators belong to the
  communicator and are released with it; creating and closing instances on
  one communicator does not leak them.

## 7. Shapes and limits

- One pass of the kernel holds as many tokens per rank as GEMM1's LDS tile
  table and 2 GiB for the dispatch window and GEMM1's output (32-bit buffer
  offsets) allow, and with bf16 rows as fit 1.5x their rows in the return
  send buffer beside the receive buffer under 2 GiB: 8192 for flash and v4_pro
  (EP8), 16384 for M3 at EP8, and at EP4 16384 for M3 and 8192 for DeepSeek V4
  (96 experts a rank); with fp8 rows at EP4 32768 for M3 and 16384 for
  DeepSeek V4 at `m_max` 16384.
  A call above it runs as `n = ceil(max_tokens / pass)` passes of
  `ceil(max_tokens / n)` rows (`m_max` without `max_tokens`).
- At 4 ranks, calls of 2048 or more tokens per rank start GEMM2 on 96 of the
  256 workgroups at once, so the combine's puts overlap GEMM1: the combine
  has 3 links instead of 7 (on V4.1 Flash and V4 Pro EP4, inside the early
  GEMM2 spans below, 128 workgroups that run GEMM1 first).
  - M3 EP4 (fp8 rows): -3 % at 2048 tokens, -9 % at 4096, -12 to -14 % at
    8192-32768.
  - With bf16 rows 8 ranks start them from 4096 tokens too.
  - Outputs bit for bit equal.
- On the four DeepSeek V4 layouts (V4.1 Flash and V4 Pro at EP4 and EP8)
  the big path has two settings on by default (`MM_RULE`, README "DeepSeek
  V4"): from 65 experts a rank no single-workgroup layout, V4.1 Flash's
  GEMM2 items of 128 x 512 with the grid layout in the token ranges where
  they ran faster, and W1 / W2 streamed while an expert's rows average at
  most 3/4 of a GEMM1 tile. Outputs are bit for bit equal; `MM_RULE=0`
  turns both off. Other shapes, M3 included, run without them.
- On DeepSeek V4 the big path also has per-call settings with no switch
  (README "DeepSeek V4"): early GEMM2 spans at EP4 (128 workgroups that run
  GEMM1 tiles first: V4.1 Flash from 1024 tokens with fp8 rows and from 768
  with bf16 rows, V4 Pro from 1792 and 1152), early builds keyed on
  `max_tokens` (a lighter rank of an uneven call takes the largest rank's),
  and the return puts' sort tiles, the layout and the combine chosen per
  call. Outputs are bit for bit equal; `warmup()` compiles every build a
  `max_tokens` can reach.
- With a large `m_max`, small calls cost more. Some per-call work scales with
  the capacity, and when 64-row tiles of the capacity do not fit the table,
  small calls use 128-row tiles. flash at 1 token per rank: 0.178 ms at
  `m_max=1024` and 0.226 ms at `m_max=8192`. For MiniMax M3 and DeepSeek V4,
  `small=512` with `max_tokens` gives decode-sized calls their own kernel at
  any `m_max`.
- Combine rows: bf16 by default, fp8 1x32 with `comb_rows="fp8"`. aiter's
  with `combine_wire="auto"`: its small route as the small path's with fp8
  rows, its staged route bf16 below a capacity of 1024 tokens per rank and
  fp8 from 1024, its large route fp8; with `combine_wire="bf16"`: bf16 on
  every route. Where one side's rows are bf16 and the other's fp8, the
  outputs differ by the fp8 rounding.
- Experts: at most 128 a rank, and a rank's W1 (`experts / P * inter *
  hidden` bytes) under 2 GiB, since the weight loaders' byte offsets are
  signed 32-bit: V4 Pro runs up to 97 a rank. From 65 experts a rank, lever
  2's table holds 16-bit fields; the LDS bound on a pass's GEMM1 m-tiles keeps
  them in range at every shape the constructor accepts.
- The shared expert is in the launch only on the small path (`shared_inter=`,
  section 8), at MiniMax M3 and DeepSeek V4.
- Return merge (`MM_RET_MERGE=R`, opt-in; README, "Return merge"): on the big
  path a token's first R rows to one other rank return as one row, their bf16
  rows summed in f32 and rounded once (to bf16, or the fp8 1x32 quant with
  fp8 rows). It changes the rounding, so it is off by default. It holds a
  merge arena of `(P - 1) x pass x (R - 1) x 2 x H` bytes (`R` rows with fp8
  rows), and with it on a pass is also halved until that arena is under
  2 GiB (at `m_max` 16384: V4 Pro EP8 with fp8 rows 4096, M3 EP8 8192).
  `MM_RET_MERGE_MIN` / `MM_RET_MERGE_MAX` bound the passes it runs in, by
  each pass's `max_tokens`. Under `MM_RULE`'s builds it rounds the same way.

## 8. Integrating into a serving framework

The op replaces the routed half of a model's MoE layer: dispatch, the expert
GEMMs and combine. The router and the routed scaling factor stay in the model,
and so does the shared expert unless `shared_inter=` puts it into small calls.
One instance serves every MoE layer of a shape.

**At load time, once per process.** Set up the communicator as in
[What every operator has in common](MORI-CCO-FUSED-OPS-GUIDE.md#what-every-operator-has-in-common).
MiniMax M3 / M3.1 Flash at EP8 (both have the same MoE):

```python
from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import MegaMoeOp, preshuffle_weights

SHAPE = dict(experts=128, topk=4, hidden=6144, m_max=16384)
vmm = MegaMoeOp.vmm_bytes_for(world, **SHAPE, small=512)  # plus other cco operators' needs
comm = Communicator.init(world, rank, uid, per_rank_vmm=vmm)
op = MegaMoeOp(comm, **SHAPE, inter=3072, act="swigluoai", swiglu_limit=7.0, small=512)
layers = [preshuffle_weights(w1, w1_scale, w2, w2_scale)  # this rank's 16 experts per layer
          for (w1, w1_scale, w2, w2_scale) in moe_layer_weights]
op.self_test()
op.warmup(expert_weights=layers[0])
```

- `m_max` is the largest token count one rank passes in one call, rounded up
  to a power of two: the per-rank share of the largest prefill chunk. With
  `--max-num-batched-tokens 32768` that is `m_max=32768`: at EP8 a call above
  16384 tokens runs as two passes (section 7), at the same time as two calls.
- EP4 (4 ranks x 32 experts) is the same code with `world=4`; one pass holds
  16384 tokens (32768 with `comb_rows="fp8"`). With fp8 rows,
  `MM_PASS_MAX=16384` (the same on every rank) runs larger calls as
  16384-token passes: 0.4-0.9 % faster at T 8192, 16384 and 32768, 0-1.3 %
  slower at 24576.
- MiniMax M3's big path returns bf16 rows by default (`comb_rows="fp8"`: fp8
  1x32 rows, half the bytes); its small path returns bf16 rows in both
  modes.
- `warmup()` compiles every variant. For M3 at `m_max` 16384 with
  `small=512` that is 7 builds and 10 small-path buckets (bucket 176 reuses
  bucket 128's kernel): about 110 s with an empty JIT cache, 50 s with a filled one. Keep `MORI_JIT_CACHE_DIR` (default
  `~/.mori/jit`) on storage that outlives the process.

**In the MoE layer.**

```python
def moe_forward(layer, x, topk_weights, topk_ids, max_tokens):
    w = (topk_weights * routed_scaling_factor).float()  # M3: 2.0
    routed = op(x, w, topk_ids.int(), expert_weights=layers[layer], max_tokens=max_tokens)
    return routed + shared_expert(layer, x)
```

- **Every rank calls every MoE layer, in the same order.** A rank with no
  tokens, such as an idle DP rank, calls with `T = 0`. A rank that skips a
  layer hangs every rank.
- **Rows.** Each rank gets back the output of the rows it passes. With DP
  attention every rank passes its own tokens, and the counts may differ. With
  TP attention every rank holds the same tokens: pass each rank a disjoint
  share and gather the outputs, since passing every row on every rank computes
  each token `world` times.
- **`max_tokens`.** Pass the largest `T` of any rank in this call, as the same
  value on every rank. With DP attention it is the maximum of the per-rank
  token counts the framework already gathers. In a CUDA graph it is the
  graph's padded batch size. Without it a call takes the path of `m_max`. For
  M3 at `m_max` 16384 that is the big path, which costs 60-70 us more per call
  from 1 to 256 tokens.
- **CUDA graphs.** A captured call keeps its token count and its path. Replay
  a graph only with the row count it was captured with. Pad each rank to the
  graph's batch size and give the padded rows `topk_ids = -1`: they route
  nothing and come back as zeros. Capture after `warmup()`. Any `out=` can be
  captured.
- **Output lifetime.** Without `out=`, the result is a view of the op's
  buffer, and the next MoE layer overwrites it. Pass `out=` to keep it longer.
- **Shared expert in the launch.** On the small path, `shared_inter=inter` puts
  the MiniMax M3 shared expert into the call: pass its weights as
  `preshuffle_weights(..., shared=preshuffle_shared_weights(ws1, ws1_scale,
  ws2, ws2_scale))` (or `MegaMoeSharedWeights.from_preshuffled` on tensors
  already in ATOM's preshuffled MXFP8 layout). The result is bit for bit
  ATOM's `MiniMaxM3MLP` output (ATOM's `quantize_fp8` for x, AITER's MXFP8
  GEMMs with the split-K of the rank's own T) added to the routed small-path
  output in bf16 (`routed.add_(shared)`). It runs on the small path only: the constructor
  refuses `shared_inter=` (`ValueError`) unless the small path is on and
  `m_max` is at most its capacity. To use it next to prefill, create a second
  instance with `m_max=512` and `shared_inter=`, pick the instance per call by
  `max_tokens` (the same on every rank: `<= 512` takes it), and add the shared
  expert in the model for the large instance's calls; size the communicator
  for both. Its cost is in the table after this list: for decode graphs it is
  the faster choice at EP4 from 16 tokens a rank (by 9-46 us per layer) and at
  EP8 from 16 tokens (by 3-28 us), except EP8 graphs of 321-383 tokens, where
  the routed-only call plus the model's shared expert is 4-9 us faster.
  DeepSeek V4.1 Flash and V4 Pro (EP8 and EP4) take it the same way, with the
  checkpoint's block-scaled weights (32x32 / 128x128) given to
  `preshuffle_shared_weights`: the result is bit for bit ATOM's dense `Expert`
  added to the routed output. A rank whose token count the fused tiles do not
  reproduce, or at which routed + dense is faster (`SH_DENSE_TOKENS`), runs the
  routed-only kernel and adds `shared_dense(x)`: pass the model's dense shared
  expert as `op(..., shared_dense=fn)`.
- **Shared expert.** Otherwise compute it in the model and add it to the
  output, on the same stream, before or after the call. It cannot run beside
  the call on a side stream. The grid fills every CU, and a workgroup that
  waits for its peers still holds its CU, so the two kernels only take turns.
  Worse, the grid's running workgroups wait for any workgroup that the other
  kernel delays. A checkpoint that folds the shared expert in as an extra
  routed expert (129 experts, top-5) does not fit: `experts` must divide by
  the world size, and M3's small path needs 16 (EP8) or 32 (EP4) experts per
  rank and top-4.
- **Routed scaling.** Fold the model's `routed_scaling_factor` into
  `topk_weights` (fp32).
- **EPLB and redundant experts.** Map logical ids to physical slots before the
  call, and construct with the physical count. The small path needs exactly
  the layout's experts per rank (M3: 16 at EP8, 32 at EP4; DeepSeek V4: 48 at
  EP8, 96 at EP4), so with redundant experts it is off.
- **Numerics.** At the default `comb_rows="bf16"` both paths return the
  expert rows in bf16 (aiter's `combine_wire="bf16"`). With `comb_rows="fp8"`
  the big path returns fp8 1x32 rows and the small path bf16: at MiniMax M3
  always; at DeepSeek V4, as aiter's tunes, a rank whose experts get
  `512 * (topk + 1)` routed rows or more in a call, or one expert 256 rows or
  more, sends fp8 1x32 rows where the bucket of its own T allows them (buckets
  8-512; every bucket at V4 Pro EP4), except its rows to each rank's first
  `bf16_head_tokens` tokens (4; V4 Pro EP4: 0). Uniform routing up to T 512
  stays bf16. In that mode the same tokens give slightly different outputs on
  the two paths.
- **Concurrency.** No call may overlap another MegaMoE call, so two-batch
  overlap of two layers is not possible. No kernel that waits on this one may
  run at the same time.
- **Environment.**
  - `MORI_ENABLE_SDMA=1` is required.
  - The small path needs uncached cco windows: HIP runtime 7.14 or later, and
    `CCO_UNCACHED_WINDOW` not set to `0`. With `small=256` / `512` the
    constructor raises without them.
  - If the process closes an op or a communicator and keeps running, set
    `MORI_FLUSH_L2_ON_UNCACHED_FREE=1` (see the [CCO guide](MORI-CCO-GUIDE.md)).
    An example is a profiling instance created before the serving one.
- **Failures.** An exception from a call leaves the other ranks waiting in the
  kernel. Treat it as fatal for the process group.

**DeepSeek V4** (V4 Pro, V4.1 Flash: 384 experts, top-6, `act="silu"`,
`swiglu_limit=10.0`). The same code at EP8 (48 experts a rank) and EP4 (96 a
rank), with the shared expert in the model (or in small calls with
`shared_inter=`, above):

```python
SHAPE = dict(experts=384, topk=6, hidden=5120, m_max=16384)  # V4 Pro: hidden=7168
vmm = MegaMoeOp.vmm_bytes_for(world, **SHAPE, small=512)
op = MegaMoeOp(comm, **SHAPE, inter=2304, act="silu", swiglu_limit=10.0, small=512)  # V4 Pro: inter=3072
```

- Calls with `max_tokens <= 512` run the small path: aiter's rows (V4 Pro
  EP4: its untuned base rows) with mori's settings, bit for bit aiter's small
  route at the same capacity and row precision (`combine_wire="bf16"`; with
  `comb_rows="fp8"`, its default wire). Larger calls run the big path: passes
  of 8192 at EP8 and at EP4 (16384 at EP4 with `comb_rows="fp8"`).
- Keep `small=512` on an instance that also serves prefill: calls with
  `max_tokens <= 512` then take the small path.
- The README's DeepSeek V4 section has the per-token-count timings against
  aiter.

**Shared expert in the launch, per call.** MiniMax M3, a graph of 8 layer
calls with their own weights, warm caches, `m_max` 512; us per call, the
slowest rank's median, mean of 4 runs (both arm orders on two nodes). "+ dense"
is the routed-only call followed by ATOM's shared expert and the add. At EP8
`shared_inter=` is ahead of "+ dense" at 16-320 tokens (by 3-28 us) and at
384-512 (by 9-19 us), 3 us behind at 1 and 4-9 us behind at 321-383. At EP4 it
is ahead from 16 tokens (by 9-46 us) and 3 us behind at 1. With cold caches the
signs are the same, except EP8 at 16 tokens (level); at 1 token both EPs are 6
us behind. Combine rows: bf16 in every column.

| Tokens a rank | EP8 routed | EP8 + dense | EP8 `shared_inter=` | EP8 fused - dense | EP4 routed | EP4 + dense | EP4 `shared_inter=` | EP4 fused - dense |
|---|---|---|---|---|---|---|---|---|
| 1 | 50.5 | 69.0 | 71.7 | +2.6 | 48.0 | 66.5 | 69.0 | +2.5 |
| 16 | 96.7 | 117.3 | 114.1 | -3.3 | 158.7 | 178.3 | 169.7 | -8.6 |
| 64 | 104.8 | 133.3 | 122.9 | -10.4 | 170.1 | 196.6 | 187.3 | -9.3 |
| 88 | 110.9 | 144.6 | 129.1 | -15.4 | 171.6 | 203.7 | 192.2 | -11.5 |
| 96 | 112.7 | 146.9 | 132.1 | -14.8 | 171.7 | 203.7 | 194.4 | -9.3 |
| 128 | 120.0 | 154.8 | 139.3 | -15.4 | 176.5 | 210.1 | 200.3 | -9.8 |
| 144 | 122.5 | 165.9 | 151.2 | -14.7 | 180.3 | 221.8 | 207.9 | -13.9 |
| 160 | 126.5 | 169.7 | 154.4 | -15.3 | 186.8 | 228.6 | 210.8 | -17.8 |
| 176 | 131.3 | 175.5 | 157.9 | -17.5 | 194.2 | 237.1 | 216.6 | -20.5 |
| 192 | 139.2 | 184.9 | 164.5 | -20.3 | 202.0 | 246.4 | 224.9 | -21.4 |
| 208 | 145.9 | 189.7 | 174.5 | -15.2 | 206.8 | 249.5 | 231.1 | -18.4 |
| 216 | 149.7 | 193.1 | 181.2 | -11.9 | 208.8 | 251.7 | 233.1 | -18.6 |
| 256 | 168.1 | 211.2 | 193.8 | -17.4 | 230.8 | 274.0 | 244.5 | -29.6 |
| 320 | 189.1 | 242.6 | 214.2 | -28.4 | 256.4 | 312.0 | 266.1 | -45.9 |
| 352 | 196.1 | 251.3 | 255.9 | +4.5 | 269.3 | 326.1 | 284.5 | -41.6 |
| 384 | 201.4 | 254.2 | 245.6 | -8.7 | 279.7 | 334.1 | 292.7 | -41.4 |
| 512 | 265.7 | 327.9 | 308.7 | -19.2 | 329.4 | 391.0 | 354.9 | -36.2 |

**Coming from aiter's `MegaMoEV2`.**

| aiter `MegaMoEV2` | `MegaMoeOp` |
|---|---|
| weights shuffled for aiter | `MegaMoeWeights.from_aiter(w1, w1_scale, w2, w2_scale)` |
| `forward(x, wts, topk_ids, max_tokens=)` | `op(x, wts, topk_ids, max_tokens=)`, with the same meaning of `max_tokens` |
| `forward(shared_in=)` | `shared_inter=inter` on the small path, or add the shared expert's output in the model |
| `combine_wire="bf16"` / the fp8 return | `comb_rows="bf16"` (the default) / `comb_rows="fp8"` |
| `mask_invalid_slots` | none: `-1` ids are always skipped |
| `slice_output=False` | none: the output is `[T, H]`; pass `out=` to keep it |

## 9. Testing

```bash
export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
pytest tests/python/cco/test_mega_moe_op.py
```

The test runs 8 ranks against a torch reference that emulates the three
rounding points (the expert rows as the call returns them). A row fails above
8 % with fp8 rows; with bf16 rows above 3 % (8 % on the largest-token case's
top-1 net) and a call above relL2 1 %. It checks:

- several token counts on one instance, up to 8192 (`inv_pipe`);
- `warmup()`, then a graph captured at a token count never called before,
  into an `out` allocated inside the capture, replayed with fresh inputs;
- back-to-back calls with a late rank and a different token count per rank,
  among them calls whose ranks run different builds (0 to 4096 tokens: GEMM1
  tile height, layout, GEMM2 item, streamed weights);
- every route on one rank's experts (hot rank), `-1` ids, and a rank with no
  tokens;
- rows that take the P2P fallback (a small `send_slack`);
- two layers through one instance (`expert_weights=` per call) and `out=`;
- 2 ranks;
- the self-test;
- what the constructor refuses (among them more than 128 experts a rank, a
  W1 of 2 GiB, and an explicit `small=` on a DeepSeek V4 layout with
  `act="swigluoai"`, with or without `shared_inter=`);
- every case above with fp8 combine rows (`comb_rows="fp8"`);
- every case above at 96 experts a rank (4 ranks, 384 experts);
- the small path at the MiniMax M3 and DeepSeek V4.1 Flash shapes, 8 and 4
  ranks, and small and big calls on one instance;
- V4.1 Flash small calls in which some ranks send MX fp8 rows at
  `comb_rows="fp8"` (zipf, hot and uneven routes, each with a rank that sends
  them), against a reference with those ranks' rows in MX fp8 and the others
  in bf16: 2 % a row plus twice the row's own fp8 rounding in that reference
  (a lost, stale or doubled expert row that moves its token by more than that
  fails it), relL2 2 % (dense changes below each row's limit), and no farther
  from it than from the all-bf16 reference (a margin of about
  `(2 phi - 1) |mixed - bf16|^2`, `phi` the share of 1x32 groups rounded as
  the reference does: bf16 rows sent in place of fp8 ones, or a rounding that
  differs from the reference's, fail it when they cover more than about half
  of the call's fp8 rounding; bf16 rows from one sender of several can pass).
  The other small-path cases accept the bf16-row reference too. The same calls
  at the default run against the bf16-row reference;
- the shared expert in the launch (`test_mega_moe_shared.py`: MiniMax M3,
  V4.1 Flash and V4 Pro, 8 and 4 ranks).

`tests/python/cco/mm_merge_check.py` (torchrun, 4 or 8 ranks) checks the
return merge bit for bit against its rounding contract, built from the
merge-off op's rows one top-k slot at a time.

## Further reading

- [What every operator has in common](MORI-CCO-FUSED-OPS-GUIDE.md#what-every-operator-has-in-common)
- The operator's [README](https://github.com/ROCm/mori/blob/main/python/mori/ops/mega_moe/README.md):
  design, measurements, changes from the harness example, validation.
- [CCO device API](cco-device-api.md) for the SDMA puts and signals.
