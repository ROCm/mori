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
aiter `bc55ab2cc`, unchanged except for black formatting. The small path's
kernel is copied into `_vendor/small/` from aiter `66f3ad1ee5`, with imports
rewritten and compile options added (`swiglu_alpha`, `coh`, W2 as launch
arguments, and the settings under Small calls, which `config.py` turns on).
Each copy carries the upstream license notice.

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
  (`op(..., expert_weights=w)`), so one instance (two windows, three with the small
  path; two device communicators) can serve every MoE layer of a shape. In a given call every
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
- `act="swigluoai"` (MiniMax M3 / M3.1, with `swiglu_alpha=1.702` and
  `swiglu_limit=7.0`) gives `g * sigmoid(alpha * g) * (u + 1)` with
  `g = min(gate, L)`, `u = clamp(up, -L, L)`, as aiter's `MegaMoEV2`
  `act="swigluoai"`. It needs a `swiglu_limit`. The default is `act="silu"`.
- `m_max` must be a power of two. Every rank calls the op the same number of
  times. The token count may differ per rank and between calls (0 to
  `m_max`): a rank with no tokens still calls, with `T = 0`, because the call
  is collective. There is no padding.
- A pass of the kernel holds as many tokens per rank as GEMM1's LDS tile
  table and the 2 GiB of a 32-bit buffer offset allow (M3: 16384 at EP8, 32768
  at EP4). Past that, a call runs as `n = ceil(max_tokens / pass)` passes of
  `ceil(max_tokens / n)` rows, one after the other on the stream (`m_max`
  without `max_tokens`: then every call runs `n` passes, so pass the hint).
  Two passes cost the same as two calls of half the tokens (M3 EP8, T 20000
  to 32768, both orders, outputs bit for bit equal). `MM_PASS_MAX=N` (alike on
  every rank) caps a pass at N tokens: M3 at EP4 with 16384 against one 32768
  pass is 0.4-0.9 % faster at T 8192, 16384 and 32768 and 0-1.3 % slower at
  24576 (both orders); the default stays one pass.
- At 4 ranks, in calls of 2048 or more tokens per rank:
  - The last 96 of 256 workgroups run no GEMM1 tile. They start GEMM2 at once, with lever 2 waiting for each row
    tile, so GEMM2 items, and with them the combine's puts, start while GEMM1 runs.
  - Why it pays at 4 ranks: the combine moves its rows over 3 links instead of 7, at the copy engine's ~57 GB/s a
    link. In M3 at T 32768 it landed 1.3 ms after GEMM2's end; now it lands 0.3 ms after.
  - M3 EP4 against none (chain 8, both orders, outputs bit for bit equal):

    | tokens per rank | change |
    |---|---|
    | 2048 | -3 % |
    | 4096 | -9 % |
    | 8192-32768 | -12..-14 % |
    | 640-1024 | +1..+2 % (hence the 2048 floor) |

  - 80 and 112 early workgroups lose to 96.
  - At EP8, 32 or 64 early workgroups cost 0.4-3 %, so other world sizes keep it off.
  - Moving the combine's puts to a second SDMA channel, issued by the last early workgroup, measured
    1.000-1.005 at EP4 T 2048-32768: dispatch and combine share one copy engine per link, which is
    busy 88-94 % of the call from T 8192.
  - `MM_G1_EARLY=K` (0 = off) and `MM_G1_EARLY_MIN=N` override it.
- `out=`: a caller-owned bf16 `[T, H]` to write. Without it the result is a
  view of the op's buffer and the next call overwrites it. `stream=`: where to
  issue (default: the current stream).
- `max_tokens=`: the largest `T` any rank passes in this call, the same on
  every rank. It picks the path (Small calls) and the number of passes;
  `None` stands for `m_max`.
- Calls must not overlap: not two calls of one instance, and not calls of two
  instances on different streams (each call is a persistent grid that waits
  for the peers' grids). Two-batch overlap of two layer calls is not possible.
- A failure is fatal for the communicator. The kernel waits for its peers
  without a time limit, so if one rank raises before its launch (a refused
  input, an OOM) or dies, the other ranks wait in the kernel for good, and
  nothing recovers the communicator. There is no peer-wait timeout yet.
- Each per-call choice (How it works) is a separate build that compiles at
  its first call. `warmup()` (collective) compiles all of the builds `m_max`
  can reach, at load time. MiniMax M3 at `m_max` 16384 with `small=512` has
  7 builds and 10 small-path buckets (bucket 176 reuses bucket 128's kernel):
  about 110 s with an empty JIT cache, 50 s with a filled one. After `warmup()`, any token count and any `out=` buffer
  can be captured in a CUDA graph with no further call.
- Integrating into a serving framework (`max_tokens` from DP attention, CUDA
  graph padding, the shared expert and routed scaling outside the op): see
  `docs/fused-mega-moe.md`, section 8.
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
   GEMM2 items by ticket (128 rows by 512 columns when `inter >= 3072`, else
   256 by 256). An item waits only for its own row tile, not for the whole of
   GEMM1. Each row is weighted, quantised to fp8 1x32 and written
   to `S`. Workgroup 0 puts finished chunks back to the token owners with
   remote signals. A row past the end of `S` is stored by the CUs into the
   owner's `comb_inp` instead.
6. **Handoff.** One grid barrier, then the combine sums each token's top-k rows
   in fp32 and writes bf16.

**Per call.** Every rank first picks the path, the same one on every rank: the
small path when the instance has one and `max_tokens` (else `m_max`) fits its
capacity (Small calls). On the big path each choice below is by this rank's
token count T, a separate build compiled at its first use. Ranks may choose
differently in one call.

| T | choice |
|---|---|
| any, when `max_tokens` (else `m_max`) <= the small capacity | the small path: the kernel of T's token bucket (1, 4, 8, ..., 256; 512 at capacity 512; at EP8 capacity 512 also 176, bucket 128's kernel for T 152-215) |
| <= 2 | GEMM1 tiles 256 columns wide (twice the work units; when `inter <= 4096`), and 64-row tiles with at most 32 valid rows run 32 rows of MFMAs |
| 4 .. 128 | W1 and W2 loads streamed (`nt`, no L2 allocation) |
| <= 256 | the prepare publishes each run as one put (no counting sort), and GEMM1 publishes each tile to GEMM2 at once |
| < 512 | the combine waits and counts only in the blocks that own tokens |
| <= 1024 | one workgroup builds the receiver's layout in LDS |

At every T, the layout acquires once per workgroup, a block releases only
what it wrote, and the layout-done count is one atomic. Above 1024 tokens
(the grid layout), the tile scheduler starts at the layout's first rendezvous. The combine counts done blocks in
two levels and polls its flags relaxed, with one acquire per workgroup, and
issues all of a token's loads before its math. The prepare computes peer
addresses from the window's base and stride, and issues its reads before its
remote stores. With 128-row tiles, GEMM1 runs each k-step K-half major, so the
next step's weights are issued half a step before their use, and issues its
scheduler round trips before the epilogue instead of after it. It copies the
next A k-step straight to LDS, with alias scopes that let the k-step's LDS reads
run while the copy is in flight. Its quant store takes each 32-value group's
max across lanes with DPP, and keeps the tile index in a scalar register.
With 128 x 512 items, GEMM2's epilogue computes the row scales in one pass, and
an item whose second 64-row half is padding runs only its first half. These
keep the results bit-identical.

The op owns two cco windows: the dispatch window and the return window, with
`comb_inp` behind it. Each window has its own device communicator, so the two
stages keep separate SDMA signal counters. The two stages share the per-peer
queue. The small path adds a third window.

## Small calls

MiniMax M3 / M3.1 Flash at EP8 (hidden 6144, inter 3072, 128 experts, top-4,
`act="swigluoai"`) has a second path for decode-sized calls: aiter's
small-input kernel (`mega_moe_small_m.py`, aiter `66f3ad1ee5`), copied into
`_vendor/small/`, on a third cco window. One launch does the quant, the
dispatch (CU stores into the peers' windows), GEMM1, GEMM2 and the combine,
with no host work. The weights are the same `MegaMoeWeights`.

- **Instance.** `MegaMoeOp(..., small=None)` (auto) gives a small capacity of
  256 tokens per rank when `m_max <= 256` and 512 when `m_max <= 512`, if the
  instance is supported: gfx950 with 256 CUs, (world, experts per rank, hidden,
  inter, topk) = (8, 16, 6144, 3072, 4) (EP8) or (4, 32, 6144, 3072, 4) (EP4),
  uncached cco windows and `act="swigluoai"`. Otherwise it is off. `small=0` is off: the op is exactly
  the one without the path. `small=256` / `small=512` turn it on (for example
  at `m_max` 4096) and raise `ValueError` when the instance is not
  supported. `MM_SMALL=auto|0|256|512` overrides `small=`; set
  it alike on every rank.
- **Call.** A call takes the small path iff the instance has one and
  `max_tokens` (`m_max` without it) <= the capacity. Every input of the rule
  is the same on every rank, so every rank takes the same path. With auto
  (`m_max <= 512`) every call is small, hint or not. With `m_max` 4096 and
  `small=512` a call is small only with `max_tokens <= 512`. A CUDA graph
  keeps the path it captured.
- **The hint.** `max_tokens` is the largest `T` any rank passes in this call,
  the same on every rank, like `topk`. The op checks
  `T <= max_tokens <= m_max` (`ValueError`). It cannot see the other ranks'
  values: a rank passing a different `max_tokens` hangs the call.
- **Kernels.** Each rank runs the kernel of its own `T`'s nearest token
  bucket (1, 4, 8, 16, 32, 64, 128, 256, and 512 at capacity 512; a rank with
  `T = 0` runs bucket 1). Two extra buckets run bucket 128's kernel
  (`EXTRA_BUCKETS`): EP8 176 at capacity 512 (T 152-215) and EP4 192 at
  capacities 256 and 512 (T 160-223). Each bucket compiles at its first use,
  in seconds.
- **Settings.** `_vendor/small/config.py` holds aiter's compile settings per
  bucket and mori's changes on top of them (`OVERRIDES`), each measured at M3
  EP8: one source-flag poll per XCD and lighter flag fences (every bucket),
  three W2 steps in flight and split-K for the second round of GEMM1 tiles
  (buckets 1 and 4), producers that send their rows before reading the launch
  state (1-128, and 256 at capacity 256), each wave quantizing a share of the
  row (1-128), more producer CTAs (64, 128), fewer elsewhere (64 in bucket
  32; 64 in 256 and 32 in 512, each wave sending its own token, the
  producers first: T 384-512 -4..-13 us per call, T 216-376 -1..-8, T 24
  -1..-3), two W2 steps in flight (256 and 512), and 128-row GEMM1 pairs
  once
  the tiles exceed one round of the grid (256, and 512 at capacity 512; not
  on a rank that reads W1 through the cache: a hot expert or many rows). The flag and fence settings
  (`PROTOCOL_KWARGS`) are kept the same in every bucket; the others may differ
  per bucket, so per rank in one call. EP4 has its own tables
  (`KERNEL_KWARGS_EP4`, from aiter's EP4 tune of the same kernel) and
  `OVERRIDES_EP4`: EP8's settings, measured again at EP4, except the
  producer counts (bucket 512: 128 producers, each wave sending its own
  token; T 384-512 -1..-7 us). At EP4, buckets 64, 128 and 256 (every rank
  has 32 one-expert m-tiles, so 1.5 rounds of GEMM1 units) reverse the first
  round of GEMM1 claims of each XCD slice (`g1_rev`): the producer CTAs claim
  last and stream weights ~1.5x faster than the other CTA of their CU, so they
  take the slice's first m-tiles. Buckets 64 and 128 (one build) also keep
  every CTA in GEMM1 until the slice is claimed (`g2_early` off), so the
  producers run the second round, and keep two W2 steps in flight. While a
  CTA waits for the plan, its other waves load the first K steps of its
  first GEMM1 unit's W1 into L2 (`w1_touch`: 6 steps in buckets 64 and 128,
  3 in 256; the unit follows from the CTA's claim when every expert has one
  m-tile), so GEMM1, which streams W1 from HBM, starts with them in L2:
  -5..-7 us per call at T 48-144 cold, neutral warm. It is off at EP8,
  where it lost 1-7 us cold.
- **Work placement and cache warm-up** (capacity 512 unless noted; each is a
  permutation of the work or a load that only warms a cache, so the outputs
  are bit-identical with it off). Gains are per call of a chain of 8 layers,
  both arm orders, measured alone:
  - `g1_hand=48` (EP8 buckets 64 and 128, and 176 on 128's build): an XCD
    slice of 33-48 GEMM1 units is dealt statically, CTA `j = b >> 3` of the
    XCD runs unit `j`, so with the hardware's round-robin dispatch of
    workgroups to XCDs the two CTAs of a CU hold at most two units and no CU
    idles (claimed, T 128 left 35 CUs idle and 163 with two units). A CTA
    owns its unit only if its atomic OR on the XCD's position mask set the
    bit, and a CTA past its unit, or without one, takes the unclaimed ones,
    so any dispatch order runs each unit exactly once. T 88-192 -1.3..-6.8
    us.
  - `g_deal` (EP4 bucket 128, and 192 on its build): when every local expert
    is one m-tile, the XCD slices take the m-tiles dealt by row count (most
    rows first, snake order over the 8 XCDs) instead of in expert order, so
    no XCD holds most of the full-height m-tiles. T 128-160 -2..-3 us warm,
    T 96-176 -3..-6 cold.
  - `front_split=20` (EP4 bucket 128, and 192 on its build): the producers
    send the first 4 of the row's 6 chunks of 1024 values (with every scale,
    count and slot), and the last producer of the rank to arrive at a
    rank-local barrier flags the destinations; each producer sends the rest
    once it has arrived (bit 16). The plan
    starts on that flag, and a GEMM1 unit waits for the final source flags only
    before its activation loads of K step 32. EP4 T 160-223 run bucket 128's
    build (`EXTRA_BUCKETS`) to keep it. T 128-223 -1.5..-5.8 us warm,
    -1..-8 cold; no gain at EP8.
  - `w2s_touch=3` (EP8 buckets 64 and 256, EP4 16-256): while the plan
    waits, every CTA loads one dword of each 128-byte line of its XCD's
    predicted share of the W2 scales, which GEMM2 reads through L2. Cold
    EP8 T 64-88 -5..-7 us, EP4 T 16-32 -9..-12; warm within the A/A spread.
- **Memory.** The window holds every source's token rows, the routes, the
  counters and the combine input: 36.9 MiB at capacity 256, 73.8 MiB at 512
  (EP4: 18.7 and 37.4 MiB).
  GEMM1's output reuses the op's buffer. `vmm_bytes_for(..., small=)`
  counts the window (auto: every M3-shaped `m_max <= 512`). A VMM sized
  without it fails at construction, with an error that names `small=0`.
  Outside the window each instance also allocates 16 MiB of device memory
  for the split-K partials of buckets 1 and 4.
- **BF16 rows.** The expert rows come back in bf16, not fp8 1x32, so the
  output differs from the big path's by the fp8 rounding of the rows.
- **Contract.** The rest is the big path's: without `out=` the result aliases
  the op's buffer; after `warmup()` (which compiles every bucket) any T and
  `out=` can be captured, the output pointer being a launch argument.
  `stats()` counts no small call, and `MM_TRACE` does not cover the path. An expert takes at most world x capacity
  rows a call, which distinct ids per token always respect.
- **Shared expert.** `MegaMoeOp(..., shared_inter=inter)` (M3: 3072, `act="swigluoai"`) computes the rank's
  shared expert in the same launch and returns `bf16(f32(routed) + f32(shared))`, bit for bit what ATOM's
  `MiniMaxM3MLP` + `routed.add_(shared)` give on the routed small-path output (ATOM's Triton `quantize_fp8`,
  swigluoai and MXFP8 quant; AITER's 1x32 MXFP8 GEMMs with the split-K of their tuned row for the rank's own
  T). It differs from a dense chain that quantizes x with aiter's `dynamic_mxfp8_quant` (that takes the next
  E8M0 scale when a group's amax / 448 is a power of 2), and from big-path routed output (fp8 rows). Weights: `preshuffle_shared_weights(ws1, ws1_scale, ws2, ws2_scale)` (E4M3 in aiter's (16,
  16) preshuffle, row-major E8M0 1x32 scales, as ATOM holds them) passed as `preshuffle_weights(..., shared=)`.
  The kernel quantizes x, runs the GEMM1 + swigluoai + quant units while the dispatch is in flight and the GEMM2
  units into the output rows, and the combine adds the routed sum (`_vendor/small/shared_expert.py`). Small calls
  only: the constructor refuses `shared_inter=` unless the small path is on and `m_max` <= its capacity.
  Cost: the table at the end of this section. It costs more over the routed-only call than the ~11 us of HBM time
  of its 58 MB: each unit streams its weight slice through a register ring (6 steps of GEMM1, 4 of GEMM2), so it is
  bound by load latency, and each 64-row m-tile reads the weights again. Defaults (`config.shared_kwargs`): 32 x 64
  x 128 tiles below 32 rows, 64 x 64 x 128 from 32; GEMM1 units on the CTAs of the CUs without a producer when one
  turn holds them, else on every CTA; below 128 rows at most 224 producer CTAs; at EP4 bucket 64 (T 48-95) aiter's
  GEMM1 claim order and W2 prefetch (`SH_AITER_KEYS`; the routed-only `g1_rev` / `g2_pf` there cost 4-15 us). Per
  bucket on top (`SH_KWARGS`): fewer producer CTAs, so the units fit the producer-free CTAs and run while the rows
  are sent (EP8 128 in buckets 32-256 and 32 in 512, but 120 in bucket 16 so its rows go out sooner; EP4 160 /
  192 / 176 / 64 / 32 in buckets 16 / 64 / 128 / 256 / 512), `prod_early=3` (EP8 buckets 64-256, EP4 128: its bit
  4 needs a producer per row), and, during the plan wait, one dword of every 128-byte line of the XCD's eighth of
  the shared gate_up and its scales loaded (`pg_touch=16`; not bucket 512, nor EP8 bucket 16; at EP8 buckets 128 /
  176 / 256 spread over 32 / 24 / 36 CTAs of the XCD, and at EP4 bucket 128 also a dword per 64 KiB of the shared
  down weight). EP4 buckets 16 / 32 (one shared m-tile, so each weight line is read once) stream the shared
  weights past the caches (`sh_wcm=515`), and EP4 bucket 256 takes aiter's GEMM1 claim order. Against the earlier
  defaults: EP8 T 32-512 -12..-35 us warm, EP4 T 72-512 -11..-41, and these rows another -1..-8 at T 12-47 and
  -0.3..-8 at T 96-383. Shared mode drops the routed-only `g1_hand`, `g_deal`, `front_split` and `w2s_touch`.
- **Cache scope.** Every store into a small window is written through to
  memory (rows as 16-byte `sc0 sc1` stores, scales and route words as 4-byte
  ones, counters and flags as system atomics or stores), so no dirty window
  line is left in L2 after a call; this costs nothing measurable. For A/B
  runs: `MM_SMALL_COH=0` is aiter's cache scope (without the lighter flag
  fences, which rely on the written-through stores), `2` adds a system-scope
  acquire after the source and combine waits (+2..6 us). Ranks that disagree
  on `small=` / `MM_SMALL` / `MM_SMALL_COH` get a ValueError at construction.
- **Shared expert, measured without gain** (chain of 8 layers, EP8 unless noted): aiter's GEMM1 placement (the
  producer-free CTAs for up to two turns: +19..+32 us where units take two turns); 64 x 128 x 256 units with ring 2
  / 4 (9-19 us behind the narrow units); deeper GEMM2 ring 6 / 8 (level; split 2 spills); the shared GEMM2 right
  after GEMM1 (+53..+65 us) or between the routed GEMM1 and GEMM2 (+50..+78, single call); 32-row tiles with ring
  6 / 8 (level); 224 producers at bucket 128 (+3..+6 us).

Shared expert in the launch, per call (MiniMax M3, a graph of 8 layer calls with their own weights,
`mega_moe_bench.py --chain 8`, warm caches, `m_max` 512; us, the slowest rank's median, mean of 4 runs: both arm
orders on two nodes; "+ dense": the routed-only call followed by ATOM's shared expert and the add). EP8: ahead of
"+ dense" at 16-320 tokens (3-28 us) and 384-512 (9-19 us), 3 us behind at 1, and 4-9 us behind at 321-383, where
the sixth 64-row shared m-tile makes more shared GEMM1 units (288) than CTAs without a producer (254). EP4: ahead
from 16 tokens (9-46 us), 3 us behind at 1. Cold caches (1 GiB flushed before every replay): the same signs, except
EP8 at 16 tokens (level); at 1 token both EPs are 6 us behind.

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

Against aiter's MegaMoE small kernel (the same setup; aiter: the faster of its M3.1 EP4 tune `small_m31` and `auto`
per token count, with the same dense shared expert; in brackets the ratio mori / aiter):

| Tokens a rank | EP8 routed | aiter routed | EP8 best with shared | aiter + dense | EP4 routed | aiter routed | EP4 best with shared | aiter + dense |
|---|---|---|---|---|---|---|---|---|
| 1 | 50.5 | 57.2 (0.88) | 69.0 (+ dense) | 75.8 (0.91) | 48.0 | 54.8 (0.88) | 66.5 (+ dense) | 72.9 (0.91) |
| 16 | 96.7 | 100.8 (0.96) | 114.1 (fused) | 121.8 (0.94) | 158.7 | 161.9 (0.98) | 169.7 (fused) | 182.6 (0.93) |
| 64 | 104.8 | 111.7 (0.94) | 122.9 (fused) | 141.0 (0.87) | 170.1 | 173.6 (0.98) | 187.3 (fused) | 200.4 (0.93) |
| 88 | 110.9 | 118.8 (0.93) | 129.1 (fused) | 154.8 (0.83) | 171.6 | 177.3 (0.97) | 192.2 (fused) | 212.7 (0.90) |
| 96 | 112.7 | 127.3 (0.89) | 132.1 (fused) | 160.6 (0.82) | 171.7 | 193.1 (0.89) | 194.4 (fused) | 226.1 (0.86) |
| 128 | 120.0 | 134.1 (0.89) | 139.3 (fused) | 170.0 (0.82) | 176.5 | 199.2 (0.89) | 200.3 (fused) | 235.3 (0.85) |
| 144 | 122.5 | 138.5 (0.88) | 151.2 (fused) | 182.3 (0.83) | 180.3 | 203.0 (0.89) | 207.9 (fused) | 246.4 (0.84) |
| 160 | 126.5 | 143.9 (0.88) | 154.4 (fused) | 188.5 (0.82) | 186.8 | 208.3 (0.90) | 210.8 (fused) | 252.7 (0.83) |
| 176 | 131.3 | 147.8 (0.89) | 157.9 (fused) | 194.1 (0.81) | 194.2 | 214.7 (0.90) | 216.6 (fused) | 260.4 (0.83) |
| 192 | 139.2 | 149.5 (0.93) | 164.5 (fused) | 194.8 (0.84) | 202.0 | 213.7 (0.95) | 224.9 (fused) | 259.6 (0.87) |
| 208 | 145.9 | 153.8 (0.95) | 174.5 (fused) | 197.5 (0.88) | 206.8 | 219.6 (0.94) | 231.1 (fused) | 262.9 (0.88) |
| 216 | 149.7 | 158.4 (0.95) | 181.2 (fused) | 202.4 (0.90) | 208.8 | 222.0 (0.94) | 233.1 (fused) | 266.4 (0.88) |
| 256 | 168.1 | 204.6 (0.82) | 193.8 (fused) | 250.9 (0.77) | 230.8 | 239.1 (0.97) | 244.5 (fused) | 285.4 (0.86) |
| 320 | 189.1 | 221.5 (0.85) | 214.2 (fused) | 277.9 (0.77) | 256.4 | 265.5 (0.97) | 266.1 (fused) | 323.2 (0.82) |
| 352 | 196.1 | 229.2 (0.86) | 251.3 (+ dense) | 288.1 (0.87) | 269.3 | 278.9 (0.97) | 284.5 (fused) | 338.0 (0.84) |
| 384 | 201.4 | 236.5 (0.85) | 245.6 (fused) | 292.9 (0.84) | 279.7 | 291.1 (0.96) | 292.7 (fused) | 346.3 (0.85) |
| 512 | 265.7 | 288.8 (0.92) | 308.7 (fused) | 352.3 (0.88) | 329.4 | 376.5 (0.87) | 354.9 (fused) | 438.9 (0.81) |

## Limits

- gfx950 only. 2 to 8 ranks in one node (one LSA domain). Measured on 8, and
  on 4 for MiniMax M3.
- At most 64 experts per rank. `topk` up to 16. `hidden` and `inter` must be
  multiples of 256.
- A pass is limited by GEMM1's LDS table at 128-row tiles and by 2 GiB for
  the dispatch window and GEMM1's output; a larger `m_max` runs larger calls as
  several passes (Usage). One pass on 8 ranks: flash 8192, v4_pro 8192 (its
  GEMM1 output passes 2 GiB at 16384: fa28211fb failed there at the first
  call), M3 16384; M3 at EP4: 32768.
- Small calls on a large `m_max` cost more: some per-call work scales with the
  capacity, and if 64-row tiles of the capacity do not fit GEMM1's LDS table,
  small calls use 128-row tiles too. Size `m_max` to the largest batch you
  serve.
- The return is always fp8 1x32. aiter's default returns bf16 below a capacity
  of 1024 tokens per rank. In that range the outputs differ from aiter's
  default by the fp8 rounding of the expert rows (relL2 about 2.7e-2).
- NaN: when a 32-value group of GEMM2's output holds a NaN, aiter writes a NaN
  scale for the whole group. This kernel quantises the other values of the
  group, so only that element is NaN.
- The grid is persistent and has grid barriers. A kernel that waits on this
  one must not run at the same time.
- The shared expert is in the launch only on the small path (`shared_inter=`, Small calls).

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
  skew control. The choices above can be turned off for A/B runs, at
  construction: `MM_FX=0` (the fixed-cost set), `MM_COMB_ACT=0`,
  `MM_LAY1_MAX=0`, `MM_W1_NT=0 MM_W2_NT=0`, `MM_G1_TN=0 MM_G1_SH=0`,
  `MM_G1_KHM=0 MM_G1_ET0=0`, `MM_COMB_LDF=0`, `MM_G1_LEAN=0`, `MM_G1_DMA=0`,
  `MM_G2_SHAPE=256x256 MM_G2_EPI_LR=0` (GEMM2 items of 256 x 256, as in
  example 14; `MM_G2_HK=0` alone keeps 128 x 512 without the half items).
  Below `inter` 3072 the items stay 256 x 256: flash (`inter` 2304) ran 5-12 %
  slower with 128 x 512 at up to 1024 tokens.

## Validation

- `tests/python/cco/test_mega_moe_op.py` (8 ranks) checks against a torch
  reference that emulates the three MX fp8 rounding points:
  - one instance, token counts 1, 128, 777, 1024 and 4096;
  - graph replay with fresh inputs;
  - back-to-back calls with a late rank and a different token count per rank;
  - the self-test;
  - what the constructor refuses, with SDMA on and off;
  - every case again with `act="swigluoai"`.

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
- The small path (`--case small`, `--case mixed`, MiniMax M3 shape), against
  the reference with bf16 expert rows:
  - `m_max` 256 (auto): every token bucket from 0 to 256 tokens, graphs at 1,
    256 and uneven counts, calls mixing every size class on the ranks (0
    included), a late rank, hot / `-1` / zipf routes, two layers into an
    `out=` whose tail must stay untouched, a second instance in the same
    process, and 200 back-to-back calls of 0-16 tokens with no host sync;
  - `m_max` 4096 with `small=512`: small and big calls back to back on one
    instance, the path chosen by `max_tokens=`, a late rank, one graph holding
    a small and a big call, and what the call and the constructor refuse.

  Per-row relative error is at most 0.44 % (tolerance 2 %). relL2 is 0.24 to
  0.34 %. With mori's settings off and `MM_SMALL_COH=0` the copied kernel is
  bit for bit aiter's on the same window. With them on, the outputs are still
  bit for bit aiter's at 1, 8 and 64 tokens, uneven and hot (the split-K of
  buckets 1 and 4 adds its fp32 parts in a fixed order, so where it splits a
  result can differ in the last bit). The big path's tests pass unchanged with
  the small path present.
- EP4 (4 ranks, M3): the small path's cases (`test_small_path_m3_ep4`, and
  `--case mixed` on 4 ranks) pass; the bench checks 1 to 512 tokens eager,
  graph and uneven (relL2 0.18 to 0.23 %), and the big path at `m_max` 32768
  1024 to 32768 tokens eager and graph, uneven (one rank at 0) and back to
  back with a late rank (relL2 0.38 to 0.40 %).
- Passes (`--case passes`, M3 on 8 ranks at `m_max` 32768): 17000 tokens a
  rank, uneven counts with 0 and 1, a call without `max_tokens`, and a graph
  of a two-pass call. The bench adds 1 to 32768 tokens, hot routing and a late
  rank; one call of two passes is bit for bit two calls of an `m_max` 16384
  instance. v4_pro at `m_max` 16384 (passes of 8192) passes the reference.
- The per-call choices (How it works) on and off give bit-identical outputs:
  m3 and flash, 1 to 1024 tokens, `m_max` 256 and 4096, eager and graph.
  With them on, the M3 shape passes the reference at 1 to 4096 tokens, with
  uneven counts per rank (with ranks taking different choices in one call),
  zipf routing, and `experts == world`. GEMM1's K-half-major k-step and early
  round trips and the combine's loads-first loop on and off give bit-identical
  outputs at M3, `m_max` 16384, 1 to 16384 tokens and uneven counts.
- Shared mode (`tests/python/cco/test_mega_moe_shared.py`, EP8 and EP4): bit
  for bit against the routed-only op + ATOM's dense shared expert
  (`mm_atom_ref.py`) + `routed.add_(shared)`: one instance, 1 to 512 tokens
  (GEMM1 split 2 at 33-64 and 177-192), per-rank counts with empty ranks, a
  late rank, 4 graph replays back to back with fresh inputs, and what the
  constructor and a call refuse. In chains of 8 layers every fused call
  matches its eager call bit for bit. The routed-only op compiles to the same
  ISA and gives bit-identical outputs with the shared mode present.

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
| `small.py` | the small path: its window, tables, selection rule and launch |
| `_vendor/` | the aiter helpers, copied |
| `_vendor/small/` | aiter's small-input kernel and its helpers, copied; `config.py` = the token buckets' compile settings |
