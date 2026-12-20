# `mori.ops.mega_moe` -- an expert-parallel MoE layer in one launch

`MegaMoeOp` runs a whole EP MoE layer in one persistent kernel: dispatch,
GEMM1 + SwiGLU, GEMM2 and combine. Each rank owns `experts / world` experts.
A call takes this rank's tokens and their top-k routing, and returns

    out[t] = sum_k  w[t, k] * W2[e] @ SwiGLU(W1[e] @ x[t]),   e = ids[t, k]

in bf16. Weights are MX fp4. The layer quantises activations to 1x32 MX fp8
itself (a8w4). The expert rows travel back as bf16 (`comb_rows="bf16"`, the
default) or, with `comb_rows="fp8"`, as fp8 1x32. The SDMA copy engines move the tokens to the experts' ranks and
the expert rows back, over cco. GEMM work starts on rows that have landed, and
the return puts leave while GEMM2 still runs.

The operator is example 14 of `mori-harness` (the SDMA MegaMoE layer in one
launch) made into a library op. Its kernels are examples 13 and 11 of
`examples/cco/python` with that example's changes. For finite inputs the output
with `comb_rows="fp8"` is bit for bit that of aiter's `MegaMoEV2` (a8w4, fp8
return); with bf16 rows, at up to 512 tokens a rank, that of its small route
with `combine_wire="bf16"`.

The package does not depend on aiter, and all communication is cco. The
helpers the kernels need from aiter (FlyDSL buffer ops, the MegaMoE GEMM1 tile,
the SiLU + quant epilogue, the activation quant) are copied into `_vendor/` from
aiter `bc55ab2cc`, unchanged except for black formatting. The small path's
kernel is copied into `_vendor/small/` from aiter `66f3ad1ee5`, with imports
rewritten and compile options added (`swiglu_alpha`, `coh`, W2 as launch
arguments, and the settings under Small calls, which `config.py` turns on).
Each copy carries the upstream license notice.

## User guide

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

The package exports `MegaMoeOp`, `MegaMoeWeights`, `MegaMoeSharedWeights`, `preshuffle_weights` and
`preshuffle_shared_weights`.

### Weights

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
  (`op(..., expert_weights=w)`), so one instance can serve every MoE layer of a
  shape. In a given call every rank passes the same layer's weights; a mismatch
  is not detected and gives wrong output.
- The shared expert in the launch (`shared_inter=`): `preshuffle_shared_weights(ws1, ws1_scale, ws2, ws2_scale)`
  passed as `preshuffle_weights(..., shared=)` ([Small calls](#small-calls), Shared expert).
- Ids are physical expert slots: rank `r` owns experts
  `[r * E/world, (r+1) * E/world)` and its `MegaMoeWeights` hold exactly
  those, in order. With EPLB or redundant experts, map logical ids to physical
  slots before the call; `experts` is the physical count (at most 128 per
  rank, whose W1, `experts / world * inter * hidden` bytes, stays under
  2 GiB).

### Constructor

`MegaMoeOp(comm, *, experts, topk, hidden, inter, m_max, ...)`; every rank constructs it with the same arguments.

| kwarg | default | meaning |
|---|---|---|
| `experts`, `topk`, `hidden`, `inter` | | the layer's shape: `experts` divides over the ranks (at most 128 a rank), `topk` 1-16, `hidden` and `inter` multiples of 256 |
| `m_max` | | the most tokens a rank passes in one call, a power of two up to 32768; the windows are sized for it |
| `expert_weights` | `None` | weights bound to the instance; `None`: every call passes its layer's |
| `swiglu_limit` | `None` | `L > 0`: `silu(min(gate, L)) * clamp(up, -L, L)`, as in DeepSeek-V4; `None`: plain SwiGLU. Compiled into the kernels, so it belongs to the instance |
| `act` | `"silu"` | `"swigluoai"` (MiniMax M3 / M3.1, with `swiglu_alpha=1.702` and `swiglu_limit=7.0`): `g * sigmoid(alpha * g) * (u + 1)` with `g = min(gate, L)`, `u = clamp(up, -L, L)`, as aiter's `MegaMoEV2` `act="swigluoai"`; needs a `swiglu_limit` |
| `swiglu_alpha` | 1.702 | the `alpha` of `"swigluoai"` |
| `send_slack` | 4.0 | the return send buffer holds this many times `m_max * topk` rows; rows past it take a slower path (CU stores) |
| `small` | auto | the small path's capacity a rank: auto, `0` (off), `256`, `512` ([Small calls](#small-calls)) |
| `shared_inter` | `None` | `inter`: the call also computes the layer's shared expert (small path only) |
| `comb_rows` | `"bf16"` | the return rows: `"bf16"`, or `"fp8"` (1x32 MX fp8) ([Combine rows](#combine-rows)) |
| `front_rows` | 1 | bit 0: config `FRONT_ROWS` / `SH_FRONT_ROWS` on the small path's bucket rows, bit for bit the outputs without them ([Small calls](#small-calls)) |
| `ret_merge` | 0 | R in 2..4: a token's first R rows bound for one rank return as one row; changes the rounding ([Return merge](#return-merge-mm_ret_merge-opt-in)) |
| `split_calls` | `False` | split decode calls ([Small calls](#small-calls), Split calls) |

The last five have an environment variable (next section). A variable that is set wins over the kwarg; an unset or
empty one leaves the kwarg, and the kwarg `None` (not passed) the default.

### Switches

Every environment variable the op reads (`options.py` holds the same table). The op reads them once, at construction
(`window_bytes_for` / `vmm_bytes_for`: when called). "alike": the value must be the same on every rank; the
constructor exchanges these values and raises `ValueError` on every rank, naming the ones that differ. "voted": a rank
that cannot run the decode communication turns it off on every rank. Kinds: production (a deployment setting),
tuning (A/B and measurement; the defaults are the measured best), test (diagnostics).

| variable | kwarg | kind | alike | default | meaning |
|---|---|---|---|---|---|
| `MM_SMALL` | `small` | production | yes | auto | small-path capacity a rank: `auto`, `0` (off), `256`, `512` |
| `MM_COMB_ROWS` | `comb_rows` | production | yes | `bf16` | return rows: `bf16` or `fp8` |
| `MM_FRONT` | `front_rows` | production | yes | 1 | bit 0: config `FRONT_ROWS` (shared mode: and `SH_FRONT_ROWS`) |
| `MM_RET_MERGE` | `ret_merge` | production | yes | 0 | R in 2..4: the return merge (changes the rounding) |
| `MM_SPLIT` | `split_calls` | production | yes | 0 | 1: split decode calls |
| `MORI_MM_DECODE_COMM` | | production | yes | off | `engine`: the small path's SDMA dispatch tail (config `DC_TAIL`) |
| `MORI_MM_DC_VF` | | production | voted | 0 | 1: the decode communication on an SR-IOV VF too |
| `MM_PASS_MAX` | | tuning | yes | 32768 | at most this many tokens a pass (a power of two) |
| `MM_B16_SEND` | | tuning | yes | 1.5 | bf16 rows: a pass is halved until the return send buffer holds this many times its rows |
| `MM_RET_MERGE_MIN` | | tuning | yes | 0 | the merge only from this `max_tokens` (0: big path from 0, small path config `SMALL_MERGE_MIN`) |
| `MM_RET_MERGE_MAX` | | tuning | yes | 0 | the merge only up to this `max_tokens` (0: no bound) |
| `MM_SPLIT_MIN` | | tuning | yes | config | the smallest `max_tokens` that splits (config `SPLIT_MIN`) |
| `MM_SPLIT_PACK` | | tuning | yes | config | `1` / `0`: every split call / none sends a peer only its tokens' rows (config `SPLIT_PACK`) |
| `MM_SPLIT_GATE` | | tuning | no | 1 | 0: split calls post their copies after the rows |
| `MM_SPLIT_ADD` | | tuning | no | 1 | 0: the op adds `shared_dense`'s rows after the compute kernel |
| `MM_SPLIT_CTAS` | | tuning | no | 64 | the split dispatch kernel's quantizing workgroups (plus the poster with the gate) |
| `MM_FX` | | tuning | yes | 1279 | big path: the fixed-cost bits ([How it works](#how-it-works)) |
| `MM_RULE` | | tuning | yes | by layout | big path: bit 1 the wide GEMM2 items and grid layout, bit 2 the streamed weights ([DeepSeek V4](#deepseek-v4)) |
| `MM_SILU_RCP` | | tuning | no | 0 | 1: GEMM1's SiLU with a reciprocal (`act="silu"`, 1 ulp); 2: in every build |
| `MM_SPLIT_STAMPS` | | test | no | 0 | 1: split calls record both kernels' clocks (`SmallPath.split_stamps`) |

The decode communication and split calls also need mori's `MORI_ENABLE_SDMA=1` and
`MORI_SDMA_ALIGN_DEVICE_DOORBELL=1`, and SDMA queues: the op's first device communicator asks four a peer when
`MORI_MM_DECODE_COMM=engine` or `MM_SPLIT=1`.

### Call

`op(x, topk_weights, topk_ids, *, expert_weights=None, out=None, stream=None, max_tokens=None, shared_dense=None)`

- `x`: bf16 `[T, H]`. `topk_weights`: fp32 `[T, K]`. `topk_ids`: int32
  `[T, K]`, global expert ids. The argument order is aiter's
  `MegaMoEV2.forward(x, wts, topk_ids)`. All contiguous, on the op's device, which must be
  the current device.
- `topk_ids == -1` is no expert: the slot adds nothing (a token of only `-1`
  gets zeros). Ids `>= experts` are undefined. There is no
  `routed_scaling_factor`: fold it into `topk_weights`.
- Every rank calls the op the same number of times. The token count may differ per rank and between calls (0 to
  `m_max`): a rank with no tokens still calls, with `T = 0`, because the call is collective. There is no padding.
- `out=`: a caller-owned bf16 `[T, H]` to write. Without it the result is a
  view of the op's buffer and the next call overwrites it. `stream=`: where to
  issue (default: the current stream).
- `max_tokens=`: the largest `T` any rank passes in this call, the same on
  every rank (`T <= max_tokens <= m_max`; a rank passing another value hangs the call). `None` stands for
  `m_max`. It picks the path (the small path iff the instance has one and `max_tokens` fits its capacity), the
  number of passes ([Passes](#passes)), the return merge and split calls.
- `shared_dense=`: the layer's dense shared expert as the framework runs it, a callable `x -> bf16 [T, H]` called on
  `stream` (not at `T = 0`); the op adds its rows to the output. Pass it on every rank or on none.
  - A routed op: the output is the routed sum plus `shared_dense(x)` on every path (small, split, big, several
    passes: called once on all of `x`), bit for bit what the caller gets adding it after the call.
  - An op with `shared_inter=`: a rank whose rows take dense kernels the fused tiles do not reproduce, or whose `T`
    runs faster as routed + dense (config `SH_DENSE_TOKENS`), runs the routed-only kernel and adds
    `shared_dense(x)`; with split calls on, a call with `shared_dense` and `max_tokens` at least the layout's
    shared-mode `SPLIT_MIN` splits. Ranks that differ hang.

### Lifetime and limits

- Calls must not overlap: not two calls of one instance, and not calls of two
  instances on different streams (each call is a persistent grid that waits
  for the peers' grids). Two-batch overlap of two layer calls is not possible.
- A failure is fatal for the communicator. The kernel waits for its peers
  without a time limit, so if one rank raises before its launch (a refused
  input, an OOM) or dies, the other ranks wait in the kernel for good, and
  nothing recovers the communicator. There is no peer-wait timeout.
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
- `vmm_bytes_for(...)` is the `per_rank_vmm` one instance needs: its windows (two; three with the small path; the
  decode communication adds a 4 KiB one and split calls a stage window) plus its device communicators' resources
  and the VMM rounding. It takes `small=` and `comb_rows=` as the constructor does. Add the needs of every other
  operator on the communicator.
- The op creates two device communicators that ask for one SDMA queue per
  peer (the first asks four with `MORI_MM_DECODE_COMM=engine` or `MM_SPLIT=1`; an op with the
  decode tail or split calls creates a third that asks four). A communicator's queue count is
  fixed by the first device communicator that asks for queues, so create an
  operator that needs more queues on the same communicator before this one.
- With the decode communication, nothing may be in flight on the device when `reset_decode_comm()`, `close()`,
  `Communicator.destroy()`, a new op's constructor or `self_test()` runs ([Small calls](#small-calls), Decode
  communication).
- Limits: [Limits](#limits).

## Design

### How it works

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
   GEMM1. Each row is weighted, rounded to bf16 (one N-half of the item
   through the LDS stage at a time; `comb_rows="fp8"`: quantised to fp8 1x32)
   and written to `S`. Workgroup 0 puts finished chunks back to the token owners with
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
| <= 1024 (V4 Pro EP8: 768, V4.1 Flash EP8: 640) | one workgroup builds the receiver's layout in LDS |
| <= 2048 at EP4 (V4.1 Flash, V4 Pro), <= 4096 on V4.1 Flash EP8, FP8 rows | return puts of 4 (EP4) / 8 (EP8) sort tiles instead of 16 |
| 512 .. 8192 on V4.1 Flash EP4, 512 .. 4096 on V4 Pro EP4, FP8 rows, where the instance's own combine does not (`m_max` 16384 and up) | the combine loads all of a token's rows before its math |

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

Off by default:

- `MM_FX` bit 2048 (`MM_FX=3327`): the prepare takes each token's rows from its
  count atomic's return, keeps a pass's token lists in LDS and stages the
  routes sorted, 16 bytes a store. Not with the single-block prepare (bit 256),
  and off where the lists do not fit GEMM1's LDS pool.
- `MM_FX` bit 4096 (`MM_FX=5375`): wave 0 polls the layout's flags and runs
  the block's one acquire, then one barrier, and the count rendezvous takes no
  acquire.
- `MM_SILU_RCP=1`: GEMM1's SiLU with a reciprocal in place of the IEEE
  divide (`act="silu"`). The SiLU differs by one ulp, so the outputs are not
  bit for bit aiter's.
- `MM_RET_MERGE=R`: a token's first R rows bound for one other rank return
  as one row; this changes the rounding
  ([Return merge](#return-merge-mm_ret_merge-opt-in)).

Bits 2048 and 4096 give bit-identical outputs (V4.1 Flash, V4 Pro and M3 at
EP8 and EP4, 1 to 16384 tokens, uneven counts, rotated calls, zipf and hot
routes). Bit 2048 against the default (both arms the big path with fp8 1x32
combine rows; chain 8, both build orders, two arms a side, all on the same
weights; "A/A": the largest gap between two arms of one build; EP4: the two
orders at once on the two halves of the node; EP8: warm caches only):

| | T 64-1024 | T 2048 | T 4096-16384 | A/A |
|---|---|---|---|---|
| V4.1 Flash EP4, warm | -1.1..0 % | -0.6 % | -1.2..-1.9 % | 1.0 % |
| V4.1 Flash EP4, cold | -1.4..-0.3 % | -0.6 % | -0.7..-1.9 % | 0.9 % |
| V4.1 Flash EP8, warm | | -0.5 % | -0.5..-1.5 % | 0.6 % |
| V4 Pro EP8, warm | | -0.1 % | -0.3..-0.6 % | 0.3 % |
| M3 EP8, warm | | 0.0 % | -0.5..-0.7 % | 0.6 % |

At V4.1 Flash EP4 T 512 and 1024 the gain is beyond that T's own A/A: warm
-0.8 / -1.1 % (A/A 0.7 / 0.45 %), cold -0.9 / -1.4 % (A/A 0.7 / 0.85 %).

The op owns two cco windows: the dispatch window and the return window, with
`comb_inp` behind it. Each window has its own device communicator, so the two
stages keep separate SDMA signal counters. The two stages share the per-peer
queue. The small path adds a third window.

### Passes

A pass of the kernel holds as many tokens per rank as GEMM1's LDS tile
table and the 2 GiB of a 32-bit buffer offset allow (M3: 16384 at EP8 and
EP4; with fp8 rows 32768 at EP4). Past that, a call runs as `n = ceil(max_tokens / pass)` passes of
`ceil(max_tokens / n)` rows, one after the other on the stream (`m_max`
without `max_tokens`: then every call runs `n` passes, so pass the hint).
Two passes cost the same as two calls of half the tokens (M3 EP8, fp8 rows, T 20000
to 32768, both orders, outputs bit for bit equal). `MM_PASS_MAX=N` (alike on
every rank) caps a pass at N tokens: M3 at EP4 with fp8 rows, 16384 against one 32768
pass is 0.4-0.9 % faster at T 8192, 16384 and 32768 and 0-1.3 % slower at
24576 (both orders).

### Early GEMM2 workgroups

At 4 ranks, in calls of 2048 or more tokens per rank:

- The last 96 of 256 workgroups run no GEMM1 tile. They start GEMM2 at once, with lever 2 waiting for each row
  tile, so GEMM2 items, and with them the combine's puts, start while GEMM1 runs.
- Why it pays at 4 ranks: the combine moves its rows over 3 links instead of 7, at the copy engine's ~57 GB/s a
  link. In M3 at T 32768 (fp8 rows) it landed 1.3 ms after GEMM2's end; now it lands 0.3 ms after.
- M3 EP4 against none (fp8 rows, chain 8, both orders, outputs bit for bit equal):

  | tokens per rank | change |
  |---|---|
  | 2048 | -3 % |
  | 4096 | -9 % |
  | 8192-32768 | -12..-14 % |
  | 640-1024 | +1..+2 % (hence the 2048 floor) |

- 80 and 112 early workgroups lose to 96.
- With bf16 rows (twice the return bytes) 8 ranks take 96 from 4096 tokens: Flash / V4 Pro / M3 against none,
  both orders, -9 / -6 / -3 % at 4096, -15 / -8 / -7 % at 8192, -15 / -8 / -9 % at 16384; at 2048 -1.6 / +0.1 /
  +3.9 % (hence the floor); at Flash 64 and 128 lose to 96. With fp8 rows 32 or 64 early workgroups cost 0.4-3 %
  at EP8, so there only 4 ranks take them.
- Moving the combine's puts to a second SDMA channel, issued by the last early workgroup, measured
  1.000-1.005 at EP4 T 2048-32768: dispatch and combine share one copy engine per link, which is
  busy 88-94 % of the call from T 8192.
- `_G1_EARLY_SPANS` (V4.1 Flash EP4, V4 Pro EP4): inside a span the last 128 workgroups first run GEMM1 tiles,
  then leave for GEMM2 once their XCD's list of GEMM1 work has passed 8/16 of the call's work items. Kernels carry
  `_ew128f8`. A span needs 128-row GEMM1 tiles: a call of up to 1024 tokens on 64-row tiles (V4.1 Flash EP4 at
  `m_max` 4096 or less) keeps the rule. Against the rule above at `m_max` 16384 (both orders, warm and cold, outputs
  bit for bit equal):

  | layout, rows | span (tokens a rank) | gain |
  |---|---|---|
  | Flash EP4, fp8 | 1024-3072 | -2.1..-3.6 % at 1024-2048, -1.1..-1.4 % at 2560, -1.5..-2.5 % at 3072 |
  | Flash EP4, bf16 | 768-2047 | -4.3..-4.9 % at 768, -10..-11.5 % at 1024, -10..-10.4 % at 1280-1792, -11..-12 % at 1920-2047 |
  | Pro EP4, fp8 | 1792-4096 | -1.8..-2.7 % at 1792-2048, -3.0..-3.2 % at 2560, -1.7..-2.0 % at 3072, -2.1..-2.8 % at 4096 |
  | Pro EP4, bf16 | 1152-2047 | -6.8..-7.4 % at 1152, -10.8..-11 % at 1280, -13.1..-13.8 % at 1536, -14.5..-14.9 % at 1792, -15.6..-16.8 % at 1920-2047 |

  Slower, level, or behind the span build: from T 513, 32-96 workgroups that skip GEMM1, Flash bf16 rows at 2048,
  Pro fp8 rows at 768-1536, Flash fp8 rows at 4096, and EP8 (+3..+6 %, fp8 rows, Flash and Pro, T 1024-2048).
- A layout listed in `_G1_EARLY_SPANS` (V4.1 Flash EP4, V4 Pro EP4; with bf16 rows V4.1 Flash EP8 and V4 Pro EP8)
  picks its early builds by `max_tokens`: every rank of an uneven call takes the largest rank's (a rank of at most
  256 tokens inside a span keeps its own). With fp8 rows at EP4 (`_G1_SPAN_TOP`) only the largest rank runs the span
  build; a lighter rank (at Flash, one above 256 tokens) takes the rule by `max_tokens` (span builds on every rank:
  Flash 2560, 2048, 1024, 512 -4.3..-5.4 %, Pro 4096, 2048, 2048, 0 0..+0.2 %). Uneven calls against c0505909b
  (both orders, warm and cold):

  | tokens a rank | Flash fp8 rows | Flash bf16 rows | Pro fp8 rows | Pro bf16 rows |
  |---|---|---|---|---|
  | 2048, 1024, 1024, 0 | +0.3..+0.5 % | -1.5..-1.6 % | -2.0..-2.9 % | -16.5..-17.4 % |
  | 2560, 2048, 1024, 512 | -7.8..-9.0 % | | | |
  | 3072, 1536, 1536, 512 | | | -13.6..-14.4 % | |
  | 4096, 2048, 2048, 0 | -6.2..-6.3 % | -8.3..-8.5 % | -7.4..-8.7 % | -17.5..-18.5 % |
  | 8192, 4096, 4096, 0 | -12.8..-13.3 % | -10.5..-10.9 % | -14.0..-14.7 % | -19.5..-19.7 % |

  The 2048-token rank of 2048, 1024, 1024, 0 runs its span build as in a uniform call (it cannot tell the two
  apart): +0.3..+0.5 % here against -2.8..-3.3 % at T 2048.

  | EP8 bf16 rows, tokens a rank | Flash | Pro |
  |---|---|---|
  | 4096, 2048, 2048, 0, 2048, 2048, 1024, 0 | -2.0..-2.2 % | -9.2..-9.6 % |
  | 8192, 4096, 4096, 0, 4096, 4096, 2048, 0 | -11 % | -16..-16.5 % |

### Combine rows

`comb_rows=` (env `MM_COMB_ROWS=bf16|fp8`, alike on every rank, wins; ranks that disagree get a
ValueError at construction) is the precision of the expert rows the combine sums.

- `"bf16"` (the default): each expert row returns as `bf16(f32(row) * f32(weight))` and the combine
  sums a token's rows in f32 in top-k slot order and rounds once, as aiter's `combine_wire="bf16"`.
  The small path sends bf16 rows on every rank and bucket (`bf16_rows_always`). bf16 rows are 1.94x
  the bytes, so the return window (2 GiB) holds fewer rows: a pass is halved until the return send
  buffer has room for 1.5x its rows (`MM_B16_SEND`). GEMM2 stages the rows one N-half of an item at a
  time (the LDS stage holds half the rows' bytes), each put returns 4 sort tiles instead of 16
  (1.5-6 % faster at T 1024-2048, at EP8 also 1.4 % at 4096, level from 8192), and 8
  ranks start 96 early GEMM2 workgroups from 4096 tokens (above). The big path's kernels carry `_cb16`
  (and `_ct4`) in their names.
- `"fp8"`: the rows return as fp8 1x32 (e8m0 scales), half the bytes, as aiter's fp8 return. The
  big path's passes and outputs are the ones it had before bf16 rows existed (on DeepSeek V4 some of its
  kernels differ: DeepSeek V4 per-call settings, below). On the
  small path a DeepSeek V4 rank may then send fp8 rows by aiter's rule (Small calls); M3's small
  path sends bf16 rows in both modes.
- MiniMax M3: the default moves the big path's rows from fp8 1x32 to bf16 (the small path's were
  bf16 already, and its kernels and outputs are the same in both modes). At EP4 a pass then holds
  16384 tokens instead of 32768; at EP8 it stays 16384. relL2 against the f32 reference without row
  rounding is at most 0.37 % with bf16 rows (EP8, T 1-16384); fp8 rows add their 1x32 rounding (2.7 %
  at DeepSeek V4).
- `window_bytes_for` / `vmm_bytes_for` take the same `comb_rows=`.

### Small calls

MiniMax M3 / M3.1 Flash (hidden 6144, inter 3072, 128 experts, top-4,
`act="swigluoai"`) and DeepSeek V4 Pro / V4.1 Flash (384 experts, top-6,
`act="silu"`) have a second path for decode-sized
calls: aiter's small-input kernel (`mega_moe_small_m.py`, aiter `66f3ad1ee5`), copied into
`_vendor/small/`, on a third cco window. One launch does the quant, the
dispatch (CU stores into the peers' windows), GEMM1, GEMM2 and the combine,
with no host work. The weights are the same `MegaMoeWeights`.

- **Instance.** `MegaMoeOp(..., small=None)` (auto) gives a small capacity of
  256 tokens per rank when `m_max <= 256` and 512 when `m_max <= 512`, if the
  instance is supported: gfx950 with 256 CUs, uncached cco windows and
  (world, experts per rank, hidden, inter, topk) one of `small.LAYOUTS`
  with its activation (`LAYOUT_ACT`): M3 (8, 16, 6144, 3072, 4) (EP8) and
  (4, 32, 6144, 3072, 4) (EP4) with `"swigluoai"`; V4 Pro (8, 48, 7168, 3072,
  6) and (4, 96, 7168, 3072, 6), V4.1 Flash (8, 48, 5120, 2304, 6) and (4, 96,
  5120, 2304, 6) with `"silu"`. Otherwise it is off. `small=0` is off: the op is exactly
  the one without the path. `small=256` / `small=512` turn it on (for example
  at `m_max` 4096) and raise `ValueError` when the instance is not
  supported, or on a DeepSeek V4 layout with an `act` other than `"silu"`.
  `MM_SMALL=auto|0|256|512` overrides `small=`; set it alike on every rank.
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
  In shared-expert mode V4 Pro EP4 adds 385 at capacity 512
  (`SH_EXTRA_BUCKETS`) on bucket 512's kernel: T 321-383 leave bucket 256,
  whose kernel takes about 40 us more from T 321 on, and T 384-448 run
  bucket 512's kernel as before. Fused, chain 8, a / new / a2 / new2 on both
  halves of the node: T 321-383 -29.3..-30.8 us warm, -32.0..-34.2 cold;
  with `MM_SPLIT=1` T 321 / 324 -31 / -32, and the split calls of T 336-383
  level. Against aiter `MegaMoEV2` (routed + V4 Pro's dense shared expert):
  0.95-0.96 at T 321-383, warm and cold (1.00 before).
  The other extra buckets at capacity 512 run the next bucket's kernel on
  the upper part of a bucket's range, where it is faster (`EXTRA_BUCKETS`,
  routed only through `SH_SKIP_EXTRA`; `SH_EXTRA_BUCKETS`, shared only;
  V4 Pro EP8 routed: below the table). An extra bucket takes its source's
  entries in every bucket-keyed table, and the T past it up to the next
  bucket's own range run that bucket's kernel as before. Chain 8, a / new /
  a2 / new2, EP4 on both halves, us a call:

  | | bucket (build) | T | warm | cold |
  |---|---|---|---|---|
  | M3 EP8 routed | 416 (512) | 336-383 | -3.3..-4.7 | -1.0..-2.8 |
  | M3 EP4 routed | 384 (512) | 320-383 | -3.0..-3.5 | -2.2..-3.3 |
  | M3 EP8 fused | 385 (512) | 321-383 | -14.6..-18.8 | -14.3..-17.4 |
  | V4 Pro EP8 fused | 448 (512) | 352-383 | -2.1..-4.9 | -1.4..-6.8 |
  | V4.1 Flash EP4 fused | 66 (128) | 65-95 | -7.6..-10.4 | -6.2..-8.9 |
  | V4 Pro EP8 routed | 258 / 340 (256, `g2_pf` 1) | 257-352 | -2.3..-8.7 | -1.8..-10.1 |
  | V4 Pro EP8 routed | 370 (512) | 368-383 | -1.2..-1.8 | -2.2..-5.4 |

  V4 Pro EP8 routed splits bucket 256's range past T 256 in four: 258 and
  340 (T 257-298 / 299-352) on bucket 256's build with `g2_pf` 1 (one W2
  step in flight, a front row; it loses at T 192-208 and from T 360 on), 366
  (T 353-367) on bucket 256's build as before, and 370 (T 368-440) on bucket
  512's.
- **Decode communication (`MORI_MM_DECODE_COMM=engine`, alike on every rank;
  ranks that differ raise at construction, naming it).** With it the op's
  first device communicator asks four SDMA queues a peer. In the buckets of
  `config.DC_TAIL` (EP4, capacity 512) the CUs store chunks 0..S-1 of each
  dispatch row and one gated copy-engine post a peer (queue 3) sends the rest
  while GEMM1 streams W1; the outputs are bit-identical. The tail also needs
  `MORI_ENABLE_SDMA=1` and `MORI_SDMA_ALIGN_DEVICE_DOORBELL=1`, and on an
  SR-IOV VF `MORI_MM_DC_VF=1`; otherwise, if the communicator has fewer than
  four SDMA queues a peer, or if the queue probe fails on a rank, it is off
  with one log line. If a tail does not land within 1 s (a stuck copy engine),
  that call's output rows are NaN on every rank, and so are every later
  small-path call's (no call hangs) until
  `reset_decode_comm()` (collective, nothing in flight) returns True; calls
  are correct again after it. Calls above the small capacity compute normally:
  the big path uses SDMA queue 0 and never waits on queue 3. Queue 3 is the
  process's copy-engine queue for that GPU pair, shared by every communicator
  with four or more queues a peer, so a post parked there also holds every
  later post to queue 3 of that pair: the tail posts of the other ops on that
  device (a tail call of theirs while it is parked fails the same way, and
  that op stays NaN until its own `reset_decode_comm()`) and those of any
  other such communicator in the process. Releases are per device (every op's
  parked posts there at once): `reset_decode_comm()` (False on every rank if
  one stays, with a warning only on the ranks whose device holds it), a new
  op's constructor, `self_test()` and normal interpreter exit (not a signal or
  `os._exit`); `close()` and `Communicator.destroy()` too when the op's own
  tail has a post not done (`close()`: or an error bit). So nothing may be in
  flight on the device (any op, any stream) when `reset_decode_comm()`,
  `close()`, `Communicator.destroy()`, a new op's constructor or `self_test()`
  runs: synchronise the device first. If a post stays, `close()` keeps the
  small window and the decode memory, and `Communicator.destroy()` keeps the
  communicator and its memory, with a warning.
- **Front rows (`front_rows=` / `MM_FRONT`, default 1; alike on every rank, ranks that differ
  raise at construction, naming it).** Bit 0 adds config `FRONT_ROWS` and, in
  shared-expert mode, `SH_FRONT_ROWS` to the bucket rows. The outputs are bit
  for bit those without it.
  - V4 Pro EP4, routed and fused, every bucket: V4.1 Flash EP4's producer
    protocol (per-token counters, direct done flags, 4 BF16 head tokens,
    combine flag first, peer bases in the table, early producers:
    `prod_early` 7, 3 in buckets 256 / 512), and in buckets 8-256 the
    producers' touch of the W2 scales at launch (`w2s_touch` 2).
  - Shared-expert mode, `pg_touch` 17 in the shared variants: while wave 0
    waits for the plan, the first 48 claimers of each XCD load one dword a
    128 B line of its eighth of the shared gate_up and its scales, and the
    first 8 one dword a 64 KiB of the shared down weight and its scales. V4
    Pro EP4 buckets 16-256, V4 Pro EP8 and V4.1 Flash EP8 bucket 512, V4.1
    Flash EP4 buckets 256 / 512, M3 EP8 bucket 8.
  - Shared-expert mode, `sh_xq_fix`: the kernel's MXFP8 quant of x for the
    shared GEMM1 (a wave a row) runs on fixed rows by the free CTA's index
    instead of rows claimed four at a time from a counter. At V4.1 Flash EP8
    T 256 the rows are stored by 2.6 us (p50) instead of 15.2 us, and the
    shared GEMM1 units, which wait for every row, start that much earlier.
    V4.1 Flash EP8 bucket 256, V4 Pro EP8 buckets 256 / 512, V4.1 Flash EP4
    bucket 512.
  - V4 Pro EP4: `b_nt` 3 in bucket 1 (routed), and `g2_steal` (a GEMM2 CTA
    out of units takes one from another XCD's slice) in buckets 8-256 routed,
    16-64 in the shared variants.
  - V4.1 Flash EP8 routed: `grid_mult` 2 in buckets 4 / 16.
  - V4 Pro EP8 routed: `g2_steal` in bucket 64 (the shared variant keeps it
    off), `g2_pf` 1 in the extra buckets 258 / 340 (above).
  - Shared-expert mode, `sh_wcm` 515 (the shared GEMM1 weights loaded sc0 nt,
    the GEMM2 weights nt: a call of one shared m-tile reads each line once):
    V4.1 Flash EP8 buckets 8-32, V4.1 Flash EP4 buckets 8 / 16, V4 Pro EP8,
    M3 EP8 and M3 EP4 bucket 4.
  - Every other layout and bucket runs the default kernels.

  Against `MM_FRONT=0`, capacity 512 (chain 8, uniform routes, both build
  orders, EP4 on both halves of the node; us a call):

  | | T | warm | cold |
  |---|---|---|---|
  | V4 Pro EP4 routed | 1-256 | -2.6..-5.2 | -0.9..-5.0 |
  | V4 Pro EP4 fused | 1-8 | -1.2..-7.1 | -1.3..-6.2 |
  | V4 Pro EP4 fused | 16-256 | -1..-7 | -4..-14 |
  | V4 Pro EP8 fused | 384-512 | -7.7..-10.0 | -10.6..-14.5 |
  | V4.1 Flash EP8 fused | 192-383 | -1.7..-3.4 | -1.8..-3.6 |
  | V4.1 Flash EP8 fused | 384-512 | -5.3..-6.3 | -8.0..-9.4 |
  | V4.1 Flash EP4 fused | 256-512 | -1.0..-4.5 | -1.5..-5.4 |
  | M3 EP8 fused | 6-11 | -0.1..-0.9 | -5.5..-6.3 |

  V4 Pro EP4 T 512 is level. Capacity 256 (`m_max` 256): V4 Pro EP4 routed
  -2.3..-10.2 warm, fused -2.4..-10.5 warm and -3.1..-10.2 cold at T 1-256;
  V4.1 Flash EP4 fused T 192 / 256 -10.5 / -5.7 cold. Against aiter
  `MegaMoEV2` (`combine_wire="bf16"`, same weights, warm): V4 Pro EP4 routed
  0.90-1.01 at T 1-384 (small route); V4 Pro EP8 fused 0.92 / 0.91 / 0.92 at
  T 384 / 480 / 512 (aiter routed + the dense shared expert; 0.93-0.95
  with `MM_FRONT=0`); V4.1 Flash EP8 fused 1.000-1.017 at T 192-384 (aiter's
  fused shared expert, the faster of its small and default routes; 1.012-1.028
  without `sh_xq_fix`). With `MM_RET_MERGE=3` the two add where the merge is
  on (V4 Pro EP4 routed T 480 / 512 -8.9 / -14.0 warm, fused T 512 -13.4;
  V4.1 Flash EP4 fused T 512 -8.3 warm, -9.6 cold), and the outputs are bit
  for bit those of the merge alone.

  Those rows against the rows before them (capacity 512, chain 8, uniform
  routes, a / new / a2 / new2 in a Latin square, EP4 on both halves; us a
  call):

  | | T | warm | cold |
  |---|---|---|---|
  | V4 Pro EP4 routed | 1-2 | -2.4..-3.1 | -2.2..-5.5 |
  | V4 Pro EP4 routed | 8-160 | -8..-37 | -10..-38 |
  | V4 Pro EP4 routed | 192-383 | -5.6..-16.4 | -3.3..-13.8 |
  | V4 Pro EP4 fused | 12-95 | -3.6..-14.1 | -4.8..-12.3 |
  | V4.1 Flash EP8 routed | 3-5 | -1.2..-3.1 | -1.3..-3.2 |
  | V4.1 Flash EP8 routed | 12-23 | -3.5..-4.6 | -4.4..-5.8 |
  | V4.1 Flash EP8 fused | 6-47 | -0.9..-2.3 | -3.3..-5.1 |
  | V4.1 Flash EP4 fused | 8-23 | -1.2..-2.5 | -2.4..-3.8 |
  | V4 Pro EP8 fused | 4-5 | -1.1..-1.5 | -6.6..-7.2 |
  | M3 EP8 fused | 3-5 | -1.8..-2.5 | -5.1..-5.2 |
  | M3 EP4 fused | 3-5 | -1.4..-2.4 | -3.1..-4.9 |
  | V4 Pro EP8 routed | 48-95 | -0.8..-3.0 | -1.2..-4.5 |
  | V4 Pro EP8 fused | 192-383 | -1.0..-4.0 (level at T 352) | -0.8..-5.1 |
  | V4 Pro EP8 fused | 384-512 | -0.8..-2.9 | -1.0..-3.3 |
  | V4.1 Flash EP4 fused | 384-512 | -1.0..-3.3 (level at T 384-400) | -0.9..-2.8 |

  Against aiter with them (EP4 warm / cold, EP8 warm): V4 Pro EP4 routed
  0.86-1.00 / 0.83-0.98 at T 1-320 (0.90-1.01 / 0.91-0.99 without them); V4 Pro EP4 fused 0.92-0.94 /
  0.92-0.95 at T 12-80 (aiter routed + the dense shared expert); V4.1 Flash
  EP4 fused 0.95-0.98 / 0.92-0.97 at T 8-23 (aiter's fused shared expert);
  V4.1 Flash EP8 routed 0.94-0.96 at T 3-23; V4.1 Flash EP8 fused 0.96-1.00
  at T 6-47; V4 Pro EP8 fused 0.87-0.90 at T 3-5; M3 EP8 fused 0.83-0.87 and
  M3 EP4 fused 0.88-0.92 / 0.82-0.91 at T 3-5 (aiter + ATOM's dense shared
  expert). With the later rows (aiter routed + V4 Pro's dense shared
  expert; aiter's fused shared expert at V4.1 Flash): V4 Pro EP8 fused
  0.91-0.93 at T 192-383 and 0.90-0.92 at T 384-512 (0.91-0.94 without
  them); V4.1 Flash EP4 fused 0.99-1.01 / 0.98-1.01 at T 384-512
  (0.99-1.02 / 0.98-1.01 without them); V4 Pro EP8 routed 0.97-0.98 at
  T 48-95 (0.98 without them).
- **Split calls (`split_calls=True` / `MM_SPLIT=1`, alike on every rank with `MM_SPLIT_MIN`;
  ranks that differ raise at construction, naming them).** A call with a
  hint of at least the layout's threshold
  (config `SPLIT_MIN`: M3 EP8 256, M3 EP4 224, V4 Pro EP8 192 and 456 for
  the fused op, V4 Pro EP4 144 and 336 for the fused op, V4.1 Flash EP8 256,
  V4.1 Flash EP4 160 and 384 for the fused op; `MM_SPLIT_MIN` overrides),
  on a fused op one that passes `shared_dense=` (on every rank, as the
  call's other arguments), runs as three launches on the caller's stream:
  a dispatch kernel that quantizes the rows and sends them, with their
  routes, to every peer on copy-engine queues 1-3; the caller's
  `shared_dense(x)` while they move; then the bucket's compute kernel on
  the landed rows, whose reducers add `shared_dense`'s rows to the routed
  sum (`MM_SPLIT_ADD=0`: the op adds them after the kernel).
  An extra workgroup of the dispatch kernel posts the copies at its start,
  parked on the engines until the last workgroup tags the call
  (`MM_SPLIT_GATE=0`: posted after the rows). Split calls with a hint of at
  least 384 (V4.1 Flash EP8 / EP4) or 512 (M3 EP8) send a peer only its
  tokens' rows (config `SPLIT_PACK`; `MM_SPLIT_PACK=1` / `0`: every split
  call / none, alike on every rank).
  Other calls run as without split calls. The outputs are bit for bit those
  of routed + `shared_dense`. It needs
  what the decode communication needs (above; it does not turn on the
  tail); without that split calls are off, with one log line. A late peer
  is waited for as long as it takes, as in the other calls.

  Against routed + `shared_dense` in sequence (capacity 512, chain 8; us a
  call, warm / cold `--flush-mb 1024`):

  | | T 128 | T 192 | T 256 | T 384 | T 512 |
  |---|---|---|---|---|---|
  | M3 EP8 | +3.8 / +4.9 | -2.6 / -0.1 | -4.2 / -1.6 | -9.6 / -7.2 | -19.0 / -16.7 |
  | M3 EP4 | +6.7 / +7.2 | +3.5 / +4.1 | -11.1 / -8.9 | -13.3 / -10.3 | -31.5 / -30.8 |
  | V4 Pro EP8 | +1.5 / +2.4 | -8.2 / -7.6 | -13.8 / -11.3 | -20.5 / -17.3 | -27.4 / -25.6 |
  | V4 Pro EP4 | -4.9 / -0.3 | -13.3 / -9.3 | -18.6 / -16.0 | | -57.3 / -59.6 |
  | V4.1 Flash EP8 | +4.7 / +7.3 | +1.5 / +1.4 | -0.9 / -0.7 | -3.5 / -2.7 | -12.8 / -10.9 |
  | V4.1 Flash EP4 | -1.5 / +0.4 | -6.1 / -0.8 | -11.1 / -7.5 | -21.0 / -21.1 | -33.2 / -34.7 |

  Below the thresholds the split costs up to 8 us a call (T 64-192), so
  those calls do not split.
  Against the fused op, its own split calls (`MM_SPLIT=1` on an op with
  `shared_inter=`; us a call, warm / cold):

  | | T 384 | T 448 | T 480 | T 512 |
  |---|---|---|---|---|
  | M3 EP8 | -0.4 / +1.4 | +6.1 / +7.2 | | +2.6 / +3.0 |
  | V4 Pro EP8 | +11.1 / +15.1 | -2.8 / +0.9 | -5.7 / -2.0 | -9.7 / -5.2 |
  | V4 Pro EP4 | -5.3 / -5.9 | -10.9 / -8.6 | -20.7 / -17.5 | -23.6 / -19.5 |
  | V4.1 Flash EP4 | -2.5 / -2.0 | -4.7 / -2.9 | -6.1 / -4.3 | -10.1 / -8.1 |

  M3 EP4 and V4.1 Flash EP8 lose to the fused op at every T.

  The thresholds against the previous ones (chain 8, a / new / a2 / new2 in
  a Latin square, EP4 on both halves; us a call at the T that split only
  with the new one, warm / cold):

  | | threshold | T | warm | cold |
  |---|---|---|---|---|
  | M3 EP4 routed | 256 -> 224 | 224-255 | -8.3..-12.3 | -6.7..-10.8 |
  | V4 Pro EP8 fused op | 512 -> 456 | 456-511 | -4.3..-9.5 | -1.2..-5.0 (T 472 level) |
  | V4 Pro EP4 routed | 192 -> 144 | 144-191 | -1.8..-9.7 | -2.5..-9.1 |
  | V4 Pro EP4 fused op | 448 -> 336 | 336-447 | -5.3..-33.7 | -5.9..-41.7 |
  | V4.1 Flash EP4 routed | 256 -> 160 | 160-255 | -3.3..-12.6 | -1.6..-9.2 |
  | V4.1 Flash EP4 fused op | 512 -> 384 | 384-511 | -2.5..-9.7 | -2.0..-9.1 |

  One step lower loses cold (M3 EP4 routed T 200-216 +1.4..+4.2, V4 Pro EP8
  fused op T 448 +3.4, V4 Pro EP4 fused op T 320 +9.9 / +5.0, V4.1 Flash EP4
  routed T 128 +0.7, fused op T 352-383 +0.8..+1.2) or is level (V4 Pro EP4
  routed T 128). M3 EP8 routed from 224 and V4 Pro EP8 routed from 160 lose
  cold (+1.3 at T 224, +0.5..+2.8 at T 160-184): they stay at 256 and 192.
  At V4 Pro EP4 T 336-383 the fused op takes 676-690 us a call (631 at
  T 320) and its split calls 645-657.

  With `MM_RET_MERGE=3` (EP4 routed; us a call, warm / cold; the outputs are
  bit for bit those of the merge alone):

  | | T | against split alone | against routed + `shared_dense`, neither |
  |---|---|---|---|
  | M3 | 256 | -10.0 / -10.2 | -22.0 / -20.1 |
  | M3 | 384 | -23.7 / -23.9 | -38.7 / -36.2 |
  | M3 | 480 | -15.6 / -12.6 | -46.6 / -43.8 |
  | M3 | 512 | -15.6 / -12.8 | -47.2 / -44.2 |
  | V4 Pro | 480 | -6.5 / -6.7 | -63.0 / -63.7 |
  | V4 Pro | 512 | -13.9 / -13.7 | -73.3 / -74.1 |
  | V4.1 Flash | 512 | -9.2 / -9.0 | -42.3 / -42.7 |

  Against aiter `MegaMoEV2` (`combine_wire="bf16"`, same weights; its routed
  + dense shared expert): split 0.818-0.977 warm, 0.820-0.975 cold; split +
  merge 0.791-0.978 / 0.799-0.975. Against its in-kernel shared expert
  (V4.1 Flash): EP4 routed 0.984-0.993 (0.971 with the merge at T 512),
  EP4 fused op T 512 0.989 (0.968); EP8 routed T 256 / 384 1.116 / 1.111
  (the fused op is the faster option there), T 512 0.971.
  At the new thresholds (aiter with its shared expert): M3 EP4 routed
  T 224 / 240 0.93 (both), V4 Pro EP4 routed T 144 / 160 0.95 (both), V4
  Pro EP8 fused op T 456-496 0.89 (warm), V4.1 Flash EP4 routed T 160 /
  176 1.003 / 1.005 warm, 0.989 / 0.992 cold, fused op T 384 / 392 0.983 /
  0.986 warm, 0.974 / 0.978 cold; V4 Pro EP4 fused op T 336 / 384 0.945 /
  0.934 warm, 0.952 / 0.943 cold (the fused op 0.99-1.00 / 0.94-0.95).
- **DeepSeek V4.** The tables are aiter's own rows (`_fused_config` through
  its launcher and `_kernel_knobs`, aiter `0832c584ee`) with mori's settings
  on top (`OVERRIDES_V4P8`, `OVERRIDES_V41F8`, `OVERRIDES_V41F4`,
  `OVERRIDES_V4P4`); `tests/python/cco/gen_small_config_dsv4.py` regenerates
  and checks both from aiter's `mega_moe_config.py` and its `MORI_ROWS`. The
  settings keep the math, so the outputs are bit-identical to aiter's small
  route at the same capacity. V4 Pro EP4 is not an aiter fused layout: its
  rows are aiter's untuned base rows. Buckets 1-256, and 512 at capacity 512;
  extra buckets in shared-expert mode (above): V4 Pro EP4 385, V4 Pro EP8
  448, V4.1 Flash EP4 66. aiter's
  V4.1 Flash EP8 capacity-512 rows set `comb_flag_first` in buckets 256 and
  512 only: with double-buffered counters it only orders a rank's own
  last-workgroup steps, so it may differ per bucket (`RANK_LOCAL_KWARGS`).
  Combine rows: bf16 at the default
  `comb_rows="bf16"` (`bf16_rows_always` on every bucket, as aiter's
  `combine_wire="bf16"`). With `comb_rows="fp8"` they follow aiter's rule: a
  rank whose experts get `512 * (topk + 1)` routed rows or more in a call
  (3584 at top-6), or one expert 256 rows or more, sends its rows back as FP8
  1x32 when the bucket of its own T allows it (no `tok_done`, no
  `bf16_rows_always`: buckets 8-512, and every bucket at V4 Pro EP4); its
  rows to each rank's first `bf16_head_tokens` tokens (4; V4 Pro EP4: 0)
  stay BF16. Uniform routing up to T 512 stays BF16 (about 6 T rows a rank);
  a hot expert or zipf routing can reach the rule. The cache scope (`COH`)
  is 1, so wide FP8 rows are written through too (16-byte BF16 head rows and
  8-byte FP8 rows as `sc0 sc1` stores, scale bytes as system byte stores).
  mori's settings:
  - V4 Pro EP8, V4.1 Flash EP8 and EP4, every bucket: one source-flag poll
    per XCD and lighter flag fences (`plan_fast` 3, EP4 2), producers that
    send their rows before reading the launch state (`prod_ptr`,
    `prod_early` 7, 3 in buckets 256 and 512), the lean producer and combine
    steps, and the combine's flag first (`comb_flag_first`);
  - EP8 buckets 1-128 (and 256 at V4.1 Flash capacity 256), V4.1 Flash EP4
    buckets 4-256, V4 Pro EP4 buckets 8-256: each CTA loads one dword of
    every line of its W2 scale slice during the plan wait (`w2s_touch=3`,
    with aiter's GEMM claim order `en_order=0`);
  - V4 Pro EP8: two W2 steps in flight in every bucket (`g2_pf=2`); V4 Pro
    EP4 (aiter's base rows have no per-token counters, so no `prod_ptr`,
    `prod_early` or `comb_flag_first`): the lighter flag fences and lean
    producer and combine steps in every bucket, `g2_pf=2` in buckets 1 and
    4;
  - 64 producer CTAs in bucket 32 (EP8 and EP4); 128 / 224 in buckets 64 /
    128 at EP4;
  - bucket 512 at EP8 (capacity 512): weights streamed past the caches
    (`stream_w`), 128-row GEMM1 pairs that read an expert's W1 once for two
    m-tiles (`pair_plan` 241 at V4 Pro, 209 at V4.1 Flash, with GEMM2
    grouping `en_order=2`), V4 Pro without `g2_steal`, V4.1 Flash with
    `front_split=19` and global expert counters (no `local_counts`, in every
    bucket of capacity 512).
  Instances: [DeepSeek V4](#deepseek-v4); timings: [Performance](#performance).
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
  counters and the combine input. At capacity 256 / 512: M3 EP8 36.9 / 73.8
  MiB, M3 EP4 18.7 / 37.4, V4 Pro EP8 43.9 / 87.9, V4.1 Flash EP8 31.8 /
  63.6, V4.1 Flash EP4 21.7 / 43.3, V4 Pro EP4 29.7 / 59.4.
  GEMM1's output reuses the op's buffer. `vmm_bytes_for(..., small=)`
  counts the window (auto: every `small.LAYOUTS` shape at `m_max <= 512`). A VMM sized
  without it fails at construction, with an error that names `small=0`.
  Outside the window each instance also allocates 16 MiB of device memory
  for the split-K partials of buckets 1 and 4.
- **BF16 rows.** The expert rows come back in bf16 at the default
  `comb_rows="bf16"`, as on the big path. With `comb_rows="fp8"` the big
  path's rows are fp8 1x32 and the small path's bf16 (M3: always; DeepSeek
  V4: by the rule above), so the two paths' outputs differ by the fp8
  rounding of the rows.
- **Contract.** The rest is the big path's: without `out=` the result aliases
  the op's buffer; after `warmup()` (which compiles every bucket) any T and
  `out=` can be captured, the output pointer being a launch argument.
  `stats()` counts no small call. An expert takes at most world x capacity
  rows a call, which distinct ids per token always respect.
- **Shared expert.** `MegaMoeOp(..., shared_inter=inter)` (M3: 3072, `act="swigluoai"`) computes the rank's
  shared expert in the same launch and returns `bf16(f32(routed) + f32(shared))`, bit for bit what ATOM's
  `MiniMaxM3MLP` + `routed.add_(shared)` give on the routed small-path output (ATOM's Triton `quantize_fp8`,
  swigluoai and MXFP8 quant; AITER's 1x32 MXFP8 GEMMs with the split-K of their tuned row for the rank's own
  T). It differs from a dense chain that quantizes x with aiter's `dynamic_mxfp8_quant` (that takes the next
  E8M0 scale when a group's amax / 448 is a power of 2), and from big-path routed output with `comb_rows="fp8"` (fp8
  rows). Weights: `preshuffle_shared_weights(ws1, ws1_scale, ws2, ws2_scale)` (E4M3 in aiter's (16,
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
- **Shared expert, DeepSeek V4.** On the V4.1 Flash / V4 Pro layouts (EP8 and EP4) `shared_inter=` gives the bits
  of ATOM's dense `Expert` on the small-path routed output: V4.1 Flash 32 x 32 E8M0 block scales with 1x32 x /
  activation quants, V4 Pro 128 x 128 blocks with group-128 quants (`per_group_quant_hip`; name `_q128`, GEMM1
  units 128 activation columns), both aiter's clamped SiLU-mul (limit 10, FP32 denormals flushed around it). The
  block scales are expanded to 1x32 rows (`preshuffle_shared_weights`). GEMM1 takes the K split of AITER's tuned
  row for the rank's T and the layout's key (`SH_FORMAT`): 1, 2, or 4 (the K-wave `_kw4` kernel), opus rows only
  where AITER dispatches them. A rank whose rows no tile reproduces, or whose T is in `SH_DENSE_TOKENS` (T 1;
  EP4 Flash T 1-2, EP4 Pro T 1 and 6-8), runs the routed-only kernel and adds the call's `shared_dense(x)` when
  given one. Placement: aiter's two turns of producer-free CTAs (`SH_FREE`), the shared gate_up lines touched in
  the plan wait (`pg_touch=16`), 160 producers in the large buckets, and at V4.1 Flash EP8 buckets 256 / 512 aiter's
  shared rows (128-row tiles; `SH_CAP_KWARGS`). The shared kernels keep the routed rows' protocol and mori's
  settings (cache scope 1 included), less those the kernel refuses next to the shared units: `w2s_touch` and
  `front_split` (`SH_AITER_KEYS`), and aiter's producers on XCDs 1-5 (`sh_prod_xcd`) where the producers take
  `prod_ptr` (V4.1 Flash EP8 buckets 256 / 512; `fit_shared`). A bucket's routed-only kernel is the routed
  instance's kernel of that bucket with its plan records past the shared sync words (`_shr` in its name).
- **Cache scope.** At `COH` 1 (every supported layout) every store into a
  small window is written through to memory (rows as 16-byte `sc0 sc1`
  stores, wide FP8 rows as 8-byte ones, scales and route words as 4-byte
  ones, wide FP8 scales as bytes, counters and flags as system atomics or
  stores), so no dirty window line is left in L2 after a call; at M3 this
  costs nothing measurable. The lighter flag fences rely on the
  written-through stores. Ranks that disagree on `small=` / `MM_SMALL` get a
  ValueError at construction.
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
EP8 at 16 tokens (level); at 1 token both EPs are 6 us behind. Combine rows: BF16 in every column (M3's
small-path rows in both `comb_rows` modes; the dense shared expert is added in BF16 on the rank).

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
per token count, with the same dense shared expert; in brackets the ratio mori / aiter). Combine rows: BF16 on both
sides (aiter's faster arm is a small route with BF16 rows at every token count):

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

### DeepSeek V4

V4 Pro (hidden 7168, inter 3072) and V4.1 Flash (hidden 5120, inter 2304):
384 experts, top-6, `act="silu"`, `swiglu_limit=10.0`. The shared expert runs
in the launch on small calls with `shared_inter=` (Small calls), else in the
model.

| Model, EP | Experts a rank | Small path rows | Big path at `m_max` 16384 |
|---|---|---|---|
| V4 Pro, EP8 | 48 | aiter's tuned rows | passes of 8192 |
| V4.1 Flash, EP8 | 48 | aiter's tuned rows | passes of 8192 |
| V4.1 Flash, EP4 | 96 | aiter's tuned rows | passes of 8192 (fp8 rows: one pass) |
| V4 Pro, EP4 | 96 | aiter's untuned base rows | passes of 8192 (fp8 rows: one pass) |

From 65 experts a rank, each per-expert wave scan of the big path runs as two
64-lane chunks (lane `l` holds experts `l` and `64 + l`, the total carried
from the first chunk), and lever 2's table holds 16-bit fields in the same
LDS. At 64 or fewer the kernels are the ones without this change.

**Instance.** One instance per layer shape, `m_max` the per-rank share of
the largest prefill chunk, and `small=512`:

```python
SHAPE = dict(experts=384, topk=6, hidden=5120, m_max=16384)  # V4 Pro: hidden=7168
vmm = MegaMoeOp.vmm_bytes_for(world, **SHAPE, small=512)
op = MegaMoeOp(comm, **SHAPE, inter=2304, act="silu", swiglu_limit=10.0, small=512)  # V4 Pro: inter=3072
out = op(x, topk_weights, topk_ids, expert_weights=w, max_tokens=max_tokens)
```

**Tokens.** A call with `max_tokens <= 512` runs the small path, any other the
big path.

Capacity 256 against 512 (the small path with bf16 rows on both, aiter's
kernel settings and cache scope; T 1, 2, 48, 144, 192 and 240; measured like
the small-path tables below, warm / cold; EP4: the two build orders ran at
once, one on each half of the node; "A/A" as there, per T; a difference
counts when both build orders put it beyond that T's A/A):

- V4.1 Flash EP8: 256 is 4.6 / 3.5 % faster at T 1 and 2.6 / 2.6 % at T 2
  (A/A 1.1-1.8 %); level at T 48-240 (within 1.3 %, inside the A/A of
  0.5-1.4 %), except cold T 240, where 256 is 1.0 % slower (A/A 0.8 %).
- V4 Pro EP8: level, within 0.8 % at every T (A/A up to 0.9 %).
- V4.1 Flash EP4: level, within 0.8 % (A/A up to 3.3 %).
- V4 Pro EP4: 256 is 4.2 / 2.8 % faster at T 48 (A/A 3.1 / 2.2 %); level at
  T 1-2, and at T 144-240, where 256 is 1.2-2.3 % ahead warm and 1.0-1.5 %
  cold, not beyond the A/A (1.2-2.6 %) in both build orders.

The default build against aiter's BF16-row instances, and prefill: [Performance](#performance).

**Small path** (capacity 512, the default settings), us per call, the
slowest rank's median, chain of 8 layers: every arm reads the same weight
copies, the arms alternate, the first-built arm is thrown away, two arms a
side, the mean of the forward and mirrored build orders. "aiter small" is
aiter's small route at capacity 512 (the same rows); "aiter auto" its default
route at `m_max` 1024; the ratio is mori against the faster aiter route;
"cold" is that ratio with 1 GiB written before every replay. Identical arms spread by up to 5 %. Combine rows: BF16 in every
column. Routing is uniform, so no rank reaches the FP8 rule: mori's builds
of `comb_rows="fp8"` and aiter's routes at `combine_wire="auto"` send BF16
rows here, except aiter's large route (left out). In these tables (mori at
`m_max` 512, against the faster aiter route) mori's small path on BF16 rows
is ahead of aiter or level with it at every T up to 512 on all four layouts.

V4.1 Flash EP8 (warm: two runs pooled):

| T | mori | aiter small | aiter auto | mori / best aiter | cold |
|---|---|---|---|---|---|
| 1 | 48.1 | 51.1 | 49.7 | 0.97 | 0.95 |
| 4 | 90.9 | 94.8 | 93.1 | 0.98 | 0.92 |
| 12 | 146.1 | 151.1 | 149.9 | 0.97 | 0.93 |
| 24 | 160.0 | 164.2 | 162.7 | 0.98 | 0.93 |
| 48 | 167.3 | 169.9 | 168.9 | 0.99 | 0.94 |
| 64 | 169.0 | 171.4 | 170.5 | 0.99 | 0.94 |
| 96 | 173.7 | 175.0 | 174.1 | 1.00 | 0.95 |
| 128 | 178.9 | 179.6 | 179.1 | 1.00 | 0.96 |
| 192 | 190.6 | 188.6 | 191.8 | 1.01 | 1.00 |
| 240 | 200.8 | 199.8 | 204.2 | 1.00 | 1.00 |
| 384 | 231.7 | 233.5 | 234.2 | 0.99 | 0.99 |
| 448 | 251.7 | 266.4 | - | 0.95 | 0.92 |
| 480 | 262.0 | 285.2 | - | 0.92 | 0.89 |
| 512 | 276.3 | 301.1 | - | 0.92 | 0.89 |

From T 409 aiter's auto at `m_max` 1024 takes its large route, whose rows are
FP8 1x32, so those cells are left out. With `combine_wire="bf16"` the same
instance runs its small route up to T 512; against the faster of it and the
small route at 512 (both BF16, a separate run on the final rows, two arms a
side, both build orders) mori is 0.92 / 0.90 / 0.90 warm and 0.91 / 0.89 /
0.89 cold at T 448 / 480 / 512 (A/A up to 1.7 %).

V4 Pro EP8 (aiter auto at T 32 and 256-512):

| T | mori | aiter small | aiter auto | mori / best aiter | cold |
|---|---|---|---|---|---|
| 1 | 69.5 | 75.0 | - | 0.93 | 0.95 |
| 4 | 152.0 | 162.1 | - | 0.94 | 0.92 |
| 8 | 215.1 | 218.5 | - | 0.98 | 0.93 |
| 16 | 263.9 | 269.0 | - | 0.98 | 0.94 |
| 32 | 289.5 | 289.8 | 288.4 | 1.00 | 0.94 |
| 64 | 297.8 | 303.7 | - | 0.98 | 0.95 |
| 96 | 301.1 | 306.2 | - | 0.98 | 0.96 |
| 128 | 304.2 | 309.5 | - | 0.98 | 0.97 |
| 192 | 317.1 | 320.1 | - | 0.99 | 0.99 |
| 256 | 335.5 | 337.4 | 336.3 | 1.00 | 1.00 |
| 384 | 381.5 | 381.9 | 382.4 | 1.00 | 0.99 |
| 448 | 405.6 | 428.0 | 426.6 | 0.95 | 0.94 |
| 480 | 434.1 | 454.6 | 454.4 | 0.96 | 0.95 |
| 512 | 458.1 | 480.3 | 478.7 | 0.96 | 0.95 |

V4.1 Flash EP4 (T 1-2: a separate run; warm at T 4-64 the gain over aiter
shows in one build order, level in the other):

| T | mori | aiter small | mori / best aiter | cold |
|---|---|---|---|---|
| 1 | 44.1 | 46.3 | 0.95 | 0.94 |
| 2 | 63.4 | 65.8 | 0.96 | 0.97 |
| 4 | 93.1 | 94.0 | 0.99 | 0.96 |
| 12 | 184.5 | 186.3 | 0.99 | 0.94 |
| 24 | 243.3 | 248.0 | 0.98 | 0.93 |
| 48 | 288.1 | 293.9 | 0.98 | 0.93 |
| 64 | 297.3 | 302.7 | 0.98 | 0.93 |
| 96 | 303.7 | 308.8 | 0.98 | 0.93 |
| 128 | 309.8 | 313.6 | 0.99 | 0.94 |
| 192 | 322.1 | 325.2 | 0.99 | 0.96 |
| 240 | 333.7 | 335.8 | 0.99 | 0.97 |
| 384 | 378.0 | 378.2 | 1.00 | 0.99 |
| 480 | 416.5 | 419.1 | 0.99 | 0.99 |
| 512 | 430.7 | 433.3 | 0.99 | 0.99 |

V4 Pro EP4 ("aiter staged": aiter's default route at `m_max` 512, with BF16
rows at that capacity; "aiter small": its small route forced on the base
rows):

| T | mori | aiter small | aiter staged | mori / aiter small | mori / staged | cold |
|---|---|---|---|---|---|---|
| 1 | 66.4 | 71.3 | 170.2 | 0.93 | 0.39 | 0.95 |
| 2 | 110.2 | 119.2 | 206.9 | 0.92 | 0.53 | 0.93 |
| 4 | 169.2 | 183.1 | 282.2 | 0.92 | 0.60 | 0.94 |
| 8 | 261.3 | 257.9 | 392.3 | 1.01 | 0.67 | 0.98 |
| 16 | 398.3 | 395.9 | 528.1 | 1.01 | 0.75 | 0.98 |
| 32 | 508.7 | 508.0 | 651.9 | 1.00 | 0.78 | 0.98 |
| 64 | 560.1 | 560.8 | 706.4 | 1.00 | 0.79 | 0.98 |
| 96 | 573.4 | 570.4 | 726.7 | 1.01 | 0.79 | 0.99 |
| 128 | 576.7 | 572.4 | 734.4 | 1.01 | 0.79 | 0.99 |
| 192 | 585.2 | 579.5 | 843.6 | 1.01 | 0.69 | 0.99 |
| 256 | 595.2 | 589.6 | 840.6 | 1.01 | 0.71 | 0.99 |
| 384 | 626.5 | 623.7 | 875.8 | 1.00 | 0.72 | 1.01 |
| 512 | 701.7 | 700.5 | 897.5 | 1.00 | 0.78 | 1.01 |

**Big path at EP4, FP8 rows** (96 experts a rank; without `MM_RULE`, the
DeepSeek V4 per-call settings and `_G1_EARLY_SPANS`, the defaults with them:
[DeepSeek V4](#deepseek-v4)), us per call, warm caches only, measured the same
way (same weights, two arms a side, both build orders); "aiter" is aiter's
default route at `m_max` 16384 (V4.1 Flash: its
large route; V4 Pro: its staged route), "mori" the op at `m_max` 16384 with
`comb_rows="fp8"`; the ratio is mori / aiter. Both arms send FP8 1x32
combine rows (aiter's staged route from a capacity of 1024).

| T | Flash mori | Flash aiter | ratio | Pro mori | Pro aiter | ratio | A/A |
|---|---|---|---|---|---|---|---|
| 513 | 552.9 | 406.8 | 1.36 | 769.3 | 1012.9 | 0.76 | 1.6 % |
| 1024 | 603.8 | 481.5 | 1.25 | 866.6 | 1378.2 | 0.63 | 1.8 % |
| 2048 | 761.3 | 657.5 | 1.16 | 1181.0 | 2088.8 | 0.57 | 0.5 % |
| 4096 | 1178.3 | 1120.3 | 1.05 | 1890.2 | 3535.8 | 0.53 | 0.3 % |
| 8192 | 2068.3 | 2089.1 | 0.99 | 3297.0 | 6483.5 | 0.51 | 0.4 % |
| 16384 | 4075.3 | 4045.5 | 1.01 | 6119.6 | 12820.0 | 0.48 | 0.7 % |

With per-rank rows T x (1, .5, .5, 0) at `max_tokens` = T, mori / aiter is
1.41 (T 2048) and 1.70 (T 8192) on V4.1 Flash, 0.70 and 0.65 on V4 Pro (the
same arms and builds, FP8 rows on both, warm; with the defaults 1.39 and 0.66
at T 2048).

**Big path settings (`MM_RULE`).** On these four layouts two settings of the
big path are on by default (the table above ran without them, and `MM_RULE=0`
does not reproduce it: the per-call settings below have no switch); every other
shape, M3 included, runs without them. `MM_RULE=N` (alike on every rank)
sets them on any shape and `MM_RULE=0` turns them off. They pick kernel
variants only: outputs are bit for bit equal with and without them (BF16 and
FP8 rows, EP4 and EP8, even and uneven token counts, a late rank).

- Bit 1, from 65 experts a rank: no single-workgroup layout.
- Bit 1, below `inter` 3072 (V4.1 Flash): GEMM2 items of 128 x 512 with half
  items and the grid layout, in calls of 513-1024 tokens a rank at EP4 and
  1024-2048 at EP8, with FP8 rows also 2048-4096 at EP4. At EP4 they were
  slower at 1280-1792 tokens with BF16 rows (+0.9 to +2.7 %) and at 1280 with
  FP8 rows (+2.0 %; +0.8 % at 1536), and within 0.5 % from 2048 with BF16
  rows.
- Bit 2: W1 and W2 loads streamed past the caches (`nt`) while an expert's
  rows average at most 3/4 of a GEMM1 M tile (`4 T topk world <= 3 sbm
  experts`): at `m_max` 16384 up to 1536 tokens at EP4 and 768 at EP8, half
  that while GEMM1's tiles are 64 rows high (V4 Pro EP4 with BF16 rows, up to
  1024 tokens).
- The spans and the bound were timed at `m_max` 16384 and apply at every
  `m_max`.

| Layout | Default `MM_RULE`, BF16 and FP8 rows |
|---|---|
| V4.1 Flash EP4, V4 Pro EP4, V4.1 Flash EP8 | 3 |
| V4 Pro EP8 | 2 (bit 1 changes nothing there) |

The defaults against `MM_RULE=0` on the big path at `m_max` 16384 (both without
the DeepSeek V4 per-call settings and `_G1_EARLY_SPANS`), us per
call, the slowest rank's median, chain of 8 layers: every arm reads the same
weight copies, two arms a side, the first-built arm thrown away, the arms
alternating, the mean of the forward and mirrored build orders (separate
processes). Both arms send the rows the table names. "cold" is the ratio with
1 GiB written before every replay; "1 order": the mirrored order did not
finish. Identical arms spread by up to 2.0 % (BF16 rows) and 3.1 % (FP8
rows), and every ratio here is beyond its token count's spread in every
build order measured. Outside the ranges above the defaults choose as `MM_RULE=0` does. A
call of 512 tokens or fewer runs the small path when the instance has
`small=512` and the hint allows it.

BF16 rows, EP4:

| T | Flash off | Flash default | ratio | cold | Pro off | Pro default | ratio | cold |
|---|---|---|---|---|---|---|---|---|
| 136 | 501.9 | 462.6 | 0.922 | - | 677.3 | 631.9 | 0.933 | - |
| 384 | 538.5 | 502.4 | 0.933 | - | 734.0 | 694.0 | 0.946 | 0.957 |
| 513 | 552.4 | 474.1 | 0.858 | 0.882 | 758.0 | 717.2 | 0.946 | 0.957 |
| 768 | 594.1 | 553.9 | 0.932 | 0.943 | 866.9 | 823.6 | 0.950 | 0.958 |
| 1024 | 680.5 | 643.5 | 0.946 | 0.951 | 1042.0 | 1030.0 | 0.988 | 0.989 |
| 1280 | 746.0 | 728.9 | 0.977 | - | 1119.4 | 1099.3 | 0.982 | 0.986 |
| 1536 | 827.6 | 809.6 | 0.978 | - | 1240.2 | 1220.7 | 0.984 | 0.988 |

BF16 rows, EP8:

| T | Flash off | Flash default | ratio | cold | Pro off | Pro default | ratio | cold |
|---|---|---|---|---|---|---|---|---|
| 136 | 305.4 | 289.5 | 0.948 | - | 410.9 | 391.6 | 0.953 | 0.967 (1 order) |
| 384 | 339.6 | 323.6 | 0.953 | 0.981 | 478.0 | 456.8 | 0.955 | 0.956 |
| 513 | - | - | - | - | 522.2 | 500.6 | 0.958 | 0.959 |
| 768 | 403.3 | 385.6 | 0.956 | 0.960 | 562.7 | 541.2 | 0.962 | 0.966 |
| 1024 | 465.6 | 447.8 | 0.962 | 0.957 | - | - | - | - |
| 2048 | 709.2 | 698.3 | 0.985 | 0.983 | - | - | - | - |

FP8 rows (`comb_rows="fp8"` on both arms), warm:

| T | EP4 Flash off | default | ratio | EP4 Pro off | default | ratio | EP8 Flash off | default | ratio | EP8 Pro off | default | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 136 | - | - | - | - | - | - | 300.8 | 286.2 | 0.951 | 412.0 | 386.0 | 0.937 (1 order) |
| 384 | 539.2 | 506.0 | 0.938 | 749.6 | 700.6 | 0.935 | 333.6 | 317.3 | 0.951 | 475.6 | 449.7 | 0.946 |
| 513 | 556.4 | 454.5 | 0.817 | 772.1 | 721.5 | 0.934 | - | - | - | 514.4 | 488.9 | 0.950 |
| 768 | 578.2 | 485.6 | 0.840 | 811.6 | 758.7 | 0.935 | 377.9 | 363.7 | 0.963 | 543.0 | 520.9 | 0.959 |
| 1024 | 605.8 | 541.8 | 0.894 | 866.8 | 817.1 | 0.943 | 427.8 | 400.0 | 0.935 | - | - | - |
| 1280 | 603.2 | 584.5 | 0.969 | 908.8 | 888.4 | 0.978 | - | - | - | - | - | - |
| 1536 | 654.9 | 636.7 | 0.972 | 970.5 | 950.1 | 0.979 | - | - | - | - | - | - |
| 2048 | 762.9 | 744.3 | 0.976 | - | - | - | 616.8 | 583.6 | 0.946 | - | - | - |
| 4096 | 1196.3 | 1167.2 | 0.976 | - | - | - | - | - | - | - | - | - |

Against aiter in the same processes (EP4, `m_max` 16384 on both sides, warm;
without the per-call settings and `_G1_EARLY_SPANS`, see below for the defaults with them):
with BF16 rows on both (aiter `combine_wire="bf16"`), the defaults are 0.73 /
0.75 / 0.68 of aiter on V4.1 Flash at T 513 / 768 / 1024 (`MM_RULE=0`: 0.85 /
0.81 / 0.72) and 0.73 / 0.78 / 0.75 / 0.66 / 0.67 on V4 Pro at T 513 / 768 /
1024 / 1280 / 1536 (`MM_RULE=0`: 0.77 / 0.82 / 0.76 / 0.67 / 0.68); with FP8
rows on both (aiter `combine_wire="auto"`), 1.15 / 1.13 / 1.15 / 1.13 / 1.02
on V4.1 Flash at T 513 / 768 / 1024 / 2048 / 4096 (`MM_RULE=0`: 1.41 / 1.35
/ 1.29 / 1.16 / 1.05) and 0.71 / 0.72 / 0.59 / 0.51 / 0.51 on V4 Pro at T 513
/ 768 / 1024 / 1280 / 1536 (`MM_RULE=0`: 0.76 / 0.76 / 0.63 / 0.52 / 0.52).

**DeepSeek V4 per-call settings.** These pick kernel variants by layout and
this rank's T, with no switch; outputs are bit for bit equal to the plain
choices, and every other shape, M3 included, keeps the plain ones. Measured on
the big path at `m_max` 16384 against the plain choice in the same process,
both build orders, warm and cold unless marked (1 GiB written before every replay):

- FP8 rows: a return put carries 4 sort tiles (instead of 16) in calls of up
  to 2048 tokens at EP4 (V4.1 Flash, V4 Pro), 8 in calls of up to 4096 on
  V4.1 Flash EP8. V4.1 Flash EP4: -2.5 to -3.0 % at T 1024, -1.6 to -1.9 % at
  2048, -1.5 to -2.1 % at 768 (warm), -2.1 to -2.4 % at per-rank tokens (2048, 1024,
  1024, 0), -1.4 to -1.6 % at 513 cold (level warm); V4 Pro EP4: -1.8 to -2.5 %
  at 1024, -1.5 to -1.8 % at 2048, -0.8 to -1.0 % at (2048, 1024, 1024, 0),
  -1.0 to -1.2 % at 513 cold (level warm); V4.1 Flash EP8: -0.4 to -1.6 % at
  513-4096. Flash EP4 at 4096 was level, 2 tiles +7 % at 768, 4 tiles on Flash
  EP8 +0.5 to +1.2 %; V4 Pro EP8 within noise.
- The grid layout instead of one workgroup's from 769 tokens on V4 Pro EP8
  (-0.6 to -1.0 % at T 1024 with FP8 rows, and with BF16 rows warm; level at 513-896) and from
  641 on V4.1 Flash EP8 (-0.6 to -1.3 % at 768-896; level at 513-640).
- FP8 rows at EP4 (V4.1 Flash, V4 Pro): where the instance's combine does not
  load a token's rows before its math (`m_max` 16384), a second combine that
  does runs the calls of 512 to 8192 tokens on V4.1 Flash and 512 to 4096 on
  V4 Pro: V4.1 Flash -0.8 to -1.9 % at T 513-2048, -0.8 to -1.2 % at 4096-8192,
  -0.8 to -1.3 % at (2048, 1024, 1024, 0); V4 Pro -0.3 to -1.3 % at 513-2048
  (513 cold; level at 1024 warm), -0.5 % at 4096. At EP8 it was within noise.

The per-call settings and `_G1_EARLY_SPANS` together, against the builds
without either (separate processes, both build orders, warm and cold, the
same rows on both sides; "level": within the spread of identical builds; a
list of numbers: the tokens of each rank):

| layout | T | FP8 rows | BF16 rows |
|---|---|---|---|
| V4.1 Flash EP4 | 513 | -2.1 to -2.7 % | level |
| | 768 | -2.1 to -3.3 % | -5.0 to -5.4 % |
| | 1024 | -4.7 to -5.8 % | -9.5 to -11.3 % |
| | 2048 | -5.7 to -5.9 % | level |
| | 4096 | -0.8 to -1.1 % | level |
| | 2048, 1024, 1024, 0 | -2.4 to -2.8 % | -1.7 to -2.2 % |
| V4 Pro EP4 | 513 | -1.7 to -2.7 % | level |
| | 1024 | -2.8 to -3.6 % | level |
| | 2048 | -3.5 to -3.9 % | level |
| | 4096 | -2.4 to -2.7 % | level |
| | 2048, 1024, 1024, 0 | -4.8 to -5.7 % | -16.7 to -17.2 % |
| | 3072, 1536, 1536, 512 | -15.0 to -15.7 % | -13.0 to -14.2 % |
| V4.1 Flash EP8 | 768 | -1.6 to -2.2 % | -0.7 to -1.0 % |
| | 1024 | -0.5 to -1.1 %, inside the A/A in one order | level |
| | 2048 | -0.7 to -0.9 % cold, level warm | level |
| | 4096, 2048, 2048, 0, 2048, 2048, 1024, 0 | -1.8 to -2.6 % | -2.1 to -2.4 % |
| V4 Pro EP8 | 768, 2048 | level | level |
| | 1024 | -1.0 to -1.3 % | -0.5 to -1.2 % |
| | 4096, 2048, 2048, 0, 2048, 2048, 1024, 0 | level | -9.0 to -9.8 % |

The defaults against aiter at `m_max` 16384 on both sides, the same processes
(FP8 rows against `combine_wire="auto"`, BF16 rows against `"bf16"`; us per
call warm, ratios warm / cold):

| layout | T | mori FP8 rows | aiter auto | ratio | cold | mori BF16 rows | aiter bf16 | ratio | cold |
|---|---|---|---|---|---|---|---|---|---|
| V4.1 Flash EP4 | 513 | 440.7 | 402.3 | 1.10 | 1.09 | 472.3 | 647.0 | 0.73 | 0.75 |
| | 768 | 468.9 | 437.0 | 1.07 | 1.07 | 524.0 | 737.2 | 0.71 | 0.72 |
| | 1024 | 511.9 | 476.4 | 1.07 | 1.07 | 577.0 | 938.5 | 0.61 | 0.62 |
| | 2048 | 699.6 | 656.9 | 1.07 | 1.07 | 884.5 | 1492.7 | 0.59 | 0.59 |
| | 4096 | 1153.9 | 1128.9 | 1.02 | 1.02 | 1693.5 | 2644.1 | 0.64 | 0.64 |
| | 2048, 1024, 1024, 0 | 835.1 | 599.1 | 1.39 | 1.40 | 1062.0 | 1289.9 | 0.82 | 0.83 |
| V4 Pro EP4 | 513 | 708.0 | 1013.9 | 0.70 | 0.71 | 718.2 | 972.3 | 0.74 | 0.74 |
| | 1024 | 793.6 | 1375.5 | 0.58 | 0.58 | 1031.4 | 1368.8 | 0.75 | 0.75 |
| | 2048 | 1128.0 | 2087.6 | 0.54 | 0.54 | 1281.2 | 2173.1 | 0.59 | 0.59 |
| | 4096 | 1817.9 | 3543.2 | 0.51 | 0.52 | 2296.8 | 3887.2 | 0.59 | 0.59 |
| | 2048, 1024, 1024, 0 | 1218.1 | 1845.7 | 0.66 | 0.66 | 1388.9 | 1965.5 | 0.71 | 0.71 |
| | 3072, 1536, 1536, 512 | 1124.4 | 2152.8 | 0.52 | 0.52 | 1674.5 | 2303.5 | 0.73 | 0.72 |
| V4.1 Flash EP8 | 768 | 355.0 | 318.6 | 1.11 | 1.13 | 384.0 | 523.5 | 0.73 | 0.74 |
| | 1024 | 396.6 | 352.6 | 1.12 | 1.13 | 448.6 | 607.6 | 0.74 | 0.74 |
| | 2048 | 579.1 | 615.7 | 0.94 | 0.94 | 704.6 | 1073.7 | 0.66 | 0.66 |
| | 4096, 2048, 2048, 0, 2048, 2048, 1024, 0 | 932.6 | 761.9 | 1.22 | 1.23 | 1168.7 | 1440.7 | 0.81 | 0.81 |
| V4 Pro EP8 | 768 | 523.7 | 501.3 | 1.04 | 1.05 | 550.1 | 746.5 | 0.74 | 0.75 |
| | 1024 | 622.8 | 568.9 | 1.09 | 1.09 | 668.8 | 875.6 | 0.76 | 0.76 |
| | 2048 | 936.0 | 917.2 | 1.02 | 1.02 | 1052.2 | 1542.4 | 0.68 | 0.69 |
| | 4096, 2048, 2048, 0, 2048, 2048, 1024, 0 | 1387.0 | 1062.0 | 1.31 | 1.31 | 1599.5 | 2188.6 | 0.73 | 0.73 |

### Return merge (`MM_RET_MERGE`, opt-in)

`ret_merge=R` / `MM_RET_MERGE=R` (R from 2 to 4, alike on every rank) returns a token's first
R expert rows bound for one other rank as one row. It is off by default: it
changes the rounding, so its outputs are bit for bit neither aiter's nor
those of the op without it.

- **What it does.** A unit is a token's first R routes, in top-k slot order,
  to one other rank: at least two, with a unique largest expert id, whose row
  is the unit's anchor (on a tie at the largest id the routes stay single
  rows; a rank's own routes never merge). GEMM2 computes every row as before.
  A unit's other rows go to a merge arena on the expert's rank instead of the
  send buffer; the last of the unit's rows to finish (per 256 columns, an
  arrival counter, no waits) sums the members in f32 in slot order and writes
  the unit over the anchor's row. The return then carries one row per unit.
  Return bytes at R=3, uniform routing: 384 experts top-6 -42 % at EP4 and
  -26 % at EP8, MiniMax M3 -31 % / -16 %. R=2 cuts 31 % / 22 % (384 experts
  top-6), R=4 45 % / 26 %.
- **Rounding.** `r_k = bf16(f32(acc_k) * f32(w_k))` is route k's bf16 row.
  bf16 rows: a unit is `bf16(f32 sum of its members' r_k in slot order)`, and
  the combine sums in f32, in slot order, the unit at the anchor's slot,
  nothing at its other members' slots and `r_k` at every other slot, then
  rounds once (so a unit's rows are rounded twice). fp8 rows: a unit is the
  1x32 fp8 quant (the kernel's rule) of that f32 sum; every other row and the
  combine are as without the merge.
- **Where it pays.** bf16 rows at EP4 from T 2048 (table), at V4.1 Flash
  EP4 from T 1024 (With `MM_RULE`, below). At EP8 only near T 2048: bf16
  rows on / off 0.92 (V4.1 Flash) and 0.95 (V4 Pro) at T 2048, 1.01 to 1.02
  at T 4096 (same rule and aiter arm as the table: on / aiter 0.61 and 0.65
  at T 2048; A/A 0.5 %); `MM_RET_MERGE_MAX=2048` with `max_tokens=` per call
  keeps it to such calls. With fp8 rows it does not pay: on / off 1.00 to
  1.03 at EP4 and 1.04 to 1.15 at EP8 (T 2048 to 8192, against the fp8-row
  op; V4 Pro EP8 merged runs pass 4096 against 8192). The figures in this
  bullet and the table ran with the builds of `MM_RULE=0`; at EP4 with bf16
  rows from T 2048 the defaults build the same.
- **Bounds.** `MM_RET_MERGE_MIN=T` / `MM_RET_MERGE_MAX=T` (0: none; alike on
  every rank): the merge runs only in passes whose `max_tokens` is in
  [MIN, MAX]. Each pass of a call compares its own share of the call's
  `max_tokens` (else `m_max`), so a MIN above the pass size never merges a
  multi-pass call. `warmup()` compiles the merged and unmerged builds
  the bounds can select. Neither bound is set by default.
- **Memory.** The merge arena, `(world - 1) x pass x (R - 1) x 2 x hidden`
  bytes a rank with bf16 rows (`R` rows with fp8 rows), is allocated at
  construction whenever `MM_RET_MERGE` is set, whatever the bounds; plus
  8 bytes a (peer, token, 256 columns) for the arrival counters. R=3,
  `m_max` 16384, bf16 rows: 0.50 GB (V4.1 Flash EP4), 0.70 GB (V4 Pro EP4),
  1.21 GB (M3 EP4), 1.17 / 1.64 / 1.41 GB at EP8; fp8 rows at EP4 (pass
  16384): 1.51 GB and 2.11 GB.
- **Pass size and LDS.** With the merge on, a pass is also halved until the
  arena is under 2 GiB (32-bit buffer offsets). At `m_max` 16384 this binds
  at V4 Pro EP8 with fp8 rows (4096, else 8192) and at M3 EP8 in both modes
  (8192, else 16384); the other layouts here keep their pass. The layout
  phase takes 3 more words a (expert, source rank) cell of GEMM1's LDS pool
  (7 instead of 4; 4.6 KB at 384 cells), checked at build; GEMM2's LDS is
  unchanged.
- **Limits.** `topk` up to 8 (`ValueError` otherwise). The merge builds carry
  `_rm{R}` in their kernel names; with the switch off the kernels are those
  without the merge code.
- **Small path (decode).** With BF16 rows (`comb_rows="bf16"`, the default)
  the small path merges too, by the same unit rule and rounding, in calls
  whose `max_tokens` (else `m_max`) is in [`MM_RET_MERGE_MIN`, else
  `SMALL_MERGE_MIN` of the layout and shared mode in
  `_vendor/small/config.py`, `MM_RET_MERGE_MAX`]; a layout without an
  entry merges only from `MM_RET_MERGE_MIN`. The source rank tags each route with its merge field
  and its token's merged-away slots (in a split call, `MM_SPLIT=1`, its
  dispatch kernel does, in the staged ids). In GEMM2's epilogue a tile stages its
  members' BF16 rows in a rank-local arena, then counts them in their
  units' arrival counters (per 256 columns, all of the tile's counts
  issued before any result is read); a unit's last arrival sums the staged
  rows in f32 in slot order, rounds once and sends the unit to the anchor's
  slot. Buckets with `tok_done` or `g2_epi_lean` (1 and 4 on some layouts)
  launch the next wide-store bucket when merging. Arena:
  `(world - 1) x cap x R x 2 x hidden` bytes a rank plus 4 bytes a (peer,
  token, 256 columns). Against the same calls without it (`MM_RET_MERGE=3`,
  capacity 512, EP4, warm / cold, us a call): M3 routed -3.0 / -3.5,
  -7.3 / -6.5, -16.0 / -12.7, -13.5 / -10.6 at T 192 / 256 / 384 / 512, fused
  -8.3 / -8.2 and -9.7 / -8.9 at T 384 / 512; V4 Pro routed -8.3 / -7.3 and
  -11.6 / -14.1 at T 480 / 512, fused -7.2 / -7.8 at T 512; V4.1 Flash
  routed -7.6 / -7.7 and fused -4.5 / -6.3 at T 512. Config
  `SMALL_MERGE_MIN` (EP4): M3 routed 184, fused 320; V4 Pro routed 464,
  fused 496; V4.1 Flash routed 448, fused 496. Against the previous
  thresholds (chain 8, a / new / a2 / new2 in a Latin square on both
  halves, warm / cold): M3 routed T 184-191 -2.0..-2.9 / -1.8..-4.1 (from
  192), fused T 320-383 -2.6..-5.5 / -1.4..-5.0 (from 384); V4 Pro routed
  T 464-479 -4.2..-6.9 / -3.9..-7.0 (from 480), fused T 496-511
  -6.8..-7.5 / -6.4..-8.4 (from 512); V4.1 Flash routed T 448-511
  -2.0..-7.4 / -2.8..-6.2, fused T 496-511 -5.8..-7.1 / -5.7..-7.3 (from
  512). Against aiter `MegaMoEV2` there (bf16 combine, warm / cold; with
  its shared expert for the fused op): M3 routed T 184 / 191 0.90-0.91 /
  0.88-0.89, fused T 320 / 352 0.81-0.82; V4 Pro routed T 464 0.985 /
  0.986, fused T 496 / 511 0.94-0.96 / 0.94-0.95; V4.1 Flash routed T 448 /
  480 0.98-0.99, fused T 496 / 511 0.987 / 0.98.
  Below those T (M3 routed T 160-168 +1.8..+2.6, fused T 224-288
  +1.8..+3.7; V4 Pro routed T 416-440 and fused T 448 up to +7) and at EP8
  the merge step costs more than the saved bytes (+2..+15 us), so
  `SMALL_MERGE_MIN` has no entry there. relL2 against an f32 reference stays
  within 0.0035 (0.0027 unmerged).

mori bf16 rows with the merge (on, R=3) and without (off) against aiter
`MegaMoEV2`'s staged route with `combine_wire="bf16"` (bf16 rows on every
side), EP4, `m_max` 16384, uniform routes; chain 8, both build orders, two
arms a side on the same weights, warm ("A/A": the largest gap between two
arms of one side; cold, 1 GiB flushed, within 0.008):

| net | T | off us | on us | aiter us | on / off | on / aiter | A/A |
|---|---|---|---|---|---|---|---|
| V4.1 Flash | 2048 | 885.3 | 828.8 | 1492.5 | 0.936 | 0.555 | 0.2 % |
| V4.1 Flash | 4096 | 1700.2 | 1337.5 | 2653.2 | 0.787 | 0.504 | 0.3 % |
| V4.1 Flash | 8192 | 3143.9 | 2334.4 | 4793.1 | 0.743 | 0.487 | 0.2 % |
| V4.1 Flash | 16384 | 6283.5 | 4675.3 | 9562.9 | 0.744 | 0.489 | 0.3 % |
| V4 Pro | 2048 | 1283.9 | 1252.7 | 2177.5 | 0.976 | 0.575 | 0.2 % |
| V4 Pro | 4096 | 2295.7 | 2006.8 | 3845.2 | 0.874 | 0.522 | 0.3 % |
| V4 Pro | 8192 | 4306.0 | 3512.2 | 7116.6 | 0.816 | 0.494 | 0.2 % |
| V4 Pro | 16384 | 8613.5 | 7042.9 | 14226.3 | 0.818 | 0.495 | 0.2 % |
| M3 | 2048 | 748.9 | 710.1 | 1177.5 | 0.948 | 0.603 | 0.5 % |
| M3 | 4096 | 1418.9 | 1123.9 | 2175.1 | 0.792 | 0.517 | 0.5 % |
| M3 | 8192 | 2655.8 | 2095.7 | 4153.4 | 0.789 | 0.505 | 0.2 % |

**With `MM_RULE`.** The two compose. With the merge on, `MM_RULE`'s builds
return the merged rows bit for bit by the contract above (V4.1 Flash, whose
calls in `MM_RULE`'s token ranges run 128 x 512 GEMM2 items: bf16 rows at
EP4 T 513 / 1024 and EP8 T 1024 / 2048, fp8 rows at EP4 T 768 / 2048; even
and uneven counts, a rank at 0 tokens, ranks of one call on different
builds). V4.1 Flash EP4, bf16 rows on every arm (aiter as in the table),
`m_max` 16384, measured as the table, warm (cold within 0.004 of each
ratio; A/A 0.9 %; "=": level within it); "off": `MM_RULE=0`; "default": `MM_RULE`'s default (3
here); "merge": `MM_RULE=0` with `MM_RET_MERGE=3`; "both": the default with
`MM_RET_MERGE=3`:

| T | off us | default us | merge us | both us | aiter us | both / default | both / merge | both / off | both / aiter |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | 679.0 | 643.4 | 630.9 | 559.7 | 947.4 | 0.870 | 0.887 | 0.824 | 0.591 |
| 4096 | 1696.7 | 1696.6 | 1323.3 | 1324.0 | 2625.6 | 0.780 | 1.001= | 0.780 | 0.504 |

At T 1024 the merge pays alone too (merge / off 0.929), and the two together
gain more than each alone multiplied (0.824 against 0.948 x 0.929 = 0.881).
At T 4096 the default builds as `MM_RULE=0` (default / off 1.000), so both /
merge is level.

### Limits

- gfx950 only. 2 to 8 ranks in one node (one LSA domain). Measured on 8, and
  on 4 for MiniMax M3 and DeepSeek V4.
- At most 128 experts per rank, whose W1 (`experts / world * inter * hidden`
  bytes) stays under 2 GiB, since the weight loaders' byte offsets are signed
  32-bit: V4 Pro up to 97 a rank. `topk` up to 16. `hidden` and `inter` must
  be multiples of 256.
- A pass is limited by GEMM1's LDS table at 128-row tiles and by 2 GiB for
  the dispatch window and GEMM1's output; a larger `m_max` runs larger calls as
  several passes ([Passes](#passes)). With bf16 rows (the default) the return send buffer
  must also hold 1.5x a pass's rows beside the receive buffer under 2 GiB
  (`MM_B16_SEND`). One pass on 8 ranks, both row types: flash 8192, v4_pro
  8192 (its GEMM1 output passes 2 GiB at 16384: fa28211fb failed there at the
  first call), M3 16384. At EP4 with bf16 rows: M3 16384, DeepSeek V4 (96 a
  rank) 8192; with fp8 rows: M3 32768, DeepSeek V4 16384 at `m_max` 16384.
  Flash EP4 with one 16384 pass
  (`MM_B16_SEND=1`, room for 1.13x) is 1.6 / 0.9 % faster at T 12288 / 16384
  (both orders), but a skewed call then sends more rows by CU stores, which
  measured 2x slower (send_slack 0.8 at Flash EP8 T 8192 / 16384).
- Small calls on a large `m_max` cost more: some per-call work scales with the
  capacity, and if 64-row tiles of the capacity do not fit GEMM1's LDS table,
  small calls use 128-row tiles too. Size `m_max` to the largest batch you
  serve.
- Combine rows: bf16 by default, fp8 1x32 with `comb_rows="fp8"` ([Combine rows](#combine-rows)).
  aiter's with `combine_wire="auto"`: its small route as mori's small path
  with fp8 rows, its staged route bf16 below a capacity of 1024 tokens per
  rank and fp8 from 1024, its large route fp8; with `combine_wire="bf16"`:
  bf16 on every route. Where one side's rows are bf16 and the other's fp8,
  the outputs differ by the fp8 rounding of the expert rows (relL2 about
  2.7e-2).
- NaN: when a 32-value group of GEMM2's output holds a NaN, aiter writes a NaN
  scale for the whole group. This kernel quantises the other values of the
  group, so only that element is NaN.
- The grid is persistent and has grid barriers. A kernel that waits on this
  one must not run at the same time.
- The shared expert is in the launch only on the small path (`shared_inter=`, Small calls).

### Changes from example 14

- One communicator with two device communicators, in place of two
  communicators. Timing is the same.
- The first call runs from zeroed state, with no setup call through the
  standalone kernels.
- There is no extra doorbell after each call. Main's SDMA drain re-rings a
  lost doorbell.
- One instance serves any token count up to `m_max`, and the count may differ
  per rank. Example 14 ran one token count per process.
- The 64 -> 128 tile fallback (above).
- The per-call choices (How it works) have no switch; `MM_FX=0` turns off the
  fixed-cost set and `MM_RULE=0` DeepSeek V4's layout settings, at construction.
- GEMM2's items are 128 x 512 from `inter` 3072 and 256 x 256 below it (V4.1
  Flash: but see `MM_RULE`, DeepSeek V4): with the single-workgroup layout
  Flash (`inter` 2304) ran 5-12 % slower with 128 x 512 at up to 1024 tokens.

## Results

### Performance

us per call: the slowest rank's median over the replays of a CUDA graph of 8 layer calls, each layer on its own
weight copy (5 rounds x 20 replays), one node of 8x MI355X (gfx950), uniform routing; aiter is `MegaMoEV2` at
`0832c584ee` (a8w4) at the same `m_max` as the op. Every arm, mori's and aiter's, reads the same weight copies; each
side has two arms; the first-built arm of a process is thrown away; the arms alternate their timing order from round
to round; the two build orders (mori first, aiter first) run as separate processes on the same node (at EP4 at once,
one on each half of the node), and each cell pools them. "cold": 1 GiB written before every replay (L2 and MALL
cold), else warm. A ratio is mori / aiter; "=" marks a ratio within the spread of two arms of one build (A/A) in a
build order, so the two are level there.

The big-path cells (T > 512) ran with the settings of `MM_RULE=0`, without the DeepSeek V4 per-call settings and
`_G1_EARLY_SPANS` (the defaults with them against aiter: [DeepSeek V4](#deepseek-v4), after the per-call settings).
On DeepSeek V4 the `MM_RULE` defaults ([Big path settings](#deepseek-v4)) are faster at some of them, default /
`MM_RULE=0` with the same rows on both arms: bf16 rows, V4.1 Flash 0.946 at EP4 T 1024 and 0.962 / 0.985 at EP8
T 1024 / 2048, V4 Pro EP4 0.988 at T 1024; fp8 rows, V4.1 Flash 0.894 / 0.976 / 0.976 at EP4 T 1024 / 2048 / 4096
and 0.935 / 0.946 at EP8 T 1024 / 2048, V4 Pro EP4 0.943 at T 1024. Every other cell runs the same `MM_RULE` builds
as the defaults; M3's cells run the default builds.

#### BF16 combine rows (the default)

Both sides return bf16 expert rows: the op at `comb_rows="bf16"`, aiter at `combine_wire="bf16"` (its small route
with BF16 rows up to 512 tokens a rank, its staged route above, no large route).

The decode tables below ran with `MM_FRONT=0`; the cells its front rows change are in
[Small calls](#small-calls).

**Decode, DeepSeek V4.** mori: the small path at capacity 512 on an instance of `m_max` 512; aiter: its instance at
`m_max` 512 (the small route; at V4 Pro EP4, which has no aiter small-route tune, its staged route). "`m_max` 16384":
the op with `small=512` against aiter at 16384, the same calls on both sides' prefill-sized instances. Fused: the op
with `shared_inter=` and `shared_dense=` (at the T of `SH_DENSE_TOKENS` it runs the routed kernel and the dense
shared expert, Small calls); aiter V4.1 Flash: its fused shared expert (`shared_in=`, the x pair from ATOM's seam
outside the timing; aiter runs it dense at T 1, 4 and 480, EP8 and EP4); aiter V4 Pro: aiter routed after ATOM's
dense shared expert, one stream (aiter has no V4 Pro fused shared expert).

V4.1 Flash EP8 (A/A up to 2.9 %):

| T | mori routed | aiter routed | ratio | cold | `m_max` 16384 (warm / cold) | mori fused | aiter + shared | ratio | cold |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48.2 | 49.8 | 0.97= | 0.95 | 0.97 / 0.95 | 63.8 | 67.0 | 0.95 | 0.93 |
| 4 | 90.9 | 93.1 | 0.98 | 0.94 | 0.98 / 0.94 | 102.5 | 110.6 | 0.93 | 0.94 |
| 8 | 129.5 | 131.7 | 0.98 | 0.94 | 0.98 / 0.94 | 139.1 | 137.3 | 1.01= | 1.00= |
| 16 | 154.9 | 157.9 | 0.98 | 0.94 | 0.98 / 0.94 | 165.2 | 167.2 | 0.99= | 0.98 |
| 32 | 164.9 | 168.3 | 0.98 | 0.93 | 0.98 / 0.93 | 180.4 | 179.6 | 1.00= | 0.99= |
| 64 | 168.8 | 170.9 | 0.99 | 0.94 | 0.99 / 0.93 | 177.1 | 181.9 | 0.97 | 0.95 |
| 128 | 179.0 | 179.7 | 1.00= | 0.95 | 1.00= / 0.96 | 188.4 | 197.6 | 0.95 | 0.92 |
| 192 | 191.3 | 192.2 | 1.00= | 0.99= | 0.99 / 0.99 | 207.4 | 209.5 | 0.99 | 0.94 |
| 256 | 207.3 | 208.5 | 0.99= | 0.98 | 0.99= / 0.99 | 217.2 | 221.9 | 0.98= | 0.95 |
| 288 | 211.6 | 209.8 | 1.01= | 1.00= | 1.01 / 1.00= | 221.9 | 213.0 | 1.04 | 1.03 |
| 320 | 218.4 | 218.0 | 1.00= | 1.00= | 1.00= / 1.00= | 226.8 | 220.2 | 1.03 | 1.03 |
| 352 | 225.5 | 225.6 | 1.00= | 0.99 | 1.00= / 1.00= | 233.5 | 228.6 | 1.02= | 1.02 |
| 384 | 231.0 | 233.0 | 0.99= | 0.99 | 0.99 / 0.99 | 246.9 | 235.6 | 1.05 | 1.06 |
| 416 | 237.1 | 241.9 | 0.98 | 0.97 | 0.98 / 0.97 | 257.6 | 250.1 | 1.03 | 1.04 |
| 448 | 243.7 | 264.4 | 0.92 | 0.92 | 0.92 / 0.91 | 271.3 | 271.0 | 1.00= | 1.00= |
| 480 | 256.2 | 282.9 | 0.91 | 0.89 | 0.91 / 0.89 | 288.4 | 337.4 | 0.85 | 0.85 |
| 512 | 270.7 | 300.1 | 0.90 | 0.88 | 0.91 / 0.89 | 300.1 | 308.0 | 0.97 | 0.97 |

At V4.1 Flash EP8 T 288-416 the routed calls are level with aiter's, but the fused ones are 3-5 % behind at T 288,
320, 384 and 416 (T 384: 1.05 warm, 1.06 cold) and level at 352 warm (1.02 cold): the shared expert adds 8-21 us to
the op's routed call there and 2-8 us to aiter's. No other setting of those buckets is faster beyond the A/A in both
orders (warm, T 288-512, each against the default fused call): the routed kernel + the dense shared expert
1.00-1.09, aiter's routed row of bucket 512 1.00-1.09, aiter's settings for the whole row (cache scope 0, none of
the op's overrides) 1.01-1.09, a 64-row shared tile 1.01-1.03, 128 producers 1.01-1.03, producers on whole XCDs
1.00-1.03, cache scope 0 1.00-1.02, one GEMM1 turn level; a deeper shared tile ring does not fit two workgroups a CU
in LDS. So those token counts keep the fused kernel.

V4 Pro EP8 (A/A up to 2.7 %):

| T | mori routed | aiter routed | ratio | cold | `m_max` 16384 (warm / cold) | mori fused | aiter + shared | ratio | cold |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 71.2 | 75.7 | 0.94 | 0.96 | 0.93 / 0.95 | 94.6 | 99.3 | 0.95 | 0.96 |
| 4 | 153.6 | 163.5 | 0.94 | 0.92 | 0.94 / 0.92 | 167.1 | 187.2 | 0.89 | 0.89 |
| 8 | 220.9 | 225.3 | 0.98 | 0.94 | 0.98= / 0.95 | 238.9 | 250.0 | 0.96 | 0.92 |
| 16 | 270.9 | 274.9 | 0.99= | 0.95 | 1.00= / 0.96 | 288.2 | 304.2 | 0.95 | 0.94 |
| 32 | 291.6 | 292.8 | 1.00= | 0.95 | 1.00= / 0.95 | 309.7 | 325.6 | 0.95 | 0.94 |
| 64 | 303.5 | 308.5 | 0.98 | 0.96 | 0.99 / 0.95 | 316.9 | 346.2 | 0.92 | 0.92 |
| 128 | 308.7 | 314.1 | 0.98= | 0.96 | 0.99 / 0.96 | 321.5 | 357.3 | 0.90 | 0.90 |
| 192 | 319.6 | 321.4 | 0.99= | 0.99 | 1.00= / 0.99 | 341.2 | 370.1 | 0.92 | 0.92 |
| 256 | 340.3 | 339.0 | 1.00= | 1.00= | 1.01 / 1.00= | 365.7 | 393.1 | 0.93 | 0.94 |
| 384 | 383.9 | 379.5 | 1.01= | 1.00= | 1.01 / 1.00= | 420.8 | 445.4 | 0.94 | 0.95 |
| 480 | 431.2 | 450.8 | 0.96 | 0.95 | 0.95 / 0.95 | 493.1 | 528.2 | 0.93 | 0.93 |
| 512 | 454.1 | 476.5 | 0.95 | 0.94 | 0.95 / 0.94 | 517.6 | 556.4 | 0.93 | 0.93 |

V4.1 Flash EP4 (A/A up to 3.3 %):

| T | mori routed | aiter routed | ratio | cold | `m_max` 16384 (warm / cold) | mori fused | aiter + shared | ratio | cold |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 44.0 | 46.2 | 0.95 | 0.94 | 0.95 / 0.95 | 58.9 | 63.2 | 0.93 | 0.92 |
| 4 | 92.1 | 93.0 | 0.99= | 0.97 | 0.99= / 0.96 | 100.3 | 109.7 | 0.91 | 0.94 |
| 8 | 141.7 | 143.7 | 0.99= | 0.95 | 0.99= / 0.95 | 150.5 | 152.1 | 0.99= | 0.97 |
| 16 | 205.9 | 210.2 | 0.98 | 0.93 | 0.98= / 0.95 | 219.2 | 226.3 | 0.97= | 0.96 |
| 32 | 273.6 | 280.5 | 0.98= | 0.92 | 0.98= / 0.94 | 294.0 | 292.1 | 1.01= | 1.00= |
| 64 | 302.2 | 308.6 | 0.98= | 0.92 | 0.98= / 0.94 | 317.1 | 321.4 | 0.99= | 0.99= |
| 128 | 312.2 | 316.5 | 0.99= | 0.94 | 0.98 / 0.95 | 321.7 | 331.5 | 0.97 | 0.96 |
| 192 | 324.4 | 324.4 | 1.00= | 0.96 | 0.99= / 0.96 | 338.6 | 342.0 | 0.99= | 0.98 |
| 256 | 339.1 | 338.8 | 1.00= | 0.97 | 1.00= / 0.98 | 353.2 | 358.2 | 0.99= | 0.98 |
| 384 | 377.9 | 375.5 | 1.01= | 1.00= | 1.00= / 0.99= | 394.7 | 391.7 | 1.01= | 1.00= |
| 480 | 413.8 | 411.3 | 1.01= | 1.01= | 1.00= / 1.01 | 438.7 | 466.6 | 0.94 | 0.94 |
| 512 | 426.9 | 426.6 | 1.00= | 1.01= | 1.00= / 1.01 | 454.4 | 444.0 | 1.02 | 1.03 |

V4 Pro EP4 (aiter's staged route; A/A up to 4.9 %):

| T | mori routed | aiter routed | ratio | cold | `m_max` 16384 (warm / cold) | mori fused | aiter + shared | ratio | cold |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 67.3 | 173.3 | 0.39 | 0.43 | 0.39 / 0.42 | 91.6 | 198.0 | 0.46 | 0.49 |
| 4 | 157.9 | 275.5 | 0.57 | 0.59 | 0.58 / 0.58 | 166.3 | 303.0 | 0.55 | 0.58 |
| 8 | 262.6 | 382.8 | 0.69 | 0.67 | 0.71 / 0.68 | 278.0 | 403.6 | 0.69 | 0.69 |
| 16 | 400.0 | 514.0 | 0.78 | 0.75 | 0.79 / 0.77 | 386.5 | 540.5 | 0.72 | 0.73 |
| 32 | 505.9 | 651.6 | 0.78 | 0.78 | 0.82 / 0.79 | 502.5 | 682.5 | 0.74 | 0.75 |
| 64 | 563.6 | 709.1 | 0.79 | 0.79 | 0.82 / 0.79 | 558.3 | 745.6 | 0.75 | 0.77 |
| 128 | 589.0 | 736.7 | 0.80 | 0.78 | 0.81 / 0.78 | 575.5 | 779.5 | 0.74 | 0.76 |
| 192 | 597.0 | 842.8 | 0.71 | 0.70 | 0.71 / 0.70 | 585.8 | 891.8 | 0.66 | 0.67 |
| 256 | 605.6 | 846.0 | 0.72 | 0.71 | 0.72 / 0.71 | 603.0 | 900.4 | 0.67 | 0.68 |
| 384 | 632.6 | 879.0 | 0.72 | 0.71 | 0.67 / 0.66 | 655.4 | 944.8 | 0.69 | 0.69 |
| 480 | 684.0 | 899.9 | 0.76 | 0.76 | 0.71 / 0.71 | 730.2 | 970.8 | 0.75 | 0.75 |
| 512 | 705.8 | 889.2 | 0.79 | 0.78 | 0.73 / 0.74 | 746.0 | 960.5 | 0.78 | 0.77 |

- The op's small path is the same build at `m_max` 512 and at 16384 with `small=512`: level at every T above
  (within the A/A) except V4 Pro EP8 T 16 warm and T 192 cold and V4.1 Flash EP4 T 32 cold, where the 16384
  instance is 1.1 %, 0.4 % and 1.7 % slower. aiter's two instances are level too (V4.1 Flash EP8 T 448 warm: 0.5 %)
  except at V4 Pro EP4, where its staged route at `m_max` 512 is up to 6 % slower than at 16384 at T 4-256 (cold
  T 4: 3 % faster) and 6-8 % faster from T 384.
- V4.1 Flash EP4 fused at T 512: 1.02 warm, 1.03 cold behind aiter's fused shared expert, the routed calls level.
- More token counts: the small-path tables under [DeepSeek V4](#deepseek-v4) (BF16 rows on both sides there too,
  the op built with `comb_rows="fp8"`).

**Decode, MiniMax M3** (the op at `m_max` 512 with `act="swigluoai"`, fused: `shared_inter=3072` with
`shared_dense=`; aiter: the faster per T of its `small_m31` route (the M3.1 EP4 tune) and its default route, both at
`m_max` 512 with `combine_wire="bf16"`, `small_m31` unless marked; its fused column adds ATOM's dense shared expert,
one stream; A/A up to 2.5 %). [Small calls](#small-calls) has more token counts.

EP8 (warm):

| T | mori routed | aiter routed | ratio | mori fused | aiter + dense | ratio |
|---|---|---|---|---|---|---|
| 1 | 50.7 | 57.4 | 0.88 | 72.7 | 76.8 | 0.95 |
| 16 | 96.8 | 101.5 | 0.95 | 113.7 | 122.6 | 0.93 |
| 64 | 104.6 | 110.6 | 0.95 | 121.6 | 140.4 | 0.87 |
| 128 | 119.1 | 133.6 | 0.89 | 138.0 | 169.2 | 0.82 |
| 192 | 138.4 | 147.2 | 0.94 | 162.0 | 193.5 | 0.84 |
| 256 | 167.2 | 201.3 | 0.83 | 192.8 | 247.8 | 0.78 |
| 384 | 200.6 | 234.5 | 0.86 | 245.8 | 291.7 | 0.84 |
| 512 | 268.6 | 288.0 | 0.93 | 310.8 | 351.4 | 0.88 |

EP4:

| T | mori routed | aiter routed | ratio | cold | mori fused | aiter + dense | ratio | cold |
|---|---|---|---|---|---|---|---|---|
| 1 | 48.6 | 54.6 (default) | 0.89 | 0.89 | 70.9 | 73.4 (default) | 0.97 | 1.01= |
| 16 | 162.1 | 164.2 | 0.99 | 0.93 | 172.1 | 184.9 | 0.93 | 0.91 |
| 64 | 172.3 | 176.3 | 0.98= | 0.93 | 187.7 | 203.8 | 0.92 | 0.89 |
| 128 | 177.7 | 198.4 (default) | 0.90 | 0.88 | 200.2 | 233.2 | 0.86 | 0.86 |
| 192 | 201.0 | 212.1 (default) | 0.95 | 0.93 | 223.5 | 258.7 (default) | 0.86 | 0.87 |
| 256 | 231.4 | 239.1 (default) | 0.97 | 0.96 | 242.3 | 285.7 (default) | 0.85 | 0.85 |
| 384 | 277.8 | 289.8 (default) | 0.96 | 0.96 | 289.3 | 346.0 (default) | 0.84 | 0.84 |
| 512 | 323.2 | 372.6 (default) | 0.87 | 0.87 | 350.7 | 435.1 | 0.81 | 0.81 |

**Prefill, EP8** (routed, `m_max` 16384 on both sides; aiter's staged route with BF16 rows; A/A up to 0.6 %):

| T | V4.1 Flash mori | aiter | ratio | cold | V4 Pro mori | aiter | ratio | cold | M3 mori | aiter | ratio | cold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 473 | 610 | 0.77 | 0.77 | 675 | 878 | 0.77 | 0.77 | 418 | 492 | 0.85 | 0.85 |
| 2048 | 721 | 1078 | 0.67 | 0.67 | 1052 | 1534 | 0.69 | 0.69 | 624 | 855 | 0.73 | 0.73 |
| 4096 | 1105 | 1739 | 0.64 | 0.64 | 1773 | 2673 | 0.66 | 0.66 | 1020 | 1597 | 0.64 | 0.65 |
| 8192 | 1956 | 3221 | 0.61 | 0.60 | 3246 | 5160 | 0.63 | 0.63 | 1893 | 3053 | 0.62 | 0.63 |
| 16384 | 3953 | 6099 | 0.65 | 0.65 | 6495 | 10138 | 0.64 | 0.64 | 3608 | 5948 | 0.61 | 0.61 |

**Prefill, EP4** (the same; A/A up to 1.3 %):

| T | V4.1 Flash mori | aiter | ratio | cold | V4 Pro mori | aiter | ratio | cold | M3 mori | aiter | ratio | cold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 677 | 939 | 0.72 | 0.73 | 1036 | 1363 | 0.76 | 0.76 | 543 | 694 | 0.78 | 0.78 |
| 2048 | 886 | 1494 | 0.59 | 0.59 | 1294 | 2169 | 0.60 | 0.59 | 747 | 1176 | 0.64 | 0.64 |
| 4096 | 1698 | 2673 | 0.64 | 0.64 | 2295 | 3881 | 0.59 | 0.59 | 1422 | 2181 | 0.65 | 0.65 |
| 8192 | 3145 | 4800 | 0.66 | 0.66 | 4305 | 7101 | 0.61 | 0.61 | 2652 | 4138 | 0.64 | 0.64 |
| 16384 | 6278 | 9495 | 0.66 | 0.66 | 8609 | 14182 | 0.61 | 0.61 | 5244 | 8087 | 0.65 | 0.65 |

#### FP8 combine rows (`comb_rows="fp8"`)

The op with fp8 1x32 rows against aiter's default (`combine_wire="auto"`) at `m_max` 16384, which returns fp8 1x32
rows above 512 tokens a rank: V4.1 Flash its large route, V4 Pro its large route at EP8 and its staged route at EP4,
M3 its staged route (fp8 rows from a capacity of 1024). Both sides fp8, but not the same numbers: aiter's large-route
rows sit closer to the unrounded result than the staged or mori fp8 rows (relL2 0.8 % against 2.7 %). Decode has no
fp8 pair at EP8: on uniform routing aiter's default route at `m_max` 512 or 16384 sends bf16 rows (its small route)
at 512 tokens a rank or fewer, and so does the op's small path (at V4.1 Flash EP8 an aiter instance of `m_max` 1024
takes its large route, fp8 rows, from 409 tokens; at V4 Pro EP4 aiter's staged route at `m_max` 16384 sends fp8 rows
at every T).

EP8 (A/A up to 1.5 %):

| T | V4.1 Flash mori | aiter | ratio | cold | V4 Pro mori | aiter | ratio | cold | M3 mori | aiter | ratio | cold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 431 | 356 | 1.21 | 1.22 | 630 | 568 | 1.11 | 1.11 | 382 | 491 | 0.78 | 0.78 |
| 2048 | 612 | 620 | 0.99 | 0.99 | 937 | 923 | 1.01 | 1.01 | 538 | 849 | 0.63 | 0.64 |
| 4096 | 984 | 994 | 0.99= | 1.00= | 1606 | 1645 | 0.98 | 0.98 | 913 | 1564 | 0.58 | 0.58 |
| 8192 | 1782 | 1953 | 0.91 | 0.92 | 2947 | 3078 | 0.96 | 0.95 | 1689 | 2986 | 0.57 | 0.56 |
| 16384 | 3568 | 3641 | 0.98 | 0.98 | 5878 | 6039 | 0.97 | 0.97 | 3233 | 5747 | 0.56 | 0.56 |

EP4 (A/A up to 2.3 %):

| T | V4.1 Flash mori | aiter | ratio | cold | V4 Pro mori | aiter | ratio | cold | M3 mori | aiter | ratio | cold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 600 | 468 | 1.28 | 1.27 | 856 | 1377 | 0.62 | 0.62 | 458 | 648 | 0.71 | 0.71 |
| 2048 | 766 | 655 | 1.17 | 1.16 | 1187 | 2093 | 0.57 | 0.57 | 658 | 1074 | 0.61 | 0.61 |
| 4096 | 1182 | 1130 | 1.05 | 1.04 | 1875 | 3542 | 0.53 | 0.53 | 1022 | 1982 | 0.52 | 0.52 |
| 8192 | 2073 | 2102 | 0.99 | 0.98 | 3274 | 6505 | 0.50 | 0.51 | 1842 | 3726 | 0.49 | 0.50 |
| 16384 | 4081 | 4044 | 1.01 | 1.01 | 6107 | 12790 | 0.48 | 0.48 | 3489 | 7200 | 0.48 | 0.48 |

#### The cost of bf16 rows

bf16 / fp8 rows on the op itself (both modes in the same processes as the BF16 prefill tables; warm / cold; A/A up to
1.3 %): the rows are 1.94x the bytes, and the return carries them over the XGMI links. At EP4 each GPU
returns its rows over 3 XGMI links instead of 7, and a DeepSeek V4 call of more than 8192 tokens a rank runs as
passes of 8192 with bf16 rows and as one pass with fp8 rows.

| T | V4.1 Flash EP8 | V4 Pro EP8 | MiniMax M3 EP8 | V4.1 Flash EP4 | V4 Pro EP4 | MiniMax M3 EP4 |
|---|---|---|---|---|---|---|
| 1024 | 1.09 / 1.09 | 1.07 / 1.07 | 1.10 / 1.10 | 1.12 / 1.12 | 1.21 / 1.20 | 1.19 / 1.18 |
| 2048 | 1.17 / 1.16 | 1.12 / 1.12 | 1.17 / 1.16 | 1.16 / 1.16 | 1.09 / 1.09 | 1.15 / 1.14 |
| 4096 | 1.12 / 1.12 | 1.11 / 1.10 | 1.13 / 1.13 | 1.41 / 1.44 | 1.22 / 1.22 | 1.38 / 1.39 |
| 8192 | 1.10 / 1.09 | 1.10 / 1.10 | 1.12 / 1.13 | 1.52 / 1.52 | 1.32 / 1.33 | 1.43 / 1.44 |
| 16384 | 1.11 / 1.11 | 1.10 / 1.11 | 1.12 / 1.12 | 1.54 / 1.54 | 1.39 / 1.40 | 1.50 / 1.50 |

#### Per token count

Measured at EP8 and EP4 (the tables above):

- BF16 rows (the default):
  - T <= 512 (`max_tokens`): the small path. With the shared expert in the launch, a second instance of `m_max` 512
    with `shared_inter=`, called with `shared_dense=`; without it, the prefill instance with `small=512` runs the
    same kernels at the same speed (within the A/A but for 0.4-1.7 % at three cells, above).
  - T > 512: the big path of the instance of `m_max` 16384, with the shared expert outside the op (0.59-0.85 of
    aiter's staged route at T 1024-16384).
- FP8 rows (`comb_rows="fp8"`): the same paths. The small path sends bf16 rows on uniform routing in both modes. On
  the big path without `MM_RULE`, the DeepSeek V4 per-call settings and `_G1_EARLY_SPANS`, against aiter's default:
  V4.1 Flash (aiter's large route) 1.21 at T 1024, 0.99 at 2048-4096,
  0.91-0.98 at 8192-16384 at EP8, and 1.28 / 1.17 / 1.05 at T 1024 / 2048 / 4096, 0.99-1.01 from 8192 at EP4; V4 Pro
  1.11 at 1024, 1.01 at 2048, 0.96-0.98 from 4096 at EP8 (large route), 0.48-0.62 at EP4 (staged route); M3 (staged
  route) 0.56-0.78 at EP8, 0.48-0.71 at EP4. With the defaults V4.1 Flash EP4 is 1.07 / 1.07 / 1.02 of aiter's
  default at T 1024 / 2048 / 4096 with fp8 rows, and 0.61 of aiter's `"bf16"` at T 1024 with bf16 rows
  ([DeepSeek V4](#deepseek-v4)).

### Validation

- `tests/python/cco/test_mega_moe_op.py` (8 ranks) checks against a torch
  reference that emulates the three rounding points (MX fp8 at the input and
  the SwiGLU output, each expert row as the call returns it):
  - one instance, token counts 1, 128, 777, 1024 and 4096;
  - graph replay with fresh inputs;
  - back-to-back calls with a late rank and a different token count per rank;
  - the same with the ranks' token counts (0 to 4096) on both sides of every
    per-call build threshold, so that the ranks of one call run different
    builds (GEMM1 tile height, layout, streamed weights; the GEMM2 item at
    V4.1 Flash EP4 and wherever `MM_RULE`'s bit 1 is set);
  - the self-test;
  - what the constructor refuses, with SDMA on and off;
  - every case again with `act="swigluoai"`, and with `comb_rows="fp8"`.

  fp8 rows: a row fails above 8 % (a lost or stale row moves its token by
  about `1 / sqrt(topk)`); measured per-row error at most 1.8 %, relL2
  0.35 %. bf16 rows: a row fails above 3 % (8 % at `T` 32768 with top-1 and
  `inter` 256, where a row sums few activations), a call above relL2 1 %
  (fp8 rows in their place give 2.6 %); measured per-row error at most 0.8 %
  (2.5 % at `T` 32768), relL2 0.18-0.28 %. The fp8-row cases pass under
  FlyDSL 0.4.0, 0.4.1 and 0.5.5.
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
  0.34 %. With aiter's settings and cache scope the copied kernel is bit for
  bit aiter's on the same window. With mori's, the outputs are still bit for
  bit aiter's at 1, 8 and 64 tokens, uneven and hot (the split-K of
  buckets 1 and 4 adds its fp32 parts in a fixed order, so where it splits a
  result can differ in the last bit). The big path's tests pass unchanged with
  the small path present.
- EP4 (4 ranks, M3): the small path's cases (`test_small_path_m3_ep4`, and
  `--case mixed` on 4 ranks) pass; the bench checks 1 to 512 tokens eager,
  graph and uneven (relL2 0.18 to 0.23 %), and the big path with fp8 rows at
  `m_max` 32768 1024 to 32768 tokens eager and graph, uneven (one rank at 0) and back to
  back with a late rank (relL2 0.38 to 0.40 %).
- Passes (`--case passes`, M3 on 8 ranks at `m_max` 32768): 17000 tokens a
  rank, uneven counts with 0 and 1, a call without `max_tokens`, and a graph
  of a two-pass call. The bench adds 1 to 32768 tokens, hot routing and a late
  rank; one call of two passes is bit for bit two calls of an `m_max` 16384
  instance. v4_pro at `m_max` 16384 with fp8 rows (passes of 8192) passes the
  reference.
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
  ISA and gives bit-identical outputs with the shared mode present. V4.1
  Flash and V4 Pro (EP8 and EP4) the same against ATOM's dense `Expert`, in
  both `comb_rows` modes at cache scope 1: 41 to 44 cases a layout, every
  output bit for bit, every T 1-512 at its GEMM1 K split; bench `--check`
  (eager, graph, uneven, 8 rotated calls) with the fused output bit for bit
  the routed small path + dense + add on 3248 dumps.
- DeepSeek V4 small path (bench `--check`, aiter `0832c584ee`, a8w4): V4.1
  Flash and V4 Pro at EP8 and EP4, capacities 256 and 512, 1 to 512 tokens,
  uneven counts with an empty rank, 4 rotated calls with a late rank, zipf and
  hot routes, in both `comb_rows` modes. At the default every rank sends
  bf16 rows (zipf and hot included), checked against the reference with bf16
  expert rows at 2 % a row and relL2 2 %: per-row error at most 0.63 %. With
  `comb_rows="fp8"` each call is checked against a reference that rounds
  each expert row as the kernel sends it: MX fp8 for the rows of a rank that
  sends FP8 rows (Small calls), except those to the first `bf16_head_tokens`
  tokens of each rank, and bf16 for the rest. The check has three parts:
  - Each row within 2 % plus twice its own fp8 rounding in that reference
    (`|mixed - bf16 rows| / |mixed|`): 2 % on a row of bf16 rows only, about
    7.4 % on a row of fp8 rows only, as the kernel and the reference round
    values that agree to within the bf16 gate on the same 1x32 grid. A lost,
    stale or doubled expert row that moves its token by more than that limit,
    or a scale off on every group, fails it (a single low-weight fp8 row can
    stay under it; a loss in many tokens fails).
  - relL2 against that reference at most 2 %. Dense changes below each row's
    limit, such as one 1x32 group a token doubled or zeroed, fail it.
  - The call's output no farther from that reference than from the all-bf16
    one. The margin is about `(2 phi - 1) |mixed - bf16|^2`, `phi` the share
    of 1x32 groups the kernel rounds as the reference does, so bf16 rows sent
    where the reference has fp8 ones, or a rounding that differs from the
    reference's, fail it when they cover more than about half of the call's
    fp8 rounding (all rows of a call's only sender, truncation, e5m2, the
    weight applied after the quant); bf16 rows from one sender of several can
    pass.

  A scale rule that differs on a minority of groups, and smaller group-level
  changes, pass all three; the bench's outputs are bit for bit aiter's small
  route (below), so they round as aiter does. `--check` and the worker's
  small-path cases also accept a call with FP8 rows against the all-bf16
  reference (the closer reference passed decides);
  `test_small_path_v4_flash_fp8_rows` (8 and 4 ranks) checks against the mixed
  one only, and each of its calls has a rank that sends FP8 rows (at the
  default its calls run against the bf16-row reference). Calls with FP8 rows
  (zipf and hot; 152 bench calls on weight seeds 0-4, and the FP8-row case's
  calls on seeds 0-8 at 8 and 4 ranks): per-row error at most 2.0 %, at most
  0.34 of the row's bound; relL2 0.26 to 0.61 % against the mixed reference,
  1.3 to 2.7 % against the all-bf16 one. Every bench output, eager, graph,
  uneven and rotated, is bit for bit aiter's small route at the same capacity
  and row precision (`combine_wire="bf16"` at the default, its default wire
  with `comb_rows="fp8"`; V4 Pro EP4: aiter's small route forced on its base
  rows), with mori's settings at cache scope 1, and aiter's small route
  passes the same check (V4.1 Flash EP8, zipf and hot, both modes).
  `test_small_path_v4_flash` (8 and 4 ranks) and
  `test_small_and_big_calls_on_one_instance` (4 ranks, 96 experts a rank) run
  the small path's cases at V4.1 Flash.
- Combine rows: bench `--check` (eager, graph with fresh inputs, uneven with
  an empty rank, back-to-back rotated calls) and chains of 8 layers (the
  graph's last call bit for bit its eager call), in both modes, at MiniMax
  M3 EP8 and EP4 (small path at capacities 256 and 512 and with
  `shared_inter=3072`, big path at `m_max` 16384) and V4.1 Flash / V4 Pro
  EP8 and EP4 (small path, shared expert, big path at `m_max` 16384, 1 to
  16384 tokens): 1949 checks, none failed. The big path with bf16 rows:
  relL2 at most 0.43 % against the bf16-row reference and 0.42 % against the
  f32 one without row rounding (fp8 rows: 2.7 %). With `comb_rows="fp8"` the
  big path's kernels have the names and instruction streams (labels and
  immediates masked) they have without the bf16-row code and the same
  outputs bit for bit (M3 at EP8 and EP4, V4.1 Flash and V4 Pro at EP8); M3's
  small path has the same kernels and outputs in both modes.
- 65 to 128 experts a rank (bench `--check` against the reference with fp8
  rows): V4.1 Flash EP4 at 96 and 112 a rank and V4 Pro EP4 at 96 and 97, 1
  to 16384 tokens, `m_max` 1024 and 16384, uneven counts with an empty rank,
  rotated calls with a late rank, zipf and hot routes, the early scheduler
  off (`MM_FX=1215`) and `MM_PASS_MAX=8192`; relL2 0.37 to 0.52 % at 64 tokens
  or more. `test_96_experts_per_rank` (4 ranks, 384 experts) runs every op case
  (`warmup()` and a graph, a late rank with uneven counts, hot routes, `-1` ids,
  an empty rank, the P2P fallback, two layers with `out=`).
- At 64 experts a rank or fewer (M3 EP8 and EP4, V4.1 Flash and V4 Pro EP8)
  the kernels have the same names as without the DeepSeek V4 changes, and the
  same instruction streams with labels and immediate constants masked (the
  big path compiles buffer addresses in as constants, so its files differ
  from run to run; the small path's are byte for byte the same); the outputs
  are bit for bit the same.
- Return merge (`tests/python/cco/mm_merge_check.py`): with `MM_RET_MERGE=3`
  the output equals bit for bit the rounding contract built from the same
  call's single-route rows, and so does a second merged call; the op without
  the merge equals the same sum with no unit. V4.1 Flash, V4 Pro and M3 at
  EP4 and EP8 with bf16 and fp8 rows (M3 EP8: bf16), 1, 1024 and 8192
  tokens, even and uneven counts and a rank with 0 tokens, repeated expert
  ids (ties at a unit's largest id), `send_slack` 0.25 (rows past the send
  buffer), the single-block prepare (`MM_FX` bit 256) and bits 2048 / 4096:
  137 cases, none failed. With the switch off the kernels have the names and
  masked instruction streams they have without the merge code, and the
  outputs are bit for bit the same (V4.1 Flash, V4 Pro and M3 at EP4, both
  row modes, 1 to 16384 tokens, uneven counts, rotated calls).
- `MM_RULE` with the return merge: `mm_merge_check.py` at `MM_RULE`'s
  defaults (V4.1 Flash, bf16 rows at EP4 T 513 / 1024 and EP8 T 1024 / 2048,
  fp8 rows at EP4 T 768 / 2048; even, uneven and a rank at 0 tokens) passes
  bit for bit; the bench's checks with both on (eager, graph, uneven and
  rotated calls with a late rank, 1 to 16384 tokens) pass for V4.1 Flash,
  V4 Pro and M3 at EP4 and EP8; `test_mega_moe_op.py`'s big-path tests (the
  module launch, fp8 rows, large calls, calls past one pass, 96 experts a
  rank, the largest token count, two ranks, small and big calls on one
  instance at 4 ranks, the refusals) pass with `MM_RULE=3 MM_RET_MERGE=3`.

## Files

| file | |
|---|---|
| `op.py` | `MegaMoeOp`: windows, tables, builds, the call |
| `options.py` | every switch the op reads (the [Switches](#switches) table), read once at construction |
| `weights.py` | `MegaMoeWeights`, `preshuffle_weights`, `preshuffle_shared_weights` |
| `fused.py` | the one-launch kernel: stage1 phase, GEMM2 phase, handoff, combine |
| `dispatch.py` | prepare, SDMA dispatch, device-side arm, layout, tile scheduler |
| `gemm1.py`, `tile_hoist.py` | GEMM1 over the landed rows (ready-first, tile-loop changes) |
| `lever2.py` | GEMM2 row-tile readiness inside GEMM1's tail |
| `gemm2.py` | the 8-wave GEMM2 with SDMA return puts |
| `stage2.py` | the return window layout, the SDMA helpers, the combine |
| `small.py` | the small path: its window, tables, selection rule and launch |
| `dc_kernels.py` | the small path's decode-communication setup and release kernels (queue probe, re-ring) and the split calls' dispatch kernel |
| `_vendor/` | the aiter helpers, copied |
| `_vendor/small/` | aiter's small-input kernel and its helpers, copied; `config.py` = the token buckets' compile settings |
| `tests/python/cco/gen_small_config_dsv4.py` | regenerates and checks `config.py`'s DeepSeek V4 rows from aiter's `mega_moe_config.py` (CPU) |
| `tests/python/cco/mm_merge_check.py` | `MM_RET_MERGE`: the merged op against its rounding contract, bit for bit |
