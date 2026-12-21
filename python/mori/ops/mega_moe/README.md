# `mori.ops.mega_moe` -- an expert-parallel MoE layer in one launch

`MegaMoeOp` runs a whole expert-parallel MoE layer (dispatch, GEMM1 + gated
activation, GEMM2, combine) in one kernel launch over mori cco, on MI355X
(gfx950). Each rank owns `experts / world` experts. A call takes this rank's
tokens and their top-k routing and returns, in bf16,

    out[t] = sum_k  w[t, k] * W2[e] @ act(W1[e] @ x[t]),   e = topk_ids[t, k]

Weights are MX fp4 with e8m0 scales; the layer quantises activations to 1x32
MX fp8 itself (a8w4). A call runs on one of two paths, the same on every rank:

- **Big path** (prefill and large calls). One persistent grid. The SDMA copy
  engines move each token to its experts' ranks and the expert rows back.
  GEMM1 starts on rows that have landed, GEMM2 on row tiles GEMM1 has
  finished, and the return puts leave while GEMM2 still runs. Any layer shape
  within the [limits](#limits-and-errors).
- **Small path** (decode: `max_tokens` up to 256 or 512 a rank). aiter's
  MegaMoE small-input kernel, vendored under `_vendor/small/` with per-layout
  settings: quant, dispatch (CU stores into the peers' windows), GEMM1, GEMM2
  and combine in one launch with no host work. Six layouts only (below). It
  can also compute the layer's shared expert in the same launch.

The package does not depend on aiter, and all communication is cco. The aiter
code it uses is copied into `_vendor/` and `_vendor/small/`, each file with
aiter's license notice and its source.

## Supported configurations

| Model | EP | `experts` (a rank) | `hidden`, `inter`, `topk` | Activation | Decode (small path) | Fused shared expert | Prefill (big path): tokens a rank per pass |
|---|---|---|---|---|---|---|---|
| MiniMax M3 | 8 | 128 (16) | 6144, 3072, 4 | `swigluoai`, alpha 1.702, limit 7 | yes | yes (MXFP8, 1x32 scales), prefill too | 16384 |
| MiniMax M3 | 4 | 128 (32) | 6144, 3072, 4 | `swigluoai`, alpha 1.702, limit 7 | yes | yes (MXFP8, 1x32 scales), prefill too | 16384 (32768 with `comb_rows="fp8"`) |
| DeepSeek V4.1 Flash | 8 | 384 (48) | 5120, 2304, 6 | `silu`, limit 10 | yes | yes (FP8, 32x32 block scales) | 8192 (16384 with `comb_rows="fp8"`) |
| DeepSeek V4.1 Flash | 4 | 384 (96) | 5120, 2304, 6 | `silu`, limit 10 | yes | yes (FP8, 32x32 block scales), prefill too | 8192 (32768 with `comb_rows="fp8"`) |
| DeepSeek V4 Pro | 8 | 384 (48) | 7168, 3072, 6 | `silu`, limit 10 | yes | yes (FP8, 128x128 block scales) | 8192 |
| DeepSeek V4 Pro | 4 | 384 (96) | 7168, 3072, 6 | `silu`, limit 10 | yes | yes (FP8, 128x128 block scales), prefill too | 8192 (16384 with `comb_rows="fp8"`) |

- Prefill: MiniMax M3 (EP8, EP4) and DeepSeek V4 at EP4 compute the shared
  expert in the big-path launch too (`shared_inter=`). On DeepSeek V4 EP8 a
  big-path call is routed only: pass the shared expert as `shared_dense=` or
  add it to the output yourself.
- A call larger than one pass runs as several passes inside the call, up to
  `m_max` 32768.
- **Other shapes** (another model, or EPLB / redundant experts that change the
  experts per rank): every call takes the big path, decode included. The small
  path stays off with the default `small=None`; an explicit `small=256` /
  `512`, or any `shared_inter=`, raises `ValueError` in the constructor. The
  activation must be `silu` or `swigluoai`.

## Usage

### One instance for prefill and decode

```python
from mori.cco import Communicator
from mori.ops.mega_moe import MegaMoeOp, preshuffle_weights

shape = dict(experts=128, topk=4, hidden=6144, m_max=16384)          # MiniMax M3, EP8
m3_act = dict(act="swigluoai", swiglu_alpha=1.702, swiglu_limit=7.0)
vmm = MegaMoeOp.vmm_bytes_for(world, **shape, small=512)             # + other cco operators' needs
with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
    op = MegaMoeOp(comm, **shape, inter=3072, small=512, **m3_act)
    layers = [preshuffle_weights(w1, w1_scale, w2, w2_scale)        # this rank's 16 experts, per layer
              for (w1, w1_scale, w2, w2_scale) in moe_layers]
    op.self_test()                                                   # collective
    op.warmup(expert_weights=layers[0])                              # collective; compiles every variant

    # in the MoE layer, on every rank, for every layer, in the same order:
    y = op(x, topk_weights * routed_scaling_factor, topk_ids,
           expert_weights=layers[i], max_tokens=max_t,               # max_t: the largest T of any rank
           shared_dense=shared_mlp[i])                               # optional: x -> bf16 [T, hidden]
    op.close()
```

### Weights

- `preshuffle_weights(w1, w1_scale, w2, w2_scale, *, shared=None)` returns a
  `MegaMoeWeights` (this rank's experts of one layer) in the layout the GEMMs
  read. `w1` `[E/world, 2*inter, hidden/2]`, rows `[gate | up]`; `w2`
  `[E/world, hidden, inter/2]`: MX fp4 (`torch.float4_e2m1fn_x2` or `uint8`,
  lower K in the low nibble) with e8m0 scales, one per 32 values along K. Run
  it once, at load time. `MegaMoeWeights.from_aiter(...)` wraps weights
  already shuffled for aiter's MegaMoE. The op takes weights only as
  `MegaMoeWeights` (`TypeError` otherwise).
- Ids are physical expert slots: rank `r` owns experts
  `[r*E/world, (r+1)*E/world)` and its `MegaMoeWeights` hold exactly those, in
  order. With EPLB or redundant experts, map logical ids to physical slots
  before the call and pass the physical count as `experts`.
- Bind weights at construction (`expert_weights=`) or pass them per call, so
  one instance serves every MoE layer of a shape. In a given call every rank
  passes the same layer; a mismatch is not detected and gives wrong output.
- Shared expert (for `shared_inter=`): `preshuffle_shared_weights(ws1,
  ws1_scale, ws2, ws2_scale)` takes the checkpoint's E4M3 weights,
  `ws1 [2*inter, hidden]` (rows `[gate | up]`) and `ws2 [hidden, inter]`, with
  e8m0 scales as 1x32 groups or as 32x32 / 128x128 blocks, and returns a
  `MegaMoeSharedWeights`. `MegaMoeSharedWeights.from_preshuffled(...)` wraps
  weights already in aiter's (16, 16) preshuffle. Attach it with
  `preshuffle_weights(..., shared=sw)` or `layers[i]._replace(shared=sw)`. A
  routed-only op ignores it, so one `MegaMoeWeights` can serve both kinds of
  instance. The op checks that the scale grid is the layout's (table above).

### Constructor

`MegaMoeOp(comm, *, experts, topk, hidden, inter, m_max, ...)`, with the same
arguments on every rank (ranks that differ in `small`, `comb_rows`,
`shared_inter` or the pass size get a `ValueError` on every rank).

| Argument | Default | Meaning |
|---|---|---|
| `experts`, `topk` | | global (physical) expert count, a multiple of the world size, at most 128 a rank; top-k, 1 to 16 |
| `hidden`, `inter` | | multiples of 256; a rank's W1 (`experts/world * inter * hidden` bytes) under 2 GiB |
| `m_max` | | the most tokens one rank passes in one call: a power of two, at most 32768 |
| `expert_weights` | `None` | weights bound to the instance; `None`: every call passes `expert_weights=` |
| `act` | `"silu"` | `"silu"`: `silu(g) * u`; `"swigluoai"`: `g * sigmoid(alpha * g) * (u + 1)` (needs `swiglu_limit`) |
| `swiglu_alpha` | 1.702 | `alpha` of `"swigluoai"` |
| `swiglu_limit` | `None` | `L > 0`: `g = min(gate, L)`, `u = clamp(up, -L, L)` before the activation; `None`: no clamp. Compiled into the kernels |
| `send_slack` | 4.0 | big path: the return send buffer holds this many times `m_max * topk` rows; rows past it take a slower CU-store path |
| `small` | `None` | small-path capacity per rank. `None`: 256 if `m_max <= 256`, 512 if `m_max <= 512`, on a supported instance; else off. `0`: off. `256` / `512`: on at any `m_max`, `ValueError` if unsupported |
| `shared_inter` | `None` | `inter`: every call also computes the layer's shared expert (six layouts; MiniMax M3 and DeepSeek V4 EP4 on both paths, DeepSeek V4 EP8 on the small path only) |
| `comb_rows` | `"bf16"` | the expert rows on their way back: `"bf16"`, or `"fp8"` (1x32 MX fp8, half the bytes) |

A supported instance for the small path: gfx950 with 256 CUs, a layout from
the table, and uncached cco windows (`mori.cco.window_uncached()`: the default
on a HIP runtime that honours uncached VMM, 7.14 or later, unless
`CCO_UNCACHED_WINDOW=0`). `small=None` also needs the layout's activation and
a `swiglu_limit`. An explicit `small=` accepts the layout's activation or
`"silu"`.

### Calls

`op(x, topk_weights, topk_ids, *, expert_weights=None, out=None, stream=None, max_tokens=None, shared_dense=None)`

- `x` bf16 `[T, hidden]`, `topk_weights` fp32 `[T, topk]`, `topk_ids` int32
  `[T, topk]` (global expert ids): contiguous, on the op's device, which must
  be the current device. `0 <= T <= m_max`. The argument order is aiter's
  `MegaMoEV2.forward`.
- `topk_ids == -1` is no expert: the slot adds nothing, and a token of only
  `-1` gets zeros. Ids `>= experts` are undefined. There is no
  `routed_scaling_factor`: fold it into `topk_weights`.
- The call is collective. Every rank calls the op the same number of times,
  in the same order; a rank with no tokens calls with `T = 0`. `T` may differ
  per rank and between calls; there is no padding.
- `out=`: a caller-owned contiguous bf16 `[T, hidden]`; without it the result
  is a view of the op's buffer, overwritten by the next call. `stream=`: where
  to issue (default: the current stream).
- `max_tokens=`: the largest `T` any rank passes in this call, the same value
  on every rank (`T <= max_tokens <= m_max`; a rank passing a different value
  hangs the call). `None` stands for `m_max`. It picks the path (small iff the
  instance has one and `max_tokens` fits its capacity), the number of passes
  and, on some layouts, the big-path build.
- `shared_dense=`: the layer's dense shared expert as the framework runs it,
  a callable `x -> bf16 [T, hidden]`, called on `stream` (not at `T = 0`).
  Pass it on every rank or on none. On a routed-only op the output is the
  routed sum plus `shared_dense(x)` on every path, the same bits as adding it
  after the call. On a shared-expert op it runs only on ranks whose row count
  takes the routed-only kernel ([Shared expert](#shared-expert)).

### Sizing `m_max`, `max_tokens` and `small`

- `m_max` is the per-rank share of the largest batch, rounded up to a power of
  two. The windows are sized for it, and some per-call work on the big path
  grows with it: do not oversize it.
- A decode-only instance (`m_max <= 512`) on a supported layout gets the
  small path automatically, and every call takes it.
- An instance that serves prefill and decode: pass `small=512` (or 256) and
  `max_tokens` on every call; calls with `max_tokens <= 512` take the small
  path. Without `max_tokens` every call takes the path of `m_max` (the big
  path, as several passes when `m_max` is above one pass).
- With DP attention, `max_tokens` is the maximum of the per-rank token counts
  the framework already gathers; in a CUDA graph, the graph's padded batch
  size. With TP attention every rank holds the same tokens: give each rank a
  disjoint share and gather the outputs.

### Shared expert

- `shared_inter=inter` (MiniMax M3 3072, DeepSeek V4.1 Flash 2304, DeepSeek
  V4 Pro 3072) computes the shared expert in the decode launch, with the
  routed experts' activation and limit, and returns
  `bf16(f32(routed) + f32(shared))`, routed and shared each rounded to bf16
  first: the framework's `routed.add_(shared)`. It needs a `swiglu_limit > 0`
  and `shared_inter == inter`; on DeepSeek V4 EP8 also the small path on
  every call (`m_max` at most the small capacity).
- MiniMax M3 (EP8, EP4), DeepSeek V4.1 Flash EP4 and DeepSeek V4 Pro EP4
  also compute it on the big path, so one instance serves prefill and
  decode. After its GEMM2 items each workgroup takes the shared expert's
  tiles: x to MXFP8 (V4 Pro: 128-value groups), GEMM1 with the activation and
  its quant, and GEMM2 into the output; the combine adds the routed sum to
  those rows. Its GEMMs accumulate K in one pass, the dense GEMMs' order at
  every row count except where aiter's tuned GEMM1 splits K (with the tuned
  tables tested: MiniMax M3 T 33-64 and 177-192; V4.1 Flash EP4 33-64,
  193-240 and 449-480; V4 Pro EP4 33-96, 129-160 and 177-256): such a rank
  writes `shared_dense(x)` to the output first and runs without its shared
  rows; without `shared_dense` it fuses in one pass and warns once.
- The shared GEMM1 uses the K split of aiter's tuned dense MXFP8 GEMM for the
  rank's row count when aiter is importable, so the result matches the dense
  shared expert bit for bit; without aiter it uses split 1. A rank whose row
  count the fused tiles do not reproduce, or that runs faster as routed +
  dense (`SH_DENSE_TOKENS` in `_vendor/small/config.py`), runs the
  routed-only kernel and adds `shared_dense(x)`. Without `shared_dense` such
  a rank fuses; where the tiles do not reproduce the dense kernels it fuses at
  split 1 and warns once.
- DeepSeek V4 EP8: for prefill, use a second, routed-only instance for the
  large calls, pick the instance per call by `max_tokens` (the same on every
  rank), and size the communicator for both:

```python
from mori.ops.mega_moe import preshuffle_shared_weights

dshape = {**shape, "m_max": 512}
vmm = (MegaMoeOp.vmm_bytes_for(world, **shape)                   # prefill: big path only
       + MegaMoeOp.vmm_bytes_for(world, **dshape))               # decode: small path + shared expert
big = MegaMoeOp(comm, **shape, inter=3072, **m3_act)
dec = MegaMoeOp(comm, **dshape, inter=3072, shared_inter=3072, **m3_act)
w = [preshuffle_weights(*routed[i], shared=preshuffle_shared_weights(*shared[i]))
     for i in range(n_layers)]

op = dec if max_t <= 512 else big
y = op(x, topk_weights, topk_ids, expert_weights=w[i], max_tokens=max_t, shared_dense=shared_mlp[i])
```

- A shared expert on a side stream does not overlap a call: the grid fills
  every CU and waits for its peers.

### `warmup()` and CUDA graphs

- Each big-path build, each small-path token bucket and, with
  `shared_inter`, each GEMM1 K split compiles at its first call.
  `warmup(*, expert_weights=None)` compiles every variant the instance can
  launch, with one call per variant that routes nothing (every id `-1`). It is
  collective: call it on every rank at the same point, at load time. After it,
  any token count and any `out=` buffer can be captured in a CUDA graph with
  no earlier call.
- A captured call keeps its token count and `max_tokens`, and so its path.
  Replay a graph only with the row count it was captured with: pad each rank
  to the graph's batch size and give the padded rows `topk_ids = -1` (they
  route nothing and come back as zeros).
- `shared_dense` runs inside the capture, so it must be capturable.

### Memory

- `MegaMoeOp.vmm_bytes_for(world, *, experts, topk, hidden, m_max,
  send_slack=4.0, small=None, shared_inter=None, comb_rows=None)` is the
  `per_rank_vmm` one instance needs: its windows (`window_bytes_for(...)`:
  two, three with the small path) plus its two device communicators and the
  VMM rounding. Pass the constructor's `small`, `comb_rows` and `send_slack`,
  and add the needs of every other operator on the communicator. The fused
  shared expert's buffers are ordinary device memory, outside the windows; on
  the big path they hold one pass of x and of the activation in MXFP8, about
  150 MiB at 16384 tokens a pass (MiniMax M3).
- The op creates two device communicators that ask for one SDMA queue per
  peer. A communicator's queue count is fixed by the first device communicator
  that asks for queues, so create an operator that needs more queues on the
  same communicator before this one.

### Other methods

- `self_test()`: collective; puts 64 bytes to every peer with SDMA and raises
  `RuntimeError` if they do not arrive.
- `stats(reset=True)`: big-path counters since the last reset, over every
  layer served; waits for the device. `p2p_rows`: expert rows past the return
  send buffer that took the CU-store path (nothing is lost; a large count
  means `send_slack` is small for the routing). `misplaced_rows`: 0 unless the
  layout has a bug.
- `close()` and `with`: release the windows. Synchronise first. The device
  communicators belong to the communicator and are released with it.

## Numerics

- Rounding points, as in aiter's `MegaMoEV2` with `quant="a8w4"`: the input
  token to 1x32 MX fp8 before dispatch, the activation output to 1x32 MX fp8,
  and each weighted expert row before the return. The combine sums a token's
  rows in f32 in top-k slot order and writes bf16.
- Big path, `act="silu"`: GEMM1's SiLU is `g * v_rcp_f32(1 + exp2(-g log2 e))`
  (1 ulp) in place of the IEEE division, so some fp8 roundings differ from
  aiter's. The small path keeps aiter's activation.
- `comb_rows="bf16"` (default): each row returns as
  `bf16(f32(row) * f32(weight))`, as aiter's `combine_wire="bf16"`.
- `comb_rows="fp8"`: big-path rows return as 1x32 MX fp8, half the bytes (at
  EP4 a pass holds twice the tokens). On the small path MiniMax M3 still
  returns bf16 rows; on DeepSeek V4 a rank whose experts get many routed rows
  in a call sends fp8 rows, by the rule of aiter's small route.

## How it works

Big path: one grid, one 512-thread workgroup per CU; workgroup 0 is the comm
workgroup. (1) Every workgroup counts its tokens per destination rank and
quantises them into a send buffer grouped by destination; a token goes to a
rank once, whatever the number of its experts there. (2) Workgroup 0 puts each
destination's run with SDMA, one wave per destination posting all its chunks
at once: 16 chunks of 32 rows, then 256-row chunks, each followed on the same
queue by a 4-byte copy of the running chunk count into the receiver's ready
word (no signal atomic per chunk); the first 512 rows leave before GEMM1. (3) Each receiver builds its expert-major
tables from the counts the senders published, with no host round trip.
(4) GEMM1 runs M tiles in the order their rows landed and publishes each GEMM2
row tile. (5) A workgroup with no GEMM1 tile left takes GEMM2 items, each
waiting only for its own row tile; workgroup 0 puts the weighted rows back to
the token owners, a chunk of sort tiles once all its items have stored (rows
past the send buffer are stored by the CUs). With the shared expert on the big
path, a workgroup with no GEMM2 item left takes the shared expert's tiles from
per-XCD queues, its XCD's first. (6) After one grid barrier, the combine sums
each token's rows (plus the shared row).

Tile sizes, GEMM2 items, the layout and the combine are chosen per call from
this rank's token count (on some layouts also `max_tokens`); each choice is a
separate build, and ranks may run different builds in one call. The big path
owns two windows (dispatch, return), each with its own device communicator.

Small path: a third window. Each rank runs the kernel of its own `T`'s nearest
token bucket (1, 4, 8, ..., 256, and 512 at capacity 512, plus a few
per-layout buckets); a rank with `T = 0` runs bucket 1. The settings of each
(layout, capacity, bucket) are in `_vendor/small/config.py`.

## Limits and errors

- gfx950 only; 2 to 8 ranks in one node (one LSA domain; otherwise
  `RuntimeError`); at most 256 CUs.
- The constructor raises `ValueError` for an argument outside the ranges in
  [Constructor](#constructor), an unsupported explicit `small=` or
  `shared_inter=`, `shared_inter` with `m_max` above the small capacity, and
  ranks that disagree. It raises `RuntimeError` for a communicator with no
  SDMA queues (build mori with `BUILD_CCO_SDMA=ON` and set
  `MORI_ENABLE_SDMA=1`) or a small-path window that does not fit the VMM.
- A call raises `ValueError` for a wrong dtype, shape, device or contiguity,
  `T > m_max`, `max_tokens` outside `[T, m_max]`, a bad `out=` or no weights;
  `TypeError` for weights that are not a `MegaMoeWeights`; `RuntimeError` on a
  closed op or when the current device is not the op's.
- Calls must not overlap: not two calls of one instance, and not calls of two
  instances on different streams (each call is a persistent grid that waits
  for the peers' grids). Two-batch overlap of two layer calls is not possible,
  and no kernel that waits on this one may run at the same time.
- A failure is fatal for the communicator. The kernel waits for its peers
  without a time limit: if one rank raises before its launch or dies, the
  other ranks wait in the kernel for good. There is no peer-wait timeout.
- The op has no environment switches. mori needs `MORI_ENABLE_SDMA=1`. A
  process that closes an op or a communicator and keeps running should set
  `MORI_FLUSH_L2_ON_UNCACHED_FREE=1` (see `docs/MORI-CCO-GUIDE.md`).

## Tests and benchmark

```bash
export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
pytest tests/python/cco/test_mega_moe_small_layout.py   # CPU only: small-path layout, capacities, bucket tables
pytest tests/python/cco/test_mega_moe_op.py             # 8, 4 and 2 GPUs
pytest tests/python/cco/test_mega_moe_shared.py         # 8 and 4 GPUs; needs Triton and aiter
```

- `test_mega_moe_op.py`: against a torch reference that emulates the
  rounding points. Token counts up to 8192, graphs captured after `warmup()`,
  late ranks and uneven counts, hot routes, `-1` ids, empty ranks, the
  CU-store fallback, two layers with `out=`, calls past one pass, 2 / 4 / 8
  ranks, both activations and both `comb_rows`, the small path (MiniMax M3,
  DeepSeek V4.1 Flash; EP8 and EP4), small and big calls on one instance, and
  what the constructor refuses.
- `test_mega_moe_shared.py`: `shared_inter=` on all six layouts, bit for bit
  against the routed-only op plus ATOM's dense shared expert
  (`routed.add_(shared)`), eager and in graphs, with uneven, empty and late
  ranks and the routed-only fallback; the big path (`m_max` 4096; MiniMax M3
  EP8 and EP4, DeepSeek V4 EP4) from 1 token to `m_max`, with `shared_dense`
  at the split-K row counts.
- `mm_soak.py` (needs aiter and Triton) drives a routed and a shared-expert
  MiniMax M3 instance as a serving framework does, with graphs, eager calls,
  prefill and late ranks: `torchrun --standalone --nproc_per_node 8 tests/python/cco/mm_soak.py`.

Benchmark: `mega_moe_bench.py`, under torchrun on one node. `--arms
"name:kw=value,...;name2:..."` gives one `MegaMoeOp` instance per arm, with
constructor keywords; `--check` checks every arm against the reference;
`--chain N` times N back-to-back layer calls in one graph, each layer with its
own weights; `--hint` passes `max_tokens`; `--aiter` adds aiter's `MegaMoEV2`
as an arm. `--net` picks the shape (`m3`, `flash` for DeepSeek V4.1 Flash,
`v4_pro`, and a few corner shapes); `--routing` is `uniform`, `zipf` or `hot`. A run prints one `RESULT {json}`
per (arm, token count) and a final table.

```bash
# decode, small path: MiniMax M3 EP8
torchrun --standalone --nproc_per_node 8 tests/python/cco/mega_moe_bench.py \
    --net m3 --m-max 256 --tokens 1,4,16,64,128,256 --arms "op:" --chain 8 --check
# prefill, big path: DeepSeek V4.1 Flash EP4
torchrun --standalone --nproc_per_node 4 tests/python/cco/mega_moe_bench.py \
    --net flash --m-max 16384 --tokens 1024,4096,16384 --arms "op:small=0" --hint --check
# decode with the fused shared expert: DeepSeek V4 Pro EP8 (its shared weights need aiter)
torchrun --standalone --nproc_per_node 8 tests/python/cco/mega_moe_bench.py \
    --net v4_pro --m-max 512 --tokens 1,16,64,256,512 --shared 3072 --shared-fmt pro \
    --arms "fused:shared_inter=3072" --chain 8 --check
```

## Performance

MI355X, one node, against aiter `MegaMoEV2` (commit `0832c584ee`) with the same
weights. A time is one layer: the slowest rank's median in a CUDA graph of 8
layers, each with its own weights. Cold: a 1 GiB flush between layers. A ratio
is mori / aiter (below 1: mori is faster).

Decode (small path), BF16 rows on both sides, mori / aiter over T = 1 to 512
tokens a rank (`max_tokens` = T); aiter takes its fastest route at each T. With
the fused shared expert, aiter runs its in-kernel shared expert (DeepSeek V4.1
Flash) or its routed layer followed by the dense shared expert (DeepSeek V4
Pro, MiniMax M3).

| Layout | Routed | Routed, cold | Fused shared expert | Fused, cold |
|---|---|---|---|---|
| DeepSeek V4.1 Flash EP8 | 0.907-1.006 | 0.884-1.003 | 0.869-1.012 | 0.899-1.001 |
| DeepSeek V4.1 Flash EP4 | 0.953-0.998 | 0.937-0.993 | 0.894-1.020 | 0.894-1.000 |
| DeepSeek V4 Pro EP8 | 0.926-1.009 | 0.913-1.005 | 0.888-0.970 | 0.879-0.976 |
| DeepSeek V4 Pro EP4 | 0.846-0.994 | 0.825-0.998 | 0.857-0.986 | 0.859-0.964 |
| MiniMax M3 EP8 | 0.807-0.957 | 0.801-0.960 | 0.757-0.994 | 0.756-1.019 |
| MiniMax M3 EP4 | 0.885-0.987 | 0.862-0.974 | 0.813-0.983 | 0.813-1.010 |

Prefill (big path, `m_max` 16384), BF16 rows against aiter's staged route
(`combine_wire="bf16"`):

| Layout | T 1024: mori / aiter us | T 4096: mori / aiter us | T 16384: mori / aiter us | mori / aiter, T 513-16384 | cold |
|---|---|---|---|---|---|
| DeepSeek V4.1 Flash EP8 | 447 / 605 | 1083 / 1698 | 3849 / 6164 | 0.62-0.75 | 0.60-0.78 |
| DeepSeek V4.1 Flash EP4 | 579 / 936 | 1680 / 2643 | 6207 / 9512 | 0.59-0.72 | 0.59-0.74 |
| DeepSeek V4 Pro EP8 | 665 / 875 | 1750 / 2675 | 6371 / 10218 | 0.62-0.78 | 0.62-0.79 |
| DeepSeek V4 Pro EP4 | 1027 / 1375 | 2279 / 3846 | 8534 / 14253 | 0.59-0.78 | 0.59-0.79 |
| MiniMax M3 EP8 | 412 / 488 | 1023 / 1592 | 3576 / 5939 | 0.60-0.98 | 0.60-0.98 |
| MiniMax M3 EP4 | 540 / 696 | 1414 / 2176 | 5192 / 8111 | 0.64-0.85 | 0.63-0.85 |

Prefill with the fused shared expert (MiniMax M3, `shared_inter=3072`, BF16
rows): the fused op's time over the routed-only op plus ATOM's dense shared
expert, and over aiter's staged route plus the same dense shared expert:

| T | EP8: / mori + dense | EP8: / aiter + dense | EP4: / mori + dense | EP4: / aiter + dense |
|---|---|---|---|---|
| 513 | 0.85 | 0.79 | 0.84 | 0.70 |
| 768 | 0.88 | 0.76 | 0.85 | 0.67 |
| 1024 | 0.87 | 0.74 | 0.87 | 0.67 |
| 2048 | 0.86 | 0.65 | 0.85 | 0.56 |
| 4096 | 0.95 | 0.66 | 0.84 | 0.56 |
| 8192 | 0.98 | 0.65 | 0.85 | 0.55 |
| 16384 | 0.99 | 0.65 | 0.84 | 0.56 |

At T 16384: EP8 4451 us fused, 4491 us routed + dense, 6899 us aiter + dense;
EP4 5026, 5937 and 9052 us. Cold: within 0.01 of these.

The same on DeepSeek V4 at EP4 (`shared_inter` 2304 / 3072; against mori +
dense from the op-first build order, against aiter + dense from the
aiter-first one):

| T | V4.1 Flash EP4: / mori + dense | V4.1 Flash EP4: / aiter + dense | V4 Pro EP4: / mori + dense | V4 Pro EP4: / aiter + dense |
|---|---|---|---|---|
| 513 | 0.94 | 0.67 | 0.98 | 0.71 |
| 768 | 0.91 | 0.64 | 0.90 | 0.70 |
| 1024 | 0.91 | 0.57 | 0.90 | 0.67 |
| 2048 | 0.89 | 0.56 | 0.91 | 0.55 |
| 4096 | 0.90 | 0.56 | 0.87 | 0.54 |
| 8192 | 0.91 | 0.58 | 0.89 | 0.55 |
| 16384 | 0.92 | 0.60 | 0.89 | 0.55 |

At T 16384: V4.1 Flash EP4 6000 us fused, 6516 us routed + dense, 10211 us
aiter + dense; V4 Pro EP4 8346, 9363 and 15195 us. Cold: within 0.03 of
these.

`comb_rows="fp8"` against aiter's large-input kernel (fp8 rows, its default
`combine_wire="auto"`), on the layouts where aiter has that kernel, built for the
next power of two at or above T or for 16384, whichever is faster; mori / aiter
per T (cold within 0.02):

| T | DeepSeek V4.1 Flash EP8 | DeepSeek V4.1 Flash EP4 | DeepSeek V4 Pro EP8 |
|---|---|---|---|
| 513 | 1.25 | 1.03 | 0.97 |
| 768 | 1.14 | 1.02 | 1.00 |
| 1024 | 1.13 | 1.04 | 1.04 |
| 2048 | 0.89 | 1.04 | 0.98 |
| 4096 | 0.96 | 0.96 | 0.94 |
| 8192 | 0.87 | 0.90 | 0.92 |
| 16384 | 0.89 | 0.92 | 0.93 |

Dispatch chunks, measured with 8 ranks each putting to its 7 peers at once: a
signal atomic behind a chunk costs the copy engine about 6 us; a 4-byte copy
behind it costs nothing at 16 rows or more a chunk (1.3 us at 8 rows), and the
copies of one queue land in order on gfx950. Ready words with 32-row head
chunks, against 256-row chunks with a signal each: 0.93-0.99 of the time at
T 513-2048, 0.94-1.00 at T 4096-16384 (the most on 4 ranks), on every layout
and row type, with the same output bits. Small head chunks with a signal each
were 1-2.5% slower.

Return chunks: GEMM2's last items finish together, so the last return chunks
queue on the link after GEMM2 ends. With fp8 rows on DeepSeek V4 Pro EP8 up to
T 1024, a 4-tile first chunk and four 4-tile last chunks around 16-tile ones
start the return 14-34 us earlier and cut the time from GEMM2's end to the
rows landing from 24-28 us to 10-12 us: 0.988-0.994 of the time at T 513-1024
against the same build without them (0.988 at T 513, 0.994-1.003 at 768-1024
against the previous version), with the same output bits. The same on DeepSeek V4.1 Flash EP8 and EP4 was
within noise, or up to 3.5% slower with 1- or 2-tile units. A 4-byte copy
behind each peer's last return put instead of its signal atomic saved 2-4 us
(0.997 on Flash, 1.000 on V4 Pro EP8), below the 1% bar.

Combine: on DeepSeek V4.1 Flash EP8 with fp8 rows, the calls of up to 8192
tokens a rank run the loads-first combine (one release in its last block
instead of one per block), as Flash EP4 and V4 Pro EP4 do. Against the previous
version: 0.979-0.988 of the time at T 513-1024 and 0.986-0.997 at T 2048-8192,
warm and cold, every round faster but 2 of 10 at T 4096, with the same output
bits. That build spills one 64-bit register, reloaded twice per GEMM2 item; the
times include it.
Storing the peers' done words after a wait for the last block's own stores,
without its acquire and system release (the window is uncached), saved nothing:
0.999-1.004 on Flash EP8, 0.996-1.002 on V4 Pro EP8 and Flash EP4.

A combine that sums each token as soon as its rows land (a 4-byte copy behind
each return put into a per-chunk landing word; each token waits for the words of
its rows' chunks, or the tokens whose rows have all landed go first) saved
nothing at T 513-2048: a token's rows come from up to 6 sources, and almost every
token has one in some source's last chunk, so the tokens become ready at the last
landing. On Flash EP8 at T 513/768/1024/2048 (one traced run each), from GEMM2's
end to the combine's end: 22/27/30/41 us against 24/29/36/48 us for the
loads-first combine, and 328/349/398/615 us a layer against 328/353/398/609 us;
on Flash EP4 and V4 Pro EP8 within 6 us either way.

Return at T 4096-8192 (fp8 rows, bound from traced put times, not built): after
the first return put the link stays busy to the last landing on Flash EP8 and
EP4 (every chunk ready at the first put would land 0-4 us earlier), and on
Flash EP4 at T 8192 it carries the dispatch until the return starts (65 MB a
link of return rows land at 55 GB/s). Ordering GEMM2's rows by destination
cannot shorten that tail; on V4 Pro EP8 it is bounded by the 32-46 us tail.

## Files

| File | |
|---|---|
| `op.py` | `MegaMoeOp`: windows, sizing, the build choice per call, the call |
| `weights.py` | `preshuffle_weights`, `preshuffle_shared_weights` and the weight types |
| `small.py` | the small path: its window, capacity rule and launches |
| `fused.py` | the big path's one-launch kernel: stage1 phase, GEMM2 phase, handoff, combine |
| `dispatch.py` | prepare, SDMA dispatch, layout, tile scheduler |
| `gemm1.py`, `tile_hoist.py` | GEMM1 over the landed rows |
| `lever2.py` | GEMM2 row-tile readiness inside GEMM1's tail |
| `gemm2.py` | GEMM2 with the SDMA return puts |
| `stage2.py` | the return window layout and the combine |
| `_vendor/` | aiter helpers of the big path (buffer ops, GEMM1 tile, activation and quant) |
| `_vendor/small/` | aiter's small-input kernel (`kernel.py`), the fused shared expert (`shared_expert.py`), per-layout settings (`config.py`) |
