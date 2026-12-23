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
  and combine in one launch with no host work. The layouts below only. It can
  also compute the layer's shared expert in the same launch.

The package does not depend on aiter, and all communication is cco. The aiter
code it uses is copied into `_vendor/` and `_vendor/small/`, each file with
aiter's license notice and its source.

## Supported configurations

| Model | EP | `experts` (a rank) | `hidden`, `inter`, `topk` | Activation | Decode (small path) | Fused shared expert | Prefill (big path): tokens a rank per pass |
|---|---|---|---|---|---|---|---|
| MiniMax M3 | 8 | 128 (16) | 6144, 3072, 4 | `swigluoai`, alpha 1.702, limit 7 | yes | yes (MXFP8 or MXFP4, 1x32 scales), prefill too | 16384 |
| MiniMax M3 | 4 | 128 (32) | 6144, 3072, 4 | `swigluoai`, alpha 1.702, limit 7 | yes | yes (MXFP8 or MXFP4, 1x32 scales), prefill too | 16384 (32768 with `comb_rows="fp8"`) |
| DeepSeek V4.1 Flash | 8 | 384 (48) | 5120, 2304, 6 | `silu`, limit 10 | yes | yes (FP8, 32x32 block scales), prefill too | 8192 (16384 with `comb_rows="fp8"`) |
| DeepSeek V4.1 Flash | 4 | 384 (96) | 5120, 2304, 6 | `silu`, limit 10 | yes | yes (FP8, 32x32 block scales), prefill too | 8192 (32768 with `comb_rows="fp8"`) |
| DeepSeek V4 Pro | 8 | 384 (48) | 7168, 3072, 6 | `silu`, limit 10 | yes | yes (FP8, 128x128 block scales), prefill too | 8192 |
| DeepSeek V4 Pro | 4 | 384 (96) | 7168, 3072, 6 | `silu`, limit 10 | yes | yes (FP8, 128x128 block scales), prefill too | 8192 (16384 with `comb_rows="fp8"`) |
| Kimi K3 (routed experts) | 8 | 896 (112) | 3584 (latent), 3072, 16 | `situv2`, betas 4 and 25 | yes | a second output (BF16), in the launch: small path (token counts below), big path up to 3072 tokens a pass | 4096 |

- Prefill: every layout above computes the shared expert in the big-path
  launch too (`shared_inter=`; Kimi K3 as a second output, passes of up to
  3072 tokens a rank).
- The fused shared expert takes FP8 weights, MiniMax M3's MXFP4 checkpoint
  and Kimi K3's BF16 weights.
- A call larger than one pass runs as several passes inside the call, up to
  `m_max` 32768. Kimi K3 calls of 8192 and 16384 tokens a rank are 2 and 4
  passes: GEMM1's output for the worst-case routing stays under 2 GiB.
- Kimi K3: the op computes the routed experts of its latent MoE. Pass `x`
  after `routed_expert_down_proj` (hidden 3584) and apply the norm and the
  up-projection to the result. Its shared expert takes the full hidden states
  and is added after the up-projection: with `shared_inter=6144,
  shared_hidden=7168` (BF16 weights as in the checkpoint) a call takes
  `shared_x=` and returns `(routed, shared)`. On the big path a pass of up to
  3072 tokens a rank computes it in the op's kernel (workgroups take its GEMM1
  units before their first routed tile and its GEMM2 units between and after
  their routed GEMM phases). On the small path the launch computes it too
  (GEMM1 units before the plan wait or after the routed GEMM1, GEMM2 units
  after the combine) for the token counts where that is faster: 1-8,
  12-16, 24-32, 48-64 and from 384. The others and a larger pass run it as two
  launches before the routed one. `shared_dense=` would add it too early. EP8
  only: at EP4 a rank would own 224 experts (`ValueError`).
- **Other shapes** (another model, or EPLB / redundant experts that change the
  experts per rank): every call takes the big path, decode included. The small
  path stays off with the default `small=None`; an explicit `small=256` /
  `512`, or any `shared_inter=`, raises `ValueError` in the constructor. The
  activation must be `silu`, `swigluoai` or `situv2`.
- **Two nodes** (EP16 over 2 x 8 MI355X): [`MegaMoeInternodeOp`](#two-nodes-megamoeinternodeop).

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
  e8m0 scales as 1x32 groups or as 32x32 / 128x128 blocks, or MiniMax M3's
  MXFP4 weights (two E2M1 values a byte, `ws1 [2*inter, hidden/2]` and
  `ws2 [hidden, inter/2]`, 1x32 scales; told apart by dtype or shape), and
  returns a `MegaMoeSharedWeights`.
  `MegaMoeSharedWeights.from_preshuffled(...)` wraps weights already in
  aiter's (16, 16) preshuffle. Attach it with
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
| `act` | `"silu"` | `"silu"`: `silu(g) * u`; `"swigluoai"`: `g * sigmoid(alpha * g) * (u + 1)` (needs `swiglu_limit`); `"situv2"`: `b * tanh(g / b) * sigmoid(g) * lb * tanh(u / lb)` (needs both betas, no `swiglu_limit`) |
| `swiglu_alpha` | 1.702 | `alpha` of `"swigluoai"` |
| `situ_beta`, `situ_linear_beta` | `None` | `b` and `lb` of `"situv2"`: the model config's `activation_situ_beta` and `activation_situ_linear_beta` |
| `swiglu_limit` | `None` | `L > 0`: `g = min(gate, L)`, `u = clamp(up, -L, L)` before the activation; `None`: no clamp. Compiled into the kernels |
| `send_slack` | 4.0 | big path: the return send buffer holds this many times `m_max * topk` rows; rows past it take a slower CU-store path |
| `small` | `None` | small-path capacity per rank. `None`: 256 if `m_max <= 256`, 512 if `m_max <= 512`, on a supported instance; else off. `0`: off. `256` / `512`: on at any `m_max`, `ValueError` if unsupported |
| `shared_inter` | `None` | `inter`: every call also computes the layer's shared expert (on both paths). Kimi K3: 6144, with `shared_hidden=7168` |
| `shared_hidden` | `None` | Kimi K3: the shared expert's hidden size; its rows are a second output (`shared_x=`, `shared_out=`) |
| `comb_rows` | `"bf16"` | the expert rows on their way back: `"bf16"`, or `"fp8"` (1x32 MX fp8, half the bytes) |

A supported instance for the small path: gfx950 with 256 CUs, a layout from
the table, and uncached cco windows (`mori.cco.window_uncached()`: the default
on a HIP runtime that honours uncached VMM, 7.14 or later, unless
`CCO_UNCACHED_WINDOW=0`). `small=None` also needs the layout's activation and,
except for `"situv2"`, a `swiglu_limit`. An explicit `small=` accepts the
layout's activation or `"silu"`.

### Calls

`op(x, topk_weights, topk_ids, *, expert_weights=None, out=None, stream=None, max_tokens=None, shared_dense=None, shared_x=None, shared_out=None)`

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
  hangs the call). `None` stands for `m_max` (each rank's build then goes by
  its own `T` alone). It picks the path (small iff the
  instance has one and `max_tokens` fits its capacity, or its `_SMALL_TO`
  limit when `m_max` is above that capacity), the number of passes and, with
  this rank's `T`, the big-path build.
- `shared_dense=`: the layer's dense shared expert as the framework runs it,
  a callable `x -> bf16 [T, hidden]`, called on `stream` (not at `T = 0`).
  Pass it on every rank or on none. On a routed-only op the output is the
  routed sum plus `shared_dense(x)` on every path, the same bits as adding it
  after the call. On a shared-expert op it runs only on ranks whose row count
  takes the routed-only kernel ([Shared expert](#shared-expert)).
- `shared_x=`, `shared_out=` (an op with `shared_hidden=` only): the shared
  expert's input, bf16 `[T, shared_hidden]`, required on every call, and a
  caller-owned output of the same shape (default: a view of the op's buffer).
  The call returns `(routed, shared)`.

### Sizing `m_max`, `max_tokens` and `small`

- `m_max` is the per-rank share of the largest batch, rounded up to a power of
  two. The windows are sized for it, and some per-call work on the big path
  grows with it: do not oversize it.
- A decode-only instance (`m_max <= 512`) on a supported layout gets the
  small path automatically, and every call takes it.
- An instance that serves prefill and decode: pass `small=512` (or 256) and
  `max_tokens` on every call; calls with `max_tokens <= 512` take the small
  path. On a routed-only op some layouts switch earlier, where the big path is
  faster (`_SMALL_TO` in `op.py`: from 289 to 497 tokens), so pass the real
  maximum, not a loose bound. Without `max_tokens` every call takes the path
  of `m_max`: the big path, as several passes when `m_max` is above one pass
  (a pass with no tokens costs a launch and its handshakes too).
- With DP attention, `max_tokens` is the maximum of the per-rank token counts
  the framework already gathers; in a CUDA graph, the graph's padded batch
  size. With TP attention every rank holds the same tokens: give each rank a
  disjoint share and gather the outputs.

### Shared expert

- `shared_inter=inter` (MiniMax M3 3072, DeepSeek V4.1 Flash 2304, DeepSeek
  V4 Pro 3072) computes the shared expert in the same launch, with the
  routed experts' activation and limit, and returns
  `bf16(f32(routed) + f32(shared))`, routed and shared each rounded to bf16
  first: the framework's `routed.add_(shared)`. It needs a `swiglu_limit > 0`
  and `shared_inter == inter`.
- Both paths compute it, so one instance serves prefill and decode. On the big
  path, after its GEMM2 items each workgroup takes the shared expert's tiles:
  x to MXFP8 (V4 Pro: 128-value groups; MXFP4 weights: to E2M1), GEMM1 with
  the activation and its quant, and GEMM2 into the output; the combine adds
  the routed sum to those rows. Its GEMMs accumulate K in one pass, the dense
  GEMMs' order at every row count except where aiter's tuned GEMM1 splits K
  (aiter `f1408f7483`: V4.1 Flash T 17-416 and 449-512, V4 Pro 33-96, MiniMax
  M3 33-64 and 177-192): such a rank writes `shared_dense(x)` to the output
  first and runs without its shared rows; without `shared_dense` it fuses in
  one pass and warns once. On 8 ranks a rank given `shared_dense` also writes
  it first from its layout's `_SH_DENSE_FROM` tokens (`op.py`: V4.1 Flash
  6144, V4 Pro and MiniMax M3 8192; MXFP8 or MXFP4 shared weights), where the
  dense GEMMs are faster than the fused tiles.
- On the small path the shared GEMM1 uses the K split of aiter's tuned dense
  MXFP8 GEMM for the rank's row count when aiter is importable, so the result
  matches the dense shared expert bit for bit; without aiter it uses split 1.
  A rank whose row count the fused tiles do not reproduce (aiter `f1408f7483`:
  V4.1 Flash T 81-128 and 145-160), or that runs faster as routed + dense
  (`SH_DENSE_TOKENS` in `_vendor/small/config.py`), runs the routed-only
  kernel and adds `shared_dense(x)`. Without `shared_dense` such a rank fuses;
  where the tiles do not reproduce the dense kernels it fuses at split 1 and
  warns once.
- MiniMax M3's MXFP4 checkpoint: x and the activation go to E2M1 with AITER's
  per_1x32 quant, as in ATOM's dense path on gfx950, and both GEMMs accumulate
  K ascending at every row count, so no row count needs `shared_dense`. That
  is ATOM's dense FP4 chain bit for bit where AITER's two FP4 GEMMs accumulate
  K in that order (with the aiter versions tested: up to 640 and 1000 to 1024
  tokens a rank, so all of decode). Elsewhere AITER's FP4 gate_up GEMM adds K
  in an order the fused tiles do not reproduce; where a gate or up value then
  rounds to another activation E2M1 code (13 of 50M codes at T 16384), that
  row's output differs. In the checks 4e-6 to 6e-5 of the output values differ
  from ATOM's, each by at most 0.75% of its row's largest value.
- Kimi K3 (`shared_inter=6144, shared_hidden=7168`): BF16 weights,
  `preshuffle_shared_weights(ws1, None, ws2, None)`, on the full hidden
  states `shared_x=`. Its rows are a second output:
  `routed, shared = op(..., shared_x=h)`.
- DeepSeek V4 Pro EP8, one instance with the shared expert for prefill and
  decode:

```python
from mori.ops.mega_moe import preshuffle_shared_weights

pro = dict(experts=384, topk=6, hidden=7168, m_max=16384, small=512, shared_inter=3072)
vmm = MegaMoeOp.vmm_bytes_for(world, **pro)
op = MegaMoeOp(comm, **pro, inter=3072, act="silu", swiglu_limit=10.0)
w = [preshuffle_weights(*routed[i], shared=preshuffle_shared_weights(*shared[i]))
     for i in range(n_layers)]

y = op(x, topk_weights, topk_ids, expert_weights=w[i], max_tokens=max_t, shared_dense=shared_mlp[i])
```

- A shared expert on a side stream does not overlap a call: the grid fills
  every CU and waits for its peers.

### `warmup()` and CUDA graphs

- Each big-path build, each small-path token bucket and, with
  `shared_inter`, each GEMM1 K split compiles at its first call.
  `warmup(*, expert_weights=None)` compiles every variant the instance can
  launch with these weights' shared format (MXFP8 or MXFP4: an op that serves
  both warms up with each), with one call per variant that routes nothing
  (every id `-1`). It is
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
  send_slack=4.0, small=None, shared_inter=None, comb_rows=None, inter=None)`
  is the `per_rank_vmm` one instance needs: its windows
  (`window_bytes_for(...)`: two, three with the small path) plus its two device
  communicators and the VMM rounding. Pass the constructor's `small`,
  `comb_rows`, `send_slack` and `inter` (without `inter` it is an upper bound:
  3513 MiB instead of 2144 for Kimi K3 with FP8 rows at `m_max` 16384), and add the needs of
  every other operator on the communicator. An op closed and built again on the
  same communicator can need the size twice. The fused shared expert's buffers
  are ordinary device memory, outside the windows; on the big path they hold
  one pass of x and of the activation in MXFP8, about 150 MiB at 16384 tokens a
  pass (MiniMax M3).
- The op creates two device communicators that ask for two SDMA queues per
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

## Two nodes: `MegaMoeInternodeOp`

`MegaMoeInternodeOp` runs the layer over 16 ranks on 2 nodes of 8 MI355X, one
RDMA NIC a GPU, with the shared expert in the op. Rank `r` (node `r // 8`) owns
experts `[r E / 16, (r + 1) E / 16)`. A call sends this rank's rows (1x32 MX
fp8) to its rail peer, the same local rank on the other node, with GDA RDMA
writes. The op opens rail connections only (no QP to any other rank), so it runs
on rail-only fabrics. Each node runs its half of the experts on its own rows and
the relayed ones; the peer node's bf16 sums of this rank's rows come back and
are added: `y = bf16(f32(this node) + f32(peer node))`.

| Network | `experts`, `hidden`, `inter`, `topk` | Activation | Shared expert | D | O | P (`m_max` up to) |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | 384, 5120, 2304, 6 | `silu`, limit 10 | FP8, 32x32 scales | 1 - 1536 (shared: 1024) | | to 16384 |
| DeepSeek V4 Pro | 384, 7168, 3072, 6 | `silu`, limit 10 | FP8, 128x128 scales | 1 - 1024 | | to 16384 |
| MiniMax M3, M3.1 Flash | 128, 6144, 3072, 4 | `swigluoai`, alpha 1.702, limit 7 | FP8 or MXFP4, 1x32 scales | 1 - 1024 | | to 16384 |
| k3 | 896, 3584, 3072, 16 | `situv2`, betas 4 and 25 | BF16, a second output | 1 - 512 (shared: 384) | to 1536 (shared: 2048) | to 16384 |

The regime follows `max_tokens` (the same on every rank):

- **D**: aiter's small-input kernel with relay patches (`_vendor/small_node/`).
  The exchange, one node launch that reads the peer's rows as they land and
  posts their sums back as they finish, then the wait and the add. At 57 - 256
  rows (by network; not k3) the rows land in two column parts: GEMM1 starts on
  the first and waits for the second before it loads those columns.
- **O**: the exchange, one `MegaMoeOp` call over the 2 n own and relayed rows,
  the return, the add.
- **P**: node calls on row segments. The relayed rows come first, in one to
  three parts, each returned as it finishes; the own rows run under the return.
  In large routed-only calls (from 2816 to 6144 rows, by network) a quarter or
  half of the own rows go before the relayed ones.

The node layer of O and P runs on two `MegaMoeOp` instances on the node
communicator: calls up to 4096 rows on one of `m_max` at most 4096, larger ones
on one of the largest call's. Other shapes raise `ValueError`.

**Shared expert** (`shared_inter=inter`, weights in `MegaMoeWeights.shared`:
`preshuffle_shared_weights` of the checkpoint's tensors). The call returns
`routed.add_(shared)`, bit for bit: the shared expert's bf16 rows of this rank's
own tokens go to a buffer of their own and are added last. The work goes where
the GPU waits for the rail. In D it adds no launch: GEMM1 runs, by network and
row count, on the node kernel's idle CUs while the peer's rows are in flight, in
the exchange leg or in the return leg, GEMM2 in the return leg
(`internode/shared.py`). In P it is a launch of its own while the first
exchange part is in flight; on some row counts the own node calls carry half or
all of it (`PIPE_PARTS` in `internode/op.py`).

**k3's shared expert** reads the full hidden states (7168, not the routed
experts' latent 3584) and is added after the norm and the up-projection of the
routed sum, so it is a second output: an op built with `shared_inter=6144,
shared_hidden=7168` takes `shared_x=` `[T, 7168]` and returns `(routed,
shared)`; the routed rows are bit for bit those of the op without it. The
weights are the checkpoint's BF16 tensors, read in place:
`preshuffle_shared_weights(torch.cat([gate, up]), None, down, None)`
(`internode/shared_bf16.py`).

**Rail bytes.** Where the rail is the limit of a P call (`PACK_ROWS`,
`SKIP_ROWS`), fewer bytes travel for the same output bits
(`internode/pack.py`). The return is packed to 12.25
bits a value: per 32 values one exponent byte, and a sign | mantissa byte and a
4-bit exponent distance each. A group whose exponents spread over more than 14
binades (or with inf / nan) travels as raw bf16 next to the packed rows. On
MiniMax M3 (top-4: 6 % of the rows under uniform routing), rows that need no
expert of the peer node, padding rows included, travel in neither direction.
The counts stay on the GPU, so one captured graph serves changing inputs.

**Landing.** A leg's generation word can be seen before the bytes written ahead
of it (PCIe relaxed ordering), so every landed plane checks itself: exchanged
ids carry bits of the exchange's generation, rows, scales and weights start as
all ones (no finite value has them) and are read again while they still do, and
each reader puts the fill back. `op.stats()` counts the reads that waited
(`late_d`, `late_op`).

```python
from mori.ops.mega_moe import MegaMoeInternodeOp, preshuffle_shared_weights, preshuffle_weights

shape = dict(experts=384, topk=6, hidden=5120, inter=2304, m_max=16384)   # DeepSeek V4.1 Flash
node_comm, rail_comm = MegaMoeInternodeOp.init_communicators(**shape)      # under torch.distributed, 16 ranks
op = MegaMoeInternodeOp(node_comm, rail_comm, **shape, swiglu_limit=10.0, shared_inter=2304)
layers = [preshuffle_weights(*w, shared=preshuffle_shared_weights(*sw)) for w, sw in moe_layers]
op.self_test()                                                             # collective
op.warmup([1, 64, 256, 512, 4096], expert_weights=layers)                  # the max_tokens and layers of the loop
y = op(x, topk_weights, topk_ids, expert_weights=layers[i], max_tokens=max_t)
op.close()

# k3
op = MegaMoeInternodeOp(node_comm, rail_comm, experts=896, topk=16, hidden=3584, inter=3072, m_max=16384,
                        act="situv2", situ_beta=4.0, situ_linear_beta=25.0,
                        shared_inter=6144, shared_hidden=7168)
routed, shared = op(latent, topk_weights, topk_ids, shared_x=h, expert_weights=layers[i], max_tokens=max_t)
```

`layers[i]`: this rank's `E / 16` experts. The first D call of a row count sets
it up (eager), and a layer's first D call builds its tables: `warmup()` with the
counts and the layers of a serving loop does both. Graphs of any of them can
then be captured and replayed in any order, the same on every rank.

Test, on both nodes (`--shared`: the shared expert's weight dtype):

```bash
torchrun --nnodes 2 --nproc-per-node 8 --node-rank <0|1> --master-addr <host> --master-port <port> \
    tests/python/cco/test_mega_moe_internode.py --network flash --shared fp8 --bench
```

## Numerics

- Rounding points, as in aiter's `MegaMoEV2` with `quant="a8w4"`: the input
  token to 1x32 MX fp8 before dispatch, the activation output to 1x32 MX fp8,
  and each weighted expert row before the return. The combine sums a token's
  rows in f32 in top-k slot order and writes bf16 (with FP8 rows, those the CUs
  stored past the send buffer come after the token's other rows).
- Big path, `act="silu"`: GEMM1's SiLU is `g * v_rcp_f32(1 + exp2(-g log2 e))`
  (1 ulp) in place of the IEEE division, so some fp8 roundings differ from
  aiter's. The small path keeps aiter's activation, and `situv2` is aiter's on
  both paths.
- `comb_rows="bf16"` (default): each row returns as
  `bf16(f32(row) * f32(weight))`, as aiter's `combine_wire="bf16"`.
- Merged rows: with BF16 rows on DeepSeek V4.1 Flash, V4 Pro, MiniMax M3 and
  Kimi K3, in calls whose `max_tokens` (else `m_max`) is at least 513 (V4 Pro
  EP8: 704, MiniMax M3 EP8: 640), the row of a token's highest expert on another
  rank returns as
  `bf16(f32(row) + f32(row_0) + f32(row_1))`, where `row_0` and `row_1` are
  its rows of the next lower experts on that rank (up to two, in expert
  order), which do not return; its rows of still lower experts there return by
  themselves. A token with a repeated expert id merges nothing.
- Merged rows with `comb_rows="fp8"`, with `max_tokens` (a pass's) of up to
  16384 and at least 1025 on 4 ranks, and 2049 (V4.1 Flash), 1152 (MiniMax M3)
  and 513 (Kimi K3) on 8: such a row returns as
  `fp8(f32(bf16(row)) + f32(bf16(row_0)) + f32(bf16(row_1)))`, 1x32 MX fp8
  rounded once from the sum. Each rank decides on the GPU, call by call,
  whether it merges ([How it works](#how-it-works)); a rank that does not
  returns every row by itself.
- `comb_rows="fp8"`: big-path rows return as 1x32 MX fp8, half the bytes (at
  EP4 a pass holds twice the tokens). On the small path MiniMax M3 and Kimi
  K3 still return bf16 rows; on DeepSeek V4 a rank whose experts get many
  routed rows in a call sends fp8 rows, by the rule of aiter's small route.
- NaN in a big-path FP8 row: only that value is NaN. The other 31 values of its
  scale group are quantised as if it were not there; aiter writes a NaN scale
  for the whole group.

## How it works

Big path: one grid, one 512-thread workgroup per CU; workgroup 0 is the comm
workgroup. (1) Every workgroup counts its tokens per destination rank and
quantises them into a send buffer grouped by destination; a token goes to a
rank once, whatever the number of its experts there. Then it tells the
receivers which token goes to which expert. (2) Workgroup 0 puts each
destination's run with SDMA, one wave per destination posting all its chunks
at once: 16 chunks of 32 rows, then 256-row chunks, each followed on the same
queue by a 4-byte copy of the running chunk count into the receiver's ready
word (no signal atomic per chunk). The packets of the first 512 rows are
written while the workers quantise, so those rows leave as soon as they are in
memory. (3) Each receiver builds its expert-major tables from the counts the
senders published, with no host round trip. (4) GEMM1 runs M tiles in the
order their rows landed and publishes each GEMM2 row tile. (5) A workgroup
with no GEMM1 tile left takes GEMM2 items, each waiting only for its own row
tile; workgroup 0 puts the weighted rows back to the token owners as soon as
their tiles have stored, in SDMA packets that all have one size (4 FP8 or 2
BF16 rows), posted back to back with no signal between them (rows past the
send buffer are stored by the CUs). With the shared expert on the big path, a
workgroup with no GEMM2 item left takes the shared expert's tiles from per-XCD
queues, its XCD's first. (6) After one grid barrier, the combine sums each
token's rows (plus the shared row). With FP8 rows, and BF16 rows on the
DeepSeek V4 and MiniMax M3 layouts, on most calls, it does not wait for the
whole return: behind every 32 rows of a run the sender also puts, on each queue it uses, a
4-byte copy of how many of the run's rows have landed (all but each queue's
last 8 packets, with the call number's low bits on top) into the receiver's
progress word, and each wave sums the tokens whose rows are all below their
senders' words while the rest is still landing, until every completion packet
is in. Each queue's completion packet follows 8 repeats of the queue's last
packet, so once it is in, every row of that queue has landed and the tokens
left are summed then; only a workgroup with a row the CUs stored (past the
send buffer), a `-1` id or an inv entry not yet in waits for the senders'
flags. A row merged into its token's final row never lands: the rank that
merged it writes `INV_MERGED` into the token's slot at the owner. The other
calls (with BF16 rows, all of Kimi K3 and of other shapes) wait for the flags
and the completion packets.

Tile sizes, GEMM2 items, the layout and the combine are chosen per call from
this rank's token count and `max_tokens`; each choice is a separate build, and
ranks may run different builds in one call. A rank with fewer than 3/4 of
`max_tokens` takes the build of that many tokens: its experts get rows from
every rank, whatever it sends itself. The big path owns two windows (dispatch,
return), each with its own device communicator.

Why these choices (measured on MI355X):

- A signal atomic behind an SDMA copy costs the copy engine about 6 us; a 4-byte
  copy costs nothing at 16 rows or more a chunk. So dispatch chunks end with a
  ready word, and the first ones are small so that GEMM1 starts early. GEMM1
  reads a tile's rows a few us after their word.
- An expert's rows fill whole 128-row GEMM1 tiles and one partly filled tail.
  A tail runs only 32, 64 or 96 rows of MFMAs, and where many experts have at
  most 16 rows too many, those rows run inside the tile before them (V4.1
  Flash EP8 at T 1024: +2%, V4 Pro EP8 +3%).
- A workgroup claims its second GEMM1 tile under its first one, and the work
  lists hold one row tile's items after the other: else all row tiles complete
  at about the same time and GEMM2 starts late. With quantisation before the
  route lists and the first packets written ahead, this took 1.3-2.5% off the
  calls of 513 to 2048 tokens on all six layouts. There a call with every row
  already in place is no faster: HBM (the weights) sets the pace.
- A light rank that ran the build of its own few tokens held back the whole
  call: with the rule above, calls with uneven token counts and FP8 rows take
  13-27% less time.
- Return packets have one size, about 20 KB, where a copy engine reaches the
  link's rate; a progress word goes only between two of them, never first or
  last in a doorbell. They leave
  earlier than large chunks, so less of the return is left when GEMM2 ends. A
  run's remainder goes as a full packet that ends at its last row.
- Large calls on 4 ranks send the return over both SDMA engines of a link,
  which carry about 3% more than one: BF16 rows (twice the bytes) on V4.1
  Flash and MiniMax M3 from T 4096, FP8 rows on V4.1 Flash from T 8192. On 8
  ranks, and on V4 Pro EP4 with merged rows, the same traffic slows GEMM2 down
  by as much as it saves or more. A rank with over 1.25 times a peer's tokens
  returns that peer's rows on the first engine alone, behind its own dispatch
  to it: the dispatch holds such a call up, and the second engine would take
  link time from it (calls with uneven counts at T 8192 on 4 ranks: 7-12%
  less).
- From T 4096 the return keeps each link busy from its first put to its last
  landing: the bytes of the return, not their order, set its tail.
- Routed-only calls of up to 512 to 1280 tokens with FP8 rows (2048 on V4.1
  Flash EP8) and 256 to 639 with BF16 rows (`_G2_TAIL` in `op.py`; not on
  DeepSeek V4 EP4) end GEMM2 differently: its last three rounds of items claim the next one at their
  epilogue, and the last round runs its full row tiles first. With the shared
  expert, its tiles fill that tail instead, and the change made the call
  0.5-3.3% slower, so a shared-expert op runs GEMM2 without it.
- Merged rows ([Numerics](#numerics)) send fewer bytes. A GEMM2 item first
  stores every row to its place. An item that holds final rows then waits for
  the items that hold the rows merged into them (one completion bit for each
  sort tile and column block), stores the sums over the final rows, and only
  then counts toward its return chunk. An item takes its next ticket only
  after that wait, so no claimed ticket waits behind it.
- With FP8 rows a GEMM2 item with merged rows takes 5 to 7 us longer (of 33 to
  47 us), which the shorter return does not win back while all ranks pass alike
  many tokens. So a rank merges only if its busiest link carries much: the
  rows it returns to one other rank, behind its own dispatch to it, are at
  least 28 (V4.1 Flash), 36 (V4 Pro) or 30 (MiniMax M3) 64ths of the rows it
  passes on 4 ranks (even calls: 25, 25 and 27), and 18 (V4.1 Flash, Kimi K3)
  and 22 (MiniMax M3) on 8 (even calls: 16), or, on V4.1 Flash EP4, it passes as many
  rows as in an even call of 11500 tokens. The links of a rank that skewed
  routing makes hot carry equal shares, so it does not merge by this rule.
- A token's rows come from up to 6 ranks, and almost every token has one in
  some rank's last return packets, so a token rarely gets its rows sooner; the
  gain is the sums done while the rest lands. With FP8 rows the calls took
  0.2-2.5% less at T 1024-8192 on V4.1 Flash, 0-1.5% on V4 Pro and 0-1.9% on
  MiniMax M3, and about the same at T 513. With BF16 rows they took 1.6-3.1%
  less at T 513-8192 on V4.1 Flash EP8, 1.4-3.2% at T 1024-8192 on V4 Pro and
  MiniMax M3 EP8, and 1.1-3.2% at T 1024-8192 on V4.1 Flash and MiniMax M3 EP4.
- A copy that has landed says nothing certain about the last writes of the
  copies just ahead of it on its queue. So a progress word counts only the
  rows 8 packets a queue ahead of it and carries the call number's low two
  bits (a late word of the call before is not taken for this call's), and a
  run ends with 8 repeats of each queue's last packet before its completion
  packet, so that a completion packet covers every row of its queue too: the
  early sums finish at the completion packets, without the flags.

Small path: a third window. Each rank runs the kernel of its own `T`'s nearest
token bucket (1, 4, 8, ..., 256, and 512 at capacity 512, plus a few
per-layout buckets); a rank with `T = 0` runs bucket 1. The settings of each
(layout, capacity, bucket) are in `_vendor/small/config.py`.

## Limits and errors

- gfx950 only; 2 to 8 ranks in one node (one LSA domain; otherwise
  `RuntimeError`); at most 256 CUs.
- The constructor raises `ValueError` for an argument outside the ranges in
  [Constructor](#constructor), an unsupported explicit `small=` or
  `shared_inter=`, and ranks that disagree. It raises `RuntimeError` for a
  communicator with no SDMA queues (build mori with `BUILD_CCO_SDMA=ON` and
  set `MORI_ENABLE_SDMA=1`) or a small-path window that does not fit the VMM.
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
  rounding points. Token counts up to 8192, graphs captured after `warmup()`
  (which must build every kernel a call can choose), late ranks and uneven
  counts, hot routes, `-1` and repeated ids, empty ranks, merged rows, the
  CU-store fallback, two layers with `out=`, calls past one pass, 2 / 4 / 8
  ranks, all activations and both `comb_rows`, the small path (MiniMax M3,
  DeepSeek V4.1 Flash; EP8 and EP4; Kimi K3), small and big calls on one
  instance, MiniMax M3's shared expert (`shared_inter=`) on both paths with
  and without `shared_dense` against a torch-only dense shared expert (no
  aiter or Triton), Kimi K3's as a second output, Kimi K3's 896 experts with ranks at very different token
  counts, and what the constructor refuses.
- `test_mega_moe_shared.py`: `shared_inter=` on all six layouts, bit for bit
  against the routed-only op plus ATOM's dense shared expert
  (`routed.add_(shared)`), eager and in graphs, with uneven, empty and late
  ranks and the routed-only fallback; the big path (`m_max` 4096, the six
  layouts) from 1 token to `m_max`, with `shared_dense` at the split-K row
  counts. MiniMax M3's MXFP4 shared expert on both paths at EP8 and EP4, its
  weights and inputs scaled by a power of two per 32 values (sums whose K
  order changes their rounding): bit for bit where AITER's FP4 GEMMs
  accumulate K ascending; elsewhere bit for bit with the same chain on
  AITER's K-ascending FP4 kernel, and within 1e-3 of the values and 2^-5 of
  a row's largest value against ATOM's.
- `mm_soak.py` (needs aiter and Triton) drives a routed and a shared-expert
  MiniMax M3 instance as a serving framework does, with graphs, eager calls,
  prefill and late ranks:
  `torchrun --standalone --nproc_per_node 8 tests/python/cco/mm_soak.py`.

Benchmark: `mega_moe_bench.py`, under torchrun on one node. `--arms
"name:kw=value,...;name2:..."` gives one `MegaMoeOp` instance per arm, with
constructor keywords; `--check` checks every arm against the reference;
`--chain N` times N back-to-back layer calls in one graph, each layer with its
own weights; `--hint` passes `max_tokens`; `--aiter` adds aiter's `MegaMoEV2`
as an arm (aiter `408a2ebfd1` or later, which needs FlyDSL 0.6.0). `--net`
picks the shape (`m3`, `flash` for DeepSeek V4.1 Flash, `v4_pro`, `k3`, and a
few corner shapes); `--routing` is `uniform`, `zipf` or `hot`. A run prints
one `RESULT {json}` per (arm, token count) and a final table.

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

MI355X, one node, against aiter `MegaMoEV2` at commit `f1408f7483`
(2026-12-22) with the same weights and the same row type on both sides. aiter
picks its kernel per call: small-input up to 512 tokens a rank, large-input
above. A time is one layer: the slowest rank's median in a CUDA graph of 8
layers, each with its own weights; `max_tokens` is the largest T. Cold: a
1 GiB flush between layers. A speedup of +x% is aiter's time / mori's time - 1
(negative: mori is slower).

Decode (small path, `m_max` 512), BF16 rows on both sides, over T = 1 to 512
tokens a rank:

| Layout | Routed | Routed, cold | Fused shared expert | Fused, cold |
|---|---|---|---|---|
| DeepSeek V4.1 Flash EP8 | +3% to +12% | +4% to +13% | -1% to +9% | 0% to +13% |
| DeepSeek V4.1 Flash EP4 | 0% to +5% | 0% to +8% | -2% to +6% | +1% to +9% |
| DeepSeek V4 Pro EP8 | 0% to +9% | +1% to +8% | -1% to +11% | +1% to +9% |
| DeepSeek V4 Pro EP4 | -1% to +9% | 0% to +9% | -3% to +7% | -2% to +9% |
| MiniMax M3 EP8 | 0% to +17% | +1% to +15% | -3% to +16% | -2% to +17% |
| MiniMax M3 EP4 | 0% to +7% | -2% to +5% | -6% to +13% | -6% to +13% |
| Kimi K3 EP8 | -2% to +11% | +2% to +12% | -1% to +12% | - |

Per T, routed experts, warm:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 1 | +4% | +5% | +6% | +9% | +7% | +7% | +7% |
| 4 | +6% | +1% | +7% | +8% | +14% | +3% | +2% |
| 8 | +5% | 0% | +4% | +3% | +4% | 0% | +3% |
| 16 | +7% | +1% | +2% | +8% | +3% | +1% | +3% |
| 32 | +5% | +1% | +1% | +8% | +4% | +2% | +5% |
| 64 | +4% | +2% | +4% | +8% | +3% | +1% | +3% |
| 96 | +3% | +1% | +2% | +8% | +4% | +1% | 0% |
| 128 | +3% | +1% | +1% | +5% | +3% | +2% | -1% |
| 192 | +4% | 0% | +1% | +3% | +3% | +1% | -2% |
| 256 | +6% | 0% | 0% | +3% | +5% | +3% | 0% |
| 320 | +6% | 0% | +2% | +2% | 0% | +4% | +3% |
| 384 | +7% | +1% | +1% | 0% | +13% | +2% | -1% |
| 448 | +10% | +1% | +5% | 0% | +12% | +1% | +5% |
| 512 | +12% | 0% | +9% | -1% | +17% | +2% | +11% |

Prefill (big path, `m_max` 16384) with FP8 rows (`comb_rows="fp8"`). aiter's
time is the fastest of its instances built for 1024, 2048 and 16384 tokens up
to T 2048, and for 4096, 8192 and 16384 from T 4096:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -4% | -1% | +12% | +15% | +17% | +22% | +9% |
| 768 | 0% | +1% | +10% | +25% | +41% | +19% | +6% |
| 1024 | -4% | -1% | +5% | +19% | +17% | +14% | +7% |
| 2048 | +18% | +4% | +6% | +17% | +20% | +16% | +9% |
| 4096 | +10% | +17% | +8% | +23% | +27% | +28% | +13% |
| 8192 | +20% | +17% | +9% | +36% | +45% | +51% | +7% |
| 16384 | +15% | +17% | +7% | +47% | +60% | +90% | +4% |

With BF16 rows, aiter built as above (Kimi K3 up to 8192):

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -2% | +6% | +6% | +16% | +24% | +22% | +12% |
| 768 | +5% | +17% | +11% | +25% | +37% | +21% | +15% |
| 1024 | +7% | +23% | +8% | +18% | +21% | +24% | +10% |
| 2048 | +32% | +34% | +18% | +26% | +25% | +37% | +22% |
| 4096 | +28% | +66% | +16% | +55% | +35% | +69% | +19% |
| 8192 | +45% | +92% | +29% | +93% | +62% | +111% | +19% |
| 16384 | +41% | +89% | +26% | +112% | +82% | +111% | - |

In us, mori / aiter:

| Layout | FP8, T 513 | FP8, T 1024 | FP8, T 4096 | FP8, T 16384 | BF16, T 513 | BF16, T 1024 | BF16, T 4096 | BF16, T 16384 |
|---|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash EP8 | 270 / 261 | 347 / 333 | 892 / 983 | 3177 / 3638 | 286 / 281 | 378 / 405 | 987 / 1262 | 3575 / 5057 |
| DeepSeek V4.1 Flash EP4 | 398 / 395 | 473 / 470 | 968 / 1132 | 3473 / 4051 | 415 / 441 | 491 / 602 | 1089 / 1810 | 3820 / 7238 |
| DeepSeek V4 Pro EP8 | 416 / 465 | 552 / 583 | 1519 / 1640 | 5575 / 5988 | 442 / 470 | 581 / 625 | 1629 / 1893 | 6031 / 7588 |
| DeepSeek V4 Pro EP4 | 661 / 759 | 743 / 887 | 1668 / 2054 | 5681 / 8352 | 664 / 773 | 784 / 924 | 1791 / 2776 | 6424 / 13606 |
| MiniMax M3 EP8 | 256 / 300 | 319 / 373 | 859 / 1087 | 3061 / 4892 | 267 / 332 | 340 / 410 | 934 / 1265 | 3328 / 6054 |
| MiniMax M3 EP4 | 279 / 339 | 365 / 416 | 914 / 1174 | 3123 / 5947 | 316 / 386 | 409 / 506 | 1030 / 1740 | 3646 / 7691 |
| Kimi K3 EP8 | 521 / 568 | 770 / 820 | 2109 / 2379 | 8465 / 8803 | 556 / 621 | 814 / 891 | 2281 / 2721 | - |

Ranks with different token counts: on 8 ranks 700 / 600 / 520 / 640 / 700 /
300 / 0 / 513, 2048 / 1024 / 1024 / 512 / 2048 / 256 / 0 / 1500 and 8192 /
4096 / 4096 / 2048 / 8192 / 1024 / 0 / 6000 tokens; on 4 ranks 700 / 600 /
300 / 0, 2048 / 1024 / 512 / 0 and 8192 / 4096 / 2048 / 0:

| Layout | FP8 rows | BF16 rows |
|---|---|---|
| DeepSeek V4.1 Flash EP8 | -2% / +13% / +39% | +4% / +25% / +53% |
| DeepSeek V4.1 Flash EP4 | +1% / +11% / +18% | +10% / +53% / +78% |
| DeepSeek V4 Pro EP8 | +12% / +3% / +9% | +11% / +18% / +47% |
| DeepSeek V4 Pro EP4 | +10% / +13% / +44% | +12% / +40% / +70% |
| MiniMax M3 EP8 | +25% / +13% / +47% | +32% / +18% / +71% |
| MiniMax M3 EP4 | +19% / +29% / +39% | +23% / +41% / +44% |
| Kimi K3 EP8 | +7% / +8% / 0% | +20% / +32% / +25% |

Skewed routing (`--routing zipf`: the busiest rank gets about twice the rows
of an average one):

FP8 rows:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -9% | +5% | +3% | +6% | +32% | +18% | +7% |
| 1024 | -4% | +4% | +2% | +22% | +38% | +27% | +13% |
| 2048 | +5% | +21% | +1% | +51% | +40% | +61% | +12% |
| 4096 | -1% | +2% | +4% | +65% | +47% | +69% | +12% |
| 8192 | +1% | +1% | -3% | +63% | +54% | +56% | +9% |
| 16384 | -8% | +5% | -3% | +76% | +62% | +72% | +9% |

BF16 rows:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -6% | +9% | +2% | +7% | +39% | +27% | +7% |
| 1024 | +12% | +29% | +8% | +52% | +55% | +50% | +15% |
| 2048 | +21% | +50% | +10% | +99% | +71% | +99% | +18% |
| 4096 | +22% | +43% | +19% | +117% | +80% | +105% | +18% |
| 8192 | +20% | +53% | 0% | +121% | +92% | +102% | +16% |
| 16384 | +22% | +59% | +13% | +133% | +44% | +104% | - |

With the fused shared expert (`shared_inter` 2304 on DeepSeek V4.1 Flash,
3072 on DeepSeek V4 Pro and MiniMax M3), BF16 rows, warm, decode (small path,
`m_max` 512) up to T 512 and prefill (big path, `m_max` 16384) from T 513.
The fused op is called with `shared_dense=` set to ATOM's dense shared expert,
as in the example under "Shared expert": where aiter's dense GEMM kernels for
a rank's rows are not ones the fused tiles reproduce bit for bit, and at
`SH_DENSE_TOKENS`, it runs the routed experts alone and adds the dense result
(the big path writes it first, as it does on 8 ranks from `_SH_DENSE_FROM`
tokens a rank: V4.1 Flash 6144, V4 Pro and MiniMax M3 8192). MiniMax M3's
MXFP4 shared expert fuses at every other T.
Routed + dense is the routed-only op, then ATOM's dense shared expert and
`routed + shared` (for the MXFP4 checkpoint on gfx950: AITER's per_1x32 FP4
quant and `gemm_a4w4`). Kimi K3's op returns both outputs; its dense shared
expert is ATOM's BF16 chain on the full hidden states. (Below 4096 rows ATOM
can merge that chain's first GEMM with the router gate and the latent
down-projection, which then costs less than the chain timed here.) The fused
op's speedup over routed + dense, the lower of the two build orders:

| T | DeepSeek V4.1 Flash EP8 | DeepSeek V4.1 Flash EP4 | DeepSeek V4 Pro EP8 | DeepSeek V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | MiniMax M3 MXFP4 EP8 | MiniMax M3 MXFP4 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0% | +1% | -1% | -4% | 0% | 0% | +22% | +20% | +2% |
| 8 | +6% | +7% | +5% | 0% | +4% | +5% | +28% | +20% | +3% |
| 16 | +1% | +5% | +5% | +4% | +3% | +3% | +25% | +17% | +1% |
| 32 | +7% | +1% | +5% | +3% | +8% | +7% | +27% | +16% | +3% |
| 64 | +8% | +3% | +4% | +4% | +8% | +8% | +26% | +15% | 0% |
| 96 | 0% | 0% | +10% | +3% | +13% | +6% | +26% | +13% | -2% |
| 128 | 0% | 0% | +9% | +3% | +17% | +6% | +25% | +14% | -2% |
| 192 | +6% | +3% | +10% | +5% | +11% | +11% | +18% | +15% | 0% |
| 256 | +9% | +4% | +9% | +5% | +14% | +10% | +17% | +13% | 0% |
| 320 | +7% | +4% | +7% | +3% | +12% | +13% | +16% | +14% | +1% |
| 384 | +7% | +5% | +7% | +4% | +8% | +10% | +14% | +14% | +7% |
| 448 | +7% | +4% | +5% | +4% | +10% | +12% | +11% | +9% | +4% |
| 512 | +7% | +6% | +5% | +3% | +9% | +11% | +12% | +10% | +4% |
| 513 | +5% | 0% | +5% | +3% | +15% | +11% | +17% | +15% | +16% |
| 768 | +10% | +3% | +3% | +5% | +4% | +14% | +7% | +15% | +14% |
| 1024 | +4% | +9% | +2% | +7% | +5% | +13% | +13% | +20% | +6% |
| 2048 | +3% | +9% | 0% | +8% | +4% | +10% | +5% | +11% | +1% |
| 4096 | +1% | +6% | 0% | +2% | +2% | +8% | +3% | +11% | 0% |
| 8192 | 0% | +4% | 0% | +1% | 0% | +3% | 0% | +2% | -1% |
| 16384 | 0% | +3% | 0% | +1% | 0% | +5% | 0% | +4% | -2% |

and over aiter's fastest (aiter-first order; Kimi K3 at 16384: aiter's kernel
does not build): its MegaMoE layer plus the same
dense shared expert, or its own fused shared expert (`forward(shared_in=)`,
marked i), which aiter computes in its kernels for DeepSeek V4.1 Flash and V4
Pro at every T and for MiniMax M3 FP8 on its small-input route (up to 512
tokens a rank), not for the MXFP4 shared expert. aiter is built for 512 and
1024 tokens at decode and for 16384 at prefill:

| T | DeepSeek V4.1 Flash EP8 | DeepSeek V4.1 Flash EP4 | DeepSeek V4 Pro EP8 | DeepSeek V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | MiniMax M3 MXFP4 EP8 | MiniMax M3 MXFP4 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | -1% i | -2% i | -1% i | -1% i | +5% i | +3% | +27% | +25% | +7% |
| 8 | +4% i | +4% i | +4% i | -2% i | -1% i | 0% i | +31% | +20% | +6% |
| 16 | +5% i | +6% i | +6% i | +7% i | +6% | 0% i | +24% | +19% | +6% |
| 32 | +9% i | +3% i | +1% i | +6% i | 0% i | +1% i | +30% | +17% | +10% |
| 64 | +7% i | +4% i | +3% i | +6% i | -3% i | +1% i | +29% | +17% | +5% |
| 96 | -1% i | 0% i | +10% i | +6% i | +10% i | +1% i | +29% | +14% | -1% |
| 128 | +3% i | 0% i | +5% i | +4% i | +16% i | 0% i | +27% | +16% | -1% |
| 192 | +9% i | +4% i | +5% i | +4% i | +15% | +13% | +22% | +17% | 0% |
| 256 | +9% i | +4% i | +5% i | +2% i | +6% i | -2% i | +23% | +17% | +2% |
| 320 | 0% i | +3% i | +5% i | +1% i | -2% i | -3% i | +17% | +18% | +5% |
| 384 | 0% i | +3% i | +3% i | +1% i | +16% i | -6% i | +28% | +16% | +7% |
| 448 | +3% i | +1% i | +7% i | -1% i | +16% i | -3% i | +23% | +10% | +7% |
| 512 | +1% i | 0% i | +11% i | -3% i | +16% i | -3% i | +26% | +12% | +12% |
| 513 | +4% i | +5% | +11% | +17% | +36% | +34% | +40% | +39% | +26% |
| 768 | +12% i | +17% | +11% i | +26% i | +35% | +35% | +40% | +37% | +26% |
| 1024 | +11% i | +29% | +6% i | +22% i | +22% | +35% | +31% | +43% | +12% |
| 2048 | +30% | +42% i | +15% | +31% | +24% | +43% | +27% | +45% | +20% |
| 4096 | +22% i | +65% i | +13% | +48% | +31% | +65% | +39% | +68% | +14% |
| 8192 | +36% i | +84% i | +23% | +78% | +47% | +96% | +53% | +100% | +14% |
| 16384 | +35% i | +78% i | +21% | +86% | +63% | +95% | +68% | +99% | - |

In us, fused / routed + dense / aiter:

| Layout | T 64 | T 512 | T 1024 | T 4096 | T 16384 |
|---|---|---|---|---|---|
| DeepSeek V4.1 Flash EP8 | 173 / 187 / 185 | 287 / 308 / 289 | 431 / 446 / 479 | 1151 / 1160 / 1400 | 4098 / 4081 / 5523 |
| DeepSeek V4.1 Flash EP4 | 310 / 319 / 321 | 462 / 488 / 461 | 515 / 558 / 662 | 1187 / 1260 / 1957 | 4265 / 4380 / 7579 |
| DeepSeek V4 Pro EP8 | 316 / 329 / 325 | 481 / 508 / 534 | 671 / 687 / 709 | 1945 / 1938 / 2199 | 7142 / 7136 / 8661 |
| DeepSeek V4 Pro EP4 | 545 / 567 / 577 | 761 / 786 / 738 | 824 / 878 / 1006 | 2055 / 2086 / 3040 | 7418 / 7459 / 13824 |
| MiniMax M3 EP8 | 119 / 128 / 116 | 290 / 316 / 337 | 408 / 428 / 498 | 1178 / 1202 / 1542 | 4285 / 4283 / 6988 |
| MiniMax M3 EP4 | 185 / 199 / 186 | 343 / 381 / 334 | 438 / 495 / 593 | 1216 / 1318 / 2009 | 4432 / 4650 / 8629 |
| MiniMax M3 MXFP4 EP8 | 107 / 136 / 139 | 270 / 302 / 341 | 379 / 428 / 494 | 1085 / 1116 / 1513 | 3988 / 3995 / 6692 |
| MiniMax M3 MXFP4 EP4 | 178 / 205 / 208 | 332 / 367 / 373 | 413 / 498 / 591 | 1130 / 1252 / 1897 | 4150 / 4317 / 8261 |
| Kimi K3 EP8 | 394 / 395 / 412 | 705 / 733 / 792 | 1021 / 1078 / 1144 | 3083 / 3073 / 3517 | 12383 / 12188 / - |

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
| `shared_big.py` | the big path's shared expert phase (MXFP8 and MXFP4 tiles) |
| `_vendor/` | aiter helpers of the big path (buffer ops, GEMM1 tile, activation and quant) |
| `internode/` | `MegaMoeInternodeOp` (`op.py`), the D runtime (`small.py`), the rail legs (`link.py`, `rail.py`, `post.py`, `wire.py`, `legs.py`), D's shared expert (`shared.py`), k3's (`shared_bf16.py`) |
| `_vendor/small_node/` | aiter's small-input kernel with the internode relay and return patches, per-network settings |
| `_vendor/small/` | aiter's small-input kernel (`kernel.py`), the fused shared expert (`shared_expert.py`), per-layout settings (`config.py`) |
