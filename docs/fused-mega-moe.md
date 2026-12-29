# Dispatch + MoE + combine

`MegaMoeOp` (`mori.ops.mega_moe`) runs an expert-parallel MoE layer in one
kernel launch: dispatch, GEMM1 + gated activation, GEMM2 and combine. Each
rank passes its tokens `x [T, H]` and their top-k routing, and gets back
`[T, H]` in bf16: for each token, the top-k weighted sum of its experts'
outputs. A call runs on one of two paths:

- the **big path** (prefill and large calls), where the SDMA copy engines move
  the tokens to the experts' ranks and the expert rows back while the GEMMs
  run; any layer shape within the limits of section 3;
- the **small path** (decode, up to 1024 tokens a rank), aiter's MegaMoE
  small-input kernel with per-layout settings, for MiniMax M3, DeepSeek V4.1
  Flash and DeepSeek V4 Pro at EP8 and EP4 and Kimi K3 at EP8.

Both paths can also compute the layer's shared expert in the same launch.

Unlike the GEMM + collective operators, this one quantises its own activations
(a8w4: MX fp8 activations, MX fp4 weights). It takes a token count per call
that can differ per rank and needs no padding.

## Table of Contents

- [Quick Reference](#quick-reference)
- [1. What it computes](#1-what-it-computes)
- [2. Requirements](#2-requirements)
- [3. Constructor](#3-constructor)
- [4. Weights](#4-weights)
- [5. Calling the operator](#5-calling-the-operator)
- [6. Shared expert](#6-shared-expert)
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

# rank, world and uid (a mori.cco.UniqueId) as in the guide; DeepSeek V4.1 Flash
size = dict(experts=384, topk=6, hidden=5120, inter=2304, m_max=8192)
vmm = MegaMoeOp.vmm_bytes_for(world, **size)          # + what other cco operators need
with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
    layers = [preshuffle_weights(w1, w1_scale, w2, w2_scale)     # this rank's experts, per layer
              for w1, w1_scale, w2, w2_scale in moe_layers]
    with MegaMoeOp(comm, **size, swiglu_limit=10.0) as op:
        op.self_test()                                # collective; raises if no bytes move
        op.warmup(expert_weights=layers[0])           # collective; compiles every kernel variant

        # in the MoE layer, on every rank, for every layer, in the same order
        out = op(x, topk_weights * routed_scaling_factor, topk_ids,
                 expert_weights=layers[i], max_tokens=max_t)    # max_t: the largest T of any rank
```

| What | Import |
|---|---|
| the operator | `from mori.ops.mega_moe import MegaMoeOp` |
| the experts' weights | `from mori.ops.mega_moe import MegaMoeWeights, preshuffle_weights` |
| the shared expert's weights | `from mori.ops.mega_moe import MegaMoeSharedWeights, preshuffle_shared_weights` |

## 1. What it computes

For each token `t` of this rank:

    out[t] = sum_k  w[t, k] * W2[e] @ act(W1[e] @ x[t]),   e = topk_ids[t, k]

`W1[e]` is `[2*I, H]` with rows `[gate | up]`, `W2[e]` is `[H, I]`. With
`swiglu_limit = L` the inputs are clamped first, `g = min(gate, L)` and
`u = clamp(up, -L, L)`.

| `act` | Value |
|---|---|
| `"silu"` | `silu(g) * u` |
| `"swigluoai"` | `g * sigmoid(swiglu_alpha * g) * (u + 1)` |
| `"situv2"` | `b * tanh(g / b) * sigmoid(g) * lb * tanh(u / lb)`, unclamped, with `b = situ_beta`, `lb = situ_linear_beta` |

The layer rounds in three places, as aiter's `MegaMoEV2` with `quant="a8w4"`:

- the input token, to 1x32 MX fp8 (e4m3, e8m0 scales), before dispatch;
- the activation output, to 1x32 MX fp8;
- each expert's weighted output, before it returns: bf16 by default, or 1x32
  MX fp8 with `comb_rows="fp8"`. In large calls a token's rows from the
  experts of one other rank (up to three) can return as one row, their f32 sum
  rounded once more.

The combine sums each token's rows in fp32, in top-k slot order, and writes
bf16.

## 2. Requirements

- MORI with its FlyDSL extra. `MegaMoeOp` and `MegaMoeInternodeOp` are in the
  wheels after 1.2.5: `pip install --pre 'amd-mori-nightly[flydsl]'`, or
  `pip install 'amd_mori[flydsl]'` for a release.
- gfx950 (MI355X), FlyDSL 0.5 or later (tested with 0.5.5 and 0.6.0), and SDMA,
  as for every
  [fused operator](MORI-CCO-FUSED-OPS-GUIDE.md#what-every-operator-has-in-common).
  The constructor refuses a communicator with no SDMA queues.
- 2 to 8 ranks in one node (one LSA domain). Over two nodes of 8 MI355X:
  `MegaMoeInternodeOp`, in the operator's
  [README](https://github.com/ROCm/mori/blob/main/python/mori/ops/mega_moe/README.md).
- The small path also needs 256 CUs and uncached cco windows (the default on a
  HIP runtime that honours uncached VMM, 7.14 or later, unless
  `CCO_UNCACHED_WINDOW=0`).
- The op does not need aiter, and has no environment switches.

## 3. Constructor

```python
MegaMoeOp(comm, *, experts, topk, hidden, inter, m_max,
          expert_weights=None, act="silu", swiglu_limit=None,
          swiglu_alpha=1.702, situ_beta=None, situ_linear_beta=None,
          comb_rows="bf16", shared_inter=0, shared_hidden=0,
          small=None, send_slack=4.0)
```

| Argument | Meaning |
|---|---|
| `experts`, `topk` | expert count over all ranks (a multiple of the world size, at most 128 a rank) and top-k (1 to 16) |
| `hidden`, `inter` | `H`, a multiple of 512 up to 7168 (8192 with `m_max` up to 1024), and `I`, a multiple of 256 up to 8192; a rank's W1 of `experts / P * I * H` bytes under 2 GiB |
| `m_max` | the largest token count per rank and call, a power of two up to 32768. The windows are sized for it |
| `expert_weights` | this rank's experts as a `MegaMoeWeights`; `None`: every call passes its layer's |
| `act`, `swiglu_limit`, `swiglu_alpha`, `situ_beta`, `situ_linear_beta` | the activation (section 1), compiled into the kernels. `"swigluoai"` needs a `swiglu_limit`; `"situv2"` needs both betas and takes no limit |
| `comb_rows` | the format of the expert rows on the way back: `"bf16"`, or `"fp8"`, half the bytes. On the small path only DeepSeek V4 sends fp8 rows, from a rank that receives many |
| `shared_inter`, `shared_hidden` | compute the layer's shared expert too (section 6) |
| `small` | the small path's capacity, in tokens a rank; its window takes 19 to 151 MiB. `None`: what the layout's calls need, for a layout of section 7 with its `act` and `swiglu_limit`; `0`: off; `256` / `512` / `1024`: that many, `ValueError` where it is not supported |
| `send_slack` | big path: the return send buffer holds this many times the rows of a pass, as far as 32-bit offsets allow (fp8 rows at the largest passes: 1.1 to 2 times on 4 ranks, 3.1 for V4.1 Flash on 8), and at least 512 KB. Rows past it take a slower path |

Every rank passes the same arguments. Ranks that differ in `m_max`, `small`,
`comb_rows`, `send_slack` or the shared expert get a `ValueError` on every rank;
a rank whose own arguments are refused raises alone, and the others wait.

`MegaMoeOp.vmm_bytes_for(world, *, experts, topk, hidden, m_max, inter=None,
comb_rows="bf16", shared_inter=0, shared_hidden=0, small=None, send_slack=4.0)`
is the `per_rank_vmm` one instance needs. Pass what the constructor gets
(without `inter` it is an upper bound) and add the needs of every other operator
on the communicator.

The op creates two device communicators that ask for two SDMA queues per peer.
A communicator's queue count is fixed by the first device communicator that
asks for queues, so create an operator that needs more queues before this one.

## 4. Weights

`preshuffle_weights(w1, w1_scale, w2, w2_scale, *, shared=None)` takes one
layer's experts of this rank: `w1 [E/P, 2*I, H/2]` and `w2 [E/P, H, I/2]` in MX
fp4 (two values per byte, lower K in the low nibble) and their e8m0 scales, one
per 32 values along K. It returns a `MegaMoeWeights`, the only type the op
accepts. Run it once, at load time. `MegaMoeWeights.from_aiter(...)` wraps
weights already shuffled for aiter's MegaMoE.

`preshuffle_shared_weights(ws1, ws1_scale, ws2, ws2_scale)` takes the shared
expert's checkpoint weights and returns a `MegaMoeSharedWeights` for `shared=`:

| Weights | `ws1`, `ws2` | Scales |
|---|---|---|
| MXFP8 | E4M3 `[2*I, H]`, `[H, I]` | e8m0, 1x32 groups or 32x32 / 128x128 blocks |
| MXFP4 | E2M1 `[2*I, H/2]`, `[H, I/2]` | e8m0, 1x32 groups |
| BF16 | `[2*I, H]`, `[H, I]` | `None` |

`MegaMoeSharedWeights.from_preshuffled(...)` wraps MXFP8 / MXFP4 weights
already in aiter's (16, 16) preshuffle. A routed-only op ignores `shared`.

Ids are physical expert slots: rank `r` owns experts `[r*E/P, (r+1)*E/P)`, and
its `MegaMoeWeights` hold exactly those, in order. With EPLB or redundant
experts, the caller maps logical ids to physical slots before the call, and
`experts` is the physical count.

## 5. Calling the operator

```python
op(x, topk_weights, topk_ids, *, expert_weights=None, max_tokens=None, out=None,
   shared_dense=None, shared_x=None, shared_out=None, stream=None)
```

`x` is bf16 `[T, H]`, `topk_weights` fp32 `[T, topk]` and `topk_ids` int32
`[T, topk]` (global expert ids), `0 <= T <= m_max`, all contiguous and on the
op's device, which must be the current device. The result is bf16 `[T, H]`.

- `expert_weights`: this call's layer. One instance serves every MoE layer of a
  shape. Every rank passes the same layer; a mismatch is not detected and gives
  wrong output.
- `max_tokens`: the largest `T` any rank passes in this call, the same on every
  rank (a rank passing another value hangs the call). It picks the path, the
  number of passes and the kernel. `None` stands for `m_max`: a decode call of
  an instance with a large `m_max` then runs on the big path. With `m_max` up to
  512 every call takes the small path; above, the big path takes over where it
  is faster, from 369 to 769 tokens by layout.
- `out`: a caller-owned bf16 `[T, H]` to write, not `x`. Without it the result
  aliases the operator's buffer, and the next call overwrites it.
- `shared_dense`, `shared_x`, `shared_out`: section 6.
- `stream`: where to issue; default: the current stream.
- `topk_ids == -1` is no expert: the slot adds nothing, and a token of only
  `-1` gets zeros. Ids `>= experts` are undefined. The other ids of a token are
  distinct, as a top-k's are. Only the big path takes repeated ones: the small
  path has room for one row a token and expert. There is no
  `routed_scaling_factor`: fold it into `topk_weights`.

Rules:

- Every rank calls the op the same number of times, in the same order. A rank
  with no tokens calls with `T = 0`. `T` may differ per rank and between calls.
- Calls must not overlap: not two calls of one instance, and not calls of two
  instances on different streams (each call is a persistent grid that waits
  for the peers' grids). Two-batch overlap of two layers is not possible.
- A failure is fatal for the communicator. The kernel waits for its peers
  without a time limit: if one rank raises before its launch (a refused input,
  an OOM) or dies, the other ranks wait in the kernel for good.

Other methods:

- `warmup(*, expert_weights=None)`: a collective that compiles every kernel
  variant the instance can launch, with calls that route nothing. Call it at
  load time: after it, any token count and any `out` can be captured in a CUDA
  graph. An op that serves MXFP8 and MXFP4 shared weights warms up with each.
- `self_test()`: a collective that puts 64 bytes to every peer with SDMA and
  raises if they do not arrive.
- `stats(reset=True)`: big-path counters since the last reset. `p2p_rows`:
  expert rows that went past the return send buffer (nothing is lost; a large
  count means `send_slack` is small for the routing). `misplaced_rows`: 0
  unless the op has a bug.
- `close()` and `with`: release the windows. Synchronise first.

## 6. Shared expert

**In the launch.** `shared_inter=inter` computes the shared expert with the
routed experts and returns `bf16(f32(routed) + f32(shared))`, both rounded to
bf16 first: the framework's `routed.add_(shared)`. The weights come in
`expert_weights.shared`. One instance serves prefill and decode:

```python
size = dict(experts=384, topk=6, hidden=7168, inter=3072, m_max=16384, shared_inter=3072)    # DeepSeek V4 Pro
op = MegaMoeOp(comm, **size, swiglu_limit=10.0)
w = [preshuffle_weights(*routed[i], shared=preshuffle_shared_weights(*shared[i])) for i in range(n_layers)]
y = op(x, topk_weights, topk_ids, expert_weights=w[i], max_tokens=max_t, shared_dense=shared_mlp[i])
```

`shared_dense` is the layer's dense shared expert as the framework runs it, a
callable `x -> bf16 [T, H]` called on `stream` (inside a graph capture too, not
at `T = 0`). A rank uses it, instead of fusing its rows, at token counts where
AITER's tuned dense GEMMs accumulate K in an order the fused tiles do not
reproduce, or where they are faster. Without it the rank fuses at every token
count: the output is as accurate, but not bit for bit the dense path's at those
counts, and the op warns once.

The fused result is bit for bit the dense path's at every other token count. On
the small path that needs aiter to be importable (the op then follows AITER's K
split). MiniMax M3's MXFP4 shared expert accumulates K ascending at every token
count, as AITER's FP4 GEMMs do up to 640 tokens a rank; above that up to 6 in
100000 values differ.

**As a second output (Kimi K3).** The shared expert takes the full hidden states
and is added after the routed sum's norm and up-projection. An op with
`shared_inter=6144, shared_hidden=7168` and BF16 weights takes them as
`shared_x=` (bf16 `[T, 7168]`) and returns `(routed, shared)`, `shared` in
`shared_out` if given, else in a buffer the next call overwrites. It takes no
`shared_dense=`.

**In the model.** On a routed-only op, `shared_dense=` adds its rows after the
call, or the model adds them itself. A shared expert on a side stream does not
overlap the call: the grid fills every CU.

## 7. Shapes and limits

These layouts have the small path, the fused shared expert and a big path tuned
for them. Every other shape runs on the big path only, decode included; there an
explicit `small=` or `shared_inter=` raises `ValueError`.

| Model | EP | `experts`, `topk`, `hidden`, `inter` | `act`, `swiglu_limit` | Shared expert's weights | Tokens a rank per pass, bf16 / fp8 rows |
|---|---|---|---|---|---|
| MiniMax M3 | 8 | 128, 4, 6144, 3072 | `"swigluoai"`, 7.0 | MXFP8 or MXFP4, 1x32 scales | 16384 / 16384 |
| MiniMax M3 | 4 | 128, 4, 6144, 3072 | `"swigluoai"`, 7.0 | MXFP8 or MXFP4, 1x32 scales | 16384 / 32768 |
| DeepSeek V4.1 Flash | 8 | 384, 6, 5120, 2304 | `"silu"`, 10.0 | MXFP8, 32x32 blocks | 8192 / 16384 |
| DeepSeek V4.1 Flash | 4 | 384, 6, 5120, 2304 | `"silu"`, 10.0 | MXFP8, 32x32 blocks | 8192 / 32768 |
| DeepSeek V4 Pro | 8 | 384, 6, 7168, 3072 | `"silu"`, 10.0 | MXFP8, 128x128 blocks | 8192 / 8192 |
| DeepSeek V4 Pro | 4 | 384, 6, 7168, 3072 | `"silu"`, 10.0 | MXFP8, 128x128 blocks | 8192 / 16384 |
| Kimi K3, routed experts | 8 | 896, 16, 3584, 3072 | `"situv2"` (betas 4 and 25) | BF16, a second output | 4096 / 4096 |

- A call above one pass runs as `n = ceil(max_tokens / pass)` passes of
  `ceil(max_tokens / n)` rows (`m_max` without `max_tokens`).
- Kimi K3: pass `x` after `routed_expert_down_proj` and apply the norm and the
  up-projection to the result. EP8 only: at EP4 a rank would own 224 experts.

## 8. Integrating into a serving framework

The op replaces the routed half of a model's MoE layer, and the shared expert
with `shared_inter=`. The router and the routed scaling factor stay in the
model.

- **Idle ranks.** An idle DP rank still calls every MoE layer, with `T = 0`: a
  rank that skips a layer hangs every rank.
- **`m_max`** is the per-rank share of the largest prefill chunk, rounded up
  to a power of two. The same instance serves decode.
- **`max_tokens`**, on every call: without it a decode call runs on the big
  path. With DP attention it is the maximum of the per-rank token counts the
  framework already gathers; in a CUDA graph, the graph's padded batch size.
- **Rows.** Each rank gets back the output of the rows it passes. With TP
  attention, pass each rank a disjoint share of the tokens and gather the
  outputs.
- **CUDA graphs.** Capture after `warmup()`. A captured call keeps its token
  count and its path: pad each rank to the graph's batch size and give the
  padded rows `topk_ids = -1` (they route nothing and come back as zeros).
- **Environment.** `MORI_ENABLE_SDMA=1` is required. If the process closes an
  op or a communicator and keeps running (for example, a profiling instance
  created before the serving one), set `MORI_FLUSH_L2_ON_UNCACHED_FREE=1` (see
  the [CCO guide](MORI-CCO-GUIDE.md)).

**Coming from aiter's `MegaMoEV2`.**

| aiter `MegaMoEV2` | `MegaMoeOp` |
|---|---|
| weights shuffled for aiter | `MegaMoeWeights.from_aiter(w1, w1_scale, w2, w2_scale)` |
| `forward(x, wts, topk_ids, max_tokens=)` | `op(x, wts, topk_ids, max_tokens=)`, with the same meaning of `max_tokens` |
| `forward(shared_in=)` | `shared_inter=inter`, or `shared_dense=` |
| `combine_wire="bf16"` / the fp8 return | `comb_rows="bf16"` (the default) / `comb_rows="fp8"` |

## 9. Testing

```bash
export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
pytest tests/python/cco/test_mega_moe_small_layout.py   # CPU only
pytest tests/python/cco/test_mega_moe_op.py             # 8, 4 and 2 GPUs
```

`test_mega_moe_op.py` checks both paths and the fused shared expert against a
torch reference that emulates the rounding points.
`tests/python/cco/mega_moe_bench.py` is the benchmark; the README has its
commands and results.

## Further reading

- [What every operator has in common](MORI-CCO-FUSED-OPS-GUIDE.md#what-every-operator-has-in-common)
- The operator's [README](https://github.com/ROCm/mori/blob/main/python/mori/ops/mega_moe/README.md):
  how it works, how a layout is tuned, performance.
- [CCO device API](cco-device-api.md) for the SDMA puts and signals.
