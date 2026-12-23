# Dispatch + MoE + combine

`MegaMoeOp` (`mori.ops.mega_moe`) runs an expert-parallel MoE layer in one
kernel launch: dispatch, GEMM1 + gated activation, GEMM2 and combine. Each
rank passes its tokens `x [T, H]` and their top-k routing, and gets back
`[T, H]` in bf16: for each token, the top-k weighted sum of its experts'
outputs. A call runs on one of two paths:

- the **big path** (prefill and large calls), where the SDMA copy engines move
  the tokens to the experts' ranks and the expert rows back, GEMM1 starts on
  rows that have landed, GEMM2 on row tiles that GEMM1 has finished, and the
  return puts leave while GEMM2 still runs;
- the **small path** (decode, up to 256 or 512 tokens a rank), aiter's
  MegaMoE small-input kernel with per-layout settings, for MiniMax M3,
  DeepSeek V4.1 Flash and DeepSeek V4 Pro at EP8 and EP4 and Kimi K3 at EP8.
  Both paths can also compute the layer's shared expert in the same launch.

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

# rank, world and uid (a mori.cco.UniqueId) as in the guide; DeepSeek V4.1 Flash
shape = dict(experts=384, topk=6, hidden=5120, m_max=8192)
vmm = MegaMoeOp.vmm_bytes_for(world, **shape, small=512)
with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
    w = preshuffle_weights(w1_fp4, w1_scale, w2_fp4, w2_scale)  # this rank's experts, MegaMoeWeights
    with MegaMoeOp(comm, **shape, inter=2304, swiglu_limit=10.0, small=512) as op:
        op.self_test()                       # collective; raises if no bytes move
        op.warmup(expert_weights=w)          # collective; compiles every kernel variant
        out = op(x, topk_weights, topk_ids, expert_weights=w,
                 max_tokens=max_t)           # [T, 5120] bf16; max_t <= 512 takes the small path
```

| What | Import |
|---|---|
| the operator | `from mori.ops.mega_moe import MegaMoeOp` |
| the weight layout | `from mori.ops.mega_moe import MegaMoeWeights, preshuffle_weights` |
| the shared expert's weights | `from mori.ops.mega_moe import MegaMoeSharedWeights, preshuffle_shared_weights` |

## 1. What it computes

For each token `t` of this rank:

    out[t] = sum_k  w[t, k] * W2[e] @ act(W1[e] @ x[t]),   e = topk_ids[t, k]

`W1[e]` is `[2*I, H]` with rows `[gate | up]`. `W2[e]` is `[H, I]`. With
`swiglu_limit = L > 0` the inputs are clamped first, `g = min(gate, L)` and
`u = clamp(up, -L, L)`. `act="silu"` gives `silu(g) * u`;
`act="swigluoai"` gives `g * sigmoid(alpha * g) * (u + 1)`; `act="situv2"`
gives `b * tanh(g / b) * sigmoid(g) * lb * tanh(u / lb)`, unclamped.

The layer rounds in three places, as aiter's `MegaMoEV2` with `quant="a8w4"`:

- the input token, to 1x32 MX fp8 (e4m3, e8m0 scales), before dispatch;
- the activation output, to 1x32 MX fp8;
- each expert's weighted output, before the return: bf16 by default
  (`bf16(f32(row) * f32(weight))`, aiter's `combine_wire="bf16"`), or 1x32
  MX fp8 with `comb_rows="fp8"`. On DeepSeek V4, MiniMax M3 and Kimi K3, a
  token's rows from the experts of one other rank (up to three) return as one
  row, their f32 sum rounded once more: with BF16 rows in big-path calls from
  513 to 704 tokens a rank on (by layout), with fp8 rows, on 4 ranks and on V4.1
  Flash, MiniMax M3 and Kimi K3 at 8, from a rank whose busiest link carries
  well more than an even share.

On the big path, `act="silu"` computes `silu(g)` as `g * v_rcp_f32(1 + exp2(-g log2 e))`
(1 ulp) instead of an IEEE division, so some fp8 roundings differ from aiter's.

The combine sums each token's rows in fp32, in top-k slot order, and writes
bf16. With `shared_inter=` the output is `bf16(f32(routed) + f32(shared))`,
routed and shared each rounded to bf16 first.

## 2. How it works

Big path: one grid runs every phase, one 512-thread workgroup per CU, with
workgroup 0 as the comm workgroup.

1. Every workgroup counts and places its tokens per destination rank, then
   quantises them into a send buffer grouped by destination. A token goes to
   a rank once, whatever the number of its experts there.
2. Workgroup 0 puts each destination's run with SDMA, one wave per
   destination posting all its chunks at once: 16 chunks of 32 rows, then
   256-row chunks. On the same queue, a 4-byte copy of the running chunk count
   into the receiver's ready word, which the receiver reads instead of a
   signal, vouches for each chunk once 160 KB of the queue's copies are behind
   the chunk (part of a copy can land after copies posted behind it): inside a
   later chunk's copies, or behind a 160 KB pad copy at the run's end (the
   run's last word). Exactly one 4-byte copy sits between two copies, never two
   in a row. The first 512 rows leave before GEMM1.
3. Each receiver lays out the landed rows expert-major, an expert's rows by
   source rank, from the counts the senders published. GEMM1 takes M tiles in
   the order their rows landed. With skewed routing, a hot expert's tiles run
   from every source in turn in both GEMMs, so its rows return over every link
   at once.
4. When a workgroup has no GEMM1 tiles left, it starts GEMM2 items. An item
   waits only for its own row tile. GEMM2 writes weighted rows to a send
   buffer, and workgroup 0 puts them back to the token owners as soon as
   their tiles have stored, in SDMA packets of one size posted back to back.
5. After one grid barrier, the combine sums each token's rows. With FP8 rows,
   and BF16 rows on the DeepSeek V4 and MiniMax M3 layouts, on most calls, it
   sums the tokens whose rows have landed while the rest of the return lands: behind every 32
   rows of a run the sender puts a 4-byte copy of how many have landed (all but
   the rows in each queue's last 160 KB of packets) into the receiver's progress
   word. The sums stop once every completion packet is in. Each queue's
   completion packet, a packet-size copy that ends with the call number,
   follows repeats of the queue's last packet that make 160 KB or more (8, or
   12 on Kimi K3's smaller packets), so it covers every row of the queue.

Dispatch and return follow one rule: a ready word, a progress word or a
completion packet vouches only for rows with at least 160 KB of its queue's
copies behind them, since part of a copy can land after copies posted behind it.

Small path: one launch of the vendored small-input kernel does the quant, the
dispatch (CU stores into the peers' windows), GEMM1, GEMM2 and the combine,
with no host work. Each rank runs the kernel of its own token count's bucket.
The [README](https://github.com/ROCm/mori/blob/main/python/mori/ops/mega_moe/README.md)
has more detail and the measurements.

## 3. Requirements

- gfx950 (MI355X), FlyDSL (tested with 0.5.5 and 0.6.0), and SDMA, as for every
  [fused operator](MORI-CCO-FUSED-OPS-GUIDE.md#what-every-operator-has-in-common).
  The constructor refuses a communicator with no SDMA queues.
- 2 to 8 ranks in one node (one LSA domain).
- The small path also needs 256 CUs and uncached cco windows
  (`mori.cco.window_uncached()`: the default on a HIP runtime that honours
  uncached VMM, 7.14 or later, unless `CCO_UNCACHED_WINDOW=0`).
- The op does not need aiter. With `shared_inter=`, when aiter is importable,
  the shared expert follows the K split of aiter's tuned dense GEMM, so its
  result matches the dense shared expert bit for bit. MiniMax M3's MXFP4
  shared expert accumulates K ascending at every row count: bit for bit where
  AITER's FP4 GEMMs do the same (up to 640 and 1000 to 1024 tokens a rank with
  the aiter versions tested), and up to 6e-5 of the values off elsewhere.
- The op has no environment switches.

## 4. Constructor

```python
MegaMoeOp(comm, *, experts, topk, hidden, inter, m_max,
          expert_weights=None, swiglu_limit=None, send_slack=4.0,
          act="silu", swiglu_alpha=1.702, situ_beta=None,
          situ_linear_beta=None, small=None, shared_inter=None,
          comb_rows=None, shared_hidden=None)
```

| Argument | Meaning |
|---|---|
| `experts`, `topk` | global expert count (a multiple of the world size, at most 128 per rank, a rank's W1 of `experts / P * inter * hidden` bytes under 2 GiB) and top-k (1 to 16) |
| `hidden`, `inter` | `H` and `I`, multiples of 256 |
| `m_max` | the largest token count per rank and call, a power of two up to 32768; above one pass (section 7) a call runs as several passes |
| `expert_weights` | this rank's experts as a `MegaMoeWeights`; `None`: every call passes `expert_weights=` |
| `act`, `swiglu_alpha` | `"silu"`, `"swigluoai"` (needs a `swiglu_limit`) or `"situv2"` (section 1); `swiglu_alpha` is used by `"swigluoai"` |
| `situ_beta`, `situ_linear_beta` | `b` and `lb` of `"situv2"`, which needs both and takes no `swiglu_limit`: the model config's `activation_situ_beta` and `activation_situ_linear_beta` |
| `swiglu_limit` | `None`: no clamp; `L > 0`: the clamp in section 1. Compiled into the kernels, so it belongs to the instance |
| `send_slack` | big path: the return send buffer holds this many times `m_max * topk` rows; rows past it take a slower CU-store path |
| `small` | the small path's capacity per rank. `None`: 256 / 512 when `m_max` <= 256 / 512 on a supported layout with its activation and a `swiglu_limit` (`"situv2"`: none), else off; `0`: off; `256` / `512`: on at any `m_max`, `ValueError` when unsupported |
| `shared_inter` | `None`: routed experts only. `inter` (with `swiglu_limit > 0`): every call also computes the shared expert, on the layouts of section 7 only; otherwise `ValueError`. Kimi K3: 6144, with `shared_hidden=7168` and no `swiglu_limit` |
| `shared_hidden` | Kimi K3: the shared expert's hidden size. Its rows are a second output (section 5) |
| `comb_rows` | the expert rows on the way back: `"bf16"` (`None`, the default) or `"fp8"` |

Every rank passes the same arguments; ranks that differ in `small`,
`comb_rows`, `shared_inter` or the pass size get a `ValueError` on every rank.

`preshuffle_weights(w1, w1_scale, w2, w2_scale, *, shared=None)` takes
`w1 [E/P, 2*I, H/2]` and `w2 [E/P, H, I/2]` in MX fp4 (two values per byte,
lower K in the low nibble) and their e8m0 scales `[E/P * rows, K/32]`. It
returns a `MegaMoeWeights` in the layout the GEMMs read, which is aiter's
`shuffle_weight_a16w4` / `shuffle_scale_a16w4`. Wrap weights already shuffled
for aiter with `MegaMoeWeights.from_aiter(w1, w1_scale, w2, w2_scale)`, which
checks the shapes. The op accepts weights only in this type.

`preshuffle_shared_weights(ws1, ws1_scale, ws2, ws2_scale)` takes the shared
expert's E4M3 weights `ws1 [2*I, H]` and `ws2 [H, I]` with e8m0 scales (1x32
groups, or 32x32 / 128x128 blocks), or MiniMax M3's MXFP4 weights
`ws1 [2*I, H/2]` and `ws2 [H, I/2]` (packed E2M1, 1x32 scales), and returns a
`MegaMoeSharedWeights`;
attach it as `preshuffle_weights(..., shared=)`. A routed-only op ignores it.
Kimi K3's BF16 weights have no scales: `preshuffle_shared_weights(ws1, None,
ws2, None)`.

Ids are physical expert slots: rank `r` owns experts `[r*E/P, (r+1)*E/P)`, and
its `MegaMoeWeights` hold exactly those, in order. With EPLB or redundant
experts, the caller maps logical ids to physical slots before the call, and
`experts` is the physical count.

`MegaMoeOp.vmm_bytes_for(world, *, experts, topk, hidden, m_max, send_slack=4.0,
small=None, shared_inter=None, comb_rows=None, inter=None)` gives the
`per_rank_vmm` one instance needs: its windows (`window_bytes_for(...)`: two,
three with the small path) plus its two device communicators' resources. Pass
the constructor's `small`, `comb_rows` and `inter` (without `inter` it is an
upper bound), and add the needs of every other operator on the communicator.

The op creates two device communicators that ask for two SDMA queues per peer.
A communicator's queue count is fixed by the first device communicator that
asks for queues, so create an operator that needs more queues on the same
communicator before this one.

## 5. Calling the operator

`op(x, topk_weights, topk_ids, *, expert_weights=None, out=None, stream=None,
max_tokens=None, shared_dense=None, shared_x=None, shared_out=None)`: `x` is
bf16 `[T, H]`, `topk_weights` is fp32 `[T, topk]` and `topk_ids` is int32
`[T, topk]` (global expert ids), `0 <= T <= m_max`, all contiguous and on the
op's device, which must be the current device. This is the argument order of aiter's `MegaMoEV2.forward`.
The result is bf16 `[T, H]`.

- `expert_weights`: this call's layer, instead of the bound one. One instance
  can serve every MoE layer of a shape. Every rank passes the same layer's
  weights in a given call; a mismatch is not detected and gives wrong output.
- `out`: a caller-owned bf16 `[T, H]` to write. Without it the result aliases
  the operator's buffer, and the next call overwrites it.
- `stream`: where to issue; default: the current stream.
- `max_tokens`: the largest `T` any rank passes in this call, the same on
  every rank (`T <= max_tokens <= m_max`; a rank passing another value hangs
  the call). `None` stands for `m_max`. It picks the path (the small path when
  the instance has one and `max_tokens` fits its capacity) and the number of
  passes.
- `shared_dense`: the layer's dense shared expert, a callable `x -> bf16 [T, H]`
  run on `stream` (not at `T = 0`); pass it on every rank or on none. A
  routed-only op adds it to the output on every path. A shared-expert op uses
  it on the ranks whose token count runs the routed-only kernel (section 8),
  and on the big path on the ranks whose token count aiter's dense GEMM1 runs
  split-K or, on 8 ranks, is at least the layout's `_SH_DENSE_FROM` (it goes
  to the output before the launch).
- `shared_x`, `shared_out`: only for an op with `shared_hidden=`. The shared
  expert's input, bf16 `[T, shared_hidden]`, required on every call, and
  optionally a buffer of the same shape for its rows. The call returns
  `(routed, shared)`.
- `topk_ids == -1` is no expert: the slot adds nothing, and a token of only
  `-1` gets zeros. Ids `>= experts` are undefined. There is no
  `routed_scaling_factor`: fold it into `topk_weights`.
- Every rank calls the op the same number of times, in the same order. A rank
  with no tokens calls with `T = 0`. `T` may differ per rank and between
  calls. This differs from the other fused operators.
- Calls must not overlap: not two calls of one instance, and not calls of two
  instances on different streams (each call is a persistent grid that waits
  for the peers' grids).
- A failure is fatal for the communicator. The kernel waits for its peers
  without a time limit: if one rank raises before its launch (a refused input,
  an OOM) or dies, the other ranks wait in the kernel for good. There is no
  peer-wait timeout.
- The first call of a kernel variant compiles it. Call `warmup()` at load
  time. After it, any token count and any `out` buffer can be captured in a
  CUDA graph with no earlier call.

## 6. Other methods

- `self_test()`: a collective that puts 64 bytes to every peer with SDMA and
  raises if they do not arrive.
- `warmup(*, expert_weights=None)`: a collective that compiles every kernel
  variant the instance can launch, with one call per variant that routes
  nothing (every id `-1`).
- `stats(reset=True)`: big-path counters since the last reset, over every
  layer the instance served; waits for the device. `p2p_rows`: expert rows
  that went past the return send buffer and took the CU-store path (nothing is
  lost). `misplaced_rows`: 0 unless the layout has a bug.
- `close()` and `with`: these release the windows. Synchronise first. The two
  device communicators belong to the communicator and are released with it.

## 7. Shapes and limits

The small path and the fused shared expert serve these layouts; every other
shape runs on the big path only:

| Model | EP | `experts`, `topk`, `hidden`, `inter` | `act`, `swiglu_limit` | Small path | Fused shared expert | Tokens a rank per pass, bf16 / fp8 rows |
|---|---|---|---|---|---|---|
| MiniMax M3 | 8 | 128, 4, 6144, 3072 | `"swigluoai"` (alpha 1.702), 7.0 | yes | yes, MXFP8 or MXFP4 with 1x32 scales, prefill too | 16384 / 16384 |
| MiniMax M3 | 4 | 128, 4, 6144, 3072 | `"swigluoai"` (alpha 1.702), 7.0 | yes | yes, MXFP8 or MXFP4 with 1x32 scales, prefill too | 16384 / 32768 |
| DeepSeek V4.1 Flash | 8 | 384, 6, 5120, 2304 | `"silu"`, 10.0 | yes | yes, 32x32 blocks, prefill too | 8192 / 16384 |
| DeepSeek V4.1 Flash | 4 | 384, 6, 5120, 2304 | `"silu"`, 10.0 | yes | yes, 32x32 blocks, prefill too | 8192 / 32768 |
| DeepSeek V4 Pro | 8 | 384, 6, 7168, 3072 | `"silu"`, 10.0 | yes | yes, 128x128 blocks, prefill too | 8192 / 8192 |
| DeepSeek V4 Pro | 4 | 384, 6, 7168, 3072 | `"silu"`, 10.0 | yes | yes, 128x128 blocks, prefill too | 8192 / 16384 |
| Kimi K3, routed experts | 8 | 896, 16, 3584, 3072 | `"situv2"` (betas 4 and 25), `None` | yes | yes, BF16, a second output | 4096 / 4096 |

- Prefill: every layout computes the shared expert on the big path too.
- Kimi K3: pass `x` after `routed_expert_down_proj` and apply the norm and the
  up-projection to the result. The shared expert takes the full hidden states
  and is added after the up-projection, so it is a second output: an op with
  `shared_inter=6144, shared_hidden=7168` takes `shared_x=` (bf16
  `[T, 7168]`) and returns `(routed, shared)`. The launch computes it up to 3072
  tokens a rank (its first GEMM is a launch of its own at 193-256 and 321-512);
  above that the op runs it as one launch before the routed one. EP8
  only: at EP4 a rank would own 224 experts (`ValueError`).
- A call above one pass runs as `n = ceil(max_tokens / pass)` passes of
  `ceil(max_tokens / n)` rows (`m_max` without `max_tokens`).
- Other shapes, including EPLB or redundant experts that change the experts
  per rank: the small path is off with `small=None`, and an explicit
  `small=256` / `512` or a `shared_inter=` raises `ValueError`.
- With a large `m_max`, small calls on the big path cost more: some per-call
  work scales with the capacity. Size `m_max` to the largest batch, and give
  decode calls the small path (`small=512` with `max_tokens`).

## 8. Integrating into a serving framework

The op replaces the routed half of a model's MoE layer: dispatch, the expert
GEMMs and combine. The router and the routed scaling factor stay in the model,
and so does the shared expert unless `shared_inter=` puts it into the launch
calls. One instance serves every MoE layer of a shape.

- **Every rank calls every MoE layer, in the same order.** A rank with no
  tokens, such as an idle DP rank, calls with `T = 0`. A rank that skips a
  layer hangs every rank.
- **`m_max`** is the per-rank share of the largest prefill chunk, rounded up
  to a power of two.
- **`max_tokens`**: pass the largest `T` of any rank in this call, the same
  value on every rank. With DP attention it is the maximum of the per-rank
  token counts the framework already gathers; in a CUDA graph, the graph's
  padded batch size. Without it a call takes the path of `m_max`.
- **Rows.** Each rank gets back the output of the rows it passes. With TP
  attention, pass each rank a disjoint share of the tokens and gather the
  outputs.
- **CUDA graphs.** Capture after `warmup()`. A captured call keeps its token
  count and its path: pad each rank to the graph's batch size and give the
  padded rows `topk_ids = -1` (they route nothing and come back as zeros).
- **Output lifetime.** Without `out=`, the next MoE layer overwrites the
  result.
- **Shared expert in the launch.** One instance with `shared_inter=inter`
  and the shared weights in
  `preshuffle_weights(..., shared=preshuffle_shared_weights(...))` serves
  prefill and decode (`small=512` with `max_tokens` for decode). Pass the
  model's dense shared expert as `shared_dense=`: the ranks whose token count
  the fused tiles do not reproduce, or that run faster as routed + dense, use
  it.
- **Shared expert in the model.** Otherwise compute it in the model and add it
  to the output on the same stream, or pass it as `shared_dense=`. It does not
  overlap the call on a side stream: the grid fills every CU and waits for its
  peers.
- **Routed scaling.** Fold the model's `routed_scaling_factor` into
  `topk_weights` (fp32).
- **Concurrency.** No call may overlap another MegaMoE call, so two-batch
  overlap of two layers is not possible.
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
| `mask_invalid_slots` | none: `-1` ids are always skipped |

## 9. Testing

```bash
export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
pytest tests/python/cco/test_mega_moe_small_layout.py   # CPU only
pytest tests/python/cco/test_mega_moe_op.py
pytest tests/python/cco/test_mega_moe_shared.py         # needs Triton and aiter
```

`test_mega_moe_op.py` runs 8, 4 and 2 ranks against a torch reference that
emulates the three rounding points, on both paths: token counts, graphs, late
ranks and uneven counts, hot routes, `-1` ids, empty ranks, the CU-store
fallback, several layers, calls past one pass, all activations, both
`comb_rows`, MiniMax M3's and Kimi K3's shared experts against a torch-only
dense shared expert, and what the constructor refuses. `test_mega_moe_shared.py`
checks `shared_inter=` on the six layouts bit for bit against the routed-only
op plus the dense shared expert, on both paths, and MiniMax M3's MXFP4 shared
expert at EP8 and EP4 (bit for bit where AITER's FP4 GEMMs accumulate K
ascending, elsewhere within a tolerance). The README lists the cases
and describes the benchmark, `tests/python/cco/mega_moe_bench.py`.

## Further reading

- [What every operator has in common](MORI-CCO-FUSED-OPS-GUIDE.md#what-every-operator-has-in-common)
- The operator's [README](https://github.com/ROCm/mori/blob/main/python/mori/ops/mega_moe/README.md):
  usage, supported configurations, design, tests and benchmark.
- [CCO device API](cco-device-api.md) for the SDMA puts and signals.
