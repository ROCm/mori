# `mori.ops.mega_moe` -- an expert-parallel MoE layer in one launch

`MegaMoeOp` runs a whole expert-parallel MoE layer (dispatch, GEMM1 + gated
activation, GEMM2, combine) in one kernel launch over mori cco, on MI355X
(gfx950). Each rank owns `experts / world` experts; a call takes this rank's
tokens and their top-k routing and returns the weighted sum of the experts'
outputs in bf16.

How to install, call and integrate the operator is in
[docs/fused-mega-moe.md](https://github.com/ROCm/mori/blob/main/docs/fused-mega-moe.md).
This page is about the operator itself: how it works, how a layout is tuned,
benchmark and performance.

## Two paths

A call takes one of two paths, the same on every rank, by its `max_tokens`:

- **Big path** (prefill): one persistent grid. The SDMA copy engines move each
  token to its experts' ranks and the expert rows back. GEMM1 starts on rows
  that have landed, GEMM2 on row tiles GEMM1 has finished, and the return
  leaves while GEMM2 runs. Any layer shape the constructor accepts.
- **Small path** (decode, up to 1024 tokens a rank, by layout: `small_to` in
  `tuning.py`): aiter's MegaMoE small-input kernel with per-layout
  settings, on the layouts of `tuning.py`.
  Quant, dispatch (CU stores into the peers' windows), GEMM1, GEMM2 and
  combine in one launch. Each rank runs the kernel of its own token count's
  bucket.

Both compute the layer's shared expert in the same launch on request.

Over two nodes of 8 ranks: [`MegaMoeInternodeOp`](#two-nodes-megamoeinternodeop).

The package does not depend on aiter. The aiter code it uses is copied into
`_vendor/`, `shared_small.py` and `gemm1_tile.py`, with aiter's license notice
and the source commit.

## How the big path works

One 512-thread workgroup per CU; workgroup 0 is the comm workgroup.

1. **Prepare.** The workgroups count their tokens per destination rank and
   quantise them into a send buffer grouped by destination. A token goes to a
   rank once, whatever the number of its experts there. They tell each receiver
   which token goes to which expert.
2. **Dispatch.** Workgroup 0 puts each destination's run with SDMA, one wave
   per destination: 16 chunks of 32 rows, so that GEMM1 starts early, then
   256-row chunks. Between the copies go 4-byte copies of the running chunk
   count into the receiver's ready word, and behind each run an SDMA signal.
3. **Layout.** Each receiver builds its expert-major tables from the counts the
   senders published: an expert's rows by source rank.
4. **GEMM1.** A scheduler wave lists tiles as their rows land, in 8 lists, one
   per XCD, so an XCD's L2 keeps its slice of the weights. The workgroups take
   tiles from their XCD's list and publish each GEMM2 row tile they complete.
5. **GEMM2 and return.** A workgroup with no GEMM1 tile left takes GEMM2 items,
   each waiting for its own row tile only; in some calls a part of the
   workgroups changes over earlier. Workgroup 0 puts the weighted rows back as
   soon as their tiles are stored, in packets of one size (2 BF16 or 4 FP8
   rows), and an SDMA signal closes each run. Rows past the send buffer are stored by the CUs.
6. **Shared expert**, if the launch has one: tiles from per-XCD ticket queues.
7. **Combine.** After one grid barrier it sums each token's rows. In most calls
   of 512 tokens or more it does not wait for the whole return: progress words
   tell how many rows of each run have landed, and a wave sums the tokens whose
   rows are all in.

Rules the code relies on:

- **A signal behind a run, 160 KB behind a word.** Part of an SDMA copy can land
  after copies posted behind it on the same queue. So a run ends with a signal
  (`remote_signal`): an atomic on the peer's `signal_slot`, which the engine
  writes only once every packet before it has landed. Inside a run a signal
  would stop the engine each time, so there the ready words and progress words
  are 4-byte copies, and vouch only for rows with at least 160 KB of their
  queue's copies behind them (`READY_MARGIN`). In the dispatch exactly one
  4-byte copy goes between two copies; nowhere do two follow each other on a
  queue, other than the copy that carries a signal.

  The margin is measured; it is not a documented guarantee of the copy engine.
  On all links of 8 GPUs, with the other engine of each link busy, a kernel read
  170 KB copies the moment their word landed: the last 4 KB, and a word in every
  256 bytes of the rest.

  | Copies behind the data | Trials | Stale reads |
  |---|---|---|
  | none | 82.7 M | 33,679, up to 10 us late |
  | 40 KB | 92.6 M | 158 |
  | 80 KB | 90.7 M | 0 |
  | 160 KB | 87.5 M | 0 |
  | 320 KB | 79.6 M | 0 |
  | 640 KB | 65.2 M | 0 |
  | none, a signal in place of the word | 237 M | 0 |

  That was on MI355X (gfx950) with SDMA firmware 12, amdgpu 6.16.13 and ROCm
  10.1. Another GPU, firmware or driver needs the measurement again.
- **Written through, read once.** Rows and counters that another workgroup or
  rank reads are stored with `sc0 sc1`. The reader polls a counter with
  system-scope loads and touches the lines for the first time after it, so it
  needs no acquire.
- **Every rank decides alike.** The path, the number of passes and whether rows
  may merge on their way back depend on `max_tokens` only. The kernel depends
  on the rank's own token count too; ranks may run different kernels in one
  call.

Merged return rows: in calls above a per-layout token count, a token's rows
from the experts of one rank (up to three) return as one row, their f32 sum
rounded once more. A row of an expert on the token's own rank and every row of a
token that names an expert twice return alone. With fp8 rows the merge costs
GEMM2 time, so each rank decides on the GPU whether its busiest link carries
enough for it to pay.

Hot experts: with skewed routing one expert can hold 40% of a rank's rows. Its
tiles then run from every source rank in turn, so its rows return over all
links at once (from 1024 tokens, 2048 above 64 experts a rank, where GEMM2's
items are 128 x 512).

## Tuning a layout

- `tuning.py`: the shapes with a tuning of their own, their activation and
  shared-expert format, and the big path's settings: one `Tuning` record per
  layout and return-row format; every field has a default that works for any
  shape. `Builds` picks the kernel of a call from the record, the rank's token
  count and `max_tokens`.
- `small_config.py`: the small path. Per token bucket a row every layout starts
  from, and each layout's differences.

A new shape needs none of them: it runs on the big path with the defaults.

## Two nodes: `MegaMoeInternodeOp`

`MegaMoeInternodeOp` runs the layer over 16 ranks on 2 nodes of 8 MI355X, one
ionic NIC (AMD Pollara) a GPU, with the shared expert in the op. Rank `r` (node
`r // 8`) owns experts `[r E / 16, (r + 1) E / 16)`. A call sends this rank's
rows (1x32 MX fp8) to its rail peer, the same local rank on the other node, with
GDA RDMA writes. The op opens rail connections only (no QP to any other rank),
so it runs on rail-only fabrics. Each node runs its half of the experts on its
own rows and the relayed ones; the peer node's bf16 sums of this rank's rows
come back and are added: `y = bf16(f32(this node) + f32(peer node))`. Regime D
below writes the NIC's work requests itself, for ionic NICs only: on another NIC
the constructor raises.

| Network | `experts`, `hidden`, `inter`, `topk` | Activation | Shared expert | D | O |
|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | 384, 5120, 2304, 6 | `silu`, limit 10 | FP8, 32x32 scales | 1 - 1536 | |
| DeepSeek V4 Pro | 384, 7168, 3072, 6 | `silu`, limit 10 | FP8, 128x128 scales | 1 - 1024 | |
| MiniMax M3, M3.1 Flash | 128, 6144, 3072, 4 | `swigluoai`, alpha 1.702, limit 7 | FP8 or MXFP4, 1x32 scales | 1 - 1024 | |
| Kimi K3 | 896, 3584, 3072, 16 | `situv2`, betas 4 and 25 | BF16, a second output | 1 - 512 | to 1536 (shared: 2048) |

Regime P takes the rest, to `m_max` = 16384. Other shapes raise `ValueError`.

**`max_tokens`** (the same on every rank) is the rows a rank a call runs: it
picks the regime, and a rank with fewer tokens computes padding rows up to it.
Pass the step's bucket on every call. Without it a call runs `m_max` rows
whatever its token count.

- **D**: aiter's small-input kernel with the relay in it
  (`_vendor/small_node/`, its legs in `internode/decode.py`): the exchange, one
  node launch that reads the peer's rows as they land and posts their sums back
  as they finish, then the wait and the add. Up to 256 rows (not Kimi K3) the
  rows land in two column parts: GEMM1 starts on the first and waits for the
  second before it loads those columns.
- **P**: `MegaMoeOp` calls on row segments (`pipe_plan` in `internode/op.py`).
  The relayed rows come first, from 2304 rows on (MiniMax M3: 1792; Kimi K3:
  never) in two parts, each returned as it finishes; the own rows run under the
  return. Without a shared expert, from 4096 rows on, some own rows go first.
- **O**: the exchange, one `MegaMoeOp` call over the own and the relayed rows,
  the return, the add.

The node layer of O and P runs on two `MegaMoeOp` instances on the node
communicator: calls up to 4096 rows on one of `m_max` at most 4096, larger ones
on one of the largest call's. Their settings are the `*_NODE` records of
`tuning.py`.

**Shared expert** (`shared_inter=inter`, weights in `MegaMoeWeights.shared`:
`preshuffle_shared_weights` of the checkpoint's tensors). The call returns
`routed.add_(shared)`, bit for bit: the shared expert's bf16 rows of this rank's
own tokens go to a buffer of their own and are added last. The work goes where
the GPU waits for the rail (`internode/shared.py`). In D it adds no launch:
GEMM1 runs on the node kernel's idle CUs while the peer's rows are in flight (from
257 rows on in the return leg), GEMM2 in the return leg. In P it is a launch of
its own while the first exchange part is in flight.

**Kimi K3's shared expert** reads the full hidden states (7168, not the routed
experts' latent 3584) and is added after the norm and the up-projection of the
routed sum, so it is a second output: an op built with `shared_inter=6144,
shared_hidden=7168` takes `shared_x=` `[T, 7168]` and returns `(routed,
shared)`. The weights are the checkpoint's BF16 tensors, read in place:
`preshuffle_shared_weights(torch.cat([gate, up]), None, down, None)`.

**Rail bytes** of O and P (`internode/prefill.py`). The return is packed to 12.25
bits a value, lossless: per 32 values one exponent byte, and a sign | mantissa
byte and a 4-bit exponent distance each. A group whose exponents spread over more
than 14 binades (or with inf / nan) travels as raw bf16 next to the packed rows.
Rows that need no expert of the peer node, padding rows included, travel in
neither direction. The counts stay on the GPU, so one captured graph serves
changing inputs.

**Landing.** A leg's generation word can be seen before the bytes written ahead
of it (PCIe relaxed ordering), so every landed plane checks itself: between
calls it holds a fill, all ones for rows, scales and weights (no finite value has
them) and -2 for ids; a reader reads again while it still sees the fill, and the
last reader puts it back. `op.stats()` counts the reads that waited
(`late_d`, `late_op`). Once the word is there a reader gives up after 65536 polls
(some 0.1 s) and goes on with the fill, so data lost behind its word cannot hang
the GPU; the call's output is then wrong, `lost_d` / `lost_op` count it and
`op.check()` raises. Rows sent with inf or nan read as the fill too: they cost
that wait and count as lost. The wait for a word itself has no limit: if it never
comes (a QP in error, a dead peer) the GPU spins, `op.check()` does not return,
and only a watchdog of the job can end it.

**One call at a time.** Calls and graph replays of an instance share its
windows, generation words and buffers, with `out=` too. Run them on one stream,
or order the streams (`stream.wait_stream(previous)`), on every rank alike.

```python
from mori.ops.mega_moe import MegaMoeInternodeOp, preshuffle_shared_weights, preshuffle_weights

shape = dict(experts=384, topk=6, hidden=5120, inter=2304, m_max=16384)   # DeepSeek V4.1 Flash
node_comm, rail_comm = MegaMoeInternodeOp.init_communicators(**shape)      # under torch.distributed, 16 ranks
op = MegaMoeInternodeOp(node_comm, rail_comm, **shape, swiglu_limit=10.0, shared_inter=2304)
layers = [preshuffle_weights(*w, shared=preshuffle_shared_weights(*sw)) for w, sw in moe_layers]
op.self_test()                                                             # collective
op.warmup([1, 64, 256, 512, 4096], expert_weights=layers)                  # the max_tokens and layers of the loop
# max_t: the step's bucket, the same on every rank and at least every rank's T; without it: m_max rows
y = op(x, topk_weights, topk_ids, expert_weights=layers[i], max_tokens=max_t)
op.check()                                                                 # now and then: raises if the rail lost data
op.close()                                                                 # collective

# Kimi K3
op = MegaMoeInternodeOp(node_comm, rail_comm, experts=896, topk=16, hidden=3584, inter=3072, m_max=16384,
                        act="situv2", situ_beta=4.0, situ_linear_beta=25.0,
                        shared_inter=6144, shared_hidden=7168)
routed, shared = op(latent, topk_weights, topk_ids, shared_x=h, expert_weights=layers[i], max_tokens=max_t)
```

`layers[i]`: this rank's `E / 16` experts. The first D call of a row count, and a
layer's first one, prepare them (eager): `warmup()` with the counts and the
layers of a serving loop does it, and compiles every kernel they can reach.
Graphs of any of them can then be captured and replayed in any order, the same on
every rank.

Test, on both nodes (`--shared`: the shared expert's weight dtype):

```bash
torchrun --nnodes 2 --nproc-per-node 8 --node-rank <0|1> --master-addr <host> --master-port <port> \
    tests/python/cco/test_mega_moe_internode.py --net flash --shared fp8
```

## Numerics

The guide has the rounding points (section 1) and where the shared expert gives
the bits of the framework's dense path (section 6). Besides:

- Big path, `act="silu"`: `g * v_rcp_f32(1 + exp2(-g log2 e))` (1 ulp) in place
  of aiter's IEEE division.
- A NaN in a big-path fp8 return row stays one value; aiter writes a NaN scale
  for the whole group of 32.

## Benchmark

The tests are in section 9 of the guide. `mega_moe_bench.py` times one or more
arms of the operator, interleaved in one process:

```bash
export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
# MiniMax M3 EP8, BF16 against FP8 return rows
torchrun --standalone --nproc_per_node 8 tests/python/cco/mega_moe_bench.py \
    --net m3 --arms "bf16:;fp8:comb_rows=fp8"
# DeepSeek V4.1 Flash EP4 with the fused shared expert, skewed routing
torchrun --standalone --nproc_per_node 4 tests/python/cco/mega_moe_bench.py \
    --net flash --shared --routing zipf --tokens 1024,4096,16384
```

## Performance

MI355X, one node, against aiter `MegaMoEV2` at commit `f1408f7483`
(2026-12-22) with the same weights and the same return-row format on both
sides. A time is one layer: the slowest rank's median in a CUDA graph of 8
layers, each with its own weights. +x% is aiter's time / mori's time - 1
(negative: mori is slower). aiter's time is the fastest of its instances built
for 512 or 1024 tokens (decode), 1024, 2048 or 16384 (up to 2048 tokens) and
4096, 8192 or 16384 (above).

Decode, T = 1 to 512 tokens a rank, BF16 rows. Cold: 1 GiB is written before
each run of the graph, so every layer finds its weights cold. Fused: with the
shared expert, against aiter's faster of its own fused one and routed + dense
(DeepSeek V4 Pro: routed + dense; aiter's fused one has 32x32 blocks, not V4
Pro's 128x128):

| Layout | Routed | Routed, cold | Fused shared expert | Fused, cold |
|---|---|---|---|---|
| DeepSeek V4.1 Flash EP8 | +3% to +9% | +4% to +14% | -1% to +11% | 0% to +13% |
| DeepSeek V4.1 Flash EP4 | -1% to +6% | +1% to +7% | -2% to +5% | -2% to +7% |
| DeepSeek V4 Pro EP8 | +1% to +10% | +2% to +11% | +6% to +19% | +6% to +19% |
| DeepSeek V4 Pro EP4 | 0% to +12% | +1% to +11% | +5% to +11% | +7% to +11% |
| MiniMax M3 EP8 | +3% to +17% | +3% to +19% | -1% to +24% | +1% to +26% |
| MiniMax M3 EP4 | 0% to +8% | 0% to +10% | -2% to +6% | 0% to +6% |
| Kimi K3 EP8 | -1% to +14% | 0% to +15% | +6% to +18% | +5% to +17% |

Prefill, routed experts, FP8 rows:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -4% | +1% | +10% | +16% | +19% | +22% | +10% |
| 768 | 0% | +2% | +10% | +26% | +41% | +19% | +7% |
| 1024 | -5% | +1% | +6% | +21% | +16% | +13% | +7% |
| 2048 | +18% | +5% | +7% | +17% | +21% | +16% | +9% |
| 4096 | +12% | +17% | +8% | +22% | +27% | +26% | +14% |
| 8192 | +20% | +17% | +10% | +37% | +44% | +49% | +7% |
| 16384 | +14% | +21% | +8% | +50% | +60% | +89% | +5% |

Prefill, routed experts, BF16 rows:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | +7% | +6% | +7% | +17% | +33% | +24% | +14% |
| 768 | +6% | +16% | +9% | +27% | +39% | +21% | +17% |
| 1024 | +8% | +23% | +10% | +20% | +22% | +23% | +12% |
| 2048 | +32% | +37% | +21% | +27% | +26% | +39% | +25% |
| 4096 | +32% | +75% | +20% | +55% | +38% | +68% | +23% |
| 8192 | +49% | +94% | +31% | +98% | +65% | +116% | +21% |
| 16384 | +45% | +90% | +29% | +124% | +85% | +111% | - |

Prefill and decode with the fused shared expert, BF16 rows:

| T | DeepSeek V4.1 Flash EP8 | DeepSeek V4.1 Flash EP4 | DeepSeek V4 Pro EP8 | DeepSeek V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | MiniMax M3 MXFP4 EP8 | MiniMax M3 MXFP4 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | +1% | 0% | +6% | +7% | +5% | +6% | +30% | +23% | +8% |
| 8 | +9% | +4% | +9% | +6% | +1% | -2% | +32% | +20% | +7% |
| 16 | +10% | +5% | +9% | +7% | +10% | +1% | +30% | +18% | +7% |
| 32 | +11% | +3% | +8% | +6% | -1% | +1% | +30% | +16% | +10% |
| 64 | +8% | +3% | +10% | +6% | -1% | 0% | +31% | +16% | +9% |
| 96 | -1% | -2% | +11% | +5% | +13% | +3% | +29% | +14% | +7% |
| 128 | +1% | -2% | +11% | +6% | +17% | +2% | +30% | +14% | +6% |
| 192 | +8% | +3% | +10% | +7% | +13% | -1% | +22% | +17% | +7% |
| 256 | +9% | +3% | +10% | +7% | +7% | +1% | +24% | +16% | +9% |
| 320 | 0% | +4% | +8% | +7% | -1% | +1% | +20% | +19% | +18% |
| 384 | 0% | +3% | +10% | +8% | +13% | +1% | +31% | +16% | +15% |
| 448 | +4% | +3% | +17% | +11% | +17% | +2% | +28% | +16% | +15% |
| 512 | +1% | +4% | +19% | +11% | +24% | +2% | +29% | +15% | +18% |
| 513 | +2% | +11% | +16% | +16% | +45% | +40% | +42% | +34% | +28% |
| 768 | -3% | +18% | +14% | +23% | +43% | +34% | +38% | +37% | +28% |
| 1024 | +7% | +30% | +10% | +19% | +23% | +35% | +31% | +42% | +14% |
| 2048 | +33% | +43% | +19% | +32% | +25% | +44% | +28% | +47% | +19% |
| 4096 | +24% | +68% | +15% | +47% | +34% | +68% | +39% | +68% | +15% |
| 8192 | +40% | +85% | +25% | +80% | +50% | +94% | +56% | +103% | +14% |
| 16384 | +37% | +80% | +24% | +92% | +66% | +100% | +70% | +104% | - |

Ranks with different token counts, up to 700 / 2048 / 8192 tokens a rank:

| Layout | FP8 rows | BF16 rows |
|---|---|---|
| DeepSeek V4.1 Flash EP8 | -2% / +13% / +36% | +5% / +25% / +53% |
| DeepSeek V4.1 Flash EP4 | -1% / +11% / +18% | +10% / +55% / +78% |
| DeepSeek V4 Pro EP8 | +12% / +2% / +8% | +11% / +18% / +50% |
| DeepSeek V4 Pro EP4 | +9% / +14% / +46% | +12% / +41% / +69% |
| MiniMax M3 EP8 | +26% / +13% / +48% | +36% / +18% / +72% |
| MiniMax M3 EP4 | +21% / +29% / +39% | +23% / +40% / +42% |
| Kimi K3 EP8 | +8% / +10% / -2% | +23% / +35% / +28% |

Skewed routing (`--routing zipf`: the busiest rank gets about twice the rows of
an average one), mean of 24 routings, FP8 rows:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -10% | +2% | +3% | +8% | +29% | +17% | +8% |
| 1024 | -4% | +4% | +9% | +23% | +39% | +28% | +11% |
| 2048 | +12% | +26% | +9% | +64% | +58% | +68% | +13% |
| 4096 | +10% | +9% | +8% | +75% | +73% | +82% | +15% |
| 8192 | +17% | +11% | +9% | +87% | +84% | +92% | +13% |
| 16384 | +13% | +6% | +9% | +100% | +93% | +106% | +12% |

BF16 rows:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -4% | +11% | +3% | +8% | +32% | +25% | +10% |
| 1024 | +6% | +25% | +11% | +48% | +55% | +54% | +18% |
| 2048 | +24% | +54% | +15% | +115% | +86% | +100% | +20% |
| 4096 | +29% | +55% | +20% | +129% | +109% | +118% | +24% |
| 8192 | +29% | +67% | +23% | +145% | +121% | +127% | +23% |
| 16384 | +32% | +71% | +24% | +145% | +135% | +137% | - |

## LPLB and Kernel-Initiated Async SDMA EPLB

`MegaMoeOp` supports two complementary, CUDA-Graph-safe load balancers that share a single per-layer device tensor (`route_state`) and read exact per-expert landed row counts directly from the `MegaMoeOp` dispatch windows (`phys_cnt` 16-slot epoch-tagged `int64` ring on both the big and small paths, including multi-pass big calls and `epr > 64` layouts):

1. **Fast-loop LPLB (`route_state.py`)**: redirects logical expert IDs across existing physical replicas (`fast_eplb_route`) and updates the per-layer routing LUT and demand EMA in-kernel right after each `MegaMoeOp` call (`route_state=rs, route_mode="auto" | "prefill" | "decode" | "off"`). Per-call `route_mode` overrides are passed as kernel arguments so captured small and big CUDA Graphs sharing one `route_state` each honor their own mode.
   - `make_route_state(log2phy, replica_count, world_size=ep_size, policy=LplbPolicy(...))`: allocates the flat `int32` device state tensor.
   - `set_lplb_policy(state, ...)` / `get_lplb_policy(state)`: hot-swaps policy fields (`algo`, `update_every`, `cd_rounds`, `ema_shift`, `sbm`, `reset_on_regime_shift`) with zero recompilation.
   - `update_route_state_placement(state, log2phy, replica_count)`: refreshes static replica topology after an external placement update.
   - `MegaMoeOp.warmup(..., use_route_state=True)` executes and caches both `fast_eplb_route` and the runtime `route_state_update` kernels before CUDA Graph capture.

2. **Slow-loop Kernel-Initiated Async SDMA EPLB (`async_eplb.py`)**: `AsyncExpertMigrator` migrates hot logical experts onto cold replica slots entirely on GPU with **zero host scheduling logic** after initialization, using a dedicated CCO SDMA queue (`queue_id=2` by default, isolated from dispatch/combine) in **zero-staging direct HIP IPC mode** (`direct_ipc=True` by default, 0 MiB staging VRAM, 1-WG fused kernel with epoch-tagged destination `drain_ack` retirement handshake for immediate same-step direct SDMA submission; optional `direct_ipc=False` 2-stage staging fallback):
   - **Initialization order**: initialize `AsyncExpertMigrator` (or create a `dev_comm` with `sdma_queue_count >= queue_id + 1`) **before** constructing `MegaMoeOp` on the same communicator (CCO freezes `sdma_num_queue` on the first `create_dev_comm`), and compute per-expert byte sizes via `tuple(t.numel() * t.element_size() // epr for t in (w.w1, w.w1_scale, w.w2, w.w2_scale))` (since `preshuffle_weights` flattens scales to 2-D).
   - **Zero-host-logic fused mode (recommended)**: register each layer via `migrator.register_layer(layer_id, w.w1, w.w1_scale, w.w2, w.w2_scale)` and call `op.warmup(expert_weights=w, use_route_state=True, migrator=migrator)`. On every forward pass (inside or outside CUDA Graph), simply pass `op(..., route_state=rs, route_mode="auto", migrator=migrator, layer_id=layer_id)`. One single 1-WG fused GPU kernel launch executes LPLB (`route_state_update`) + `commit` (wait + system acquire + publish) + regime-aware 4-gate 0-comm `elect_and_quiesce` (Prefill equal-share vs Decode primary-replica affine `sbm_q4 + ema` HBM cost with raw-EMA idle-step filtering) + immediate `drain_ack`-gated non-blocking direct SDMA `submit_async`.
   - Policy knobs (`min_ratio_num/den`, `commit_delay`, `skew_num/den`, `min_skew_streak`, `min_total_ema`, `cooldown_steps`, `elect_interval`, `max_inflight=8` per-layer concurrent cap in `direct_ipc=True`) live in device memory (`migrator.set_policy(...)`) and are hot-swappable without recompilation.
   - Standalone phase methods (`elect_and_quiesce`, `submit_async`, `commit_if_ready`, `quiesce_slot`) remain available for manual scheduling and unit tests; callers using standalone methods must invoke them collectively across all ranks on the **same CUDA stream** (or synchronize via events) as the MoE kernels consuming the migrated weights. In `direct_ipc=True` mode, `submit_async` enforces remote-reader drain automatically via an epoch-tagged P2P acknowledgment (`mig_seq`): `dst_rank` publishes `mig_seq` after its prior forward-stream GEMMs retire, and `src_rank` acquire-waits before issuing direct SDMA writes into `dst_rank`'s live weight slot. `snapshot_telemetry()` reports hardware `s_memrealtime` tick timings.

## Files

| File | |
|---|---|
| `op.py` | `MegaMoeOp`: checks, windows and buffers, the call |
| `tuning.py`, `small_config.py` | the tuned shapes and the big path's settings; the small path's |
| `weights.py` | the weight types and their preshuffle |
| `fused.py` | the big path's kernel: its phases in one launch |
| `dispatch.py`, `receive.py` | prepare and SDMA puts; the receiver's tables and the tile scheduler |
| `gemm1.py`, `gemm1_tile.py` | GEMM1 over the landed rows |
| `gemm2.py`, `gemm2_tables.py`, `gemm2_epilogue.py` | GEMM2 and the return puts; its tables; its epilogue, with merged rows |
| `combine.py` | the return window and the combine |
| `small.py` | the small path: its window, capacity rule and launches |
| `shared_small.py`, `shared_mx.py`, `shared_bf16.py` | the shared expert: small path; big path in MXFP8 / MXFP4; Kimi K3's in BF16 |
| `route_state.py` | device-resident `route_state`, `LplbPolicy`, `fast_eplb_route`, and the in-kernel LPLB solver |
| `async_eplb.py` | `AsyncExpertMigrator`: kernel-initiated async SDMA hot-expert weight migration FSM |
| `device.py` | device helpers of the big path: barriers, lane moves, the row tiles' ready counters |
| `internode/` | `MegaMoeInternodeOp` (`op.py`): the rail window, posts and landing checks (`rail.py`), regime D (`decode.py`), the legs of O and P (`prefill.py`), the shared expert (`shared.py`) |
| `_vendor/` | aiter's small-input kernel (`small/`), the one of regime D (`small_node/`) and kernel helpers |
