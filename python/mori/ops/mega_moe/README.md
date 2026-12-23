# `mori.ops.mega_moe` -- an expert-parallel MoE layer in one launch

`MegaMoeOp` runs a whole expert-parallel MoE layer (dispatch, GEMM1 + gated
activation, GEMM2, combine) in one kernel launch over mori cco, on MI355X
(gfx950). Each rank owns `experts / world` experts; a call takes this rank's
tokens and their top-k routing and returns the weighted sum of the experts'
outputs in bf16.

How to build, call and integrate the operator is in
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
  settings, on the layouts of `layouts.py`.
  Quant, dispatch (CU stores into the peers' windows), GEMM1, GEMM2 and
  combine in one launch. Each rank runs the kernel of its own token count's
  bucket.

Both compute the layer's shared expert in the same launch on request.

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
   count into the receiver's ready word; no signals.
3. **Layout.** Each receiver builds its expert-major tables from the counts the
   senders published: an expert's rows by source rank.
4. **GEMM1.** A scheduler wave lists tiles as their rows land, in 8 lists, one
   per XCD, so an XCD's L2 keeps its slice of the weights. The workgroups take
   tiles from their XCD's list and publish each GEMM2 row tile they complete.
5. **GEMM2 and return.** A workgroup with no GEMM1 tile left takes GEMM2 items,
   each waiting for its own row tile only; in some calls a part of the
   workgroups changes over earlier. Workgroup 0 puts the weighted rows back as
   soon as their tiles are stored, in packets of one size (2 BF16 or 4 FP8
   rows). Rows past the send buffer are stored by the CUs.
6. **Shared expert**, if the launch has one: tiles from per-XCD ticket queues.
7. **Combine.** After one grid barrier it sums each token's rows. In most calls
   of 512 tokens or more it does not wait for the whole return: progress words
   tell how many rows of each run have landed, and a wave sums the tokens whose
   rows are all in.

Rules the code relies on:

- **160 KB behind a word.** Part of an SDMA copy can land after copies posted
  behind it on the same queue. So a ready word, a progress word or a
  completion packet vouches only for rows with at least 160 KB of its queue's
  copies behind them (`READY_MARGIN`). At a run's end the dispatch puts a 160
  KB pad copy before the last word, and the return repeats the last packet. In
  the dispatch exactly one 4-byte copy goes between two copies; nowhere do two
  follow each other on a queue.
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

- `layouts.py`: the shapes with a tuning of their own, their activation and
  shared-expert format.
- `tuning.py`: the big path. One `Tuning` record per layout and return-row
  format; every field has a default that works for any shape. `Builds` picks
  the kernel of a call from the record, the rank's token count and
  `max_tokens`.
- `small_config.py`: the small path. Per token bucket a row every layout starts
  from, and each layout's differences.

A new shape needs none of them: it runs on the big path with the defaults.

## Numerics

The guide has the rounding points (section 1) and where the shared expert gives
the bits of the framework's dense path (section 6). Besides:

- Big path, `act="silu"`: `g * v_rcp_f32(1 + exp2(-g log2 e))` (1 ulp) in place
  of aiter's IEEE division.
- A NaN in a big-path fp8 return row stays one value; aiter writes a NaN scale
  for the whole group of 32.

## Benchmark

The tests are in section 9 of the guide.

`mega_moe_bench.py` times arms of the operator, and aiter's `MegaMoEV2` with
`--aiter` (needs FlyDSL 0.6.0), interleaved in one process:

```bash
export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
# decode: MiniMax M3 EP8
torchrun --standalone --nproc_per_node 8 tests/python/cco/mega_moe_bench.py \
    --net m3 --m-max 256 --tokens 1,4,16,64,128,256 --arms "op:" --chain 8 --check
# prefill: DeepSeek V4.1 Flash EP4
torchrun --standalone --nproc_per_node 4 tests/python/cco/mega_moe_bench.py \
    --net flash --m-max 16384 --tokens 1024,4096,16384 --arms "op:small=0" --hint --check
```

`--chain N` times N back-to-back layers in one CUDA graph, each with its own
weights; `--hint` passes `max_tokens`; `--comb fp8` returns fp8 rows; `--shared`
adds the shared expert; `--routing zipf` skews the experts.

## Performance

MI355X, one node, against aiter `MegaMoEV2` at commit `f1408f7483`
(2026-12-22) with the same weights and the same return-row format on both
sides. A time is one layer: the slowest rank's median in a CUDA graph of 8
layers, each with its own weights. +x% is aiter's time / mori's time - 1
(negative: mori is slower). aiter's time is the fastest of its instances built
for the call's size.

Decode, T = 1 to 512 tokens a rank, BF16 rows. Cold: a 1 GiB flush between
layers. Fused: with the shared expert, against aiter's faster of its own fused
one and routed + dense:

| Layout | Routed | Routed, cold | Fused shared expert | Fused, cold |
|---|---|---|---|---|
| DeepSeek V4.1 Flash EP8 | +4% to +13% | +4% to +13% | -2% to +7% | 0% to +12% |
| DeepSeek V4.1 Flash EP4 | 0% to +4% | -1% to +5% | 0% to +7% | -3% to +8% |
| DeepSeek V4 Pro EP8 | +1% to +9% | +1% to +10% | -1% to +9% | +2% to +10% |
| DeepSeek V4 Pro EP4 | -2% to +9% | -2% to +8% | -1% to +8% | -3% to +7% |
| MiniMax M3 EP8 | -1% to +15% | +2% to +16% | -2% to +21% | -1% to +22% |
| MiniMax M3 EP4 | -1% to +6% | -2% to +6% | -2% to +4% | -5% to +4% |
| Kimi K3 EP8 | 0% to +13% | 0% to +11% | +6% to +17% | - |

Prefill, routed experts, FP8 rows:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -5% | 0% | +10% | +13% | +18% | +20% | +9% |
| 768 | -2% | +2% | +8% | +24% | +41% | +18% | +5% |
| 1024 | -5% | -1% | +4% | +18% | +17% | +12% | +7% |
| 2048 | +18% | +4% | +6% | +16% | +19% | +16% | +10% |
| 4096 | +11% | +16% | +8% | +22% | +27% | +27% | +13% |
| 8192 | +20% | +17% | +10% | +38% | +43% | +50% | +7% |
| 16384 | +15% | +16% | +7% | +49% | +59% | +91% | +4% |

Prefill, routed experts, BF16 rows:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -2% | +6% | +5% | +12% | +24% | +21% | +11% |
| 768 | +5% | +15% | +9% | +23% | +36% | +20% | +14% |
| 1024 | +7% | +21% | +7% | +15% | +20% | +22% | +9% |
| 2048 | +31% | +34% | +17% | +26% | +24% | +38% | +22% |
| 4096 | +28% | +68% | +16% | +56% | +36% | +69% | +19% |
| 8192 | +46% | +93% | +28% | +98% | +62% | +112% | +18% |
| 16384 | +42% | +90% | +26% | +127% | +82% | +112% | - |

Prefill and decode with the fused shared expert, BF16 rows:

| T | DeepSeek V4.1 Flash EP8 | DeepSeek V4.1 Flash EP4 | DeepSeek V4 Pro EP8 | DeepSeek V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | MiniMax M3 MXFP4 EP8 | MiniMax M3 MXFP4 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | -2% | 0% | -1% | -1% | +3% | +4% | +25% | +24% | +7% |
| 8 | +2% | +5% | +5% | 0% | -1% | -2% | +30% | +19% | +9% |
| 16 | +4% | +7% | +7% | +8% | +6% | 0% | +26% | +18% | +8% |
| 32 | +6% | +4% | +1% | +8% | 0% | +1% | +31% | +18% | +11% |
| 64 | +7% | +5% | +4% | +7% | -2% | 0% | +29% | +16% | +9% |
| 96 | -1% | +2% | +9% | +8% | +10% | +1% | +28% | +14% | +6% |
| 128 | +1% | +1% | +5% | +6% | +16% | -1% | +27% | +15% | +6% |
| 192 | +7% | +4% | +4% | +6% | +15% | -2% | +22% | +17% | +6% |
| 256 | +7% | +4% | +4% | +6% | +7% | -2% | +23% | +17% | +8% |
| 320 | -1% | +3% | +2% | +4% | 0% | 0% | +19% | +18% | +17% |
| 384 | -1% | +4% | +2% | +3% | +15% | -1% | +28% | +16% | +11% |
| 448 | +4% | +1% | +6% | 0% | +17% | -1% | +22% | +10% | +11% |
| 512 | +2% | 0% | +9% | +1% | +21% | 0% | +26% | +11% | +14% |
| 513 | +1% | +5% | +11% | +14% | +37% | +32% | +40% | +37% | +26% |
| 768 | +8% | +16% | +10% | +21% | +35% | +33% | +40% | +37% | +25% |
| 1024 | +10% | +27% | +5% | +19% | +21% | +35% | +30% | +41% | +12% |
| 2048 | +28% | +42% | +15% | +31% | +24% | +42% | +26% | +45% | +19% |
| 4096 | +21% | +66% | +13% | +45% | +32% | +67% | +39% | +67% | +14% |
| 8192 | +36% | +83% | +24% | +72% | +49% | +99% | +51% | +94% | +12% |
| 16384 | +35% | +78% | +21% | +86% | +65% | +98% | +64% | +104% | - |

Ranks with different token counts, up to 700 / 2048 / 8192 tokens a rank:

| Layout | FP8 rows | BF16 rows |
|---|---|---|
| DeepSeek V4.1 Flash EP8 | -4% / +12% / +37% | +3% / +24% / +54% |
| DeepSeek V4.1 Flash EP4 | -1% / +9% / +18% | +8% / +51% / +80% |
| DeepSeek V4 Pro EP8 | +12% / +1% / +10% | +10% / +17% / +48% |
| DeepSeek V4 Pro EP4 | +6% / +11% / +44% | +11% / +41% / +70% |
| MiniMax M3 EP8 | +25% / +13% / +49% | +34% / +18% / +71% |
| MiniMax M3 EP4 | +18% / +29% / +37% | +22% / +41% / +44% |
| Kimi K3 EP8 | +8% / +8% / +1% | +19% / +31% / +23% |

Skewed routing (`--routing zipf`: the busiest rank gets about twice the rows of
an average one), FP8 rows:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -10% | +3% | +4% | +5% | +28% | +17% | +8% |
| 1024 | -3% | +4% | +8% | +21% | +38% | +28% | +13% |
| 2048 | +11% | +19% | +7% | +58% | +56% | +66% | +11% |
| 4096 | +10% | +9% | +7% | +75% | +73% | +84% | +13% |
| 8192 | +15% | +10% | +8% | +85% | +81% | +91% | +11% |
| 16384 | +13% | +7% | +8% | +99% | +92% | +107% | +10% |

BF16 rows:

| T | V4.1 Flash EP8 | V4.1 Flash EP4 | V4 Pro EP8 | V4 Pro EP4 | MiniMax M3 EP8 | MiniMax M3 EP4 | Kimi K3 EP8 |
|---|---|---|---|---|---|---|---|
| 513 | -3% | +8% | +3% | +5% | +33% | +23% | +8% |
| 1024 | +6% | +28% | +9% | +50% | +51% | +52% | +16% |
| 2048 | +22% | +50% | +12% | +100% | +79% | +97% | +18% |
| 4096 | +26% | +52% | +16% | +126% | +105% | +114% | +21% |
| 8192 | +28% | +65% | +20% | +141% | +117% | +127% | +20% |
| 16384 | +30% | +67% | +21% | +141% | +128% | +140% | - |

## Files

| File | |
|---|---|
| `op.py` | `MegaMoeOp`: checks, windows and buffers, the call |
| `layouts.py`, `tuning.py`, `small_config.py` | the tuned shapes, the big path's and the small path's settings |
| `weights.py` | the weight types and their preshuffle |
| `fused.py` | the big path's kernel: its phases in one launch |
| `dispatch.py`, `receive_layout.py`, `scheduler.py` | prepare and SDMA puts, the receiver's tables, the tile scheduler |
| `gemm1.py`, `gemm1_tile.py`, `row_tiles.py` | GEMM1 over the landed rows, and the row tiles it publishes for GEMM2 |
| `gemm2.py`, `gemm2_*.py` | GEMM2: tables, epilogue, merged rows, return puts |
| `combine.py` | the return window and the combine |
| `small.py` | the small path: its window, capacity rule and launches |
| `shared_small.py`, `shared_mx.py`, `shared_bf16.py`, `shared_phase.py` | the shared expert: small path; big path in MXFP8 / MXFP4; Kimi K3's in BF16; what the big path's two share |
| `device.py` | device helpers of the big path: barriers, uniform values, lane moves |
| `_vendor/` | aiter's small-input kernel (`small/`) and kernel helpers |
