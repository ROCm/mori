# MiniMax-H3 in SGLang

`mori.integrations.sglang.minimax_h3` runs MiniMax-H3's Ulysses attention in
SGLang Diffusion on two of the fused operators in bf16: the qkv projection on
[`GemmA2AOp`](fused-gemm-a2a.md) and the o-projection on
[`A2aGemmOp`](fused-a2a-gemm.md). It is an SGLang diffusion plugin that mori's
wheel installs: the entry point `mori_h3` in the group
`sglang.multimodal_gen.plugins`. SGLang needs no change, because its plugin
loader finds the entry point in every worker. The plugin is off unless
`MORI_H3_FUSED=1` is set.

On 8x MI355X at Ulysses 8, a stack of 50 H3 DiT blocks runs 7.5%, 7.4% and 3.5%
faster than on SGLang's path at the size of a 1344x768 request of 5, 10 and
15 s. A real-weight `sglang generate` of a 5 s video finished 6.7% sooner
([Performance](#performance)).

## Table of Contents

- [Quick start](#quick-start)
- [What it does](#what-it-does)
- [When the fused path runs](#when-the-fused-path-runs)
- [The SGLang code it was validated against](#the-sglang-code-it-was-validated-against)
- [Environment variables](#environment-variables)
- [Performance](#performance)
- [Correctness](#correctness)
- [Testing and benchmarking](#testing-and-benchmarking)

## Quick start

Install mori in an SGLang environment that runs MiniMax-H3. mori needs FlyDSL
and SDMA, see
[What every operator has in common](MORI-CCO-FUSED-OPS-GUIDE.md#what-every-operator-has-in-common).
Then:

```bash
export MORI_H3_FUSED=1 MORI_ENABLE_SDMA=1
sglang generate --model-path <MiniMax-H3> --model-variant fl2va \
  --num-gpus 8 --tp-size 1 --ulysses-degree 8 --attention-backend aiter \
  --prompt "..."
```

When `SGLANG_PLUGINS` is unset, SGLang loads every installed plugin;
`SGLANG_PLUGINS=mori_h3` loads this one alone. Every worker reports on stderr
what the plugin does:

```text
[mori_h3 rank 0] ...packed_sequence.MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT 64 -> 1024
[mori_h3 rank 0] SGLang's path for token_refiner.blocks.0.attn: not ulysses-only
[mori_h3 rank 0] fused path for M=4736 rows per rank (blocks.0.attn)
[mori_h3 rank 0] ops ready, P=8 m_max=14080, windows 1155 + 389 MiB
```

## What it does

The plugin hooks `MiniMaxH3Attention.forward`. For a call that qualifies (see
the next section), the hook replaces SGLang's path:

| | SGLang's path | The fused path |
|---|---|---|
| 1 | qkv GEMM on this rank's M rows | `GemmA2AOp`: the qkv GEMM, each rank's head columns sent as they finish: `[P*M, 3*H/P*D]` |
| 2 | q/k RMSNorm + RoPE | the same function after the exchange, on every token's cos/sin rows gathered over the group |
| 3 | all-to-all: rows for heads | (done in step 1) |
| 4 | varlen attention | the same attention, written into `A2aGemmOp`'s send buffer |
| 5 | all-to-all: heads for rows | `A2aGemmOp`: the exchange and the o-projection GEMM in one: `[M, hidden]` |
| 6 | o-projection GEMM | (done in step 5) |

`P` is the number of ranks, `M` the rows per rank, `H` the heads (56) and `D`
the head size (128). `GemmA2AOp` takes the qkv weight with its rows regrouped
per destination, `[Q_r | K_r | V_r]` for each rank `r`. The plugin builds it
once per weight and again when the weight changes.

RMSNorm and RoPE work per token and head, so running them after the exchange
gives the same bytes. The GEMMs are FlyDSL's, not hipBLASLt's, so the result
differs at bf16 rounding (see [Correctness](#correctness)).

The plugin also hooks H3's three packed-sequence builders and sets their
alignment to `MORI_H3_ALIGN` rows, 1024 by default. H3 pads the packed
sequence to 64 rows, so at Ulysses 8 most requests' M is not a multiple of the
operators' 128-row granule. Padded to 1024, every rank's M is. The padding is
its own trailing segment, so no real token attends to it. On SGLang's path it
costs 0.1% of a 5 s request.

## When the fused path runs

A call takes the fused path when all of these hold. Otherwise that call runs
SGLang's forward unchanged.

- `MORI_H3_FUSED=1`.
- Ulysses sequence parallelism without ring, and TP 1.
- Plain bf16 qkv and out projections: no bias, no quantization, and no
  pre-quantized input.
- A dense varlen attention backend; the sparse and hybrid H3 backends keep
  SGLang's path.
- Eager execution: not under `torch.compile` or CUDA graph capture.
- `M` a multiple of 128, and at most the operators' `m_max`. The first fused call
  sizes their windows, which cannot grow, for `MORI_H3_M_MAX` rows per rank or for
  its own M, whichever is larger.
- SGLang's H3 attention is the code the plugin was validated against (next
  section).

Every rank reads the same inputs to this decision, so all ranks take the same
path, which the collective operators need. A call SGLang's path takes is
counted with its reason, and each reason is logged once.

On the AITER backend the attention writes into `A2aGemmOp`'s send buffer
directly: the plugin calls aiter with the arguments SGLang's AITER backend
passes, plus `out=`. Any other dense backend runs its own `forward_varlen`,
and its output is copied into the buffer.

## The SGLang code it was validated against

The fused path reproduces four pieces of SGLang's H3 module: the attention's
`forward` and `_attend`, `_apply_qk_norm_rope` and
`_minimax_h3_attention_core_impl`. `VALIDATED_SOURCES` records a digest of each
one's source in the SGLang the plugin was validated on,
0.5.24.dev809+gde0f49183. On the first call, the plugin compares them with the
installed SGLang. If any differs, every call keeps SGLang's path, and the
worker logs which pieces differ.

To run the fused path on another SGLang anyway, set
`MORI_H3_ALLOW_UNVALIDATED=1`. Check it with `MORI_H3_CHECK`, below, before
trusting it. Updating `VALIDATED_SOURCES` after such a check is what the
contract tests in the test file are for.

The aiter call is checked the same way: if SGLang's AITER `forward_varlen`
differs, the attention runs it and its output is copied in.

## Environment variables

| Variable | Default | What it does |
|---|---|---|
| `MORI_H3_FUSED` | off | `1` turns the plugin on. It is read at every call too, so a process can run both paths. |
| `MORI_H3_M_MAX` | 112,640 / P: 14080 at Ulysses 8 | Rows per rank the operators' windows are sized for at least. The default fits H3's longest request at 1344x768: 15 s, fl2va with both keyframes, packs 112,640 rows. A call with a larger M than the windows' runs SGLang's path. |
| `MORI_H3_ALIGN` | 1024 | The packed-sequence alignment; `0` keeps H3's. |
| `MORI_H3_ALLOW_UNVALIDATED` | off | `1` runs the fused path on an H3 attention whose source differs from the validated one. |
| `MORI_H3_CHECK`, `MORI_H3_CHECK_EVERY` | 0 | For the first N fused calls, or every N-th, also run SGLang's forward on the same input and log the relative L2 between the two. Costs a second forward. |
| `MORI_H3_COUNTS` | unset | Each rank writes its counts (fused calls per M, SGLang's path per reason, checks) to `<value>.rank<N>.json`. |
| `MORI_H3_ATTN_OUT` | `inplace` | `copy`: the attention returns its output, which is copied into the send buffer. |

The operators also need `MORI_ENABLE_SDMA=1`.

## Performance

**The DiT block stack.** 50 of SGLang's own `MiniMaxH3DiTBlock`s with random
bf16 weights, on one 8x MI355X node at Ulysses 8, AITER attention, eager. The
plugin is loaded by SGLang's plugin loader from the installed wheel. The two
paths run interleaved, 3 times each; the table gives the median per rank, max
over ranks. FlyDSL 0.5.5. The rows per rank are those of a 1344x768 t2va request
of 5, 10 and 15 s, H3's longest.

| Rows per rank | Video | SGLang's path | Fused path | Change | Saved per block |
|---:|---|---:|---:|---:|---:|
| 4736 | 5 s | 468.6 ms | 433.5 ms | **-7.5%** | 0.70 ms |
| 9216 | 10 s | 1299.4 ms | 1203.6 ms | **-7.4%** | 1.92 ms |
| 13696 | 15 s | 2557.3 ms | 2467.2 ms | **-3.5%** | 1.80 ms |

The saving per block grows from 5 to 10 s and holds at 15 s. Its share falls at
15 s, where the attention, which neither path changes and which grows with the
square of the sequence, takes more of the block.

**A real-weight request.** `sglang generate` of MiniMax-H3 FL2VA with SGLang's
own bench preset `minimax-h3-t2va` (t2va, 1344x768 with audio, 50 steps; 5 s,
and 10 s with the duration raised), on 8x MI355X, measured on the same plugin
before it moved into mori:

| Video | SGLang's path | Fused path | Change | Denoise step |
|---|---:|---:|---:|---:|
| 5 s (M = 4736) | 25.79 s | 24.06 s | **-6.7%** | 485.5 -> 451.0 ms |
| 10 s (M = 9216) | 71.31 s | 67.95 s | **-4.7%** | 1369.7 -> 1302.1 ms |

## Correctness

- One block's attention output differs from SGLang's path by relL2 about 5e-5:
  only the GEMMs differ.
- In a real-weight generation, every 13th fused call also ran SGLang's forward
  (`MORI_H3_CHECK_EVERY=13`). Rank 0's outputs were bit-identical in all 191
  checks; ranks 1-7 differ by relL2 4.7-5.4e-5 (median), with no drift over the
  50 steps. `A2aGemmOp` sums the o-projection's K segments starting at its own,
  so only rank 0 sums in SGLang's order. Rank 0's output depends on every rank's
  q, k and v, so the qkv GEMM, the norm and RoPE, and the attention match
  SGLang's bit for bit, and only the o-projection's fp32 summation order
  differs.
- After the 50-block stack the two paths differ by relL2 9.2e-3. SGLang's
  path alone moves as far when about 0.003% of its input moves by one bf16 ulp
  (9.4e-3): the stack amplifies any rounding-sized change about 290 times.

## Testing and benchmarking

```bash
export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
pytest tests/python/integrations/test_sglang_minimax_h3.py
```

- On the CPU, the tests cover the weight regrouping, which path each kind of
  call takes, the operators' row cap, that the plugin registers nothing unless
  enabled, the alignment, and the wheel's entry point.
- With SGLang installed, they check what the plugin relies on there: the
  forward's arguments, the four validated sources, the aiter call, the names it
  reads, the builders' alignment constant, the rows of H3's longest request, and
  SGLang's plugin loader picking the plugin up only when enabled. CI has no
  SGLang, so these skip there.
- On 8 GPUs, the fused path runs through the plugin's dispatch, with stand-ins
  for SGLang's pieces, against a torch reference of SGLang's Ulysses
  attention, at two M.

The block benchmark needs SGLang with MiniMax-H3 and aiter:

```bash
torchrun --standalone --nproc_per_node=8 \
  benchmark/integrations/sglang/bench_minimax_h3_blocks.py \
  --rows 4736 9216 13696 --blocks 50 --install plugin --noise-floor
```

`--install plugin` loads the plugin through SGLang's loader, as `sglang
generate` does; the default, `patch`, patches the class in the process.
