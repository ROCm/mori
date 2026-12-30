# gemm_ar_decode: MXFP8 GEMM + all-reduce + MXFP8 quant for decode at TP4 (gfx950)

`GemmAllReduceDecodeOp` computes a row-parallel layer's decode step at small M. Each rank
`r` holds:
- an MXFP8 activation `a_r [M, K]`, with 1x32 e8m0 scales;
- its weight shard `w_r [N, K]`, with 32x32 e8m0 scales.

Every rank gets two outputs:
- `y = sum_r dequant(a_r) @ dequant(w_r).T`, as BF16 `[M, N]`;
- `y_fp8 [M, N]` with `y_scale [M, N/32]`: the MXFP8 1x32 quant of `y`, for the next layer.
  It is bit for bit aiter's `dynamic_mxfp8_quant(y)`.

It replaces aiter's chain of three kernels: `gemm_a8w8_blockscale_bpreshuffle`, the custom
all-reduce, and `dynamic_mxfp8_quant`. Its target is DeepSeek-V4.1-Flash's `wo_b` at TP4
(N=5120, K=2048 per rank, M up to 768).

```python
import torch.distributed as dist
from mori.ops.gemm_ar_decode import GemmAllReduceDecodeOp, preshuffle_w

gloo = dist.new_group(backend="gloo")  # used to exchange IPC handles
op = GemmAllReduceDecodeOp(gloo, n=5120, k=2048, m_max=768)
w_sh = preshuffle_w(w_fp8)  # once, at load time
y, y_fp8, y_scale = op(a_fp8, w_sh, a_scale, w_scale)  # capturable in a CUDA graph
op.close()
```

- **The outputs** are views of buffers the op owns, and the next call rewrites them.
- **Rows are independent**, so padded rows of `a` never reach the valid ones.
- **The call** runs on the current stream of the op's device, whichever device is current,
  with no host synchronisation. It checks its operands' dtypes, shapes and device on the
  host, and that they are contiguous: the GEMMs read raw row-major pointers, so a strided
  view (a transposed scale, a column slice) is refused rather than read in the wrong order.

## How it works

Each call makes two launches.

1. **aiter's MXFP8 GEMM**, into an IPC-shared BF16 buffer that the op owns.
   - The kernel per M bucket comes from `GEMM_TABLES`, picked on MI355X with cold weights at
     N=5120, K=2048.
   - Other shapes take aiter's own pick.
2. **One HIP kernel** (`ar_quant.hip`) all-reduces that buffer and quantises the sum in its
   last stage. Which kernel runs depends on M (`plan()`):

| M | all-reduce | wire | grid |
|---|---|---|---|
| 1-6 (message ≤ 64 KiB) | Lamport one-shot | 11-bit | 64 positions per block |
| 7-102 | Lamport two-shot | 11-bit, both phases | 32 positions per block, a wave per peer |
| 103-383 | two-stage pull | BF16 reduce-scatter, 12-bit all-gather | 64 blocks, 2 packs per thread |
| 384-768 | two-stage pull; the GEMM writes an uncached buffer | as above | 48 blocks, 1 pack per thread |
| above 768 | as above | as above | 80 blocks, 1 pack per thread |

The Lamport kernels and the two-stage pull follow aiter's custom all-reduce for gfx950 (aiter
`5405ee00`, `csrc/include/custom_all_reduce.cuh`):
- **Lamport.** The data is its own arrival flag. The inboxes are triple-buffered, with a
  per-block round counter.
- **Two-stage.** Each rank pulls its peers' GEMM output, reduces its part in rank order, then
  gathers the parts, with aiter's start and end flags.

What the op changes is what goes over xGMI. At 4 ranks the all-reduce is 55-84% of the
chain and bandwidth-bound from M=48, so fewer bytes per element is the lever.

- **The 11-bit wire** (the Lamport kernels):
  - A pack's 8 values travel as 8 fields of 11 bits under the pack's own power-of-two step,
    plus that exponent byte: 12 bytes instead of 16.
  - No dword of a unit can be all ones. So the inboxes' `0xFFFFFFFF` arming value still
    marks "not arrived", and the data stays its own flag.
- **The 12-bit wire** (the two-stage all-gather):
  - Each rank encodes its reduced part per 32-group, as 12-bit two's-complement values
    under the group's MX scale exponent: 49 bytes instead of 64.
  - Every rank, the owner included, decodes the same bytes.
- **Sums** run in fp32, in rank order.
- **The ranks agree:** every rank decodes the same bytes, so every rank returns the same `y`,
  byte for byte.

## Accuracy

`y` does not have the BF16 all-reduce's bits. It is within aiter's own gates for its MXFP8
GEMM test:
- `isclose` at rtol = atol = 1e-2 on at least 95% of elements;
- a mean relative error of at most 0.003 against fp32 math on the dequantised operands.

The cco-fusion harness's check covers 141 cases: the six M plus held-out ones, eager and
graph replay, garbage padding and a counter wrap. On its Gaussian operands, the worst mean
relative error was:
- 0.00242-0.00243 with these wires, over two seeds;
- 0.00223 with a BF16 wire;
- 0.0022 for aiter's own chain.

**Not yet checked:**
- the model-level gate (GSM8K);
- real `wo_b` activations.

The tests below check every plan against fp32 math, element by element, within bounds
from the wires' steps.

**NaN and Inf.** The wires have no code for NaN or Inf, and the encoders clamp what they
get, so the op does not carry them through as aiter's BF16 chain does:
- **A NaN** in any rank's GEMM output comes out finite, on every path.
- **A single ±Inf** stays ±Inf, but it sets the shared exponent of the values encoded with
  it, and they round to zero:
  - the one-shot drops that rank's share of the other 7 values of its 8-value pack;
  - the two-shot zeroes the other 7 values of the pack;
  - the two-stage zeroes the other 31 values of the 32-group.
- **A +Inf and a −Inf** at the same position on two ranks never give NaN. They give a
  finite value, except in the two-shot when one of them is on the rank that reduces that
  position: that rank's own term skips the wire, so the result is its infinity.

These only arise once something upstream has overflowed, but a NaN check after the op does
not see a NaN from before it.

## Measured

DeepSeek-V4.1-Flash `wo_b` at TP4: N=5120, K=2048 per rank. The setup:
- one MI355X node, 4 of its 8 GPUs, ROCm 10.0.0;
- 64 calls per CUDA graph, 64 layers of weights rotated (cold);
- the median of 3 interleaved rounds, the maximum over ranks.

The cco-fusion harness timed aiter's chain, the prototype and this op in one launch
(2026-11-27). The A/A noise was 0.04-0.12%.

| M | aiter's chain (µs) | this op (µs) | change | the prototype (µs) |
|---:|---:|---:|---:|---:|
| 6 | 10.31 | 8.22 | -20.2% | 8.22 |
| 48 | 15.66 | 12.89 | -17.7% | 12.93 |
| 96 | 21.29 | 17.54 | -17.6% | 17.56 |
| 192 | 32.28 | 28.02 | -13.2% | 28.00 |
| 384 | 52.52 | 46.82 | -10.9% | 46.89 |
| 768 | 94.32 | 82.87 | -12.1% | 83.08 |

`benchmark/cco/gemm_ar_decode/bench_gemm_ar_decode.py` times aiter's chain and this op in
one launch. On the same node it gave -21.2 / -17.8 / -20.3 / -13.6 / -11.5 / -10.7% at the
six M:

```bash
torchrun --standalone --nproc_per_node=4 benchmark/cco/gemm_ar_decode/bench_gemm_ar_decode.py
```

## Constraints

- **4 ranks** (`WORLD_SIZES`). The kernels are written for 4 or 8 ranks, but the grids and
  the GEMM table were tuned at 4, and only 4 is tested.
- **gfx950 only.** The quant uses gfx950's scaled fp8 converts.
- **Shapes:** N must be a multiple of 128, and K a multiple of 32.
- **aiter** at call time: the GEMM and `preshuffle_w`.
- **The two-shot grid** must be resident at once. The constructor checks it against the
  device before it allocates anything.
- **The build.** At first use, hipcc builds `ar_quant.hip` into
  `$MORI_JIT_CACHE_DIR/gemm_ar_decode/` (default `~/.mori/jit/`), under a file lock, so the
  ranks of a node build it once. The build is keyed on the source, the flags and the HIP and
  clang versions `hipcc --version` reports, so containers on different ROCm releases can
  share the cache.
- **Memory.** The peers' buffers are hipMalloc memory exchanged by IPC handles, as aiter's
  custom all-reduce does. No cco window is used.
  - At M_max=768, N=5120, it allocates about 37 MiB per rank:
    - the GEMM's output, two `M_max x N` BF16 buffers (cached, and uncached from M_max ≥ 384): 16 MiB;
    - the Lamport inboxes, uncached: 8 MiB. The two-shot's are sized for the largest M it
      runs, min(M_max, 102);
    - the two-stage flags and parts: 2 MiB;
    - the outputs: 11 MiB.

## Tests

`tests/python/cco/test_gemm_ar_decode.py`:
- **Without a GPU:** `plan()` at every boundary, the GEMM table, `shape_constraint()` and
  `supports()`, and the kernels' build.
- **On 4 ranks, without aiter** (`gemm_ar_decode_ar_worker.py`). The GEMM is stubbed out, so
  each rank's BF16 term goes straight to the all-reduce. At N=5120 (M = 1, 6, 7, 102, 103,
  384 and 768), N=2560 (M=7) and N=2688 (M = 102, 103 and 128):
  - `y` against the fp32 sum of the terms, element by element, within a bound derived from
    the plan's wire;
  - `y_fp8` and `y_scale` against aiter's MX quant formula applied to `y`, byte for byte
    (an fp8 value exactly halfway between two may round either way);
  - the ranks' agreement;
  - two input sets per M, alternated in place, so that repeated calls, graph replays and
    the calls after a 2^32 counter preset each get new data, and repeat the eager bytes of
    their own set;
  - garbage padding rows, NaN and Inf included;
  - the two-shot's inbox edges, a part that fills the inbox slot and ends mid-block, called
    back to back, with the units an overrun would hit read back after each synchronised
    call.
- **On 4 ranks, with aiter** (`gemm_ar_decode_worker.py`), at M = 1, 6, 7, 48, 96, 102,
  103, 192, 383, 384, 385 and 768, with two activation sets per M alternated in place:
  - the GEMM's output against fp32 math on the dequantised operands, element by element,
    within a BF16 step and the fp32 accumulation error;
  - `y` against the sum of the ranks' GEMM outputs, element by element, within the
    wire's bound as above, and against fp32 math within aiter's gates (mean relative
    error <= 0.003, isclose at 1e-2 on >= 95%);
  - the quant against aiter's `dynamic_mxfp8_quant`, bit for bit;
  - the ranks' agreement;
  - repeated calls, a CUDA graph holding every plan, and the calls after a 2^32 counter
    preset, each against the eager bytes of its own set;
  - garbage padding rows.

## Origin

This op comes from an automated optimisation run of the cco-fusion harness case
`gemm_ar_flash_decode_tp4`, in kawhil-amd/mori-harness:
- **Records:** branch `xiangch/gemm-ar-flash-decode-tp4-base`, under
  `tools/cco/harness/cases/gemm_ar_flash_decode_tp4/run1/`.
- **Prototype:** branch `xiangch/gemm-ar-flash-decode-tp4-1`, at
  `benchmark/cco/fused/gemm_ar_flash_decode_tp4/op_tp4.py:ArqTp4R4Op` ("r10-early").

`ar_quant.hip` keeps only the prototype's r10-early kernels. Built for gfx950, their ISA is
identical to the prototype's, instruction for instruction, except for one bound the prototype
lacked: the two-shot re-arms only the positions inside its inbox slot (`pos < max_part`).
