# Attaching your own GEMM: the fusion hooks

Every fused operator on these pages is a GEMM plus a communication protocol: a
tile order, counters that decide when a chunk of C is complete, credits and
flags between ranks, and the copy-engine puts that move the chunk. The
protocol does not depend on the GEMM, so it is written once, as device
functions in the CCO bitcode, and a GEMM in any language that can call
external device functions attaches to it with a few calls.

Every operator has its GEMM in two kernel languages, FlyDSL and Triton, both
on the hooks. The modules are under `mori.ops.<operator>`:

| Operator | FlyDSL | Triton |
|---|---|---|
| gemm_ar / gemm_rs | `kernels_fused` (ptpc, blockscale, mxfp8), `kernels_fused_bf16` | `kernels_triton_fp8` (ptpc, blockscale, mxfp8), `kernels_triton_bf16` |
| gemm_ag | `kernels_fused` (ptpc, blockscale, mxfp8), `_gemm_a16w16_8wave` (BF16) | `kernels_triton` (ptpc, blockscale, mxfp8, BF16) |
| gemm_a2a | `kernels_fused` (ptpc, blockscale, mxfp8) | `kernels_triton` (ptpc, blockscale, mxfp8) |
| ag_gemm | `kernels` (ptpc) | `kernels_triton` (ptpc) |
| a2a_gemm | `kernels` (ptpc) | `kernels_triton` (ptpc) |

A Triton kernel takes the formats its FlyDSL counterpart takes, the same
window and the same launch signature, so the two multiply the same operands
into the same C. The benchmarks pick one with `--gemm-impl flydsl|triton`. The
Triton GEMMs are tuned open-source kernels (ROCm aiter's), copied unchanged
except for the hook calls, and run their own tuned launch configurations.

The mainloop never changes. Only the tile a block computes, where it stores C,
and what it calls after the stores (a producer) or before its first load of A
(a consumer) come from the hooks. The one exception is the all-to-all's
consumer: its A arrives as one K segment per source, each in its own window
slot, so its K loop points A (and B's K columns) at each segment in turn.

## Where they live

| | |
|---|---|
| Source | `src/cco/device/cco_device_wrapper.cpp`, the `cco_fusion_*` functions (SDMA builds, `BUILD_CCO_SDMA=ON`) |
| Registry | `mori.cco.device.ops.CCO_DEVICE_FUNCTIONS`, family `sdma_fusion`: name, argument types, purity |
| FlyDSL | `from mori.cco.device.flydsl import _bindings as raw_cco`; `raw_cco.cco_fusion_ar_tile_done(...)` |
| Triton | `from mori.ir.triton import cco`; `cco.fusion_ar_tile_done(...)`, launched with `extern_libs=cco.get_extern_libs()` |
| Host helpers | `mori.cco.device.fusion`: `Segment`, `segment_args`, `chunk_plan_args`, `PRODUCER_FENCES`, `COUNTER_ORDERS` |

Every argument is an `int32` or a `uint64` scalar. Pass the operator's layout
(window offsets, tile counts, chunk sizes) as compile-time constants: after
the bitcode is inlined they fold, and the hooked kernel compiles to what a
hand-written copy of the protocol would.

## The contract

1. **The tile.** A walk hook maps the block index to `(block_m, block_n)`.
   It is a performance choice, not a correctness one: every tail and gate is
   keyed by the tile, so a GEMM may keep its own order (an XCD swizzle, a
   stripe, a grouped order) and call only the tail or the gate. The walk
   hooks give the order each operator was tuned with: destinations rotated by
   rank and chunk-major (all-reduce, all-to-all), or this rank's rows first and
   then the bands in arrival order (all-gather + GEMM).
2. **Where C goes.** The host points C at the window region the operator
   publishes from (the all-reduce's input region, the all-gather's own receive
   slot, the all-to-all's staging slab). Nothing in the kernel changes.
3. **The calls.**
   - A producer calls the tail hook after it has issued its stores of the
     tile's C.
   - A consumer calls the gate before the tile's first load of A or of A's
     scales.
   - Both are **block-cooperative**: every thread of the workgroup calls the
     hook, with the same arguments. The hook retires the stores itself
     (`s_waitcnt vmcnt(0)` and a barrier, with a memory clobber, so the
     caller's compiler cannot sink a store past it), elects the threads that
     count or post, and ends with a barrier.
   - The exception is `cco_fusion_a2ag_wait_band`, which is **wave-level**:
     every wave calls it before its first load of a remote K segment, and it
     has no barrier inside.

A consumer's gate comes before any load of the operand it guards, so a
compiler that hoists loads above calls would break it. The hooks' acquire is
a fence inside the inlined code, which LLVM does not move loads across. The
test of a new consumer is its negative control: drop the gate, and the
validation must fail (`bench_ag_gemm.py` or `bench_a2a_gemm.py` with
`--gemm-impl triton --no-gate`).

A gate inside the K loop is another matter. `cco_fusion_a2ag_wait_band` guards
one K segment's loads, and Triton's software pipeliner issues a later
iteration's loads before that iteration's body runs, ahead of its gate. A
Triton consumer gates per tile (`a2ag_wait_tile`), before the mainloop.

## The hooks per operator

| Operator | Walk | Before the mainloop | After the C stores |
|---|---|---|---|
| GEMM + all-reduce / reduce-scatter (`gemm_ar`) | `ar_tile_m` / `_n` | | `ar_tile_done` |
| GEMM + all-gather (`gemm_ag`) | `rowmajor_tile_m` / `_n` | `credit_begin` | `ag_tile_done` |
| GEMM + all-to-all (`gemm_a2a`) | `a2a_tile_m` / `_n`, or `sched_code` (a host-built order) | `credit_begin` | `a2a_tile_done` |
| all-gather + GEMM (`ag_gemm`) | `agg_tile_m` / `_n` | `agg_epoch`, `agg_post` (block 0 posts), then `agg_wait_tile` | |
| all-to-all + GEMM (`a2a_gemm`) | `a2ag_tile_m` / `_n` | `a2ag_post`, then `a2ag_wait_tile` (per tile) or `a2ag_wait_band` (per K segment, wave-level) | `a2ag_drain` |

All names carry the `cco_fusion_` prefix. One hook per role and operator,
whose arguments cover the operator's options:

- `ar_tile_done`: chunks with a short last one (`chunk_bands`), relaxed rows
  (a slice that is not whole row tiles: a tile holding rows of two
  destinations counts on both), pipe groups (`pipe_groups`), the counter's
  ordering (`atomic_order`, as `COUNTER_ORDERS`) and the compact receive
  layout.
- `ag_tile_done`: the producer fence (`fence`, as `PRODUCER_FENCES`) and
  `post="lanes"` or `"serial"`.
- `a2a_tile_done`: an even or uneven chunk plan (`chunk_plan_args`), either
  counter ordering (`ctr_order`), and the timeline stamps.
- `agg_wait_tile`: keyed by the row tile, so it serves the hook's walk and a
  GEMM's own order alike.

## The payload

A tail or a poster moves a payload it does not interpret: up to two segments
per chunk, typically C and its scales. Segment `s` of chunk `c` to peer `p`
moves `width` bytes x `height` rows, row pitch `pitch`, from window offset
`src + p*src_peer + c*chunk` to `dst + c*chunk`. One row is a plain put, more
rows a 2D put.

```python
from mori.cco.device.fusion import Segment, segment_args

data = Segment(src=in_off, src_peer=slice_bytes, dst=recv_off,
               chunk=chunk_bytes, width=chunk_bytes)
scales = Segment(src=scale_off, src_peer=scale_slice, dst=recv_scale_off,
                 chunk=scale_chunk, width=scale_chunk)
args = segment_args(data, scales)   # fourteen ints, the hooks' last arguments
```

The same tail moves bf16 C, fp8 C with its per-row scales, or a blockscale
band. A K-block-major scale band is one run of `rows * 4` bytes per K block,
`M * 4` bytes apart: `Segment(..., width=rows * 4, height=k_blocks,
pitch=m * 4)`. A new format is a new description, not a new hook.

## A producer in Triton

`mori.ops.gemm_ar.kernels_triton_bf16` attaches its Triton GEMM to the
all-reduce in three calls:

```python
pid = tl.program_id(0)
pid_m = cco.fusion_ar_tile_m(pid, num_pid_n, WS, RANK, M_TILES_PER_PEER)   # the walk
pid_n = cco.fusion_ar_tile_n(pid, num_pid_n)
# ... the GEMM's own mainloop over (pid_m, pid_n) ...
tl.store(c_ptrs, c)                       # C: this rank's input region of the window
cco.fusion_ar_tile_done(dev_comm, win, pid_m, RANK,
                        WS * SLICE_ROWS, SLICE_ROWS, BLOCK_SIZE_M, num_pid_n,  # the rows
                        M_TILES_PER_CHUNK, CHUNKS, COUNTER_OFF, LOCK_OFF, QUEUES, EMIT_PUT,
                        3, 0, 0, 0,  # acq_rel counter, no pipe, no compact layout
                        IN_OFF, SLICE_BYTES, RECV_OFF, CHUNK_BYTES, CHUNK_BYTES, 1, 0,  # C
                        0, 0, 0, 0, 0, 0, 0)  # no second segment
```

The launch signature and the window are the FlyDSL kernel's, so the phases
after the GEMM and the operator around it do not change.

## Checking an attachment

- **Bits.** The GEMM decides the arithmetic, so a GEMM with the same tile
  and accumulation order gives the same output whatever order the tiles run
  in. The benchmarks print `OUTHASH` per rank with `--print-hash`. A copied
  kernel unfused must match its original bit for bit
  (`benchmark/cco/flydsl/gemm_ar/check_triton_kernels.py` does this for the
  Triton kernels), and its fused run must match its own split run.
- **Races.** Validate a consumer back to back with a held rank
  (`--back-to-back`), and keep a negative control that removes the gate.
- **The arithmetic.** `tests/python/cco/test_fusion_hooks.py` mirrors the
  hooks' index arithmetic in Python. It checks that every walk visits each
  tile once, in the order its operator needs. It checks that every counter's
  target is the number of tiles that count on it, so the last arrival posts.
  With a GPU, it compares the device hooks with the mirrors.

## What the hooks do not cover

- `gemm_ar`'s direct LSA transport (`fused-lsa`) moves the bytes with the
  GEMM's own stores into peers' memory. That is another protocol, and it
  keeps its own tail.
- The gfx1250 operators' GEMMs also store C straight into the owning rank's
  window, and keep their barriers in a separate kernel. Attaching them needs
  an address hook (which rank and offset a tile goes to) rather than a tail.
