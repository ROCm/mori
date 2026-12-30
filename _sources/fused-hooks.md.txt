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
| gemm_a2a | `kernels_fused` (ptpc, blockscale, mxfp8), `kernels_fused_bf16` and `kernels_fused_bf16_4w` (BF16, 8 and 4 waves) | `kernels_triton` (ptpc, blockscale, mxfp8) |
| ag_gemm | `kernels` (ptpc) | `kernels_triton` (ptpc) |
| a2a_gemm | `kernels` (ptpc), `kernels_bf16` and `kernels_bf16_4w` (BF16, 8 and 4 waves) | `kernels_triton` (ptpc) |

A Triton kernel takes the formats its FlyDSL counterpart takes, the same
window and the same launch signature, so the two multiply the same operands
into the same C. The benchmarks pick one with `--gemm-impl flydsl|triton`. The
Triton GEMMs are tuned open-source kernels (ROCm aiter's), copied unchanged
except for the hook calls, and run their own tuned launch configurations. On
gfx950 the ptpc GEMMs of gemm_ar, gemm_a2a, a2a_gemm and ag_gemm run a
256x256x128 tile instead where the op's layout takes it, its tiles fill their
waves on the GPU's CUs to 80 % or more and K is 1024 or more
(`GFX950_PTPC_CONFIG`, with the LLVM function attributes
`amdgpu-agpr-alloc=0,amdgpu-sched-strategy=iterative-ilp`). Its row tile is
256 rows, so a2a_gemm and gemm_a2a take it only where the layout's row tile is
whole tiles of it, and the gemm_ar and gemm_a2a benchmarks only where it runs
the chunks the table's tile runs; they say when they keep the table's tile for
that.

The mainloop never changes. Only the tile a block computes, where it stores C,
and what it calls after the stores (a producer) or before its first load of A
(a consumer) come from the hooks. The one exception is the all-to-all's
consumer: its A arrives as one K segment per source, each in its own window
slot, so its K loop points A (and B's K columns) at each segment in turn.

## Where they live

| | |
|---|---|
| Source | `src/cco/device/cco_fusion_hooks.hpp`, the `cco_fusion_*` functions (SDMA builds, `BUILD_CCO_SDMA=ON`), which `cco_device_wrapper.cpp` includes |
| Registry | `mori.cco.device.ops.CCO_DEVICE_FUNCTIONS`, family `sdma_fusion`: each hook's parameters (names and types), defaults and purity; `FUSION_ABI_VERSION` |
| FlyDSL | `from mori.cco.device.flydsl import _bindings as raw_cco`; `raw_cco.cco_fusion_gemm_ar_tile_done(dc=..., win=..., ...)` |
| Triton | `from mori.ir.triton import cco`; `cco.fusion_gemm_ar_tile_done(dc=..., win=..., ...)`, launched with `extern_libs=cco.get_extern_libs()` |
| Host helpers | `mori.cco.device.fusion`: `Segment`, `chunk_plan_args`, `PRODUCER_FENCES`, `COUNTER_ORDERS`, `compile_hooks` |
| Signatures | `mori.cco.device.fusion_abi`: the keyword binding, the C++ signatures, the ABI check |

## Calling a hook

A hook takes int32 and uint64 scalars, up to 32 of them. The bindings take
them as keywords only, named as the C++ parameters in snake_case
(`mTilesPerChunk` is `m_tiles_per_chunk`). So a call names everything it
passes, and two offsets cannot trade places unnoticed. A keyword that is
wrong or missing fails when the kernel compiles, and the message gives the
hook's signature.

A parameter has a default only where leaving it out turns a feature off: the
second payload segment, the first one's 2D shape, gemm_ar's pipe and compact
layout, gemm_a2a's timeline. Two kinds of keyword stand for several
parameters:

- `seg0` / `seg1` take a `Segment` for the seven `s0_*` / `s1_*` scalars. A
  Segment is a Python value, so FlyDSL kernels can pass one, since they run
  Python while they are traced. A Triton kernel passes the scalars.
- `plan` takes a chunk plan's sizes for `plan0` .. `plan3`.

Pass the operator's layout (window offsets, tile counts, chunk sizes) as
compile-time constants. After the bitcode is inlined they fold, and the
hooked kernel compiles to what a hand-written copy of the protocol would.

The registry and the C++ must agree, and `tests/python/cco/test_fusion_hooks.py`
checks that they do. A change to a signature, or to what an argument means,
bumps the ABI version: `CCO_FUSION_ABI_VERSION` in the C++ and
`FUSION_ABI_VERSION` in `ops.py`. The test records each version's signatures,
so a signature that changes without a bump fails it. The bitcode carries its
version in a function name (`cco_fusion_abi_v2`). A binding checks it before
its first call into that bitcode, so a stale bitcode (`MORI_CCO_BC`, a
prebuilt one) is refused rather than called with misplaced arguments. A
parameter added later gets the default that keeps the old behaviour, so the
existing calls stay valid.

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
   - The exception is `cco_fusion_a2a_gemm_wait_band`, which is **wave-level**:
     every wave calls it before its first load of a remote K segment, and it
     has no barrier inside.

A consumer's gate comes before any load of the operand it guards, so a
compiler that hoists loads above calls would break it. The hooks' acquire is
a fence inside the inlined code, which LLVM does not move loads across. The
test of a new consumer is its negative control: drop the gate, and the
validation must fail (`bench_ag_gemm.py` or `bench_a2a_gemm.py` with
`--gemm-impl triton --no-gate`).

A gate inside the K loop is another matter. `cco_fusion_a2a_gemm_wait_band` guards
one K segment's loads, and Triton's software pipeliner issues a later
iteration's loads before that iteration's body runs, ahead of its gate. A
Triton consumer gates per tile (`a2a_gemm_wait_tile`), before the mainloop.

## The hooks per operator

| Operator | Walk | Before the mainloop | After the C stores |
|---|---|---|---|
| GEMM + all-reduce / reduce-scatter (`gemm_ar`) | `gemm_ar_tile_m` / `_n` | | `gemm_ar_tile_done` |
| GEMM + all-gather (`gemm_ag`) | `rowmajor_tile_m` / `_n` | `credit_begin` | `gemm_ag_tile_done` |
| GEMM + all-to-all (`gemm_a2a`) | `gemm_a2a_tile_m` / `_n`, or `sched_code` (a host-built order) | `credit_begin` | `gemm_a2a_tile_done` |
| all-gather + GEMM (`ag_gemm`) | `ag_gemm_tile_m` / `_n` | `ag_gemm_epoch`, `ag_gemm_post` (block 0 posts), then `ag_gemm_wait_tile` | |
| all-to-all + GEMM (`a2a_gemm`) | `a2a_gemm_tile_m` / `_n` | `a2a_gemm_post`, then `a2a_gemm_wait_tile` (per tile) or `a2a_gemm_wait_band` (per K segment, wave-level) | `a2a_gemm_drain` |

All names carry the `cco_fusion_` prefix. One hook per role and operator,
whose arguments cover the operator's options:

- `gemm_ar_tile_done`: chunks with a short last one (`chunk_bands`), relaxed rows
  (a slice that is not whole row tiles: a tile holding rows of two
  destinations counts on both), pipe groups (`pipe_groups`), the counter's
  ordering (`atomic_order`, as `COUNTER_ORDERS`) and the compact receive
  layout.
- `gemm_ag_tile_done`: the producer fence (`fence`, as `PRODUCER_FENCES`) and
  `post="lanes"` or `"serial"`.
- `gemm_a2a_tile_done`: an even or uneven chunk plan (`chunk_plan_args`), either
  counter ordering (`ctr_order`), the timeline stamps, and the producer fence
  (`fence`, as `PRODUCER_FENCES`; ABI v2). Its default, `leader`, keeps v1's
  behaviour, the publication for cached C stores. `gemm_a2a`'s FlyDSL kernels
  store their staged C write-through and pass `none`.
- `ag_gemm_wait_tile`: keyed by the row tile, so it serves the hook's walk and a
  GEMM's own order alike.

## The payload

A tail or a poster moves a payload it does not interpret: up to two segments
per chunk, typically C and its scales. Segment `s` of chunk `c` to peer `p`
moves `width` bytes x `height` rows, row pitch `pitch`, from window offset
`src + p*src_peer + c*chunk` to `dst + c*chunk`. One row is a plain put, more
rows a 2D put.

```python
from mori.cco.device.fusion import Segment

data = Segment(src=in_off, src_peer=slice_bytes, dst=recv_off,
               chunk=chunk_bytes, width=chunk_bytes)
scales = Segment(src=scale_off, src_peer=scale_slice, dst=recv_scale_off,
                 chunk=scale_chunk, width=scale_chunk)
raw_cco.cco_fusion_gemm_ar_tile_done(..., seg0=data, seg1=scales)  # FlyDSL
```

A Triton kernel passes the fourteen scalars instead: `s0_src`, `s0_src_peer`,
`s0_dst`, `s0_chunk`, `s0_width`, `s0_height`, `s0_pitch`, then the same for
`s1`. `segment_args(data, scales)` gives them in that order.

The same tail moves bf16 C, fp8 C with its per-row scales, or a blockscale
band. A K-block-major scale band is one run of `rows * 4` bytes per K block,
`M * 4` bytes apart: `Segment(..., width=rows * 4, height=k_blocks,
pitch=m * 4)`. A new format is a new description, not a new hook.

## A producer in Triton

`mori.ops.gemm_ar.kernels_triton_bf16` attaches its Triton GEMM to the
all-reduce in three calls:

```python
pid = tl.program_id(0)
pid_m = cco.fusion_gemm_ar_tile_m(linear=pid, n_blocks=num_pid_n, ws=WS, rank=RANK,
                                  m_tiles_per_peer=M_TILES_PER_PEER)   # the walk
pid_n = cco.fusion_gemm_ar_tile_n(linear=pid, n_blocks=num_pid_n)
# ... the GEMM's own mainloop over (pid_m, pid_n) ...
tl.store(c_ptrs, c)                       # C: this rank's input region of the window
cco.fusion_gemm_ar_tile_done(
    dc=dev_comm, win=win, block_m=pid_m, rank=RANK,
    m=WS * SLICE_ROWS, slice_rows=SLICE_ROWS, block_rows=BLOCK_SIZE_M,  # the rows
    n_blocks=num_pid_n, m_tiles_per_chunk=M_TILES_PER_CHUNK, chunks=CHUNKS,
    counter_off=COUNTER_OFF, lock_off=LOCK_OFF, queues=QUEUES, emit_put=EMIT_PUT,
    ctr_order=3,                          # acq_rel; no pipe, no compact layout
    s0_src=IN_OFF, s0_src_peer=SLICE_BYTES, s0_dst=RECV_OFF,  # C; no second segment
    s0_chunk=CHUNK_BYTES, s0_width=CHUNK_BYTES,
)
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

## Trying a changed hook

A protocol change is a change to the hooks' C++. To measure one without
rebuilding mori, `mori.cco.device.fusion.compile_hooks` builds a changed copy
of `cco_fusion_hooks.hpp` into a bitcode of its own, with every hook's name
prefixed. The copy's bindings come from its own signatures. A kernel that
calls them links that bitcode next to the installed one. FlyDSL and Triton
link per kernel, so one process can run the operator on the installed hooks
and a copy of its kernel on the changed ones: a same-process A/B of the
protocol.

```python
from mori.cco.device.fusion import compile_hooks

hooks = compile_hooks("cand/cco_fusion_hooks.hpp")  # a copy, changed

# FlyDSL: hooks.flydsl in place of raw_cco
hooks.flydsl.cco_fusion_gemm_ar_tile_done(dc=dev_comm, win=win, ...)

# Triton: the kernel reads the module as a global; the launch links both bitcodes
H = hooks.triton
...
H.fusion_gemm_ar_tile_done(dc=dev_comm, win=win, ...)    # in the @triton.jit kernel
kernel[grid](..., extern_libs=hooks.extern_libs())
```

- The copy may change any hook's body, add or drop parameters and add hooks.
  A hook it keeps has the defaults of the parameters it still has, and the
  registry's purity only while its parameters and their types are the
  registry's. Any other hook is impure, and a new hook has no defaults.
- A compiler may hoist, merge or drop a call to a pure hook (Triton does). A
  hook whose body gains a side effect under the same signature needs
  `compile_hooks(..., pure={"gemm_a2a_tile_m": False})`.
- Only the hooks are renamed. The copy may add helpers that are `static`,
  inline or in an anonymous namespace, but no other function with external
  linkage: its name would collide with the installed bitcode's, and the build
  refuses it.
- The headers stay the installed ones. The exception is a
  `cco_device_common.hpp` beside the copy, which replaces that one. A change
  to `cco.hpp` or another header needs a rebuild of mori.
- `compile_hooks` reads the copy once. The bindings and the bitcode both come
  from that text, though the bitcode is built later, at a kernel's first
  call: an edit to the file afterwards takes a new `compile_hooks`.
- The bitcode is cached by the content of the copy, the headers beside it
  and the installed headers. The build refuses any other header from the
  copy's directory tree or mori's sources, since the cache would not see it
  change: keep the copy in a directory of its own. A compile error raises,
  with the compiler's output on stdout.
- An unchanged copy compiles each hook to the same IR as the installed
  bitcode does, so its kernels match the installed ones.

## What the hooks do not cover

- `gemm_ar`'s direct LSA transport (`fused-lsa`) moves the bytes with the
  GEMM's own stores into peers' memory. That is another protocol, and it
  keeps its own tail.
- The gfx1250 operators' GEMMs also store C straight into the owning rank's
  window, and keep their barriers in a separate kernel. Attaching them needs
  an address hook (which rank and offset a tile goes to) rather than a tail.
