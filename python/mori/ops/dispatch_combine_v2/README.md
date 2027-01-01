# cco MoE dispatch / combine (ops v2)

MoE dispatch + combine built on **mori-cco**: intranode (single-node, EP8) over
the flat symmetric LSA VA, and internode (multi-node, e.g. 2×8) over CCO/GDA
RDMA. One op class, `EpDispatchCombineOp`, behind two interchangeable kernel
backends:

- **flydsl** (the default except on gfx125x): FlyDSL device kernels, the full
  feature set (gather + scatter combine, fp8/fp4, quant, StdMoE, per-token
  scales, routing replay). Intranode only.
- **hip** (the default on gfx125x): C++/HIP kernels JIT-compiled by the v2 JIT
  framework. Gather combine in bf16/fp32. With a `quant_type`, a quantized
  combine: a scatter combine on gfx942/gfx950 and the push combine on gfx125x
  (see "Combine quant types"). On gfx942/gfx950 a `max_total_recv_tokens` below
  the worst case drops the slots past it, as FlyDSL does, `dispatch(...,
  routing=handle)` replays a handle's slots, and `combine_mode="scatter"` without
  a quant type runs an unquantized bf16/fp32 scatter combine. On gfx1250 also a bf16
  push combine (see "HIP V2 configuration interface" below). The dispatch leg also
  carries fp8 and fp4 (transport only — it moves an already-quantized payload).
  A dedicated gfx125x TDM body is selected by arch. On gfx942/gfx950 it also
  serves `local_expert_count()` and bf16 StdMoE (gather combine). **The only backend with an
  internode path** (bf16/f32/fp8, plus packed fp4 dispatch with bf16/fp32
  combine; no quant/StdMoE/scatter). Works on a machine with no FlyDSL. See
  `docs/MORI_JIT_V2_DESIGN.md`.

The hip backend has two kernel families of its own, each switched on by the op
because it needs host resources the v2 kernels do not:

| switch | family | moves bytes with | host resources |
|---|---|---|---|
| (none) | v2 intranode / internode (`internode_kernel` picks v2 or v2_ll) | peer stores; GDA RDMA across nodes | the arena; internode also a device communicator with QPs |
| `async_ll=True` | AsyncLL: split send/recv calls | ccoSdma (or peer stores) on a node, GDA RDMA across nodes | a device communicator with SDMA queues and GDA |
| `v2_sdma=True` | v2_sdma: one node, the v2 recv views, every byte by SDMA | ccoSdma only | a device communicator with SDMA queues only (`MORI_ENABLE_SDMA=1`) |

See `docs/api/communication.rst` ("v2 SDMA kernel family") for v2_sdma.

Select with `cfg.kernel_backend` or `MORI_V2_KERNEL_BACKEND`; unset, it is hip on
gfx125x and flydsl elsewhere. Same-node peer addresses are computed in-kernel
over the flat LSA VA, no host P2P tables; a peer on another node is reached with
GDA RDMA. Reference =
ROCm/FlyDSL PR #522 (`dispatch_combine_intranode_{kernel,op}.py`).

Supported token dtypes: **bf16**, **f32**, **fp8** (gather-only; OCP e4m3 on
gfx950, e4m3**fnuz** max 240 on gfx942) and **fp4** (e2m1, gather-only;
FlyDSL's fp4 conversion is **gfx950 and gfx1250** only — the conversion
intrinsics don't exist on gfx942. The two differ: gfx950 uses the pair-at-a-time
`cvt_scalef32_pk_*_fp4` family, gfx1250 a single pack-of-8 per i32, so
`_accum_funcs` branches on `WAVE`. The hip backend's packed fp4 dispatch is
transport only and also runs on gfx942).
Combine: gather (UseP2PRead) **and** scatter (`_nop2p`); weighted combine
(`out_weights`); StdMoE (ConvertDispatchOutput / ConvertCombineInput, standalone
+ wired into the op); fp8 combine-wire **quant** (`fp8_blockwise`,
scatter-only — distinct from the plain fp8 token dtype, which keeps a bf16
external payload); per-token scales forwarding;
`max_total_recv_tokens` cap; mori-parity host op-layer + per-device,
dtype-aware tuning table. Not done: `skip_stage1` (FlyDSL-only).

This is a real package: `from mori.ops.dispatch_combine_v2 import
EpDispatchCombineConfig, EpDispatchCombineOp`. Importing it pulls in **no** kernel
backend — the base and config live in `dispatch_combine_op.py`; each backend is imported
lazily, only when selected, so the package imports without FlyDSL installed.

## Layout

| file | role |
|---|---|
| `dispatch_combine_op.py` | backend-agnostic base + entry: `EpDispatchCombineConfig`, `EpDispatchCombineOp` (backend selector + shared dispatch/combine/reset/lifecycle), `EpDispatchRoutingHandle`, `KernelSet` |
| `flydsl_backend.py` | **flydsl** backend subclass (`EpDispatchCombineOpFlyDSL`): arena layout + FlyDSL kernel binding for the full feature set |
| `hip_backend.py` | **hip** backend subclass (`EpDispatchCombineOpHip`): arena layout + C++/JIT plan binding (gather; scatter and push combines per arch); rejects unsupported configs at construction. Holds the internode path too — device communicator, per-geometry plan sets for the `copystaging`/`dispatch{,_ll}` and `combinesync`/`combine{,_ll}`/`combineall` pass sequences, and its own unsupported-config gate |
| `ep_plans.py` | EP-specific shim: loads `libmori_ops_v2.so` and exposes `EpDispatchPlan`/`EpCombinePlan`. The generic ctypes binding it calls lives in `mori.jit.v2.plan_api` (the plan_api C ABI), not here. A gfx125x `EpDispatchPlan` whose caller binds no `staging_base` gets one at its first launch, shared by the unbound plans of its layout, with a `FutureWarning`; instead, allocate `info["stagingBytes"]` bytes once, keep them alive, and `bind(staging_base=buf)` on every dispatch plan (a tensor is checked against that size and held; an int address is taken on trust). Sizes come from the plans: `EpDispatchPlan.describe(**request)` / `EpCombinePlan.describe(...)` return the info a plan would report without compiling it, and `arena_regions(*infos, region_names=...)` turns their `region.<stem>` keys into a `SymmArena` region list; binding checks an arena that has `size()` |
| `quant_types.py` | the combine quant type names, what each resolves to on this arch, and the format each names (see "Combine quant types") |
| `symm_arena.py` | `SymmArena`: one cco-LSA window carved into named regions |
| `internode_regions.py` | `internode_regions(cfg)`: the internode op's `SymmArena` region list — 17 named `(name, nbytes)` regions (16 plus `out_scales` when scales are on), in v1's allocation order and transcribed from what `EpDispatchCombineHandle` allocated |
| `flydsl_prims.py` | FlyDSL device primitives: system atomics / ordered stores / fences / volatile-spin waits |
| `intranode_kernels.py` | FlyDSL kernel factories: `make_dispatch` (+scales/replay), `make_combine` (gather) / `make_combine_scatter` (`_nop2p`, bf16/f32/fp8/fp4), `make_convert_dispatch_output` / `make_convert_combine_input` (StdMoE), `make_local_expert_count` |
| `tuning_configs.py` | **flydsl** kernel geometry: per-(world,hidden,topk) block/warp lookup |
| `hip_tuning_configs.py` | **hip** configuration selection: `resolve_schedule(cfg)` returns `ScheduleEntry` rows for both intra and inter. Each phase has a `KernelConfig(family, block_num, warp_per_block, rdma_block_num, load_first, active_qps)`. Inter reads its CSV table; intra reads the `IntraNodeV2` table first and falls back to Python tables per phase, whose dispatch half is keyed by `dispatch_dtype_str` (bf16/fp8/fp4) and combine half by `quant_type`. File names come from `v2_table_filename()`; `read_v2_table()` / `write_v2_table()` parse, check and write the tables, and `save_internode_result()` merges a tuning result by selector |
| `tuning_configs/*.csv` | V2 rules, one CSV per GPU model, kernel and EP size holding both phases: `{arch}_{model}_{kernel}_ep{n}.csv`, e.g. `gfx950_mi355x_InterNodeV2_ep16.csv`. Kernels are `InterNodeV2`, `InterNodeV2LL` and `IntraNodeV2`; `--cmd tuning --tuning-save` merges a rule into them. Columns and how the shipped rows were measured: [tuning_configs/README.md](tuning_configs/README.md) |

## Combine quant types

A quantized combine sends each expert row as fp8 or e2m1 elements plus
per-group scales. `quant_type` names the format:

| `quant_type` | elements | scale |
|---|---|---|
| `fp8_blockwise_1x32` | fp8 | one E8M0 per 32 elements (MXFP8) |
| `fp4_blockwise_1x32` | e2m1 | one E8M0 per 32 elements (MXFP4) |
| `fp8_blockwise_1x128` | fp8 | one f32 per 128 elements |
| `fp4_blockwise_1x128` | e2m1 | one f32 per 128 elements |
| `fp8_blockwise` / `fp4_blockwise` | as above | the arch's default group: 1x32 on gfx125x, 1x128 elsewhere |
| `fp4_blockwise_fp32` | | the old name of `fp4_blockwise_1x128` |

fp8 is the arch's own: e4m3fnuz on gfx942 (largest value 240), e4m3fn on gfx950
and gfx125x (448); e2m1's largest value is 6. A 1x128 scale is the block's amax
over the element's largest value, so every block spans the whole element range
(a block whose amax is below that value times 2^-126 keeps scale 1); a 1x32 E8M0
scale is the smallest power of two that brings the group's amax within it
(`quant_types.e8m0_round_up`). The config stores the explicit name: after
construction `cfg.quant_type` reads `fp8_blockwise_1x128` on a gfx942 config built
with `fp8_blockwise`. `fp8_blockwise` and `fp4_blockwise` need the GPU arch; when it
cannot be read, the config refuses them and asks for the explicit name.

A backend that does not serve the resolved format refuses the config when the
op is built, naming the arch and what it serves; nothing falls back to another
format. `supported_quant_types(backend=None, arch=None)` returns the names a
backend accepts on an arch, each mapped to its explicit format, without building
an op. What each backend serves:

| backend | gfx942 | gfx950 | gfx125x |
|---|---|---|---|
| flydsl | `fp8_blockwise_1x32`, `fp8_blockwise_1x128` (scatter) | as gfx942 | none |
| hip | `fp8_blockwise_1x32`, `fp8_blockwise_1x128` (scatter) | as gfx942, plus `fp4_blockwise_1x32`, `fp4_blockwise_1x128` | `fp8_blockwise_1x32`, `fp4_blockwise_1x32`, `fp4_blockwise_1x128` (push) |

The scatter combines quantize each expert row on the rank that computed it and
write it into a landing row on the token's own rank; after one barrier that rank
dequantizes and sums its rows. Both need a bf16 combine and a `hidden_dim` that
is a multiple of 128.

AsyncLL (`async_ll=True`, hip) also serves `fp8_blockwise_1x32` and
`fp8_blockwise_1x128` on gfx942/gfx950, with its own gather combine rather than a
scatter: combine SendCopy quantizes each expert row into its staging slot, the SDMA
transfer moves the fp8 row and its scales, and combine RecvCopy dequantizes and
sums. Same codec, same bf16 combine and `hidden_dim % 128` rules; SDMA transport
on one node only, and not with the segmented receive layout (which sends the
expert output in place). `supported_quant_types()` reports the intranode
combines only. Plan field: `combineQGroup` (32 or 128) on the AsyncLL combine
passes.

Plan requests name the format with fields, not these strings: `combine_fp8` and
`combine_fp4` select the 1x32 push combine, and `combine_fp4_f32_scale` turns
the fp4 one into 1x128. `combine_scatter_q_group` (32 or 128) selects the
gfx942/gfx950 scatter combine, and `combine_scatter_fp4` makes its elements e2m1;
`combine_scatter_plain` selects the unquantized one.

## gfx125x dispatch: slot reservation

The slot allocator word lives in the cco window, and the blocks of a rank
reserve their slots together: each block adds its token count for
every destination, this rank included, into the rank's total for it, and the last
block to arrive reserves the total with one RMW on that destination's word and
publishes the first slot to the others. In the window the RMWs on one word
serialize, so a rank makes one per destination per call instead of one per block.
The blocks meet in a few hundred bytes of a `__device__` array in the dispatch
kernel's own module, so neither the arena nor the caller allocates anything for it.

At 8 ranks or fewer there is no RMW. `tok_off` also holds, from byte 256, a count
table of a word per source and destination: the last block of a rank stores its
total for p into p's word of its own row in the table of every higher-numbered
rank, and each block takes as its first slot on p the sum of the totals the
lower-numbered ranks stored into its own table. p's rows then run in source rank
order, the same on every call, and no block waits on a fabric round trip. A rank
clears its table at the end of the call; a lower rank stores the next call's row
only after the combine between the two calls.

A call small enough to give every block at most 8 warp work units (512 tokens on
the default 64 × 16 geometry at top-k 6) is spread over all the blocks instead of
filling the low half: block b takes units [8b, 8b + 8) on its first 8 warps. Where
the payload pass walks the token map, the warps left without a token then send all
of the metadata, so the token warps go straight to the payload. Geometries with at
most 8 warps per block, such as EP4's tuned 64 × 8, keep the plain map.

## Fault tolerance

`peer_wait_timeout_ms` (flydsl backend, intranode; default 0 waits forever)
bounds the three waits on a peer: the dispatch count signal in both directions
and the combine cross-device barrier. A wait that runs out marks the peer in the
op's fault mask. A masked peer is not waited on again and gets no more tokens.

The mask is each rank's own verdict, and the peer is not told. A peer that is
gone stays out. A peer that was only late (a host stall, a first-use JIT compile)
keeps stepping against ranks that have stopped counting its tokens, and both
sides then return wrong rows. So:

- A set bit on any rank invalidates that step and every later one on every
  rank, the late one included, until all of them have called `recover()`. The
  caller carries that verdict between ranks (`any_peer_masked()` is the local
  half); a collective here would wait on the rank that is gone.
- The timeout must exceed the longest legitimate skew between ranks, warm-up
  included. Under a framework with its own hang detection that restarts the
  whole world, either set it above that framework's step timeout, so the
  framework acts first, or check `any_peer_masked()` after every step.
- A replay `dispatch(..., routing=handle)` is refused if a peer has been masked
  since the handle was made: its cached routing still sends to that peer. A
  handle made with the peer already masked replays as usual, so a world that
  keeps a dead rank masked can go on replaying. A handle rebuilt with
  `from_tensors` needs the original's `peer_fault_mask` passed along for that.
  The check reads the mask back, so with a timeout set a replay dispatch waits
  for the stream. Combine is not checked.
- Every live rank must hold the same mask at each step. A rank still waiting on
  a peer the others skip is a full timeout late to them, and they mask it. So
  `update_mask_buffer` and `clean_mask_buffer` go on every live rank between
  the same two steps.
- A cold first step (bitcode build and JIT) can take tens of seconds. Run a
  warm-up step and clear the mask before relying on it.

Calls:

- `query_mask_buffer(mask)` copies the mask (int32, `world_size` long, 1 =
  masked); `update_mask_buffer(rank, masked)` and `clean_mask_buffer()` edit it.
  `reset()` and `recover()` both keep it.
- `recover()` is `reset()` without its barrier, which a dead rank would never
  join. Before the first rank calls it, every live rank must have stopped
  launching dispatch and combine and its last kernels must have finished; no
  rank resumes until all have called it. A kernel still running on one rank
  writes into state its peers have already reset, and every later step is then
  wrong with no error and an empty mask.

The hip backend refuses a config with `peer_wait_timeout_ms` set. The deadline
counts the device's steady counter, at the rate
`hipDeviceAttributeWallClockRate` reports when the op is built.

## Low latency

`low_latency` (config field, default `None`) asks for the low-latency kernels,
with the same name and meaning as AITER's v1 flag. `max_num_inp_token_across_ranks`
(`dispatch` keyword, default `None`) is the largest `input.shape[0]` any rank
passes to that call. Pass the same value on every rank: the op checks only that
it lies between this rank's token count and `max_num_inp_token_per_rank`, and a
call where ranks pass different values, or only some pass one, can hang. The
combine of the returned handle reuses it. `EpDispatchRoutingHandle.from_tensors`
takes it as a keyword; where the combine depends on it, `combine` refuses a
rebuilt handle that was not given it (pass `None` for a dispatch without one).

| `low_latency` | `max_num_inp_token_across_ranks` | gfx125x intranode | internode |
|---|---|---|---|
| `True` | given | LL128 if it is `<= max_tok` | `v2_ll` |
| `True` | `None` | LL128 when the capacity is `<= max_tok`; otherwise `dispatch` raises | `v2_ll` |
| `False` | any | the schedule; no LL128 plans are built | `v2` |
| `None` | given | LL128 if it is `<= max_tok` | `v2_ll` if it is `<= internode_auto_ll_max_tokens` |
| `None` | `None` | LL128 only when the capacity is `<= max_tok` | `v2` |

- `max_tok` is the per-rank token limit of the shape's LL128 plans
  (`_LL128_TABLE` in `hip_tuning_configs.py`, 16 to 256). A capacity at or
  below it runs every call on LL128, since no rank can pass more. A shape the
  table does not list takes the row of its world size when the LL128 kernels
  build for it: hidden size 1024 to 8192, topk up to 16 and, for a quantized
  combine, a hidden size that is a multiple of 256. From 16 ranks and topk 12 the
  fp8 landing rings of a large hidden size do not fit in LDS; those run the
  schedule.
- LL128 and the schedule's kernels keep separate call counters, so every rank
  must take the same one in a call. A call whose ranks fall on both sides of
  `max_tok` hangs, which is why the choice follows
  `max_num_inp_token_across_ranks` and never a rank's own token count.
- A `dispatch` without it on an op that has low-latency kernels for small calls
  (gfx125x above `max_tok`, internode `auto`) runs the regular ones and logs a
  warning once per op on rank 0; `low_latency=False` keeps them without it.
- Internode, `True` and `False` are `internode_kernel="v2_ll"` and `"v2"`;
  combining either with the other family raises.
- On GPUs without LL128 (all but gfx125x) `low_latency` does not change the
  intranode kernels, and `True` logs a warning saying so, as it does for a
  gfx125x op with no LL128 plans; AsyncLL stays behind `async_ll`.

## Internode config

There is no kernel-type enum: the internode path is selected by
`gpu_per_node < world_size` (`cfg.is_internode`, i.e. `cfg.nodes > 1`), and only
the **hip** backend implements it.

| field | default | role |
|---|---|---|
| `gpu_per_node` | `None` → `world_size`, i.e. one node | GPUs per physical node; `world_size` must be a positive multiple of it. Setting it smaller is what selects the internode path. It is EP's own idea of a node and is checked against the communicator's LSA team (`lsa_size`, `lsa_rank`) at construction |
| `internode_kernel` | `"auto"` | Which internode kernel family runs. `"v2"` = the general path (chunked, deduplicating, sized for wide tokens); `"v2_ll"` = low latency (no dedup across expert slots, one entry per node per token). They are separate JIT modules, so naming one compiles only that one and it cannot fall back; `"auto"` compiles both and chooses per launch. `low_latency` `True` / `False` sets it to `"v2_ll"` / `"v2"` ([Low latency](#low-latency)) |
| `internode_auto_ll_max_tokens` | `512` | The `"auto"` crossover, compared against the `max_num_inp_token_across_ranks` the dispatch is given (its combine reuses it): `<=` runs `v2_ll`; `>`, or a dispatch without it, runs `v2`. One op therefore alternates as the batch changes. Unrelated to `max_num_inp_token_per_rank`, which is the capacity. Read only when `internode_kernel == "auto"`; must be >= 0. It is one number for every shape: with fp8 dispatch, hidden 3584 and top-16 at EP32 on MI355X, `v2_ll` stays the faster kernel above 512 tokens, so a caller of such a shape names `v2_ll` or raises the crossover |
| `num_qp_per_pe` | `8` | QPs **allocated** per connected peer, fixed for the DevComm's lifetime; at most 64. Unused by intranode kernels |
| `active_qps` | `None` | Pin the **active** count -- how many of the allocated QPs a kernel sends on -- for every bucket and both phases. `None`: the tuning table's count, else `min(2, num_qp_per_pe)` |
| `active_qp_counts` | `None` | Extra counts, e.g. `(1, 2, 4, 8)`, compiled for every bucket geometry so `op.set_active_qps()` can switch to them |

The active count is a compile-time constant of each kernel, chosen like the
geometry: per phase and per token bucket, from the tuning table, so a rank
picks it from its own token count. Ranks therefore may run different counts in
one cycle, and so may a dispatch and the combine that follows it. That is safe
because a combine's contribution to the cross-node barrier does not depend on
its count: every active QP carries one marker behind its data, and the markers
of one combine always sum to the same total (`kCombineBarrierMarkerTotal` in
`ep_internode_cfg.hpp`).

`op.set_active_qps(n)` overrides the count of every bucket, both phases, for the
launches that follow, and `op.set_active_qps(None)` returns to each bucket's own
resolved count (`active_qps` if set, else the table's, else
`min(2, num_qp_per_pe)`); only
counts in `active_qp_counts` can be selected, and selecting one never compiles
or recreates a QP. A sweep pins it per phase instead, as a fourth field of
`MORI_EP_DISP_GEOM` / `MORI_EP_COMB_GEOM` (`block,rdma,warp,active_qps`).
Dispatch drains every QP the op can send on -- its largest active count over
the buckets its token capacity can reach, both phases and `active_qp_counts`,
not the whole allocation -- so QPs only a combine used are still polled once a
cycle, while an op that never goes above two QPs pays for two. AsyncLL sends on
the same resolved count (`active_qps`, else `min(2, num_qp_per_pe)`).

What the barrier still needs is pairing: exactly one combine per dispatch on
every rank. The wait target is the rank's own dispatch count times that fixed
total, so a dispatch without its combine, or a second combine, leaves a peer
waiting for a value that never comes. Complete each dispatch/combine pair
before starting the next, and order arena reuse across streams and graph
replays. Everything else a launch picks from its own token count may differ
between ranks in one cycle: the geometry, the active count and load-first. The
family under `auto` follows `max_num_inp_token_across_ranks`, the same on every
rank. Both families exchange the same chunk flags, node counts and send-slot
layout and share the combine barrier.

Two further internode-only rules `__post_init__` applies: `quant_type` must be
`"none"` (the internode combine is unquantized), and `max_num_inp_token_per_rank`
is rounded up to a multiple of the wavefront width, because send slots are
handed out in whole wavefronts.

Internode FP4 dispatch accepts real `torch.float4_e2m1fn_x2` tensors of shape
`[tokens, hidden_dim / 2]`: each byte stores two E2M1 values, with the even
logical element in the low nibble. `hidden_dim` remains the logical width in
the config and must be a multiple of 32 for the 16-byte payload alignment.
This is transport of already packed data. The expert stage must provide an
unpacked `[received_tokens, hidden_dim]` BF16 or FP32 tensor to combine;
FP4 combine and FP4 dispatch with FP8 combine are unsupported.

For ordinary `internode_kernel="v2"`, a combine rule with
`combine_load_first` set to 1 compiles that token bucket's combine with
4-byte-per-lane load-first peer gathers (`WarpAccumLF<T, 4, 2>`); other buckets
use `WarpAccum<T, 4>`. The choice is per bucket and per GPU model, independent
of the declared capacity. Only the combine pass depends on it, and that pass is
compiled once per pair of active QP count and load-first setting the schedule
uses. It has no effect on `v2_ll`, which has its own gather.

### Internode geometry: tuned by default

Leave `dispatch_block_num` / `combine_block_num` / `warp_num_per_block` /
`combine_warp_num_per_block` / `dispatch_rdma_block_num` /
`combine_rdma_block_num` at `None` and the backend resolves the swept geometry
for this GPU model, shape and dtype out of `tuning_configs/`, one bucket per
token range, with plans prepared up front. A pinned config field overrides only that
field; the remaining fields stay tuned. The sweep hooks `MORI_EP_DISP_GEOM` /
`MORI_EP_COMB_GEOM` (`"block,rdma,warp[,active_qps]"`) replace their phase's
geometry in every bucket; the other phase keeps its table rules. Clear both when
checking automatic selection.

`MORI_EP_V2_TUNING_DIR` selects an alternate V2 table directory (intra and inter).
`hip_tuning_configs.py` owns the table format (filenames, loading, checks and
merge-on-save) as well as the HIP schedule and CU limits.

- Only the current GPU model's own files are read, except that MI350X reads
  MI355X's (same die and CU count). A model without one does not borrow another
  model's CSV: inter-node uses the config's default geometry, and intra-node the
  Python tables in `hip_tuning_configs.py`.
- Each phase matches **its own dtype**: fp8 dispatch + bf16 combine reads the
  arch's fp8 dispatch rules (`fp8_e4m3_fnuz` on gfx942, `fp8_e4m3` on gfx950)
  and the same `bf16` combine rules as bf16 dispatch.
- `num_tokens` is an inclusive ceiling; the largest matching rule also serves
  larger token counts. Dispatch/combine bucket edges are combined into a schedule,
  while a phase without matching rules keeps its default geometry.
- Total experts (`ep_size * experts_per_rank`) and top-k are selector columns of
  every rule (`num_experts`, `topk`): at EP16, 256/8 (`experts_per_rank=16,
  topk=8`) matches only `num_experts=256, topk=8` rules, and 384/6
  (`experts_per_rank=24, topk=6`) only `num_experts=384, topk=6`. Unknown
  combinations use the default geometry; V2 has no wildcard rule. Saving needs
  both values to fill the selector. V1's legacy wildcard lookup is unchanged.
- `InterNodeV2` and `InterNodeV2LL` have separate files. In `auto` mode each
  family gets its own schedule from its own file, `v2` over every bucket and
  `v2_ll` up to the crossover, so each launch uses its own family's rules.

### HIP V2 configuration interface

Both intra and inter follow the same path:

1. `hip_tuning_configs.resolve_schedule(cfg)` returns a schedule with named
   `dispatch` and `combine` configurations. Intra adapts the schedule the config
   resolved (the `IntraNodeV2` table, else the Python tables per phase) or an
   explicit `cfg.schedule`; inter resolves tables/overrides for one family,
   and under `auto` `resolve_ll_schedule(cfg)` adds the `v2_ll` buckets up to
   the crossover.
2. `hip_backend._build_kernels()` prepares one callable per selectable
   `KernelConfig`: one plan for intra, a fixed pass group for inter. On gfx125x
   at 16 ranks or more with a schedule (tuned or an explicit `cfg.schedule`), an
   intra dispatch `KernelConfig` instead gets one plan per bucket ceiling it
   serves, and its callable picks among them by the call's token count.
3. `op.kernel_config(num_tokens, max_tokens=None)` selects an inclusive token
   bucket by `num_tokens`, from the `v2_ll` schedule when `auto` resolves
   `max_tokens` (the dispatch's `max_num_inp_token_across_ranks`) to it, and
   dispatch and combine launch the `KernelConfig`s it returns. The exception is
   a gfx125x intranode op whose LL128 geometry covers fewer tokens than its
   capacity: a call [Low latency](#low-latency) sends to LL128 runs separate
   LL128 plans, which `kernel_config()` does not report. A `snapshot=True` dispatch, and the
   combine of its handle, with `quant_type` `fp4_blockwise`,
   `fp4_blockwise_fp32` or `fp8_blockwise` stay on the schedule's plans.
   A gfx1250 intranode op with a bf16 combine and an entry in
   `_BF16_PUSH_TABLE` (`hip_tuning_configs.py`, for its shape or for its world
   size; gfx1250-strict parts have none) also builds bf16 push combine plans, and
   every combine that is not on the LL128 plans runs one, picked by the call's token
   count from that entry.
   A combine with weights, of a `snapshot=True` handle, or of an input in
   `combine_in_view()` runs the schedule's combine that `kernel_config()`
   reports; where the bf16 card fold is on (EP8 on 96-CU gfx1250 partitions),
   an input in `combine_in_view()` pushes too. The push plans add a landing
   area to the arena; `MORI_EP_BF16_PUSH=0` builds neither.

For configuration reporting, use the same interface on either path:

```python
selected = op.kernel_config(num_tokens)
print(selected.dispatch.family, selected.dispatch.block_num,
      selected.dispatch.warp_per_block, selected.dispatch.rdma_block_num)
print(selected.combine)
```

`family` is `"intra"`, `"v2"` or `"v2_ll"`, `"asyncll"` on an AsyncLL op, or
`"v2_sdma"` on a v2_sdma op; intra, AsyncLL and v2_sdma have
`rdma_block_num=None`.
Intra manual geometry retains its existing fallback behavior; inter supports
per-field tuning overrides as described above.

### Shapes without a tuned row

On gfx1250 (not gfx1250-strict) the hip tables also hold general rows for 4, 8, 16
and 32 ranks: the geometry, bf16 push buckets and LL128 limit of every topk and every
hidden size from 1024 to 8192 that has no row of its own. The first that matches
serves a shape:

1. `(world_size, hidden_dim, None, None)`: one hidden size.
2. `(world_size, range(first, last + 1), None, None)`: a range of hidden sizes. The
   fastest warp count moves with the row length: at EP4 the fp4 push combine gains
   from 24 warps past 640 tokens at hidden 7168, and not up to 4096 tokens at 2048.
3. `(world_size, None, None, None)`: every hidden size.

The rows above stay within 64 blocks. The `peak` profile below reads `_PEAK_ROWS`
first, general rows of the same form with grids up to the whole GPU.

A shape's own row always wins, and leaves the topk and hidden sizes next to it behind:
fix the general row first, and add an own row only where a sweep still shows it ahead,
at token counts that are not powers of two as well. A whole card has none at EP4 and
EP8, so there the grid does not depend on topk. The bf16 push combine
also needs a hidden size that is a multiple of 256, and LL128 the limits under
[Low latency](#low-latency).
Other world sizes, and other GPUs, run the default geometry (dispatch 64 × 16,
combine 64 × 8).

### Tuning profiles: peak and capped

An intra auto schedule on the hip backend comes from one of two profiles:

- `peak`: the fastest grids, however wide. A gfx1250 shape without a row of its own
  takes a wide general row (`_PEAK_ROWS`), except on a 96 CU part. At EP8 the bf16
  dispatch and the bf16 gather combine stay on 64 blocks.
- `capped`: no grid wider than 64 blocks, which leaves CUs to expert GEMMs sharing
  the GPU. A shape keeps its own rows if none is wider than 64 blocks, else it takes
  the general rows above, which were tuned within 64 blocks. Without a general row,
  its buckets wider than 64 blocks go on 64 blocks of the larger of their warp count
  and the default's (16 dispatch, 8 combine), with a warning that the shape has no
  capped rows.

The op takes `EpDispatchCombineConfig.tuning_profile`, else
`MORI_EP_TUNING_PROFILE`, else `capped` on gfx125x and `peak` elsewhere, and
stores the profile it resolved in that field; the schedule dump names it.
`hip_tuning_configs.lookup()` takes a `profile` argument, else
`MORI_EP_TUNING_PROFILE`, else `peak`: a caller that reads the tables directly,
as aiter's MegaMoE does, keeps the peak rows. LL128 and bf16 push rows are within
64 blocks in both profiles. AsyncLL sizes its grids from the CU count and is
outside both profiles.

Intra B/W participate in compilation. Inter B/R/W are plan launch settings:
different geometries can share a compiled module while retaining separate plans
for their grid, block size and bound RDMA split. Inter shape/dtype still specialize
the compiled kernel, and so do each bucket's active QP count, the op's drain count
and, for the ordinary combine, `combine_load_first`.

Run a sweep on both nodes through the existing wrapper, using rank 0 on one
node and rank 1 on the other, with the same rendezvous and tuning arguments.
Match the conditions most rows were measured under: an allocation of 8 QPs (a
smaller one clamps every larger `active_qps` rule to it) and `--scale-dim 0`
(the wrapper defaults to 2 QPs, and the entry to a scale dim of 32); the rows
measured under other conditions are listed in
[tuning_configs/README.md](tuning_configs/README.md). The wrapper kills the run
after `MORI_INTERNODE_TIMEOUT` seconds, 120 by default, which a sweep outlasts:

```bash
# The MI355X tables were tuned with ionic CCQE disabled; match that.
MORI_DISABLE_IONIC_CCQE=1 MORI_INTERNODE_TIMEOUT=3600 tools/run_internode_test.sh \
    --rank <0-or-1> --master-addr <ip> --ifname <nic> \
    --entry tests/python/ops/dispatch_combine_v2/test_dispatch_combine_v2_internode.py \
    --cmd tuning --kernel-type v2 --max-tokens 4096 --num-qp 8 \
    --dtype bf16 --combine-dtype bf16 --hidden-dim 7168 --topk 8 \
    -- --experts-per-rank 16 --scale-dim 0 --tuning-phase dispatch --tuning-save \
       --tuning-config-dir <directory>
```

Repeat for each token ceiling and phase being tuned. `--tuning-save` merges the
selected rule into the model's table; without it the sweep only reports results.
`--tuning-candidate block,rdma,warp[,active_qps]` restricts the sweep to one candidate. Selection
defaults to the dispatch+combine pair's total latency (`--tuning-metric total`),
with the other phase held at its selected geometry. A bf16 combine rule is shared
by bf16, fp8 and fp4 dispatch, so validate the affected input dtypes before
replacing it, or use a separate tuning directory for a dtype-specific experiment.
Table layout, coverage and measurement conditions are in
[tuning_configs/README.md](tuning_configs/README.md).

Tests/bench live under `tests/python/ops/dispatch_combine_v2/`:

| file | role |
|---|---|
| `test_dispatch_combine_v2_intranode.py` | pytest wrapper: runs `test_op.py` under torchrun for the representative modes and asserts every line PASS |
| `test_dispatch_combine_v2_internode.py` | the internode entry: a torchrun script (not a pytest wrapper) for correctness, bench and tuning over CCO/GDA. `--cmd test\|bench\|tuning\|stress`, `--max-tokens`, `--hidden-dim`, `--topk`, `--dtype`/`--combine-dtype`, `--num-qp` (QPs allocated, default 1), `--active-qps`, `--active-qp-counts` (under `--cmd test`/`stress` the ranks switch among them, deliberately out of step), `--tuning-qps` (active counts crossed with the geometry sweep), `--kernel-type auto\|v2\|v2_ll\|asyncll`, `--auto-ll-max-tokens`, `--rounds`, `--spawn`. `--cmd tuning` sweeps one phase (`--tuning-phase dispatch\|combine`) against the other's shipped value, or with `--tuning-phase pair` the dispatch/combine active QP pairs at the shipped geometry, and, with `--tuning-save`, merges the winner into `tuning_configs/` (`--tuning-config-dir`). **`bench` and `stress` need two nodes**: the script runs them only on the internode op and refuses them on one node. One host cannot emulate that op either, because it refuses a config whose node grouping disagrees with the communicator's LSA team. On one node, `test` and `tuning` build the intranode op instead, which is how the `IntraNodeV2` tables are tuned |
| `test_internode_regions.py` | pure-Python invariants of `internode_regions()`: the name contract with the backend and the capacity bounds the kernel's indexing implies. No GPU, no process group |
| `test_op_lifecycle.py` | arena-leak regression: rebuilding the op on one long-lived `Communicator`; `close()` must free and untrack the window. `torchrun --standalone --nproc_per_node=2` |
| `test_op.py` | EP8 op-layer test (gather/scatter, quant, StdMoE, recv-cap, scales, LEC, reset, replay). `MORI_V2_KERNEL_BACKEND=hip` runs it against the HIP kernels. `RAGGED=1` gives the ranks different token counts, two of them none; `NOSELF=1` routes no token to its own rank; `MAXRECV=N` caps the recv pool; `REPLAY=1` replays each point's handle; `FRESH=1` reads the received rows straight behind dispatch; `REROUTE=N` adds N rounds of new routing with `local_expert_count` (and the StdMoE counts) read right after each; `STDMOE=1` runs the StdMoE converts |
| `test_ep_backend_parity.py` | runs both backends in one process on the same input and compares element for element |
| `test_routing_snapshot.py` | `dispatch(..., snapshot=True)` handles outlive later dispatches: combine (twice) and replay with an older handle, both backends. `torchrun --standalone --nproc_per_node=2` |
| `test_ll128_split.py` | an op past the LL128 table's `max_tok` runs calls whose `max_num_inp_token_across_ranks` is at most `max_tok` on its LL128 plans and the rest on the schedule's: one call sequence crossing `max_tok` both ways, synced (delivery, reverse map, bf16 sum), back to back eager and graph-replayed, as snapshot handles, and through a handle rebuilt with `from_tensors`, each combine equal to the synced one bit for bit (a rebuilt handle without `max_num_inp_token_across_ranks` is refused); then calls whose ranks fall on both sides of `max_tok`, under each `low_latency`, `True` without the value raising at dispatch. Where the bf16 card fold is on (EP8 on 96-CU gfx1250 partitions), a snapshot of a schedule call must be refused before it launches and leave the next call's result as it was. hip, gfx1250. `torchrun --standalone --nproc_per_node=4` |
| `test_bf16_push_select.py` | a bf16 op with a push-table entry picks its combine per call: calls crossing LL128's `max_tok` and every push bucket edge both ways, first with one token count on every rank, then above `max_tok` with a different count on each rank, every call passing the largest as `max_num_inp_token_across_ranks`. Each call passes its input as a plain tensor, from `combine_in_view()`, with weights, and through a `snapshot=True` handle. Checks which combine ran (only a push lands rows in `push_landing()`; an input from `combine_in_view()`, weights and snapshot handles pull, a plain tensor pushes), the bf16 sum, every result equal to the plain one bit for bit, and back to back eager. Then the calls at or below `max_tok` again without `max_num_inp_token_across_ranks`, which must choose the same way. Where the bf16 card fold is on (EP8 on 96-CU gfx1250 partitions), an input from `combine_in_view()` pushes too and the `snapshot=True` call must be refused instead. Under `MORI_EP_BF16_PUSH=0` it checks that no push plan is built. hip, gfx1250. `torchrun --standalone --nproc_per_node=4` (or 8) |
| `test_jit_binding.py` | JIT plan binding: schemas, request/args round-trip, cache behaviour. No GPU peers needed |
| `test_tuning_profile.py` | peak and capped profiles: capped keeps every gfx125x lookup within 64 blocks, reuses the peak rows that fit and falls back to the default (with a warning) elsewhere; peak is `lookup()`'s default; precedence of the config field, `MORI_EP_TUNING_PROFILE` and the device default. CPU only |
| `test_any_shape_rows.py` | gfx1250 shapes in no tuning table: each gets a schedule within 64 blocks, an LL128 plan and bf16 push buckets from its world size's row; a listed shape keeps its own row; no LL128 where its kernels do not build; gfx1250-strict and other world sizes keep the default. CPU only |
| `test_graph_capture.py` | captures dispatch → identity expert → combine as one HIP graph and replays it |
| `test_asym_dtype.py` | asymmetric dtype legs (fp8/fp4 dispatch + bf16 combine) |
| `bench_ep.py` | the perf bench, for every backend. Alternating dispatch/combine pairs, eager + CUDA graph, each point gated on an identity-expert check and non-zero exit on failure (except the scatter combines on gfx942/gfx950, which `test_op.py` checks). Every rank sends the point's token count and passes it as `max_num_inp_token_across_ranks`. Envs: `BACKENDS=flydsl,hip` (an entry `hip@128` / `hip@256x8` times that dispatch grid, combine and bucket edges kept; not with AsyncLL or a gfx1250 LL128 plan; on gfx1250 the grid can also change the combine layout), `MODES=eager,graph`, `SWEEP`, `ITERS`, `DISP=bf16\|fp8\|fp4`, `COMB_MODE=push\|pull\|scatter` (default `push`: the quantized combine `PUSH_QUANT`, the push on gfx125x and the scatter on gfx942/gfx950; `scatter`: the unquantized scatter), `COMBINE_IN=inplace\|staged`, `CHECK=0`, `DBN`/`DWPB`/`CBN`/`CWPB` to pin geometry, `HIDDEN`/`TOPK`/`EPR`, `ROUTE=rand\|ring\|noself`, `LATE_US` (rank 0 reaches every timed dispatch that many µs after the others) |

(Each script inlines a tiny torchrun/gloo `Dist` bootstrap — gloo only carries the cco unique-id and pass/fail counts.)

## Run (inside the container, 8 GPUs)

`torchrun --standalone` uses a localhost rendezvous, so no socket-iface env is
needed. These are the intranode paths (no GDA/RDMA).

```bash
cd tests/python/ops/dispatch_combine_v2

pytest test_dispatch_combine_v2_intranode.py -v                       # EP8 correctness (all modes)
pytest test_internode_regions.py -v                                   # arena layout, no GPU
torchrun --standalone --nproc_per_node=8 test_op.py                   # op-layer correctness (env-driven)
BACKENDS=flydsl,hip COMB_MODE=pull torchrun --standalone --nproc_per_node=8 bench_ep.py   # perf, both backends
```

Config via env: `HIDDEN`, `TOPK`, `EPR`, `SWEEP`, `DISP`, `COMBINE`, `QUANT`,
`BACKENDS`, `MODES`, `ITERS`, `DBN`/`DWPB`/`CBN`/`CWPB`.

## Run internode (two nodes, 8 GPUs each)

The internode entry is a plain torchrun script, one launch per node; `--cmd`
selects correctness, bench or the geometry sweep.

```bash
# rank 0 of 2, from the repo root. --spawn defaults to 8, so torchrun runs ONE
# process per node and the script builds the 8 ranks; pass --spawn 0 to use
# --nproc_per_node=8 instead (the two topologies together are refused).
torchrun --nnodes=2 --node_rank=0 --nproc_per_node=1 \
    --master_addr=<ip> --master_port=<port> \
    tests/python/ops/dispatch_combine_v2/test_dispatch_combine_v2_internode.py \
    --cmd test --max-tokens 128 --num-qp 2

# or drive one rank through the shared runner (--entry defaults to the v1 harness)
tools/run_internode_test.sh --rank 0 --master-addr <ip> --ifname <nic> \
    --cmd test --max-tokens 128 \
    --entry tests/python/ops/dispatch_combine_v2/test_dispatch_combine_v2_internode.py
```

Set `MORI_RDMA_TC` / `MORI_RDMA_SL` to match the fabric's RoCE class; unset, every
transfer goes out on SL 1 / DSCP 0. `tools/env_setup.sh` derives both from
`ROCE_DSCP`/`ROCE_PRIO`.

`MORI_EP_DISABLE_RDMA_ATOMICS` (set, and not `0`/`false`/`off`/`no`) builds the
`v2` and `v2_ll` plans without RDMA atomics: the chunk flags, the node token
counts and the combine barrier marks become RDMA WRITEs, and when the op drains
more than one QP, `v2_ll` sends a full 64-token chunk as two 32-token pieces, each
with its own flag. Use it where RDMA atomics into GPU memory fail or are slow; it
cannot be combined with `MORI_IB_ENABLE_RELAXED_ORDERING=1` or a cross-node
AsyncLL op. Every rank must set it alike and, with it, drain the same QP count;
when torch.distributed's default group is exactly the op's ranks, construction
checks both across ranks.

A combine whose input is `combine_in_view()` and that folds no weights skips the
CombineSync pass: the input already is the staging area. `--combine-zero-copy`
feeds the test's and the bench's combines through `combine_in_view()`; the test
alternates rounds with and without weights, so both launch paths run.

## Design notes (intranode kernels)

- **dispatch**: per (token, k) dedup same-dest-PE via ballot; lane0 remote
  `atomic_add` allocates a recv slot; publish origin id + idx/wts + 16B dual-issue
  token copy to the peer; grid barrier; per-peer count signal; collect `total_recv`.
- **combine** (gather, = mori `UseP2PRead`): cross-device entry barrier, then each
  local token gathers its k expert outputs **remotely** from `peer.out_tok[dest_tok_id]`
  and reduces in f32. Register-light i32 reads (2 bf16 / `v2f32` accumulate) + 2-way
  unroll keep VGPRs low so 16 warps/block run at high occupancy to hide xGMI read
  latency; remote reads are latency-bound so combine needs ~128 blocks, while
  dispatch's posted writes saturate at ~64 blocks (half the CUs).
- Self-written volatile/atomic spin-waits (`flydsl_prims.spin_until_*`) — mori-shmem's
  `wait_until_*` assert on a cco-only stack. Counters self-reset in-kernel → CUDAGraph-safe.

## Perf (EP8, hidden=7168, top-k=8, 256 experts; dispatch 64blk / combine 128blk × 16warp, CUDA-graph, bf16)

Per-rank bandwidth = `recv_tok * per_token_bytes / time` (the bench sizes the
payload per dtype, `hidden*2` for bf16). Indicative bf16 numbers on **MI308X
(gfx942)** xGMI:

| tok/rank | dispatch | combine |
|---:|---:|---:|
| 512  | 268 GB/s | 213 GB/s |
| 2048 | 306 GB/s | 294 GB/s |
| 8192 | 314 GB/s | 323 GB/s |

Cross-impl (v2 vs mori v1) latency tables for fp8/fp4 are in PR ROCm/mori#448.

## Perf (AsyncLL)

AsyncLL (`async_ll=True`) splits each phase into a send half and a recv half, so
a caller can put compute between them. The nine kernels and the transports are
described in `src/ops/dispatch_combine_v2/ep_asyncll_kernel.hpp`.

**Read the numbers below with one caveat.** The benchmark calls `send` and then
`recv` with nothing in between, which is the one thing AsyncLL exists to fill.
It therefore measures the cost of the protocol -- a payload staged three times
(input -> staging, staging -> peer, peer -> output), because that is the shape an
RDMA leg needs -- and none of the benefit. These tables say the port is correct
and what it costs; whether AsyncLL pays for itself needs an end-to-end MoE run
with real expert compute in the seam, which is not measured here.

### Cross-node, EP16 (2 x MI355X gfx950, 8 GPUs each)

hidden 7168, top-k 8, bf16, `--cmd bench`. Totals in us (dispatch + combine);
each token count's three arms were run interleaved in one window, so a node
stolen mid-batch biases all three equally.

| tok/rank | v2 asyncll | v2_ll | v1 async_ll | vs v1 |
|---:|---:|---:|---:|---:|
| 64   |  320.1 |  252.9 |  561.7 | -43.0% |
| 128  |  419.9 |  212.6 |  430.6 |  -2.4% |
| 256  |  684.0 |  322.5 |  694.0 |  -1.4% |
| 512  | 1243.9 |  521.0 | 1232.1 |  +0.9% |
| 1024 | 2618.8 | 1585.9 | 2441.2 |  +7.3% |
| 2048 | 4559.6 | 1755.7 | 4545.2 |  +0.3% |

**Against v1: parity.** Within ±7% from 128 tokens up, +0.3% at 2048. The two are
the same protocol over different transports, so tracking this closely is the
evidence that the cco port preserves it. RDMA bandwidth agrees digit for digit
at 2048 -- 25.2/26.2 GB/s for v2 against 25.7/25.8 for v1.

The -43% at 64 tokens is **not** a win. v1 launches with `block=auto warp=auto
rdma=auto` and its autotune picks badly in that band: v1 is *slower* at 64
tokens (561.7 us) than at 128 (430.6 us). Our geometry is fixed, so we do not
share the dip.

**Against v2_ll: 1.3x to 2.6x slower, and that is topological, not a tuning
gap.** v2_ll's RDMA bandwidth at 2048 is 64/71 GB/s against our 25/26. Its proxy
model has each rank talk only to its own-numbered rank on the far node, so the
traffic rides one fat same-rail link; AsyncLL addresses peers individually
(`SendBufSlotOffset` is per-PE), which spreads the same bytes over eight thinner
cross-rail QPs that never fill. That is the cost of the per-PE addressing, not
something a knob reaches. See `_make_dev_comm` in `hip_backend.py` for why
AsyncLL has to ask for `GDA_CONNECTION_CROSSNODE` where the others take RAIL.

### Single-node, EP4 (gfx1250, wave32)

hidden 7168, top-k 8, bf16, CUDA graph, 50 iters. `pair_us` = dispatch +
combine, median of three interleaved rounds, no excluded samples.

| tok/rank | v2 native | asyncll sdma | asyncll lsa (fused) | asyncll lsa (unfused) |
|---:|---:|---:|---:|---:|
| 64   |  65.7 |  90.9 |  676.4 | 1071.3 |
| 128  |  70.3 | 100.6 |  646.2 | 1053.8 |
| 256  |  74.3 | 122.0 |  677.7 | 1108.8 |
| 512  |  95.2 | 155.8 |  717.6 | 1207.2 |
| 1024 | 149.1 | 222.1 |  789.2 | 1329.7 |
| 2048 | 246.1 | 355.4 |  972.9 | 1706.9 |

The fused LSA column was re-measured after the `Unroll=4` change to the
peer-facing copies (see the LSA section of `ep_asyncll_kernel.hpp`), three
interleaved rounds against an unmodified tree on the same node and harness. The
unmodified arm reproduced the column this replaces to within ~1% at five of the
six points -- 676.4/655.5/717.2/821.3/1357.2 against 676.5/659.3/714.5/826.5/1370.2
-- so the two are comparable; 1024 is the exception (991.1 against 1130.1) and
the 1130.1 reading is the suspect one, being non-monotonic with its neighbours.
The unfused column predates the change and is left as measured; it would move
too, since the same three sites serve both.

Losing to the native intranode path is expected and is the same shape MI355X
shows at EP8: native writes straight into the peer, AsyncLL stages. On a single
node the staging buys nothing, because there is no RDMA leg for it to feed.

**LSA is usable on this arch but not useful.** It runs 2.7-7.4x slower than
sdma and 4.0-10.3x slower than native, which is nothing like MI355X, where the
two transports trade places (lsa 4% ahead at 64 tokens, 11% behind at 2048).
Whatever makes a peer store competitive on wave64 does not hold here. sdma
stays the default and the gap is wide enough that it is not close.

Note which end `Unroll=4` moved: -28.3% at 2048 and nothing at 64. The small
end of this transport is not store-bound, so the remaining 7.4x there is a
different problem from the 2.7x at the top.

The 512 row is from a separate six-repeat run. The three-round sweep put it at
331 us, non-monotonic between 256 and 1024; six repeats give 155.8 us with 1.2
us of spread, and the neighbouring 384 showed an 810 us spread over the same
six. This box throws an occasional large outlier that a median of three does
not absorb -- 256 and 1024 reproduced to within 0.5% across both runs, so the
rest of the column stands.

The LSA rows above could not be measured at all until recently: the transport
hung intermittently on gfx125x **under CUDA graph capture**, which is what this
benchmark uses.

The cause was a count-reuse race. LSA announced the combine epoch and only then
cleared the dispatch receive counts, so a peer that passed the epoch handshake
could publish its next dispatch count before the old round's clear erased it,
leaving dispatch waiting on a count that would never come again. SDMA clears in
`CombineSendTransfer`, before its epoch announcement, which is why it was never
affected. LSA now clears each peer's count before publishing its epoch, with
system release/acquire ordering.

Eight interleaved pairs at EP4, hidden 7168, 64 tokens, on an idle gfx1250, no
contaminated samples:

| | pass / hang |
|---|---|
| baseline | 1 / 7 |
| fixed | 8 / 0 |

Two things about that measurement are worth copying rather than the number
itself. The arms shared one host library and differed only in
`MORI_SOURCE_ROOT`, and that this actually selected different kernels was
*checked* -- an `#error` planted in the baseline tree fired when the root
pointed there and not when it pointed at the fixed tree. And the node was idle:
an earlier 55-run matrix on a busy box recorded 0 hangs for the same baseline,
because an interfering job widens the window the race needs.

Eager never hit this even though the race does not need graphs: the window is
the gap between a peer clearing the handshake and our clear landing, and eager's
host round trip between kernels is wide enough that ranks rarely sit in it.
"Eager passes" was therefore never evidence against the race.

Measure the rate before trusting any single run here. Several conclusions about
this bug were each drawn from one run and were wrong -- that the kernels were
broken on wave32, that the LSA fusion caused it, that the iteration count was a
threshold, that a lane guard fixed it, and that the race could not be the cause
because eager passed.

`v1_asyncll` has no row either -- v1 is the shmem path and does not run on this
arch.

### Single-node, EP8 (MI355X gfx950): quantized combine

hidden 7168, top-k 8, fp8 dispatch, SDMA transport, early notification (the
gfx950 default), CUDA graph. Rank 0 rocprofv3 kernel trace, median round span
(dispatch + combine) in us; arms run alternately, two or three clean runs each.

| tok/rank | bf16 combine | `fp8_blockwise_1x128` | `fp8_blockwise_1x32` |
|---:|---:|---:|---:|
| 64   |  79.6 |  66.3 (-16.7%) |  66.2 (-16.8%) |
| 2048 | 695.7 | 517.0 (-25.7%) | 516.4 (-25.8%) |

The gain is mostly the wire: a 7168-element row goes from 14336 B to 7392 B, and
the combine RecvTransfer at 2048 tokens from 337.6 to 178.2 us -- the SDMA link
was already at its ceiling, so time tracks bytes. The two copy passes get cheaper
as well, 58.6 to 36.4 us (SendCopy) and 38.5 to 31.1 us (RecvCopy), because of
how they are written: a lane takes 16 elements (one 16 B fp8 access), the arena
pointers are rebuilt in address space 1 so the accesses are global rather than
flat, and RecvCopy reads a token's top-k slots in one go and issues every row's
load before summing. Loading slot and row one at a time first cost 42.0 us
(1x128) and 50.9 us (1x32): top-k serial round trips, slower than the bf16
gather despite half the bytes. Round-trip error of an identity expert: worst row
2.7% (1x128) and 2.8% (1x32) relative L2.

### Tried and rejected

The first two follow from the same picture -- AsyncLL stages the payload three
times and runs nine kernels, so the obvious targets are the extra passes and the
extra launches -- and both were measured on an MI355X at EP8, six interleaved
pairs, every pair agreeing in sign. All of them are recorded because the
reasoning behind them is sound enough to be had again.

**Pipelining the send half over PE groups.** `SendTransfer` only posts SDMA
descriptors; the engine's copy is not on the stream, so splitting the send into
PE groups and alternating copy/post launches should let the engine move group 0
while the grid stages group 1. Measured +20% (2048 tokens) to +61% (64), worse
everywhere. Each `SendCopy` launch still walks every entry and copies only its
share, so half the grid idles through the scan and the fixed costs double, while
the overlap it was supposed to buy never showed up.

**Fusing SlotAssign and SendCopy behind a grid rendezvous.** One launch instead
of two, keeping both decompositions (SlotAssign is top-k parallel, SendCopy is
hidden-dim parallel) rather than interleaving per warp. Measured +12% (2048) to
+104% (64). A spin barrier waits for the slowest block, and SlotAssign's work is
uneven across blocks by nature; the kernel boundary it replaced was synchronised
by the hardware scheduler for less. Launch overhead is not the bottleneck here,
which is also why the first experiment failed -- its small-batch penalty was
load imbalance, not the extra launches.

**Fusing the cross-node count onto the payload's WQE.** `EpInterNodePutSignal`
instead of `EpInterNodePut`, so the stripe's token count rides its own QP and
`RecvTransfer` can drop both the `EpInterNodeQuiet` drain and the separate count
send. Needs per-(srcPe, qpId) count slots, because a fused flag is ordered
behind the data only on its own QP and the payload is striped across
`num_qp_per_pe` of them. Never got correct: 16 of 16 ranks disagreed at EP16,
`max|diff|` around 24 with `got_nonzero` at or near full, i.e. every output
position written but some holding the wrong value -- the signature of a wrong
offset rather than of data that has not arrived. The suspect is the count
arithmetic the new layout needs (`sum(row) - num_qp_per_pe`), which feeds the
per-PE output prefix sum. Abandoned rather than chased: even correct, the
cross-node leg is bandwidth-bound on per-PE cross-rail QPs at ~25 GB/s against
v2_ll's 64-71, so a CQE drain is not what is costing it.

**Moving the LSA transfer onto the gfx1250 TDM engine.** `benchmark/cco/ualoe_metric`
establishes that TDM reaches the xGMI ceiling (~1640 GB/s one-way) on 512 blocks
where a CU vector copy needs 8192, so a transport whose whole cost is CU-issued
peer stores looks like the case for it. Written as a global -> LDS -> peer
double-buffered copy, following v1's gfx1250 kernels,
which is where the non-obvious part comes from: a TDM store can target a PEER's
flat address, not only local memory. Measured on an idle gfx1250 node at EP4,
five interleaved rounds, and it is a wash or slightly negative -- combine +1.6%
at 2048, dispatch flat, and still a wash after `Unroll=4` removed the real
bottleneck. Two reasons, and the second is the general one:

* Dispatch never reached the TDM path at all. `XferBytesPerToken` is
  7168*2 + 32 + 32 + 4 = 14404, padded to 14416, so the slot stride is 16 B but
  not 128 B aligned and source and destination never share a 128 B phase.
* The same ualoe data says TDM's advantage is a *grid-width* one, and below
  about 1 MB neither transport is grid-limited -- there the CU path is often the
  faster of the two. AsyncLL's transfer hands each warp tens of KB, so it sits in
  the latency regime, not the bandwidth regime, and the extra trip through LDS is
  pure cost. TDM pays in a kernel that has other work for the freed VGPRs; a
  transfer pass has none.

**Padding the slot stride to a 128 B row.** The alignment above is real, and
fixing it (`XferBytesPerToken` rounded up to 128 rather than 16, with
`internode_regions.py` following) is worth ~3.4% on the dispatch half and ~1% on
the pair, measured in the same matrix. Not taken here: the gain is small next to
`Unroll=4`, and it is a reasonable separate change.

### Reproducing

```bash
# four-way single-node comparison, writes JSON + a table under /tmp/mori_bench
MORI_ENABLE_SDMA=1 bash tools/bench_ep_asyncll_compare.sh --world-size 8

# cross-node, one arm at a time (the v2 and v1 entries take different flags)
tools/run_internode_test.sh --rank {0,1} --master-addr <ip> --ifname <nic> \
  --entry tests/python/ops/dispatch_combine_v2/test_dispatch_combine_v2_internode.py \
  --cmd bench --kernel-type asyncll --dtype bf16 --hidden-dim 7168 --topk 8 \
  --max-tokens 128
```

Both need `MORI_ENABLE_SDMA=1` for the sdma transport; without it cco creates no
queues and every transfer is a silent no-op (the host gate catches this).
