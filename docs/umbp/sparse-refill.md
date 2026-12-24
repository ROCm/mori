# Startup selection for sparse decode refill

Use `mori.umbp_sparse.refill_config.refill_factories` once per ordered worker.
Pass the physical layer sequence, rank, maximum page pairs per step, DRAM
copy grid and tile size. The returned map is keyed by arena index. Its
values accept one registered device view of the layer's PD backing.
An empty map preserves the native arena allocation path.

| Worker environment | Sealed misses | Mutable tail |
| --- | --- | --- |
| Unset or `MORI_UMBP_BACKEND=dram` | Original mapped DRAM | Mapped DRAM |
| `MORI_UMBP_BACKEND=ssd` and `MORI_UMBP_SSD_BACKEND=io_uring` | Private direct-I/O file | Mapped DRAM |
| `MORI_UMBP_BACKEND=ssd` and `MORI_UMBP_SSD_BACKEND=mflashkv` | Granted HIP DirectLink | Mapped DRAM |

The default SSD driver is `io_uring`. Unset the SSD selector when switching
back to DRAM. A worker restart is required. Invalid selectors, unavailable
providers and bad completions fail the worker. There is no fallback.
An explicit physical-layer map overrides environment selection as a whole.
For example, `{48: ("ssd", {"ssd_backend": "io_uring"})}` selects only
layer 48. Other layers retain their default DRAM constructors.

## Worker contract

* Use the same HBM hot slots, page generation counters and top-k planner for
  both media. The connector owns the registered DRAM landing view for the
  worker lifetime. This change does not reduce the reservation for PD.
* Give each layer a source of 16 KiB pages and a deduplicated plan of logical
  page and unique HBM slot pairs. Logical page 0 and slot 0 are reserved.
  For a compact span call `bind_span(first, logical_pages)` once. Supply
  `bind_mask4` per compact issue, with one nonzero 4-bit mask per valid pair.
  The full-page layout can omit masks. Only one slot per physical page is
  supported. Version counters start at 1 and increase on reuse or replacement.
* The compact planner registers its scratch via `prepare_planner` once at
  startup. A standalone layer opened with `page_refill.open_refill` uses
  `observe_tail(flags)` before each issue. Bit zero marks a mutable page.
  Invalidate sealed copies on tail observation. On a generation miss publish
  the entire sealed 16 KiB page as four 4 KiB blocks before reading selected
  tiles. Commit only after validated completion. Discard the entire step on
  a device fault. Never reset versions in place across worker lifetimes.
* Pair `issue(out, pairs, count, fault, versions)` with `finish(ticket)`.
  Keep buffers alive through graph destruction. On the prefetch path,
  reserve the capture stream in the worker guard. Fork after exact IDs and a completed slot plan, then
  call `WorkerHistory.after_ep(next_index, main)` after the preceding EP,
  before the next front projection. Retire each ticket once, before tail
  copies and attention. The RC6-B development adapter installs those hooks. Standalone
  ordered callers can defer the join to `finish`. Never overlap graph replays.
  Drain and destroy graphs before closing the arena.

## S20 and S32 worker contract

The 1218 RC6-B example reads one immutable
`mori.umbp_sparse.worker_plan.WorkerPlan` before binding the worker.
`plan.backends()` feeds the existing factory map. An empty map requests
the native DRAM implementation. The service uses one policy across
L2–67. The lower-level factory also accepts per-layer overrides.

G32 needs a single Indexer producer for all slot plans. Do not wrap the
whole planner in a history stream. The async provider forks in
`SSDPages.issue` only after the arena's `plan_ready` notification.
`finish` waits for the committed generation. The caller consumes the KV
before releasing its workspace. DirectLink and serial io_uring keep
their ordered single-flight path. Both snapshot generations at issue.

At bind, verify the observed history owners, all DRAM tails, queue count,
tile size and actual routing. Use `storage_charge` once per worker before
submitting any requests. Shared tensor views are counted once. The async
native library must export `mori_prefetch_storage` to report the engine,
bounce arrays, request vectors, placement map, notification memory and
sequence words. The estimate excludes allocator rounding, ring mappings,
thread stacks, bridge internals and runtime caches. Check host RSS, locked
memory and free HBM separately on the target.

The adapter passes the full Q8 bucket to `WorkerPlan.read`. Compute the
minimum pinned bytes for two io_uring flights as
`2 * (max_pairs * 4 * 4096 + 4095)` before native allocations.

| Profile | Rows | Page pairs | Minimum pinned bytes per rank |
| --- | ---: | ---: | ---: |
| S20 / private32 | 160 | 20,480 | 671,096,830 |
| S32 / private64 | 256 | 32,768 | 1,073,750,014 |

The frozen DRAM profiles do not activate this optional overlay.
The service rejects insufficient
`MORI_UMBP_HOST_WORKSPACE_BYTES`. This is an external allowance, independent
of the 398 GiB landing arena and 2 GiB safety reserve. It cannot be inferred
from SSD capacity. Neither SSD backend removes that landing arena.

The live SSD adapter invokes `StepGate` at a shared model-runner exit
before connector release. Every DP rank must take this exit, including
dummy forwards. It checks the cohort once, then synchronously reduces
device errors over the existing CPU group on every forward. A failure
poisons the gate and must abort the request cohort. Include this cost
in end-to-end measurements. DRAM installs no such gate. This adapter
still needs real multi-rank full-graph and recovery testing.

## Linux io_uring

Rebuild the shared library for the target ROCm GPU with HIP and liburing
development headers. The original host-only library lacks the prefetch ABI.
Set both paths in each decode worker before startup.

```sh
c++ -O3 -std=c++17 -fPIC -c examples/umbp/uring_refill.cpp -o uring_refill.o
hipcc -O3 -std=c++17 -fPIC -shared -pthread examples/umbp/uring_prefetch.hip \
  uring_refill.o -luring -o libmori_uring.so
export MORI_UMBP_URING_LIBRARY="$PWD/libmori_uring.so"
export MORI_UMBP_SSD_DIR=/path/to/private/ssd-directory
export MORI_UMBP_BACKEND=ssd MORI_UMBP_SSD_BACKEND=io_uring
export MORI_UMBP_SSD_PREFETCH=1 MORI_UMBP_URING_ROUTE=auto
```

The default `MORI_UMBP_SSD_PREFETCH=1` enables two outstanding history
tickets. Each has independent staging and a generation-tagged notification.
The Indexer stream records the original done event without waiting for SSD.
A history stream publishes the plan to the CPU. After the previous EP, the
GPU checks completion and scatters into HBM. The consumer waits for only
its own ready event. The EP guard, mutable tail and hot-slot policy stay in
the worker. DRAM and MFlashKV do not use this pipeline.

Each rank has one private preallocated O_DIRECT file, one dispatcher and
seven peer threads. The dispatcher processes one published plan at a time
across eight rings. Each ring has depth 64 and refills when at least 16
entries are free. The dispatcher checks all write completions before
starting reads. A plan snapshots page generations and rechecks them before
sealing. Invalid descriptors and I/O faults poison the pool. Discard the
output and restart the worker after a fault or timeout.
Allow `layers × source_pages × 16384` file bytes, two pinned buffers of
`max_requests × 16384` bytes each, descriptor and routing metadata, and
2 MiB of registered io_uring buffers per rank. Provision CPU time and
locked memory accordingly.

* `auto` uses FIEMAP and the eight-member md RAID0 geometry if the full
  private file maps to the first full-width zone. Otherwise it selects
  round-robin assignment. Check the startup log for the selected policy.
* `raid0` requires this mapping and fails startup if it cannot be verified.
  `round_robin` skips discovery. Both issue only private-file I/O. Assigning
  a ring per member does not rebalance file extents or guarantee equal load.
* Set `MORI_UMBP_SSD_PREFETCH=0` for the original synchronous single-ring
  host-node control. This switches scheduling and queue count together.

The immutable 16-layer benchmark does not measure the cost of live
publication. Validate with the same trace, a DRAM repeat, per-rank physical
read/write checks and separate clock instrumentation before comparing
timings.

## MFlashKV

Use the existing `mori_mflashkv_hip` bridge and an administrator-provisioned
exclusive writable range. Set `MORI_MFLASHKV_GRANTS` to the absolute resolved
path of the rank-private manifest. The token `{rank}` expands to the rank.
The file must belong to the worker, have mode 0400 or 0600 and be locked for
the lifetime of the queue. The controller owner is responsible for exclusive
grants across processes and machines.

Schema 1 contains `rank`, `device` (the worker's PyTorch device string),
`writable: true`, and `lanes` with one key `"0"` for this ordered queue.
The lane contains sorted physical `layers`, `target`, `target_index`,
`queue_id`, `first_block` and `block_count`. It must cover at least
`4 × source_pages × layers` 4 KiB blocks. No controller discovery, rebinding
or conversion from a mounted file to physical blocks occurs here.

**TODO** Validate MFlashKV on an isolated multi-drive host. Verify direct
staging, byte counts, data integrity, queue drain and P99 before making
any performance claim. Recheck the same native DRAM graph before and
after the SSD run, with the same trace, batch, layer interval and warmup.

## Sparse KV runtime for decode workers

Use one `mori.umbp_sparse.runtime.SparseKVRuntime` per worker and KV group.
An engine supplies the group, ordered layer keys, a device arena and stream
operations. It retains the scheduler, page allocator, device graph, model
kernels and producer-side knowledge of assignments. The runtime owns the
invalidation journal, the producer epoch, per-layer issue/consume pairs,
capture completeness and lease release. Backends own placement details,
grants, IO and fault propagation. This contract has no model imports.

```python
from mori.umbp_sparse.runtime import Selection, SparseKVRuntime, TorchStreams

runtime = SparseKVRuntime(
    arena,
    layers=layer_ids,
    group=kv_group,
    pages=physical_page_count,  # includes zero
    streams=TorchStreams(device),
    providers=arena.main,
)
runtime.stage(kv_group, reassigned_or_written_pages)
runtime.commit(pd_ready=write_complete)

selection = Selection(ids, block_table, effective_lengths, q)
runtime.prefetch(layer_id, selection)  # after exact selection
# Keep the model's cross-rank barrier and producer dependency.
runtime.after_ep(layer_id, main_stream)
with runtime.consume(layer_id, selection) as (kv_view, table):
    attention(query, kv_view, table)
runtime.drained()
```

- `Selection` borrows tensor views, including shape, pitch, type and device.
  The producer must keep their contents stable until consumption. A pointer
  match cannot attest that an in-place table was not changed.
- Use `stage(group, None)` for unknown writes. Use `notify` for block table
  changes. An overwrite needs a complete `WriteReceipt` from this binding,
  epoch and group including the retired mapping. Missing evidence invalidates
  the pool. Commit advances the epoch once and records the producer event.
- The `PageArena` protocol separates actual layout and device operations.
  `issue` must plan against current page versions, guard workspace reuse and
  honor the commit event. `finish` covers historical reads and live tails.
  `release` must fence the last reader before reuse. Never read borrowed
  views after leaving the context. A binding with a device failure must drain
  and close before replacement. A failed close may be retried.
- For capture call `prepare_capture()` on a drained worker and enter
  `capture_guard()` **inside** graph capture. Issue and consume every bound
  layer exactly once. Commit writes outside each replay and serialize replays.
  `drained()` checks host bookkeeping only. It cannot prove device completion.
- For a uniform worker policy use `WorkerPlan.read`, `require_workspace`,
  `backends` and `activate`. The latter returns a binding receipt and, for SSD,
  a collective output check. Pass the real cohort width. Invoke the check
  on all participants including dummy ranks, outside capture and before
  publishing results. Validate matching launch configuration before capture.
  The original DRAM path has no collective.
- Other engines can supply logical layer keys and an arena with their own
  table views. Preserve the scheduler's exact mutation coverage, ordered
  selection, stream guards, padding and final-reader boundary when adapting.
  The contract tests use synthetic adapters. SGLang and ATOM service
  integration and device validation remain separate work.

### Pinned page layout and refill ring

`PageLayout` describes one rank and KV group with a fixed split. Page zero
has no target. The first primary pages use layer-major storage in HBM and
the remaining pages use page-major mapped storage. `targets()` resolves
an authorized vector of page IDs and zero-based layer ordinals on the
producer. It rejects out-of-bounds, duplicate and overlapping destinations.
`check_binding()` verifies the physical byte extents before publishing a
consumer. The scheduler must still reserve logical pages and authorize
writes, including copy-on-write and final retirement. Additional hot
copies, SSD space and transient workspaces grant no extra page IDs.

Engines with separate producer and consumer callbacks can keep the opaque
`ticket = runtime.prefetch(layer_id, selection)` and enter
`with runtime.acquire(ticket, tail_ready=event) as (kv, table)`. Exit the
context after enqueuing the last reader. A ticket is valid for exactly
one binding and commit epoch. The convenience `consume` call looks up
the ticket by layer and verifies the same device views.

A device arena may delegate issue, finish and release to `RefillRing`.
Provide bounded workspaces with two pair lists, device counts, table and
a release event. The ring orders the next writer after the previous reader,
calls the engine planner and records its plan-ready callback before issuing
the history ticket. Finish joins history and issues the current tail.
Use `abort` only after stopping replay and destroying graphs. The supplied
synchronization operation must succeed before any tickets can be discarded.
Normal close still refuses live tickets. These host-side checks do not
certify DMA visibility or establish a timing bound.

### Set32 device hot cache

For one KV group on one rank, construct
`mori.umbp_sparse.hot_cache.Set32Cache` with the number of physical pages
including padding, layer count, per-layer slot count, device, parts and
`Set32Policy(window=128)`. Use one part for a masked page and four for
individually keyed tiles. Each layer has a directory, slot tags (key,
generation and last access), an active-step clock and tile validity.
Versions span all layers. Staging and hot copies add no logical capacity.

The adapter provides the physical selection, a per-key winner, an OR of
tail and tile masks across duplicate keys and a cleared destination array.
Use the helpers in `include/mori/ops/sparse_kv/set32.hpp` on the planner
stream. Advance once per nonempty layer step. Launch one 64-thread wave
per block on a wave64 device. Selected sealed keys are protected. The
oldest eligible way wins ties by way number. A stale directory entry
alone never grants a hit. Require a matching tag, generation and age.
The unique winner commits valid tiles and queues just the missing data.
A spill has no reusable tag. Mutable aliases invalidate previous reuse.

Keep the plan and refill ordered through the ring. Retire the old consumer
before invalidating pages or reusing its storage. Invalidate with device
int64 indices after a certified write, or bump all versions for unknown
writes. Commit is a metadata operation. Only the provider completion
edge permits reading newly valid tiles. Preserve these allocations until
graph retirement. Recreate the drained group before signed 32-bit clock
or generation exhaustion. Changing policy requires a new capture.
