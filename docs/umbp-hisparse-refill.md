# Sparse KV refill for HiSparse and engine-owned windows

Design for the shared-index MLA decode path. Reference revisions are SGLang
[8e172904](https://github.com/sgl-project/sglang/tree/8e172904b7794449f5f18976b3a9ffb46743f99d)
and MORI e2d0b005. The engine owns Top-K selection, LRU, slot assignment
and attention's page table. UMBP binds sealed KV ranges to a physical source
and fills exactly the selected slots. The reference integration runs eagerly.

## Choosing a refill path

`SparseRefill` and `SparseKV` share a backend factory. The engine supplies logical
selections, owns the destination and orders attention after the read.

* Use `SparseRefill` when the engine already maintains a live host pool.
  Keys are layer and host row. Keep the host rows valid until release so
  a failed read can recover from that replica. Existing callers keep their
  `publish(owner, rows, layers)`, `submit(layer, plan, host, dst)`,
  `finish(layer)` and `release(owner)` calls.
* Use `SparseKV` when the store owns the sealed history. A handle identifies
  one immutable publication. A failed read invalidates the result. Never
  consume the reserved slots after an exception. Drain or discard each
  ticket before releasing its handle.

For example, the same two rows can be placed into nonconsecutive slots
using the DRAM backend and either ownership model.

```python
import torch
from mori.umbp_sparse import SparseKV, SparseRefill
from mori.umbp_sparse.backends import make_tier

host = torch.arange(4).byte()[:, None].expand(-1, 4096).contiguous()
rows, slots = (3, 0), (1, 2)
dst = torch.zeros_like(host)
refill = SparseRefill(make_tier({"backend": "dram"}, "cpu"), 4096)
try:
    refill.publish("request", range(4), {7: host})
    refill.submit(7, (rows, slots), host, dst)
    refill.finish(7)
    refill.release("request")
finally:
    refill.close()

out = torch.zeros_like(host)
store = SparseKV("cpu")
try:
    handle = store.publish(host)
    ticket = store.submit(handle, rows, out, slots)
    store.finish(ticket)
    store.release(handle)
finally:
    store.close()
assert torch.equal(out, dst)
assert torch.equal(out[list(slots)], host[list(rows)])
```

For shared selections, `store.step({consumer: (source, ...)})` declares
dependencies. Submit one selection with a mapping of source IDs to handles.
Acquire the sources by consumer ID on the consuming stream. A repeated
consumer of the same publication may share the read-only result. Different
layers with identical indices still need their own source handles.

### Fixed windows on ROCm

For HIP graph capture, `store.bind_window(dst, history)` binds a contiguous
GPU uint8 tensor of shape `[batch, slots, 4096]`. Logical block i maps to
slot i. Keep live suffix slots outside the sealed range. The binding owns
its storage independently of the store. The default DRAM implementation
uses pinned CPU memory and Triton. Unsupported backends raise an error.

1. Call `window.reset(building=True)` before warmup and capture. Capture
   `window.refill(ids, ordinal)` with stable device tensors. Use one int32
   ordinal per request, starting at zero. Increment it after each visit.
2. Drain the previous run, reset the ordinals and call
   `window.reset(reuse=True)`, then `window.publish(blocks)` before replay.
   Keep the same request order, batch size and addresses throughout replay.
3. Order the consumer after refill. Reuse skips a selected immutable slot
   only if it was visited in the immediately preceding step. Do not mutate
   the retained slots. Duplicate picks within a step have one writer.
4. Drain the streams and destroy the graphs before `window.close()`.
   Fixed windows reserve storage for all history slots. This experiment
   does not measure a reduction in device memory.

## Graph refill from an engine-managed DRAM pool

An engine that already registered its backing pages can bypass publication.
Use the optional `mori.umbp_sparse.page_refill` module on a ROCm worker
with Triton. Importing the base sparse APIs does not import this module.
The engine owns replacement, page generations, tail refresh and stream
ordering. This path does not register a second store or allocate an HBM
history pool.

```python
from mori.umbp_sparse.page_refill import MappedPages

# Once per worker and source view, before capture
pages = MappedPages(source, max_requests=capacity, tile_kib=4, max_ctas=32)

# In the producer stream during graph capture
ticket = pages.issue(out, pairs, count, error, versions=None)
pages.finish(ticket)
ready.record()
```

* Supply GPU-visible source pages and contiguous uint8 output with trailing
  shape `[64, 256]`. The source may interleave layers. Page 0 and slot 0
  are reserved. Keep the registered source, its owner, the output and the
  work buffers live and disjoint until all graph replays have drained.
* The int32 `pairs[capacity, 2]` array gives source page and destination
  slot. Use each destination at most once. The int32 device scalars
  `count` and `error` hold the active length and sticky error flags.
  Start a fresh run with zero error. Reject the whole step on error,
  including partial writes. Resolve ownership and generation before issue.
* `finish` consumes one host ticket. Record a device event on the issuing
  stream and have other streams wait on the event before consuming bytes.
  Call `pages.close()` after the final graph drain. A 4 KiB copy tile
  splits a 16 KiB transfer into four units without changing cache identity.
  With the default 16 KiB tile the kernel copies a whole page.
  Set `fused_check=True` on the 4 KiB path to validate during the copy.
  A failing fused copy may have written other valid tiles before the fault.

### Validation by component

| Scope | Tests under `tests/python/umbp/` |
| --- | --- |
| Host rows and recovery | `test_sparse_refill.py` |
| Sealed objects, dependencies and counters | `test_sparse_kv.py`, `test_sparse_topology.py`, `test_sparse_debug.py` |
| Mapped pages and graph replay | `test_page_refill.py` on a GPU with Triton |
| Device tiers and direct readers | `test_sparse_refill_device.py`, `test_sparse_refill_mflash.py`, `test_sparse_refill_xio.py` |

Run `bench_sparse_refill.py` separately for timing. Host tests do not
establish GPU correctness or device latency.

## One HiSparse decode step

1. The DSA indexer supplies the final logical Top-K to DSA decode.
   `forward_decode` asks `swap_in_selected_pages` for the page table before
   dispatching sparse MLA with that table and the current layer's KV buffer.
2. At a group's anchor, `_run_swap_in_kernel(record_plan=True)` performs the
   native anchor refill. It records per-request source **host pool row IDs**,
   destination **device pool row IDs**, and miss counts. A hit needs no I/O.
   Each skip layer has its own KV bytes even when it shares indices.
3. In the anchor's skip-layer loop, after the prefetch stream observes the
   producer stream, call **submit** for that skip layer in place of its
   copy-only kernel. Honor each count and the number of real requests.
   Snapshot or retain the plan until its last reader finishes. Prepare an
   immutable source lease and reserve private staging. Distinct active
   tickets require independent storage and exclusive access to each IoLink.
   MFlashKV `submit_batches(..., Read)` posts at most depth minus one pages
   per link here. Intervening attention/MLP work can run on the compute stream.
4. When that skip layer reaches `swap_in_selected_pages`, call **finish**
   before returning `top_k_device_locs_buffer`. For MFlashKV enqueue
   `finish_batches` after submit, on the same ordered I/O stream. It drains
   the first wave and issues any remaining waves. Check enqueue, completion
   and every active page's status. Assemble KV rows, then scatter successful
   data to reserved slots. Record the filled event after the last write and
   make the attention stream wait before dispatch. An enqueue return or a
   previously recorded layer event alone does not authorize consumption.
5. Preserve the engine's original query order and page table. Retirement
   waits for the last old attention and decode backup before a slot is
   overwritten. Aborting a batch drains all tickets, including other skip
   layers, before recycling source rows, scratch or links.

[DSA consumer](https://github.com/sgl-project/sglang/blob/8e172904b7794449f5f18976b3a9ffb46743f99d/python/sglang/srt/layers/attention/dsa_backend.py#L3487)
and [coordinator](https://github.com/sgl-project/sglang/blob/8e172904b7794449f5f18976b3a9ffb46743f99d/python/sglang/srt/managers/hisparse_coordinator.py#L1555).

## Boundaries and lifetime

| Interface | Inputs and postcondition |
| --- | --- |
| Publish sealed rows | Bind a rank-local layer and its live host row IDs to immutable KV bytes after the prefill backup or successful direct admission. A versioned object owns the byte layout, length, and backend lease. Keep the new decode tail on its valid host source until sealed. |
| Submit a layer | Consume one bounded miss plan. Map each source row to its backing range, deduplicate physical reads, and keep destination IDs in the original order. Submit reads into private storage. Host rows without a sealed copy can supply that row from the current host pool. |
| Acquire for attention | Finish every issued read. Validate all required bytes before writing the destinations. A failed batch may fail the decode or refill from a separately valid replica. Keep partially filled slots unpublished. Issue the scatter after prior readers/backup and order the consuming stream after scatter. |
| Release | Unpublish the logical mapping on engine release/retraction, keep the underlying object alive through pending I/O, then recycle it. On a transport fault requiring teardown, quarantine registrations until the transport guarantees that DMA has stopped. |

For contiguous MLA a row of width 576 at offset 4032 spans two 4 KiB
pages. The following row shares the second page. Read two pages and scatter
the two 576-byte rows. A direct read over a compact destination row would
overwrite neighboring slots. Nonlinear page layouts (including the DSV4
padded layout), speculative multi-step plans and graph replay require
layout-specific or device-native adapters. Keep their native paths active.
Host-side expansion/status checks in the eager path are synchronization
costs. Graph replay requires device-resident dynamic counts, persistent
descriptors, a replay-safe failure path, and exclusive link ownership.

### Eager interface and ordering

The engine serializes lifecycle calls for one coordinator. At admission,
`publish(owner, host_rows, layers)` snapshots the immutable prefill rows
for the skip layers. The owner is the live request pool slot. Publication is
atomic across these layers. Release removes its bindings before the slot is
returned to the allocator. A later admission creates fresh storage even
when both the request slot and the host row numbers repeat.
If the storage mirror fails, the host replica remains authoritative.
The coordinator retains the prompt row bindings for cancellation. A retry
may publish the same owner, layers and rows. Release before changing them.

`submit(layer, plan, host, destination)` records one ticket per skip layer.
`plan` is the pair `(src_rows, dst_rows)` returned by
`snapshot_plan(miss_src, miss_dst, miss_count, real_batch_size)`.
The eager adapter copies only active plan entries and can
reuse the plan snapshot for the whole group. It may submit disk work into
private storage before old readers finish. `finish(layer)` is called on
the current consumer stream. The eager implementation can join the worker
and issue the scatter directly on that stream; stream order then supplies
the filled dependency. A new writer also observes the decode backup stream.
`drain()` settles pending I/O without scattering. Releasing a request joins its affected tickets and cancels its sealed and
live-tail rows before host-slot reuse. Other requests retain their finish tickets.
Destruction and a group-wide abort drain all tickets. If the native anchor has
already updated LRU and a refill fails, the adapter must restore the
reserved rows from a valid replica or invalidate the worker before retry.

## Backend contracts

Use the pool's runtime byte stride for ordinary two-dimensional MLA Top-K.
Keep a later speculative, padded-layout or captured execution on its native
path. Link scheduling is per active batch. With one link and several
layers, finish the current transfer into private staging before submitting
another on that link, even if its consumer has not arrived yet. Defer only
consumption. An implementation with several links can finish each layer
closer to use, within its submit-time timeout. At high queue occupancy,
earlier finish can hide the remaining waves. Measure both policies against
the same eager baseline. Upstream publishes CUDA and Ascend initiators;
the two AMD transports below use the separately versioned Bates HIP fork.

| Backend | Source and submit | Finish, ownership and limits |
| --- | --- | --- |
| MFlashKV | Caller-owned registered 4 KiB scratch. Resolve an immutable managed extent to a link-relative block ID; group descriptors by link. Submit on the producer-ordered stream. | Finish on the I/O stream, gate every scatter on successful `IoStatus` and completion visibility. Later waves can extend exposed latency. A raw namespace allocator owns allocation, writes, and delayed reuse. A file offset cannot stand in for a namespace LBA. |
| MFlashKV HIP direct (`xio`) | The built-in setup takes a dedicated MFlashKV target queue. The HIP direct kernel uses XIO doorbell primitives. Local SSD DMA lands in registered GPU pages. | Provision an isolated QID and writable range. Submit and finish use the HIP direct API. A provider can also supply an externally activated controller-mode link. |
| Standalone ROCm XIO (`xio-native`) | The provisioner publishes a stable namespace extent. A worker submits reads to the XIO stateful NVMe queue. | Poll with a deadline, copy the private page to host and validate its sealed digest. Keep leases alive across failed completion until the owner can confirm DMA quiescence. |
| hipFile | A registered file handle and explicit byte offset; synchronously read into private GPU memory. Submit from a bounded worker for overlap. Resolve file ranges through the owner. | Check exact returned bytes and selected GPU context, join the worker, scatter, then order attention. Filesystem/driver fallback is platform-dependent; report measured DMA and host-staged bytes separately. Existing UMBP range-get can provide an eager object-based path. |
| CCO | A source owner exposes an immutable registered memory window. For local/peer load-store-accessible memory, gather from the validated local mapping into private storage. A staged SSD source must complete its disk read on the owner before the window is published. | The communicator, window and original allocation outlive the consumer copy. Require producer visibility and wait for completion before owner reclamation. A transport requiring RDMA or SDMA completion uses that transport's explicit fence. |
| Host / regular file | Native host rows cover unsealed tails. Buffered file page reads provide a portable byte-for-byte reference and fault-injection target. | EOF, short read, invalid range or worker exception fails the layer before scatter. |

[MFlashKV API](https://github.com/MiniMax-AI/MFlashKV/blob/d9abc9d/API_IOLINK.md),
[HIP direct](https://github.com/sbates130272/MFlashKV/blob/f3a233b/include/mflashkv/hip_direct.hpp),
[CCO](https://github.com/ROCm/mori/blob/e2d0b005/include/mori/cco/cco.hpp),
[UMBP GDS reads](../src/umbp/distributed/transfer/gds_engine.cpp).

## Acceptance

### Running the eager implementation

Install MORI and SGLang with the companion coordinator change. For a
shared-index DSA model enable HiSparse, disable CUDA graphs for the eager
measurement, and add this object to the existing `--hisparse-config` JSON:

```json
{"umbp_refill": {"backend": "file", "directory": "/mnt/kv"}}
```

Use an existing writable directory on the chosen filesystem. Each worker
publishes private segments on admission; the decode tail still reads
from the live host replica. When one segment supplies every requested row
as a distinct, whole 4 KiB page, refill publishes the validated batch
directly to its destination slots. Contiguous slots use one copy and
scattered slots use one indexed copy. `file` reads selected 4 KiB pages in a worker
thread. `hipfile` takes the same directory and requires MORI built with
hipFile headers and a working runtime. A private HIP stream orders scratch
allocation before DMA without synchronizing the compute stream. `umbp` uses the deployment from
`UMBPConfig.from_environment()` and its configured range-read route.
`cco` uses a rank-local, single-member CCO communicator, allocates a
registered window and gathers pages with the GPU-side CCO `Window.lsa_ptr`
primitive using MORI's Triton device bitcode. This exercises
the memory-window path and consumes GPU memory. Remote LSA, SDMA and IBGDA
require a peer-window provider and their own completion protocol.

### Host storage and CCO host proxy

The following settings share the anchor submit and pre-attention finish points
above. Each file segment belongs to one request and layer.

| `umbp_refill` backend | Submit and data path | Finish and requirements |
| --- | --- | --- |
| `posix` | A worker issues one synchronous pread per page into aligned pinned host memory. | Join the worker and copy the completed page batch to the consumer GPU before row assembly. |
| `io_uring` | The worker queues the deduplicated 4 KiB reads through UMBP's io_uring driver with depth 128. | Check all CQEs and byte counts. Selecting io_uring requires creating a real ring. |
| `linux_aio` | One kernel AIO context per reader submits up to 128 independent 4 KiB reads per wave into aligned pinned memory. | Drain every accepted operation and check each byte count before publishing the batch. Requires Linux native AIO. Direct I/O is enabled by default. |
| `cco-proxy` | One HIP wave posts up to 64 page IDs and their ordinals to the CCO device-to-host SPSC queue. A storage worker drains each wave, checks the descriptors, then reads the batch with POSIX, io_uring or Linux native AIO. | Join host I/O and copy private staging to HBM before scatter. Requires a build with the CCO proxy and a gfx942/gfx950 device. |
| `spdk` | Seal one UUID-prefixed 4 KiB object per page in an existing UMBP SPDK proxy tenant. A worker requests exactly the selected objects with `SpdkProxyTier::BatchReadIntoPtr`. | Validate each object's status, then transfer the completed host batch to HBM. Partial admission removes all keys. An interrupted eviction is retryable. |

For example, set the refill config to
`{"backend":"cco-proxy","directory":"/mnt/kv","io":"io_uring","direct":true}`.
The default `io` for CCO is `posix`. The proxy can also use `linux_aio`.
Use `{"backend":"linux_aio","directory":"/mnt/kv","timeout":5.0}` for
files on an O_DIRECT-capable filesystem. POSIX and io_uring enable O_DIRECT
with `"direct":true`. Buffered reads can hit the Linux page cache.
An explicit io_uring request reports the setup or mapping error if the host
policy prevents it. Each native file worker has a configurable deadline
in seconds (default 5), measured from submit and including queue time.
A finish timeout quarantines the worker and lets the coordinator recover from
the host mirror. Outstanding kernel I/O keeps its fd, reader and scratch
until completion and can delay process exit. The CCO transport carries control messages. The payload returns
through host staging. Its current eager producer receives page IDs from the
same CPU miss-plan snapshot as the other backends, so GPU queue setup and
the extra launch are part of its measured cost. This adapter uses the CCO
queue primitives with a storage dispatcher. The existing CCO verbs proxy
and the rank-local `cco` HBM window serve separate use cases.

Use `{"backend":"spdk","shm_name":"/umbp_spdk_proxy","tenant_id":0}` with
the SHM name and tenant assigned by a running UMBP SPDK daemon. The client
attaches to an existing READY channel and fails initialization if unavailable.
Provision the daemon's bdev separately. Report its bdev type and SHM cache
settings when comparing latency. The SPDK tier currently implements full
object reads, hence the per-page object layout and its extra metadata cost.
Set `UMBP_SPDK_RING_MB=0` and `UMBP_SPDK_PROXY_WRITE_BACK=0` on the daemon
to measure uncached bdev reads. On a machine without a granted NVMe namespace,
`UMBP_SPDK_SOFTWARE_BDEV_CONFIG` can point to an SPDK JSON configuration
using `bdev_aio_create` on a private regular file. Set `UMBP_SPDK_BDEV` to
that bdev's name. This mode starts SPDK without PCI or hugepages. Its timing
includes the kernel file I/O path.

To reproduce an eager refill comparison, run the following from the MORI checkout:

```bash
python tests/python/umbp/bench_sparse_refill.py --directory /mnt/kv \
  --misses 64 --iterations 200 --warmup 20 --gemms 4 --direct
```

For direct file reads the benchmark calls `fdatasync` on each buffered
fixture before warmup. The reported read intervals exclude this preparation.
Serving admission does not force a flush to storage for every layer.

Add `--spdk-shm NAME --spdk-tenant ID` to include a provisioned SPDK daemon.
The benchmark interleaves backend order on identical seeded 576-byte row plans,
clears the host replica, and checks the GPU bytes outside the measured interval.
It reports wall-clock submit, exposed finish wait through GPU completion, and
submit-to-ready p50/p99. The optional intervening work is a fixed count of
1536-square bf16 GEMMs. Publish cost and model-wide decode time are separate.

**Standalone XIO.** Select `xio-native` to bypass MFlashKV entirely.
This eager reference binds the ROCm XIO
[rxio C shim](https://github.com/ROCm/rocm-xio/blob/661e2df/docker/rocm-xio-engine/rocm-xio-hip.h).
Pass `library` pointing to a shared object built from the HIP shim and
librocm-xio (use the compile flags in the upstream Dockerfile.fio), and
`provider: "module:factory"`. The deployment factory receives the device
and returns an owner of an exclusive initialized stateful queue (`queue`,
the rxio_queue_ctx pointer from this same library). Provision at least one
4 KiB slot, with single_size=4096. Its `publish(cpu_uint8_tensor)` writes
and commits a padded immutable extent on that queue's namespace through
the owner's independent storage path. The reference shim uses NSID 1.
The writer must remain usable while XIO holds its queue. The returned
lease has `first_lba` in namespace logical blocks, `byte_length`, and
an idempotent `release()` that may be retried after an error. Its allocation stays valid
through outstanding reads and queue teardown. The owner's `close()`
must quiesce the queue or raise and keep its registrations alive. After
a transport fault, a nonblocking `try_quiesce()` must first confirm DMA has
stopped. Without that proof MORI retains the queue and leases in quarantine.

Submit posts work to one worker that issues `rxio_submit`, calls
`rxio_poll` with a per-page timeout (default 5 seconds), and copies slot
zero to private CPU staging. Finish joins
that work. The upstream stateful kernel polls the completion phase and the
shim reports HIP errors. MORI also validates each page against its SHA-256
at publication before passing it to scatter. Account for both host copies
and checksum time. A transport failure quarantines the queue. This backend
requires a deployment provisioner and is intended for comparison with HIP
direct, which keeps its read payload on the GPU.

For AMD MFlashKV use the [Bates HIP fork](https://github.com/sbates130272/MFlashKV/tree/f3a233b)
and a compatible XIO build. Build the optional Python bridge in the
fork's `src/hip` directory. Set `ARCH`, `DEPTH`, `XIO` and `XIO_BUILD`
just as for its examples, install pybind11 for the active Python, and run
`make -f /path/to/mori/examples/umbp/mflashkv/Makefile refill-bridge`.
Add the resulting shared object's directory to `PYTHONPATH`.

* `xio` uses the concrete XIO nvme-ep transport in the HIP direct fork.
  Set `target` to the dedicated MFlashKV target device, and set
  `target_index`, `queue_id`, `first_block` and `block_count` to the
  **exclusively granted** queue and writable range. Every instance writes
  sealed KV into this range starting at its first block. Sharing a range
  between workers corrupts KV. The standalone native-controller setup
  requires a separately provisioned link.
* `mflashkv` uses the fork's HIP RDMA initiator. Supply `hca`,
  `first_block`, `block_count`, and a fresh per-worker `exchange_directory`
  containing the exported `target.bin`. The worker publishes `peer.bin`.
  The target operator connects the peer, then creates `connected` in that
  directory. Setup times out after `connect_timeout` seconds (default 30).
  The endpoint descriptor does not advertise RDMA READ credits. The native
  bridge defaults to one outstanding READ. Set `rd_atomic` (1–16) up to
  the provisioned initiator and target QP limits. Exceeding the peer's
  limit can fault the GPU queue. Rebuild the bridge when updating this adapter.
* An embedding can instead supply `provider: "module:factory"` and
  `block_count`. The factory receives the aligned scratch tensor, block
  count and backend name. It returns an exclusive activated link covering
  that many link-relative writable blocks, with integer `device_link`,
  registration `lkey`, and `close()` which quiesces DMA before returning.
  Use this path to grant separate resources for each distributed worker.
  `capacity_pages` bounds registered scratch and reusable per-link request
  and status buffers (default 256). A subsequent submit on the same link
  first finishes its predecessor into private storage. Each wave uploads
  its active requests and resets the corresponding completion statuses.

For hipFile and MFlashKV, `timeout` bounds the host wait for a read or a
transport wave (seconds, default 5). A stalled hipFile call retains its own
fd and GPU scratch until return. A stalled MFlashKV kernel faults the link,
retains its descriptors and rejects close while the HIP stream is active.
The serving layer can recover from its live host copy. Device or process
recovery remains necessary if the underlying driver never returns.

The public Python entry points are `mori.umbp_sparse.SparseRefill`,
`snapshot_plan`, and `mori.umbp_sparse.backends.make_tier`. The anchor
performs one eager host snapshot of the device miss plan per group.
The file and MFlashKV tiers currently keep a complete prefill mirror.
The serving adapter requires `--disable-decode-cuda-graph` at startup.
Test correctness before
using these eager results to estimate useful overlap.

### Test criteria

Compare exact destination bytes and unchanged neighbor slots to the native
host refill. Exercise empty/padded plans, shared pages, cross-page and final
rows, a mixed native/cold batch, short reads and exceptions, delayed I/O,
abort and immediate host-slot reuse. Test two anchors with distinct data.
For hardware, compare 255/256 pages at depth 256, actual device bytes,
native vs refill attention output, exposed wait and decode latency at fixed
batch size. Separate compiled adapters, emulated tests and hardware runs
in results. Cold data in a mirror does not reduce host capacity until the
engine can release those host slots independently of the directory.

## vLLM V1 HiSparse worker interface

The Model Runner V2 HiSparse runtime already resolves logical top-k into
attention indices and a compact device miss plan. The leader resolves its
index group once. It stages followers early only when the model and runtime
enable group prefetch. Each layer supplies its own KV payload.

| Boundary | vLLM owns | MoRI adapter action |
| --- | --- | --- |
| Bind and seal | `HiSparseRuntime.bind_hot_cache/bind_source_cache`, worker mirror completion and source-block lifetime | Register rank-local layer/cache-group layout and hot view. Publish immutable, generation-tagged host row ranges after their mirror copy completes. New or mutable rows use the live replica. |
| Issue | `_resolve_and_stage_group` or `_stage_this_layer` on `group.copy_stream`, then `_swap_rows(shared_rows)` | Use selected slices of `swap_host_physical_rows`, `swap_device_physical_rows` and `swap_counts`. Submit once per participating layer after the producer event. Lease the plan or snapshot the active rows before vLLM reuses the workspace. |
| Consume | `swap_in` calls `wait_for_staged_swap` before returning `physical_topk_indices` and optional valid counts | Finish the layer ticket in submission order on its I/O stream. Check completion or complete recovery, publish hot slots, record the ready event after the final write, and make the consumer stream wait. |
| Recycle | Worker invalidation, preemption, request finish, reset or cache rebind | Retire the source generation and fence outstanding writes and previous attention reads before recycling the destination slots. Retain the backing segment until outstanding reads drain. |

For a connectivity adapter, wrap the cache op supplied by
`HiSparseBackend.create_cache_ops(runtime)`. Implement its five-argument
`hisparse_gather_compact(host, hot, src, dst, counts)` using
`snapshot_plan`, `SparseRefill.submit` and `finish` in the same copy-stream
call. The existing layer event can then cover the actual slot writes. The
source rows already index the host mirror. The hot destination is
`[blocks, block_size, row_width]`. For compact slot `s`, its byte address
is `base + (s // block_size) * block_stride_bytes + (s % block_size) * row_stride_bytes`.
Use a writable storage view or explicit byte strides when the blocks include
padding. Preserve the separately generated physical top-k in query order and
the valid counts for attention. On ROCm the host pool is rank-local.

For overlapping I/O, split the adapter at issue and consumption and extend
MoRI with the following worker-side contract. These signatures describe a
proposed interface.

```python
layer = worker.bind_layer(cache_group, layer_id, rank, host_view, hot_view, layout)
extent = worker.publish(layer, owner_generation, host_row_ranges, source_ready)
ticket = worker.submit(layer, device_plan, producer_stream, slot_lease)
ready = worker.finish(ticket, consumer_stream)
worker.retire(extent, last_use)
```

`device_plan` carries the device-resident int32 source rows, hot slots,
per-row miss counts, valid query rows and step generation. Handle empty plans
and graph padding on device. `layout` records row bytes, dtype/packing,
strides, block size and rank-local device. A ticket owns staging and
completion state per layer and step. Define backpressure for exhaustible
links or scratch and report per-batch failures before making the slots
visible. Backend capabilities must declare graph-capture support and whether
reads can populate registered GPU destinations. The eager Python interface
requires execution outside capture. The host proxy can consume a compact
batch on its worker thread. GPU-initiated backends can build transport
descriptors from the device plan. An MFlashKV implementation can overlap
tickets using independently owned links/staging or a single batched submission
covering their extents.

The existing connector's `start_load_kv` and request lifecycle are suitable
for mirror and ownership events. Decode misses become available in the
attention runtime after the indexer. The indexer and attention kernel keep
their current input/output contracts. The examined ROCm sparse MLA HiSparse
path requires gfx950, a BF16 model, a supported cache dtype and the 512+64
layout. End-to-end validation of that vLLM path requires a supported GPU.

[vLLM HiSparse runtime](https://github.com/vllm-project/vllm/blob/8860e18ced8b8d5ce7b914333a7d3a6672c96904/vllm/v1/hisparse/runtime.py#L961)
· [Index group](https://github.com/vllm-project/vllm/blob/8860e18ced8b8d5ce7b914333a7d3a6672c96904/vllm/v1/attention/backends/mla/index_group.py#L222)
· [Attention consumer](https://github.com/vllm-project/vllm/blob/8860e18ced8b8d5ce7b914333a7d3a6672c96904/vllm/model_executor/layers/attention/sparse_mla_attention.py#L1155)
· [ROCm eligibility](https://github.com/vllm-project/vllm/blob/8860e18ced8b8d5ce7b914333a7d3a6672c96904/vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py#L797).
