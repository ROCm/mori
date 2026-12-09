# Sparse KV refill for SGLang HiSparse

Design for the shared-index MLA decode path. Reference revisions are SGLang
[8e172904](https://github.com/sgl-project/sglang/tree/8e172904b7794449f5f18976b3a9ffb46743f99d)
and MORI e2d0b005. The engine owns Top-K selection, LRU, slot assignment
and attention's page table. UMBP binds sealed KV ranges to a physical source
and fills exactly the selected slots. The reference integration runs eagerly.

## One decode step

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

`submit(layer, src_rows, dst_rows, host, destination)` records one ticket
per skip layer. The eager adapter copies only active plan entries and can
reuse the plan snapshot for the whole group. It may submit disk work into
private storage before old readers finish. `finish(layer)` is called on
the current consumer stream. The eager implementation can join the worker
and issue the scatter directly on that stream; stream order then supplies
the filled dependency. A new writer also observes the decode backup stream.
`drain()` settles pending I/O without scattering. Release, destruction and
aborted groups drain before recycling resources. If the native anchor has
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
| XIO | Local NVMe via the HIP direct initiator in the Bates MFlashKV fork uses XIO nvme-ep. GPU writes SQ and rings the BAR doorbell; SSD DMA lands in registered GPU pages. A standalone XIO transport would need its own queue, PRP, and completion implementation. | The concrete XIO path can share the MFlashKV adapter with a distinct local-link setup. Provision an isolated QID and range externally. Keep queue and registration live through completion and teardown. |
| hipFile | A registered file handle and explicit byte offset; synchronously read into private GPU memory. Submit from a bounded worker for overlap. Resolve file ranges through the owner. | Check exact returned bytes and selected GPU context, join the worker, scatter, then order attention. Filesystem/driver fallback is platform-dependent; report measured DMA and host-staged bytes separately. Existing UMBP range-get can provide an eager object-based path. |
| CCO | A source owner exposes an immutable registered memory window. For local/peer load-store-accessible memory, gather from the validated local mapping into private storage. A staged SSD source must complete its disk read on the owner before the window is published. | The communicator, window and original allocation outlive the consumer copy. Require producer visibility and wait for completion before owner reclamation. A transport requiring RDMA or SDMA completion uses that transport's explicit fence. |
| Host / regular file | Native host rows cover unsealed tails. Buffered file page reads provide a portable byte-for-byte reference and fault-injection target. | EOF, short read, invalid range or worker exception fails the layer before scatter. |

[MFlashKV API](https://github.com/MiniMax-AI/MFlashKV/blob/d9abc9d/API_IOLINK.md),
[HIP direct](https://github.com/sbates130272/MFlashKV/blob/f3a233b/include/mflashkv/hip_direct.hpp),
[CCO](https://github.com/ROCm/mori/blob/e2d0b005/include/mori/cco/cco.hpp),
[UMBP GDS reads](../src/umbp/distributed/transfer/gds_engine.cpp).

## Acceptance

Compare exact destination bytes and unchanged neighbor slots to the native
host refill. Exercise empty/padded plans, shared pages, cross-page and final
rows, a mixed native/cold batch, short reads and exceptions, delayed I/O,
abort and immediate host-slot reuse. Test two anchors with distinct data.
For hardware, compare 255/256 pages at depth 256, actual device bytes,
native vs refill attention output, exposed wait and decode latency at fixed
batch size. Separate compiled adapters, emulated tests and hardware runs
in results. Cold data in a mirror does not reduce host capacity until the
engine can release those host slots independently of the directory.
