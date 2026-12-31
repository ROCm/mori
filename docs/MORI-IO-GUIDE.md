# MORI-IO Introduction

MORI-IO is AMD's point-to-point communication library that leverages GDR (GPU Direct RDMA) to achieve low-latency and high-bandwidth. Its current main use case is KVCache transfer in LLM inference.

## Table of Contents

- [Design & Concepts](#design--concepts)
- [Workflow](#workflow)
- [Architecture](#architecture)
- [Python API Quick Reference](#python-api-quick-reference)
- [Example: Basic Read/Write](#example-basic-readwrite)
- [Environment & Configuration](#environment--configuration)
- [XGMI transfers on the SDMA engines](#xgmi-transfers-on-the-sdma-engines)
- [Sharing NICs with MoRI EP](#sharing-nics-with-mori-ep)
- [Known Issues](#known-issues)
- [Simulation Mode](#simulation-mode)
- [Profiling MORI-IO with ROCTX Markers](#profiling-mori-io-with-roctx-markers)
- [Source Files](#source-files)

## Design & Concepts

- **IOEngine**: The primary interface for interacting with MORI-IO. It abstracts low-level details of P2P communications and provides high-level APIs for engine registration, memory registration, P2P transfer, etc.
- **Backend**: A backend represents and manages a specific transfer medium (e.g., RDMA, XGMI, FABRIC, OFI). It must be created before any data transfer can occur over that medium.
- **Engine Registration**: Before two engines can communicate, the remote engine must be registered with the local engine. This establishes the necessary context for initiating data transfers between them.
- **Memory Registration**: Application memory must be registered with a local engine before it can participate in data transfer. This ensures the engine can access and manage the memory efficiently during communication.
- **Read/Write**: One-sided transfer operations initiated by the initiator engine without active involvement from the target engine. These operations can move data directly between registered memory regions.
- **Batch Read/Write**: A batched form of one-sided operations, where multiple transfers are grouped and launched together. Batching reduces per-operation launch overhead and improves bandwidth utilization.
- **Session**: A pre-established transfer context between a pair of MemoryDesc objects. Sessions eliminate repetitive overheads such as connection setup, metadata exchange, and resource management, providing a lightweight and efficient path for repeated transfers.

## Workflow

The image below shows a typical workflow of using MORI-IO.

![MORI-IO workflow](mori_io_workflow.jpg)

## Architecture

From the application's perspective, MORI-IO provides 3 kinds of functionalities: engine registration, memory registration, and transfers.

The application is responsible for passing and registering engine descriptors among engines where transfers are expected to happen. Once engines are registered with each other, the application registers memory buffers on both initiator-side and target-side. Before initiating transfers from the initiator, the application needs to first pass the memory descriptors from the target side to the initiator side. After that, the application is ready to initiate transfers from the initiator engine. The transfer APIs return a `TransferStatus` that the application can use to query the state of corresponding transfers. Transfers are initiated asynchronously.

Inside MORI-IO, there are 5 components:

| Component | Description |
|-----------|-------------|
| **Slow Control Plane** | Exchanges metadata such as memory descriptors, RDMA QP numbers, and custom notification messages. Uses a built-in TCP server with a lightweight protocol (no 3rd-party libraries). |
| **Fast Control Plane** | Exchanges metadata on the critical path of transfers (e.g., remote engine completion notifications). Uses RDMA network to minimize performance penalty. |
| **Data Plane** | Transfers bulk data. Supported transports: RDMA, XGMI, FABRIC, OFI. TCP exists only in [simulation mode](#simulation-mode). |
| **Metadata Store** | Manages per-engine metadata. Each engine manages its own metadata (no centralized store). |
| **Transport Store** | Manages multiple transfer backends (RDMA, XGMI, FABRIC, OFI). Provides failover if one backend is in a failure state. |

![MORI-IO architecture](mori_io_arch.png)

## Python API Quick Reference

**Imports:**

```python
from mori.io import (
    IOEngine, IOEngineSession, IOEngineConfig,
    BackendType, MemoryLocationType, StatusCode, PollCqMode,
    RdmaBackendConfig, XgmiBackendConfig, FabricBackendConfig,
    EngineDesc, MemoryDesc,
    set_log_level,
)
```

**Core classes:**

| Class | Description |
|-------|-------------|
| `IOEngine` | Primary engine for P2P transfers — create backends, register engines/memory, issue transfers |
| `IOEngineSession` | Lightweight reusable session between two memory regions, lower per-transfer overhead |
| `IOEngineConfig` | Engine configuration: `host` (str), `port` (int) |
| `RdmaBackendConfig` | RDMA backend config: `qp_per_transfer`, `post_batch_size`, `num_worker_threads`, `poll_cq_mode`, `enable_notification`, `enable_transfer_chunking`, `chunk_bytes`, `max_chunks_per_transfer`, `num_nics_per_transfer` |
| `XgmiBackendConfig` | XGMI backend config: `num_streams` (default 64), `num_events` (default 64), `sdma_copy` (default `XgmiSdmaCopy.OFF`), `sdma_relay` (default `False`); see [XGMI transfers on the SDMA engines](#xgmi-transfers-on-the-sdma-engines) |
| `FabricBackendConfig` | FABRIC backend config: `num_streams` (default 64), `num_events` (default 64) |

**Enums:**

| Enum | Values |
|------|--------|
| `BackendType` | `Unknown`, `XGMI`, `RDMA`, `TCP` (simulation mode only), `FABRIC`, `OFI` (needs MORI built with libfabric) |
| `MemoryLocationType` | `Unknown`, `CPU`, `GPU` |
| `StatusCode` | `SUCCESS`, `INIT`, `IN_PROGRESS`, `ERR_INVALID_ARGS`, `ERR_NOT_FOUND`, `ERR_RDMA_OP`, `ERR_BAD_STATE`, `ERR_GPU_OP` |
| `PollCqMode` | `POLLING`, `EVENT` |

**IOEngine methods:**

| Method | Description |
|--------|-------------|
| `get_engine_desc()` | Get engine descriptor for remote registration |
| `create_backend(type, config)` | Create an RDMA, XGMI, FABRIC or OFI backend (TCP only in simulation mode) |
| `remove_backend(type)` | Remove a backend |
| `register_remote_engine(desc)` | Register a remote engine. A key already registered for another process, e.g. a peer that restarted under its key, is deregistered first, as by `deregister_remote_engine`, with a warning. Each engine draws a random `incarnation` when it is created, so this holds even when the restarted peer has the same address, port and pid. Registering the description it has again changes nothing, nor does one of the same engine taken before it bound its port. Registrations and deregistrations of one key run one at a time. |
| `deregister_remote_engine(desc)` | Deregister a remote engine. Over RDMA this fences it and at once unfences it: every QP to it is cut and its in-flight transfers fail, sessions to it report `alive()` False, its routes, memory regions, cached sessions and received notifications are forgotten, and its queued `pop_peer_failure()` events are dropped. The cut QPs are destroyed after `MORI_IO_FENCE_RELEASE_DELAY_MS`, and the engine is told in the background which were cut, so if it is still up it rebuilds its ends on its next transfer. To reconnect, for example after the peer restarted under the same key, register it again: new sessions get new QPs and fetch its memory regions anew. Connection builds to it already under way are waited out. An engine the application fenced stays fenced: deregistering it does not unfence it. A description of an engine the key was since registered over is ignored, with a warning, so a late cleanup of a restarted peer leaves its replacement connected. Over XGMI, sessions to it report `alive()` False and refuse transfers, its cached sessions are forgotten, and the IPC mappings of its memory are closed once the transfers already issued have finished (they complete, unlike over RDMA); a session made after registering it again maps its memory anew. |
| `fence_remote_engine(engine_key)` | Cut a peer off from this engine's memory so buffers it was writing into can be reused. Returns a `FenceResult`; only trust it when `ok` is set (`endpoints_failed == 0`, and `peer_known`: this engine had a connection with the key or has it registered, so a mistyped key is not ok). A known key can still be another peer's; a caller that cannot rule that out should also expect `endpoints_fenced > 0`. Only RDMA connections can be cut: once XGMI, fabric or OFI could have handed a peer access to this engine's memory (a mapping, an import or a key, which outlive deregistration), the fence reports that path as a failed endpoint, so `ok` stays false. The peer stays fenced (refused in both directions) until `unfence_remote_engine` |
| `unfence_remote_engine(engine_key)` | Let a fenced peer connect again; returns whether it was fenced. Call once nothing the peer still has in flight can reach buffers that were handed out. Does no network I/O: the peer is told in the background (best effort) and reconnects on its next transfer |
| `register_memory(ptr, size, device_id, mem_loc)` | Register memory by raw pointer |
| `register_torch_tensor(tensor)` | Register a PyTorch tensor |
| `deregister_memory(mem_desc)` | Deregister memory |
| `allocate_transfer_uid()` | Allocate unique transfer ID |
| `read(local_mem, l_offset, remote_mem, r_offset, size, uid)` | One-sided read (remote → local) |
| `write(local_mem, l_offset, remote_mem, r_offset, size, uid)` | One-sided write (local → remote) |
| `batch_read(...)` / `batch_write(...)` | Batched transfers |
| `batch_read_strided(local_mems, local_offsets, remote_mems, remote_offsets, sizes, rows, local_pitches, remote_pitches, uids)` | Batched reads of strided blocks (remote → local). Entry `i` is `rows[i]` rows of `sizes[i]` bytes, `local_pitches[i]` bytes apart in the local buffer and `remote_pitches[i]` bytes apart in the remote one, for example half of every row of a matrix. The arguments are lists per `(local_mem, remote_mem)` pair, as for `batch_read`, and the per-entry lists of one pair must have the same length (else `ERR_INVALID_ARGS`). An entry whose last row ends past the registered length of either buffer, `offset + (rows - 1) * pitch + size`, fails the pair with `ERR_INVALID_ARGS`, as does a pitch of 0 for an entry of more than one row. Over XGMI the strided entries of a batch are issued as one `hipMemcpy3DBatchAsync`, which needs ROCm 10.3 (HIP 7.18) to run on the SDMA engine of each link; earlier runtimes copy correctly but slower, and MORI built with HIP headers older than 7.1 copies row by row. RDMA, TCP, Fabric and OFI split each entry into one read per row. |
| `create_session(local_mem, remote_mem)` | Create reusable session |
| `pop_inbound_transfer_status(key, uid)` | Check inbound transfer status |

The engine and session methods release the GIL while they run, so other Python threads go on
while one of them waits on a peer, on a memory registration or on another thread's backend
change.

**TransferStatus methods:**

| Method | Description |
|--------|-------------|
| `InProgress()` | Transfer still in progress |
| `Succeeded()` | Transfer completed successfully |
| `Failed()` | Transfer failed. Over RDMA it reports only once none of the transfer's WRs can still move data, so its buffers may then be reused. Exception: when a submission gives up and has to move a QP to the error state, RDMA WRITE packets already on the wire can still land in the remote buffer shortly after; only a fence on the receiving side closes that window |
| `Code()` | Get status code |
| `Message()` | Get status message |
| `Wait()` | Block until transfer completes |

For FABRIC transfers, `MemoryDesc` exposes `fabric_handle` (the 64-byte fabric token, or `b""`
when none was exported), `vpod_id`, `vpod_ppod_id`, `fabric_offset`, `fabric_alloc_size`, and
`fabric_reason` (why no handle was exported; `""` on success). `create_backend(BackendType.FABRIC)`
raises and removes the backend if the `fabric_copy` kernel fails to compile or load.
`TransferStatus.Message()` reports routing rejection reasons and the
specific HIP call and error when a remote memory import fails. Registration failures also appear
in logs; when another backend is selected, an INFO log gives the Fabric reason and the fallback.

If a FABRIC event query fails after submission, `Message()` reports the error while
the status stays `IN_PROGRESS` until HIP confirms that the stream has drained.
Use C++ `WaitFor(timeoutMs)` for bounded polling. Keep the status, engine and both
buffers alive while the transfer is pending. A persistent GPU fault can block
`Wait()` indefinitely. A timeout alone does not make the buffers safe to reuse.

## Example: Basic Read/Write

```python
import torch
from mori.io import (
    IOEngine, IOEngineConfig, BackendType,
    RdmaBackendConfig, EngineDesc,
)

# Create engines on initiator and target
config = IOEngineConfig(host="127.0.0.1", port=8080)
initiator = IOEngine(key="initiator", config=config)
config.port = 8081
target = IOEngine(key="target", config=config)

# Create RDMA backends
rdma_config = RdmaBackendConfig(qp_per_transfer=1)
initiator.create_backend(BackendType.RDMA, rdma_config)
target.create_backend(BackendType.RDMA, rdma_config)

# Exchange and register engine descriptors
initiator_desc = initiator.get_engine_desc()
target_desc = target.get_engine_desc()
initiator.register_remote_engine(target_desc)
target.register_remote_engine(initiator_desc)

# Register GPU tensors
size = 1024 * 1024  # 1 MB
src_tensor = torch.randint(0, 256, (size,), device="cuda:0", dtype=torch.uint8)
dst_tensor = torch.zeros(size, device="cuda:1", dtype=torch.uint8)
initiator_mem = initiator.register_torch_tensor(dst_tensor)
target_mem = target.register_torch_tensor(src_tensor)

# Read: copy from target (remote) to initiator (local)
uid = initiator.allocate_transfer_uid()
status = initiator.read(initiator_mem, 0, target_mem, 0, size, uid)

# Wait for completion
while status.InProgress():
    pass
assert status.Succeeded()

# With sessions (lower overhead for repeated transfers)
sess = initiator.create_session(initiator_mem, target_mem)
uid = sess.allocate_transfer_uid()
status = sess.read(0, 0, size, uid)
while status.InProgress():
    pass
```

See `examples/io/example.py` for more complete examples including batch transfers.

## Environment & Configuration

| Setting | Description |
|---------|-------------|
| `set_log_level(level)` | Set MORI-IO log verbosity level |
| `MORI_IO_XGMI_SDMA_RECT` | Set to `0` to copy the strided entries of `batch_read_strided` over XGMI row by row, instead of as one batch of 2D copies. With `sdma_copy` on they go to the SDMA engines row by row either way. Read once per process. |
| `RdmaBackendConfig.qp_per_transfer` | Queue pairs per transfer (default 1, increase for higher bandwidth; with multi-NIC these QPs are spread across NICs, so aim for ≥2 QP per NIC). Env: `MORI_IO_QP_PER_TRANSFER` |
| `RdmaBackendConfig.poll_cq_mode` | CQ polling mode: `POLLING` (busy-wait, lower latency) or `EVENT` (interrupt-driven). Env: `MORI_IO_POLL_CQ_MODE` (`0`/`polling`, `1`/`event`) |
| `RdmaBackendConfig.post_batch_size` | WRs per `ibv_post_send` chain (default `-1` = auto). Env: `MORI_IO_POST_BATCH_SIZE` |
| `RdmaBackendConfig.num_worker_threads` | Worker threads for batch posting (default `1`; ignored when multi-NIC forces inline posting, and for chunked transfers from host memory). Env: `MORI_IO_NUM_WORKER_THREADS` |
| `RdmaBackendConfig.enable_notification` | Enable target-side completion notifications (default `True`). Env: `MORI_IO_ENABLE_NOTIFICATION` |
| `RdmaBackendConfig.enable_transfer_chunking` | Split a large single transfer into `chunk_bytes` chunks pipelined across QPs (default `False`). Lifts single-transfer bandwidth from single-outstanding (~28 GB/s) to NIC line rate. With `num_worker_threads` > 1 and GPU memory on the initiator, the worker threads post the chunks and segments are not merged; otherwise posting is inline. Env: `MORI_IO_ENABLE_CHUNKING` |
| `RdmaBackendConfig.chunk_bytes` | Chunk size when chunking is on (default `65536` = 64 KB). Messages ≤ this are unchanged. Env: `MORI_IO_CHUNK_BYTES` |
| `RdmaBackendConfig.max_chunks_per_transfer` | Cap on chunks per transfer to bound WR/SQ usage (default `64`). Env: `MORI_IO_MAX_CHUNKS` |
| `RdmaBackendConfig.num_nics_per_transfer` | Stripe a transfer across this many NICs (default `1`). Adaptive by memory type: GPU memory stays single-NIC (PCIe-bound); host memory stripes across NUMA-local NICs. Env: `MORI_IO_NUM_NICS_PER_TRANSFER` |
| `XgmiBackendConfig.sdma_copy` | Whether XGMI transfers run on the SDMA copy engines: `XgmiSdmaCopy.OFF` (default), `PREFER` or `REQUIRE`. Env: `MORI_IO_XGMI_COPY_SDMA` (`0`/`off`, `1`/`prefer`, `require`). See [XGMI transfers on the SDMA engines](#xgmi-transfers-on-the-sdma-engines) |
| `XgmiBackendConfig.sdma_relay` | With `sdma_copy` on, whether an engine-level batch call sends part of its busiest links' bytes through other GPUs (default `False`). Env: `MORI_IO_XGMI_SDMA_RELAY` (`0`/`off`, `1`/`on`). See [Relays](#relays) |
| `MORI_IO_TC` / `MORI_IO_SL` | Traffic class (the IP TOS byte, DSCP × 4) and service level of the QPs on MORI's ibverbs path: MORI-IO's, and EP / shmem / CCO's when they run over it. Each falls back to `MORI_RDMA_TC` / `MORI_RDMA_SL` (EP's) when unset, so by default IO shares EP's class; with neither set, the device default class and SL `0`. Each side sends with its own QPs' values: set them in the processes on both sides. Invalid values are ignored without a warning. `MORI_IO_TC_DISABLE=1` leaves the traffic class to the device default. See [Sharing NICs with MoRI EP](#sharing-nics-with-mori-ep). |
| `MORI_IO_QP_MAX_SEND_WR` | SQ depth of each IO QP in WRs (default `8192`, capped by the device; 32767 on ionic). A QP keeps at most this many WRs posted, and the transfers to one peer share its QPs: a post that finds the SQ full waits for completions, up to `MORI_IO_SQ_BACKOFF_TIMEOUT_US` (default 5 s), then fails the transfer. The post batch (`post_batch_size`) is clamped to it. It bounds the bytes in flight per peer: QPs per transfer × depth × WR size. |
| RC retry budget | The RC QP retry attributes applied at RTS, bounded so an out-of-range value is ignored rather than failing QP setup. `MORI_IO_QP_TIMEOUT` (0–31, default `14`; local ACK timeout = `4.096us * 2^timeout`; `0` disables it and lets an unresponsive peer stall indefinitely), `MORI_IO_QP_RETRY_CNT` (0–7, default `7`), `MORI_IO_QP_RNR_RETRY` (0–7, default `7`; `7` = retry RNR NAKs forever), `MORI_IO_QP_MIN_RNR_TIMER` (0–31, default `12`; IB-spec RNR NAK backoff). Each also honors a transport-wide `MORI_RDMA_QP_*` fallback (e.g. `MORI_RDMA_QP_TIMEOUT`) that tunes the shmem/CCO QPs sharing this path. The `MORI_IO_QP_*` name wins whenever it is set, including when its value is out of range — an invalid IO-specific value falls back to the built-in default, never to the `MORI_RDMA_QP_*` value. |
| `MORI_IO_QP_MAX_RD_ATOMIC` | RDMA READs (and atomics) each QP keeps in flight, applied as `max_rd_atomic` at RTS. Unset (the default) keeps the device limit; a value of `0`, or at or above the device limit, is ignored. The ionic driver rounds the value down to `2^k - 1` (1, 3, 7, 15). Set it to `1` on AINIC firmware that mishandles retransmitted READs (see [Known Issues](#known-issues)). Also honors the transport-wide `MORI_RDMA_QP_MAX_RD_ATOMIC` fallback, like the RC retry attributes. |
| `MORI_IO_FAIL_ON_ASYNC_EVENT` | When enabled, a fatal verbs async event (QP/CQ/device fatal) fails every in-flight transfer on the affected endpoints and marks them degraded so later submissions fail fast instead of hanging on a dead QP. Default on; set `0` to disable and restore the previous hang-until-timeout behavior. |
| `MORI_IO_PORT_DOWN_FAIL_FAST` | Default on. After local PORT_ERR, new transfers using that port fail synchronously until PORT_ACTIVE or a one-second port recheck confirms ACTIVE. Already admitted transfers and their notification SENDs keep their normal retry behavior. Set `0` to disable admission rejection; peer failure reporting remains enabled. Port recovery does not rebuild QPs that exhausted their retry budget. |
| `MORI_IO_FENCE_RELEASE_DELAY_MS` | The connections a fence cut (QPs, CQs, notification buffers) and the sessions it evicted are kept while the peer is fenced, so their QP numbers cannot go to new QPs, and destroyed this long after the peer is unfenced (default `10000`). `deregister_remote_engine` releases the QPs it cuts the same way. The fence already stops every new use of them; the delay covers a notification send that passed admission just before the fence, the poll loop's last pass, a caller returning from a session it took before the fence, and a write of the peer still retrying on its side of a cut QP, so keep it above the peer's transport retry budget (`MORI_IO_QP_TIMEOUT`, `MORI_IO_QP_RETRY_CNT`). |
| `IOEngineConfig.port = 0` | Auto-bind to a free port |
| `LD_LIBRARY_PATH` | MORI-IO loads libibverbs dynamically at runtime (`dlopen` of `libibverbs.so` / `libibverbs.so.1`) rather than linking it. To use an out-of-tree libibverbs, put its directory on `LD_LIBRARY_PATH`. |

UMBP (the upper-layer cache pool) exposes a separate set of runtime-tunable
env vars for distributed master / pool client / SPDK proxy timing. Those are
out of scope for MORI-IO; see [`src/umbp/doc/runtime-env-vars.md`](https://github.com/ROCm/mori/blob/main/src/umbp/doc/runtime-env-vars.md).

## XGMI transfers on the SDMA engines

By default the XGMI backend copies with `hipMemcpyPeerAsync`, which runs a kernel for segments up to 1 MiB
(`ROC_P2P_SDMA_SIZE`). With `sdma_copy` on, the calling CPU thread posts every segment to the local GPU's SDMA
engines instead. No kernel is launched, so a transfer does not wait for compute units and takes none from the model.

```python
from mori.io import BackendType, XgmiBackendConfig, XgmiSdmaCopy

engine.create_backend(BackendType.XGMI, XgmiBackendConfig(sdma_copy=XgmiSdmaCopy.REQUIRE))
# One call for many source tensors and peers: one list entry per (source tensor, target buffer).
statuses = engine.batch_write(src_mems, src_offsets, dst_mems, dst_offsets, sizes, uids)
for status in statuses:
    status.Wait()
```

- **ROCm.** 7.0 or later, and 7.1 for memory from PyTorch's `expandable_segments:True`, for which older ones do not
  say which GPUs map it. Before that, SDMA cannot start a transfer.
- **`PREFER` or `REQUIRE`.** When SDMA cannot start a transfer, `PREFER` logs a warning once and uses `hipMemcpy`;
  `REQUIRE` fails the transfer. That happens when both ends are on one GPU, when ROCr recommends no engine for the
  pair, when its engines have no free hardware queue, when the local GPU does not map both ends, when
  `HSA_ENABLE_SDMA=0`, `HSA_ENABLE_PEER_SDMA=0` or `HSA_REV_COPY_DIR=1` is set, and after an SDMA copy failed or
  stalled.
- **Ordering.** A transfer does not wait for any stream. Finish the kernels that write the source before it starts,
  and start the kernels that read the destination after `Wait()` returns.
- **Memory.** The source of a write needs no IPC handle, so any tensor of the local GPU can be registered for it. The
  destination of a peer in another process needs one: PyTorch memory has none with `expandable_segments:True`.
  Keep both ends allocated until the transfer has finished; `hipFree` does not wait for it.
- **Segment size.** Each segment costs about 7 us besides its bytes. On MI355X one link moves 57 GB/s in 8 MiB
  segments, 45 GB/s in 1 MiB ones and 16 GB/s in 128 KiB ones. Segments of 16 to 64 KiB go to ROCr many at a time
  when it has a batch copy (ROCm 7.14 has, 7.1 has not; `HSA_SDMA_LINEAR_B2B=0` turns this off): 42 to 53 GB/s, but on
  one engine, so for all peers together. Smaller segments are slow, 1.2 GB/s at 8 KiB. Segments contiguous on both
  sides are merged.
- **Strided reads.** `batch_read_strided` sends each row as a segment of its own, instead of a batch of 2D copies,
  which launch kernels before HIP 7.18. Short rows are slow, as above.
- **First use.** The first transfer to a peer opens the hardware queues of its engines: 30 to 80 ms, once per peer and
  process. Make one before serving starts.
- **Link load.** Transfers to different peers run at once and fill their xGMI links, which the model's own transfers
  use too. To leave room for them, split a large migration into rounds of one `batch_write` each and start the
  rounds on a clock: a share of every peer's bytes per round, so that all links finish together.

### Relays

A migration rarely loads the links evenly, and the busiest one decides how long it takes. With `sdma_relay=True` an
engine-level `batch_write` or `batch_read` takes bytes off its busiest links and has the SDMA engines of other GPUs
copy them. The relay GPU reads the source and writes the destination directly: no staging buffer, no kernel.

```python
config = XgmiBackendConfig(sdma_copy=XgmiSdmaCopy.REQUIRE, sdma_relay=True)
```

- **One call for all peers.** Each call is planned alone, from the bytes it has for each peer, so put the transfers to
  every peer into it. Sessions and single `read` / `write` calls use the direct link.
- **Who can relay.** A GPU that is visible to the calling process and maps both ends. Every GPU does for memory from
  `hipMalloc` and PyTorch's default allocator. With `expandable_segments:True` only the tensor's own GPU does, so such
  a source is not relayed. When no GPU can relay, the transfer goes direct, with one warning.
- **Which segments.** The largest first. Those of 16 to 64 KiB that go in batches are not relayed.
- **More traffic.** Relayed bytes cross two links. An expert migration over 8 GPUs moves about 7% more in total, over
  links of every GPU.
- **Warm up.** The first batch that needs a relay for a peer opens its hardware queue, which takes about 40 ms. A call
  that needs ten new ones takes 0.4 s, and all of them on 8 GPUs 1.7 s, once per process. Migrate a few layers before
  serving starts.
- **Read or write.** Both are equally fast with relays, but reads take fewer hardware queues. An SDMA engine has 8 for
  all processes, and a process keeps those it has used. With 8 processes, reads take 2 per engine. Writes take up to 7
  on every second engine. When the model uses SDMA too, for example in a fused operator, prefer reads, or let the
  model create its queues first: relays skip an engine that has none left.

## Sharing NICs with MoRI EP

When MORI-IO moves KV cache over the NICs that MoRI EP uses (prefill to decode in PD disaggregation, a KV store
feeding the decode nodes), EP can slow down although the NICs are far from busy on average. A transfer leaves at
line rate; when it sits in EP's queue on the switch port toward the receiving node, the EP packets behind it wait,
and so does every decode step it overlaps. What decides this is how many bytes are in flight, not the average
bandwidth.

### Check first

1. **The traffic class of each QP.** EP over IBGDA (the default) uses `MORI_RDMA_TC` / `MORI_RDMA_SL`. MORI-IO uses
   `MORI_IO_TC` / `MORI_IO_SL`, each falling back to its `MORI_RDMA_*` counterpart, so by default KV is in EP's class.
   EP, shmem and CCO read `MORI_IO_TC` / `MORI_IO_SL` too when they run over the ibverbs path
   (`MORI_ENABLE_HOST_PROXY=1`, `ccoProxy`, the KIWI dispatch / combine). A process with none of these set sends with
   the device default class. TC values are the IP TOS byte, DSCP × 4; an invalid value is ignored without a warning.
   With `MORI_APP_LOG_LEVEL=info` QPs log what they got: `ibverbs attr.ah_attr.sl:... traffic_class:...` on the
   ibverbs path, `ionic attr...` on ionic's IBGDA path.
2. **What the classes are on this cluster.** The DSCP to priority map, the PFC no-drop (lossless) priorities and the
   scheduling weights, on the NICs (`nicctl show qos` on ionic, `mlnx_qos -i <netdev>` on mlx5) and on the switches,
   which must agree. It differs between clusters. On ionic, `mori setup` maps every DSCP to priority 0 (lossy), then
   DSCP 26 to priority 3, the one lossless class, and DSCP 48 to priority 6 for CNPs; on mlx5 it sets only DSCP 26 and
   keeps the other mappings. Running `mori setup`, also as `source $(mori setup --path)`, reconfigures the NICs with
   sudo; on a configured cluster take `MORI_RDMA_TC` (the lossless DSCP × 4) and `MORI_RDMA_SL` (its priority) from
   the QoS shown instead.
3. **Whether KV delays EP.** While KV runs, the receiving node's ECN-marked packets rise (`rx_rdma_ecn_pkts`, counted
   per port over all queues), so do the CNPs at the nodes sending to it (`rx_rdma_cnp_pkts`), and the decode steps,
   or the dispatch / combine kernels, that a KV burst overlaps take longer. Compare per step: with a quarter of the KV
   of the first table below, the average rose by 0.3% while the 4 of 19 steps a burst overlapped took 6% to 18%
   longer. NIC byte counters do not show it, since EP sends the same bytes over longer steps.

### Settings

- **Nothing**, while transfers stay below line rate per NIC. vLLM's MoRIIO READ with its defaults (1 QP per
  transfer) peaked at about 230 Gb/s per 400G NIC and did not slow EP. Check again after raising `qp_per_transfer`
  or enabling chunking for more KV bandwidth.
- **A. Bound the bytes in flight**, KV staying in EP's class. On the side that calls `read` / `write`:

  ```bash
  export MORI_IO_ENABLE_CHUNKING=1
  export MORI_IO_CHUNK_BYTES=1048576   # split segments larger than 1 MiB into 1 MiB WRs
  export MORI_IO_MAX_CHUNKS=4096       # >= the largest transfer / chunk size; the default 64 enlarges the chunks
  export MORI_IO_QP_PER_TRANSFER=1
  export MORI_IO_QP_MAX_SEND_WR=2      # WRs in flight per QP
  ```

  - The SQ depth counts WRs per QP, and all transfers to one peer share its QPs, so per peer at most QPs per transfer
    × depth × WR size are in flight (2 MiB above); concurrent peers add up. 2 to 4 MiB per peer worked on the
    measured cluster; 4 QPs with depth 4 and 1 MiB chunks (16 MiB) did not help.
  - The depth bounds WRs, not bytes. Chunking splits a WR only where one of its segments is larger than the chunk;
    segments up to the chunk size are posted as they are (inline, adjacent ones merge into WRs of up to 2 segments on
    ionic, 4 elsewhere; through the worker threads, from GPU memory, each segment is its own WR). Work out the WR
    size from the transfer's segments and set the depth from it: small WRs with a small depth cost throughput.
  - On ionic MORI-IO warns that one QP per transfer is prone to SQ full; that is the intent here. 4 QPs with depth 1
    are the alternative (4 MiB with 1 MiB chunks).
  - A full SQ makes the post wait, up to `MORI_IO_SQ_BACKOFF_TIMEOUT_US`. Builds without the post-batch clamp fail a
    post batch above the depth with `SQ request exceeds capacity`; there, also set `MORI_IO_POST_BATCH_SIZE` and the
    framework's post batch (vLLM: `VLLM_MORIIO_POST_BATCH_SIZE`) to at most the depth.
  - The cost is the peak rate of one transfer: 28 GB/s per NIC with 2 MiB in flight, 45 GB/s unbounded in a class
    of its own.
  - `MORI_IO_*` variables override the `RdmaBackendConfig` a framework passes. `MORI_IO_LOG_LEVEL=info` logs the
    resulting config (`RdmaBackend created with config`); its `maxSendWr` is the value passed in, not
    `MORI_IO_QP_MAX_SEND_WR`, so check the depth by its effect.
- **B. Give KV its own queue.** Pick a DSCP that the NICs and switches map to another priority than EP's, and set
  `MORI_IO_TC` to that DSCP × 4 and `MORI_IO_SL` to that priority in the MORI-IO processes on both sides (a READ's
  data is sent by the side being read). EP over the ibverbs path in the same process would move along with it; use A
  there.
  If the priority is lossy, as DSCP 0 is under `mori setup` on ionic:
  - Several sources writing one NIC at once (incast) lose packets. Writes recover through NAKs; reads through the
    local ACK timeout, `4.096 us * 2^MORI_IO_QP_TIMEOUT` per loss (67 ms at the default 14), see the incast table. A
    transfer fails only after `MORI_IO_QP_RETRY_CNT` retries of one packet; none did here.
  - Host-memory receive buffers on the NUMA node away from the NIC lose packets too; in EP's lossless class they
    trigger PFC and slow EP instead. Keep them on the NIC's NUMA node.
- **A and B together** when several sources write one NIC: no retransmissions, EP +0.7% under 2:1 incast.
- **Not effective.** Pacing that keeps large batches. DCQCN, unless the QPs sit on a DCQCN-enabled profile
  (`nicctl show dcqcn`); on the measured cluster they did not, so CNPs flowed and no QP slowed down. Sending KV only
  between decode steps removes the slowdown, but delays every transfer by about one step and fits about 10 GB/s per
  node.

### Measured

MI355X nodes with 8 AMD Pollara 400 NICs each, rail-only RoCE. NIC QoS from `mori setup` on ionic: DSCP 26
lossless with 90% of the DWRR weight, DSCP 0 lossy with 10%, SL 0 throughout (the NICs classify by DSCP); the
switches marked ECN in DSCP 26's queue and never in DSCP 0's. EP: the EP16 MoE decode of vLLM over two nodes, 64
sequences per rank, steps of about 185 ms of which 56 ms are dispatch and combine, over IBGDA in DSCP 26. Columns:
the decode step against the stretch before the KV, ECN-marked packets the decode node received, the time of one
transfer.

KV written by MORI-IO from a third node into one decode node, 1 GiB on each of 3 NICs per transfer, 6.7 transfers
per second, 4 QPs per transfer:

| KV posted as | DSCP | Decode step | ECN marks/s | 1 GiB transfer p50 |
|---|---|---|---|---|
| 16 MiB batches, 2 in flight | 26, EP's | +12.2% | 64,178 | 32.4 ms |
| the same | 0 | +0.1% | 0 | 23.8 ms |
| 2 MiB batches, 1 in flight | 26 | +0.3% | 11 | 38.2 ms |
| 4 MiB batches, 1 in flight | 26 | +0.8% | 8,119 | 31.6 ms |
| 16 MiB batches paced to 25 GB/s per NIC | 26 | +10.9% | 49,722 | 42.6 ms |

The same KV from two sources at once into one node (2:1 incast), written by the sources or read by the decode node:

| KV | DSCP | Decode step | Retransmitted packets/s | Transfer p50 / p99 |
|---|---|---|---|---|
| written, 16 MiB batches, 2 in flight | 26 | +9.1% | 0 | 29.7 / 50.3 ms |
| the same | 0 | +0.4% | about 100,000 | 23.9 / 68.5 ms |
| written, 2 MiB batches, 1 in flight | 26 | +0.5% | 0 | 38.6 / 57.3 ms |
| the same | 0 | +0.7% | 0 | 38.9 / 57.3 ms |
| read, 16 MiB batches, 2 in flight | 26 | +7.7% | 0 | 27.1 / 51.2 ms |
| the same | 0 | +0.3% | 118 | 23.8 / 118.4 ms |

These batches were split by the application. Settings A keep the same bytes in flight out of one large transfer;
they ran in the PD setup below (the last row, and with 1 QP per transfer) without errors.

PD in vLLM, one prefill node and the decode above, MoRIIO's READ mode (each decode node reads the KV of its new
requests, about 19 GB/s per node):

| MORI-IO settings | DSCP | Decode step | KV burst p99 per NIC |
|---|---|---|---|
| defaults (1 QP per transfer) | 26 / 0 | 215.0 / 215.0 ms | 226 Gb/s |
| `MORI_IO_QP_PER_TRANSFER=4` | 26 / 0 | 215.0 / 212.2 ms | 354 Gb/s |
| 4 QPs, 1 MiB chunks, depth 4 (16 MiB in flight) | 26 | 215.0 ms | 322 Gb/s |

### Counters

Under `/sys/class/infiniband/<dev>/ports/1/hw_counters/` (ionic names; other NICs name them differently):

| Counter | What it tells |
|---|---|
| `rx_rdma_ecn_pkts` | ECN-marked packets received: a switch queue toward this node is filling |
| `rx_rdma_cnp_pkts` | CNPs received: this node's packets were marked further on |
| `tx_rdma_retx_pkts`, `tx_rdma_ack_timeout` | Retransmitted packets, local ACK timeouts |
| `resp_rx_outouf_seq`, `req_rx_pkt_seq_err` | Out-of-sequence packets as responder, sequence-error NAKs as requester: about one per loss recovered by NAK |

PFC pause time per priority: `ethtool -S <netdev>`, `tx_pripause_<p>_1us_count` and `rx_pripause_<p>_1us_count`.
[`ainic-netmon`](https://github.com/ROCm/mori/blob/main/tools/netmon/README.md) samples the RDMA counters every 2 ms
(dashboards: [`examples/monitoring/netmon`](https://github.com/ROCm/mori/blob/main/examples/monitoring/netmon/README.md));
to see the effect, put the decode's per-step time on the same time axis as one node's receive rate and ECN marks.

## Known Issues

### AINIC firmware: retransmitted RDMA READs lose data or fail the QP

On AMD Pollara (AINIC) 1.117.5 firmware after `a-45`, an RDMA READ that is retransmitted while its QP keeps several READs in flight can go wrong. This was seen on `1.117.5-a-77` and `1.117.5-a-196`, not on `1.117.5-a-45`; until a firmware build with the fix is available, treat every 1.117.5 build after `a-45` as affected. A MORI-IO read, which is an RDMA READ, can then:

- fail with `Work Request Flushed Error` and no `[ROOT CAUSE]` completion before it: the firmware moved the QP to the error state without failing a work request (`a-77`);
- report success with whole 4 KiB packets of its data never written (`a-77`);
- report success before all of its data is written, the rest landing up to about 2 s later, occasionally after the buffer has been reused (`a-196`, seen in a KVM guest with SR-IOV VFs).

It happens only when READs are retransmitted, that is when the reader is backpressured (for example READ buffers on the other NUMA node, or many QPs or large READs per NIC); `tx_rdma_ack_timeout` and `req_rx_cqe_err` under `/sys/class/infiniband/<dev>/ports/1/hw_counters/` then grow.

**Workaround:** set `MORI_IO_QP_MAX_RD_ATOMIC=1`, so that each QP keeps one READ in flight. In testing, the `a-196` symptoms did not occur with it; on `a-77` no QP failed silently any more, and data went missing only under heavy receive backpressure with many QPs per NIC. Throughput dropped by about 4% without other load; with small chunks (64 KiB) use more QPs per transfer. Without this setting, MORI-IO logs this known issue once per process, at the first READ over such firmware.

## Simulation Mode

With `MORI_IO_SIM_ENABLE=1`, MORI-IO runs without GPUs or NICs: `create_backend` builds a
simulated RDMA, TCP or XGMI backend. Engines, routing, sessions, transfer status, a TCP
control plane (remote memory check, notifications, peer failure) all run for real; no bytes
move, and each transfer completes after a modelled delay. This lets a GPU-free simulator run
real inference processes, for example sglang PD disaggregation, through their MORI-IO code.

A transfer of `n` segments and `b` bytes holds its link for
`b / bandwidth + n * per_segment + per_op` and completes `latency` after that. Transfers of one
engine queue on a link in order. The link is

- over RDMA the NIC of the local memory, writes and reads on their own: one per GPU, and one per
  NUMA node for host memory;
- over XGMI the one from the source GPU to the destination GPU, for writes and reads alike;
- over TCP the NIC of the host, writes and reads on their own.

GPUs are told apart by their number on the node: a simulated engine maps its ordinals through
`HIP_VISIBLE_DEVICES` (or `CUDA_VISIBLE_DEVICES`) and `ROCR_VISIBLE_DEVICES`.

On hardware the per-segment and per-op costs are mostly CPU time: the calling thread builds and
posts the work requests inside `batch_write`, while the NIC moves the bytes of earlier requests.
An entry with `post_on_host: 1` models that. The calling thread pays `n * per_segment + per_op`
(it sleeps once its unpaid post time passes 200 us, so short calls return at once and the time is
exact in aggregate), the link carries only `b / bandwidth`, and the transfer completes at
`max(post, wire) + latency`. Use it when the time between a caller's `batch_write` calls matters,
for example a prefill engine that posts KV chunks between forward passes.

| Setting | Description |
|---------|-------------|
| `MORI_IO_SIM_ENABLE` | `1` to simulate. |
| `MORI_IO_SIM_BACKEND` | `tcp` or `xgmi`: simulate an RDMA request as that backend. TCP exists only in simulation. |
| `MORI_IO_SIM_GPU` | The GPU whose catalog entry times XGMI, for example `mi355x`. |
| `MORI_IO_SIM_NIC` | The NIC whose catalog entries time RDMA and TCP, for example `pollara400`. |
| `MORI_IO_SIM_CATALOG` | Catalog file(s) to read, comma-separated. An entry replaces an earlier one for the same backend and GPU or NIC. |
| `MORI_IO_SIM_<RDMA\|TCP\|XGMI>_{BW_GBPS,LATENCY_US,SEGMENT_NS,OP_US,POST_ON_HOST}` | Override one value. |
| `MORI_IO_SIM_TIME_SCALE` | Divide every delay by this factor. |
| `MORI_NODE_ID` | Node identity for XGMI's same-node check, to simulate several nodes on one host. |
| `MORI_SIM_LINK_LIB` | A library with the links of the simulated hardware, see [Link model](#link-model). |

The timing of each backend comes from a catalog of measured hardware, a flat YAML file read
when a simulated backend is created. The wheel ships one as `mori/io/sim_catalog.yaml`
([source](https://github.com/ROCm/mori/blob/main/python/mori/io/sim_catalog.yaml)). XGMI
entries are per GPU and RDMA and TCP entries per NIC, since the numbers change with each
generation:

```yaml
- backend: xgmi
  gpu: mi355x
  bandwidth_gbps: 61.4
  latency_us: 9
  per_segment_ns: 19500
  per_op_us: 0
  hardware: "AMD Instinct MI355X, xGMI full mesh, 72 GB/s per direction per GPU pair"

- backend: rdma
  nic: pollara400
  bandwidth_gbps: 47.4
  latency_us: 20
  per_segment_ns: 255
  per_op_us: 4.3
  qp_per_transfer: 4        # the RDMA config it was measured with
  num_worker_threads: 4
  hardware: "AMD Pensando Pollara 400, 400GbE"
```

```bash
export MORI_IO_SIM_CATALOG=$(python -c "import mori.io, os; print(os.path.join(os.path.dirname(mori.io.__file__), 'sim_catalog.yaml'))")
export MORI_IO_SIM_GPU=mi355x MORI_IO_SIM_NIC=pollara400
```

selects these. A name the catalog does not have is an error that lists the names it has.
Without a selection, or for a backend the
selected hardware has no entry for (TCP above), uncalibrated guesses are used and a warning is
logged.

RDMA timing depends on the config, so an engine whose `qp_per_transfer` or
`num_worker_threads` differ from the entry's logs a warning. To time other hardware or another
config, add an entry with its measured numbers to a catalog file of your own. The
model does not cap a single transfer's bandwidth: without `enable_transfer_chunking`, one RDMA
transfer alone reaches only about half the link, which the simulator does not reproduce.

### Link model

The catalog gives one bandwidth per backend. To make it depend on which GPU sends to which, set
`MORI_SIM_LINK_LIB` to a shared library that exports `mori_sim_link_model()`
([header](https://github.com/ROCm/mori/blob/main/include/mori/utils/sim_link_model.h)). It has two
functions:

- `place`: where memory of this process is, as a number of the library's choice. MORI-IO asks when
  the memory is registered, and the answer travels with its `MemoryDesc`, so each end is placed by
  the process that owns it.
- `rate`: the bytes per second that one transfer between two places gets over RDMA, XGMI, TCP or
  PCIe.

```c
#include <mori/utils/sim_link_model.h>
#include <stdlib.h>

/* Two racks with 400 Gb/s inside and 100 Gb/s between them; RACK is set per process. */
static uint64_t place(int memory, int index, const void* addr) {
  const char* rack = getenv("RACK");
  return rack ? 1 + atoi(rack) : 0;
}
static double rate(uint64_t src, uint64_t dst, int transport) {
  return src == dst ? 50e9 : 12.5e9;
}
const mori_sim_link_model_t* mori_sim_link_model(void) {
  static const mori_sim_link_model_t model = {MORI_SIM_LINK_MODEL_VERSION, sizeof(model), place, rate};
  return &model;
}
```

A transfer then runs at the lower of this rate and the bandwidth from the catalog or
`MORI_IO_SIM_<BACKEND>_BW_GBPS`, or at this rate when neither gives one. The other costs stay those
of the profile, and so does the backend: an RDMA transfer inside a node asks for the RDMA rate. Set
the variable on both sides; without a place for one end, or without a path between them, the
profile's bandwidth is used and a warning names the reason. The rate is that of a transfer alone: the queues above are the only contention.
UMBP reads the same variable for its copies between host and GPU, see
[UMBP simulation](umbp-simulation.md).

## Profiling MORI-IO with ROCTX Markers

MORI-IO provides optional, runtime-gated ROCTX timeline markers for use with
`rocprofv3 --marker-trace`. The following variables are disabled by default and
operate independently:

- `MORI_ROCTX` enables same-thread host submission ranges around MORI-IO
  batch-write dispatch and RDMA posting paths. They measure host-side submission
  and post work only, not completion latency.
- `MORI_ROCTX_TRANSFER` enables process-wide ranges that begin immediately
  before posting a signaled RDMA work request and end on the CQ polling thread
  after its CQE is observed. They measure post-to-completion latency.

Marker fields `bytes=` and `id=` identify application payload bytes (not
physical RoCE wire bytes) and MORI's logical transfer ID, respectively. Key host
marker families are `mori.io.*` and `mori.rdma.batch_post.*`; transfer markers
use `mori.rdma.io_transfer[.read]`.

Although generic to MORI-IO, these markers can help observe KV-cache
post-to-completion latency in prefill/decode-disaggregated vLLM or SGLang
deployments configured to use MORI-IO.

```bash
export MORI_ROCTX=1
export MORI_ROCTX_TRANSFER=1
rocprofv3 --marker-trace -- <your MORI command>
```

Either variable can be enabled alone. Enabled values include `1`, `on`, and
`true`; disable a variable by unsetting it or setting it to `0`, `off`, or
`false`.

## Source Files

| File | Description |
|------|-------------|
| `python/mori/io/__init__.py` | Public exports |
| `python/mori/io/engine.py` | Python IOEngine and IOEngineSession classes |
| `src/pybind/pybind.cpp` | Python module entry point |
| `src/pybind/mori.cpp` | IO binding registration (`RegisterMoriIo`) |
| `examples/io/example.py` | Complete usage examples (read, write, batch, session) |
| `tests/python/io/test_engine.py` | Comprehensive test suite |
| `tests/cpp/io/bench_engine.cpp` | Performance benchmark (default, nixlbench-matching) |
| `tests/python/io/benchmark.py` | Performance benchmark (Python, kept for parity) |
| `docs/MORI-IO-BENCHMARK.md` | Benchmark commands and results |

### NIC fault injection (test builds)

Configure with `-DENABLE_IO_FAULT_INJECTION=ON`. Production builds leave this off.
`MORI_IO_FAULT` accepts one rule (an invalid rule aborts the process, so a typo never runs fault-free), for example
`async_event:value=cq_err:op=write`, `port_down:op=write`, or
`port_flap:value=200:op=write`. Async event rules require a supported event name
or its numeric `ibv_event_type`; `skip`, `count`, `qpn`, and `op` filter matching
posts. SRQ events are rejected because MORI-IO does not use an SRQ. Port rules
accept only `count=1`. Runtime injection errors are logged and fail the catalog
without throwing through the data path. QP/CQ/device fatal injections change the
corresponding data-path state; dead CQ/device markers survive Disarm and watch removal, and are retired with
their owning endpoint/context. New allocations do not inherit those markers. Port down
lasts until explicit Disarm, while flap recovers after its duration even if the
rule is disarmed earlier. Automatic
rule exhaustion stops new triggers without clearing a port-down interval.

Run `MORI_IO_FAULT_CATALOG=async_events.yaml ./build_fault/tests/cpp/test_fault_injection`
for the async catalog, or add `--check-catalog` to validate rules without GPU/NIC
access. `--check-async-sources` exercises the async source plumbing on the CPU.
The default catalog is `ibverbs.yaml`. Each hardware entry uses GPU 0 and GPU 1;
the CPU checks create no engine.
Synthetic events must not race endpoint destruction: they do not acquire the
provider's event lifetime protection. The fault catalog exits without teardown.

Port overrides and events are published together before the triggering post,
so concurrent Disarm queues recovery after PORT_ERR. For a fatal async rule
matching notification SEND, the FI-only BeforeNotify hook waits up to 5 s for
the data status to reach SUCCESS before sending the notification. This makes
notification failure tests reproducible; normal builds add no wait.
