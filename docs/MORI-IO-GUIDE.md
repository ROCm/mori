# MORI-IO Introduction

MORI-IO is AMD's point-to-point communication library that leverages GDR (GPU Direct RDMA) to achieve low-latency and high-bandwidth. Its current main use case is KVCache transfer in LLM inference.

## Table of Contents

- [Design & Concepts](#design--concepts)
- [Workflow](#workflow)
- [Architecture](#architecture)
- [Python API Quick Reference](#python-api-quick-reference)
- [Example: Basic Read/Write](#example-basic-readwrite)
- [Environment & Configuration](#environment--configuration)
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
    RdmaBackendConfig, XgmiBackendConfig,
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
| `XgmiBackendConfig` | XGMI backend config: `num_streams` (default 64), `num_events` (default 64) |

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
| `register_remote_engine(desc)` | Register a remote engine |
| `deregister_remote_engine(desc)` | Deregister a remote engine |
| `fence_remote_engine(engine_key)` | Cut a peer off from this engine's memory so buffers it was writing into can be reused. Returns a `FenceResult`; only trust it when `ok` is set (`endpoints_failed == 0`, and `peer_known`: this engine had a connection with the key or has it registered, so a mistyped key is not ok). A known key can still be another peer's; a caller that cannot rule that out should also expect `endpoints_fenced > 0`. Only RDMA connections can be cut: once XGMI, fabric or OFI could have handed a peer access to this engine's memory (a mapping, an import or a key, which outlive deregistration), the fence reports that path as a failed endpoint, so `ok` stays false. The peer stays fenced (refused in both directions) until `unfence_remote_engine` |
| `unfence_remote_engine(engine_key)` | Let a fenced peer connect again; returns whether it was fenced. Call once nothing the peer still has in flight can reach buffers that were handed out. Does no network I/O: the peer is told in the background (best effort) and reconnects on its next transfer |
| `register_memory(ptr, size, device_id, mem_loc)` | Register memory by raw pointer |
| `register_torch_tensor(tensor)` | Register a PyTorch tensor |
| `deregister_memory(mem_desc)` | Deregister memory |
| `allocate_transfer_uid()` | Allocate unique transfer ID |
| `read(local_mem, l_offset, remote_mem, r_offset, size, uid)` | One-sided read (remote → local) |
| `write(local_mem, l_offset, remote_mem, r_offset, size, uid)` | One-sided write (local → remote) |
| `batch_read(...)` / `batch_write(...)` | Batched transfers |
| `create_session(local_mem, remote_mem)` | Create reusable session |
| `pop_inbound_transfer_status(key, uid)` | Check inbound transfer status |

**TransferStatus methods:**

| Method | Description |
|--------|-------------|
| `InProgress()` | Transfer still in progress |
| `Succeeded()` | Transfer completed successfully |
| `Failed()` | Transfer failed. Over RDMA it reports only once none of the transfer's WRs can still move data, so its buffers may then be reused. Exception: when a submission gives up and has to move a QP to the error state, RDMA WRITE packets already on the wire can still land in the remote buffer shortly after; only a fence on the receiving side closes that window |
| `Code()` | Get status code |
| `Message()` | Get status message |
| `Wait()` | Block until transfer completes |

For FABRIC transfers, `TransferStatus.Message()` reports routing rejection reasons and the
specific HIP call and error when a remote memory import fails. Registration failures appear
in logs; when another backend is selected, an INFO log gives the Fabric reason and the fallback.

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
| `RdmaBackendConfig.qp_per_transfer` | Queue pairs per transfer (default 1, increase for higher bandwidth; with multi-NIC these QPs are spread across NICs, so aim for ≥2 QP per NIC). Env: `MORI_IO_QP_PER_TRANSFER` |
| `RdmaBackendConfig.poll_cq_mode` | CQ polling mode: `POLLING` (busy-wait, lower latency) or `EVENT` (interrupt-driven). Env: `MORI_IO_POLL_CQ_MODE` (`0`/`polling`, `1`/`event`) |
| `RdmaBackendConfig.post_batch_size` | WRs per `ibv_post_send` chain (default `-1` = auto). Env: `MORI_IO_POST_BATCH_SIZE` |
| `RdmaBackendConfig.num_worker_threads` | Worker threads for batch posting (default `1`; ignored when chunking / multi-NIC forces inline posting). Env: `MORI_IO_NUM_WORKER_THREADS` |
| `RdmaBackendConfig.enable_notification` | Enable target-side completion notifications (default `True`). Env: `MORI_IO_ENABLE_NOTIFICATION` |
| `RdmaBackendConfig.enable_transfer_chunking` | Split a large single transfer into `chunk_bytes` chunks pipelined across QPs (default `False`). Lifts single-transfer bandwidth from single-outstanding (~28 GB/s) to NIC line rate. Forces single-thread inline posting (ignores `num_worker_threads`). Env: `MORI_IO_ENABLE_CHUNKING` |
| `RdmaBackendConfig.chunk_bytes` | Chunk size when chunking is on (default `65536` = 64 KB). Messages ≤ this are unchanged. Env: `MORI_IO_CHUNK_BYTES` |
| `RdmaBackendConfig.max_chunks_per_transfer` | Cap on chunks per transfer to bound WR/SQ usage (default `64`). Env: `MORI_IO_MAX_CHUNKS` |
| `RdmaBackendConfig.num_nics_per_transfer` | Stripe a transfer across this many NICs (default `1`). Adaptive by memory type: GPU memory stays single-NIC (PCIe-bound); host memory stripes across NUMA-local NICs. Env: `MORI_IO_NUM_NICS_PER_TRANSFER` |
| `MORI_IO_TC` / `MORI_IO_SL` | Traffic class (the IP TOS byte: `104` is DSCP 26) and service level of the IO QPs. When unset they take `MORI_RDMA_TC` / `MORI_RDMA_SL`, the values MoRI EP and shmem use (`source $(mori setup --path)` exports them), so by default IO shares EP's class; the SL is `0` if neither is set. `MORI_IO_TC_DISABLE=1` leaves the traffic class to the device default. See [Sharing NICs with MoRI EP](#sharing-nics-with-mori-ep). |
| `MORI_IO_QP_MAX_SEND_WR` | SQ depth of each IO QP in WRs (default `8192`, capped by the device; 32767 on ionic). A transfer keeps at most this many WRs per QP posted: a post that finds the SQ full waits for completions, up to `MORI_IO_SQ_BACKOFF_TIMEOUT_US` (default 5 s), then fails the transfer. The post batch (`post_batch_size`) is clamped to it. With chunking it bounds the bytes a transfer keeps in flight (QPs × depth × chunk). |
| RC retry budget | The RC QP retry attributes applied at RTS, bounded so an out-of-range value is ignored rather than failing QP setup. `MORI_IO_QP_TIMEOUT` (0–31, default `14`; local ACK timeout = `4.096us * 2^timeout`; `0` disables it and lets an unresponsive peer stall indefinitely), `MORI_IO_QP_RETRY_CNT` (0–7, default `7`), `MORI_IO_QP_RNR_RETRY` (0–7, default `7`; `7` = retry RNR NAKs forever), `MORI_IO_QP_MIN_RNR_TIMER` (0–31, default `12`; IB-spec RNR NAK backoff). Each also honors a transport-wide `MORI_RDMA_QP_*` fallback (e.g. `MORI_RDMA_QP_TIMEOUT`) that tunes the shmem/CCO QPs sharing this path. The `MORI_IO_QP_*` name wins whenever it is set, including when its value is out of range — an invalid IO-specific value falls back to the built-in default, never to the `MORI_RDMA_QP_*` value. |
| `MORI_IO_QP_MAX_RD_ATOMIC` | RDMA READs (and atomics) each QP keeps in flight, applied as `max_rd_atomic` at RTS. Unset (the default) keeps the device limit; a value of `0`, or at or above the device limit, is ignored. The ionic driver rounds the value down to `2^k - 1` (1, 3, 7, 15). Set it to `1` on AINIC firmware that mishandles retransmitted READs (see [Known Issues](#known-issues)). Also honors the transport-wide `MORI_RDMA_QP_MAX_RD_ATOMIC` fallback, like the RC retry attributes. |
| `MORI_IO_FAIL_ON_ASYNC_EVENT` | When enabled, a fatal verbs async event (QP/CQ/device fatal) fails every in-flight transfer on the affected endpoints and marks them degraded so later submissions fail fast instead of hanging on a dead QP. Default on; set `0` to disable and restore the previous hang-until-timeout behavior. |
| `MORI_IO_PORT_DOWN_FAIL_FAST` | Default on. After local PORT_ERR, new transfers using that port fail synchronously until PORT_ACTIVE or a one-second port recheck confirms ACTIVE. Already admitted transfers and their notification SENDs keep their normal retry behavior. Set `0` to disable admission rejection; peer failure reporting remains enabled. Port recovery does not rebuild QPs that exhausted their retry budget. |
| `MORI_IO_FENCE_RELEASE_DELAY_MS` | The connections a fence cut (QPs, CQs, notification buffers) and the sessions it evicted are kept while the peer is fenced, so their QP numbers cannot go to new QPs, and destroyed this long after the peer is unfenced (default `10000`). The fence already stops every new use of them; the delay covers a notification send that passed admission just before the fence, the poll loop's last pass, a caller returning from a session it took before the fence, and a write of the peer still retrying on its side of a cut QP, so keep it above the peer's transport retry budget (`MORI_IO_QP_TIMEOUT`, `MORI_IO_QP_RETRY_CNT`). |
| `IOEngineConfig.port = 0` | Auto-bind to a free port |
| `LD_LIBRARY_PATH` | MORI-IO loads libibverbs dynamically at runtime (`dlopen` of `libibverbs.so` / `libibverbs.so.1`) rather than linking it. To use an out-of-tree libibverbs, put its directory on `LD_LIBRARY_PATH`. |

UMBP (the upper-layer cache pool) exposes a separate set of runtime-tunable
env vars for distributed master / pool client / SPDK proxy timing. Those are
out of scope for MORI-IO; see [`src/umbp/doc/runtime-env-vars.md`](https://github.com/ROCm/mori/blob/main/src/umbp/doc/runtime-env-vars.md).

## Sharing NICs with MoRI EP

When MORI-IO moves KV cache over the NICs that MoRI EP uses for dispatch and combine (prefill to decode in PD
disaggregation, a KV store feeding the decode nodes), the transfers can slow EP although the NICs' average load is
far below line rate. This section covers when that happens, how to confirm it, and the MORI-IO settings that avoid it.

The numbers are from MI355X nodes with 8 AMD Pollara 400 (AINIC, 400 GbE) NICs each, rail-only RoCE, with the QoS
that `mori setup` applies on ionic: DSCP 26 to priority 3, the only PFC no-drop class, 90% of the DWRR weight; every
other DSCP to priority 0, lossy, 10%; CNPs on DSCP 48. EP is the EP16 MoE decode of vLLM over two nodes (64 sequences
per rank, 92 MoE layers, a decode step of about 185 ms of which 56 ms are dispatch and combine). EP and KV both use
traffic class 104 (DSCP 26) unless a row says otherwise. KV comes from MORI-IO on a third node writing into one of
the decode nodes, unless a row says otherwise.

### Why KV slows EP

- MORI-IO hands a transfer to the NIC as fast as its QPs take WRs. With the defaults (an SQ depth of 8192 WRs per QP,
  the post batch sized to the transfer) a transfer is posted at once and leaves back to back at line rate.
- When KV and EP use the same traffic class they share one egress queue on the switch port toward the receiving
  node. EP packets that arrive while a KV burst fills that queue wait behind it; every dispatch and combine waits for
  its slowest peer, so the whole decode step gets longer. A NIC that sends both (a KV source that also runs EP) adds
  the same wait on its own side.
- What decides the slowdown is how many bytes of a transfer are in flight at line rate, not the average bandwidth.
  The same 20 GiB/s of KV into one node slowed the decode by 12% when posted as 16 MiB batches with 2 in flight, and
  by 0.3% as 2 MiB batches with 1 in flight. Pacing does not help while the batches stay large (16 MiB batches at
  25 GB/s per NIC: +11%).
- It happens per step. At a quarter of that rate, the 4 of 19 decode steps that a KV burst overlapped took 197 to
  219 ms instead of 185 ms, while the average over the window rose by only 0.3%.
- NIC byte counters do not show it: EP sends the same bytes, spread over a longer step. What shows it is ECN marks at
  the receiving node during each KV burst, CNPs at the nodes sending to it, and the per-step time or EP kernel time
  (see [Checking a deployment](#checking-a-deployment)).

### Measured

KV written into one decode node, every transfer 1 GiB on each of 3 NICs, 6.7 transfers per second (about 20 GiB/s).
Change of the decode step and of the mean dispatch time against the time just before the KV started, ECN-marked
packets the decode node received, and the time of one transfer (1 GiB on one NIC):

| KV posted as | KV traffic class | Decode step | Dispatch | ECN marks/s | Transfer p50 (per NIC) |
|---|---|---|---|---|---|
| 16 MiB batches, 2 in flight per NIC | 104, EP's | +12.2% | +27% | 64,178 | 32.4 ms (33 GB/s) |
| the same | 0 (lossy) | +0.1% | -0.5% | 0 | 23.8 ms (45 GB/s) |
| 2 MiB batches, 1 in flight | 104 | +0.3% | -0.5% | 11 | 38.2 ms (28 GB/s) |
| 4 MiB batches, 1 in flight | 104 | +0.8% | -0.1% | 8,119 | 31.6 ms (34 GB/s) |
| 16 MiB batches paced to 25 GB/s per NIC | 104 | +10.9% | +27% | 49,722 | 42.6 ms (25 GB/s) |

KV shaped like PD transfers (170 MiB on each of the 8 NICs per transfer, 5 transfers per second into one node,
16 MiB batches with 2 in flight), written by the source or read by the decode node as MoRIIO's READ mode does:

| KV | Written | Read |
|---|---|---|
| traffic class 104 | +4.4% to +4.6% | +4.7% |
| traffic class 104, 4 MiB batches with 1 in flight | +0.2% | +0.4% |
| traffic class 0 | +0.1% | +0.2% |

Two sources writing one decode node at once (2:1 incast, the same total KV):

| KV posted as | KV traffic class | Decode step | Retransmitted packets/s | Time per transfer p50 / p99 |
|---|---|---|---|---|
| 16 MiB batches, 2 in flight | 104 | +9.1% | 0 | 29.7 / 50.3 ms |
| the same | 0 | +0.4% | about 100,000 | 23.9 / 68.5 ms |
| 2 MiB batches, 1 in flight | 104 | +0.5% | 0 | 38.6 / 57.3 ms |
| the same | 0 | +0.7% | 0 | 38.9 / 57.3 ms |

The decode node reading from two sources at once in traffic class 0: time per transfer p99 51 ms to 118 ms (lost READ
responses wait for the ACK timeout, 67 ms at the default `MORI_IO_QP_TIMEOUT=14`).

PD in vLLM with MoRIIO's READ mode (each decode node reads every new request's KV, about 19 GB/s per decode node):

| MORI-IO settings | KV traffic class | Decode step | KV bursts, p99 over 2 ms per NIC |
|---|---|---|---|
| defaults (1 QP per transfer) | 104 / 0 | 215.0 / 215.0 ms | 226 Gb/s |
| `MORI_IO_QP_PER_TRANSFER=4` | 104 / 0 | 215.0 / 212.2 ms | 354 Gb/s |
| 4 QPs, 1 MiB chunks, SQ depth 4 (16 MiB in flight per transfer) | 104 | 215.0 ms | 322 Gb/s |

### Configuring MORI-IO next to MoRI EP

1. **Know which traffic class each uses.** EP's QPs take `MORI_RDMA_TC` / `MORI_RDMA_SL`; MORI-IO's take `MORI_IO_TC`
   / `MORI_IO_SL` and fall back to `MORI_RDMA_TC` / `MORI_RDMA_SL`. After `source $(mori setup --path)` both are in
   the one lossless class unless `MORI_IO_TC` is set. With `MORI_APP_LOG_LEVEL=info` every QP logs the SL and traffic
   class it got (`ibverbs attr.ah_attr.sl:... traffic_class:...` for MORI-IO; `ionic attr.ah_attr.sl:...` for EP on
   ionic).
2. **Pull-style KV with one QP per transfer needs nothing.** With the defaults, MoRIIO's READ mode stays well below
   line rate per NIC and did not slow EP (above). Revisit when raising `qp_per_transfer` or enabling chunking for
   more KV bandwidth: that is what brings the KV to line rate.
3. **Transfers that reach line rate: bound the bytes each transfer keeps in flight.** KV stays in the lossless class
   and nothing is lost:

   ```bash
   export MORI_IO_ENABLE_CHUNKING=1
   export MORI_IO_CHUNK_BYTES=1048576   # 1 MiB WRs
   export MORI_IO_MAX_CHUNKS=4096       # >= the largest transfer / chunk size, or the chunks grow
   export MORI_IO_QP_PER_TRANSFER=1
   export MORI_IO_QP_MAX_SEND_WR=2      # in flight per transfer: QPs x SQ depth x chunk = 2 MiB
   ```

   - The batch rows in the tables above were split by the application (one 2 MiB or 4 MiB batch posted at a time).
     These settings make MORI-IO keep the same bytes in flight out of one large transfer; that path itself was only
     run in the PD READ setup (last table, and 1 MiB chunks with depth 4 and one QP there without errors).
   - The bound is per transfer, summed over its QPs. Raising the QPs per transfer needs a smaller SQ depth: 4 QPs
     with depth 4 and 1 MiB chunks keep 16 MiB in flight, which did not help (last table).
   - The default `MORI_IO_MAX_CHUNKS=64` turns a 1 GiB transfer into 64 chunks of 16 MiB.
   - A post that finds the SQ full waits for completions (up to `MORI_IO_SQ_BACKOFF_TIMEOUT_US`), so the SQ depth acts
     as flow control rather than an error. The post batch is clamped to the SQ depth; MORI-IO releases without the
     clamp fail a post batch larger than the depth with `SQ request exceeds capacity`, so set
     `MORI_IO_POST_BATCH_SIZE` to at most the depth there (and the framework's own post batch setting, for example
     vLLM's `VLLM_MORIIO_POST_BATCH_SIZE`).
   - The cost is the peak rate of one transfer: with 2 MiB in flight one NIC moved 28 GB/s, against 45 GB/s
     unbounded in a class of its own (first table). Transfers no larger than the bound are not affected.
   - `MORI_IO_*` environment variables override the matching `RdmaBackendConfig` fields that a framework passes.
4. **Or move KV to its own traffic class** with `MORI_IO_TC` (and `MORI_IO_SL` where the SL selects the priority), so
   that EP no longer queues behind it. It has to be a separate queue on the switch as well. With `mori setup`'s QoS
   the only other class is priority 0 (`MORI_IO_TC=0`), which is lossy and gets 10% of the DWRR weight:
   - With one source per receiving NIC nothing is lost, and KV transfers get faster (median 24 ms instead of 32 ms)
     because they no longer share EP's queue.
   - With several sources writing one NIC at once (incast) the switch drops packets. Writes recover through NAKs: a
     loss resends what was in flight behind it (about 1,400 packets per loss here), adding 15 to 20 ms to the p99.
     Reads recovered only through the local ACK timeout (`4.096 us * 2^MORI_IO_QP_TIMEOUT`, 67 ms at the default
     14), which more than doubled their p99. No transfer failed: an RC QP fails only after `MORI_IO_QP_RETRY_CNT`
     (default 7) retries of one packet.
   - On AINIC firmware 1.117.5 builds after `a-45`, retransmitted READs can lose data (see
     [Known Issues](#known-issues)); set `MORI_IO_QP_MAX_RD_ATOMIC=1` before putting READs in a lossy class there.
     The runs above used `1.117.5-a-45`.
   - Receive buffers in host memory on the NUMA node away from the NIC cannot take line rate. In the lossy class the
     NIC then drops (3,400 retransmitted packets/s); in the lossless class it sends PFC pauses instead and EP waits
     behind them (+23% decode step). Keep host-memory KV buffers on the NIC's NUMA node.
5. **Several sources per receiving NIC: do both.** KV in its own traffic class with the in-flight bound above had no
   retransmissions and slowed EP by 0.7% under 2:1 incast.
6. **What did not help.**
   - Pacing that keeps large batches (above).
   - DCQCN: on ionic `mori setup` writes its DCQCN parameters to DCQCN profile 1. On the nodes measured here the
     QPs stayed on profile 0 (`match_default` 0, no match rules; `nicctl show dcqcn`), which has DCQCN off: CNPs were
     sent, but no QP slowed down.
   - Sending KV only between decode steps (the framework signals each step and the KV source waits for it) removed the
     slowdown (+4.6% to +0.1%), but delayed every transfer by about one step (p50 about 250 ms) and fit only about
     10 GB/s per node into the gaps between steps.

### Checking a deployment

- `nicctl show qos` on ionic: the DSCP to priority map, the PFC no-drop priorities and the DWRR weights. A
  separate traffic class for KV helps only if the switch maps its DSCP to a separate queue too.
- Counters of each RDMA device under `/sys/class/infiniband/<dev>/ports/1/hw_counters/` (the ionic names; mlx5 and
  bnxt name theirs differently):

  | Counter | What it tells here |
  |---|---|
  | `rx_rdma_ecn_pkts` | ECN-marked packets this node received: the switch queue toward this node is filling. Rises during every KV burst into the node when KV shares EP's class |
  | `rx_rdma_cnp_pkts` | CNPs this node received: its packets were marked at the far end. Rises at the KV source and at the EP peers of a node that receives KV |
  | `tx_rdma_retx_pkts`, `tx_rdma_ack_timeout` | Retransmitted packets and local ACK timeouts of this node's QPs |
  | `resp_rx_outouf_seq`, `req_rx_pkt_seq_err` | Out-of-sequence packets seen as responder, sequence-error NAKs received as requester: about one per loss recovered through a NAK |

  With one source writing one decode node in EP's class: 55,884 ECN marks/s at that node, CNPs 37,171/s at the
  source and 5,470/s at the other decode node; all zero with the KV in traffic class 0.
- PFC pause time per priority: `ethtool -S <netdev>`, `tx_pripause_<p>_1us_count` (sent) and
  `rx_pripause_<p>_1us_count` (received).
- [`ainic-netmon`](https://github.com/ROCm/mori/blob/main/tools/netmon/README.md) samples the RDMA counters every
  2 ms; its Grafana dashboards are in
  [`examples/monitoring/netmon`](https://github.com/ROCm/mori/blob/main/examples/monitoring/netmon/README.md). To see
  EP slowing, put the decode's per-step time (or its EP kernel time from a profiler trace) on the same time axis as
  one node's receive rate and ECN marks: the steps a KV burst overlaps are the long ones.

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
`b / bandwidth + n * per_segment + per_op` and completes `latency` after that. Each engine has
one link per direction, and transfers queue on it in order.

| Setting | Description |
|---------|-------------|
| `MORI_IO_SIM_ENABLE` | `1` to simulate. |
| `MORI_IO_SIM_BACKEND` | `tcp` or `xgmi`: simulate an RDMA request as that backend. TCP exists only in simulation. |
| `MORI_IO_SIM_GPU` | The GPU whose catalog entry times XGMI, for example `mi355x`. |
| `MORI_IO_SIM_NIC` | The NIC whose catalog entries time RDMA and TCP, for example `pollara400`. |
| `MORI_IO_SIM_CATALOG` | Catalog file(s) to read, comma-separated. An entry replaces an earlier one for the same backend and GPU or NIC. |
| `MORI_IO_SIM_<RDMA\|TCP\|XGMI>_{BW_GBPS,LATENCY_US,SEGMENT_NS,OP_US}` | Override one value. |
| `MORI_IO_SIM_TIME_SCALE` | Divide every delay by this factor. |
| `MORI_NODE_ID` | Node identity for XGMI's same-node check, to simulate several nodes on one host. |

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
