# UMBP Runtime-Tunable Environment Variables

Reference for the `UMBP_*` env vars consumed by the Mori UMBP stack at
runtime — both the in-process timing/retry knobs parsed by the C++ library
and the deployment knobs read by Python launcher scripts and the
SGLang/hicache integration layer. Not every `UMBP_*` variable the code
reads is listed yet.

See also:
- [`design-master-control-plane.md`](https://github.com/ROCm/mori/blob/main/src/umbp/doc/design-master-control-plane.md)
  — what each knob actually affects.
- `src/umbp/include/umbp/common/env_time.h` — parser helpers
  (`GetEnvSeconds / GetEnvMilliseconds / GetEnvMicroseconds /
  GetEnvUint32`).
- `src/umbp/include/umbp/common/config.h::UMBPConfig::FromEnvironment`
  — the env overlay applied to per-process `UMBPConfig` defaults.

---

## Resolution semantics

- Unset or empty env value → default is used, no log.
- Non-numeric value, negative number, trailing garbage (e.g. `"10abc"`),
  `uint32` overflow, or a value below the parameter's `min_allowed`
  threshold → default is used, and **one WARN per env name per process**
  is emitted on stderr via `UMBP_LOG_WARN`.
- Parsing uses `std::strtoll` with base 10. This means:
  - Leading whitespace is skipped (`"  123"` parses as `123`).
  - An explicit sign prefix is accepted (`"+123"` OK; `"-5"` fails the
    non-negative check on all current params and falls back).
  - Trailing whitespace or any non-digit suffix (`"123 "`, `"0x10"`) is
    rejected, falling back to the default.
- Every production call site caches the resolved value in a
  function-local `static const auto` on first use (distributed/SPDK-proxy
  consumers). `ClientRegistryConfig::FromEnvironment()` /
  `EvictionConfig::FromEnvironment()` themselves do not cache, but the
  `MasterServerConfig` they produce is built once at master startup, so
  the net effect is the same: env changes after first touch have **no
  effect within the same process**. To exercise a different value, fork
  a fresh binary.
- `std::getenv` and the logger are NOT async-signal-safe. First use must
  happen on a normal thread, not inside a signal handler.

When master starts, `bin/master_main.cpp` prints one line
`[Master] Resolved timing: ...` after `MasterServerConfig::FromEnvironment()`
so operators can audit the effective values.

---

## Master / client registry

Read by the **master process** (`bin/master_main.cpp` via
`MasterServerConfig::FromEnvironment()`).

| Env var | Default | Unit | Description |
|---|---|---|---|
| `UMBP_HEARTBEAT_TTL_SEC` | `10` | sec | Registry entry TTL; client is evicted if no heartbeat arrives within `heartbeat_ttl × max_missed_heartbeats`. |
| `UMBP_REAPER_INTERVAL_SEC` | `5` | sec | Reaper wake-up period inside `ClientRegistry`. |
| `UMBP_MAX_MISSED_HEARTBEATS` | `3` | count | Consecutive misses before a client is considered dead. |
| `UMBP_EVICTION_CHECK_INTERVAL_SEC` | `5` | sec | `EvictionManager` loop period. |
| `UMBP_LEASE_DURATION_SEC` | `2` | sec | Master-side read-lease length granted by `Router::RouteGet`: `IsLeased()` keys are skipped by the eviction scan, keeping a key alive from the moment the master returns its location until the reader connects to the owning peer. Only needs to cover the master→reader gRPC round trip + reach the peer (the actual RDMA transfer is covered peer-side by `UMBP_DRAM_READ_LEASE_MS`), so seconds is already generous; larger values pin actively-read (hot) keys against eviction. |
| `UMBP_HEARTBEAT_INTERVAL_DIVISOR` | `2` | count | Recommended client heartbeat interval = `heartbeat_ttl / divisor`. `min_allowed=1` guards against div-by-zero. Read by the master and echoed in `RegisterClientResponse.heartbeat_interval_ms`. |
| `UMBP_EVICTKEY_DEADLINE_MS` | `1000` | ms | Per-call gRPC deadline applied to outbound `EvictKey` RPCs from `MasterPeerStubPool`. |
| `UMBP_EVICT_MAX_BYTES_PER_ROUND` | `0` | bytes | Most bytes one eviction round frees from one `(node, tier)`. `0` = its whole overage above the low watermark. Set it to throttle eviction, e.g. how much a demoting tier copies downstream per round. |
| `UMBP_EVICT_DEMOTION_RETRY_MS` | `30000` | ms | How long a peer retries an eviction demotion that failed in a way that can clear (no space at the target, e.g. an SSD staging arena full of reads, or a copy/commit error) before it drops the evicted copy so the tier still frees. Counted from the first attempt. `0` = drop on the first such failure. |
| `UMBP_HIT_INDEX_TTL_SEC` | `7200` | sec | External KV hit-count entry TTL. A hash with no counted match for longer than this is removed from the hit index. |
| `UMBP_HIT_INDEX_GC_INTERVAL_SEC` | `60` | sec | External KV hit-count GC sweep interval. |
| `UMBP_HIT_QUERY_MAX_BATCH` | `4096` | count | Maximum hashes accepted by one `GetExternalKvHitCounts` request. Oversized requests return gRPC `INVALID_ARGUMENT`; the server does not truncate. |
| `UMBP_ROUTE_PUT_SELECT_ALGO` | `most_available` | enum | Base RoutePut placement algorithm over eligible node entry pools. `most_available` = pick the node with the most projected free space; `random` = capacity-weighted random (probability proportional to projected `available_bytes`, never picks a node that cannot fit). Unknown value → default + one WARN. |
| `UMBP_ROUTE_PUT_NODE_AFFINITY` | `none` | enum | Node-affinity bias layered on top of the base algorithm. `none` = pure base algorithm; `same` = try to place the whole batch on one node that fits the non-dedup total, else per-key sticky to the first picked node; `local` = per-key prefer the requester's local node. All three fall back to the base algorithm so affinity never makes a key fail that the base algorithm could route. Unknown value → default + one WARN. |
| `UMBP_MASTER_INDEX_SHARDS` | `32` | count | Number of independently-locked, key-hashed shards backing the block-location index inside `InMemoryMasterMetadataStore` (the block lock domain, separate from the single `meta_mutex_` that guards client records + external-KV). A heartbeat's event batch only takes the exclusive lock on the shards its keys hash into, so unrelated `RoutePut` / `BatchLookup` readers on other shards don't block behind a large apply; full-sync likewise becomes N small critical sections instead of one giant one. Read once at store construction via `std::strtol`; unset / unparseable / `< 1` → default `32` (a WARN is logged on unparseable input), clamped to a max of `4096`. `1` reproduces the old single-lock block index. Production guidance for heavy heartbeat fan-out (hundreds of clients): `64`. |

## Peer / pool client

Read by each **pool client** process (typically an SGLang/vLLM worker
that has loaded `libmori_umbp_pybinds.so`, i.e. imported `mori.umbp`).

| Env var | Default | Unit | Description |
|---|---|---|---|
| `UMBP_EVICTION_MODE` | `local` | enum | How a node with a master evicts. `local`: every medium at this node's own watermarks (a tiered policy's per-tier pair, else the SSD / DRAM config pair), by its own LRU, without asking the master; the master leaves it out of its `EvictKey` rounds. `master_ranked`: the same, with victims ranked by the master (`GetEvictionCandidates`), falling back to local LRU. `master`: DRAM/HBM wait for the master's rounds (SSD still evicts locally). In both master modes the node reports the keys it reads locally, and the keys callers pass to `BatchTouch`, on its heartbeats (deduplicated; the master counts a heartbeat's keys as used at once), since the master's recency otherwise sees only `RouteGet`. A node without a master always evicts locally, and every mode still serves `EvictKey`. |
| `UMBP_LOOKUP_LEASE_MS` | `5000` | ms | How long a lookup -- `batch_exists`, `batch_exists_consecutive`, `batch_prefetch`, and an L1 pool's probe of its backing store -- keeps the keys this node holds on a DRAM or HBM backend from eviction (local eviction and the master's `EvictKey` both skip them), so the read that follows still finds them. Leaves recency alone: a lookup asks about more than the client reads. Media that take no lookup lease (SSD) renew the keys' recency instead. `IUMBPClient::BatchContains`, and an L1 pool's fetch, which reads at once, lease nothing. Not in the `master` eviction mode, where the master picks DRAM victims without knowing of leases. The lease shares the read lease's deadline, so a leased key's pages also outlive a `clear` until it ends, and `batch_remove` leaves a leased copy to eviction. `0` turns lookup leases off: a lookup then changes nothing on any medium, for clients that protect what they read themselves. With `UMBP_L1_MASTER=1` it is also how long a block stays in both a pool and this node's store before the master names it to the store as one too many: 5 s of the pools' traffic is a few percent of a store of 1 TiB, so a lookup that is followed by its read within a second or two is better served with `2000`. Not less: a drop is told to the servers that hold the block within that time. Read once per pool; at most 600000 (10 minutes).
| `UMBP_DRAM_READ_LEASE_MS` | `500` | ms | Read lease of a DRAM or HBM backend: how long a key's pages stay protected from local eviction while a peer reads them over RDMA. Only needs to exceed one DRAM RDMA round trip (sub-ms), so 500 ms is ~100x margin. Read once per process; `min_allowed=1`. |
| `UMBP_SSD_READ_LEASE_MS` | `3000` | ms | Read lease of an SSD backend. It has to cover an SSD read plus the RDMA, not just the RDMA, and it is also how long a staging page stays claimed, so it sets the backend's read concurrency against its fixed staging arena: shortening it frees pages sooner and costs read coalescing. It is an upper bound for a remote reader that reports back (`UMBP_REMOTE_READ_VALIDATE`): its staging is released when it reports, and the full lease is spent only on a reader that never does (an older build, a reader that died, validation switched off). Read once per process; `min_allowed=1`. |
| `UMBP_RESOLVE_BUSY_TIMEOUT_MS` | `30000` | ms | Overall deadline for retrying a peer-local or remote batch resolve that returned `BUSY` because SSD staging was temporarily full. Retries discard the whole response and use exponential backoff capped at 50 ms. An owner push (a fabric-only read of a host-resident tier, pushed by the owner's GPU) copies what was staged and asks for the busy keys again; the deadline is the time one push may spend in all on the rounds in which none of them could be staged (the resolve and the pause after it), and a push whose reader cancelled the call stops between rounds. A remote batch whose own working set exceeds the arena returns a permanent failure immediately and is not retried; a peer-local resolve and an owner push take such a batch part by part, and only a single key larger than the arena fails. Values above 300000 ms are clamped. |
| `UMBP_REMOTE_READ_VALIDATE` | on | bool | Check-after-read for remote gets (#749). The peer's read lease (`UMBP_DRAM_READ_LEASE_MS` / `UMBP_SSD_READ_LEASE_MS`) is only a timer, so after each remote batch's RDMA read the reader sends one `ValidateReads` RPC asking whether every copy it read is still the one the peer resolved; a copy that was freed or refilled meanwhile becomes a miss instead of another key's bytes, counted in `mori_umbp_client_remote_get_dropped_total{reason="stale"}`. Fails closed: an RPC error drops the batch's reads as `reason="unverified"`. Skipped for a peer that stamps no generations (an older build). The same RPC tells the peer the reader is done with every copy it resolved, read or not, so an SSD backend expires the staging lease as soon as its last remote reader has reported instead of holding the span for the whole `UMBP_SSD_READ_LEASE_MS` (counted in the SSD medium's `staging_reader_release` event). The RPC deadline is `UMBP_RESOLVE_BUSY_TIMEOUT_MS`. `0` disables the check and with it the early release — meant for measuring its cost, since it reopens the stale-read window. Read once per process. |
| `UMBP_RPC_SHUTDOWN_TIMEOUT_MS` | `3000` | ms | Deadline for `UnregisterClient` and the last `Heartbeat` in `~MasterClient`. Bounds `~MasterClient` worst-case at ≤ 2 × this value. |
| `UMBP_GRPC_SHUTDOWN_DEADLINE_SEC` | `3` | sec | `server_->Shutdown(deadline)` budget, shared by master and peer service. |
| `UMBP_METRICS_REPORT_INTERVAL_MS` | `1000` | ms | Cadence at which the pool client's `MasterClient` flushes buffered counters/gauges/histograms via `ReportMetrics`. |
| `UMBP_STANDALONE_METRICS_PORT` | `9092` | port | Port the **standalone server** serves `/metrics` on when it runs **without a master**, so a masterless node publishes what it measures instead of discarding it. Not the master's `9091`, so a node running both does not have two processes contending for one port. `0`/`off`/`false`/`no` (case-insensitive) disables the endpoint; anything else that is not a port number is rejected at startup rather than read as "off". Ignored when a master is configured — the metrics go to the master then, and a second endpoint would double-count on any Prometheus scraping both. A failed bind logs `ERROR` and the server still starts. Scrape fragment: `examples/monitoring/umbp_standalone.scrape.yml`. |
| `UMBP_SUMMARY_INTERVAL_MS` | `60000` | ms | Cadence of the periodic **activity summary**: one INFO line per window saying what this process offloaded, loaded, evicted, promoted and demoted, plus what is resident. Runs in **every** deployment — master, masterless, embedded — because it is the readout for the runs that have no Prometheus at all (a ctest, a one-shot benchmark, an sglang rank being bisected). `0` disables it. A window in which nothing moved still logs one line, carrying resident bytes and key count, because a node holding keys and moving none of them is the stall this is meant to catch. It replaced the per-key `DEBUG` logs on the re-cache and local-eviction paths; an unparseable value falls back to the default rather than refusing to start. |
| `UMBP_AUTO_FLUSH_EVENT_THRESHOLD` | `128` | count | Number of unshipped `KvEvent`s at which a backend's completed puts auto-trigger a heartbeat flush (`FlushHeartbeat`), so the ADDs become visible at the master without waiting for the heartbeat interval or an explicit `Flush()`. Every backend (DRAM, HBM, SSD) has the hook. Parsed via `std::strtoull` (no WARN on bad input); unset / unparseable -> default `128`. `0` disables size-based auto-flush on DRAM and HBM backends, but an SSD backend treats `0` as `1` and flushes on every event; set a very large value to keep auto-flush armed but effectively never fire on size. Read once per process. |
| `UMBP_WORKLOAD_TRACE_PATH` | empty | path | Records successful production PUT/GET calls in the benchmark trace format. Empty disables recording. |
| `UMBP_WORKLOAD_TRACE_CLIENT_ID` | `0` | id | Logical client stream written into production trace events. |
| `UMBP_WORKLOAD_TRACE_SEED` | `0` | seed | Payload seed stored in the trace header for deterministic replay. |
| `UMBP_TRANSFER_MODE` | `rdma` | enum | Which mori-io backends move bytes between nodes. `rdma` is RDMA only and unchanged. `auto` adds the UALink fabric and uses it for every pair it can carry in one hop, RDMA for the rest. `fabric_strict` uses the fabric alone, needs no RDMA device, and refuses a pair with no direct link. See `doc/ualink-fabric.md`. |
| `UMBP_FABRIC_KERNEL_PATH` | empty | path | The compiled `src/io/kernels/fabric_copy.hip` (`hipcc --genco`). Required by `fabric_strict`; without it `auto` stays on RDMA. |
| `UMBP_FABRIC_HOST_ENDPOINTS` | `1` | bool | With the fabric enabled, let registered host memory (DRAM tier buffers, scratch arenas, registered caller buffers) be the local end of a fabric copy through the address a local GPU sees it at. |
| `UMBP_FABRIC_HOST_DEVICE` | `0` | GPU ordinal | The GPU whose copy kernel serves host memory. |
| `UMBP_FABRIC_HOST_DEVICES` | empty | GPU ordinals, comma-separated | Several GPUs that serve host memory, for example `0,1,2,3`. A copy runs on the listed GPU that the other end's device ordinal maps to (the ordinal modulo the length of the list), so the copies for another tray's GPUs are spread over this tray's instead of all running on one. A piece the chosen GPU cannot address is served by the first GPU listed. Empty: `UMBP_FABRIC_HOST_DEVICE` alone. When set, its first entry takes the place of `UMBP_FABRIC_HOST_DEVICE`. |
| `MORI_IO_FABRIC_COPY_SDMA` | `0`; `1` in the standalone server on gfx1250 | bool | Read by mori-io's FABRIC backend, so by every copy `UMBP_TRANSFER_MODE` sends over the fabric (a DRAM tier's owner pushes and pulls among them). `1`: the copy goes to the SDMA engines of the GPU that would launch the copy kernel (`hsa_amd_memory_async_batch_copy`), which uses none of its compute units. A copy the engines do not start is launched as a kernel; one they start and that ends in an error fails its transfer, once none of it is in flight; after either, or once a copy has been in flight for 30 s, the process keeps to the kernel. Whether the engines reach memory imported over the fabric depends on the GPU and its driver: checked byte by byte on gfx1250, experimental elsewhere. The standalone server turns it on at its start when every GPU of the host is a gfx1250, `UMBP_FABRIC_KERNEL_PATH` is set, `HSA_SDMA_LINEAR_B2B` is unset or `0` and `HSA_ENABLE_SDMA` is not `0` (ROCr would then run every segment as a kernel of its own); `0` here keeps the copy kernel. Other processes that link mori-io, an engine among them, leave it off. Reads of a remote HBM tier in pieces of tens of MiB are slower on the engines (28 MiB at a time: 32 against 35 to 39 GB/s). The copy runs in the `HSA_SDMA_LINEAR_B2B` mode the process started with, and that mode decides its speed: on gfx1250 `0` keeps the copy kernel's rate on batches of thousands of small segments, `1` reaches about 40 % of it. In the standalone server leave the variable unset: it then sets `0` itself on gfx1250, before ROCr reads it, when this switch or `UMBP_L1_FABRIC_COPY_SDMA` is on (`0` is also the mode `UMBP_HBM_COPY_HSA` uses there). Another process that turns the switch on has to set `0`: unset is as slow as `1` for segments of 16 to 64 KiB, and either is warned about at start-up. |
| `UMBP_L1_FABRIC_COPY_SDMA` | `0`; `1` in the standalone server on gfx1250 | bool | The same for the L1 pools' own fabric copies (`UMBP_L1_MEMORY_KIND=hip_fabric`), on the destination pool's GPU, and on by default in the same servers. A copy the engines did not take or did not finish is done again by the copy kernel; one given up on after 30 s leaves the completion unknown, as a failed kernel drain does. |
| `UMBP_HBM_COPY_HSA` | `0`; `1` in the standalone server on gfx1250 | bool | `1`: copies between the DRAM tier and the GPUs, and between two GPUs of the node, go to the SDMA engines in one batch (`hsa_amd_memory_async_batch_copy`) when there are two or more fragments of 8 KiB or more on average, and use no compute units. `0`: the gather kernel below 128 KiB a fragment, one `hipMemcpy` for each fragment above. The standalone server turns it on at its start when every GPU of the host is a gfx1250, `HSA_SDMA_LINEAR_B2B` is unset or `0` and `HSA_ENABLE_SDMA` is not `0`. It needs the ROCr mode of the GPU, `HSA_SDMA_LINEAR_B2B` `0` on gfx1250 (`1` works as well, at about half the speed for small fragments) and `1` elsewhere; the server sets that before ROCr reads it unless the variable is already there. Copies within one GPU, and host memory that is not registered for GPU access, stay as they are. `UMBP_FUSED_PAGED_GATHER=1` comes first and restores with its kernel. With `HSA_ENABLE_SDMA=0` this switch and the two above are ignored, even set to `1`, with a warning in the log. |
| `UMBP_PEER_MIN_POLLERS` | `8` | count | Minimum gRPC sync poller threads on the peer service. The default pool is small, and every peer RPC that stages SSD bytes holds one of those threads for the whole device read — on a loopback read the pool, not the drive, is the binding constraint. Same head-of-line-blocking fix as `UMBP_MASTER_MIN_POLLERS`. |
| `UMBP_PEER_MAX_POLLERS` | `64` | count | Maximum gRPC sync poller threads on the peer service. Clamped up to `UMBP_PEER_MIN_POLLERS` if set lower. |
| `UMBP_DISTRIBUTED_SSD_STAGING_USE_HUGEPAGES` | `0` | bool | Back the SSD staging arena with hugetlbfs pages. Every byte the SSD backend moves crosses that arena twice (device <-> arena, arena <-> wire), so its TLB behaviour is on the critical path in a way an ordinary buffer's is not. Falls back to 4 KiB pages when no hugetlb pages are free — a node must still come up. Standalone server binary only; the SGLang path uses the pybind `ssd_staging_use_hugepages` field. |
| `UMBP_DISTRIBUTED_SSD_STAGING_HUGEPAGE_SIZE` | 2 MiB | bytes | Hugepage size requested for the SSD staging arena. |
| `UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES` | `0` | bytes | Standalone server budget for each of the get and put arenas. With a master, zero disables advertised ranged I/O on all media. Masterless clients need no scratch. By default each arena is split evenly across NUMA nodes with GPUs. Each node's share (the whole arena without the NUMA layout) must fit the largest remote put object and the widest single remote get span. An oversized object or span fails only its key. Calls that outgrow a shard can use the full share exclusively. Each share is one NIC memory region. AINIC firmware before 1.117.5-a-190 translates only its first 2^18 pages, so with 4 KiB pages keep each region within 1 GiB or enable `UMBP_DISTRIBUTED_RANGED_SCRATCH_USE_HUGEPAGES`. The client warns at startup if this limit is exceeded. SGLang uses the pybind `ranged_scratch_size` field. |
| `UMBP_DISTRIBUTED_RANGED_SCRATCH_USE_HUGEPAGES` | `0` | bool | Back both ranged scratch arenas with hugetlbfs pages. Each arena is ONE NIC memory region whose translation entries are its pages, and NICs cap entries per region, so hugepages let an arena grow far larger. Needs `2 * RANGED_SCRATCH_BYTES` of free hugetlb pages on top of any hugepage DRAM tier. Falls back to 4 KiB pages when they are not free; the startup line `[DistributedClient] ranged scratch: ... pages (hugetlb|anonymous)` shows which was mapped. Standalone server binary only; the SGLang path uses the pybind `ranged_scratch_use_hugepages` field. |
| `UMBP_DISTRIBUTED_RANGED_SCRATCH_HUGEPAGE_SIZE` | `2097152` | bytes | Hugepage size for `UMBP_DISTRIBUTED_RANGED_SCRATCH_USE_HUGEPAGES` (2 MiB or 1 GiB). Standalone server binary only; pybind field `ranged_scratch_hugepage_size`. |
| `UMBP_HOST_USE_THP` | `0` | bool | Back every plain anonymous host buffer that is prefaulted at allocation (DRAM tier, ranged scratch, SSD staging, and any hugetlb request that fell back; buffers allocated without prefault, such as the per-Get re-cache copy or a DRAM tier with `UMBP_DRAM_PREFAULT=0`, stay on 4 KiB pages) with transparent hugepages instead of 4 KiB pages: a buffer of at least 2 MiB is rounded up to whole 2 MiB pages (smaller ones are left on 4 KiB pages), its mapping is 2 MiB-aligned, and it is `madvise(MADV_HUGEPAGE)`'d before its first fault, so it needs no `vm.nr_hugepages` reservation, only `/sys/kernel/mm/transparent_hugepage/enabled` at `madvise` or `always`. Each NIC memory region then needs 512x fewer translation entries: AINIC firmware before 1.117.5-a-190 translates only 2^18 entries per region (1 GiB of 4 KiB pages, 512 GiB of 2 MiB pages), and 4 KiB-page registrations past ~2 GiB fail outright. Each such buffer gets its own anonymous VMA name (`[anon:umbp_thp_N]`, needs `CONFIG_ANON_VMA_NAME`) so the kernel does not merge it with a neighbour. After prefault the buffer's hugepage coverage is measured over exactly its range with the `PAGEMAP_SCAN` ioctl (Linux 6.7+), or else from `/proc/self/smaps` as a lower bound; a shortfall is filled with `madvise(MADV_COLLAPSE)` (Linux 6.1+) and re-measured. Only a fully covered buffer is reported (and split into MRs) as 2 MiB pages; a partial one logs a `WARN` with its coverage and is treated as 4 KiB pages. Coverage is not re-checked when the NIC pins the buffer (on its first transfer): a long-term pin migrates, and could split, only pages in `ZONE_MOVABLE` or CMA, so do not run with `movablecore=`/`kernelcore=` placing host memory in `ZONE_MOVABLE`. Coverage depends on free contiguous memory: on a host whose memory is held by page cache or fragmented, faults compact synchronously (slower fill, the reason THP is not the default; #687) and may still fall short, so drop caches before starting. When THP cannot work at all (`enabled` is `never` or missing, or the process has `PR_SET_THP_DISABLE`), a `WARN` gives the reason and buffers use plain 4 KiB pages. Hugetlb (`UMBP_DRAM_USE_HUGEPAGES`) takes precedence where reserved. Accepts `1`/`true`/`yes`/`on` and `0`/`false`/`no`/`off`, case-insensitive; any other value logs a `WARN` and leaves THP off. Read per allocation. |
| `UMBP_DISTRIBUTED_RANGED_SCRATCH_SHARDS` | `1`; one per GPU with the NUMA layout | count | How many shards a ranged scratch arena is cut into, counted over the whole arena (at most 64), each leased by one call at a time, so that many remote ranged calls stage concurrently; a shard is `UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES` / `SHARDS` whether or not the arena is laid out by NUMA node. The NUMA layout splits the count evenly over the nodes, so set a multiple of their number: another value is rounded down to one, with at least one shard per node, and a warning says what was used; the node count gives each node's part a single shard. Shards split the same bytes: more of them means a smaller shard and more arena rounds for a call that moves more than one, and a call needing more than a shard takes its arena (with the NUMA layout, its node's part) exclusively, so raise `UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES` along with it. |
| `UMBP_DISTRIBUTED_RANGED_SCRATCH_NUMA` | `1` | bool | Lay the ranged scratch arenas out by NUMA node: each arena's bytes are split evenly over the nodes that have GPUs, each part bound to its node and registered on its own, and a remote ranged call stages through the part on its caller buffer's node (a GPU's node for device memory). Its RDMA leg then runs on that node's NICs and the copy into the GPU stays on its socket; total memory is unchanged. A node whose part cannot be allocated on it falls back to one arena per direction. `0` keeps one arena per direction. Standalone server binary only. |
| `UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES` | `whole_and_partial` | enum | Which remote ranged reads leave a local copy, so the next read of the key is served by this node; the ranged counterpart of `UMBP_DISTRIBUTED_CACHE_REMOTE_FETCHES`. `none`: keep nothing. Nothing takes capacity, and every read of a remote key pulls it again: concurrent whole reads of one key each pull it (remote single-flight does not apply), so a TP-replicated key is pulled up to `tp_size` times. `whole_only`: keep a copy when the read brought the whole object (its ranges tile the object in order from byte 0) — no extra bytes on the wire, but the copy takes capacity. `whole_and_partial`: also pull the whole object in the background after a read that took only part of it — up to one more copy on the wire, sized by the re-cache admission policy. vLLM reads whole objects and sglang's layer-wise reader reads parts, so `whole_only` behaves as `whole_and_partial` for the first and as `none` for the second; the activity summary's `ranged reads:` line says which shape a node sees. The startup line `[PoolClient] routing: ... cache_remote_range_fetches=<value>` shows the value in effect. Standalone server binary only; pybind field `cache_remote_range_fetches` (`UMBPCacheRemoteRangeFetches`). |
| `UMBP_DISTRIBUTED_RANGED_LOCALITY_PREFETCH` | `1` | bool | Deprecated. `0` lowers `UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES` from `whole_and_partial` to `whole_only`, which is all it ever switched off. Ignored when `UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES` is set. |
| `UMBP_DISTRIBUTED_RANGED_WHOLE_OBJECT_CACHE` | unset | bool | Deprecated, for recipes written against builds that had a separate switch for whole-object copies: `0` sets `UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES=none`; `1` changes nothing. Ignored when `UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES` is set, so a recipe can set the deprecated variables for older builds and `UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES` for this one. |
| `UMBP_LOCAL_RDMA_COPY` | `0` | bool | Carry copies between this node's own **registered** host buffer and **registered** GPU buffer on the NIC (mori-io loopback, the GPU initiating: a pull into the GPU, a push out of it) instead of the copy engine or the gather kernel. Chosen **per item by size**: an item of at least `UMBP_LOCAL_RDMA_COPY_MIN_BYTES` goes to the NIC, a smaller one stays with the copy engine / gather kernel, so one batch can use both. Frees the GPU's compute units; costs NIC and PCIe bandwidth that remote traffic shares. **Not faster** than the gather kernel on the measured shapes (MI355X, 2 NICs, GPU idle): ~6-23% slower at 37-42 KiB fragments, 1.3-1.9x slower at 8 KiB. Needs both buffers registered with mori-io, and the host side kept to a region the NIC fully translates: on AINIC firmware before 1.117.5-a-190 use hugepages or keep a 4 KiB-page region within 1 GiB, or the NIC silently writes the wrong place. Tune with the `MORI_IO_*` knobs (QP count, NICs per transfer). Read once at `PoolClient::Init`. |
| `UMBP_LOCAL_RDMA_COPY_MIN_BYTES` | `32768` | bytes | Smallest item `UMBP_LOCAL_RDMA_COPY` sends to the NIC; `0` sends every item. Below ~32 KiB the NIC loses to the gather kernel by more than a quarter. Ignored unless `UMBP_LOCAL_RDMA_COPY=1`. |
| `UMBP_DISTRIBUTED_MEDIUM` | `DRAM` | enum | The one medium this node serves when no backend policy is given: `DRAM`, `HBM` or `SSD`. Selecting `SSD` is the whole opt-in for a storage node — there is no separate pure-SSD flag. An unknown value is rejected at startup rather than silently defaulting. Ignored once `UMBP_BACKEND_POLICY` names a policy, which describes the backends directly. Standalone server binary only; the SGLang path uses the pybind `medium` field. |

## SPDK proxy

Read by the **spdk_proxy daemon** (for intervals it emits) and by the
**pool client process** via `SpdkProxyTier` (for stale / poll checks).

| Env var | Default | Unit | Description |
|---|---|---|---|
| `UMBP_SPDK_PROXY_HEARTBEAT_STALE_MS` | `5000` | ms | Threshold after which the SHM-header heartbeat is considered stale. Consumed by `SpdkProxyTier`. |
| `UMBP_SPDK_PROXY_HEARTBEAT_INTERVAL_MS` | `500` | ms | How often the proxy daemon's `PollLoop` writes `proxy_heartbeat_ms`. |
| `UMBP_SPDK_PROXY_REAP_INTERVAL_SEC` | `5` | sec | Period of dead-channel reap + `SyncTelemetry` in `PollLoop`. |
| `UMBP_SPDK_PROXY_INIT_FAIL_SLEEP_SEC` | `2` | sec | Sleep before detach when `SpdkEnv::Init` fails during daemon startup. |
| `UMBP_SPDK_PROXY_BUSY_YIELD_MS` | `1` | ms | Yield step used by writeback / batch-drain busy waits. |
| `UMBP_SPDK_PROXY_TIMEOUT_MS` | `30000` | ms | Max time `SpdkProxyTier` waits for the proxy to reach `READY`. |
| `UMBP_SPDK_PROXY_IDLE_EXIT_TIMEOUT_MS` | `30000` | ms | Daemon self-exits after this much idle time with zero active sessions. |
| `UMBP_SPDK_PROXY_TENANT_GRACE_MS` | `30000` | ms | Grace period before forcibly reaping an inactive tenant. |
| `UMBP_SPDK_PROXY_WRITE_BACK` | `0` | bool | Set non-zero to enable proxy write-back caching. |
| `UMBP_SPDK_PROXY_DEFAULT_TENANT_QUOTA_BYTES` | `0` | bytes | Per-tenant SHM data-region quota. `0` = no per-tenant cap. |
| `UMBP_SPDK_PROXY_CACHE_MB` / `UMBP_SPDK_RING_MB` | — | MB | SPDK ring buffer size in MB. `UMBP_SPDK_RING_MB` is the canonical name; `UMBP_SPDK_PROXY_CACHE_MB` is the legacy alias. |
| `UMBP_SPDK_RAID_STRIP_KB` | `128` | KB | RAID strip size when constructing a SPDK RAID bdev across multiple NVMe controllers. |

---

## UMBPConfig overlay

`UMBPConfig()` (and its alias `UMBPConfig::FromEnvironment()`) overlays
these on top of the struct defaults; fields the caller assigns afterwards
win. Set them before constructing the config — they are read once, there.

| Env var | Default | Description |
|---|---|---|
| `UMBP_DRAM_CAPACITY` | 4 GiB | `dram.capacity_bytes`. |
| `UMBP_DRAM_HIGH_WM` / `UMBP_DRAM_LOW_WM` | `0.95` / `0.9` | DRAM tier eviction watermarks. |
| `UMBP_SSD_HIGH_WM` / `UMBP_SSD_LOW_WM` | `0.9` / `0.7`, or `0.99` / `0.97` for the offset_allocator layout | SSD tier eviction watermarks (`ssd.high_watermark` / `ssd.low_watermark`, unset by default: the band follows `ssd.layout_mode` however it is set, env or code, see `UMBPSsdConfig::EffectiveWatermarks`).  If only one is set, the other keeps its default.  A band with low >= high is a startup error.  In a tiered `UMBP_BACKEND_POLICY`, a tier that sets `high_watermark` or `low_watermark` uses that band instead (an unset value is `0.9` / `0.7`).  An SSD in a tier that sets neither uses this band.  The segment layout frees disk a whole segment at a time and keeps the wide band.  The offset_allocator layout frees each key's allocation at once, so it runs nearly full. |
| `UMBP_SSD_ENABLED` | `1` | `0` to disable the SSD tier entirely.  **This no longer selects a medium**: a single-medium SSD node is chosen with `UMBP_DISTRIBUTED_MEDIUM=SSD` (or `distributed.medium`), or named as a backend in `UMBP_BACKEND_POLICY`, and `umbp_standalone_server` refuses to start if this is set while neither named one, rather than quietly serving DRAM. |
| `UMBP_EMBEDDED_DRAM_PAGE_SIZE` | 64 KiB | Allocation granularity of the pool an **embedded** deployment gets when the config names no deployment at all.  The pool is paged, so a value smaller than a page still occupies one: a caller storing KV pages should set this to the page's exact byte size, and one storing small values wants it smaller.  Ignored once `distributed` is configured — set `distributed.dram_page_size` there instead. |
| `UMBP_SSD_DIR` | `/tmp/umbp_ssd` | POSIX backend root(s).  **Comma-separated for multi-drive**, one directory per physical drive (e.g. `/mnt/nvme0,/mnt/nvme1`).  More than one turns the tier into a `ShardedSsdTier`: keys are placed on the drive with the most free space and batch IO runs on every drive at once, so the tier delivers their aggregate bandwidth.  Each store needs its own directories: the tier locks each one (`umbp_ssd.lock`), and a second store on a locked directory fails to start after a 10 s wait.  Several stores on one host, for example one for each TP rank, need different directories, or one standalone server for the node.  The `flock` error sets what the tier does.  On `EWOULDBLOCK` (a held lock), `EACCES` (SMB reports a held lock so, and an LSM or an ACL can deny the lock) and `EINTR`, the tier waits up to 10 s and then fails to start.  On `ENOLCK`, `EOPNOTSUPP`, `ENOSYS` and `EINVAL`, the filesystem or its server cannot lock: the tier logs a warning and starts without the lock.  Then it does not detect a second store on the directory, and the startup of one store can delete the segment files of the other store.  Another `flock` error, and a lock file that the tier cannot open or create, stop the startup at once.  On a shared filesystem, the lock covers other hosts only if the mount sends `flock` to the server.  With NFSv3 `nolock`, `local_lock=flock` or `local_lock=all`, CIFS `nobrl`, GFS2 or OCFS2 `localflocks`, Lustre `localflock`, BeeGFS (by default) and a FUSE filesystem without `flock` support, the lock covers only one host.  On NFSv3, `flock` can block in the kernel when the lock daemon of the server does not answer, or during a grace period of the server.  The 10 s wait does not limit that time.  At startup, the store deletes the segment files that a previous process left, without reading them. |
| `UMBP_SSD_CAPACITY` | 32 GiB | `ssd.capacity_bytes`.  With multiple `UMBP_SSD_DIR` entries this is the TOTAL budget, split evenly across the drives.  Charged in **padded** on-disk bytes (see `UMBP_SSD_DIRECT_IO`), not raw value bytes, and in bytes **on disk**.  With `segmented_log`, an evicted record keeps its space until its whole segment file is deleted, so the used figure (and the eviction watermarks) count dead records too.  With `offset_allocator`, each drive preallocates its whole share as one file at startup.  An evicted record frees its space at once, so the used figure counts only allocated records. |
| `UMBP_SSD_SEGMENT_SIZE` | 4 GiB | `ssd.segment_size_bytes`, a multiple of 4096.  Segment files are the unit disk comes back in: eviction empties whole segments (emptiest and coldest first) and a segment file is deleted once nothing in it is live.  Smaller segments free space in finer steps and drop fewer still-useful keys with each one, at the cost of more files and fds.  A drive whose share of `UMBP_SSD_CAPACITY` is under 8 segments uses 1/8 of that share instead. |
| `UMBP_SSD_LAYOUT` | `segmented_log` | `ssd.layout_mode`.  An empty value keeps the default.  Any other value is a startup error.  `segmented_log` is the segment log above.  `offset_allocator` (prototype) keeps one file per drive, `offset_allocator.dat`, preallocated to the drive's share of `UMBP_SSD_CAPACITY`.  It places each record at an allocation from `OffsetAllocator` (4 KiB granularity, coarser only past ~15 TiB per drive).  Evicting, overwriting or aborting a key frees its allocation at once (after the last read on it, and after `UMBP_SSD_READ_LEASE_MS` under GDS).  So capacity counts allocated bytes, and the peer evicts in its own per-key LRU order.  The allocator runs in exact-fit mode.  Each record holds its own bytes, not the allocator's size class (which would add up to 12.5%, about 7.6% for a 13 MiB KV block).  The next record that fits a freed allocation reuses it at once.  So a drive of same-size records fills to within one record of its capacity (`offset_allocator_padding_bytes` is 0 below the coarser granularity).  A write fails cleanly when no free range is large enough.  The drive then reports its real use and a contiguous need of that size (`offset_allocator_contiguous_need_bytes`) until a free range of that size exists.  The need starts one eviction pass, also below the watermark.  The drive reports its largest free range as `max_allocatable_bytes`.  The router prefers a tier that can place the value now.  When no tier can, it sends the value to the SSD tier with the most free bytes whose `object_limit_bytes` holds the value.  The refused write then starts the eviction pass, and a retry can fit.  A record over 1/8 of the drive does not start a pass.  The allocator keeps a node per record and per free range.  The node count is sized so a drive fills when its records average 64 KiB or more.  A node is 32 B: 443 MB for a 454 GB drive, reserved and touched as used.  Smaller records stop at about capacity / 64 KiB records, counted in `offset_allocator_node_limit_refusals`.  Under GDS, freed allocations that wait for the end of `UMBP_SSD_READ_LEASE_MS` count as free for eviction.  But placement (`max_allocatable_bytes`) does not get them until the lease ends.  A data file that cannot be opened or preallocated fails the tier's construction.  The layout keeps no index on disk: **every open starts empty** and discards the file's contents.  `UMBP_SSD_SEGMENT_SIZE` does not apply, and the SSD watermarks default to `0.99` / `0.97` (see `UMBP_SSD_HIGH_WM`). |
| `UMBP_SSD_DIRECT_IO` | `1` | `ssd.direct_io` — `1` opens the segment files (`segmented_log`) or `offset_allocator.dat` (`offset_allocator`) `O_DIRECT`, bypassing the page cache.  **On by default**; set `0` only to deliberately measure or exploit the page cache.  Buffered can serve an entire working set from page cache and move **zero** bytes to the device, which makes drive-count and DRAM-vs-SSD comparisons meaningless — that is why the default is direct.  Requires record format v3 (already unconditional), so a directory reads back either way. |
| `UMBP_SSD_VERIFY_CRC` | `1` | Compute checksums on write, verify on read.  Off isolates how much of the SSD path is integrity work rather than storage — the DRAM tier does no checksumming, so an unqualified comparison conflates the two.  Records written with it off carry `kFlagNoCrc` and stay readable either way. |
| `UMBP_SSD_TIER_IO_THREADS` | `4` | Worker threads for the CPU-bound phases *inside one drive's* batch (checksum verify on read, checksum + record assembly on write).  Matches the DRAM tier's default so a DRAM-vs-SSD comparison is not silently 4 threads against 1. |
| `UMBP_SSD_SHARD_IO_THREADS` | `0` | Worker threads for the multi-drive fan-out.  `0` = one per drive, which is what saturates N drives.  Ignored with a single `UMBP_SSD_DIR`. |
| `UMBP_SSD_SINGLE_FLIGHT` | `1` | Coalesce concurrent reads of the same key: the first requester touches the drive, the rest are served by memcpy from its buffer.  Exists for MLA + TP, where every attention-TP rank GETs a byte-identical key and one page is otherwise read `tp_size` times.  MHA keys carry a per-rank suffix and never collide, so this is a no-op there. |
| `UMBP_SSD_DURABILITY` | `strict` | `strict` fdatasync()s every batch write; `relaxed` leaves it to the kernel.  Relaxed is safe for a pure cache — the bytes are re-fetchable and the peer discards leftover segments at startup — so the flush buys nothing there while costing a large share of write time.  Unknown values leave the configured mode untouched. |
| `UMBP_SSD_TIMING` | unset | Diagnostic.  Prints a stage-by-stage `[SsdPerf/tier]`, `[SsdPerf/shard]` and `[SsdPerf/peer]` breakdown per batch (index lookup / device IO / CRC / fan-out, with implied GB/s), which is what answers "device or CPU?" without a profiler.  Several lines per batch — turn it off again after investigating. |
| `UMBP_SSD_BACKEND` | `file` | `file` or `spdk`. Implicitly upgraded to `spdk` if `UMBP_SPDK_NVME_PCI` is set. |
| `UMBP_SPDK_BDEV` | (empty) | SPDK bdev name (e.g. `Malloc0`, `NVMe0n1`). |
| `UMBP_SPDK_REACTOR_MASK` | `0x1` | SPDK reactor CPU mask. |
| `UMBP_SPDK_MEM_MB` | `256` | DPDK hugepage limit (MB). |
| `UMBP_SPDK_NVME_PCI` | (empty) | NVMe PCI BDF (e.g. `0000:47:00.0`). |
| `UMBP_SPDK_NVME_CTRL` | `NVMe0` | SPDK NVMe controller name. |
| `UMBP_SPDK_IO_WORKERS` | `4` | Internal I/O worker threads for `SpdkSsdTier` batch ops. |
| `UMBP_SPDK_PROXY_SHM` | `/umbp_spdk_proxy` | SHM segment name. |
| `UMBP_SPDK_PROXY_TENANT_ID` | `0` | Tenant id for this client. |
| `UMBP_SPDK_PROXY_TENANT_QUOTA_BYTES` | `0` | Per-tenant quota, `0` = unlimited. |
| `UMBP_SPDK_PROXY_MAX_CHANNELS` (alias `UMBP_SPDK_PROXY_MAX_RANKS`) | `8` | Channel count. |
| `UMBP_SPDK_PROXY_DATA_PER_CHANNEL_MB` (alias `UMBP_SPDK_PROXY_DATA_MB`) | `32` | MB of SHM data region per channel. |
| `UMBP_SPDK_PROXY_BIN` | (auto) | Path to the `spdk_proxy` binary. The Python `mori.umbp` package auto-fills this from the packaged binary. |
| `UMBP_SPDK_PROXY_AUTO_START` | `1` | Auto-spawn the proxy daemon if not already running. |
| `UMBP_SPDK_PROXY_ALLOW_BORROW` | `0` | Accepted for compatibility. The proxy warns on nonzero values and enforces tenant quotas without borrowing. |
| `UMBP_SPDK_PROXY_RESERVED_SHARED_BYTES` | `0` | Bytes excluded from the capacity available to tenants. |

---

## Deployment / launcher env vars

Not parsed by the C++ library directly. These are consumed by the
SGLang / hicache wrappers to construct the
`UMBPDistributedConfig` plumbed into the C++ side. Listed here so
operators can find them in one place.

| Env var | Description |
|---|---|
| `UMBP_MASTER_ADDRESS` | `host:port` of the master to connect to (e.g. `10.0.0.1:15558`).  **Optional.**  Without it the same client is an embedded deployment: same backends and transfer engine, nothing routed, registered or heartbeated, and a local miss is the final answer.  It is also what decides whether the backend evicts for itself and whether it records heartbeat events at all. |
| `UMBP_BACKEND_POLICY` | JSON backend/tier policy used by a distributed-backed standalone server. |
| `UMBP_POOL_RULES` | Path to a JSON file of per-pool rule tables (`{"pools": {"<pool>": {...}}}`) loaded when the storage owner starts; see [`pool-rules.md`](https://github.com/ROCm/mori/blob/main/src/umbp/doc/pool-rules.md). Unset = no rules. A file that cannot be read or parsed stops the start. Tables can be replaced later with `SetPoolRules`. |
| `UMBP_MASTER_LISTEN` | `host:port` the master should listen on (when starting it locally). |
| `UMBP_MASTER_AUTO_START` | `true`/`false`: auto-spawn `umbp_master` on this node before connecting. |
| `UMBP_MASTER_BIN` | Path to the `umbp_master` binary. The Python `mori.umbp` package auto-fills this from the packaged binary; override to point at a custom build. |
| `UMBP_NODE_ADDRESS` | This node's address as advertised to peers. Must be reachable from every other node.  Required only **with** a master: with none, nothing registers and no peer can dial in, so `umbp_standalone_server` synthesizes it (as it does `UMBP_NODE_ID`) and omitting `UMBP_IO_ENGINE_HOST` simply builds no RDMA engine. |
| `UMBP_IO_ENGINE_HOST` | `mori::io::IOEngine` listener host (typically `127.0.0.1`). |
| `UMBP_IO_ENGINE_PORT` / `UMBP_IO_ENGINE_PORTS` | IO engine port (single port, or comma-separated list for multi-engine deployments). |
| `UMBP_PEER_SERVICE_PORT` | Port `PeerServiceServer` should bind. |
| `UMBP_CACHE_REMOTE_FETCHES` | `true`/`false`: locally re-cache blocks fetched from a remote peer. Set to `false` for clean throughput benchmarks where you want to measure raw remote-fetch cost. |

---

## Host memory registered for GPU access

Read by any process that hosts a DRAM medium (`umbp_standalone_server`, an
embedded client). The store's DRAM buffers, and the ranged scratch arenas, are
registered with the GPU runtime (`hipHostRegister`) so that copies between
them and GPU memory take the pinned path and the gather kernel. A piece that
is not registered is still used: a copy touching it takes the pageable path,
and the gather kernel is never pointed at it.

| Env var | Default | Description |
|---|---|---|
| `UMBP_DRAM_HOST_REGISTER` | on | `0` / `off` / `false`: register nothing. |
| `UMBP_DRAM_HOST_REGISTER_CHUNK_MB` | `1024` | Size of the pieces a region is registered in (a power of two of at least 2 MiB; `0`: each region whole). Pieces are cut at absolute multiples of it. |
| `UMBP_DRAM_HOST_REGISTER_MAX_MB` | unset: no limit | The most host memory the process registers, over every region. Regions take their share in the order they are declared -- the medium's buffers in index order, then the scratch arenas -- each from its lowest address up in whole pieces: the first regions are registered whole, one region up to the last piece that fits, and the rest not at all. For a store larger than the host can register next to an engine that registers host memory of its own. The page allocator fills the lowest buffer that has room first, so the registered part is what the store uses first and reuses first; the unregistered tail takes what does not fit there. Each region still logs its `host memory registered for GPU access` line, with `N MiB left unregistered (UMBP_DRAM_HOST_REGISTER_MAX_MB)` when the limit cut it short. `0` is no limit. |

---

## L1 pools over the store

Read by `umbp_standalone_server`. The L1 pool manager manages HBM only. With
`UMBP_L1_DRAM_STORE=1` what the pools evict goes to **this server's store**
and is read back from it when no pool holds the key: one store object per
slot, placed, moved and evicted by the store as any other object is. The
pools have no DRAM of their own: how much is kept, and on which node, is the
store's configuration (`UMBP_DRAM_CAPACITY`, the master's routing), and what
the store evicts is gone for the pools too.

A block is written to the store at one of three moments: **at its eviction**
(the eviction waits for the write), **ahead of its eviction** by a background
writer, or, with write-through, **once its publish has landed**. The first
two write only a key's last L1 copy -- a copy another pool also holds is
dropped, not written.

| Env var | Default | Description |
|---|---|---|
| `UMBP_L1_DRAM_STORE` | `0` | `1`: put the store under the L1 pools. Needs the server's store on the DRAM medium. With a master, also needs the ranged scratch arenas (`UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES`, a shard at least one slot large): a slot the master routes to another node is assembled there before it is sent, and one read from another node is staged there or in this node's DRAM. |
| `UMBP_L1_DRAM_WRITE` | `ahead` | `adaptive` starts with publish writes and retains loaded copies until the first store pressure signal. It then follows the configured ahead and eviction rules and honors load removal. See the transition details below. `publish`: write-through. Every published block is offered to the store as soon as its owner's writes have landed, the newest first, whether or not it is cold, held or a last copy; the first holder whose copy has landed writes it, once. For a store other ranks and nodes read what a rank has just computed from, and one that must already hold a block when an eviction that does not wait takes it. `UMBP_L1_DRAM_AHEAD` and the write at eviction stay as the fallback for a block the store refused. |
| `UMBP_L1_DRAM_AHEAD` | `0` | Fraction of each pool's slots (`0`..`1`) whose content -- the cached last copies an eviction takes next -- a background thread keeps already written, so the eviction does not wait for the write. |
| `UMBP_L1_DRAM_AHEAD_WRITERS` | `1` | How many background threads write ahead (at most 16), each a batch of 128 slots of one pool at a time. With one, the pools of a server wait for each other's batches, and a request that needs many slots at once reaches content that is not written yet: its allocation then waits for the store, and under DP every rank with it. One per pool lets `UMBP_L1_DRAM_AHEAD` be smaller, and what is written ahead is in HBM and in the store at once. |
| `UMBP_L1_PEER_LAST_COPY` | `0` | `1`: a last copy here that a peer server (`UMBP_L1_PEERS`) also holds in its pools is not written by this server. The writer ahead asks the peers which of the last copies it is about to write they hold (`PeerHolds`, one call per peer for each window of keys, the window being the one a peer read uses; no read reference taken), leaves those alone and remembers the answer with the slot; an eviction asks nobody and drops, without a write, a slot whose answer is younger than `UMBP_L1_PEER_LAST_COPY_TTL_MS`. Everything else is written as before. The peer is then the only one that can write such a block, and answers that it holds a key only when it will: its pools have the store under them, it writes at eviction (`UMBP_L1_DRAM_STORE=1` and `UMBP_L1_DRAM_WRITE_AT_EVICTION=1` there), this switch is off there, it has not given the key to the store already, and it is in the same key space of the store as the asker. A `Clear` of a pool on either server moves that server's group to a key space of its own, so from then on nothing of that group is left to the peer until the server that cleared has restarted (both, if both did): a server that cleared stops asking and says so in its log, and a peer that cleared logs a warning when it is asked. **Set it on one side only, with a peer that writes its own last copies, and with both servers on one store** (the same master): with any other peer nothing is left to it and every last copy is written here as without the switch, and a server without a master switches it off. A key the store gives up on this server's request (`UMBP_L1_DRAM_LOAD_REMOVE=1`), that this node's store drops on its own, or that a `Clear` moved to another key space loses the answer it had and is asked about again; a copy the master placed on another node is dropped there, which this server is not told, as for a key it wrote itself. A peer that crashes, whose engine reopens, detaches or clears the pool holding the block, whose owner skips the queued save of the block at a reservation fence (`drop_queued`, counted in the peer's `dropped_queued_slots`), or whose eviction write fails, still loses a block left to it, and no counter on this side says so. Needs `UMBP_L1_DRAM_AHEAD` > 0 here (only slots the writer ahead reaches are asked about: with `0` nothing changes) and `UMBP_L1_PEER_SOURCE=1` on both sides. A peer that does not know the call, does not answer, or refuses it (another layout of the group) counts as holding nothing, for every pool of this server, and is asked again 30 s later. While a peer does not answer, the pool being asked about is busy for up to the call's deadline (2 s per peer): an `Open`, `Clear`, `Detach`, re-bind or replacing `Attach` of it that does not get through within its own 2 s wait fails and has to be tried again, as during a peer read, and the server's one writer thread writes nothing meanwhile. Not applied to write-through (`UMBP_L1_DRAM_WRITE=publish`). Per-pool stats, also at the end of the `backing store pool=` log line while the switch is on: `peer_held_ahead_slots` (slots left unwritten ahead on a peer's answer), `peer_held_evictions` (last copies dropped at eviction on such an answer; not in `lost_slots`), `peer_holds_calls` and `peer_holds_keys`. |
| `UMBP_L1_PEER_LAST_COPY_TTL_MS` | `10000` | How long an eviction believes a peer's answer that it holds a key. The writer ahead asks again once an answer is half that old. An eviction that finds an older answer, or none, writes the block as without the switch. |
| `UMBP_L1_MASTER` | `0` | `1`: the master keeps a directory of what the L1 pools of every server hold ([design](https://github.com/ROCm/mori/blob/main/src/umbp/doc/design-l1-master.md)), and this server uses it. The server tells the master, in one ordered stream, which keys its pools gain and lose. The writer ahead asks the master about a last copy before writing it: if a server this one reads from (`UMBP_L1_PEERS`) holds the key, was not left it itself, writes its own last copies at their eviction and has all its pools FABRIC, under the store and readable by peers (`UMBP_L1_PEER_SOURCE=1`), the key is left to that server, and is neither written ahead nor at its eviction here (`left_to_peer_slots`, `left_to_peer_evictions`; not in `lost_slots`). The master takes the key back when that server's copy goes, however it goes (`taken_back_slots`), and a key taken back is written here as any last copy is. This server also takes a key back itself, and asks about none, when its own node's store drops a copy or its own load and remove frees one: until the master has told every server that holds the block of that drop, after which the key is asked about again. The master also tells this server when the store has dropped its last copy of a block this server holds, on whatever node that copy was, so that the block is written again before its last L1 copy goes. With `UMBP_L1_STORE_EVICT_HELD=1` a store that has to evict is named, through the master, what the pools of every server hold, so a block is in a pool or in a store and only what the writers ahead have written for their next evictions is in both; `UMBP_L1_DRAM_LOAD_REMOVE` is then not needed. A read of keys this server lacks asks the master once which peers hold them and reads from those, without probing any; a peer the master does not answer for (no session there, or still being told what that server holds) is probed as before, and so is every peer when the master does not answer (a 200 ms deadline, and then not asked for 5 s) and after a `Clear` of the group. **Set it on every server that should take part**; a server without it counts for nobody and writes everything. Needs a master (`UMBP_MASTER_ADDRESS`) built with the directory; on a server that is to leave keys to others, `UMBP_L1_DRAM_AHEAD` > 0 (the writer ahead is what asks), a peer to read from (`UMBP_L1_PEERS`) and `UMBP_L1_DRAM_WRITE_AT_EVICTION=1` (a server without either asks nothing and writes ahead as before); and `UMBP_L1_DRAM_WRITE_AT_EVICTION=1` on a server that is to be left keys. Without an answer from the master for 2 s, and with a master that does not know the call, the server behaves as without the switch: every last copy is written here. With this switch `UMBP_L1_PEER_LAST_COPY` is not used, and a peer's `PeerHolds` is answered "nothing held". |
| `UMBP_L1_DRAM_WRITE_GENERATED` | `1` | `0`, on a decode server with `UMBP_L1_MASTER=1`: a last copy that no other server and no store has ever had is neither written ahead nor at its eviction. That is what the server generated and no later request has asked for; a prompt's blocks come from the prefill server and are written as ever. For work where a request does not carry on from what the last one generated (reasoning left out of the next prompt). Otherwise the last answer is computed again when a conversation comes back after its blocks have left the pool. Counted in `left_to_peer_evictions`, and as `unshared=` at the end of the `backing store pool=` line. No effect without the L1 master, or while there is no session with it. |
| `UMBP_L1_DRAM_WRITE_AT_EVICTION` | `1` | `0`: an eviction never waits for the store; a last copy the store was not given beforehand is lost and counted (`lost_slots`). |
| `UMBP_L1_STORE_EVICT_HELD` | `1` | The store evicts on its own, at its watermarks, and tells the pools what it drops: a key dropped while a pool still holds it is written again before its last L1 copy goes (or counted in `lost_slots`), never believed stored. With `1`, a store that has to evict (no master, or `UMBP_EVICTION_MODE=local`) is also named the keys the pools still hold, the most recently used first, and drops those before its own coldest: the pools' memory then adds to the store's instead of holding a second copy of the same blocks. They are asked for only while the store's own coldest key has been used in the last `UMBP_L1_STORE_EVICT_HELD_WITHIN_MS`: a dropped key is written a second time, which older ones are not worth. A store with an SSD below its DRAM moves everything down while the SSD has room; from then on the SSD's coldest key decides, for both, and what a pool holds is dropped from whichever of the two has to make room, the rest moved down. (That is with `UMBP_SSD_LAYOUT=offset_allocator`. A segment log frees whole segments: the DRAM is then named keys as soon as the SSD is full, the SSD never.) Naming a key changes nothing: it counts as stored until the store reports its drop. Never named: the coldest slots of a pool (twice `UMBP_L1_DRAM_AHEAD` of it), which are what L1 evicts next. With `UMBP_L1_MASTER=1` the master is asked first: it names the blocks of this node's store that the pools of any server hold and still use, and the servers that hold them are told at once to write them again; what this server's own pools hold follows if that is not enough, or if the master does not answer within 200 ms. `0`: the store's own order only; the reports stay. Per-pool stats: `store_released_slots` (keys named, dropped or not), `store_dropped_held_slots` (dropped while a pool held them: nothing lost), `store_dropped_keys` (every key the store dropped, a count of the group; minus the held ones over all pools, the keys really gone). |
| `UMBP_L1_STORE_EVICT_HELD_WITHIN_MS` | `900000` | How lately the store's coldest key must have been put or read for the store to drop what the pools hold in its place (`UMBP_L1_STORE_EVICT_HELD`; with an SSD below the DRAM, the SSD's coldest key). Longer than the pauses after which a session comes back: with `300000` a 2,750 GiB store in an agent trace whose sessions pause for up to 5 minutes dropped blocks of which four in five were read again. `0`: only when a tier's moves to the next fall behind. |
| `UMBP_L1_DRAM_LOAD_REMOVE` | `0` | `1`: load and remove. Once a pool has loaded a block from the store, the store gives its copy up, so the block is in L1 or in the store, not in both, and it re-enters the store with the age of its last use when its last L1 copy is evicted. Needs `UMBP_L1_DRAM_WRITE_AT_EVICTION=1`; ignored (with a warning) without it. A copy a reader still leases is asked for twice more, 2.5 s apart, and kept if still leased. |
| `UMBP_L1_DRAM_LOAD_REMOVE_DELAY_MS` | `3000` | How long after the load the store is asked to give its copy up. |
| `UMBP_L1_DRAM_THREADS` | `4` | Store calls one burst of evictions, or one load, is split over. |
| `UMBP_L1_KEEP_COPIES` | `1` | Copies of a key eviction keeps in L1: a pool gives up a copy that this many other pools hold a newer copy of before it gives up its coldest slot. `0`: least recently released. |

### Adaptive L1 writeback

Set `UMBP_L1_DRAM_WRITE=adaptive` on the L1 service. Initially, offer each
published block to the background writer and keep a copy in the store after
loading. The first request for space through held-key reporting (positive
byte and key limits), or the first key of a known store space that the store
drops for good, changes the policy for all pools backed by this store. A copy
that goes while the store has the key on another medium, on its SSD, does not.

From that point, new publications use `UMBP_L1_DRAM_AHEAD` and
`UMBP_L1_DRAM_WRITE_AT_EVICTION`. If `UMBP_L1_DRAM_LOAD_REMOVE=1`, future
loads use the configured removal delay. Previously loaded copies remain
eligible for ordinary store eviction. Outstanding copies and queued publish
hints can still drain. Hints identify slots, so a reused slot can contribute
an extra write after the switch.

The switch stays in effect until the backing store is cleared or replaced.
A pool clear or a temporary fall in utilization does not reset the policy.
Without a pressure signal, the service stays in its initial mode.

Keep a write path for after the switch: `UMBP_L1_DRAM_AHEAD` above 0,
`UMBP_L1_DRAM_WRITE_AT_EVICTION=1` (the default), or both. With
`UMBP_L1_DRAM_AHEAD=0` and `UMBP_L1_DRAM_WRITE_AT_EVICTION=0` nothing is
written once the store has asked for space, and every last copy evicted from
L1 after that is lost. The service warns about this combination at startup.

The L1 stats (`Stats` RPC, `L1Client.stats()`) say what the store was given:
`written_back_slots` (at eviction), `written_ahead_slots` (before it,
write-through included), `loaded_slots`, `lost_slots`, and `published_slots`,
`offered_slots` and `unstored_slots` -- the last is the number of a pool's
slots whose key the store has not been given by any pool, which under
write-through is the writer's backlog.

A store call or a copy between pools that takes more than a second is logged
at WARN when it returns, and one still out after ten seconds is logged once
with what else is in flight.

### A diagnostic switch

| Env var | Default | Description |
|---|---|---|
| `UMBP_L1_PEER_SOURCE` | `1` | `0`: the pools of a group are not each other's fetch sources and share only the store. A fetch or a probe finds a key its pool does not hold in the store or not at all; every copy is written to the store as a last copy is, once; eviction is least recently released whatever `UMBP_L1_KEEP_COPIES` says. For measuring, on one binary and one server, what the HBM-to-HBM exchange adds over the shared store: run it with `UMBP_L1_DRAM_WRITE=publish`, since a key another pool computed is reachable only once it is in the store. Not a mode to serve in. |
| `UMBP_L1_MEMORY_KIND` | `hip_ipc` | How an engine's GPU allocation reaches the server. `hip_ipc`: a HIP IPC handle, pools on this node only. `hip_fabric`: FABRIC-exported memory, needed for a pool over several allocations and for peers on another tray; uses the kernel at `UMBP_FABRIC_KERNEL_PATH`. |
| `UMBP_L1_PEERS` | unset | Comma-separated `host:port` of the other servers whose pools are fetch sources for this one (their gRPC address, or their `UMBP_L1_PEER_ADDRESS`). Unset: no remote HBM source. |
| `UMBP_L1_PEER_ADDRESS` | unset | `host:port` on which this server also serves the L1 control RPCs over TCP, for peers on another tray when its own address is a Unix socket. |

---

## Pre-existing / unrelated knobs

| Env var | Default | Description |
|---|---|---|
| `MORI_UMBP_LOG_LEVEL` | unset, which means `error` | UMBP's log level: `trace`, `debug`, `info`, `warn`, `error` or `critical` (case-insensitive; anything else means `error`). `MORI_GLOBAL_LOG_LEVEL` sets every MORI module. See `include/mori/utils/mori_log.hpp`. |

`MORI_IO_SQ_BACKOFF_TIMEOUT_US` is **not** in the UMBP namespace; it is
owned by MORI-IO (`src/io/rdma/common.cpp`).

---

## Fused paged gather

`UMBP_FUSED_PAGED_GATHER=1` enables a local DRAM-to-GPU restore path that
passes resolved pages and requested ranges directly to a HIP kernel. The
kernel computes page fragments while copying, bypassing CPU transfer-item
and transfer-plan construction. Only the page window from the first to the
last requested byte of each object is translated and uploaded; range offsets
are rebased onto that window. Gaps between requested ranges remain in the
window. Default: off; cached on first ranged restore.
For standalone mode set it on the UMBP server, not just the Python client.

The kernel requires one DRAM backend, a common page size, complete local
hits, registered destinations on one GPU, and kernel-addressable host pages.
Helpers must be off (`UMBP_HBM_RESTORE_SCHEDULER=off`). Objects with a page
that cannot be addressed by the kernel (for example, across host-registration
pieces) use the existing path; eligible objects in the batch still use fused
gather. Other unsupported batches use the existing path. An execution failure
is reported as a failed restore, not retried as an unsupported batch. CPU
validation, object resolution, and source-page lifetime holds remain in place
through kernel completion.
When both fused gather and `UMBP_HBM_COPY_HSA` are enabled, eligible restores
use fused gather first and are not counted in the HBM copy-engine path statistics.

If stream synchronization fails, the failed stream is discarded and the same
process-wide failure latch used by the existing gather kernel is set. Subsequent
restores skip both gather kernels and use the existing copy fallback.


## Testing

- `tests/cpp/umbp/distributed/test_env_time.cpp` covers the parser
  helpers (default / valid / empty / non-numeric / trailing garbage /
  negative / below-min / zero-when-allowed / uint32 overflow / multiple
  independent names).
- Business-path tests that require exercising multiple values of the
  same env within one test suite must `fork` — the function-local
  `static const` caches cannot be reset mid-process.
- CI environments that export any `UMBP_*` globally must strip those
  variables before running UMBP test targets, otherwise the first test
  to touch a given name will freeze the CI-injected value for the
  entire process.
