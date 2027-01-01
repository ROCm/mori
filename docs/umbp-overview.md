# MORI-UMBP Overview

UMBP (Unified Memory and Bandwidth Pool) is a key-value pool for KV cache that
spans GPU HBM, host DRAM and SSD, on one node or across many. An inference
engine puts KV blocks in by key and gets them back later from whichever node and
tier holds them. MORI-IO moves the bytes between nodes over RDMA.

SGLang uses UMBP as a HiCache storage backend (`--hicache-storage-backend umbp`),
including in prefill-decode disaggregated serving.

## Architecture

- **Clients** run inside the engine process: `mori.umbp.UMBPClient`, configured
  with a `UMBPConfig`. Data moves through `put_from_ptr` / `get_into_ptr` and
  their batch forms.
- **The master**, `umbp_master <address> [metrics_port]`, tracks which node
  holds which block, routes puts to nodes, and answers external-KV queries. It
  keeps that metadata in memory, so a restarted master starts empty. The peers
  notice at once and report their blocks again, in about 1 s for 1.6 million
  keys; external-KV registrations and hit counts are lost until the application
  reports those blocks again.
- **Peers** are each node's storage backends (DRAM, HBM, SSD) and the transfer
  engines that move data to and from them: MORI-IO for RDMA between nodes, local
  and HBM copy engines within a node, and POSIX or GDS for SSD.
- **Eviction** is local by default: each node evicts at its own watermarks, by
  its own LRU, without asking the master. `UMBP_EVICTION_MODE` selects the
  master-assisted modes.

## Deployment modes

| Mode | When | What runs |
|---|---|---|
| Embedded | The config names no deployment | An in-process pool: one DRAM medium and the local copy engines. No master, no peers |
| Distributed | A master address is configured | Each client registers with the master, serves its own tier to peers and reads theirs over RDMA |
| Standalone server | `UMBPConfig.standalone_process` is set | The pool lives in a per-node `umbp_standalone_server` process, which clients reach over gRPC |
| Simulation | `UMBPConfig.sim.enabled` is set | Allocation, placement and routing run for real; payloads and transfers are virtual. See [Simulation](umbp-simulation.md) |

## Tiers

- A node serves a single medium (`distributed.medium`, or
  `UMBP_DISTRIBUTED_MEDIUM` for the standalone server), or several backends
  described by a tier policy (`backend_policy_path`, or `UMBP_BACKEND_POLICY`
  for the standalone server). The policy format is described on the
  [tier-management benchmark](UMBP-TIER-MANAGEMENT-BENCHMARK.md) page.
- SSD tiers, including multi-drive ones: [Pure-SSD mode](umbp-pure-ssd-mode.md).
- DRAM on multi-socket hosts: [NUMA placement](umbp-numa-tier-placement.md).
- Managing groups of keys differently (what to store, what to evict first, what
  to demote): [Pool rules](umbp-pool-rules.md).

## Building

`pip install` builds UMBP by default (`BUILD_UMBP=ON`). It needs the gRPC and
Protobuf development packages; without them the build skips UMBP with a warning
and installs the rest of MORI. A plain CMake build needs `-DBUILD_UMBP=ON`, which
is off by default. The wheel ships `umbp_master` and `umbp_standalone_server`,
and `import mori.umbp` points `UMBP_MASTER_BIN` and `UMBP_STANDALONE_BIN` at them
unless those are already set.

## Deploying the standalone server

- **Run the server and the master under a supervisor**: Kubernetes, systemd
  (`Restart=always` in `[Service]` and `StartLimitIntervalSec=0` in `[Unit]`) or
  `docker run --restart=always`. UMBP does not start them again, and an engine set to
  start the server (`auto_start`) does so only once. Without the second setting systemd
  gives up on a service that ends five times in ten seconds, as a master does whose port
  another one still has. Kubernetes does not give up, but lets a container that ends
  again within ten minutes wait longer each time: 10 s, 20 s, up to 5 minutes.
  The engines attach to a restarted server on their own. Its cache starts empty.
- **Let the supervisor notice a master that hangs.** The engines go on without it, but no
  longer find what other nodes have stored since. In Kubernetes a liveness probe on its
  metrics port does that: `httpGet: {path: /metrics, port: 9091}`.
- **Give the master an address that stays**: an IP, or a name that resolves while the
  master is down as well, such as a Kubernetes Service with a cluster IP and not a
  headless one. gRPC waits longer and longer, up to two minutes, before it looks up a
  name again that did not resolve, and the nodes find the new master only then.
- **Let the master reach the peer service of every node**, `UMBP_NODE_ADDRESS` and
  `UMBP_PEER_SERVICE_PORT`. When a server dies its connection breaks, and the master notices
  within a second, or within 7 s if the machine is gone or takes long to free the server's
  memory. Without a connection that takes 30 s of missing heartbeats.
- **At an upgrade from a version without this, end the old server before the new one
  starts**: when it ends it removes the sockets, whoever made them. Restart the engines
  too, since an old client does not attach to a restarted server. Where nodes copy to each
  other over UALink, upgrade all servers together: when a copy that an old one makes breaks
  off, the engine that waits for it stops using its shared GPU pools until it restarts.
  While nodes of both versions run, a call of a new one to an old one fails if it takes
  longer than about 6 s.
- **Give the server a container of its own.** A server that an engine started
  ends with the engine's container, and the cache with it. The engines and the
  server share the directory of its socket as a volume, `/run/umbp/standalone`
  unless its address names another. That directory has to outlive the server: an
  engine whose container was given the old one never finds the next server. In
  Kubernetes a `hostPath` volume does, also when the server's pod is replaced. systemd
  removes a `RuntimeDirectory=` whenever the service ends, unless the unit has
  `RuntimeDirectoryPreserve=yes`.
- **With vLLM, set `kv_load_failure_policy` to `recompute`.** By default vLLM fails
  a request whose cached blocks turn out not to be there, as happens when the
  server is killed while it loads them. SGLang aborts such a request (503).
- **Engines and server share GPU memory through HIP IPC**, which only works
  between containers if
  - `HSA_ENABLE_IPC_MODE_LEGACY` has the same value in all of them (some engine
    images set it to `1`);
  - no engine process has the same pid as the server;
  - unless that value is `1`, they share a network namespace, and no two engine
    processes in it have the same pid.

  The host's network and pid namespaces (`hostNetwork` and `hostPID` in
  Kubernetes, `docker run --network host --pid host`) take care of the last two.
  Otherwise an engine that keeps its KV cache in GPU memory fails to register it
  and does not start. The errors and their causes are in
  [known issue 12](https://github.com/ROCm/mori/blob/main/.claude/skills/known-issues/SKILL.md).
- **With HIP 7.2, set `HSA_ENABLE_IPC_MODE_LEGACY=1`** for the engines and the server.
  Otherwise the runtime keeps GPU memory in use that the server has closed, until
  the server exits, and an engine that is restarted runs out of memory. HIP 7.15
  and 7.16 (`hipconfig --version`) do not.
- **The server needs the GPUs of its engines.** Without them it serves host memory
  only. It takes about 2.6 GiB on each GPU it sees (MI355X), so leave room for it
  in the engine's memory fraction.
- **Reserve hugepages on the host and use them** (`UMBP_DRAM_USE_HUGEPAGES=1`;
  SGLang's HiCache asks for them on its own). On 4 KiB pages
  - an engine can stand still. Whenever the kernel moves pages to compact its
    memory, the GPU driver suspends every GPU queue of the processes that had
    registered them. On a busy host that stopped an SGLang engine with a HiCache
    pool for up to 78 s.
    `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms` counts that time;
  - a server is slow at first. It registers its DRAM pool with every GPU in the
    background, about 1 s per GiB with 8 GPUs, and copies wait for that.
    `UMBP_DRAM_HOST_REGISTER_CHUNK_MB=64` lets them through in between.
- **With AMD Pollara (AINIC) NICs, set `MORI_IO_QP_MAX_RD_ATOMIC=1` and
  `MORI_IO_CHUNK_BYTES=262144` for the server.** Without the first the NIC can
  report an RDMA READ complete without all of its data, and UMBP would keep the
  incomplete block. The first alone makes reads from other nodes up to 40 % slower.
  See [Known Issues](MORI-IO-GUIDE.md#known-issues) in the MORI-IO guide.

## Configuration and observability

- Settings are `UMBPConfig` fields; `UMBPConfig.from_environment()` fills them
  from `UMBP_*` environment variables. See
  [Configuration and environment variables](umbp-configuration.md).
- The master serves Prometheus metrics on port 9091 (or its second argument). A
  standalone server without a master serves its own on 9092
  (`UMBP_STANDALONE_METRICS_PORT`). Dashboards: [Monitoring](umbp-monitoring.md).
- Each client (an engine's, or the one inside `umbp_standalone_server`) logs a
  one-line activity summary once a minute at INFO (`UMBP_SUMMARY_INTERVAL_MS`);
  `umbp_master` does not. UMBP logs at `error` by default, so set
  `MORI_UMBP_LOG_LEVEL=info` to see it.
- [KV indexer export](umbp-kv-indexer-export.md) reports committed DRAM blocks
  to SGLang's KV indexer.
- The control-plane client, `UMBPMasterClient`, is in the
  [API reference](api/umbp.rst).

## Running and measuring

- [PD disaggregation benchmark](MORI-UMBP-PD-BENCHMARK.md): SGLang
  prefill-decode serving with UMBP across nodes.
- [Tier-management benchmark](UMBP-TIER-MANAGEMENT-BENCHMARK.md):
  `umbp_tier_bench` on synthetic or recorded workloads.
- [Simulation](umbp-simulation.md) and [Calibration](umbp-calibration.md).
