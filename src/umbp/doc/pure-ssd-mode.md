# Pure-SSD mode and multi-drive SSD tiers

Run a UMBP node with **no host-DRAM tier**, SSD carrying the whole cache, with
one node's SSD tier spanning **several drives** at once.

The point of the mode is aggregate NVMe bandwidth: N nodes × M drives all
writing and reading in parallel. Most of this page is about not accidentally
giving that up.

## Quick start

Two pieces: the `extra_config` your engine passes to `UMBPStore`, and a handful
of env vars. This is a validated 2-drive-per-node deployment under SGLang
HiCache.

**`extra_config`, per engine:**

```json
{
  "medium": "SSD",
  "ssd_enabled": true,
  "ssd_storage_dir": "/umbp_ssd/drive1,/umbp_ssd/drive2",
  "ssd_capacity_bytes": 68719476736,
  "ssd_backend": "file",
  "ssd_io_backend": "io_uring",

  "master_address": "<UMBP_MASTER>",
  "node_address": "<NODE_IP>",
  "io_engine_port": "19600",
  "peer_service_port": "19700",
  "cache_remote_fetches": false,
  "kv_events_subscriber": true,
  "kv_events_endpoint": "tcp://localhost:6557",

  "staging_buffer_size": 2147483648,
  "ssd_staging_use_hugepages": true,
  "ssd_staging_hugepage_size": 2097152
}
```

**Env vars, on each engine:**

```bash
export UMBP_SSD_VERIFY_CRC=0         # skip checksums, matching the DRAM tier
export UMBP_SSD_TIER_IO_THREADS=4
export UMBP_SSD_DURABILITY=strict    # ~free once direct I/O is on
export UMBP_SSD_READ_LEASE_MS=30000
export UMBP_DRAM_USE_HUGEPAGES=1
export UMBP_DISTRIBUTED_SSD_STAGING_USE_HUGEPAGES=1
```

For ranged I/O with a master, set `ranged_scratch_size` on the engine's
`UMBPDistributedConfig` or `UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES` on the
standalone server. The server splits each arena across NUMA nodes with GPUs
by default. Each node's share must fit the largest remote put object and the
widest single remote get span. A call that exceeds one shard can use the
node's entire share exclusively.

A local ranged get on file-backed SSD can read just the aligned extent.
For remote reads, the owner stages the whole object and the reader can
transfer only the requested spans. See
[design-ssd-ranged-io.md](https://github.com/ROCm/mori/blob/main/src/umbp/doc/design-ssd-ranged-io.md).

Deliberately **not** in that list: `UMBP_SSD_TIMING=1`. It is a diagnostic, not a
production setting — it prints several `[SsdPerf/*]` lines per batch, which on a
busy node is a lot of log. Turn it on when investigating throughput, off again
after; see [runtime-env-vars.md](https://github.com/ROCm/mori/blob/main/src/umbp/doc/runtime-env-vars.md) for what it reports.

**Env var, on `umbp_master` — not the engine:**

```bash
export UMBP_ROUTE_PUT_SELECT_ALGO=random   # see "Spreading writes"
```

**Prerequisite, on every node before launching anything:** reserve hugepages —
`sudo sysctl -w vm.nr_hugepages=350000` — or engine/worker startup fails with
`RegisterRdmaMemoryRegionAuto failed ... errno:12 (Cannot allocate memory)`.

## Enabling the mode

`medium: SSD` **is** the switch. A node serves exactly one medium, and naming
SSD is the whole opt-in: the node registers an `SsdBackend`, advertises SSD
capacity, and takes puts directly. No separate "pure-SSD" flag and no
`UMBP_ROUTE_PUT_SSD_MODE` — the routing plane does not rank tiers, so every
advertised medium is an equally valid put target and an SSD node needs no
special case (see `route_put_strategy.h`).

This also means the mode is per node, not per cluster: SSD, DRAM and HBM nodes
coexist in one pool, and which medium a key lands on is a property of the node
master chose, not of the key.

Selecting SSD with `ssd.capacity_bytes` or `ssd.segment_size_bytes` unset is
rejected at startup rather than silently serving a zero-capacity tier.

**How the selector reaches the node.** `UMBPDistributedConfig::medium` is
exposed three ways: the pybind field (`config.distributed.medium`), and
`UMBP_DISTRIBUTED_MEDIUM=SSD` for the standalone server binary. The `"medium"`
key shown in the `extra_config` above needs a matching entry in sglang's own
`umbp_store.py` parser — the same gap `single_flight_reads` has. Until that
lands, an SGLang engine selects SSD through the pybind field or the env var, not
through `extra_config` JSON.

## Spreading writes

**Set `UMBP_ROUTE_PUT_SELECT_ALGO=random`.** This is the single most important
knob in the mode, and the default is wrong for it.

The default, `most_available`, sends each key to the emptiest node. Node capacity
only refreshes on a heartbeat, so every batch in between sees the same "emptiest"
node and piles onto it — and concurrent writers herd onto it together. Aggregate
write bandwidth collapses to one node's drives. `random` is capacity-weighted
(a node that cannot fit a block is never chosen), so it still fills evenly
without the herding.

Leave `UMBP_ROUTE_PUT_NODE_AFFINITY` at `none`. `same` and `local` trade fan-out
for locality, which is the opposite of what this mode is for.

Both are read by the **master process**. Setting them on an engine does nothing.
The master logs its resolved strategy at startup — check that line if a change
seems to have no effect.

## Sizing

| Setting | Meaning |
|---|---|
| `ssd_storage_dir` | Comma-separated, **one directory per physical drive**. More than one turns on multi-drive: keys are balanced across drives and batch I/O runs on all of them at once. |
| `ssd_capacity_bytes` | The **total** across every drive, split evenly — not per drive. |
| `ssd_staging_buffer_slots` | Size of the staging arena, in pages (`UMBP_DISTRIBUTED_SSD_STAGING_BUFFER_SLOTS`). `0`, the default, means 4 GiB worth, capped at the tier's capacity. With a backend policy file (`UMBP_BACKEND_POLICY`) an SSD backend's own `staging_slots` comes first, and this setting sizes each backend that names none: with several such SSD backends the node holds that many pages for every one of them. |
| (writes) | Remote puts stage through the same arena; local ones do not. There is no separate write-staging region to size. |

Only reads and remote writes stage. A read batch that does not fit waits for a
later round rather than failing: busy resolves are retried for up to
`UMBP_RESOLVE_BUSY_TIMEOUT_MS` (30 s by default), and only a batch whose own
working set exceeds the whole arena fails at once. A remote put is not retried:
when the arena is full the put fails at once (see "Puts fail on an SSD node"
below).

Each key lives whole on one drive, so a single-key read costs one drive's I/O.
Capacity is charged in **padded on-disk bytes**: values are padded to 4 KiB, so
a 512 B value occupies 8 KiB. Negligible for multi-MiB KV pages, but size
`ssd_capacity_bytes` with your real value size in mind if yours are small.

## Direct I/O

**Direct I/O is the default.**  Keep it on for any deployment whose numbers you intend to
believe.** Without it the tier opens buffered, and reads are served from the
page cache — a whole working set can be served while moving *zero* bytes to the
device, which makes drive-count and DRAM-vs-SSD comparisons meaningless.

Pair it with `ssd_io_backend: io_uring`; the posix driver on the direct path is
far slower, and the tier warns about it.

| Env var | Default | Meaning |
|---|---|---|
| `UMBP_SSD_DIRECT_IO` | `1` | `O_DIRECT`, bypassing the page cache.  On by default; `0` restores buffered |
| `UMBP_SSD_VERIFY_CRC` | `1` | `0` = skip checksum verification. Checksumming is 51–67% of GET time and the DRAM tier does none, so turn it off to compare the two without that confound. |
| `UMBP_SSD_TIER_IO_THREADS` | `4` | Parallelism **within one drive's** batch. Worth ~42% on reads versus 1. |
| `UMBP_SSD_SHARD_IO_THREADS` | `0` | Parallelism **across drives**. `0` = one per drive; leave it there unless CPU-bound. |
| `UMBP_SSD_DURABILITY` | `strict` | With direct I/O on, strict costs ~1.4% instead of 42%. Little reason to relax it. |

**Confirm it is on**: run `iostat -x 1` during a read-heavy phase. Buffered shows
~1% device utilisation while reporting absurd bandwidth; direct shows the drives
busy at something near their rating.

## Storage-only nodes (no engine, no GPU)

To add SSD capacity to the pool from a node that isn't running an SGLang
engine — a dedicated storage box, or extra drives on a node already busy with
compute — join it as a bare `UMBPStore` client instead:

```bash
python tests/python/umbp/umbp_store_node.py \
  --hicache-storage-backend-extra-config \
  '{"master_address": "<UMBP_MASTER>", "node_id": "ssd-node-1",
    "node_address": "<NODE_IP>", "medium": "SSD",
    "ssd_enabled": true, "ssd_storage_dir": "/mnt/nvme0,/mnt/nvme1",
    "ssd_capacity_bytes": 1000000000000}'
```

It registers with `umbp_master`, heartbeats, and idles — same config surface
(JSON `extra_config` or the matching `UMBP_*` env vars) as an engine's
`UMBPStore`, just with `mem_pool_host=None`. Run it in the same
image/container as the engine (needs sglang + mori importable). Ctrl-C /
`SIGTERM` flushes and exits cleanly; there is no remote-clear signal wired up,
so clearing one means restarting the process.

If you want compute nodes to contribute *no* cache capacity of their own —
all SSD capacity coming from dedicated storage nodes instead — set the
engine's own `ssd_capacity_bytes` to something unusably tiny (e.g. `1048576`,
1 MB) rather than disabling its SSD tier: `ssd_enabled: true` is still needed
for HiCache's L3 path to initialize, but `random` routing skips any node that
"cannot fit a block," so a 1 MB node is never chosen as a put target.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Absurd read bandwidth, `iostat` shows ~1% device utilisation | You are reading the page cache: either `UMBP_SSD_DIRECT_IO=0`, or the startup probe fell back to buffered (the filesystem rejects `O_DIRECT`).  Check for `direct_io=true` on the `[SSDTier]` init line — requested is not the same as active |
| Adding drives or nodes doesn't add bandwidth | Writes are skewed. Set `UMBP_ROUTE_PUT_SELECT_ALGO=random`, check `UMBP_ROUTE_PUT_NODE_AFFINITY=none` |
| `random` set but still skewed | It was set on the engine instead of `umbp_master`. Check the master's startup strategy line |
| Reads report misses under load | Staging stayed full for longer than `UMBP_RESOLVE_BUSY_TIMEOUT_MS`, or a batch's own working set exceeds the arena. Check `staging_slot_full_reject` in `mori_umbp_backend_medium_events_total{tier="SSD"}` and raise `ssd_staging_buffer_slots` |
| Puts fail on an SSD node | The staging arena is exhausted, so `BatchAllocate` had no page to hand out. Check `mori_umbp_backend_medium_events_total{tier="SSD", event="staging_put_full_reject"}` (the peer also logs a sampled `staging arena full` WARN) and raise `ssd_staging_buffer_slots`. `staging_slot_full_reject` counts the same pressure on reads |
| Node comes up with an empty cache after an upgrade | On-disk record format changed; older records are dropped on version mismatch |
| Tier fills far earlier than expected | Capacity is charged in padded bytes — small values pay up to 16× |
| SSD used is well above the live data | Used counts dead records until their segment file empties. Compare `mori_umbp_backend_medium_state{state="live_bytes"}` with it; `medium_events_total{event="segment_deleted"}` should grow while the tier evicts |
| Startup fails with `another UMBP store uses this directory` | Another live process holds the lock file `umbp_ssd.lock` of a directory in `ssd_storage_dir`. Give each store its own directories, for example one for each TP rank, or run one standalone server for each node. A new store waits up to 10 s for the lock, so a restart right after a stop starts when the old process exits in that time. On NFS, a client that crashed holds its lock until its lease on the server ends (90 s by default on a Linux NFSv4 server). This is longer than the 10 s wait. On NFSv3, a client that crashed holds its lock until it starts again and tells the server. This time has no limit. The tier also waits on `EACCES` (SMB reports a held lock so) and `EINTR`, starts without the lock on `ENOLCK`, `EOPNOTSUPP`, `ENOSYS` and `EINVAL`, and fails at once on another `flock` error. On a shared filesystem, the lock covers other hosts only if the mount sends `flock` to the server. With NFSv3 `nolock`, `local_lock=flock` or `local_lock=all`, CIFS `nobrl`, GFS2 or OCFS2 `localflocks`, Lustre `localflock`, BeeGFS (by default) and a FUSE filesystem without `flock` support, the lock covers only one host. On NFSv3, `flock` can block in the kernel when the lock daemon of the server does not answer, or during a grace period of the server. The 10 s wait does not limit that time. |
| Startup rejects `medium: SSD` | `ssd.capacity_bytes` or `ssd.segment_size_bytes` is 0 — the selected medium must be sized |
| A config key seems to do nothing | `extra_config` is an allow-list; unknown or wrong-mode keys are ignored with a warning. Grep the engine log for `UMBPStore:` |
| Reads keep missing after killing/relaunching a node several times | The master drops a dead client only after it has missed heartbeats for `heartbeat_ttl × max_missed_heartbeats`; until then its entry stays capacity-weighted and `random` can still pick it. Restart `umbp_master` along with every engine/worker whenever node topology (count, capacity, drives) changes |
| Resend right after a write misses instead of hitting | Write-through acks drain asynchronously; a flush/resend that lands before the SSD write actually completes evicts the key with no L3 trace. Give it a moment (scales with value size) before flushing/resending |

## Measured: L1 vs L2 vs L3

sglang HiCache, Kimi-K2.6-MXFP4, TP8, one fixed-length request per round. "Request
length" is the **prefix**; every request appends and generates exactly 1 token on
top, so the number **is** TTFT. Each tier isolated by forcing a resend to hit only
that tier, verified against `/metrics` per-tier hit counters rather than timing.
8 physical drives / 4 shards, 2 local + 6 remote across 3 standalone workers on a
second node. The engine's own SSD capacity was shrunk to 1 MB so it can never be
capacity-selected as a put target and leak reads back to its own idle disk.

| Request length | Cold recompute | L1 hit | L2 hit | L3 hit |
|---|---|---|---|---|
| 4K | ≈0.18s | ≈0.10s | ≈0.20s | ≈0.14s |
| 16K | ≈0.73s | ≈0.12s | ≈0.20s | ≈0.20s |
| 32K | ≈1.42s | ≈0.14s | ≈0.21s | ≈0.27s |
| 128K | ≈7.7s | ≈0.29s | ≈0.45s | ≈0.84s |

L1 always wins. L3 closes almost all the way to L2 at small sizes — beating it at
4K — but the gap widens with length, since an L3 hit still pays an SSD round trip.
L3 is ~1.3x faster than cold recompute at 4K and ~9x by 128K.

## Notes

- **Scope traps.** `UMBP_ROUTE_PUT_SELECT_ALGO` is read by the master.
  `UMBP_DISTRIBUTED_SSD_STAGING_USE_HUGEPAGES` is read only by the standalone
  server binary — on the SGLang path the `ssd_staging_use_hugepages` JSON key is
  the one that takes effect; setting both covers either launch mode.
  `UMBP_DRAM_USE_HUGEPAGES` does nothing on a node whose medium is SSD — that
  node registers no DRAM pool.
- `cache_remote_fetches: false` keeps remote-fetch cost honest by not re-caching
  whole-object remote reads. It does **not** cover remote *ranged* reads; those
  follow `cache_remote_range_fetches`: `none` keeps no copy, `whole_only` keeps
  only the copies whose every byte the read already brought (nothing more on the
  wire), and `whole_and_partial`, the default and the production hit-rate setup,
  also pulls the whole object again after a partial read.
- **SPDK.** `UMBP_SPDK_REACTOR_MASK` defaults to `0x1` — a single core polling
  all drives. Give it at least one core per drive (`0x3`, `0xf`, …) before
  expecting multi-drive scaling on that path. Multi-drive tiers and SPDK RAID0
  compose; a drive in the list may itself be a RAID0 bdev.
- Every setting above is also a plain field on `UMBPConfig` / `UMBPDistributedConfig`
  for callers driving the client directly, without SGLang.

Full env-var reference: [runtime-env-vars.md](https://github.com/ROCm/mori/blob/main/src/umbp/doc/runtime-env-vars.md).
