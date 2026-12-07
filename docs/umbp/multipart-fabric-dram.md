# Multipart FABRIC pools backed by DRAM

A pipeline-parallel engine can use one native L1 slot table while each stage
owns a separate GPU allocation. A logical block consists of PAGE regions from
all stages. The existing DRAM backing store writes and restores these regions
as one compatible object, including strict cross-tray FABRIC one-hop reads.

## Required configuration

Use one integrated L1/Store service per tray with a common Store master:

```bash
UMBP_L1_MEMORY_KIND=hip_fabric
UMBP_L1_PEER_SOURCE=0
UMBP_L1_DRAM_STORE=1
UMBP_L1_DRAM_WRITE=publish
UMBP_L1_DRAM_WRITE_AT_EVICTION=0
UMBP_TRANSFER_MODE=fabric_strict
UMBP_FABRIC_HOST_ENDPOINTS=1
UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES=0
UMBP_DISTRIBUTED_STAGING_BUFFER_SIZE=0
UMBP_DISTRIBUTED_CACHE_REMOTE_FETCHES=0
UMBP_DISTRIBUTED_RANGED_LOCALITY_PREFETCH=0
```

Provide the deployment's DRAM capacity, endpoints and matching FABRIC kernel
through the existing Store configuration. This is the integrated Store service,
not the standalone L1-only Python peer server. DRAM must outlive the source
model if its cache is to be restored after model shutdown.

Construct `NativeL1Memory(client, pool_id, group, part=stage, num_parts=stages)`
in each owner. Parts may attach in any order. They use the same slot count but
can have different PAGE region layouts; Open succeeds only after all parts
are attached and bound. Only the engine's scheduler authority opens the pool.
Each owner reports Commit with its own part ID. Publication waits for all
parts; observing one owner's event is insufficient.

Multipart FABRIC pools require peer sources disabled. Enabling peer sources
while multipart pools exist, or while attachment is in progress, is rejected.
This preserves the single-part restriction of HBM peer copies. A failed
registration with uncertain cleanup retains earlier owners and the failed
mapping together; it must not discard their ownership record.

Groups must identify the same model/hash/format and partition contract. PP
and DP can both use either DRAM owner but cannot directly reuse differently
partitioned objects. Stop admission, drain copies and finish all owner Commits
before Detach and allocation release. Unknown completion is not permission to
release memory; the existing pin and copy protections remain active.

## Validation

Native tests cover out-of-order Attach, all-part readiness, unequal layouts,
DRAM restoration of every part, peer-source rejection and retained mappings
after failed cleanup. GPU checks compared payload and guard bytes after source
HBM was released. MiniMax-M3.1 controls separately verified PP4 and DP4 remote
DRAM reloads after source models exited: six slots / 33,914,880 bytes per
direction, with Store counters local=0 and remote=6 and staging disabled.

The companion [ATOM #4003](https://github.com/ROCm/ATOM/pull/4003) describes the
full-model validation port and its baseline. These checks do not establish
multipart HBM sharing, PP-to-DP layout conversion, or a performance gain.
