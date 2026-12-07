# Multipart FABRIC HBM and DRAM pools

A pipeline-parallel engine can use one native L1 slot table while each stage
owns a separate GPU allocation. A logical block consists of PAGE regions from
all stages. The existing DRAM backing store writes and restores these regions
as one compatible object, including strict cross-tray FABRIC one-hop reads.

## Required configuration

Use one integrated L1/Store service per tray with a common Store master:

```bash
UMBP_L1_MEMORY_KIND=hip_fabric
UMBP_L1_PEER_SOURCE=1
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

With `UMBP_L1_PEER_SOURCE=1`, Fetch tries local and remote HBM before DRAM.
Set it to `0` for a DRAM-only control; it also disables serving peer HBM reads.
Each source allocation is exported separately. The destination imports handles
on each destination device, copies all parts, and reports slots only after all
copies complete. Unknown copy/cleanup completion retains source pins,
destination writers, and mappings, and quarantines the destination pool.

## Sharing different PP and DP partitions

By default, region order and part boundaries define a positional layout. Such
pools still require identical partitions. To share across PP and DP, pass
`identities=[...]` to `NativeL1Memory.bind_layout`. Each identity describes a
logical PAGE field, including its global layer, format, dimension and namespace.
All regions in a pool must be named, with unique identities across every part.
The complete sorted `(identity, unit_bytes)` schema must match the group.
Allocation offsets, part counts and region order may differ.

Named regions use the same canonical order for HBM copies and backing-store
fragments. A read scatters those fragments directly into the final destination
regions; there is no payload staging or generic tensor resharding. Missing,
duplicate, mixed named/unnamed or incompatible regions fail registration.
A named layout has a separate store namespace and cannot alias legacy objects.
The service acknowledges named layout support and peer grants echo the full
schema; older services cannot silently ignore identities.

Install matching Python, native L1, MORI-IO and kernel artifacts on both sides:
`NATIVE_L1_FABRIC_VERSION=3` and `NATIVE_L1_NAMED_LAYOUT_VERSION=1`.
FABRIC v3 preserves current main's Attach tags (part 7, count 8, kind 9)
and positional part arguments. Earlier integration snapshots used other
wire tags; rebuild matching clients and services together.
Stop admission, drain all copies, and finish owner Commits before Detach and
allocation release. A failed registration with uncertain cleanup retains the
owners; it must not discard their ownership records.

## Validation

Native tests cover out-of-order Attach, all-part readiness, unequal layouts,
DRAM restoration of every part, schema rejection and retained mappings
after failed cleanup. GPU checks compared payload and guard bytes after source
HBM was released. MiniMax-M3.1 controls separately verified PP4 and DP4 remote
DRAM reloads after source models exited: six slots / 33,914,880 bytes per
direction, with Store counters local=0 and remote=6 and staging disabled.

The companion [ATOM #4003](https://github.com/ROCm/ATOM/pull/4003) describes the
full-model validation port and its baseline. Those earlier model checks used positional groups. The new canonical tests
cover named 1-to-1, 1-to-4, 4-to-1 and 4-to-4 layouts, 380 regions, multiple
peer windows, and failure/unknown-completion handling. Model validation of
the canonical path is recorded separately; no performance gain is claimed.

Dual-tray GPU checks exercise HBM 1→4, 4→1 and 4→4, and DRAM 1→4 and
4→1 after the source HBM is released. Each check copies 36 slots across
380 named regions (191,324,160 payload bytes) with reversed destination
region order. Payload, untouched suffix slots and guard bytes match exactly;
HBM checks load zero DRAM slots, and DRAM checks load 36 remote slots. Exporters
are released only after successful Detach. Store publication to the master is
asynchronous, so the driver waits for metadata visibility before its read.

The deployment disables the local DeviceGather kernel. Broader native transfer
tests on this host report two gather-launch failures (`invalid kernel file`);
the strict FABRIC HBM and DRAM checks above use their separate matching kernel.
