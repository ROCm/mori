# Multipart FABRIC HBM and DRAM pools

A pipeline-parallel engine can use one native L1 slot table while each stage
owns a separate GPU allocation. A logical block consists of PAGE regions from
all stages. The existing DRAM backing store writes and restores these regions
as one compatible object, including strict cross-tray FABRIC one-hop reads.

## Required configuration

Use one integrated L1/Store service per tray with a common Store master:

```bash
UMBP_L1_MEMORY_KIND=hip_fabric
UMBP_L1_PEERS=10.0.0.11:29620        # the other tray's service; on that tray, 10.0.0.10:29620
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

`UMBP_L1_PEERS` names each peer service's gRPC address. A service that listens
on a Unix socket sets `UMBP_L1_PEER_ADDRESS=host:port` to serve its L1 control
RPCs over TCP, and its peers name that address instead.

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

For direct calls with registered GPU memory, a lost peer reply can raise
`mori.umbp.TransferCompletionUnknown`. Keep the affected buffers allocated and
registered until the peer has stopped using them. Retrying or reusing the
buffers as if the operation had missed can corrupt a concurrent transfer.

## Prefill/decode pairs: turn L1 store writes off on the decode tray

In a prefill/decode pair the prefill tray computes every prefix and hands each
request's blocks to the decode tray. On the decode tray, replace the two write
settings above with one:

```bash
UMBP_L1_DRAM_WRITE=off
```

The decode tray's L1 pools then never write to the store, whatever
`UMBP_L1_DRAM_AHEAD` and `UMBP_L1_DRAM_WRITE_AT_EVICTION` say. Its store still
takes the prefill tray's blocks that are placed on it, and its pools still
fetch from the store. The prefill tray keeps `UMBP_L1_DRAM_WRITE=publish`.
The decode tray's server logs `[L1Pool] backing store: this server's L1 pools
never write to the store ...` at startup and counts the last copies it evicts
in `dropped_unwritten_slots`.

This counter also replaces `lost_slots` for the equivalent older no-write
configuration below. Dashboards tracking dropped last copies should include
`dropped_unwritten_slots`; `lost_slots` continues to report failed required writes.

`off` preserves the store's eviction policy, including `UMBP_L1_STORE_EVICT_HELD=1`.
With local store eviction, this favors dropping a duplicate still held in L1
before a block held only by the store. A decode pool will not write that duplicate
back later, so its last L1 eviction can lose the cached prefix. Set
`UMBP_L1_STORE_EVICT_HELD=0` on the decode server to keep the store's own recency
order instead. Both settings still report store drops to L1.

Measured with MiniMax-M3.1 on 1 prefill + 1 decode tray, AgentX at 192
concurrent sessions for 900 s, steady window. The two runs with decode writes
off are independent, on two different pairs of trays; they set the equivalent
`UMBP_L1_DRAM_WRITE=ahead`, `UMBP_L1_DRAM_AHEAD=0` and
`UMBP_L1_DRAM_WRITE_AT_EVICTION=0`.

| Decode tray L1 store writes | Prefix hit rate | TTFT P90 | Throughput per GPU |
|---|---|---|---|
| on | 91.19% | 2.85 s | 163,570 tok/s |
| off, run 1 | 93.52% | 1.69 s | 171,679 tok/s |
| off, run 2 | 93.13% | 1.82 s | 171,231 tok/s |

The decode pools turn over in about a minute and the prefill pool in about 2.5
minutes, so the decode pools were making 72% of all store writes, of blocks
the prefill pool still held in the control run. Across the separate runs,
total store writes fell from 1.09M to 0.79M blocks (about 27%), and the prefill
tray lost nothing. The 72% is the control run's attribution, not a predicted
reduction: disabling decode writes also changes which blocks prefill later
writes and how often prefixes are recomputed.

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

Install matching Python, native L1, MORI-IO and kernel artifacts on both sides.
`mori.umbp_l1.require_native_l1_support` tells whether the installed extension
serves FABRIC, and a bind with identities fails unless both the extension and
the service bind by name. Do not compare `NATIVE_L1_FABRIC_VERSION` or
`NATIVE_L1_NAMED_LAYOUT_VERSION`: both are deprecated and stay at 2 and 1 only
until the last caller that reads them is gone.
FABRIC v3 preserves current main's Attach tags (part 7, count 8, kind 9)
and positional part arguments. Earlier integration snapshots used other
wire tags; rebuild matching clients and services together.
Stop admission, drain all copies, and finish owner Commits before Detach and
allocation release. A failed registration with uncertain cleanup retains the
owners; it must not discard their ownership records.

## Validation

The final runtime was rebuilt from integration `1c7691ed`, containing main
`7be264a38b8ebd6caa2fdbbd6fbcea086a40c666`. Six native suites (pool, backing
store, peer, peer RPC, page backend and peer pool), 24 Python helper tests and
both Torch/native GPU import orders passed. Formatting and Sphinx with
warnings treated as errors passed.

Dual-tray GPU checks passed HBM 1→4, 4→1 and 4→4, and DRAM 1→4 and 4→1
with source HBM already detached and freed. Each copied 36 slots across 380
named regions (191,324,160 payload bytes), with unequal part boundaries and
reversed destination region order. Payload, untouched suffix and guard bytes
matched exactly. HBM loaded zero DRAM slots; DRAM loaded 36 remote slots.
Every owner detached before release. The driver waits for asynchronous master
metadata visibility before the DRAM read.

MiniMax-M3.1 model controls with the final MORI runtime used P=PP4/TP1 and
D=DP4/EP4 with attention TP1, NVFP4 sparse KV, FP4 index, block128, DSpark K7,
CUDA/PP token graphs, and 8 GiB DRAM per tray. Four fixed five-shot GSM8K
requests all completed correctly on the source, HBM target and P/D router.
The PP target fetched 9 slots / 50,872,320 bytes from D HBM, with zero DRAM
loads. P/D diagnostics compared all 380 PAGE regions from four producer stages.
After D exited and P plus its Store restarted empty, all four PP requests
again completed correctly using remote DRAM: 9 slots / 50,872,320 bytes,
Store GET local=0 and remote=9. Their full messages matched the HBM controls.
All model/service processes exited 0, pools were empty, and GPUs returned to
approximately 179 MB VRAM each. These are bounded controls, not a full
accuracy score or performance comparison.

The companion [ATOM #4003](https://github.com/ROCm/ATOM/pull/4003) documents
its model port: deployment commit `016e42cf` on the supplied M3 branch, using
PP handoff dependencies #3513/#3656. Model execution is not of that PR's exact
source tree. Earlier full GSM8K and finite C512 results used older positional
code and do not validate this final canonical runtime.

The deployment disables the local DeviceGather kernel. Broader transfer tests
on this host report 35 passed, 4 skipped and two gather-launch failures
(`invalid kernel file`); the strict FABRIC HBM and DRAM checks above use their
separate matching kernel. Unknown GPU completion still retains ownership;
a persistent GPU fault may block a positive drain.
