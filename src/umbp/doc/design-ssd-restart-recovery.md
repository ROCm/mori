# RFC: SSD tier recovery across a process restart (P1-3)

Status: draft for discussion. This PR makes no runtime or wire change.

Roadmap: [#1095](https://github.com/ROCm/mori/issues/1095), item P1-3 "SSD tier survives a process
restart".

Baseline inspected: `e366971d5fa696870c6717d0f945666d16557ec4`. Citations use the file basename.
`config.h` is `include/umbp/common/config.h`, and `distributed/config.h` is
`include/umbp/distributed/config.h`.

## Summary

Today, a UMBP store that restarts loses its whole SSD tier, although the data is still on the drives.
This RFC proposes that the store keeps that data. This applies to both deployments, embedded and
standalone, with or without a master. The design has five parts:

1. **Opt-in.** A new `ssd.recover` setting (default 0) turns recovery on. With it off, the tier behaves
   as today.
2. **A checksum on every record.** `verify_crc` is already on by default. With recovery on, it must stay
   on: the server does not start with `verify_crc=0`. So every record on disk carries a CRC-32C.
   Recovery keeps only records with a CRC, and the tier checks each recovered record before it serves
   it.
3. **Removal across a restart is an open question.** Today a removal changes only memory, so with
   recovery a removed key comes back after a restart. A key that comes back holds correct bytes, because
   keys never change and its first read checks its CRC. The RFC asks reviewers whether removals need
   special handling (see Removal across a restart).
4. **A complete pool before the first request.** The server makes every recovered key visible before it
   accepts connections. With a master, it also registers and sends the recovered keys to the master
   first.
5. **Safe peers.** In master mode, each server process has a random *start id*. Peers use it to detect a
   restarted node and to reject calls from before the restart.

The sections below explain each part, why we chose it, and what we rejected.

## Terms

| Term | Meaning |
|---|---|
| Segment | A file `segment_<id>.log` on one drive (`segment_format.cpp:101`). The tier appends records to it. The default size is 4 GiB (`config.h:115`). |
| Record | One stored key: a *prefix* block (header, key, padding), then the value and padding. Both parts are 4 KiB aligned (`segment_format.h:70-76`). |
| Header | The first 32 bytes of a record: magic, version, flags, key length, value size, CRC-32C and generation (`segment_format.h:58-68`). Only the file SSD tier writes it. |
| Record version | The format version in each header. It is 3 today (`kRecordVersion`, `segment_format.h:40`). The scanner drops records of any other version. |
| Committed bit | The header flag `kFlagCommitted`. The scanner indexes only records that have it (`segment_scanner.cpp:125-128`). |
| No-CRC flag | The header flag `kFlagNoCrc`. The writer sets it when it did not compute a CRC (`segment_format.h:41-45`). |
| CRC-32C | A 32-bit checksum over the key and the value, stored in the header. |
| In-place record | A record that the tier reserves, that a file engine fills, and that the tier then commits. Tier migration makes them (`tier_transition.cpp:119-132`). |
| Decommit | A possible new operation (option B in Removal across a restart). It rewrites a record's prefix block with the committed bit cleared, so that no later scan indexes the record. |
| Unverified key | A recovered key whose CRC the tier has not yet checked in this process. |
| Adopt | A new operation. It makes a recovered key visible to lookups, reads and eviction. |
| Start id | A new random 64-bit value that each server process chooses at startup. |
| Manifest | A new small file in each drive directory. It describes the store that owns the directory. |

## Background: the SSD tier today

**Deployments.** UMBP runs the store in one of two places. `CreateUMBPClient` picks the client from the
config (`umbp_client_factory.cpp:209-217`):

| Deployment | Where the store runs | What a restart means |
|---|---|---|
| Embedded | Inside each vLLM or SGLang worker, as a `DistributedClient` | The worker process restarts |
| Standalone | In a separate `umbp_standalone_server` process. Workers reach it through `StandaloneProcessClient` over gRPC | The server process restarts |

Each deployment runs with or without a master (`umbp_master`). In all four cases, the store is a
`DistributedClient`. It builds a `PoolClient` (`distributed_client.cpp:112`), which initializes the SSD
backend (`pool_client.cpp:966`). So the SSD tier code, and the startup discard below, are the same in
every deployment. One change covers all four.

**The tier.** The file SSD tier keeps one directory per drive. Each directory holds segment files. The
writer appends records to the active segment. Three in-memory layers find a key:

- Each drive's `SSDTier` holds a `segment::Index` (`ssd_tier.h:224`). Its map `key_meta_` gives each key
  a `KeyMeta`: segment, value offset, size, CRC and generation (`segment_index.h:177`,
  `segment_types.h:33`).
- `ShardedSsdTier` maps each key to its drive in `key_shard_` (`sharded_ssd_tier.h:154`).
- `PeerSsdManager` keeps the keys this server owns in `owned_`, and their eviction order in `lru_`
  (`peer_ssd_manager.h:267-268`). Requests go through these maps.

At startup, two things happen in order:

1. `SSDTier` scans every segment header and rebuilds the index (`ssd_tier.cpp:137-155`, `:189-227`).
   [#775] kept this rescan on purpose, so that a restart can keep the data later.
2. `SsdBackend::Init` then calls `PeerSsdManager::DiscardLeftoverOnStartup`, which unlinks every segment
   (`ssd_backend.cpp:149` → `peer_ssd_manager.cpp:421-434`).

So the server does the work of a rebuild and then throws it away.
[#540](https://github.com/ROCm/mori/issues/540) removed the option to skip the discard, because there
was "no rebuild path yet". The result is that every restart starts cold. A pool of terabytes goes empty,
and the workers recompute every prefix.

This RFC is item P1-3 of roadmap [#1095](https://github.com/ROCm/mori/issues/1095#p1).

## Problem: why we cannot simply keep the index

If startup only skipped the discard, the server could serve wrong data or bring back removed keys. There
are four reasons.

1. **A committed header does not prove a complete value.** The writer puts the header, with the
   committed bit already set, in the same buffer as the value (`segment_writer.cpp:40`). The I/O driver
   then writes the buffer as separate 1 MiB kernel requests (`io_uring_storage_io_driver.cpp:153-176`),
   or with a `pwrite` loop (`posix_storage_io_driver.cpp:41-50`). These parts can finish in any order.
   So after a crash, a record can have a valid header in front of a torn value. The scan reads only
   headers and checks no CRC (`segment_scanner.cpp:125-140`). It would index the torn record as good.
2. **Some records carry no CRC.** In-place records never carry one, whatever `verify_crc` says
   (`ssd_tier.cpp:1416`). Deployments that follow the pure-SSD guide set `verify_crc=0`
   (`pure-ssd-mode.md:44`), so their records carry none either. Without a CRC, nothing can prove that
   the bytes are complete.
3. **Some reads never check a CRC.** File-descriptor reads for the GDS and file engines, and partial
   reads, do not check it (`ssd_tier.cpp:1310-1331`, `ssd_tier.h:88-92`). A torn record would reach the
   GPU through these paths without any check.
4. **Removed keys come back.** `Evict` changes only memory and writes nothing to disk
   (`ssd_tier.cpp:1171-1185`). The record stays committed on disk, so the next scan indexes it again.

Two smaller gaps also matter once data survives a restart. Nothing stops two server processes from
opening the same directory. And nothing records which store a directory belongs to, so a directory moved
from another deployment would look like valid data.

A wrong KV block does not crash anything. The model attends to garbage and produces wrong tokens. So the
design must never serve a wrong byte, even if that means it recovers fewer keys.

## Goals and non-goals

Goals:

1. **Never serve a wrong byte.** A torn, partly flushed, stale or foreign record becomes a miss.
2. **Keep everything after a clean shutdown,** and keep every complete record after a crash.
3. **A key that comes back after a restart holds correct bytes.** Whether a removed key may come back is
   an open question (see Removal across a restart).
4. **No change when off.** With `ssd.recover=0`, only the lock and a faster discard change.
5. **Work in every deployment:** embedded and standalone, with or without a master. Need no change to
   the master.

Non-goals:

- **Restart speed.** A restart already takes the server down. We measure recovery time, but we do not
  optimize it in this RFC.
- **Other tiers and modes:** DRAM and HBM, and worker reconnect after a server-only restart
  ([#941](https://github.com/ROCm/mori/issues/941), [§8][s8] item 1).
- **Filesystems that expose stale blocks after a power cut,** such as ext4 with `data=writeback`.
- **SPDK.** Nothing on the device describes a record: `SpdkSsdTier` writes bare values and keeps the
  index only in memory (`spdk_ssd_tier.cpp:461-464`). Recovery there needs a different design.

## Design overview

With `ssd.recover=1`, a server start runs these steps:

1. **Lock** each drive directory, so that no second process uses it.
2. **Check the manifest** of each drive. If it does not match this store, discard that store's data.
3. **Scan the headers** of every segment. Index each committed record that has a CRC, and mark it
   *unverified*. Skip every record without a CRC.
4. **Adopt** every recovered key, so that lookups and reads can find it.
5. **With a master:** register, and send the recovered keys to the master.
6. **Listen** for requests.

While it serves, the server works as today, with three changes:

- Every write carries a CRC, in-place writes included.
- The first read of an unverified key checks its CRC and takes the slow, checked path.
- With option B of Removal across a restart, a removal also decommits the record on disk.

A clean shutdown stops new writes, waits for transfers in flight, flushes the segments and releases the
lock. So a clean restart loses nothing.

## Changes by component

This table shows which parts of UMBP change, and roughly how. The sections after it explain why. Line
numbers point at today's code.

| Component | Where | Change |
|---|---|---|
| Config | `config.h` (`UMBPSsdConfig`, env reading at `:796`), `policy_config.cpp:632` | Add `recover` and `store_id`, with env vars `UMBP_SSD_RECOVER` and `UMBP_SSD_STORE_ID`. Policy files carry them like the other SSD fields |
| Config check | `UMBPConfig::Validate`, `config.h:655` | Reject `ssd.recover=1` with `verify_crc=0`, with an error that names both |
| Drive open | `SSDTier` open path, `ssd_tier.cpp:161-187` | Take the directory lock before the O_DIRECT probe. Read or write the manifest |
| Startup scan | `SSDTier` constructor, `ssd_tier.cpp:137-155`, `:189-227` · `segment_scanner.cpp:88-142` | With recovery on: skip records without a CRC, keep I/O errors apart from bad data, and open a fresh active segment. With recovery off: unlink the segments without a scan |
| Index entry | `KeyMeta`, `segment_types.h:33` | Add one *unverified* flag per entry. A passing CRC check clears it |
| Read path | `ssd_tier.cpp:652-657`, `LocateRecord` at `:1307-1309`, ranged reads in `ssd_backend.cpp:98` | Return ok, I/O error or corrupt. For an unverified key, `LocateRecord` returns nothing and a ranged read becomes one whole read |
| In-place commit | `CommitRequest` in `medium_backend.h:153-156` · executor in `tier_transition.cpp:119-132` · `ssd_tier.cpp:1416` | The executor computes the CRC over key and host source. The commit stores it in the header instead of setting the no-CRC flag |
| Removal (option B only) | `Evict` at `ssd_tier.cpp:1171-1185` · `TierBackend` · `BatchRemove` at `pool_client.cpp:5722` | `Evict` queues a decommit. A per-drive thread writes decommits in batches. Add `TierBackend::Remove(keys)` = `Evict` + decommits + `fdatasync`, and use it in `BatchRemove` |
| Segment format | `segment_format.h`, `segment_scanner.cpp:52-53` | No record change. With option B, add the decommit write (the prefix block with the committed bit cleared). The scanner already ignores files that are not segments |
| Startup discard and adoption | `SsdBackend::Init`, `ssd_backend.cpp:149` · `PeerSsdManager`, `peer_ssd_manager.cpp:421-434` | With recovery on, call a new `Adopt` that fills `key_shard_`, `owned_` and `lru_`. With recovery off, discard without a scan |
| Drive opening | `ssd_backend_factory.cpp:99-105` | Open the drives in parallel |
| Clean shutdown | `SsdBackend` shutdown, `pending_ttl` at `ssd_backend.h:77` | Stop writes, wait for in-place transfers, abort the rest, then `fdatasync` and unlock |
| Registration (master) | `pool_client.cpp:1172-1176` | With recovery on, retry registration until the master accepts the node |
| Republish (master) | `MasterClient` full sync, `master_client.cpp:230`, `:691-711` | The first full sync leaves out recovered keys. A queue then sends them as ADD events in batches. `Start` waits for the last acknowledgement |
| Start id (master) | peer proto (`GetPeerInfo`, slot and read calls) · `peer_service.cpp` · `pool_client.cpp:5880-5892` | Add an optional `start_id` field. The owner checks it on slot and read calls. A peer reloads its cached state when the id changes |
| Embedded mode | No extra code. The same `PoolClient` path runs (`distributed_client.cpp:112`) · connector docs | Document one directory per worker, and shutting down the UMBP client on worker exit |
| Metrics and docs | `component_metrics.h:41-47` · `pure-ssd-mode.md`, `runtime-env-vars.md` | Add the recovery metrics. Document the new settings and the `verify_crc` rule |

The master, the metadata stores and the record format do not change.

## Assumptions

The design relies on these facts about the current code:

- **Keys are immutable.** The tier never rewrites an owned key (`peer_ssd_manager.cpp:190-197`). vLLM's
  default key namespace hashes the model, layout and parallelism (`umbp/data.py`). So any complete,
  committed copy of a key holds the right value. This is why a key that comes back after a power cut is
  valid, and why old master rows are safe. Upsert (roadmap P3-1) would break this assumption, so it
  needs its own change to recovery.
- **Records describe themselves.** The v3 header holds the key length, value size, CRC and a per-drive
  generation (`segment_format.h:58-68`). So a scan can rebuild the index from the drive alone.

It also relies on four write-path properties. If one of them fails, a record could change after the
writer computed its CRC, and recovery could keep wrong bytes:

1. A record's bytes land only in the range that the tier reserved for it. Nothing reuses that range
   until its writer finishes.
2. When a write call returns, with success or an error, none of its I/O is still in flight.
3. The driver reports an I/O error to the caller. It never retries it silently into a later batch.
4. `fdatasync` flushes the drive's volatile write cache. Only durability needs this, not correctness:
   without it, a power cut loses more records, but the CRC still rejects every torn one.

## Trust model: a CRC on every record

**Rule.** Recovery keeps a record only if the record has a CRC. The tier serves a recovered record only
after the CRC over its key and value passes.

**Why a CRC.** A CRC checks the bytes themselves, at the moment of use. It catches every way that a
record can be incomplete or damaged. Examples are a crash during the write, parts that finished out of
order, a power cut that lost the drive cache, and media corruption. It does not depend on the order of
writes or on what the drive did during a power cut. The format already has the field, and the reader
already knows how to check it. The remaining risk is a torn record that matches its CRC by chance, about
1 in 2^32. Whole-object reads today accept the same risk.

**`verify_crc` must stay on.** `verify_crc` is on by default (`config.h:146`), and with it on, the
writer computes the CRC on every write (`ssd_tier.cpp:103`, `segment_writer.cpp:34-40`). So recovery
needs no new switch. It only forbids turning `verify_crc` off. With `ssd.recover=1` and `verify_crc=0`,
config validation fails and the server does not start (`UMBPConfig::Validate`, `config.h:655`). The
error message names both settings, and says to remove `verify_crc=0`.

**CRC for in-place records.** Today these records never carry a CRC (`ssd_tier.cpp:1416`). Only
`PosixEngine` writes a file, and it writes from host memory (`posix_engine.cpp:173-175`). `GdsEngine`
only reads (`gds_engine.cpp:125-129`). So the executor can compute the CRC over the key and the host
source, and pass it in `CommitRequest` (`medium_backend.h:153-156`). A future writer that copies from
device memory must supply its own CRC.

- *Why this matters.* Demotions from DRAM to SSD are in-place writes. Without this change, a pool fed
  mostly by demotions would recover almost nothing.

**Records without a CRC.** Recovery skips them: records written with recovery off, written by an older
binary, or legacy in-place records. Each restart skips them again, until eviction or segment cleanup
reclaims their space.

## First read of a recovered key

**The scan and the first read work together.** The startup scan reads only the first 4 KiB block of each
record, which holds the header and the key (`segment_scanner.cpp:103-106`). It uses `value_size` to skip
over the value (`:140`). It copies the CRC from the header into the index entry (`:131-139`). So the
index knows where each value is and which CRC the value must have. But the scan never reads the value,
so it cannot know whether the bytes on disk match that CRC. That is what *unverified* means. The first
read of the key reads the whole value, computes its CRC and compares it with the index entry. The scan
keeps startup fast, and the first read keeps the data safe.

**Rule.** A recovered key starts *unverified*. Only a whole-object read can serve it. That read checks
the CRC, because `verify_crc=1`. After the check passes, the key reads as on main.

The fast paths never check a CRC, so they must not serve an unverified key:

- `LocateRecord` returns nothing for it (`ssd_tier.cpp:1307-1309`). So the GDS and file engines stage
  the read through host memory instead (`ssd_backend.cpp:707`, `:917`).
- A ranged read (extent staging, `ssd_backend.cpp:98`) becomes one whole read. Concurrent readers of the
  same key share that one read.

**Why check on the first read, not in a full scan at startup.**

- A full check must read every value in the pool, not only the headers. That is far more I/O, and it
  grows with the pool.
- Before listening, a full check would make workers wait longer than their connect timeout (see
  Adoption).
- In the background, it would take drive bandwidth from serving.
- A first-read check adds CPU only, because the read already brings the value into memory.
- Cold keys often get evicted before anyone reads them. Those keys never cost a check.

The price is that the first read of a recovered key cannot use the GDS, file-ref or ranged fast paths.
Later reads can.

- *Not proposed:* a low-priority scrubber that checks unverified keys while the drives are idle. We can
  add it if the first-read cost shows up in measurements.

**Read and scan errors become three-way.** Today a read returns `false` both for an I/O error and for
bad data (`ssd_tier.cpp:652-657`). The design separates them:

- **ok:** serve the value.
- **I/O error:** fail this read and change nothing. A transient error must not destroy a good record.
- **corrupt:** the CRC failed. The tier drops the key, and the read misses. The worker recomputes the
  value, as for a key that recovery did not keep. With option B, the tier also decommits the record, if
  the index still names the same segment, offset and generation.

## Removal across a restart (open question)

**The question.** Today a removal changes only memory. `SSDTier::Evict` drops the key from the index and
writes nothing to disk. It unlinks a segment only when the segment has no live record left
(`ssd_tier.cpp:1171-1185`). With recovery, the next scan finds every committed record in a segment that
survives. So a removed key comes back after a restart. Should the tier make removals last across a
restart, or let removed keys come back?

**Who removes keys.** Every removal reaches `SSDTier::Evict` through `SsdBackend::Evict`:

- Watermark eviction frees the coldest keys when the tier is full.
- In master mode, the master's `EvictKey` frees the keys that the master chose.
- `BatchRemove` ([#1039](https://github.com/ROCm/mori/pull/1039), `pool_client.cpp:5722`) lets a client
  drop objects that it will not read again. The upstream vLLM connector does not call it today.

`Clear` unlinks every segment, so it needs neither option.

**Why a key that comes back is safe.** Two parts of this design already cover it:

- Keys are immutable (see Assumptions). So a key that comes back holds the same value as before.
- Recovery marks every key unverified, and the first read checks its CRC (see First read of a recovered
  key). So a torn or corrupt record becomes a miss, as for any other recovered key.

So neither option can serve a wrong byte. The choice is about capacity, repeated work and what
`BatchRemove` promises.

**Option A: let removed keys come back (proposed).**

- The write path does not change. Segments stay strictly append-only.
- Only keys in surviving segments come back. Eviction deletes whole segments where it can ([#775]), and
  those keys stay gone.
- A pool that comes back above its high watermark evicts down to its low watermark when serving starts.
- A `BatchRemove` does not last across a restart. The docs say so. The keys come back cold, so eviction
  frees them first.
- A record that failed its CRC comes back after each restart. Each restart costs one more read and one
  more miss, until eviction deletes its segment.
- For a key on two drives, adoption keeps one copy and drops the other from the index. The other copy
  comes back at the next restart, and adoption drops it again.

**Option B: decommit on removal.**

- When a key leaves a segment that survives, the tier decommits the record. It rewrites the record's
  prefix block with the committed bit cleared. No later scan indexes the record
  (`segment_scanner.cpp:125-128`).
- A thread per drive writes decommits in batches, with no flush. A new `TierBackend::Remove(keys)` is
  `Evict`, plus the decommits, plus one `fdatasync`. `BatchRemove` uses it, so an explicit removal lasts
  across a power cut.
- The tier also decommits a corrupt record and a duplicate copy, so they do not come back.
- A power cut can lose a decommit of an eviction that the drive did not store. The key then comes back,
  as in option A.
- Cost: one 4 KiB write per key that leaves a surviving segment, a new thread per drive, and more crash
  sites to test. Segments stop being strictly append-only.
- *Not proposed for option B: a delete log.* A separate log could list removed keys, and recovery could
  skip them. But the log grows without bound, unless it gets its own compaction. Its entries must name a
  drive, which breaks when the drive list changes. A decommit lives in the record itself, so it moves
  with the drive and needs no cleanup.

**Why we propose option A.** It needs no new code. It relies only on parts that the design has already:
immutable keys and the first-read check. Option B adds a write path to prevent a cost that is only
capacity and repeated work. We would choose option B if a caller needs removals to last, for example to
free space for good or to delete data on request. Reviewers who know such a caller, please say so.

## Drive identity: lock and manifest

**Lock.** Every read-write open of a drive directory takes `flock(LOCK_EX|LOCK_NB)` on
`<dir>/umbp_ssd.lock` before the O_DIRECT probe (`ssd_tier.cpp:161-187`). This applies with recovery on
or off. The open waits up to 10 s for a previous process that is still closing.

- *Why.* Two processes that scan and write the same segments would corrupt each other. Today nothing
  stops a second server on the same directory. With recovery, the data lives across processes, so this
  becomes important.

**Manifest.** `<dir>/umbp_ssd.manifest` is key=value text with its own CRC. It holds:

- `manifest_version`
- `layout`, the SSD layout mode
- `store_id`, which the operator chooses with `ssd.store_id`
- this drive's random `drive_uuid`, and the uuids of all the store's drives

The tier writes the manifest only into an empty directory or after a discard. It writes a temp file,
runs fsync, renames the file, and runs fsync on the directory. A crash at any point leaves either no
manifest or a complete one.

- *Why.* The manifest answers one question at startup: does this directory belong to this store, in this
  layout? A directory moved from another deployment, a drive from another server, or a layout change all
  fail the check. The server then discards that data instead of serving it.
- *Why uuids.* The tier matches drives by uuid, not by their position in the drive list. So an operator
  can reorder the list, and recovery still works.

**No per-start state.** The tier never changes a manifest after it writes it. It holds no clean-shutdown
flag, boot id or sequence number, and segments have no trailer.

- *Why.* The CRC rule already makes every torn, partly flushed or stale record a miss, after any kind of
  crash. A clean-shutdown flag would only repeat what the CRC already checks. It would also add one more
  file write that must stay correct on every start and stop.

## Recovery at startup

With `ssd.recover=0`, startup unlinks the `segment_*.log` files without scanning them. Today it scans
them first and then discards them, so this change also makes the startup faster.

With `ssd.recover=1`, each drive runs these steps. The drives run in parallel. Today they open one after
another (`ssd_backend_factory.cpp:99-105`).

1. **Manifest check.** A manifest fails if it is missing beside existing segments, corrupt, or of an
   unknown version. It also fails if its `layout`, `store_id` or drive set differs from this store. If
   any drive fails, the server discards every drive and counts the reason. A partial store would recover
   some keys of a store whose other drives are wrong, so the design treats the store as one unit.
2. **Header scan.** The scan reads segments in id order, with one read in flight per segment. It checks
   that `key_len`, `value_size` and the record end stay inside the file. An I/O error is not bad data.
   After an I/O error, the segment stays untouched and unindexed until the next start, so a transient
   error does not destroy it.
3. **Index.** The tier indexes each committed record that has a CRC, and marks it unverified. Where a
   key appears more than once on a drive, the highest generation wins, as today. The tier skips records
   without a CRC. It truncates a segment tail that ends in bad data, and it deletes segments with no
   live record. Last, it opens a fresh active segment, so new writes never append to a recovered segment
   (a scan leaves `active_segment_id_` at 0, `segment_index.cpp:210`).

## Adoption: every key visible before the first request

**What.** The scan rebuilds each drive's index inside `SSDTier`. But the layer that serves requests
keeps its own maps: `key_shard_` (which drive holds a key), `owned_` (which keys this server has) and
`lru_` (the eviction order). Lookups, reads and eviction all go through these maps
(`peer_ssd_manager.cpp:115-118`, `:440-460`, `:377`). Adoption inserts each recovered key into them.

**When.** Adoption runs inside `SsdBackend::Init`, after the scans. A standalone server builds its
backend in its constructor (`standalone_server.cpp:2280`) and starts to listen later, in `Start`
(`:670-679`). An embedded store builds its backend while the worker creates its UMBP client, before the
worker can call it. So in both deployments, no request can arrive during adoption, and the first request
sees every recovered key.

**Details.**

- Adoption goes newest segment first, and puts keys at the cold end of `lru_`. Tier capacity already
  counts every recovered byte (`segment_index.h:105-106`), so admission is right from the start.
- If a key is on two drives, adoption keeps the first copy and drops the other from the index. Either
  copy is valid, because keys are immutable. With option B, adoption also decommits the other copy.
- Eviction starts when serving starts, as on main. A pool recovered above its high watermark evicts down
  to its low watermark.

**Why not adopt in the background.** The server could listen right after the scan and adopt keys while
it serves. That starts serving sooner, but every key not yet adopted misses. Those misses fall right
after the restart, which is the window that recovery exists to serve. Background adoption also needs
rules for a put that races adoption, for eviction during adoption, and for `Clear` and shutdown while it
runs.

**The limit.** In standalone mode, each worker waits at most `startup_timeout_ms` (30 s by default) for
the server when it connects (`config.h:540`, `standalone_process_client.cpp:349`). Startup reads only
headers, so we expect it to fit. If millions of keys come near the limit, adopt each drive in parallel.
In embedded mode there is no connect wait. Adoption only makes the worker's own startup longer.

## Clean shutdown

On SIGTERM, the tier runs these steps:

1. Stop admitting writes.
2. Wait up to `pending_ttl` (30 s, `ssd_backend.h:77`) for in-place transfers to finish.
3. Abort the transfers that remain. Their records stay uncommitted, so no scan indexes them.
4. Run `fdatasync` on the segments that this process wrote, and release the lock.

After these steps, every committed record is on stable storage. So a clean restart recovers every key.

In embedded mode, these steps run when the worker shuts down its UMBP client. A worker that exits
without that shutdown is a crash for the tier, and the CRC rule covers it.

## Embedded mode

The design applies to an embedded store without change, because the store is the same code (see
Background). Three points differ:

- **One directory per worker.** Each embedded worker has its own store, so each needs its own drive
  directories. The lock makes a second worker on the same directory fail at startup. Today such a setup
  is already wrong: each worker's startup discard unlinks the segments of the other. After a restart,
  each worker must open the directories it used before. A worker that opens another worker's directory
  still reads no wrong bytes. vLLM puts the worker's ranks in each key (`RankTopology.local_namespace`,
  vLLM `umbp/data.py`). It shares a key across TP ranks only for groups whose bytes are identical on
  every rank (`tp_replicated_group_ids`).
- **No connect wait.** The store starts inside the worker, so `startup_timeout_ms` does not apply.
  Recovery and adoption make the worker's startup longer, next to model loading.
- **Shutdown.** A clean shutdown needs the worker to shut down its UMBP client. If the engine kills its
  workers, the tier sees a crash. It then loses only the records in flight.

With a master, an embedded worker is a node of the cluster, so the Master mode section applies to it as
to a standalone server.


## Master mode

With a master, a server process has more state outside itself. The master holds rows that say which node
has which key. Peers hold cached connections to the node. The design handles each part. The master needs
no change: the design uses its existing registration, full-sync and delta paths.

**Order of startup.** `PoolClient` initializes its backends before it registers with the master
(`pool_client.cpp:966`, `:1172`). So recovery and adoption finish before the master knows about the
node.

**Registration after a crash.**

- The master rejects a registration for a node id whose row is still alive
  (`in_memory_master_metadata_store.cpp:274-282`). The row goes stale after `heartbeat_ttl` ×
  `max_missed_heartbeats`, 30 s by default (`master_server.cpp:287`, `distributed/config.h:65-67`).
- Today a failed registration stops the node (`pool_client.cpp:1173-1176`). With recovery on, the node
  retries until the master accepts it.
- A clean shutdown unregisters the node (`pool_client.cpp:1270`), so a clean restart registers at once.
- *Why wait, and not take over the row.* The master cannot tell a restarted process from a second live
  process that uses the same node id. A stale row is the safe proof that the old process is gone.

**Republish the recovered keys.**

- Registration starts with a full sync (`master_client.cpp:230`). A full sync replaces every location
  that the master holds for the node (`master_server.cpp:364-368`). So rows from the previous process
  disappear.
- One message holds at most 64 MiB by default (`grpc_limits.h:64`). A node with millions of recovered
  keys would exceed that in one full sync. So the first full sync carries only keys written since
  startup.
- Then the node sends the recovered keys as ordinary ADD events, in batches below the limit, newest
  first.
- The server listens only after the master acknowledges the last batch. So remote readers see the whole
  recovered pool from the first request, for the same reason as adoption.
- After that, the node is the same as a node that filled its tier in this run.

**Stale state at peers: the start id.**

- A peer caches a node's connection, engine descriptor and buffer descriptors by node id. It loads them
  once and never again (`pool_client.cpp:5815-5828`, `:5880-5892`). After a restart, the cache describes
  the old process.
- Slot ids restart at 1 in each process (`page_backend.cpp:490`, `ssd_backend.cpp:445`). So a call from
  before the restart can name a slot that the new process uses for something else.
- The design adds a *start id*, a random 64-bit value per process:
  - Every peer response carries the owner's start id. A peer that sees a new start id for a node drops
    its cached state for that node and loads it again.
  - Slot and read calls carry the start id that the caller knows: `AllocateSlot`, `CommitSlot`,
    `AbortSlot`, `ResolveKey`, `ValidateReads` and their batch forms. The owner rejects a call with a
    different start id. The call fails and changes nothing, and the peer retries after it reloads.
- *Why random.* A random id needs no state on disk. Two processes pick the same id with a chance of
  about 1 in 2^64.

**Old master rows are safe.** A master location holds only the key, the tier and the size
(`umbp.proto:117-127`). It holds no offset or slot. Keys are immutable. So a row from before the restart
points at valid bytes, or at a key that the node no longer has. The node answers the second case as a
miss. It never leads to wrong bytes.

**Removal.** The node still evicts its own keys. The master only proposes candidates
(`GetEvictionCandidates`, `umbp.proto:401`). A peer's `EvictKey` uses the same tier `Evict`. So both
options of Removal across a restart work in master mode as in standalone mode.

**Startup time.** In master mode, startup also includes the registration wait and the republish. After a
crash, the registration wait alone can reach 30 s. So with a master, set the workers'
`startup_timeout_ms` above the master's stale window plus the recovery time.

## What happens in each failure

| Event | What the restart keeps | Why no wrong byte reaches a reader |
|---|---|---|
| Clean shutdown (SIGTERM) | Every key | The server flushes every committed record before it releases the lock |
| SIGKILL or OOM kill, idle | Every key | Completed writes are in the page cache or on the drive |
| SIGKILL during a write | Every key except the records in flight | A torn record fails its CRC on first read, or has no committed bit |
| Power cut | Every record that reached stable storage | Unflushed or torn records fail their CRC. A removed key that comes back holds correct bytes |
| A flipped byte on the media | Every other key | The CRC fails on first read. The tier drops the key and misses |
| I/O error during the scan | Every key outside that segment | The segment stays untouched until the next start |
| Directory from another store, or a changed drive set | Nothing | The manifest check fails, and the server discards |
| Restart in master mode | As above | The start id rejects old peer calls. Old master rows name valid keys or misses |
| Embedded worker restart | As above, for that worker's store | The same rules apply. Keys carry the worker's ranks, so another worker's directory gives no wrong bytes |

## Recovery time and cost

A restart already takes the server down, and today every restart starts cold. So recovery time and cost
matter only if they are extreme. The first implementation measures and reports these:

- time to listen, split into scan, index build, adoption, registration and republish
- keys and bytes recovered, and keys discarded per reason
- latency of the first read of an unverified key, against a read of a checked key
- put and get throughput, latency and CPU with `verify_crc=1`, against `verify_crc=0`
- with option B, the bytes and latency that decommits add
- peak memory during recovery
- the hit rate in the first window after a restart, against a cold start

The one hard limit is the workers' `startup_timeout_ms` (see Adoption and Master mode).

## Compatibility and rollout

- **Opt-in.** `ssd.recover` (`UMBP_SSD_RECOVER`, default 0) and `ssd.store_id` (`UMBP_SSD_STORE_ID`) are
  `UMBPSsdConfig` fields. The config loader reads them next to `UMBP_SSD_VERIFY_CRC` (`config.h:796`),
  so programmatic and policy configs carry them (`policy_config.cpp:632`).
- **The pure-SSD guide** recommends `verify_crc=0` (`pure-ssd-mode.md:44`). It gets a note: with
  recovery on, keep the default `verify_crc=1`.
- **Format.** `record_version` stays 3. The scanner ignores the new lock and manifest files
  (`segment_scanner.cpp:52-53`). An older binary discards everything, as today. Records that an older
  binary wrote survive recovery only if they carry a CRC.
- **Wire.** The peer protocol gains an optional start id. An older peer ignores it and keeps today's
  behavior. A new owner accepts a call without a start id, so mixed versions work during an upgrade.
  Full protection needs every peer on the new version.
- **Metrics** reuse the generic names (`component_metrics.h:41-47`). States: `recovered_keys`,
  `recovery_seconds`, `unverified_keys`. Events: `recovery_io_error`, `recovery_discard_<reason>`,
  `crc_fail`.

## Implementation plan

The implementation has five items. Each item becomes one PR. This table tracks them: the PR column
links to each PR when it is open.

| # | Item | What it changes | PR |
|---|---|---|---|
| 1 | CRC fixes in the SSD tier | **Change:** A read that finds a CRC mismatch drops the key from the SSD tier, the sharded key map and the peer SSD manager. In master mode, the node also sends REMOVE SSD to the master. An I/O error does not drop the key. An in-place record from host memory gets a CRC-32C at commit, and reads check it. A second reservation of a key that the tier holds fails. An auto-started standalone server gets the `verify_crc` value of its client. **Why recovery needs it:** Recovery keeps only the records that have a CRC, and it checks each CRC on the first read. Without this item, in-place records have no CRC, and recovery must skip them. A record that fails its check must leave the index and the master. Otherwise each later read of it fails again. Recovery refuses `verify_crc=0`, so the server must use the value that the client sets. | [#1216](https://github.com/ROCm/mori/pull/1216) |
| 2 | Lock each SSD directory | **Change:** Each drive directory gets a lock file, `umbp_ssd.lock`. The store holds a `flock` on it while it runs. A second store on a held directory waits 10 s, and then it fails to start. Without recovery, startup deletes the old segment files and does not read them first. **Why recovery needs it:** Recovery reads the files that the last run of the same store left. No other store may write to these files or delete them. On main, two stores on one directory delete the segment files of each other at startup. | [#1217](https://github.com/ROCm/mori/pull/1217) |
| 3 | Keep the SSD tier across a restart | **Change:** A new switch, `ssd.recover` (`UMBP_SSD_RECOVER`), is off by default. With the switch on, each drive gets a manifest file that names the store (`ssd.store_id`). If one manifest check fails, startup discards the data of all drives. Startup reads the segments in large blocks and in parallel. It adds each committed record that has a CRC to the index before the server accepts requests. The first read of a recovered key checks its CRC. A clean shutdown syncs the written segments. Startup refuses `recover=1` with `verify_crc=0`, with a backend other than the file tier, and with a master until item 5 merges. **Why recovery needs it:** This item is the recovery itself. It uses the CRC checks of item 1 and the directory lock of item 2. | Not opened |
| 4 | Reach a restarted peer | **Change:** Each peer process gets a start id when it starts. A caller sends the start id that it knows in the gRPC metadata of its calls. A restarted peer refuses a call with an old start id. The caller then loads the peer descriptors again and sends the read or the put once more. The peer proto gets one new field. **Why recovery needs it:** Only master mode needs it. A recovered peer starts again with its keys, at the same address and node id. But its memory keys and buffer descriptors are new. Other nodes keep the old descriptors, so their reads and puts to the peer fail. The master shows the recovered keys again, so the readers try them again and again. In a test without this item, a reader completed 0 prompts in 900 s. This item also fixes main: today every put to a restarted peer fails. | Not opened |
| 5 | `ssd.recover` in master mode | **Change:** A restarted node tries its registration again every 1 s until the master removes the old row of the node. It tries for up to 5 min. Then the node sends its recovered keys to the master in batches. `Init` returns when the master has all the keys, or after 5 min. Other nodes can read from the peer before `Init` returns. This item removes the master-mode refusal of item 3. **Why recovery needs it:** In master mode, readers find each key through the master. After the restart, the master has no entries for the recovered keys. Without this item, no other node asks the restarted node for them. | Not opened |

Order:

- Items 1 and 2 do not depend on each other.
- Item 3 needs items 1 and 2. Item 4 needs [#1157](https://github.com/ROCm/mori/pull/1157). Item 5
  needs items 3 and 4.
- Item 3 works without a master. Item 4 matters only for master mode, so it does not block item 3.
- A restart of the server alone, while the workers stay up, also needs
  [#941](https://github.com/ROCm/mori/pull/941).

## Validation and acceptance

A case passes only with its expected outcome and 0 wrong bytes on every read path. Each case runs on 1
and 2 drives, with `strict` and `relaxed` durability, and with direct and buffered I/O. A companion test
plan lands with the first implementation PR. It lists the crash sites, damage cases, scale runs and
end-to-end runs.

| Case | Expected |
|---|---|
| SIGTERM during writes and migrations. SIGKILL when idle | Key set = pre-stop dump, 0 drops |
| SIGKILL mid-write. Power cut replayed to each flush point | Every dumped key recovered with the right bytes, or missing. Only torn or unflushed records missing |
| Flipped value byte, then a second restart | The key misses both times. Nothing else changes |
| Records without a CRC | Dropped at recovery. With recovery on, every new record has a CRC |
| `ssd.recover=1` with `verify_crc=0` | The server fails to start, and the error names both settings |
| EIO on a header read. EIO on a value read | Segment untouched, recovered next start. Value read fails, key kept |
| `Evict` from a surviving segment, or `BatchRemove`, then restart | Option A: the key comes back and reads correct bytes. Option B: the key is absent |
| Manifest check fails. Drive added, missing or foreign. List reordered | Every drive discarded with that reason. A reordered list recovers |
| `ssd.recover=0`. A second server on the directory | Discarded without a scan. The second server fails to start |
| Embedded: worker restart, clean and SIGKILL | As in standalone mode, for that worker's keys |
| Embedded: two workers on one directory | The second worker fails to start |
| Master: SIGKILL, then a restart inside the stale window | Registers once the old row goes stale. Remote reads then hit every recovered key |
| Master: a peer read, write or abort that spans the restart | Rejected by start id, nothing changed. The retry succeeds |
| Master: recovered keys exceed one full-sync message | Every recovered key reaches the master in batches |

## Open review questions

| Question | Proposed answer |
|---|---|
| When does `ssd.recover` default to on? | Off until the matrix passes on two drive models |
| Should a CRC failure drop every key, not only recovered ones? | Yes. Today such a key stays owned and fails every read (`ssd_tier.cpp:656-657`) |
| Should removals last across a restart (option B), or may removed keys come back (option A)? | Option A, unless a caller needs removals to last. See Removal across a restart |
| What is the default `store_id`? | Empty, which matches only empty. Set it where a directory can move between deployments |

## Related work

- [#755](https://github.com/ROCm/mori/issues/755): the file SSD tier never reclaimed space, and a
  restart brought back evicted keys. Closed.
- [#775]: the segment layout. It kept the log and its rescan on purpose.
- [#540](https://github.com/ROCm/mori/issues/540): removed the option to skip the startup discard,
  because there was "no rebuild path yet".

[s8]: design-standalone-process-mode.md#8-known-limitations-and-open-items
[#775]: https://github.com/ROCm/mori/issues/775
