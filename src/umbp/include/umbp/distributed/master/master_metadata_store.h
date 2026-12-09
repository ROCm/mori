// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Master-side metadata storage interface for mori::umbp.
//
// IMasterMetadataStore holds everything the master knows: block locations,
// client records, external-KV registrations and per-hash hit counts, together
// with the leases and access times that eviction reads. The router, the
// reaper, the eviction manager and the gRPC handlers reach that state only
// through this interface. There is one implementation,
// InMemoryMasterMetadataStore, so the state lives in the master process and a
// restarted master starts empty. Block locations and client records come back
// when the peers re-register and full-sync on their next heartbeat.
// External-KV registrations and hit counts do not: they are lost until the
// application reports those blocks again (ReportExternalKvBlocks).
//
// =====================================================================
// Why one interface and not three (BlockLocations / ClientRecords /
// ExternalKv):
// =====================================================================
//   - Every cross-store write touches 2 or 3 of those stores:
//       * UnregisterClient -> registry + block index + external_kv
//       * ExpireStaleClients -> registry + block index + external_kv
//       * Heartbeat -> registry seq-CAS + block index events
//       * RegisterExternalKvIfAlive -> registry alive-check + external_kv
//       * RegisterClient re-registration -> registry read TTL + write
//   - Splitting them would need a cross-store transaction abstraction.
//     One interface lets the implementation choose its own atomicity
//     primitive instead.
//   - Hot-path reads stay easy to identify because they are grouped in
//     the read section below; the implementation still keeps separate
//     sub-maps internally.
//
// =====================================================================
// What does NOT live behind this interface:
// =====================================================================
//   - EvictionManager policy (watermark math, victim grouping, EvictKey
//     RPC dispatch). The store returns LRU-ordered candidates; the
//     manager decides how to spend the byte budget and ships the RPCs.
//   - Reaper loop scheduling (timer + cv). Only the per-pass action is
//     here, via ExpireStaleClients, which is idempotent.
//   - Hit-index GC loop scheduling (timer + cv). Only the per-pass
//     action is here, via GarbageCollectHits.
//
// lease_expiry / last_accessed_at / access_count and the per-hash hit
// counts DO live in the store -- see hazards #4 and #7.
//
// =====================================================================
// Critical design decisions / hazards:
// =====================================================================
//   1. Heartbeat is a CAS, not Get-then-Update.
//      ApplyHeartbeat takes seq as the CAS value and checks
//      `seq == last_applied_seq + 1` in the same atomic step that
//      writes the new seq, caps and last_heartbeat. Split into a read
//      and a write, two concurrent heartbeats for one node could both
//      observe seq N, both decide "in order", and one would silently
//      corrupt last_applied_seq. See HeartbeatResult below.
//
//   2. RegisterClient must accept TTL-stale ALIVE rows.
//      Re-registration is allowed when
//      `(now - last_heartbeat > stale_after)` even if status==ALIVE
//      (the reaper has not flipped it yet). RegisterClient therefore
//      takes a `stale_after` duration so the check and the insert are
//      one atomic step.
//
//   3. EXPIRED rows are KEPT, not erased.
//      ExpireStaleClients flips status ALIVE -> EXPIRED and keeps the
//      row so a re-registration can replace an EXPIRED record cleanly.
//      Consumers must filter on status when counting (use
//      AliveClientCount).
//
//   4. lease_expiry, last_accessed_at, access_count are IN the store.
//      RouteGet goes through LookupBlockForRouteGet, which reads the
//      locations, sets lease_expiry, and bumps last_accessed_at /
//      access_count in one atomic step, so an eviction pass can never
//      see a key as unleased between the lookup and the lease.
//      BatchLookupBlockForRouteGet does the same for a batch.
//
//   5. BatchLookupBlockForRouteGet exists so the router resolves a
//      whole batch in one call instead of issuing N lookups in a hot
//      loop.
//
//   6. Sync vs async. Methods are synchronous; concurrency comes from
//      the gRPC handler threads.
//
//   7. Timestamps are system_clock, not steady_clock.
//      Every timestamp that crosses this interface -- registration
//      times, heartbeat timestamps, lease_expiry, last_accessed_at,
//      reaper cutoff, and the hit-count last_seen -- is a
//      system_clock::time_point supplied by the caller, which is also
//      what lets tests inject time. A backward wall-clock jump
//      effectively grants longer leases until the clock recovers.
//
//   8. `last_acked_seq` is not part of the heartbeat path.
//      The master gap-checks against its own last_applied_seq. The peer
//      wire still carries last_acked_seq for the peer's own
//      ack-on-progress logic; master_server does not forward it here.
//
// NodeTierKey, NodeMatch, ClientRegistration, HeartbeatResult, and
// EvictionCandidate are defined in umbp/distributed/types.h -- they are
// part of this store's contract.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "umbp/distributed/types.h"

namespace mori::umbp {

class ResidencyEventLog;

// =====================================================================
// IMasterMetadataStore -- the single state interface for the master.
// =====================================================================
//
// All methods are thread-safe. The master's gRPC handler thread pool
// calls into a single shared instance from many threads concurrently --
// the implementation provides its own synchronization. Callers do not
// add external locking around these calls.
//
// Every write method below is atomic in isolation. The methods that span
// what used to be multiple stores (UnregisterClient, ApplyHeartbeat,
// ExpireStaleClients, RegisterExternalKvIfAlive, and the hit-counting branch
// of MatchExternalKv) are why the four stores were merged behind one
// interface.
//
// InMemoryMasterMetadataStore is atomic within each lock domain, NOT globally
// atomic across them. Two domains: meta_mutex_ (client records + external-kv +
// hit counts) and N key-hashed block shards. Cross-domain writes run the meta
// section first, then the block section AFTER releasing meta_mutex_ -- never
// nested. This trades global atomicity for concurrency: heartbeats to
// different shards apply in parallel instead of serializing on one lock.
// Reader-visible windows:
//   * ApplyHeartbeat: seq/caps advanced before the events are visible.
//   * Unregister/Expire: client gone/EXPIRED while its block locations
//     briefly linger; conversely, since the block wipe runs after
//     meta_mutex_ is released, a same-node re-register + full_sync inside
//     the window can have its fresh locations dropped by the late wipe.
//   * full_sync: atomic per shard (a key's clear+replay never tears), not
//     across shards.
// All benign: a lingering location for a non-ALIVE node is filtered out by
// GetAlivePeerView (router.cpp), so it never routes to a dead node; the
// re-register case is mere under-representation (a cache miss a re-put
// heals). (A same-node heartbeat reorder is unreachable: the client
// serializes its heartbeats via hb_send_mutex_ and the RPC returns only after
// apply.)
//
// The store test (test_in_memory_master_metadata_store.cpp) races a
// reader against an in-flight full_sync/heartbeat and asserts RouteGet sees
// old-or-new locations (never torn) and never resolves a peer for an
// unregistered node.
class IMasterMetadataStore {
 public:
  virtual ~IMasterMetadataStore() = default;

  // Residency event stream (src/umbp/doc/residency-events.md). A backend that
  // supports it appends every location change (PUT / EVICT) and node change
  // (NODE_UP / NODE_DOWN) to `log` from then on, in the same critical section
  // as the change, and returns true; nullptr detaches. The default returns
  // false: the backend publishes nothing. Called at startup, before serving.
  virtual bool SetResidencyEventLog(ResidencyEventLog* /*log*/) { return false; }

  // Snapshot for the stream: calls `fn` once per current location. A backend
  // may copy a part of the index under its lock and call `fn` outside it, so
  // the snapshot is not atomic; residency-events.md explains why a consumer
  // still converges. Returns false when the backend cannot enumerate.
  virtual bool ForEachLocation(
      const std::function<void(const std::string& key, const Location& location)>& /*fn*/) const {
    return false;
  }

  // ===================================================================
  // Cross-store write operations — each call is atomic.
  // ===================================================================

  // CAS-style registration. Inserts a fresh ALIVE record.
  //   - Returns true on new registration.
  //   - Returns true and replaces the record if an EXPIRED record for
  //     the same node_id exists.
  //   - Returns true and replaces the record if an ALIVE record exists
  //     whose last_heartbeat is older than `stale_after` — handles the
  //     "reaper hasn't run yet but the record is TTL-stale" case that
  //     today's RegisterClient permits (see hazard #2 in header
  //     preamble).
  //   - Returns false if an ALIVE non-stale record already exists.
  // `now` is supplied by the caller so tests can inject time; it is a
  // system_clock time, see hazard #7 in header preamble. The store sets
  // last_heartbeat and registered_at to `now`, status to ALIVE, and
  // last_applied_seq to 0 — the caller does not (and cannot) populate
  // those fields.
  // In production, callers derive `stale_after` from
  // ClientRegistryConfig::ExpiryDuration() (heartbeat_ttl ×
  // max_missed_heartbeats); tests inject their own value.
  virtual bool RegisterClient(const ClientRegistration& registration,
                              std::chrono::system_clock::time_point now,
                              std::chrono::system_clock::duration stale_after) = 0;

  // Drop the client from the client store AND drop every block location
  // belonging to it AND drop every external-kv entry belonging to it.
  // Idempotent on missing clients.
  virtual void UnregisterClient(const std::string& node_id) = 0;

  // Heartbeat ingestion. Atomically:
  //   1. Looks up the client record; returns UNKNOWN if absent, or if
  //      EXPIRED and !is_full_sync (no other state touched). The reaper
  //      already dropped an EXPIRED node's block locations, so a keepalive
  //      or delta must not revive it; a full sync carries them all.
  //   2. If !is_full_sync and seq != last_applied_seq + 1, returns
  //      SEQ_GAP with acked_seq = last_applied_seq. SEQ_GAP still
  //      bumps last_heartbeat and sets status←ALIVE so the reaper
  //      doesn't kill a node that's heartbeating but mid-recovery;
  //      caps and last_applied_seq are NOT touched on SEQ_GAP. The
  //      seq check is the CAS that keeps the gap check race-free
  //      under concurrent heartbeats — DO NOT implement as a
  //      separate Get() then UpdateHeartbeatState(); two in-flight
  //      heartbeats can both observe the same seq and corrupt
  //      last_applied_seq (see hazard #1 in header preamble).
  //   3. On APPLIED, updates caps, last_heartbeat, last_applied_seq,
  //      status←ALIVE.
  //   4. Applies events to block locations:
  //        * is_full_sync=true → replace every location for node_id
  //          with the ADDs in events; REMOVE entries ignored.
  //        * is_full_sync=false → ADD with existing (node,tier)
  //          overwrites size; REMOVE for unknown (key,node,tier) is
  //          a silent no-op.
  // Returns APPLIED with acked_seq = seq on success.
  //
  // The `events` vector is bounded only by what the peer chooses to
  // ship in one heartbeat batch. An implementation MAY chunk
  // internally for !is_full_sync, but is_full_sync MUST apply
  // atomically per key (a half-applied replace would leave the index
  // in a torn state).
  virtual HeartbeatResult ApplyHeartbeat(
      const std::string& node_id, uint64_t seq, std::chrono::system_clock::time_point now,
      const std::map<TierType, TierCapacity>& caps, const std::vector<KvEvent>& events,
      bool is_full_sync, const std::map<std::string, LogicalTierCapacity>& logical_caps = {}) = 0;

  // Reaper pass. Atomically:
  //   - Flips status ALIVE → EXPIRED for every record with
  //     last_heartbeat < cutoff. EXPIRED records are KEPT in the store,
  //     not erased — see hazard #3 in header preamble.
  //   - Drops every block location belonging to those clients.
  //   - Drops every external-kv entry belonging to those clients.
  // Returns the affected node_ids for logging.
  virtual std::vector<std::string> ExpireStaleClients(
      std::chrono::system_clock::time_point cutoff) = 0;

  // ===================================================================
  // External-KV writes — alive-check + mutation atomic together.
  // ===================================================================

  // Add `tier` to the tier-set of every (node_id, hash). Idempotent:
  // re-registering at the same tier is a no-op; registering at a new
  // tier adds a bucket without touching existing tiers.
  // Returns true if the alive-check passed and the writes were applied
  // (even if every write was a no-op because the entries already existed).
  // Returns false if node_id was not ALIVE and nothing was written, so
  // the caller can meter the reject without the impl having to log it.
  virtual bool RegisterExternalKvIfAlive(const std::string& node_id,
                                         const std::vector<std::string>& hashes, TierType tier) = 0;

  // Remove `tier` from the tier-set of every (node_id, hash). Other
  // tiers for the same hash untouched. (node,hash) entry dropped when
  // its tier-set becomes empty. Does NOT check liveness — peers may
  // ship unregister during teardown after status has flipped.
  virtual void UnregisterExternalKv(const std::string& node_id,
                                    const std::vector<std::string>& hashes, TierType tier) = 0;

  // Remove `tier` from every hash registered by `node_id` (whole-tier
  // wipe — admin path, not heartbeat).
  virtual void UnregisterExternalKvByTier(const std::string& node_id, TierType tier) = 0;

  // Drop every external-kv entry (all tiers) belonging to `node_id` without
  // touching the client record. Backs the live RevokeAllExternalKvBlocksForNode
  // RPC, which a peer issues to wipe its external-KV registration before a
  // full re-sync. Does NOT check liveness. Idempotent on unknown nodes.
  virtual void UnregisterExternalKvByNode(const std::string& node_id) = 0;

  // Drop every per-hash hit-count entry whose last_seen < cutoff.
  // Returns the number of entries dropped. Replaces
  // ExternalKvHitIndex::GarbageCollect; the cutoff is a system_clock
  // time_point (not a uint64_t ns) because last_seen now crosses the
  // store boundary — hazard #7. Called by the master's hit-index GC
  // loop on each tick with cutoff = system_clock::now() - max_age.
  virtual std::size_t GarbageCollectHits(std::chrono::system_clock::time_point cutoff) = 0;

  // ===================================================================
  // Reads. None require cross-store atomicity.
  // ===================================================================

  // --- Block locations ---

  // Plain location lookup. Returns every location for `key` without
  // granting a lease or recording an access. Pure read — no side
  // effects on lease_expiry, last_accessed_at, or access_count.
  virtual std::vector<Location> LookupBlock(const std::string& key) const = 0;

  // RouteGet primitive. Atomically reads every location for `key`,
  // filters out locations whose node_id is in `exclude_nodes`,
  // and — only if at least one location survives the filter — sets
  // lease_expiry to now + lease_duration and bumps last_accessed_at
  // to now / access_count by 1. Returns the filtered locations, or
  // empty if the key has no locations or all were excluded.
  // Filtering inside the store (not post-hoc in the caller) is
  // required so that fully-excluded keys do not receive a lease or
  // an access bump — granting those would perturb LRU ordering and
  // extend eviction protection for keys the caller explicitly chose
  // to skip. Splitting this into separate Lookup / GrantLease /
  // RecordAccess methods would not be atomic — see hazard #4.
  virtual std::vector<Location> LookupBlockForRouteGet(
      const std::string& key, const std::unordered_set<std::string>& exclude_nodes,
      std::chrono::system_clock::time_point now,
      std::chrono::system_clock::duration lease_duration) = 0;

  // Vectorized RouteGet primitive. Same per-key semantics as
  // LookupBlockForRouteGet (leases granted and access recorded only
  // for keys that have at least one non-excluded location). Result
  // parallel to `keys`; absent or fully-excluded keys yield empty
  // inner vectors. This is what the router's batch paths call (see
  // hazard #5).
  virtual std::vector<std::vector<Location>> BatchLookupBlockForRouteGet(
      const std::vector<std::string>& keys, const std::unordered_set<std::string>& exclude_nodes,
      std::chrono::system_clock::time_point now,
      std::chrono::system_clock::duration lease_duration) = 0;

  // Records an access (last_accessed_at = now, access_count + 1) for every key
  // that still exists: reads a peer served locally (heartbeat local_reads),
  // which RouteGet never sees.  No lease.
  virtual void RecordLocalReads(const std::vector<std::string>& keys,
                                std::chrono::system_clock::time_point now) = 0;

  // Batched existence — pure read, no lease grant, no access record.
  // Used by BatchRoutePut for dedup: a writer landing on an existing
  // key isn't a "read" and must not extend the lease or perturb LRU
  // ordering.
  virtual std::vector<bool> BatchExistsBlock(const std::vector<std::string>& keys) const = 0;

  // Policy-neutral eviction-candidate enumeration. For each (node, tier)
  // in `buckets`, returns the eviction-eligible rows (lease_expiry <= now
  // filtered out), in the order requested by `order`, capped at
  // `max_per_bucket` rows per bucket (0 means no cap). Result map is keyed
  // by the same NodeTierKeys as the input; absent buckets had no eligible
  // candidates.
  //
  // This call does NOT make the eviction decision: it neither sees the
  // byte budget nor trims to it. The caller (EvictionManager) hands the
  // returned candidates to a MasterEvictStrategy, which owns victim
  // selection. `order` and `max_per_bucket` are purely a performance
  // affordance — they let the store return only the cheapest rows
  // instead of every candidate; the eviction policy lives in the
  // strategy, not here.
  //
  // No EraseBlock on this interface — peers ship REMOVEs on their
  // next heartbeat after EvictKey executes, so the only mutation
  // channels for block locations are ApplyHeartbeat /
  // UnregisterClient / ExpireStaleClients.
  //
  // How `order` is honored is an implementation detail: the in-memory
  // store does a full entries_ scan + partial_sort per tick (an
  // eviction tick is seconds, not a hot path). The contract is only
  // "return eligible candidates in the requested order, capped," not
  // the index mechanism.
  virtual std::map<NodeTierKey, std::vector<EvictionCandidate>> EnumerateEvictionCandidates(
      const std::vector<NodeTierKey>& buckets, EvictionOrder order, size_t max_per_bucket,
      std::chrono::system_clock::time_point now) const = 0;

  // --- Client records ---

  // Returns the record regardless of status (ALIVE or EXPIRED). Caller
  // filters when needed.
  virtual std::optional<ClientRecord> GetClient(const std::string& node_id) const = 0;

  // Liveness check, without fetching the whole ClientRecord just to
  // filter on status.
  virtual bool IsClientAlive(const std::string& node_id) const = 0;

  // Single-node peer-address lookup, without fetching the whole
  // ClientRecord just to read peer_address. Returns std::nullopt for
  // unknown node_id; EXPIRED records still surface their peer_address.
  virtual std::optional<std::string> GetPeerAddress(const std::string& node_id) const = 0;

  // ALIVE only — does not include EXPIRED records.
  virtual std::vector<ClientRecord> ListAliveClients() const = 0;

  // Lightweight membership view: node_id -> peer_address for every ALIVE
  // client, and nothing else. Exists as its own method so the hot RouteGet /
  // MatchExternalKv paths can snapshot just the peer addresses they need
  // instead of copying every full ClientRecord (capacities, engine desc,
  // tags) via ListAliveClients. EXPIRED clients are excluded.
  virtual std::unordered_map<std::string, std::string> GetAlivePeerView() const = 0;

  virtual std::size_t AliveClientCount() const = 0;

  virtual std::vector<std::string> GetClientTags(const std::string& node_id) const = 0;

  // --- External KV ---

  // Returns matches grouped by node WITHOUT peer_address. Callers
  // that need peer addresses join with ListAliveClients() (snapshot
  // once per response) or GetPeerAddress(node_id) per-node;
  // embedding peer_address in NodeMatch would force every
  // implementation to read from two namespaces on every match.
  // When `count_as_hit` is true, atomically increments the per-hash
  // hit counter for every matched hash AND stamps that hash's
  // last_seen = `now`, all in one lock acquisition (lookup +
  // increment + stamp). When false, pure read — no hit counts
  // touched and `now` is ignored. `now` is system_clock because
  // last_seen feeds GarbageCollectHits (hazard #7).
  virtual std::vector<NodeMatch> MatchExternalKv(const std::vector<std::string>& hashes,
                                                 bool count_as_hit,
                                                 std::chrono::system_clock::time_point now) = 0;

  // Sparse per-hash hit-count read. Returns an entry for each requested
  // hash that has a recorded count (hashes with no recorded hits may be
  // omitted). Replaces ExternalKvHitIndex::Lookup; backs the live
  // GetExternalKvHitCounts RPC. Pure read.
  virtual std::vector<ExternalKvHitCountEntry> GetExternalKvHitCounts(
      const std::vector<std::string>& hashes) const = 0;

  virtual std::size_t GetExternalKvCount(const std::string& node_id) const = 0;
};

}  // namespace mori::umbp
