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
// One interface lets the store coordinate client, block and external KV updates across lock
// domains.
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
//   4. RouteGet must update the lease and recency while looking up the
//      locations. A separate lease request would leave an eviction window.
//
//   5. BatchLookupBlockForRouteGet fetches locations for every key in a
//      BatchRouteGet request in one store call.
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

// All methods are thread-safe. The master's gRPC handler thread pool
// calls into a single shared instance from many threads concurrently --
// the implementation provides its own synchronization. Callers do not
// add external locking around these calls.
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
class IMasterMetadataStore {
 public:
  virtual ~IMasterMetadataStore() = default;

  // Keys whose last block location went: by a REMOVE, by a full sync that no
  // longer names them, or with a node that unregistered or expired. Called
  // after the index has lost them, with none of the store's locks held, on
  // the thread that applied the change; a key removed and added again in one
  // heartbeat is named too. Set once, before the store is used. The master's
  // L1 directory hears of the store's drops through this
  // (doc/design-l1-master.md): an implementation that never calls it leaves
  // the L1 servers without them.
  //
  // `listening`, when given, says whether anybody wants to hear right now.
  // It is asked once per change, before the store takes its locks, so it must
  // be cheap and take none; while it says no, nothing is gathered. A node
  // that leaves with millions of blocks then costs what it did without an
  // observer.
  using BlocksGoneObserver = std::function<void(std::vector<std::string>&& keys)>;
  virtual void SetBlocksGoneObserver(BlocksGoneObserver /*observer*/,
                                     std::function<bool()> /*listening*/ = {}) {}
  // Likewise the keys a node was said to have on a medium, by an ADD or a full
  // sync: the L1 directory names those a pool holds too to that node's store
  // when that medium has to make room.
  using BlocksStoredObserver = std::function<void(const std::string& node_id, TierType tier,
                                                  std::vector<std::string>&& keys)>;
  virtual void SetBlocksStoredObserver(BlocksStoredObserver /*observer*/,
                                       std::function<bool()> /*listening*/ = {}) {}

  // Cross-store writes

  // Atomically reject a live registration within stale_after of its last heartbeat or install a
  // fresh ALIVE record. Set both timestamps to now and reset the sequence to zero on success.
  virtual bool RegisterClient(const ClientRegistration& registration,
                              std::chrono::system_clock::time_point now,
                              std::chrono::system_clock::duration stale_after) = 0;

  // Drop the client from the client store AND drop every block location
  // belonging to it AND drop every external-kv entry belonging to it.
  // Idempotent on missing clients.
  virtual void UnregisterClient(const std::string& node_id) = 0;

  // Update client metadata under the metadata lock, then apply events under the shard locks.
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
  //        * For a delta, duplicate ADDs keep the original size for each (key, node, tier,
  //          logical_tier). Ignore REMOVE for missing locations.
  // Returns APPLIED with acked_seq = seq on success.
  //
  // The `events` vector is bounded only by what the peer chooses to
  // ship in one heartbeat batch. An implementation MAY chunk
  // internally for !is_full_sync, but is_full_sync MUST apply
  // atomically per key (a half-applied replace would leave the index
  // in a torn state).
  // A full sync sent as parts (HeartbeatRequest.full_sync_epoch) reaches
  // this method as one call with all of its events.
  virtual HeartbeatResult ApplyHeartbeat(
      const std::string& node_id, uint64_t seq, std::chrono::system_clock::time_point now,
      const std::map<TierType, TierCapacity>& caps, const std::vector<KvEvent>& events,
      bool is_full_sync, const std::map<std::string, LogicalTierCapacity>& logical_caps = {}) = 0;

  // Mark stale ALIVE clients EXPIRED and remove their external KV entries under the metadata lock.
  // Then clear their block locations per shard and return the affected node IDs.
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
  // Return the number of entries dropped.
  virtual std::size_t GarbageCollectHits(std::chrono::system_clock::time_point cutoff) = 0;

  // ===================================================================
  // Reads. None require cross-store atomicity.
  // ===================================================================

  // --- Block locations ---

  // LookupBlock leaves leases and eviction order unchanged.
  virtual std::vector<Location> LookupBlock(const std::string& key) const = 0;

  // RouteGet primitive. Atomically reads every location for `key`,
  // filters out `exclude_nodes` and, for a nonempty result, grants a lease
  // and records one access (hazard #4).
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

  // Heartbeats report local reads that bypass RouteGet. Refresh recency for
  // these keys without granting a lease.
  virtual void RecordLocalReads(const std::vector<std::string>& keys,
                                std::chrono::system_clock::time_point now) = 0;

  // Batched existence — pure read, no lease grant, no access record.
  // Used by BatchRoutePut for dedup: a writer landing on an existing
  // key isn't a "read" and must not extend the lease or perturb LRU
  // ordering.
  virtual std::vector<bool> BatchExistsBlock(const std::vector<std::string>& keys) const = 0;

  // Skip keys with active leases (lease_expiry > now). Order each nonempty bucket as requested and
  // return at most max_per_bucket rows per bucket (0 means unlimited).
  //
  // The strategy applies the byte budget after enumeration.
  // No EraseBlock on this interface — peers ship REMOVEs on their
  // next heartbeat after EvictKey executes, so the only mutation
  // channels for block locations are ApplyHeartbeat /
  // UnregisterClient / ExpireStaleClients.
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
