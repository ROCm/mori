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
#include "umbp/distributed/master/in_memory_master_metadata_store.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mori/utils/mori_log.hpp"

namespace mori::umbp {

namespace {

// Default shard count. Picked so a typical 128-key heartbeat fans out to a
// handful of events per shard while keeping per-shard maps cache-friendly.
constexpr size_t kDefaultIndexShards = 32;

// Upper bound so a fat-fingered env value can't try to allocate a runaway
// number of shards (each shard is a shared_mutex + two maps) and OOM at start.
constexpr size_t kMaxIndexShards = 4096;

size_t IndexShardCount() {
  if (const char* e = std::getenv("UMBP_MASTER_INDEX_SHARDS")) {
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end != e && v >= 1) {
      const size_t shards = static_cast<size_t>(v);
      if (shards > kMaxIndexShards) {
        MORI_UMBP_WARN("[MetadataStore] clamping UMBP_MASTER_INDEX_SHARDS={} to max {}", shards,
                       kMaxIndexShards);
        return kMaxIndexShards;
      }
      return shards;
    }
    MORI_UMBP_WARN("[MetadataStore] ignoring invalid UMBP_MASTER_INDEX_SHARDS='{}'", e);
  }
  return kDefaultIndexShards;
}

// Locate (or insert) the location for (node_id, tier) within a location list.
// Caller MUST hold the shard's unique lock. Returns a pointer into `locations`
// that's stable until the next mutation.
std::pair<Location*, bool> FindOrInsertLocation(std::vector<Location>& locations,
                                                const std::string& node_id, TierType tier,
                                                const std::string& logical_tier) {
  for (auto& loc : locations) {
    if (loc.node_id == node_id && loc.tier == tier && loc.logical_tier == logical_tier) {
      return {&loc, false};
    }
  }
  locations.push_back(Location{node_id, /*size=*/0, tier, logical_tier});
  return {&locations.back(), true};
}

bool HasLocationForNode(const std::vector<Location>& locations, const std::string& node_id) {
  return std::any_of(locations.begin(), locations.end(),
                     [&](const Location& loc) { return loc.node_id == node_id; });
}

}  // namespace

InMemoryMasterMetadataStore::InMemoryMasterMetadataStore() : num_shards_(IndexShardCount()) {
  shards_.reserve(num_shards_);
  for (size_t i = 0; i < num_shards_; ++i) shards_.push_back(std::make_unique<Shard>());
}

// =====================================================================
// Single-shard block helpers (caller holds the shard's unique lock)
// =====================================================================

size_t InMemoryMasterMetadataStore::ApplyAddOrRemoveLocked(
    Shard& shard, const std::string& node_id, const KvEvent& ev,
    std::chrono::system_clock::time_point now, std::vector<ResidencyEvent>* sink) {
  if (ev.kind == KvEvent::Kind::ADD) {
    auto& entry = shard.entries[ev.key];
    if (entry.locations.empty()) {
      entry.metrics.created_at = now;
      entry.metrics.last_accessed_at = now;
      entry.metrics.access_count = 0;
      entry.last_accessed_rep.store(now.time_since_epoch().count(), std::memory_order_release);
      entry.atomic_access_count.store(0, std::memory_order_relaxed);
    }
    auto [loc, inserted] = FindOrInsertLocation(entry.locations, node_id, ev.tier, ev.logical_tier);
    // Idempotent; must run on duplicate ADDs too.
    shard.node_to_keys[node_id].insert(ev.key);
    if (!inserted) {
      MORI_UMBP_WARN(
          "[MetadataStore] duplicate ADD for key='{}' node={} tier={} old_size={} "
          "new_size={}; keeping existing location",
          ev.key, node_id, TierTypeName(ev.tier), loc->size, ev.size);
      return 0;
    }
    loc->size = ev.size;
    CollectLocation(sink, ResidencyEvent::Kind::PUT, ResidencyEvent::Reason::HEARTBEAT, ev.key,
                    *loc, now);
    return 1;
  }
  // REMOVE
  auto it = shard.entries.find(ev.key);
  if (it == shard.entries.end()) return 0;
  auto& locs = it->second.locations;
  auto loc_it = std::find_if(locs.begin(), locs.end(), [&](const Location& l) {
    return l.node_id == node_id && l.tier == ev.tier && l.logical_tier == ev.logical_tier;
  });
  if (loc_it == locs.end()) return 0;
  // Identities are unique within a key (FindOrInsertLocation), so one erase.
  CollectLocation(sink, ResidencyEvent::Kind::EVICT, ResidencyEvent::Reason::HEARTBEAT, ev.key,
                  *loc_it, now);
  locs.erase(loc_it);
  // find(), not operator[]: don't grow an empty bucket for strangers.
  if (!HasLocationForNode(it->second.locations, node_id)) {
    auto rev_it = shard.node_to_keys.find(node_id);
    if (rev_it != shard.node_to_keys.end()) {
      rev_it->second.erase(ev.key);
      if (rev_it->second.empty()) shard.node_to_keys.erase(rev_it);
    }
  }
  if (locs.empty()) shard.entries.erase(it);
  return 1;
}

void InMemoryMasterMetadataStore::RemoveNodeLocationsLocked(
    Shard& shard, const std::string& node_id,
    std::vector<std::pair<std::string, Location>>* removed) {
  auto rev_it = shard.node_to_keys.find(node_id);
  if (rev_it == shard.node_to_keys.end()) return;
  auto keys = std::move(rev_it->second);
  shard.node_to_keys.erase(rev_it);
  for (const auto& key : keys) {
    auto eit = shard.entries.find(key);
    if (eit == shard.entries.end()) continue;
    auto& locs = eit->second.locations;
    if (removed != nullptr) {
      for (const auto& l : locs) {
        if (l.node_id == node_id) removed->emplace_back(key, l);
      }
    }
    locs.erase(std::remove_if(locs.begin(), locs.end(),
                              [&](const Location& l) { return l.node_id == node_id; }),
               locs.end());
    if (locs.empty()) shard.entries.erase(eit);
  }
}

// =====================================================================
// Block-index writes (acquire shard lock(s) internally; NO meta_mutex_ held)
// =====================================================================

size_t InMemoryMasterMetadataStore::ApplyEventsToShards(const std::string& node_id,
                                                        const std::vector<KvEvent>& events,
                                                        std::chrono::system_clock::time_point now) {
  if (events.empty()) return 0;

  // Sort one (shard, original index) array into per-shard runs; the index
  // tie-break keeps same-key events in order. Each shard is locked once for its
  // contiguous run, leaving other shards readable concurrently.
  std::vector<std::pair<size_t, size_t>> shard_order(events.size());
  for (size_t i = 0; i < events.size(); ++i) shard_order[i] = {shard_index(events[i].key), i};
  std::sort(shard_order.begin(), shard_order.end());

  size_t mutated = 0;
  const bool publish = events_.load(std::memory_order_acquire) != nullptr;
  std::vector<ResidencyEvent> pending;
  for (size_t run_begin = 0; run_begin < shard_order.size();) {
    const size_t si = shard_order[run_begin].first;
    auto& sh = shard_at(si);
    std::unique_lock lock(sh.mutex);
    size_t run_end = run_begin;
    for (; run_end < shard_order.size() && shard_order[run_end].first == si; ++run_end) {
      const KvEvent& ev = events[shard_order[run_end].second];
      mutated += ApplyAddOrRemoveLocked(sh, node_id, ev, now, publish ? &pending : nullptr);
    }
    FlushEvents(&pending);
    run_begin = run_end;
  }
  return mutated;
}

void InMemoryMasterMetadataStore::ReplaceNodeLocationsInShards(
    const std::string& node_id, const std::vector<KvEvent>& adds,
    std::chrono::system_clock::time_point now) {
  // Group ADDs by destination shard up front so each shard is locked once.
  std::vector<std::vector<const KvEvent*>> adds_by_shard(num_shards_);
  for (const auto& ev : adds) {
    if (ev.kind != KvEvent::Kind::ADD) continue;
    adds_by_shard[shard_index(ev.key)].push_back(&ev);
  }

  // Each shard owns exactly the node's keys that hash to it, so clearing the
  // node + replaying its ADDs is shard-local with one lock per shard. This is
  // NOT a global snapshot: full_sync is atomic within each shard (a single key
  // never tears), but a concurrent reader may observe some shards replaced and
  // others not — see the atomicity contract in master_metadata_store.h.
  const bool publish = events_.load(std::memory_order_acquire) != nullptr;
  std::vector<std::pair<std::string, Location>> removed;
  for (size_t si = 0; si < num_shards_; ++si) {
    auto& sh = shard_at(si);
    std::unique_lock lock(sh.mutex);

    // O(N_node_in_shard) clear via the shard-local reverse index.
    removed.clear();
    RemoveNodeLocationsLocked(sh, node_id, publish ? &removed : nullptr);

    for (const KvEvent* ev : adds_by_shard[si]) {
      auto& entry = sh.entries[ev->key];
      if (entry.locations.empty()) {
        entry.metrics.created_at = now;
        entry.metrics.last_accessed_at = now;
        entry.metrics.access_count = 0;
        entry.last_accessed_rep.store(now.time_since_epoch().count(), std::memory_order_release);
        entry.atomic_access_count.store(0, std::memory_order_relaxed);
      }
      auto [loc, inserted] =
          FindOrInsertLocation(entry.locations, node_id, ev->tier, ev->logical_tier);
      (void)inserted;
      loc->size = ev->size;
      sh.node_to_keys[node_id].insert(ev->key);
    }
    if (publish) {
      std::vector<ResidencyEvent> pending;
      PublishFullSyncDiffLocked(sh, node_id, adds_by_shard[si], removed, now, &pending);
      FlushEvents(&pending);
    }
  }
}

namespace {

// A node's location of a key, by reference into data that outlives the diff
// (the removed list, the full sync's events): no string is built per location.
struct LocationId {
  std::string_view key;
  TierType tier;
  std::string_view logical_tier;
  bool operator==(const LocationId& o) const {
    return tier == o.tier && key == o.key && logical_tier == o.logical_tier;
  }
};
struct LocationIdHash {
  size_t operator()(const LocationId& id) const {
    size_t h = std::hash<std::string_view>{}(id.key);
    h ^= std::hash<std::string_view>{}(id.logical_tier) + 0x9e3779b97f4a7c15ULL + (h << 6) +
         (h >> 2);
    return h ^ (static_cast<size_t>(id.tier) * 0x9e3779b97f4a7c15ULL);
  }
};

}  // namespace

void InMemoryMasterMetadataStore::PublishFullSyncDiffLocked(
    const Shard& shard, const std::string& node_id, const std::vector<const KvEvent*>& adds,
    const std::vector<std::pair<std::string, Location>>& removed,
    std::chrono::system_clock::time_point now, std::vector<ResidencyEvent>* sink) {
  // A full sync is a change only where the node's locations differ: what it
  // had and no longer reports is evicted, what it reports anew (or with a new
  // size) is put. Unchanged locations publish nothing. This runs under the
  // shard lock, so it builds no string per location.
  std::unordered_map<LocationId, size_t, LocationIdHash> before;  // -> index in `removed`
  before.reserve(removed.size());
  for (size_t i = 0; i < removed.size(); ++i) {
    const auto& [key, loc] = removed[i];
    before.emplace(LocationId{key, loc.tier, loc.logical_tier}, i);
  }
  std::vector<char> still_reported(removed.size(), 0);
  std::unordered_set<LocationId, LocationIdHash> fresh;  // reported, not held before
  std::vector<std::pair<const std::string*, const Location*>> puts;
  for (const KvEvent* ev : adds) {
    const LocationId id{ev->key, ev->tier, ev->logical_tier};
    const auto old = before.find(id);
    if (old != before.end()) {
      if (still_reported[old->second]) continue;  // reported twice
      still_reported[old->second] = 1;
    } else if (!fresh.insert(id).second) {
      continue;
    }
    auto entry = shard.entries.find(ev->key);
    if (entry == shard.entries.end()) continue;
    for (const auto& loc : entry->second.locations) {
      if (loc.node_id != node_id || loc.tier != ev->tier || loc.logical_tier != ev->logical_tier) {
        continue;
      }
      if (old == before.end() || removed[old->second].second.size != loc.size) {
        puts.emplace_back(&entry->first, &loc);
      }
    }
  }
  for (size_t i = 0; i < removed.size(); ++i) {
    if (!still_reported[i]) {
      CollectLocation(sink, ResidencyEvent::Kind::EVICT, ResidencyEvent::Reason::FULL_SYNC,
                      removed[i].first, removed[i].second, now);
    }
  }
  for (const auto& [key, loc] : puts) {
    CollectLocation(sink, ResidencyEvent::Kind::PUT, ResidencyEvent::Reason::FULL_SYNC, *key, *loc,
                    now);
  }
}

void InMemoryMasterMetadataStore::RemoveBlocksByNodeInShards(
    const std::string& node_id, ResidencyEvent::Reason reason,
    std::chrono::system_clock::time_point now) {
  // O(N_node_in_shard) per shard via the reverse index (not a full scan).
  // UnregisterClient/ExpireStaleClients hit this per dead node.
  const bool publish = events_.load(std::memory_order_acquire) != nullptr;
  std::vector<std::pair<std::string, Location>> removed;
  for (size_t si = 0; si < num_shards_; ++si) {
    auto& sh = shard_at(si);
    std::unique_lock lock(sh.mutex);
    removed.clear();
    RemoveNodeLocationsLocked(sh, node_id, publish ? &removed : nullptr);
    if (removed.empty()) continue;
    std::vector<ResidencyEvent> pending;
    pending.reserve(removed.size());
    for (const auto& [key, loc] : removed) {
      CollectLocation(&pending, ResidencyEvent::Kind::EVICT, reason, key, loc, now);
    }
    FlushEvents(&pending);
  }
}

void InMemoryMasterMetadataStore::FlushEvents(std::vector<ResidencyEvent>* sink) const {
  if (sink->empty()) return;
  ResidencyEventLog* log = events_.load(std::memory_order_acquire);
  if (log == nullptr) {
    sink->clear();
    return;
  }
  log->AppendBatch(sink);
}

void InMemoryMasterMetadataStore::CollectLocation(std::vector<ResidencyEvent>* sink,
                                                  ResidencyEvent::Kind kind,
                                                  ResidencyEvent::Reason reason,
                                                  const std::string& key, const Location& loc,
                                                  std::chrono::system_clock::time_point now) {
  if (sink == nullptr) return;
  ResidencyEvent ev;
  ev.kind = kind;
  ev.reason = reason;
  ev.key = key;
  ev.node_id = loc.node_id;
  ev.tier = loc.tier;
  ev.logical_tier = loc.logical_tier;
  ev.size = loc.size;
  ev.time_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
  sink->push_back(std::move(ev));
}

void InMemoryMasterMetadataStore::PublishNodeLocked(
    ResidencyEvent::Kind kind, ResidencyEvent::Reason reason, const ClientRecord& record,
    std::chrono::system_clock::time_point now) const {
  ResidencyEventLog* log = events_.load(std::memory_order_acquire);
  if (log == nullptr) return;
  ResidencyEvent ev;
  ev.kind = kind;
  ev.reason = reason;
  ev.node_id = record.node_id;
  ev.node_address = record.node_address;
  ev.peer_address = record.peer_address;
  ev.time_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
  log->Append(std::move(ev));
}

bool InMemoryMasterMetadataStore::ForEachLocation(
    const std::function<void(const std::string& key, const Location& location)>& fn) const {
  // One shard at a time under its shared lock, copied out, so `fn` (which may
  // write to a slow network stream) never runs with a lock held.
  std::vector<std::pair<std::string, Location>> batch;
  for (size_t si = 0; si < num_shards_; ++si) {
    batch.clear();
    {
      auto& sh = shard_at(si);
      std::shared_lock lock(sh.mutex);
      for (const auto& [key, entry] : sh.entries) {
        for (const auto& loc : entry.locations) batch.emplace_back(key, loc);
      }
    }
    for (const auto& [key, loc] : batch) fn(key, loc);
  }
  return true;
}

// =====================================================================
// Meta-domain locked helpers
// =====================================================================

void InMemoryMasterMetadataStore::RemoveExternalKvByNodeLocked(const std::string& node_id) {
  auto it = external_kv_entries_.begin();
  while (it != external_kv_entries_.end()) {
    it->second.erase(node_id);
    if (it->second.empty()) {
      it = external_kv_entries_.erase(it);
    } else {
      ++it;
    }
  }
}

bool InMemoryMasterMetadataStore::IsClientAliveLocked(const std::string& node_id) const {
  auto it = clients_.find(node_id);
  return it != clients_.end() && it->second.status == ClientStatus::ALIVE;
}

// =====================================================================
// Cross-store writes
// =====================================================================

bool InMemoryMasterMetadataStore::RegisterClient(const ClientRegistration& registration,
                                                 std::chrono::system_clock::time_point now,
                                                 std::chrono::system_clock::duration stale_after) {
  std::unique_lock lock(meta_mutex_);

  auto it = clients_.find(registration.node_id);
  if (it != clients_.end()) {
    const bool is_stale = (now - it->second.last_heartbeat > stale_after) ||
                          (it->second.status == ClientStatus::EXPIRED);
    if (it->second.status == ClientStatus::ALIVE && !is_stale) {
      MORI_UMBP_WARN("[MetadataStore] Rejecting re-registration for alive node: {}",
                     registration.node_id);
      return false;
    }
    MORI_UMBP_INFO("[MetadataStore] Re-registering stale/expired node: {}", registration.node_id);
  }

  ClientRecord record;
  record.node_id = registration.node_id;
  record.node_address = registration.node_address;
  record.status = ClientStatus::ALIVE;
  record.last_heartbeat = now;
  record.registered_at = now;
  record.tier_capacities = registration.tier_capacities;
  record.logical_tier_capacities = registration.logical_tier_capacities;
  record.peer_address = registration.peer_address;
  record.engine_desc_bytes = registration.engine_desc_bytes;
  record.last_applied_seq = 0;
  record.tags = registration.tags;

  auto& stored = clients_[registration.node_id] = std::move(record);
  PublishNodeLocked(ResidencyEvent::Kind::NODE_UP, ResidencyEvent::Reason::REGISTERED, stored, now);

  std::string tags_str;
  for (const auto& t : registration.tags) {
    if (!tags_str.empty()) tags_str += ',';
    tags_str += t;
  }
  MORI_UMBP_INFO("[MetadataStore] Registered node: {} at {} (peer={}) tags=[{}]",
                 registration.node_id, registration.node_address, registration.peer_address,
                 tags_str);
  return true;
}

void InMemoryMasterMetadataStore::UnregisterClient(const std::string& node_id) {
  // Cross-domain write (approach A): meta section (erase client + drop
  // external-kv) under meta_mutex_, then the block wipe AFTER releasing it —
  // never nested. Not globally atomic; the brief residue is benign (see the
  // atomicity contract in master_metadata_store.h).
  {
    std::unique_lock lock(meta_mutex_);
    auto it = clients_.find(node_id);
    if (it == clients_.end()) return;  // unknown node: nothing to cascade
    // An EXPIRED row already announced its NODE_DOWN (and lost its locations).
    if (it->second.status != ClientStatus::EXPIRED) {
      PublishNodeLocked(ResidencyEvent::Kind::NODE_DOWN, ResidencyEvent::Reason::NODE_UNREGISTERED,
                        it->second, std::chrono::system_clock::now());
    }
    clients_.erase(it);
    RemoveExternalKvByNodeLocked(node_id);
  }
  // meta_mutex_ released (client existed, else we returned early): wipe its
  // block locations per-shard.
  RemoveBlocksByNodeInShards(node_id, ResidencyEvent::Reason::NODE_UNREGISTERED,
                             std::chrono::system_clock::now());
  MORI_UMBP_INFO("[MetadataStore] Unregistered node: {}", node_id);
}

HeartbeatResult InMemoryMasterMetadataStore::ApplyHeartbeat(
    const std::string& node_id, uint64_t seq, std::chrono::system_clock::time_point now,
    const std::map<TierType, TierCapacity>& caps, const std::vector<KvEvent>& events,
    bool is_full_sync, const std::map<std::string, LogicalTierCapacity>& logical_caps) {
  // Cross-domain write (approach A), hot path: seq-CAS + client-record update
  // under meta_mutex_, then the block apply AFTER releasing it so heartbeats to
  // different shards apply in parallel (PR #440's win) instead of serializing on
  // the meta lock. Never nested; not globally atomic. See the atomicity contract
  // in master_metadata_store.h.
  bool apply = false;
  {
    std::unique_lock lock(meta_mutex_);

    auto it = clients_.find(node_id);
    // An EXPIRED row lost its block locations to the reaper. A keepalive or
    // delta gets UNKNOWN so the client re-registers and full-syncs them; a full
    // sync carries them all and revives the row below.
    if (it == clients_.end() || (!is_full_sync && it->second.status == ClientStatus::EXPIRED)) {
      MORI_UMBP_WARN("[MetadataStore] Heartbeat from unknown or expired node: {}", node_id);
      return HeartbeatResult{HeartbeatResult::UNKNOWN, 0};
    }
    auto& record = it->second;

    // Gap check (CAS) on the delta path only — full_sync replaces wholesale and
    // re-baselines last_applied_seq.
    if (!is_full_sync && seq != record.last_applied_seq + 1) {
      // SEQ_GAP: keep the node alive (it IS heartbeating, just mid-recovery) but
      // do NOT advance caps or last_applied_seq. See hazard #1.  Seq 0 is the
      // keepalive an idle node sends every heartbeat, which is no gap at all.
      if (seq != 0) {
        MORI_UMBP_WARN(
            "[MetadataStore] Heartbeat seq gap from {}: got {}, expected {} — requesting full "
            "sync",
            node_id, seq, record.last_applied_seq + 1);
      }
      record.last_heartbeat = now;
      record.status = ClientStatus::ALIVE;
      return HeartbeatResult{HeartbeatResult::SEQ_GAP, record.last_applied_seq};
    }

    // A full sync from an EXPIRED row revives it. Its NODE_DOWN went out at
    // expiry, so announce it again before the PUTs that restore its locations.
    const bool revived = record.status == ClientStatus::EXPIRED;
    record.last_heartbeat = now;
    record.status = ClientStatus::ALIVE;
    if (revived) {
      PublishNodeLocked(ResidencyEvent::Kind::NODE_UP, ResidencyEvent::Reason::FULL_SYNC, record,
                        now);
    }
    record.tier_capacities = caps;
    record.logical_tier_capacities = logical_caps;
    record.last_applied_seq = seq;
    apply = true;
  }

  // meta_mutex_ released: apply events to the block shards without it held.
  if (apply) {
    if (is_full_sync) {
      ReplaceNodeLocationsInShards(node_id, events, now);
    } else {
      ApplyEventsToShards(node_id, events, now);
    }
  }
  return HeartbeatResult{HeartbeatResult::APPLIED, seq};
}

std::vector<std::string> InMemoryMasterMetadataStore::ExpireStaleClients(
    std::chrono::system_clock::time_point cutoff) {
  // Cross-domain write (approach A): flip ALIVE→EXPIRED + drop external-kv under
  // meta_mutex_; drop block locations AFTER releasing it, per-shard. Non-nested,
  // not globally atomic (same benign residue window as UnregisterClient).
  std::vector<std::string> dead_nodes;
  {
    std::unique_lock lock(meta_mutex_);
    for (auto& [node_id, record] : clients_) {
      // Only ALIVE rows can transition to EXPIRED; an already-EXPIRED row is
      // left alone so re-ticking the reaper is idempotent (its locations are
      // already gone). EXPIRED rows are KEPT, not erased — see hazard #3.
      if (record.status == ClientStatus::ALIVE && record.last_heartbeat < cutoff) {
        MORI_UMBP_WARN("[MetadataStore] Expiring stale client: {}", node_id);
        record.status = ClientStatus::EXPIRED;
        dead_nodes.push_back(node_id);
        PublishNodeLocked(ResidencyEvent::Kind::NODE_DOWN, ResidencyEvent::Reason::NODE_EXPIRED,
                          record, std::chrono::system_clock::now());
      }
    }
    for (const auto& dead_id : dead_nodes) RemoveExternalKvByNodeLocked(dead_id);
  }

  // meta_mutex_ released: clear each dead node's block locations per-shard.
  for (const auto& dead_id : dead_nodes) {
    RemoveBlocksByNodeInShards(dead_id, ResidencyEvent::Reason::NODE_EXPIRED,
                               std::chrono::system_clock::now());
  }
  return dead_nodes;
}

// =====================================================================
// External-KV writes
// =====================================================================

bool InMemoryMasterMetadataStore::RegisterExternalKvIfAlive(const std::string& node_id,
                                                            const std::vector<std::string>& hashes,
                                                            TierType tier) {
  std::unique_lock lock(meta_mutex_);
  if (!IsClientAliveLocked(node_id)) return false;
  for (const auto& hash : hashes) {
    external_kv_entries_[hash][node_id].insert(tier);
  }
  return true;
}

void InMemoryMasterMetadataStore::UnregisterExternalKv(const std::string& node_id,
                                                       const std::vector<std::string>& hashes,
                                                       TierType tier) {
  std::unique_lock lock(meta_mutex_);
  for (const auto& hash : hashes) {
    auto it = external_kv_entries_.find(hash);
    if (it == external_kv_entries_.end()) continue;
    auto node_it = it->second.find(node_id);
    if (node_it == it->second.end()) continue;
    node_it->second.erase(tier);
    if (node_it->second.empty()) it->second.erase(node_it);
    if (it->second.empty()) external_kv_entries_.erase(it);
  }
}

void InMemoryMasterMetadataStore::UnregisterExternalKvByTier(const std::string& node_id,
                                                             TierType tier) {
  std::unique_lock lock(meta_mutex_);
  auto it = external_kv_entries_.begin();
  while (it != external_kv_entries_.end()) {
    auto node_it = it->second.find(node_id);
    if (node_it != it->second.end()) {
      node_it->second.erase(tier);
      if (node_it->second.empty()) it->second.erase(node_it);
    }
    if (it->second.empty()) {
      it = external_kv_entries_.erase(it);
    } else {
      ++it;
    }
  }
}

void InMemoryMasterMetadataStore::UnregisterExternalKvByNode(const std::string& node_id) {
  std::unique_lock lock(meta_mutex_);
  RemoveExternalKvByNodeLocked(node_id);
}

std::size_t InMemoryMasterMetadataStore::GarbageCollectHits(
    std::chrono::system_clock::time_point cutoff) {
  std::unique_lock lock(meta_mutex_);
  std::size_t dropped = 0;
  auto it = external_kv_hits_.begin();
  while (it != external_kv_hits_.end()) {
    if (it->second.last_seen < cutoff) {
      it = external_kv_hits_.erase(it);
      ++dropped;
    } else {
      ++it;
    }
  }
  return dropped;
}

// =====================================================================
// Block reads
// =====================================================================

std::vector<Location> InMemoryMasterMetadataStore::LookupBlock(const std::string& key) const {
  auto& sh = shard_for(key);
  std::shared_lock lock(sh.mutex);
  auto it = sh.entries.find(key);
  if (it == sh.entries.end()) return {};
  return it->second.locations;
}

std::vector<Location> InMemoryMasterMetadataStore::LookupBlockForRouteGet(
    const std::string& key, const std::unordered_set<std::string>& exclude_nodes,
    std::chrono::system_clock::time_point now, std::chrono::system_clock::duration lease_duration) {
  auto& sh = shard_for(key);
  std::shared_lock lock(sh.mutex);
  auto it = sh.entries.find(key);
  if (it == sh.entries.end()) return {};

  std::vector<Location> out;
  for (const auto& loc : it->second.locations) {
    if (!exclude_nodes.empty() && exclude_nodes.count(loc.node_id)) continue;
    out.push_back(loc);
  }
  if (out.empty()) return out;
  it->second.RecordAccessAtomic(now);
  it->second.GrantLease(now, lease_duration);
  return out;
}

std::vector<std::vector<Location>> InMemoryMasterMetadataStore::BatchLookupBlockForRouteGet(
    const std::vector<std::string>& keys, const std::unordered_set<std::string>& exclude_nodes,
    std::chrono::system_clock::time_point now, std::chrono::system_clock::duration lease_duration) {
  std::vector<std::vector<Location>> out(keys.size());
  if (keys.empty()) return out;

  // Per-key body, shared across the single-key fast path and the grouped path.
  auto resolve_one = [&](Shard& sh, size_t i) {
    auto it = sh.entries.find(keys[i]);
    if (it == sh.entries.end()) return;
    auto& locs = out[i];
    for (const auto& loc : it->second.locations) {
      if (!exclude_nodes.empty() && exclude_nodes.count(loc.node_id)) continue;
      locs.push_back(loc);
    }
    if (locs.empty()) return;
    it->second.RecordAccessAtomic(now);
    it->second.GrantLease(now, lease_duration);
  };

  // Single-key fast path (RoutePut/RouteGet route through size-1 batches): skip
  // the per-shard grouping vectors and lock just the one shard.
  if (keys.size() == 1) {
    auto& sh = shard_for(keys[0]);
    std::shared_lock lock(sh.mutex);
    resolve_one(sh, 0);
    return out;
  }

  // Group key indices by shard so each shard's shared lock is taken once.
  std::vector<std::vector<size_t>> idx_by_shard(num_shards_);
  for (size_t i = 0; i < keys.size(); ++i) idx_by_shard[shard_index(keys[i])].push_back(i);
  for (size_t si = 0; si < num_shards_; ++si) {
    if (idx_by_shard[si].empty()) continue;
    auto& sh = shard_at(si);
    std::shared_lock lock(sh.mutex);
    for (size_t i : idx_by_shard[si]) resolve_one(sh, i);
  }
  return out;
}

void InMemoryMasterMetadataStore::RecordLocalReads(const std::vector<std::string>& keys,
                                                   std::chrono::system_clock::time_point now) {
  if (keys.empty()) return;
  // An access bump is atomic, so the shard's shared lock is enough.
  std::vector<std::vector<size_t>> idx_by_shard(num_shards_);
  for (size_t i = 0; i < keys.size(); ++i) idx_by_shard[shard_index(keys[i])].push_back(i);
  for (size_t si = 0; si < num_shards_; ++si) {
    if (idx_by_shard[si].empty()) continue;
    auto& sh = shard_at(si);
    std::shared_lock lock(sh.mutex);
    for (size_t i : idx_by_shard[si]) {
      auto it = sh.entries.find(keys[i]);
      if (it != sh.entries.end()) it->second.RecordAccessAtomic(now);
    }
  }
}

std::vector<bool> InMemoryMasterMetadataStore::BatchExistsBlock(
    const std::vector<std::string>& keys) const {
  std::vector<bool> results(keys.size(), false);
  if (keys.empty()) return results;

  // Single-key fast path (RoutePut/RouteGet route through size-1 batches): skip
  // the per-shard grouping vectors and lock just the one shard.
  if (keys.size() == 1) {
    auto& sh = shard_for(keys[0]);
    std::shared_lock lock(sh.mutex);
    auto it = sh.entries.find(keys[0]);
    results[0] = (it != sh.entries.end()) && !it->second.locations.empty();
    return results;
  }

  // Group key indices by shard so each shard's shared lock is taken once.
  std::vector<std::vector<size_t>> idx_by_shard(num_shards_);
  for (size_t i = 0; i < keys.size(); ++i) idx_by_shard[shard_index(keys[i])].push_back(i);
  for (size_t si = 0; si < num_shards_; ++si) {
    if (idx_by_shard[si].empty()) continue;
    auto& sh = shard_at(si);
    std::shared_lock lock(sh.mutex);
    for (size_t i : idx_by_shard[si]) {
      auto it = sh.entries.find(keys[i]);
      results[i] = (it != sh.entries.end()) && !it->second.locations.empty();
    }
  }
  return results;
}

std::map<NodeTierKey, std::vector<EvictionCandidate>>
InMemoryMasterMetadataStore::EnumerateEvictionCandidates(
    const std::vector<NodeTierKey>& buckets, EvictionOrder order, size_t max_per_bucket,
    std::chrono::system_clock::time_point now) const {
  std::map<NodeTierKey, std::vector<EvictionCandidate>> result;
  if (buckets.empty()) return result;

  // Requested buckets as a set for O(log n) membership during the scan.
  const std::set<NodeTierKey> wanted(buckets.begin(), buckets.end());

  // 1. Best-effort advisory scan: lock ONE shard at a time (not a global atomic
  //    snapshot). Candidates are re-validated downstream, so a concurrent apply
  //    on an already-scanned shard is harmless. No maintained LRU index — each
  //    shard scan reads its entries directly, so tie-timestamp candidates are
  //    never dropped (§2d, Option A). Policy-neutral: every eligible row is
  //    collected; the byte budget and victim choice live in the strategy. All
  //    shard locks are released before the sort/cap step below (hard
  //    constraint).
  for (size_t si = 0; si < num_shards_; ++si) {
    auto& sh = shard_at(si);
    std::shared_lock lock(sh.mutex);
    for (const auto& [key, entry] : sh.entries) {
      if (entry.IsLeased(now)) continue;
      const auto last_accessed = entry.GetLastAccessed();
      for (const auto& loc : entry.locations) {
        NodeTierKey ntk{loc.node_id, loc.tier};
        if (wanted.find(ntk) == wanted.end()) continue;
        EvictionCandidate c;
        c.key = key;
        c.location = loc;
        c.last_accessed_at = last_accessed;
        c.size = loc.size;
        result[ntk].push_back(std::move(c));
      }
    }
  }

  // 2. Honor the ordering hint and the per-bucket cap. For LRU, partial_sort
  //    is enough when a cap is set (an eviction tick is seconds, not a hot
  //    path). max_per_bucket == 0 means "no cap".
  const auto older_first = [](const EvictionCandidate& a, const EvictionCandidate& b) {
    return a.last_accessed_at < b.last_accessed_at;
  };
  for (auto& [ntk, candidates] : result) {
    const bool cap = max_per_bucket > 0 && candidates.size() > max_per_bucket;
    if (order == EvictionOrder::kLeastRecentlyAccessed) {
      if (cap) {
        std::partial_sort(candidates.begin(), candidates.begin() + max_per_bucket, candidates.end(),
                          older_first);
        candidates.resize(max_per_bucket);
      } else {
        std::sort(candidates.begin(), candidates.end(), older_first);
      }
    } else if (cap) {
      candidates.resize(max_per_bucket);
    }
  }
  return result;
}

// =====================================================================
// Client reads
// =====================================================================

std::optional<ClientRecord> InMemoryMasterMetadataStore::GetClient(
    const std::string& node_id) const {
  std::shared_lock lock(meta_mutex_);
  auto it = clients_.find(node_id);
  if (it == clients_.end()) return std::nullopt;
  return it->second;
}

bool InMemoryMasterMetadataStore::IsClientAlive(const std::string& node_id) const {
  std::shared_lock lock(meta_mutex_);
  return IsClientAliveLocked(node_id);
}

std::optional<std::string> InMemoryMasterMetadataStore::GetPeerAddress(
    const std::string& node_id) const {
  std::shared_lock lock(meta_mutex_);
  auto it = clients_.find(node_id);
  if (it == clients_.end()) return std::nullopt;
  return it->second.peer_address;
}

std::vector<ClientRecord> InMemoryMasterMetadataStore::ListAliveClients() const {
  std::shared_lock lock(meta_mutex_);
  std::vector<ClientRecord> result;
  for (const auto& [id, record] : clients_) {
    if (record.status == ClientStatus::ALIVE) result.push_back(record);
  }
  return result;
}

std::unordered_map<std::string, std::string> InMemoryMasterMetadataStore::GetAlivePeerView() const {
  std::shared_lock lock(meta_mutex_);
  std::unordered_map<std::string, std::string> view;
  view.reserve(clients_.size());
  for (const auto& [id, record] : clients_) {
    if (record.status != ClientStatus::ALIVE) continue;
    view.emplace(record.node_id, record.peer_address);
  }
  return view;
}

std::size_t InMemoryMasterMetadataStore::AliveClientCount() const {
  std::shared_lock lock(meta_mutex_);
  std::size_t count = 0;
  for (const auto& [id, record] : clients_) {
    if (record.status == ClientStatus::ALIVE) ++count;
  }
  return count;
}

std::vector<std::string> InMemoryMasterMetadataStore::GetClientTags(
    const std::string& node_id) const {
  std::shared_lock lock(meta_mutex_);
  auto it = clients_.find(node_id);
  if (it == clients_.end()) return {};
  return it->second.tags;
}

// =====================================================================
// External-KV reads
// =====================================================================

std::vector<NodeMatch> InMemoryMasterMetadataStore::MatchExternalKv(
    const std::vector<std::string>& hashes, bool count_as_hit,
    std::chrono::system_clock::time_point now) {
  // count_as_hit mutates external_kv_hits_, so take meta_mutex_'s exclusive lock
  // in that case; a pure read stays shared. This is the one formerly-shared path
  // that becomes exclusive on meta_mutex_ (§2a), but it's one acquisition per
  // RPC, not per hash. external_kv lives entirely in the meta domain, so this
  // never touches a block shard.
  std::unordered_map<std::string, std::map<TierType, std::vector<std::string>>> acc;

  auto match_into = [&]() {
    for (const auto& hash : hashes) {
      auto it = external_kv_entries_.find(hash);
      if (it == external_kv_entries_.end()) continue;
      for (const auto& [node_id, tiers] : it->second) {
        auto& by_tier = acc[node_id];
        for (TierType tier : tiers) by_tier[tier].push_back(hash);
      }
    }
  };

  if (count_as_hit) {
    std::unique_lock lock(meta_mutex_);
    match_into();
    // Increment each unique matched hash once and stamp last_seen = now.
    std::unordered_set<std::string> matched;
    for (const auto& [node_id, by_tier] : acc) {
      for (const auto& [tier, hs] : by_tier) {
        for (const auto& h : hs) matched.insert(h);
      }
    }
    for (const auto& h : matched) {
      auto& entry = external_kv_hits_[h];
      ++entry.count;
      if (entry.last_seen < now) entry.last_seen = now;
    }
  } else {
    std::shared_lock lock(meta_mutex_);
    match_into();
  }

  std::vector<NodeMatch> result;
  result.reserve(acc.size());
  for (auto& [node_id, by_tier] : acc) {
    NodeMatch m;
    m.node_id = node_id;
    m.hashes_by_tier = std::move(by_tier);
    result.push_back(std::move(m));
  }
  return result;
}

std::vector<ExternalKvHitCountEntry> InMemoryMasterMetadataStore::GetExternalKvHitCounts(
    const std::vector<std::string>& hashes) const {
  std::shared_lock lock(meta_mutex_);
  std::vector<ExternalKvHitCountEntry> out;
  std::unordered_set<std::string> seen;
  seen.reserve(hashes.size());
  for (const auto& hash : hashes) {
    if (!seen.insert(hash).second) continue;
    auto it = external_kv_hits_.find(hash);
    if (it == external_kv_hits_.end()) continue;
    out.push_back(ExternalKvHitCountEntry{hash, it->second.count});
  }
  return out;
}

std::size_t InMemoryMasterMetadataStore::GetExternalKvCount(const std::string& node_id) const {
  std::shared_lock lock(meta_mutex_);
  std::size_t count = 0;
  for (const auto& [hash, nodes] : external_kv_entries_) {
    (void)hash;
    if (nodes.count(node_id)) ++count;
  }
  return count;
}

}  // namespace mori::umbp
