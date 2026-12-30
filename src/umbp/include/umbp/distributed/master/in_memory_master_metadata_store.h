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

// Two lock domains (NOT one global mutex):
//   - meta_mutex_ (shared_mutex) guards client records, external-kv locations,
//     and per-hash hit counts (former ClientRegistry / ExternalKvBlockIndex /
//     ExternalKvHitIndex state).
//   - The block index (former GlobalBlockIndex) is split into
//     UMBP_MASTER_INDEX_SHARDS key-hashed shards, each with its own mutex; a
//     key's forward entry and its reverse-index membership share a shard. A
//     heartbeat's events only lock the shards they hash into, so readers on
//     other shards never block behind a large apply — this restores PR #440's
//     per-shard heartbeat concurrency that a single mutex would serialize away.
// Cross-domain writes (ApplyHeartbeat / UnregisterClient / ExpireStaleClients)
// run the meta section then the block section, meta first, WITHOUT nesting the
// locks — atomic within each domain but NOT globally atomic. See the atomicity
// contract in master_metadata_store.h.
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "umbp/distributed/master/master_metadata_store.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {

class InMemoryMasterMetadataStore : public IMasterMetadataStore {
 public:
  // Reads UMBP_MASTER_INDEX_SHARDS once and builds that many block shards
  // (default 32, clamped to [1, 4096]; 1 reproduces the old single-lock block
  // index). See IndexShardCount() in the .cpp.
  InMemoryMasterMetadataStore();
  ~InMemoryMasterMetadataStore() override = default;

  InMemoryMasterMetadataStore(const InMemoryMasterMetadataStore&) = delete;
  InMemoryMasterMetadataStore& operator=(const InMemoryMasterMetadataStore&) = delete;

  void SetBlocksGoneObserver(BlocksGoneObserver observer,
                             std::function<bool()> listening = {}) override {
    blocks_gone_ = std::move(observer);
    blocks_gone_listening_ = std::move(listening);
  }
  void SetBlocksStoredObserver(BlocksStoredObserver observer,
                               std::function<bool()> listening = {}) override {
    blocks_stored_ = std::move(observer);
    blocks_stored_listening_ = std::move(listening);
  }

  // --- Cross-store writes ---
  bool RegisterClient(const ClientRegistration& registration,
                      std::chrono::system_clock::time_point now,
                      std::chrono::system_clock::duration stale_after) override;
  void UnregisterClient(const std::string& node_id) override;
  HeartbeatResult ApplyHeartbeat(
      const std::string& node_id, uint64_t seq, std::chrono::system_clock::time_point now,
      const std::map<TierType, TierCapacity>& caps, const std::vector<KvEvent>& events,
      bool is_full_sync,
      const std::map<std::string, LogicalTierCapacity>& logical_caps = {}) override;
  std::vector<std::string> ExpireStaleClients(std::chrono::system_clock::time_point cutoff,
                                              const std::vector<std::string>& gone = {}) override;

  // --- External-KV writes ---
  bool RegisterExternalKvIfAlive(const std::string& node_id, const std::vector<std::string>& hashes,
                                 TierType tier) override;
  void UnregisterExternalKv(const std::string& node_id, const std::vector<std::string>& hashes,
                            TierType tier) override;
  void UnregisterExternalKvByTier(const std::string& node_id, TierType tier) override;
  void UnregisterExternalKvByNode(const std::string& node_id) override;
  std::size_t GarbageCollectHits(std::chrono::system_clock::time_point cutoff) override;

  // --- Block reads ---
  std::vector<Location> LookupBlock(const std::string& key) const override;
  std::vector<Location> LookupBlockForRouteGet(
      const std::string& key, const std::unordered_set<std::string>& exclude_nodes,
      std::chrono::system_clock::time_point now,
      std::chrono::system_clock::duration lease_duration) override;
  std::vector<std::vector<Location>> BatchLookupBlockForRouteGet(
      const std::vector<std::string>& keys, const std::unordered_set<std::string>& exclude_nodes,
      std::chrono::system_clock::time_point now,
      std::chrono::system_clock::duration lease_duration) override;
  void RecordLocalReads(const std::vector<std::string>& keys,
                        std::chrono::system_clock::time_point now) override;
  std::vector<bool> BatchExistsBlock(const std::vector<std::string>& keys) const override;
  std::map<NodeTierKey, std::vector<EvictionCandidate>> EnumerateEvictionCandidates(
      const std::vector<NodeTierKey>& buckets, EvictionOrder order, size_t max_per_bucket,
      std::chrono::system_clock::time_point now) const override;

  // --- Client reads ---
  std::optional<ClientRecord> GetClient(const std::string& node_id) const override;
  bool IsClientAlive(const std::string& node_id) const override;
  std::optional<std::string> GetPeerAddress(const std::string& node_id) const override;
  std::vector<ClientRecord> ListAliveClients() const override;
  std::unordered_map<std::string, std::string> GetAlivePeerView() const override;
  std::size_t AliveClientCount() const override;
  std::vector<std::string> GetClientTags(const std::string& node_id) const override;

  // --- External-KV reads ---
  std::vector<NodeMatch> MatchExternalKv(const std::vector<std::string>& hashes, bool count_as_hit,
                                         std::chrono::system_clock::time_point now) override;
  std::vector<ExternalKvHitCountEntry> GetExternalKvHitCounts(
      const std::vector<std::string>& hashes) const override;
  std::size_t GetExternalKvCount(const std::string& node_id) const override;

 private:
  // Atomic lease and access updates let RouteGet hold only a shared shard lock.
  struct BlockEntry {
    explicit BlockEntry(std::chrono::system_clock::time_point now)
        : metrics{now}, last_accessed_rep(now.time_since_epoch().count()) {}

    std::vector<Location> locations;
    // Only creation time is immutable. Inspection reads recency and count from the atomics.
    struct {
      const std::chrono::system_clock::time_point created_at;
    } metrics;
    std::atomic<int64_t> lease_expiry_rep{0};
    std::atomic<int64_t> last_accessed_rep;
    std::atomic<uint64_t> atomic_access_count{0};

    void GrantLease(std::chrono::system_clock::time_point now,
                    std::chrono::system_clock::duration duration) {
      auto expiry = now + duration;
      lease_expiry_rep.store(expiry.time_since_epoch().count(), std::memory_order_release);
    }

    bool IsLeased(std::chrono::system_clock::time_point now) const {
      return lease_expiry_rep.load(std::memory_order_acquire) > now.time_since_epoch().count();
    }

    void RecordAccessAtomic(std::chrono::system_clock::time_point now) {
      last_accessed_rep.store(now.time_since_epoch().count(), std::memory_order_release);
      atomic_access_count.fetch_add(1, std::memory_order_relaxed);
    }

    std::chrono::system_clock::time_point GetLastAccessed() const {
      auto rep = last_accessed_rep.load(std::memory_order_acquire);
      return std::chrono::system_clock::time_point(std::chrono::system_clock::duration(rep));
    }
  };

  // Garbage collection compares last_seen with a system_clock cutoff.
  struct HitEntry {
    uint64_t count = 0;
    std::chrono::system_clock::time_point last_seen;
  };

  // One independently-locked partition of the block key space. A key lives in
  // exactly one shard (chosen by hash), so its forward entry and its
  // reverse-index membership are always co-located under the same lock.
  struct Shard {
    mutable std::shared_mutex mutex;
    std::unordered_map<std::string, BlockEntry> entries;
    // Reverse index (shard-local) node_id -> this shard's keys the node owns,
    // so node-scoped removal skips a full scan.
    std::unordered_map<std::string, std::unordered_set<std::string>> node_to_keys;
    std::unordered_map<std::string, uint64_t> full_sync;  // the newest seen of each node
  };

  size_t shard_index(std::string_view key) const {
    return std::hash<std::string_view>{}(key) % num_shards_;
  }
  Shard& shard_at(size_t i) const { return *shards_[i]; }
  Shard& shard_for(std::string_view key) const { return shard_at(shard_index(key)); }

  // --- Block-index writes: acquire the relevant shard lock(s) internally.
  // Callers MUST NOT hold meta_mutex_ when calling these (see the cross-domain
  // write contract in master_metadata_store.h) ---
  size_t ApplyEventsToShards(const std::string& node_id, const std::vector<KvEvent>& events,
                             std::chrono::system_clock::time_point now);
  void ReplaceNodeLocationsInShards(const std::string& node_id, const std::vector<KvEvent>& adds,
                                    std::chrono::system_clock::time_point now, uint64_t full_sync);
  // Leaves nothing to a full sync older than `full_sync`. Without one the caller holds
  // node_wipe_mutex_ alone, and none is being applied.
  void RemoveBlocksByNodeInShards(const std::string& node_id, uint64_t full_sync = 0);

  // --- Single-shard block helpers (caller MUST hold that shard's unique lock).
  // Static members so they can name the private Shard / BlockEntry types. ---
  // Apply one ADD/REMOVE to a shard; returns 1 iff a location was mutated (a
  // duplicate ADD is an idempotent no-op that does NOT count).
  // With `gone`, a key that lost its last location is appended to it.
  static size_t ApplyAddOrRemoveLocked(Shard& shard, const std::string& node_id, const KvEvent& ev,
                                       std::chrono::system_clock::time_point now,
                                       std::vector<std::string>* gone = nullptr);
  // Drop every location owned by node_id in one shard, driven by the shard-local
  // reverse index (O(node's keys in this shard), not a full scan).
  static void RemoveNodeLocationsLocked(Shard& shard, const std::string& node_id,
                                        const std::unordered_set<std::string>& retained = {},
                                        std::vector<std::string>* gone = nullptr);

  // --- Meta-domain locked helpers (caller MUST hold meta_mutex_'s unique lock
  // for the mutators, shared for IsClientAliveLocked) ---
  void RemoveExternalKvByNodeLocked(const std::string& node_id);
  bool IsClientAliveLocked(const std::string& node_id) const;

  // Held exclusively from marking a node gone until its keys are wiped, and
  // shared while one registers or sends a full sync.  A node reports its keys the
  // moment it learns that it was expired; a wipe still running would drop them,
  // and nothing would ever report them again.  Taken before meta_mutex_.
  std::shared_mutex node_wipe_mutex_;

  // Meta domain: client records + external-kv locations + per-hash hit counts.
  mutable std::shared_mutex meta_mutex_;

  std::unordered_map<std::string, ClientRecord> clients_;
  uint64_t full_syncs_ = 0;  // numbers them, in the order in which they came

  // External-KV locations (from ExternalKvBlockIndex): hash -> node -> tier-set.
  // Keyed hash-first so MatchExternalKv (the hot RPC path) stays O(1) per hash.
  std::unordered_map<std::string, std::unordered_map<std::string, std::set<TierType>>>
      external_kv_entries_;

  std::unordered_map<std::string, HitEntry> external_kv_hits_;

  // Block domain: key-hashed shards, each independently locked.
  const size_t num_shards_;
  std::vector<std::unique_ptr<Shard>> shards_;

  // Told the keys whose last location went, after the shard locks are
  // released. Set before the store is used; null: nobody asked.
  BlocksGoneObserver blocks_gone_;
  std::function<bool()> blocks_gone_listening_;
  // Whether the keys that lose their last location in this change are to be
  // gathered for the observer.
  bool NotesBlocksGone() const {
    return blocks_gone_ && (!blocks_gone_listening_ || blocks_gone_listening_());
  }
  // Likewise the keys a node is said to have.
  BlocksStoredObserver blocks_stored_;
  std::function<bool()> blocks_stored_listening_;
  void NoteBlocksStored(const std::string& node_id, const std::vector<KvEvent>& events) const;
};

}  // namespace mori::umbp
