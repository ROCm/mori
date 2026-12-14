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
#include "umbp/distributed/master/eviction_manager.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/grpc_limits.h"
#include "umbp/distributed/master/evict_strategy.h"
#include "umbp/distributed/master/master_metadata_store.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {

EvictionManager::EvictionManager(IMasterMetadataStore& store, const EvictionConfig& config,
                                 EvictKeyDispatcher* dispatcher,
                                 std::unique_ptr<MasterEvictStrategy> strategy)
    : store_(store),
      config_(config),
      dispatcher_(dispatcher),
      strategy_(strategy ? std::move(strategy) : std::make_unique<LruMasterEvictStrategy>()) {}

EvictionManager::~EvictionManager() { Stop(); }

void EvictionManager::SetPeerDriven(const std::string& node_id, bool peer_driven) {
  std::lock_guard<std::mutex> lock(peer_driven_mutex_);
  if (peer_driven) {
    if (peer_driven_.insert(node_id).second) {
      MORI_UMBP_INFO("[EvictionManager] node {} evicts for itself; no EvictKey rounds", node_id);
    }
  } else {
    peer_driven_.erase(node_id);
  }
}

bool EvictionManager::PeerDriven(const std::string& node_id) const {
  std::lock_guard<std::mutex> lock(peer_driven_mutex_);
  return peer_driven_.count(node_id) != 0;
}

std::vector<EvictionCandidate> SelectPeerEvictionCandidates(
    const IMasterMetadataStore& store, const std::string& node_id, TierType tier,
    const std::string& logical_tier, uint64_t bytes, size_t max_keys,
    std::chrono::system_clock::time_point now) {
  if (max_keys == 0 || max_keys > kMaxPeerEvictionCandidates) {
    max_keys = kMaxPeerEvictionCandidates;
  }
  const NodeTierKey bucket{node_id, tier};
  // A logical-tier filter drops rows after the store returns them, so it
  // cannot cap.
  auto by_bucket = store.EnumerateEvictionCandidates(
      {bucket}, EvictionOrder::kLeastRecentlyAccessed, logical_tier.empty() ? max_keys : 0, now);
  auto it = by_bucket.find(bucket);
  if (it == by_bucket.end()) return {};
  auto& rows = it->second;
  // The order is only a hint to the store.
  std::sort(rows.begin(), rows.end(),
            [](const auto& a, const auto& b) { return a.last_accessed_at < b.last_accessed_at; });
  std::vector<EvictionCandidate> out;
  uint64_t covered = 0;
  for (auto& row : rows) {
    if (out.size() >= max_keys || covered >= bytes) break;
    if (!logical_tier.empty() && row.location.logical_tier != logical_tier) continue;
    covered += row.size;
    out.push_back(std::move(row));
  }
  return out;
}

void EvictionManager::Start() {
  if (running_.load(std::memory_order_relaxed)) return;
  running_.store(true, std::memory_order_relaxed);
  thread_ = std::thread(&EvictionManager::EvictionLoop, this);
  MORI_UMBP_INFO(
      "[EvictionManager] Started (interval={}s, high={}, low={}, max_bytes_per_round={})",
      config_.check_interval.count(), config_.high_watermark, config_.low_watermark,
      config_.max_evict_bytes_per_round);
}

void EvictionManager::Stop() {
  if (!running_.load(std::memory_order_relaxed)) return;
  running_.store(false, std::memory_order_relaxed);
  cv_.notify_one();
  if (thread_.joinable()) thread_.join();
  MORI_UMBP_INFO("[EvictionManager] Stopped");
}

void EvictionManager::EvictionLoop() {
  while (running_.load(std::memory_order_relaxed)) {
    {
      std::unique_lock lock(cv_mutex_);
      cv_.wait_for(lock, config_.check_interval,
                   [this] { return !running_.load(std::memory_order_relaxed); });
    }
    if (!running_.load(std::memory_order_relaxed)) break;
    // A metadata-store hiccup (e.g. RESP transport error) must not kill the
    // eviction thread; log and retry on the next tick.
    try {
      RunOnce();
    } catch (const std::exception& e) {
      MORI_UMBP_ERROR("[EvictionManager] metadata-store error: {}", e.what());
    }
  }
}

// Master decides what to evict but the peer executes — master's view of the
// index only changes when the peer ships REMOVE events on the next heartbeat.
// This function picks victims and dispatches EvictKey to each peer via the
// dispatcher; master state itself is left untouched here.
void EvictionManager::RunOnce() {
  auto clients = store_.ListAliveClients();

  // Per-(node, tier) byte budget down to the LOW watermark.  The budget map's
  // keys double as the set of overloaded buckets to enumerate; the byte values
  // are handed to the strategy (never to the store) for the actual victim
  // decision.
  std::map<NodeTierKey, uint64_t> bytes_to_free;

  for (const auto& client : clients) {
    if (PeerDriven(client.node_id)) continue;
    for (const auto& [tier, cap] : client.tier_capacities) {
      // No tier is special-cased here any more (backend-agnostic refactor
      // Phase 4).  The old `if (tier == SSD) continue` existed because EvictKey
      // only ever reached the peer's DRAM allocator, so an SSD overload would
      // have evicted the DRAM copy of the key instead; since Phase 3 EvictKey
      // fans out to every backend by key, so an overloaded medium evicts from
      // the medium that is actually overloaded.
      if (cap.total_bytes == 0) continue;
      uint64_t used = cap.total_bytes - cap.available_bytes;
      double usage = static_cast<double>(used) / static_cast<double>(cap.total_bytes);
      if (usage >= config_.high_watermark) {
        auto target_used =
            static_cast<uint64_t>(static_cast<double>(cap.total_bytes) * config_.low_watermark);
        if (used > target_used) {
          bytes_to_free[{client.node_id, tier}] += used - target_used;
        }
      }
    }
  }

  if (bytes_to_free.empty()) return;

  // A round frees each bucket's overage in bytes, optionally capped per round.
  if (config_.max_evict_bytes_per_round > 0) {
    for (auto& [ntk, bytes] : bytes_to_free) {
      bytes = std::min(bytes, config_.max_evict_bytes_per_round);
    }
  }
  uint64_t budget_total = 0;
  for (const auto& [ntk, bytes] : bytes_to_free) budget_total += bytes;
  MORI_UMBP_INFO("[EvictionManager] {} overloaded node-tiers detected, {} bytes to free",
                 bytes_to_free.size(), budget_total);

  // Ask the store for eviction-eligible candidates in the overloaded buckets.
  // The store is policy-neutral: it returns rows ordered by the hint (LRU here,
  // so an indexed backend can push the ordering down) but makes no eviction
  // decision and never sees the byte budget; the strategy trims to it, so
  // there is no row cap.
  std::vector<NodeTierKey> buckets;
  buckets.reserve(bytes_to_free.size());
  for (const auto& [ntk, _bytes] : bytes_to_free) buckets.push_back(ntk);

  auto candidates_by_bucket =
      store_.EnumerateEvictionCandidates(buckets, EvictionOrder::kLeastRecentlyAccessed,
                                         /*max_per_bucket=*/0, std::chrono::system_clock::now());
  if (candidates_by_bucket.empty()) {
    MORI_UMBP_DEBUG("[EvictionManager] No eviction candidates found");
    return;
  }

  // Flatten the candidates and translate the per-(node, tier) byte budget into
  // the strategy's shape, then let the strategy pick victims (default LRU),
  // grouped by node so each peer gets a single EvictKey.  Victims keep their
  // tier, so the peer frees the copy that is over budget.
  std::vector<EvictionCandidate> candidates;
  for (auto& [bucket, rows] : candidates_by_bucket) {
    for (auto& c : rows) candidates.push_back(std::move(c));
  }
  std::unordered_map<std::string, std::map<TierType, int64_t>> strategy_budget;
  for (const auto& [ntk, bytes] : bytes_to_free) {
    strategy_budget[ntk.node_id][ntk.tier] = static_cast<int64_t>(bytes);
  }

  auto per_node_victims =
      strategy_->SelectVictims(std::move(candidates), std::move(strategy_budget));

  size_t selected = 0;
  for (const auto& [node_id, victims] : per_node_victims) selected += victims.size();

  if (selected == 0) return;

  MORI_UMBP_INFO("[EvictionManager] Selected {} victims across {} nodes", selected,
                 per_node_victims.size());

  // Look up peer addresses once per dispatch round.  ClientRegistry
  // owns the (node_id -> peer_address) mapping; we can't ship an
  // EvictKey to a node that has dropped out.
  std::unordered_map<std::string, std::string> node_to_peer;
  for (const auto& client : clients) node_to_peer[client.node_id] = client.peer_address;
  // Victims a peer kept for a lease this master did not know of (a lookup
  // on that node, a reader's): leased here as long, so the next round skips
  // them and picks the next keys instead of being refused again.
  EvictKeyDispatcher::LeasedKeys leased;

  for (auto& [node_id, victims] : per_node_victims) {
    auto it = node_to_peer.find(node_id);
    if (it == node_to_peer.end() || it->second.empty()) {
      MORI_UMBP_WARN("[EvictionManager] no peer_address for node={} — skipping {} keys", node_id,
                     victims.size());
      continue;
    }
    if (dispatcher_ == nullptr) {
      MORI_UMBP_DEBUG("[EvictionManager] dispatcher unset; would EvictKey on node={} ({} keys)",
                      node_id, victims.size());
      continue;
    }
    // Chunked to the shared gRPC message limit.  An eviction round frees a
    // FRACTION of the tier, so the victim list grows with the deployment while
    // the limit does not: at 512 GiB a round selected 155,157 keys, which is
    // 18.7 MB of `repeated string` and was refused whole on all 81 rounds --
    // protobuf has no partial delivery, so being over the limit freed nothing
    // rather than freeing most of it, and the tier could not un-fill itself.
    //
    // Splitting is safe in a way that most batch APIs are not: peer Evict is
    // idempotent, master state is unchanged here (REMOVE events on the peer's
    // next heartbeat are what shrink the index), and a chunk that fails is
    // retried next round.  So N chunks reach the same state as one message
    // would have, and a partial round still makes progress.
    // The one-byte tier per key fits in GrpcMaxItemsPerBatch's item overhead.
    std::vector<std::string> keys;
    keys.reserve(victims.size());
    for (const auto& victim : victims) keys.push_back(victim.key);
    size_t sent = 0;
    size_t chunks = 0;
    while (sent < victims.size()) {
      const size_t take = GrpcMaxItemsPerBatch(keys, sent);
      std::vector<EvictionVictim> chunk(std::make_move_iterator(victims.begin() + sent),
                                        std::make_move_iterator(victims.begin() + sent + take));
      sent += take;
      ++chunks;
      auto kept = dispatcher_->DispatchEvictKey(node_id, it->second, std::move(chunk));
      leased.insert(leased.end(), std::make_move_iterator(kept.begin()),
                    std::make_move_iterator(kept.end()));
    }
    if (chunks > 1) {
      MORI_UMBP_DEBUG("[EvictionManager] node={} {} keys dispatched in {} chunks", node_id,
                      victims.size(), chunks);
    }
  }
  if (lease_feedback_ && !leased.empty()) {
    MORI_UMBP_DEBUG("[EvictionManager] {} victims kept for a lease; leased here as long",
                    leased.size());
    store_.ExtendLeases(leased, std::chrono::system_clock::now());
  }
}

}  // namespace mori::umbp
