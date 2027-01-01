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
#include "umbp/distributed/routing/router.h"

#include <algorithm>
#include <unordered_map>

#include "mori/utils/mori_log.hpp"

namespace mori::umbp {

Router::Router(IMasterMetadataStore& store, std::unique_ptr<RouteGetStrategy> get_strategy,
               std::unique_ptr<RoutePutStrategy> put_strategy)
    : store_(store) {
  // Default to locality-preferring: a requester that already holds a replica
  // reads its own copy instead of RDMA-ing a peer's.  Callers can still inject
  // RandomRouteGetStrategy (or any other) via config_.get_strategy.
  get_strategy_ =
      get_strategy ? std::move(get_strategy) : std::make_unique<LocalPreferringRouteGetStrategy>();
  put_strategy_ = put_strategy ? std::move(put_strategy)
                               : std::make_unique<ConfigurableRoutePutStrategy>(
                                     ConfigurableRoutePutStrategy::SelectAlgo::kMostAvailable,
                                     ConfigurableRoutePutStrategy::NodeAffinity::kNone);
}

std::optional<RouteGetResolution> Router::RouteGet(
    const std::string& key, const std::string& node_id,
    const std::unordered_set<std::string>& exclude_nodes) {
  auto results = BatchRouteGet({key}, node_id, exclude_nodes);
  return std::move(results.front());
}

std::optional<RoutePutResult> Router::RoutePut(
    const std::string& key, const std::string& node_id, uint64_t block_size,
    const std::unordered_set<std::string>& exclude_nodes) {
  auto results = BatchRoutePut({key}, node_id, {block_size}, exclude_nodes);
  return std::move(results.front());
}

std::vector<std::optional<RoutePutResult>> Router::BatchRoutePut(
    const std::vector<std::string>& keys, const std::string& node_id,
    const std::vector<uint64_t>& block_sizes,
    const std::unordered_set<std::string>& exclude_nodes) {
  // SelectBatch applies dedup + projected capacity on this batch-local snapshot;
  // the peer allocator stays the final ENOSPC arbiter. A keys/block_sizes length
  // mismatch is logged as a MORI ERROR and yields an all-nullopt result
  // (best-effort: no throw, every key reads as unroutable).
  auto exists_mask = store_.BatchExistsBlock(keys);
  auto candidates = store_.ListAliveClients();
  return put_strategy_->SelectBatch(node_id, block_sizes, exists_mask, std::move(candidates),
                                    exclude_nodes);
}

std::vector<std::optional<RouteGetResolution>> Router::BatchRouteGet(
    const std::vector<std::string>& keys, const std::string& node_id,
    const std::unordered_set<std::string>& exclude_nodes) {
  std::vector<std::optional<RouteGetResolution>> results(keys.size());

  // Lightweight membership view (no capacity): an O(nodes) copy of just the
  // node->peer pairs, far cheaper than ListAliveClients' full per-node records.
  // Snapshot once for the whole batch — the master assumes it is stable for
  // the duration of one BatchRouteGet.
  auto node_to_peer = store_.GetAlivePeerView();

  auto all_locs = store_.BatchLookupBlockForRouteGet(
      keys, exclude_nodes, std::chrono::system_clock::now(), lease_duration_);
  // One virtual dispatch for the whole batch; empty (unrouted) entries are
  // skipped inside BatchSelect and left as a default Location.
  auto selected_all = get_strategy_->BatchSelect(all_locs, node_id);
  for (size_t i = 0; i < keys.size(); ++i) {
    auto& locations = all_locs[i];
    if (locations.empty()) {
      MORI_UMBP_DEBUG(
          "[Router] BatchRouteGet key='{}': not routed (missing or every replica excluded)",
          keys[i]);
      continue;
    }
    Location selected = selected_all[i];
    auto it = node_to_peer.find(selected.node_id);
    if (it == node_to_peer.end()) {
      // The node is gone and its locations are about to go.
      const auto alive = std::find_if(locations.begin(), locations.end(), [&](const Location& l) {
        return node_to_peer.count(l.node_id) != 0;
      });
      if (alive == locations.end()) continue;
      selected = *alive;
      it = node_to_peer.find(selected.node_id);
    }

    RouteGetResolution out;
    out.location = selected;
    out.peer_address = it->second;
    MORI_UMBP_DEBUG("[Router] BatchRouteGet key='{}': selected node={}, tier={}, size={}", keys[i],
                    selected.node_id, TierTypeName(selected.tier), selected.size);
    results[i] = std::move(out);
  }
  return results;
}

}  // namespace mori::umbp
