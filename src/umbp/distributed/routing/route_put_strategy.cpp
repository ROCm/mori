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
#include "umbp/distributed/routing/route_put_strategy.h"

#include <algorithm>
#include <array>
#include <random>
#include <sstream>

#include "mori/utils/mori_log.hpp"

namespace mori::umbp {

// ---------------------------------------------------------------------------
//  Internal helpers (logging, tier order, projected-capacity deduction)
// ---------------------------------------------------------------------------
namespace {

// One placement candidate: a (node, tier) pair with room for the block.
//
// There is no tier order.  The former kPutTierOrder = {HBM, DRAM} (with SSD
// excluded as a non-direct-put target) was deleted in the backend-agnostic
// refactor Phase 4 rather than reimplemented: every medium is currently
// equivalent, so a tier a node advertises capacity for is a tier it accepts
// puts on.  Re-introducing "this medium takes no direct puts" — which SSD will
// need when it returns as an SsdBackend — means the backend advertising it
// itself, not a tier list here.
struct PlacementSlot {
  size_t index;  // into `candidates`
  TierType tier;
  std::string logical_tier;
  uint64_t available;
};

uint64_t AllocatableBytes(const TierCapacity& capacity) {
  if (capacity.max_allocatable_bytes == 0) return capacity.available_bytes;
  return std::min(capacity.available_bytes, capacity.max_allocatable_bytes);
}

std::string JoinStrings(const std::vector<std::string>& items) {
  if (items.empty()) return "";
  std::ostringstream oss;
  bool first = true;
  for (const auto& item : items) {
    if (!first) oss << ", ";
    first = false;
    oss << item;
  }
  return oss.str();
}

std::string FormatExcludeSet(const std::unordered_set<std::string>& exclude_nodes) {
  if (exclude_nodes.empty()) return "<none>";
  std::vector<std::string> nodes;
  nodes.reserve(exclude_nodes.size());
  for (const auto& node : exclude_nodes) nodes.push_back(node);
  std::sort(nodes.begin(), nodes.end());
  return JoinStrings(nodes);
}

std::string SummarizeClientTiers(const std::vector<ClientRecord>& alive_clients) {
  if (alive_clients.empty()) return "<no-alive-clients>";
  std::vector<std::string> summaries;
  summaries.reserve(alive_clients.size());
  for (const auto& client : alive_clients) {
    std::ostringstream tiers;
    bool first = true;
    for (const auto& kv : client.tier_capacities) {
      if (!first) tiers << ", ";
      first = false;
      tiers << TierTypeName(kv.first) << '=' << kv.second.available_bytes;
    }
    if (first) tiers << "<no-tiers>";
    summaries.push_back(client.node_id + "[" + tiers.str() + "]");
  }
  std::sort(summaries.begin(), summaries.end());
  return JoinStrings(summaries);
}

// A put-eligible tier with room; with @p honor_floor, also not under its min_object_bytes.
bool TakesObject(const LogicalTierCapacity& logical, uint64_t block_size, bool honor_floor) {
  return logical.put_eligible && AllocatableBytes(logical.capacity) >= block_size &&
         !(honor_floor && block_size < logical.min_object_bytes);
}

// Whether any target takes @p block_size above its floor; if none does, floors are ignored.
bool AnyTargetAboveFloor(const std::vector<ClientRecord>& candidates, uint64_t block_size,
                         const std::unordered_set<std::string>& exclude_nodes) {
  for (const auto& client : candidates) {
    if (exclude_nodes.count(client.node_id)) continue;
    if (client.logical_tier_capacities.empty()) {
      for (const auto& [tier, cap] : client.tier_capacities) {
        if (AllocatableBytes(cap) >= block_size) return true;
      }
    }
    for (const auto& [name, logical] : client.logical_tier_capacities) {
      if (TakesObject(logical, block_size, true)) return true;
    }
  }
  return false;
}

// Indices of candidates that can fit block_size on a single @p tier.
// Every (node, tier) pair that can hold `block_size`.  tier_capacities is a
// std::map, so the pairs come out in ascending TierType per node — the order is
// deterministic, which keeps most-available tie-breaks reproducible.
std::vector<PlacementSlot> CollectEligibleSlots(
    const std::vector<ClientRecord>& candidates, uint64_t block_size, bool honor_floor,
    const std::unordered_set<std::string>& exclude_nodes) {
  std::vector<PlacementSlot> slots;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto& client = candidates[i];
    if (exclude_nodes.count(client.node_id)) continue;
    if (!client.logical_tier_capacities.empty()) {
      for (const auto& [name, logical] : client.logical_tier_capacities) {
        if (!TakesObject(logical, block_size, honor_floor)) continue;
        slots.push_back({i, logical.representative_tier, name, logical.capacity.available_bytes});
      }
    } else {
      for (const auto& [tier, cap] : client.tier_capacities) {
        if (AllocatableBytes(cap) < block_size) continue;
        slots.push_back({i, tier, {}, cap.available_bytes});
      }
    }
  }
  return slots;
}

// UMBP_ROUTE_PUT_ROOM=entry_tier.  A node's tier that takes puts reports the free space of every
// tier it can spill into, so a large disk draws the puts and the memory above it has to push a
// block down for each of them, while the memory of a node with a small disk stays empty.  Weigh
// the tier's own free space instead, among the nodes that need not drop a block for a new one:
// those with room below it, or, with nothing below, with a good part of it free.  If there is no
// such node, the slots stay as they are.
void WeighEntryTiers(const std::vector<ClientRecord>& candidates,
                     std::vector<PlacementSlot>* slots) {
  constexpr uint64_t kFullBelow = 20;  // under 1/20 free a tier below counts as full
  constexpr uint64_t kFreeAlone = 4;   // over 1/4 free is above any watermark band
  std::vector<PlacementSlot> roomy;
  for (PlacementSlot slot : *slots) {
    const ClientRecord& client = candidates[slot.index];
    uint64_t total = 0;
    uint64_t below = 0;
    uint64_t below_free = 0;
    if (slot.logical_tier.empty()) {
      const auto tier = client.tier_capacities.find(slot.tier);
      if (tier != client.tier_capacities.end()) total = tier->second.total_bytes;
    } else {
      total = client.logical_tier_capacities.at(slot.logical_tier).capacity.total_bytes;
      for (const auto& [name, logical] : client.logical_tier_capacities) {
        if (logical.put_eligible) continue;
        below += logical.capacity.total_bytes;
        below_free += logical.capacity.available_bytes;
      }
    }
    const uint64_t own_free = slot.available - std::min(slot.available, below_free);
    const uint64_t own_total = total - std::min(total, below);
    if (below != 0 ? below_free < below / kFullBelow : own_free < own_total / kFreeAlone) continue;
    slot.available = own_free + 1;  // never all zero
    roomy.push_back(std::move(slot));
  }
  if (!roomy.empty()) *slots = std::move(roomy);
}

RoutePutResult MakeRouted(const ClientRecord& client, TierType tier,
                          std::string logical_tier = {}) {
  return RoutePutResult{
      .outcome = RoutePutOutcome::kRouted,
      .node_id = client.node_id,
      .peer_address = client.peer_address,
      .tier = tier,
      .logical_tier = std::move(logical_tier),
  };
}

// Available bytes for @p node_id on @p tier in the (projected) candidates copy;
// 0 when the node or tier is absent.  Used only to report the pre-deduction
// figure in the routed INFO log.
uint64_t LookupAvailableBytes(const std::vector<ClientRecord>& candidates,
                              const std::string& node_id, TierType tier,
                              const std::string& logical_tier) {
  auto client_it = std::find_if(candidates.begin(), candidates.end(),
                                [&](const ClientRecord& c) { return c.node_id == node_id; });
  if (client_it == candidates.end()) return 0;
  if (!logical_tier.empty()) {
    auto logical_it = client_it->logical_tier_capacities.find(logical_tier);
    return logical_it == client_it->logical_tier_capacities.end()
               ? 0
               : logical_it->second.capacity.available_bytes;
  }
  auto tier_it = client_it->tier_capacities.find(tier);
  if (tier_it == client_it->tier_capacities.end()) return 0;
  return tier_it->second.available_bytes;
}

// Deduct a routed pick's @p block_size from the batch-local @p candidates copy
// so later entries in the same batch see the reservation.  A routed result
// always names a node/tier that exists here with enough room; a violation means
// the selector's contract is broken.  Best-effort: on a violation log a MORI
// ERROR and return false (caller drops the route, treats the key as unroutable)
// instead of crashing.  Returns true after a successful deduction.
bool ApplyProjectedDeduction(std::vector<ClientRecord>& candidates, const RoutePutResult& result,
                             uint64_t block_size) {
  auto client_it = std::find_if(candidates.begin(), candidates.end(),
                                [&](const ClientRecord& c) { return c.node_id == result.node_id; });
  if (client_it == candidates.end()) {
    MORI_UMBP_ERROR("[RoutePutStrategy] projected-deduction: selected node not in candidates: {}",
                    result.node_id);
    return false;
  }
  if (!result.logical_tier.empty()) {
    auto logical_it = client_it->logical_tier_capacities.find(result.logical_tier);
    if (logical_it == client_it->logical_tier_capacities.end() ||
        logical_it->second.capacity.available_bytes < block_size) {
      MORI_UMBP_ERROR(
          "[RoutePutStrategy] projected-deduction: selected logical tier absent/full on node {}",
          result.node_id);
      return false;
    }
    logical_it->second.capacity.available_bytes -= block_size;
    return true;
  }
  auto tier_it = client_it->tier_capacities.find(result.tier);
  if (tier_it == client_it->tier_capacities.end()) {
    MORI_UMBP_ERROR("[RoutePutStrategy] projected-deduction: selected tier absent on node {}",
                    result.node_id);
    return false;
  }
  if (tier_it->second.available_bytes < block_size) {
    MORI_UMBP_ERROR("[RoutePutStrategy] projected-deduction: capacity underflow on node {}",
                    result.node_id);
    return false;
  }
  tier_it->second.available_bytes -= block_size;
  return true;
}

// Use this only when no tier can place the value now.  An offset_allocator SSD
// tier reports its largest free range as max_allocatable_bytes.  Such a tier
// can have enough free bytes but no free range for the value.  Only the owner
// can start the eviction that makes a free range: a refused write records a
// need, and the need starts one eviction pass.  So send the value to the SSD
// tier with the most free bytes.  Then a retry can fit.  But a free range does
// not help a value over object_limit_bytes (the staging buffer, or the largest
// single backend), so skip a tier with a lower limit.  Also skip an older peer,
// which does not report the limit (0).  Do not do this for a DRAM or HBM tier.
// For those tiers, max_allocatable_bytes is the limit of the largest single
// backend.
std::optional<RoutePutResult> SelectSsdForReclaim(
    const std::vector<ClientRecord>& candidates, uint64_t block_size, bool honor_floor,
    const std::unordered_set<std::string>& exclude_nodes) {
  const ClientRecord* best = nullptr;
  TierType best_tier = TierType::UNKNOWN;
  std::string best_logical;
  uint64_t best_available = 0;
  const auto consider = [&](const ClientRecord& client, TierType tier, const std::string& logical,
                            const TierCapacity& cap) {
    const uint64_t available = cap.available_bytes;
    if (tier != TierType::SSD || available < block_size || cap.object_limit_bytes < block_size ||
        available <= best_available) {
      return;
    }
    best = &client;
    best_tier = tier;
    best_logical = logical;
    best_available = available;
  };
  for (const auto& client : candidates) {
    if (exclude_nodes.count(client.node_id)) continue;
    if (!client.logical_tier_capacities.empty()) {
      for (const auto& [name, logical] : client.logical_tier_capacities) {
        if (!logical.put_eligible || (honor_floor && block_size < logical.min_object_bytes)) {
          continue;
        }
        consider(client, logical.representative_tier, name, logical.capacity);
      }
    } else {
      for (const auto& [tier, cap] : client.tier_capacities) {
        consider(client, tier, {}, cap);
      }
    }
  }
  if (best == nullptr) return std::nullopt;
  return MakeRouted(*best, best_tier, best_logical);
}

}  // namespace

ConfigurableRoutePutStrategy::ConfigurableRoutePutStrategy(SelectAlgo algo, NodeAffinity affinity,
                                                           PutRoom room)
    : algo_(algo), affinity_(affinity), room_(room) {}

ConfigurableRoutePutStrategy::ConfigurableRoutePutStrategy(SelectAlgo algo, NodeAffinity affinity,
                                                           uint64_t rng_seed, PutRoom room)
    : algo_(algo), affinity_(affinity), room_(room), seeded_(true), rng_(rng_seed) {}

std::string ConfigurableRoutePutStrategy::Describe() const {
  std::string out = (algo_ == SelectAlgo::kRandom) ? "random" : "most_available";
  out += '/';
  switch (affinity_) {
    case NodeAffinity::kSame:
      out += "same";
      break;
    case NodeAffinity::kLocal:
      out += "local";
      break;
    case NodeAffinity::kNone:
    default:
      out += "none";
      break;
  }
  if (room_ == PutRoom::kEntryTier) out += "/entry_tier";
  return out;
}

size_t ConfigurableRoutePutStrategy::PickWeighted(const std::vector<uint64_t>& weights) {
  std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
  if (seeded_) {
    std::lock_guard<std::mutex> lock(rng_mutex_);
    return dist(rng_);
  }
  thread_local std::mt19937 rng{std::random_device{}()};
  return dist(rng);
}

std::optional<RoutePutResult> ConfigurableRoutePutStrategy::TrySelectOnNodeTier(
    const std::vector<ClientRecord>& candidates, const std::string& node_id, TierType tier,
    uint64_t block_size, bool honor_floor, const std::unordered_set<std::string>& exclude_nodes,
    const std::string& logical_tier) const {
  if (node_id.empty() || exclude_nodes.count(node_id)) return std::nullopt;
  auto it = std::find_if(candidates.begin(), candidates.end(),
                         [&](const ClientRecord& c) { return c.node_id == node_id; });
  if (it == candidates.end()) return std::nullopt;
  if (!logical_tier.empty()) {
    auto cap = it->logical_tier_capacities.find(logical_tier);
    if (cap == it->logical_tier_capacities.end() ||
        !TakesObject(cap->second, block_size, honor_floor)) {
      return std::nullopt;
    }
    return MakeRouted(*it, cap->second.representative_tier, logical_tier);
  }
  auto cap = it->tier_capacities.find(tier);
  if (cap == it->tier_capacities.end() || AllocatableBytes(cap->second) < block_size) {
    return std::nullopt;
  }
  return MakeRouted(*it, tier);
}

std::optional<RoutePutResult> ConfigurableRoutePutStrategy::TrySelectOnNode(
    const std::vector<ClientRecord>& candidates, const std::string& node_id, uint64_t block_size,
    bool honor_floor, const std::unordered_set<std::string>& exclude_nodes) const {
  if (node_id.empty() || exclude_nodes.count(node_id)) return std::nullopt;
  auto it = std::find_if(candidates.begin(), candidates.end(),
                         [&](const ClientRecord& c) { return c.node_id == node_id; });
  if (it == candidates.end()) return std::nullopt;

  // Equal free space keeps the first eligible tier in map order.
  const TierCapacity* best = nullptr;
  TierType best_tier = TierType::UNKNOWN;
  std::string best_logical;
  if (!it->logical_tier_capacities.empty()) {
    for (const auto& [name, logical] : it->logical_tier_capacities) {
      if (!TakesObject(logical, block_size, honor_floor)) continue;
      const auto& cap = logical.capacity;
      if (best == nullptr || cap.available_bytes > best->available_bytes) {
        best = &cap;
        best_tier = logical.representative_tier;
        best_logical = name;
      }
    }
  } else {
    for (const auto& [tier, cap] : it->tier_capacities) {
      if (AllocatableBytes(cap) < block_size) continue;
      if (best == nullptr || cap.available_bytes > best->available_bytes) {
        best = &cap;
        best_tier = tier;
      }
    }
  }
  if (best == nullptr) return std::nullopt;
  return MakeRouted(*it, best_tier, best_logical);
}

std::optional<RoutePutResult> ConfigurableRoutePutStrategy::SelectByAlgo(
    const std::vector<ClientRecord>& candidates, uint64_t block_size, bool honor_floor,
    const std::unordered_set<std::string>& exclude_nodes,
    const std::optional<std::string>& preferred_node) {
  if (preferred_node) {
    if (auto r =
            TrySelectOnNode(candidates, *preferred_node, block_size, honor_floor, exclude_nodes)) {
      return r;
    }
  }

  std::vector<PlacementSlot> slots =
      CollectEligibleSlots(candidates, block_size, honor_floor, exclude_nodes);
  if (slots.empty()) return std::nullopt;
  if (room_ == PutRoom::kEntryTier) WeighEntryTiers(candidates, &slots);

  size_t chosen = 0;
  if (algo_ == SelectAlgo::kRandom) {
    std::vector<uint64_t> weights;
    weights.reserve(slots.size());
    for (const auto& slot : slots) weights.push_back(slot.available);
    chosen = PickWeighted(weights);
  } else {
    for (size_t k = 1; k < slots.size(); ++k) {
      if (slots[k].available > slots[chosen].available) chosen = k;
    }
  }
  return MakeRouted(candidates[slots[chosen].index], slots[chosen].tier,
                    slots[chosen].logical_tier);
}

std::vector<std::optional<RoutePutResult>> ConfigurableRoutePutStrategy::SelectBatch(
    const std::string& requester_node_id, const std::vector<uint64_t>& block_sizes,
    const std::vector<bool>& already_exists, std::vector<ClientRecord> candidates,
    const std::unordered_set<std::string>& exclude_nodes) {
  if (already_exists.size() != block_sizes.size()) {
    MORI_UMBP_ERROR(
        "[ConfigurableRoutePutStrategy] SelectBatch: already_exists length ({}) must match "
        "block_sizes ({}); treating every key as unroutable",
        already_exists.size(), block_sizes.size());
    return std::vector<std::optional<RoutePutResult>>(block_sizes.size());
  }

  // exclude_nodes is constant for the whole batch, so format it once for logs.
  const std::string exclude_snapshot = FormatExcludeSet(exclude_nodes);
  const std::string algo_desc = Describe();

  // Local affinity prefers the requester, while same-node affinity tries to pin the batch and
  // otherwise follows the last successful node.
  std::optional<std::string> anchor_node;
  std::optional<TierType> anchor_tier;  // pinned only for the kSame whole-batch hit
  std::string anchor_logical_tier;
  if (affinity_ == NodeAffinity::kLocal) {
    if (!requester_node_id.empty()) anchor_node = requester_node_id;
  } else if (affinity_ == NodeAffinity::kSame) {
    uint64_t total = 0;
    for (size_t i = 0; i < block_sizes.size(); ++i) {
      if (!already_exists[i]) total += block_sizes[i];
    }
    if (total > 0) {
      if (auto whole = SelectByAlgo(candidates, total, /*honor_floor=*/false, exclude_nodes)) {
        anchor_node = whole->node_id;
        anchor_tier = whole->tier;
        anchor_logical_tier = whole->logical_tier;
      }
    }
  }

  std::vector<std::optional<RoutePutResult>> results;
  results.reserve(block_sizes.size());

  // One unroutable log path for every dropped key (empty candidates, no fit, or
  // a deduction-contract violation), so each carries the projected capacity
  // snapshot — which reads "<no-alive-clients>" when candidates is empty.
  auto log_unroutable = [&](uint64_t bs) {
    MORI_UMBP_WARN(
        "[RoutePutStrategy] block_size={} no suitable target. algo=[{}] excludes=[{}] "
        "capacity_snapshot=[{}]",
        bs, algo_desc, exclude_snapshot, SummarizeClientTiers(candidates));
  };

  for (size_t i = 0; i < block_sizes.size(); ++i) {
    if (already_exists[i]) {
      // Master-side dedup hit: not a routing failure, so no WARN.
      MORI_UMBP_DEBUG("[RoutePutStrategy] block_size={} already-exists (dedup hit)",
                      block_sizes[i]);
      results.push_back(RoutePutResult{.outcome = RoutePutOutcome::kAlreadyExists});
      continue;
    }
    const uint64_t block_size = block_sizes[i];
    if (candidates.empty()) {
      log_unroutable(block_size);
      results.push_back(std::nullopt);
      continue;
    }

    const bool honor_floor = AnyTargetAboveFloor(candidates, block_size, exclude_nodes);
    std::optional<RoutePutResult> selected;
    if (affinity_ == NodeAffinity::kLocal) {
      // Node-first: the local node's roomiest tier, then a global fallback.
      if (anchor_node) {
        selected =
            TrySelectOnNode(candidates, *anchor_node, block_size, honor_floor, exclude_nodes);
      }
      if (!selected) selected = SelectByAlgo(candidates, block_size, honor_floor, exclude_nodes);
    } else if (affinity_ == NodeAffinity::kSame) {
      // Whole-batch hit: keep every key on the pinned node AND tier.
      if (anchor_tier) {
        selected = TrySelectOnNodeTier(candidates, *anchor_node, *anchor_tier, block_size,
                                       honor_floor, exclude_nodes, anchor_logical_tier);
      }
      if (!selected) {
        // If no pinned tier fits, prefer the last successful node and update the anchor on
        // success.
        selected = SelectByAlgo(candidates, block_size, honor_floor, exclude_nodes, anchor_node);
        anchor_tier = std::nullopt;
        anchor_logical_tier.clear();
        if (selected && selected->outcome == RoutePutOutcome::kRouted) {
          anchor_node = selected->node_id;
        }
      }
    } else {
      selected = SelectByAlgo(candidates, block_size, honor_floor, exclude_nodes);
    }
    if (!selected) {
      selected = SelectSsdForReclaim(candidates, block_size, honor_floor, exclude_nodes);
    }

    // Apply projected capacity, then log against the FINAL returned value: a
    // routed pick whose deduction fails is dropped to nullopt and reported as a
    // failure, never as a route (capture available_bytes before the deduction
    // so the INFO reflects the snapshot the decision was made on).
    if (selected && selected->outcome == RoutePutOutcome::kRouted) {
      const uint64_t available = LookupAvailableBytes(candidates, selected->node_id, selected->tier,
                                                      selected->logical_tier);
      if (ApplyProjectedDeduction(candidates, *selected, block_size)) {
        MORI_UMBP_INFO(
            "[RoutePutStrategy] block_size={} tier={} selected node={} available_bytes={} "
            "algo=[{}] excludes=[{}]",
            block_size, TierTypeName(selected->tier), selected->node_id, available, algo_desc,
            exclude_snapshot);
      } else {
        selected = std::nullopt;  // selector broke its contract (best-effort drop)
        log_unroutable(block_size);
      }
    } else {
      log_unroutable(block_size);
    }
    results.push_back(std::move(selected));
  }

  return results;
}

}  // namespace mori::umbp
