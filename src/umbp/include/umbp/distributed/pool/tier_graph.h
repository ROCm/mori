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
// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/pool/policy_config.h"

namespace mori::umbp {

uint64_t StablePlacementHash(std::string_view key);

// `size` 0 means unknown, which no member's min_object_bytes rejects.
std::vector<uint32_t> WeightedBackendOrder(const std::vector<LogicalTierBackendConfig>& members,
                                           const BackendRegistry& backends, std::string_view key,
                                           uint64_t size = 0);

class LogicalTierGraph {
 public:
  using TierIndex = size_t;
  static constexpr TierIndex kEntryTierIndex = 0;

  struct Node {
    std::string name;
    std::vector<LogicalTierBackendConfig> members;
    std::vector<TierIndex> offload_to;
    PoolOffloadTrigger trigger = PoolOffloadTrigger::kOnEvict;
    double high_watermark = kDefaultTierHighWatermark;
    double low_watermark = kDefaultTierLowWatermark;
    // True if the policy set high_watermark or low_watermark for this tier.
    bool watermarks_set = false;
    PoolPromoteTrigger promote_trigger = PoolPromoteTrigger::kNever;
    uint32_t promote_hits = 0;
    PoolTransitionMode promote_mode = PoolTransitionMode::kCopy;
  };

  struct CompileResult;

  static CompileResult Compile(const std::vector<LogicalTierConfig>& tiers,
                               const BackendRegistry& backends);

  size_t TierCount() const { return nodes_.size(); }
  TierIndex EntryTierIndex() const { return entry_tier_; }
  const Node& NodeAt(TierIndex tier) const { return nodes_.at(tier); }

  std::optional<TierIndex> TierIndexForBackendId(uint32_t backend_id) const;
  std::string NameForBackend(uint32_t backend_id) const;
  std::map<std::string, LogicalTierCapacity> CapacitySnapshot() const;

  double MemberUtilization(uint32_t backend_id) const;
  // Watermarks describe pressure, and pressure does not average: a tier that
  // mixes a 512 GiB DRAM member with a 1 TiB SSD member would report only ~33%
  // aggregate use with DRAM completely full, so nothing would ever offload and
  // the DRAM-weighted share of the traffic would silently spill to SSD. The
  // fullest member therefore speaks for the tier.
  double PeakMemberUtilization(TierIndex tier) const;
  bool AtOrAbove(TierIndex tier, double watermark) const;
  bool MemberAtOrAbove(uint32_t backend_id, double watermark) const;

  std::vector<uint32_t> WeightedMemberOrder(TierIndex tier, std::string_view key,
                                            uint64_t size = 0) const;
  std::vector<uint32_t> PutOrder(std::string_view key, uint64_t size = 0) const;
  std::vector<uint32_t> PutOrderFromTier(std::string_view name, std::string_view key,
                                         uint64_t size = 0) const;
  std::vector<uint32_t> TransitionTargetOrder(TierIndex source, std::string_view key) const;
  std::vector<uint32_t> PromoteTargetOrder(TierIndex source, std::string_view key) const;
  std::vector<uint32_t> ReadOrder() const;

 private:
  LogicalTierGraph(const BackendRegistry& backends, std::vector<Node> nodes,
                   std::vector<std::vector<TierIndex>> upstream,
                   std::unordered_map<uint32_t, TierIndex> tier_by_backend_id,
                   TierIndex entry_tier);

  std::vector<TierIndex> ReachableTierOrder(TierIndex source, bool upstream,
                                            bool include_source) const;
  std::vector<uint32_t> BackendOrder(const std::vector<TierIndex>& tiers, std::string_view key,
                                     uint64_t size = 0) const;

  const BackendRegistry* backends_;
  std::vector<Node> nodes_;
  std::vector<std::vector<TierIndex>> upstream_;
  std::unordered_map<uint32_t, TierIndex> tier_by_backend_id_;
  TierIndex entry_tier_ = kEntryTierIndex;
};

struct LogicalTierGraph::CompileResult {
  std::shared_ptr<const LogicalTierGraph> graph;
  std::string error;

  bool ok() const { return graph != nullptr; }
};

}  // namespace mori::umbp
