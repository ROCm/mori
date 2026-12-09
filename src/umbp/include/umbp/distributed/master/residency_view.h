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

// Consumer side of the residency event stream: the set of locations and nodes
// a WatchResidency consumer arrives at by applying events in order. Used by the
// umbp_residency_watch example and the tests; a routing index can start from it.
// Header-only. See src/umbp/doc/residency-events.md.

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <tuple>

#include "umbp.pb.h"

namespace mori::umbp {

class ResidencyView {
 public:
  struct Copy {
    std::string node_id;
    ::umbp::TierType tier = ::umbp::TIER_UNKNOWN;
    std::string logical_tier;
    bool operator<(const Copy& o) const {
      return std::tie(node_id, tier, logical_tier) < std::tie(o.node_id, o.tier, o.logical_tier);
    }
    bool operator==(const Copy& o) const {
      return node_id == o.node_id && tier == o.tier && logical_tier == o.logical_tier;
    }
  };
  using Copies = std::map<Copy, uint64_t>;  // copy -> size in bytes

  // Applies one event. Snapshot entries and live events alike: PUT adds (or
  // re-sizes) the copy, EVICT removes it, NODE_UP / NODE_DOWN maintain the
  // node table. Idempotent per event.
  void Apply(const ::umbp::ResidencyEvent& ev) {
    switch (ev.kind()) {
      case ::umbp::ResidencyEvent::PUT:
        locations_[ev.key()][Copy{ev.node_id(), ev.tier(), ev.logical_tier()}] = ev.size();
        break;
      case ::umbp::ResidencyEvent::EVICT: {
        auto it = locations_.find(ev.key());
        if (it == locations_.end()) break;
        it->second.erase(Copy{ev.node_id(), ev.tier(), ev.logical_tier()});
        if (it->second.empty()) locations_.erase(it);
        break;
      }
      case ::umbp::ResidencyEvent::NODE_UP:
        nodes_[ev.node_id()] = ev.peer_address();
        break;
      case ::umbp::ResidencyEvent::NODE_DOWN:
        nodes_.erase(ev.node_id());
        break;
      default:
        break;
    }
  }

  void Clear() {
    locations_.clear();
    nodes_.clear();
  }

  // key -> its copies.
  const std::map<std::string, Copies>& Locations() const { return locations_; }
  // node_id -> peer_address, for nodes currently registered.
  const std::map<std::string, std::string>& Nodes() const { return nodes_; }

 private:
  std::map<std::string, Copies> locations_;
  std::map<std::string, std::string> nodes_;
};

}  // namespace mori::umbp
