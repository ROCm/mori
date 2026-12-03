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

// The M2N resharding planner: pure host code with no HIP, CCO or transport
// dependency. A plan is address-free and identical on every rank, so a process
// computes it once for all of its local ranks.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/m2n/planner/layout.hpp"
#include "src/m2n/planner/region.hpp"
#include "src/m2n/planner/status.hpp"

namespace mori::m2n::planner {

// One tensor of a reshard set, described on both sides.
struct ReshardEntry {
  TensorLayout src;
  TensorLayout dst;
};

// The part of one destination tile held by one source tile.
struct Fragment {
  uint32_t entry = 0;
  int dstRank = 0;
  uint64_t srcTile = 0;  // linear tile index on the source side
  Region region;
};

// The owner-independent part of a plan for a set of tensors.
struct SetGeometry {
  int commSize = 0;
  std::vector<ResolvedLayout> src;  // per entry
  std::vector<ResolvedLayout> dst;  // per entry
  // Ordered by entry, then destination rank, then source tile. Each destination
  // tile is the disjoint union of its fragments.
  std::vector<Fragment> fragments;
  // The ranks holding each source tile, ascending: entry e's tile t starts at
  // replicas[replicaBase[e] + t * src[e].numReplicas].
  std::vector<int> replicas;
  std::vector<uint64_t> replicaBase;
  uint64_t totalBytes = 0;  // over all fragments

  const int* ReplicasOf(const Fragment& f) const {
    return replicas.data() + replicaBase[f.entry] + f.srcTile * src[f.entry].numReplicas;
  }
  uint64_t NumReplicas(const Fragment& f) const { return src[f.entry].numReplicas; }
};

// Validates every entry and intersects its destination tiles with the source
// tile grid. Errors name the failing entry's index.
Status BuildGeometry(const std::vector<ReshardEntry>& set, int commSize,
                     std::shared_ptr<const SetGeometry>* out);

enum class LoadBalance {
  // Balance bytes across the replicas' NICs, then across the replicas.
  kUniform,
  // Prefer a replica on the destination's node, then balance as kUniform; a
  // replica on the destination's rail (same local index) breaks ties.
  kNodeAware,
};

struct PlanOptions {
  LoadBalance loadBalance = LoadBalance::kUniform;
  // Ranks per node, each node holding a contiguous range. 0 when unknown, which
  // makes kNodeAware behave as kUniform.
  int ranksPerNode = 0;
  // The NIC each rank sends through, when ranks share NICs. Empty means one NIC
  // per rank. Ids are global across the communicator and dense, in
  // [0, commSize): NIC 0 of two nodes are two ids.
  std::vector<int> nicOfRank;
};

// Bytes assigned so far to each source rank and NIC. A communicator keeps one
// across its ungrouped calls so they balance as a sequence. Every rank must
// apply the same calls in the same order for the copies to stay identical.
// It records the NIC map it was counted under, and AssignOwners refuses it under
// another map: reset it (assign {}) when the map changes.
struct BalanceState {
  std::vector<uint64_t> rankBytes;
  std::vector<uint64_t> nicBytes;
  std::vector<int> nicOfRank;
};

struct LogicalReshardPlan {
  std::shared_ptr<const SetGeometry> geometry;
  std::vector<int> owner;  // per fragment: the source rank that sends it
};

// Picks the sending replica of every fragment, largest fragments first, each
// going to the eligible replica with the least load. A null `state` plans the
// set on its own, from zero load; a non-null one is read and updated.
Status AssignOwners(std::shared_ptr<const SetGeometry> geometry, const PlanOptions& options,
                    BalanceState* state, LogicalReshardPlan* out);

// BuildGeometry, then AssignOwners.
Status PlanSet(const std::vector<ReshardEntry>& set, int commSize, const PlanOptions& options,
               BalanceState* state, LogicalReshardPlan* out);

// What one rank sends and receives, as indices into the geometry's fragments.
// Empty for a plan that a failed call left default-constructed.
struct RankView {
  std::vector<uint32_t> sends;
  std::vector<uint32_t> recvs;
};
RankView BuildRankView(const LogicalReshardPlan& plan, int rank);

std::vector<uint64_t> SendBytesPerRank(const LogicalReshardPlan& plan);

// Cache keys. GeometryKey covers everything BuildGeometry reads. PlanKey adds the
// options and a caller tag standing for the communicator's identity and epoch
// and the route, topology and capability versions.
//
// PlanKey keys only plans built with state == nullptr (a group, from zero load).
// Owners chosen under a BalanceState depend on every earlier call, which no key
// covers: a cache hit would return stale owners and leave the state behind, and
// two processes whose caches hit differently would pick different senders for
// one fragment. Ungrouped calls cache the SetGeometry by GeometryKey and call
// AssignOwners on every call.
std::string GeometryKey(const std::vector<ReshardEntry>& set, int commSize);
std::string PlanKey(const std::vector<ReshardEntry>& set, int commSize, const PlanOptions& options,
                    uint64_t contextTag);

}  // namespace mori::m2n::planner
