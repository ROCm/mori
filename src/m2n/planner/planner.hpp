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

// The part of one destination tile held by one source tile, for one rank that
// consumes the destination tile.
struct Fragment {
  uint32_t entry = 0;  // the entry whose destination tile it fills
  int dstRank = 0;
  uint64_t srcTile = 0;  // linear tile index on the source side
  Region region;
  // The entry whose source tile it reads: `entry` for layouts, while a region map may
  // fill one entry's destination from other entries' sources.
  uint32_t srcEntry = 0;
};

// The logical plan's unit: one source tile's part of one destination tile, with every
// rank that consumes it. Its fragments, one per consumer in ascending rank order, are
// SetGeometry::groupFragments[begin, end), and DIRECT delivers each of them on its own.
struct FragmentGroup {
  uint64_t dstTile = 0;  // linear tile index on the destination side
  uint32_t begin = 0;
  uint32_t end = 0;
};

// A buffer of a region map: the same bytes held by every rank in `ranks` (a source's
// replicas, or a destination's consumers), each binding its copy at `entry`.
struct MapBuffer {
  uint32_t entry = 0;
  uint64_t bytes = 0;
  std::vector<int> ranks;  // ascending
};

// The owner-independent part of a plan for a set of tensors or a region map.
struct SetGeometry {
  int commSize = 0;
  uint32_t numEntries = 0;
  std::vector<ResolvedLayout> src;  // per entry; empty for a region map
  std::vector<ResolvedLayout> dst;  // per entry; empty for a region map
  // Ordered by entry, then destination rank, then source tile (a region map's: then
  // region). Each destination tile is the disjoint union of its fragments.
  std::vector<Fragment> fragments;
  // The ranks holding each source tile, ascending, tile after tile: entry e's tile t
  // is tile k = replicaBase[e] + t, held by replicas[tileReplicas[k], tileReplicas[k + 1]).
  std::vector<int> replicas;
  std::vector<uint64_t> replicaBase;   // per entry
  std::vector<uint64_t> tileReplicas;  // per source tile, plus one
  // The fragments grouped by the bytes they carry, so each group lists its consumers.
  // A layout set's groups are ordered by entry, destination tile, then source tile; a
  // region map's follow its regions.
  std::vector<FragmentGroup> groups;
  std::vector<uint32_t> groupFragments;
  // A region map's buffers, entry by entry: entry e's source tile t is
  // srcBuffers[replicaBase[e] + t], its destination tile t dstBuffers[dstBase[e] + t].
  // Empty for layouts.
  std::vector<MapBuffer> srcBuffers;
  std::vector<MapBuffer> dstBuffers;
  std::vector<uint64_t> dstBase;  // per entry, plus one
  uint64_t totalBytes = 0;        // over all fragments

  const int* ReplicasOf(const Fragment& f) const {
    return replicas.data() + tileReplicas[replicaBase[f.srcEntry] + f.srcTile];
  }
  uint64_t NumReplicas(const Fragment& f) const {
    const uint64_t k = replicaBase[f.srcEntry] + f.srcTile;
    return tileReplicas[k + 1] - tileReplicas[k];
  }
  // The bytes of the tile `rank` binds at `entry` on each side, 0 where it binds
  // none. Linear in the entry's buffers for a region map: not for hot paths.
  uint64_t SrcBytes(uint32_t entry, int rank) const;
  uint64_t DstBytes(uint32_t entry, int rank) const;
};

// Validates every entry and intersects its destination tiles with the source
// tile grid. Errors name the failing entry's index.
Status BuildGeometry(const std::vector<ReshardEntry>& set, int commSize,
                     std::shared_ptr<const SetGeometry>* out);

// One region of a region map: bytes of source buffer `src` placed into destination
// buffer `dst`, its offsets and strides within the two buffers.
struct MapRegion {
  uint32_t src = 0;  // index into RegionMap::sources
  uint32_t dst = 0;  // index into RegionMap::destinations
  Region region;
};

// A reshard given as explicit regions, for what box layouts can't describe: a
// destination filled from several source tensors (a fused qkv_proj or gate_up_proj), byte
// ranges that don't follow a tile grid (Megatron FSDP's flat buffers), or a staging
// buffer as a destination. Every rank binds at most one source and one destination
// buffer per entry, as for a set of layouts.
struct RegionMap {
  uint32_t numEntries = 0;
  std::vector<MapBuffer> sources;
  std::vector<MapBuffer> destinations;
  std::vector<MapRegion> regions;
};

// Validates a region map as BuildGeometry validates layouts, then builds its geometry:
// every destination byte written by exactly one region, every region inside both of its
// buffers, every buffer's ranks inside the communicator. Each region becomes a group with
// one fragment per consumer, and AssignOwners picks their senders among the source's
// ranks as for layouts. Errors name the failing buffer or region.
Status BuildMapGeometry(const RegionMap& map, int commSize,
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

// Whether every fragment has an owner among its source tile's holders: what a plan
// whose owners come from outside AssignOwners must pass before it runs.
Status CheckOwners(const LogicalReshardPlan& plan);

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
// Covers everything BuildMapGeometry reads; never equal to a GeometryKey.
std::string MapGeometryKey(const RegionMap& map, int commSize);
std::string PlanKey(const std::vector<ReshardEntry>& set, int commSize, const PlanOptions& options,
                    uint64_t contextTag);

}  // namespace mori::m2n::planner
