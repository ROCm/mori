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
#include "src/m2n/planner/planner.hpp"

#include <algorithm>
#include <numeric>
#include <tuple>
#include <utility>

namespace mori::m2n::planner {

namespace {

// RankView indexes fragments with uint32_t.
constexpr uint64_t kMaxFragments = UINT32_MAX;
// The fragment bound is loose for unaligned tiles; don't reserve past this.
constexpr uint64_t kMaxReserve = uint64_t{1} << 20;

void AppendFragments(uint32_t entry, const ResolvedLayout& src, const ResolvedLayout& dst,
                     std::vector<Fragment>* out) {
  const int n = src.ndims;
  for (int dstRank = dst.startRank; dstRank < dst.startRank + dst.meshSize; ++dstRank) {
    uint64_t tile[kMaxTensorDims];
    dst.TileOf(dstRank, tile);
    // The source tiles overlapping this destination tile: [lo, hi] along each dimension.
    uint64_t dstOrigin[kMaxTensorDims] = {};
    uint64_t lo[kMaxTensorDims] = {};
    uint64_t hi[kMaxTensorDims] = {};
    for (int d = 0; d < n; ++d) {
      dstOrigin[d] = tile[d] * dst.local[d];
      lo[d] = dstOrigin[d] / src.local[d];
      hi[d] = (dstOrigin[d] + dst.local[d] - 1) / src.local[d];
    }
    uint64_t it[kMaxTensorDims];
    for (it[0] = lo[0]; it[0] <= hi[0]; ++it[0]) {
      for (it[1] = lo[1]; it[1] <= hi[1]; ++it[1]) {
        for (it[2] = lo[2]; it[2] <= hi[2]; ++it[2]) {
          Box box;
          uint64_t srcOrigin[kMaxTensorDims] = {};
          for (int d = 0; d < n; ++d) {
            srcOrigin[d] = it[d] * src.local[d];
            const uint64_t begin = std::max(dstOrigin[d], srcOrigin[d]);
            const uint64_t end = std::min(dstOrigin[d] + dst.local[d], srcOrigin[d] + src.local[d]);
            box.offset[d] = begin;
            box.extent[d] = end - begin;
          }
          Fragment f;
          f.entry = entry;
          f.dstRank = dstRank;
          f.srcTile = src.TileLinear(it);
          f.region = MakeRegion(box, src, srcOrigin, dst, dstOrigin);
          out->push_back(f);
        }
      }
    }
  }
}

void PutU64(std::string* key, uint64_t v) {
  key->append(reinterpret_cast<const char*>(&v), sizeof(v));
}

void PutLayout(std::string* key, const TensorLayout& t) {
  PutU64(key, t.localShape.size());
  for (uint64_t x : t.localShape) PutU64(key, x);
  PutU64(key, t.elementBytes);
  PutU64(key, t.mesh.dims.size());
  for (int x : t.mesh.dims) PutU64(key, static_cast<uint64_t>(static_cast<int64_t>(x)));
  PutU64(key, static_cast<uint64_t>(static_cast<int64_t>(t.mesh.startRank)));
  PutU64(key, t.placements.size());
  for (int x : t.placements) PutU64(key, static_cast<uint64_t>(static_cast<int64_t>(x)));
}

}  // namespace

Status BuildGeometry(const std::vector<ReshardEntry>& set, int commSize,
                     std::shared_ptr<const SetGeometry>* out) {
  if (set.size() > UINT32_MAX) return Status::Unsupported("too many tensors in one set");
  auto g = std::make_shared<SetGeometry>();
  g->commSize = commSize;
  const uint32_t numEntries = static_cast<uint32_t>(set.size());
  g->src.resize(numEntries);
  g->dst.resize(numEntries);
  g->replicaBase.resize(numEntries);

  uint64_t numFragments = 0;
  for (uint32_t e = 0; e < numEntries; ++e) {
    Status s = ResolvePair(set[e].src, set[e].dst, commSize, &g->src[e], &g->dst[e]);
    if (!s.ok()) return Status{s.code, "entry " + std::to_string(e) + ": " + s.message};
    // Bound the fragment count before allocating: per destination rank, the
    // product over dimensions of the source tiles its tile spans.
    const ResolvedLayout& src = g->src[e];
    const ResolvedLayout& dst = g->dst[e];
    uint64_t perRank = 1;
    for (int d = 0; d < src.ndims; ++d) {
      const uint64_t span = (dst.local[d] + src.local[d] - 1) / src.local[d] + 1;
      perRank *= std::min(span, src.tiles[d]);
      if (perRank > kMaxFragments) break;
    }
    if (perRank > kMaxFragments || perRank * dst.meshSize > kMaxFragments - numFragments) {
      return Status::Unsupported("entry " + std::to_string(e) + ": the plan exceeds " +
                                 std::to_string(kMaxFragments) + " fragments");
    }
    numFragments += perRank * dst.meshSize;
  }

  g->fragments.reserve(std::min(numFragments, kMaxReserve));
  for (uint32_t e = 0; e < numEntries; ++e) {
    const ResolvedLayout& src = g->src[e];
    g->replicaBase[e] = g->replicas.size();
    g->replicas.resize(g->replicas.size() + src.numTiles * src.numReplicas);
    for (uint64_t t = 0; t < src.numTiles; ++t) {
      src.ReplicasOf(t, g->replicas.data() + g->replicaBase[e] + t * src.numReplicas);
    }
    AppendFragments(e, src, g->dst[e], &g->fragments);
  }

  for (const Fragment& f : g->fragments) {
    if (__builtin_add_overflow(g->totalBytes, f.region.Bytes(), &g->totalBytes)) {
      return Status::Invalid("the set's total byte count overflows");
    }
  }
  *out = std::move(g);
  return Status::Ok();
}

Status AssignOwners(std::shared_ptr<const SetGeometry> geometry, const PlanOptions& options,
                    BalanceState* state, LogicalReshardPlan* out) {
  if (!geometry) return Status::Invalid("no geometry to assign owners on");
  const SetGeometry& g = *geometry;
  const int commSize = g.commSize;
  const int perNode = options.ranksPerNode;
  if (perNode < 0 || (perNode > 0 && commSize % perNode != 0)) {
    return Status::Invalid("ranks per node (" + std::to_string(perNode) +
                           ") must divide the communicator size " + std::to_string(commSize));
  }
  size_t numNics = static_cast<size_t>(commSize);
  if (!options.nicOfRank.empty()) {
    if (options.nicOfRank.size() != static_cast<size_t>(commSize)) {
      return Status::Invalid("the NIC map covers " + std::to_string(options.nicOfRank.size()) +
                             " ranks, not " + std::to_string(commSize));
    }
    numNics = 0;
    for (int nic : options.nicOfRank) {
      if (nic < 0) return Status::Invalid("negative NIC index in the NIC map");
      numNics = std::max(numNics, static_cast<size_t>(nic) + 1);
    }
  }

  BalanceState scratch;
  BalanceState& st = state ? *state : scratch;
  if (st.rankBytes.empty() && st.nicBytes.empty()) {
    st.rankBytes.assign(commSize, 0);
    st.nicBytes.assign(numNics, 0);
  }
  if (st.rankBytes.size() != static_cast<size_t>(commSize) || st.nicBytes.size() != numNics) {
    return Status::Invalid("the balance state belongs to a different communicator or NIC map");
  }

  const size_t numFragments = g.fragments.size();
  std::vector<uint32_t> order(numFragments);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&g](uint32_t a, uint32_t b) {
    return g.fragments[a].region.Bytes() > g.fragments[b].region.Bytes();
  });

  const bool nodeAware = options.loadBalance == LoadBalance::kNodeAware && perNode > 0;
  auto nicOf = [&options](int rank) {
    return options.nicOfRank.empty() ? rank : options.nicOfRank[rank];
  };
  LogicalReshardPlan plan;
  plan.geometry = geometry;
  plan.owner.assign(numFragments, -1);
  for (uint32_t i : order) {
    const Fragment& f = g.fragments[i];
    const int* replicas = g.ReplicasOf(f);
    const uint64_t numReplicas = g.NumReplicas(f);
    auto cost = [&](int rank) {
      const bool offNode = nodeAware && rank / perNode != f.dstRank / perNode;
      const bool offRail = nodeAware && rank % perNode != f.dstRank % perNode;
      return std::make_tuple(offNode, st.nicBytes[nicOf(rank)], st.rankBytes[rank], offRail, rank);
    };
    int best = replicas[0];
    auto bestCost = cost(best);
    for (uint64_t k = 1; k < numReplicas; ++k) {
      auto c = cost(replicas[k]);
      if (c < bestCost) {
        best = replicas[k];
        bestCost = c;
      }
    }
    plan.owner[i] = best;
    st.rankBytes[best] += f.region.Bytes();
    st.nicBytes[nicOf(best)] += f.region.Bytes();
  }
  *out = std::move(plan);
  return Status::Ok();
}

Status PlanSet(const std::vector<ReshardEntry>& set, int commSize, const PlanOptions& options,
               BalanceState* state, LogicalReshardPlan* out) {
  std::shared_ptr<const SetGeometry> geometry;
  Status s = BuildGeometry(set, commSize, &geometry);
  if (!s.ok()) return s;
  return AssignOwners(std::move(geometry), options, state, out);
}

RankView BuildRankView(const LogicalReshardPlan& plan, int rank) {
  RankView view;
  const auto& fragments = plan.geometry->fragments;
  for (uint32_t i = 0; i < fragments.size(); ++i) {
    if (plan.owner[i] == rank) view.sends.push_back(i);
    if (fragments[i].dstRank == rank) view.recvs.push_back(i);
  }
  return view;
}

std::vector<uint64_t> SendBytesPerRank(const LogicalReshardPlan& plan) {
  std::vector<uint64_t> bytes(plan.geometry->commSize, 0);
  const auto& fragments = plan.geometry->fragments;
  for (size_t i = 0; i < fragments.size(); ++i) bytes[plan.owner[i]] += fragments[i].region.Bytes();
  return bytes;
}

std::string GeometryKey(const std::vector<ReshardEntry>& set, int commSize) {
  std::string key = "m2n-geometry-v1";
  PutU64(&key, static_cast<uint64_t>(commSize));
  PutU64(&key, set.size());
  for (const ReshardEntry& e : set) {
    PutLayout(&key, e.src);
    PutLayout(&key, e.dst);
  }
  return key;
}

std::string PlanKey(const std::vector<ReshardEntry>& set, int commSize, const PlanOptions& options,
                    uint64_t contextTag) {
  std::string key = GeometryKey(set, commSize);
  key += "|plan-v1";
  PutU64(&key, static_cast<uint64_t>(options.loadBalance));
  PutU64(&key, static_cast<uint64_t>(options.ranksPerNode));
  PutU64(&key, options.nicOfRank.size());
  for (int nic : options.nicOfRank) PutU64(&key, static_cast<uint64_t>(nic));
  PutU64(&key, contextTag);
  return key;
}

}  // namespace mori::m2n::planner
