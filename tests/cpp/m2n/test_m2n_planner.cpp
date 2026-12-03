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

// Planner unit tests: no HIP, CCO or GPU. Every plan is checked three ways:
// bytes against the serial reference executor, exactly-once coverage of every
// destination byte, and owners that really hold the tile they send.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/m2n/planner/layout.hpp"
#include "src/m2n/planner/plan_cache.hpp"
#include "src/m2n/planner/planner.hpp"
#include "src/m2n/planner/reference_executor.hpp"

using namespace mori::m2n::planner;

namespace {

constexpr int R = kReplicate;

TensorLayout Layout(std::vector<uint64_t> local, uint32_t elementBytes, std::vector<int> mesh,
                    int startRank, std::vector<int> placements) {
  TensorLayout t;
  t.localShape = std::move(local);
  t.elementBytes = elementBytes;
  t.mesh.dims = std::move(mesh);
  t.mesh.startRank = startRank;
  t.placements = std::move(placements);
  return t;
}

std::string Describe(const TensorLayout& t) {
  std::string s = "local[";
  for (size_t i = 0; i < t.localShape.size(); ++i) {
    s += (i ? "," : "") + std::to_string(t.localShape[i]);
  }
  s += "] mesh[";
  for (size_t i = 0; i < t.mesh.dims.size(); ++i) {
    s += (i ? "," : "") + std::to_string(t.mesh.dims[i]);
  }
  s += "]@" + std::to_string(t.mesh.startRank) + " placements[";
  for (size_t i = 0; i < t.placements.size(); ++i) {
    s += (i ? "," : "") +
         (t.placements[i] == R ? std::string("R") : "S" + std::to_string(t.placements[i]));
  }
  return s + "] eb" + std::to_string(t.elementBytes);
}

uint64_t Mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

int MeshSize(const TensorLayout& t) {
  int size = 1;
  for (int x : t.mesh.dims) size *= x;
  return size;
}

// A rank's local tile of entry `entry`, computed from the descriptor itself and
// not from the planner's canonical form, every element derived from its global
// index. Mesh coordinates are row-major, and several axes sharding one
// dimension multiply in axis order, the first axis outermost.
std::vector<uint8_t> RawTile(uint32_t entry, const TensorLayout& t, int rank) {
  const size_t ndims = t.localShape.size();
  std::vector<uint64_t> tile(ndims, 0), tiles(ndims, 1);
  std::vector<int> coord(t.mesh.dims.size());
  for (int a = static_cast<int>(coord.size()) - 1, rest = rank - t.mesh.startRank; a >= 0; --a) {
    coord[a] = rest % t.mesh.dims[a];
    rest /= t.mesh.dims[a];
  }
  for (size_t a = 0; a < coord.size(); ++a) {
    if (t.placements[a] == R) continue;
    tile[t.placements[a]] = tile[t.placements[a]] * t.mesh.dims[a] + coord[a];
    tiles[t.placements[a]] *= t.mesh.dims[a];
  }
  uint64_t elems = 1;
  for (uint64_t x : t.localShape) elems *= x;
  std::vector<uint8_t> bytes(elems * t.elementBytes);
  std::vector<uint64_t> local(ndims);
  for (uint64_t i = 0; i < elems; ++i) {
    uint64_t rest = i;
    for (size_t d = ndims; d-- > 0;) {
      local[d] = rest % t.localShape[d];
      rest /= t.localShape[d];
    }
    uint64_t global = 0;
    for (size_t d = 0; d < ndims; ++d) {
      global = global * (t.localShape[d] * tiles[d]) + tile[d] * t.localShape[d] + local[d];
    }
    const uint64_t v = Mix(global ^ (uint64_t{entry} << 48));
    for (uint32_t b = 0; b < t.elementBytes; ++b) {
      bytes[i * t.elementBytes + b] = uint8_t(v >> (8 * b));
    }
  }
  return bytes;
}

// Runs the plan on host tiles built from the descriptors in `set` and checks
// every property. Returns false on the first failure, after recording it, so
// sweeps stop early.
bool VerifyPlan(const LogicalReshardPlan& plan, const std::vector<ReshardEntry>& set,
                const std::string& what) {
  if (!plan.geometry || plan.owner.size() != plan.geometry->fragments.size()) {
    ADD_FAILURE() << what << ": no complete plan to verify";
    return false;
  }
  const SetGeometry& g = *plan.geometry;
  std::map<std::pair<uint32_t, int>, std::vector<uint8_t>> src, dst, want;
  std::map<std::pair<uint32_t, int>, std::vector<uint8_t>> written;
  uint64_t expectedBytes = 0;
  for (uint32_t e = 0; e < set.size(); ++e) {
    const TensorLayout& s = set[e].src;
    const TensorLayout& d = set[e].dst;
    for (int r = s.mesh.startRank; r < s.mesh.startRank + MeshSize(s); ++r) {
      src[{e, r}] = RawTile(e, s, r);
    }
    for (int r = d.mesh.startRank; r < d.mesh.startRank + MeshSize(d); ++r) {
      want[{e, r}] = RawTile(e, d, r);
      dst[{e, r}] = std::vector<uint8_t>(want[{e, r}].size(), 0xCD);
      written[{e, r}] = std::vector<uint8_t>(want[{e, r}].size(), 0);
      expectedBytes += want[{e, r}].size();
    }
  }
  EXPECT_EQ(g.totalBytes, expectedBytes) << what;

  for (size_t i = 0; i < g.fragments.size(); ++i) {
    const Fragment& f = g.fragments[i];
    const ResolvedLayout& s = g.src[f.entry];
    const ResolvedLayout& d = g.dst[f.entry];
    const int owner = plan.owner[i];
    uint64_t tile[kMaxTensorDims];
    if (!s.Contains(owner)) {
      ADD_FAILURE() << what << ": fragment " << i << " owner " << owner
                    << " outside the source mesh";
      return false;
    }
    s.TileOf(owner, tile);
    if (s.TileLinear(tile) != f.srcTile) {
      ADD_FAILURE() << what << ": fragment " << i << " owner " << owner << " lacks its tile";
      return false;
    }
    if (f.region.innerBytes == 0 || f.region.SrcEnd() > s.localBytes ||
        f.region.DstEnd() > d.localBytes) {
      ADD_FAILURE() << what << ": fragment " << i << " region out of bounds";
      return false;
    }
    auto wit = written.find({f.entry, f.dstRank});
    if (wit == written.end()) {
      ADD_FAILURE() << what << ": fragment " << i << " goes to rank " << f.dstRank
                    << ", outside the destination mesh";
      return false;
    }
    auto& w = wit->second;
    for (uint64_t a = 0; a < f.region.count[0]; ++a) {
      for (uint64_t b = 0; b < f.region.count[1]; ++b) {
        const uint64_t off =
            f.region.dstOffset + a * f.region.dstStride[0] + b * f.region.dstStride[1];
        for (uint64_t k = 0; k < f.region.innerBytes; ++k) ++w[off + k];
      }
    }
  }
  for (const auto& [key, counts] : written) {
    for (size_t k = 0; k < counts.size(); ++k) {
      if (counts[k] != 1) {
        ADD_FAILURE() << what << ": entry " << key.first << " rank " << key.second << " byte " << k
                      << " written " << int(counts[k]) << " times";
        return false;
      }
    }
  }

  Status s = ExecuteOnHost(
      plan,
      [&](uint32_t e, int r) -> const uint8_t* {
        auto it = src.find({e, r});
        return it == src.end() ? nullptr : it->second.data();
      },
      [&](uint32_t e, int r) -> uint8_t* {
        auto it = dst.find({e, r});
        return it == dst.end() ? nullptr : it->second.data();
      });
  if (!s.ok()) {
    ADD_FAILURE() << what << ": " << s.message;
    return false;
  }
  for (const auto& [key, bytes] : want) {
    if (dst[key] != bytes) {
      ADD_FAILURE() << what << ": entry " << key.first << " rank " << key.second << " differs";
      return false;
    }
  }
  return true;
}

LogicalReshardPlan MustPlan(const std::vector<ReshardEntry>& set, int commSize,
                            const PlanOptions& options = {}, BalanceState* state = nullptr) {
  LogicalReshardPlan plan;
  Status s = PlanSet(set, commSize, options, state, &plan);
  if (!s.ok()) {
    ADD_FAILURE() << s.message;
    auto empty = std::make_shared<SetGeometry>();
    empty->commSize = commSize;
    plan = {std::move(empty), {}};
  }
  return plan;
}

// The owner of a one-fragment plan, or -1 when planning failed (MustPlan has
// recorded the failure), so a regression fails the test instead of crashing it.
int OnlyOwner(const LogicalReshardPlan& plan) {
  if (plan.owner.size() != 1) {
    ADD_FAILURE() << "expected one fragment, got " << plan.owner.size();
    return -1;
  }
  return plan.owner[0];
}

Status ResolveOne(const TensorLayout& t, int commSize) {
  ResolvedLayout r;
  return Resolve(t, commSize, &r);
}

Status ResolveTwo(const TensorLayout& a, const TensorLayout& b, int commSize) {
  ResolvedLayout x, y;
  return ResolvePair(a, b, commSize, &x, &y);
}

}  // namespace

TEST(M2nLayout, RejectsMalformedLayouts) {
  EXPECT_EQ(ResolveOne(Layout({}, 2, {2}, 0, {R}), 4).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveOne(Layout({8}, 2, {}, 0, {}), 4).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveOne(Layout({8}, 2, {2}, 0, {R, R}), 4).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveOne(Layout({8}, 3, {2}, 0, {R}), 4).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveOne(Layout({8}, 2, {0}, 0, {R}), 4).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveOne(Layout({8, 8}, 2, {2}, 0, {2}), 4).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveOne(Layout({8, 8}, 2, {2}, 0, {-2}), 4).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveOne(Layout({8}, 2, {2}, -1, {R}), 4).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveOne(Layout({8}, 2, {4}, 1, {R}), 4).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveOne(Layout({8, 0}, 2, {2}, 0, {0}), 4).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveOne(Layout({8}, 2, {2}, 0, {R}), 0).code, StatusCode::kInvalidArgument);
  EXPECT_TRUE(ResolveOne(Layout({8}, 2, {4}, 0, {0}), 4).ok());
}

// Beyond the canonical limits is unsupported, not malformed. One layout can't
// fold dimensions, since that depends on the other side.
TEST(M2nLayout, LimitsApplyToTheCanonicalForm) {
  EXPECT_EQ(ResolveOne(Layout({2, 2, 2, 2}, 2, {2}, 0, {R}), 4).code, StatusCode::kUnsupported);
  EXPECT_EQ(ResolveOne(Layout({8, 8}, 2, {2, 2, 2, 2, 2}, 0, {R, 0, R, 0, R}), 32).code,
            StatusCode::kUnsupported);
  EXPECT_TRUE(ResolveOne(Layout({4, 4}, 2, {2, 2, 2, 2}, 0, {R, 0, R, 1}), 16).ok());
  EXPECT_TRUE(ResolveOne(Layout({8}, 2, {1, 1, 2, 1, 1, 1}, 0, {R, 0, R, R, 0, R}), 2).ok());
}

TEST(M2nLayout, CanonicalizesMeshes) {
  ResolvedLayout r;
  // Size-1 axes vanish; with nothing left, the mesh is one rank.
  ASSERT_TRUE(Resolve(Layout({8}, 2, {1, 1}, 3, {R, 0}), 4, &r).ok());
  EXPECT_EQ(r.meshDims, 1);
  EXPECT_EQ(r.meshSize, 1);
  EXPECT_EQ(r.numReplicas, 1u);
  // Megatron's dense grid [CP 2, EP 1, DP 2, TP 4] collapses to [CP·DP 4, TP 4].
  ASSERT_TRUE(Resolve(Layout({16, 8}, 2, {2, 1, 2, 4}, 0, {R, R, R, 0}), 16, &r).ok());
  EXPECT_EQ(r.meshDims, 2);
  EXPECT_EQ(r.meshShape[0], 4);
  EXPECT_EQ(r.meshShape[1], 4);
  EXPECT_EQ(r.numReplicas, 4u);
  // Adjacent axes sharding one dimension become one axis; separated ones don't.
  ASSERT_TRUE(Resolve(Layout({3, 5}, 2, {2, 3}, 0, {0, 0}), 6, &r).ok());
  EXPECT_EQ(r.meshDims, 1);
  EXPECT_EQ(r.global[0], 18u);
  ASSERT_TRUE(Resolve(Layout({3, 5}, 2, {2, 2, 3}, 0, {0, R, 0}), 12, &r).ok());
  EXPECT_EQ(r.meshDims, 3);
  EXPECT_EQ(r.global[0], 18u);
}

TEST(M2nLayout, RejectsSizeOverflow) {
  // 2^40 x 2^40 elements overflow before the element width is applied.
  EXPECT_EQ(ResolveOne(Layout({1ull << 40, 1ull << 40}, 2, {1}, 0, {R}), 1).code,
            StatusCode::kInvalidArgument);
  // The local tile fits, but the global extent 2^62 x 4 does not.
  EXPECT_EQ(ResolveOne(Layout({1ull << 62}, 1, {4}, 0, {0}), 4).code, StatusCode::kInvalidArgument);
  // 2^61 elements fit, 2^61 x 8 bytes do not.
  EXPECT_EQ(ResolveOne(Layout({1ull << 61}, 8, {1}, 0, {R}), 1).code, StatusCode::kInvalidArgument);
  EXPECT_TRUE(ResolveOne(Layout({1ull << 59}, 8, {1}, 0, {R}), 1).ok());
}

TEST(M2nLayout, GlobalShapeMultipliesShardAxesInAxisOrder) {
  ResolvedLayout r;
  ASSERT_TRUE(Resolve(Layout({3, 5}, 2, {2, 4}, 8, {0, 0}), 16, &r).ok());
  EXPECT_EQ(r.global[0], 24u);
  EXPECT_EQ(r.global[1], 5u);
  EXPECT_EQ(r.numTiles, 8u);
  EXPECT_EQ(r.numReplicas, 1u);
  // Mesh coordinate (a, b) is rank 8 + 4a + b and holds row tile 4a + b.
  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 4; ++b) {
      uint64_t tile[kMaxTensorDims];
      r.TileOf(8 + 4 * a + b, tile);
      EXPECT_EQ(tile[0], uint64_t(4 * a + b));
      EXPECT_EQ(tile[1], 0u);
    }
  }
}

TEST(M2nLayout, ReplicasAreTheRanksHoldingATile) {
  ResolvedLayout r;
  // [DP 2, TP 4] over ranks 4..11: TP shards dimension 1, DP replicates.
  ASSERT_TRUE(Resolve(Layout({16, 4}, 2, {2, 4}, 4, {R, 1}), 12, &r).ok());
  EXPECT_EQ(r.numTiles, 4u);
  EXPECT_EQ(r.numReplicas, 2u);
  for (uint64_t t = 0; t < 4; ++t) {
    int ranks[2];
    r.ReplicasOf(t, ranks);
    EXPECT_EQ(ranks[0], 4 + int(t));
    EXPECT_EQ(ranks[1], 8 + int(t));
  }
}

TEST(M2nLayout, PairRules) {
  const TensorLayout src = Layout({2, 8}, 2, {4}, 0, {0});
  EXPECT_TRUE(ResolveTwo(src, Layout({8, 4}, 2, {2}, 4, {1}), 6).ok());
  // Global [8, 8] against [8, 6].
  EXPECT_EQ(ResolveTwo(src, Layout({8, 3}, 2, {2}, 4, {1}), 6).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveTwo(src, Layout({64}, 2, {1}, 4, {R}), 6).code, StatusCode::kInvalidArgument);
  EXPECT_EQ(ResolveTwo(src, Layout({8, 4}, 4, {2}, 4, {1}), 6).code, StatusCode::kInvalidArgument);
  // Colocated meshes are unsupported, except on a single-rank communicator.
  EXPECT_EQ(ResolveTwo(src, Layout({8, 4}, 2, {2}, 3, {1}), 6).code, StatusCode::kUnsupported);
  EXPECT_TRUE(ResolveTwo(Layout({8, 8}, 2, {1}, 0, {R}), Layout({8, 8}, 2, {1}, 0, {R}), 1).ok());
}

TEST(M2nPlanner, ErrorsNameTheEntry) {
  std::vector<ReshardEntry> set = {
      {Layout({2, 8}, 2, {4}, 0, {0}), Layout({8, 4}, 2, {2}, 4, {1})},
      {Layout({2, 8}, 2, {4}, 0, {0}), Layout({8, 3}, 2, {2}, 4, {1})},
  };
  LogicalReshardPlan plan;
  Status s = PlanSet(set, 6, {}, nullptr, &plan);
  EXPECT_EQ(s.code, StatusCode::kInvalidArgument);
  EXPECT_EQ(s.message.rfind("entry 1: ", 0), 0u) << s.message;
}

// The RFC example: [8, 8] BF16 from Shard(0) over four ranks to Shard(1) over
// two. Every source sends a [2, 4] block, two strided rows, to each destination.
TEST(M2nPlanner, RfcExample) {
  std::vector<ReshardEntry> set = {
      {Layout({2, 8}, 2, {4}, 0, {0}), Layout({8, 4}, 2, {2}, 4, {1})}};
  LogicalReshardPlan plan = MustPlan(set, 6);
  const auto& fragments = plan.geometry->fragments;
  ASSERT_EQ(fragments.size(), 8u);
  for (size_t i = 0; i < fragments.size(); ++i) {
    const Fragment& f = fragments[i];
    const int dstCol = f.dstRank - 4;
    EXPECT_EQ(plan.owner[i], int(f.srcTile));
    EXPECT_EQ(f.region.innerBytes, 8u);
    EXPECT_EQ(f.region.outerDims, 1);
    EXPECT_EQ(f.region.count[0], 2u);
    EXPECT_EQ(f.region.srcStride[0], 16u);
    EXPECT_EQ(f.region.dstStride[0], 8u);
    EXPECT_EQ(f.region.srcOffset, uint64_t(dstCol * 8));
    EXPECT_EQ(f.region.dstOffset, f.srcTile * 16);
  }
  EXPECT_TRUE(VerifyPlan(plan, set, "rfc example"));
}

TEST(M2nPlanner, AlignedTilesMoveAsOneContiguousRun) {
  // Shard(0) over 4 ranks into Shard(0) over 2: each destination tile is two
  // whole source tiles.
  std::vector<ReshardEntry> set = {
      {Layout({2, 8}, 2, {4}, 0, {0}), Layout({4, 8}, 2, {2}, 4, {0})}};
  LogicalReshardPlan plan = MustPlan(set, 6);
  ASSERT_EQ(plan.geometry->fragments.size(), 4u);
  for (const Fragment& f : plan.geometry->fragments) {
    EXPECT_EQ(f.region.outerDims, 0);
    EXPECT_EQ(f.region.innerBytes, 32u);
  }
  EXPECT_TRUE(VerifyPlan(plan, set, "aligned"));
}

TEST(M2nPlanner, OuterLevelsMerge) {
  // [4, 4, 4]: both sides split dimension 1 in two, so a box spans its whole
  // local extent on each side, and dimensions 0 and 1 form one level of eight
  // runs. Dimension 2 is split two ways and four ways, so it stays inside.
  std::vector<ReshardEntry> set = {
      {Layout({4, 2, 2}, 4, {2, 2}, 0, {1, 2}), Layout({4, 2, 1}, 4, {2, 4}, 4, {1, 2})}};
  LogicalReshardPlan plan = MustPlan(set, 12);
  ASSERT_EQ(plan.geometry->fragments.size(), 8u);
  for (const Fragment& f : plan.geometry->fragments) {
    EXPECT_EQ(f.region.outerDims, 1);
    EXPECT_EQ(f.region.count[0], 8u);
    EXPECT_EQ(f.region.innerBytes, 4u);
    EXPECT_EQ(f.region.srcStride[0], 8u);
    EXPECT_EQ(f.region.dstStride[0], 4u);
  }
  EXPECT_TRUE(VerifyPlan(plan, set, "outer merge"));
}

// A dimension that neither side shards folds into its outer neighbour, which
// moves the same bytes: Qwen-VL's 5-D Conv3d patch embedding, a 4-D Conv2d, a
// replicated source, and a folded case whose regions match a 3-D plan's.
TEST(M2nPlanner, FoldsUnshardedDimensions) {
  const std::vector<std::pair<std::string, ReshardEntry>> cases = {
      {"conv3d [8, 3, 2, 4, 4], Shard(0) to Replicate",
       {Layout({2, 3, 2, 4, 4}, 2, {4}, 0, {0}), Layout({8, 3, 2, 4, 4}, 2, {2}, 4, {R})}},
      {"conv3d Shard(0) to Shard(1)",
       {Layout({2, 3, 2, 4, 4}, 2, {4}, 0, {0}), Layout({8, 1, 2, 4, 4}, 2, {3}, 4, {1})}},
      {"conv2d [6, 4, 3, 3] Replicate to Shard(2) over [2, 3]",
       {Layout({6, 4, 3, 3}, 4, {2}, 0, {R}), Layout({6, 4, 1, 3}, 4, {2, 3}, 2, {R, 2})}},
      {"replicated [2, 3, 4] into Shard(2)",
       {Layout({2, 3, 4}, 4, {1}, 0, {R}), Layout({2, 3, 2}, 4, {2}, 1, {2})}},
  };
  for (const auto& [what, entry] : cases) {
    const int commSize = 16;
    LogicalReshardPlan plan = MustPlan({entry}, commSize);
    ASSERT_EQ(plan.geometry->src.size(), 1u) << what;
    EXPECT_LE(plan.geometry->src[0].ndims, 2) << what;
    EXPECT_TRUE(VerifyPlan(plan, {entry}, what));
  }
  // The replicated [2, 3, 4] case: the destination's [2, 3] fold into six rows,
  // one level of six strided runs.
  LogicalReshardPlan plan = MustPlan({cases[3].second}, 16);
  for (const Fragment& f : plan.geometry->fragments) {
    EXPECT_EQ(f.region.outerDims, 1);
    EXPECT_EQ(f.region.count[0], 6u);
    EXPECT_EQ(f.region.innerBytes, 8u);
  }
}

TEST(M2nPlanner, FoldingKeepsShapeChecksAndLimits) {
  ResolvedLayout a, b;
  // [4, 6] and [6, 4] would both fold to [24].
  EXPECT_EQ(
      ResolvePair(Layout({4, 6}, 2, {1}, 0, {R}), Layout({6, 4}, 2, {1}, 1, {R}), 2, &a, &b).code,
      StatusCode::kInvalidArgument);
  // As would a [24] against a [4, 6].
  EXPECT_EQ(
      ResolvePair(Layout({24}, 2, {1}, 0, {R}), Layout({4, 6}, 2, {1}, 1, {R}), 2, &a, &b).code,
      StatusCode::kInvalidArgument);
  // Dimensions 1, 2 and 3 sharded, plus dimension 0, leave four after folding.
  EXPECT_EQ(ResolvePair(Layout({2, 1, 4, 4}, 2, {4}, 0, {1}),
                        Layout({2, 4, 2, 2}, 2, {2, 2}, 4, {2, 3}), 8, &a, &b)
                .code,
            StatusCode::kUnsupported);
  // Only Shard(1) and Shard(3) on a 5-D tensor: dimension 0, then 1 with 2 folded
  // in, then 3 with 4 folded in.
  ASSERT_TRUE(ResolvePair(Layout({2, 1, 3, 4, 5}, 2, {4}, 0, {1}),
                          Layout({2, 4, 3, 2, 5}, 2, {2}, 4, {3}), 6, &a, &b)
                  .ok());
  EXPECT_EQ(a.ndims, 3);
  EXPECT_EQ(a.local[0], 2u);
  EXPECT_EQ(a.local[1], 3u);
  EXPECT_EQ(a.local[2], 20u);
  EXPECT_EQ(b.local[2], 10u);
}

// Layouts from training that need three or four mesh axes.
TEST(M2nPlanner, ThreeAxisTrainingLayouts) {
  const std::vector<std::pair<std::string, ReshardEntry>> cases = {
      // Megatron experts with expert TP 2 and expert DP 2: stacked [E 8, 2I 8, H 4]
      // over [EDP 2, EP 2, ETP 2], into ATOM [DP 2, TP 2].
      {"megatron experts",
       {Layout({4, 4, 4}, 2, {2, 2, 2}, 0, {R, 0, 1}), Layout({8, 4, 4}, 2, {2, 2}, 8, {R, 1})}},
      // HSDP plus row-wise TP: [R 2, FSDP 2, TP 2] over [16, 16], into [DP 2, TP 2].
      {"hsdp + row-wise tp",
       {Layout({8, 8}, 2, {2, 2, 2}, 0, {R, 0, 1}), Layout({8, 16}, 2, {2, 2}, 8, {R, 0})}},
      // GQA with 4 KV heads at rollout TP 8: K projection [8, 6] from trainer TP 4
      // into [DP 2, 4, 2], each pair of TP ranks sharing a head.
      {"gqa tp 8", {Layout({2, 6}, 2, {4}, 0, {0}), Layout({2, 6}, 2, {2, 4, 2}, 4, {R, 0, R})}},
      // Four canonical axes on the source.
      {"four axes",
       {Layout({4, 4}, 2, {2, 2, 2, 2}, 0, {R, 0, R, 1}), Layout({8, 8}, 2, {2}, 16, {R})}},
  };
  for (const auto& [what, entry] : cases) {
    LogicalReshardPlan plan = MustPlan({entry}, 24);
    EXPECT_TRUE(VerifyPlan(plan, {entry}, what));
  }
}

// Every pair of small layouts: 1 to 3 dimensions, one- and two-axis meshes,
// every placement including repeated and dual-axis sharding, meshes in either
// order, and an idle rank that belongs to neither side.
TEST(M2nPlanner, ExhaustiveSmallLayoutsCoverExactlyOnce) {
  const std::vector<std::vector<int>> meshes = {{1},    {2},    {3},    {4},   {1, 2},
                                                {2, 1}, {2, 2}, {2, 3}, {3, 2}};
  int checked = 0;
  for (int ndims = 1; ndims <= 3; ++ndims) {
    const std::vector<uint64_t> global(ndims, 12);
    std::vector<TensorLayout> layouts;
    for (const auto& mesh : meshes) {
      const int axes = int(mesh.size());
      const int choices = ndims + 1;  // Replicate or Shard(d)
      for (int code = 0; code < (axes == 1 ? choices : choices * choices); ++code) {
        std::vector<int> placements(axes);
        std::vector<uint64_t> local = global;
        for (int a = 0, c = code; a < axes; ++a, c /= choices) {
          placements[a] = c % choices - 1;
          if (placements[a] != R) local[placements[a]] /= mesh[a];
        }
        layouts.push_back(Layout(local, 2, mesh, 0, placements));
      }
    }
    for (size_t i = 0; i < layouts.size(); ++i) {
      for (size_t j = 0; j < layouts.size(); ++j) {
        TensorLayout src = layouts[i];
        TensorLayout dst = layouts[j];
        int srcSize = 1, dstSize = 1;
        for (int x : src.mesh.dims) srcSize *= x;
        for (int x : dst.mesh.dims) dstSize *= x;
        const bool dstFirst = (i + j) % 2;
        src.mesh.startRank = dstFirst ? dstSize : 0;
        dst.mesh.startRank = dstFirst ? 0 : srcSize;
        const int commSize = srcSize + dstSize + 1;
        const std::vector<ReshardEntry> set = {{src, dst}};
        LogicalReshardPlan plan = MustPlan(set, commSize);
        if (!VerifyPlan(plan, set, Describe(src) + " -> " + Describe(dst))) return;
        ++checked;
      }
    }
  }
  // 28, 57 and 96 layouts for 1, 2 and 3 dimensions, all pairs of each.
  EXPECT_EQ(checked, 28 * 28 + 57 * 57 + 96 * 96);
}

// Three- and four-axis meshes, some with size-1 axes the planner drops: every
// placement on each, paired both ways with every one-axis layout, plus every
// pair of 2-D layouts on [2, 2, 2]. Layouts whose tiles don't divide are skipped.
TEST(M2nPlanner, ExhaustiveMultiAxisLayouts) {
  auto layoutsFor = [](const std::vector<uint64_t>& global,
                       const std::vector<std::vector<int>>& meshes) {
    const int choices = static_cast<int>(global.size()) + 1;  // Replicate or Shard(d)
    std::vector<TensorLayout> out;
    for (const auto& mesh : meshes) {
      int codes = 1;
      for (size_t a = 0; a < mesh.size(); ++a) codes *= choices;
      for (int code = 0; code < codes; ++code) {
        std::vector<int> placements(mesh.size());
        std::vector<uint64_t> local = global;
        bool divides = true;
        for (size_t a = 0, c = code; a < mesh.size(); ++a, c /= choices) {
          placements[a] = static_cast<int>(c % choices) - 1;
          if (placements[a] == R) continue;
          divides = divides && local[placements[a]] % mesh[a] == 0;
          local[placements[a]] /= mesh[a];
        }
        if (divides) out.push_back(Layout(local, 2, mesh, 0, placements));
      }
    }
    return out;
  };
  int checked = 0;
  // dstFirst puts the destination mesh at rank 0 and the source after it. The
  // caller picks it per pair so that the multi-axis layout sits at rank 0 in
  // half the pairs and after the other mesh in the rest, in both directions.
  auto check = [&checked](TensorLayout src, TensorLayout dst, bool dstFirst) {
    const int srcSize = MeshSize(src), dstSize = MeshSize(dst);
    src.mesh.startRank = dstFirst ? dstSize : 0;
    dst.mesh.startRank = dstFirst ? 0 : srcSize;
    const std::vector<ReshardEntry> set = {{src, dst}};
    LogicalReshardPlan plan = MustPlan(set, srcSize + dstSize + 1);
    ++checked;
    return VerifyPlan(plan, set, Describe(src) + " -> " + Describe(dst));
  };
  const std::vector<std::vector<uint64_t>> globals = {{24}, {24, 24}, {24, 6, 4}};
  for (const auto& global : globals) {
    std::vector<std::vector<int>> meshes = {{2, 2, 2}, {2, 1, 3}, {2, 2, 1, 2}};
    if (global.size() < 3) meshes.push_back({2, 2, 2, 2});
    const auto many = layoutsFor(global, meshes);
    const auto one = layoutsFor(global, {{1}, {2}, {3}, {4}});
    for (size_t i = 0; i < many.size(); ++i) {
      for (size_t j = 0; j < one.size(); ++j) {
        // flip: the multi-axis mesh m after the other one in both calls.
        const bool flip = (i + j) % 2;
        if (!check(many[i], one[j], flip) || !check(one[j], many[i], !flip)) return;
      }
    }
    if (global.size() == 2) {
      const auto cube = layoutsFor(global, {{2, 2, 2}});
      for (size_t i = 0; i < cube.size(); ++i) {
        for (size_t j = 0; j < cube.size(); ++j) {
          if (!check(cube[i], cube[j], (i + j) % 2)) return;
        }
      }
    }
  }
  // A different count means the sweep itself changed.
  EXPECT_EQ(checked, 15381);
}

TEST(M2nPlanner, ElementWidths) {
  for (uint32_t eb : {1u, 2u, 4u, 8u}) {
    std::vector<ReshardEntry> set = {
        {Layout({6, 4}, eb, {2, 3}, 0, {R, 1}), Layout({3, 12}, eb, {2, 2}, 6, {0, R})}};
    EXPECT_TRUE(VerifyPlan(MustPlan(set, 11), set, "eb " + std::to_string(eb)));
  }
}

// atomrl's GRPO dense case: [DP 2, TP 4] trainer into four TP2 replicas. Each
// source tile has two replicas, and each sends exactly half of its fragments.
TEST(M2nPlanner, OwnersBalanceAcrossReplicas) {
  std::vector<ReshardEntry> set = {
      {Layout({1024, 1024}, 2, {2, 4}, 0, {R, 0}), Layout({2048, 1024}, 2, {4, 2}, 8, {R, 0})}};
  LogicalReshardPlan plan = MustPlan(set, 16);
  ASSERT_EQ(plan.geometry->fragments.size(), 16u);
  const auto bytes = SendBytesPerRank(plan);
  for (int r = 0; r < 8; ++r) EXPECT_EQ(bytes[r], 2u * 1024 * 1024 * 2) << "rank " << r;
  for (int r = 8; r < 16; ++r) EXPECT_EQ(bytes[r], 0u);
}

// A set of uneven tensors balances to within the largest fragment.
TEST(M2nPlanner, SetPlanningBalancesUnevenTensors) {
  std::vector<ReshardEntry> set;
  for (uint64_t rows : {4096ull, 1024ull, 512ull, 3072ull, 256ull, 2048ull}) {
    set.push_back({Layout({rows / 4, 256}, 2, {2, 4}, 0, {R, 0}),
                   Layout({rows / 2, 256}, 2, {4, 2}, 8, {R, 0})});
  }
  LogicalReshardPlan plan = MustPlan(set, 16);
  uint64_t largest = 0;
  for (const Fragment& f : plan.geometry->fragments) largest = std::max(largest, f.region.Bytes());
  const auto bytes = SendBytesPerRank(plan);
  const auto [lo, hi] = std::minmax_element(bytes.begin(), bytes.begin() + 8);
  EXPECT_LE(*hi - *lo, largest);
  EXPECT_TRUE(VerifyPlan(plan, set, "uneven set"));
}

// Ungrouped calls that share a BalanceState alternate between replicas; without
// one, each call starts from zero and picks the same replica.
TEST(M2nPlanner, UngroupedCallsBalanceThroughState) {
  const std::vector<ReshardEntry> one = {
      {Layout({64}, 2, {2}, 0, {R}), Layout({64}, 2, {1}, 2, {R})}};
  BalanceState state;
  std::vector<int> owners, fresh;
  for (int call = 0; call < 4; ++call) {
    owners.push_back(OnlyOwner(MustPlan(one, 3, {}, &state)));
    fresh.push_back(OnlyOwner(MustPlan(one, 3)));
  }
  EXPECT_EQ(owners, (std::vector<int>{0, 1, 0, 1}));
  EXPECT_EQ(fresh, (std::vector<int>{0, 0, 0, 0}));
  EXPECT_EQ(state.rankBytes[0], 256u);
  EXPECT_EQ(state.rankBytes[1], 256u);
}

TEST(M2nPlanner, BalanceStateMustMatchTheCommunicator) {
  const std::vector<ReshardEntry> one = {
      {Layout({64}, 2, {2}, 0, {R}), Layout({64}, 2, {1}, 2, {R})}};
  BalanceState state;
  MustPlan(one, 3, {}, &state);
  LogicalReshardPlan plan;
  EXPECT_EQ(PlanSet(one, 4, {}, &state, &plan).code, StatusCode::kInvalidArgument);
  PlanOptions bad;
  bad.ranksPerNode = 2;
  EXPECT_EQ(PlanSet(one, 3, bad, nullptr, &plan).code, StatusCode::kInvalidArgument);
  bad = {};
  bad.nicOfRank = {0, 0};
  EXPECT_EQ(PlanSet(one, 3, bad, nullptr, &plan).code, StatusCode::kInvalidArgument);
}

// Two ranks per NIC: the second fragment goes to the idle NIC, not to the
// replica sharing the first one's NIC.
TEST(M2nPlanner, OwnersBalanceAcrossNics) {
  const std::vector<ReshardEntry> set = {
      {Layout({64}, 2, {4}, 0, {R}), Layout({32}, 2, {2}, 4, {0})}};
  PlanOptions options;
  options.nicOfRank = {0, 0, 1, 1, 2, 2};
  LogicalReshardPlan plan = MustPlan(set, 6, options);
  ASSERT_EQ(plan.owner.size(), 2u);
  EXPECT_EQ(plan.owner[0], 0);
  EXPECT_EQ(plan.owner[1], 2);
}

TEST(M2nPlanner, NodeAwarePrefersTheDestinationsNode) {
  // Replicas on ranks 7 (node 0) and 8 (node 1); destinations on node 0.
  const std::vector<ReshardEntry> set = {
      {Layout({64}, 2, {2}, 7, {R}), Layout({32}, 2, {2}, 5, {0})}};
  PlanOptions options;
  options.ranksPerNode = 8;
  options.loadBalance = LoadBalance::kNodeAware;
  EXPECT_EQ(MustPlan(set, 16, options).owner, (std::vector<int>{7, 7}));
  options.loadBalance = LoadBalance::kUniform;
  EXPECT_EQ(MustPlan(set, 16, options).owner, (std::vector<int>{7, 8}));
}

TEST(M2nPlanner, NodeAwareBreaksTiesOnTheRail) {
  // Replicas on ranks 2 and 3 of node 0; the destination is rank 7, local
  // index 3 on node 1. Equal load goes to the same-rail replica, rank 3.
  const std::vector<ReshardEntry> one = {
      {Layout({64}, 2, {2}, 2, {R}), Layout({64}, 2, {1}, 7, {R})}};
  PlanOptions options;
  options.ranksPerNode = 4;
  options.loadBalance = LoadBalance::kNodeAware;
  BalanceState state;
  EXPECT_EQ(OnlyOwner(MustPlan(one, 8, options, &state)), 3);
  EXPECT_EQ(OnlyOwner(MustPlan(one, 8, options, &state)), 2);
}

TEST(M2nPlanner, PlansAreDeterministic) {
  std::vector<ReshardEntry> set;
  for (uint64_t rows : {512ull, 128ull, 1024ull}) {
    set.push_back(
        {Layout({rows / 4, 64}, 2, {2, 4}, 0, {R, 0}), Layout({rows, 32}, 2, {4, 2}, 8, {R, 1})});
  }
  LogicalReshardPlan a = MustPlan(set, 17);
  LogicalReshardPlan b = MustPlan(set, 17);
  EXPECT_EQ(a.owner, b.owner);
  ASSERT_EQ(a.geometry->fragments.size(), b.geometry->fragments.size());
  for (size_t i = 0; i < a.geometry->fragments.size(); ++i) {
    const Fragment& x = a.geometry->fragments[i];
    const Fragment& y = b.geometry->fragments[i];
    EXPECT_EQ(x.dstRank, y.dstRank);
    EXPECT_EQ(x.srcTile, y.srcTile);
    EXPECT_EQ(x.region.srcOffset, y.region.srcOffset);
    EXPECT_EQ(x.region.dstOffset, y.region.dstOffset);
  }
}

TEST(M2nPlanner, RankViewsPartitionTheFragments) {
  std::vector<ReshardEntry> set = {
      {Layout({256, 64}, 2, {2, 4}, 0, {R, 0}), Layout({1024, 32}, 2, {4, 2}, 8, {R, 1})}};
  LogicalReshardPlan plan = MustPlan(set, 16);
  ASSERT_FALSE(plan.geometry->fragments.empty());
  std::vector<int> sent(plan.geometry->fragments.size(), 0);
  std::vector<int> received(plan.geometry->fragments.size(), 0);
  for (int r = 0; r < 16; ++r) {
    RankView v = BuildRankView(plan, r);
    for (uint32_t i : v.sends) {
      EXPECT_EQ(plan.owner[i], r);
      ++sent[i];
    }
    for (uint32_t i : v.recvs) {
      EXPECT_EQ(plan.geometry->fragments[i].dstRank, r);
      ++received[i];
    }
  }
  for (size_t i = 0; i < sent.size(); ++i) {
    EXPECT_EQ(sent[i], 1);
    EXPECT_EQ(received[i], 1);
  }
}

// A 4 PiB tensor plans without overflow; nothing is executed.
TEST(M2nPlanner, LargeShapesStay64BitClean) {
  const uint64_t rows = 1ull << 31, cols = 1ull << 20;
  std::vector<ReshardEntry> set = {
      {Layout({rows / 4, cols}, 2, {4}, 0, {0}), Layout({rows, cols / 2}, 2, {2}, 4, {1})}};
  LogicalReshardPlan plan = MustPlan(set, 6);
  const SetGeometry& g = *plan.geometry;
  EXPECT_EQ(g.totalBytes, rows * cols * 2);
  ASSERT_EQ(g.fragments.size(), 8u);
  for (const Fragment& f : g.fragments) {
    EXPECT_EQ(f.region.innerBytes, cols);  // cols / 2 BF16 elements
    EXPECT_EQ(f.region.count[0], rows / 4);
    EXPECT_EQ(f.region.srcStride[0], cols * 2);
    EXPECT_EQ(f.region.dstStride[0], cols);
    EXPECT_LE(f.region.SrcEnd(), g.src[0].localBytes);
    EXPECT_LE(f.region.DstEnd(), g.dst[0].localBytes);
  }
}

TEST(M2nPlanner, KeysCoverEveryInput) {
  const std::vector<ReshardEntry> base = {
      {Layout({2, 8}, 2, {4}, 0, {0}), Layout({8, 4}, 2, {2}, 4, {1})}};
  const std::string key = GeometryKey(base, 6);
  EXPECT_EQ(key, GeometryKey(base, 6));
  EXPECT_NE(key, GeometryKey(base, 7));
  auto changed = base;
  changed[0].dst.placements = {0};
  changed[0].dst.localShape = {4, 8};
  EXPECT_NE(key, GeometryKey(changed, 6));
  changed = base;
  changed[0].dst.mesh.startRank = 5;
  EXPECT_NE(key, GeometryKey(changed, 6));
  changed = base;
  changed[0].src.elementBytes = 4;
  changed[0].dst.elementBytes = 4;
  EXPECT_NE(key, GeometryKey(changed, 6));
  // Each side on its own, and the mesh's shape at the same rank count: a source
  // replicated over [4] and over [2, 2] are different layouts.
  changed = base;
  changed[0].src.localShape = {4, 8};
  EXPECT_NE(key, GeometryKey(changed, 6));
  changed = base;
  changed[0].src.mesh.dims = {2, 2};
  changed[0].src.placements = {0, R};
  EXPECT_NE(key, GeometryKey(changed, 6));
  changed = base;
  changed[0].src.placements = {R};
  EXPECT_NE(key, GeometryKey(changed, 6));
  // The set's size and order.
  const ReshardEntry other = {Layout({8, 8}, 2, {1}, 0, {R}), Layout({8, 2}, 2, {4}, 1, {1})};
  changed = base;
  changed.push_back(other);
  const std::string two = GeometryKey(changed, 6);
  EXPECT_NE(key, two);
  std::swap(changed[0], changed[1]);
  EXPECT_NE(two, GeometryKey(changed, 6));

  PlanOptions options;
  const std::string plan = PlanKey(base, 6, options, 1);
  EXPECT_NE(plan, PlanKey(base, 6, options, 2));
  options.loadBalance = LoadBalance::kNodeAware;
  EXPECT_NE(plan, PlanKey(base, 6, options, 1));
  options = {};
  options.ranksPerNode = 2;
  EXPECT_NE(plan, PlanKey(base, 6, options, 1));
  options = {};
  options.nicOfRank = {0, 0, 1, 1, 2, 2};
  const std::string nics = PlanKey(base, 6, options, 1);
  EXPECT_NE(plan, nics);
  options.nicOfRank = {0, 1, 0, 1, 2, 2};
  EXPECT_NE(nics, PlanKey(base, 6, options, 1));
}

TEST(M2nPlanCache, LruEvictionAndCounters) {
  PlanCache<int> cache(2);
  cache.Insert("a", std::make_shared<const int>(1));
  cache.Insert("b", std::make_shared<const int>(2));
  ASSERT_NE(cache.Find("a"), nullptr);  // a is now the most recent
  cache.Insert("c", std::make_shared<const int>(3));
  EXPECT_EQ(cache.Find("b"), nullptr);
  EXPECT_EQ(*cache.Find("a"), 1);
  EXPECT_EQ(*cache.Find("c"), 3);
  EXPECT_EQ(cache.size(), 2u);
  EXPECT_EQ(cache.hits(), 3u);
  EXPECT_EQ(cache.misses(), 1u);
  cache.Clear();
  EXPECT_EQ(cache.size(), 0u);
  EXPECT_EQ(cache.Find("a"), nullptr);
}

TEST(M2nPlanCache, SharesOneGeometryAcrossCalls) {
  const std::vector<ReshardEntry> set = {
      {Layout({2, 8}, 2, {4}, 0, {0}), Layout({8, 4}, 2, {2}, 4, {1})}};
  PlanCache<SetGeometry> cache(8);
  const std::string key = GeometryKey(set, 6);
  std::shared_ptr<const SetGeometry> geometry;
  ASSERT_EQ(cache.Find(key), nullptr);
  ASSERT_TRUE(BuildGeometry(set, 6, &geometry).ok());
  cache.Insert(key, geometry);
  auto hit = cache.Find(key);
  ASSERT_EQ(hit, geometry);
  LogicalReshardPlan plan;
  ASSERT_TRUE(AssignOwners(hit, {}, nullptr, &plan).ok());
  EXPECT_TRUE(VerifyPlan(plan, set, "cached geometry"));
}

// A process's local ranks share one cache from their own threads. Four slots
// for sixteen keys keep entries being evicted while other threads still hold
// them, which ASan checks; TSan checks the locking.
TEST(M2nPlanCache, ThreadsFindInsertAndClear) {
  PlanCache<std::vector<int>> cache(4);
  constexpr int kThreads = 8, kOps = 20000, kKeys = 16;
  std::atomic<uint64_t> finds{0}, wrong{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      uint64_t x = t + 1;
      for (int i = 0; i < kOps; ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        const int k = static_cast<int>((x >> 33) % kKeys);
        const std::string key = "key" + std::to_string(k);
        ++finds;
        if (auto v = cache.Find(key)) {
          if (v->size() != 64 || (*v)[63] != k) ++wrong;
        } else {
          cache.Insert(key, std::make_shared<const std::vector<int>>(64, k));
        }
        if (i % 4096 == 4095) cache.Clear();
      }
    });
  }
  for (auto& th : threads) th.join();
  EXPECT_EQ(wrong.load(), 0u);
  EXPECT_EQ(cache.hits() + cache.misses(), finds.load());
  EXPECT_LE(cache.size(), 4u);
}

// Local ranks assign owners from one shared geometry at the same time. Each
// must get the same plan, and nothing may write the geometry, which TSan checks.
TEST(M2nPlanner, ThreadsShareOneGeometry) {
  std::vector<ReshardEntry> set;
  for (uint64_t rows : {4096ull, 1024ull, 512ull, 3072ull}) {
    set.push_back({Layout({rows / 4, 256}, 2, {2, 4}, 0, {R, 0}),
                   Layout({rows / 2, 256}, 2, {4, 2}, 8, {R, 0})});
  }
  std::shared_ptr<const SetGeometry> geometry;
  ASSERT_TRUE(BuildGeometry(set, 16, &geometry).ok());
  LogicalReshardPlan reference;
  ASSERT_TRUE(AssignOwners(geometry, {}, nullptr, &reference).ok());

  constexpr int kThreads = 8;
  std::vector<std::vector<int>> owners(kThreads);
  std::vector<size_t> sends(kThreads);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      LogicalReshardPlan plan;
      if (!AssignOwners(geometry, {}, nullptr, &plan).ok()) return;
      sends[t] = BuildRankView(plan, t).sends.size();
      owners[t] = std::move(plan.owner);
    });
  }
  for (auto& th : threads) th.join();
  for (int t = 0; t < kThreads; ++t) {
    EXPECT_EQ(owners[t], reference.owner) << "thread " << t;
    EXPECT_EQ(sends[t], BuildRankView(reference, t).sends.size()) << "thread " << t;
  }
}

// An unsharded dimension of extent 1 folds away wherever it is. A leading one
// used to stay and count toward the three-dimension limit.
TEST(M2nPlanner, DropsUnitDimensionsAnywhere) {
  const std::vector<std::pair<std::string, ReshardEntry>> cases = {
      {"leading 1: [1, 8, 8, 8], [S1, S2] on [2, 2] to S3 on [2]",
       {Layout({1, 4, 4, 8}, 2, {2, 2}, 0, {1, 2}), Layout({1, 8, 8, 4}, 2, {2}, 4, {3})}},
      {"two leading 1s: [1, 1, 8, 8, 8]",
       {Layout({1, 1, 4, 4, 8}, 2, {2, 2}, 0, {2, 3}), Layout({1, 1, 8, 8, 4}, 2, {2}, 4, {4})}},
      {"all extents 1: [1, 1] replicated to two ranks",
       {Layout({1, 1}, 4, {1}, 0, {R}), Layout({1, 1}, 4, {2}, 1, {R})}},
      {"a sharded extent-1 tile stays: [4, 2] S0 over 4 to S1 over 2",
       {Layout({1, 2}, 2, {4}, 0, {0}), Layout({4, 1}, 2, {2}, 4, {1})}},
  };
  for (const auto& [what, entry] : cases) {
    LogicalReshardPlan plan = MustPlan({entry}, 6);
    ASSERT_EQ(plan.geometry->src.size(), 1u) << what;
    EXPECT_LE(plan.geometry->src[0].ndims, kMaxTensorDims) << what;
    EXPECT_TRUE(VerifyPlan(plan, {entry}, what));
  }
}

TEST(M2nPlanner, NicIdsAreGlobalAndDense) {
  const std::vector<ReshardEntry> one = {
      {Layout({64}, 2, {2}, 0, {R}), Layout({64}, 2, {1}, 2, {R})}};
  LogicalReshardPlan plan;
  PlanOptions options;
  for (int big : {3, 100000000, INT32_MAX}) {
    options.nicOfRank = {0, 1, big};
    EXPECT_EQ(PlanSet(one, 3, options, nullptr, &plan).code, StatusCode::kInvalidArgument) << big;
  }
  options.nicOfRank = {0, 1, 2};
  EXPECT_TRUE(PlanSet(one, 3, options, nullptr, &plan).ok());
}

TEST(M2nPlanner, CommunicatorSizeMustBePositive) {
  LogicalReshardPlan plan;
  for (int commSize : {0, -1}) {
    EXPECT_EQ(PlanSet({}, commSize, {}, nullptr, &plan).code, StatusCode::kInvalidArgument);
    std::shared_ptr<const SetGeometry> geometry;
    EXPECT_EQ(BuildGeometry({}, commSize, &geometry).code, StatusCode::kInvalidArgument);
  }
  EXPECT_TRUE(PlanSet({}, 1, {}, nullptr, &plan).ok());
}

// A plan that a failed call left default-constructed has no fragments to view.
TEST(M2nPlanner, FailedPlansGiveEmptyViews) {
  const LogicalReshardPlan none;
  EXPECT_TRUE(BuildRankView(none, 0).sends.empty());
  EXPECT_TRUE(BuildRankView(none, 0).recvs.empty());
  EXPECT_TRUE(SendBytesPerRank(none).empty());
  // Owners that do not match the geometry are not a plan either.
  const std::vector<ReshardEntry> set = {
      {Layout({2, 8}, 2, {4}, 0, {0}), Layout({8, 4}, 2, {2}, 4, {1})}};
  LogicalReshardPlan partial = MustPlan(set, 6);
  ASSERT_GT(partial.owner.size(), 1u);
  partial.owner.resize(1);
  EXPECT_TRUE(SendBytesPerRank(partial).empty());
}

// A balance state counted under one NIC map is refused under another, and works
// again once reset.
TEST(M2nPlanner, BalanceStateRefusesAnotherNicMap) {
  const std::vector<ReshardEntry> set = {
      {Layout({64}, 2, {4}, 0, {R}), Layout({32}, 2, {2}, 4, {0})}};
  PlanOptions options;
  options.nicOfRank = {0, 0, 1, 1, 2, 2};
  BalanceState state;
  LogicalReshardPlan plan;
  ASSERT_TRUE(PlanSet(set, 6, options, &state, &plan).ok());
  options.nicOfRank = {0, 1, 0, 1, 2, 2};
  EXPECT_EQ(PlanSet(set, 6, options, &state, &plan).code, StatusCode::kInvalidArgument);
  state = {};
  EXPECT_TRUE(PlanSet(set, 6, options, &state, &plan).ok());
  EXPECT_EQ(state.nicOfRank, options.nicOfRank);
}

// Under kNodeAware, an owner on the destination's node sends over xGMI, so its
// NIC stays free for off-node fragments. Ranks per node 4; the source is
// [DP 2, TP 2] on ranks 2-5 (tile 0 on {2, 4}, tile 1 on {3, 5}). Entry 0 goes
// to ranks 0-1, on node 0 with ranks 2 and 3; entry 1's four quarter tiles go to
// ranks 8-11 on node 2. Charging entry 0 to the NICs of ranks 2 and 3 put all of
// entry 1 on ranks 4 and 5; now each of the four NICs sends one quarter.
TEST(M2nPlanner, NodeAwareChargesOnlyOffNodeBytesToNics) {
  const std::vector<ReshardEntry> set = {
      {Layout({1024, 512}, 2, {2, 2}, 2, {R, 0}), Layout({1024, 512}, 2, {2}, 0, {0})},
      {Layout({512, 512}, 2, {2, 2}, 2, {R, 0}), Layout({256, 512}, 2, {4}, 8, {0})}};
  PlanOptions options;
  options.ranksPerNode = 4;
  options.loadBalance = LoadBalance::kNodeAware;
  BalanceState state;
  LogicalReshardPlan plan = MustPlan(set, 12, options, &state);
  ASSERT_TRUE(VerifyPlan(plan, set, "node-aware NIC accounting"));
  const uint64_t quarter = 256 * 512 * 2;
  for (int r = 2; r <= 5; ++r) EXPECT_EQ(state.nicBytes[r], quarter) << "NIC of rank " << r;
  EXPECT_EQ(state.rankBytes[2], 4 * quarter + quarter);  // entry 0's tile plus a quarter
  EXPECT_EQ(state.rankBytes[4], quarter);
}

// The set's total byte count is checked per entry, so the error names it.
TEST(M2nPlanner, TotalOverflowNamesTheEntry) {
  const uint64_t huge = uint64_t{1} << 61;  // 2^62 bytes in BF16
  const std::vector<ReshardEntry> set = {
      {Layout({8}, 2, {1}, 0, {R}), Layout({8}, 2, {1}, 1, {R})},
      {Layout({huge}, 2, {1}, 0, {R}), Layout({huge}, 2, {4}, 1, {R})}};
  LogicalReshardPlan plan;
  Status s = PlanSet(set, 5, {}, nullptr, &plan);
  EXPECT_EQ(s.code, StatusCode::kInvalidArgument);
  EXPECT_EQ(s.message.rfind("entry 1: ", 0), 0u) << s.message;
}

// A set whose geometry would take more host memory than the limit fails before
// allocating anything: FSDP Shard(0) over 1024 ranks into [DP 128, TP 8]
// Shard(1) is a million fragments per tensor.
TEST(M2nPlanner, GeometryMemoryIsBounded) {
  const ReshardEntry fsdpToTp = {Layout({8, 4096}, 2, {1024}, 0, {0}),
                                 Layout({8192, 512}, 2, {128, 8}, 1024, {R, 1})};
  std::shared_ptr<const SetGeometry> geometry;
  ASSERT_TRUE(BuildGeometry({fsdpToTp}, 2048, &geometry).ok());
  EXPECT_EQ(geometry->fragments.size(), 1024u * 1024u);
  geometry.reset();
  const std::vector<ReshardEntry> model(64, fsdpToTp);
  Status s = BuildGeometry(model, 2048, &geometry);
  EXPECT_EQ(s.code, StatusCode::kUnsupported);
  EXPECT_NE(s.message.find("GiB of host memory"), std::string::npos) << s.message;
}
