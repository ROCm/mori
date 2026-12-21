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

// Region maps and consumer lists on the host: what box layouts can't describe (a
// destination filled from several sources, uneven byte ranges, a staging buffer as
// destination), validated like layouts; every fragment group's consumers; and the
// executor's streams, moved through the kernels' copy loop, reproducing the CPU oracle
// (ExecuteOnHost) for region maps and layouts alike. No HIP, CCO or GPU.

#include <gtest/gtest.h>

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "src/m2n/executor/copy.hpp"
#include "src/m2n/executor/schedule.hpp"
#include "src/m2n/planner/planner.hpp"
#include "src/m2n/planner/reference_executor.hpp"
#include "tests/cpp/m2n/m2n_oracle.hpp"
#include "tests/cpp/m2n/m2n_test_util.hpp"

using namespace mori::m2n;
using namespace mori::m2n::planner;
using namespace mori::m2n::executor;
using namespace m2n_test;

namespace {

// `bytes` contiguous bytes.
Region Span(uint64_t srcOffset, uint64_t dstOffset, uint64_t bytes) {
  Region r;
  r.srcOffset = srcOffset;
  r.dstOffset = dstOffset;
  r.innerBytes = bytes;
  return r;
}

// `rows` runs of `rowBytes`, each side with its own stride.
Region Rows(uint64_t srcOffset, uint64_t srcStride, uint64_t dstOffset, uint64_t dstStride,
            uint64_t rowBytes, uint64_t rows) {
  Region r;
  r.srcOffset = srcOffset;
  r.dstOffset = dstOffset;
  r.innerBytes = rowBytes;
  r.outerDims = 1;
  r.count[0] = rows;
  r.srcStride[0] = srcStride;
  r.dstStride[0] = dstStride;
  return r;
}

Status Plan(const RegionMap& map, int commSize, LogicalReshardPlan* plan) {
  std::shared_ptr<const SetGeometry> g;
  Status s = BuildMapGeometry(map, commSize, &g);
  if (!s.ok()) return s;
  return AssignOwners(g, {}, nullptr, plan);
}

Status Validate(const RegionMap& map, int commSize) {
  std::shared_ptr<const SetGeometry> g;
  return BuildMapGeometry(map, commSize, &g);
}

void ExpectInvalid(const RegionMap& map, int commSize, const std::string& text,
                   StatusCode code = StatusCode::kInvalidArgument) {
  Status s = Validate(map, commSize);
  EXPECT_EQ(s.code, code) << text << ": " << s.message;
  EXPECT_NE(s.message.find(text), std::string::npos) << s.message;
}

// Every rank's streams, built on copies of the oracle's sources and moved chunk by
// chunk through the copy loop the kernels run, must leave exactly the oracle's bytes.
bool StreamsMatchOracle(const LogicalReshardPlan& plan, uint64_t chunkBytes, uint32_t lanes,
                        const std::string& what) {
  HostOracle oracle;
  Status s = oracle.Run(plan, 11);
  if (!s.ok()) {
    ADD_FAILURE() << what << ": oracle: " << s.message;
    return false;
  }
  const SetGeometry& g = *plan.geometry;
  HostOracle::Tiles src = oracle.Sources(), dst;
  for (const auto& [key, bytes] : oracle.Expected()) {
    dst[key] = std::vector<uint8_t>(bytes.size(), HostOracle::kUnwritten);
  }
  std::vector<LocalTiles> tiles(g.commSize);
  for (int r = 0; r < g.commSize; ++r) {
    tiles[r].src.assign(g.numEntries, nullptr);
    tiles[r].dst.assign(g.numEntries, nullptr);
  }
  for (auto& [key, bytes] : src) tiles[key.second].src[key.first] = bytes.data();
  for (auto& [key, bytes] : dst) tiles[key.second].dst[key.first] = bytes.data();

  std::vector<std::vector<PairSchedule>> sched(g.commSize);
  for (int r = 0; r < g.commSize; ++r) {
    s = BuildSchedule(plan, r, tiles[r], &sched[r]);
    if (!s.ok()) {
      ADD_FAILURE() << what << ": rank " << r << ": " << s.message;
      return false;
    }
  }
  std::vector<char> store(chunkBytes + 64);
  char* payload = store.data() + (64 - reinterpret_cast<uintptr_t>(store.data()) % 64) % 64;
  for (int r = 0; r < g.commSize; ++r) {
    for (const PairSchedule& out : sched[r]) {
      if (out.role != kRoleSend) continue;
      const PairSchedule* in = nullptr;
      for (const PairSchedule& ps : sched[out.peer]) {
        if (ps.role == kRoleRecv && ps.peer == r) in = &ps;
      }
      if (!in || in->bytes != out.bytes) {
        ADD_FAILURE() << what << ": rank " << r << " streams " << out.bytes << " B to rank "
                      << out.peer << ", which expects " << (in ? in->bytes : 0) << " B";
        return false;
      }
      const uint32_t no = static_cast<uint32_t>(out.segments.size());
      const uint32_t ni = static_cast<uint32_t>(in->segments.size());
      for (uint64_t lo = 0; lo < out.bytes; lo += chunkBytes) {
        const uint64_t hi = std::min(lo + chunkBytes, out.bytes);
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          CopyStreamRange(out.segments.data(), 0, no, lo, hi, lo, payload, true, lane, lanes);
        }
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          CopyStreamRange(in->segments.data(), 0, ni, lo, hi, lo, payload, false, lane, lanes);
        }
      }
    }
  }
  for (const auto& [key, bytes] : oracle.Expected()) {
    if (dst[key] != bytes) {
      ADD_FAILURE() << what << ": entry " << key.first << " rank " << key.second
                    << " differs from the oracle";
      return false;
    }
  }
  return true;
}

void StreamsMatchOracleAll(const LogicalReshardPlan& plan, const std::string& what) {
  for (uint64_t chunk : {64ull, 192ull, 4096ull}) {
    for (uint32_t lanes : {1u, 7u}) {
      if (!StreamsMatchOracle(
              plan, chunk, lanes,
              what + " chunk " + std::to_string(chunk) + " lanes " + std::to_string(lanes))) {
        return;
      }
    }
  }
}

// A trainer at TP 4 (ranks 0-3) holding q, k and v, eight q rows and two k and v rows
// (GQA): each k or v row on two ranks. A rollout at TP 2 with two replicas (ranks 4-7)
// holding fused qkv: q rows 4j..4j+3, then k row j, then v row j.
constexpr uint64_t kRow = 256;
enum : uint32_t { kQ = 0, kK = 1, kV = 2, kQkv = 3 };

RegionMap FusedQkv() {
  RegionMap m;
  m.numEntries = 4;
  for (int i = 0; i < 4; ++i) m.sources.push_back({kQ, 2 * kRow, {i}});  // sources 0-3
  m.sources.push_back({kK, kRow, {0, 1}});                               // 4: k row 0
  m.sources.push_back({kK, kRow, {2, 3}});                               // 5: k row 1
  m.sources.push_back({kV, kRow, {0, 1}});                               // 6: v row 0
  m.sources.push_back({kV, kRow, {2, 3}});                               // 7: v row 1
  m.destinations.push_back({kQkv, 6 * kRow, {4, 6}});                    // TP rank 0
  m.destinations.push_back({kQkv, 6 * kRow, {5, 7}});                    // TP rank 1
  for (uint32_t j = 0; j < 2; ++j) {
    m.regions.push_back({2 * j, j, Span(0, 0, 2 * kRow)});
    m.regions.push_back({2 * j + 1, j, Span(0, 2 * kRow, 2 * kRow)});
    m.regions.push_back({4 + j, j, Span(0, 4 * kRow, kRow)});
    m.regions.push_back({6 + j, j, Span(0, 5 * kRow, kRow)});
  }
  return m;
}

}  // namespace

TEST(M2nRegionMap, FusedQkvFromSeparateSourcesWithGqaReplicas) {
  const RegionMap map = FusedQkv();
  std::shared_ptr<const SetGeometry> g;
  ASSERT_TRUE(BuildMapGeometry(map, 8, &g).ok());
  EXPECT_EQ(g->numEntries, 4u);
  EXPECT_EQ(g->fragments.size(), 16u);  // 8 regions, 2 consumers each
  EXPECT_EQ(g->groups.size(), 8u);
  EXPECT_EQ(g->totalBytes, 4 * 6 * kRow);
  // The k and v rows have two holders each, the q rows one.
  for (const Fragment& f : g->fragments) {
    EXPECT_EQ(f.entry, kQkv);
    EXPECT_EQ(g->NumReplicas(f), f.srcEntry == kQ ? 1u : 2u);
  }
  EXPECT_EQ(g->SrcBytes(kQ, 2), 2 * kRow);
  EXPECT_EQ(g->SrcBytes(kK, 3), kRow);
  EXPECT_EQ(g->SrcBytes(kQkv, 3), 0u);
  EXPECT_EQ(g->DstBytes(kQkv, 6), 6 * kRow);
  EXPECT_EQ(g->DstBytes(kQ, 6), 0u);

  LogicalReshardPlan plan;
  ASSERT_TRUE(AssignOwners(g, {}, nullptr, &plan).ok());
  EXPECT_TRUE(CheckOwners(plan).ok());
  // The k and v rows balance over their holders: every trainer rank sends 1.5 rows of
  // q to each replica, plus its share of k and v.
  const std::vector<uint64_t> sent = SendBytesPerRank(plan);
  for (int r = 0; r < 4; ++r) EXPECT_EQ(sent[r], 6 * kRow) << "rank " << r;
  for (int r = 4; r < 8; ++r) EXPECT_EQ(sent[r], 0u) << "rank " << r;

  // The oracle's qkv tiles are q, k and v laid end to end.
  HostOracle oracle;
  ASSERT_TRUE(oracle.Run(plan, 5).ok());
  for (int rank : {4, 5, 6, 7}) {
    const int j = (rank - 4) % 2;
    const std::vector<uint8_t>& got = oracle.Expected().at({kQkv, rank});
    std::vector<uint8_t> want;
    for (int i : {2 * j, 2 * j + 1}) {
      const auto& q = oracle.Sources().at({kQ, i});
      want.insert(want.end(), q.begin(), q.end());
    }
    for (uint32_t e : {kK, kV}) {
      const auto& row = oracle.Sources().at({e, 2 * j});
      want.insert(want.end(), row.begin(), row.end());
    }
    EXPECT_EQ(got, want) << "rank " << rank;
  }
  StreamsMatchOracleAll(plan, "fused qkv");
}

TEST(M2nRegionMap, UnevenRanges) {
  // A flat buffer of 1000 bytes in three uneven shards (FSDP) into two halves.
  RegionMap m;
  m.numEntries = 1;
  m.sources = {{0, 333, {0}}, {0, 500, {1}}, {0, 167, {2}}};
  m.destinations = {{0, 500, {3}}, {0, 500, {4}}};
  m.regions = {{0, 0, Span(0, 0, 333)},
               {1, 0, Span(0, 333, 167)},
               {1, 1, Span(167, 0, 333)},
               {2, 1, Span(0, 333, 167)}};
  LogicalReshardPlan plan;
  ASSERT_TRUE(Plan(m, 5, &plan).ok());
  HostOracle oracle;
  ASSERT_TRUE(oracle.Run(plan, 3).ok());
  std::vector<uint8_t> flat;
  for (int r : {0, 1, 2}) {
    const auto& s = oracle.Sources().at({0, r});
    flat.insert(flat.end(), s.begin(), s.end());
  }
  EXPECT_EQ(oracle.Expected().at({0, 3}), std::vector<uint8_t>(flat.begin(), flat.begin() + 500));
  EXPECT_EQ(oracle.Expected().at({0, 4}), std::vector<uint8_t>(flat.begin() + 500, flat.end()));
  StreamsMatchOracleAll(plan, "uneven ranges");
}

TEST(M2nRegionMap, StagingDestination) {
  // Rank 4 stages rows from two sources: every other 128-byte row of each 512-byte-row
  // source, packed contiguously, into a staging buffer that is no tensor.
  RegionMap m;
  m.numEntries = 2;
  m.sources = {{0, 8 * 512, {0, 1}}, {1, 8 * 512, {2}}};
  m.destinations = {{1, 2 * 8 * 128, {4}}};
  m.regions = {{0, 0, Rows(64, 512, 0, 128, 128, 8)}, {1, 0, Rows(0, 512, 8 * 128, 128, 128, 8)}};
  LogicalReshardPlan plan;
  ASSERT_TRUE(Plan(m, 5, &plan).ok());
  HostOracle oracle;
  ASSERT_TRUE(oracle.Run(plan, 9).ok());
  const auto& staged = oracle.Expected().at({1, 4});
  const auto& a = oracle.Sources().at({0, 0});
  const auto& b = oracle.Sources().at({1, 2});
  for (int row = 0; row < 8; ++row) {
    EXPECT_TRUE(std::equal(a.begin() + 64 + row * 512, a.begin() + 64 + row * 512 + 128,
                           staged.begin() + row * 128));
    EXPECT_TRUE(std::equal(b.begin() + row * 512, b.begin() + row * 512 + 128,
                           staged.begin() + 1024 + row * 128));
  }
  StreamsMatchOracleAll(plan, "staging");
}

TEST(M2nRegionMap, CoverageIsExact) {
  RegionMap m;
  m.numEntries = 1;
  m.sources = {{0, 64, {0}}};
  m.destinations = {{0, 64, {1}}};
  m.regions = {{0, 0, Span(0, 0, 32)}};
  ExpectInvalid(m, 2, "destination 0: bytes [32, 64) are written by no region");
  m.regions = {{0, 0, Span(0, 0, 40)}, {0, 0, Span(0, 32, 32)}};
  ExpectInvalid(m, 2, "bytes [32, 40) are written twice, by regions 0 and 1");
  // Strided rows that interleave cover it exactly...
  m.destinations = {{0, 64, {1}}};
  m.regions = {{0, 0, Rows(0, 16, 0, 16, 8, 4)}, {0, 0, Rows(8, 16, 8, 16, 8, 4)}};
  EXPECT_TRUE(Validate(m, 2).ok()) << Validate(m, 2).message;
  // ...and overlap when they don't.
  m.regions = {{0, 0, Rows(0, 16, 0, 16, 8, 4)}, {0, 0, Rows(8, 16, 4, 16, 8, 4)}};
  ExpectInvalid(m, 2, "written twice");
  // A destination no region writes.
  m.destinations = {{0, 64, {1}}, {0, 8, {0}}};
  m.regions = {{0, 0, Span(0, 0, 64)}};
  ExpectInvalid(m, 2, "destination 1: bytes [0, 8) are written by no region");
}

TEST(M2nRegionMap, RegionsStayInsideTheirBuffers) {
  RegionMap m;
  m.numEntries = 1;
  m.sources = {{0, 64, {0}}};
  m.destinations = {{0, 64, {1}}};
  m.regions = {{0, 0, Span(1, 0, 64)}};
  ExpectInvalid(m, 2, "region 0: reads past the end of source 0 (64 bytes)");
  m.regions = {{0, 0, Span(0, 8, 64)}};
  ExpectInvalid(m, 2, "region 0: writes past the end of destination 0 (64 bytes)");
  m.regions = {{0, 0, Rows(0, ~0ull / 2, 0, 16, 16, 4)}};
  ExpectInvalid(m, 2, "reads past the end");  // the strides overflow
  m.regions = {{1, 0, Span(0, 0, 64)}};
  ExpectInvalid(m, 2, "region 0: source 1, and the map has 1");
  m.regions = {{0, 1, Span(0, 0, 64)}};
  ExpectInvalid(m, 2, "region 0: destination 1, and the map has 1");
  m.regions = {{0, 0, Span(0, 0, 0)}};
  ExpectInvalid(m, 2, "region 0: no bytes");
  Region r = Rows(0, 16, 0, 16, 16, 4);
  r.count[0] = 0;
  m.regions = {{0, 0, r}};
  ExpectInvalid(m, 2, "region 0: a zero count");
  r = Span(0, 0, 64);
  r.count[1] = 2;  // a level past outerDims
  m.regions = {{0, 0, r}};
  ExpectInvalid(m, 2, "outer level 1 is unused");
  r = Span(0, 0, 64);
  r.outerDims = 3;
  m.regions = {{0, 0, r}};
  ExpectInvalid(m, 2, "region 0: 3 outer levels, at most 2");
}

TEST(M2nRegionMap, BuffersAndRanksAreChecked) {
  RegionMap good;
  good.numEntries = 2;
  good.sources = {{0, 64, {0}}};
  good.destinations = {{1, 64, {1, 2}}};
  good.regions = {{0, 0, Span(0, 0, 64)}};
  ASSERT_TRUE(Validate(good, 3).ok());
  ExpectInvalid(good, 0, "the communicator size must be positive");
  RegionMap m = good;
  m.numEntries = 0;
  ExpectInvalid(m, 3, "a region map needs at least one entry");
  m = good;
  m.sources[0].entry = 2;
  ExpectInvalid(m, 3, "source 0: entry 2 outside the map's 2 entries");
  m = good;
  m.destinations[0].ranks = {1, 3};
  ExpectInvalid(m, 3, "destination 0: rank 3 outside the communicator of 3");
  m = good;
  m.destinations[0].ranks = {2, 1};
  ExpectInvalid(m, 3, "destination 0: ranks must be ascending and distinct");
  m = good;
  m.sources[0].ranks = {};
  ExpectInvalid(m, 3, "source 0: no ranks");
  m = good;
  m.sources[0].bytes = 0;
  ExpectInvalid(m, 3, "source 0: no bytes");
  // A rank binds one buffer per entry and side.
  m = good;
  m.sources.push_back({0, 64, {0}});
  ExpectInvalid(m, 3, "sources 0 and 1 are both bound by rank 0 at entry 0");
  m = good;
  m.destinations.push_back({1, 64, {2}});
  m.regions.push_back({0, 1, Span(0, 0, 64)});
  ExpectInvalid(m, 3, "destinations 0 and 1 are both bound by rank 2 at entry 1");
}

TEST(M2nRegionMap, TooManyRunsIsUnsupportedBeforeAnythingIsExpanded) {
  // 2^23 separate one-byte runs into a 16 MiB destination: refused from the region's
  // counts alone, so the test allocates nothing of that size.
  RegionMap m;
  m.numEntries = 1;
  m.sources = {{0, 1, {0}}};
  m.destinations = {{0, uint64_t{1} << 24, {1}}};
  Region r;
  r.innerBytes = 1;
  r.outerDims = 2;
  r.count[0] = 1 << 12;
  r.count[1] = 1 << 11;
  r.dstStride[0] = 1 << 12;
  r.dstStride[1] = 2;
  m.regions = {{0, 0, r}};
  ExpectInvalid(m, 2, "separate byte runs", StatusCode::kUnsupported);
}

TEST(M2nRegionMap, KeysCoverEveryField) {
  const RegionMap base = FusedQkv();
  const std::string key = MapGeometryKey(base, 8);
  EXPECT_EQ(key, MapGeometryKey(FusedQkv(), 8));
  std::set<std::string> keys{key};
  auto vary = [&](auto mutate) {
    RegionMap m = base;
    mutate(m);
    keys.insert(MapGeometryKey(m, 8));
  };
  vary([](RegionMap& m) { m.numEntries = 5; });
  vary([](RegionMap& m) { m.sources[4].ranks = {0, 2}; });
  vary([](RegionMap& m) { m.sources[0].bytes += 1; });
  vary([](RegionMap& m) { m.destinations[1].entry = 2; });
  vary([](RegionMap& m) { m.regions[3].src = 5; });
  vary([](RegionMap& m) { m.regions[3].region.dstOffset += 1; });
  vary([](RegionMap& m) { m.regions[3].region.count[0] = 2; });
  vary([](RegionMap& m) { std::swap(m.regions[0], m.regions[1]); });
  EXPECT_EQ(keys.size(), 9u);
  EXPECT_NE(MapGeometryKey(base, 4), key);
  EXPECT_NE(MapGeometryKey(RegionMap{}, 8), GeometryKey({}, 8));
}

TEST(M2nRegionMap, ExecutorRejectsASelfSendThatTheOracleCopies) {
  // Rank 0 holds the source and consumes the destination: the oracle copies locally,
  // and the executor, which has no same-rank path, says so.
  RegionMap m;
  m.numEntries = 1;
  m.sources = {{0, 64, {0}}};
  m.destinations = {{0, 64, {0}}};
  m.regions = {{0, 0, Span(0, 0, 64)}};
  LogicalReshardPlan plan;
  ASSERT_TRUE(Plan(m, 1, &plan).ok());
  HostOracle oracle;
  ASSERT_TRUE(oracle.Run(plan, 1).ok());
  EXPECT_EQ(oracle.Expected().at({0, 0}), oracle.Sources().at({0, 0}));
  ScheduleTemplate t;
  Status s = BuildScheduleTemplate(plan, 0, &t);
  EXPECT_EQ(s.code, StatusCode::kUnsupported);
  EXPECT_NE(s.message.find("would send to itself"), std::string::npos) << s.message;
}

TEST(M2nRegionMap, CheckOwnersCatchesAnOwnerWithoutTheSource) {
  LogicalReshardPlan plan;
  ASSERT_TRUE(Plan(FusedQkv(), 8, &plan).ok());
  ASSERT_TRUE(CheckOwners(plan).ok());
  plan.owner[0] = 7;  // a rollout rank, which holds no source
  Status s = CheckOwners(plan);
  EXPECT_FALSE(s.ok());
  EXPECT_NE(s.message.find("rank 7 does not hold its source tile"), std::string::npos) << s.message;
  EXPECT_FALSE(CheckOwners(LogicalReshardPlan{}).ok());
}

TEST(M2nConsumerLists, LayoutGroupsListEachDestinationTilesReplicas) {
  // A [4] source mesh sharding rows into a [2, 2] mesh replicated on its first axis:
  // every destination tile has two consumers.
  const std::vector<ReshardEntry> set = {
      {Layout({4, 8}, 2, {4}, 0, {0}), Layout({8, 8}, 2, {2, 2}, 4, {R, 0})},
      {Layout({6, 4}, 4, {2}, 0, {1}), Layout({6, 8}, 4, {1}, 2, {R})}};
  std::shared_ptr<const SetGeometry> g;
  ASSERT_TRUE(BuildGeometry(set, 8, &g).ok());
  std::vector<int> seen(g->fragments.size(), 0);
  for (const FragmentGroup& grp : g->groups) {
    ASSERT_LT(grp.begin, grp.end);
    const Fragment& first = g->fragments[g->groupFragments[grp.begin]];
    const ResolvedLayout& dst = g->dst[first.entry];
    std::vector<int> want(dst.numReplicas), got;
    dst.ReplicasOf(grp.dstTile, want.data());
    for (uint32_t k = grp.begin; k < grp.end; ++k) {
      const uint32_t i = g->groupFragments[k];
      ++seen[i];
      const Fragment& f = g->fragments[i];
      got.push_back(f.dstRank);
      // One group carries one source tile's bytes into one destination tile.
      EXPECT_EQ(f.entry, first.entry);
      EXPECT_EQ(f.srcEntry, f.entry);
      EXPECT_EQ(f.srcTile, first.srcTile);
      EXPECT_EQ(f.region.srcOffset, first.region.srcOffset);
      EXPECT_EQ(f.region.dstOffset, first.region.dstOffset);
      EXPECT_EQ(f.region.Bytes(), first.region.Bytes());
    }
    EXPECT_EQ(got, want);
  }
  // Every fragment in exactly one group; the replicated entry has half as many groups.
  for (int n : seen) EXPECT_EQ(n, 1);
  size_t groups0 = 0, fragments0 = 0;
  for (const FragmentGroup& grp : g->groups) {
    if (g->fragments[g->groupFragments[grp.begin]].entry == 0) ++groups0;
  }
  for (const Fragment& f : g->fragments) fragments0 += f.entry == 0;
  EXPECT_EQ(2 * groups0, fragments0);
}

TEST(M2nOracle, StreamsReproduceTheOracleForLayouts) {
  const std::vector<std::vector<ReshardEntry>> sets = {
      {{Layout({2, 8}, 2, {4}, 0, {0}), Layout({8, 4}, 2, {2}, 4, {1})}},
      {{Layout({10, 3}, 1, {2}, 0, {1}), Layout({5, 6}, 1, {2}, 2, {0})}},
      {{Layout({4, 8}, 2, {4}, 0, {0}), Layout({8, 8}, 2, {2, 2}, 4, {R, 0})},
       {Layout({6, 4}, 4, {2}, 0, {1}), Layout({6, 8}, 4, {1}, 2, {R})}},
  };
  const int commSizes[] = {6, 4, 8};
  for (size_t k = 0; k < sets.size(); ++k) {
    const std::vector<ReshardEntry>& set = sets[k];
    LogicalReshardPlan plan;
    ASSERT_TRUE(PlanSet(set, commSizes[k], {}, nullptr, &plan).ok());
    // On tiles filled from the descriptor, the oracle leaves the descriptor's bytes.
    HostOracle oracle;
    ASSERT_TRUE(oracle
                    .RunWith(plan, [&set](uint32_t e, int r,
                                          uint64_t) { return RawTile(e, set[e].src, r, 7); })
                    .ok());
    for (const auto& [key, bytes] : oracle.Expected()) {
      EXPECT_EQ(bytes, RawTile(key.first, set[key.first].dst, key.second, 7))
          << "set " << k << " entry " << key.first << " rank " << key.second;
    }
    StreamsMatchOracleAll(plan, "layout set " + std::to_string(k));
  }
}
