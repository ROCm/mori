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

// Executor schedules and the chunk copy loop, on the host: every rank's streams
// are built from a plan, and each sender packs its stream to a peer chunk by chunk
// into a payload that the peer unpacks with its own schedule, using copy.hpp,
// the loop the kernels run. No HIP, CCO or GPU.

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "src/m2n/executor/copy.hpp"
#include "src/m2n/executor/schedule.hpp"
#include "src/m2n/planner/planner.hpp"
#include "tests/cpp/m2n/m2n_test_util.hpp"

using namespace mori::m2n;
using namespace mori::m2n::executor;
using namespace m2n_test;

namespace {

using Set = std::vector<planner::ReshardEntry>;

// Moves `set` through the schedules and the copy loop. `lanes` splits each copy
// the way a block's threads do, and `chunkBytes` cuts the streams.
bool Simulate(const Set& set, int commSize, uint64_t chunkBytes, uint32_t lanes,
              const std::string& what) {
  planner::LogicalReshardPlan plan;
  planner::Status s = planner::PlanSet(set, commSize, {}, nullptr, &plan);
  if (!s.ok()) {
    ADD_FAILURE() << what << ": " << s.message;
    return false;
  }
  std::map<std::pair<uint32_t, int>, std::vector<uint8_t>> src, dst;
  std::vector<LocalTiles> tiles(commSize);
  for (auto& t : tiles) {
    t.src.assign(set.size(), nullptr);
    t.dst.assign(set.size(), nullptr);
  }
  for (uint32_t e = 0; e < set.size(); ++e) {
    for (int r = 0; r < commSize; ++r) {
      if (InMesh(set[e].src, r)) {
        src[{e, r}] = RawTile(e, set[e].src, r, 7);
        tiles[r].src[e] = src[{e, r}].data();
      }
      if (InMesh(set[e].dst, r)) {
        dst[{e, r}] = std::vector<uint8_t>(TileBytes(set[e].dst), 0xCD);
        tiles[r].dst[e] = dst[{e, r}].data();
      }
    }
  }
  std::vector<std::vector<PairSchedule>> sched(commSize);
  size_t recvStreams = 0;
  for (int r = 0; r < commSize; ++r) {
    s = BuildSchedule(plan, r, tiles[r], &sched[r]);
    if (!s.ok()) {
      ADD_FAILURE() << what << ": rank " << r << ": " << s.message;
      return false;
    }
    for (const PairSchedule& ps : sched[r]) recvStreams += ps.role == kRoleRecv;
  }

  std::vector<char> store(chunkBytes + 64);
  char* payload = store.data() + (64 - reinterpret_cast<uintptr_t>(store.data()) % 64) % 64;
  size_t sendStreams = 0;
  for (int r = 0; r < commSize; ++r) {
    for (const PairSchedule& out : sched[r]) {
      if (out.role != kRoleSend) continue;
      ++sendStreams;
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
        std::fill(store.begin(), store.end(), char(0xEE));
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          CopyStreamRange(out.segments.data(), 0, no, lo, hi, lo, payload, true, lane, lanes);
        }
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          CopyStreamRange(in->segments.data(), 0, ni, lo, hi, lo, payload, false, lane, lanes);
        }
      }
    }
  }
  if (sendStreams != recvStreams) {
    ADD_FAILURE() << what << ": " << sendStreams << " send streams, " << recvStreams << " receive streams";
    return false;
  }
  for (const auto& [key, bytes] : dst) {
    if (bytes != RawTile(key.first, set[key.first].dst, key.second, 7)) {
      ADD_FAILURE() << what << ": entry " << key.first << " rank " << key.second << " differs";
      return false;
    }
  }
  return true;
}

void SimulateAll(const Set& set, int commSize, const std::string& what) {
  for (uint64_t chunk : {64ull, 192ull, 4096ull, 1ull << 20}) {
    for (uint32_t lanes : {1u, 7u}) {
      if (!Simulate(set, commSize, chunk, lanes,
                    what + " chunk " + std::to_string(chunk) + " lanes " + std::to_string(lanes))) {
        return;
      }
    }
  }
}

}  // namespace

TEST(M2nSchedule, CopyUnitIsTheCommonAlignment) {
  SegDesc s{};
  s.addr = 0x1000;
  s.inner = 64;
  s.count0 = s.count1 = 1;
  EXPECT_EQ(CopyUnit(s), 16u);
  s.streamOffset = 6;
  EXPECT_EQ(CopyUnit(s), 2u);
  s.streamOffset = 0;
  s.count0 = 4;
  s.stride0 = 24;  // a repeating level's stride counts
  EXPECT_EQ(CopyUnit(s), 8u);
  s.count0 = 1;  // a single run's stride does not
  EXPECT_EQ(CopyUnit(s), 16u);
  s.addr = 0x1003;
  EXPECT_EQ(CopyUnit(s), 1u);
}

// A sender needs its source tile and a receiver its destination tile; a rank in
// neither mesh (rank 6 of 7) has no streams and needs neither.
TEST(M2nSchedule, MissingTilesAreErrors) {
  const Set set = {{Layout({2, 8}, 2, {4}, 0, {0}), Layout({8, 4}, 2, {2}, 4, {1})}};
  planner::LogicalReshardPlan plan;
  ASSERT_TRUE(planner::PlanSet(set, 7, {}, nullptr, &plan).ok());
  std::vector<PairSchedule> out;
  const LocalTiles none{{nullptr}, {nullptr}};
  EXPECT_EQ(BuildSchedule(plan, 0, none, &out).code, planner::StatusCode::kInvalidArgument);
  EXPECT_EQ(BuildSchedule(plan, 4, none, &out).code, planner::StatusCode::kInvalidArgument);
  ASSERT_TRUE(BuildSchedule(plan, 6, none, &out).ok());
  EXPECT_TRUE(out.empty());
}

// A template holds offsets into the tiles: placed on two sets of tiles, every segment
// moves by its tile's base address, and its copy unit follows that base's alignment.
TEST(M2nSchedule, TemplateServesAnyTiles) {
  const Set set = {{Layout({64, 256}, 2, {4}, 0, {0}), Layout({256, 64}, 2, {4}, 4, {1})}};
  planner::LogicalReshardPlan plan;
  ASSERT_TRUE(planner::PlanSet(set, 8, {}, nullptr, &plan).ok());
  ScheduleTemplate t;
  ASSERT_TRUE(BuildScheduleTemplate(plan, 0, &t).ok());
  ASSERT_EQ(t.pairs.size(), 4u);
  const LocalTiles a{{reinterpret_cast<const void*>(uintptr_t{0x100000})}, {nullptr}};
  const LocalTiles b{{reinterpret_cast<const void*>(uintptr_t{0x200008})}, {nullptr}};
  ASSERT_TRUE(CheckTiles(t, a).ok());
  size_t k = 0;
  for (const PairSchedule& p : t.pairs) {
    EXPECT_EQ(p.role, kRoleSend);
    for (const SegDesc& seg : p.segments) {
      const SegDesc sa = PlaceSegment(t, a, p.role, k, seg);
      const SegDesc sb = PlaceSegment(t, b, p.role, k, seg);
      EXPECT_EQ(sa.addr, 0x100000 + seg.addr);
      EXPECT_EQ(sb.addr, 0x200008 + seg.addr);
      EXPECT_EQ(sa.unit, 16u);  // 128-byte runs in 512-byte rows
      EXPECT_EQ(sb.unit, 8u);
      ++k;
    }
  }
  EXPECT_EQ(k, t.numSegments);
}

// The RFC example: [8, 8] BF16 from Shard(0) over four ranks to Shard(1) over two.
TEST(M2nSchedule, RfcExample) {
  SimulateAll({{Layout({2, 8}, 2, {4}, 0, {0}), Layout({8, 4}, 2, {2}, 4, {1})}}, 6, "rfc");
}

// Every copy width, including runs of odd byte counts.
TEST(M2nSchedule, ElementWidthsAndOddRuns) {
  for (uint32_t eb : {1u, 2u, 4u, 8u}) {
    SimulateAll({{Layout({10, 3}, eb, {2}, 0, {1}), Layout({5, 6}, eb, {2}, 2, {0})}}, 4,
                "eb " + std::to_string(eb));
  }
  // Inner runs of 3 bytes after a 5-byte entry shift every later stream offset.
  SimulateAll({{Layout({5}, 1, {1}, 0, {R}), Layout({5}, 1, {1}, 1, {R})},
               {Layout({10, 3}, 2, {2}, 0, {1}), Layout({5, 6}, 2, {2}, 2, {0})}},
              4, "odd offsets");
}

// Two outer levels, replicated sources choosing owners, idle ranks, both directions.
TEST(M2nSchedule, ShapesAndDirections) {
  SimulateAll({{Layout({4, 6, 8}, 2, {2, 2}, 0, {0, 2}), Layout({8, 3, 16}, 2, {2}, 4, {1})}}, 6,
              "3-D two outer levels");
  SimulateAll({{Layout({256, 64}, 2, {4}, 0, {R}), Layout({64, 64}, 2, {4}, 4, {0})}}, 8,
              "replicated to Shard(0)");
  SimulateAll({{Layout({64, 96}, 2, {2}, 6, {0}), Layout({128, 16}, 2, {6}, 0, {1})}}, 8,
              "2 -> 6, destination first");
  SimulateAll({{Layout({1024, 1024}, 2, {2, 4}, 0, {R, 0}),
                Layout({2048, 1024}, 2, {4, 2}, 8, {R, 0})}},
              17, "GRPO dense [DP2,TP4] -> [DP4,TP2], idle rank 16");
}

// A model-like set: streams cross entry boundaries inside one chunk.
TEST(M2nSchedule, ManyEntriesShareStreams) {
  Set set;
  for (uint64_t rows : {4096ull, 1024ull, 512ull, 3072ull, 256ull, 2048ull, 8ull, 24ull}) {
    set.push_back({Layout({rows / 4, 64}, 2, {2, 4}, 0, {R, 0}),
                   Layout({rows / 2, 64}, 2, {4, 2}, 8, {R, 0})});
    set.push_back({Layout({rows, 16}, 2, {2, 4}, 0, {R, 1}),
                   Layout({rows / 8, 64}, 2, {8}, 8, {0})});
  }
  SimulateAll(set, 16, "16 entries");
}

// Every pair of small layouts on one- and two-axis meshes, both orders.
TEST(M2nSchedule, SmallLayoutSweep) {
  const std::vector<uint64_t> global = {12, 8};
  std::vector<TensorLayout> layouts;
  for (const std::vector<int>& mesh :
       std::vector<std::vector<int>>{{1}, {2}, {3}, {4}, {2, 2}, {3, 2}}) {
    const int choices = 3;  // Replicate, Shard(0), Shard(1)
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
      if (divides) layouts.push_back(Layout(local, 2, mesh, 0, placements));
    }
  }
  int checked = 0;
  for (size_t i = 0; i < layouts.size(); ++i) {
    for (size_t j = 0; j < layouts.size(); ++j) {
      TensorLayout a = layouts[i], b = layouts[j];
      const bool flip = (i + j) % 2;
      (flip ? b : a).mesh.startRank = 0;
      (flip ? a : b).mesh.startRank = MeshSize(flip ? b : a);
      const int commSize = MeshSize(a) + MeshSize(b);
      for (uint64_t chunk : {64ull, 1ull << 20}) {
        if (!Simulate({{a, b}}, commSize, chunk, 3, Describe(a) + " -> " + Describe(b))) return;
        ++checked;
      }
    }
  }
  EXPECT_GT(checked, 1000);
}
