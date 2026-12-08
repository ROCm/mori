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

// ChooseScheduleParams, the one place the executor decides how each stream moves:
// what it decides, and that it decides exactly what Communicator::CheckPairs and
// FillTable decided inline before it existed. No HIP, CCO or GPU.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "src/m2n/executor/schedule.hpp"

using namespace mori::m2n;
using namespace mori::m2n::executor;

namespace {

ScheduleTemplate Template(int rank, std::vector<std::pair<int, uint64_t>> peers) {
  ScheduleTemplate t;
  t.rank = rank;
  for (size_t i = 0; i < peers.size(); ++i) {
    PairSchedule ps;
    ps.peer = peers[i].first;
    ps.role = i % 2 ? kRoleRecv : kRoleSend;
    ps.bytes = peers[i].second;
    t.pairs.push_back(ps);
  }
  return t;
}

ScheduleInputs Inputs(Transport transport, int nodeStart = 0, int nodeSize = 8) {
  ScheduleInputs in;
  in.slotBytes = 1 << 20;
  in.channels = 8;
  in.transport = transport;
  in.nodeStart = nodeStart;
  in.nodeSize = nodeSize;
  in.gdaReady = true;
  in.maxBlocks = 256;
  return in;
}

}  // namespace

TEST(M2nScheduleParams, SameNodePeersTakeTheConfiguredTransportOthersTheNic) {
  // Rank 9 on the second node of 8: peers 8 and 15 are local, 3 is not.
  const ScheduleTemplate t = Template(9, {{8, 1000}, {15, 100 << 20}, {3, 5 << 20}});
  for (Transport local : {kTransportLsa, kTransportSdma}) {
    ScheduleParams p;
    ASSERT_TRUE(ChooseScheduleParams(t, Inputs(local, 8), &p).ok());
    ASSERT_EQ(p.pairs.size(), 3u);
    EXPECT_EQ(p.pairs[0].transport, local);
    EXPECT_EQ(p.pairs[0].peerLsa, 0);
    EXPECT_EQ(p.pairs[1].transport, local);
    EXPECT_EQ(p.pairs[1].peerLsa, 7);
    EXPECT_EQ(p.pairs[2].transport, kTransportGda);
    EXPECT_EQ(p.pairs[2].peerLsa, -1);
    EXPECT_TRUE(p.anyGda);
    EXPECT_EQ(p.channels, 8);
    EXPECT_EQ(p.blocks, 24u);
    // A short stream gets the minimum chunk, a long one the slot's.
    EXPECT_EQ(p.pairs[0].chunkBytes, kMinChunkBytes);
    EXPECT_EQ(p.pairs[0].chunks, 1u);
    EXPECT_EQ(p.pairs[1].chunkBytes, 1u << 20);
    EXPECT_EQ(p.pairs[1].chunks, 100u);
  }
  // Within one node, no pair needs the NIC.
  ScheduleParams p;
  ASSERT_TRUE(
      ChooseScheduleParams(Template(1, {{0, 64}, {7, 64}}), Inputs(kTransportLsa), &p).ok());
  EXPECT_FALSE(p.anyGda);
}

TEST(M2nScheduleParams, GdaTransportSendsEveryPairThroughTheNic) {
  ScheduleParams p;
  ASSERT_TRUE(
      ChooseScheduleParams(Template(1, {{0, 64}, {9, 64}}), Inputs(kTransportGda), &p).ok());
  EXPECT_EQ(p.pairs[0].transport, kTransportGda);
  EXPECT_EQ(p.pairs[0].peerLsa, 0);  // still a node peer
  EXPECT_EQ(p.pairs[1].transport, kTransportGda);
  EXPECT_EQ(p.pairs[1].peerLsa, -1);
}

TEST(M2nScheduleParams, RefusalsKeepTheExecutorsMessages) {
  ScheduleInputs in = Inputs(kTransportLsa);
  in.gdaReady = false;
  ScheduleParams p;
  mori::m2n::planner::Status s = ChooseScheduleParams(Template(1, {{0, 64}, {9, 64}}), in, &p);
  EXPECT_EQ(s.code, mori::m2n::planner::StatusCode::kUnsupported);
  EXPECT_EQ(s.message,
            "rank 1 and rank 9 are on different nodes, and this communicator has no GDA "
            "connection (no RDMA NIC?)");
  in.transport = kTransportGda;  // every pair needs the NIC, even a node peer
  EXPECT_FALSE(ChooseScheduleParams(Template(1, {{0, 64}}), in, &p).ok());

  in = Inputs(kTransportLsa);
  in.maxBlocks = 16;
  s = ChooseScheduleParams(Template(1, {{0, 64}, {2, 64}, {3, 64}}), in, &p);
  EXPECT_EQ(s.code, mori::m2n::planner::StatusCode::kUnsupported);
  EXPECT_EQ(s.message,
            "3 pair streams x 8 channels need 24 resident blocks, more than this GPU's 16 CUs; "
            "attach with fewer channels");
}

// The executor's decisions before ChooseScheduleParams, as CheckPairs and FillTable
// made them inline.
struct Before {
  bool gda;
  int peerLsa;
  uint64_t chunkBytes;
  uint64_t chunks;
};

Before DecideAsBefore(const PairSchedule& ps, const ScheduleInputs& in) {
  const bool gdaAll = in.transport == kTransportGda;
  Before b{};
  b.peerLsa = ps.peer - in.nodeStart;
  const bool remote = b.peerLsa < 0 || b.peerLsa >= in.nodeSize;
  if (remote) b.peerLsa = -1;
  b.gda = remote || gdaAll;
  b.chunkBytes = PairChunkBytes(ps.bytes, in.slotBytes, in.channels);
  b.chunks = (ps.bytes + b.chunkBytes - 1) / b.chunkBytes;
  return b;
}

TEST(M2nScheduleParams, DecidesWhatTheExecutorDecidedBefore) {
  int cases = 0;
  for (Transport transport : {kTransportLsa, kTransportSdma, kTransportGda}) {
    for (int channels : {1, 2, 3, 8}) {
      for (uint64_t slot : {uint64_t{64}, uint64_t{4096}, uint64_t{1} << 20, uint64_t{8} << 20}) {
        for (int nodeStart : {0, 4, 8}) {
          ScheduleInputs in = Inputs(transport, nodeStart, 4);
          in.channels = channels;
          in.slotBytes = slot;
          std::vector<std::pair<int, uint64_t>> peers;
          for (int peer = 0; peer < 12; ++peer) {
            for (uint64_t bytes : {uint64_t{1}, uint64_t{4095}, uint64_t{65537}, uint64_t{3} << 20,
                                   (uint64_t{1} << 30) + 7}) {
              peers.push_back({peer, bytes});
            }
          }
          in.maxBlocks = peers.size() * static_cast<uint64_t>(channels);
          const ScheduleTemplate t = Template(nodeStart, peers);
          ScheduleParams p;
          ASSERT_TRUE(ChooseScheduleParams(t, in, &p).ok());
          EXPECT_EQ(p.blocks, t.pairs.size() * static_cast<uint64_t>(channels));
          bool anyGda = false;
          for (size_t i = 0; i < t.pairs.size(); ++i) {
            const Before b = DecideAsBefore(t.pairs[i], in);
            const PairParams& pp = p.pairs[i];
            ASSERT_EQ(pp.transport == kTransportGda, b.gda) << i;
            if (!b.gda) ASSERT_EQ(pp.transport, transport) << i;
            ASSERT_EQ(pp.peerLsa, b.peerLsa) << i;
            ASSERT_EQ(pp.chunkBytes, b.chunkBytes) << i;
            ASSERT_EQ(pp.chunks, b.chunks) << i;
            anyGda = anyGda || b.gda;
            ++cases;
          }
          EXPECT_EQ(p.anyGda, anyGda);
        }
      }
    }
  }
  EXPECT_EQ(cases, 3 * 4 * 4 * 3 * 60);
}
