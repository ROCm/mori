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

// The process topology on this host's GPUs: it answers as a TopoSystem of its own did,
// from any number of threads at once, and its snapshot names every GPU by the KFD node
// each HIP device resolves to. Needs a GPU; SKIPs without one.

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <strings.h>

#include <set>
#include <string>
#include <thread>
#include <vector>

#include "mori/application/topology/process_topology.hpp"

using mori::application::KfdNodeOfHipDevice;
using mori::application::ProcessTopology;
using mori::application::TopoSystem;

namespace {

int VisibleGpus() {
  int n = 0;
  return hipGetDeviceCount(&n) == hipSuccess ? n : 0;
}

}  // namespace

TEST(ProcessTopology, AnswersAsItsOwnTopoSystemDid) {
  const int n = VisibleGpus();
  if (n == 0) GTEST_SKIP() << "no GPU";
  TopoSystem own;
  EXPECT_EQ(&ProcessTopology::Get(), &ProcessTopology::Get());
  EXPECT_EQ(ProcessTopology::Get().NumNics(), own.GetTopoSystemNet()->NumNics());
  for (int d = 0; d < n; ++d) {
    EXPECT_EQ(ProcessTopology::Get().MatchGpuAndNic(d), own.MatchGpuAndNic(d)) << d;
    EXPECT_EQ(ProcessTopology::Get().MatchGpuAndNics(d, 2), own.MatchGpuAndNics(d, 2)) << d;
  }
  EXPECT_EQ(ProcessTopology::Get().MatchCpuNics(0, 2), own.MatchCpuNics(0, 2));
}

TEST(ProcessTopology, SnapshotNamesEveryGpuByItsKfdNode) {
  const int n = VisibleGpus();
  if (n == 0) GTEST_SKIP() << "no GPU";
  const mori::opt::LocalSnapshot& s = ProcessTopology::Get().Snapshot();
  EXPECT_FALSE(s.hostId.empty());
  ASSERT_GE(s.gpus.size(), static_cast<size_t>(n));
  std::set<int> nodes;
  for (const mori::opt::GpuInfo& g : s.gpus) {
    EXPECT_GE(g.kfdNode, 0) << g.pciBdf;
    nodes.insert(g.kfdNode);
  }
  EXPECT_EQ(nodes.size(), s.gpus.size()) << "two GPUs on one KFD node";
  // Each visible device resolves to one of the snapshot's GPUs, and to the one at its
  // own PCI address.
  for (int d = 0; d < n; ++d) {
    const int node = KfdNodeOfHipDevice(d);
    char bdf[64] = {};
    ASSERT_EQ(hipDeviceGetPCIBusId(bdf, sizeof(bdf), d), hipSuccess);
    bool found = false;
    for (const mori::opt::GpuInfo& g : s.gpus) {
      if (g.kfdNode != node) continue;
      found = true;
      EXPECT_EQ(strcasecmp(g.pciBdf.c_str(), bdf), 0) << g.pciBdf << " vs " << bdf;
    }
    EXPECT_TRUE(found) << "device " << d << " (KFD node " << node << ")";
  }
  EXPECT_EQ(KfdNodeOfHipDevice(n), -1);  // no such device
}

TEST(ProcessTopology, ConcurrentQueriesAgree) {
  const int n = VisibleGpus();
  if (n == 0) GTEST_SKIP() << "no GPU";
  std::vector<std::string> want(n);
  for (int d = 0; d < n; ++d) want[d] = ProcessTopology::Get().MatchGpuAndNic(d);
  std::vector<int> mismatches(16, 0);
  std::vector<std::thread> threads;
  for (int t = 0; t < 16; ++t) {
    threads.emplace_back([&, t] {
      for (int k = 0; k < 50; ++k) {
        const int d = (t + k) % n;
        if (ProcessTopology::Get().MatchGpuAndNic(d) != want[d]) ++mismatches[t];
        (void)ProcessTopology::Get().MatchCpuNics(k % 2, 2);
        (void)ProcessTopology::Get().Snapshot();
      }
    });
  }
  for (auto& t : threads) t.join();
  for (int t = 0; t < 16; ++t) EXPECT_EQ(mismatches[t], 0) << t;
}
