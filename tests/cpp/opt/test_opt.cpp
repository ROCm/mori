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

// libmori_opt on the host: the stage vocabulary, the plan-context tag, the exact-cover
// contract and the trace observer.

#include <gtest/gtest.h>

#include <atomic>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "mori/opt/runtime/telemetry.hpp"
#include "mori/opt/scheduler/coverage.hpp"
#include "mori/opt/stages.hpp"

using namespace mori::opt;

namespace {

Status Cover(std::vector<ByteRun> runs, const std::vector<uint64_t>& bytes) {
  return CheckExactCover(&runs, bytes);
}

}  // namespace

TEST(OptStages, EveryStageHasItsOwnName) {
  std::set<std::string> names;
  for (int s = 0; s < kNumStages; ++s) names.insert(StageName(static_cast<Stage>(s)));
  EXPECT_EQ(names.size(), static_cast<size_t>(kNumStages));
  EXPECT_EQ(names.count("unknown stage"), 0u);
  EXPECT_STREQ(StageName(Stage::kLogicalPlan), "logical plan");
}

TEST(OptStages, ContextTagIsStableAndCoversEveryField) {
  PlanContext c;
  c.commSize = 16;
  c.commEpoch = 3;
  c.topologyFingerprint = 0x1234;
  c.profileVersion = 7;
  c.policyVersion = 1;
  c.plannerVersion = 2;
  const uint64_t tag = ContextTag(c);
  // Fixed across builds and hosts: participants compare tags, so a change to the
  // encoding must be deliberate (bump its version string). Values computed
  // independently of this code.
  EXPECT_EQ(tag, 0xa5fa1618557e48adull);
  EXPECT_EQ(ContextTag(PlanContext{}), 0x590fde333bc8f8c4ull);

  std::set<uint64_t> tags{tag};
  auto vary = [&](auto mutate) {
    PlanContext d = c;
    mutate(d);
    tags.insert(ContextTag(d));
  };
  vary([](PlanContext& d) { d.commSize = 8; });
  vary([](PlanContext& d) { d.commEpoch = 4; });
  vary([](PlanContext& d) { d.topologyFingerprint = 0x1235; });
  vary([](PlanContext& d) { d.profileVersion = 8; });
  vary([](PlanContext& d) { d.policyVersion = 2; });
  vary([](PlanContext& d) { d.plannerVersion = 3; });
  // Values that a field-order bug would confuse.
  vary([](PlanContext& d) {
    d.commEpoch = 7;
    d.profileVersion = 3;
  });
  EXPECT_EQ(tags.size(), 8u);
}

TEST(OptCoverage, ExactCoverPassesInAnyOrder) {
  // Two buffers: [0, 64) in three runs, given out of order, and [0, 16) in one.
  EXPECT_TRUE(Cover({{0, 32, 64, 2}, {1, 0, 16, 3}, {0, 0, 16, 0}, {0, 16, 32, 1}}, {64, 16}).ok());
  EXPECT_TRUE(Cover({}, {}).ok());
}

TEST(OptCoverage, GapsAreNamed) {
  Status s = Cover({{0, 0, 16, 0}, {0, 32, 64, 1}}, {64});
  EXPECT_FALSE(s.ok());
  EXPECT_NE(s.message.find("destination 0: bytes [16, 32) are written by no region"),
            std::string::npos)
      << s.message;
  s = Cover({{0, 0, 16, 0}}, {64});
  EXPECT_NE(s.message.find("bytes [16, 64) are written by no region"), std::string::npos)
      << s.message;
  // A buffer no run touches is a gap too.
  s = Cover({{0, 0, 64, 0}}, {64, 8});
  EXPECT_NE(s.message.find("destination 1: bytes [0, 8)"), std::string::npos) << s.message;
}

TEST(OptCoverage, OverlapsNameBothRegions) {
  Status s = Cover({{0, 0, 40, 4}, {0, 32, 64, 9}}, {64});
  EXPECT_FALSE(s.ok());
  EXPECT_NE(s.message.find("bytes [32, 40) are written twice, by regions 4 and 9"),
            std::string::npos)
      << s.message;
  // The same run twice.
  s = Cover({{0, 0, 64, 1}, {0, 0, 64, 2}}, {64});
  EXPECT_NE(s.message.find("written twice"), std::string::npos) << s.message;
}

TEST(OptCoverage, RunsOutsideTheirBufferAreRejected) {
  Status s = Cover({{0, 0, 65, 5}}, {64});
  EXPECT_NE(s.message.find("region 5 writes bytes [0, 65) of destination 0, which has 64 bytes"),
            std::string::npos)
      << s.message;
  s = Cover({{2, 0, 8, 6}}, {64});
  EXPECT_NE(s.message.find("region 6 writes destination 2, and there are 1"), std::string::npos)
      << s.message;
  s = Cover({{0, 8, 8, 7}}, {64});
  EXPECT_NE(s.message.find("region 7 writes an empty byte range"), std::string::npos) << s.message;
}

namespace {

class Recorder final : public Observer {
 public:
  void OnTrace(const TraceEvent& e) override {
    count.fetch_add(1, std::memory_order_relaxed);
    bytes.fetch_add(e.bytes, std::memory_order_relaxed);
    if (e.point == TracePoint::kBind && e.rank == 3 && std::string(e.component) == "test") {
      matched.fetch_add(1, std::memory_order_relaxed);
    }
  }
  std::atomic<int> count{0};
  std::atomic<int> matched{0};
  std::atomic<uint64_t> bytes{0};
};

}  // namespace

TEST(OptTelemetry, NamesAreDistinctAndPrefixed) {
  std::set<std::string> names;
  for (int p = 0; p < kNumTracePoints; ++p)
    names.insert(TracePointName(static_cast<TracePoint>(p)));
  EXPECT_EQ(names.size(), static_cast<size_t>(kNumTracePoints));
  EXPECT_EQ(names.count("unknown"), 0u);
  for (const char* m : {kMetricPlanDuration, kMetricPlanCacheHits, kMetricPlanInvalidations,
                        kMetricPredictedDuration, kMetricExecutionDuration, kMetricPredictionError,
                        kMetricStagingBytes, kMetricInflightBytes, kMetricBudgetViolations}) {
    EXPECT_EQ(std::string(m).rfind("mori_opt_", 0), 0u) << m;
  }
}

TEST(OptTelemetry, ScopedTraceReportsOnceAndOnlyWithAnObserver) {
  Recorder r;
  {
    ScopedTrace t(nullptr, TracePoint::kBind, "test", 3);
    t.SetBytes(100);
  }
  EXPECT_EQ(r.count.load(), 0);
  {
    ScopedTrace t(&r, TracePoint::kBind, "test", 3);
    t.SetBytes(100);
  }
  EXPECT_EQ(r.count.load(), 1);
  EXPECT_EQ(r.matched.load(), 1);
  EXPECT_EQ(r.bytes.load(), 100u);
}

TEST(OptTelemetry, ObserversMayBeCalledFromSeveralThreads) {
  Recorder r;
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([&r, i] {
      for (int k = 0; k < 1000; ++k) {
        ScopedTrace t(&r, TracePoint::kSubmit, "test", i);
        t.SetBytes(1);
      }
    });
  }
  for (auto& t : threads) t.join();
  EXPECT_EQ(r.count.load(), 8000);
  EXPECT_EQ(r.bytes.load(), 8000u);
}

TEST(OptTelemetry, ObserverFromEnvIsStable) {
  // Off unless MORI_OPT_TRACE=1 was set before the first call; the same answer after.
  EXPECT_EQ(ObserverFromEnv(), ObserverFromEnv());
}
