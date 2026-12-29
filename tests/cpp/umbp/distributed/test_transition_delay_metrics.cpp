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
//
// Backend queue delay: the three stages a queued tier transition passes
// through before its first byte moves. Most of this file checks that PeerPool
// charges the right interval to the right stage, and nothing at all to a job
// that never moved bytes.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "umbp/distributed/metrics/transition_delay_metrics.h"
#include "umbp/distributed/peer/backend/instrumented_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/transfer/local_copy_engine.h"

namespace mori::umbp {
namespace {

// ---------------------------------------------------------------------------
//  The samples
// ---------------------------------------------------------------------------

// The value `name` was emitted with at `stage`, or -1 if it was not emitted.
int64_t ValueOf(const std::vector<MetricSample>& samples, const char* name, const char* stage) {
  for (const MetricSample& sample : samples) {
    if (std::string(sample.name) != name) continue;
    for (const auto& [label, value] : sample.labels) {
      if (label == "stage" && value == stage) return static_cast<int64_t>(sample.value);
    }
  }
  return -1;
}

// The value of the one unlabelled `name` series, or -1 if it was not emitted.
int64_t ValueOf(const std::vector<MetricSample>& samples, const char* name) {
  for (const MetricSample& sample : samples) {
    if (std::string(sample.name) == name && sample.labels.empty()) {
      return static_cast<int64_t>(sample.value);
    }
  }
  return -1;
}

// How many series `name` was emitted as.
size_t SeriesOf(const std::vector<MetricSample>& samples, const char* name) {
  size_t count = 0;
  for (const MetricSample& sample : samples) {
    if (std::string(sample.name) == name) ++count;
  }
  return count;
}

// Zero stages go out too: a dashboard needs the series before the node's first
// transition, and rate() needs a baseline to count the first one against.
TEST(TransitionDelaySamples, SplitTheSecondsByStageAndCountTheTransitionsOnce) {
  TierTransitionMetrics tiers;
  tiers.queue_delay_nanos = 1500;
  tiers.delayed = 2;

  const auto samples = SampleTransitionDelayMetrics(tiers);
  EXPECT_EQ(samples.size(), kTransitionDelayStageCount + 1u);

  // The seconds: one series per stage, zeros included.
  EXPECT_EQ(SeriesOf(samples, MORI_UMBP_METRIC_CLIENT_TIER_DELAY_SECONDS),
            static_cast<size_t>(kTransitionDelayStageCount));
  for (const char* stage : {"queue", "lock", "executor"}) {
    EXPECT_GE(ValueOf(samples, MORI_UMBP_METRIC_CLIENT_TIER_DELAY_SECONDS, stage), 0) << stage;
  }
  EXPECT_EQ(ValueOf(samples, MORI_UMBP_METRIC_CLIENT_TIER_DELAY_SECONDS, "queue"), 1500);
  EXPECT_EQ(ValueOf(samples, MORI_UMBP_METRIC_CLIENT_TIER_DELAY_SECONDS, "lock"), 0);

  // The count: one series, no `stage` to split it by, since a delayed
  // transition is timed in all three and three equal series say nothing.
  EXPECT_EQ(SeriesOf(samples, MORI_UMBP_METRIC_CLIENT_TIER_DELAYED_TOTAL), 1u);
  EXPECT_EQ(ValueOf(samples, MORI_UMBP_METRIC_CLIENT_TIER_DELAYED_TOTAL), 2);
  for (const char* stage : {"queue", "lock", "executor"}) {
    EXPECT_EQ(ValueOf(samples, MORI_UMBP_METRIC_CLIENT_TIER_DELAYED_TOTAL, stage), -1) << stage;
  }

  // Accumulated in nanoseconds and scaled once, so the metric keeps the
  // seconds its name promises.
  for (const MetricSample& sample : samples) {
    if (std::string(sample.name) == MORI_UMBP_METRIC_CLIENT_TIER_DELAY_SECONDS) {
      EXPECT_DOUBLE_EQ(sample.scale, 1e-9);
    }
  }
}

// ---------------------------------------------------------------------------
//  What PeerPool charges
// ---------------------------------------------------------------------------

constexpr uint64_t kPageSize = 64;
constexpr auto kNoExpiry = std::chrono::milliseconds(30000);

void RegisterPageBackend(BackendRegistry* registry, TransferEngine* engine, const std::string& name,
                         TierType tier, uint64_t pages) {
  PageBackend::OwnershipConfig ownership;
  ownership.buffer_sizes = {pages * kPageSize};
  auto backend = MakePageBackend(tier, kPageSize, ownership, kNoExpiry, kNoExpiry);
  backend = MakeInstrumentedBackend(std::move(backend));
  ASSERT_TRUE(backend->Init(engine));
  ASSERT_TRUE(registry->Register(name, std::move(backend)));
}

// A hot DRAM tier that demotes to a cold SSD tier when a key is evicted, which
// is the deterministic way to put a job on the transition queue.
struct HotColdPool {
  BackendRegistry registry;
  std::unique_ptr<PeerPool> pool;

  HotColdPool(TransferEngine* engine, uint64_t pages) {
    RegisterPageBackend(&registry, engine, "hot", TierType::DRAM, pages);
    RegisterPageBackend(&registry, engine, "cold", TierType::SSD, pages);
    LogicalTierConfig hot;
    hot.name = "hot";
    hot.entry = true;
    hot.members = {{"hot", 100}};
    hot.offload_to = {"cold"};
    hot.trigger = PoolOffloadTrigger::kOnEvict;
    hot.high_watermark = 0.4;
    hot.low_watermark = 0.2;
    LogicalTierConfig cold;
    cold.name = "cold";
    cold.members = {{"cold", 100}};
    auto compiled = LogicalTierGraph::Compile({hot, cold}, registry);
    EXPECT_TRUE(compiled.ok()) << compiled.error;
    pool = std::make_unique<PeerPool>(&registry, MakeTieredPlacementPolicy(compiled.graph), engine);
  }

  void Commit(const std::string& key) {
    PoolPlacementRequest request;
    request.key = key;
    request.size = kPageSize;
    request.tier = TierType::DRAM;
    auto allocation = pool->BatchAllocate({request}).front();
    ASSERT_EQ(allocation.allocation.outcome, AllocateOutcome::kSuccessAllocated) << key;
    ASSERT_TRUE(pool->BatchCommit({PoolCommitRequest{
                                      {allocation.backend_id, allocation.allocation.slot_id}, key}})
                    .front()
                    .commit.success)
        << key;
  }

  void Demote(const std::string& key) {
    ASSERT_EQ(pool->Evict({key}, PoolEvictMode::kReclaim).front().outcome,
              PoolEvictOutcome::kDemotionQueued)
        << key;
  }

  bool WaitForCold(const std::string& key) {
    for (int attempt = 0; attempt < 500 && !registry.Get("cold")->Contains(key); ++attempt) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return registry.Get("cold")->Contains(key);
  }

  bool WaitForIdle() {
    for (int attempt = 0; attempt < 1000 && !pool->TransitionsIdleForTest(); ++attempt) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return pool->TransitionsIdleForTest();
  }

  // One count covers all three stages now, so there is one accessor for it.
  uint64_t Delayed() const { return pool->TransitionMetrics().delayed; }

  uint64_t Nanos(TransitionDelayStage stage) const {
    const TierTransitionMetrics tiers = pool->TransitionMetrics();
    const uint64_t nanos[kTransitionDelayStageCount] = {
        tiers.queue_delay_nanos, tiers.lock_delay_nanos, tiers.executor_delay_nanos};
    return nanos[static_cast<int>(stage)];
  }
};

// Holds every copy until Release(). With `fail` set the copy then fails, which
// is how a transition is made to lose after it has already waited.
class GatedEngine final : public TransferEngine {
 public:
  std::atomic<bool> fail{false};
  const char* Name() const override { return "gated"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return inner_.RegisterMemory(base, size, loc, device);
  }
  void Deregister(const TransferRef& ref) override { inner_.Deregister(ref); }
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return inner_.CanHandle(src, dst);
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items) const override {
    return inner_.CreatePlanBuilder(expected_items);
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      ++held_;
      cv_.notify_all();
      cv_.wait_for(lock, std::chrono::seconds(10), [&] { return open_; });
    }
    if (fail.load()) return nullptr;
    return inner_.Submit(std::move(plans));
  }
  void Release() {
    std::lock_guard<std::mutex> lock(mutex_);
    open_ = true;
    cv_.notify_all();
  }
  bool WaitForHeld(int n) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5), [&] { return held_ >= n; });
  }

 private:
  LocalCopyEngine inner_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool open_ = false;
  int held_ = 0;
};

TEST(PeerPoolTransitionDelays, AreEmptyUntilAQueuedTransitionMovesBytes) {
  LocalCopyEngine engine;
  HotColdPool fixture(&engine, 4);

  fixture.Commit("a");
  // A commit is not a transition: nothing has been queued yet.
  EXPECT_EQ(fixture.Delayed(), 0u);

  fixture.Demote("a");
  ASSERT_TRUE(fixture.WaitForCold("a"));
  ASSERT_TRUE(fixture.WaitForIdle());

  EXPECT_EQ(fixture.Delayed(), 1u);
  // All three stages were stamped, so none of the sums was skipped.
  EXPECT_GT(fixture.Nanos(TransitionDelayStage::kQueue), 0u);
  EXPECT_GT(fixture.Nanos(TransitionDelayStage::kLock), 0u);
  EXPECT_GT(fixture.Nanos(TransitionDelayStage::kExecutor), 0u);
}

// The point of the queue stage: a job charged for what ran ahead of it, and the
// job ahead of it not charged for its own copy.
TEST(PeerPoolTransitionDelays, ChargeTheQueueStageForTheJobAheadInTheQueue) {
  constexpr auto kHold = std::chrono::milliseconds(300);
  GatedEngine engine;
  HotColdPool fixture(&engine, 4);

  fixture.Commit("first");
  fixture.Commit("second");

  // The worker takes "first" and parks inside the copy; "second" then has to
  // wait for it in the queue.
  fixture.Demote("first");
  ASSERT_TRUE(engine.WaitForHeld(1)) << "the first demotion never reached the copy";
  fixture.Demote("second");
  std::this_thread::sleep_for(kHold);
  engine.Release();

  ASSERT_TRUE(fixture.WaitForCold("first"));
  ASSERT_TRUE(fixture.WaitForCold("second"));
  ASSERT_TRUE(fixture.WaitForIdle());

  EXPECT_EQ(fixture.Delayed(), 2u);
  const auto hold = static_cast<uint64_t>(std::chrono::nanoseconds(kHold).count());
  const uint64_t queued = fixture.Nanos(TransitionDelayStage::kQueue);
  // "second" waited out the hold...
  EXPECT_GE(queued, hold) << "the second job was not charged for the copy ahead of it";
  // ...and "first", popped as soon as it was queued, was charged neither its
  // own copy nor the hold, which would have put the pair at or above 2x.
  EXPECT_LT(queued, 2 * hold) << "a job was charged for time it spent copying, not waiting";
}

// A delay that ended in a failed copy describes no transfer this pool made, and
// the outcome counters already say the attempt happened.
TEST(PeerPoolTransitionDelays, DoNotChargeATransitionThatFailed) {
  GatedEngine engine;
  engine.fail.store(true);
  HotColdPool fixture(&engine, 4);
  fixture.pool->SetEvictDemotionRetryBudgetForTest(std::chrono::milliseconds(0));

  fixture.Commit("doomed");
  fixture.Demote("doomed");
  ASSERT_TRUE(engine.WaitForHeld(1));
  engine.Release();
  ASSERT_TRUE(fixture.WaitForIdle());

  EXPECT_GT(fixture.pool->TransitionMetrics().attempted, 0u) << "the attempt was not counted";
  EXPECT_EQ(fixture.pool->TransitionMetrics().succeeded, 0u);
  EXPECT_EQ(fixture.Delayed(), 0u);
  EXPECT_EQ(fixture.Nanos(TransitionDelayStage::kQueue), 0u);
  EXPECT_EQ(fixture.Nanos(TransitionDelayStage::kLock), 0u);
  EXPECT_EQ(fixture.Nanos(TransitionDelayStage::kExecutor), 0u);
}

// Every queued transition that moved bytes is counted once, so a queue-only
// workload has delayed == succeeded.
TEST(PeerPoolTransitionDelays, CountOneDelayPerSuccessfulQueuedTransition) {
  LocalCopyEngine engine;
  HotColdPool fixture(&engine, 8);

  constexpr int kKeys = 6;
  for (int i = 0; i < kKeys; ++i) fixture.Commit("k" + std::to_string(i));
  for (int i = 0; i < kKeys; ++i) fixture.Demote("k" + std::to_string(i));
  for (int i = 0; i < kKeys; ++i) ASSERT_TRUE(fixture.WaitForCold("k" + std::to_string(i)));
  ASSERT_TRUE(fixture.WaitForIdle());

  const TierTransitionMetrics tiers = fixture.pool->TransitionMetrics();
  EXPECT_EQ(tiers.succeeded, static_cast<uint64_t>(kKeys));
  EXPECT_EQ(tiers.delayed, tiers.succeeded);
}

// ---------------------------------------------------------------------------
//  The snapshot
// ---------------------------------------------------------------------------

// `delayed` counts the queued transitions among `succeeded`, so no reader may
// ever see more of the first than the second. That holds only because both are
// charged under the pool lock and leave in one locked copy; reading the delay
// counters separately from the outcome counters lets a transition land between
// the two reads and publishes delayed > succeeded for that tick.
TEST(PeerPoolTransitionDelays, SnapshotNeverShowsMoreDelayedThanSucceeded) {
  constexpr int kKeys = 4000;
  LocalCopyEngine engine;
  HotColdPool fixture(&engine, kKeys + 64);

  std::atomic<bool> done{false};
  std::atomic<uint64_t> reads{0};
  std::atomic<uint64_t> torn{0};
  uint64_t torn_delayed = 0;
  uint64_t torn_succeeded = 0;

  // What one metrics tick does: PoolClient::PublishComponentMetrics takes this
  // snapshot once and derives both the outcome series and the delay series
  // from it.
  std::thread reader([&] {
    while (!done.load(std::memory_order_relaxed)) {
      const TierTransitionMetrics tiers = fixture.pool->TransitionMetrics();
      reads.fetch_add(1, std::memory_order_relaxed);
      if (tiers.delayed > tiers.succeeded && torn.fetch_add(1, std::memory_order_relaxed) == 0) {
        torn_delayed = tiers.delayed;
        torn_succeeded = tiers.succeeded;
      }
    }
  });

  for (int i = 0; i < kKeys; ++i) {
    const std::string key = "k" + std::to_string(i);
    fixture.Commit(key);
    fixture.Demote(key);
  }
  const bool idle = fixture.WaitForIdle();
  done.store(true);
  reader.join();

  ASSERT_TRUE(idle);
  // A run that never read while the worker was busy would prove nothing.
  ASSERT_GT(reads.load(), 1000u) << "the reader did not get enough snapshots in";
  EXPECT_EQ(fixture.pool->TransitionMetrics().succeeded, static_cast<uint64_t>(kKeys));
  EXPECT_EQ(torn.load(), 0u) << "saw delayed_total=" << torn_delayed
                             << " with succeeded=" << torn_succeeded;
}

}  // namespace
}  // namespace mori::umbp
