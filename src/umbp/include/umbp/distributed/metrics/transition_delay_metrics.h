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
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

#include "umbp/distributed/master/master_metrics.h"
#include "umbp/distributed/metrics/component_metrics.h"

// Backend queue delay: how long a queued tier transition sits before its first
// byte moves. The transition worker, not the caller, runs the job: it waits in
// the queue, waits for the pool lock the data path also holds, and is planned
// before the executor copies anything; what the copy then costs is already in
// mori_umbp_transfer_seconds_total. The three stages have three different
// fixes and are disjoint, so they are summed apart and add up to the delay.

namespace mori::umbp {

enum class TransitionDelayStage : int {
  kQueue = 0,  // EnqueueTransition pushed the job -> the worker popped it
  kLock,       // popped -> operation_mutex_ acquired
  kExecutor,   // lock held -> Execute() entered: the re-check and the planning
};

inline constexpr int kTransitionDelayStageCount = 3;

inline const char* TransitionDelayStageName(TransitionDelayStage stage) {
  constexpr const char* kNames[kTransitionDelayStageCount] = {"queue", "lock", "executor"};
  return kNames[static_cast<int>(stage)];
}

// Cumulative integer units for one stage: nanoseconds, so the accumulation
// stays integral and atomic, scaled to seconds once on the way out.
struct TransitionDelayCounters {
  std::atomic<uint64_t> nanos{0};
  std::atomic<uint64_t> count{0};
};

using TransitionDelayCounterArray = TransitionDelayCounters[kTransitionDelayStageCount];

// Times one job's three stages. Nothing is accumulated until Record(), which
// the caller reaches only on the success path, so a job whose plan went stale
// or whose copy failed reports no delay: its wait ended somewhere that is not
// "the transfer started", and what is left out stays visible in
// mori_umbp_client_tier_transitions_total.
class TransitionDelayTimer {
 public:
  // A default-constructed `queued_at` — an inline promotion, which never
  // queues — makes the timer inert.
  explicit TransitionDelayTimer(std::chrono::steady_clock::time_point queued_at)
      : active_(queued_at != std::chrono::steady_clock::time_point{}), mark_(queued_at) {
    Split(TransitionDelayStage::kQueue);
  }

  void Locked() { Split(TransitionDelayStage::kLock); }
  void EnteringExecutor() {
    Split(TransitionDelayStage::kExecutor);
    reached_executor_ = true;
  }

  // Call once, and only for a job that moved its bytes. This runs under the
  // pool lock, because that is where the outcome is published, so it must not
  // extend that critical section: six relaxed adds, no lock of its own.
  void Record(TransitionDelayCounterArray& stages) const {
    if (!active_ || !reached_executor_) return;
    for (int stage = 0; stage < kTransitionDelayStageCount; ++stage) {
      stages[stage].nanos.fetch_add(nanos_[stage], std::memory_order_relaxed);
      stages[stage].count.fetch_add(1, std::memory_order_relaxed);
    }
  }

 private:
  // Charges `stage` the time since the previous mark, then moves the mark on.
  void Split(TransitionDelayStage stage) {
    const auto now = std::chrono::steady_clock::now();
    if (now > mark_) {
      nanos_[static_cast<int>(stage)] = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(now - mark_).count());
    }
    mark_ = now;
  }

  bool active_;
  bool reached_executor_ = false;
  std::chrono::steady_clock::time_point mark_;
  uint64_t nanos_[kTransitionDelayStageCount]{};
};

// Called only while publishing, never on the transition path, and under no
// pool lock: that lock is one of the things being timed. Stages still at zero
// are emitted too, so the series exist before the node's first transition.
inline std::vector<MetricSample> SampleTransitionDelayMetrics(
    const TransitionDelayCounterArray& stages) {
  std::vector<MetricSample> samples;
  samples.reserve(kTransitionDelayStageCount * 2);
  for (int stage = 0; stage < kTransitionDelayStageCount; ++stage) {
    MetricLabels labels{
        {"stage", TransitionDelayStageName(static_cast<TransitionDelayStage>(stage))}};
    samples.push_back({MORI_UMBP_METRIC_CLIENT_TIER_DELAY_SECONDS,
                       MORI_UMBP_METRIC_CLIENT_TIER_DELAY_SECONDS_HELP, labels,
                       stages[stage].nanos.load(std::memory_order_relaxed), MetricKind::kCounter,
                       1e-9});
    samples.push_back({MORI_UMBP_METRIC_CLIENT_TIER_DELAYED_TOTAL,
                       MORI_UMBP_METRIC_CLIENT_TIER_DELAYED_TOTAL_HELP, std::move(labels),
                       stages[stage].count.load(std::memory_order_relaxed)});
  }
  return samples;
}

}  // namespace mori::umbp
