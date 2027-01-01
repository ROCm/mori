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

#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

#include "umbp/distributed/master/master_metrics.h"
#include "umbp/distributed/metrics/component_metrics.h"
#include "umbp/distributed/types.h"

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

// Times one job's three stages and adds them to the pool's transition
// metrics. Built once per job the transition worker pops, so `queued_at` is
// always the stamp EnqueueTransition — or a retry — put on it; the inline
// paths never queue and never build one.
class TransitionDelayTimer {
 public:
  explicit TransitionDelayTimer(std::chrono::steady_clock::time_point queued_at)
      : mark_(queued_at) {
    Split(TransitionDelayStage::kQueue);
  }

  void Locked() { Split(TransitionDelayStage::kLock); }
  void EnteringExecutor() { Split(TransitionDelayStage::kExecutor); }

  // Call once, and only for a job that moved its bytes: the caller reaches
  // this only past EnteringExecutor() and only on the success path, so a job
  // whose plan went stale or whose copy failed charges nothing — its wait
  // ended somewhere that is not "the transfer started", and what is left out
  // stays visible in mori_umbp_client_tier_transitions_total.
  //
  // `metrics` is the pool's own TierTransitionMetrics, so this runs under the
  // pool lock: the one FinishTransitionLocked has just published the outcome
  // under, and the one the metrics tick copies the snapshot under. Charging
  // the delay there is what keeps `delayed` and `succeeded` consistent within
  // a tick.
  void Record(TierTransitionMetrics& metrics) const {
    metrics.queue_delay_nanos += nanos_[static_cast<int>(TransitionDelayStage::kQueue)];
    metrics.lock_delay_nanos += nanos_[static_cast<int>(TransitionDelayStage::kLock)];
    metrics.executor_delay_nanos += nanos_[static_cast<int>(TransitionDelayStage::kExecutor)];
    ++metrics.delayed;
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

  std::chrono::steady_clock::time_point mark_;
  uint64_t nanos_[kTransitionDelayStageCount]{};
};

// Called only while publishing, off the TierTransitionMetrics snapshot the
// outcome series come from, so one tick cannot report more delayed
// transitions than successful ones. Stages still at zero are emitted too, so
// the series exist before the node's first transition.
//
// The seconds are split by `stage`; the count is not. A delayed transition
// passes through all three stages, so a per-stage count would be three
// identical series. One unlabelled counter divides any of them.
inline std::vector<MetricSample> SampleTransitionDelayMetrics(const TierTransitionMetrics& tiers) {
  const uint64_t nanos[kTransitionDelayStageCount] = {
      tiers.queue_delay_nanos, tiers.lock_delay_nanos, tiers.executor_delay_nanos};
  std::vector<MetricSample> samples;
  samples.reserve(kTransitionDelayStageCount + 1);
  for (int stage = 0; stage < kTransitionDelayStageCount; ++stage) {
    MetricLabels labels{
        {"stage", TransitionDelayStageName(static_cast<TransitionDelayStage>(stage))}};
    samples.push_back({MORI_UMBP_METRIC_CLIENT_TIER_DELAY_SECONDS,
                       MORI_UMBP_METRIC_CLIENT_TIER_DELAY_SECONDS_HELP, std::move(labels),
                       nanos[stage], MetricKind::kCounter, 1e-9});
  }
  samples.push_back({MORI_UMBP_METRIC_CLIENT_TIER_DELAYED_TOTAL,
                     MORI_UMBP_METRIC_CLIENT_TIER_DELAYED_TOTAL_HELP, MetricLabels{},
                     tiers.delayed});
  return samples;
}

}  // namespace mori::umbp
