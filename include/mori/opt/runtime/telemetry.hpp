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

// Metric and trace names shared by every consumer of mori::opt, and the observer
// that receives trace events. Telemetry is off unless a consumer is given an
// observer, and costs a null check per traced call when it is off. Calibration
// (profiles), monitoring (these metrics) and tracing stay separate.
#pragma once

#include <cstdint>

namespace mori::opt {

// Prometheus names. Exporters register these; consumers never invent their own.
inline constexpr const char* kMetricPlanDuration = "mori_opt_plan_duration_seconds";
inline constexpr const char* kMetricPlanCacheHits = "mori_opt_plan_cache_hits_total";
inline constexpr const char* kMetricPlanInvalidations = "mori_opt_plan_invalidations_total";
inline constexpr const char* kMetricPredictedDuration = "mori_opt_predicted_duration_seconds";
inline constexpr const char* kMetricExecutionDuration = "mori_opt_execution_duration_seconds";
inline constexpr const char* kMetricPredictionError = "mori_opt_prediction_error_ratio";
inline constexpr const char* kMetricStagingBytes = "mori_opt_staging_bytes";
inline constexpr const char* kMetricInflightBytes = "mori_opt_inflight_bytes";
inline constexpr const char* kMetricBudgetViolations = "mori_opt_budget_violations_total";

// The steps of a transfer, host side first. kTransfer, kVisible and kConsumed are
// device events (a chunk landed, its bytes became visible to the destination, the
// receiver consumed them); executors report them once their completion states do.
enum class TracePoint : int {
  kPlan = 0,  // building a logical or routed plan (a cache miss)
  kPrepare,
  kBind,
  kSubmit,
  kTransfer,
  kVisible,
  kConsumed,
};
inline constexpr int kNumTracePoints = 7;

const char* TracePointName(TracePoint point);

struct TraceEvent {
  TracePoint point = TracePoint::kPlan;
  const char* component = "";  // the consumer: "m2n", ...
  int rank = -1;               // -1 when the step has no rank
  uint64_t bytes = 0;          // the bytes the step covers, 0 when it has none
  uint64_t startNs = 0;        // steady clock
  uint64_t durationNs = 0;
};

// Called on the thread that ran the step, possibly from several threads at once.
// It must outlive every consumer it is given to.
class Observer {
 public:
  virtual ~Observer() = default;
  virtual void OnTrace(const TraceEvent& event) = 0;
};

// MORI_OPT_TRACE=1: an observer that writes one line per event to stderr; nullptr
// otherwise. Consumers start from it.
Observer* ObserverFromEnv();

// Times a step and reports it on destruction. Does nothing, not even read the
// clock, when `observer` is null.
class ScopedTrace {
 public:
  ScopedTrace(Observer* observer, TracePoint point, const char* component, int rank);
  ~ScopedTrace();
  ScopedTrace(const ScopedTrace&) = delete;
  ScopedTrace& operator=(const ScopedTrace&) = delete;

  bool enabled() const { return observer_ != nullptr; }
  void SetBytes(uint64_t bytes) { event_.bytes = bytes; }

 private:
  Observer* observer_;
  TraceEvent event_;
};

}  // namespace mori::opt
