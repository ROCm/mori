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

#include "umbp/distributed/metrics/component_metrics.h"

namespace mori::umbp::detail {

// Cumulative integer units for one client lookup operation and phase.
struct LookupCounters {
  std::atomic<uint64_t> calls{0};
  std::atomic<uint64_t> nanos{0};
};

// Called only while seeding or publishing, never on the lookup path.
inline std::vector<MetricSample> SampleLookupMetrics(const LookupCounters (&counters)[2][2]) {
  std::vector<MetricSample> samples;
  samples.reserve(8);
  for (int op = 0; op < 2; ++op) {
    for (int phase = 0; phase < 2; ++phase) {
      const auto& c = counters[op][phase];
      MetricLabels labels{{"op", op == 0 ? "exists" : "contains"},
                          {"phase", phase == 0 ? "total" : "local"}};
      samples.push_back({MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL,
                         MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL_HELP, labels,
                         c.calls.load(std::memory_order_relaxed)});
      samples.push_back({MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL,
                         MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL_HELP, std::move(labels),
                         c.nanos.load(std::memory_order_relaxed), MetricKind::kCounter, 1e-9});
    }
  }
  return samples;
}

class ScopedLookupTimer {
 public:
  explicit ScopedLookupTimer(LookupCounters* counters) : counters_(counters) {
    if (counters_) start_ = std::chrono::steady_clock::now();
  }
  ~ScopedLookupTimer() {
    if (!counters_) return;
    const auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - start_)
                           .count();
    counters_->nanos.fetch_add(static_cast<uint64_t>(nanos), std::memory_order_relaxed);
    counters_->calls.fetch_add(1, std::memory_order_relaxed);
  }
  ScopedLookupTimer(const ScopedLookupTimer&) = delete;
  ScopedLookupTimer& operator=(const ScopedLookupTimer&) = delete;

 private:
  LookupCounters* counters_;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace mori::umbp::detail
