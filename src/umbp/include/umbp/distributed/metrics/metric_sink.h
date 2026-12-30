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

#include <string>
#include <utility>
#include <vector>

// Deployment selects MasterClient for forwarded metrics or PrometheusMetricSink for local
// scraping.

namespace mori::umbp {

class MetricSink {
 public:
  using Labels = std::vector<std::pair<std::string, std::string>>;

  virtual ~MetricSink() = default;

  // Add `delta` to a monotonically-increasing counter series.
  virtual void AddCounter(std::string name, std::string help, Labels labels, double delta) = 0;

  // Overwrite the current reading of a gauge series.
  virtual void SetGauge(std::string name, std::string help, Labels labels, double value) = 0;

  // Record one histogram observation.  `bounds` is an ascending list of finite
  // upper bounds; the first write for a series wins the layout, matching
  // MetricsServer::observe() so the two sinks stay interchangeable.
  virtual void Observe(std::string name, std::string help, Labels labels,
                       const std::vector<double>& bounds, double value) = 0;
};

}  // namespace mori::umbp
