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
#include "mori/opt/runtime/telemetry.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace mori::opt {

const char* TracePointName(TracePoint point) {
  switch (point) {
    case TracePoint::kPlan:
      return "plan";
    case TracePoint::kPrepare:
      return "prepare";
    case TracePoint::kBind:
      return "bind";
    case TracePoint::kSubmit:
      return "submit";
    case TracePoint::kTransfer:
      return "transfer";
    case TracePoint::kVisible:
      return "visible";
    case TracePoint::kConsumed:
      return "consumed";
  }
  return "unknown";
}

namespace {

uint64_t NowNs() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

class StderrObserver final : public Observer {
 public:
  void OnTrace(const TraceEvent& e) override {
    std::fprintf(stderr, "[mori_opt] %s rank %d %s %llu B %.1f us\n", e.component, e.rank,
                 TracePointName(e.point), static_cast<unsigned long long>(e.bytes),
                 static_cast<double>(e.durationNs) / 1e3);
  }
};

Observer* ReadEnv() {
  static StderrObserver stderrObserver;
  const char* v = std::getenv("MORI_OPT_TRACE");
  return v && v[0] == '1' && v[1] == '\0' ? &stderrObserver : nullptr;
}

}  // namespace

Observer* ObserverFromEnv() {
  static Observer* const observer = ReadEnv();
  return observer;
}

ScopedTrace::ScopedTrace(Observer* observer, TracePoint point, const char* component, int rank)
    : observer_(observer) {
  if (!observer_) return;
  event_.point = point;
  event_.component = component;
  event_.rank = rank;
  event_.startNs = NowNs();
}

ScopedTrace::~ScopedTrace() {
  if (!observer_) return;
  event_.durationNs = NowNs() - event_.startNs;
  observer_->OnTrace(event_);
}

}  // namespace mori::opt
