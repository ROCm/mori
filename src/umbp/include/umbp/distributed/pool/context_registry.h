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
#include <functional>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

#include "umbp/context_retention.h"

namespace mori::umbp {

// One registry per eligible pool. An admission epoch can create new branches
// for one minute. Live branches may renew beyond that window. Watermarks survive
// for at least one minute after expiry or End. A retired identity cannot be reopened.
class ContextRegistry {
 public:
  using Clock = std::chrono::steady_clock;
  explicit ContextRegistry(std::function<Clock::time_point()> now = Clock::now);
  LifetimeCapabilities Capabilities();
  ContextResult Replace(const ContextRevision& id, const std::vector<std::string>& keys,
                        uint32_t lease_ms);
  ContextResult End(const ContextRevision& id);
  bool IsReferenced(const std::string& key);
  void Reset();

 private:
  using Identity = std::tuple<std::string, std::string, std::string>;
  using References = std::multimap<std::string, Clock::time_point>;
  struct Snapshot {
    uint64_t revision;
    // In key order for idempotency checks. The index owns each key once per branch.
    std::vector<References::iterator> keys;
    uint32_t lease_ms;  // zero for an explicit End
    Clock::time_point deadline;
  };
  ContextResult Apply(const ContextRevision& id, std::vector<std::string> keys, uint32_t lease_ms);
  void RotateIfNeeded(Clock::time_point now);
  void RemoveReferences(const Snapshot& snapshot);
  std::function<Clock::time_point()> now_;
  std::mutex mutex_;
  std::map<Identity, Snapshot> snapshots_;
  References deadlines_;
  std::string epoch_;
  Clock::time_point rotate_at_{};
};

}  // namespace mori::umbp
