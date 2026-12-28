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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>

namespace mori::umbp::l1 {

// No allocation, sleeping, I/O or new thread. The caller holds the existing
// pool lock. A sample of demand is an actual allocation, not a cached hold.
// Work in complete slots so PP part counts and block byte sizes cancel.
class DecodeDemand {
 public:
  using Clock = std::chrono::steady_clock;

  struct Target {
    uint32_t low = 0, high = 0;
    uint64_t rate = 0, burst = 0, p99_us = 0;
  };

  void Grant(Clock::time_point now, uint32_t blocks) {
    const uint64_t q = Tick(now);
    auto& b = traffic_[q % traffic_.size()];
    if (b.tick != q) b = {q, 0};
    b.slots = std::min<uint64_t>(UINT32_MAX, b.slots + blocks);
  }

  // End-to-end latency of accepted writeback batches, including queueing.
  // A partial or refused batch is not a bandwidth measurement. Treat it as
  // pressure for a short time, and do not reward a fast rejection.
  void Write(Clock::time_point now, uint64_t elapsed_us, bool all_stored) {
    if (!all_stored) {
      refusal_until_ = now + std::chrono::seconds(1);
      return;
    }
    timings_[next_++ % timings_.size()] = std::min<uint64_t>(elapsed_us, 2000000);
    count_ = std::min<uint32_t>(count_ + 1, timings_.size());
    last_write_ = now;
    dirty_ = true;
  }

  Target Desired(Clock::time_point now, uint32_t slots, uint32_t base_low, uint32_t base_high,
                 uint32_t lead_ms, uint32_t max_high_pct) {
    const uint32_t hi = std::min(slots, base_high);
    const uint32_t lo = std::min(hi, base_low);
    Target target{lo, hi};
    if (!lead_ms || !slots) return target;
    // Four 250 ms bins approximate recent slots/s. A peak across the last
    // two seconds is an independent burst allowance, not a future trace.
    const uint64_t q = Tick(now);
    for (const auto& b : traffic_) {
      if (q < b.tick || q - b.tick >= traffic_.size()) continue;
      if (q - b.tick < 4) target.rate += b.slots;
      target.burst = std::max(target.burst, b.slots);
    }
    if (count_ && dirty_ && (!measured_ || q != measured_q_)) {
      auto tmp = timings_;
      const uint32_t index = (99 * count_ + 99) / 100 - 1;
      std::nth_element(tmp.begin(), tmp.begin() + index, tmp.begin() + count_);
      tail_us_ = tmp[index];
      dirty_ = false;
      measured_ = true;
      measured_q_ = q;
    }
    if (count_ && now - last_write_ < std::chrono::seconds(10)) target.p99_us = tail_us_;
    if (now < refusal_until_) target.p99_us = std::max<uint64_t>(target.p99_us, 250000);
    const uint64_t lookahead = std::min(lead_ms, 10000u) * 1000ull + target.p99_us;
    const uint64_t need = (target.rate * lookahead + 999999) / 1000000 + target.burst;
    const uint64_t cap =
        std::max<uint64_t>(hi, uint64_t(slots) * std::min(max_high_pct, 100u) / 100);
    // Preserve the low-to-high gap even when saturated. Do not shrink the
    // user's configured base thresholds, including a cap below base_high.
    const uint64_t high = std::min<uint64_t>(cap, std::max<uint64_t>(lo, need) + (hi - lo));
    target.high = static_cast<uint32_t>(high);
    target.low = target.high - (hi - lo);
    return target;
  }

 private:
  static uint64_t Tick(Clock::time_point now) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() /
           250;
  }
  struct Bin {
    uint64_t tick = 0, slots = 0;
  };
  std::array<Bin, 8> traffic_{};
  std::array<uint32_t, 128> timings_{};
  uint32_t count_ = 0, next_ = 0, tail_us_ = 0;
  uint64_t measured_q_ = 0;
  bool dirty_ = false, measured_ = false;
  Clock::time_point last_write_{}, refusal_until_{};
};

}  // namespace mori::umbp::l1
