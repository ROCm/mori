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

namespace mori::umbp {

// The time a pool decides by: slot and lease deadlines, idle times, retain_s,
// retry budgets, scan back-offs, and the time stamps of the state document.
// One clock is handed to a PeerPool and to its backends when they are made
// (PoolRuntime); without one they read the real clock.
//
// Not on it: how long something really took (metrics, the lock-hold budget of
// a listing) and how long a background thread sleeps between two rounds.
class PoolClock {
 public:
  using time_point = std::chrono::steady_clock::time_point;

  virtual ~PoolClock() = default;
  // Monotonic.
  virtual time_point Now() const = 0;
  // The wall clock, in seconds since the Unix epoch.
  virtual double UnixSeconds() const = 0;

  int64_t NowNs() const {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Now().time_since_epoch()).count();
  }

  // The real clock: steady_clock and system_clock.
  static const PoolClock* Real();
};

// How a pool and its backends run.  A pool and the backends under it are
// given the same one.
struct PoolRuntime {
  const PoolClock* clock = PoolClock::Real();
  // false: the pool starts neither its workers nor its copy helpers, and a
  // backend no reaper.  The owner runs the workers' and the reapers' work by a
  // call (PeerPool::RunBackgroundWork), and a batch's copies are made one
  // after another on the caller's thread.
  bool own_threads = true;
};

// A clock its owner moves, for playing recorded traffic: time passes only when
// the owner says so, and never goes back.
class ManualPoolClock final : public PoolClock {
 public:
  // The reading starts a day in: a zero time point means "never" in several
  // places (a job not yet tried, a key with no lease, a tier with no back-off),
  // as it does on a machine that has been up for a while.
  static constexpr std::chrono::nanoseconds kStart = std::chrono::hours(24);

  time_point Now() const override {
    return time_point(std::chrono::nanoseconds(now_ns_.load(std::memory_order_relaxed)));
  }
  // The same reading: the wall clock of a replay starts a day after the epoch.
  double UnixSeconds() const override { return static_cast<double>(NowNs()) / 1e9; }

  std::chrono::nanoseconds SinceStart() const { return Now().time_since_epoch() - kStart; }
  // To `since_start`, unless the clock is already past it.
  void AdvanceTo(std::chrono::nanoseconds since_start) {
    const int64_t target = (kStart + since_start).count();
    int64_t now = now_ns_.load(std::memory_order_relaxed);
    while (now < target && !now_ns_.compare_exchange_weak(now, target, std::memory_order_relaxed)) {
    }
  }

 private:
  std::atomic<int64_t> now_ns_{kStart.count()};
};

namespace pool_clock_detail {
class RealPoolClock final : public PoolClock {
 public:
  time_point Now() const override { return std::chrono::steady_clock::now(); }
  double UnixSeconds() const override {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
        .count();
  }
};
}  // namespace pool_clock_detail

inline const PoolClock* PoolClock::Real() {
  static const pool_clock_detail::RealPoolClock clock;
  return &clock;
}

}  // namespace mori::umbp
