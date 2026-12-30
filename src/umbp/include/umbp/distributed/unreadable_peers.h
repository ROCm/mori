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
#include <atomic>
#include <chrono>
#include <iterator>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "mori/utils/mori_log.hpp"

namespace mori::umbp {

// The nodes this one failed to read from, or to write to, a moment ago.  The master lists a
// node's keys for as long as its process lives, which says nothing about the path to it: a
// NIC or a link can be down, or the node hang.  Its keys are left out for a while, since an
// engine that is told of them loads them, and a load that fails costs it more than a
// miss.  vLLM then asks again, and would be told the same.
class UnreadablePeers {
 public:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::seconds kFirstPause{2}, kLongestPause{60};

  // It did not answer.
  void Failed(const std::string& node_id, Clock::time_point now = Clock::now()) {
    std::lock_guard<std::mutex> lock(mutex_);
    some_ = true;
    LeaveOut(node_id, states_[node_id], now);
  }

  // A transfer that began at `started` failed.  That can be the fault of a NIC on this side,
  // while others here reach the node.  So it takes two, the second begun after the first had
  // failed, and none that worked in between.  Returns whether the node is left out now.
  bool TransferFailed(const std::string& node_id, Clock::time_point started,
                      Clock::time_point now = Clock::now()) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto [it, first] = states_.try_emplace(node_id);
    some_ = true;
    State& state = it->second;
    if (first) {
      state.failed = state.until = now;
    } else if (started >= state.failed) {
      LeaveOut(node_id, state, now);
    }
    return now < state.until;
  }

  void Worked(const std::string& node_id) {
    if (!some_) return;
    std::lock_guard<std::mutex> lock(mutex_);
    states_.erase(node_id);
    some_ = !states_.empty();
  }

  std::unordered_set<std::string> Current(Clock::time_point now = Clock::now()) {
    std::unordered_set<std::string> nodes;
    if (!some_) return nodes;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = states_.begin(); it != states_.end();) {
      if (now < it->second.until) nodes.insert(it->first);
      // One that is gone for good is never read from again.
      it = now > it->second.until + 5 * kLongestPause ? states_.erase(it) : std::next(it);
    }
    some_ = !states_.empty();
    return nodes;
  }

 private:
  struct State {
    Clock::duration pause{0};
    Clock::time_point until{};
    Clock::time_point failed{};  // when that was, last
  };

  void LeaveOut(const std::string& node_id, State& state, Clock::time_point now) {
    if (now < state.until) return;  // it is, and this was one of those under way
    // Failing again at the end of a pause doubles the next one.
    state.pause = std::clamp<Clock::duration>(state.pause * 2, kFirstPause, kLongestPause);
    state.until = now + state.pause;
    state.failed = now;
    MORI_UMBP_WARN("[PoolClient] cannot read from node '{}': its keys are left out for {} s",
                   node_id, std::chrono::duration_cast<std::chrono::seconds>(state.pause).count());
  }

  std::atomic<bool> some_{false};  // lets the usual case do without the mutex
  std::mutex mutex_;
  std::unordered_map<std::string, State> states_;
};

// The keys that this node just failed to load for a reason that is, or may be, its own: the
// port of one of its NICs is down, or a NIC refuses the buffer of one engine.  Other engines
// here may well read from the same node, so no node is left out.  But whoever is told again
// that these keys exist loads them again, which fails again, and so on without end.
class UnreadableKeys {
 public:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::seconds kPause{5};  // up to twice as long

  void Failed(const std::string& key, Clock::time_point now = Clock::now()) {
    std::lock_guard<std::mutex> lock(mutex_);
    ForgetOld(now);
    recent_.insert(key);
    some_ = true;
  }

  bool LeftOut(const std::string& key, Clock::time_point now = Clock::now()) {
    if (!some_) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    ForgetOld(now);
    return recent_.count(key) != 0 || older_.count(key) != 0;
  }

 private:
  void ForgetOld(Clock::time_point now) {
    if (now < turn_ + kPause) return;
    const bool in_turn = now < turn_ + 2 * kPause;
    older_.clear();
    if (in_turn) older_.swap(recent_);
    recent_.clear();
    turn_ = in_turn ? turn_ + kPause : now;
    some_ = !older_.empty();
  }

  std::atomic<bool> some_{false};
  std::mutex mutex_;
  Clock::time_point turn_{};
  std::unordered_set<std::string> recent_, older_;  // since turn_, and in the pause before
};

}  // namespace mori::umbp
