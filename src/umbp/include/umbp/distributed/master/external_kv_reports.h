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
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "umbp/distributed/types.h"

namespace mori::umbp {

// What a node has reported of KV blocks that UMBP does not hold itself.  Whoever it
// reports to keeps that in memory only, and engines report nothing but changes.  So it
// is remembered here, for the next master (or standalone server) and for one that did
// not hear of a change.
//
// A change is sent as it is made.  What has not arrived is told by the next Restore(), and
// so is what changes while that runs.  Whoever makes a change does not wait for that: it can
// be an engine's scheduler.
class ExternalKvReports {
 public:
  struct Change {
    enum class Kind { kReport, kRevoke, kRevokeTier, kRevokeAll } kind;
    std::vector<std::string> hashes;
    TierType tier = TierType::UNKNOWN;
  };
  // One RPC.  Whether the change has arrived.
  using Send = std::function<bool(const Change&)>;

  // Whether the change has arrived.  If not, Restore() will see to it.
  bool Apply(const Change& change, const Send& send) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      Remember(change);
      if (restoring_) {  // it could overtake what is being told of the same blocks
        Missed(change);
        return false;
      }
    }
    if (send(change)) return true;
    std::lock_guard<std::mutex> lock(mutex_);
    Missed(change);
    return false;
  }

  // The other side may know none of it, or may be as it was.  Or it has what an earlier
  // process had reported for this node (`others_left`).
  void Lost(bool others_left = false) {
    std::lock_guard<std::mutex> lock(mutex_);
    revoke_first_ |= others_left;
    if (revoke_first_) return;
    for (const auto& [tier, hashes] : held_) missed_[tier].insert(hashes.begin(), hashes.end());
  }
  // Revokes everything, which the next Restore() tells.
  void Clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    held_.clear();
    revoke_first_ = true;
  }
  // Whether there is something for Restore() to do.
  bool Stale() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !restoring_ && (revoke_first_ || !missed_.empty());
  }

  // Tells what the other side has missed, until something does not arrive.  Whether it is
  // up to date now.  For when it can be reached.
  bool Restore(const Send& send) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (restoring_) return false;
    restoring_ = true;
    bool arrived = true;
    while (arrived && (revoke_first_ || !missed_.empty())) {
      const std::vector<Change> next = Next();
      lock.unlock();
      const auto failed = std::find_if_not(next.begin(), next.end(), send);
      lock.lock();
      arrived = failed == next.end();
      std::for_each(failed, next.end(), [this](const auto& change) { Missed(change); });
    }
    restoring_ = false;
    return arrived;
  }

 private:
  using Kind = Change::Kind;
  using Blocks = std::map<TierType, std::unordered_set<std::string>>;  // no tier is empty
  static constexpr size_t kPerMessage = 4096;

  void Remember(const Change& change) {
    if (change.kind == Kind::kRevokeAll) {
      held_.clear();
    } else if (change.kind == Kind::kRevokeTier) {
      held_.erase(change.tier);
    } else if (change.kind == Kind::kReport) {
      held_[change.tier].insert(change.hashes.begin(), change.hashes.end());
    } else if (const auto held = held_.find(change.tier); held != held_.end()) {
      for (const auto& hash : change.hashes) held->second.erase(hash);
      if (held->second.empty()) held_.erase(held);
    }
  }

  void Missed(const Change& change) {
    if (change.kind == Kind::kRevokeTier || change.kind == Kind::kRevokeAll) revoke_first_ = true;
    if (revoke_first_) return;  // and everything that is held after it
    missed_[change.tier].insert(change.hashes.begin(), change.hashes.end());
    // While the other side stays away that could grow for good.
    const auto count = [](const Blocks& blocks) {
      size_t n = 0;
      for (const auto& [tier, hashes] : blocks) n += hashes.size();
      return n;
    };
    revoke_first_ = count(missed_) > count(held_) + 16 * kPerMessage;
    if (revoke_first_) missed_.clear();
  }

  // Some of what was missed, as it is by now.
  std::vector<Change> Next() {
    if (std::exchange(revoke_first_, false)) {
      missed_ = held_;
      return {{Kind::kRevokeAll, {}, TierType::UNKNOWN}};
    }
    auto& [tier, hashes] = *missed_.begin();
    const auto held = held_.find(tier);
    std::vector<Change> next{{Kind::kReport, {}, tier}, {Kind::kRevoke, {}, tier}};
    for (size_t n = 0; n < kPerMessage && !hashes.empty(); ++n) {
      auto hash = hashes.extract(hashes.begin());
      const bool is_held = held != held_.end() && held->second.count(hash.value()) > 0;
      next[is_held ? 0 : 1].hashes.push_back(std::move(hash.value()));
    }
    if (hashes.empty()) missed_.erase(missed_.begin());
    next.erase(std::remove_if(next.begin(), next.end(),
                              [](const auto& change) { return change.hashes.empty(); }),
               next.end());
    return next;
  }

  mutable std::mutex mutex_;
  Blocks held_;
  Blocks missed_;              // where the other side may be wrong
  bool revoke_first_ = false;  // it may be wrong anywhere
  bool restoring_ = false;
};

}  // namespace mori::umbp
