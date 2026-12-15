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

#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <set>
#include <string>

#include "umbp/distributed/pool/pool_rules_exchange.h"

namespace mori::umbp {

class PoolRules;

// A node's end of pool rules in a cluster (pool_rules_exchange.h).  It makes
// the node's report and applies the master's update, and that is all: which
// call carries the pair is the master client's business, and what a table
// does to a key is the rules'.
//
// It keeps three small things and no key: the generation this node runs,
// which pools' tables are the cluster's, and when it last sent its state.
class PoolRulesFollower {
 public:
  // The node's own state document.
  using StateSource = std::function<std::string()>;
  using Clock = std::function<int64_t()>;  // milliseconds, monotonic

  // The least time between two state documents sent on heartbeats.  While a
  // node stores keys its heartbeat is flushed by the count of its events and
  // can come many times a second; the state names every class's counters and
  // need not go that often.
  static constexpr int64_t kStateGapMs = 1000;

  // `rules` are this node's and outlive the follower.
  PoolRulesFollower(PoolRules* rules, StateSource state);

  // What this node tells the master.  The state goes along when the node has
  // rules in use and kStateGapMs passed since the last one; `with_state` sends
  // it now, for a read that should count this node as of the read.
  PoolRulesReport Report(bool with_state = false);
  // What the master answered: newer tables of the cluster are taken, whole or
  // not at all.  An answer older than what this node runs changes nothing.
  // Tables that name no pool this node has from the cluster come from a
  // master that lost it (a table is never taken away): the pool stays, and
  // the next report tells the master of it.
  void Apply(const PoolRulesUpdate& update);

  uint64_t Generation() const;

  void SetClockForTest(Clock clock);

 private:
  PoolRules* const rules_;
  const StateSource state_;
  mutable std::mutex mutex_;
  Clock clock_;
  uint64_t generation_ = 0;
  // The pools whose tables are the cluster's.  A pool this node has a table
  // for from its own start-up file is not one of them.
  std::set<std::string> cluster_pools_;
  // The next report carries the tables of cluster_pools_: the master asked for
  // them, or its tables lack one of those pools.
  bool tables_wanted_ = false;
  int64_t state_sent_ms_ = std::numeric_limits<int64_t>::min() / 2;
  uint64_t refused_generation_ = 0;  // tables of this generation could not be taken (logged once)
};

}  // namespace mori::umbp
