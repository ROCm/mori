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
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>

#include "umbp/distributed/pool/pool_rule_table.h"
#include "umbp/distributed/pool/pool_rules_exchange.h"

namespace mori::umbp {

// The master's end of pool rules in a cluster (pool_rules_exchange.h): the one
// place a table is written for every node, and the one place the nodes'
// counters are read as a sum.
//
// It holds two things and no key:
//   - the cluster's tables, under a generation that grows with every write;
//   - the last state document of each node.
// The decisions stay on the nodes.  Each applies the tables to the keys it
// stores and evicts by its own order (PoolRules); the master is asked about
// no put, read or eviction.
//
// Nothing here is persistent, like the rest of a master's state.  A master
// that starts with nodes already running learns the tables from them, as it
// learns their keys from their heartbeats.  The rule is one per pool: the
// newest write wins.
//   - A table written at this master is newer than any a node tells of.
//   - Of the tables nodes tell of, the one with the highest version is the
//     newest: a version is the time of the write.
//   - A table is never taken away, only replaced, so the tables of a cluster
//     only ever gain pools.
// A node that runs tables this master did not give it is asked for them
// before it is given any.
class ClusterPoolRules {
 public:
  using Clock = std::function<int64_t()>;  // milliseconds since the Unix epoch

  ClusterPoolRules();

  // A write: `pool`'s table, for every node.  The table is the written form
  // (ParsePoolRuleTable).  False, with *error set, when it cannot be taken;
  // the tables in force stay.
  bool SetTable(const std::string& pool, std::string_view table_json, std::string* error = nullptr);

  // One exchange with a node the master knows: its report in, what it should
  // run out.
  PoolRulesUpdate Exchange(const std::string& node_id, const PoolRulesReport& report);

  // The node is no longer one of the cluster's (it unregistered, stopped
  // answering, or registered anew): its state document leaves the sum.
  void Forget(const std::string& node_id);

  // The cluster's state document (PoolRulesClusterStateJson).
  std::string StateJson() const;

  uint64_t Generation() const;

  void SetClockForTest(Clock clock);

 private:
  struct Node {
    uint64_t generation = 0;    // of the tables it runs, by its last report
    std::string state_json;     // its last state document; empty: it sent none
    int64_t state_unix_ms = 0;  // when that document arrived
  };

  // The next generation: above the one in force and above `floor`, and no
  // earlier than now.  A generation is a time so that a write at a master
  // started after another is the later one without anything being stored.
  uint64_t NextGenerationLocked(uint64_t floor) const;
  // The tables as they are now are given out under `generation`, which every
  // node behind it then takes.
  void IssueLocked(uint64_t generation);
  // True for the generation of tables this master did not give out: those of
  // the master before it.
  bool ForeignLocked(uint64_t generation) const;
  // A node told of the tables it runs: each pool's newest write is kept (see
  // above), and the node is left behind the generation in force, to take it.
  void LearnLocked(const std::string& node_id, const PoolRulesReport& report);

  mutable std::mutex mutex_;
  Clock clock_;
  PoolRuleTables tables_;
  std::set<std::string> written_here_;  // the pools whose table was written at this master
  std::string tables_json_;             // tables_ printed, for the nodes that are behind
  uint64_t generation_ = 0;
  uint64_t first_generation_ = 0;  // the first this master gave out; 0: none yet
  std::map<std::string, Node> nodes_;
  int64_t last_loss_unix_s_ = 0;  // when a node that had sent a document was last forgotten
};

}  // namespace mori::umbp
