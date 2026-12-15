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
#include "umbp/distributed/master/cluster_pool_rules.h"

#include <algorithm>
#include <chrono>
#include <utility>

#include "mori/utils/mori_log.hpp"
#include "umbp/distributed/pool/pool_rules_state.h"

namespace mori::umbp {

ClusterPoolRules::ClusterPoolRules()
    : clock_([] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
      }) {}

void ClusterPoolRules::SetClockForTest(Clock clock) {
  std::lock_guard<std::mutex> lock(mutex_);
  clock_ = std::move(clock);
}

uint64_t ClusterPoolRules::Generation() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return generation_;
}

uint64_t ClusterPoolRules::NextGenerationLocked(uint64_t floor) const {
  const int64_t now = clock_();
  return std::max({generation_ + 1, floor + 1, now > 0 ? static_cast<uint64_t>(now) : 0});
}

void ClusterPoolRules::IssueLocked(uint64_t generation) {
  generation_ = generation;
  if (first_generation_ == 0) first_generation_ = generation_;
  tables_json_ = PoolRuleTablesJson(tables_);
}

bool ClusterPoolRules::ForeignLocked(uint64_t generation) const {
  return generation != 0 && (generation < first_generation_ || generation > generation_);
}

bool ClusterPoolRules::SetTable(const std::string& pool, std::string_view table_json,
                                std::string* error) {
  PoolRuleTable table;
  if (!ParsePoolRuleTable(table_json, &table, error) || !CheckPoolRuleTable(pool, table, error)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  const uint64_t next = NextGenerationLocked(0);
  table.version = next;
  tables_[pool] = std::move(table);
  written_here_.insert(pool);
  IssueLocked(next);
  MORI_UMBP_INFO("[Master] pool rules for '{}' replaced: generation {}", pool, generation_);
  return true;
}

PoolRulesUpdate ClusterPoolRules::Exchange(const std::string& node_id,
                                           const PoolRulesReport& report) {
  PoolRulesUpdate update;
  std::lock_guard<std::mutex> lock(mutex_);
  Node& node = nodes_[node_id];
  node.generation = report.generation;
  if (!report.state_json.empty()) {
    node.state_json = report.state_json;
    node.state_unix_ms = clock_();
  }
  if (!report.tables_json.empty()) {
    LearnLocked(node_id, report);
  } else if (ForeignLocked(report.generation)) {
    // Asked before it is given anything: what it runs may be newer than what
    // this master has.
    update.want_tables = true;
  }
  update.generation = generation_;
  if (!update.want_tables && report.generation < generation_) update.tables_json = tables_json_;
  return update;
}

void ClusterPoolRules::LearnLocked(const std::string& node_id, const PoolRulesReport& report) {
  PoolRuleTables theirs;
  std::string reason;
  if (!ParsePoolRuleTables(report.tables_json, &theirs, &reason, PoolRuleTableForm::kPrinted)) {
    MORI_UMBP_WARN("[Master] the pool rules node '{}' runs cannot be read: {}", node_id, reason);
  }
  // Above everything the node has: the generation it runs and the versions of
  // its tables, which no generation of this master may fall below.
  uint64_t floor = report.generation;
  for (const auto& [pool, table] : theirs) floor = std::max(floor, table.version);
  const uint64_t next = NextGenerationLocked(floor);
  size_t learnt = 0;
  bool renumbered = false;
  for (auto& [pool, table] : theirs) {
    auto mine = tables_.find(pool);
    if (mine == tables_.end()) {
      tables_.emplace(pool, std::move(table));  // under the version it has on the nodes
      ++learnt;
    } else if (table.version < mine->second.version) {
      // An older write than the one this master has.
    } else if (written_here_.count(pool) == 0) {
      // Both are tables nodes told of: the higher version is the newer write,
      // and the same version is the same write.
      if (table.version > mine->second.version) {
        mine->second = std::move(table);
        ++learnt;
      }
    } else if (table.version > mine->second.version || !SamePoolRules(mine->second, table)) {
      // Written at this master, so the newer one, but under a number that is
      // not above the node's: the clock of the master before was ahead of
      // this one's.  A pool's version only grows on a node, so it gets a new one.
      mine->second.version = next;
      renumbered = true;
    }
  }
  // Nothing changed and the node is not ahead of what is in force: it takes
  // that, if it is behind.
  if (learnt == 0 && !renumbered && report.generation <= generation_) return;
  IssueLocked(next);
  MORI_UMBP_INFO(
      "[Master] pool rules after node '{}' told of its own: {} table(s) learnt, generation {}",
      node_id, learnt, generation_);
}

void ClusterPoolRules::Forget(const std::string& node_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = nodes_.find(node_id);
  if (it == nodes_.end()) return;
  // Its counts leave the sum: a reader must not take the fall for traffic.
  if (!it->second.state_json.empty()) last_loss_unix_s_ = clock_() / 1000;
  nodes_.erase(it);
}

std::string ClusterPoolRules::StateJson() const {
  // Copied under the lock and written out after it, as a node does: the
  // heartbeats of every node wait on this mutex.
  PoolRulesClusterState cluster;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const int64_t now_ms = clock_();
    cluster.now_unix_s = static_cast<double>(now_ms) / 1e3;
    cluster.tables = tables_;
    cluster.generation = generation_;
    cluster.last_loss_unix_s = last_loss_unix_s_;
    cluster.nodes.reserve(nodes_.size());
    for (const auto& [id, node] : nodes_) {
      cluster.nodes.push_back({id, node.generation, node.state_json,
                               static_cast<double>(now_ms - node.state_unix_ms) / 1e3});
    }
  }
  return PoolRulesClusterStateJson(cluster);
}

}  // namespace mori::umbp
