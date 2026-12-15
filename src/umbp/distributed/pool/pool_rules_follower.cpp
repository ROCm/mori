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
#include "umbp/distributed/pool/pool_rules_follower.h"

#include <chrono>
#include <utility>

#include "mori/utils/mori_log.hpp"
#include "umbp/distributed/pool/pool_rules.h"

namespace mori::umbp {

PoolRulesFollower::PoolRulesFollower(PoolRules* rules, StateSource state)
    : rules_(rules), state_(std::move(state)), clock_([] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
      }) {}

void PoolRulesFollower::SetClockForTest(Clock clock) {
  std::lock_guard<std::mutex> lock(mutex_);
  clock_ = std::move(clock);
}

uint64_t PoolRulesFollower::Generation() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return generation_;
}

// Both calls hold the follower's lock across their calls into the rules, which
// take the pool's: always in that order, and the pool never calls back here.
// So a report's tables are the ones of the generation it names.

PoolRulesReport PoolRulesFollower::Report(bool with_state) {
  PoolRulesReport report;
  std::lock_guard<std::mutex> lock(mutex_);
  report.generation = generation_;
  const int64_t now = clock_();
  // A node that never named a pool has no state to send, and pays nothing.
  if (rules_->Active() && (with_state || now - state_sent_ms_ >= kStateGapMs)) {
    state_sent_ms_ = now;
    report.state_json = state_();
  }
  if (std::exchange(tables_wanted_, false) && !cluster_pools_.empty()) {
    PoolRuleTables running = rules_->Tables();
    PoolRuleTables clusters;
    for (const auto& pool : cluster_pools_) {
      auto it = running.find(pool);
      if (it != running.end()) clusters.emplace(pool, std::move(it->second));
    }
    report.tables_json = PoolRuleTablesJson(clusters);
  }
  return report;
}

void PoolRulesFollower::Apply(const PoolRulesUpdate& update) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (update.want_tables) tables_wanted_ = true;
  if (update.generation <= generation_ || update.tables_json.empty()) return;
  PoolRuleTables tables;
  std::string reason;
  if (!ParsePoolRuleTables(update.tables_json, &tables, &reason, PoolRuleTableForm::kPrinted) ||
      !rules_->AdoptTables(tables, &reason)) {
    // The master sends them again with every answer until a newer generation
    // comes: said once, and this node goes on with the tables it has.
    if (refused_generation_ != update.generation) {
      refused_generation_ = update.generation;
      MORI_UMBP_ERROR("[PoolRules] the cluster's tables of generation {} were not taken: {}",
                      update.generation, reason);
    }
    return;
  }
  generation_ = update.generation;
  for (const auto& [pool, table] : tables) cluster_pools_.insert(pool);
  // A pool the cluster had a table for and these tables do not name was lost
  // by the master, not taken away: this node goes on with it and says so.
  if (cluster_pools_.size() != tables.size()) tables_wanted_ = true;
  MORI_UMBP_INFO("[PoolRules] this node runs the cluster's tables of generation {} ({} pool(s))",
                 generation_, cluster_pools_.size());
}

}  // namespace mori::umbp
