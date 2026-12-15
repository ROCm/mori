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

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "umbp/distributed/pool/pool_rule_table.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {

// The state document of pool rules: the tables in force and what was counted
// for every class (doc/pool-rules.md, "Read the state"; GetPoolRulesState
// returns it).  This file is the document alone: what is counted for a class
// and how a store's counts are written out.  It holds no key and no lock, and
// the names of the document's fields are in its source file and nowhere else.

// Idle-time buckets of the reuse histograms: < 1 s, 1-2 s, 2-4 s, ... >= 4096 s.
inline constexpr size_t kPoolRuleAgeBuckets = 14;

// What is counted for one class of one pool.
struct PoolClassCounters {
  uint64_t declared = 0;
  uint64_t admitted = 0, admitted_bytes = 0;
  uint64_t declined = 0, declined_bytes = 0;
  uint64_t refused = 0, refused_bytes = 0;
  uint64_t reads = 0, read_bytes = 0, touches = 0;
  // tier name -> (reads, bytes read back)
  std::map<std::string, std::pair<uint64_t, uint64_t>> reads_by_tier;
  std::array<uint64_t, kPoolRuleAgeBuckets> reuse_by_idle{};
  uint64_t demoted = 0, demoted_bytes = 0;
  uint64_t promoted = 0, promoted_bytes = 0;
  uint64_t dropped = 0, dropped_bytes = 0, dropped_unread = 0;
  // Puts of a key that was dropped before, by how long it had been idle.
  uint64_t lost = 0;
  std::array<uint64_t, kPoolRuleAgeBuckets> lost_by_idle{};
  // Seconds from put to drop, summed over the dropped keys.
  double residency_s = 0.0;
  std::map<std::string, std::pair<uint64_t, uint64_t>> live;  // tier name -> (keys, bytes)
};

// One store's state at one moment: its rules copy it out under the pool's
// lock, and it is written out after the lock is released.
struct PoolRulesState {
  struct Pool {
    std::string name;
    PoolRuleTable table;
    std::vector<std::pair<uint32_t, PoolClassCounters>> classes;  // (tag, counters)
  };
  double now_unix_s = 0.0;     // when the copy was taken
  int64_t started_unix_s = 0;  // when the counters began, on the same clock
  std::vector<Pool> pools;
  // The pair in force for each backend that evicts locally.
  std::vector<EvictionWatermarks> eviction;
};

std::string PoolRulesStateJson(const PoolRulesState& state);

}  // namespace mori::umbp
