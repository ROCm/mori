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
#include <map>
#include <string>
#include <string_view>

namespace mori::umbp {

// Pool rules: a pool is a name the caller chose for a group of keys, and each
// key in it carries a tag, an opaque class label.  UMBP never interprets either.
// A key gets its class from the put that stores it (KeyClasses).
// Each pool has one table with a rule per tag, and the rule answers the four
// management decisions for the objects of that class:
//
//   put    admit              store the object, or decline it
//   evict  weight             the object with the largest idle time x weight leaves first
//   move   demote, retain_s   on leaving a tier: go down to the next one, or be dropped
//   get    promote            on a read from a lower tier: move up, or stay
//
// This file is the table alone: plain data and its JSON form, with no key, no
// lock and no counter.  A node applies tables to its stored keys (PoolRules,
// pool_rules.h); a master keeps the tables of a cluster (ClusterPoolRules).

enum class PoolRulePromote {
  kTier,    // follow the logical tier's promote_trigger (the behaviour without rules)
  kNever,   // stay where it is
  kOnRead,  // move up on the first read
};

struct PoolRule {
  bool admit = true;
  // > 1 ages faster than an unclassified key, < 1 slower.  Must be > 0.
  double weight = 1.0;
  bool demote = true;
  // Idle seconds after which the object is no longer worth a write to a lower
  // tier and is dropped instead.  0 means no limit.
  uint32_t retain_s = 0;
  PoolRulePromote promote = PoolRulePromote::kTier;
};

struct PoolRuleTable {
  std::string policy = "default";  // free text: who or what produced the table
  // Given by whoever accepts the table: a node counts the tables it took for
  // the pool, a master gives every node the same number (ClusterPoolRules).
  uint64_t version = 0;
  PoolRule fallback;  // tags without a rule of their own
  std::map<uint32_t, PoolRule> by_tag;

  const PoolRule& For(uint32_t tag) const {
    auto it = by_tag.find(tag);
    return it == by_tag.end() ? fallback : it->second;
  }
};

// The tables of several pools: pool -> its table.
using PoolRuleTables = std::map<std::string, PoolRuleTable>;

// True when two tables say the same: everything but their versions.
bool SamePoolRules(const PoolRuleTable& a, const PoolRuleTable& b);

// The two JSON forms of a table differ in one field.
enum class PoolRuleTableForm {
  // As a caller writes it.  A version is an unknown field: whoever accepts the
  // table numbers it.
  kWritten,
  // As PoolRuleTableJson prints it, with its version: what a master and its
  // nodes send each other.
  kPrinted,
};

// JSON form of one table:
//   {"policy": "name",
//    "default": {"admit": true, "weight": 1, "demote": true, "retain_s": 0, "promote": "tier"},
//    "rules": {"3": {"weight": 8, "demote": false}, "7": {"admit": false}}}
// Every field is optional; a rule inherits what it omits from "default".
bool ParsePoolRuleTable(std::string_view json, PoolRuleTable* out, std::string* error,
                        PoolRuleTableForm form = PoolRuleTableForm::kWritten);
std::string PoolRuleTableJson(const PoolRuleTable& table);

// JSON form of several: {"pools": {"<pool>": <table>, ...}}.  Taken whole or
// not at all: *out is written only when every table parses.
bool ParsePoolRuleTables(std::string_view json, PoolRuleTables* out, std::string* error,
                         PoolRuleTableForm form = PoolRuleTableForm::kWritten);
std::string PoolRuleTablesJson(const PoolRuleTables& tables);

// What every holder of tables asks of one before it takes it: a pool name and
// weights above 0.  False, with *error set, otherwise.
bool CheckPoolRuleTable(const std::string& pool, const PoolRuleTable& table,
                        std::string* error = nullptr);

}  // namespace mori::umbp
