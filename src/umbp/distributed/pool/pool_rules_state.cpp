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
#include "umbp/distributed/pool/pool_rules_state.h"

#include <google/protobuf/struct.pb.h>

#include "pool_rule_json.h"

namespace mori::umbp {

using google::protobuf::Struct;

std::string PoolRulesStateJson(const PoolRulesState& state) {
  Struct root;
  auto& top = *root.mutable_fields();
  // When this document was made, on the clock started_unix_s is on.
  top["now_unix_s"].set_number_value(state.now_unix_s);
  auto* watermarks = top["eviction_watermarks"].mutable_struct_value();
  for (const auto& entry : state.eviction) {
    auto& fields =
        *(*watermarks->mutable_fields())[entry.backend].mutable_struct_value()->mutable_fields();
    fields["tier"].set_string_value(TierTypeName(entry.tier));
    fields["high"].set_number_value(entry.high);
    fields["low"].set_number_value(entry.low);
  }
  auto* edges = top["idle_bucket_upper_s"].mutable_list_value();
  for (size_t bucket = 0; bucket + 1 < kPoolRuleAgeBuckets; ++bucket) {
    edges->add_values()->set_number_value(static_cast<double>(uint64_t{1} << bucket));
  }
  top["started_unix_s"].set_number_value(static_cast<double>(state.started_unix_s));
  auto* pools_json = top["pools"].mutable_struct_value();
  for (const auto& pool : state.pools) {
    auto& entry =
        *(*pools_json->mutable_fields())[pool.name].mutable_struct_value()->mutable_fields();
    pool_rule_json::TableToStruct(pool.table, entry["table"].mutable_struct_value());
    auto* classes = entry["classes"].mutable_struct_value();
    for (const auto& [tag, stats] : pool.classes) {
      auto& fields = *(*classes->mutable_fields())[std::to_string(tag)]
                          .mutable_struct_value()
                          ->mutable_fields();
      const auto number = [&fields](const char* name, double value) {
        fields[name].set_number_value(value);
      };
      number("declared", static_cast<double>(stats.declared));
      number("admitted", static_cast<double>(stats.admitted));
      number("admitted_bytes", static_cast<double>(stats.admitted_bytes));
      number("declined", static_cast<double>(stats.declined));
      number("declined_bytes", static_cast<double>(stats.declined_bytes));
      number("refused", static_cast<double>(stats.refused));
      number("refused_bytes", static_cast<double>(stats.refused_bytes));
      number("reads", static_cast<double>(stats.reads));
      number("read_bytes", static_cast<double>(stats.read_bytes));
      number("touches", static_cast<double>(stats.touches));
      number("demoted", static_cast<double>(stats.demoted));
      number("demoted_bytes", static_cast<double>(stats.demoted_bytes));
      number("promoted", static_cast<double>(stats.promoted));
      number("promoted_bytes", static_cast<double>(stats.promoted_bytes));
      number("dropped", static_cast<double>(stats.dropped));
      number("dropped_bytes", static_cast<double>(stats.dropped_bytes));
      number("dropped_unread", static_cast<double>(stats.dropped_unread));
      number("mean_residency_s",
             stats.dropped == 0 ? 0.0 : stats.residency_s / static_cast<double>(stats.dropped));
      auto* reuse = fields["reuse_by_idle"].mutable_list_value();
      for (uint64_t count : stats.reuse_by_idle) {
        reuse->add_values()->set_number_value(static_cast<double>(count));
      }
      number("lost", static_cast<double>(stats.lost));
      auto* lost = fields["lost_by_idle"].mutable_list_value();
      for (uint64_t count : stats.lost_by_idle) {
        lost->add_values()->set_number_value(static_cast<double>(count));
      }
      auto& by_tier = *fields["reads_by_tier"].mutable_struct_value()->mutable_fields();
      auto& bytes_by_tier = *fields["read_bytes_by_tier"].mutable_struct_value()->mutable_fields();
      for (const auto& [tier, counts] : stats.reads_by_tier) {
        by_tier[tier].set_number_value(static_cast<double>(counts.first));
        bytes_by_tier[tier].set_number_value(static_cast<double>(counts.second));
      }
      auto* live = fields["live"].mutable_struct_value();
      for (const auto& [tier, counts] : stats.live) {
        auto& tier_fields =
            *(*live->mutable_fields())[tier].mutable_struct_value()->mutable_fields();
        tier_fields["keys"].set_number_value(static_cast<double>(counts.first));
        tier_fields["bytes"].set_number_value(static_cast<double>(counts.second));
      }
    }
  }
  return pool_rule_json::Text(root);
}

}  // namespace mori::umbp
