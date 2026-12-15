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

#include <algorithm>

#include "pool_rule_json.h"

namespace mori::umbp {
namespace {

using google::protobuf::Struct;
using google::protobuf::Value;

// The fields of the document that more than one function here names.
constexpr char kNow[] = "now_unix_s";
constexpr char kStarted[] = "started_unix_s";
constexpr char kWatermarks[] = "eviction_watermarks";
constexpr char kPools[] = "pools";
constexpr char kTable[] = "table";
constexpr char kClasses[] = "classes";
constexpr char kDropped[] = "dropped";
constexpr char kMeanResidency[] = "mean_residency_s";

void WriteIdleEdges(Struct* root) {
  auto* edges = (*root->mutable_fields())["idle_bucket_upper_s"].mutable_list_value();
  for (size_t bucket = 0; bucket + 1 < kPoolRuleAgeBuckets; ++bucket) {
    edges->add_values()->set_number_value(static_cast<double>(uint64_t{1} << bucket));
  }
}

double Number(const Struct& object, const char* name) {
  auto it = object.fields().find(name);
  return it != object.fields().end() && it->second.kind_case() == Value::kNumberValue
             ? it->second.number_value()
             : 0.0;
}

const Struct* Object(const Struct& object, const char* name) {
  auto it = object.fields().find(name);
  return it != object.fields().end() && it->second.kind_case() == Value::kStructValue
             ? &it->second.struct_value()
             : nullptr;
}

// Adds the counts in `from` to those in `into`: a number to a number, a list
// by position, an object by field.  It names no field, so a count a later
// version adds to the document is summed with no change here.
void AddCounts(const Value& from, Value* into) {
  switch (from.kind_case()) {
    case Value::kNumberValue:
      into->set_number_value(
          (into->kind_case() == Value::kNumberValue ? into->number_value() : 0.0) +
          from.number_value());
      break;
    case Value::kStructValue: {
      auto& fields = *into->mutable_struct_value()->mutable_fields();
      for (const auto& [name, value] : from.struct_value().fields()) {
        AddCounts(value, &fields[name]);
      }
      break;
    }
    case Value::kListValue: {
      auto* list = into->mutable_list_value();
      for (int i = 0; i < from.list_value().values_size(); ++i) {
        if (i >= list->values_size()) list->add_values();
        AddCounts(from.list_value().values(i), list->mutable_values(i));
      }
      break;
    }
    default:
      break;  // nothing else in a class is a count
  }
}

// One node's counts of a class, added to the cluster's.  mean_residency_s is
// the one field of a class that is no count: it is carried as the seconds it
// is the mean of (mean x dropped), which add, and FinishClass divides them by
// the dropped keys of the whole sum.
void AddClass(const Struct& from, Struct* into) {
  auto& fields = *into->mutable_fields();
  for (const auto& [name, value] : from.fields()) {
    if (name != kMeanResidency) AddCounts(value, &fields[name]);
  }
  Value& seconds = fields[kMeanResidency];
  seconds.set_number_value(seconds.number_value() +
                           Number(from, kMeanResidency) * Number(from, kDropped));
}

void FinishClass(Struct* cls) {
  const double dropped = Number(*cls, kDropped);
  Value& mean = (*cls->mutable_fields())[kMeanResidency];
  mean.set_number_value(dropped > 0.0 ? mean.number_value() / dropped : 0.0);
}

}  // namespace

std::string PoolRulesStateJson(const PoolRulesState& state) {
  Struct root;
  auto& top = *root.mutable_fields();
  // When this document was made, on the clock started_unix_s is on.
  top[kNow].set_number_value(state.now_unix_s);
  auto* watermarks = top[kWatermarks].mutable_struct_value();
  for (const auto& entry : state.eviction) {
    auto& fields =
        *(*watermarks->mutable_fields())[entry.backend].mutable_struct_value()->mutable_fields();
    fields["tier"].set_string_value(TierTypeName(entry.tier));
    fields["high"].set_number_value(entry.high);
    fields["low"].set_number_value(entry.low);
  }
  WriteIdleEdges(&root);
  top[kStarted].set_number_value(static_cast<double>(state.started_unix_s));
  auto* pools_json = top[kPools].mutable_struct_value();
  for (const auto& pool : state.pools) {
    auto& entry =
        *(*pools_json->mutable_fields())[pool.name].mutable_struct_value()->mutable_fields();
    pool_rule_json::TableToStruct(pool.table, entry[kTable].mutable_struct_value());
    auto* classes = entry[kClasses].mutable_struct_value();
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
      number(kDropped, static_cast<double>(stats.dropped));
      number("dropped_bytes", static_cast<double>(stats.dropped_bytes));
      number("dropped_unread", static_cast<double>(stats.dropped_unread));
      number(kMeanResidency,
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

std::string PoolRulesClusterStateJson(const PoolRulesClusterState& cluster) {
  Struct root;
  auto& top = *root.mutable_fields();
  WriteIdleEdges(&root);
  top["generation"].set_number_value(static_cast<double>(cluster.generation));
  auto& nodes_out = *top["nodes"].mutable_struct_value()->mutable_fields();
  auto& watermarks_out = *top[kWatermarks].mutable_struct_value()->mutable_fields();
  auto& pools_out = *top[kPools].mutable_struct_value()->mutable_fields();

  // For the pools the cluster has no table for: the first node's table, and
  // whether another node's says something else.
  struct NodeTable {
    PoolRuleTable table;
    bool read = false;
    bool split = false;
  };
  std::map<std::string, NodeTable> node_tables;

  bool summed = false;
  double oldest = 0.0;
  double started = static_cast<double>(cluster.last_loss_unix_s);
  for (const auto& node : cluster.nodes) {
    auto& entry = *nodes_out[node.id].mutable_struct_value()->mutable_fields();
    entry["generation"].set_number_value(static_cast<double>(node.generation));
    if (node.state_json.empty()) continue;
    Struct doc;
    if (!pool_rule_json::Parse(node.state_json, &doc, nullptr)) {
      entry["unreadable"].set_bool_value(true);
      continue;
    }
    const double now = Number(doc, kNow);
    entry[kNow].set_number_value(now);
    entry[kStarted].set_number_value(Number(doc, kStarted));
    entry["age_s"].set_number_value(node.age_s);
    oldest = summed ? std::min(oldest, now) : now;
    summed = true;
    started = std::max(started, Number(doc, kStarted));
    if (const Struct* marks = Object(doc, kWatermarks)) {
      for (const auto& [backend, pair] : marks->fields()) {
        watermarks_out[node.id + ":" + backend] = pair;
      }
    }
    const Struct* pools = Object(doc, kPools);
    if (pools == nullptr) continue;
    for (const auto& [name, value] : pools->fields()) {
      if (value.kind_case() != Value::kStructValue) continue;
      const Struct& pool = value.struct_value();
      auto& classes_out = *(*pools_out[name].mutable_struct_value()->mutable_fields())[kClasses]
                               .mutable_struct_value()
                               ->mutable_fields();
      if (const Struct* classes = Object(pool, kClasses)) {
        for (const auto& [tag, counts] : classes->fields()) {
          if (counts.kind_case() != Value::kStructValue) continue;
          AddClass(counts.struct_value(), classes_out[tag].mutable_struct_value());
        }
      }
      if (cluster.tables.count(name) != 0) continue;
      NodeTable& first = node_tables[name];
      PoolRuleTable table;
      const Struct* printed = Object(pool, kTable);
      if (printed == nullptr || !pool_rule_json::TableFromStruct(
                                    *printed, PoolRuleTableForm::kPrinted, &table, nullptr)) {
        first.split = true;  // a table that cannot be read is not known to be the same
      } else if (!first.read) {
        first.table = std::move(table);
        first.read = true;
      } else if (!SamePoolRules(first.table, table)) {
        first.split = true;
      }
    }
  }
  for (auto& [name, pool] : pools_out) {
    for (auto& [tag, cls] : *(*pool.mutable_struct_value()->mutable_fields())[kClasses]
                                 .mutable_struct_value()
                                 ->mutable_fields()) {
      FinishClass(cls.mutable_struct_value());
    }
  }
  const auto pool_out = [&pools_out](const std::string& name) -> auto& {
    auto& fields = *pools_out[name].mutable_struct_value()->mutable_fields();
    fields[kClasses].mutable_struct_value();  // listed, if with no class yet
    return fields;
  };
  for (const auto& [name, table] : cluster.tables) {
    pool_rule_json::TableToStruct(table, pool_out(name)[kTable].mutable_struct_value());
  }
  for (const auto& [name, first] : node_tables) {
    Struct* table = pool_out(name)[kTable].mutable_struct_value();
    pool_rule_json::TableToStruct(first.table, table);
    if (first.split) (*table->mutable_fields())["split"].set_bool_value(true);
  }
  top[kNow].set_number_value(summed ? oldest : cluster.now_unix_s);
  top[kStarted].set_number_value(started);
  return pool_rule_json::Text(root);
}

}  // namespace mori::umbp
