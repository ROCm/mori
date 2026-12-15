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
#include "umbp/distributed/pool/pool_rule_table.h"

#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>

#include <algorithm>
#include <cmath>
#include <utility>

#include "pool_rule_json.h"

namespace mori::umbp {
namespace pool_rule_json {

using google::protobuf::Struct;
using google::protobuf::Value;

namespace {

const char* PromoteName(PoolRulePromote promote) {
  switch (promote) {
    case PoolRulePromote::kNever:
      return "never";
    case PoolRulePromote::kOnRead:
      return "on_read";
    case PoolRulePromote::kTier:
      break;
  }
  return "tier";
}

// `rule` starts as the inherited default; only the fields present overwrite it.
bool ParseRule(const Value& value, const std::string& where, PoolRule* rule, std::string* error) {
  if (value.kind_case() != Value::kStructValue) return Fail(error, where + " must be an object");
  for (const auto& [name, field] : value.struct_value().fields()) {
    if (name == "admit" || name == "demote") {
      if (field.kind_case() != Value::kBoolValue) {
        return Fail(error, where + "." + name + " must be true or false");
      }
      (name == "admit" ? rule->admit : rule->demote) = field.bool_value();
    } else if (name == "weight") {
      if (field.kind_case() != Value::kNumberValue || !(field.number_value() > 0.0) ||
          !std::isfinite(field.number_value())) {
        return Fail(error, where + ".weight must be a number above 0");
      }
      rule->weight = field.number_value();
    } else if (name == "retain_s") {
      if (field.kind_case() != Value::kNumberValue || field.number_value() < 0.0 ||
          field.number_value() > 4294967295.0) {
        return Fail(error, where + ".retain_s must be a number of seconds, 0 or more");
      }
      rule->retain_s = static_cast<uint32_t>(field.number_value());
    } else if (name == "promote") {
      const std::string text =
          field.kind_case() == Value::kStringValue ? field.string_value() : std::string();
      if (text == "tier") {
        rule->promote = PoolRulePromote::kTier;
      } else if (text == "never") {
        rule->promote = PoolRulePromote::kNever;
      } else if (text == "on_read") {
        rule->promote = PoolRulePromote::kOnRead;
      } else {
        return Fail(error, where + ".promote must be \"tier\", \"never\" or \"on_read\"");
      }
    } else {
      return Fail(error, where + " has an unknown field \"" + name + "\"");
    }
  }
  return true;
}

void RuleToStruct(const PoolRule& rule, Struct* out) {
  auto& fields = *out->mutable_fields();
  fields["admit"].set_bool_value(rule.admit);
  fields["weight"].set_number_value(rule.weight);
  fields["demote"].set_bool_value(rule.demote);
  fields["retain_s"].set_number_value(rule.retain_s);
  fields["promote"].set_string_value(PromoteName(rule.promote));
}

}  // namespace

bool Fail(std::string* error, std::string message) {
  if (error != nullptr) *error = std::move(message);
  return false;
}

bool Parse(std::string_view json, Struct* out, std::string* error) {
  const auto status = google::protobuf::util::JsonStringToMessage(std::string(json), out);
  if (!status.ok()) return Fail(error, "not valid JSON: " + std::string(status.message()));
  return true;
}

std::string Text(const Struct& message) {
  std::string json;
  google::protobuf::util::MessageToJsonString(message, &json);
  return json;
}

bool TableFromStruct(const Struct& root, PoolRuleTableForm form, PoolRuleTable* out,
                     std::string* error) {
  PoolRuleTable table;
  const bool printed = form == PoolRuleTableForm::kPrinted;
  for (const auto& [name, field] : root.fields()) {
    if (name != "policy" && name != "default" && name != "rules" &&
        !(printed && name == "version")) {
      return Fail(error, "unknown field \"" + name + "\"");
    }
  }
  auto version = root.fields().find("version");
  if (version != root.fields().end()) {
    // A double holds every whole number a version can be up to 2^53.
    const double number = version->second.number_value();
    if (version->second.kind_case() != Value::kNumberValue || !(number >= 0.0) ||
        number > 9007199254740992.0 || number != std::floor(number)) {
      return Fail(error, "version must be a whole number, 0 or more");
    }
    table.version = static_cast<uint64_t>(number);
  }
  auto policy = root.fields().find("policy");
  if (policy != root.fields().end()) {
    if (policy->second.kind_case() != Value::kStringValue) {
      return Fail(error, "policy must be a string");
    }
    table.policy = policy->second.string_value();
  }
  auto fallback = root.fields().find("default");
  if (fallback != root.fields().end() &&
      !ParseRule(fallback->second, "default", &table.fallback, error)) {
    return false;
  }
  auto rules = root.fields().find("rules");
  if (rules != root.fields().end()) {
    if (rules->second.kind_case() != Value::kStructValue) {
      return Fail(error, "rules must be an object keyed by tag");
    }
    for (const auto& [tag_text, value] : rules->second.struct_value().fields()) {
      // Only the plain decimal form: no sign, no space, no leading zero.  Then two
      // keys of the object cannot name one tag, and which of them would win (the
      // order of a JSON object's members is not kept) is never a question.
      const bool digits = !tag_text.empty() && tag_text.size() <= 10 &&
                          std::all_of(tag_text.begin(), tag_text.end(),
                                      [](char c) { return c >= '0' && c <= '9'; });
      const bool canonical = digits && (tag_text.size() == 1 || tag_text.front() != '0');
      const unsigned long long tag = canonical ? std::stoull(tag_text) : 0;
      if (!canonical || tag > 4294967295ULL) {
        return Fail(error, "rules key \"" + tag_text + "\" is not a tag number");
      }
      PoolRule rule = table.fallback;
      if (!ParseRule(value, "rules." + tag_text, &rule, error)) return false;
      table.by_tag[static_cast<uint32_t>(tag)] = rule;
    }
  }
  *out = std::move(table);
  return true;
}

void TableToStruct(const PoolRuleTable& table, Struct* out) {
  auto& fields = *out->mutable_fields();
  fields["policy"].set_string_value(table.policy);
  fields["version"].set_number_value(static_cast<double>(table.version));
  RuleToStruct(table.fallback, fields["default"].mutable_struct_value());
  auto* rules = fields["rules"].mutable_struct_value();
  for (const auto& [tag, rule] : table.by_tag) {
    RuleToStruct(rule, (*rules->mutable_fields())[std::to_string(tag)].mutable_struct_value());
  }
}

}  // namespace pool_rule_json

using google::protobuf::Struct;
using google::protobuf::Value;
using pool_rule_json::Fail;

bool ParsePoolRuleTable(std::string_view json, PoolRuleTable* out, std::string* error,
                        PoolRuleTableForm form) {
  Struct root;
  return pool_rule_json::Parse(json, &root, error) &&
         pool_rule_json::TableFromStruct(root, form, out, error);
}

std::string PoolRuleTableJson(const PoolRuleTable& table) {
  Struct root;
  pool_rule_json::TableToStruct(table, &root);
  return pool_rule_json::Text(root);
}

bool ParsePoolRuleTables(std::string_view json, PoolRuleTables* out, std::string* error,
                         PoolRuleTableForm form) {
  Struct root;
  if (!pool_rule_json::Parse(json, &root, error)) return false;
  auto pools = root.fields().find("pools");
  if (pools == root.fields().end() || pools->second.kind_case() != Value::kStructValue) {
    return Fail(error, "expected {\"pools\": {\"<pool>\": {...}}}");
  }
  // Everything a holder of tables would refuse is refused here, so that it
  // takes what was parsed whole.
  PoolRuleTables parsed;
  for (const auto& [name, value] : pools->second.struct_value().fields()) {
    if (value.kind_case() != Value::kStructValue) {
      return Fail(error, "pools." + name + " must be an object");
    }
    PoolRuleTable table;
    std::string reason;
    if (!pool_rule_json::TableFromStruct(value.struct_value(), form, &table, &reason) ||
        !CheckPoolRuleTable(name, table, &reason)) {
      return Fail(error, "pools." + name + ": " + reason);
    }
    parsed.emplace(name, std::move(table));
  }
  *out = std::move(parsed);
  return true;
}

std::string PoolRuleTablesJson(const PoolRuleTables& tables) {
  Struct root;
  auto* pools = (*root.mutable_fields())["pools"].mutable_struct_value();
  for (const auto& [name, table] : tables) {
    pool_rule_json::TableToStruct(table, (*pools->mutable_fields())[name].mutable_struct_value());
  }
  return pool_rule_json::Text(root);
}

bool SamePoolRules(const PoolRuleTable& a, const PoolRuleTable& b) {
  const auto same = [](const PoolRule& x, const PoolRule& y) {
    return x.admit == y.admit && x.weight == y.weight && x.demote == y.demote &&
           x.retain_s == y.retain_s && x.promote == y.promote;
  };
  return a.policy == b.policy && same(a.fallback, b.fallback) &&
         std::equal(a.by_tag.begin(), a.by_tag.end(), b.by_tag.begin(), b.by_tag.end(),
                    [&same](const auto& x, const auto& y) {
                      return x.first == y.first && same(x.second, y.second);
                    });
}

bool CheckPoolRuleTable(const std::string& pool, const PoolRuleTable& table, std::string* error) {
  if (pool.empty()) return Fail(error, "a pool needs a name");
  const auto valid = [](const PoolRule& rule) {
    return rule.weight > 0.0 && std::isfinite(rule.weight);
  };
  if (!valid(table.fallback)) return Fail(error, "default.weight must be a number above 0");
  for (const auto& [tag, rule] : table.by_tag) {
    if (!valid(rule)) {
      return Fail(error, "rules." + std::to_string(tag) + ".weight must be a number above 0");
    }
  }
  return true;
}

}  // namespace mori::umbp
