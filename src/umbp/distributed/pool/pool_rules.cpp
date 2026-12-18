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
#include "umbp/distributed/pool/pool_rules.h"

#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace mori::umbp {
namespace {

// The keys ApplyWeights looks up or collects in one hold of the pool's lock.  A window that
// grew to half the medium, or an overage of the whole band, is worked off in holds of this
// many, with the lock free in between for the puts and the worker that moves keys.
constexpr size_t kWeighedKeysPerHold = 4096;

using google::protobuf::Struct;
using google::protobuf::Value;

int64_t SteadyNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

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

bool Fail(std::string* error, std::string message) {
  if (error != nullptr) *error = std::move(message);
  return false;
}

bool ParseStruct(std::string_view json, Struct* out, std::string* error) {
  const auto status = google::protobuf::util::JsonStringToMessage(std::string(json), out);
  if (!status.ok()) return Fail(error, "not valid JSON: " + std::string(status.message()));
  return true;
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
      // Whole seconds: half a second would be cut down to 0, which means "no limit".
      if (field.kind_case() != Value::kNumberValue || field.number_value() < 0.0 ||
          field.number_value() > 4294967295.0 ||
          field.number_value() != std::floor(field.number_value())) {
        return Fail(error, where + ".retain_s must be a whole number of seconds, 0 or more");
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

bool ParseTable(const Struct& root, PoolRuleTable* out, std::string* error) {
  PoolRuleTable table;
  for (const auto& [name, field] : root.fields()) {
    if (name != "policy" && name != "default" && name != "rules") {
      return Fail(error, "unknown field \"" + name + "\"");
    }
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

void RuleToStruct(const PoolRule& rule, Struct* out) {
  auto& fields = *out->mutable_fields();
  fields["admit"].set_bool_value(rule.admit);
  fields["weight"].set_number_value(rule.weight);
  fields["demote"].set_bool_value(rule.demote);
  fields["retain_s"].set_number_value(rule.retain_s);
  fields["promote"].set_string_value(PromoteName(rule.promote));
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

std::string StructJson(const Struct& message) {
  std::string json;
  google::protobuf::util::MessageToJsonString(message, &json);
  return json;
}

}  // namespace

bool ParsePoolRuleTable(std::string_view json, PoolRuleTable* out, std::string* error) {
  Struct root;
  return ParseStruct(json, &root, error) && ParseTable(root, out, error);
}

std::string PoolRuleTableJson(const PoolRuleTable& table) {
  Struct root;
  TableToStruct(table, &root);
  return StructJson(root);
}

PoolRules::PoolRules(std::mutex* lock, PoolPlacements* keys)
    : lock_(lock),
      keys_(keys),
      started_unix_s_(std::chrono::duration_cast<std::chrono::seconds>(
                          std::chrono::system_clock::now().time_since_epoch())
                          .count()),
      clock_(SteadyNowNs) {}

void PoolRules::SetClockForTest(Clock clock) {
  std::lock_guard<std::mutex> lock(*lock_);
  clock_ = std::move(clock);
}

size_t PoolRules::Bucket(double idle_s) {
  if (idle_s < 1.0) return 0;
  const auto bucket = static_cast<size_t>(1 + std::floor(std::log2(idle_s)));
  return std::min(bucket, kAgeBuckets - 1);
}

uint32_t PoolRules::PoolIndexLocked(const std::string& pool) {
  auto it = pool_index_.find(pool);
  if (it != pool_index_.end()) return it->second;
  const auto index = static_cast<uint32_t>(pools_.size());
  pools_.push_back(Pool{pool, PoolRuleTable{}, {}});
  pool_index_.emplace(pool, index);
  active_.store(true, std::memory_order_relaxed);
  return index;
}

PoolRules::Class& PoolRules::ClassOfLocked(const PoolRuleRecord& record) {
  return pools_[record.pool].classes[record.tag];
}

void PoolRules::UnlinkLocked(Class* cls, PoolPlacedKey* key) {
  // A stored key of a class is in the class's order on the medium its node names,
  // or among the keys that are leaving that medium.
  const PoolRuleRecord& record = RecordAt(key->second.record);
  auto& held = record.leaving ? cls->leaving : cls->orders;
  auto order = held.find(key->second.backend_id);
  assert(order != held.end());
  order->second.erase(record.place);
  if (order->second.empty()) held.erase(order);
}

void PoolRules::RelinkLocked(Class* cls, PoolPlacedKey* key, PoolKeyOrder* target) {
  PoolRuleRecord& record = RecordAt(key->second.record);
  auto& held = record.leaving ? cls->leaving : cls->orders;
  auto source = held.find(key->second.backend_id);
  assert(source != held.end());
  assert(&source->second != target);
  // Nothing can fail between taking the entry out and putting it in: `target`
  // exists and a node moves without an allocation.  The end is a hint, not the
  // place: it is where a key that moves down usually belongs (the medium below
  // holds what this one gave up before it), and a wrong hint only costs the
  // O(log n) of an insert without one.
  record.place = target->insert(target->end(), source->second.extract(record.place));
  if (source->second.empty()) held.erase(source);
}

void PoolRules::LeftLocked(PoolRuleRecord* record, uint32_t backend_id) {
  if (!record->leaving) return;
  // Back into the class's order on that medium, where its number puts it.
  Class& cls = ClassOfLocked(*record);
  auto source = cls.leaving.find(backend_id);
  assert(source != cls.leaving.end());
  UnmarkLocked(record->place->second->first);
  record->place = cls.orders[backend_id].insert(source->second.extract(record->place)).position;
  if (source->second.empty()) cls.leaving.erase(source);
  record->leaving = false;
  auto total = leaving_bytes_.find(backend_id);
  if (total == leaving_bytes_.end()) return;
  total->second -= std::min(total->second, record->bytes);
  if (total->second == 0) leaving_bytes_.erase(total);
}

void PoolRules::OnLeaving(PoolPlacedKey* key, bool leaving) {
  if (key->second.record == 0) return;
  PoolRuleRecord& record = RecordAt(key->second.record);
  if (!leaving) {
    LeftLocked(&record, key->second.backend_id);
  } else if (!record.leaving) {
    // Out of the class's order while it is on its way: ApplyWeights reads the orders.
    Class& cls = ClassOfLocked(record);
    const uint32_t backend_id = key->second.backend_id;
    auto source = cls.orders.find(backend_id);
    assert(source != cls.orders.end());
    PoolKeyOrder& target = cls.leaving[backend_id];
    record.place = target.insert(target.end(), source->second.extract(record.place));
    if (source->second.empty()) cls.orders.erase(source);
    record.leaving = true;
    leaving_bytes_[backend_id] += record.bytes;
    MarkLocked(key->first, backend_id, key->second.record);
  }
}

void PoolRules::MarkLocked(const std::string& key, uint32_t backend_id, uint32_t record) {
  // One mark to a key: a key marked without a class and given one while that demotion is
  // still queued keeps the mark it has.
  if (!mark_of_.try_emplace(key, backend_id, marks_made_ + 1).second) return;
  auto& sequence = marks_[backend_id];
  sequence.emplace_hint(sequence.end(), ++marks_made_, Mark{key, record});
}

void PoolRules::UnmarkLocked(const std::string& key) {
  const auto mark = mark_of_.find(key);
  if (mark == mark_of_.end()) return;
  if (const auto sequence = marks_.find(mark->second.first); sequence != marks_.end()) {
    sequence->second.erase(mark->second.second);
    if (sequence->second.empty()) marks_.erase(sequence);
  }
  mark_of_.erase(mark);
}

void PoolRules::OnPlainLeaving(const std::string& key, uint32_t backend_id, uint64_t bytes) {
  // Marked whatever its size: a key sent with none is still one that is leaving.
  const auto [it, added] = plain_leaving_.try_emplace(key, backend_id, bytes);
  if (!added) return;
  if (bytes != 0) leaving_bytes_[backend_id] += bytes;
  MarkLocked(key, backend_id, /*record=*/0);
}

void PoolRules::OnPlainLeft(const std::string& key) {
  if (plain_leaving_.empty()) return;
  const auto it = plain_leaving_.find(key);
  if (it == plain_leaving_.end()) return;
  auto total = leaving_bytes_.find(it->second.first);
  if (total != leaving_bytes_.end()) {
    total->second -= std::min(total->second, it->second.second);
    if (total->second == 0) leaving_bytes_.erase(total);
  }
  plain_leaving_.erase(it);
  UnmarkLocked(key);
}

bool PoolRules::IsLeaving(const std::string& key) const {
  std::lock_guard<std::mutex> lock(*lock_);
  return IsLeavingLocked(key);
}

bool PoolRules::IsLeavingLocked(const std::string& key) const {
  const auto it = keys_->find(key);
  if (it != keys_->end() && it->second.record != 0) return RecordAt(it->second.record).leaving;
  return plain_leaving_.count(key) != 0;
}

bool PoolRules::LeavingKeys(uint32_t backend_id, size_t most, LeavingCursor* from,
                            std::vector<std::pair<std::string, uint64_t>>* keys) {
  // Room for what one call can add, made before the lock is taken: the caller's vector
  // holds the whole walk so far, and moving it is not work for a hold of the lock.
  if (keys->capacity() - keys->size() < most) {
    keys->reserve(std::max(keys->size() + most, 2 * keys->capacity()));
  }
  std::lock_guard<std::mutex> lock(*lock_);
  if (!from->begun) {
    from->begun = true;
    from->end = marks_made_;
  }
  const auto sequence = marks_.find(backend_id);
  if (sequence == marks_.end()) return false;
  // Every mark looked at is a visit, as in ApplyWeights; no more than `most` in this hold.
  uint64_t looked = 0;
  auto at = sequence->second.upper_bound(from->after);
  for (; at != sequence->second.end() && at->first <= from->end && looked < most; ++at, ++looked) {
    const Mark& mark = at->second;
    uint64_t bytes = 0;
    if (mark.record != 0) {
      bytes = RecordAt(mark.record).bytes;
    } else if (const auto plain = plain_leaving_.find(mark.key); plain != plain_leaving_.end()) {
      bytes = plain->second.second;
    }
    keys->emplace_back(mark.key, bytes);
    from->after = at->first;
  }
  visits_ += looked;
  most_weighed_in_a_hold_ = std::max(most_weighed_in_a_hold_, looked);
  return at != sequence->second.end() && at->first <= from->end;
}

std::vector<bool> PoolRules::StillLeaving(uint32_t backend_id,
                                          const std::vector<std::string>& keys) {
  std::vector<bool> out(keys.size(), false);
  std::lock_guard<std::mutex> lock(*lock_);
  for (size_t i = 0; i < keys.size(); ++i) {
    const auto mark = mark_of_.find(keys[i]);
    out[i] = mark != mark_of_.end() && mark->second.first == backend_id;
  }
  visits_ += keys.size();
  most_weighed_in_a_hold_ = std::max<uint64_t>(most_weighed_in_a_hold_, keys.size());
  return out;
}

uint64_t PoolRules::LeavingBytes(uint32_t backend_id) const {
  std::lock_guard<std::mutex> lock(*lock_);
  const auto total = leaving_bytes_.find(backend_id);
  return total == leaving_bytes_.end() ? 0 : total->second;
}

void PoolRules::RelocateLocked(PoolPlacedKey* key, uint32_t backend_id, TierType tier,
                               uint64_t bytes) {
  PoolRuleRecord& record = RecordAt(key->second.record);
  Class& cls = ClassOfLocked(record);
  // It is where it was going, or the pool reads it elsewhere now: either way
  // it is not leaving the medium the node still names.
  LeftLocked(&record, key->second.backend_id);
  // Not a use: the key leaves the order of the medium it was on and joins the
  // other's where its last use puts it.
  if (key->second.backend_id != backend_id) RelinkLocked(&cls, key, &cls.orders[backend_id]);
  auto& from = cls.stats.live[TierTypeName(record.tier)];
  if (from.first > 0) --from.first;
  from.second -= std::min(from.second, record.bytes);
  record.tier = tier;
  if (bytes != 0) record.bytes = bytes;  // the target medium may round differently
  auto& to = cls.stats.live[TierTypeName(tier)];
  ++to.first;
  to.second += record.bytes;
}

std::map<std::tuple<std::string, uint32_t, uint32_t>, std::vector<std::string>>
PoolRules::OrdersForTest() const {
  std::lock_guard<std::mutex> lock(*lock_);
  std::map<std::tuple<std::string, uint32_t, uint32_t>, std::vector<std::string>> orders;
  for (const auto& pool : pools_) {
    for (const auto& [tag, cls] : pool.classes) {
      // Every key of the class on the medium by its last use, the ones that are leaving
      // among them where their numbers put them.
      std::map<uint32_t, PoolKeyOrder> all = cls.orders;
      for (const auto& [backend_id, order] : cls.leaving) {
        all[backend_id].insert(order.begin(), order.end());
      }
      for (const auto& [backend_id, order] : all) {
        auto& keys = orders[{pool.name, tag, backend_id}];
        for (const auto& [use, key] : order) keys.push_back(key->first);
      }
    }
  }
  return orders;
}

uint64_t PoolRules::OffersWeighedForTest() const {
  std::lock_guard<std::mutex> lock(*lock_);
  return offers_weighed_;
}

uint64_t PoolRules::MostWeighedInAHoldForTest() const {
  std::lock_guard<std::mutex> lock(*lock_);
  return most_weighed_in_a_hold_;
}

uint64_t PoolRules::VisitsForTest() const {
  std::lock_guard<std::mutex> lock(*lock_);
  return visits_;
}

uint64_t PoolRules::KeysWeighedForTest() const {
  std::lock_guard<std::mutex> lock(*lock_);
  return keys_weighed_;
}

const PoolRule& PoolRules::RuleOfLocked(const PoolRuleRecord& record) const {
  return pools_[record.pool].table.For(record.tag);
}

void PoolRules::RefreshFlagsLocked() {
  bool weighted = false;
  for (const auto& pool : pools_) {
    weighted = weighted || pool.table.fallback.weight != 1.0;
    for (const auto& [tag, rule] : pool.table.by_tag) weighted = weighted || rule.weight != 1.0;
  }
  weighted_.store(weighted, std::memory_order_relaxed);
}

bool PoolRules::SetTable(const std::string& pool, PoolRuleTable table, std::string* error) {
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
  std::lock_guard<std::mutex> lock(*lock_);
  Pool& target = pools_[PoolIndexLocked(pool)];
  table.version = target.table.version + 1;
  target.table = std::move(table);
  RefreshFlagsLocked();
  return true;
}

bool PoolRules::SetTableJson(const std::string& pool, std::string_view json, std::string* error) {
  PoolRuleTable table;
  if (!ParsePoolRuleTable(json, &table, error)) return false;
  return SetTable(pool, std::move(table), error);
}

bool PoolRules::LoadJson(std::string_view json, std::string* error) {
  Struct root;
  if (!ParseStruct(json, &root, error)) return false;
  auto pools = root.fields().find("pools");
  if (pools == root.fields().end() || pools->second.kind_case() != Value::kStructValue) {
    return Fail(error, "expected {\"pools\": {\"<pool>\": {...}}}");
  }
  // Parse everything before applying anything: a file is taken whole or not at all.
  std::vector<std::pair<std::string, PoolRuleTable>> parsed;
  for (const auto& [name, value] : pools->second.struct_value().fields()) {
    // Everything SetTable would refuse is refused here, before any table is applied.
    if (name.empty()) return Fail(error, "a pool needs a name");
    if (value.kind_case() != Value::kStructValue) {
      return Fail(error, "pools." + name + " must be an object");
    }
    PoolRuleTable table;
    std::string reason;
    if (!ParseTable(value.struct_value(), &table, &reason)) {
      return Fail(error, "pools." + name + ": " + reason);
    }
    parsed.emplace_back(name, std::move(table));
  }
  for (auto& [name, table] : parsed) {
    if (!SetTable(name, std::move(table), error)) return false;
    std::lock_guard<std::mutex> lock(*lock_);
    Pool& pool = pools_[PoolIndexLocked(name)];
    pool.at_start = pool.table;
  }
  return true;
}

bool PoolRules::LoadFile(const std::string& path, std::string* error) {
  std::ifstream in(path);
  if (!in) return Fail(error, "cannot read " + path);
  std::ostringstream text;
  text << in.rdbuf();
  return LoadJson(text.str(), error);
}

size_t PoolRules::Retag(const std::string& pool, const std::vector<std::string>& keys,
                        const std::vector<uint32_t>& tags, const std::vector<uint64_t>& labels) {
  if (pool.empty() || keys.empty()) return 0;
  if (tags.size() != keys.size() && tags.size() != 1) return 0;
  const bool labelled = labels.size() == keys.size();
  std::lock_guard<std::mutex> lock(*lock_);
  // Named only once a key joins it: a call that matches nothing leaves no pool.
  uint32_t pool_index = ClassId::kNoPool;
  size_t retagged = 0;
  for (size_t i = 0; i < keys.size(); ++i) {
    const uint32_t tag = tags.size() == 1 ? tags[0] : tags[i];
    auto it = keys_->find(keys[i]);
    // Not stored, or stored without a class: the class comes with the put.
    if (it == keys_->end() || it->second.record == 0) continue;
    PoolRuleRecord& record = RecordAt(it->second.record);
    ++retagged;
    if (labelled) record.label = labels[i];
    if (pool_index == ClassId::kNoPool) pool_index = PoolIndexLocked(pool);
    if (record.pool == pool_index && record.tag == tag) continue;
    // Change class in place: leave the old class's books, join the new one's
    // with the recency it already had.
    Class& old_class = ClassOfLocked(record);
    auto& live = old_class.stats.live[TierTypeName(record.tier)];
    if (live.first > 0) --live.first;
    live.second -= std::min(live.second, record.bytes);
    // The new class and its order are made first, if they are new.
    Class& new_class = pools_[pool_index].classes[tag];
    RelinkLocked(&old_class, &*it,
                 &(record.leaving ? new_class.leaving : new_class.orders)[it->second.backend_id]);
    record.pool = pool_index;
    record.tag = tag;
    auto& joined = new_class.stats.live[TierTypeName(record.tier)];
    ++joined.first;
    joined.second += record.bytes;
    ++new_class.stats.declared;
  }
  return retagged;
}

PoolRules::PutDecision PoolRules::OnPut(const std::string& pool, uint32_t tag, uint64_t bytes) {
  PutDecision decision;
  if (pool.empty()) return decision;
  decision.cls.pool = PoolIndexLocked(pool);
  decision.cls.tag = tag;
  Pool& owner = pools_[decision.cls.pool];
  const PoolRule& rule = owner.table.For(tag);
  ClassStats& stats = owner.classes[tag].stats;
  ++stats.declared;
  decision.admit = rule.admit;
  decision.entry_tier_only = !rule.demote;
  if (!rule.admit) {
    ++stats.declined;
    stats.declined_bytes += bytes;
  }
  return decision;
}

void PoolRules::OnStored(PoolPlacedKey* key, ClassId cls, uint32_t backend_id, TierType tier,
                         uint64_t bytes) {
  uint32_t& number = key->second.record;
  if (number != 0) {
    // A record of an earlier object of this name that the pool lost track of.
    UnstoreLocked(key, &ClassOfLocked(RecordAt(number)));
    if (!cls) {
      FreeRecordLocked(number);
      number = 0;
      return;
    }
  } else {
    if (!cls) return;
    number = NewRecordLocked();
  }
  PoolRuleRecord& record = RecordAt(number);
  record.pool = cls.pool;
  record.tag = cls.tag;
  record.label = cls.label;
  Class& stored_in = ClassOfLocked(record);
  const int64_t now = clock_();
  record.tier = tier;
  record.bytes = bytes;
  record.last_ns = record.born_ns = now;
  record.reads = 0;
  record.read_tier = TierType::UNKNOWN;
  if (!dropped_.empty()) {
    auto lost = dropped_.find(std::hash<std::string>{}(key->first));
    if (lost != dropped_.end()) {
      ++stored_in.stats.lost;
      ++stored_in.stats.lost_by_idle[Bucket(static_cast<double>(now - lost->second) / 1e9)];
      dropped_.erase(lost);
    }
  }
  PoolKeyOrder& order = stored_in.orders[backend_id];
  record.place = order.emplace_hint(order.end(), ++uses_, key);
  ++stored_in.stats.admitted;
  stored_in.stats.admitted_bytes += bytes;
  auto& live = stored_in.stats.live[TierTypeName(tier)];
  ++live.first;
  live.second += bytes;
}

uint32_t PoolRules::NewRecordLocked() {
  uint32_t number = 0;
  if (!free_records_.empty()) {
    number = free_records_.back();
    free_records_.pop_back();
  } else {
    // 32 bits: four billion keys with a class stored at once, far past what one node holds.
    number = next_record_++;
    if (number / kRecordsPerBlock == record_blocks_.size()) {
      record_blocks_.push_back(std::make_unique<PoolRuleRecord[]>(kRecordsPerBlock));
    }
  }
  RecordAt(number) = PoolRuleRecord{};  // nothing of the key that had it before
  records_.fetch_add(1, std::memory_order_relaxed);
  return number;
}

void PoolRules::FreeRecordLocked(uint32_t number) {
  free_records_.push_back(number);
  records_.fetch_sub(1, std::memory_order_relaxed);
}

void PoolRules::UnstoreLocked(PoolPlacedKey* key, Class* cls) {
  PoolRuleRecord& record = RecordAt(key->second.record);
  LeftLocked(&record, key->second.backend_id);
  auto& live = cls->stats.live[TierTypeName(record.tier)];
  if (live.first > 0) --live.first;
  live.second -= std::min(live.second, record.bytes);
  UnlinkLocked(cls, key);
}

void PoolRules::OnAccess(PoolPlacedKey* key, bool read, uint64_t bytes, TierType served) {
  if (key->second.record == 0) return;
  PoolRuleRecord& record = RecordAt(key->second.record);
  Class& cls = ClassOfLocked(record);
  const int64_t now = clock_();
  const double idle_s = static_cast<double>(now - record.last_ns) / 1e9;
  ++cls.stats.reuse_by_idle[Bucket(idle_s)];
  if (read) {
    ++cls.stats.reads;
    cls.stats.read_bytes += bytes;
    ++record.reads;
    // A promoting read counts where the key was; any other, where this read was served: the
    // record's tier may already be a move ahead of it.
    const TierType at = record.read_tier != TierType::UNKNOWN ? record.read_tier
                        : served != TierType::UNKNOWN         ? served
                                                              : record.tier;
    auto& by_tier = cls.stats.reads_by_tier[TierTypeName(at)];
    ++by_tier.first;
    by_tier.second += bytes;
    record.read_tier = TierType::UNKNOWN;
  } else {
    ++cls.stats.touches;
  }
  record.last_ns = now;
  // The same entry under a new number, on the end of the order it is in: no
  // allocation, and the entry goes on naming the key's node.
  auto& held = record.leaving ? cls.leaving : cls.orders;
  auto order = held.find(key->second.backend_id);
  assert(order != held.end());
  auto entry = order->second.extract(record.place);
  entry.key() = ++uses_;
  record.place = order->second.insert(order->second.end(), std::move(entry));
}

void PoolRules::OnMoved(PoolPlacedKey* key, uint32_t backend_id, TierType tier, TierType from,
                        bool promotion, uint64_t bytes, bool for_read) {
  if (key->second.record == 0) return;
  PoolRuleRecord& record = RecordAt(key->second.record);
  if (!promotion || !for_read) {
    record.read_tier = TierType::UNKNOWN;
  } else if (record.read_tier == TierType::UNKNOWN) {
    record.read_tier = from;
  }
  // A read that found the key on the target first has repointed it already
  // (OnRepointed); the move is counted all the same.
  RelocateLocked(key, backend_id, tier, bytes);
  ClassStats& stats = ClassOfLocked(record).stats;
  if (promotion) {
    ++stats.promoted;
    stats.promoted_bytes += bytes;
  } else {
    ++stats.demoted;
    stats.demoted_bytes += bytes;
  }
}

void PoolRules::OnRepointed(PoolPlacedKey* key, uint32_t backend_id, TierType tier,
                            uint64_t bytes) {
  if (key->second.record == 0 || key->second.backend_id == backend_id) return;
  RelocateLocked(key, backend_id, tier, bytes);
}

void PoolRules::OnDropped(PoolPlacedKey* key) {
  if (key->second.record == 0) return;
  const PoolRuleRecord& record = RecordAt(key->second.record);
  Class& cls = ClassOfLocked(record);
  ++cls.stats.dropped;
  cls.stats.dropped_bytes += record.bytes;
  if (record.reads == 0) ++cls.stats.dropped_unread;
  cls.stats.residency_s += static_cast<double>(clock_() - record.born_ns) / 1e9;
  // shortcut: a key the caller evicted itself is remembered like one the pool
  // dropped; tell the two apart here if callers start deleting keys they reuse.
  const uint64_t hash = std::hash<std::string>{}(key->first);
  dropped_[hash] = record.last_ns;
  dropped_fifo_.emplace_back(hash, record.last_ns);
  while (dropped_fifo_.size() > kMaxDropped) {
    auto oldest = dropped_.find(dropped_fifo_.front().first);
    if (oldest != dropped_.end() && oldest->second == dropped_fifo_.front().second) {
      dropped_.erase(oldest);
    }
    dropped_fifo_.pop_front();
  }
  UnstoreLocked(key, &cls);
  FreeRecordLocked(key->second.record);
  key->second.record = 0;
}

void PoolRules::OnRefused(ClassId cls, uint64_t bytes) {
  if (!cls) return;
  ClassStats& stats = pools_[cls.pool].classes[cls.tag].stats;
  ++stats.refused;
  stats.refused_bytes += bytes;
}

bool PoolRules::ShouldDemote(const PoolPlacedKey& key) const {
  const PoolRuleRecord* record = RecordOf(key);
  if (record == nullptr) return true;
  const PoolRule& rule = RuleOfLocked(*record);
  if (!rule.demote) return false;
  if (rule.retain_s == 0) return true;
  const double idle_s = static_cast<double>(clock_() - record->last_ns) / 1e9;
  return idle_s < static_cast<double>(rule.retain_s);
}

PoolRulePromote PoolRules::Promote(const PoolPlacedKey& key) const {
  const PoolRuleRecord* record = RecordOf(key);
  return record == nullptr ? PoolRulePromote::kTier : RuleOfLocked(*record).promote;
}

double PoolRules::Weight(const PoolPlacedKey& key) const {
  const PoolRuleRecord* record = RecordOf(key);
  return record == nullptr ? 1.0 : RuleOfLocked(*record).weight;
}

void PoolRules::ApplyWeights(uint32_t backend_id, bool complete, std::vector<EvictionOffer>* offers,
                             uint64_t need_bytes, uint64_t medium_keys,
                             const std::function<bool(const std::string&)>* can_leave,
                             WeighCursor* resume) {
  if (offers == nullptr || offers->empty()) return;
  for (const auto& offer : *offers) {
    if (offer.idle_ms < 0) return;  // this medium keeps no idle times: its order stands
  }
  // Every record this looks at is a visit: an offer of the window, a class, a key of a
  // class's order.  kWeighedKeysPerHold of them to a hold of the pool's lock; then the lock
  // is let go and taken again, and nothing below keeps an iterator across that: a class
  // is found again by its pool and tag, and its next key by the number of the one before.
  std::unique_lock<std::mutex> lock(*lock_);
  uint64_t visits = 0;
  const auto visit = [&] {
    ++visits_;
    if (++visits < kWeighedKeysPerHold) return;
    most_weighed_in_a_hold_ = std::max(most_weighed_in_a_hold_, visits);
    visits = 0;
    lock.unlock();
    lock.lock();
  };
  // Every class once, whatever is added or goes while the lock is free in between.
  const auto each_class = [&](const auto& fn) {
    size_t pool = 0;
    uint32_t after = 0;
    bool started = false;
    while (pool < pools_.size()) {
      auto& classes = pools_[pool].classes;
      auto at = started ? classes.upper_bound(after) : classes.begin();
      if (at == classes.end()) {
        ++pool;
        started = false;
        visit();  // a pool with no class left is a record looked at too
        continue;
      }
      after = at->first;
      started = true;
      fn(pool, at->first, at->second);
      visit();
    }
  };
  // Everything the medium did not offer is at most this idle, so a key outside
  // the window that ages no faster than `slowest_outside` cannot outrank a
  // candidate scoring above the cut.  (The classes that age faster than 1 are
  // collected from their own orders below.)  A key of no class ages at 1; with
  // every key of the medium of a class, the heaviest of the classes that age at
  // 1 or slower and hold keys there.  A table that slows every key alike then
  // keeps every offer: scored against 1, a window of keys of one age kept none
  // of them and doubled until it held the keys half as idle, half the medium.
  double slowest_outside = 1.0;
  if (!complete && medium_keys != UINT64_MAX) {
    uint64_t classed = 0;
    double heaviest = 0.0;
    each_class([&](size_t pool, uint32_t tag, const Class& cls) {
      uint64_t here = 0;
      if (const auto order = cls.orders.find(backend_id); order != cls.orders.end()) {
        here += order->second.size();
      }
      if (const auto order = cls.leaving.find(backend_id); order != cls.leaving.end()) {
        here += order->second.size();
      }
      if (here == 0) return;
      classed += here;
      const double weight = pools_[pool].table.For(tag).weight;
      if (weight <= 1.0) heaviest = std::max(heaviest, weight);
    });
    if (classed >= medium_keys && heaviest > 0.0) slowest_outside = heaviest;
  }
  const double cut = complete ? 0.0 : static_cast<double>(offers->back().idle_ms) * slowest_outside;
  const size_t limit = std::max<size_t>(offers->size(), 64);
  std::vector<std::pair<double, EvictionOffer>> scored;
  scored.reserve(offers->size() + limit);
  // Keys of fast-ageing classes that a complete window offered itself.
  std::unordered_set<std::string> offered_fast;
  const int64_t now = clock_();
  // The window's offers.  A key that changes between two holds is one the pass's own
  // evict call settles, as it does for what changes after this returns.
  offers_weighed_ += offers->size();
  for (auto& offer : *offers) {
    auto it = keys_->find(offer.key);
    const bool classed = it != keys_->end() && it->second.record != 0;
    const double weight = it == keys_->end() ? 1.0 : Weight(*it);
    const bool here = it != keys_->end() && it->second.backend_id == backend_id;
    // On its way out of this medium already, and counted as such: a key of a class by
    // its record, a key of no class by the pool's word (OnPlainLeaving).
    const bool leaving = classed ? here && RecordAt(it->second.record).leaving
                                 : !plain_leaving_.empty() && plain_leaving_.count(offer.key) != 0;
    // Fast-ageing classes are collected from their own orders below.  An order
    // holds the keys the pool reads from this medium; a copy this medium holds of
    // a key read from another one (left by a promotion by copy, or waiting to be
    // freed) is in no order here, so its offer stays, scored with the weight.
    // Not so where the medium offered all it has: its offers are every key that
    // can leave, and they leave the leased ones out, which a class's order does
    // not.  Taken from the orders alone, a class whose coldest keys are leased
    // handed the pass only keys it could not evict.  Its offers stay, and the
    // orders do not add them a second time.
    const bool from_order = !leaving && weight > 1.0 && here && !complete;
    double idle_ms = static_cast<double>(offer.idle_ms);
    if (!leaving && weight > 1.0 && here && complete) {
      offered_fast.insert(offer.key);
      // The medium's idle time starts again when a key arrives by a move; a
      // class's order goes by the key's own last use, which a move keeps.  The
      // offer says the key can leave; how idle it is, its record says, as for
      // the keys the orders add below and for a window that is not complete:
      // the same number, scored before it is cut to whole milliseconds.
      idle_ms = static_cast<double>(now - RecordAt(it->second.record).last_ns) / 1e6;
      offer.idle_ms = static_cast<int64_t>(idle_ms);
    }
    const double score = idle_ms * weight;
    if (!leaving && !from_order && score >= cut) scored.emplace_back(score, std::move(offer));
    visit();
  }
  // The fast-ageing classes' keys on this medium, the highest scores first
  // whatever class they are of.  A class's order is coldest first, so its
  // next key is its best: the best of the classes' next keys is taken until
  // `limit` are.  (So many of EACH class would take as many keys of a small
  // class as of a large one, and the large one, however heavy its weight,
  // would be the one that stays.)  The keys that are leaving are in no order.
  struct Next {
    double score;
    double idle_ms;
    size_t pool;
    uint32_t tag;
    uint64_t use;  // the key's number in its class's order
    double weight;
    std::string key;
    uint64_t bytes;
  };
  const auto worse = [](const Next& a, const Next& b) { return a.score < b.score; };
  std::vector<Next> heads;  // a heap, the highest score on top
  // The class's coldest key on this medium, or the next one after number `*after`.
  const auto look = [&](size_t pool, uint32_t tag, double weight, const uint64_t* after) {
    const auto cls = pools_[pool].classes.find(tag);
    if (cls == pools_[pool].classes.end()) return;
    const auto order = cls->second.orders.find(backend_id);
    if (order == cls->second.orders.end()) return;
    // From where this pass left off in the class's order, where it has been there: the
    // keys before that were handed or passed over by an earlier call of the pass.
    const uint64_t* from = after;
    if (resume != nullptr) {
      const auto left_at = resume->find({pool, tag});
      if (left_at != resume->end() && (from == nullptr || *from < left_at->second)) {
        from = &left_at->second;
      }
    }
    const auto at = from == nullptr ? order->second.begin() : order->second.upper_bound(*from);
    if (at == order->second.end()) return;
    ++keys_weighed_;
    const PoolRuleRecord& record = RecordAt(at->second->second.record);
    const double idle_ms = static_cast<double>(now - record.last_ns) / 1e6;
    const double score = idle_ms * weight;
    if (score < cut) return;  // coldest first: the rest of the class scores lower still
    heads.push_back(
        {score, idle_ms, pool, tag, at->first, weight, at->second->first, record.bytes});
    std::push_heap(heads.begin(), heads.end(), worse);
  };
  each_class([&](size_t pool, uint32_t tag, const Class&) {
    const double weight = pools_[pool].table.For(tag).weight;
    if (weight > 1.0) look(pool, tag, weight, nullptr);
  });
  const size_t of_window = scored.size();
  uint64_t taken_bytes = 0;
  // A key the medium would not offer now (a lookup has leased it) is passed over and not
  // counted as handed: evicted it frees nothing, and demoted it is copied below and stays.
  // At most kWeighedKeysPerHold keys are HANDED in one call: the pass asks again for the
  // rest.  The keys passed over are not counted against that: a call that stopped after so
  // many of them, with one key taken, was asked again and walked the same leased keys for
  // every key it handed.  They are looked at in bounded holds like every other record
  // (visit), so the lock is no longer held for them; a call costs what is passed over once.
  size_t taken = 0;
  while (taken < kWeighedKeysPerHold && (taken < limit || taken_bytes < need_bytes) &&
         !heads.empty()) {
    std::pop_heap(heads.begin(), heads.end(), worse);
    Next best = std::move(heads.back());
    heads.pop_back();
    look(best.pool, best.tag, best.weight, &best.use);
    visit();
    if (resume != nullptr) (*resume)[{best.pool, best.tag}] = best.use;  // looked at: done
    if (offered_fast.count(best.key) != 0) continue;  // scored with the window already
    if (can_leave != nullptr && !(*can_leave)(best.key)) continue;
    ++taken;
    taken_bytes += best.bytes;
    scored.emplace_back(best.score, EvictionOffer{std::move(best.key), best.bytes,
                                                  static_cast<int64_t>(best.idle_ms)});
  }
  // The pass uses the whole of what it is handed.  A key of the window that
  // scores below a fast-ageing key left for the next fetch waits for it: it
  // is not handed now.  Not so where the medium offered all it has: there
  // nothing wider can be asked for, and the keys left behind may be ones a
  // lookup has leased, which must not keep the others from leaving.
  const bool held_back = !complete && !heads.empty();
  const double left = held_back ? heads.front().score : 0.0;  // the best of what was not taken
  most_weighed_in_a_hold_ = std::max(most_weighed_in_a_hold_, visits);
  lock.unlock();
  // The lock is free: what was collected is this call's own.
  if (held_back) {
    scored.erase(std::remove_if(scored.begin(), scored.begin() + of_window,
                                [left](const auto& entry) { return entry.first < left; }),
                 scored.begin() + of_window);
  }
  // Sorted with the lock released: what was collected is this call's own.
  std::stable_sort(scored.begin(), scored.end(),
                   [](const auto& a, const auto& b) { return a.first > b.first; });
  offers->clear();
  offers->reserve(scored.size());
  for (auto& entry : scored) offers->push_back(std::move(entry.second));
}

void PoolRules::ClearKeys() {
  // Every record is free again; the blocks stay for the keys to come.
  free_records_.clear();
  next_record_ = 1;
  records_.store(0, std::memory_order_relaxed);
  dropped_.clear();
  dropped_fifo_.clear();
  leaving_bytes_.clear();
  plain_leaving_.clear();
  marks_.clear();
  mark_of_.clear();
  for (auto& pool : pools_) {
    for (auto& [tag, cls] : pool.classes) {
      cls.orders.clear();
      cls.leaving.clear();
      cls.stats.live.clear();
    }
  }
}

void PoolRules::ListObjects(uint64_t cursor, uint64_t epoch, size_t max_objects, int64_t slice_ns,
                            PoolObjectPage* page) const {
  slice_ns = std::clamp(slice_ns, kMinListSliceNs, kMaxListSliceNs);
  const auto saturate = [](int64_t value, uint64_t top) {
    return value <= 0 ? uint64_t{0} : std::min<uint64_t>(static_cast<uint64_t>(value), top);
  };
  // A slice's records are gathered here and appended to the page after the
  // lock is released: nothing is allocated while it is held.
  std::array<PoolObjectRecord, kMaxListSliceObjects> batch;
  size_t listed = 0;
  std::unique_lock<std::mutex> lock(*lock_);
  const auto held_from = std::chrono::steady_clock::now();
  const auto held_ns = [held_from] {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                                held_from)
        .count();
  };
  const uint64_t buckets = keys_->bucket_count();
  if (epoch != buckets || cursor > buckets) {
    // A rehash moved every key to another bucket: what was listed so far may
    // miss keys and hold others twice.
    if (epoch != 0) {
      page->restarted = true;
      page->records.clear();
    }
    cursor = 0;
  }
  page->epoch = buckets;
  // A record names its pool in one byte.  Pools past the 255th are listed as pool 255,
  // which this list does not name: their objects read as "another pool", not as a
  // wrong one.
  const size_t named = std::min<size_t>(pools_.size(), kUnnamedListPool);
  if (page->pools.size() != named) {
    page->pools.clear();
    for (size_t i = 0; i < named; ++i) page->pools.push_back(pools_[i].name);
  }
  page->now_unix_s =
      std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
  const int64_t now = clock_();
  // 0 asks for the default, as the standalone server takes it: a slice's worth.
  if (max_objects == 0) max_objects = batch.size();
  max_objects = std::min(max_objects, batch.size());
  while (cursor < buckets && listed < max_objects) {
    // A bucket is taken whole (the cursor counts buckets), so room is left for one.
    // shortcut: of a bucket of more than kListBucketRoom keys the rest is not listed;
    // read the bucket's size first if a key table ever hashes that badly.
    if (listed + kListBucketRoom > batch.size()) break;
    for (auto it = keys_->cbegin(cursor); it != keys_->cend(cursor); ++it) {
      if (it->second.record == 0) continue;  // stored without a class: not an object of one
      const PoolRuleRecord& record = RecordAt(it->second.record);
      if (listed == batch.size()) break;
      PoolObjectRecord& out = batch[listed];
      out.label = record.label;
      out.bytes = record.bytes;
      out.tag = record.tag;
      out.idle_ms = static_cast<uint32_t>(saturate((now - record.last_ns) / 1'000'000, UINT32_MAX));
      out.age_ms = static_cast<uint32_t>(saturate((now - record.born_ns) / 1'000'000, UINT32_MAX));
      out.reads = static_cast<uint16_t>(std::min<uint32_t>(record.reads, UINT16_MAX));
      out.pool = static_cast<uint8_t>(std::min<uint32_t>(record.pool, kUnnamedListPool));
      out.tier = static_cast<uint8_t>(record.tier);
      ++listed;
    }
    ++cursor;
    // The clock is read every 8 buckets: about as many keys, well under a slice.
    if ((cursor & 7) == 0 && held_ns() >= slice_ns) break;
  }
  page->cursor = cursor;
  page->done = cursor >= buckets;
  ++page->slices;
  page->max_hold_ns = std::max<uint64_t>(page->max_hold_ns, static_cast<uint64_t>(held_ns()));
  lock.unlock();
  page->records.append(reinterpret_cast<const char*>(batch.data()),
                       listed * sizeof(PoolObjectRecord));
}

std::string PoolRules::StateJson(const std::vector<EvictionWatermarks>& eviction) const {
  // Copied under the lock and written out after it: every put and get decision
  // waits on this mutex, and building the JSON takes far longer than the copy.
  struct PoolCopy {
    std::string name;
    PoolRuleTable table;
    PoolRuleTable at_start;
    std::vector<std::pair<uint32_t, ClassStats>> classes;
  };
  std::vector<PoolCopy> pools;
  double now_unix_s = 0;
  {
    std::lock_guard<std::mutex> lock(*lock_);
    now_unix_s =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    pools.reserve(pools_.size());
    for (const auto& pool : pools_) {
      pools.push_back({pool.name, pool.table, pool.at_start, {}});
      pools.back().classes.reserve(pool.classes.size());
      for (const auto& [tag, cls] : pool.classes) pools.back().classes.emplace_back(tag, cls.stats);
    }
  }
  Struct root;
  auto& top = *root.mutable_fields();
  // When this document was made, on the clock started_unix_s is on.
  top["now_unix_s"].set_number_value(now_unix_s);
  auto* watermarks = top["eviction_watermarks"].mutable_struct_value();
  for (const auto& entry : eviction) {
    auto& fields =
        *(*watermarks->mutable_fields())[entry.backend].mutable_struct_value()->mutable_fields();
    fields["tier"].set_string_value(TierTypeName(entry.tier));
    fields["high"].set_number_value(entry.high);
    fields["low"].set_number_value(entry.low);
    fields["version"].set_number_value(static_cast<double>(entry.version));
    auto& at_start = *fields["at_start"].mutable_struct_value()->mutable_fields();
    at_start["high"].set_number_value(entry.high_at_start);
    at_start["low"].set_number_value(entry.low_at_start);
  }
  auto* edges = top["idle_bucket_upper_s"].mutable_list_value();
  for (size_t bucket = 0; bucket + 1 < kAgeBuckets; ++bucket) {
    edges->add_values()->set_number_value(static_cast<double>(uint64_t{1} << bucket));
  }
  top["started_unix_s"].set_number_value(static_cast<double>(started_unix_s_));
  auto* pools_json = top["pools"].mutable_struct_value();
  for (const auto& pool : pools) {
    auto& entry =
        *(*pools_json->mutable_fields())[pool.name].mutable_struct_value()->mutable_fields();
    TableToStruct(pool.table, entry["table"].mutable_struct_value());
    TableToStruct(pool.at_start, entry["table_at_start"].mutable_struct_value());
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
  return StructJson(root);
}

}  // namespace mori::umbp
