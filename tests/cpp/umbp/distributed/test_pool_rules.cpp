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
#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "umbp/distributed/pool/pool_rules.h"

namespace mori::umbp {
namespace {

constexpr int64_t kSecond = 1000000000;

// Reads one number out of PoolRules::StateJson() by path, e.g.
// {"pools", "state", "classes", "7", "declined"}.  -1 when the path is absent.
double StateNumber(const std::string& json, const std::vector<std::string>& path) {
  google::protobuf::Struct root;
  if (!google::protobuf::util::JsonStringToMessage(json, &root).ok()) return -1;
  const google::protobuf::Struct* node = &root;
  for (size_t i = 0; i < path.size(); ++i) {
    auto it = node->fields().find(path[i]);
    if (it == node->fields().end()) return -1;
    if (i + 1 == path.size()) {
      return it->second.kind_case() == google::protobuf::Value::kNumberValue
                 ? it->second.number_value()
                 : -1;
    }
    if (it->second.kind_case() != google::protobuf::Value::kStructValue) return -1;
    node = &it->second.struct_value();
  }
  return -1;
}

double ClassNumber(const std::string& json, const std::string& pool, const std::string& tag,
                   const std::vector<std::string>& field) {
  std::vector<std::string> path = {"pools", pool, "classes", tag};
  path.insert(path.end(), field.begin(), field.end());
  return StateNumber(json, path);
}

std::vector<PoolObjectRecord> Records(const PoolObjectPage& page) {
  std::vector<PoolObjectRecord> out(page.records.size() / sizeof(PoolObjectRecord));
  if (!out.empty()) std::memcpy(out.data(), page.records.data(), out.size() * sizeof(out[0]));
  return out;
}

// A whole listing, `step` objects a call; *calls counts them.
std::vector<PoolObjectRecord> ListAll(const PoolRules& rules, size_t step, PoolObjectPage* page,
                                      size_t* calls = nullptr, int64_t slice_ns = 1000000) {
  *page = PoolObjectPage{};
  for (size_t call = 0; call < 10000000 && !page->done; ++call) {
    rules.ListObjects(page->cursor, page->epoch, step, slice_ns, page);
    if (calls != nullptr) *calls = call + 1;
  }
  return Records(*page);
}

std::vector<std::string> Keys(const std::vector<EvictionOffer>& offers) {
  std::vector<std::string> keys;
  for (const auto& offer : offers) keys.push_back(offer.key);
  return keys;
}

// A PoolRules on a clock the test moves by hand, with the part of the pool it
// works beside: the key table and its lock.  Each method does what PeerPool
// does around its call to the rules: it holds the lock, finds the key's entry,
// tells the rules, and then makes the change to the table that is its own.
struct Fixture {
  Fixture() : rules(&lock, &keys) {
    rules.SetClockForTest([this] { return now; });
  }
  PoolRules::PutDecision Put(const std::string& pool, uint32_t tag, uint64_t bytes) {
    std::lock_guard<std::mutex> hold(lock);
    return rules.OnPut(pool, tag, bytes);
  }
  void Refuse(PoolRules::ClassId cls, uint64_t bytes) {
    std::lock_guard<std::mutex> hold(lock);
    rules.OnRefused(cls, bytes);
  }
  // A put that names its class, as PeerPool runs it: decide, then store.
  void Store(const std::string& pool, const std::string& key, uint32_t tag, uint32_t backend = 0,
             TierType tier = TierType::DRAM, uint64_t bytes = 100) {
    StoreLabelled(pool, key, tag, /*label=*/0, backend, tier, bytes);
  }
  // The same with the caller's name for the object, which rides in the put's class.
  void StoreLabelled(const std::string& pool, const std::string& key, uint32_t tag, uint64_t label,
                     uint32_t backend = 0, TierType tier = TierType::DRAM, uint64_t bytes = 100) {
    std::lock_guard<std::mutex> hold(lock);
    auto decision = rules.OnPut(pool, tag, bytes);
    ASSERT_TRUE(decision.admit);
    decision.cls.label = label;
    CommitLocked(key, decision.cls, backend, tier, bytes);
  }
  // A put that named no class.
  void StorePlain(const std::string& key, uint32_t backend = 0, TierType tier = TierType::DRAM,
                  uint64_t bytes = 10) {
    std::lock_guard<std::mutex> hold(lock);
    CommitLocked(key, PoolRules::ClassId{}, backend, tier, bytes);
  }
  void Access(const std::string& key, bool read, uint64_t bytes = 0,
              TierType served = TierType::UNKNOWN) {
    std::lock_guard<std::mutex> hold(lock);
    auto placed = keys.find(key);
    if (placed != keys.end()) rules.OnAccess(&*placed, read, bytes, served);
  }
  // A transition moved the key to another medium.
  void Move(const std::string& key, uint32_t backend, TierType tier, bool promotion, uint64_t bytes,
            bool for_read = true) {
    std::lock_guard<std::mutex> hold(lock);
    auto placed = keys.find(key);
    if (placed == keys.end()) return;
    const PoolRuleRecord* record = rules.RecordOf(*placed);
    const TierType from = record == nullptr ? TierType::UNKNOWN : record->tier;
    rules.OnMoved(&*placed, backend, tier, from, promotion, bytes, for_read);
    placed->second.backend_id = backend;
  }
  // The pool reads the key from another of its copies from now on.
  void Repoint(const std::string& key, uint32_t backend, TierType tier) {
    std::lock_guard<std::mutex> hold(lock);
    auto placed = keys.find(key);
    if (placed == keys.end()) return;
    rules.OnRepointed(&*placed, backend, tier);
    placed->second.backend_id = backend;
  }
  void Drop(const std::string& key) {
    std::lock_guard<std::mutex> hold(lock);
    auto placed = keys.find(key);
    if (placed == keys.end()) return;
    rules.OnDropped(&*placed);
    keys.erase(placed);
  }
  // A demotion of the key was queued (leaving), or is over without having moved it.
  void Leaving(const std::string& key, bool leaving) {
    std::lock_guard<std::mutex> hold(lock);
    auto placed = keys.find(key);
    if (placed != keys.end()) rules.OnLeaving(&*placed, leaving);
  }
  void Clear() {
    std::lock_guard<std::mutex> hold(lock);
    rules.ClearKeys();
    keys.clear();
  }
  bool ShouldDemote(const std::string& key) {
    std::lock_guard<std::mutex> hold(lock);
    auto placed = keys.find(key);
    return placed == keys.end() || rules.ShouldDemote(*placed);
  }
  PoolRulePromote Promote(const std::string& key) {
    std::lock_guard<std::mutex> hold(lock);
    auto placed = keys.find(key);
    return placed == keys.end() ? PoolRulePromote::kTier : rules.Promote(*placed);
  }
  double Weight(const std::string& key) {
    std::lock_guard<std::mutex> hold(lock);
    auto placed = keys.find(key);
    return placed == keys.end() ? 1.0 : rules.Weight(*placed);
  }
  // Keys in the table that carry a class record.
  size_t Classed() {
    std::lock_guard<std::mutex> hold(lock);
    size_t classed = 0;
    for (const auto& placed : keys) classed += placed.second.record != 0;
    return classed;
  }

  int64_t now = 1000 * kSecond;
  std::mutex lock;
  PoolPlacements keys;
  PoolRules rules;

 private:
  void CommitLocked(const std::string& key, PoolRules::ClassId cls, uint32_t backend, TierType tier,
                    uint64_t bytes) {
    PoolPlacedKey& placed = *keys.try_emplace(key).first;
    if (cls || placed.second.record != 0) rules.OnStored(&placed, cls, backend, tier, bytes);
    placed.second.backend_id = backend;
  }
};

TEST(PoolRuleTable, RulesInheritWhatTheyOmitFromTheDefault) {
  PoolRuleTable table;
  std::string error;
  ASSERT_TRUE(ParsePoolRuleTable(
      R"({"policy": "hand", "default": {"weight": 2, "promote": "never"},
          "rules": {"3": {"demote": false}, "7": {"admit": false, "weight": 8, "retain_s": 60}}})",
      &table, &error))
      << error;
  EXPECT_EQ(table.policy, "hand");
  EXPECT_DOUBLE_EQ(table.For(3).weight, 2.0);
  EXPECT_FALSE(table.For(3).demote);
  EXPECT_EQ(table.For(3).promote, PoolRulePromote::kNever);
  EXPECT_FALSE(table.For(7).admit);
  EXPECT_DOUBLE_EQ(table.For(7).weight, 8.0);
  EXPECT_EQ(table.For(7).retain_s, 60u);
  EXPECT_TRUE(table.For(99).admit) << "a tag without a rule takes the default";
  EXPECT_DOUBLE_EQ(table.For(99).weight, 2.0);
}

TEST(PoolRuleTable, MalformedTablesAreRejectedWithTheReason) {
  PoolRuleTable table;
  std::string error;
  EXPECT_FALSE(ParsePoolRuleTable("{", &table, &error));
  EXPECT_FALSE(ParsePoolRuleTable(R"({"rules": {"x": {}}})", &table, &error));
  EXPECT_NE(error.find("not a tag number"), std::string::npos) << error;
  // A tag has one spelling: with "5" and "05" both taken, two members of one object would
  // name one tag, and which of them won would depend on the order a JSON object has not.
  for (const char* spelling : {"05", "+5", " 5", "5 ", "-0", "4294967296", "12345678901", ""}) {
    error.clear();
    EXPECT_FALSE(ParsePoolRuleTable(
        std::string(R"({"rules": {")") + spelling + R"(": {"admit": false}}})", &table, &error))
        << '"' << spelling << '"';
    EXPECT_NE(error.find("not a tag number"), std::string::npos) << error;
  }
  ASSERT_TRUE(ParsePoolRuleTable(
      R"({"rules": {"0": {"admit": false}, "4294967295": {"weight": 2}}})", &table, &error))
      << error;
  EXPECT_FALSE(table.For(0).admit);
  EXPECT_DOUBLE_EQ(table.For(4294967295u).weight, 2.0);
  EXPECT_FALSE(ParsePoolRuleTable(R"({"default": {"weight": 0}})", &table, &error));
  EXPECT_NE(error.find("weight"), std::string::npos) << error;
  EXPECT_FALSE(ParsePoolRuleTable(R"({"default": {"promote": "sometimes"}})", &table, &error));
  EXPECT_FALSE(ParsePoolRuleTable(R"({"default": {"admitt": true}})", &table, &error));
  EXPECT_NE(error.find("unknown field"), std::string::npos) << error;
  EXPECT_FALSE(ParsePoolRuleTable(R"({"tables": {}})", &table, &error));
}

// Review of 2026-12-17, finding 4. retain_s is whole seconds, and 0 means "no limit": half a
// second must not be taken for it.
TEST(PoolRuleTableReview1217, F4AFractionOfASecondIsNotReadAsNoLimit) {
  for (const char* value : {"0.5", "0.999", "1.5", "59.9"}) {
    PoolRuleTable table;
    std::string error;
    const bool taken = ParsePoolRuleTable(
        std::string(R"({"rules": {"7": {"retain_s": )") + value + "}}}", &table, &error);
    std::cout << "[F4] retain_s " << value << ": "
              << (taken ? "accepted, read as " + std::to_string(table.For(7).retain_s)
                        : "refused (" + error + ")")
              << std::endl;
    if (taken) {
      EXPECT_GE(static_cast<double>(table.For(7).retain_s), std::stod(value))
          << "retain_s " << value << " was cut down to " << table.For(7).retain_s;
    }
  }
}

TEST(PoolRuleTable, PrintsEveryFieldOfEveryRule) {
  PoolRuleTable table;
  table.policy = "t";
  table.fallback.weight = 0.5;
  table.by_tag[4] = PoolRule{false, 3.0, false, 30, PoolRulePromote::kOnRead};
  PoolRuleTable parsed;
  std::string error;
  // The printed form carries the version PoolRules assigned; a table to load does not.
  EXPECT_FALSE(ParsePoolRuleTable(PoolRuleTableJson(table), &parsed, &error));
  EXPECT_NE(error.find("version"), std::string::npos) << error;
  const std::string json = PoolRuleTableJson(table);
  EXPECT_EQ(StateNumber(json, {"rules", "4", "weight"}), 3) << json;
  EXPECT_EQ(StateNumber(json, {"rules", "4", "retain_s"}), 30) << json;
  EXPECT_EQ(StateNumber(json, {"default", "weight"}), 0.5) << json;
}

TEST(PoolRules, UnclassifiedKeysAreUntouchedByAnyTable) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson(
      "state", R"({"default": {"weight": 9, "demote": false, "promote": "never"}})"));
  // Stored by a put that named no class.
  f.StorePlain("plain");
  EXPECT_TRUE(f.ShouldDemote("plain"));
  EXPECT_EQ(f.Promote("plain"), PoolRulePromote::kTier);
  EXPECT_DOUBLE_EQ(f.Weight("plain"), 1.0);
  EXPECT_EQ(f.rules.Retag("state", {"plain"}, {1}), 0u) << "its class would have come with the put";
  EXPECT_DOUBLE_EQ(f.Weight("plain"), 1.0);
}

// The pool has an entry for every stored key; only a key whose put named a class has a record
// in it.  The others are not in any order, are not listed, and their drops count for no class.
TEST(PoolRules, AKeyStoredWithoutAClassHasNoRecord) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("kv", R"({"rules": {"1": {"weight": 10}}})"));
  for (int i = 0; i < 100; ++i) f.StorePlain("plain" + std::to_string(i), 3);
  EXPECT_FALSE(f.rules.HasRecords()) << "a table in force, and no key with a class";
  f.StoreLabelled("kv", "classed", 1, 0xC1, 3);
  EXPECT_TRUE(f.rules.HasRecords());
  EXPECT_EQ(f.keys.size(), 101u);
  EXPECT_EQ(f.Classed(), 1u);
  const auto orders = f.rules.OrdersForTest();
  ASSERT_EQ(orders.size(), 1u);
  EXPECT_EQ(orders.at(std::make_tuple("kv", 1u, 3u)), (std::vector<std::string>{"classed"}));
  PoolObjectPage page;
  const auto listed = ListAll(f.rules, 1000, &page);
  ASSERT_EQ(listed.size(), 1u);
  EXPECT_EQ(listed.front().label, 0xC1u);
  // A read, a move and a drop of a key without a class leave the counters as they are.
  f.Access("plain0", /*read=*/true, 10);
  f.Move("plain1", 4, TierType::SSD, /*promotion=*/false, 10);
  f.Drop("plain2");
  const std::string state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "kv", "1", {"reads"}), 0) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "1", {"demoted"}), 0) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "1", {"dropped"}), 0) << state;
  // A class that comes later, with a put of the same name, gets its record then.
  f.Store("kv", "plain3", 1, 3);
  EXPECT_EQ(f.Classed(), 2u);
  // A record goes with its key: by a drop, by a put of the name without a class, by a clear.
  f.Drop("classed");
  f.StorePlain("plain3", 3);
  EXPECT_EQ(f.Classed(), 0u);
  EXPECT_FALSE(f.rules.HasRecords());
  f.Store("kv", "again", 1, 3);
  EXPECT_TRUE(f.rules.HasRecords());
  f.Clear();
  EXPECT_FALSE(f.rules.HasRecords());
  EXPECT_TRUE(f.rules.OrdersForTest().empty());
}

// The pool may hold a key on two media and read it from either (a prefetched copy, a copy a
// promotion left behind).  When it changes which one it reads from, the key is in the class's
// order and live count of that medium, and nothing is counted as moved.
TEST(PoolRules, ARepointedKeyIsCountedAndOfferedOnTheMediumItIsReadFrom) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 10}}})"));
  f.Store("state", "k", 1, /*backend=*/3, TierType::DRAM, 4096);
  f.now += 20 * kSecond;
  f.Repoint("k", 4, TierType::SSD);
  EXPECT_EQ(f.rules.OrdersForTest().count(std::make_tuple("state", 1u, 3u)), 0u);
  EXPECT_EQ(f.rules.OrdersForTest().at(std::make_tuple("state", 1u, 4u)),
            (std::vector<std::string>{"k"}));
  std::string state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "DRAM", "keys"}), 0) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "SSD", "keys"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "SSD", "bytes"}), 4096) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"demoted"}), 0) << "a repoint is not a move";
  EXPECT_EQ(ClassNumber(state, "state", "1", {"promoted"}), 0) << state;
  std::vector<EvictionOffer> offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"old"}));
  offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(4, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"k", "old"}));
  // To where it is already: nothing changes.
  f.Repoint("k", 4, TierType::SSD);
  state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "SSD", "keys"}), 1) << state;
}

// A medium may hold a copy of a key that the pool reads from another medium: the source a
// promotion by copy left behind, or a copy waiting to be freed.  That copy is in no order of
// the class on this medium, so the medium's own offer of it must stay, or nothing could ever
// evict it while a weight above 1 is in force.
TEST(PoolRules, ACopyOnAMediumThePoolDoesNotReadFromIsStillOffered) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 10}}})"));
  f.Store("state", "copied-up", 1, /*backend=*/3);  // read from medium 3
  f.Store("state", "here", 1, /*backend=*/4, TierType::SSD);
  f.now += 20 * kSecond;
  // Medium 4 offers what it holds: the copy of "copied-up" it kept, and the key it is read from.
  std::vector<EvictionOffer> offers = {
      {"old", 10, 100000}, {"copied-up", 100, 30000}, {"here", 100, 20000}};
  f.rules.ApplyWeights(4, /*complete=*/true, &offers);
  // 30 s x 10 and 20 s x 10 both outrank the unclassified key idle 100 s.
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"copied-up", "here", "old"}));
  // On the medium the pool reads it from, the key comes from the class's order, once.
  offers = {{"old", 10, 100000}, {"copied-up", 100, 20000}};
  f.rules.ApplyWeights(3, /*complete=*/true, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"copied-up", "old"}));
}

// A read that finds the key on a transition's target before the transition has finished
// repoints it there; the transition is still counted as a move when it finishes, once, with
// the bytes the target holds.
TEST(PoolRules, AMoveToWhereAReadAlreadyRepointedTheKeyIsStillCounted) {
  Fixture f;
  f.Store("state", "k", 1, /*backend=*/3, TierType::DRAM, 4096);
  f.Repoint("k", 4, TierType::SSD);
  f.Move("k", 4, TierType::SSD, /*promotion=*/false, 8192);
  const std::string state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"demoted"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"demoted_bytes"}), 8192) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "SSD", "keys"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "SSD", "bytes"}), 8192) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "DRAM", "keys"}), 0) << state;
  EXPECT_EQ(f.rules.OrdersForTest().size(), 1u);
}

TEST(PoolRules, InactiveUntilATableOrAPutNamesAPool) {
  Fixture f;
  EXPECT_FALSE(f.rules.Active());
  EXPECT_FALSE(f.rules.Weighted());
  ASSERT_TRUE(f.rules.SetTableJson("p", R"({"rules": {"1": {"weight": 4}}})"));
  EXPECT_TRUE(f.rules.Active());
  EXPECT_TRUE(f.rules.Weighted());
  ASSERT_TRUE(f.rules.SetTableJson("p", "{}"));
  EXPECT_FALSE(f.rules.Weighted()) << "the replaced table had the only weight";

  Fixture by_put;
  EXPECT_EQ(by_put.rules.Retag("p", {"not-stored"}, {1}), 0u);
  EXPECT_FALSE(by_put.rules.Active()) << "a re-tag that matches nothing names no pool";
  EXPECT_FALSE(by_put.Put("", 1, 10).cls) << "an empty pool is no class";
  EXPECT_FALSE(by_put.rules.Active());
  EXPECT_TRUE(by_put.Put("p", 1, 10).cls);
  EXPECT_TRUE(by_put.rules.Active());
}

TEST(PoolRules, PutDecisionFollowsTheTableInForce) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson(
      "state", R"({"rules": {"7": {"admit": false}, "8": {"demote": false}}})"));
  EXPECT_FALSE(f.Put("state", 7, 64).admit);
  EXPECT_FALSE(f.Put("state", 7, 64).admit) << "a retry carries its class again";
  EXPECT_TRUE(f.Put("state", 1, 64).admit);
  EXPECT_FALSE(f.Put("state", 1, 64).entry_tier_only);
  EXPECT_TRUE(f.Put("state", 8, 64).entry_tier_only) << "demote: false keeps to one tier";
  // Replaced while running: the same class is admitted from the next put on.
  ASSERT_TRUE(f.rules.SetTableJson("state", "{}"));
  EXPECT_TRUE(f.Put("state", 7, 64).admit);
  const std::string state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "7", {"declared"}), 3) << state;
  EXPECT_EQ(ClassNumber(state, "state", "7", {"declined"}), 2) << state;
  EXPECT_EQ(ClassNumber(state, "state", "7", {"declined_bytes"}), 128) << state;
  EXPECT_EQ(StateNumber(state, {"pools", "state", "table", "version"}), 2) << state;
}

TEST(PoolRules, ReTagTakesOneTagForAllKeysOrOnePerKey) {
  Fixture f;
  f.Store("p", "a", 9);
  f.Store("p", "b", 9);
  f.Store("p", "c", 9);
  EXPECT_EQ(f.rules.Retag("p", {"a", "b", "c"}, {5}), 3u);
  EXPECT_EQ(f.rules.Retag("p", {"a", "b"}, {1, 2}), 2u);
  EXPECT_EQ(f.rules.Retag("p", {"a", "b"}, {1, 2, 3}), 0u) << "tag count matches nothing";
  EXPECT_EQ(f.rules.Retag("", {"a"}, {1}), 0u);
  EXPECT_EQ(f.rules.Retag("p", {"a", "never-put"}, {7}), 1u) << "only stored keys change class";
  const std::string state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "p", "7", {"live", "DRAM", "keys"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "p", "2", {"live", "DRAM", "keys"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "p", "5", {"live", "DRAM", "keys"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "p", "9", {"live", "DRAM", "keys"}), 0) << state;
}

TEST(PoolRules, MoveDecisionDropsInsteadOfDemoting) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson(
      "state", R"({"rules": {"1": {"demote": false}, "2": {"retain_s": 30}}})"));
  f.Store("state", "never-down", 1);
  f.Store("state", "down-while-fresh", 2);
  f.Store("state", "plain", 3);
  EXPECT_FALSE(f.ShouldDemote("never-down"));
  EXPECT_TRUE(f.ShouldDemote("down-while-fresh"));
  EXPECT_TRUE(f.ShouldDemote("plain"));
  f.now += 31 * kSecond;
  EXPECT_FALSE(f.ShouldDemote("down-while-fresh")) << "idle past retain_s";
  f.Access("down-while-fresh", /*read=*/true);
  EXPECT_TRUE(f.ShouldDemote("down-while-fresh")) << "a use restarts the clock";
}

TEST(PoolRules, GetDecisionOverridesTheTierOnlyWhereARuleSaysSo) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson(
      "state", R"({"rules": {"1": {"promote": "never"}, "2": {"promote": "on_read"}}})"));
  f.Store("state", "a", 1);
  f.Store("state", "b", 2);
  f.Store("state", "c", 3);
  EXPECT_EQ(f.Promote("a"), PoolRulePromote::kNever);
  EXPECT_EQ(f.Promote("b"), PoolRulePromote::kOnRead);
  EXPECT_EQ(f.Promote("c"), PoolRulePromote::kTier);
}

TEST(PoolRules, EvictionOrderIsIdleTimeTimesWeight) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 10}}})"));
  // Unclassified keys idle 100 s and 60 s; a fast-ageing key idle 20 s (scores 200).
  f.Store("state", "fast", 1);
  f.now += 20 * kSecond;
  std::vector<EvictionOffer> offers = {
      {"old", 10, 100000}, {"mid", 10, 60000}, {"fast", 100, 20000}};
  f.rules.ApplyWeights(0, /*complete=*/true, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"fast", "old", "mid"}));
}

TEST(PoolRules, FastAgeingKeysAreFoundBeyondTheOfferedWindow) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 10}}})"));
  f.Store("state", "deep", 1, /*backend=*/3);
  f.Store("state", "elsewhere", 1, /*backend=*/4);
  f.now += 20 * kSecond;
  // The medium offered only its two coldest keys; "deep" (idle 20 s) was not among them.
  std::vector<EvictionOffer> offers = {{"old", 10, 100000}, {"mid", 10, 60000}};
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"deep", "old", "mid"}))
      << "a key on another medium must not be offered";
}

TEST(PoolRules, SlowAgeingKeysYieldToYoungerOnes) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("kv", R"({"rules": {"1": {"weight": 0.1}}})"));
  f.Store("kv", "kept", 1);
  // Window complete: everything is ranked, the protected key last.
  std::vector<EvictionOffer> offers = {{"kept", 10, 100000}, {"plain", 10, 60000}};
  f.rules.ApplyWeights(0, /*complete=*/true, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"plain", "kept"}));
  // Window incomplete: a key scoring below what was not offered is held back.
  offers = {{"kept", 10, 100000}, {"plain", 10, 60000}};
  f.rules.ApplyWeights(0, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"plain"}));
}

TEST(PoolRules, AMediumWithoutIdleTimesKeepsItsOwnOrder) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 10}}})"));
  f.Store("state", "fast", 1);
  std::vector<EvictionOffer> offers = {{"a", 10}, {"fast", 10}, {"b", 10}};
  f.rules.ApplyWeights(0, /*complete=*/true, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"a", "fast", "b"}));
}

TEST(PoolRules, CountersFollowAKeyThroughItsLife) {
  Fixture f;
  f.Store("state", "k", 9, /*backend=*/0, TierType::DRAM, 4096);
  f.now += 3 * kSecond;
  f.Access("k", /*read=*/true);  // idle 3 s: bucket 2 (2-4 s)
  f.now += 100 * kSecond;
  f.Access("k", /*read=*/false);  // idle 100 s: bucket 7 (64-128 s)
  f.Move("k", 1, TierType::SSD, /*promotion=*/false, 4096);
  std::string state = f.rules.StateJson();
  const auto number = [&state](const std::vector<std::string>& field) {
    return ClassNumber(state, "state", "9", field);
  };
  EXPECT_EQ(number({"admitted"}), 1) << state;
  EXPECT_EQ(number({"admitted_bytes"}), 4096);
  EXPECT_EQ(number({"reads"}), 1);
  EXPECT_EQ(number({"touches"}), 1);
  EXPECT_NE(state.find("\"reuse_by_idle\":[0,0,1,0,0,0,0,1,0,0,0,0,0,0]"), std::string::npos)
      << state;
  EXPECT_EQ(number({"demoted_bytes"}), 4096);
  EXPECT_EQ(number({"live", "SSD", "keys"}), 1);
  EXPECT_EQ(number({"live", "SSD", "bytes"}), 4096);
  EXPECT_EQ(number({"live", "DRAM", "keys"}), 0);

  f.now += 17 * kSecond;
  f.Drop("k");
  state = f.rules.StateJson();
  EXPECT_EQ(number({"dropped"}), 1) << state;
  EXPECT_EQ(number({"dropped_unread"}), 0);
  EXPECT_EQ(number({"mean_residency_s"}), 120);
  EXPECT_EQ(number({"live", "SSD", "keys"}), 0);
  EXPECT_EQ(f.rules.Retag("state", {"k"}, {9}), 0u) << "a dropped key has no class left";
}

TEST(PoolRules, APutOverALostObjectReplacesItsRecord) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 10}}})"));
  f.Store("state", "k", 1, /*backend=*/0, TierType::DRAM, 4096);
  // The pool lost the object without a drop, and the key is put again.
  f.Store("state", "k", 2, /*backend=*/1, TierType::SSD, 8192);
  std::string state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "DRAM", "keys"}), 0) << state;
  EXPECT_EQ(ClassNumber(state, "state", "2", {"live", "SSD", "bytes"}), 8192) << state;
  EXPECT_DOUBLE_EQ(f.Weight("k"), 1.0);
  // ...and once more, by a put that names no class: nothing is left of it.
  f.StorePlain("k", 0, TierType::DRAM, 4096);
  state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "2", {"live", "SSD", "keys"}), 0) << state;
  EXPECT_EQ(f.rules.Retag("state", {"k"}, {1}), 0u);
}

TEST(PoolRules, ADroppedKeyThatIsPutAgainIsCountedAsLost) {
  Fixture f;
  f.Store("state", "k", 9);
  f.now += 5 * kSecond;
  f.Access("k", /*read=*/true);
  f.now += 40 * kSecond;
  f.Drop("k");
  f.now += 60 * kSecond;
  f.Store("state", "k", 9);      // back 100 s after its last use: bucket 7 (64-128 s)
  f.Store("state", "k", 9);      // an overwrite of a stored key is not a loss
  f.Store("state", "other", 9);  // nor is a key that was never dropped
  const std::string state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "9", {"lost"}), 1) << state;
  EXPECT_NE(state.find("\"lost_by_idle\":[0,0,0,0,0,0,0,1,0,0,0,0,0,0]"), std::string::npos)
      << state;
  EXPECT_GT(StateNumber(state, {"started_unix_s"}), 0) << state;
}

TEST(PoolRules, AReadCountsForTheTierThatHeldTheKey) {
  Fixture f;
  f.Store("state", "k", 9, /*backend=*/1, TierType::SSD);
  f.Access("k", /*read=*/true, /*bytes=*/70);
  // Promoted for a read: that read was only possible because the SSD held the key.
  f.Move("k", 0, TierType::DRAM, /*promotion=*/true, 100);
  f.Access("k", /*read=*/true, /*bytes=*/100);
  f.Access("k", /*read=*/true, /*bytes=*/30);
  f.Access("k", /*read=*/false);  // a touch reads nothing back
  // A put that was admitted and found no room: counted in the class it named.
  f.Refuse(f.Put("state", 9, 300).cls, 300);
  const std::string state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "9", {"reads_by_tier", "SSD"}), 2) << state;
  EXPECT_EQ(ClassNumber(state, "state", "9", {"reads_by_tier", "DRAM"}), 1) << state;
  // The bytes follow the reads: per class, and per tier that held the key.
  EXPECT_EQ(ClassNumber(state, "state", "9", {"read_bytes"}), 200) << state;
  EXPECT_EQ(ClassNumber(state, "state", "9", {"read_bytes_by_tier", "SSD"}), 170) << state;
  EXPECT_EQ(ClassNumber(state, "state", "9", {"read_bytes_by_tier", "DRAM"}), 30) << state;
  EXPECT_EQ(ClassNumber(state, "state", "9", {"refused"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "9", {"refused_bytes"}), 300) << state;
}

TEST(PoolRules, TheStateCarriesItsTimeAndTheEvictionWatermarks) {
  Fixture f;
  const std::string state = f.rules.StateJson({{"dram", TierType::DRAM, 0.9, 0.5, 0.95, 0.9, 2}});
  EXPECT_GE(StateNumber(state, {"now_unix_s"}), StateNumber(state, {"started_unix_s"})) << state;
  EXPECT_EQ(StateNumber(state, {"eviction_watermarks", "dram", "high"}), 0.9) << state;
  EXPECT_EQ(StateNumber(state, {"eviction_watermarks", "dram", "low"}), 0.5) << state;
  EXPECT_EQ(StateNumber(state, {"eviction_watermarks", "dram", "at_start", "high"}), 0.95) << state;
  EXPECT_EQ(StateNumber(state, {"eviction_watermarks", "dram", "at_start", "low"}), 0.9) << state;
  EXPECT_EQ(StateNumber(state, {"eviction_watermarks", "dram", "version"}), 2) << state;
  EXPECT_NE(state.find("\"tier\":\"DRAM\""), std::string::npos) << state;
}

TEST(PoolRules, TheStateTellsTheTablesTheStoreStartedWith) {
  // A writer puts a store back the way it started, and reads how far a table
  // is from its start; neither can be told from the table in force alone.
  Fixture f;
  std::string error;
  ASSERT_TRUE(f.rules.LoadJson(
      R"({"pools": {"state": {"policy": "start", "rules": {"2": {"weight": 8}}}}})", &error))
      << error;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"policy": "tuned", "rules": {"2": {"weight": 2}}})",
                                   &error))
      << error;
  ASSERT_TRUE(
      f.rules.SetTableJson("late", R"({"policy": "tuned", "default": {"weight": 4}})", &error))
      << error;
  const std::string state = f.rules.StateJson();
  const auto table = [&state](const char* pool, const char* which, std::vector<std::string> path) {
    path.insert(path.begin(), {"pools", pool, which});
    return StateNumber(state, path);
  };
  EXPECT_EQ(table("state", "table", {"rules", "2", "weight"}), 2) << state;
  EXPECT_EQ(table("state", "table", {"version"}), 2) << state;
  EXPECT_EQ(table("state", "table_at_start", {"rules", "2", "weight"}), 8) << state;
  EXPECT_EQ(table("state", "table_at_start", {"version"}), 1) << state;
  // A pool the start-up tables did not name started with the built-in table.
  EXPECT_EQ(table("late", "table", {"default", "weight"}), 4) << state;
  EXPECT_EQ(table("late", "table_at_start", {"default", "weight"}), 1) << state;
  EXPECT_EQ(table("late", "table_at_start", {"version"}), 0) << state;
}

TEST(PoolRules, AStoredKeyCanChangeClassAndKeepsItsRecency) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"2": {"weight": 10}}})"));
  f.Store("state", "older", 2);
  f.now += 50 * kSecond;
  f.Store("state", "moved", 1);
  f.now += 10 * kSecond;
  f.Store("state", "newer", 2);
  ASSERT_EQ(f.rules.Retag("state", {"moved"}, {2}), 1u);  // joins the fast-ageing class
  f.now += 10 * kSecond;
  std::vector<EvictionOffer> offers = {{"plain", 10, 1}};
  f.rules.ApplyWeights(0, /*complete=*/true, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"older", "moved", "newer", "plain"}));
  const std::string state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "DRAM", "keys"}), 0) << state;
  EXPECT_EQ(ClassNumber(state, "state", "2", {"live", "DRAM", "keys"}), 3) << state;
}

TEST(PoolRules, AFileIsTakenWholeOrNotAtAll) {
  Fixture f;
  PoolRules& rules = f.rules;
  std::string error;
  EXPECT_FALSE(rules.LoadJson(
      R"({"pools": {"good": {"default": {"weight": 2}}, "bad": {"default": {"weight": -1}}}})",
      &error));
  EXPECT_NE(error.find("pools.bad"), std::string::npos) << error;
  EXPECT_FALSE(rules.Weighted()) << "the good table must not have been applied";
  // A pool without a name is refused before anything is applied too, not after the tables
  // that came before it in the file.
  error.clear();
  EXPECT_FALSE(rules.LoadJson(
      R"({"pools": {"good": {"default": {"weight": 2}}, "": {"default": {"weight": 3}}}})",
      &error));
  EXPECT_NE(error.find("a pool needs a name"), std::string::npos) << error;
  EXPECT_FALSE(rules.Weighted()) << "the good table must not have been applied";
  EXPECT_FALSE(rules.Active()) << "no pool was named";
  EXPECT_TRUE(rules.LoadJson(
      R"({"pools": {"kv": {}, "state": {"rules": {"1": {"weight": 8, "demote": false}}}}})",
      &error))
      << error;
  EXPECT_TRUE(rules.Weighted());
  const std::string state = rules.StateJson();
  EXPECT_EQ(StateNumber(state, {"pools", "kv", "table", "version"}), 1) << state;
  EXPECT_EQ(StateNumber(state, {"pools", "state", "table", "rules", "1", "weight"}), 8) << state;
}

TEST(PoolRules, AListingGivesEveryStoredObjectWithItsLabelClassTierAndAges) {
  Fixture f;
  f.StoreLabelled("kv", "a", 10, 0xA1, 0, TierType::DRAM, 4096);
  f.now += 5 * kSecond;
  f.StoreLabelled("kv", "b", 20, 0xB2, 1, TierType::SSD, 8192);
  f.StoreLabelled("state", "s", 1, 0xC3, 0, TierType::DRAM, 100);
  // A class named for a key that is never stored leaves no object to list.
  EXPECT_EQ(f.rules.Retag("state", {"pending"}, {1}, {0xD4}), 0u);
  f.Store("kv", "unnamed", 10);
  f.now += 2 * kSecond;
  f.Access("a", /*read=*/true, 4096);
  f.now += 3 * kSecond;

  PoolObjectPage page;
  std::map<uint64_t, PoolObjectRecord> by_label;
  for (const auto& record : ListAll(f.rules, 100, &page)) by_label[record.label] = record;
  ASSERT_EQ(by_label.size(), 4u)
      << "a, b, s and the unnamed one; a class without a put is not stored";
  EXPECT_FALSE(page.restarted);
  ASSERT_EQ(page.pools, (std::vector<std::string>{"kv", "state"}));
  EXPECT_GT(page.now_unix_s, 1.6e9);
  const PoolObjectRecord& a = by_label[0xA1];
  EXPECT_EQ(a.bytes, 4096u);
  EXPECT_EQ(a.tag, 10u);
  EXPECT_EQ(a.pool, 0);
  EXPECT_EQ(a.tier, static_cast<uint8_t>(TierType::DRAM));
  EXPECT_EQ(a.idle_ms, 3000u) << "read 3 s ago";
  EXPECT_EQ(a.age_ms, 10000u) << "stored 10 s ago";
  EXPECT_EQ(a.reads, 1);
  const PoolObjectRecord& b = by_label[0xB2];
  EXPECT_EQ(b.tier, static_cast<uint8_t>(TierType::SSD));
  EXPECT_EQ(b.tag, 20u);
  EXPECT_EQ(b.idle_ms, 5000u);
  EXPECT_EQ(b.age_ms, 5000u);
  EXPECT_EQ(by_label[0xC3].pool, 1);
  EXPECT_EQ(by_label[0].tag, 10u) << "an object without a label has label 0";

  // A class given again without labels keeps the label; with one, it is replaced. A move shows.
  ASSERT_EQ(f.rules.Retag("kv", {"a"}, {20}), 1u);
  ASSERT_EQ(f.rules.Retag("kv", {"b"}, {20}, {0xBB}), 1u);
  f.Move("a", 1, TierType::SSD, /*promotion=*/false, 4096);
  f.Drop("s");
  by_label.clear();
  for (const auto& record : ListAll(f.rules, 100, &page)) by_label[record.label] = record;
  ASSERT_EQ(by_label.size(), 3u);
  EXPECT_EQ(by_label.count(0xC3), 0u) << "dropped";
  EXPECT_EQ(by_label[0xA1].tag, 20u);
  EXPECT_EQ(by_label[0xA1].tier, static_cast<uint8_t>(TierType::SSD));
  EXPECT_EQ(by_label.count(0xB2), 0u);
  EXPECT_EQ(by_label[0xBB].bytes, 8192u);
}

TEST(PoolRules, AListingGoesOnInSlicesAndStartsOverWhenTheTableIsRebuilt) {
  Fixture f;
  const size_t count = 5000;
  std::vector<std::string> keys;
  std::vector<uint64_t> labels;
  for (size_t i = 0; i < count; ++i) {
    keys.push_back("key-" + std::to_string(i));
    labels.push_back(1000 + i);
  }
  for (size_t i = 0; i < count; ++i)
    f.StoreLabelled("kv", keys[i], 0, labels[i], 0, TierType::DRAM, 64);

  // Whatever the step, every object is listed once.
  for (const size_t step : {size_t{1}, size_t{7}, size_t{512}, size_t{100000}}) {
    PoolObjectPage page;
    size_t calls = 0;
    std::map<uint64_t, int> seen;
    for (const auto& record : ListAll(f.rules, step, &page, &calls)) ++seen[record.label];
    ASSERT_EQ(seen.size(), count) << "step " << step;
    for (const auto& [label, times] : seen) ASSERT_EQ(times, 1) << label;
    if (step == 100000) {
      EXPECT_GE(calls, count / PoolRules::kMaxListSliceObjects) << "a slice has a size of its own";
      EXPECT_LE(calls, 2 * count / (PoolRules::kMaxListSliceObjects - PoolRules::kListBucketRoom));
    }
    if (step == 1)
      EXPECT_GT(calls, count / 4) << "a call ends with the bucket that reached the step";
    EXPECT_EQ(page.slices, calls);
  }

  // A slice ends on the clock too: with the shortest one a call gives a part and says where to go
  // on.
  PoolObjectPage part;
  f.rules.ListObjects(0, 0, 100000, PoolRules::kMinListSliceNs, &part);
  EXPECT_FALSE(part.done);
  EXPECT_LT(Records(part).size(), count);
  EXPECT_GT(part.cursor, 0u);
  const uint64_t epoch = part.epoch;

  // The table grows past its buckets while the listing is under way: it starts over, and says so.
  std::vector<std::string> more;
  for (size_t i = 0; i < 4 * count; ++i) more.push_back("more-" + std::to_string(i));
  for (const auto& key : more) f.Store("kv", key, 0, 0, TierType::DRAM, 64);
  f.rules.ListObjects(part.cursor, epoch, 100000, 1000000, &part);
  EXPECT_TRUE(part.restarted);
  EXPECT_NE(part.epoch, epoch);
  while (!part.done) f.rules.ListObjects(part.cursor, part.epoch, 100000, 1000000, &part);
  EXPECT_EQ(Records(part).size(), 5 * count) << "nothing of before the restart is left in the page";
}

// A record names its pool in one byte: the objects of a pool past the 255th are listed as
// pool 255, which the page does not name, and not under another pool's name.
TEST(PoolRules, AListingDoesNotNameAPoolPastThe255th) {
  Fixture f;
  for (int i = 0; i < 300; ++i) {
    const std::string pool = "tenant-" + std::to_string(i);
    f.StoreLabelled(pool, "key-" + std::to_string(i), 0, 1000 + i, 0, TierType::DRAM, 64);
  }
  PoolObjectPage page;
  size_t calls = 0;
  std::map<uint64_t, uint8_t> pool_of;
  for (const auto& record : ListAll(f.rules, 100000, &page, &calls)) {
    pool_of[record.label] = record.pool;
  }
  ASSERT_EQ(pool_of.size(), 300u);
  ASSERT_EQ(page.pools.size(), size_t{PoolRules::kUnnamedListPool});
  for (int i = 0; i < 300; ++i) {
    const uint8_t pool = pool_of[1000 + i];
    if (pool < page.pools.size()) {
      EXPECT_EQ(page.pools[pool], "tenant-" + std::to_string(i));
    } else {
      EXPECT_EQ(pool, PoolRules::kUnnamedListPool) << i;  // no name: not somebody else's
    }
  }
  size_t unnamed = 0;
  for (const auto& entry : pool_of) unnamed += entry.second == PoolRules::kUnnamedListPool;
  EXPECT_EQ(unnamed, 300u - PoolRules::kUnnamedListPool);
}

TEST(PoolRules, AListingRunsWhilePutsReadsAndDropsGoOn) {
  Fixture f;
  const size_t count = 20000;
  std::vector<std::string> keys;
  std::vector<uint64_t> labels;
  for (size_t i = 0; i < count; ++i) {
    keys.push_back("key-" + std::to_string(i));
    labels.push_back(i + 1);
  }
  const auto store = [&f](const std::string& key, uint64_t label) {
    f.StoreLabelled("kv", key, 0, label, 0, TierType::DRAM, 64);
  };
  for (size_t i = 0; i < count; ++i) store(keys[i], labels[i]);
  std::atomic<bool> stop{false};
  std::thread writer([&] {  // the second half comes and goes; the first half is only read
    for (size_t round = 0; !stop.load(); ++round) {
      const size_t at = count / 2 + round % (count / 2);
      const std::string& key = keys[at];
      f.Drop(key);
      store(key, labels[at]);
      f.Access(keys[round % (count / 2)], /*read=*/true, 64);
    }
  });
  for (int listing = 0; listing < 20; ++listing) {
    PoolObjectPage page;
    std::map<uint64_t, int> seen;
    for (const auto& record : ListAll(f.rules, 4096, &page, nullptr, 20000)) ++seen[record.label];
    for (size_t i = 0; i < count / 2; ++i) {
      ASSERT_EQ(seen[i + 1], 1) << "an object that stayed is in every listing once";
    }
    for (const auto& [label, times] : seen) ASSERT_LE(times, 1) << label;
    EXPECT_LE(seen.size(), count);
  }
  stop.store(true);
  writer.join();
}

TEST(PoolRules, ClearForgetsKeysButKeepsTables) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"admit": false}}})"));
  f.Store("state", "k", 2);
  f.Clear();
  EXPECT_EQ(f.rules.Retag("state", {"k"}, {2}), 0u);
  EXPECT_FALSE(f.Put("state", 1, 1).admit) << "the table survived the clear";
}

// The keys of the weighted classes a pass is handed at the most: as many as its window has, and
// never fewer than this (ApplyWeights).
constexpr size_t kClassKeysAPass = 64;

TEST(PoolRules, AKeyThatChangesMediumIsOfferedWhereItIs) {
  Fixture f;
  ASSERT_TRUE(
      f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 10}, "2": {"weight": 10}}})"));
  f.Store("state", "moved", 1, /*backend=*/3);
  f.Store("state", "stays", 1, /*backend=*/3);
  f.now += 20 * kSecond;
  f.Move("moved", 4, TierType::SSD, /*promotion=*/false, 100);
  std::vector<EvictionOffer> offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"stays", "old"}))
      << "the key that left is not this medium's";
  offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(4, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"moved", "old"}));
  // Another class, the same medium: the key is in that class's order on the medium it is on.
  ASSERT_EQ(f.rules.Retag("state", {"moved"}, {2}), 1u);
  offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(4, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"moved", "old"}));
  // Back up, read there, dropped: it leaves the orders with nothing behind.
  f.Move("moved", 3, TierType::DRAM, /*promotion=*/true, 100);
  f.Access("moved", /*read=*/true, 100, TierType::DRAM);
  f.now += 20 * kSecond;
  offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"stays", "moved", "old"}));
  f.Drop("moved");
  f.Drop("stays");
  offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"old"}));
  EXPECT_TRUE(f.rules.OrdersForTest().empty());
}

// The orders a weighted eviction pass reads (one for each class and medium), against a model that
// knows nothing of how they are kept.  Whatever stores, reads, changes of class, moves,
// repoints, drops, clears and new tables came before:
//   - every order holds exactly the stored keys of its class on its medium, the least recently
//     used first, and no order is empty;
//   - the class's live counts say as many keys for each tier;
//   - what a weighted class is offered for a medium is the cold end of its order there.
// The keys are spread unevenly so that one order holds thousands of them: a key that changes class
// or medium then belongs far from either end of the order it joins, where a walk of a bounded
// number of steps from an end would not find its place.
TEST(PoolRules, EveryOrderHoldsItsClassAndMediumsKeysByLastUse) {
  struct Stored {
    std::string pool;
    uint32_t tag;
    uint32_t backend;
    uint64_t used;  // the model's own count of stores and accesses
  };
  struct Medium {
    uint32_t backend;
    TierType tier;
  };
  using Where = std::tuple<std::string, uint32_t, uint32_t>;  // pool, tag, backend
  const std::vector<std::string> pools = {"kv", "kv", "kv", "state"};
  const std::vector<uint32_t> tags = {0, 0, 0, 1, 2};
  const std::vector<Medium> media = {
      {3, TierType::DRAM}, {4, TierType::SSD}, {4, TierType::SSD}, {5, TierType::SSD}};
  const std::vector<const char*> tables = {
      R"({})",
      R"({"rules": {"0": {"weight": 4}}})",
      R"({"rules": {"0": {"weight": 0.25}, "1": {"weight": 16, "retain_s": 64}}})",
      R"({"default": {"weight": 2, "promote": "never"}, "rules": {"2": {"demote": false}}})",
  };
  const size_t keys = 20000;
  const int operations = 300000;
  const int check_every = 20000;

  Fixture f;
  std::map<std::string, Stored> stored;
  uint64_t used = 0;
  size_t longest = 0;
  std::mt19937 random(20261205);
  const auto pick = [&random](size_t n) { return static_cast<size_t>(random() % n); };

  const auto check = [&](int operation) {
    SCOPED_TRACE("after operation " + std::to_string(operation));
    std::map<Where, std::vector<std::pair<uint64_t, std::string>>> by_use;
    std::map<std::tuple<std::string, uint32_t, std::string>, double> live;
    for (const auto& [key, at] : stored) {
      by_use[{at.pool, at.tag, at.backend}].emplace_back(at.used, key);
      live[{at.pool, at.tag, at.backend == 3 ? "DRAM" : "SSD"}] += 1;
    }
    std::map<Where, std::vector<std::string>> expected;
    for (auto& [where, order] : by_use) {
      std::sort(order.begin(), order.end());
      for (const auto& [use, key] : order) expected[where].push_back(key);
      longest = std::max(longest, order.size());
    }
    ASSERT_EQ(f.rules.OrdersForTest(), expected);

    const std::string state = f.rules.StateJson();
    for (const char* pool : {"kv", "state"}) {
      for (uint32_t tag : {0u, 1u, 2u}) {
        for (const char* tier : {"DRAM", "SSD"}) {
          // A class that never had a key on the tier has no count: -1.
          const double told = ClassNumber(state, pool, std::to_string(tag), {"live", tier, "keys"});
          const double kept = live[{pool, tag, tier}];
          ASSERT_EQ(std::max(told, 0.0), kept) << pool << "." << tag << " " << tier;
        }
      }
    }

    ASSERT_TRUE(f.rules.SetTableJson("kv", tables[1]));
    ASSERT_TRUE(f.rules.SetTableJson("state", tables[0]));
    f.now += kSecond / 1000;  // no key is idle 0 s, which would tie with the window's key
    for (uint32_t backend : {3u, 4u, 5u}) {
      std::vector<EvictionOffer> offers = {{"window", 1, 0}};
      f.rules.ApplyWeights(backend, /*complete=*/true, &offers);
      std::vector<std::string> coldest = expected[{"kv", 0, backend}];
      if (coldest.size() > kClassKeysAPass) coldest.resize(kClassKeysAPass);  // a window of one
      coldest.push_back("window");
      ASSERT_EQ(Keys(offers), coldest) << "backend " << backend;
    }
  };

  for (int operation = 1; operation <= operations; ++operation) {
    f.now += kSecond / 1000;
    const std::string key = "k" + std::to_string(pick(keys));
    const std::string& pool = pools[pick(pools.size())];
    const uint32_t tag = tags[pick(tags.size())];
    const Medium medium = media[pick(media.size())];
    auto at = stored.find(key);
    const size_t what = pick(100000);
    if (what < 2) {  // clear
      f.Clear();
      stored.clear();
    } else if (what < 20) {  // a new table
      ASSERT_TRUE(f.rules.SetTableJson(pool, tables[pick(tables.size())]));
    } else if (what < 2000) {  // store without a class: the key has no place in any order
      f.StorePlain(key, medium.backend, medium.tier);
      if (at != stored.end()) stored.erase(at);
    } else if (what < 30000) {  // store, again if it is stored
      f.Store(pool, key, tag, medium.backend, medium.tier);
      stored[key] = Stored{pool, tag, medium.backend, ++used};
    } else if (what < 55000) {  // access: a read or a touch
      f.Access(key, /*read=*/what < 50000, 100, medium.tier);
      if (at != stored.end()) at->second.used = ++used;
    } else if (what < 70000) {  // change class: the place by last use is kept
      // Only a key that is stored changes class: the class of any other comes with its put.
      ASSERT_EQ(f.rules.Retag(pool, {key}, {tag}), at != stored.end() ? 1u : 0u);
      if (at != stored.end()) {
        at->second.pool = pool;
        at->second.tag = tag;
      }
    } else if (what < 90000) {  // change medium: the place by last use is kept
      if (what < 82000) {       // by a transition
        f.Move(key, medium.backend, medium.tier, medium.tier == TierType::DRAM, 100);
      } else {  // by the pool reading another of its copies from now on
        f.Repoint(key, medium.backend, medium.tier);
      }
      if (at != stored.end()) at->second.backend = medium.backend;
    } else {  // drop
      f.Drop(key);
      if (at != stored.end()) stored.erase(at);
    }
    if (what < 20 || operation % check_every == 0) {
      check(operation);
      if (::testing::Test::HasFatalFailure()) return;
    }
  }
  check(operations);
  // An order of more than 2,048 keys has places more than 1,024 keys from both of its ends.
  EXPECT_GT(longest, 2048u) << "no order grew long enough to have a place far from both ends";
}

// The order a key joins when it changes medium has keys used after it and keys used before it,
// more of each than any short walk from either end would pass: it must still land between them.
// If it landed among the older keys, a pass would meet it at the cold end, find it too young to
// outrank the medium's window, and stop before the older keys behind it.
TEST(PoolRules, AKeyThatChangesMediumLandsWhereItsLastUsePutsIt) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 4}}})"));
  std::vector<std::string> order;
  for (int i = 0; i < 200; ++i) {
    f.Store("state", "old" + std::to_string(i), 1, /*backend=*/3);
    if (i >= 64) order.push_back("old" + std::to_string(i));
  }
  f.now += 100 * kSecond;
  f.Store("state", "moved", 1, /*backend=*/2);
  order.push_back("moved");
  f.now += 100 * kSecond;
  for (int i = 0; i < 65; ++i) {
    f.Store("state", "new" + std::to_string(i), 1, /*backend=*/3);
    order.push_back("new" + std::to_string(i));
  }
  f.now += 10 * kSecond;
  f.Move("moved", 3, TierType::DRAM, /*promotion=*/false, 100);
  for (int i = 0; i < 64; ++i) f.Drop("old" + std::to_string(i));
  EXPECT_EQ(f.rules.OrdersForTest()[std::make_tuple("state", 1u, 3u)], order);
  // The window ends at a key idle 600 s.  The old keys score 210 s x 4 = 840 s, above it; the
  // key that moved scores 110 s x 4 = 440 s, below it.
  std::vector<EvictionOffer> offers = {{"window", 10, 600000}};
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  // A window of one key: old64 .. old127, and not the window's key, which scores below the old
  // keys left for the next fetch.
  std::vector<std::string> expected(order.begin(), order.begin() + kClassKeysAPass);
  EXPECT_EQ(Keys(offers), expected);
  // With fewer old keys left than a pass may take, it takes those and stops at the key that
  // moved: that one and every key after it score below the window's end.
  for (int i = 64; i < 160; ++i) f.Drop("old" + std::to_string(i));
  offers = {{"window", 10, 600000}};
  const uint64_t before = f.rules.KeysWeighedForTest();
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  expected.assign(order.begin() + 96, order.begin() + 136);  // old160 .. old199
  ASSERT_LT(expected.size(), kClassKeysAPass);
  expected.push_back("window");
  EXPECT_EQ(Keys(offers), expected);
  EXPECT_EQ(f.rules.KeysWeighedForTest() - before, 41u) << "40 old keys and the one it stopped at";
}

TEST(PoolRules, AKeyStoredAgainOnAnotherMediumLeavesTheFirst) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 10}}})"));
  f.Store("state", "again", 1, /*backend=*/3);
  f.Store("state", "stays", 1, /*backend=*/3);
  f.Store("state", "again", 1, /*backend=*/4, TierType::SSD);
  f.now += 20 * kSecond;
  std::vector<EvictionOffer> offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"stays", "old"}));
  offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(4, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"again", "old"}));
  const std::string state = f.rules.StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "DRAM", "keys"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "SSD", "keys"}), 1) << state;
}

TEST(PoolRules, AClearEmptiesTheOrdersOfEveryMedium) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 10}}})"));
  f.Store("state", "a", 1, /*backend=*/3);
  f.Store("state", "b", 1, /*backend=*/4, TierType::SSD);
  f.Clear();
  EXPECT_TRUE(f.rules.OrdersForTest().empty());
  // The same names again, each on the other medium: nothing of where they were is left.
  f.Store("state", "a", 1, /*backend=*/4, TierType::SSD);
  f.Store("state", "b", 1, /*backend=*/3);
  f.now += 20 * kSecond;
  std::vector<EvictionOffer> offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"b", "old"}));
  offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(4, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"a", "old"}));
}

// The orders are kept whatever the weight is, so a class that gets its weight back is offered
// what it has on each medium then, not what it had when the weight was taken away.
TEST(PoolRules, AWeightTakenAwayAndGivenBackFindsTheKeysWhereTheyAreNow) {
  Fixture f;
  const char* weighted = R"({"rules": {"1": {"weight": 10}}})";
  ASSERT_TRUE(f.rules.SetTableJson("state", weighted));
  f.Store("state", "down", 1, /*backend=*/3);
  f.Store("state", "below", 1, /*backend=*/4, TierType::SSD);
  f.now += 20 * kSecond;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"rules": {"1": {"weight": 1}}})"));
  std::vector<EvictionOffer> offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"old"})) << "weight 1 adds no candidate";
  f.Move("down", 4, TierType::SSD, /*promotion=*/false, 100);
  f.Store("state", "fresh", 1, /*backend=*/3);
  f.now += 20 * kSecond;
  ASSERT_TRUE(f.rules.SetTableJson("state", weighted));
  offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"fresh", "old"}));
  offers = {{"old", 10, 100000}};
  f.rules.ApplyWeights(4, /*complete=*/false, &offers);
  EXPECT_EQ(Keys(offers), (std::vector<std::string>{"down", "below", "old"}));
}

// A pass over one medium looks at the weighted class's keys on that medium and at no key of the
// class anywhere else, however many there are: here 30,000 on the medium below, every one of
// them colder than the 100 on the medium the pass evicts from.  (What the pass costs in time is
// measured by bench_pool_rules.cpp.)
// Three fast-ageing classes of very different sizes, the largest with the largest weight (the KV
// of a long prompt far from its end is most of what is put).  A pass is handed the highest
// scores whatever class they are of: so many keys of EACH class would take as many of a small
// class as of the large one, and the large one, the one meant to leave first, would be the one
// that stays.
TEST(PoolRules, SeveralFastAgeingClassesLeaveInScoreOrderWhateverTheirSize) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson(
      "kv", R"({"rules": {"10": {"weight": 2}, "20": {"weight": 4}, "30": {"weight": 8}}})"));
  // All put at one moment and idle 100 s: class 30 scores 800 s, 20 400 s, 10 200 s.
  std::vector<std::string> heavy;
  for (int i = 0; i < 300; ++i) {
    heavy.push_back("far" + std::to_string(i));
    f.Store("kv", heavy.back(), 30, /*backend=*/3);
  }
  for (int i = 0; i < 80; ++i) f.Store("kv", "mid" + std::to_string(i), 20, /*backend=*/3);
  for (int i = 0; i < 80; ++i) f.Store("kv", "near" + std::to_string(i), 10, /*backend=*/3);
  f.now += 100 * kSecond;
  const auto window = [] {
    // Keys of no class, idle 150 s down to 120 s: below every class 30 key, above the others'
    // only in idle time.
    std::vector<EvictionOffer> offers;
    for (int i = 0; i < 64; ++i)
      offers.push_back({"plain" + std::to_string(i), 100, 150000 - i * 476});
    return offers;
  };
  // Pass after pass, what was handed is dropped: class 30 goes first, to its last key.
  size_t next = 0;
  for (int pass = 0; pass < 4; ++pass) {
    auto offers = window();
    f.rules.ApplyWeights(3, /*complete=*/false, &offers);
    ASSERT_EQ(offers.size(), 64u) << "pass " << pass;
    for (const auto& offer : offers) {
      ASSERT_EQ(offer.key, heavy[next]) << "pass " << pass;
      f.Drop(heavy[next++]);
    }
  }
  // 44 of class 30 are left (800 s), then class 20 (400 s): the next pass is those and 20 of
  // class 20.
  auto offers = window();
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  ASSERT_EQ(offers.size(), 64u);
  for (size_t i = 0; i < 44; ++i) EXPECT_EQ(offers[i].key, heavy[next + i]);
  for (size_t i = 44; i < 64; ++i) EXPECT_EQ(offers[i].key, "mid" + std::to_string(i - 44));
}

// A key of the window does not go before a fast-ageing key that scores above it: the pass
// uses all it is handed, so a window key is handed only once no such key is left behind.
TEST(PoolRules, AWindowKeyWaitsForTheFastAgeingKeysThatScoreAboveIt) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("kv", R"({"rules": {"0": {"weight": 4}}})"));
  for (int i = 0; i < 100; ++i) f.Store("kv", "fast" + std::to_string(i), 0, /*backend=*/3);
  f.now += 100 * kSecond;  // the class scores 400 s
  std::vector<EvictionOffer> offers;
  for (int i = 0; i < 64; ++i)
    offers.push_back({"plain" + std::to_string(i), 100, 390000 - i * 1000});
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  ASSERT_EQ(offers.size(), 64u);
  for (size_t i = 0; i < 64; ++i) EXPECT_EQ(offers[i].key, "fast" + std::to_string(i));
  // With the class down to 10 keys the window's own follow them, coldest first.
  for (int i = 0; i < 90; ++i) f.Drop("fast" + std::to_string(i));
  offers.clear();
  for (int i = 0; i < 64; ++i)
    offers.push_back({"plain" + std::to_string(i), 100, 390000 - i * 1000});
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  ASSERT_EQ(offers.size(), 74u);
  for (size_t i = 0; i < 10; ++i) EXPECT_EQ(offers[i].key, "fast" + std::to_string(90 + i));
  for (size_t i = 10; i < 74; ++i) EXPECT_EQ(offers[i].key, "plain" + std::to_string(i - 10));
}

// The pass hands a key's demotion to a worker and goes on; the key stays on the medium, at
// the cold end of its class, until the copy is made.  Handed again on every fetch, such keys
// were all a fetch held, and a pass spent its rounds (and the pool's lock) walking what it had
// already sent away while the worker waited for that lock.  A key that is leaving is handed
// no more, from its class's order or from the medium's window, and its bytes are counted once.
TEST(PoolRules, AKeyWhoseDemotionIsQueuedIsHandedNoMoreAndCountedOnce) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("kv", R"({"rules": {"0": {"weight": 4}}})"));
  for (int i = 0; i < 200; ++i) f.Store("kv", "fast" + std::to_string(i), 0, /*backend=*/3);
  f.Store("state", "slow", 1, /*backend=*/3, TierType::DRAM, /*bytes=*/700);
  f.now += 100 * kSecond;
  const auto window = [] {
    // The medium's own window: the weight-1 key and keys of no class, all below the class.
    std::vector<EvictionOffer> offers{{"slow", 700, 100000}};
    for (int i = 0; i < 63; ++i) offers.push_back({"plain" + std::to_string(i), 100, 99000});
    return offers;
  };
  auto offers = window();
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  ASSERT_EQ(offers.size(), 64u);
  for (size_t i = 0; i < 64; ++i) EXPECT_EQ(offers[i].key, "fast" + std::to_string(i));
  EXPECT_EQ(f.rules.LeavingBytes(3), 0u);

  // The pass queued their demotions: the next fetch is the 64 after them, and it has not
  // weighed the 64 that are leaving.
  for (int i = 0; i < 64; ++i) f.Leaving("fast" + std::to_string(i), true);
  f.Leaving("fast0", true);  // told twice, counted once
  EXPECT_EQ(f.rules.LeavingBytes(3), 6400u);
  EXPECT_EQ(f.rules.LeavingBytes(4), 0u);
  const uint64_t before = f.rules.KeysWeighedForTest();
  offers = window();
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  ASSERT_EQ(offers.size(), 64u);
  for (size_t i = 0; i < 64; ++i) EXPECT_EQ(offers[i].key, "fast" + std::to_string(64 + i));
  EXPECT_EQ(f.rules.KeysWeighedForTest() - before, 65u) << "the keys taken and the first one left";

  // A key of the window that is leaving is not handed back either.
  for (int i = 64; i < 200; ++i) f.Drop("fast" + std::to_string(i));
  f.Leaving("slow", true);
  EXPECT_EQ(f.rules.LeavingBytes(3), 7100u);
  offers = window();
  f.rules.ApplyWeights(3, /*complete=*/true, &offers);
  ASSERT_EQ(offers.size(), 63u);
  for (const auto& offer : offers) EXPECT_EQ(offer.key.rfind("plain", 0), 0u) << offer.key;

  // What ends it: the move (counted on the medium it left), a drop, a repoint, and a demotion
  // that is over without having moved the key, after which the key is a candidate again.
  f.Move("fast0", 4, TierType::SSD, /*promotion=*/false, 100);
  f.Drop("fast1");
  f.Repoint("fast2", 4, TierType::SSD);
  EXPECT_EQ(f.rules.LeavingBytes(3), 6800u);
  EXPECT_EQ(f.rules.LeavingBytes(4), 0u);
  f.Leaving("slow", false);
  f.Leaving("slow", false);
  EXPECT_EQ(f.rules.LeavingBytes(3), 6100u);
  for (int i = 3; i < 64; ++i) f.Leaving("fast" + std::to_string(i), false);
  EXPECT_EQ(f.rules.LeavingBytes(3), 0u);
  offers = window();
  f.rules.ApplyWeights(3, /*complete=*/true, &offers);
  ASSERT_EQ(offers.size(), 61u + 64u);
  for (size_t i = 0; i < 61; ++i) EXPECT_EQ(offers[i].key, "fast" + std::to_string(3 + i));
  EXPECT_EQ(offers[61].key, "slow");

  // Emptying the pool forgets what was leaving.
  f.Leaving("fast3", true);
  f.Clear();
  EXPECT_EQ(f.rules.LeavingBytes(3), 0u);
}

// One fetch gives the pass what it still has to free: a budget of many small keys is not
// handed out 64 at a time, each fetch a walk of the class's order with the lock held.
TEST(PoolRules, AFetchHandsTheFastAgeingKeysThePassStillNeeds) {
  Fixture f;
  ASSERT_TRUE(
      f.rules.SetTableJson("kv", R"({"rules": {"10": {"weight": 2}, "30": {"weight": 8}}})"));
  for (int i = 0; i < 1000; ++i) f.Store("kv", "far" + std::to_string(i), 30, /*backend=*/3);
  for (int i = 0; i < 1000; ++i) f.Store("kv", "near" + std::to_string(i), 10, /*backend=*/3);
  f.now += 100 * kSecond;  // class 30 scores 800 s, class 10 200 s
  const auto window = [] {
    std::vector<EvictionOffer> offers;
    for (int i = 0; i < 64; ++i) offers.push_back({"plain" + std::to_string(i), 100, 150000});
    return offers;
  };
  // 100 bytes a key: 30,000 bytes are 300 keys, all of class 30, the highest scores.
  auto offers = window();
  f.rules.ApplyWeights(3, /*complete=*/false, &offers, /*need_bytes=*/30000);
  ASSERT_EQ(offers.size(), 300u);
  for (size_t i = 0; i < 300; ++i) EXPECT_EQ(offers[i].key, "far" + std::to_string(i));
  // More than class 30 holds: class 30 whole, then class 10 (100 s x 2 = 200 s, still above
  // the window's 150 s), in score order.
  offers = window();
  f.rules.ApplyWeights(3, /*complete=*/false, &offers, /*need_bytes=*/150000);
  ASSERT_EQ(offers.size(), 1500u);
  for (size_t i = 0; i < 1000; ++i) EXPECT_EQ(offers[i].key, "far" + std::to_string(i));
  for (size_t i = 1000; i < 1500; ++i) EXPECT_EQ(offers[i].key, "near" + std::to_string(i - 1000));
  // Without a need the fetch is what it was: as many as the window holds.
  offers = window();
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(offers.size(), 64u);
}

TEST(PoolRules, AWeightedPassLooksAtNoKeyOfAnotherMedium) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("kv", R"({"rules": {"0": {"weight": 4}}})"));
  for (int i = 0; i < 30000; ++i) {
    f.Store("kv", "below" + std::to_string(i), 0, /*backend=*/4, TierType::SSD);
  }
  f.now += kSecond;
  for (int i = 0; i < 100; ++i) f.Store("kv", "here" + std::to_string(i), 0, /*backend=*/3);
  f.now += 100 * kSecond;
  // The medium's window: as many keys of no class as a pass is handed of the classes at the
  // least, idle 400 s down to 300 s.  The class's keys on the medium score 100 s x 4 = 400 s:
  // the window's first key ties with them, the others wait for the class's keys left behind.
  const int limit = static_cast<int>(kClassKeysAPass);
  std::vector<EvictionOffer> offers;
  for (int i = 0; i < limit; ++i) {
    offers.push_back({"window" + std::to_string(i), 100, 400000 - i * 100000 / (limit - 1)});
  }
  const uint64_t before = f.rules.KeysWeighedForTest();
  f.rules.ApplyWeights(3, /*complete=*/false, &offers);
  EXPECT_EQ(offers.size(), static_cast<size_t>(limit) + 1) << "the class's keys and window0";
  EXPECT_EQ(offers.front().key, "window0");
  EXPECT_EQ(f.rules.KeysWeighedForTest() - before, static_cast<uint64_t>(limit) + 1)
      << "the keys taken and the first one left";
}

// ---- The marks of a medium and the walk of them (review of 2026-12-18) ----
//
// Every mark of a key as leaving a medium, of a class or not, is kept in the order the
// marks were made.  A pass walks them to ask the medium what it still holds; the walk is
// of the marks there were when it began, whatever happens to the keys meanwhile.

using LeavingMarks = std::vector<std::pair<std::string, uint64_t>>;

std::set<std::string> NamesOf(const LeavingMarks& keys) {
  std::set<std::string> names;
  for (const auto& mark : keys) names.insert(mark.first);
  return names;
}

void MarkOfAClass(Fixture* f, const std::string& key, uint32_t tag = 7) {
  f->Store("state", key, tag, 0, TierType::DRAM, 4096);
  f->Leaving(key, true);
}

void MarkOfNoClass(Fixture* f, const std::string& key) {
  f->StorePlain(key, 0, TierType::DRAM, 4096);
  std::lock_guard<std::mutex> hold(f->lock);
  f->rules.OnPlainLeaving(key, 0, 4096);
}

// Walks medium 0 to the end, `most` marks a call, running `between(call)` after every call
// that says there is more.  Returns the number of calls.
size_t WalkLeaving(Fixture* f, size_t most, LeavingMarks* keys,
                   const std::function<void(size_t)>& between = {}) {
  PoolRules::LeavingCursor cursor;
  size_t calls = 0;
  for (bool more = true; more && calls < 64;) {
    more = f->rules.LeavingKeys(0, most, &cursor, keys);
    ++calls;
    if (more && between) between(calls);
  }
  return calls;
}

// Every key is used after every call, returned or not (a use gives a key a new number in
// its class's order): each mark is returned once, in as many calls as the marks need, and
// no call looks at more than it was allowed.
TEST(PoolRulesLeaving, AWalkMeetsEachMarkOnceWhateverIsUsed) {
  constexpr int kMarks = 9000;
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"default":{"weight":2}})"));
  for (int i = 0; i < kMarks; ++i) MarkOfAClass(&f, "k" + std::to_string(i));
  LeavingMarks keys;
  const size_t calls = WalkLeaving(&f, 4096, &keys, [&](size_t) {
    for (int i = 0; i < kMarks; ++i) f.Access("k" + std::to_string(i), i % 2 == 0, 4096);
  });
  EXPECT_EQ(keys.size(), static_cast<size_t>(kMarks));
  EXPECT_EQ(NamesOf(keys).size(), static_cast<size_t>(kMarks));
  EXPECT_EQ(calls, 3u);
  EXPECT_LE(f.rules.MostWeighedInAHoldForTest(), 4096u);
  EXPECT_EQ(f.rules.LeavingBytes(0), uint64_t{kMarks} * 4096);
  for (const auto& [key, bytes] : keys) ASSERT_EQ(bytes, 4096u) << key;
}

// A change of class in either direction, or of pool, between two calls: keys already
// returned and keys not yet reached.  Each mark is returned once (keys given a class the
// walk had passed were missed, and their bytes were sent a second time).
TEST(PoolRulesLeaving, AClassOrPoolChangeDuringAWalkChangesNothing) {
  constexpr int kMarks = 9000;
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"default":{"weight":2}})"));
  ASSERT_TRUE(f.rules.SetTableJson("other", R"({"default":{"weight":3}})"));
  for (int i = 0; i < kMarks; ++i) MarkOfAClass(&f, "k" + std::to_string(i));
  const auto range = [](int from, int to) {
    std::vector<std::string> names;
    for (int i = from; i < to; ++i) names.push_back("k" + std::to_string(i));
    return names;
  };
  LeavingMarks keys;
  WalkLeaving(&f, 4096, &keys, [&](size_t call) {
    if (call != 1) return;
    EXPECT_EQ(f.rules.Retag("state", range(0, 1000), {6}), 1000u);     // returned, to before
    EXPECT_EQ(f.rules.Retag("state", range(1000, 2000), {8}), 1000u);  // returned, to after
    EXPECT_EQ(f.rules.Retag("state", range(5000, 6000), {6}), 1000u);  // not yet, to before
    EXPECT_EQ(f.rules.Retag("state", range(6000, 7000), {8}), 1000u);  // not yet, to after
    EXPECT_EQ(f.rules.Retag("other", range(7000, 7500), {7}), 500u);   // not yet, another pool
  });
  EXPECT_EQ(keys.size(), static_cast<size_t>(kMarks));
  EXPECT_EQ(NamesOf(keys).size(), static_cast<size_t>(kMarks));
  EXPECT_EQ(f.rules.LeavingBytes(0), uint64_t{kMarks} * 4096);
}

// Keys of a class and keys of none, marked in turn, and as many again of both kinds put and
// sent after every call: the walk is of the marks it began with and ends (the keys of no
// class were walked by name, and a walk never ended while new ones kept coming).
TEST(PoolRulesLeaving, ArrivalsOfBothKindsDoNotLengthenAWalk) {
  constexpr int kMarks = 6000;
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"default":{"weight":2}})"));
  int made = 0;
  const auto more_marks = [&](int count) {
    for (int i = 0; i < count; ++i, ++made) {
      if (made % 2 == 0) {
        MarkOfAClass(&f, "c" + std::to_string(made));
      } else {
        MarkOfNoClass(&f, "p" + std::to_string(made));
      }
    }
  };
  more_marks(kMarks);
  LeavingMarks keys;
  const size_t calls = WalkLeaving(&f, 4096, &keys, [&](size_t) { more_marks(kMarks); });
  LeavingMarks later;
  WalkLeaving(&f, 4096, &later);
  EXPECT_EQ(keys.size(), static_cast<size_t>(kMarks));
  EXPECT_EQ(NamesOf(keys).size(), static_cast<size_t>(kMarks));
  EXPECT_EQ(calls, 2u);
  EXPECT_EQ(NamesOf(later).size(), static_cast<size_t>(made));
  EXPECT_LE(f.rules.MostWeighedInAHoldForTest(), 4096u);
}

// A mark is gone with whatever ends it (put back, moved, dropped, a plain demotion over,
// everything cleared), and one cleared and made again between two calls is another mark:
// the next walk's, if this one had not reached it.
TEST(PoolRulesLeaving, AMarkEndsWithWhateverEndsIt) {
  Fixture f;
  ASSERT_TRUE(f.rules.SetTableJson("state", R"({"default":{"weight":2}})"));
  for (int i = 0; i < 8; ++i) MarkOfAClass(&f, "c" + std::to_string(i));
  for (int i = 0; i < 4; ++i) MarkOfNoClass(&f, "p" + std::to_string(i));
  f.Leaving("c0", false);                                     // put back
  f.Move("c1", 1, TierType::SSD, /*promotion=*/false, 4096);  // landed
  f.Drop("c2");                                               // dropped while queued
  {
    std::lock_guard<std::mutex> hold(f.lock);
    f.rules.OnPlainLeft("p0");
  }
  LeavingMarks keys;
  WalkLeaving(&f, 2, &keys, [&](size_t call) {
    if (call != 1) return;  // c3 and c4 are returned; c7 is not reached yet
    f.Leaving("c3", false);
    f.Leaving("c3", true);
    f.Leaving("c7", false);
    f.Leaving("c7", true);
  });
  EXPECT_EQ(NamesOf(keys), (std::set<std::string>{"c3", "c4", "c5", "c6", "p1", "p2", "p3"}));
  EXPECT_EQ(keys.size(), 7u);
  EXPECT_LE(f.rules.MostWeighedInAHoldForTest(), 2u);
  EXPECT_EQ(f.rules.StillLeaving(0, {"c0", "c1", "c2", "c3", "c7", "p0", "p1", "nobody"}),
            (std::vector<bool>{false, false, false, true, true, false, true, false}));
  EXPECT_EQ(f.rules.StillLeaving(1, {"c3", "p1"}), (std::vector<bool>{false, false}));
  LeavingMarks later;
  WalkLeaving(&f, 4096, &later);
  EXPECT_EQ(NamesOf(later),
            (std::set<std::string>{"c3", "c4", "c5", "c6", "c7", "p1", "p2", "p3"}));
  f.Clear();
  LeavingMarks none;
  WalkLeaving(&f, 4096, &none);
  EXPECT_TRUE(none.empty());
  EXPECT_EQ(f.rules.LeavingBytes(0), 0u);
}

}  // namespace
}  // namespace mori::umbp
