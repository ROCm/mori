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

// Pool rules in a cluster, without a GPU or an RDMA device:
//   ClusterStateDocument   several nodes' state documents written as one
//   ClusterPoolRules       the master's end and a node's end, wired to each other directly
//   ClusterPoolRulesRpc    the same two over gRPC: a real MasterServer and real
//                          MasterClients, and a master that predates the exchange
// The nodes here are a PoolRules with the part of a pool it works beside (a
// key table and its lock), as in test_pool_rules.cpp.  Whole PoolClients are
// in test_pool_rules_cluster.cpp.

#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/server_builder.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "pool_rules_state_reader.h"
#include "umbp.grpc.pb.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/cluster_pool_rules.h"
#include "umbp/distributed/master/master_client.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/pool/pool_rules.h"
#include "umbp/distributed/pool/pool_rules_follower.h"
#include "umbp/distributed/pool/pool_rules_state.h"

namespace mori::umbp {
namespace {

using google::protobuf::Struct;
using google::protobuf::Value;

const char kWeighted[] = R"({"policy": "tuned", "rules": {"2": {"weight": 8, "demote": false}}})";

// ---------------------------------------------------------------------------
//  The cluster's state document
// ---------------------------------------------------------------------------

// One node's document with one class of pool "kv", written by the code a node
// writes it with.
std::string NodeDocument(double now_unix_s, int64_t started_unix_s,
                         const PoolClassCounters& counters, uint32_t tag = 2,
                         const PoolRuleTable& table = {}) {
  PoolRulesState state;
  state.now_unix_s = now_unix_s;
  state.started_unix_s = started_unix_s;
  state.pools.push_back({"kv", table, {{tag, counters}}});
  state.eviction.push_back({"dram", TierType::DRAM, 0.95, 0.9});
  return PoolRulesStateJson(state);
}

TEST(ClusterStateDocument, CountsAddAndTheMeanIsOverAllDroppedKeys) {
  PoolClassCounters a;
  a.declared = 5;
  a.admitted = 4;
  a.admitted_bytes = 400;
  a.reads = 3;
  a.reads_by_tier["DRAM"] = {3, 300};
  a.reuse_by_idle[0] = 2;
  a.reuse_by_idle[3] = 1;
  a.dropped = 1;
  a.residency_s = 10.0;  // one key that stayed 10 s
  a.live["DRAM"] = {3, 300};
  PoolClassCounters b;
  b.declared = 7;
  b.admitted = 7;
  b.admitted_bytes = 700;
  b.reads = 2;
  b.reads_by_tier["DRAM"] = {1, 100};
  b.reads_by_tier["SSD"] = {1, 100};
  b.reuse_by_idle[3] = 4;
  b.dropped = 3;
  b.residency_s = 6.0;  // three keys that stayed 2 s each
  b.live["DRAM"] = {2, 200};
  b.live["SSD"] = {2, 200};

  PoolRulesClusterState cluster;
  cluster.nodes.push_back({"a", 0, NodeDocument(100.0, 50, a), 0.5});
  cluster.nodes.push_back({"b", 0, NodeDocument(101.0, 60, b), 0.25});
  const std::string json = PoolRulesClusterStateJson(cluster);

  EXPECT_EQ(ClassNumber(json, "kv", "2", {"declared"}), 12) << json;
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"admitted_bytes"}), 1100);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"reads"}), 5);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"reads_by_tier", "DRAM"}), 4);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"reads_by_tier", "SSD"}), 1);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"read_bytes_by_tier", "DRAM"}), 400);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"live", "DRAM", "keys"}), 5);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"live", "DRAM", "bytes"}), 500);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"live", "SSD", "keys"}), 2);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"dropped"}), 4);
  // (10 + 2 + 2 + 2) / 4, not the mean of the two nodes' means (6).
  EXPECT_DOUBLE_EQ(ClassNumber(json, "kv", "2", {"mean_residency_s"}), 4.0);
  const Struct root = ParsedState(json);
  const Value* reuse = StateValue(root, {"pools", "kv", "classes", "2", "reuse_by_idle"});
  ASSERT_NE(reuse, nullptr);
  ASSERT_EQ(reuse->list_value().values_size(), static_cast<int>(kPoolRuleAgeBuckets));
  EXPECT_EQ(reuse->list_value().values(0).number_value(), 2);
  EXPECT_EQ(reuse->list_value().values(3).number_value(), 5);
  // The bucket edges are the document's, not a count: they are not added.
  const Value* edges = StateValue(root, {"idle_bucket_upper_s"});
  ASSERT_NE(edges, nullptr);
  EXPECT_EQ(edges->list_value().values(1).number_value(), 2);
}

TEST(ClusterStateDocument, AClassOnOneNodeOnlyIsInTheSumAsItIs) {
  PoolClassCounters a;
  a.admitted = 4;
  PoolClassCounters b;
  b.admitted = 9;
  b.dropped = 2;
  b.residency_s = 5.0;
  PoolRulesClusterState cluster;
  cluster.nodes.push_back({"a", 0, NodeDocument(100.0, 50, a, /*tag=*/2), 0.0});
  cluster.nodes.push_back({"b", 0, NodeDocument(100.0, 50, b, /*tag=*/7), 0.0});
  const std::string json = PoolRulesClusterStateJson(cluster);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"admitted"}), 4) << json;
  EXPECT_EQ(ClassNumber(json, "kv", "7", {"admitted"}), 9);
  EXPECT_DOUBLE_EQ(ClassNumber(json, "kv", "7", {"mean_residency_s"}), 2.5);
  EXPECT_DOUBLE_EQ(ClassNumber(json, "kv", "2", {"mean_residency_s"}), 0.0);
}

TEST(ClusterStateDocument, ACountALaterVersionAddsIsSummedWithNoChangeHere) {
  // Two documents of a version to come: a count this code has no name for, a
  // nested one, and a list longer on one node than on the other.
  const auto document = [](int n) {
    return R"({"now_unix_s": 10, "started_unix_s": 1, "pools": {"kv": {"table": {}, "classes":
              {"2": {"dropped": 0, "mean_residency_s": 0, "future": )" +
           std::to_string(n) + R"(, "by_cause": {"full": )" + std::to_string(n * 10) +
           R"(}, "histogram": [)" + (n == 1 ? "1, 1" : "1, 1, 1") + R"(]}}}}})";
  };
  PoolRulesClusterState cluster;
  cluster.nodes.push_back({"a", 0, document(1), 0.0});
  cluster.nodes.push_back({"b", 0, document(2), 0.0});
  const std::string json = PoolRulesClusterStateJson(cluster);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"future"}), 3) << json;
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"by_cause", "full"}), 30);
  const Struct root = ParsedState(json);
  const Value* histogram = StateValue(root, {"pools", "kv", "classes", "2", "histogram"});
  ASSERT_NE(histogram, nullptr);
  ASSERT_EQ(histogram->list_value().values_size(), 3);
  EXPECT_EQ(histogram->list_value().values(0).number_value(), 2);
  EXPECT_EQ(histogram->list_value().values(2).number_value(), 1);
}

TEST(ClusterStateDocument, ShowsTheClustersTableAndANodesOwnWhereThereIsNone) {
  PoolRuleTable clusters;
  ASSERT_TRUE(ParsePoolRuleTable(kWeighted, &clusters, nullptr));
  clusters.version = 77;
  PoolRuleTable local;  // what a node runs for a pool the cluster has no table for
  local.version = 3;
  PoolRuleTable other = local;
  other.fallback.retain_s = 60;

  const auto document = [](const PoolRuleTable& kv, const PoolRuleTable& state) {
    PoolRulesState node;
    node.now_unix_s = 10;
    node.pools.push_back({"kv", kv, {{2, PoolClassCounters{}}}});
    node.pools.push_back({"state", state, {{1, PoolClassCounters{}}}});
    return PoolRulesStateJson(node);
  };
  PoolRulesClusterState cluster;
  cluster.generation = 77;
  cluster.tables["kv"] = clusters;
  cluster.tables["unused"] = PoolRuleTable{};  // a table for a pool no node has named
  // Node b has not taken the cluster's table for kv yet: what is shown is the
  // cluster's all the same, and the node's generation says it is behind.
  cluster.nodes.push_back({"a", 77, document(clusters, local), 0.0});
  cluster.nodes.push_back({"b", 0, document(PoolRuleTable{}, local), 0.0});
  std::string json = PoolRulesClusterStateJson(cluster);
  EXPECT_EQ(StateNumber(json, {"generation"}), 77) << json;
  EXPECT_EQ(StateNumber(json, {"pools", "kv", "table", "version"}), 77);
  EXPECT_EQ(StateNumber(json, {"pools", "kv", "table", "rules", "2", "weight"}), 8);
  EXPECT_FALSE(StateHas(json, {"pools", "kv", "table", "split"}));
  EXPECT_EQ(StateNumber(json, {"nodes", "a", "generation"}), 77);
  EXPECT_EQ(StateNumber(json, {"nodes", "b", "generation"}), 0);
  // The pool without a cluster table: the nodes agree, so it is theirs.
  EXPECT_EQ(StateNumber(json, {"pools", "state", "table", "version"}), 3);
  EXPECT_FALSE(StateHas(json, {"pools", "state", "table", "split"}));
  // The pool no node has named is listed with its table and no class.
  EXPECT_TRUE(StateHas(json, {"pools", "unused", "table"}));
  EXPECT_TRUE(StateHas(json, {"pools", "unused", "classes"}));

  // The nodes disagree on it: the first one's, marked.
  cluster.nodes[1].state_json = document(PoolRuleTable{}, other);
  json = PoolRulesClusterStateJson(cluster);
  const Struct root = ParsedState(json);
  const Value* split = StateValue(root, {"pools", "state", "table", "split"});
  ASSERT_NE(split, nullptr) << json;
  EXPECT_TRUE(split->bool_value());
  EXPECT_EQ(StateNumber(json, {"pools", "state", "table", "default", "retain_s"}), 0);
}

TEST(ClusterStateDocument, ItsTimesSayHowOldTheSumIsAndWhenItLostHistory) {
  PoolRulesClusterState cluster;
  cluster.now_unix_s = 500.0;
  cluster.nodes.push_back({"a", 4, NodeDocument(100.0, 50, {}), 0.5});
  cluster.nodes.push_back({"b", 4, NodeDocument(97.0, 60, {}), 3.5});
  cluster.nodes.push_back({"quiet", 4, "", 0.0});    // follows the tables, has no state
  cluster.nodes.push_back({"broken", 4, "{", 0.0});  // a document that cannot be read
  std::string json = PoolRulesClusterStateJson(cluster);
  EXPECT_EQ(StateNumber(json, {"now_unix_s"}), 97) << json;  // the oldest document
  EXPECT_EQ(StateNumber(json, {"started_unix_s"}), 60);      // the last counters to begin
  EXPECT_EQ(StateNumber(json, {"nodes", "b", "now_unix_s"}), 97);
  EXPECT_EQ(StateNumber(json, {"nodes", "b", "started_unix_s"}), 60);
  EXPECT_EQ(StateNumber(json, {"nodes", "b", "age_s"}), 3.5);
  EXPECT_EQ(StateNumber(json, {"nodes", "quiet", "generation"}), 4);
  EXPECT_FALSE(StateHas(json, {"nodes", "quiet", "now_unix_s"}));
  EXPECT_TRUE(StateHas(json, {"nodes", "broken", "unreadable"}));
  // Watermarks are each node's own.
  EXPECT_EQ(StateNumber(json, {"eviction_watermarks", "a:dram", "high"}), 0.95);
  EXPECT_EQ(StateNumber(json, {"eviction_watermarks", "b:dram", "low"}), 0.9);

  // A node that left after it had reported: the sum fell, and the start says so.
  cluster.last_loss_unix_s = 90;
  json = PoolRulesClusterStateJson(cluster);
  EXPECT_EQ(StateNumber(json, {"started_unix_s"}), 90) << json;

  // No node has sent a document: the master's own clock.
  PoolRulesClusterState empty;
  empty.now_unix_s = 500.0;
  json = PoolRulesClusterStateJson(empty);
  EXPECT_EQ(StateNumber(json, {"now_unix_s"}), 500) << json;
  EXPECT_TRUE(StateHas(json, {"pools"}));
  EXPECT_TRUE(StateHas(json, {"nodes"}));
}

// ---------------------------------------------------------------------------
//  The master's end and a node's end, wired directly
// ---------------------------------------------------------------------------

// A node: its rules beside a key table, and its follower.  The clock of the
// follower is the test's.
struct Node {
  explicit Node(std::string name)
      : id(std::move(name)), rules(&lock, &keys), follower(&rules, [this] {
          return rules.StateJson({{"dram", TierType::DRAM, 0.95, 0.9}});
        }) {
    follower.SetClockForTest([this] { return now_ms; });
  }

  // One exchange with `master`, as a heartbeat makes it.
  void Sync(ClusterPoolRules* master) {
    follower.Apply(master->Exchange(id, follower.Report()));
    now_ms += PoolRulesFollower::kStateGapMs;  // the next heartbeat carries the state again
  }
  // A put that names its class, a read and a drop, as PeerPool runs them.
  void Store(const std::string& pool, const std::string& key, uint32_t tag, uint64_t bytes = 100) {
    std::lock_guard<std::mutex> hold(lock);
    const auto decision = rules.OnPut(pool, tag, bytes);
    if (!decision.admit) return;
    PoolPlacedKey& placed = *keys.try_emplace(key).first;
    rules.OnStored(&placed, decision.cls, /*backend_id=*/0, TierType::DRAM, bytes);
    placed.second.backend_id = 0;
  }
  void Read(const std::string& key, uint64_t bytes = 100) {
    std::lock_guard<std::mutex> hold(lock);
    auto placed = keys.find(key);
    if (placed != keys.end()) rules.OnAccess(&*placed, /*read=*/true, bytes);
  }
  void Drop(const std::string& key) {
    std::lock_guard<std::mutex> hold(lock);
    auto placed = keys.find(key);
    if (placed == keys.end()) return;
    rules.OnDropped(&*placed);
    keys.erase(placed);
  }
  PoolRuleTable Table(const std::string& pool) const {
    const PoolRuleTables tables = rules.Tables();
    auto it = tables.find(pool);
    return it == tables.end() ? PoolRuleTable{} : it->second;
  }

  const std::string id;
  int64_t now_ms = 1'000'000;
  std::mutex lock;
  PoolPlacements keys;
  PoolRules rules;
  PoolRulesFollower follower;
};

// A master on a clock the test moves.  It starts far past the real one, which
// the nodes' counters start on: a node that leaves is then the last thing that
// happened to the sum.
struct Master {
  explicit Master(int64_t start_unix_ms = 4'000'000'000'000) : now_ms(start_unix_ms) {
    rules.SetClockForTest([this] { return now_ms; });
  }
  int64_t now_ms;
  ClusterPoolRules rules;
};

TEST(ClusterPoolRules, AWriteReachesEveryNodeAndOneThatJoinsLater) {
  Master master;
  Node a("a"), b("b");
  a.Sync(&master.rules);
  b.Sync(&master.rules);
  EXPECT_EQ(master.rules.Generation(), 0u);
  EXPECT_EQ(a.follower.Generation(), 0u);
  EXPECT_FALSE(a.rules.Active()) << "a cluster without tables costs a node nothing";

  std::string error;
  ASSERT_TRUE(master.rules.SetTable("kv", kWeighted, &error)) << error;
  const uint64_t generation = master.rules.Generation();
  EXPECT_EQ(generation, static_cast<uint64_t>(master.now_ms)) << "a generation is a time";
  EXPECT_EQ(a.Table("kv").version, 0u) << "not before the node's next exchange";

  a.Sync(&master.rules);
  b.Sync(&master.rules);
  for (Node* node : {&a, &b}) {
    EXPECT_EQ(node->follower.Generation(), generation) << node->id;
    EXPECT_EQ(node->Table("kv").version, generation) << "every node shows the master's number";
    EXPECT_DOUBLE_EQ(node->Table("kv").For(2).weight, 8.0);
    EXPECT_FALSE(node->Table("kv").For(2).demote);
    EXPECT_TRUE(node->rules.Weighted());
  }

  // A node that joins afterwards has it after its first exchange.
  Node late("late");
  late.Sync(&master.rules);
  EXPECT_EQ(late.follower.Generation(), generation);
  EXPECT_DOUBLE_EQ(late.Table("kv").For(2).weight, 8.0);

  // A second pool: the first one's table stays, under its own version.
  master.now_ms += 5;
  ASSERT_TRUE(master.rules.SetTable("state", R"({"rules": {"9": {"admit": false}}})", &error));
  a.Sync(&master.rules);
  EXPECT_EQ(a.follower.Generation(), master.rules.Generation());
  EXPECT_EQ(a.Table("kv").version, generation);
  EXPECT_EQ(a.Table("state").version, master.rules.Generation());
  EXPECT_FALSE(a.Table("state").For(9).admit);
  EXPECT_GT(master.rules.Generation(), generation);
}

TEST(ClusterPoolRules, ATableThatCannotBeTakenChangesNothing) {
  Master master;
  Node a("a");
  std::string error;
  ASSERT_TRUE(master.rules.SetTable("kv", kWeighted, &error)) << error;
  const uint64_t generation = master.rules.Generation();
  a.Sync(&master.rules);

  for (const char* bad :
       {"{", R"({"default": {"weight": 0}})", R"({"rules": {"x": {}}})", R"({"version": 9})"}) {
    error.clear();
    EXPECT_FALSE(master.rules.SetTable("kv", bad, &error)) << bad;
    EXPECT_FALSE(error.empty()) << bad;
  }
  EXPECT_FALSE(master.rules.SetTable("", "{}", &error));
  EXPECT_NE(error.find("a pool needs a name"), std::string::npos) << error;
  EXPECT_EQ(master.rules.Generation(), generation);
  a.Sync(&master.rules);
  EXPECT_EQ(a.follower.Generation(), generation);
  EXPECT_DOUBLE_EQ(a.Table("kv").For(2).weight, 8.0);
}

TEST(ClusterPoolRules, GenerationsGrowWhateverTheClockDoes) {
  Master master;
  std::string error;
  ASSERT_TRUE(master.rules.SetTable("kv", "{}", &error)) << error;
  const uint64_t first = master.rules.Generation();
  // Two more writes in the same millisecond, and one after the clock stepped back.
  ASSERT_TRUE(master.rules.SetTable("kv", kWeighted, &error));
  ASSERT_TRUE(master.rules.SetTable("state", "{}", &error));
  EXPECT_EQ(master.rules.Generation(), first + 2);
  master.now_ms -= 60'000;
  ASSERT_TRUE(master.rules.SetTable("kv", "{}", &error));
  EXPECT_EQ(master.rules.Generation(), first + 3);
  Node a("a");
  a.Sync(&master.rules);
  EXPECT_EQ(a.Table("kv").version, first + 3);
  EXPECT_EQ(a.Table("state").version, first + 2);
}

TEST(ClusterPoolRules, ANodeKeepsItsOwnTableForAPoolTheClusterHasNone) {
  Master master;
  Node a("a");
  // From the node's start-up file, say.
  std::string error;
  ASSERT_TRUE(a.rules.SetTableJson("scratch", R"({"default": {"retain_s": 30}})", &error));
  ASSERT_TRUE(a.rules.SetTableJson("kv", R"({"default": {"retain_s": 5}})", &error));
  ASSERT_TRUE(master.rules.SetTable("kv", kWeighted, &error)) << error;
  a.Sync(&master.rules);
  EXPECT_EQ(a.Table("scratch").For(0).retain_s, 30u) << "not the cluster's: left alone";
  EXPECT_EQ(a.Table("scratch").version, 1u);
  EXPECT_EQ(a.Table("kv").For(0).retain_s, 0u) << "the cluster's replaced the node's";
  EXPECT_EQ(a.Table("kv").version, master.rules.Generation());
}

TEST(ClusterPoolRules, AMasterThatRestartsLearnsTheTablesFromANode) {
  auto first = std::make_unique<Master>();
  Node a("a"), b("b");
  std::string error;
  ASSERT_TRUE(first->rules.SetTable("kv", kWeighted, &error)) << error;
  ASSERT_TRUE(first->rules.SetTable("state", R"({"rules": {"9": {"admit": false}}})", &error));
  const uint64_t generation = first->rules.Generation();
  a.Sync(&first->rules);
  b.Sync(&first->rules);
  const uint64_t kv_version = a.Table("kv").version;
  ASSERT_LT(kv_version, generation);
  // Node a also has a table of its own, which is not the cluster's to learn.
  ASSERT_TRUE(a.rules.SetTableJson("scratch", "{}", &error));
  const int64_t later = first->now_ms + 60'000;
  first.reset();

  Master second(later);
  EXPECT_EQ(second.rules.Generation(), 0u);
  // The first exchange tells the master that the node runs tables it does not
  // know; it asks, and the next one brings them.
  a.Sync(&second.rules);
  EXPECT_EQ(second.rules.Generation(), 0u);
  a.Sync(&second.rules);
  EXPECT_GT(second.rules.Generation(), generation);
  EXPECT_EQ(a.follower.Generation(), second.rules.Generation());

  // What it learnt is what was written: a new node gets both tables, under
  // the versions they had, and not the first node's own.  The other node of
  // before is asked too before it is given anything, and has nothing new.
  Node late("late");
  late.Sync(&second.rules);
  b.Sync(&second.rules);
  b.Sync(&second.rules);
  EXPECT_EQ(second.rules.Generation(), a.follower.Generation()) << "nothing new: no new generation";
  for (Node* node : {&a, &b, &late}) {
    EXPECT_EQ(node->follower.Generation(), second.rules.Generation()) << node->id;
    EXPECT_DOUBLE_EQ(node->Table("kv").For(2).weight, 8.0) << node->id;
    EXPECT_FALSE(node->Table("state").For(9).admit) << node->id;
    EXPECT_EQ(node->Table("kv").version, kv_version) << "a table that did not change keeps it";
    EXPECT_EQ(node->Table("state").version, generation) << node->id;
  }
  EXPECT_EQ(late.rules.Tables().count("scratch"), 0u);
  EXPECT_EQ(a.rules.Tables().count("scratch"), 1u);

  // And the numbering goes on from there.
  const uint64_t learnt = second.rules.Generation();
  ASSERT_TRUE(second.rules.SetTable("kv", "{}", &error));
  EXPECT_GT(second.rules.Generation(), learnt);
  for (Node* node : {&a, &b, &late}) {
    node->Sync(&second.rules);
    EXPECT_EQ(node->follower.Generation(), second.rules.Generation()) << node->id;
    EXPECT_DOUBLE_EQ(node->Table("kv").For(2).weight, 1.0) << node->id;
    EXPECT_FALSE(node->Table("state").For(9).admit) << "the other pool's table stays";
  }
}

TEST(ClusterPoolRules, AWriteBeforeARestartedMasterHeardItsNodesLosesNoPool) {
  auto first = std::make_unique<Master>();
  Node a("a"), b("b");
  std::string error;
  ASSERT_TRUE(first->rules.SetTable("kv", kWeighted, &error)) << error;
  ASSERT_TRUE(first->rules.SetTable("state", R"({"rules": {"9": {"admit": false}}})", &error));
  const uint64_t state_version = first->rules.Generation();
  a.Sync(&first->rules);
  b.Sync(&first->rules);
  const int64_t later = first->now_ms + 60'000;
  first.reset();

  // A table for one pool is written to the new master before it has heard
  // from any node: it knows of that pool and not of the other.
  Master second(later);
  ASSERT_TRUE(second.rules.SetTable("kv", R"({"default": {"retain_s": 77}})", &error)) << error;
  // A node of before is asked what it runs before it is given anything; a new
  // one is given what the master has.
  a.Sync(&second.rules);
  EXPECT_DOUBLE_EQ(a.Table("kv").For(2).weight, 8.0) << "asked first";
  Node late("late");
  late.Sync(&second.rules);
  EXPECT_EQ(late.Table("kv").For(0).retain_s, 77u);
  EXPECT_EQ(late.rules.Tables().count("state"), 0u) << "the master does not know of it yet";

  // The node tells: the master keeps its own newer table for the pool it was
  // written, learns the other, and every node has both.
  a.Sync(&second.rules);
  late.Sync(&second.rules);
  b.Sync(&second.rules);
  b.Sync(&second.rules);
  for (Node* node : {&a, &b, &late}) {
    EXPECT_EQ(node->follower.Generation(), second.rules.Generation()) << node->id;
    EXPECT_EQ(node->Table("kv").For(0).retain_s, 77u) << node->id;
    EXPECT_DOUBLE_EQ(node->Table("kv").For(2).weight, 1.0) << "not the table of before";
    EXPECT_FALSE(node->Table("state").For(9).admit) << node->id;
    EXPECT_EQ(node->Table("state").version, state_version) << node->id;
  }
  // Settled: another round changes no generation.
  const uint64_t settled = second.rules.Generation();
  for (int round = 0; round < 2; ++round) {
    for (Node* node : {&a, &b, &late}) node->Sync(&second.rules);
  }
  EXPECT_EQ(second.rules.Generation(), settled);
}

TEST(ClusterPoolRules, TheNewestTableWinsWhenNodesDisagreeAfterAMasterRestart) {
  auto first = std::make_unique<Master>();
  Node a("a"), b("b");
  std::string error;
  ASSERT_TRUE(first->rules.SetTable("kv", kWeighted, &error)) << error;
  a.Sync(&first->rules);
  b.Sync(&first->rules);
  // The master goes down after a second write that only node a has taken.
  first->now_ms += 10;
  ASSERT_TRUE(first->rules.SetTable("kv", R"({"default": {"retain_s": 77}})", &error)) << error;
  const uint64_t newest = first->rules.Generation();
  a.Sync(&first->rules);
  ASSERT_LT(b.Table("kv").version, newest);
  const int64_t later = first->now_ms + 60'000;
  first.reset();

  // The node with the older table is the first the new master hears.
  Master second(later);
  b.Sync(&second.rules);
  b.Sync(&second.rules);
  EXPECT_DOUBLE_EQ(b.Table("kv").For(2).weight, 8.0);
  // Then the one with the newer table: its write wins, on both.
  a.Sync(&second.rules);
  a.Sync(&second.rules);
  b.Sync(&second.rules);
  for (Node* node : {&a, &b}) {
    EXPECT_EQ(node->follower.Generation(), second.rules.Generation()) << node->id;
    EXPECT_EQ(node->Table("kv").For(0).retain_s, 77u) << node->id;
    EXPECT_EQ(node->Table("kv").version, newest) << node->id;
  }
}

TEST(ClusterPoolRules, ANodeGivenTablesWithoutAPoolItHasFromTheClusterKeepsItAndSaysSo) {
  Master master;
  Node a("a");
  std::string error;
  ASSERT_TRUE(master.rules.SetTable("kv", kWeighted, &error)) << error;
  ASSERT_TRUE(master.rules.SetTable("state", R"({"rules": {"9": {"admit": false}}})", &error));
  a.Sync(&master.rules);
  const uint64_t state_version = a.Table("state").version;

  // A table is replaced, never taken away: tables that name one pool less
  // come from a master that lost it.
  PoolRuleTables fewer;
  ASSERT_TRUE(ParsePoolRuleTable(R"({"default": {"retain_s": 77}})", &fewer["kv"], &error));
  fewer["kv"].version = master.rules.Generation() + 10;
  a.follower.Apply({fewer["kv"].version, PoolRuleTablesJson(fewer), false});
  EXPECT_EQ(a.Table("kv").For(0).retain_s, 77u);
  EXPECT_FALSE(a.Table("state").For(9).admit) << "kept";
  // Its next report tells of both, under their versions.
  const PoolRulesReport report = a.follower.Report();
  PoolRuleTables told;
  ASSERT_TRUE(ParsePoolRuleTables(report.tables_json, &told, &error, PoolRuleTableForm::kPrinted))
      << report.tables_json;
  ASSERT_EQ(told.size(), 2u);
  EXPECT_EQ(told.at("state").version, state_version);
  EXPECT_FALSE(told.at("state").For(9).admit);
  EXPECT_TRUE(a.follower.Report().tables_json.empty()) << "told once";

  // A master that hears of a pool it has no table for takes it, from any node.
  Master other(master.now_ms + 60'000);
  ASSERT_TRUE(other.rules.SetTable("kv", "{}", &error));
  const uint64_t before = other.rules.Generation();
  const PoolRulesUpdate update = other.rules.Exchange("a", {before, "", report.tables_json});
  EXPECT_GT(update.generation, before);
  PoolRuleTables now;
  ASSERT_TRUE(ParsePoolRuleTables(update.tables_json, &now, &error, PoolRuleTableForm::kPrinted));
  EXPECT_EQ(now.count("state"), 1u);
  EXPECT_EQ(now.at("kv").version, before) << "its own table for the other pool stands";
}

TEST(ClusterPoolRules, AWriteAtARestartedMasterIsTheNewerOneWhateverTheNumbersSay) {
  auto first = std::make_unique<Master>();
  Node a("a");
  std::string error;
  ASSERT_TRUE(first->rules.SetTable("kv", kWeighted, &error)) << error;
  const uint64_t old_generation = first->rules.Generation();
  a.Sync(&first->rules);
  const int64_t earlier = first->now_ms - 3'600'000;
  first.reset();

  // The new master's clock is an hour behind the old one's, and a table is
  // written to it before the node's first heartbeat arrives.
  Master second(earlier);
  ASSERT_TRUE(second.rules.SetTable("kv", R"({"default": {"retain_s": 77}})", &error)) << error;
  ASSERT_LT(second.rules.Generation(), old_generation);
  // The node's number is the higher: the master asks what it runs, keeps its
  // own table for the pool and gives it a number above the node's.
  a.Sync(&second.rules);
  EXPECT_DOUBLE_EQ(a.Table("kv").For(2).weight, 8.0) << "not yet";
  a.Sync(&second.rules);
  EXPECT_GT(second.rules.Generation(), old_generation);
  EXPECT_EQ(a.follower.Generation(), second.rules.Generation());
  EXPECT_EQ(a.Table("kv").For(0).retain_s, 77u) << "the later write, not the higher number";
  EXPECT_DOUBLE_EQ(a.Table("kv").For(2).weight, 1.0);
  EXPECT_GT(a.Table("kv").version, old_generation) << "a pool's version only grows on a node";
}

TEST(ClusterPoolRules, AnAnswerOlderThanWhatTheNodeRunsChangesNothing) {
  Master master;
  Node a("a");
  std::string error;
  ASSERT_TRUE(master.rules.SetTable("kv", "{}", &error)) << error;
  // The answer to a heartbeat that was on its way while a newer table arrived.
  const PoolRulesUpdate late = master.rules.Exchange("a", a.follower.Report());
  ASSERT_FALSE(late.tables_json.empty());
  master.now_ms += 10;
  ASSERT_TRUE(master.rules.SetTable("kv", kWeighted, &error));
  a.Sync(&master.rules);
  ASSERT_DOUBLE_EQ(a.Table("kv").For(2).weight, 8.0);
  a.follower.Apply(late);
  EXPECT_DOUBLE_EQ(a.Table("kv").For(2).weight, 8.0);
  EXPECT_EQ(a.follower.Generation(), master.rules.Generation());
}

TEST(ClusterPoolRules, TablesANodeCannotTakeLeaveItAsItWas) {
  Node a("a");
  std::string error;
  ASSERT_TRUE(a.rules.SetTableJson("kv", R"({"default": {"retain_s": 5}})", &error));
  // Both pools are refused for the one that is malformed.
  a.follower.Apply(
      {99, R"({"pools": {"kv": {"version": 99}, "state": {"default": {"weight": 0}}}})", false});
  EXPECT_EQ(a.follower.Generation(), 0u);
  EXPECT_EQ(a.Table("kv").For(0).retain_s, 5u);
  a.follower.Apply({99, "not json", false});
  EXPECT_EQ(a.follower.Generation(), 0u);
  // A generation with no tables is not one to take either.
  a.follower.Apply({99, "", false});
  EXPECT_EQ(a.follower.Generation(), 0u);
  // The node still reports what it runs, so the master sends them again.
  EXPECT_EQ(a.follower.Report().generation, 0u);
}

TEST(ClusterPoolRules, TheStateGoesAtMostOnceAGapUnlessAskedFor) {
  Node a("a");
  EXPECT_TRUE(a.follower.Report().state_json.empty()) << "no pool named: nothing to send";
  EXPECT_TRUE(a.follower.Report(/*with_state=*/true).state_json.empty());
  a.Store("kv", "k1", 2);
  EXPECT_FALSE(a.follower.Report().state_json.empty());
  EXPECT_TRUE(a.follower.Report().state_json.empty()) << "a heartbeat right after the last";
  a.now_ms += PoolRulesFollower::kStateGapMs - 1;
  EXPECT_TRUE(a.follower.Report().state_json.empty());
  EXPECT_FALSE(a.follower.Report(/*with_state=*/true).state_json.empty()) << "a read asks for it";
  a.now_ms += PoolRulesFollower::kStateGapMs;
  const std::string state = a.follower.Report().state_json;
  EXPECT_EQ(ClassNumber(state, "kv", "2", {"admitted"}), 1) << state;
}

TEST(ClusterPoolRules, TheStateIsTheNodesSummedAndANodeThatLeavesIsTakenOut) {
  Master master;
  Node a("a"), b("b"), quiet("quiet");
  // A node that has said what it runs and never sent a state.
  master.rules.Exchange("idle", PoolRulesReport{});
  std::string error;
  ASSERT_TRUE(master.rules.SetTable("kv", kWeighted, &error)) << error;
  for (Node* node : {&a, &b, &quiet}) node->Sync(&master.rules);

  for (int i = 0; i < 3; ++i) a.Store("kv", "a" + std::to_string(i), 2);
  for (int i = 0; i < 5; ++i) b.Store("kv", "b" + std::to_string(i), 2);
  b.Store("kv", "other", 7);
  a.Read("a0");
  b.Read("b0");
  b.Read("b1");
  b.Drop("b4");
  for (Node* node : {&a, &b, &quiet}) node->Sync(&master.rules);

  std::string json = master.rules.StateJson();
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"admitted"}), 8) << json;
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"reads"}), 3);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"dropped"}), 1);
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"live", "DRAM", "keys"}), 7);
  EXPECT_EQ(ClassNumber(json, "kv", "7", {"admitted"}), 1);
  EXPECT_EQ(StateNumber(json, {"pools", "kv", "table", "rules", "2", "weight"}), 8);
  EXPECT_EQ(StateNumber(json, {"generation"}), static_cast<double>(master.rules.Generation()));
  for (const char* node : {"a", "b", "quiet"}) {
    EXPECT_EQ(StateNumber(json, {"nodes", node, "generation"}),
              static_cast<double>(master.rules.Generation()))
        << node;
  }
  // A node that follows the tables and stores nothing with a class sends its
  // state too: the table it runs and no class.
  EXPECT_TRUE(StateHas(json, {"nodes", "quiet", "now_unix_s"}));
  EXPECT_EQ(StateNumber(json, {"nodes", "idle", "generation"}), 0);
  EXPECT_FALSE(StateHas(json, {"nodes", "idle", "now_unix_s"}));
  const double started = StateNumber(json, {"started_unix_s"});

  // A report without a state keeps the node's last one in the sum.
  master.rules.Exchange("a", PoolRulesReport{master.rules.Generation(), "", ""});
  EXPECT_EQ(ClassNumber(master.rules.StateJson(), "kv", "2", {"admitted"}), 8);

  // Node b leaves: its counts go, and the start of the sum moves to then.
  master.now_ms += 3'600'000;
  master.rules.Forget("b");
  json = master.rules.StateJson();
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"admitted"}), 3) << json;
  EXPECT_FALSE(StateHas(json, {"pools", "kv", "classes", "7"}));
  EXPECT_FALSE(StateHas(json, {"nodes", "b"}));
  EXPECT_EQ(StateNumber(json, {"started_unix_s"}), static_cast<double>(master.now_ms / 1000));
  EXPECT_GT(StateNumber(json, {"started_unix_s"}), started);

  // One that never sent a state had nothing in the sum: its leaving is no
  // loss of history.  Nor is the leaving of a node the master never heard of.
  master.now_ms += 3'600'000;
  master.rules.Forget("idle");
  master.rules.Forget("nobody");
  json = master.rules.StateJson();
  EXPECT_FALSE(StateHas(json, {"nodes", "idle"}));
  EXPECT_EQ(StateNumber(json, {"started_unix_s"}),
            static_cast<double>((master.now_ms - 3'600'000) / 1000));
}

TEST(ClusterPoolRules, ExchangesWritesAndReadsFromManyThreadsSettleOnTheLastWrite) {
  ClusterPoolRules master;  // on the real clock
  std::vector<std::unique_ptr<Node>> nodes;
  for (int i = 0; i < 4; ++i) nodes.push_back(std::make_unique<Node>("n" + std::to_string(i)));
  std::atomic<bool> stop{false};
  std::vector<std::thread> threads;
  // Each node stores and drops keys, heartbeats, and now and then reads the
  // cluster's state through itself.
  for (auto& owned : nodes) {
    threads.emplace_back([&master, &stop, node = owned.get()] {
      for (int i = 0; !stop.load(); ++i) {
        node->Store("kv", node->id + "-" + std::to_string(i), 2);
        if (i % 3 == 0) node->Drop(node->id + "-" + std::to_string(i / 2));
        node->Sync(&master);
        if (i % 7 == 0) {
          node->follower.Apply(master.Exchange(node->id, node->follower.Report(true)));
          master.StateJson();
        }
      }
    });
  }
  std::string error;
  for (int write = 1; write <= 200; ++write) {
    ASSERT_TRUE(master.SetTable(write % 2 == 0 ? "kv" : "state",
                                R"({"default": {"retain_s": )" + std::to_string(write) + "}}",
                                &error))
        << error;
    std::this_thread::yield();
  }
  stop = true;
  for (auto& thread : threads) thread.join();

  double admitted = 0;
  for (auto& node : nodes) {
    node->Sync(&master);
    EXPECT_EQ(node->follower.Generation(), master.Generation()) << node->id;
    EXPECT_EQ(node->Table("kv").For(0).retain_s, 200u) << node->id;
    EXPECT_EQ(node->Table("state").For(0).retain_s, 199u) << node->id;
    admitted += ClassNumber(node->rules.StateJson(), "kv", "2", {"admitted"});
  }
  EXPECT_GT(admitted, 0);
  EXPECT_EQ(ClassNumber(master.StateJson(), "kv", "2", {"admitted"}), admitted);
}

// ---------------------------------------------------------------------------
//  Over gRPC
// ---------------------------------------------------------------------------

bool WaitFor(const std::function<bool()>& done, std::chrono::milliseconds budget) {
  const auto deadline = std::chrono::steady_clock::now() + budget;
  while (std::chrono::steady_clock::now() < deadline) {
    if (done()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return done();
}

// A node that speaks to a master: rules, follower and a registered MasterClient
// with the follower bound, as PoolClient has them.  No storage and no RDMA.
struct RpcNode {
  RpcNode(const std::string& name, const std::string& master_address)
      : rules(&lock, &keys), follower(&rules, [this] { return rules.StateJson(); }), client([&] {
          UMBPMasterClientConfig config;
          config.master_address = master_address;
          config.node_id = name;
          config.node_address = "127.0.0.1";
          return config;
        }()) {
    client.SetPoolRulesFollower(&follower);
  }
  ~RpcNode() {
    client.StopHeartbeat();
    client.UnregisterSelf();
    client.SetPoolRulesFollower(nullptr);
  }
  bool Register() {
    return client.RegisterSelf({{TierType::DRAM, TierCapacity{1 << 20, 1 << 20}}}).ok();
  }
  void Store(const std::string& pool, const std::string& key, uint32_t tag) {
    std::lock_guard<std::mutex> hold(lock);
    const auto decision = rules.OnPut(pool, tag, 100);
    PoolPlacedKey& placed = *keys.try_emplace(key).first;
    rules.OnStored(&placed, decision.cls, 0, TierType::DRAM, 100);
    placed.second.backend_id = 0;
  }
  double Weight(const std::string& pool, uint32_t tag) const {
    const PoolRuleTables tables = rules.Tables();
    auto it = tables.find(pool);
    return it == tables.end() ? 0.0 : it->second.For(tag).weight;
  }

  std::mutex lock;
  PoolPlacements keys;
  PoolRules rules;
  PoolRulesFollower follower;
  MasterClient client;
};

class ClusterPoolRulesRpc : public ::testing::Test {
 protected:
  void SetUp() override {
    MasterServerConfig config;
    config.listen_address = "127.0.0.1:0";
    master_ = std::make_unique<MasterServer>(std::move(config));
    server_thread_ = std::thread([this] { master_->Run(); });
    ASSERT_TRUE(WaitFor([&] { return master_->GetBoundPort() != 0; }, std::chrono::seconds(5)));
    address_ = "127.0.0.1:" + std::to_string(master_->GetBoundPort());
  }
  void TearDown() override {
    if (master_) master_->Shutdown();
    if (server_thread_.joinable()) server_thread_.join();
  }

  std::unique_ptr<MasterServer> master_;
  std::thread server_thread_;
  std::string address_;
};

TEST_F(ClusterPoolRulesRpc, OneWriteIsEveryNodesTableAndOneReadIsTheirSum) {
  RpcNode a("a", address_), b("b", address_);
  ASSERT_TRUE(a.Register());
  ASSERT_TRUE(b.Register());
  b.client.StartHeartbeat();

  // Written through node a: a runs it when the call returns.
  std::string error;
  ASSERT_TRUE(a.client.SetPoolRules("kv", kWeighted, &error).ok());
  EXPECT_TRUE(error.empty()) << error;
  EXPECT_DOUBLE_EQ(a.Weight("kv", 2), 8.0);
  const uint64_t generation = a.follower.Generation();
  EXPECT_GT(generation, 0u);

  // Node b after its next heartbeat.
  b.client.FlushHeartbeat();
  ASSERT_TRUE(
      WaitFor([&] { return b.follower.Generation() == generation; }, std::chrono::seconds(5)));
  EXPECT_DOUBLE_EQ(b.Weight("kv", 2), 8.0);

  // A node that registers now has the table before RegisterSelf returns.
  RpcNode late("late", address_);
  ASSERT_TRUE(late.Register());
  EXPECT_EQ(late.follower.Generation(), generation);
  EXPECT_DOUBLE_EQ(late.Weight("kv", 2), 8.0);

  // A table the master refuses: the reason comes back, nothing changes.
  ASSERT_TRUE(a.client.SetPoolRules("kv", R"({"default": {"weight": -1}})", &error).ok());
  EXPECT_NE(error.find("weight"), std::string::npos) << error;
  EXPECT_EQ(a.follower.Generation(), generation);

  // One read is the sum.  The reading node's counts are as of the read; the
  // other's are those of its last heartbeat.
  for (int i = 0; i < 3; ++i) a.Store("kv", "a" + std::to_string(i), 2);
  for (int i = 0; i < 4; ++i) b.Store("kv", "b" + std::to_string(i), 2);
  std::string json;
  ASSERT_TRUE(a.client.GetPoolRulesState(&json).ok());
  EXPECT_GE(ClassNumber(json, "kv", "2", {"admitted"}), 3) << json;
  ASSERT_TRUE(b.client.GetPoolRulesState(&json).ok());
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"admitted"}), 7) << json;
  EXPECT_EQ(StateNumber(json, {"pools", "kv", "table", "version"}),
            static_cast<double>(generation));
  // What the master lists for a node is what the node last told it.  The node
  // that registered took the tables with the answer and has not spoken since.
  EXPECT_EQ(StateNumber(json, {"nodes", "a", "generation"}), static_cast<double>(generation));
  EXPECT_EQ(StateNumber(json, {"nodes", "b", "generation"}), static_cast<double>(generation));
  EXPECT_EQ(StateNumber(json, {"nodes", "late", "generation"}), 0);
  late.client.StartHeartbeat();
  late.client.FlushHeartbeat();
  EXPECT_TRUE(WaitFor(
      [&] {
        return b.client.GetPoolRulesState(&json).ok() &&
               StateNumber(json, {"nodes", "late", "generation"}) ==
                   static_cast<double>(generation);
      },
      std::chrono::seconds(5)))
      << json;

  // A node that unregisters leaves the sum.
  ASSERT_TRUE(a.client.UnregisterSelf().ok());
  ASSERT_TRUE(b.client.GetPoolRulesState(&json).ok());
  EXPECT_EQ(ClassNumber(json, "kv", "2", {"admitted"}), 4) << json;
  EXPECT_FALSE(StateHas(json, {"nodes", "a"}));
}

TEST_F(ClusterPoolRulesRpc, ANodeThatComesBackUnderItsNameStartsItsStateAnew) {
  {
    RpcNode first("n", address_);
    ASSERT_TRUE(first.Register());
    first.Store("kv", "k", 2);
    std::string json;
    ASSERT_TRUE(first.client.GetPoolRulesState(&json).ok());
    ASSERT_EQ(ClassNumber(json, "kv", "2", {"admitted"}), 1) << json;
  }
  // Another process under the same name: nothing of the first one's counts.
  RpcNode second("n", address_);
  ASSERT_TRUE(second.Register());
  std::string json;
  ASSERT_TRUE(second.client.GetPoolRulesState(&json).ok());
  EXPECT_FALSE(StateHas(json, {"pools", "kv"})) << json;
  EXPECT_TRUE(StateHas(json, {"nodes", "n"}));
}

// A master from before pool rules reached it: it registers and answers
// heartbeats, and every other call is the generated UNIMPLEMENTED.
class OldMasterService final : public ::umbp::UMBPMaster::Service {
 public:
  grpc::Status RegisterClient(grpc::ServerContext*, const ::umbp::RegisterClientRequest*,
                              ::umbp::RegisterClientResponse* response) override {
    response->set_heartbeat_interval_ms(20);
    return grpc::Status::OK;
  }
  grpc::Status Heartbeat(grpc::ServerContext*, const ::umbp::HeartbeatRequest*,
                         ::umbp::HeartbeatResponse* response) override {
    response->set_status(::umbp::CLIENT_STATUS_ALIVE);
    ++heartbeats;
    return grpc::Status::OK;
  }
  grpc::Status UnregisterClient(grpc::ServerContext*, const ::umbp::UnregisterClientRequest*,
                                ::umbp::UnregisterClientResponse*) override {
    return grpc::Status::OK;
  }
  std::atomic<int> heartbeats{0};
};

TEST(ClusterPoolRulesOldMaster, LeavesEachNodeWithItsOwnTables) {
  OldMasterService service;
  int port = 0;
  grpc::ServerBuilder builder;
  builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
  builder.RegisterService(&service);
  std::unique_ptr<grpc::Server> server = builder.BuildAndStart();
  ASSERT_NE(server, nullptr);
  {
    RpcNode node("n", "127.0.0.1:" + std::to_string(port));
    ASSERT_TRUE(node.Register());
    std::string error;
    ASSERT_TRUE(node.rules.SetTableJson("kv", kWeighted, &error)) << error;
    node.client.StartHeartbeat();
    ASSERT_TRUE(WaitFor([&] { return service.heartbeats.load() >= 3; }, std::chrono::seconds(5)));
    EXPECT_EQ(node.follower.Generation(), 0u);
    EXPECT_DOUBLE_EQ(node.Weight("kv", 2), 8.0) << "the node's own table is untouched";
    // The two calls say that this master has no pool rules; the caller falls
    // back to the node's own (PoolClient).
    EXPECT_EQ(node.client.SetPoolRules("kv", "{}", &error).error_code(),
              grpc::StatusCode::UNIMPLEMENTED);
    std::string json;
    EXPECT_EQ(node.client.GetPoolRulesState(&json).error_code(), grpc::StatusCode::UNIMPLEMENTED);
    EXPECT_DOUBLE_EQ(node.Weight("kv", 2), 8.0);
  }
  server->Shutdown();
}

}  // namespace
}  // namespace mori::umbp
