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
//
// Master-side dedup for Router::BatchRoutePut: indexed keys come back
// with already_exists=true and bypass node selection.
#include <gtest/gtest.h>

#include <chrono>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "umbp/distributed/master/in_memory_master_metadata_store.h"
#include "umbp/distributed/routing/router.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {

namespace {

constexpr uint64_t kGB = 1024ULL * 1024 * 1024;

std::map<TierType, TierCapacity> MakeDramCaps(uint64_t total = 8 * kGB) {
  std::map<TierType, TierCapacity> caps;
  caps[TierType::DRAM] = {total, total};
  return caps;
}

ClientRegistration MakeRegistration(const std::string& node_id, const std::string& node_address,
                                    const std::string& peer_address) {
  ClientRegistration reg;
  reg.node_id = node_id;
  reg.node_address = node_address;
  reg.tier_capacities = MakeDramCaps();
  reg.peer_address = peer_address;
  return reg;
}

// Register the node before adding a location through its heartbeat.
void RegisterWithKey(InMemoryMasterMetadataStore& store, const std::string& node_id,
                     const std::string& key, std::chrono::system_clock::time_point now) {
  ASSERT_TRUE(store.RegisterClient(MakeRegistration(node_id, node_id + ":1", node_id + ":peer"),
                                   now, std::chrono::seconds{30}));
  auto hb = store.ApplyHeartbeat(node_id, /*seq=*/1, now, MakeDramCaps(),
                                 {KvEvent{KvEvent::Kind::ADD, key, TierType::DRAM, 4096}},
                                 /*is_full_sync=*/false);
  ASSERT_EQ(hb.status, HeartbeatResult::APPLIED);
}

}  // namespace

TEST(RouterDedup, BatchRoutePutMarksAlreadyExistsForIndexedKey) {
  const auto now = std::chrono::system_clock::now();
  InMemoryMasterMetadataStore store;
  Router router(store);

  RegisterWithKey(store, "node-a", "key-X", now);

  std::vector<std::string> keys{"key-X", "key-Y"};
  std::vector<uint64_t> sizes{4096, 4096};
  std::unordered_set<std::string> excludes;

  auto results = router.BatchRoutePut(keys, "requester", sizes, excludes);
  ASSERT_EQ(results.size(), 2u);

  ASSERT_TRUE(results[0].has_value());
  EXPECT_EQ(results[0]->outcome, RoutePutOutcome::kAlreadyExists);
  EXPECT_TRUE(results[0]->node_id.empty());

  ASSERT_TRUE(results[1].has_value());
  EXPECT_EQ(results[1]->outcome, RoutePutOutcome::kRouted);
  EXPECT_EQ(results[1]->node_id, "node-a");
}

// Exclude the sole owner so a dedup hit can succeed even when no write can be routed.
TEST(RouterDedup, BatchRoutePutAlreadyExistsBypassesUnroutablePut) {
  const auto now = std::chrono::system_clock::now();
  InMemoryMasterMetadataStore store;
  Router router(store);

  RegisterWithKey(store, "node-a", "key-X", now);

  std::vector<std::string> keys{"key-X", "key-Y"};
  std::vector<uint64_t> sizes{4096, 4096};
  std::unordered_set<std::string> excludes{"node-a"};  // no routable target left

  auto results = router.BatchRoutePut(keys, "requester", sizes, excludes);
  ASSERT_EQ(results.size(), 2u);

  ASSERT_TRUE(results[0].has_value());
  EXPECT_EQ(results[0]->outcome, RoutePutOutcome::kAlreadyExists);
  EXPECT_FALSE(results[1].has_value());  // distinct from kAlreadyExists
}

TEST(RouterDedup, RoutePutMarksAlreadyExistsForIndexedKey) {
  const auto now = std::chrono::system_clock::now();
  InMemoryMasterMetadataStore store;
  Router router(store);

  RegisterWithKey(store, "node-a", "key-X", now);

  std::unordered_set<std::string> excludes;

  auto dedup = router.RoutePut("key-X", "requester", 4096, excludes);
  ASSERT_TRUE(dedup.has_value());
  EXPECT_EQ(dedup->outcome, RoutePutOutcome::kAlreadyExists);
  EXPECT_TRUE(dedup->node_id.empty());

  auto routed = router.RoutePut("key-Y", "requester", 4096, excludes);
  ASSERT_TRUE(routed.has_value());
  EXPECT_EQ(routed->outcome, RoutePutOutcome::kRouted);
  EXPECT_EQ(routed->node_id, "node-a");
}

// The one advertised slot must remain available for key-Y after the hit on key-X.
TEST(RouterDedup, BatchRoutePutDedupDoesNotConsumeCapacity) {
  const auto now = std::chrono::system_clock::now();
  InMemoryMasterMetadataStore store;
  Router router(store);

  std::map<TierType, TierCapacity> caps;
  caps[TierType::DRAM] = {6 * kGB, 6 * kGB};
  ClientRegistration reg = MakeRegistration("node-a", "node-a:1", "node-a:peer");
  reg.tier_capacities = caps;
  ASSERT_TRUE(store.RegisterClient(reg, now, std::chrono::seconds{30}));
  auto hb = store.ApplyHeartbeat("node-a", /*seq=*/1, now, caps,
                                 {KvEvent{KvEvent::Kind::ADD, "key-X", TierType::DRAM, 6 * kGB}},
                                 /*is_full_sync=*/false);
  ASSERT_EQ(hb.status, HeartbeatResult::APPLIED);

  std::vector<std::string> keys{"key-X", "key-Y"};
  std::vector<uint64_t> sizes{6 * kGB, 6 * kGB};
  std::unordered_set<std::string> excludes;

  auto results = router.BatchRoutePut(keys, "requester", sizes, excludes);
  ASSERT_EQ(results.size(), 2u);

  ASSERT_TRUE(results[0].has_value());
  EXPECT_EQ(results[0]->outcome, RoutePutOutcome::kAlreadyExists);

  ASSERT_TRUE(results[1].has_value());
  EXPECT_EQ(results[1]->outcome, RoutePutOutcome::kRouted);
  EXPECT_EQ(results[1]->node_id, "node-a");
  EXPECT_EQ(results[1]->tier, TierType::DRAM);
}

TEST(RouterDedup, BatchRoutePutDoesNotWriteBackProjectedCapacity) {
  const auto now = std::chrono::system_clock::now();
  InMemoryMasterMetadataStore store;
  Router router(store);

  std::map<TierType, TierCapacity> caps;
  caps[TierType::DRAM] = {80 * kGB, 10 * kGB};
  ClientRegistration reg = MakeRegistration("node-a", "node-a:1", "node-a:peer");
  reg.tier_capacities = caps;
  ASSERT_TRUE(store.RegisterClient(reg, now, std::chrono::seconds{30}));

  std::vector<std::string> keys{"key-A", "key-B"};
  std::vector<uint64_t> sizes{1 * kGB, 2 * kGB};
  std::unordered_set<std::string> excludes;

  auto results = router.BatchRoutePut(keys, "requester", sizes, excludes);
  ASSERT_EQ(results.size(), 2u);
  ASSERT_TRUE(results[0].has_value());
  EXPECT_EQ(results[0]->outcome, RoutePutOutcome::kRouted);

  auto rec = store.GetClient("node-a");
  ASSERT_TRUE(rec.has_value());
  EXPECT_EQ(rec->tier_capacities.at(TierType::DRAM).available_bytes, 10 * kGB);
}

// Between the moment a node is given up on and the end of the wipe of its keys.
class NodeGoneStore : public InMemoryMasterMetadataStore {
 public:
  std::unordered_map<std::string, std::string> GetAlivePeerView() const override {
    auto view = InMemoryMasterMetadataStore::GetAlivePeerView();
    view.erase("gone");
    return view;
  }
};

TEST(RouterRouteGet, NodeThatIsGoneIsNotRoutedTo) {
  const auto now = std::chrono::system_clock::now();
  NodeGoneStore store;
  Router router(store);
  RegisterWithKey(store, "gone", "both", now);
  RegisterWithKey(store, "alive", "both", now);
  ASSERT_EQ(store
                .ApplyHeartbeat("gone", /*seq=*/2, now, MakeDramCaps(),
                                {KvEvent{KvEvent::Kind::ADD, "lost", TierType::DRAM, 4096}},
                                /*is_full_sync=*/false)
                .status,
            HeartbeatResult::APPLIED);
  for (int i = 0; i < 20; ++i) {  // the choice between two is random
    const auto routes = router.BatchRouteGet({"both", "lost"}, "requester", {});
    ASSERT_TRUE(routes[0].has_value());
    EXPECT_EQ(routes[0]->location.node_id, "alive");
    EXPECT_EQ(routes[0]->peer_address, "alive:peer");
    EXPECT_FALSE(routes[1].has_value());
  }
}

}  // namespace mori::umbp
