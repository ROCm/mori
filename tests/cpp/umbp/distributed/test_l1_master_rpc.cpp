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

// The L1 master over gRPC (doc/design-l1-master.md): a real MasterServer, the
// servers' own client thread, and the store's side as a node's heartbeats
// carry it. What the rule is, is tested in test_l1_directory and
// test_l1_master; here, that it holds across the wire, a master that goes and
// comes back, and one that does not know the call.
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "l1_master_test_utils.h"
#include "umbp.grpc.pb.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/l1/l1_pool.h"
#include "umbp/standalone/l1_backing_store.h"
#include "umbp/standalone/l1_master_client.h"

namespace mori::umbp::l1 {
namespace {

using standalone::L1MasterClient;

struct Server {
  std::string name;
  std::unique_ptr<PoolManager> pools;
  std::shared_ptr<L1MasterClient> client;
  std::vector<std::shared_ptr<LoopPeer>> peers;
};

class L1MasterRpcTest : public ::testing::Test {
 protected:
  void SetUp() override {
    arenas = std::make_shared<Arenas>();
    store = std::make_shared<SharedStore>();
  }
  void TearDown() override {
    for (auto& server : servers) {
      if (server->client) server->client->Stop();
    }
    for (auto& server : servers) server->pools.reset();
    StopMaster();
    if (old_master) old_master->Shutdown();
  }

  void StartMaster(uint16_t port = 0) {
    MasterServerConfig config;
    config.listen_address = "127.0.0.1:" + std::to_string(port);
    master = std::make_unique<MasterServer>(std::move(config));
    master_thread = std::thread([this] { master->Run(); });
    ASSERT_TRUE(Eventually([&] { return master->GetBoundPort() != 0; }));
    master_port = master->GetBoundPort();
  }
  void StopMaster() {
    if (!master) return;
    master->Shutdown();
    if (master_thread.joinable()) master_thread.join();
    master.reset();
  }
  // A master from before the L1 directory: every call of it is UNIMPLEMENTED.
  void StartOldMaster() {
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&old_service);
    old_master = builder.BuildAndStart();
    ASSERT_NE(old_master, nullptr);
    master_port = static_cast<uint16_t>(port);
  }

  // A server named `name` that tells the master it reads from `reads_from`.
  // With `peers`, those are the servers it does read from (in that order),
  // and its fetches ask the master which of them to probe.
  Server& Bring(const std::string& name, const std::vector<std::string>& reads_from = {},
                const std::vector<Server*>& peers = {}, bool wait_for_session = true,
                bool skips_unshared = false) {
    servers.push_back(std::make_unique<Server>());
    Server& server = *servers.back();
    server.name = name;
    server.pools = std::make_unique<PoolManager>(std::make_shared<TestMemory>(arenas));
    std::vector<std::shared_ptr<PeerApi>> apis;
    L1MasterClient::Config config;
    config.peer_addresses = reads_from;
    config.skips_unshared = skips_unshared;
    for (Server* peer : peers) {
      server.peers.push_back(std::make_shared<LoopPeer>(peer->pools.get()));
      apis.push_back(server.peers.back());
    }
    if (apis.empty()) apis.push_back(std::make_shared<NoPeer>());
    server.pools->ConfigurePeers(apis);
    BackingStoreOptions store_options;
    store_options.ahead = 1.0;
    server.pools->SetBackingStore(store, store_options);
    config.master_address = "127.0.0.1:" + std::to_string(master_port);
    config.node_id = name;
    config.l1_address = name;
    // Everything at test speed.
    config.interval = std::chrono::milliseconds(5);
    config.busy_interval = std::chrono::milliseconds(1);
    config.call_deadline = std::chrono::milliseconds(500);
    config.lost_after = std::chrono::milliseconds(300);
    config.probe_interval = std::chrono::milliseconds(50);
    config.unsupported_interval = std::chrono::milliseconds(200);
    server.client = std::make_shared<L1MasterClient>(config, server.pools.get());
    server.pools->SetMaster(server.client);
    const unsigned char token = static_cast<unsigned char>(++tokens);
    const std::string handle = Descriptor(token, kBytes);
    (*arenas)[handle] = std::vector<unsigned char>(kBytes, 0xDA);
    EXPECT_TRUE(
        server.pools->Attach(name, "g", token, kBytes, {handle, 0, "hip_fabric"}).status.ok);
    EXPECT_TRUE(server.pools->BindLayout(name, kLayout).ok);
    EXPECT_EQ(server.pools->Open(name).num_slots, kSlots);
    server.client->Start();
    // As a server does long before its pools hold anything: without a
    // session a writer ahead writes what it finds.
    if (wait_for_session && master != nullptr) {
      EXPECT_TRUE(Eventually([&] { return server.client->Connected(); }));
    }
    return server;
  }
  std::vector<uint32_t> Publish(Server& server, const std::vector<std::string>& keys) {
    auto slots = server.pools->Allocate(server.name, keys.size()).slots;
    EXPECT_EQ(slots.size(), keys.size());
    for (size_t i = 0; i < slots.size(); ++i) {
      EXPECT_TRUE(server.pools->Apply(server.name, {{OpKind::kPublish, slots[i], keys[i]}}).ok);
    }
    return slots;
  }
  void Release(Server& server, const std::vector<uint32_t>& slots) {
    for (uint32_t slot : slots) {
      EXPECT_TRUE(server.pools->Apply(server.name, {{OpKind::kRelease, slot, ""}}).ok);
    }
  }
  std::vector<uint32_t> Cache(Server& server, const std::vector<std::string>& keys) {
    auto slots = Publish(server, keys);
    Release(server, slots);
    return slots;
  }
  void EvictAll(Server& server) {
    auto got = server.pools->Allocate(server.name, kSlots);
    EXPECT_EQ(got.slots.size(), kSlots);
    Release(server, got.slots);
  }
  PoolStats Stats(Server& server) {
    for (const auto& row : server.pools->Stats())
      if (row.pool_id == server.name) return row;
    ADD_FAILURE() << "no pool " << server.name;
    return {};
  }
  static bool Eventually(const std::function<bool()>& done) {
    for (int i = 0; i < 2000; ++i) {
      if (done()) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return done();
  }
  // The directory knows what `server` has published by now, and counts the
  // server: three more batches have been answered. The first may have been
  // on its way already; the second carried what was queued before this
  // moment; with the third the server has called again since.
  bool Synced(Server& server) {
    const uint64_t from = server.client->Answered();
    return Eventually([&] { return server.client->Answered() >= from + 3; });
  }

  // A node of the store, as the master sees one: registered with DRAM, and
  // heartbeating what its store gained and dropped.
  struct StoreNode {
    std::unique_ptr<::umbp::UMBPMaster::Stub> stub;
    std::string name;
    uint64_t seq = 0;
  };
  StoreNode BringStoreNode(const std::string& name) {
    StoreNode node;
    node.name = name;
    node.stub = ::umbp::UMBPMaster::NewStub(grpc::CreateChannel(
        "127.0.0.1:" + std::to_string(master_port), grpc::InsecureChannelCredentials()));
    ::umbp::RegisterClientRequest request;
    request.set_node_id(name);
    request.set_node_address("127.0.0.1");
    auto* dram = request.add_tier_capacities();
    dram->set_tier(::umbp::TIER_DRAM);
    dram->set_total_capacity_bytes(1 << 30);
    dram->set_available_capacity_bytes(1 << 30);
    ::umbp::RegisterClientResponse response;
    grpc::ClientContext context;
    EXPECT_TRUE(node.stub->RegisterClient(&context, request, &response).ok());
    return node;
  }
  // One heartbeat of `node`: the events of one bundle, or a full sync of
  // what it holds.
  void Heartbeat(StoreNode& node, ::umbp::KvEvent::Kind kind, const std::vector<std::string>& keys,
                 bool full_sync = false, ::umbp::TierType tier = ::umbp::TIER_DRAM) {
    ::umbp::HeartbeatRequest request;
    request.set_node_id(node.name);
    request.set_is_full_sync(full_sync);
    auto* dram = request.add_tier_capacities();
    dram->set_tier(::umbp::TIER_DRAM);
    dram->set_total_capacity_bytes(1 << 30);
    dram->set_available_capacity_bytes(1 << 30);
    auto* bundle = request.add_bundles();
    bundle->set_seq(++node.seq);
    if (full_sync) request.set_delta_seq_baseline(node.seq);
    for (const std::string& key : keys) {
      auto* event = bundle->add_events();
      event->set_kind(kind);
      event->set_key(key);
      event->set_tier(tier);
      event->set_size(64);
    }
    ::umbp::HeartbeatResponse response;
    grpc::ClientContext context;
    ASSERT_TRUE(node.stub->Heartbeat(&context, request, &response).ok());
    ASSERT_FALSE(response.request_full_sync());
  }
  std::string StoreKey(Server& server, const std::string& key) {
    const auto spaces = server.pools->StoreSpaces();
    EXPECT_EQ(spaces.size(), 1u);
    return standalone::L1StoreKey(spaces.empty() ? std::string() : spaces[0], key);
  }

  std::shared_ptr<Arenas> arenas;
  std::shared_ptr<SharedStore> store;
  std::unique_ptr<MasterServer> master;
  std::thread master_thread;
  uint16_t master_port = 0;
  ::umbp::UMBPMaster::Service old_service;
  class Hanging final : public ::umbp::UMBPMaster::Service {
    grpc::Status L1Sync(grpc::ServerContext*, const ::umbp::L1SyncRequest*,
                        ::umbp::L1SyncResponse*) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(1500));
      return grpc::Status::OK;
    }
  } hanging;
  std::unique_ptr<grpc::Server> old_master;
  std::vector<std::unique_ptr<Server>> servers;
  int tokens = 0;
};

TEST_F(L1MasterRpcTest, AKeyIsLeftToTheServerThatHoldsItAndTakenBackWhenItsCopyGoes) {
  StartMaster();
  Server& d = Bring("d", {"p"});
  Server& p = Bring("p", {"d"});
  Publish(d, {"a"});
  ASSERT_TRUE(Synced(d));
  Cache(p, {"a", "b"});
  ASSERT_TRUE(Eventually([&] {
    const PoolStats stats = Stats(p);
    return stats.left_to_peer_slots == 1 && stats.written_ahead_slots == 1;
  }));
  EXPECT_TRUE(store->Has("b"));
  EXPECT_FALSE(store->Has("a"));
  // d's engine reopens its pool: p hears of it and writes the block.
  ASSERT_EQ(d.pools->Open("d").num_slots, kSlots);
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(Stats(p).taken_back_slots, 1u);
}

TEST_F(L1MasterRpcTest, AServerThatStopsTellsTheMasterAtOnce) {
  StartMaster();
  Server& d = Bring("d", {"p"});
  Server& p = Bring("p", {"d"});
  Publish(d, {"a"});
  ASSERT_TRUE(Synced(d));
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // d shuts down. The master does not wait for it to be silent for seconds.
  const auto before = std::chrono::steady_clock::now();
  d.client->Stop();
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_LT(std::chrono::steady_clock::now() - before, std::chrono::seconds(3));
  EXPECT_EQ(Stats(p).taken_back_slots, 1u);
  // Its pools go on for a while: nobody answers what they would ask, so they
  // do not ask, and write ahead what they hold.
  Cache(d, {"z"});
  EXPECT_TRUE(Eventually([&] { return store->Has("z"); }));
  EXPECT_EQ(Stats(d).written_ahead_slots, 1u);
}

// The master hears of a crash before the server has been silent for long: its node goes, and
// so does the session.
TEST_F(L1MasterRpcTest, WhatWasLeftToANodeIsTakenBackWhenTheNodeLeaves) {
  StartMaster();
  Server& d = Bring("d", {"p"});
  Server& p = Bring("p", {"d"});
  StoreNode node = BringStoreNode("d");
  Publish(d, {"a"});
  ASSERT_TRUE(Synced(d));
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  ::umbp::UnregisterClientRequest request;
  request.set_node_id("d");
  ::umbp::UnregisterClientResponse response;
  grpc::ClientContext context;
  ASSERT_TRUE(node.stub->UnregisterClient(&context, request, &response).ok());
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(Stats(p).taken_back_slots, 1u);
}

TEST_F(L1MasterRpcTest, WhileTheMasterIsAwayEveryLastCopyIsWrittenAndItIsToldAgainWhenBack) {
  StartMaster();
  Server& d = Bring("d", {"p"});
  Server& p = Bring("p", {"d"});
  Publish(d, {"a", "c"});
  ASSERT_TRUE(Synced(d));
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  ASSERT_FALSE(store->Has("a"));
  // The master goes. p notices, forgets the grant and writes the block; what
  // it caches meanwhile is written without anybody being asked.
  StopMaster();
  ASSERT_TRUE(Eventually([&] { return !p.client->Connected() && !d.client->Connected(); }));
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  Cache(p, {"b"});
  ASSERT_TRUE(Eventually([&] { return store->Has("b"); }));
  EXPECT_EQ(Stats(p).left_to_peer_slots, 1u);
  EvictAll(p);
  EXPECT_EQ(Stats(p).lost_slots, 0u);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 0u);
  // It comes back empty, on the same address. Both servers say again what
  // they hold, and keys are left to d as before.
  StartMaster(master_port);
  ASSERT_TRUE(Eventually([&] { return p.client->Connected() && d.client->Connected(); }));
  ASSERT_TRUE(Synced(d));
  Cache(p, {"c"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 2; }));
  EXPECT_FALSE(store->Has("c"));
}

TEST_F(L1MasterRpcTest, AMasterWithoutTheDirectoryLeavesTheServerAsWithoutTheSwitch) {
  StartOldMaster();
  Server& d = Bring("d", {"p"});
  Server& p = Bring("p", {"d"});
  Publish(d, {"a"});
  Cache(p, {"a"});
  // Nobody is asked: p writes its last copy itself.
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  EXPECT_FALSE(p.client->Connected());
  EXPECT_FALSE(d.client->Connected());
  const PoolStats stats = Stats(p);
  EXPECT_EQ(stats.master_asked_keys, 0u);
  EXPECT_EQ(stats.left_to_peer_slots, 0u);
  EXPECT_EQ(stats.written_ahead_slots, 1u);
}

TEST_F(L1MasterRpcTest, AStoreDropOnAnotherNodeIsRelayedFromItsHeartbeat) {
  StartMaster();
  Server& p = Bring("p");
  Cache(p, {"a", "b"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).written_ahead_slots == 2; }));
  ASSERT_TRUE(Synced(p));
  // Both blocks were placed on another node, which the master knows from that
  // node's heartbeat.
  StoreNode other = BringStoreNode("other");
  Heartbeat(other, ::umbp::KvEvent::ADD, {StoreKey(p, "a"), StoreKey(p, "b"), "unrelated"});
  // That node evicts "a". Its heartbeat says so; the master tells p, which
  // holds the block; p writes it again before its last copy goes.
  store->Erase("a");
  Heartbeat(other, ::umbp::KvEvent::REMOVE, {StoreKey(p, "a"), "unrelated"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(store->Offers("a"), 2);
  EXPECT_EQ(store->Offers("b"), 1);  // nothing was said of "b"
}

TEST_F(L1MasterRpcTest, AStoreIsNamedWhatAnotherServersPoolHolds) {
  StartMaster();
  Server& d = Bring("d", {"p"});
  Server& p = Bring("p", {"d"});
  // The node of p's store. d loads "a" from it before the node has reported
  // the block, "b" after, and works with both; nobody holds "c".
  StoreNode node = BringStoreNode("p");
  const auto on_ssd = [&] {
    std::set<std::string> keys;
    for (const auto& run :
         p.pools->ReleaseToStore(10 * 20, PoolManager::kReleaseKeys, StoreMedium::kSsd)) {
      keys.insert(run.keys.begin(), run.keys.end());
    }
    return keys;
  };
  // (Asked with nothing to name, the master goes through all it has, and does
  // not again for 30 s: what follows it knows from what it is told.)
  EXPECT_TRUE(p.pools->ReleaseToStore(10 * 20).empty());
  EXPECT_TRUE(on_ssd().empty());
  std::vector<uint32_t> held;
  const auto load = [&](const std::string& key) {
    store->Seed(key);
    const auto slots = d.pools->Fetch("d", {key}).slots;
    ASSERT_EQ(slots.size(), 1u);
    ASSERT_TRUE(d.pools->Apply("d", {{OpKind::kHold, slots[0], ""}}).ok);
    held.push_back(slots[0]);
    ASSERT_TRUE(Synced(d));
  };
  load("a");
  load("on-ssd");
  Heartbeat(node, ::umbp::KvEvent::ADD, {StoreKey(p, "a"), StoreKey(p, "b"), StoreKey(p, "c")});
  // Its copy on the node's SSD is no room the DRAM could get back.
  Heartbeat(node, ::umbp::KvEvent::ADD, {StoreKey(p, "on-ssd")}, false, ::umbp::TIER_SSD);
  load("b");
  ASSERT_EQ(Stats(d).unstored_slots, 0u);
  // p's store has to evict. It is named both blocks, though p holds neither,
  // once they have been there for the time a reader may need them.
  std::multiset<std::string> named;
  ASSERT_TRUE(Eventually([&] {
    for (const auto& run : p.pools->ReleaseToStore(10 * 20)) {
      named.insert(run.keys.begin(), run.keys.end());
    }
    return named.size() >= 2;
  }));
  EXPECT_EQ(named, (std::multiset<std::string>{"a", "b"}));
  // The node's SSD has to make room as well: it is named what it has.
  std::set<std::string> ssd_named;
  ASSERT_TRUE(Eventually([&] {
    ssd_named.merge(on_ssd());
    return !ssd_named.empty();
  }));
  EXPECT_EQ(ssd_named, std::set<std::string>{"on-ssd"});
  // d has heard by then, whatever the node's heartbeat takes: neither counts
  // as stored any more. It offers both again once they have cooled and the
  // node has reported the drops, before its copies go.
  EXPECT_EQ(Stats(d).unstored_slots, 3u);
  Release(d, held);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(store->Offers("a") + store->Offers("b"), 0);
  Heartbeat(node, ::umbp::KvEvent::REMOVE, {StoreKey(p, "a"), StoreKey(p, "b")});
  ASSERT_TRUE(Eventually([&] { return store->Offers("a") == 1 && store->Offers("b") == 1; }));
  EXPECT_TRUE(p.pools->ReleaseToStore(10 * 20).empty());
}

TEST_F(L1MasterRpcTest, ADecodeServerWritesWhatItWasGivenAndNotWhatItGenerated) {
  StartMaster();
  Server& p = Bring("p", {"d"});
  Server& d = Bring("d", {"p"}, {}, /*wait_for_session=*/true, /*skips_unshared=*/true);
  // The prompt is p's work, and d has it from there; the answer is d's own.
  const auto prompt = Publish(p, {"prompt"});
  ASSERT_TRUE(Synced(p));
  const auto both = Publish(d, {"prompt", "answer"});
  ASSERT_TRUE(Synced(d));
  Release(p, prompt);
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  EvictAll(p);  // d holds it, and will write it
  EXPECT_FALSE(store->Has("prompt"));
  ASSERT_TRUE(Synced(p));
  // d's request is over: both copies cool, and go.
  Release(d, both);
  ASSERT_TRUE(Eventually([&] { return store->Has("prompt") && Stats(d).left_to_peer_slots == 1; }));
  EvictAll(d);
  EXPECT_FALSE(store->Has("answer"));
  EXPECT_EQ(store->Offers("answer"), 0);
  EXPECT_EQ(store->Offers("prompt"), 1);
  EXPECT_EQ(Stats(d).lost_slots, 0u);
  EXPECT_EQ(Stats(p).lost_slots, 0u);
  // p, which has not been told to do without its own, writes it.
  Cache(p, {"own"});
  ASSERT_TRUE(Eventually([&] { return store->Has("own"); }));
}

TEST_F(L1MasterRpcTest, AKeyTakenBackAtAStoreDropHereIsAskedAboutAgainOnceTheHeartbeatHasToldOfIt) {
  StartMaster();
  Server& d = Bring("d", {"p"});
  Server& p = Bring("p", {"d"});
  const auto held = Publish(d, {"a"});
  ASSERT_TRUE(Synced(d));
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // A copy of the block is in the store on p's node, which the master knows
  // from that node's heartbeat.
  StoreNode node = BringStoreNode("node-of-p");
  Heartbeat(node, ::umbp::KvEvent::ADD, {StoreKey(p, "a")});
  // p's own store drops it. p takes the key back at once, and neither asks
  // again nor writes ahead before the master has heard.
  const std::string space = p.pools->StoreSpaces().at(0);
  p.pools->StoreWillDrop(space, {"a"});
  p.pools->StoreDropped(space, {"a"}, {true});
  EXPECT_EQ(Stats(p).taken_back_slots, 1u);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(Stats(p).master_asked_keys, 1u);
  EXPECT_FALSE(store->Has("a"));
  // The node's heartbeat says so; the master tells both servers; a moment
  // later, when d has heard, p asks again and is left the key once more.
  Heartbeat(node, ::umbp::KvEvent::REMOVE, {StoreKey(p, "a")});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 2; }));
  EXPECT_EQ(Stats(p).master_asked_keys, 2u);
  EvictAll(p);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 1u);
  EXPECT_FALSE(store->Has("a"));
  // d, which the block is left to, writes it when its copy goes.
  Release(d, held);
  EvictAll(d);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(store->Offers("a"), 1);
  EXPECT_EQ(Stats(p).lost_slots + Stats(d).lost_slots, 0u);
}

TEST_F(L1MasterRpcTest, ACopyThatGoesWhileAnotherNodeStillHasTheBlockIsNoDrop) {
  StartMaster();
  Server& p = Bring("p");
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).written_ahead_slots == 1; }));
  ASSERT_TRUE(Synced(p));
  StoreNode one = BringStoreNode("one");
  StoreNode two = BringStoreNode("two");
  Heartbeat(one, ::umbp::KvEvent::ADD, {StoreKey(p, "a")});
  Heartbeat(two, ::umbp::KvEvent::ADD, {StoreKey(p, "a")});
  // One of the two copies goes: the store still has the block, and p is told
  // nothing.
  Heartbeat(one, ::umbp::KvEvent::REMOVE, {StoreKey(p, "a")});
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(Stats(p).unstored_slots, 0u);
  EXPECT_EQ(store->Offers("a"), 1);
  // The other goes too.
  store->Erase("a");
  Heartbeat(two, ::umbp::KvEvent::REMOVE, {StoreKey(p, "a")});
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(store->Offers("a"), 2);
}

TEST_F(L1MasterRpcTest, WhatANodeOfTheStoreNoLongerHasAfterAFullSyncOrWhenItLeavesIsNamed) {
  StartMaster();
  Server& p = Bring("p");
  Cache(p, {"a", "b", "c"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).written_ahead_slots == 3; }));
  ASSERT_TRUE(Synced(p));
  StoreNode other = BringStoreNode("other");
  Heartbeat(other, ::umbp::KvEvent::ADD, {StoreKey(p, "a"), StoreKey(p, "b"), StoreKey(p, "c")});
  // The node resynchronises with everything it holds, which no longer
  // includes "a": exactly that block is offered again.
  store->Erase("a");
  Heartbeat(other, ::umbp::KvEvent::ADD, {StoreKey(p, "b"), StoreKey(p, "c")},
            /*full_sync=*/true);
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(store->Offers("a"), 2);
  EXPECT_EQ(store->Offers("b"), 1);
  // The node leaves: what it still had is gone with it, and named.
  store->Erase("b");
  store->Erase("c");
  ::umbp::UnregisterClientRequest request;
  request.set_node_id("other");
  ::umbp::UnregisterClientResponse response;
  grpc::ClientContext context;
  ASSERT_TRUE(other.stub->UnregisterClient(&context, request, &response).ok());
  ASSERT_TRUE(Eventually([&] { return store->Has("b") && store->Has("c"); }));
  EXPECT_EQ(store->Offers("b"), 2);
  EXPECT_EQ(store->Offers("c"), 2);
  EXPECT_EQ(store->Offers("a"), 2);  // the copy p wrote again is elsewhere
}

TEST_F(L1MasterRpcTest, AMasterThatHangsHoldsNothingUp) {
  // A master that takes the call and never answers in time (`hanging`, a
  // member: its handlers may still be asleep when this body ends).
  grpc::ServerBuilder builder;
  int port = 0;
  builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
  builder.RegisterService(&hanging);
  old_master = builder.BuildAndStart();
  ASSERT_NE(old_master, nullptr);
  master_port = static_cast<uint16_t>(port);
  Server& p = Bring("p");
  // The pools go on as without the master: a last copy is written, an
  // allocation evicts, and nothing waits for a call.
  const auto before = std::chrono::steady_clock::now();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EvictAll(p);
  // (A call that waited for this master would wait for good.)
  EXPECT_LT(std::chrono::steady_clock::now() - before, std::chrono::seconds(5));
  EXPECT_FALSE(p.client->Connected());
  EXPECT_EQ(Stats(p).lost_slots, 0u);
  // Stopping does not wait for it either, beyond a call's deadline.
  const auto stop = std::chrono::steady_clock::now();
  p.client->Stop();
  EXPECT_LT(std::chrono::steady_clock::now() - stop, std::chrono::seconds(5));
}

TEST_F(L1MasterRpcTest, APeerListedTwiceIsAnsweredForInBothPlaces) {
  StartMaster();
  Server& s1 = Bring("s1");
  Server& s2 = Bring("s2");
  Server& dst = Bring("dst", {"s1", "s2", "s1"}, {&s1, &s2, &s1});
  Publish(s1, {"k0"});
  Publish(s2, {"k1"});
  ASSERT_TRUE(Synced(s1));
  ASSERT_TRUE(Synced(s2));
  ASSERT_TRUE(Synced(dst));
  std::vector<uint32_t> holders;
  uint32_t unknown = 0;
  ASSERT_TRUE(dst.client->Locate(dst.pools->StoreSpaces()[0], {"k0", "k1"}, &holders, &unknown));
  EXPECT_EQ(holders, (std::vector<uint32_t>{0b101, 0b010}));
  EXPECT_EQ(unknown, 0u);
  s1.client->Stop();
  ASSERT_TRUE(Eventually([&] {
    return dst.client->Locate(dst.pools->StoreSpaces()[0], {"k0"}, &holders, &unknown) &&
           unknown == 0b101;
  }));
}

TEST_F(L1MasterRpcTest, AFetchAsksTheMasterWhereABlockIs) {
  StartMaster();
  Server& s1 = Bring("s1");
  Server& s2 = Bring("s2");
  Server& dst = Bring("dst", {"s1", "s2"}, {&s1, &s2});
  Publish(s2, {"k0", "k1"});
  ASSERT_TRUE(Synced(s2));
  ASSERT_TRUE(Synced(dst));
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(dst.pools->Fetch("dst", {"k0", "k1"}, probe).available, 2u);
  EXPECT_EQ(dst.pools->Fetch("dst", {"nobody"}, probe).available, 0u);
  EXPECT_EQ(dst.peers[0]->probes.load() + dst.peers[1]->probes.load(), 0);
  // A peer that stops reporting (its session ends) is one the master no
  // longer answers for: it is probed as before.
  s1.client->Stop();
  ASSERT_TRUE(Eventually([&] {
    dst.peers[0]->probes = 0;
    dst.pools->Fetch("dst", {"nobody"}, probe);
    return dst.peers[0]->probes.load() == 1;
  }));
}

}  // namespace
}  // namespace mori::umbp::l1
