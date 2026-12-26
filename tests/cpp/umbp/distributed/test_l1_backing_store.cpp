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
// The L1 pools over the UMBP store, end to end and without a GPU: a pool
// manager whose pools are host memory, and under it the store an embedded
// client hosts -- the real one, with its DRAM medium, its page allocator and
// its transfer layer. What the pools evict becomes objects of that store and
// comes back out of them; nothing here is a fake.
//
// The pools' memory is registered as host memory, so the store's planner hands
// the copies to LocalCopyEngine where a server's go to HbmCopyEngine. Every
// step before the copy itself is the one a server takes.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "umbp/common/config.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/routing/route_put_strategy.h"
#include "umbp/l1/l1_pool.h"
#include "umbp/standalone/l1_backing_store.h"
#include "umbp/umbp_client.h"

namespace mori::umbp {
namespace {

using l1::AllocateResult;
using l1::FetchOptions;
using l1::FetchResult;
using l1::Layout;
using l1::Op;
using l1::OpKind;
using l1::PartSpec;
using l1::PoolManager;
using l1::PoolStats;
using l1::Region;

constexpr uint32_t kSlots = 6;
constexpr size_t kPage = 4096;
// A slot is three pieces on two allocations, 9000 bytes: more than two of the
// store's pages, with no piece ending on a page boundary.
constexpr uint64_t kUnitA = 3000;
constexpr uint64_t kUnitB = 1000;
constexpr uint64_t kUnitC = 5000;
constexpr uint64_t kSlotBytes = kUnitA + kUnitB + kUnitC;
constexpr uint64_t kBytes0 = kSlots * (kUnitA + kUnitB);
constexpr uint64_t kBytes1 = kSlots * kUnitC;

Layout Layout0() {
  Layout layout;
  layout.num_slots = kSlots;
  layout.regions = {Region{0, kUnitA}, Region{kSlots * kUnitA, kUnitB}};
  return layout;
}

Layout Layout1() {
  Layout layout;
  layout.num_slots = kSlots;
  layout.regions = {Region{0, kUnitC}};
  return layout;
}

class L1BackingStoreTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    // The store would otherwise register its DRAM with the GPUs of the machine
    // for its gather kernel. These pools are host memory: no GPU is needed
    // here, and none is opened.
    setenv("UMBP_DRAM_HOST_REGISTER", "0", 1);
  }

  // A store of `pages` pages in this process: no master, no peers.
  void BringStore(size_t pages) {
    UMBPConfig config;
    config.dram.capacity_bytes = pages * kPage;
    config.dram.prefault = false;
    UMBPDistributedConfig distributed;
    distributed.dram_page_size = kPage;
    distributed.io_engine.host.clear();
    distributed.peer_service_port = 0;
    config.distributed = distributed;
    client = CreateUMBPClient(config);
    ASSERT_NE(client, nullptr);
    store = standalone::MakeL1BackingStore(client.get(), mori::io::MemoryLocationType::CPU);
  }

  // Pool `rank`: two parts, each over memory this test owns and the pool adopts.
  void BringPool(int rank) {
    const std::string id = "r" + std::to_string(rank);
    memory[rank][0].assign(kBytes0, 0);
    memory[rank][1].assign(kBytes1, 0);
    for (uint32_t part : {0u, 1u}) {
      const uint64_t address = reinterpret_cast<uint64_t>(memory[rank][part].data());
      l1::ExternalMemory external;
      external.handle.assign(reinterpret_cast<const char*>(&address), sizeof(address));
      ASSERT_TRUE(manager
                      ->Attach(id, "g", 10 * rank + static_cast<int>(part),
                               part == 0 ? kBytes0 : kBytes1, external, PartSpec{part, 2})
                      .status.ok);
      ASSERT_TRUE(manager->BindLayout(id, part == 0 ? Layout0() : Layout1(), part).ok);
    }
    ASSERT_EQ(manager->Open(id).num_slots, kSlots);
  }

  void Bring(size_t pages = 256) {
    BringStore(pages);
    manager = std::make_shared<PoolManager>(l1::MakeHostMemoryApi());
    manager->SetBackingStore(store);
    BringPool(0);
    BringPool(1);
  }

  void TearDown() override {
    manager.reset();  // the pools give their memory back to the store first
    store.reset();
    if (client) client->Close();
    if (other) other->Close();
    if (master) master->Shutdown();
    if (master_thread.joinable()) master_thread.join();
  }

  // Two nodes under a master, each with its own store and peer service, and
  // no RDMA device between them: the master is told to place every put on the
  // node that makes it, so no object's bytes ever cross -- only the control
  // calls do, which is what the recheck is. The pools, and `client`, are node
  // A; `other` is node B, whose store evicts at 95 of its 100 pages.
  // The heartbeat interval is far longer than a test: the master hears of
  // what a node stores and drops only when the test has that node flush (or
  // 128 events have gathered there), which is how its index is made to lag.
  void BringTwoNodes(const l1::BackingStoreOptions& options) {
    MasterServerConfig master_config;
    master_config.listen_address = "0.0.0.0:0";
    master_config.registry_config.heartbeat_ttl = std::chrono::seconds(3600);
    master_config.put_strategy = std::make_unique<ConfigurableRoutePutStrategy>(
        ConfigurableRoutePutStrategy::SelectAlgo::kMostAvailable,
        ConfigurableRoutePutStrategy::NodeAffinity::kLocal);
    master = std::make_unique<MasterServer>(std::move(master_config));
    master_thread = std::thread([this] { master->Run(); });
    ASSERT_TRUE(Eventually([&] { return master->GetBoundPort() != 0; })) << "no master";
    const auto node = [&](const char* id, size_t pages) {
      UMBPConfig config;
      config.dram.capacity_bytes = pages * kPage;
      config.dram.prefault = false;
      UMBPDistributedConfig distributed;
      distributed.master_config.master_address =
          "localhost:" + std::to_string(master->GetBoundPort());
      distributed.master_config.node_id = id;
      distributed.master_config.node_address = "127.0.0.1";
      distributed.dram_page_size = kPage;
      distributed.io_engine.host.clear();
      distributed.auto_peer_service_port = true;
      config.distributed = distributed;
      return CreateUMBPClient(config);
    };
    other = node("node-b", 100);
    ASSERT_NE(other, nullptr);
    client = node("node-a", 256);
    ASSERT_NE(client, nullptr);
    store = standalone::MakeL1BackingStore(client.get(), mori::io::MemoryLocationType::CPU);
    manager = std::make_shared<PoolManager>(l1::MakeHostMemoryApi());
    manager->SetBackingStore(store, options);
    ASSERT_TRUE(standalone::ConnectL1StoreEviction(client.get(), manager));
    BringPool(0);
    BringPool(1);
    const std::vector<std::string> spaces = manager->StoreSpaces();
    ASSERT_EQ(spaces.size(), 1u);
    space = spaces[0];
  }
  // Node B is given the object the pools' `key` is stored under, as when the
  // master placed a pool's write there, and the master has heard of it.
  void PutOnTheOtherNode(const std::string& key, uint8_t seed) {
    std::vector<uint8_t> object(kSlotBytes);
    for (uint64_t i = 0; i < kSlotBytes; ++i) object[i] = ByteOf(seed, i);
    const std::string store_key = standalone::L1StoreKey(space, key);
    ASSERT_TRUE(other->Put(store_key, reinterpret_cast<uintptr_t>(object.data()), object.size()));
    ASSERT_TRUE(other->Flush());
    // (bool: a vector<bool>'s element is a proxy into the vector, gone by then)
    ASSERT_TRUE(Eventually([&]() -> bool { return client->BatchContains({store_key}).front(); }))
        << "the master never heard of node B's object";
  }
  // One-page objects of someone else's on node B.
  void FillTheOtherNode(int count) {
    const std::vector<uint8_t> page(kPage, 0x5A);
    for (int i = 0; i < count; ++i) {
      ASSERT_TRUE(other->Put("filler/" + std::to_string(fillers++),
                             reinterpret_cast<uintptr_t>(page.data()), page.size()));
    }
  }
  // Whether node B still has `store_key`, asked without leasing or renewing
  // anything. Node B's own store answers for what it holds; for what it does
  // not the master is asked, which in these tests knows no other holder once
  // it has heard of node B's drop -- hence the heartbeat, and the wait.
  bool OnTheOtherNode(const std::string& store_key) {
    return other->BatchContains({store_key}).front();
  }
  bool GoneFromTheOtherNode(const std::string& store_key) {
    return Eventually([&] {
      other->Flush();
      return !OnTheOtherNode(store_key);
    });
  }

  // Every byte of a slot differs from its neighbours and from other slots'.
  static uint8_t ByteOf(uint8_t seed, uint64_t offset) {
    return static_cast<uint8_t>(seed * 31 + offset * 7 + (offset >> 8));
  }
  void Fill(int rank, uint32_t slot, uint8_t seed) {
    uint8_t* a = memory[rank][0].data() + slot * kUnitA;
    uint8_t* b = memory[rank][0].data() + kSlots * kUnitA + slot * kUnitB;
    uint8_t* c = memory[rank][1].data() + slot * kUnitC;
    for (uint64_t i = 0; i < kUnitA; ++i) a[i] = ByteOf(seed, i);
    for (uint64_t i = 0; i < kUnitB; ++i) b[i] = ByteOf(seed, kUnitA + i);
    for (uint64_t i = 0; i < kUnitC; ++i) c[i] = ByteOf(seed, kUnitA + kUnitB + i);
  }
  bool Holds(int rank, uint32_t slot, uint8_t seed) {
    const uint8_t* a = memory[rank][0].data() + slot * kUnitA;
    const uint8_t* b = memory[rank][0].data() + kSlots * kUnitA + slot * kUnitB;
    const uint8_t* c = memory[rank][1].data() + slot * kUnitC;
    for (uint64_t i = 0; i < kUnitA; ++i) {
      if (a[i] != ByteOf(seed, i)) return false;
    }
    for (uint64_t i = 0; i < kUnitB; ++i) {
      if (b[i] != ByteOf(seed, kUnitA + i)) return false;
    }
    for (uint64_t i = 0; i < kUnitC; ++i) {
      if (c[i] != ByteOf(seed, kUnitA + kUnitB + i)) return false;
    }
    return true;
  }

  // Allocate, fill, publish and release `keys` in pool r<rank>.
  void Cache(int rank, const std::vector<std::string>& keys, uint8_t first) {
    const std::string id = "r" + std::to_string(rank);
    AllocateResult got = manager->Allocate(id, static_cast<uint32_t>(keys.size()));
    ASSERT_EQ(got.slots.size(), keys.size());
    std::vector<Op> ops;
    for (size_t i = 0; i < keys.size(); ++i) {
      Fill(rank, got.slots[i], static_cast<uint8_t>(first + i));
      ops.push_back(Op{OpKind::kPublish, got.slots[i], keys[i]});
    }
    for (uint32_t slot : got.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
    ASSERT_TRUE(manager->Apply(id, ops).ok);
  }

  // Take every slot of the pool, which evicts all it caches, scribble over the
  // pool as an engine reusing it would, and give the slots back empty.
  void EvictAll(int rank) {
    const std::string id = "r" + std::to_string(rank);
    AllocateResult got = manager->Allocate(id, kSlots);
    ASSERT_EQ(got.slots.size(), kSlots);
    std::memset(memory[rank][0].data(), 0xEE, kBytes0);
    std::memset(memory[rank][1].data(), 0xEE, kBytes1);
    std::vector<Op> ops;
    for (uint32_t slot : got.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
    ASSERT_TRUE(manager->Apply(id, ops).ok);
  }

  PoolStats StatsOf(const std::string& id) {
    for (const PoolStats& stats : manager->Stats()) {
      if (stats.pool_id == id) return stats;
    }
    return PoolStats{};
  }

  // A small store whose own eviction is wired to the pools, as the standalone
  // server wires it: 100 pages, so it evicts at 95 down to 90.
  void BringEvicting(const l1::BackingStoreOptions& options) {
    BringStore(100);
    manager = std::make_shared<PoolManager>(l1::MakeHostMemoryApi());
    manager->SetBackingStore(store, options);
    ASSERT_TRUE(standalone::ConnectL1StoreEviction(client.get(), manager));
    BringPool(0);
    BringPool(1);
    const std::vector<std::string> spaces = manager->StoreSpaces();
    ASSERT_EQ(spaces.size(), 1u);
    space = spaces[0];
  }
  // Whether the store holds the object of the pools' `key`.
  // Asks without a lookup's lease, which would keep the key from eviction.
  bool InStore(const std::string& key) {
    return client->BatchContains({standalone::L1StoreKey(space, key)}).front();
  }
  // Put one-page objects of someone else's into the store, one at a time,
  // until `done`: what pushes it over its watermark.
  template <typename Fn>
  bool FillStoreUntil(Fn&& done) {
    const std::vector<uint8_t> page(kPage, 0x5A);
    for (int i = 0; i < 400; ++i) {
      if (done()) return true;
      client->Put("filler/" + std::to_string(fillers++), reinterpret_cast<uintptr_t>(page.data()),
                  page.size());
      // The store evicts in the background once a put leaves it over the mark.
      for (int wait = 0; wait < 20 && !done(); ++wait) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    return done();
  }
  template <typename Fn>
  static bool Eventually(Fn&& done) {
    for (int i = 0; i < 5000; ++i) {
      if (done()) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }
  uint64_t DroppedHeld() {
    return StatsOf("r0").store_dropped_held_slots + StatsOf("r1").store_dropped_held_slots;
  }

  void AnEngineLoadsThenTheStoreFillsUp(bool refresh);
  void APoolWritesWhatTheOtherNodeHolds(bool refresh);
  void APoolWritesWhatTheMasterWronglySaysIsStored(bool refresh);

  std::unique_ptr<IUMBPClient> client;
  std::unique_ptr<IUMBPClient> other;  // node B's (`BringTwoNodes`)
  std::unique_ptr<MasterServer> master;
  std::thread master_thread;
  std::shared_ptr<l1::BackingStore> store;
  std::shared_ptr<PoolManager> manager;
  std::vector<uint8_t> memory[2][2];
  std::string space;
  int fillers = 0;
};

TEST_F(L1BackingStoreTest, AnEvictedSlotIsStoredAsOneObjectAndReadBackIntoAnotherPool) {
  Bring();
  Cache(0, {"a", "b", "c"}, 1);
  EvictAll(0);
  EXPECT_EQ(StatsOf("r0").written_back_slots, 3u);
  EXPECT_EQ(StatsOf("r0").lost_slots, 0u);
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("r1", {"a", "b", "c", "never"}, probe).available, 3u);
  FetchResult fetched = manager->Fetch("r1", {"a", "b", "c", "never"});
  ASSERT_TRUE(fetched.status.ok) << fetched.status.error;
  ASSERT_EQ(fetched.slots.size(), 3u);
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_TRUE(Holds(1, fetched.slots[i], static_cast<uint8_t>(1 + i))) << "key " << i;
  }
  EXPECT_EQ(fetched.copied_bytes, 3 * kSlotBytes);
  EXPECT_EQ(StatsOf("r1").loaded_slots, 3u);
  // And into slots the caller already holds, in the pool that evicted them.
  AllocateResult held = manager->Allocate("r0", 2);
  FetchOptions into;
  into.dst_slots = held.slots;
  FetchResult filled = manager->Fetch("r0", {"c", "a"}, into);
  ASSERT_EQ(filled.copied_slots, 2u);
  EXPECT_TRUE(Holds(0, held.slots[0], 3));
  EXPECT_TRUE(Holds(0, held.slots[1], 1));
}

TEST_F(L1BackingStoreTest, TheObjectsAreTheStoresOwn) {
  Bring();
  Cache(0, {"a"}, 9);
  EvictAll(0);
  FetchOptions probe;
  probe.probe_only = true;
  ASSERT_EQ(manager->Fetch("r1", {"a"}, probe).available, 1u);
  // Emptying the store empties what the pools can find: they kept no copy and
  // no index of their own.
  ASSERT_TRUE(client->Clear());
  EXPECT_EQ(manager->Fetch("r1", {"a"}, probe).available, 0u);
  EXPECT_TRUE(manager->Fetch("r1", {"a"}).slots.empty());
}

TEST_F(L1BackingStoreTest, KeysOfOpaqueBytesAreStoredUnderTextKeys) {
  Bring();
  const std::string binary("\x00\xff\x80 k\n", 6);
  const std::string plain = "00ff80206b0a";  // the hex of the one above
  Cache(0, {binary, plain}, 20);
  EvictAll(0);
  EXPECT_EQ(StatsOf("r0").written_back_slots, 2u);
  FetchResult fetched = manager->Fetch("r1", {binary, plain});
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 20));
  EXPECT_TRUE(Holds(1, fetched.slots[1], 21));
  EXPECT_EQ(standalone::L1StoreKey("g/1", "abc"), "l1/g/1/s/abc");
  EXPECT_EQ(standalone::L1StoreKey("g/1", binary), "l1/g/1/x/" + plain);
  EXPECT_NE(standalone::L1StoreKey("g/1", binary), standalone::L1StoreKey("g/1", plain));
}

// Eviction runs asynchronously, so a burst can exceed free space before the next watermark pass.
TEST_F(L1BackingStoreTest, TheStoresCapacityAndEvictionDecideWhatIsKept) {
  Bring(/*pages=*/12);  // four slots' worth: a slot takes three pages
  const std::vector<std::string> first = {"a0", "a1", "a2", "a3", "a4", "a5"};
  const std::vector<std::string> second = {"b0", "b1", "b2", "b3", "b4", "b5"};
  Cache(0, first, 1);
  EvictAll(0);
  Cache(0, second, 41);
  EvictAll(0);
  PoolStats stats = StatsOf("r0");
  EXPECT_EQ(stats.written_back_slots + stats.lost_slots, 12u);
  EXPECT_GE(stats.written_back_slots, 1u);
  EXPECT_LE(stats.written_back_slots, 4u) << "more slots were taken than the store has pages for";
  size_t found = 0;
  for (size_t i = 0; i < 12; ++i) {
    const std::string& key = i < 6 ? first[i] : second[i - 6];
    FetchResult fetched = manager->Fetch("r1", {key});
    if (fetched.slots.empty()) continue;
    ++found;
    EXPECT_TRUE(Holds(1, fetched.slots[0], static_cast<uint8_t>(i < 6 ? 1 + i : 41 + i - 6)))
        << key;
  }
  EXPECT_GE(found, 1u);
  EXPECT_LE(found, stats.written_back_slots);
  // The store was left over its high watermark: its evictor makes room, and a
  // slot evicted from L1 after that is stored.
  const uint64_t before = stats.written_back_slots;
  for (int round = 0; round < 200 && StatsOf("r0").written_back_slots == before; ++round) {
    Cache(0, {"late" + std::to_string(round)}, static_cast<uint8_t>(90 + round));
    EvictAll(0);
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  EXPECT_GT(StatsOf("r0").written_back_slots, before)
      << "the store never made room for a later eviction";
}

// UMBP_L1_PEER_SOURCE=0: the pools share the store and nothing else. A slot
// the other pool still holds is out of reach until that pool's eviction has
// made it an object of the store.
TEST_F(L1BackingStoreTest, WithoutPeerSourcesAPoolIsServedFromTheStoreOnly) {
  Bring();
  manager->SetPeerSource(false);
  Cache(0, {"a", "b"}, 11);
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("r1", {"a", "b"}, probe).available, 0u);
  EXPECT_TRUE(manager->Fetch("r1", {"a", "b"}).slots.empty());
  EvictAll(0);
  EXPECT_EQ(StatsOf("r0").written_back_slots, 2u);
  EXPECT_EQ(manager->Fetch("r1", {"a", "b"}, probe).available, 2u);
  FetchResult fetched = manager->Fetch("r1", {"a", "b"});
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 11));
  EXPECT_TRUE(Holds(1, fetched.slots[1], 12));
  EXPECT_EQ(StatsOf("r1").loaded_slots, 2u);
  EXPECT_EQ(StatsOf("r1").fetched_in_slots, 2u);
  EXPECT_EQ(StatsOf("r0").served_out_slots, 0u);
}

// UMBP_L1_DRAM_WRITE=publish over the real store: what a rank has just
// published, and still holds, is an object of the store, and the only way
// another rank gets it when pools are not each other's sources.
TEST_F(L1BackingStoreTest, WriteThroughMakesAPublishedBlockAnObjectOfTheStoreAtOnce) {
  BringStore(256);
  manager = std::make_shared<PoolManager>(l1::MakeHostMemoryApi());
  l1::BackingStoreOptions options;
  options.write_at_publish = true;
  manager->SetBackingStore(store, options);
  manager->SetPeerSource(false);
  BringPool(0);
  BringPool(1);
  AllocateResult got = manager->Allocate("r0", 2);
  ASSERT_EQ(got.slots.size(), 2u);
  Fill(0, got.slots[0], 31);
  Fill(0, got.slots[1], 32);
  ASSERT_TRUE(manager
                  ->Apply("r0", {Op{OpKind::kPublish, got.slots[0], "a"},
                                 Op{OpKind::kPublish, got.slots[1], "b"}})
                  .ok);  // published, and held: a request is still using them
  for (int i = 0; i < 5000 && StatsOf("r0").unstored_slots != 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  PoolStats stats = StatsOf("r0");
  EXPECT_EQ(stats.unstored_slots, 0u);
  EXPECT_EQ(stats.published_slots, 2u);
  EXPECT_EQ(stats.offered_slots, 2u);
  EXPECT_EQ(stats.written_ahead_slots, 2u);
  EXPECT_EQ(stats.evicted, 0u);
  FetchResult fetched = manager->Fetch("r1", {"a", "b"});
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 31));
  EXPECT_TRUE(Holds(1, fetched.slots[1], 32));
  EXPECT_EQ(StatsOf("r1").loaded_slots, 2u);
  EXPECT_EQ(StatsOf("r0").served_out_slots, 0u);
}

TEST_F(L1BackingStoreTest, ClearingAPoolPutsItsGroupsObjectsOutOfReach) {
  Bring();
  Cache(0, {"a"}, 3);
  EvictAll(0);
  ASSERT_TRUE(manager->Clear("r0").ok);
  EXPECT_TRUE(manager->Fetch("r1", {"a"}).slots.empty());
  // The same key, written after the Clear, is a new object.
  Cache(0, {"a"}, 4);
  EvictAll(0);
  FetchResult fetched = manager->Fetch("r1", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 4));
}

TEST_F(L1BackingStoreTest, AClosedStoreTakesNothingAndThePoolsCarryOn) {
  Bring();
  Cache(0, {"a"}, 3);
  client->Close();
  EvictAll(0);
  EXPECT_EQ(StatsOf("r0").written_back_slots, 0u);
  EXPECT_EQ(StatsOf("r0").lost_slots, 1u);
  EXPECT_TRUE(manager->Fetch("r1", {"a"}).slots.empty());
}

TEST_F(L1BackingStoreTest, AnAllocationTwoPoolsShareIsRegisteredOnce) {
  BringStore(16);
  std::vector<uint8_t> shared(1 << 16);
  std::string error;
  ASSERT_TRUE(store->AddMemory(shared.data(), shared.size(), 0, &error)) << error;
  ASSERT_TRUE(store->AddMemory(shared.data(), shared.size() / 2, 0, &error)) << error;
  EXPECT_FALSE(store->AddMemory(shared.data(), shared.size() * 2, 0, &error));
  EXPECT_FALSE(error.empty());
  // Still registered for its other user after the first has gone: the object
  // is written from it and read back into it.
  store->RemoveMemory(shared.data());
  for (size_t i = 0; i < 8192; ++i) shared[i] = static_cast<uint8_t>(i * 13);
  l1::BackingStore::Block block;
  block.key = "k";
  block.fragments = {{shared.data(), 5000}, {shared.data() + 5000, 3192}};
  ASSERT_EQ(store->Write("space", {block}), std::vector<bool>({true}));
  EXPECT_EQ(store->Contains("space", {"k", "other"}), std::vector<bool>({true, false}));
  EXPECT_EQ(store->Contains("elsewhere", {"k"}), std::vector<bool>({false}));
  block.fragments = {{shared.data() + 20000, 100}, {shared.data() + 30000, 8092}};
  ASSERT_EQ(store->Read("space", {block}), std::vector<bool>({true}));
  EXPECT_EQ(std::memcmp(shared.data() + 20000, shared.data(), 100), 0);
  EXPECT_EQ(std::memcmp(shared.data() + 30000, shared.data() + 100, 8092), 0);
  // A key already stored is not an error: the pools may offer one twice.
  EXPECT_EQ(store->Write("space", {block}), std::vector<bool>({true}));
  store->RemoveMemory(shared.data());
}

// ---- The store's own eviction, over the real store. ----

TEST_F(L1BackingStoreTest, AStoreKeyGivesBackThePoolsKeyAndItsSpace) {
  const std::vector<std::string> spaces = {"g/2x00/7", "g/2x00/71", "h/1xff/7"};
  const std::string binary("\x00\xff\x80 k\n", 6);
  for (size_t i = 0; i < spaces.size(); ++i) {
    for (const std::string& key : {std::string("plain"), binary, std::string("a/s/b/x/c")}) {
      size_t space_index = 99;
      std::string back;
      ASSERT_TRUE(standalone::SplitL1StoreKey(standalone::L1StoreKey(spaces[i], key), spaces,
                                              &space_index, &back));
      EXPECT_EQ(space_index, i);
      EXPECT_EQ(back, key);
    }
  }
  size_t space_index = 0;
  std::string back;
  EXPECT_FALSE(standalone::SplitL1StoreKey("filler/3", spaces, &space_index, &back));
  EXPECT_FALSE(standalone::SplitL1StoreKey(standalone::L1StoreKey("g/2x00/8", "k"), spaces,
                                           &space_index, &back));
}

TEST_F(L1BackingStoreTest, AKeyTheStoreEvictsWhileAPoolHoldsItIsWrittenAgainAndNotLost) {
  l1::BackingStoreOptions options;
  options.ahead = 1.0;  // every cached last copy is kept written: none is named to the store
  BringEvicting(options);
  Cache(0, {"a", "b"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("r0").written_ahead_slots == 2; }));
  ASSERT_TRUE(InStore("a"));
  // Its own order: "a" and "b" are the oldest objects it has.
  ASSERT_TRUE(FillStoreUntil([&] { return DroppedHeld() == 2; }))
      << "the store never said it dropped the keys r0 holds";
  EXPECT_EQ(StatsOf("r0").store_released_slots, 0u);
  EXPECT_GE(StatsOf("r0").store_dropped_keys, 2u);
  // Written again by the writer ahead, as content never written is.
  ASSERT_TRUE(Eventually(
      [&] { return StatsOf("r0").written_ahead_slots >= 4 && InStore("a") && InStore("b"); }));
  EvictAll(0);
  EXPECT_EQ(StatsOf("r0").lost_slots, 0u);
  FetchResult fetched = manager->Fetch("r1", {"a", "b"});
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
  EXPECT_TRUE(Holds(1, fetched.slots[1], 2));
  EXPECT_EQ(StatsOf("r1").loaded_slots, 2u);
}

// UMBP_L1_STORE_EVICT_HELD=1 (the default): a store over its watermark drops
// the keys the pools still hold before its own coldest, which no pool holds
// and would be gone for good. Once nothing held is left to name, its own
// order takes over, and what only the store had is evicted as before.
//
// The store is not asked whether it holds a key while it is being filled: a
// lookup there leases the key (UMBP_LOOKUP_LEASE_MS) and would keep it from
// being evicted.
TEST_F(L1BackingStoreTest, AFullStoreDropsWhatThePoolsStillHoldBeforeItsOwnColdest) {
  BringEvicting(l1::BackingStoreOptions{});
  Cache(0, {"c", "d"}, 3);
  EvictAll(0);  // "c", "d": in the store only, and its oldest objects
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("r1", {"a", "b"}).slots.size(), 2u);  // in r1 and in the store
  ASSERT_TRUE(FillStoreUntil([&] { return DroppedHeld() == 2; }))
      << "the store did not take the keys r1 holds";
  EXPECT_EQ(StatsOf("r1").store_released_slots, 2u);
  EXPECT_EQ(StatsOf("r1").store_dropped_keys, 2u) << "what only the store has was spared";
  // Nothing was lost: r1 still serves them.
  FetchResult from_l1 = manager->Fetch("r0", {"a", "b"});
  ASSERT_EQ(from_l1.slots.size(), 2u);
  EXPECT_TRUE(Holds(0, from_l1.slots[0], 1));
  EXPECT_EQ(StatsOf("r0").loaded_slots, 0u);
  // Over the mark again, with no stored key left in a pool: the store's own
  // coldest go now, as they always did.
  ASSERT_TRUE(FillStoreUntil([&] { return StatsOf("r1").store_dropped_keys == 4; }))
      << "a key only the store holds must still be evictable";
  EXPECT_EQ(DroppedHeld(), 2u);
  EXPECT_FALSE(InStore("a"));
  EXPECT_FALSE(InStore("b"));
  EXPECT_FALSE(InStore("c"));
  EXPECT_FALSE(InStore("d"));
  // And the keys the store gave up go back to it when L1 evicts them.
  EvictAll(0);
  EvictAll(1);
  EXPECT_EQ(StatsOf("r0").lost_slots + StatsOf("r1").lost_slots, 0u);
  EXPECT_EQ(StatsOf("r0").written_back_slots + StatsOf("r1").written_back_slots, 6u);
  FetchResult back = manager->Fetch("r0", {"a", "b"});
  ASSERT_EQ(back.slots.size(), 2u);
  EXPECT_TRUE(Holds(0, back.slots[0], 1));
  EXPECT_TRUE(Holds(0, back.slots[1], 2));
}

// UMBP_L1_STORE_EVICT_HELD=0: the store goes by its own order alone, so what
// only it holds is the first to go; the pools are still told what it dropped.
TEST_F(L1BackingStoreTest, WithTheSwitchOffAFullStoreGoesByItsOwnOrderAlone) {
  l1::BackingStoreOptions options;
  options.release_held = false;
  BringEvicting(options);
  Cache(0, {"c", "d"}, 3);
  EvictAll(0);
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("r1", {"a", "b"}).slots.size(), 2u);
  ASSERT_TRUE(FillStoreUntil([&] { return StatsOf("r1").store_dropped_keys >= 2; }));
  EXPECT_EQ(StatsOf("r1").store_dropped_keys, 2u);
  EXPECT_EQ(DroppedHeld(), 0u) << "its coldest were the two no pool holds";
  EXPECT_EQ(StatsOf("r1").store_released_slots, 0u);
  EXPECT_TRUE(InStore("a"));
  EXPECT_TRUE(InStore("b"));
  EXPECT_TRUE(manager->Fetch("r0", {"c"}).slots.empty()) << "gone for good";
}

// UMBP_L1_DRAM_LOAD_REMOVE=1 against the real store: the copy it served is given
// up once its read lease is over (the first try, made at once here, finds the
// lease and is repeated), and the block is written again when r1 lets it go.
TEST_F(L1BackingStoreTest, LoadAndRemoveFreesTheStoresCopyOnceItsReadLeaseIsOver) {
  l1::BackingStoreOptions options;
  options.remove_on_load = true;
  options.remove_delay_ms = 0;
  BringEvicting(options);
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);
  ASSERT_TRUE(InStore("a"));
  ASSERT_TRUE(InStore("b"));
  FetchResult fetched = manager->Fetch("r1", {"a", "b"});
  ASSERT_EQ(fetched.slots.size(), 2u);
  bool gone = false;
  for (int i = 0; i < 12000 && !gone; ++i) {
    gone = !InStore("a") && !InStore("b");
    if (!gone) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(gone) << "the store kept what r1 had loaded";
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
  EXPECT_TRUE(Holds(1, fetched.slots[1], 2));
  const uint64_t written_before = StatsOf("r1").written_back_slots;
  EvictAll(1);
  EXPECT_EQ(StatsOf("r1").written_back_slots, written_before + 2) << "not written again";
  EXPECT_EQ(StatsOf("r1").lost_slots, 0u);
  EXPECT_TRUE(InStore("a"));
  FetchResult back = manager->Fetch("r0", {"a", "b"});
  ASSERT_EQ(back.slots.size(), 2u);
  EXPECT_TRUE(Holds(0, back.slots[0], 1));
  EXPECT_TRUE(Holds(0, back.slots[1], 2));
}

// Clearing the store is told to the pools too: what they hold is written again.
TEST_F(L1BackingStoreTest, AClearedStoreIsToldToThePools) {
  BringEvicting(l1::BackingStoreOptions{});
  Cache(0, {"a"}, 5);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("r1", {"a"}).slots.size(), 1u);
  ASSERT_TRUE(client->Clear());
  EXPECT_EQ(StatsOf("r1").unstored_slots, 1u);
  EvictAll(1);
  EXPECT_EQ(StatsOf("r1").written_back_slots, 1u);
  EXPECT_EQ(StatsOf("r1").lost_slots, 0u);
  FetchResult fetched = manager->Fetch("r0", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(0, fetched.slots[0], 5));
}

// ---- The recheck before a last copy goes (UMBP_L1_STORE_RECHECK). ----

// The call the recheck makes, against the real store: a key it holds is
// renewed in the store's own eviction order, and nothing is leased -- the key
// still goes when its turn comes, where a key a lookup has leased stays.
TEST_F(L1BackingStoreTest, ARecheckRenewsAKeyInTheStoresEvictionOrderAndLeasesNothing) {
  // A lookup's lease, were one taken, outlasts this test.
  setenv("UMBP_LOOKUP_LEASE_MS", "60000", 1);
  BringEvicting(l1::BackingStoreOptions{});
  unsetenv("UMBP_LOOKUP_LEASE_MS");
  Cache(0, {"a", "b", "c"}, 1);
  EvictAll(0);  // in the store only, and its three oldest objects: 9 of 100 pages
  ASSERT_TRUE(FillStoreUntil([&] { return fillers == 80; }));  // 89 pages: under the mark
  const auto has_filler = [&](int i) -> bool {
    return client->BatchContains({"filler/" + std::to_string(i)}).front();
  };
  ASSERT_TRUE(InStore("a") && InStore("b") && InStore("c") && has_filler(0));

  EXPECT_EQ(store->Recheck(space, {"a", "never"}), std::vector<bool>({true, false}));
  EXPECT_EQ(store->Lookup(space, {"b"}), std::vector<bool>({true}));  // the control: leased

  // Over the mark: the store evicts its coldest. That was "a"; it is "c" now,
  // "b" being leased and "a" the most recently used of all it holds.
  ASSERT_TRUE(FillStoreUntil([&] { return !InStore("c"); }));
  EXPECT_TRUE(InStore("a")) << "the recheck did not renew it: it went with its neighbour";
  EXPECT_TRUE(InStore("b"));
  // And on, until everything older than the recheck has gone: then "a" goes
  // too, which a lease would not have let it.
  ASSERT_TRUE(FillStoreUntil([&] { return !InStore("a"); }))
      << "the recheck left the key unevictable";
  EXPECT_FALSE(has_filler(79)) << "it went before objects put before it was renewed";
  EXPECT_TRUE(InStore("b")) << "the control's lease did not hold: the test shows nothing";
}

// Two nodes. The store's copy of a block is on node B; the pool that holds
// the block is on node A, whose own store's reports say nothing about it.
// The recheck reaches node B: it renews the copy there while L1 holds the
// block, and when node B drops the copy the block is written again before
// its last L1 copy goes.
TEST_F(L1BackingStoreTest, ARecheckAsksTheNodeThatHoldsTheCopyAndWritesAgainWhatItDropped) {
  l1::BackingStoreOptions options;
  options.ahead = 1.0;
  options.recheck = true;
  options.recheck_valid_ms = 0;  // every sweep of the writer ahead asks
  BringTwoNodes(options);
  const std::string store_key = standalone::L1StoreKey(space, "a");
  PutOnTheOtherNode("a", 1);  // node B's oldest object: 3 pages
  FillTheOtherNode(88);       // 91 of its 100 pages: under the mark
  ASSERT_TRUE(OnTheOtherNode(store_key));
  ASSERT_TRUE(OnTheOtherNode("filler/0"));

  // r0 computes "a". The writer ahead offers it, the master answers that it
  // is stored already -- on node B -- and r0 remembers it as stored.
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("r0").unstored_slots == 0; }));
  // From here on the writer ahead asks node B about it, sweep after sweep.
  ASSERT_TRUE(Eventually([&] { return StatsOf("r0").store_recheck_touched_slots >= 2; }))
      << "node B was not asked, or did not answer";
  EXPECT_EQ(StatsOf("r0").store_recheck_missing_slots, 0u);
  EXPECT_EQ(StatsOf("r0").written_ahead_slots, 1u) << "the store has it: nothing to write";

  // Node B goes over its mark and evicts its coldest. Its oldest object is
  // "a" -- never read, never rewritten -- but the recheck has renewed it.
  FillTheOtherNode(5);
  ASSERT_TRUE(GoneFromTheOtherNode("filler/0")) << "node B did not evict";
  EXPECT_TRUE(OnTheOtherNode(store_key)) << "node B evicted a block L1 was still holding";

  // Node B drops everything, and no pool of node A is told.
  ASSERT_TRUE(other->Clear());
  const uint64_t missing = StatsOf("r0").store_recheck_missing_slots;
  EXPECT_EQ(missing, 0u);
  ASSERT_TRUE(Eventually([&] { return StatsOf("r0").store_recheck_missing_slots == 1; }))
      << "the recheck did not find out";
  // Written again -- to node A's own store this time -- with "a" still in L1.
  ASSERT_TRUE(Eventually([&] {
    const PoolStats stats = StatsOf("r0");
    return stats.written_ahead_slots == 2 && stats.unstored_slots == 0;
  }));
  EXPECT_EQ(StatsOf("r0").evicted, 0u);
  EvictAll(0);
  EXPECT_EQ(StatsOf("r0").lost_slots, 0u);
  FetchResult fetched = manager->Fetch("r1", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u) << "the block is gone from L1 and from every store";
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
}

// The same two nodes with the recheck off: the bug it is for. Node B drops
// the copy, node A's pool still counts the block as stored, evicts its last
// L1 copy without a write, and the block is gone everywhere, uncounted.
TEST_F(L1BackingStoreTest, WithTheRecheckOffABlockAnotherNodeDroppedIsLostUnseen) {
  l1::BackingStoreOptions options;
  options.ahead = 1.0;
  BringTwoNodes(options);
  PutOnTheOtherNode("a", 1);
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("r0").unstored_slots == 0; }));
  ASSERT_TRUE(other->Clear());
  std::this_thread::sleep_for(std::chrono::milliseconds(200));  // sweeps of the writer ahead
  EXPECT_EQ(StatsOf("r0").unstored_slots, 0u) << "still believed stored";
  EvictAll(0);
  const PoolStats stats = StatsOf("r0");
  EXPECT_EQ(stats.store_rechecked_slots, 0u);
  EXPECT_EQ(stats.written_ahead_slots, 1u);
  EXPECT_EQ(stats.written_back_slots, 0u);
  EXPECT_EQ(stats.lost_slots, 0u) << "not even counted";
  EXPECT_TRUE(manager->Fetch("r1", {"a"}).slots.empty());
}

// ---- The refresh on a deduplicated write (UMBP_L1_STORE_REFRESH_ON_DEDUP). ----
//
// What a serving engine does: it loads a block into a slot it holds
// (`FetchOptions::dst_slots`) and publishes it itself, so the pools do not
// know the store has it; when the block's last L1 copy goes it is written,
// and the store, which has the key, copies nothing. In the real store's
// eviction order the copy is then as old as the load -- unless the refresh is
// on, which renews it as the write would have.

// "a" and "b" are the store's two oldest objects; r1 loads "a" as an engine
// does, others' objects follow, and r1 then gives "a" up. Returns once the
// store has gone over its mark and evicted its coldest.
void L1BackingStoreTest::AnEngineLoadsThenTheStoreFillsUp(bool refresh) {
  l1::BackingStoreOptions options;
  options.refresh_on_dedup = refresh;
  BringEvicting(options);
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);  // in the store only: 6 of its 100 pages
  AllocateResult held = manager->Allocate("r1", 1);
  ASSERT_EQ(held.slots.size(), 1u);
  FetchOptions into;
  into.dst_slots = held.slots;
  ASSERT_EQ(manager->Fetch("r1", {"a"}, into).copied_slots, 1u);
  ASSERT_TRUE(Holds(1, held.slots[0], 1));
  ASSERT_TRUE(manager
                  ->Apply("r1", {Op{OpKind::kPublish, held.slots[0], "a"},
                                 Op{OpKind::kRelease, held.slots[0], ""}})
                  .ok);
  ASSERT_EQ(StatsOf("r1").loaded_slots, 1u);
  ASSERT_EQ(StatsOf("r1").unstored_slots, 1u)
      << "the pools know that the store has what an engine loaded: the premise is gone";
  // Others' objects, after the load: 90 pages, still under the mark.
  ASSERT_TRUE(FillStoreUntil([&] { return fillers == 84; }));
  ASSERT_TRUE(InStore("a") && InStore("b"));

  EvictAll(1);  // the last L1 copy of "a" goes: written, and the store has it
  const PoolStats stats = StatsOf("r1");
  EXPECT_EQ(stats.written_back_slots, 1u);
  EXPECT_EQ(stats.lost_slots, 0u);
  EXPECT_EQ(stats.store_dedup_slots, refresh ? 1u : 0u);
  EXPECT_EQ(stats.store_dedup_refreshed_slots, refresh ? 1u : 0u);
  EXPECT_EQ(stats.store_dedup_rewritten_slots, 0u) << "nothing is copied either way";
  EXPECT_EQ(stats.store_dedup_unconfirmed_slots, 0u);
  EXPECT_EQ(stats.store_rechecked_slots, 0u) << "the block was never remembered as stored";
  EXPECT_EQ(StatsOf("r0").lost_slots, 0u);

  // Over the mark: five pages' worth of the coldest go, "b" first.
  ASSERT_TRUE(FillStoreUntil([&] { return !InStore("b"); }));
}

TEST_F(L1BackingStoreTest, AnEngineLoadedBlockWrittenAgainIsTheStoresFreshestWithTheRefreshOn) {
  ASSERT_NO_FATAL_FAILURE(AnEngineLoadsThenTheStoreFillsUp(/*refresh=*/true));
  const auto has_filler = [&](int i) -> bool {
    return client->BatchContains({"filler/" + std::to_string(i)}).front();
  };
  // The store's pass frees five pages: "b" and the two oldest objects put
  // after the load.
  ASSERT_TRUE(Eventually([&] { return !has_filler(0) && !has_filler(1); }))
      << "objects put after the load did not go first";
  EXPECT_TRUE(InStore("a")) << "the copy kept the age of its load: it went with the coldest";
  // Renewed, not leased: it goes when everything older than its write has.
  ASSERT_TRUE(FillStoreUntil([&] { return !InStore("a"); }));
  EXPECT_FALSE(has_filler(83));
  // And it is gone from the pools' point of view too: nothing serves it.
  EXPECT_TRUE(manager->Fetch("r0", {"a"}).slots.empty());
}

TEST_F(L1BackingStoreTest, WithTheRefreshOffAnEngineLoadedBlockKeepsTheAgeOfItsLoad) {
  ASSERT_NO_FATAL_FAILURE(AnEngineLoadsThenTheStoreFillsUp(/*refresh=*/false));
  const auto has_filler = [&](int i) -> bool {
    return client->BatchContains({"filler/" + std::to_string(i)}).front();
  };
  // The same pass: "b", then "a" -- six pages, which covers the five.
  ASSERT_TRUE(Eventually([&] { return !InStore("a"); }))
      << "not evicted with the coldest: the write renewed it with the switch off";
  EXPECT_TRUE(has_filler(0)) << "an object put after its load went before it";
}

// Two nodes under a master. The copy is on node B, its oldest object; the
// pool that writes the block is on node A. The master answers the write
// "already exists". Returns with node B over its mark and its coldest
// evicted.
void L1BackingStoreTest::APoolWritesWhatTheOtherNodeHolds(bool refresh) {
  l1::BackingStoreOptions options;
  options.ahead = 1.0;
  options.refresh_on_dedup = refresh;
  BringTwoNodes(options);
  const std::string store_key = standalone::L1StoreKey(space, "a");
  PutOnTheOtherNode("a", 1);  // 3 pages
  FillTheOtherNode(88);       // 91 of node B's 100 pages: under the mark
  ASSERT_TRUE(OnTheOtherNode(store_key));

  Cache(0, {"a"}, 1);  // the writer ahead offers it
  ASSERT_TRUE(Eventually([&] { return StatsOf("r0").unstored_slots == 0; }));
  const PoolStats stats = StatsOf("r0");
  EXPECT_EQ(stats.written_ahead_slots, 1u);
  EXPECT_EQ(stats.store_dedup_slots, refresh ? 1u : 0u);
  EXPECT_EQ(stats.store_dedup_refreshed_slots, refresh ? 1u : 0u)
      << "the node that holds the copy did not confirm the master's \"already exists\"";
  EXPECT_EQ(stats.store_dedup_rewritten_slots, 0u) << "nothing is copied either way";
  EXPECT_EQ(stats.lost_slots, 0u);
  // Node A's own store was given nothing: the copy is node B's.
  EXPECT_EQ(client->BatchTouch({store_key}), 0u);

  FillTheOtherNode(5);  // over the mark: node B evicts five pages' worth of its coldest
}

TEST_F(L1BackingStoreTest, ADeduplicatedWriteIsRefreshedOnTheNodeThatHoldsTheCopy) {
  ASSERT_NO_FATAL_FAILURE(APoolWritesWhatTheOtherNodeHolds(/*refresh=*/true));
  const std::string store_key = standalone::L1StoreKey(space, "a");
  ASSERT_TRUE(GoneFromTheOtherNode("filler/0")) << "node B did not evict";
  EXPECT_TRUE(OnTheOtherNode(store_key))
      << "node B evicted the block as its oldest object: the write did not renew it there";
  EvictAll(0);
  EXPECT_EQ(StatsOf("r0").lost_slots, 0u);
  EXPECT_EQ(client->BatchRefresh({store_key}), std::vector<bool>({true}))
      << "L1 let go of the block and no store has it";
}

TEST_F(L1BackingStoreTest, WithTheRefreshOffADeduplicatedWriteLeavesTheOtherNodesCopyOld) {
  ASSERT_NO_FATAL_FAILURE(APoolWritesWhatTheOtherNodeHolds(/*refresh=*/false));
  const std::string store_key = standalone::L1StoreKey(space, "a");
  // Node B's pass takes its oldest: "a" (three pages) and two fillers.
  ASSERT_TRUE(GoneFromTheOtherNode(store_key))
      << "not evicted as node B's oldest: the write renewed it with the switch off";
  EXPECT_TRUE(OnTheOtherNode("filler/10")) << "objects put after it went before it";
  // And node A's pool, which still counts the block as stored, loses it.
  EvictAll(0);
  EXPECT_EQ(StatsOf("r0").written_back_slots, 0u);
  EXPECT_EQ(StatsOf("r0").lost_slots, 0u) << "unseen";
  EXPECT_EQ(client->BatchRefresh({store_key}), std::vector<bool>({false}));
}

// Two nodes, and a master whose index is behind: node B has evicted the
// copy and the master has not heard. The master answers node A's write
// "already exists". Returns once node A's writer ahead has offered the block.
void L1BackingStoreTest::APoolWritesWhatTheMasterWronglySaysIsStored(bool refresh) {
  l1::BackingStoreOptions options;
  options.ahead = 1.0;
  options.refresh_on_dedup = refresh;
  BringTwoNodes(options);
  const std::string store_key = standalone::L1StoreKey(space, "a");
  PutOnTheOtherNode("a", 1);  // node B's oldest object, and the master knows of it
  // Node B fills to its mark and evicts its coldest: "a", then two fillers.
  // It tells the master nothing (and the master never heard of the fillers,
  // so what node B says of them is its own store's word).
  FillTheOtherNode(92);
  ASSERT_TRUE(Eventually([&] { return !OnTheOtherNode("filler/0"); })) << "node B did not evict";
  ASSERT_EQ(other->BatchTouch({store_key}), 0u) << "node B still holds the block";
  ASSERT_TRUE(client->BatchContains({store_key}).front())
      << "the master has heard of the drop: its index is not behind";

  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("r0").unstored_slots == 0; }));
  EXPECT_EQ(StatsOf("r0").written_ahead_slots, 1u);
}

TEST_F(L1BackingStoreTest, AnAlreadyExistsTheNodeHasDroppedIsWrittenForReal) {
  ASSERT_NO_FATAL_FAILURE(APoolWritesWhatTheMasterWronglySaysIsStored(/*refresh=*/true));
  const std::string store_key = standalone::L1StoreKey(space, "a");
  const PoolStats stats = StatsOf("r0");
  EXPECT_EQ(stats.store_dedup_slots, 1u);
  EXPECT_EQ(stats.store_dedup_refreshed_slots, 0u);
  EXPECT_EQ(stats.store_dedup_rewritten_slots, 1u) << "not copied onto this node";
  EXPECT_EQ(stats.store_dedup_unconfirmed_slots, 0u);
  EXPECT_EQ(client->BatchTouch({store_key}), 1u) << "node A's store does not hold the block";
  EvictAll(0);
  EXPECT_EQ(StatsOf("r0").lost_slots, 0u);
  FetchResult fetched = manager->Fetch("r1", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u) << "the block is gone from L1 and from every store";
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
}

TEST_F(L1BackingStoreTest, WithTheRefreshOffAnAlreadyExistsTheNodeHasDroppedLosesTheBlockUnseen) {
  ASSERT_NO_FATAL_FAILURE(APoolWritesWhatTheMasterWronglySaysIsStored(/*refresh=*/false));
  const std::string store_key = standalone::L1StoreKey(space, "a");
  EXPECT_EQ(StatsOf("r0").store_dedup_slots, 0u);
  EXPECT_EQ(client->BatchTouch({store_key}), 0u) << "marked stored, and copied nowhere";
  EvictAll(0);
  EXPECT_EQ(StatsOf("r0").written_back_slots, 0u);
  EXPECT_EQ(StatsOf("r0").lost_slots, 0u) << "not even counted";
  EXPECT_EQ(client->BatchRefresh({store_key}), std::vector<bool>({false})) << "no node has it";
  EXPECT_TRUE(manager->Fetch("r1", {"a"}).slots.empty());
}

}  // namespace
}  // namespace mori::umbp
