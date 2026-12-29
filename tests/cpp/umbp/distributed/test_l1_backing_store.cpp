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
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "umbp/common/config.h"
#include "umbp/distributed/distributed_client.h"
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

  // A store of `pages` pages in this process: no master, no peers. With
  // `policy`, the tiers that file names.
  static UMBPConfig StoreConfig(size_t pages, const std::string& policy = "") {
    UMBPConfig config;
    config.dram.capacity_bytes = pages * kPage;
    config.dram.prefault = false;
    // One key at a time leaves the SSD, as from the memory.
    config.ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
    UMBPDistributedConfig distributed;
    distributed.dram_page_size = kPage;
    distributed.io_engine.host.clear();
    distributed.peer_service_port = 0;
    distributed.backend_policy_path = policy;
    config.distributed = distributed;
    return config;
  }
  void BringStore(size_t pages, const std::string& policy = "") {
    client = CreateUMBPClient(StoreConfig(pages, policy));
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

  // A store of a hundred pages of memory over an SSD of five hundred.
  static std::string SsdDirectory() {
    const std::string dir =
        ::testing::TempDir() + "l1_backing_store_ssd_" + std::to_string(getpid());
    std::filesystem::create_directories(dir);
    return dir;
  }
  static std::string SsdPolicy(const std::string& dir) {
    const std::string policy = dir + "/policy.json";
    std::ofstream(policy) << R"({"schema_version": 1, "entry_tier": "warm",
      "backends": {"dram": {"type": "dram", "capacity": "400KiB"},
                   "ssd": {"type": "ssd", "capacity": "2MiB", "path": ")"
                          << dir << R"(/data"}},
      "tiers": [{"name": "warm", "backends": {"dram": 100}, "offload_to": ["cold"],
                 "offload_trigger": "watermark", "high_watermark": 0.95, "low_watermark": 0.9},
                {"name": "cold", "backends": {"ssd": 100}}]})";
    return policy;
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
  void BringEvicting(const l1::BackingStoreOptions& options, const std::string& policy = "",
                     std::shared_ptr<l1::MasterApi> master = nullptr) {
    BringStore(100, policy);
    manager = std::make_shared<PoolManager>(l1::MakeHostMemoryApi());
    manager->SetBackingStore(store, options);
    if (master != nullptr) manager->SetMaster(std::move(master));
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

  std::unique_ptr<IUMBPClient> client;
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
  // (More than four may have been taken: its evictor may have made room meanwhile.)
  EXPECT_LE(found, 4u) << "the store has more slots than it has pages for";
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
  const auto is_space = [&](const std::string& name) {
    return std::find(spaces.begin(), spaces.end(), name) != spaces.end();
  };
  for (size_t i = 0; i < spaces.size(); ++i) {
    for (const std::string& key : {std::string("plain"), binary, std::string("a/s/b/x/c")}) {
      size_t space_index = 99;
      std::string back;
      ASSERT_TRUE(standalone::SplitL1StoreKey(standalone::L1StoreKey(spaces[i], key), spaces,
                                              &space_index, &back));
      EXPECT_EQ(space_index, i);
      EXPECT_EQ(back, key);
      // The same where the spaces are looked up by name.
      std::string space;
      back.clear();
      ASSERT_TRUE(standalone::SplitL1StoreKey(standalone::L1StoreKey(spaces[i], key), is_space,
                                              &space, &back));
      EXPECT_EQ(space, spaces[i]);
      EXPECT_EQ(back, key);
    }
  }
  size_t space_index = 0;
  std::string back;
  EXPECT_FALSE(standalone::SplitL1StoreKey("filler/3", spaces, &space_index, &back));
  EXPECT_FALSE(standalone::SplitL1StoreKey(standalone::L1StoreKey("g/2x00/8", "k"), spaces,
                                           &space_index, &back));
  std::string space;
  EXPECT_FALSE(standalone::SplitL1StoreKey("filler/3", is_space, &space, &back));
  EXPECT_FALSE(standalone::SplitL1StoreKey("l1/g/2x00/8/s/k", is_space, &space, &back));
  EXPECT_FALSE(standalone::SplitL1StoreKey("l1/g/2x00/7/x/abc", is_space, &space, &back));  // odd
  EXPECT_FALSE(standalone::SplitL1StoreKey("l1/g/2x00/7/s", is_space, &space, &back));
  EXPECT_TRUE(standalone::IsL1StoreKey("l1/g/2x00/8/s/k"));
  EXPECT_FALSE(standalone::IsL1StoreKey("filler/3"));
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

// With an SSD below the store's memory: while that has room everything is moved
// down. Once it is full too, what the pools hold is dropped, and what only the
// store has is moved.
TEST_F(L1BackingStoreTest, AFullStoreWithAnSsdDropsWhatThePoolsHoldAndMovesTheRestDown) {
  const std::string dir = SsdDirectory();
  const std::string policy = SsdPolicy(dir);
  BringEvicting(l1::BackingStoreOptions{}, policy);
  manager->SetReleaseRest(std::chrono::milliseconds(0));  // asked all the time from here on
  // Objects of one page, each until it is taken: the memory makes room meanwhile.
  const auto fill = [&](int count, int pause_ms = 0) {
    const std::vector<uint8_t> page(kPage, 0x5A);
    for (int i = 0; i < count; ++i, ++fillers) {
      std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
      const std::string key = "filler/" + std::to_string(fillers);
      if (!Eventually([&] {
            return client->Put(key, reinterpret_cast<uintptr_t>(page.data()), page.size());
          })) {
        return false;
      }
    }
    return true;
  };
  // One at a time, and again if there was no room just then.
  const auto put = [&](const std::string& key, uint8_t seed) {
    return Eventually([&] {
      if (!InStore(key)) {
        Cache(0, {key}, seed);
        EvictAll(0);
      }
      return InStore(key);
    });
  };
  ASSERT_TRUE(put("e", 5));
  ASSERT_EQ(manager->Fetch("r1", {"e"}).slots.size(), 1u);
  ASSERT_TRUE(fill(150, 3));  // more than the memory holds; the moves keep up
  EXPECT_TRUE(InStore("e"));
  EXPECT_EQ(StatsOf("r1").store_released_slots, 0u) << "asked what the pools hold";
  // More than both hold: from here on every page the SSD takes costs it another.
  ASSERT_TRUE(fill(550));
  const uint64_t held = DroppedHeld();      // "e", when its turn has come
  ASSERT_TRUE(put("c", 3) && put("d", 4));  // in the store only
  ASSERT_TRUE(put("a", 1) && put("b", 2));
  ASSERT_EQ(manager->Fetch("r1", {"a", "b"}).slots.size(), 2u);  // in r1 and in the store
  // The memory has to part with all of this: with r1's two for good. (The
  // pools had nothing to name so far, and are asked again after 200 ms.)
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  ASSERT_TRUE(fill(110));
  ASSERT_TRUE(Eventually([&] { return DroppedHeld() >= held + 2; }));
  EXPECT_FALSE(InStore("a"));
  EXPECT_FALSE(InStore("b"));
  EXPECT_TRUE(InStore("c"));
  EXPECT_TRUE(InStore("d"));
  // Each is somewhere: r1 still has what was dropped.
  FetchResult back = manager->Fetch("r0", {"a", "b", "c", "d"});
  ASSERT_EQ(back.slots.size(), 4u);
  for (int i = 0; i < 4; ++i) EXPECT_TRUE(Holds(0, back.slots[i], static_cast<uint8_t>(1 + i)));
  manager.reset();  // its writers use the store until then
  store.reset();
  client.reset();
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
}

// The master is asked for the duplicates of the one that has to make room.
TEST_F(L1BackingStoreTest, TheMemoryAndTheSsdEachAskTheMasterForWhatTheyHave) {
  struct Asked final : l1::MasterApi {
    bool Locate(const std::string&, const std::vector<std::string>&, std::vector<uint32_t>*,
                uint32_t*) override {
      return false;
    }
    bool Duplicates(size_t, l1::StoreMedium medium, std::vector<l1::MasterReply::Keys>*) override {
      (medium == l1::StoreMedium::kSsd ? ssd : memory) = true;
      return true;
    }
    std::atomic<bool> memory{false}, ssd{false};
  };
  const auto master = std::make_shared<Asked>();
  const std::string dir = SsdDirectory();
  BringEvicting(l1::BackingStoreOptions{}, SsdPolicy(dir), master);
  for (bool more = true; more;) {
    const l1::MasterEvents batch = manager->TakeMasterEvents(1000);
    manager->ApplyMasterReply(batch, l1::MasterReply{});
    more = batch.more;
  }
  const std::vector<uint8_t> page(kPage, 0x5A);
  EXPECT_TRUE(Eventually([&] {
    for (int i = 0; i < 20; ++i) {
      client->Put("filler/" + std::to_string(fillers++), reinterpret_cast<uintptr_t>(page.data()),
                  page.size());
    }
    return master->memory && master->ssd;
  }));
  manager.reset();
  store.reset();
  client.reset();
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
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

// It is told of no names either: with an SSD it moves down as one without pools.
TEST_F(L1BackingStoreTest, WithTheSwitchOffTheStoreHasNobodyToAsk) {
  struct Listening final : DistributedClient {
    using DistributedClient::DistributedClient;
    bool SetLocalEvictionHooks(LocalEvictionHooks hooks) override {
      asks = hooks.candidates != nullptr;
      tells = hooks.dropped != nullptr;
      return true;
    }
    bool asks = false;
    bool tells = false;
  };
  BringStore(16);
  for (const bool names : {true, false}) {
    l1::BackingStoreOptions options;
    options.release_held = names;
    manager = std::make_shared<PoolManager>(l1::MakeHostMemoryApi());
    manager->SetBackingStore(store, options);
    Listening listening(StoreConfig(16));
    ASSERT_TRUE(standalone::ConnectL1StoreEviction(&listening, manager));
    EXPECT_EQ(listening.asks, names);
    EXPECT_TRUE(listening.tells);
    manager.reset();
  }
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

}  // namespace
}  // namespace mori::umbp
