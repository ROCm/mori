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

// The L1 master (doc/design-l1-master.md), end to end in one process: pool
// managers of several servers, one store they share, and the master's
// directory between them. The test hands the batches over itself, so every
// interleaving it cares about is one it makes.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "l1_master_test_utils.h"
#include "umbp/distributed/master/l1_directory.h"
#include "umbp/l1/l1_pool.h"
#include "umbp/standalone/l1_backing_store.h"

namespace mori::umbp::l1 {
namespace {

// One server: its pools, and its end of the stream to the directory.
struct Server;

// The pools' call to the master, answered from the directory in this process.
class LoopMaster final : public MasterApi {
 public:
  LoopMaster(std::unique_ptr<L1Directory>* directory, std::string node)
      : directory_(directory), node_(node) {}
  bool Locate(const std::string& space, const std::vector<std::string>& keys,
              std::vector<uint32_t>* holders, uint32_t* unknown) override {
    if (++locates > answers || down) return false;
    const auto located = (*directory_)->Locate(node_, space, keys);
    // As the server's client does it: by the name each peer is listed under.
    *unknown = 0;
    for (size_t p = 0; p < peers.size(); ++p) {
      if (std::find(located.servers.begin(), located.servers.end(), peers[p]) ==
          located.servers.end()) {
        *unknown |= uint32_t{1} << p;
      }
    }
    holders->assign(keys.size(), 0);
    for (size_t k = 0; k < keys.size(); ++k) {
      for (size_t i = 0; i < located.servers.size(); ++i) {
        if (((located.holders[k] >> i) & 1) == 0) continue;
        for (size_t p = 0; p < peers.size(); ++p) {
          if (peers[p] == located.servers[i]) (*holders)[k] |= uint32_t{1} << p;
        }
      }
    }
    return true;
  }
  bool Duplicates(size_t max_keys, StoreMedium medium,
                  std::vector<MasterReply::Keys>* named) override {
    ++duplicates;
    if (down) return false;
    for (auto& run : (*directory_)
                         ->Duplicates(node_, max_keys, std::chrono::milliseconds(0),
                                      medium == StoreMedium::kSsd)) {
      named->push_back({run.space, run.keys});
    }
    return true;
  }
  std::vector<std::string> peers;  // names, in ConfigurePeers order
  std::atomic<int> locates{0};
  int answers = std::numeric_limits<int>::max();  // so many questions, and then no more
  std::atomic<int> duplicates{0};
  std::atomic<bool> down{false};

 private:
  std::unique_ptr<L1Directory>* const directory_;  // the test may put a new one there
  const std::string node_;
};

struct Server {
  std::string name;
  std::shared_ptr<TestMemory> memory;
  std::unique_ptr<PoolManager> pools;
  std::shared_ptr<LoopMaster> master;
  std::vector<std::shared_ptr<LoopPeer>> peers;
  // The servers it tells the master it reads from.
  std::vector<std::string> reads_from;
  uint64_t session = 0;
  uint64_t seq = 0;
  bool takes_keys_said = false;  // what the last batch told the master
  bool skips_unshared = false;
};

struct ServerOptions {
  bool master = true;
  // Whether the server has its session with the master before the test goes
  // on, as a server does long before its pools hold anything. Without one a
  // writer ahead writes what it finds, which is the fallback, not the rule.
  bool session = true;
  double ahead = 1.0;
  bool write_at_eviction = true;
  bool write_at_publish = false;
  bool adaptive = false;  // write-through until the store asks for room
  bool remove_on_load = false;
  uint32_t remove_delay_ms = 0;
  uint32_t ahead_writers = 1;
  bool skips_unshared = false;  // a decode server: what it alone has ever had is not written
  std::vector<Server*> peers;
  // Without `peers`: whether the server reads from anybody at all (a peer
  // that holds nothing, by default) or from nobody.
  bool reads_from_somebody = true;
  // Told to the master as the servers read from; by default every server a
  // test brings.
  std::vector<std::string> reads_from = {"d", "p", "q", "old", "s1", "s2", "dst"};
};

class L1MasterTest : public ::testing::Test {
 protected:
  void SetUp() override {
    arenas = std::make_shared<Arenas>();
    store = std::make_shared<SharedStore>();
  }
  void TearDown() override {
    // A writer may be inside the store: the managers go before it does. And
    // those that read from others before those: one may still have a read to
    // release there.
    for (auto server = servers.rbegin(); server != servers.rend(); ++server) {
      (*server)->pools.reset();
    }
  }
  // A server with one pool, named after it, in group "g".
  Server& Bring(const std::string& name, const ServerOptions& options = {}) {
    servers.push_back(std::make_unique<Server>());
    Server& server = *servers.back();
    server.name = name;
    server.reads_from = options.reads_from;
    server.skips_unshared = options.skips_unshared;
    // On the test's clock, which only the test moves.
    server.memory = std::make_shared<TestMemory>(arenas);
    server.pools = std::make_unique<PoolManager>(server.memory, [this] {
      return PoolManager::Clock::time_point(std::chrono::milliseconds(clock_ms.load()));
    });
    std::vector<std::shared_ptr<PeerApi>> peers;
    for (Server* peer : options.peers) {
      server.peers.push_back(std::make_shared<LoopPeer>(peer->pools.get()));
      peers.push_back(server.peers.back());
    }
    if (peers.empty() && options.reads_from_somebody) peers.push_back(std::make_shared<NoPeer>());
    server.pools->ConfigurePeers(peers);
    BackingStoreOptions store_options;
    store_options.ahead = options.ahead;
    store_options.write_at_publish = options.write_at_publish;
    store_options.adaptive = options.adaptive;
    store_options.write_at_eviction = options.write_at_eviction;
    store_options.remove_on_load = options.remove_on_load;
    store_options.remove_delay_ms = options.remove_delay_ms;
    store_options.ahead_writers = options.ahead_writers;
    server.pools->SetBackingStore(store, store_options);
    if (options.master) {
      server.master = std::make_shared<LoopMaster>(&directory, name);  // the slot, not the object
      for (Server* peer : options.peers) server.master->peers.push_back(peer->name);
      server.pools->SetMaster(server.master);
    }
    Attach(server, name);
    if (options.master && options.session) {
      while (Pump(server)) {
      }
    }
    return server;
  }
  void Attach(Server& server, const std::string& pool, const std::string& group = "g",
              const Layout& layout = kLayout, uint64_t bytes = kBytes) {
    const unsigned char token = static_cast<unsigned char>(++tokens);
    handles[pool] = Descriptor(token, bytes);
    (*arenas)[handles[pool]] = std::vector<unsigned char>(bytes, 0xDA);
    ASSERT_TRUE(server.pools->Attach(pool, group, token, bytes, {handles[pool], 0, "hip_fabric"})
                    .status.ok);
    ASSERT_TRUE(server.pools->BindLayout(pool, layout).ok);
    ASSERT_EQ(server.pools->Open(pool).num_slots, layout.num_slots);
  }
  // Publish `keys` in the server's pool: held by its engine.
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
  // Publish and release: cached, the writer ahead's to look at.
  std::vector<uint32_t> Cache(Server& server, const std::vector<std::string>& keys) {
    auto slots = Publish(server, keys);
    Release(server, slots);
    return slots;
  }
  // Take every slot of the pool, which evicts what it caches, and give them back.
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
  std::string Space(Server& server) {
    const auto spaces = server.pools->StoreSpaces();
    EXPECT_EQ(spaces.size(), 1u);
    return spaces.empty() ? std::string() : spaces[0];
  }

  // The three steps of one call of `server` to the master: the batch the
  // pools have for it, the master's reply to it, and the reply applied.
  MasterEvents Take(Server& server, size_t max_keys = 16384) {
    MasterEvents batch = server.pools->TakeMasterEvents(max_keys);
    if (batch.restart) {
      server.session = ++sessions;
      server.seq = 0;
    }
    server.takes_keys_said = batch.takes_keys;
    return batch;
  }
  L1Directory::SyncReply Deliver(Server& server, const MasterEvents& batch) {
    L1Directory::SyncRequest request;
    request.node_id = server.name;
    request.session = server.session;
    request.seq = ++server.seq;
    request.l1_address = server.name;
    request.peers = server.reads_from;
    request.takes_keys = batch.takes_keys;
    request.complete = batch.complete;
    request.unnamed = batch.unnamed;
    request.skips_unshared = server.skips_unshared;
    for (const auto& run : batch.runs) {
      const auto kind = run.kind == MasterEvents::Kind::kHold   ? L1Directory::RunKind::kHold
                        : run.kind == MasterEvents::Kind::kDrop ? L1Directory::RunKind::kDrop
                                                                : L1Directory::RunKind::kAsk;
      request.runs.push_back({kind, run.space, run.keys});
    }
    return directory->Sync(request);
  }
  void Answer(Server& server, const MasterEvents& batch, const L1Directory::SyncReply& reply) {
    if (reply.restart) {
      server.pools->MasterLost();
      return;
    }
    MasterReply answer;
    answer.granted = reply.granted;
    answer.unshared = reply.unshared;
    for (const auto& run : reply.runs) {
      (run.kind == L1Directory::RunKind::kTakenBack       ? answer.taken_back
       : run.kind == L1Directory::RunKind::kStoreDropping ? answer.store_dropping
                                                          : answer.store_dropped)
          .push_back({run.space, run.keys});
    }
    server.pools->ApplyMasterReply(batch, answer);
  }
  // All three. Returns whether either side has more.
  bool Pump(Server& server) {
    const MasterEvents batch = Take(server);
    const L1Directory::SyncReply reply = Deliver(server, batch);
    Answer(server, batch, reply);
    return !reply.restart && (batch.more || reply.more);
  }
  // Every server says what it has to say and hears what there is for it.
  void PumpAll() {
    for (int round = 0; round < 3; ++round) {
      for (auto& server : servers) {
        if (server->pools == nullptr || server->master == nullptr) continue;
        while (Pump(*server)) {
        }
      }
    }
  }
  // Until `done`, handing the batches over meanwhile.
  bool Eventually(const std::function<bool()>& done) {
    for (int i = 0; i < 1000; ++i) {
      PumpAll();
      if (done()) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return done();
  }
  // No write of `key` appears, however long the writers are given.
  bool StaysUnwritten(const std::string& key) {
    for (int i = 0; i < 40; ++i) {
      PumpAll();
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return !store->Has(key);
  }

  // The master's directory. No server is ever dropped for being silent here:
  // the tests of that are the directory's own. What is stored is stored on
  // `store_node`, and may be named to it at once.
  std::unique_ptr<L1Directory> NewDirectory() {
    L1Directory::Options options;
    // On the servers' clock.
    options.now = [this] {
      return L1Directory::Clock::time_point(std::chrono::milliseconds(clock_ms.load()));
    };
    options.session_ttl = std::chrono::hours(1);
    options.duplicate_after = std::chrono::milliseconds(0);
    options.duplicate_wait = std::chrono::milliseconds(0);  // the test hands the batches over
    options.stored_on = [this](const std::string& store_key) -> std::vector<L1Directory::StoredAt> {
      if (!store->Has(store_key.substr(store_key.rfind('/') + 1))) return {};
      return {{store_node, store_ssd}};
    };
    return std::make_unique<L1Directory>(options);
  }
  // The store on `server`'s node has to evict `count` blocks: what it is
  // named to drop first, by the second time it asks. The first time the
  // servers that hold them are told, which they hear in between.
  std::vector<std::string> Victims(Server& server, size_t count) {
    std::vector<std::string> keys;
    for (int turn = 0; turn < 2; ++turn) {
      for (const auto& named : server.pools->ReleaseToStore(count * 20)) {
        EXPECT_EQ(named.space, Space(server));
        EXPECT_EQ(named.key_bytes, 20u);  // a slot of `kLayout`
        keys.insert(keys.end(), named.keys.begin(), named.keys.end());
      }
      if (turn == 0) PumpAll();
    }
    return keys;
  }

  std::shared_ptr<Arenas> arenas;
  std::shared_ptr<SharedStore> store;
  std::string store_node = "p";
  bool store_ssd = false;  // on its SSD, or in memory
  std::unique_ptr<L1Directory> directory = NewDirectory();
  std::vector<std::unique_ptr<Server>> servers;
  std::map<std::string, std::string> handles;
  int tokens = 0;
  uint64_t sessions = 0;
  std::atomic<int64_t> clock_ms{1000000};
};

TEST_F(L1MasterTest, WithoutTheMasterNothingIsQueuedAndEveryLastCopyIsWritten) {
  ServerOptions off;
  off.master = false;
  Server& d = Bring("d", off);
  Server& p = Bring("p", off);
  Publish(d, {"a"});
  Cache(p, {"a", "b"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).written_ahead_slots == 2; }));
  const MasterEvents batch = p.pools->TakeMasterEvents();
  EXPECT_FALSE(batch.restart);
  EXPECT_TRUE(batch.runs.empty());
  EXPECT_FALSE(batch.more);
  EvictAll(p);
  const PoolStats stats = Stats(p);
  EXPECT_EQ(stats.master_asked_keys, 0u);
  EXPECT_EQ(stats.left_to_peer_slots, 0u);
  EXPECT_EQ(stats.left_to_peer_evictions, 0u);
  EXPECT_EQ(stats.lost_slots, 0u);
  EXPECT_EQ(directory->GetStats().sessions, 0u);
}

TEST_F(L1MasterTest, AKeyAnotherServerHoldsIsLeftToItAndWrittenOnceByIt) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  const auto held = Publish(d, {"a"});
  PumpAll();  // the directory knows d holds "a" before p asks
  Cache(p, {"a", "b"});
  ASSERT_TRUE(Eventually([&] {
    const PoolStats stats = Stats(p);
    return stats.left_to_peer_slots == 1 && stats.written_ahead_slots == 1;
  }));
  EXPECT_TRUE(store->Has("b"));  // nobody else holds it: written as ever
  EXPECT_FALSE(store->Has("a"));
  // Asked once: a grant is not asked for again.
  EXPECT_TRUE(StaysUnwritten("a"));
  EXPECT_EQ(Stats(p).master_asked_keys, 2u);
  // The eviction asks nobody and writes nothing; the block is not lost.
  EvictAll(p);
  PoolStats stats = Stats(p);
  EXPECT_EQ(stats.left_to_peer_evictions, 1u);
  EXPECT_EQ(stats.lost_slots, 0u);
  EXPECT_EQ(stats.written_back_slots, 0u);
  EXPECT_EQ(store->Offers("a"), 0);
  // d was never left the key: it writes it when its own copy goes.
  Release(d, held);
  EvictAll(d);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(store->Offers("a"), 1);
  EXPECT_EQ(Stats(d).lost_slots, 0u);
  EXPECT_EQ(Stats(d).left_to_peer_evictions, 0u);
}

TEST_F(L1MasterTest, SeveralWritersSideBySideWriteEachBlockOnce) {
  ServerOptions many;
  many.ahead_writers = 4;
  many.session = false;
  Server& p = Bring("p", many);
  for (const char* pool : {"p2", "p3"}) Attach(p, pool, std::string("g-") + pool);
  while (Pump(p)) {
  }
  std::vector<std::string> keys;
  for (uint32_t i = 0; i < kSlots; ++i) keys.push_back("k" + std::to_string(i));
  std::vector<std::string> all;
  for (const char* pool : {"p", "p2", "p3"}) {
    const auto slots = p.pools->Allocate(pool, kSlots).slots;
    ASSERT_EQ(slots.size(), kSlots);
    for (uint32_t i = 0; i < kSlots; ++i) {
      all.push_back(std::string(pool) + "-" + keys[i]);
      ASSERT_TRUE(p.pools->Apply(pool, {{OpKind::kPublish, slots[i], all.back()}}).ok);
      ASSERT_TRUE(p.pools->Apply(pool, {{OpKind::kRelease, slots[i], ""}}).ok);
    }
  }
  ASSERT_TRUE(Eventually([&] {
    return std::all_of(all.begin(), all.end(), [&](const auto& key) { return store->Has(key); });
  }));
  for (const std::string& key : all) EXPECT_EQ(store->Offers(key), 1) << key;
  uint64_t lost = 0;
  for (const auto& row : p.pools->Stats()) lost += row.lost_slots;
  EXPECT_EQ(lost, 0u);
}

TEST_F(L1MasterTest, OfTwoServersThatHoldAKeyOneWritesIt) {
  // Both ask about the same key: the master leaves it to exactly one.
  Server& d = Bring("d");
  Server& p = Bring("p");
  Cache(d, {"a"});
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] {
    return Stats(p).left_to_peer_slots + Stats(d).left_to_peer_slots == 1 && store->Has("a");
  }));
  EvictAll(p);
  EvictAll(d);
  EXPECT_EQ(Stats(p).left_to_peer_evictions + Stats(d).left_to_peer_evictions, 1u);
  EXPECT_EQ(Stats(p).lost_slots + Stats(d).lost_slots, 0u);
  EXPECT_EQ(store->Offers("a"), 1);
}

TEST_F(L1MasterTest, AReservationWaitsOnlyForBlocksThatAreThisServersToWrite) {
  // An engine that reserves its slots before a forward waits for the old
  // blocks to be out: for none that another server writes.
  Server& d = Bring("d");
  Server& p = Bring("p");
  const auto held = Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  Cache(p, {"b"});  // the master is not asked about it: no batch is handed over from here on
  store->hold_writes = true;
  const auto grant = p.pools->Reserve("p", kSlots);
  ASSERT_EQ(grant.slots.size(), kSlots);
  EXPECT_EQ(grant.pending_slots.size(), 1u);  // "b"
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 1u);
  store->hold_writes = false;
  EXPECT_TRUE(p.pools->WaitWritable("p", grant.reservation, grant.pending_slots).ok);
  EXPECT_TRUE(store->Has("b"));
  EXPECT_EQ(store->Offers("a"), 0);
  // The server it was left to writes it when its own copy goes the same way.
  Release(d, held);
  const auto last = d.pools->Reserve("d", kSlots);
  ASSERT_EQ(last.pending_slots.size(), 1u);
  EXPECT_TRUE(d.pools->WaitWritable("d", last.reservation, last.pending_slots).ok);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(store->Offers("a"), 1);
  EXPECT_EQ(Stats(p).lost_slots + Stats(d).lost_slots, 0u);
}

TEST_F(L1MasterTest, ABlockWhoseReservedSlotIsReusedUnsavedIsWrittenByTheServerThatLeftIt) {
  // The engine may give up the save of a reserved slot's old block that has
  // not started (drop_queued). A server that had left the block to this one
  // hears that the copy went and writes its own.
  Server& d = Bring("d");
  Server& p = Bring("p");
  const auto first = Publish(p, {"x"});
  const auto second = Publish(p, {"a"});
  PumpAll();
  Cache(d, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(d).left_to_peer_slots == 1; }));
  Release(p, first);
  Release(p, second);
  ASSERT_EQ(p.pools->Allocate("p", kSlots - 2).slots.size(), kSlots - 2);  // the vacant ones
  store->hold_writes = true;
  const auto x = p.pools->Reserve("p", 1);  // holds the writer of reserved slots up
  const auto a = p.pools->Reserve("p", 1);
  ASSERT_EQ(x.pending_slots, first);
  ASSERT_EQ(a.pending_slots, second);
  EXPECT_TRUE(p.pools->WaitWritable("p", a.reservation, a.pending_slots, true).ok);
  store->hold_writes = false;
  EXPECT_TRUE(p.pools->WaitWritable("p", x.reservation, x.pending_slots).ok);
  EXPECT_EQ(Stats(p).lost_slots, 1u);
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(Stats(d).taken_back_slots, 1u);
  EvictAll(d);
  EXPECT_EQ(Stats(d).lost_slots, 0u);
}

TEST_F(L1MasterTest, AGrantIsTakenBackWhenTheOtherServersCopyGoesUnwritten) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  ASSERT_FALSE(store->Has("a"));
  // d's engine reopens its pool: the block is gone there, written by nobody.
  ASSERT_EQ(d.pools->Open("d").num_slots, kSlots);
  // p hears of it and writes the block itself, ahead of its eviction.
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && Stats(p).written_ahead_slots == 1; }));
  EXPECT_EQ(Stats(p).taken_back_slots, 1u);
  EvictAll(p);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 0u);
  EXPECT_EQ(Stats(p).lost_slots, 0u);
}

TEST_F(L1MasterTest, ADetachAClearAndAFailedWriteOfTheOtherServerTakeTheGrantBack) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  // A detach.
  Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  ASSERT_TRUE(d.pools->Detach("d").ok);
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(Stats(p).taken_back_slots, 1u);
  // A Clear: the keys go, and d moves to a key space of its own.
  Attach(d, "d");
  Publish(d, {"b"});
  PumpAll();
  Cache(p, {"b"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 2; }));
  ASSERT_TRUE(d.pools->Clear("d").ok);
  ASSERT_TRUE(Eventually([&] { return store->Has("b"); }));
  EXPECT_EQ(Stats(p).taken_back_slots, 2u);
  // Nothing of d's counts for p from here on: another key space.
  Publish(d, {"c"});
  PumpAll();
  Cache(p, {"c"});
  ASSERT_TRUE(Eventually([&] { return store->Has("c"); }));
  EXPECT_EQ(Stats(p).left_to_peer_slots, 2u);
}

TEST_F(L1MasterTest, AnEvictionOfTheOtherServerThatCannotWriteTakesTheGrantBack) {
  ServerOptions lazy_ahead;
  lazy_ahead.ahead = 0;  // d writes at eviction only
  Server& d = Bring("d", lazy_ahead);
  Server& p = Bring("p");
  const auto held = Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // The store refuses d's write: d counts the block lost, and it is gone there.
  store->refuse = true;
  Release(d, held);
  EvictAll(d);
  EXPECT_EQ(Stats(d).lost_slots, 1u);
  store->refuse = false;
  // p still holds it and is responsible again.
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(Stats(p).taken_back_slots, 1u);
}

TEST_F(L1MasterTest, AServerThatDoesNotWriteAtEvictionIsLeftNothing) {
  ServerOptions never;
  never.write_at_eviction = false;
  never.ahead = 0;
  Server& d = Bring("d", never);
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  EXPECT_FALSE(d.takes_keys_said);
  EXPECT_TRUE(p.takes_keys_said);
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && Stats(p).written_ahead_slots == 1; }));
  EXPECT_EQ(Stats(p).left_to_peer_slots, 0u);
}

TEST_F(L1MasterTest,
       AServerThatCannotDoWithoutWritingAsksNothingAndOneThatReadsFromNobodyIsLeftNothing) {
  // p does not write at eviction: a slot the writer ahead passed over while
  // the master was being asked would go unwritten. q reads from no peer: the
  // master leaves a key only on the account of a server the asker reads, but
  // is to know which copies go soon.
  ServerOptions no_eviction_write;
  no_eviction_write.write_at_eviction = false;
  ServerOptions alone;
  alone.reads_from_somebody = false;
  alone.reads_from = {};
  Server& d = Bring("d");
  Server& p = Bring("p", no_eviction_write);
  Server& q = Bring("q", alone);
  Publish(d, {"a", "b"});
  PumpAll();
  Cache(p, {"a"});
  Cache(q, {"b"});
  // p writes ahead as without the master, at once and without a question, q
  // once it has been told to.
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && store->Has("b"); }));
  EXPECT_EQ(Stats(p).master_asked_keys, 0u);
  EXPECT_EQ(Stats(q).master_asked_keys, 1u);
  EXPECT_EQ(Stats(p).left_to_peer_slots + Stats(q).left_to_peer_slots, 0u);
  // What they hold is told all the same.
  EXPECT_EQ(directory->GetStats().entries, 2u);
}

TEST_F(L1MasterTest, AStoreDropWhileThereIsNoSessionIsRememberedInTheNextOne) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // p loses its session, and while it has none its own node's store drops a
  // copy of "a". (The store takes nothing for that moment, so that what the
  // test sees is the session after.)
  store->refuse = true;
  p.pools->MasterLost();
  p.pools->StoreDropped(Space(p), {"a"}, {true});
  PumpAll();
  store->refuse = false;
  // The new session does not ask about the key: the master has not heard of
  // the drop, and would leave it to d, whose mark may be as stale as the
  // copy. Longer than the writer rests after a write the store refused.
  for (int i = 0; i < 140; ++i) {
    PumpAll();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_FALSE(store->Has("a"));
  EXPECT_EQ(Stats(p).master_asked_keys, 1u);
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  PumpAll();
  clock_ms += 250;
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 2; }));
}

// A session that ends does not end the wait: the index has not heard of the
// drop either, and answers a write "already there".
TEST_F(L1MasterTest, AKeyThisNodesStoreDroppedIsNotWrittenWhileThereIsNoSession) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a", "b"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1 && store->Has("b"); }));
  store->EraseUnheard("b");
  p.pools->StoreDropped(Space(p), {"b"}, {true});
  p.pools->MasterLost();
  // Without a session "a" is p's to write, and "b" waits.
  for (int i = 0; i < 400 && !store->Has("a"); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_TRUE(store->Has("a"));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(store->Offers("b"), 1);
  EXPECT_EQ(Stats(p).unstored_slots, 1u);
  // The index has the time of a heartbeat to hear, and then "b" is written,
  // still without a session.
  store->Heard("b");
  clock_ms += 11000;
  for (int i = 0; i < 400 && !store->Has("b"); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_TRUE(store->Has("b"));
  for (int i = 0; i < 400 && Stats(p).unstored_slots != 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(Stats(p).unstored_slots, 0u);
  EXPECT_EQ(Stats(p).lost_slots, 0u);
}

TEST_F(L1MasterTest, WithoutASessionEveryLastCopyIsWrittenAndANewSessionStartsOver) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a", "b"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // The master is gone as far as p can tell: the grant is forgotten at once,
  // and the writer ahead writes the block without asking anybody.
  p.pools->MasterLost();
  for (int i = 0; i < 400 && !store->Has("a"); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_TRUE(store->Has("a"));
  EvictAll(p);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 0u);
  // The master is back: a new session, which says again what p holds, and
  // keys are left to d as before.
  PumpAll();
  Cache(p, {"b"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 2; }));
  EXPECT_FALSE(store->Has("b"));
  EXPECT_GE(p.session, 3u);  // d's, p's first, p's second
}

TEST_F(L1MasterTest, AMasterThatRestartedIsToldAgainWhatThePoolsHold) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // The master restarts: it knows nothing. Every server's next call is
  // answered "restart"; each forgets its grants and sends what it holds.
  directory = NewDirectory();
  PumpAll();
  EXPECT_EQ(directory->GetStats().sessions, 2u);
  EXPECT_EQ(directory->GetStats().entries, 1u);
  // "a" was p's to write while it had no session, or is left to d again in
  // the new one: either way it is not lost when p's copy goes.
  ASSERT_TRUE(Eventually([&] { return store->Has("a") || Stats(p).left_to_peer_slots == 2; }));
  EvictAll(p);
  EXPECT_EQ(Stats(p).lost_slots, 0u);
  // And keys are left to d as before the restart.
  Publish(d, {"b"});
  PumpAll();
  const uint64_t left = Stats(p).left_to_peer_slots;
  Cache(p, {"b"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == left + 1; }));
  EXPECT_FALSE(store->Has("b"));
}

TEST_F(L1MasterTest, AnAnswerIsOnlyForTheCopyThatWasAskedAbout) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  const auto wait_for_asks = [&](uint64_t asked) {
    for (int i = 0; i < 1000 && Stats(p).master_asked_keys < asked; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return Stats(p).master_asked_keys == asked;
  };
  // p's writer ahead asks about its copy of "a"; the master grants it.
  Cache(p, {"a"});
  ASSERT_TRUE(wait_for_asks(1));
  const MasterEvents first = Take(p);
  const L1Directory::SyncReply granted = Deliver(p, first);
  ASSERT_EQ(granted.granted, (std::vector<bool>{true}));
  // Before the answer is in, that copy is evicted (and written: it was p's to
  // write) and the key published again, which the writer asks about anew.
  EvictAll(p);
  EXPECT_EQ(store->Offers("a"), 1);
  Cache(p, {"a"});
  ASSERT_TRUE(wait_for_asks(2));
  // The first answer is not about this copy.
  Answer(p, first, granted);
  EXPECT_EQ(Stats(p).left_to_peer_slots, 0u);
  // The second is: the master has heard, in order, that the first copy went
  // and that the key is held again.
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  EvictAll(p);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 1u);
  EXPECT_EQ(store->Offers("a"), 1);
}

TEST_F(L1MasterTest, AStoreDropOnAnotherNodeReachesTheServerThatHoldsTheBlock) {
  Server& p = Bring("p");
  Cache(p, {"a", "b"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).written_ahead_slots == 2; }));
  ASSERT_EQ(Stats(p).unstored_slots, 0u);
  // Another node's store evicts both copies. The master hears of "a" on that
  // node's heartbeat and tells p; nobody tells p of "b".
  store->Erase("a");
  store->Erase("b");
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  PumpAll();
  // "a" is asked about again, a moment later so that the others have heard,
  // and written again before its last L1 copy goes; "b" is still believed
  // stored, which is what loses it.
  clock_ms += 250;
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(store->Offers("a"), 2);
  // The counters of this node's own store's drops are not of this one.
  EXPECT_EQ(Stats(p).store_dropped_keys, 0u);
  EXPECT_EQ(Stats(p).store_dropped_held_slots, 0u);
  EvictAll(p);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_FALSE(store->Has("b"));
  EXPECT_EQ(Stats(p).lost_slots, 0u);  // and nothing counts it
}

TEST_F(L1MasterTest, WhatTheStoreDroppedWhileThereWasNoSessionIsOfferedAgain) {
  Server& p = Bring("p");
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).written_ahead_slots == 1; }));
  // p loses the master; meanwhile another node's store evicts the copy, which
  // nobody can tell p.
  p.pools->MasterLost();
  store->Erase("a");
  // With the next session p counts nothing as stored: the block is offered
  // again, and this time copied.
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(store->Offers("a"), 2);
  EvictAll(p);
  EXPECT_TRUE(store->Has("a"));
}

TEST_F(L1MasterTest, ANewSessionSaysWhatThePoolsAlreadyHoldInSlices) {
  ServerOptions quiet;
  quiet.ahead = 0;  // no writer ahead: nothing is asked while the test looks at the batches
  quiet.session = false;
  Server& d = Bring("d", quiet);
  // Published before d ever spoke to the master.
  const auto slots = Publish(d, {"k0", "k1", "k2", "k3", "k4", "k5"});
  Release(d, {slots[5]});
  // Two keys per batch: the first opens the session, and each says there is
  // more until every slot has been looked at.
  size_t batches = 0;
  size_t keys = 0;
  for (;;) {
    const MasterEvents batch = d.pools->TakeMasterEvents(2);
    EXPECT_EQ(batch.restart, batches == 0);
    ++batches;
    for (const auto& run : batch.runs) {
      EXPECT_EQ(run.kind, MasterEvents::Kind::kHold);
      EXPECT_EQ(run.space, Space(d));
      keys += run.keys.size();
    }
    if (!batch.more) break;
    ASSERT_LT(batches, 20u);
  }
  EXPECT_EQ(keys, 6u);
  EXPECT_GE(batches, 3u);
  // What happens during a session follows in order: gone, then there again.
  ASSERT_TRUE(d.pools->Apply("d", {{OpKind::kRelease, slots[0], ""}}).ok);
  const auto taken = d.pools->Allocate("d", kSlots).slots;  // evicts "k0" and "k5"
  ASSERT_EQ(taken.size(), 4u);
  ASSERT_TRUE(d.pools->Apply("d", {{OpKind::kPublish, taken[0], "k0"}}).ok);
  const MasterEvents batch = d.pools->TakeMasterEvents();
  ASSERT_EQ(batch.runs.size(), 2u);
  EXPECT_EQ(batch.runs[0].kind, MasterEvents::Kind::kDrop);
  EXPECT_EQ(std::set<std::string>(batch.runs[0].keys.begin(), batch.runs[0].keys.end()),
            (std::set<std::string>{"k0", "k5"}));
  EXPECT_EQ(batch.runs[1].kind, MasterEvents::Kind::kHold);
  EXPECT_EQ(batch.runs[1].keys, (std::vector<std::string>{"k0"}));
}

TEST_F(L1MasterTest, AKeyTwoPoolsOfAServerHoldIsTheServersUntilTheLastCopyGoes) {
  ServerOptions quiet;
  quiet.ahead = 0;
  Server& d = Bring("d");
  Server& p = Bring("p", quiet);
  Attach(p, "p2");
  PumpAll();
  const auto first = Publish(p, {"a"});
  // The same key in the server's other pool: no second HOLD, and no DROP
  // when one of the two copies goes.
  auto second = p.pools->Allocate("p2", 1).slots;
  ASSERT_TRUE(p.pools->Apply("p2", {{OpKind::kPublish, second[0], "a"}}).ok);
  MasterEvents batch = p.pools->TakeMasterEvents();
  ASSERT_EQ(batch.runs.size(), 1u);
  EXPECT_EQ(batch.runs[0].kind, MasterEvents::Kind::kHold);
  EXPECT_EQ(batch.runs[0].keys, (std::vector<std::string>{"a"}));
  ASSERT_TRUE(p.pools->Apply("p2", {{OpKind::kPublish, second[0], "other"}}).ok);
  batch = p.pools->TakeMasterEvents();
  ASSERT_EQ(batch.runs.size(), 1u);
  EXPECT_EQ(batch.runs[0].keys, (std::vector<std::string>{"other"}));
  Release(p, first);
  EvictAll(p);
  batch = p.pools->TakeMasterEvents();
  ASSERT_EQ(batch.runs.size(), 1u);
  EXPECT_EQ(batch.runs[0].kind, MasterEvents::Kind::kDrop);
  EXPECT_EQ(batch.runs[0].keys, (std::vector<std::string>{"a"}));
  (void)d;
}

TEST_F(L1MasterTest, AGroupWhosePoolsAreCutDifferentlyIsLeftOut) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  // Two pools of p's in another group, one over one allocation and one over
  // two: the same key names different bytes in them, so the group's keys
  // have no one name.
  Attach(p, "odd", "g2", Layout{kSlots, {{0, 16}}});
  for (uint32_t part = 0; part < 2; ++part) {
    const unsigned char token = static_cast<unsigned char>(++tokens);
    const std::string handle = Descriptor(token, kBytes);
    (*arenas)[handle] = std::vector<unsigned char>(kBytes, 0xDA);
    ASSERT_TRUE(
        p.pools->Attach("odd2", "g2", token, kBytes, {handle, 0, "hip_fabric"}, PartSpec{part, 2})
            .status.ok);
    ASSERT_TRUE(p.pools->BindLayout("odd2", Layout{kSlots, {{0, part == 0 ? 16u : 4u}}}, part).ok);
  }
  ASSERT_EQ(p.pools->Open("odd2").num_slots, kSlots);
  auto slots = p.pools->Allocate("odd", 1).slots;
  ASSERT_TRUE(p.pools->Apply("odd", {{OpKind::kPublish, slots[0], "x"}}).ok);
  PumpAll();
  // Group "g" is unaffected and still named.
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // Nothing of "g2" was said.
  EXPECT_EQ(directory->GetStats().entries, 1u);
  // And since the master does not know what p holds of "g2", p says so:
  // the master does not answer for it when another server looks for a block.
  EXPECT_TRUE(Take(p).unnamed);
  EXPECT_FALSE(Take(d).unnamed);
  EXPECT_TRUE(Take(p).complete);
}

TEST_F(L1MasterTest, AnOldServersHoldsCallIsAnsweredNothingHeldWithTheMasterOn) {
  ServerOptions off;
  off.master = false;
  Server& old = Bring("old", off);
  Server& d = Bring("d");
  Publish(old, {"a"});
  Publish(d, {"a"});
  // Without the master a server answers for what it will write itself; with
  // it, what a server writes is the master's to say.
  EXPECT_EQ(old.pools->Holds("g", {"a"}, {16, 4}).held, (std::vector<bool>{true}));
  EXPECT_EQ(d.pools->Holds("g", {"a"}, {16, 4}).held, (std::vector<bool>{false}));
}

TEST_F(L1MasterTest, AKeyIsNotLeftToAServerThisOneDoesNotReadFrom) {
  ServerOptions alone;
  alone.reads_from = {"q"};  // not d
  Server& d = Bring("d");
  Server& p = Bring("p", alone);
  Publish(d, {"a"});
  PumpAll();
  // Left to d, the block would be out of p's reach until d wrote it.
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(Stats(p).left_to_peer_slots, 0u);
  EXPECT_EQ(Stats(p).master_asked_keys, 1u);
}

TEST_F(L1MasterTest, AGrantAndATakeBackInOneAnswerLeaveTheKeyHere) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  for (int i = 0; i < 1000 && Stats(p).master_asked_keys < 1; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const MasterEvents asked = Take(p);
  L1Directory::SyncReply reply = Deliver(p, asked);
  ASSERT_EQ(reply.granted, (std::vector<bool>{true}));
  // d's copy went while the master was answering p: the answer that grants
  // the key also takes it back. Taken back is what stands.
  reply.runs.push_back({L1Directory::RunKind::kTakenBack, Space(p), {"a"}});
  Answer(p, asked, reply);
  for (int i = 0; i < 400 && !store->Has("a"); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(Stats(p).taken_back_slots, 1u);
  EvictAll(p);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 0u);
}

TEST_F(L1MasterTest, AGrantIsNotBelievedOnceTheMasterHasBeenSilent) {
  ServerOptions quiet;
  quiet.ahead = 0;  // d writes at eviction only
  Server& d = Bring("d", quiet);
  Server& p = Bring("p");
  Publish(d, {"a", "b"});
  PumpAll();
  Cache(p, {"a", "b"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 2; }));
  // The master was heard from a moment ago: the eviction believes the grant.
  clock_ms += 1500;
  auto got = p.pools->Allocate("p", 7).slots;  // the six vacant slots and the coldest copy
  ASSERT_EQ(got.size(), 7u);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 1u);
  EXPECT_EQ(store->Offers("a") + store->Offers("b"), 0);
  // Nothing has been heard for longer than a grant is believed, and nobody
  // has said the master is gone (its client hangs in a call, say): the grant
  // is not acted on, and the block is written before it goes.
  clock_ms += 1000;
  got = p.pools->Allocate("p", 1).slots;
  ASSERT_EQ(got.size(), 1u);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 1u);
  EXPECT_EQ(Stats(p).written_back_slots, 1u);
  EXPECT_EQ(store->Offers("a") + store->Offers("b"), 1);
  EXPECT_EQ(Stats(p).lost_slots, 0u);
  (void)d;
}

TEST_F(L1MasterTest, AKeyThisNodesStoreDropsIsTakenBackAndAskedAboutAgainOnceTheMasterHasToldOfIt) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a", "b", "c"});
  PumpAll();
  Cache(p, {"a", "b", "c"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 3; }));
  // p's own store is about to drop a copy of "a" (one d had written, placed
  // here): d may still count its block as stored, and hears of the drop later
  // than p. From the announcement on p does not rely on d.
  p.pools->StoreWillDrop(Space(p), {"a"});
  EXPECT_EQ(Stats(p).taken_back_slots, 1u);
  p.pools->StoreDropped(Space(p), {"a"}, {true});
  // So for a drop that is only reported once it has happened.
  p.pools->StoreDropped(Space(p), {"c"}, {true});
  EXPECT_EQ(Stats(p).taken_back_slots, 2u);
  // Neither is asked about again yet, nor written ahead: the master's notice
  // of the drop is what says that d has been told.
  EXPECT_TRUE(StaysUnwritten("a"));
  EXPECT_TRUE(StaysUnwritten("c"));
  EXPECT_EQ(Stats(p).master_asked_keys, 3u);
  // Nor evicted while there is another slot to take: the index may still have
  // what the store dropped. When p takes its free slots and two more, "b"
  // goes first, which is d's to write, and then "a", the colder of the other
  // two: written, as any last copy that is p's own.
  auto got = p.pools->Allocate("p", kSlots - 3 + 2);
  ASSERT_EQ(got.slots.size(), kSlots - 3 + 2);
  Release(p, got.slots);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_FALSE(store->Has("b"));
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 1u);
  // The master hears of the drop of "c" from the node's heartbeat and tells
  // both servers. p asks again a moment later, when d has had the time to
  // hear, and "c" is left to d as before.
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "c")});
  EXPECT_TRUE(StaysUnwritten("c"));
  EXPECT_EQ(Stats(p).master_asked_keys, 3u);
  clock_ms += 250;
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 4; }));
  EXPECT_EQ(Stats(p).master_asked_keys, 4u);
  EXPECT_TRUE(StaysUnwritten("c"));
  // A drop on another node, which the master tells both servers of at once,
  // takes nothing back: "b", here again, stays left to d.
  Cache(p, {"b"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 5; }));
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "b")});
  EXPECT_TRUE(StaysUnwritten("b"));
  EXPECT_EQ(Stats(p).taken_back_slots, 2u);
  EXPECT_EQ(Stats(p).master_asked_keys, 5u);
  EvictAll(p);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 3u);
  EXPECT_EQ(Stats(p).lost_slots, 0u);
}

// The key comes back to a server whose own store has just dropped it, for the
// one it was left to has lost its copy. The index has not heard of the drop:
// a write now would be answered "already there", and then nobody has it.
TEST_F(L1MasterTest, AKeyThatComesBackBeforeTheMasterHasHeardOfADropHereIsNotWrittenYet) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  const auto used = Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // A copy d had written, placed at p's node, goes; and then d's in HBM, whose
  // write was answered from the index.
  store->EraseUnheard("a");
  p.pools->StoreDropped(Space(p), {"a"}, {true});
  Release(d, used);
  ASSERT_TRUE(Eventually([&] { return store->Offers("a") == 1; }));
  EvictAll(d);
  EXPECT_TRUE(StaysUnwritten("a"));
  EXPECT_EQ(directory->HeldBy(Space(p), "a"), std::vector<std::string>{"p"});
  EXPECT_EQ(store->Offers("a"), 1);
  // The master hears of the drop and tells p, which asks again and writes it.
  store->Heard("a");
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  PumpAll();
  clock_ms += 250;
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EvictAll(p);
  EXPECT_EQ(Stats(p).lost_slots, 0u);
}

TEST_F(L1MasterTest, ASlotIsNotWrittenWhileTheMasterIsBeingAsked) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  for (int i = 0; i < 1000 && Stats(p).master_asked_keys < 1; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_EQ(Stats(p).master_asked_keys, 1u);
  // The answer is slow in coming. The writer ahead passes the slot over
  // meanwhile: writing it would make the question pointless.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(Stats(p).written_ahead_slots, 0u);
  EXPECT_FALSE(store->Has("a"));
  EXPECT_EQ(Stats(p).master_asked_keys, 1u);  // nor is it asked about twice
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // An eviction does not wait for the answer either: it writes.
  Cache(p, {"b"});
  for (int i = 0; i < 1000 && Stats(p).master_asked_keys < 2; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EvictAll(p);
  EXPECT_TRUE(store->Has("b"));
  EXPECT_EQ(Stats(p).lost_slots, 0u);
}

TEST_F(L1MasterTest, AKeyThisNodesStoreDroppedIsNotAskedAboutBeforeTheMasterHasToldOfIt) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  // d holds "a" and believes it stored; p loads it from the store for a
  // request, so that nobody has been asked about it.
  Publish(d, {"a"});
  store->Seed("a");
  PumpAll();
  FetchOptions into;
  into.dst_slots = p.pools->Allocate("p", 1).slots;
  ASSERT_EQ(p.pools->Fetch("p", {"a"}, into).slots.size(), 1u);
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, into.dst_slots[0], "a"}}).ok);
  PumpAll();
  // p's own store drops the copy, and the request ends. Asked now, the master
  // would leave the key to d, whose mark is as stale as the copy that went
  // until d has heard.
  store->Erase("a");
  p.pools->StoreWillDrop(Space(p), {"a"});
  p.pools->StoreDropped(Space(p), {"a"}, {true});
  Release(p, into.dst_slots);
  EXPECT_TRUE(StaysUnwritten("a"));
  EXPECT_EQ(Stats(p).master_asked_keys, 0u);
  // No notice comes in the time a node's heartbeat takes (another node still
  // has the block, say): the key is written here as any last copy is.
  clock_ms += 11000;
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(Stats(p).master_asked_keys, 0u);
  EXPECT_EQ(Stats(p).left_to_peer_slots, 0u);
  (void)d;
}

TEST_F(L1MasterTest, ADropToldByTheMasterDoesNotUndoOneThisNodesStoreIsReporting) {
  ServerOptions quiet;
  quiet.ahead = 0;  // nothing is written behind the test's back
  Server& p = Bring("p", quiet);
  store->Seed("a");
  ASSERT_EQ(p.pools->Fetch("p", {"a"}).slots.size(), 1u);
  PumpAll();
  ASSERT_EQ(Stats(p).unstored_slots, 0u);
  // Two evictions of p's own store name "a". The first reports it dropped;
  // the master, which heard of that drop from the node's heartbeat, tells p
  // as well; the second, which looked before the first one's drop, reports
  // that it kept the key. It is gone all the same.
  p.pools->StoreWillDrop(Space(p), {"a"});
  p.pools->StoreWillDrop(Space(p), {"a"});
  p.pools->StoreDropped(Space(p), {"a"}, {true});
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  PumpAll();
  p.pools->StoreDropped(Space(p), {"a"}, {false});
  EXPECT_EQ(Stats(p).unstored_slots, 1u);
  EXPECT_EQ(Stats(p).store_dropped_keys, 1u);  // counted once
}

TEST_F(L1MasterTest, AKeptReportIsNotBelievedOnceTheMasterToldOfTheDrop) {
  ServerOptions quiet;
  quiet.ahead = 0;  // nothing is written behind the test's back
  Server& p = Bring("p", quiet);
  store->Seed("a");
  ASSERT_EQ(p.pools->Fetch("p", {"a"}).slots.size(), 1u);
  PumpAll();
  ASSERT_EQ(Stats(p).unstored_slots, 0u);
  // An eviction of p's own store names "a". Before it reports, the master
  // tells p that no node has the key; then the eviction, which looked before
  // the copy went, reports that it kept it. The mark stays off.
  p.pools->StoreWillDrop(Space(p), {"a"});
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  PumpAll();
  EXPECT_EQ(Stats(p).unstored_slots, 1u);
  p.pools->StoreDropped(Space(p), {"a"}, {false});
  EXPECT_EQ(Stats(p).unstored_slots, 1u);
  // The store's next eviction is counted on its own: what it keeps is there.
  p.pools->StoreWillDrop(Space(p), {"a"});
  p.pools->StoreDropped(Space(p), {"a"}, {false});
  EXPECT_EQ(Stats(p).unstored_slots, 0u);
  EXPECT_EQ(Stats(p).store_dropped_keys, 0u);  // the store dropped nothing here
}

TEST_F(L1MasterTest, DetachingAPoolDoesNotStartANewSession) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Attach(p, "p2");
  Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  const uint64_t session = p.session;
  // While the pool's memory is being given back the pool is neither whole
  // nor gone. A batch taken just then does not find the server changed.
  int batches = 0;
  p.memory->on_unimport = [&] {
    ++batches;
    while (Pump(p)) {
    }
  };
  ASSERT_TRUE(p.pools->Detach("p2").ok);
  p.memory->on_unimport = nullptr;
  PumpAll();
  EXPECT_GE(batches, 1);
  EXPECT_EQ(p.session, session);
  // Its grants stand.
  EvictAll(p);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 1u);
}

TEST_F(L1MasterTest, LoadAndRemoveTakesAKeyBackUntilTheMasterHasToldOfTheRemoval) {
  ServerOptions loader;
  loader.remove_on_load = true;
  loader.remove_delay_ms = 400;
  Server& d = Bring("d");
  Server& p = Bring("p", loader);
  // d holds "a" and has given it to the store, which is where p loads it
  // from, as an engine does: into a slot it holds, published afterwards.
  const auto held = Publish(d, {"a"});
  store->Seed("a");
  PumpAll();
  FetchOptions into;
  into.dst_slots = p.pools->Allocate("p", 1).slots;
  ASSERT_EQ(p.pools->Fetch("p", {"a"}, into).slots.size(), 1u);
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, into.dst_slots[0], "a"}}).ok);
  Release(p, into.dst_slots);
  // The key is left to d before the store is asked to give its copy up.
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  ASSERT_TRUE(store->Has("a"));
  // Then the copy d counts on is freed at p's request: the key is p's again,
  // until d has been told.
  ASSERT_TRUE(Eventually([&] { return Stats(p).taken_back_slots == 1; }));
  ASSERT_FALSE(store->Has("a"));
  EXPECT_TRUE(StaysUnwritten("a"));
  // The node that had the copy reports the removal, and the master tells
  // both servers: d forgets that the block was stored, p asks again and is
  // left the key as before.
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  PumpAll();
  clock_ms += 250;
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 2; }));
  EvictAll(p);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 1u);
  EXPECT_FALSE(store->Has("a"));
  // The block is in d's pool alone now, and d writes it when its copy goes.
  Release(d, held);
  EvictAll(d);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(Stats(p).lost_slots + Stats(d).lost_slots, 0u);
}

TEST_F(L1MasterTest, AKeyTheOtherServerHasWrittenIsOfferedHereToo) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  // d wrote "a" ahead: it asked, was told the key is its own, and the store
  // has the block.
  Cache(d, {"a"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && Stats(d).unstored_slots == 0; }));
  const int offers = store->Offers("a");
  // p comes to hold the key. It is not left it on the account of a copy that
  // is written: its own offer is what the store answers, as when a peer says
  // it holds nothing it will still write (`PeerHolds` since #1211).
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).unstored_slots == 0; }));
  EXPECT_EQ(Stats(p).left_to_peer_slots, 0u);
  EXPECT_EQ(store->Offers("a"), offers + 1);
  EvictAll(p);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 0u);
  EXPECT_EQ(Stats(p).lost_slots + Stats(d).lost_slots, 0u);
}

TEST_F(L1MasterTest, ABlockLoadedAndRemovedHereIsPutBackHereWhileTheOtherServerHasNotHeard) {
  ServerOptions loader;
  loader.remove_on_load = true;
  loader.remove_delay_ms = 400;
  Server& d = Bring("d");
  Server& p = Bring("p", loader);
  // d wrote "a" ahead: stored, as far as d knows.
  Cache(d, {"a"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && Stats(d).unstored_slots == 0; }));
  // p loads it from the store. d's copy is written, so p is not left the key:
  // it offers its own, which the store has.
  FetchOptions into;
  into.dst_slots = p.pools->Allocate("p", 1).slots;
  ASSERT_EQ(p.pools->Fetch("p", {"a"}, into).slots.size(), 1u);
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, into.dst_slots[0], "a"}}).ok);
  Release(p, into.dst_slots);
  // Then the store gives its copy up at p's request. d is not told by p: its
  // mark is as stale as the copy that went.
  ASSERT_TRUE(Eventually([&] { return !store->Has("a") && Stats(p).unstored_slots == 1; }));
  EXPECT_EQ(Stats(p).left_to_peer_slots, 0u);
  // Now the block is in the two pools only, d would not write it, and p waits
  // for the master to have told of the removal.
  EXPECT_TRUE(StaysUnwritten("a"));
  EXPECT_EQ(Stats(d).unstored_slots, 0u);
  // The master tells both. p hears first and asks again: d still believes
  // the block stored and would not write it, so the key is p's and p puts
  // the block back at once.
  const uint64_t asked = Stats(p).master_asked_keys;
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  // Only p's calls are handed over from here: d has not heard.
  const auto pump_p = [&](const std::function<bool()>& done) {
    for (int i = 0; i < 1000 && !done(); ++i) {
      while (Pump(p)) {
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return done();
  };
  EXPECT_FALSE(pump_p([&] { return store->Has("a"); }));  // not before the time to ask again
  clock_ms += 250;
  ASSERT_TRUE(pump_p([&] { return store->Has("a"); }));
  EXPECT_EQ(Stats(p).master_asked_keys, asked + 1);
  EXPECT_EQ(Stats(d).unstored_slots, 0u);  // d has not heard yet, and did not write
  EXPECT_EQ(Stats(p).left_to_peer_slots, 0u);
  // d hears: its mark goes, it asks, and its own offer finds the block p put
  // back.
  PumpAll();
  clock_ms += 250;
  ASSERT_TRUE(
      Eventually([&] { return Stats(d).unstored_slots == 0 && Stats(p).unstored_slots == 0; }));
  EvictAll(p);
  EXPECT_EQ(Stats(p).left_to_peer_evictions, 0u);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(Stats(p).lost_slots + Stats(d).lost_slots, 0u);
}

TEST_F(L1MasterTest, ABlockLoadedAndRemovedHereIsLeftToTheOtherServerThatHadWrittenIt) {
  ServerOptions loader;
  loader.remove_on_load = true;
  loader.remove_delay_ms = 400;
  Server& d = Bring("d");
  Server& p = Bring("p", loader);
  Cache(d, {"a"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && Stats(d).unstored_slots == 0; }));
  FetchOptions into;
  into.dst_slots = p.pools->Allocate("p", 1).slots;
  ASSERT_EQ(p.pools->Fetch("p", {"a"}, into).slots.size(), 1u);
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, into.dst_slots[0], "a"}}).ok);
  ASSERT_TRUE(Eventually([&] { return !store->Has("a") && Stats(p).unstored_slots == 1; }));
  // Both hear of the removal before either asks again: d's copy is unwritten
  // once more, and next to go; p's is in use. d leaves the key to p, and the
  // store does not get the block back while p holds it.
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  PumpAll();
  clock_ms += 250;
  ASSERT_TRUE(Eventually([&] { return Stats(d).left_to_peer_slots == 1; }));
  EvictAll(d);
  EXPECT_FALSE(store->Has("a"));
  // p's goes: the block is written then, once.
  Release(p, into.dst_slots);
  EvictAll(p);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(store->Offers("a"), 2);
  EXPECT_EQ(Stats(p).lost_slots + Stats(d).lost_slots, 0u);
}

TEST_F(L1MasterTest, AStoreDropsFirstWhatAPoolOfAnotherServerHolds) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  // Two blocks in the store of p's node, held by d in the pool its engine
  // works in; a third that nobody holds.
  store->Seed("a");
  store->Seed("b");
  store->Seed("c");
  const auto held = Publish(d, {"a", "b"});
  PumpAll();
  // p holds none of them, and its store is named both of d's.
  EXPECT_EQ(Victims(p, 10), (std::vector<std::string>{"b", "a"}));
  store->Erase("a");
  store->Erase("b");
  directory->StoreDropped(
      {standalone::L1StoreKey(Space(p), "a"), standalone::L1StoreKey(Space(p), "b")});
  PumpAll();
  EXPECT_EQ(Victims(p, 10), std::vector<std::string>{});
  // In use: in d's pool alone. Written when its copies cool, not before.
  EXPECT_TRUE(StaysUnwritten("a"));
  Release(d, held);
  clock_ms += 250;
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && store->Has("b"); }));
  EvictAll(d);
  EXPECT_EQ(Stats(d).lost_slots, 0u);
  // Cold there and stored here: not one too many.
  EXPECT_EQ(Victims(p, 10), std::vector<std::string>{});
}

TEST_F(L1MasterTest, AnSsdIsNamedWhatTheMasterSaysItHasAndNothingElse) {
  ServerOptions options;
  options.ahead = 0.0;
  Server& p = Bring("p", options);
  // In p's pool and in the memory of its node.
  store->Seed("a");
  ASSERT_EQ(p.pools->Fetch("p", {"a"}).slots.size(), 1u);
  PumpAll();
  const auto named = [&](StoreMedium medium) {
    std::vector<std::string> keys;
    for (int turn = 0; turn < 2; ++turn) {
      for (const auto& run : p.pools->ReleaseToStore(20, PoolManager::kReleaseKeys, medium)) {
        keys.insert(keys.end(), run.keys.begin(), run.keys.end());
      }
      PumpAll();
    }
    return keys;
  };
  // p's pool does not know that; the master does.
  EXPECT_EQ(named(StoreMedium::kSsd), std::vector<std::string>{});
  // Without the master's answer it is named all the same: the store passes
  // over what is not on the medium it asked for.
  p.master->down = true;
  EXPECT_EQ(named(StoreMedium::kSsd), std::vector<std::string>{"a"});
  p.master->down = false;
  EXPECT_EQ(named(StoreMedium::kMemory).front(), "a");
}

TEST_F(L1MasterTest, ABlockNamedToTheStoreIsWrittenAgainThoughTheStoreHasNotReportedItYet) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  // d wrote "a", then its engine takes the copy for a request again.
  const auto slots = Cache(d, {"a"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && Stats(d).unstored_slots == 0; }));
  EXPECT_EQ(Victims(p, 10), std::vector<std::string>{});
  ASSERT_TRUE(d.pools->Apply("d", {{OpKind::kHold, slots[0], ""}}).ok);
  PumpAll();
  EXPECT_EQ(Victims(p, 10), std::vector<std::string>{"a"});
  store->Erase("a");
  // The node of the store reports the drop with its next heartbeat. Before
  // that d has heard, and its copy, let go of in the meantime, is written.
  PumpAll();
  EXPECT_EQ(Stats(d).unstored_slots, 1u);
  Release(d, slots);
  EvictAll(d);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(Stats(d).lost_slots, 0u);
}

TEST_F(L1MasterTest, AKeyThatComesBackWhileTheStoreIsAboutToDropItIsNotOfferedBeforeThat) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  // The store has the block, d's engine uses its copy, and p's is left to d.
  store->Seed("a");
  const auto used = Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  EXPECT_EQ(Victims(p, 10), std::vector<std::string>{"a"});  // both have heard
  // d's copy goes first, and p is told that the block is its own again. The
  // store still has it: offered now, it would be taken for stored, and dropped.
  Release(d, used);
  EvictAll(d);
  const int offers = store->Offers("a");
  EXPECT_TRUE(StaysUnwritten("never"));
  EXPECT_EQ(Stats(p).taken_back_slots, 1u);
  EXPECT_EQ(store->Offers("a"), offers);
  store->Erase("a");
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  PumpAll();
  clock_ms += 250;
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
}

TEST_F(L1MasterTest, ABlockTheStoreKeptAfterAllIsOfferedOnceMore) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  store->Seed("a");
  const auto used = Publish(d, {"a"});
  PumpAll();
  EXPECT_EQ(Victims(p, 10), std::vector<std::string>{"a"});
  // The store does not drop it (somebody reads it), so nothing is reported. d
  // waits for that report for ten seconds, then writes the block once.
  Release(d, used);
  EXPECT_TRUE(StaysUnwritten("never"));
  EXPECT_EQ(store->Offers("a"), 0);
  clock_ms += 11000;
  ASSERT_TRUE(Eventually([&] { return Stats(d).unstored_slots == 0; }));
  EXPECT_TRUE(StaysUnwritten("never"));
  EXPECT_EQ(store->Offers("a"), 1);
}

// p has left the block to d and is told that the store is about to drop it.
// The store keeps it, and p's session ends: in the next one the block is p's
// like any other, written once and then taken for stored.
TEST_F(L1MasterTest, ADropToComeThatWasToldOfInAnEarlierSessionIsForgotten) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  store->Seed("a");
  const auto used = Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  EXPECT_EQ(Victims(p, 10), std::vector<std::string>{"a"});
  Release(d, used);
  EvictAll(d);
  p.pools->MasterLost();
  ASSERT_TRUE(Eventually([&] { return Stats(p).unstored_slots == 0; }));
  const int offers = store->Offers("a");
  EXPECT_TRUE(StaysUnwritten("never"));
  EXPECT_EQ(store->Offers("a"), offers);
}

TEST_F(L1MasterTest, WhatTheMasterDoesNotKnowOfYetIsNotWrittenAhead) {
  Server& p = Bring("p");
  const auto held = Publish(p, {"a"});
  // This node's store drops the block, and the master has said nothing of that
  // for longer than a server waits for it. But p has not called since it has
  // the block: a drop of what it wrote now would not be told to it.
  p.pools->StoreDropped(Space(p), {"a"}, {true});
  clock_ms += 11000;
  Release(p, held);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_FALSE(store->Has("a"));
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(store->Offers("a"), 1);
}

TEST_F(L1MasterTest, ACopyLoadedFromTheStoreIsNotNamedOnceItHasCooled) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  store->Seed("a");
  // Loaded, stored as far as d knows, and among the next to go: d's writer has
  // nothing to write, and says so all the same.
  ASSERT_EQ(d.pools->Fetch("d", {"a"}).slots.size(), 1u);
  ASSERT_TRUE(Eventually([&] { return Stats(d).master_asked_keys == 1; }));
  PumpAll();
  EXPECT_EQ(Victims(p, 10), std::vector<std::string>{});
  EXPECT_EQ(store->Offers("a"), 0);
  // Asked once, however often the writer comes by.
  EXPECT_TRUE(StaysUnwritten("never"));
  EXPECT_EQ(Stats(d).master_asked_keys, 1u);
}

TEST_F(L1MasterTest, ABlockAboutToGoIsNotOfferedBeforeTheDropIsReported) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  // d wrote "a" and its copy is next to go; p's engine works with its own.
  Cache(d, {"a"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && Stats(d).unstored_slots == 0; }));
  Publish(p, {"a"});
  PumpAll();
  EXPECT_EQ(Victims(p, 10), std::vector<std::string>{"a"});
  store->Erase("a");
  // d knows that the block goes. The index still has it: a write now would be
  // answered from there and copy nothing.
  EXPECT_EQ(Stats(d).unstored_slots, 1u);
  clock_ms += 250;
  EXPECT_TRUE(StaysUnwritten("a"));
  EXPECT_EQ(store->Offers("a"), 1);
  // The report is in: d asks, and leaves the key to p.
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  PumpAll();
  clock_ms += 250;
  ASSERT_TRUE(Eventually([&] { return Stats(d).left_to_peer_slots == 1; }));
  EXPECT_EQ(store->Offers("a"), 1);
}

TEST_F(L1MasterTest, ABlockToldOfLongAgoIsNotDroppedWhileItsHolderCountsItAsStoredAgain) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  const std::string stored = standalone::L1StoreKey(Space(p), "a");
  const auto held = Publish(d, {"a"});
  PumpAll();
  store->Seed("a");
  directory->Stored("p", {stored});
  EXPECT_TRUE(p.pools->ReleaseToStore(20).empty());  // d is told of the drop to come
  PumpAll();
  // The store finds room without the block for so long that d offers it
  // again, and hears that it is there.
  Release(d, held);
  clock_ms += 11000;
  ASSERT_TRUE(Eventually([&] { return store->Offers("a") == 1; }));
  // It is named once d has been told again, and not before: d writes it when
  // its copy goes, although the drop has not been reported yet.
  ASSERT_EQ(Victims(p, 1), (std::vector<std::string>{"a"}));
  store->Erase("a");
  EvictAll(d);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(Stats(d).lost_slots, 0u);
}

TEST_F(L1MasterTest, ABlockWhoseStoreCopyIsBeingDroppedIsEvictedAfterTheOthers) {
  // Named to the store, and the drop not yet reported: the index has the
  // block still, and would answer the write at its eviction "already there".
  ServerOptions options;
  options.ahead = 0.0;
  Server& p = Bring("p", options);
  const std::string stored = standalone::L1StoreKey(Space(p), "a");
  Cache(p, {"a"});
  PumpAll();
  store->Seed("a");
  directory->Stored("p", {stored});
  ASSERT_EQ(Victims(p, 1), (std::vector<std::string>{"a"}));
  const auto held = [&](const std::string& key) {
    return p.pools->Probe("g", {key}, {16, 4}).available == 1;
  };
  Cache(p, {"b"});
  const auto got = p.pools->Allocate("p", kSlots - 1).slots;
  ASSERT_EQ(got.size(), kSlots - 1);
  EXPECT_TRUE(held("a"));  // the one that was used longest ago
  EXPECT_FALSE(held("b"));
  EXPECT_TRUE(store->Has("b"));
  // The store has dropped it and the master says so: from now on it goes as
  // any other, and is written.
  store->Erase("a");
  directory->StoreDropped({stored});
  PumpAll();
  ASSERT_EQ(p.pools->Allocate("p", 1).slots.size(), 1u);
  EXPECT_FALSE(held("a"));
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(Stats(p).lost_slots, 0u);
}

TEST_F(L1MasterTest, ABlockWhoseStoreCopyIsBeingDroppedIsEvictedWhenThereIsNoOther) {
  // The engine gets its slots, whatever a store is doing.
  ServerOptions options;
  options.ahead = 0.0;
  Server& p = Bring("p", options);
  const std::vector<std::string> keys = {"a", "b", "c", "d", "e", "f", "g", "h"};
  Cache(p, keys);
  PumpAll();
  std::vector<std::string> stored;
  for (const std::string& key : keys) {
    store->Seed(key);
    stored.push_back(standalone::L1StoreKey(Space(p), key));
  }
  directory->Stored("p", stored);
  ASSERT_EQ(Victims(p, keys.size()).size(), keys.size());
  EXPECT_EQ(p.pools->Allocate("p", kSlots).slots.size(), kSlots);
}

TEST_F(L1MasterTest, WithoutTheMastersAnswerTheStoreIsNamedWhatThisServerHolds) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  store->Seed("d-has");
  store->Seed("p-has");
  Publish(d, {"d-has"});
  ServerOptions cool;
  const auto fetch = [&](Server& server, const std::string& key) {
    FetchOptions into;
    into.dst_slots = server.pools->Allocate(server.name, 1).slots;
    EXPECT_EQ(server.pools->Fetch(server.name, {key}, into).slots.size(), 1u);
    EXPECT_TRUE(server.pools->Apply(server.name, {{OpKind::kPublish, into.dst_slots[0], key}}).ok);
  };
  fetch(p, "p-has");
  PumpAll();
  p.master->down = true;
  // p's pool holds its block in use, which the walk of its own does not
  // name; the master's answer would have named both.
  EXPECT_EQ(Victims(p, 10), std::vector<std::string>{});
  EXPECT_EQ(p.master->duplicates.load(), 2);  // asked twice
  p.master->down = false;
  EXPECT_EQ(Victims(p, 10), (std::vector<std::string>{"p-has", "d-has"}));
  // Without a session it is not asked at all.
  const int asked = p.master->duplicates.load();
  p.pools->MasterLost();
  EXPECT_TRUE(p.pools->ReleaseToStore(10 * 20).empty());
  EXPECT_EQ(p.master->duplicates.load(), asked);
}

TEST_F(L1MasterTest, ACopyUsedAgainIsAskedAboutAgain) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  // Both hold "a"; p's writer comes to it first and leaves it to d.
  const auto held = Publish(d, {"a"});
  const auto cached = Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // p uses it again: p's own once more, and in use there, so that d, whose
  // copy cools now, leaves it to p.
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kHold, cached[0], ""}}).ok);
  PumpAll();
  Release(d, held);
  ASSERT_TRUE(Eventually([&] { return Stats(d).left_to_peer_slots == 1; }));
  EvictAll(d);
  EXPECT_FALSE(store->Has("a"));
  EXPECT_EQ(Stats(d).left_to_peer_evictions, 1u);
  // It cools in p's pool too: nobody else holds it, and it is written once.
  Release(p, cached);
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EvictAll(p);
  EXPECT_EQ(store->Offers("a"), 1);
  EXPECT_EQ(Stats(p).lost_slots + Stats(d).lost_slots, 0u);
}

TEST_F(L1MasterTest, AKeyTakenBackAtAStoreDropStaysSoAcrossANewSession) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  p.pools->StoreDropped(Space(p), {"a"}, {true});
  ASSERT_EQ(Stats(p).taken_back_slots, 1u);
  // p's session starts over (a Clear of another group, a master that was
  // away for a moment). The master has still not heard of the drop: asked
  // now, it would leave the key to d, whose mark is as stale as before.
  // (Without a session a server writes what it finds; the store takes
  // nothing for that moment, so that the test is about the session after.)
  store->refuse = true;
  p.pools->MasterLost();
  PumpAll();
  store->refuse = false;
  // Longer than the writer rests after a write the store refused.
  for (int i = 0; i < 140; ++i) {
    PumpAll();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_FALSE(store->Has("a"));
  EXPECT_EQ(Stats(p).master_asked_keys, 1u);
  // The wait for the notice goes on in the new session, and ends as in one.
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  PumpAll();
  clock_ms += 250;
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 2; }));
  EXPECT_EQ(Stats(p).master_asked_keys, 2u);
}

TEST_F(L1MasterTest, AKeyIsNotLeftToAServerThatHasNotYetForgottenWhatItBelievedStored) {
  ServerOptions quiet;
  quiet.ahead = 0;  // p asks about nothing of its own accord
  Server& d = Bring("d");
  Server& p = Bring("p");
  // d wrote "a": stored, as far as d knows.
  const auto held = Cache(d, {"a"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && Stats(d).unstored_slots == 0; }));
  // d loses its session, and while it has none the store drops the block on
  // another node: the master's notice finds no session of d's to go to.
  d.pools->MasterLost();
  store->Erase("a");
  directory->StoreDropped({standalone::L1StoreKey(Space(d), "a")});
  // d's new session has said everything it holds, but d does not have the
  // answer yet, which is what makes it forget the mark.
  const MasterEvents batch = Take(d);
  ASSERT_TRUE(batch.restart);
  ASSERT_TRUE(batch.complete);
  const L1Directory::SyncReply reply = Deliver(d, batch);
  // p holds the block too and asks. Left to d now, the block would go
  // unwritten twice: by p on the grant, by d on its mark.
  Cache(p, {"a"});
  for (int i = 0; i < 40; ++i) {
    while (Pump(p)) {
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(Stats(p).left_to_peer_slots, 0u);
  EXPECT_TRUE(store->Has("a"));  // p wrote it
  Answer(d, batch, reply);
  EXPECT_EQ(Stats(d).unstored_slots, 1u);
  (void)held;
  (void)quiet;
}

TEST_F(L1MasterTest, AWriteOnItsWayWhenANewSessionStartsDoesNotCountAsStored) {
  // Without a session p writes what it holds; the store has the block, and p
  // has not heard so yet when another node's store drops it. The master does
  // not know that p holds it, so nobody tells p.
  Server& p = Bring("p");
  p.pools->MasterLost();
  store->hold_answers = true;
  Cache(p, {"a"});
  for (int i = 0; i < 1000 && !store->Has("a"); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(store->Has("a"));
  store->Erase("a");
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  // The new session begins with nothing counted as stored; the answer to the
  // write comes after that, and is from before the drop.
  PumpAll();
  store->hold_answers = false;
  EXPECT_TRUE(Eventually([&] { return store->Has("a"); }));
  EvictAll(p);
  EXPECT_EQ(Stats(p).lost_slots, 0u);
}

TEST_F(L1MasterTest, AKeyThatMovesWhileANewSessionSaysWhatThePoolsHoldIsNotMissed) {
  ServerOptions quiet;
  quiet.ahead = 0;
  Server& p = Bring("p", quiet);
  Server& q = Bring("q");
  Attach(p, "p2");
  PumpAll();
  // p holds "a" and "b" in its first pool, "x" and "k" in its second.
  Cache(p, {"a", "b"});
  auto second = p.pools->Allocate("p2", 2).slots;
  ASSERT_EQ(second.size(), 2u);
  ASSERT_TRUE(p.pools->Apply("p2", {{OpKind::kPublish, second[0], "x"}}).ok);
  ASSERT_TRUE(p.pools->Apply("p2", {{OpKind::kPublish, second[1], "k"}}).ok);
  for (uint32_t slot : second) ASSERT_TRUE(p.pools->Apply("p2", {{OpKind::kRelease, slot, ""}}).ok);
  PumpAll();
  // A new session, which has got as far as "x": the first pool is behind it,
  // "k" still ahead.
  p.pools->MasterLost();
  MasterEvents batch = Take(p, 3);
  ASSERT_TRUE(batch.restart);
  ASSERT_FALSE(batch.complete);
  Answer(p, batch, Deliver(p, batch));
  // Now "k" is copied into the first pool, and its copy in the second goes
  // before the account gets to it. No pool gained its first copy of the key
  // and none lost its last, yet the account would never come by it.
  ASSERT_EQ(p.pools->Fetch("p", {"k"}).slots.size(), 1u);
  for (uint32_t slot : p.pools->Allocate("p2", kSlots).slots) {
    ASSERT_TRUE(p.pools->Apply("p2", {{OpKind::kRelease, slot, ""}}).ok);
  }
  while (Pump(p)) {
  }
  PumpAll();
  // The master knows p holds "k": q is left the key.
  Cache(q, {"k"});
  ASSERT_TRUE(Eventually([&] { return Stats(q).left_to_peer_slots == 1; }));
}

TEST_F(L1MasterTest, AWriteThroughServerOffersAgainWhatItForgotWasStored) {
  ServerOptions through;
  through.ahead = 0;
  through.write_at_publish = true;
  through.write_at_eviction = false;
  Server& p = Bring("p", through);
  const auto held = Publish(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return store->Has("a") && Stats(p).unstored_slots == 0; }));
  ASSERT_EQ(store->Offers("a"), 1);
  // A new session: once the master knows what p holds, p counts nothing as
  // stored that it marked before. Nothing but the forgetting itself would
  // offer such a block again on a server that writes at publish only.
  p.pools->MasterLost();
  ASSERT_TRUE(Eventually([&] { return store->Offers("a") == 2; }));
  ASSERT_TRUE(Eventually([&] { return Stats(p).unstored_slots == 0; }));
  Release(p, held);
  EvictAll(p);
  EXPECT_EQ(Stats(p).lost_slots, 0u);
}

// A store on another node may drop a block as soon as it has it, and the master
// can tell this server only if it knows that the block is held here.
TEST_F(L1MasterTest, WriteThroughWaitsUntilTheMasterKnowsTheBlockIsHeld) {
  ServerOptions through;
  through.write_at_publish = true;
  Server& p = Bring("p", through);
  const auto stays_unwritten = [&](const std::string& key) {  // with no call to the master
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    return !store->Has(key);
  };
  Publish(p, {"a"});
  EXPECT_TRUE(stays_unwritten("a"));
  PumpAll();
  EXPECT_TRUE(Eventually([&] { return store->Has("a"); }));
  // Nor one that lands after a new session was told what the pools hold, when
  // all of that is offered again.
  p.pools->MasterLost();
  const auto slots = p.pools->Allocate("p", 1).slots;
  ASSERT_EQ(slots.size(), 1u);
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, slots[0], "b"}}, /*stamp=*/1).ok);
  PumpAll();
  ASSERT_TRUE(p.pools->Commit("p", 1).ok);
  EXPECT_TRUE(stays_unwritten("b"));
  PumpAll();
  EXPECT_TRUE(Eventually([&] { return store->Has("b"); }));
}

TEST_F(L1MasterTest, ADropBeforeTheMasterKnewWhatThePoolsHoldIsNotMissed) {
  ServerOptions late;
  late.session = false;
  Server& p = Bring("p", late);
  Cache(p, {"a"});
  // Written, and marked stored, before p has said anything to the master.
  for (int i = 0; i < 400 && Stats(p).written_ahead_slots < 1; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_EQ(Stats(p).written_ahead_slots, 1u);
  // The copy is dropped on another node. The master does not know yet that p
  // holds the block, so it tells nobody.
  store->Erase("a");
  directory->StoreDropped({standalone::L1StoreKey(Space(p), "a")});
  // Once p has said what it holds, it counts nothing as stored that it
  // marked before: the block is offered again.
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(store->Offers("a"), 2);
}

// ---- A copy whose content is still being written.

TEST_F(L1MasterTest, AKeyIsSaidToBeHeldOnceItsContentHasLanded) {
  Server& p = Bring("p");
  const auto slots = p.pools->Allocate("p", 2).slots;
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, slots[0], "a"}}, /*stamp=*/5).ok);
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, slots[1], "b"}}, /*stamp=*/6).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "a"), std::vector<std::string>{});
  ASSERT_TRUE(p.pools->Commit("p", 5).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "a"), std::vector<std::string>{"p"});
  EXPECT_EQ(directory->HeldBy(Space(p), "b"), std::vector<std::string>{});
  // One that is given up before it has landed was never there.
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, slots[1], "c"}}, /*stamp=*/7).ok);
  ASSERT_TRUE(p.pools->Commit("p", 6).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "b"), std::vector<std::string>{});
  EXPECT_EQ(directory->HeldBy(Space(p), "c"), std::vector<std::string>{});
  ASSERT_TRUE(p.pools->Commit("p", 7).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "c"), std::vector<std::string>{"p"});
}

TEST_F(L1MasterTest, AKeyIsNotLeftToAServerWhoseCopyHasNotLanded) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  const auto slots = d.pools->Allocate("d", 1).slots;
  ASSERT_TRUE(d.pools->Apply("d", {{OpKind::kPublish, slots[0], "a"}}, /*stamp=*/5).ok);
  PumpAll();
  // d's owner is still writing the block, and may die before it is done: p's
  // copy is the only one there is.
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).written_ahead_slots == 1; }));
  EXPECT_TRUE(store->Has("a"));
  EXPECT_EQ(Stats(p).left_to_peer_slots, 0u);
}

TEST_F(L1MasterTest, ACopyAskedAboutAsSoonAsItHasLandedIsSaidToBeHeldFirst) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Publish(d, {"a"});
  PumpAll();
  // p's copy lands and cools between two of its calls to the master, and its
  // writer comes to it: the master is asked about a copy it has not heard of.
  const auto slots = p.pools->Allocate("p", 1).slots;
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, slots[0], "a"}}, /*stamp=*/5).ok);
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kRelease, slots[0], ""}}).ok);
  ASSERT_TRUE(p.pools->Commit("p", 5).ok);
  for (int i = 0; i < 400 && Stats(p).master_asked_keys < 1; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_EQ(Stats(p).master_asked_keys, 1u);
  PumpAll();
  EXPECT_EQ(Stats(p).left_to_peer_slots, 1u);
  EXPECT_TRUE(StaysUnwritten("a"));
}

TEST_F(L1MasterTest, OfAKeyWithOnlyACopyStillBeingWrittenTheMasterHearsThatItIsGone) {
  ServerOptions eager;
  eager.ahead = 0.0;
  Server& p = Bring("p", eager);
  Attach(p, "p2");
  PumpAll();
  const auto held = Publish(p, {"a"});
  const auto slots = p.pools->Allocate("p2", 1).slots;
  ASSERT_TRUE(p.pools->Apply("p2", {{OpKind::kPublish, slots[0], "a"}}, /*stamp=*/5).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "a"), std::vector<std::string>{"p"});
  // The copy that could be read goes: what is left nobody can read yet.
  Release(p, held);
  EvictAll(p);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "a"), std::vector<std::string>{});
  ASSERT_TRUE(p.pools->Commit("p2", 5).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "a"), std::vector<std::string>{"p"});
  // The same of a block computed again into another slot of the same pool.
  const auto again = p.pools->Allocate("p2", 1).slots;
  ASSERT_TRUE(p.pools->Apply("p2", {{OpKind::kPublish, again[0], "a"}}, /*stamp=*/6).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "a"), std::vector<std::string>{});
  ASSERT_TRUE(p.pools->Commit("p2", 6).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "a"), std::vector<std::string>{"p"});
}

TEST_F(L1MasterTest, WhatTheMasterSaidOfAKeyGoesWithTheCopyItWasSaidOf) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  Attach(p, "p2");
  PumpAll();
  const auto used = Publish(d, {"a"});
  PumpAll();
  // p's copy is left to d, and goes while another pool of p's is having the
  // block written.
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  const auto slots = p.pools->Allocate("p2", 1).slots;
  ASSERT_TRUE(p.pools->Apply("p2", {{OpKind::kPublish, slots[0], "a"}}, /*stamp=*/5).ok);
  EvictAll(p);
  ASSERT_TRUE(p.pools->Commit("p2", 5).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "a"), (std::vector<std::string>{"d", "p"}));
  // That copy is p's to write: d is left the key on its account, and goes.
  Release(d, used);
  ASSERT_TRUE(Eventually([&] { return Stats(d).left_to_peer_slots == 1; }));
  EvictAll(d);
  PumpAll();
  ASSERT_FALSE(store->Has("a"));
  ASSERT_TRUE(p.pools->Apply("p2", {{OpKind::kRelease, slots[0], ""}}).ok);
  ASSERT_EQ(p.pools->Allocate("p2", kSlots).slots.size(), kSlots);
  EXPECT_TRUE(store->Has("a"));
}

TEST_F(L1MasterTest, AKeyTakenBackOfACopyThatWentIsNotTheWordOnTheNextOne) {
  Server& d = Bring("d");
  Server& p = Bring("p");
  const auto used = Publish(d, {"a"});
  PumpAll();
  Cache(p, {"a"});
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 1; }));
  // p's copy goes, and d starts its session over, which takes the key back
  // from it. p hears so when it has the block again, still being written.
  EvictAll(p);
  d.pools->MasterLost();
  while (Pump(d)) {
  }
  const auto slots = p.pools->Allocate("p", 1).slots;
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, slots[0], "a"}}, /*stamp=*/5).ok);
  while (Pump(p)) {
  }
  // Nor is the new copy written once it has landed, before the master knows
  // of it: a drop of what is written now would be told to nobody.
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kRelease, slots[0], ""}}).ok);
  ASSERT_TRUE(p.pools->Commit("p", 5).ok);
  for (int i = 0; i < 400 && Stats(p).master_asked_keys < 2; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(Stats(p).master_asked_keys, 2u);
  EXPECT_FALSE(store->Has("a"));
  ASSERT_TRUE(Eventually([&] { return Stats(p).left_to_peer_slots == 2; }));
  EXPECT_TRUE(StaysUnwritten("a"));
  Release(d, used);
}

TEST_F(L1MasterTest, ANewSessionSaysWhatHasNotLandedYetWhenItHas) {
  Server& p = Bring("p");
  const auto slots = p.pools->Allocate("p", 2).slots;
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, slots[0], "a"}}).ok);
  p.pools->MasterLost();
  ASSERT_TRUE(p.pools->Apply("p", {{OpKind::kPublish, slots[1], "b"}}, /*stamp=*/5).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "a"), std::vector<std::string>{"p"});
  EXPECT_EQ(directory->HeldBy(Space(p), "b"), std::vector<std::string>{});
  ASSERT_TRUE(p.pools->Commit("p", 5).ok);
  PumpAll();
  EXPECT_EQ(directory->HeldBy(Space(p), "b"), std::vector<std::string>{"p"});
}

// Random runs. Servers publish, load, evict and lose their session; the
// content of some blocks lands some steps after they were published; the store
// drops blocks, on a node whose server holds them (the master hearing of it
// some steps later) and on nodes that hold nothing of them; the clock moves.
// In any order of these a block that a pool held, or that the store was
// given, is in a pool or in the store: it is gone only when the store drops
// it while no pool has it. Until the master has heard of a drop its index has
// the block, and a write ahead is answered "already there" and stores nothing.
//
// Every fifth seed runs without the master, where the same must hold except
// for a drop on a node other than the holders', which those never hear of.
class L1MasterRandomTest : public L1MasterTest, public ::testing::WithParamInterface<uint32_t> {
 protected:
  bool Holds(Server& server, const std::string& key) {
    return server.pools->Probe("g", {key}, {16, 4}).available == 1;
  }
  std::string Where(const std::string& key) {
    std::string where = store->Has(key) ? "store " : "";
    for (auto& server : servers) {
      if (Holds(*server, key)) where += server->name + " ";
    }
    return where.empty() ? "nowhere" : where;
  }
  // While the engine takes slots, and evicts for them (`SharedStore::evicting`).
  struct Evicting {
    explicit Evicting(SharedStore* store) : store(store) { store->evicting = true; }
    ~Evicting() { store->evicting = false; }
    SharedStore* const store;
  };
  // Slots for the engine, which evicts for them. Half of the time as an engine
  // that reserves them, which may talk to the master before the old blocks are
  // out, and writes to the slots only then.
  std::vector<uint32_t> TakeSlots(Server& server, uint32_t count) {
    const Evicting evicting(store.get());
    if (coin() % 2 == 0) return server.pools->Allocate(server.name, count).slots;
    const auto grant = server.pools->Reserve(server.name, count);
    ++reservations;
    pending += grant.pending_slots.size();
    if (server.master != nullptr && coin() % 2 == 0) {
      while (Pump(server)) {
      }
    }
    if (!grant.pending_slots.empty()) {
      EXPECT_TRUE(
          server.pools->WaitWritable(server.name, grant.reservation, grant.pending_slots).ok);
    }
    return grant.slots;
  }
  // Every slot the pool can give, which evicts what it caches. A slot the
  // load-and-remove worker has pinned for a moment stays.
  void Evict(Server& server) { Release(server, TakeSlots(server, kSlots)); }
  void Note(const std::string& what) {
    log.push_back(what);
    if (log.size() > 60) log.erase(log.begin());
  }
  std::string Log() {
    std::string out;
    for (const std::string& line : log) out += "\n    " + line;
    return out;
  }
  // L1M_RANDOM_FROM=<n>: other seeds than the forty of every run, from n + 1 on.
  static uint32_t From() {
    const char* const from = std::getenv("L1M_RANDOM_FROM");
    return from == nullptr ? 0 : static_cast<uint32_t>(std::strtoul(from, nullptr, 10));
  }
  const uint32_t seed = GetParam() + From();
  std::mt19937 coin{seed + 1000};
  std::vector<std::string> log;
  size_t reservations = 0;
  size_t pending = 0;
};

TEST_P(L1MasterRandomTest, ABlockIsGoneOnlyWhenTheStoreDropsItWhileNoPoolHoldsIt) {
  std::mt19937 random(seed);
  const auto pick = [&](uint32_t n) { return static_cast<uint32_t>(random() % n); };
  const bool with_master = seed % 5 != 0;
  const double aheads[] = {1.0, 1.0, 0.5, 0.0};
  const size_t count = 2 + pick(2);
  const char* names[] = {"d", "p", "q"};
  // Load and remove gives a store's copy up for one that has not landed, with
  // or without the master: its servers compute no block the store has.
  std::set<Server*> removes;
  for (size_t i = 0; i < count; ++i) {
    ServerOptions options;
    options.master = with_master;
    options.ahead = aheads[pick(4)];
    options.remove_on_load = pick(2) == 0;
    options.remove_delay_ms = 1 + pick(3);
    const uint32_t mode = pick(4);
    options.write_at_publish = mode == 0;
    options.adaptive = mode == 1;
    Server& server = Bring(names[i], options);
    if (options.remove_on_load) removes.insert(&server);
  }
  const std::string space = Space(*servers[0]);
  std::vector<std::string> keys;
  for (int i = 0; i < 20; ++i) keys.push_back("k" + std::to_string(i));
  std::set<std::string> alive;
  // Drops the master has not heard of yet: steps to go, the key, and the
  // server on whose node the copy was (null: a load and remove).
  struct Drop {
    int steps;
    std::string key;
    Server* node;
    int64_t at;           // when it was
    bool indexed = true;  // the index has the key still
  };
  std::vector<Drop> unheard;
  const auto dropped = [&](const std::string& key, Server* node, uint32_t steps) {
    unheard.push_back(Drop{static_cast<int>(steps), key, node, clock_ms, with_master});
  };
  store->index_lags = with_master;
  // Blocks published whose content has not landed: held by their engine until
  // it has, as an engine does.
  struct Landing {
    Server* server;
    uint32_t slot;
    std::string key;
    uint64_t stamp;
  };
  std::vector<Landing> landing;
  uint64_t stamps = 0;
  // Cached copies an engine has taken for another request.
  std::vector<std::pair<Server*, uint32_t>> used;
  // Blocks that have come to a server since it last called the master, which
  // says so within milliseconds. A store does not drop such a one on another
  // server's account: what was read there is leased for seconds, and what was
  // computed again is not evicted before the master has corrected the mark.
  std::set<std::pair<Server*, std::string>> unsaid;
  // Notices of a drop on their way to a server. The next drop of the block
  // there comes after it has heard: a copy is not written and dropped again
  // between two calls, and the notice of the first would be taken for that of
  // the second.
  std::set<std::pair<Server*, std::string>> untold;
  const auto said = [&](Server* server) {
    for (auto* pending : {&unsaid, &untold}) {
      for (auto it = pending->begin(); it != pending->end();) {
        it = server == nullptr || it->first == server ? pending->erase(it) : std::next(it);
      }
    }
  };
  const auto land = [&](size_t i) {
    const Landing block = landing[i];
    landing.erase(landing.begin() + static_cast<std::ptrdiff_t>(i));
    Note(block.server->name + "'s " + block.key + " has landed");
    EXPECT_TRUE(block.server->pools->Commit(block.server->name, block.stamp).ok);
    // (Unless it was published again meanwhile, in another slot.)
    if (Holds(*block.server, block.key)) {
      alive.insert(block.key);
      unsaid.insert({block.server, block.key});
    }
    Release(*block.server, {block.slot});
  };
  int chases = 0;
  int evicted = 0;
  const auto tell_master = [&](const std::string& key) {
    if (!with_master) return;
    directory->StoreDropped({standalone::L1StoreKey(space, key)});
    for (auto& server : servers) untold.insert({server.get(), key});
  };
  const auto hear = [&](Drop drop) {
    if (drop.indexed) store->Heard(drop.key);
    tell_master(drop.key);
  };
  // The index has heard of every drop of `key` but the one to come: with an
  // earlier one still in it the master would not tell of that.
  const auto settle = [&](const std::string& key) {
    for (Drop& drop : unheard) {
      if (drop.key != key || !drop.indexed) continue;
      store->Heard(key);
      drop.indexed = false;
    }
  };
  const auto pump = [&](Server& server) {
    if (server.master == nullptr) return;
    while (Pump(server)) {
    }
    said(&server);
  };
  const auto pump_all = [&] {
    PumpAll();
    said(nullptr);
  };
  // A block is in the store and a drop of it still unheard of only here, where
  // an eviction's write is taken whatever the index says. In truth it would
  // have been answered "already there", so what follows is a copy written after
  // everybody had heard.
  const auto hear_of_earlier = [&](const std::string& key) {
    const auto of_key = [&](const Drop& drop) { return drop.key == key; };
    if (std::none_of(unheard.begin(), unheard.end(), of_key)) return;
    for (const Drop& drop : unheard) {
      if (of_key(drop)) hear(drop);
    }
    unheard.erase(std::remove_if(unheard.begin(), unheard.end(), of_key), unheard.end());
    pump_all();
  };
  const auto check = [&](const char* when, int step) {
    for (const std::string& key : alive) {
      if (Where(key) != "nowhere") continue;
      ADD_FAILURE() << "seed " << seed << (with_master ? "" : " (no master)") << ", step " << step
                    << ", " << when << ": " << key << " is in no pool and not in the store"
                    << Log();
      return false;
    }
    return true;
  };
  const int steps = 500;
  for (int step = 0; step < steps; ++step) {
    for (const std::string& key : keys) {
      if (store->Has(key)) hear_of_earlier(key);
    }
    // What a server's load and remove freed, its node reports later.
    for (const std::string& key : store->TakeRemoved()) dropped(key, nullptr, pick(6));
    for (size_t i = 0; i < unheard.size();) {
      if (unheard[i].steps-- > 0) {
        ++i;
        continue;
      }
      const Drop drop = unheard[i];
      unheard.erase(unheard.begin() + static_cast<std::ptrdiff_t>(i));
      Note("master hears of the drop of " + drop.key);
      hear(drop);
      // The narrow case, on purpose: the server that took the key back hears
      // first, asks again as soon as it may, and its copy and then the
      // others' go before any other server has heard.
      if (with_master && drop.node != nullptr && Holds(*drop.node, drop.key) && pick(2) == 0) {
        ++chases;
        Note("  " + drop.node->name + " hears first, asks again, and all copies go");
        pump(*drop.node);
        clock_ms += 250;
        const uint64_t asked = Stats(*drop.node).master_asked_keys;
        for (int wait = 0; wait < 12 && Stats(*drop.node).master_asked_keys == asked; ++wait) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        pump(*drop.node);
        Evict(*drop.node);
        for (auto& other : servers) {
          if (other.get() != drop.node) Evict(*other);
        }
        if (!check("after the chase", step)) return;
      }
    }
    Server& server = *servers[pick(static_cast<uint32_t>(servers.size()))];
    const std::string& key = keys[pick(static_cast<uint32_t>(keys.size()))];
    const uint32_t op = pick(100);
    if (!landing.empty() && pick(6) == 0) land(0);
    if (op < 6) {
      if (!Holds(server, key) && landing.size() < 2 && removes.count(&server) == 0) {
        const auto slots = TakeSlots(server, 1);
        if (slots.size() == 1) {
          Note(server.name + " publishes " + key + ", still being written");
          const uint64_t stamp = ++stamps;
          EXPECT_TRUE(
              server.pools->Apply(server.name, {{OpKind::kPublish, slots[0], key}}, stamp).ok);
          landing.push_back(Landing{&server, slots[0], key, stamp});
        }
      }
    } else if (op < 30) {
      if (!Holds(server, key)) {
        Note(server.name + " publishes " + key);
        {
          const Evicting evicting(store.get());
          Cache(server, {key});
        }
        alive.insert(key);
        unsaid.insert({&server, key});
      }
    } else if (op < 42) {
      if (!Holds(server, key) && store->Has(key)) {
        // (Load and remove drops what is loaded here.)
        if (untold.count({&server, key}) != 0) pump(server);
        // As an engine loads: into a slot it holds, published afterwards.
        FetchOptions into;
        into.dst_slots = TakeSlots(server, 1);
        if (into.dst_slots.size() == 1) {
          const bool loaded = server.pools->Fetch(server.name, {key}, into).slots.size() == 1;
          Note(server.name + (loaded ? " loads " : " fails to load ") + key);
          if (loaded) {
            EXPECT_TRUE(
                server.pools->Apply(server.name, {{OpKind::kPublish, into.dst_slots[0], key}}).ok);
            unsaid.insert({&server, key});
          }
          Release(server, into.dst_slots);
        }
      }
    } else if (op < 54) {
      if (store->Has(key)) {
        std::vector<Server*> holders;
        for (auto& each : servers) {
          if (Holds(*each, key)) holders.push_back(each.get());
        }
        if (holders.empty()) {
          Note("the store drops " + key + ", which no pool holds");
          settle(key);
          store->Erase(key);
          alive.erase(key);
          tell_master(key);
        } else if (pick(3) != 0 || !with_master) {
          // On the node of a server that holds it: that server hears at
          // once, the master and through it the others some steps later.
          Server& node = *holders[pick(static_cast<uint32_t>(holders.size()))];
          if (untold.count({&node, key}) != 0) pump(node);
          Note("the store drops " + key + " on the node of " + node.name);
          with_master ? store->EraseUnheard(key) : store->Erase(key);
          if (pick(2) == 0) node.pools->StoreWillDrop(space, {key});
          node.pools->StoreDropped(space, {key}, {true});
          dropped(key, &node, pick(8));
          // The narrow case, on purpose: that server talks to the master,
          // which has not heard of the drop, and its copy and then the
          // others' go before it has.
          if (pick(3) == 0) {
            ++chases;
            Note("  " + node.name + " calls the master, and all copies go before it has heard");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            pump(node);
            pump(node);
            Evict(node);
            for (Server* other : holders) {
              if (other != &node) Evict(*other);
            }
          }
        } else {
          // On another node: the holders hear from the master alone. Until
          // they have, their marks are stale, which is the known window; the
          // run goes on once they have heard.
          Note("the store drops " + key + " on a node that holds none of it");
          settle(key);
          store->Erase(key);
          tell_master(key);
          pump_all();
        }
      }
    } else if (op < 60 && with_master) {
      // The store on this server's node has to evict: what it is named goes
      // at once, most of it. A holder that has not called since still believes
      // the block stored, which is the known window; the run goes on once
      // every one has.
      std::vector<std::string> named;
      for (const auto& run : server.pools->ReleaseToStore((1 + pick(4)) * 20)) {
        named.insert(named.end(), run.keys.begin(), run.keys.end());
      }
      for (const std::string& victim : named) {
        const bool held = std::any_of(servers.begin(), servers.end(),
                                      [&](auto& each) { return Holds(*each, victim); });
        const bool fresh = std::any_of(servers.begin(), servers.end(), [&](auto& each) {
          return unsaid.count({each.get(), victim}) != 0;
        });
        if (!store->Has(victim) || !held || fresh || pick(4) == 0) continue;
        ++evicted;
        Note("the store on the node of " + server.name + " drops " + victim + " as named");
        store->EraseUnheard(victim);
        server.pools->StoreWillDrop(space, {victim});
        server.pools->StoreDropped(space, {victim}, {true});
        dropped(victim, &server, pick(8));
      }
      pump_all();
    } else if (op < 72) {
      Note(server.name + " calls the master");
      pump(server);
    } else if (op < 80) {
      Note("every server calls the master");
      pump_all();
    } else if (op < 88) {
      const int moves[] = {5, 50, 250, 1200, 2500, 11000};
      const int ms = moves[pick(6)];
      Note("the clock moves " + std::to_string(ms) + " ms");
      // A node's heartbeat takes less than the ten seconds after which a
      // server writes what nobody has told it of.
      for (Drop& drop : unheard) {
        if (!drop.indexed || clock_ms + ms - drop.at < 9000) continue;
        store->Heard(drop.key);
        drop.indexed = false;
      }
      clock_ms += ms;
    } else if (op < 93) {
      Note(server.name + " evicts all it caches");
      Evict(server);
    } else if (op < 96) {
      if (server.master != nullptr) {
        // Half of the time with a reply of the old session on its way.
        const bool late = pick(2) == 0;
        Note(server.name + " loses its session" + (late ? ", a reply on its way" : ""));
        MasterEvents batch;
        L1Directory::SyncReply reply;
        if (late) {
          batch = Take(server);
          reply = Deliver(server, batch);
        }
        server.pools->MasterLost();
        if (late) Answer(server, batch, reply);
        for (const std::string& each : keys) {
          if (Holds(server, each)) unsaid.insert({&server, each});
        }
      }
    } else if (op < 98) {
      // The engine finds the block in its pool, and takes it once more.
      const auto at = Holds(server, key) ? server.pools->Fetch(server.name, {key}).slots
                                         : std::vector<uint32_t>{};
      const auto taken = [&](uint32_t slot) {
        return std::any_of(used.begin(), used.end(),
                           [&](const auto& u) { return u.first == &server && u.second == slot; }) ||
               std::any_of(landing.begin(), landing.end(), [&](const Landing& block) {
                 return block.server == &server && block.slot == slot;
               });
      };
      if (at.size() == 1 && used.size() < 2 && !taken(at[0]) &&
          server.pools->Apply(server.name, {{OpKind::kHold, at[0], ""}}).ok) {
        Note(server.name + "'s engine uses " + key + " again");
        used.push_back({&server, at[0]});
      }
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(1 + pick(3)));
    }
    if (!used.empty() && pick(4) == 0) {
      Note(used[0].first->name + "'s engine lets go of a block it had taken again");
      Release(*used[0].first, {used[0].second});
      used.erase(used.begin());
    }
    if (!check("after the step", step)) return;
  }
  // The end: everything landed, said and heard, every pool emptied, in any
  // order.
  while (!landing.empty()) land(0);
  for (const auto& [server, slot] : used) Release(*server, {slot});
  for (const Drop& drop : unheard) hear(drop);
  for (int round = 0; round < 3; ++round) {
    for (const std::string& key : store->TakeRemoved()) hear({0, key, nullptr, 0, with_master});
    PumpAll();
    clock_ms += 300;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  std::vector<Server*> order;
  for (auto& server : servers) order.push_back(server.get());
  std::shuffle(order.begin(), order.end(), random);
  for (Server* server : order) {
    Note(server->name + " evicts all it caches, at the end");
    // Until its load-and-remove worker has let go of every slot.
    for (int i = 0; i < 400; ++i) {
      auto got = server->pools->Allocate(server->name, kSlots).slots;
      const bool all = got.size() == kSlots;
      Release(*server, got);
      if (all) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (pick(2) == 0) PumpAll();
    if (!check("at the end", steps)) return;
  }
  for (const std::string& key : alive) {
    EXPECT_TRUE(store->Has(key)) << "seed " << seed << ": " << key << " is not in the store"
                                 << Log();
  }
  for (auto& server : servers) {
    EXPECT_EQ(Stats(*server).lost_slots, 0u) << "seed " << seed << ", " << server->name;
  }
  if (std::getenv("L1M_RANDOM_STATS") != nullptr) {
    uint64_t asked = 0, left = 0, kept = 0, back = 0, ahead = 0, evict = 0, loaded = 0;
    for (auto& server : servers) {
      const PoolStats stats = Stats(*server);
      asked += stats.master_asked_keys;
      left += stats.left_to_peer_slots;
      kept += stats.left_to_peer_evictions;
      back += stats.taken_back_slots;
      ahead += stats.written_ahead_slots;
      evict += stats.written_back_slots;
      loaded += stats.loaded_slots;
    }
    std::printf(
        "seed %u: %zu servers%s, asked %llu left %llu kept %llu taken back %llu, written "
        "ahead %llu at eviction %llu, loaded %llu, alive %zu, %d narrow cases, %d dropped as "
        "named, %zu reservations with %zu saves\n",
        seed, servers.size(), with_master ? "" : " (no master)",
        static_cast<unsigned long long>(asked), static_cast<unsigned long long>(left),
        static_cast<unsigned long long>(kept), static_cast<unsigned long long>(back),
        static_cast<unsigned long long>(ahead), static_cast<unsigned long long>(evict),
        static_cast<unsigned long long>(loaded), alive.size(), chases, evicted, reservations,
        pending);
  }
}

TEST_P(L1MasterRandomTest, OnlyWhatADecodeServerAloneHasEverHadGoesUnwritten) {
  // As prefill and decode servers do it: a prompt's blocks come to d from a
  // server that has said it holds them; what d generates is d's alone, until a
  // later request takes it from there. Whatever two servers have had is lost
  // only when the store drops it while no pool holds it.
  std::mt19937 random(seed + 500);
  const auto pick = [&](uint32_t n) { return static_cast<uint32_t>(random() % n); };
  const double aheads[] = {1.0, 0.5, 0.0};
  ServerOptions prefill, decode;
  prefill.ahead = aheads[pick(3)];
  const uint32_t mode = pick(3);
  prefill.write_at_publish = mode == 0;
  prefill.adaptive = mode == 1;
  decode.ahead = aheads[pick(2)];
  decode.skips_unshared = true;
  Server& d = Bring("d", decode);
  std::vector<Server*> givers = {&Bring("p", prefill)};
  if (pick(2) == 0) givers.push_back(&Bring("q", prefill));
  const std::string space = Space(d);
  std::set<std::string> kept, own;
  int generated = 0;
  const auto any = [&](const std::set<std::string>& of) {
    return *std::next(of.begin(), pick(static_cast<uint32_t>(of.size())));
  };
  const auto give = [&](Server& giver, const std::string& key) {
    Note(giver.name + " has " + key);
    if (!Holds(giver, key)) Cache(giver, {key});
    while (Pump(giver)) {
    }
    kept.insert(key);
  };
  const auto push = [&](const std::string& key) {
    Note("d gets " + key);
    if (!Holds(d, key)) Cache(d, {key});
    while (Pump(d)) {
    }
  };
  // The store drops `key` on the node of `node`, or on one without a server.
  const auto drop = [&](const std::string& key, Server* node) {
    Note("the store drops " + key + (node == nullptr ? "" : " on the node of " + node->name));
    store->Erase(key);
    if (node != nullptr) {
      node->pools->StoreWillDrop(space, {key});
      node->pools->StoreDropped(space, {key}, {true});
    }
    directory->StoreDropped({standalone::L1StoreKey(space, key)});
    if (Where(key) == "nowhere") kept.erase(key);
    PumpAll();
  };
  for (int step = 0; step < 500; ++step) {
    Server& giver = *givers[pick(static_cast<uint32_t>(givers.size()))];
    const uint32_t op = pick(100);
    if (op < 25) {
      const std::string key = "k" + std::to_string(pick(12));
      give(giver, key);
      // d may say that it has it when the giver has written it and let it go.
      if (pick(3) == 0) {
        Note(giver.name + " evicts all it caches");
        Evict(giver);
        while (Pump(giver)) {
        }
      }
      if (pick(4) != 0) push(key);
    } else if (op < 45) {
      const std::string key = "g" + std::to_string(generated++);
      Note("d generates " + key);
      Cache(d, {key});
      own.insert(key);
    } else if (op < 55 && !own.empty()) {
      const std::string key = any(own);
      if (Holds(d, key)) {
        while (Pump(d)) {
        }
        own.erase(key);
        give(giver, key);
      }
    } else if (op < 65) {
      Server& server = pick(2) == 0 ? d : giver;
      Note(server.name + " evicts all it caches");
      Evict(server);
    } else if (op < 75 && !kept.empty()) {
      const std::string key = any(kept);
      if (store->Has(key)) {
        drop(key, pick(3) == 0 ? nullptr : pick(2) == 0 && Holds(d, key) ? &d : &giver);
      }
    } else if (op < 82) {
      std::vector<std::string> named;
      for (const auto& run : giver.pools->ReleaseToStore((1 + pick(4)) * 20)) {
        named.insert(named.end(), run.keys.begin(), run.keys.end());
      }
      for (const std::string& key : named) {
        if (store->Has(key) && Where(key) != "store ") drop(key, &giver);
      }
    } else if (op < 90) {
      const int moves[] = {5, 50, 250, 1200, 11000};
      clock_ms += moves[pick(5)];
      PumpAll();
    } else if (op < 95) {
      Note("every server calls the master");
      PumpAll();
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(1 + pick(3)));
    }
    for (auto key = own.begin(); key != own.end();) {
      key = Where(*key) == "nowhere" ? own.erase(key) : std::next(key);
    }
    for (const std::string& key : kept) {
      ASSERT_NE(Where(key), "nowhere")
          << "seed " << seed << ", step " << step << ": " << key << Log();
    }
  }
  for (int round = 0; round < 3; ++round) {
    PumpAll();
    clock_ms += 300;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  for (auto& server : servers) Evict(*server);
  for (const std::string& key : kept) {
    EXPECT_TRUE(store->Has(key)) << "seed " << seed << ": " << key << Log();
  }
}

INSTANTIATE_TEST_SUITE_P(Seeds, L1MasterRandomTest, ::testing::Range(1u, 41u));

// Where a read finds a block (4.5): `dst` reads from `s1` and `s2`.
class L1MasterReadTest : public L1MasterTest {
 protected:
  void BringThree() {
    s1 = &Bring("s1");
    s2 = &Bring("s2");
    ServerOptions reader;
    reader.peers = {s1, s2};
    dst = &Bring("dst", reader);
  }
  FetchResult Probe(const std::vector<std::string>& keys) {
    FetchOptions options;
    options.probe_only = true;
    return dst->pools->Fetch("dst", keys, options);
  }
  // The first region of a slot, and what a block holds there.
  unsigned char* At(const std::string& pool, uint32_t slot) {
    return (*arenas)[handles[pool]].data() + size_t{slot} * 16;
  }
  static unsigned char Content(const std::string& key) {
    return static_cast<unsigned char>(1 + std::hash<std::string>{}(key) % 200);
  }
  // Publish `keys` with their content; held.
  std::vector<uint32_t> Hold(Server& server, const std::vector<std::string>& keys,
                             const std::string& in = "") {
    const std::string pool = in.empty() ? server.name : in;
    const auto slots = server.pools->Allocate(pool, static_cast<uint32_t>(keys.size())).slots;
    EXPECT_EQ(slots.size(), keys.size());
    for (size_t i = 0; i < slots.size(); ++i) {
      std::memset(At(pool, slots[i]), Content(keys[i]), 16);
      EXPECT_TRUE(server.pools->Apply(pool, {{OpKind::kPublish, slots[i], keys[i]}}).ok);
    }
    return slots;
  }
  // As an engine reads: into slots it holds. How many of `keys` came, from the
  // first on, each with its own content; the slots are given back.
  size_t Read(const std::vector<std::string>& keys, const std::string& pool = "dst") {
    FetchOptions into;
    into.dst_slots = dst->pools->Allocate(pool, static_cast<uint32_t>(keys.size())).slots;
    EXPECT_EQ(into.dst_slots.size(), keys.size());
    for (uint32_t slot : into.dst_slots) std::memset(At(pool, slot), 0, 16);
    const size_t came = dst->pools->Fetch(pool, keys, into).slots.size();
    for (size_t i = 0; i < keys.size(); ++i) {
      const unsigned char* at = At(pool, into.dst_slots[i]);
      const unsigned char want = i < came ? Content(keys[i]) : 0;
      EXPECT_TRUE(from_store || (at[0] == want && at[15] == want)) << keys[i] << ": " << int{at[0]};
    }
    for (uint32_t slot : into.dst_slots) {
      EXPECT_TRUE(dst->pools->Apply(pool, {{OpKind::kRelease, slot, ""}}).ok);
    }
    return came;
  }
  // Calls to a peer since the last time: {probes, reads}.
  std::pair<int, int> Calls(size_t peer) {
    return {dst->peers[peer]->probes.exchange(0), dst->peers[peer]->reads.exchange(0)};
  }
  int Locates() { return dst->master->locates.exchange(0); }
  using C = std::pair<int, int>;
  bool from_store = false;  // the test's store brings a content of its own
  Server* s1 = nullptr;
  Server* s2 = nullptr;
  Server* dst = nullptr;
};

TEST_F(L1MasterReadTest, AReadGoesToThePeerTheMasterNames) {
  BringThree();
  Hold(*s1, {"a0", "a1"});
  Hold(*s2, {"b0", "b1", "b2", "b3"});
  PumpAll();
  // The first read of a peer needs a probe of it: a read has to name who it is.
  EXPECT_EQ(Read({"b0", "b1", "b2"}), 3u);
  EXPECT_EQ(Calls(1), C(1, 1));
  EXPECT_EQ(Calls(0), C(0, 0));
  // From then on the read is all there is, after one question to the master.
  EXPECT_EQ(Read({"b0", "b1", "b2", "b3"}), 4u);
  EXPECT_EQ(Calls(1), C(0, 1));
  EXPECT_EQ(Locates(), 2);
  // What nobody holds asks no peer.
  EXPECT_EQ(Read({"nobody", "b0"}), 0u);
  EXPECT_EQ(Calls(0), C(0, 0));
  EXPECT_EQ(Calls(1), C(0, 0));
  EXPECT_EQ(Locates(), 1);
}

TEST_F(L1MasterReadTest, TheMasterAnswersAFetchThatOnlyProbes) {
  BringThree();
  Hold(*s1, {"k0", "k1"});
  Hold(*s2, {"k1", "k2", "k3"});
  PumpAll();
  EXPECT_EQ(Probe({"k0", "k1", "k2", "k3", "nobody"}).available, 4u);
  EXPECT_EQ(Probe({"nobody"}).available, 0u);
  EXPECT_EQ(Calls(0), C(0, 0));
  EXPECT_EQ(Calls(1), C(0, 0));
  EXPECT_EQ(Locates(), 2);
}

// Pools of 300 slots, "s1+" and so on, and as many keys.
class L1MasterLongReadTest : public L1MasterReadTest {
 protected:
  void SetUp() override {
    L1MasterReadTest::SetUp();
    BringThree();
    for (Server* server : {s1, s2, dst}) AttachWide(*server, server->name + "+");
    for (int i = 0; i < 300; ++i) keys.push_back("w" + std::to_string(i));
  }
  void AttachWide(Server& server, const std::string& pool) {
    Attach(server, pool, "g+", Layout{300, {{0, 16}, {4800, 4}}}, 6000);
  }
  std::vector<std::string> keys;
};

TEST_F(L1MasterLongReadTest, AReadOfManyBlocksAsksTheMasterOnce) {
  Hold(*s1, keys, "s1+");
  PumpAll();
  EXPECT_EQ(Read(keys, "dst+"), 300u);
  // 128 keys until s1 has said how many it takes, and the rest at once.
  EXPECT_EQ(Calls(0), C(1, 2));
  EXPECT_EQ(Read(keys, "dst+"), 300u);
  EXPECT_EQ(Calls(0), C(0, 1));
  EXPECT_EQ(Calls(1), C(0, 0));
  EXPECT_EQ(Locates(), 2);
}

TEST_F(L1MasterLongReadTest, ItGoesToThePeerThatHoldsMostOfIt) {
  Hold(*s1, {keys.begin(), keys.begin() + 200}, "s1+");
  Hold(*s2, keys, "s2+");
  PumpAll();
  EXPECT_EQ(Read(keys, "dst+"), 300u);
  Calls(0);
  Calls(1);
  // Not the first of two that hold the first 128.
  EXPECT_EQ(Read(keys, "dst+"), 300u);
  EXPECT_EQ(Calls(0), C(0, 0));
  EXPECT_EQ(Calls(1), C(0, 1));
}

// A server from before longer reads takes 128 keys at a time. When one has
// taken the place of a newer server, the first read of it finds that out.
TEST_F(L1MasterLongReadTest, AnOlderPeerIsAskedForLess) {
  Hold(*s1, keys, "s1+");
  PumpAll();
  EXPECT_EQ(Read(keys, "dst+"), 300u);
  Calls(0);
  Server& again = Bring("s1 again");
  AttachWide(again, "again+");
  Hold(again, keys, "again+");
  dst->peers[0]->owner = again.pools.get();
  dst->peers[0]->takes_less = true;
  EXPECT_EQ(Read(keys, "dst+"), 300u);
  EXPECT_EQ(Calls(0), C(1, 4));  // one refused, then three of 128 keys at most
  EXPECT_EQ(Read(keys, "dst+"), 300u);
  EXPECT_EQ(Calls(0), C(0, 3));
  dst->peers[0]->owner = s1->pools.get();
}

// One question is about 8,192 blocks at most: a longer prompt takes one more.
TEST_F(L1MasterReadTest, APromptLongerThanOneQuestionIsFoundToItsEnd) {
  BringThree();
  const Layout wide{9000, {{0, 16}, {144000, 4}}};
  for (Server* server : {s1, s2, dst}) Attach(*server, server->name + "+", "g+", wide, 180000);
  std::vector<std::string> keys;
  for (int i = 0; i < 9000; ++i) keys.push_back("w" + std::to_string(i));
  // The end of the first question is then in the middle of a window.
  Hold(*s1, {keys.begin(), keys.begin() + 1000}, "s1+");
  Hold(*s2, {keys.begin() + 1000, keys.end()}, "s2+");
  PumpAll();
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(dst->pools->Fetch("dst+", keys, probe).available, 9000u);
  EXPECT_EQ(Locates(), 2);
  EXPECT_EQ(Read(keys, "dst+"), 9000u);
  EXPECT_EQ(Locates(), 2);
  EXPECT_EQ(Calls(0).first, 1);  // to learn who it is
  EXPECT_EQ(Calls(1).first, 1);
}

// Nothing of the first answer counts once the second question has failed: the
// rest is read as without the master, and ends where that would.
TEST_F(L1MasterReadTest, WhenALaterQuestionFailsTheRestIsReadAsWithoutTheMaster) {
  ServerOptions off;
  off.master = false;  // the master does not answer for s1
  s1 = &Bring("s1", off);
  s2 = &Bring("s2");
  ServerOptions reader;
  reader.peers = {s1, s2};
  dst = &Bring("dst", reader);
  const Layout wide{8600, {{0, 16}, {137600, 4}}};
  for (Server* server : {s1, s2, dst}) Attach(*server, server->name + "+", "g+", wide, 172000);
  std::vector<std::string> keys;
  for (int i = 0; i < 8600; ++i) keys.push_back("w" + std::to_string(i));
  Hold(*s2, {keys.begin(), keys.begin() + 8300}, "s2+");
  PumpAll();
  dst->master->answers = 1;
  EXPECT_EQ(Read(keys, "dst+"), 8300u);
  EXPECT_EQ(Locates(), 2);
  // Both once at the start, until s2 is known, and once for the window after
  // the first 8,192 keys, which comes short.
  EXPECT_EQ(Calls(0).first, 2);
  EXPECT_EQ(Calls(1).first, 2);
}

TEST_F(L1MasterReadTest, WhatAPeerHasGainedSinceItLastCalledComesAlong) {
  BringThree();
  Hold(*s1, {"k0", "k1"});
  PumpAll();
  EXPECT_EQ(Read({"k0"}), 1u);
  // The master does not know of "k2" yet. The peer is asked for the whole
  // window, and answers with what it has.
  Hold(*s1, {"k2"});
  EXPECT_EQ(Read({"k0", "k1", "k2", "k3"}), 3u);
}

TEST_F(L1MasterReadTest, AReadGoesOnAtTheNextPeer) {
  BringThree();
  Hold(*s1, {"k0", "k1"});
  Hold(*s2, {"k2", "k3"});
  PumpAll();
  EXPECT_EQ(Read({"k0", "k1", "k2", "k3", "nobody"}), 4u);
  EXPECT_EQ(Locates(), 1);
  EXPECT_EQ(Read({"k0", "k1", "k2", "k3", "nobody"}), 4u);
  EXPECT_EQ(Calls(0), C(1, 2));
  EXPECT_EQ(Calls(1), C(1, 2));
}

TEST_F(L1MasterReadTest, ThePeerThatHoldsMoreOfItIsReadFrom) {
  BringThree();
  Hold(*s1, {"k0"});
  Hold(*s2, {"k0", "k1", "k2"});
  PumpAll();
  EXPECT_EQ(Read({"k2"}), 1u);  // who s2 is
  EXPECT_EQ(Read({"k0"}), 1u);  // and s1, the first of two that hold it
  Calls(0);
  Calls(1);
  EXPECT_EQ(Read({"k0", "k1", "k2"}), 3u);
  EXPECT_EQ(Calls(0), C(0, 0));
  EXPECT_EQ(Calls(1), C(0, 1));
}

// A Clear moves a group to a key space of its own, of which the master knows
// no other server: what the peers still have is found by asking them.
TEST_F(L1MasterReadTest, AfterAClearEveryPeerIsProbedAsBefore) {
  BringThree();
  Hold(*s2, {"k0"});
  PumpAll();
  ASSERT_TRUE(dst->pools->Clear("dst").ok);
  PumpAll();
  Locates();
  EXPECT_EQ(Read({"k0"}), 1u);
  EXPECT_EQ(Locates(), 0);
  EXPECT_EQ(Calls(0), C(1, 0));
  EXPECT_EQ(Calls(1), C(1, 1));
}

TEST_F(L1MasterReadTest, ACopyThatHasGoneSinceIsLookedForElsewhere) {
  BringThree();
  const auto held = Hold(*s1, {"k0"});
  Hold(*s2, {"k0"});
  PumpAll();
  EXPECT_EQ(Read({"k0"}), 1u);
  EXPECT_EQ(Calls(0), C(1, 1));
  Calls(1);
  // s1's copy goes, and the master does not know yet: the read there grants
  // nothing, and s2 has the block.
  Release(*s1, held);
  EvictAll(*s1);
  EXPECT_EQ(Read({"k0"}), 1u);
  EXPECT_EQ(Calls(0), C(0, 1));
  EXPECT_EQ(Calls(1).second, 1);
}

TEST_F(L1MasterReadTest, ACopyThatHasGoneEverywhereIsReadFromTheStore) {
  BringThree();
  const auto held = Hold(*s2, {"gone"});
  PumpAll();
  EXPECT_EQ(Read({"gone"}), 1u);
  Release(*s2, held);
  EvictAll(*s2);
  ASSERT_TRUE(store->Has("gone"));
  from_store = true;
  EXPECT_EQ(Read({"gone"}), 1u);
}

TEST_F(L1MasterReadTest, APeerWhoseReadEpochHasEndedIsProbedAndRead) {
  BringThree();
  Hold(*s1, {"k0", "k1"});
  PumpAll();
  clock_ms += 50000;
  EXPECT_EQ(Read({"k0"}), 1u);
  EXPECT_EQ(Calls(0), C(1, 1));
  // An epoch is 60 s long, and s1's began before dst heard of it: the read is
  // refused, and goes through after a probe.
  clock_ms += 11000;
  EXPECT_EQ(Read({"k0", "k1"}), 2u);
  EXPECT_EQ(Calls(0), C(1, 2));
  // What dst knows is over by its own account: probed first.
  clock_ms += 61000;
  EXPECT_EQ(Read({"k0", "k1"}), 2u);
  EXPECT_EQ(Calls(0), C(1, 1));
}

TEST_F(L1MasterReadTest, APeerThatHasRestartedIsProbedAndRead) {
  BringThree();
  Hold(*s1, {"k0"});
  PumpAll();
  EXPECT_EQ(Read({"k0"}), 1u);
  Calls(0);
  // Another process under s1's address, which holds the block as well.
  Server& again = Bring("s1 again");
  Hold(again, {"k0"});
  dst->peers[0]->owner = again.pools.get();
  EXPECT_EQ(Read({"k0"}), 1u);
  EXPECT_EQ(Calls(0), C(1, 2));
  dst->peers[0]->owner = s1->pools.get();
}

TEST_F(L1MasterReadTest, APeerThatDoesNotAnswerIsProbedBeforeItIsReadFromAgain) {
  BringThree();
  Hold(*s1, {"k0"});
  PumpAll();
  EXPECT_EQ(Read({"k0"}), 1u);
  Calls(0);
  // Gone, and the master has not missed it yet. One read finds out; every
  // read that is not answered may have to be released later.
  dst->peers[0]->down = true;
  EXPECT_EQ(Read({"k0"}), 0u);
  EXPECT_EQ(Calls(0).second, 1);
  EXPECT_EQ(Read({"k0"}), 0u);
  EXPECT_EQ(Read({"k0"}), 0u);
  EXPECT_EQ(Calls(0), C(2, 0));
  dst->peers[0]->down = false;
  EXPECT_EQ(Read({"k0"}), 1u);
  EXPECT_EQ(Calls(0), C(1, 1));
}

// The master names a server until its session has run out. The read that finds
// it gone goes on at another holder, as it would after a probe.
TEST_F(L1MasterReadTest, WhatAPeerThatIsGoneHeldIsReadFromAnotherHolder) {
  BringThree();
  Hold(*s1, {"k0", "k1"});
  Hold(*s2, {"k0", "k1"});
  PumpAll();
  EXPECT_EQ(Read({"k0"}), 1u);  // from s1, the first of the two
  EXPECT_EQ(Calls(0), C(1, 1));
  dst->peers[0]->down = true;
  EXPECT_EQ(Read({"k0", "k1"}), 2u);
  EXPECT_EQ(Calls(0), C(0, 1));
  EXPECT_EQ(Calls(1), C(1, 1));
  // From then on it is probed first, and not read from.
  EXPECT_EQ(Read({"k0", "k1"}), 2u);
  EXPECT_EQ(Calls(0).second, 0);
}

TEST_F(L1MasterReadTest, WithoutAnAnswerEveryPeerIsProbedAsBefore) {
  BringThree();
  Hold(*s2, {"b0"});
  PumpAll();
  dst->master->down = true;
  EXPECT_EQ(Probe({"b0"}).available, 1u);
  EXPECT_EQ(Calls(0), C(1, 0));  // asked first, as listed
  EXPECT_EQ(Calls(1), C(1, 0));
  // Nor is the master asked before this server has a session with it.
  dst->master->down = false;
  dst->pools->MasterLost();
  Locates();
  EXPECT_EQ(Probe({"b0"}).available, 1u);
  EXPECT_EQ(Locates(), 0);
  EXPECT_EQ(Calls(0), C(1, 0));
  EXPECT_EQ(Read({"b0"}), 1u);
}

TEST_F(L1MasterReadTest, APeerTheMasterDoesNotAnswerForIsProbedAsBefore) {
  // s1 runs without the master (an older server, or the switch off there):
  // the master cannot say what it holds.
  ServerOptions off;
  off.master = false;
  s1 = &Bring("s1", off);
  s2 = &Bring("s2");
  ServerOptions reader;
  reader.peers = {s1, s2};
  dst = &Bring("dst", reader);
  Hold(*s1, {"a", "c"});
  Hold(*s2, {"b"});
  PumpAll();
  // A key s1 holds is still found there; the master answers for s2.
  EXPECT_EQ(Probe({"a"}).available, 1u);
  EXPECT_EQ(Calls(0), C(1, 0));
  EXPECT_EQ(Calls(1), C(0, 0));
  // A key s2 holds needs no probe, one nobody holds that of s1.
  EXPECT_EQ(Probe({"b"}).available, 1u);
  EXPECT_EQ(Calls(0), C(0, 0));
  EXPECT_EQ(Probe({"nobody"}).available, 0u);
  EXPECT_EQ(Calls(0), C(1, 0));
  EXPECT_EQ(Calls(1), C(0, 0));
  // And a read goes from one to the other, whichever comes first.
  EXPECT_EQ(Probe({"b", "c", "nobody"}).available, 2u);
  EXPECT_EQ(Read({"b", "c", "nobody"}), 2u);
  EXPECT_EQ(Read({"a", "b", "nobody"}), 2u);
}

TEST_F(L1MasterReadTest, WithOnePeerTheMasterIsAskedAsWell) {
  s1 = &Bring("s1");
  ServerOptions reader;
  reader.peers = {s1};
  dst = &Bring("dst", reader);
  Hold(*s1, {"a"});
  PumpAll();
  EXPECT_EQ(Read({"a"}), 1u);
  Calls(0);
  Locates();
  EXPECT_EQ(Read({"a"}), 1u);
  EXPECT_EQ(Read({"nobody"}), 0u);
  EXPECT_EQ(Locates(), 2);
  EXPECT_EQ(Calls(0), C(0, 1));
}

}  // namespace
}  // namespace mori::umbp::l1
