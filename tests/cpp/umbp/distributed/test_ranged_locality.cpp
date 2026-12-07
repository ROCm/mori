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

// What each ranged_locality mode leaves on the reading node after a remote
// ranged read, for both read shapes: a read whose ranges tile the object in
// order (vLLM's), and one that takes part of it (sglang's layer-wise reader).
//
// Its own binary rather than more cases in test_pool_client_ranges: every case
// here stands up extra RDMA clients, and that suite already opens about as many
// RDMA device contexts as one process is given on some NICs.

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "mori/application/utils/cpu_affinity.hpp"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_client.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/pool_client.h"

namespace mori::umbp {
namespace {

constexpr size_t kPageSize = 4096;
constexpr size_t kObjectSize = 2 * kPageSize;
constexpr size_t kReaderCapacity = 16 * kPageSize;
constexpr size_t kTargetCapacity = 256 * kPageSize;
constexpr size_t kScratchSize = kObjectSize;
constexpr size_t kPart = 512;
constexpr size_t kPartOffset = 1024;

std::vector<char> MakeObject(unsigned seed) {
  std::vector<char> object(kObjectSize);
  for (size_t i = 0; i < object.size(); ++i) {
    object[i] = static_cast<char>((i * (2 * seed + 1) + seed) & 0xff);
  }
  return object;
}

class RangedLocalityTest : public ::testing::Test {
 protected:
  // A client and the arenas it was handed; the arenas must outlive it.
  struct Node {
    std::vector<char> get_scratch = std::vector<char>(kScratchSize);
    std::vector<char> put_scratch = std::vector<char>(kScratchSize);
    std::unique_ptr<PoolClient> client;
  };

  void SetUp() override {
    MasterServerConfig master_cfg;
    master_cfg.listen_address = "0.0.0.0:0";
    master_cfg.registry_config.heartbeat_ttl = std::chrono::seconds(4);
    master_ = std::make_unique<MasterServer>(std::move(master_cfg));
    master_thread_ = std::thread([this] { master_->Run(); });
    for (int i = 0; i < 100 && master_->GetBoundPort() == 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_NE(master_->GetBoundPort(), 0);
    master_address_ = "localhost:" + std::to_string(master_->GetBoundPort());
    target_ = MakeNode("locality-target", kTargetCapacity, RangedLocality::kFull);
  }

  void TearDown() override {
    for (auto& node : nodes_) {
      if (node->client) node->client->Shutdown();
      node->client.reset();
    }
    if (master_) master_->Shutdown();
    if (master_thread_.joinable()) master_thread_.join();
    master_.reset();
  }

  // Owned by the fixture, so every client outlives the case that made it.
  // With `numa_nodes`, the medium is one buffer of `capacity` on each.
  PoolClient* MakeNode(const std::string& node_id, size_t capacity, RangedLocality locality,
                       bool locality_prefetch = true, bool single_flight = true,
                       uint32_t single_flight_wait_ms = 30000, double evict_high = 0.95,
                       double evict_low = 0.9, const std::vector<int>& numa_nodes = {}) {
    nodes_.push_back(std::make_unique<Node>());
    Node* node = nodes_.back().get();
    PoolClientConfig cfg;
    cfg.master_config.node_id = node_id;
    cfg.master_config.node_address = "127.0.0.1";
    cfg.master_config.master_address = master_address_;
    cfg.io_engine.host = "0.0.0.0";
    cfg.io_engine.port = 0;
    cfg.auto_peer_service_port = true;
    cfg.dram_page_size = kPageSize;
    cfg.staging_buffer_size = 1024;
    cfg.dram.buffer_sizes = {capacity};
    if (!numa_nodes.empty()) {
      cfg.dram.buffer_sizes.assign(numa_nodes.size(), capacity);
      cfg.dram.numa_nodes = numa_nodes;
    }
    cfg.ranged_get_scratch = {{node->get_scratch.data(), node->get_scratch.size()}};
    cfg.ranged_put_scratch = {{node->put_scratch.data(), node->put_scratch.size()}};
    cfg.cache_remote_fetches = false;
    cfg.ranged_locality = locality;
    cfg.ranged_locality_prefetch = locality_prefetch;
    cfg.remote_single_flight = single_flight;
    cfg.remote_single_flight_wait_ms = single_flight_wait_ms;
    cfg.local_evict_high_watermark = evict_high;
    cfg.local_evict_low_watermark = evict_low;
    node->client = std::make_unique<PoolClient>(std::move(cfg));
    EXPECT_TRUE(node->client->Init());
    EXPECT_TRUE(node->client->RegisterMemory(node->get_scratch.data(), node->get_scratch.size()));
    EXPECT_TRUE(node->client->RegisterMemory(node->put_scratch.data(), node->put_scratch.size()));
    return node->client.get();
  }

  PoolClient* MakeReader(const std::string& node_id, RangedLocality locality,
                         bool locality_prefetch = true, bool single_flight = true,
                         uint32_t single_flight_wait_ms = 30000) {
    return MakeNode(node_id, kReaderCapacity, locality, locality_prefetch, single_flight,
                    single_flight_wait_ms);
  }

  // Writes the target's medium directly, so the only copy is on the target.
  void PutOnTarget(const std::string& key, const std::vector<char>& object) {
    PutOn(target_, key, object);
  }

  // An object `node` holds for itself, written straight into its medium.
  void PutOn(PoolClient* node, const std::string& key, const std::vector<char>& object) {
    auto* backend = node->Backends().Get(TierType::DRAM);
    ASSERT_NE(backend, nullptr);
    auto allocated = backend->BatchAllocate({AllocateRequest{key, object.size()}}).front();
    ASSERT_EQ(allocated.outcome, AllocateOutcome::kSuccessAllocated);
    size_t copied = 0;
    for (const auto& page : allocated.pages) {
      TransferRef buf = backend->BufferRef(page.buffer_index);
      ASSERT_TRUE(buf.HasHostPtr());
      const size_t bytes = std::min(kPageSize, object.size() - copied);
      const size_t offset = static_cast<size_t>(page.page_index) * kPageSize;
      std::memcpy(static_cast<char*>(buf.host_ptr) + offset, object.data() + copied, bytes);
      copied += bytes;
    }
    ASSERT_TRUE(backend->BatchCommit({CommitRequest{allocated.slot_id, key}}).front().success);
  }

  // Publishes the target's keys and waits until `reader` can route to them.
  void Publish(PoolClient* reader, const std::vector<std::string>& keys) {
    target_->Master().FlushHeartbeat();
    reader->Master().FlushHeartbeat();
    for (const auto& key : keys) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!reader->Exists(key) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
      }
      ASSERT_TRUE(reader->Exists(key)) << key;
    }
  }

  static uint64_t AvailableBytes(PoolClient* client) {
    return client->Backends().Get(client->Medium())->Capacity().available_bytes;
  }

  // Reads every key whole, in one call.
  static std::vector<bool> ReadWhole(PoolClient* client, const std::vector<std::string>& keys,
                                     std::vector<std::vector<char>>* out) {
    out->assign(keys.size(), std::vector<char>(kObjectSize, 0));
    std::vector<std::vector<void*>> ptrs;
    std::vector<std::vector<size_t>> sizes, offsets;
    for (auto& buffer : *out) {
      ptrs.push_back({buffer.data()});
      sizes.push_back({kObjectSize});
      offsets.push_back({0});
    }
    return client->BatchGetRanges(keys, ptrs, sizes, offsets);
  }

  static bool LocallyResident(PoolClient* client, const std::string& key) {
    auto* backend = client->Backends().Get(client->Medium());
    return backend != nullptr &&
           backend->BatchResolve({key}, /*include_descs=*/false).front().found;
  }

  static bool WaitLocallyResident(PoolClient* client, const std::string& key,
                                  std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      if (LocallyResident(client, key)) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return LocallyResident(client, key);
  }

  // One ranged read of `key` into `out`: the whole object, or kPart bytes at
  // kPartOffset.
  static bool Read(PoolClient* client, const std::string& key, bool whole, std::vector<char>* out) {
    out->assign(kObjectSize, 0);
    std::vector<std::vector<void*>> ptrs = {{out->data()}};
    std::vector<std::vector<size_t>> sizes = {{whole ? kObjectSize : kPart}};
    std::vector<std::vector<size_t>> offsets = {{whole ? 0 : kPartOffset}};
    const std::vector<bool> got = client->BatchGetRanges({key}, ptrs, sizes, offsets);
    return got.size() == 1 && got[0];
  }

  std::unique_ptr<MasterServer> master_;
  std::thread master_thread_;
  std::string master_address_;
  std::vector<std::unique_ptr<Node>> nodes_;
  PoolClient* target_ = nullptr;
};

// What each mode keeps: a copy is free when the read already brought the whole
// object, and costs a second fetch when it took only part.  The deprecated
// prefetch switch lowers full to free_only and nothing else.
TEST_F(RangedLocalityTest, EachModeKeepsWhatItPaysFor) {
  struct Case {
    const char* name;
    RangedLocality locality;
    bool locality_prefetch;
    bool keeps_whole;
    bool keeps_part;
  };
  const Case cases[] = {
      {"off", RangedLocality::kOff, true, false, false},
      {"free_only", RangedLocality::kFreeOnly, true, true, false},
      {"full", RangedLocality::kFull, true, true, true},
      {"full_prefetch_off", RangedLocality::kFull, false, true, false},
  };
  unsigned seed = 1;
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    auto reader = MakeReader(std::string("locality-") + c.name, c.locality, c.locality_prefetch);
    const std::string whole_key = std::string(c.name) + "-whole";
    const std::string part_key = std::string(c.name) + "-part";
    const std::vector<char> object = MakeObject(seed++);
    PutOnTarget(whole_key, object);
    PutOnTarget(part_key, object);
    Publish(reader, {whole_key, part_key});

    std::vector<char> out;
    ASSERT_TRUE(Read(reader, whole_key, /*whole=*/true, &out));
    EXPECT_EQ(std::memcmp(out.data(), object.data(), kObjectSize), 0);
    ASSERT_TRUE(Read(reader, part_key, /*whole=*/false, &out));
    EXPECT_EQ(std::memcmp(out.data(), object.data() + kPartOffset, kPart), 0);

    // A whole read's copy is committed before the call returns; a partial
    // read's arrives later, from the background pull, if at all.
    EXPECT_EQ(LocallyResident(reader, whole_key), c.keeps_whole);
    EXPECT_EQ(WaitLocallyResident(reader, part_key, std::chrono::milliseconds(750)), c.keeps_part);
    const RangedReadActivity stats = reader->RangedReadStats();
    EXPECT_EQ(stats.remote_whole, 1u);
    EXPECT_EQ(stats.remote_partial, 1u);
    EXPECT_EQ(stats.copied_from_slot + stats.copied_from_arena, c.keeps_whole ? 1u : 0u);
    EXPECT_EQ(stats.prefetch_queued, c.keeps_part ? 1u : 0u);
  }
}

// off keeps no copy of either shape, and every byte still arrives, including
// when several readers want the same key at once.
TEST_F(RangedLocalityTest, OffKeepsNoCopyUnderConcurrentReaders) {
  auto reader = MakeReader("locality-off-concurrent", RangedLocality::kOff);
  const std::string key = "off-concurrent";
  const std::vector<char> object = MakeObject(11);
  PutOnTarget(key, object);
  Publish(reader, {key});

  for (size_t length : {kObjectSize / 2, kObjectSize}) {
    std::atomic<size_t> ready{0}, bad{0};
    std::vector<std::thread> threads;
    for (size_t r = 0; r < 8; ++r) {
      threads.emplace_back([&] {
        std::vector<char> out(kObjectSize, 0x55);
        ready.fetch_add(1);
        while (ready.load() < 8) std::this_thread::yield();
        for (int repeat = 0; repeat < 2; ++repeat) {
          const auto got = reader->BatchGetRanges({key}, {{out.data()}}, {{length}}, {{0}});
          if (got != std::vector<bool>{true} ||
              std::memcmp(out.data(), object.data(), length) != 0 ||
              !std::all_of(out.begin() + length, out.end(), [](char c) { return c == 0x55; })) {
            bad.fetch_add(1);
          }
        }
      });
    }
    for (auto& thread : threads) thread.join();
    EXPECT_EQ(bad.load(), 0u) << "length=" << length;
    EXPECT_FALSE(WaitLocallyResident(reader, key, std::chrono::milliseconds(500)))
        << "length=" << length;
  }
  const RangedReadActivity stats = reader->RangedReadStats();
  EXPECT_EQ(stats.copied_from_slot + stats.copied_from_arena, 0u);
  EXPECT_EQ(stats.prefetch_queued, 0u);
}

// Under off the second reader of a key copies from the first one's slot
// instead of pulling it again, and the slot is gone afterwards: never
// committed, so never resident, and released, so its pages are free again.
TEST_F(RangedLocalityTest, OffSharesOnePullWithinACall) {
  PoolClient* reader = MakeReader("locality-off-twice", RangedLocality::kOff);
  const std::string key = "off-twice";
  const std::vector<char> object = MakeObject(21);
  PutOnTarget(key, object);
  Publish(reader, {key});
  const uint64_t available = AvailableBytes(reader);

  std::vector<std::vector<char>> out;
  const std::vector<bool> got = ReadWhole(reader, {key, key}, &out);
  ASSERT_EQ(got, (std::vector<bool>{true, true}));
  EXPECT_EQ(out[0], object);
  EXPECT_EQ(out[1], object);

  const SingleFlightActivity sf = reader->RemoteSingleFlightStats();
  EXPECT_EQ(sf.lead, 1u);
  EXPECT_EQ(sf.joined, 1u);
  EXPECT_EQ(sf.served_shared, 1u);
  EXPECT_EQ(sf.served_local, 0u);
  EXPECT_EQ(sf.refetched, 0u);
  EXPECT_EQ(reader->RangedReadStats().remote_whole, 1u) << "one pull for both entries";
  EXPECT_FALSE(LocallyResident(reader, key));
  EXPECT_EQ(AvailableBytes(reader), available) << "the shared slot was not released";
}

// The TP shape: several ranks read the same keys at once.  Each read either
// led a pull or copied from one; none pulled a key it had waited for, and no
// copy outlived the readers.
TEST_F(RangedLocalityTest, OffSharesPullsAcrossConcurrentReaders) {
  constexpr size_t kKeys = 4;
  constexpr size_t kReaders = 8;
  PoolClient* reader = MakeReader("locality-off-tp", RangedLocality::kOff);
  std::vector<std::string> keys;
  std::vector<std::vector<char>> objects;
  for (size_t k = 0; k < kKeys; ++k) {
    keys.push_back("off-tp-" + std::to_string(k));
    objects.push_back(MakeObject(30 + static_cast<unsigned>(k)));
    PutOnTarget(keys.back(), objects.back());
  }
  Publish(reader, keys);
  const uint64_t available = AvailableBytes(reader);

  std::atomic<size_t> ready{0}, bad{0};
  std::vector<std::thread> threads;
  for (size_t r = 0; r < kReaders; ++r) {
    threads.emplace_back([&] {
      std::vector<std::vector<char>> out;
      ready.fetch_add(1);
      while (ready.load() < kReaders) std::this_thread::yield();
      const std::vector<bool> got = ReadWhole(reader, keys, &out);
      for (size_t k = 0; k < kKeys; ++k) {
        if (!got[k] || out[k] != objects[k]) bad.fetch_add(1);
      }
    });
  }
  for (auto& thread : threads) thread.join();

  EXPECT_EQ(bad.load(), 0u);
  const SingleFlightActivity sf = reader->RemoteSingleFlightStats();
  EXPECT_EQ(sf.lead + sf.joined, kKeys * kReaders) << "every read either led or joined";
  EXPECT_EQ(sf.served_shared, sf.joined);
  EXPECT_EQ(sf.refetched, 0u);
  EXPECT_EQ(sf.timed_out, 0u);
  EXPECT_GT(sf.joined, 0u) << "eight readers released together never overlapped";
  EXPECT_EQ(reader->RangedReadStats().remote_whole, sf.lead) << "one pull per lead";
  for (const auto& key : keys) EXPECT_FALSE(LocallyResident(reader, key));
  EXPECT_EQ(AvailableBytes(reader), available);
}

// A follower that stops waiting reads the key itself, and the slot it gave up
// on is still released once the leader is done with it.
TEST_F(RangedLocalityTest, OffFollowerThatStopsWaitingStillGetsItsBytes) {
  PoolClient* reader = MakeReader("locality-off-impatient", RangedLocality::kOff,
                                  /*locality_prefetch=*/true, /*single_flight=*/true,
                                  /*single_flight_wait_ms=*/0);
  std::vector<std::string> keys;
  std::vector<std::vector<char>> objects;
  for (size_t k = 0; k < 4; ++k) {
    keys.push_back("off-impatient-" + std::to_string(k));
    objects.push_back(MakeObject(40 + static_cast<unsigned>(k)));
    PutOnTarget(keys.back(), objects.back());
  }
  Publish(reader, keys);
  const uint64_t available = AvailableBytes(reader);

  std::atomic<size_t> ready{0}, bad{0};
  std::vector<std::thread> threads;
  for (size_t r = 0; r < 8; ++r) {
    threads.emplace_back([&] {
      std::vector<std::vector<char>> out;
      ready.fetch_add(1);
      while (ready.load() < 8) std::this_thread::yield();
      const std::vector<bool> got = ReadWhole(reader, keys, &out);
      for (size_t k = 0; k < keys.size(); ++k) {
        if (!got[k] || out[k] != objects[k]) bad.fetch_add(1);
      }
    });
  }
  for (auto& thread : threads) thread.join();

  EXPECT_EQ(bad.load(), 0u);
  const SingleFlightActivity sf = reader->RemoteSingleFlightStats();
  EXPECT_EQ(sf.served_shared + sf.served_local + sf.refetched, sf.joined + sf.already_local);
  for (const auto& key : keys) EXPECT_FALSE(LocallyResident(reader, key));
  EXPECT_EQ(AvailableBytes(reader), available);
}

// Under off a leader's slot is held only while its joiners copy from it, and
// only if the medium has room for it under its eviction watermark: without the
// room the readers are served from the arena, each getting its bytes, and the
// node evicts nothing for a slot it would release right after.
TEST_F(RangedLocalityTest, OffTakesNoSlotWithoutRoom) {
  PoolClient* reader =
      MakeNode("locality-off-full", kReaderCapacity, RangedLocality::kOff,
               /*locality_prefetch=*/true, /*single_flight=*/true,
               /*single_flight_wait_ms=*/30000, /*evict_high=*/0.6, /*evict_low=*/0.5);
  // Four of its own fill half of 16 pages; a two-page slot would make 62.5%.
  std::vector<std::string> own;
  for (unsigned k = 0; k < 4; ++k) {
    own.push_back("off-full-own-" + std::to_string(k));
    PutOn(reader, own.back(), MakeObject(90 + k));
  }
  const std::string key = "off-full-remote";
  const auto object = MakeObject(99);
  PutOnTarget(key, object);
  Publish(reader, {key});

  constexpr int kReaders = 4;
  std::atomic<int> ready{0}, bad{0};
  std::vector<std::thread> readers;
  for (int r = 0; r < kReaders; ++r) {
    readers.emplace_back([&] {
      std::vector<char> mine;
      ready.fetch_add(1);
      while (ready.load() < kReaders) std::this_thread::yield();
      if (!Read(reader, key, /*whole=*/true, &mine) || mine != object) bad.fetch_add(1);
    });
  }
  for (auto& thread : readers) thread.join();
  EXPECT_EQ(bad.load(), 0);
  auto* medium = reader->Backends().Get(reader->Medium());
  EXPECT_FALSE(medium->BatchContains({key}).front());
  for (bool kept : medium->BatchContains(own)) EXPECT_TRUE(kept);
}

// A whole read's slot is on the caller's NUMA node, as the arena is: read into
// the last GPU, the copy is in that GPU's node's buffer, though the other
// node's is as empty.
TEST_F(RangedLocalityTest, SlotIsOnTheCallersNumaNode) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) GTEST_SKIP() << "no GPU";
  int first_node = -1;
  int last_node = -1;
  mori::application::detail::GpuLocalCpuList(0, first_node);
  mori::application::detail::GpuLocalCpuList(devices - 1, last_node);
  if (first_node < 0 || last_node < 0 || first_node == last_node) {
    GTEST_SKIP() << "needs GPUs on two NUMA nodes";
  }
  PoolClient* reader = MakeNode("locality-numa", kReaderCapacity, RangedLocality::kFreeOnly,
                                /*locality_prefetch=*/true, /*single_flight=*/true,
                                /*single_flight_wait_ms=*/30000, /*evict_high=*/0.95,
                                /*evict_low=*/0.9, {first_node, last_node});
  const std::string key = "locality-numa-remote";
  const auto object = MakeObject(61);
  PutOnTarget(key, object);
  Publish(reader, {key});

  int previous = 0;
  ASSERT_EQ(hipGetDevice(&previous), hipSuccess);
  ASSERT_EQ(hipSetDevice(devices - 1), hipSuccess);
  void* gpu = nullptr;
  const hipError_t malloc_rc = hipMalloc(&gpu, kObjectSize);
  ASSERT_EQ(hipSetDevice(previous), hipSuccess);
  ASSERT_EQ(malloc_rc, hipSuccess);
  struct Release {
    void* ptr;
    ~Release() { (void)hipFree(ptr); }
  } release{gpu};

  ASSERT_EQ(reader->BatchGetRanges({key}, {{gpu}}, {{kObjectSize}}, {{0}}),
            std::vector<bool>({true}));
  std::vector<char> actual(kObjectSize);
  ASSERT_EQ(hipMemcpy(actual.data(), gpu, kObjectSize, hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(actual, object);
  const auto resolved =
      reader->Backends().Get(reader->Medium())->BatchResolve({key}, false).front();
  ASSERT_TRUE(resolved.found);
  for (const auto& page : resolved.pages) EXPECT_EQ(page.buffer_index, 1u);
}

}  // namespace
}  // namespace mori::umbp
