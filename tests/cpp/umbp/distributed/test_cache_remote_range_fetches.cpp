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

// What each cache_remote_range_fetches mode leaves on the reading node after a remote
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

class CacheRemoteRangeFetchesTest : public ::testing::Test {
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
    target_ = MakeNode("mode-target", kTargetCapacity, CacheRemoteRangeFetches::kWholeAndPartial);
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
  PoolClient* MakeNode(const std::string& node_id, size_t capacity, CacheRemoteRangeFetches mode,
                       bool locality_prefetch = true, bool single_flight = true,
                       const std::vector<int>& numa_nodes = {}) {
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
    cfg.cache_remote_range_fetches = mode;
    cfg.ranged_locality_prefetch = locality_prefetch;
    cfg.remote_single_flight = single_flight;
    node->client = std::make_unique<PoolClient>(std::move(cfg));
    EXPECT_TRUE(node->client->Init());
    EXPECT_TRUE(node->client->RegisterMemory(node->get_scratch.data(), node->get_scratch.size()));
    EXPECT_TRUE(node->client->RegisterMemory(node->put_scratch.data(), node->put_scratch.size()));
    return node->client.get();
  }

  PoolClient* MakeReader(const std::string& node_id, CacheRemoteRangeFetches mode,
                         bool locality_prefetch = true, bool single_flight = true) {
    return MakeNode(node_id, kReaderCapacity, mode, locality_prefetch, single_flight);
  }

  // Writes the target's medium directly, so the only copy is on the target.
  void PutOnTarget(const std::string& key, const std::vector<char>& object) {
    auto* backend = target_->Backends().Get(TierType::DRAM);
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

// What each mode keeps: a copy of a whole read costs no second fetch, one of a
// partial read does.  The deprecated prefetch switch lowers whole_and_partial
// to whole_only and nothing else.
TEST_F(CacheRemoteRangeFetchesTest, EachModeKeepsWhatItPaysFor) {
  struct Case {
    const char* name;
    CacheRemoteRangeFetches mode;
    bool locality_prefetch;
    bool keeps_whole;
    bool keeps_part;
  };
  const Case cases[] = {
      {"none", CacheRemoteRangeFetches::kNone, true, false, false},
      {"whole_only", CacheRemoteRangeFetches::kWholeOnly, true, true, false},
      {"whole_and_partial", CacheRemoteRangeFetches::kWholeAndPartial, true, true, true},
      {"whole_and_partial_prefetch_off", CacheRemoteRangeFetches::kWholeAndPartial, false, true,
       false},
  };
  unsigned seed = 1;
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    auto reader = MakeReader(std::string("mode-") + c.name, c.mode, c.locality_prefetch);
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

// none keeps no copy of either shape, and every byte still arrives, including
// when several readers want the same key at once.
TEST_F(CacheRemoteRangeFetchesTest, NoneKeepsNoCopyUnderConcurrentReaders) {
  auto reader = MakeReader("mode-none-concurrent", CacheRemoteRangeFetches::kNone);
  const std::string key = "none-concurrent";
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

// A whole read's slot is on the caller's NUMA node, as the arena is: read into
// the last GPU, the copy is in that GPU's node's buffer, though the other
// node's is as empty.
TEST_F(CacheRemoteRangeFetchesTest, SlotIsOnTheCallersNumaNode) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) GTEST_SKIP() << "no GPU";
  int first_node = -1;
  int last_node = -1;
  mori::application::detail::GpuLocalCpuList(0, first_node);
  mori::application::detail::GpuLocalCpuList(devices - 1, last_node);
  if (first_node < 0 || last_node < 0 || first_node == last_node) {
    GTEST_SKIP() << "needs GPUs on two NUMA nodes";
  }
  PoolClient* reader =
      MakeNode("mode-numa", kReaderCapacity, CacheRemoteRangeFetches::kWholeOnly,
               /*locality_prefetch=*/true, /*single_flight=*/true, {first_node, last_node});
  const std::string key = "mode-numa-remote";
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
