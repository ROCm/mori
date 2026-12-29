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

// The read stage without a GPU: its windows on their own, and whole ranged
// reads between two PoolClients of this process. Master, routing, the peer RPC
// and the owner's PushToReader are the real ones; "GPU memory" is host memory
// registered as such, and the copies are memcpy, so every byte is checked.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <msgpack.hpp>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "umbp/distributed/config.h"
#include "umbp/distributed/fabric_read_stage.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/pool_client.h"
#include "umbp/distributed/pool_platform.h"
#include "umbp/distributed/transfer/plan_builder.h"

namespace mori::umbp {
namespace {

using namespace std::chrono_literals;
using mori::io::MemoryLocationType;

// ---------------------------------------------------------------------------
//  Windows
// ---------------------------------------------------------------------------

struct StageMemory {
  explicit StageMemory(FabricReadStage::Options options, int gpus = 1) {
    for (int gpu = 0; gpu < gpus; ++gpu) {
      memory.emplace_back(options.bytes_per_device);
      FabricReadStage::DeviceBuffer buffer;
      buffer.device = gpu;
      buffer.base = memory.back().data();
      buffer.ref = TransferRef::HostBytes(buffer.base, options.bytes_per_device,
                                          MemoryLocationType::GPU, gpu);
      buffer.ref.mem.engineKey = "reader";
      buffer.ref.mem.id = 7;
      buffer.ref.mem.deviceId = gpu;
      buffer.ref.mem.size = options.bytes_per_device;
      buffers.push_back(buffer);
    }
    stage = std::make_unique<FabricReadStage>(options, buffers, gpus);
  }
  std::vector<std::vector<char>> memory;
  std::vector<FabricReadStage::DeviceBuffer> buffers;
  std::unique_ptr<FabricReadStage> stage;
};

mori::io::MemoryDesc Unpack(const std::string& packed) {
  return msgpack::unpack(packed.data(), packed.size()).get().as<mori::io::MemoryDesc>();
}

TEST(FabricReadStageWindows, AreDisjointAndComeBack) {
  StageMemory m({/*bytes_per_device=*/64 << 10, /*windows=*/4, /*pushers=*/1});
  EXPECT_EQ(m.stage->WindowBytes(), 16u << 10);
  EXPECT_TRUE(m.stage->Serves(0));
  EXPECT_FALSE(m.stage->Serves(1));
  EXPECT_FALSE(m.stage->Acquire(1));  // no buffer there: no wait
  for (int round = 0; round < 3; ++round) {
    std::vector<FabricReadStage::Lease> leases;
    std::set<uint64_t> offsets;
    for (int i = 0; i < 4; ++i) {
      leases.push_back(m.stage->Acquire(0));
      ASSERT_TRUE(leases.back());
      const auto& window = leases.back().window();
      EXPECT_EQ(window.base, m.memory[0].data() + window.offset);
      EXPECT_EQ(window.offset % (16 << 10), 0u);
      EXPECT_LE(window.offset + window.bytes, m.memory[0].size());
      offsets.insert(window.offset);
    }
    EXPECT_EQ(offsets.size(), 4u);
    EXPECT_TRUE(m.stage->AnyOut());
  }
  EXPECT_FALSE(m.stage->AnyOut());
  EXPECT_EQ(m.stage->GetStats().retired, 0u);
}

TEST(FabricReadStageWindows, AnOpenCopyRetiresTheWindowForGood) {
  StageMemory m({32 << 10, 2, 1});
  uint64_t lost = 0;
  try {
    auto lease = m.stage->Acquire(0);
    lost = lease.window().offset;
    lease.BeginCopy();
    throw TransferCompletionUnknown("the owner may still write");
  } catch (const TransferCompletionUnknown&) {
  }
  EXPECT_EQ(m.stage->GetStats().retired, 1u);
  for (int i = 0; i < 20; ++i) {
    auto lease = m.stage->Acquire(0);
    ASSERT_TRUE(lease);
    EXPECT_NE(lease.window().offset, lost);
    lease.BeginCopy();
    lease.EndCopy();
  }
  // The buffer may not be freed: the late write would land in whatever comes next.
  EXPECT_FALSE(m.stage->AnyOut());
  EXPECT_TRUE(m.stage->TakeIdleBuffers().empty());
  // The last one too: whoever asks, or waits already, is told there is none.
  auto last = m.stage->Acquire(0);
  auto waiter = std::async(std::launch::async, [&] { return bool(m.stage->Acquire(0)); });
  EXPECT_EQ(waiter.wait_for(50ms), std::future_status::timeout);
  last.BeginCopy();
  last = FabricReadStage::Lease();
  EXPECT_FALSE(waiter.get());
  EXPECT_FALSE(m.stage->Acquire(0));
}

TEST(FabricReadStageWindows, AreGivenOutInTheOrderAsked) {
  StageMemory m({16 << 10, 1, 1});
  auto held = m.stage->Acquire(0);
  std::vector<int> order;
  std::mutex mutex;
  std::vector<std::thread> waiters;
  for (int i = 0; i < 6; ++i) {
    waiters.emplace_back([&, i] {
      auto lease = m.stage->Acquire(0);
      ASSERT_TRUE(lease);
      std::lock_guard<std::mutex> lock(mutex);
      order.push_back(i);
    });
    std::this_thread::sleep_for(20ms);
  }
  held = FabricReadStage::Lease();
  for (auto& waiter : waiters) waiter.join();
  EXPECT_EQ(order, (std::vector<int>{0, 1, 2, 3, 4, 5}));
}

TEST(FabricReadStageWindows, CloseLetsWaitersGo) {
  StageMemory m({16 << 10, 1, 1});
  auto held = m.stage->Acquire(0);
  auto waiter = std::async(std::launch::async, [&] { return bool(m.stage->Acquire(0)); });
  EXPECT_EQ(waiter.wait_for(50ms), std::future_status::timeout);
  m.stage->Close();
  EXPECT_FALSE(waiter.get());
  EXPECT_TRUE(m.stage->TakeIdleBuffers().empty());  // still out
  held = FabricReadStage::Lease();
  EXPECT_EQ(m.stage->TakeIdleBuffers().size(), 1u);
  EXPECT_TRUE(m.stage->TakeIdleBuffers().empty());  // once
}

TEST(FabricReadStageWindows, LanesSpreadOverTheOwnersGpus) {
  // Two GPUs here, two pushing GPUs for each: with an owner of four, reader GPU
  // 0 gets 0 and 2, reader GPU 1 gets 1 and 3.
  StageMemory m({64 << 10, 4, 2}, /*gpus=*/2);
  std::set<uint32_t> ids;
  for (int gpu : {0, 1}) {
    std::map<int, int> lanes;
    std::vector<FabricReadStage::Lease> leases;
    for (int i = 0; i < 4; ++i) {
      leases.push_back(m.stage->Acquire(gpu));
      const auto desc = Unpack(*leases.back().window().wire_desc);
      ++lanes[desc.deviceId];
      EXPECT_EQ(desc.engineKey, "reader");
      EXPECT_EQ(desc.size, 64u << 10);
      EXPECT_GE(desc.id, 0x80000000u);  // never an id the engine hands out
      ids.insert(desc.id);
      if (i == 1) EXPECT_EQ(lanes.size(), 2u);  // evenly from the start
    }
    EXPECT_EQ(lanes, (std::map<int, int>{{gpu, 2}, {gpu + 2, 2}}));
  }
  EXPECT_EQ(ids.size(), 2u);  // one a buffer
  // A reader that starts again must not meet its old buffer's id.
  StageMemory again({64 << 10, 4, 2}, 2);
  for (int gpu : {0, 1}) {
    const auto lease = again.stage->Acquire(gpu);
    EXPECT_EQ(ids.count(Unpack(*lease.window().wire_desc).id), 0u);
  }
}

// ---------------------------------------------------------------------------
//  Whole reads between two nodes of this process
// ---------------------------------------------------------------------------

// mori-io with the fabric alone, as far as a PoolClient can tell: GPU memory
// gets an exportable descriptor, host memory none, a remote endpoint is the
// address in its descriptor.
class FabricEngine final : public TransferEngine, public PeerDirectory {
 public:
  explicit FabricEngine(std::string key) : key_(std::move(key)) {}
  const char* Name() const override { return "fabric-test"; }
  TransferRef RegisterMemory(void* base, size_t size, MemoryLocationType loc, int device) override {
    auto ref = TransferRef::HostBytes(base, size, loc, device);
    if (loc != MemoryLocationType::GPU) return ref;
    ref.mem.engineKey = key_;
    ref.mem.id = next_id_.fetch_add(1);
    ref.mem.deviceId = device;
    ref.mem.data = reinterpret_cast<uintptr_t>(base);
    ref.mem.size = size;
    ref.mem.loc = loc;
    if (exportable) ref.mem.fabricHandle[0] = 1;
    return ref;
  }
  void Deregister(const TransferRef&) override {}
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return src.HasHostPtr() && dst.HasHostPtr();
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t) const override {
    class Builder final : public TransferPlanBuilder {
     public:
      explicit Builder(const FabricEngine& engine)
          : inner_(MakePairPlanBuilder(engine, [](TransferPlan* plan, const TransferItem& item) {
              AppendSegment(plan, item.src_offset, item.dst_offset, item.size, item.tag);
            })) {}
      void Add(const TransferItem& item) override {
        TransferItem here = item;
        for (TransferRef* ref : {&here.src, &here.dst})
          if (ref->host_ptr == nullptr) ref->host_ptr = reinterpret_cast<void*>(ref->mem.data);
        inner_->Add(here);
      }
      TransferPlanSet Finish() override { return inner_->Finish(); }

     private:
      std::unique_ptr<TransferPlanBuilder> inner_;
    };
    return std::make_unique<Builder>(*this);
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    class Settled final : public TransferHandle {
     public:
      explicit Settled(std::vector<TransferFailure> failures) : failures_(std::move(failures)) {}
      void Wait(std::vector<TransferFailure>* failures) override {
        if (failures != nullptr)
          failures->insert(failures->end(), failures_.begin(), failures_.end());
        failures_.clear();
      }
      std::vector<TransferFailure> failures_;
    };
    std::function<void(const std::vector<TransferPlan>&)> hook;
    {
      std::lock_guard<std::mutex> lock(Wire());
      hook = before_copy_;
    }
    if (hook) hook(plans);
    std::vector<TransferFailure> failures;
    for (const auto& plan : plans) {
      if (fail_copies) {
        TransferFailure failure;
        failure.tags = plan.tags;
        failure.message = "asked to fail";
        failures.push_back(std::move(failure));
        continue;
      }
      for (size_t i = 0; copy_bytes && i < plan.sizes.size(); ++i)
        std::memcpy(static_cast<char*>(plan.dst.host_ptr) + plan.dst_offsets[i],
                    static_cast<const char*>(plan.src.host_ptr) + plan.src_offsets[i],
                    plan.sizes[i]);
      segments += plan.sizes.size();
    }
    ++copies;
    {
      std::lock_guard<std::mutex> lock(Wire());
    }
    return std::make_unique<Settled>(std::move(failures));
  }
  // Called with the plans of every Submit before it copies.
  void SetHook(std::function<void(const std::vector<TransferPlan>&)> hook) {
    std::lock_guard<std::mutex> lock(Wire());
    before_copy_ = std::move(hook);
  }
  // Every copy takes it at its start and its end. The order between a push and
  // the scatter after it comes from gRPC, which ThreadSanitizer cannot see.
  static std::mutex& Wire() {
    static std::mutex wire;
    return wire;
  }

  // PeerDirectory: everybody is reachable.
  std::vector<uint8_t> PackedLocalEngineDesc() const override {
    mori::io::EngineDesc desc;
    desc.key = wrong_key ? "somebody-else" : key_;
    msgpack::sbuffer buffer;
    msgpack::pack(buffer, desc);
    return {buffer.data(), buffer.data() + buffer.size()};
  }
  bool EnsureRemoteEngine(const std::string&, const std::string&) override { return true; }
  bool HasRemoteEngine(const std::string&) const override { return true; }
  void ForgetRemote(const std::string&) override {}
  void CacheRemoteBuffers(const std::string&, const std::vector<BufferMemoryDescBytes>&) override {}
  bool HasRemoteBuffers(const std::string&) const override { return true; }
  std::vector<TransferRef> RemoteBufferSnapshot(const std::string&, uint32_t) const override {
    return {};
  }

  bool exportable = true;
  bool copy_bytes = true;
  std::atomic<bool> fail_copies{false};
  std::atomic<bool> wrong_key{false};
  std::atomic<uint64_t> copies{0}, segments{0};

 private:
  const std::string key_;
  std::atomic<uint32_t> next_id_{0};
  std::function<void(const std::vector<TransferPlan>&)> before_copy_;
};

class TestPlatform final : public PoolPlatform {
 public:
  explicit TestPlatform(int gpus) : gpus_(gpus) {}
  Engines CreateTransferEngine(const PoolClientConfig& config,
                               const std::vector<BackendInstanceConfig>&) override {
    auto owned = std::make_unique<FabricEngine>(config.master_config.node_id);
    engine = owned.get();
    return {std::move(owned), engine};
  }
  std::unique_ptr<MediumBackend> CreateBackend(const BackendInstanceConfig& config,
                                               uint64_t page_size,
                                               const PoolClientConfig&) override {
    PageBackend::OwnershipConfig ownership;
    ownership.buffer_sizes = config.dram.buffer_sizes;
    return MakePageBackend(TierType::DRAM, page_size, ownership, 30000ms, 30000ms);
  }
  TransferRef LocalUserBytes(void* ptr, size_t size, const TransferRef& registered) const override {
    return TransferRef::HostBytes(ptr, size, registered.loc, registered.device);
  }
  HostBufferHandle AllocateHost(size_t, const HostBufferOptions&) override { return {}; }
  void FreeHost(HostBufferHandle&) override {}
  int GpuCount() const override { return gpus_; }
  void* AllocateExportable(size_t size, int device) override {
    if (device == refuse_device) return nullptr;
    ++allocated;
    return std::aligned_alloc(4096, size);
  }
  void FreeExportable(void* ptr) override {
    ++freed;
    std::free(ptr);
  }
  FabricEngine* engine = nullptr;
  int refuse_device = -1;
  int allocated = 0, freed = 0;

 private:
  const int gpus_;
};

constexpr size_t kPage = 4096;
constexpr size_t kPieces = 45, kPiece = 432;  // 19,440 bytes: 4.7 pages, no piece starts on one
constexpr size_t kObject = kPieces * kPiece;

unsigned char Byte(size_t key, size_t offset) {
  return static_cast<unsigned char>((key * 37 + offset * 13 + (offset >> 8) * 7) % 251);
}

class StagedReads : public ::testing::Test {
 protected:
  void SetUp() override {
    MasterServerConfig config;
    config.listen_address = "127.0.0.1:0";
    master_ = std::make_unique<MasterServer>(std::move(config));
    master_thread_ = std::thread([this] { master_->Run(); });
    for (int i = 0; i < 500 && master_->GetBoundPort() == 0; ++i) std::this_thread::sleep_for(10ms);
    ASSERT_NE(master_->GetBoundPort(), 0);
    owner_platform_ = std::make_shared<TestPlatform>(4);
    owner_ = std::make_unique<PoolClient>(Config("owner", 4096 * kPage, 0, 0), owner_platform_);
    ASSERT_TRUE(owner_->Init());
    std::vector<const void*> pointers;
    objects_.assign(kKeys, std::vector<unsigned char>(kObject));
    for (size_t key = 0; key < kKeys; ++key) {
      for (size_t i = 0; i < kObject; ++i) objects_[key][i] = Byte(key, i);
      names_.push_back("key-" + std::to_string(key));
      pointers.push_back(objects_[key].data());
    }
    const auto stored = owner_->BatchPut(names_, pointers, std::vector<size_t>(kKeys, kObject));
    ASSERT_TRUE(std::all_of(stored.begin(), stored.end(), [](bool v) { return v; }));
  }

  void TearDown() override {
    if (reader_) reader_->Shutdown();
    if (owner_) owner_->Shutdown();
    reader_.reset();
    owner_.reset();
    if (master_) master_->Shutdown();
    if (master_thread_.joinable()) master_thread_.join();
  }

  PoolClientConfig Config(const std::string& node, size_t dram, uint64_t stage_bytes,
                          uint32_t windows) const {
    PoolClientConfig config;
    config.master_config.node_id = node;
    config.master_config.node_address = "127.0.0.1";
    config.master_config.master_address = "127.0.0.1:" + std::to_string(master_->GetBoundPort());
    config.io_engine.mode = UMBPTransferMode::kFabricStrict;
    config.io_engine.fabric_read_stage_bytes = stage_bytes;
    config.io_engine.fabric_read_stage_windows = windows;
    config.io_engine.fabric_read_stage_pushers = 2;
    config.auto_peer_service_port = true;
    config.dram_page_size = kPage;
    config.dram.buffer_sizes = {dram};
    config.cache_remote_fetches = false;
    config.ranged_locality_prefetch = false;
    config.eviction_mode = PeerEvictionMode::kMaster;
    return config;
  }

  // A reader with two GPUs and a KV pool on each: region r holds piece r of
  // every slot. Its own store holds one page, so no object can live there.
  void MakeReader(uint64_t stage_bytes, uint32_t windows) {
    reader_platform_ = std::make_shared<TestPlatform>(2);
    reader_ = std::make_unique<PoolClient>(Config("reader", kPage, stage_bytes, windows),
                                           reader_platform_);
    ASSERT_TRUE(reader_->Init());
    for (int gpu : {0, 1}) {
      pools_[gpu].assign(kSlots * kObject, 0xD3);
      ASSERT_TRUE(reader_->RegisterMemory(pools_[gpu].data(), pools_[gpu].size(),
                                          MemoryLocationType::GPU, gpu));
    }
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (true) {
      const auto found = reader_->BatchContains(names_);
      if (std::all_of(found.begin(), found.end(), [](bool v) { return v; })) break;
      ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "keys never became visible";
      std::this_thread::sleep_for(20ms);
    }
  }

  struct Want {
    size_t key;
    int gpu;
    size_t slot;
  };
  std::vector<bool> Read(const std::vector<Want>& wants) {
    std::vector<std::string> keys;
    std::vector<std::vector<void*>> dsts;
    std::vector<std::vector<size_t>> sizes, offsets;
    for (const Want& want : wants) {
      keys.push_back(want.key < kKeys ? names_[want.key]
                                      : "no-such-key-" + std::to_string(want.key));
      dsts.emplace_back();
      sizes.emplace_back(kPieces, kPiece);
      offsets.emplace_back();
      for (size_t r = 0; r < kPieces; ++r) {
        dsts.back().push_back(pools_[want.gpu].data() + (r * kSlots + want.slot) * kPiece);
        offsets.back().push_back(r * kPiece);
      }
    }
    return reader_->BatchGetRanges(keys, dsts, sizes, offsets);
  }
  // The slot holds the key's bytes, or nothing was written to it.
  ::testing::AssertionResult Holds(int gpu, size_t slot, size_t key) const {
    for (size_t r = 0; r < kPieces; ++r)
      for (size_t i = 0; i < kPiece; ++i) {
        const unsigned char is = pools_[gpu][(r * kSlots + slot) * kPiece + i];
        const unsigned char expected = key == kEmpty ? 0xD3 : Byte(key, r * kPiece + i);
        if (is != expected)
          return ::testing::AssertionFailure() << "gpu " << gpu << " slot " << slot << " key "
                                               << key << " piece " << r << " byte " << i;
      }
    return ::testing::AssertionSuccess();
  }
  void Clear() {
    for (auto& pool : pools_) std::fill(pool.begin(), pool.end(), 0xD3);
  }

  static constexpr size_t kKeys = 64, kSlots = 96, kEmpty = ~size_t{0};
  std::unique_ptr<MasterServer> master_;
  std::thread master_thread_;
  std::shared_ptr<TestPlatform> owner_platform_, reader_platform_;
  std::unique_ptr<PoolClient> owner_, reader_;
  std::vector<std::vector<unsigned char>> objects_;
  std::vector<std::string> names_;
  std::vector<unsigned char> pools_[2];
};

TEST_F(StagedReads, LandEveryByteAndAskTheOwnerForWholeObjects) {
  // 8 windows of 4 objects a GPU; the call needs more than one buffer holds.
  MakeReader(8 * 4 * 20480, 8);
  std::vector<Want> wants;
  for (size_t k = 0; k < kKeys; ++k) wants.push_back({k, k % 3 == 0, (k * 29) % kSlots});
  const uint64_t before = owner_platform_->engine->segments;
  EXPECT_EQ(Read(wants), std::vector<bool>(kKeys, true));
  std::map<std::pair<int, size_t>, size_t> filled;
  for (const Want& want : wants) filled[{want.gpu, want.slot}] = want.key;
  for (int gpu : {0, 1})
    for (size_t slot = 0; slot < kSlots; ++slot) {
      const auto it = filled.find({gpu, slot});
      EXPECT_TRUE(Holds(gpu, slot, it == filled.end() ? kEmpty : it->second));
    }
  // The owner copied pages (5 an object at most), not pieces (45, and more
  // where a page ends in one).
  EXPECT_LE(owner_platform_->engine->segments - before, kKeys * 5);
  const auto stats = reader_->ReadStageStats();
  EXPECT_EQ(stats.objects, kKeys);
  EXPECT_EQ(stats.bytes, kKeys * kObject);
  EXPECT_EQ(stats.pieces, kKeys * kPieces);
  EXPECT_GE(stats.pushes, kKeys / 4);
  EXPECT_EQ(stats.retired, 0u);
  EXPECT_EQ(reader_->OwnerPushBytes(), kKeys * kObject);
  // At shutdown the buffers go back.
  reader_->Shutdown();
  EXPECT_EQ(reader_platform_->allocated, 2);
  EXPECT_EQ(reader_platform_->freed, 2);
}

TEST_F(StagedReads, AreOffByDefault) {
  MakeReader(0, 4);
  const uint64_t before = owner_platform_->engine->segments;
  EXPECT_EQ(Read({{3, 0, 5}, {4, 1, 6}}), (std::vector<bool>{true, true}));
  EXPECT_TRUE(Holds(0, 5, 3));
  EXPECT_TRUE(Holds(1, 6, 4));
  EXPECT_GE(owner_platform_->engine->segments - before, 2 * kPieces);  // every piece
  EXPECT_EQ(reader_platform_->engine->copies, 0u);                     // nothing scattered here
  EXPECT_EQ(reader_->ReadStageStats().pushes, 0u);
  EXPECT_EQ(reader_platform_->allocated, 0);
}

TEST_F(StagedReads, AMissingKeyIsAMissAndTouchesNothing) {
  MakeReader(4 * 4 * 20480, 4);
  EXPECT_EQ(Read({{1, 0, 1}, {1000, 0, 2}, {2, 0, 3}}), (std::vector<bool>{true, false, true}));
  EXPECT_TRUE(Holds(0, 1, 1));
  EXPECT_TRUE(Holds(0, 2, kEmpty));
  EXPECT_TRUE(Holds(0, 3, 2));
  // Routed, but gone at the owner when the push arrives.
  auto* dram = owner_->Backends().Get(TierType::DRAM);
  ASSERT_NE(dram, nullptr);
  dram->Evict({names_[5]});
  ASSERT_FALSE(dram->Contains(names_[5]));
  Clear();
  EXPECT_EQ(Read({{4, 0, 1}, {5, 0, 2}, {6, 0, 3}}), (std::vector<bool>{true, false, true}));
  EXPECT_TRUE(Holds(0, 1, 4));
  EXPECT_TRUE(Holds(0, 2, kEmpty));
  EXPECT_TRUE(Holds(0, 3, 6));
  EXPECT_EQ(reader_->ReadStageStats().retired, 0u);
}

TEST_F(StagedReads, AFailedScatterFailsItsKeysAndKeepsTheWindow) {
  MakeReader(4 * 4 * 20480, 4);
  reader_platform_->engine->fail_copies = true;
  EXPECT_EQ(Read({{1, 0, 1}, {2, 1, 3}}), (std::vector<bool>{false, false}));
  reader_platform_->engine->fail_copies = false;
  EXPECT_EQ(Read({{1, 0, 1}, {2, 1, 3}}), (std::vector<bool>{true, true}));
  EXPECT_TRUE(Holds(0, 1, 1));
  EXPECT_TRUE(Holds(1, 3, 2));
  EXPECT_EQ(reader_->ReadStageStats().retired, 0u);
}

// The owner's reply is lost while its copy may still run. The caller gets the
// "completion unknown" the store already acts on, and no later push goes to
// that memory.
TEST_F(StagedReads, APushWithoutAKnownEndRetiresItsWindow) {
  MakeReader(3 * 4 * 20480, 3);
  std::mutex mutex;
  std::vector<std::pair<const char*, const char*>> targets;  // of every push
  std::atomic<int> lose{0};
  const auto record = [&](const std::vector<TransferPlan>& plans) {
    const char* low = nullptr;
    const char* high = nullptr;
    for (const auto& plan : plans)
      for (size_t i = 0; i < plan.sizes.size(); ++i) {
        const char* at = static_cast<const char*>(plan.dst.host_ptr) + plan.dst_offsets[i];
        low = low == nullptr ? at : std::min(low, at);
        high = std::max(high, at + plan.sizes[i]);
      }
    std::lock_guard<std::mutex> lock(mutex);
    targets.push_back({low, high});
    // gRPC turns it into an error status: the reader cannot know what ran.
    if (lose > 0 && lose-- > 0) throw std::runtime_error("the owner died here");
  };
  owner_platform_->engine->SetHook(record);
  lose = 1;
  EXPECT_THROW(Read({{1, 0, 1}, {2, 0, 2}}), TransferCompletionUnknown);
  EXPECT_EQ(reader_->ReadStageStats().retired, 1u);
  std::pair<const char*, const char*> lost;
  {
    std::lock_guard<std::mutex> lock(mutex);
    lost = targets.back();
    targets.clear();
  }
  for (size_t round = 0; round < 6; ++round) {
    Clear();
    std::vector<Want> wants;
    for (size_t k = 0; k < 24; ++k) wants.push_back({(round * 7 + k) % kKeys, 0, k});
    ASSERT_EQ(Read(wants), std::vector<bool>(24, true));
    for (const Want& want : wants) ASSERT_TRUE(Holds(0, want.slot, want.key));
  }
  {
    std::lock_guard<std::mutex> lock(mutex);
    EXPECT_GE(targets.size(), 6u * 6u);
    for (const auto& [low, high] : targets) EXPECT_TRUE(high <= lost.first || low >= lost.second);
  }
  // A call's second push is lost while its first window is being scattered: the
  // call ends only when that scatter has, then throws.
  lose = 0;
  std::atomic<int> pushes{0};
  owner_platform_->engine->SetHook([&](const std::vector<TransferPlan>& plans) {
    if (++pushes == 2) lose = 1;
    record(plans);
  });
  std::atomic<int> scattering{0};
  reader_platform_->engine->SetHook([&](const std::vector<TransferPlan>&) {
    ++scattering;
    std::this_thread::sleep_for(100ms);
    --scattering;
  });
  std::vector<Want> wants;
  for (size_t k = 0; k < 12; ++k) wants.push_back({k, 0, k});
  EXPECT_THROW(Read(wants), TransferCompletionUnknown);
  EXPECT_EQ(scattering, 0);
  EXPECT_EQ(reader_->ReadStageStats().retired, 2u);
  reader_platform_->engine->SetHook(nullptr);
  owner_platform_->engine->SetHook(record);
  // The last window, then none: the reads go on piece by piece.
  lose = 1;
  EXPECT_THROW(Read({{1, 0, 1}}), TransferCompletionUnknown);
  Clear();
  const auto stats = reader_->ReadStageStats();
  EXPECT_EQ(Read({{8, 0, 1}, {9, 0, 2}}), (std::vector<bool>{true, true}));
  EXPECT_TRUE(Holds(0, 1, 8));
  EXPECT_TRUE(Holds(0, 2, 9));
  EXPECT_EQ(reader_->ReadStageStats().pushes, stats.pushes);
  // GPU 1 has lost nothing.
  EXPECT_EQ(Read({{8, 1, 1}}), std::vector<bool>{true});
  EXPECT_EQ(reader_->ReadStageStats().pushes, stats.pushes + 1);
  // GPU 0's buffer is never freed, GPU 1's is.
  reader_->Shutdown();
  EXPECT_EQ(reader_platform_->freed, 1);
}

TEST_F(StagedReads, TheScatterOfAWindowOverlapsTheNextPush) {
  MakeReader(2 * 4 * 20480, 2);
  std::mutex mutex;
  std::condition_variable cv;
  int pushes = 0, scatters = 0;
  bool overlapped = false;
  owner_platform_->engine->SetHook([&](const std::vector<TransferPlan>&) {
    std::lock_guard<std::mutex> lock(mutex);
    ++pushes;
    cv.notify_all();
  });
  reader_platform_->engine->SetHook([&](const std::vector<TransferPlan>&) {
    // The first scatter ends only once the second push has started.
    std::unique_lock<std::mutex> lock(mutex);
    if (++scatters == 1) overlapped = cv.wait_for(lock, 10s, [&] { return pushes >= 2; });
  });
  std::vector<Want> wants;
  for (size_t k = 0; k < 12; ++k) wants.push_back({k, 0, k});
  EXPECT_EQ(Read(wants), std::vector<bool>(12, true));
  EXPECT_TRUE(overlapped);
  for (const Want& want : wants) EXPECT_TRUE(Holds(0, want.slot, want.key));
}

// Eight calls at once on one and two windows a GPU: nobody waits in a circle,
// and no window is reused before its bytes have been scattered.
TEST_F(StagedReads, ManyCallsShareFewWindows) {
  for (uint32_t windows : {1u, 2u}) {
    SCOPED_TRACE(windows);
    MakeReader(windows * 3 * 20480, windows);
    std::atomic<int> bad{0};
    std::vector<std::thread> callers;
    for (size_t caller = 0; caller < 8; ++caller)
      callers.emplace_back([&, caller] {
        std::mt19937 random(static_cast<unsigned>(caller));
        for (int round = 0; round < 25; ++round) {
          std::vector<Want> wants;  // this caller's slots
          for (size_t i = 0; i < 11; ++i)
            wants.push_back({random() % kKeys, static_cast<int>(caller % 2), caller * 11 + i});
          const auto got = Read(wants);
          for (size_t i = 0; i < wants.size(); ++i)
            if (!got[i] || !Holds(wants[i].gpu, wants[i].slot, wants[i].key)) ++bad;
        }
      });
    for (auto& caller : callers) caller.join();
    EXPECT_EQ(bad, 0);
    EXPECT_EQ(reader_->ReadStageStats().objects, 8u * 25 * 11);
    EXPECT_EQ(reader_->ReadStageStats().retired, 0u);
    reader_->Shutdown();
    EXPECT_EQ(reader_platform_->freed, 2);
    reader_.reset();
  }
}

TEST_F(StagedReads, OtherShapesKeepTheirPaths) {
  MakeReader(2 * 20480, 2);  // one object a window
  char* pool = reinterpret_cast<char*>(pools_[0].data());
  // Part of an object.
  std::vector<void*> dsts;
  std::vector<size_t> sizes, offsets;
  for (size_t r = 0; r < 10; ++r) {
    dsts.push_back(pool + r * 1000);
    sizes.push_back(400);
    offsets.push_back(5000 + r * 400);
  }
  EXPECT_EQ(reader_->BatchGetRanges({names_[1]}, {dsts}, {sizes}, {offsets}),
            std::vector<bool>{true});
  for (size_t r = 0; r < 10; ++r)
    for (size_t i = 0; i < 400; ++i)
      ASSERT_EQ(static_cast<unsigned char>(pool[r * 1000 + i]), Byte(1, 5000 + r * 400 + i));
  // Whole, in few pieces.
  EXPECT_EQ(reader_->BatchGetRanges({names_[2]}, {{pool, pool + 40000}}, {{10000, kObject - 10000}},
                                    {{0, 10000}}),
            std::vector<bool>{true});
  for (size_t i = 0; i < kObject; ++i)
    ASSERT_EQ(static_cast<unsigned char>(i < 10000 ? pool[i] : pool[30000 + i]), Byte(2, i));
  EXPECT_EQ(reader_->ReadStageStats().pushes, 0u);
  // Whole, its ranges named back to front: staged.
  Clear();
  dsts.clear();
  sizes.assign(kPieces, kPiece);
  offsets.clear();
  for (size_t r = 0; r < kPieces; ++r) {
    dsts.push_back(pool + r * 1000);
    offsets.push_back((kPieces - 1 - r) * kPiece);
  }
  EXPECT_EQ(reader_->BatchGetRanges({names_[3]}, {dsts}, {sizes}, {offsets}),
            std::vector<bool>{true});
  for (size_t r = 0; r < kPieces; ++r)
    for (size_t i = 0; i < kPiece; ++i)
      ASSERT_EQ(static_cast<unsigned char>(pool[r * 1000 + i]), Byte(3, offsets[r] + i));
  EXPECT_EQ(reader_->ReadStageStats().pushes, 1u);
  // The right number of bytes, one range twice and one missing: a caller's
  // error, not half an object reported whole.
  offsets[0] = offsets[1];
  EXPECT_EQ(reader_->BatchGetRanges({names_[3]}, {dsts}, {sizes}, {offsets}),
            std::vector<bool>{false});
  EXPECT_EQ(reader_->ReadStageStats().pushes, 1u);
}

TEST_F(StagedReads, AnObjectLargerThanAWindowGoesPieceByPiece) {
  MakeReader(2 * 16384, 2);
  EXPECT_EQ(Read({{7, 1, 9}}), std::vector<bool>{true});
  EXPECT_TRUE(Holds(1, 9, 7));
  EXPECT_EQ(reader_->ReadStageStats().pushes, 0u);
}

// A fetch of 256 KV blocks (360 pieces each) with the hosts' real work and the
// copies replaced by time: the owner's pushes share one link, scatters share
// one GPU, at the rates given. 0 GB/s: a copy takes no time, so what is left is
// what the hosts do. Prints, checks nothing; run with
// --gtest_also_run_disabled_tests. Environment: LINK_GBPS, SCATTER_GBPS (0),
// STAGE_MB (768; 0 = piece by piece), WINDOWS (4), CALLS (4), READERS (1).
TEST_F(StagedReads, DISABLED_TimeOfAKvFetch) {
  constexpr size_t kBlocks = 256, kBlock = 4976640, kParts = 360, kPart = kBlock / kParts;
  constexpr size_t kPoolSlots = 4096;
  const auto env = [](const char* name, double fallback) {
    const char* value = std::getenv(name);
    return value ? std::atof(value) : fallback;
  };
  const uint64_t stage_bytes = static_cast<uint64_t>(env("STAGE_MB", 768)) << 20;
  const auto windows = static_cast<uint32_t>(env("WINDOWS", 4));
  const size_t calls = static_cast<size_t>(env("CALLS", 4));
  const size_t readers = static_cast<size_t>(env("READERS", 1));
  // First come, first served, at a fixed rate.
  struct Link {
    explicit Link(double gbps) : gbps(gbps) {}
    void Carry(const std::vector<TransferPlan>& plans) {
      if (gbps <= 0) return;
      double bytes = 0;
      for (const auto& plan : plans)
        for (size_t size : plan.sizes) bytes += static_cast<double>(size);
      std::chrono::steady_clock::time_point end;
      {
        std::lock_guard<std::mutex> lock(mutex);
        free_at = std::max(free_at, std::chrono::steady_clock::now()) +
                  std::chrono::nanoseconds(static_cast<int64_t>(bytes / gbps));
        end = free_at;
      }
      std::this_thread::sleep_until(end);
    }
    const double gbps;
    std::mutex mutex;
    std::chrono::steady_clock::time_point free_at{};
  };
  Link link(env("LINK_GBPS", 0)), gpu(env("SCATTER_GBPS", 0));

  auto owner_config = Config("kv-owner", 0, 0, 0);
  owner_config.dram_page_size = 512 << 10;
  owner_config.dram.buffer_sizes = {(kBlocks * 10) << 19};
  auto owner_platform = std::make_shared<TestPlatform>(4);
  PoolClient owner(owner_config, owner_platform);
  ASSERT_TRUE(owner.Init());
  owner_platform->engine->copy_bytes = false;
  std::vector<std::string> names;
  for (size_t k = 0; k < kBlocks; ++k) names.push_back("block" + std::to_string(k));
  std::unique_ptr<char[]> block(new char[kBlock]);
  const auto stored = owner.BatchPut(names, std::vector<const void*>(kBlocks, block.get()),
                                     std::vector<size_t>(kBlocks, kBlock));
  ASSERT_TRUE(std::all_of(stored.begin(), stored.end(), [](bool v) { return v; }));
  owner_platform->engine->SetHook([&](const auto& plans) { link.Carry(plans); });

  auto reader_config = Config("kv-reader", 0, stage_bytes, windows);
  reader_config.dram_page_size = 512 << 10;
  reader_config.dram.buffer_sizes = {512 << 10};
  auto platform = std::make_shared<TestPlatform>(1);
  PoolClient reader(reader_config, platform);
  ASSERT_TRUE(reader.Init());
  platform->engine->copy_bytes = false;
  platform->engine->SetHook([&](const auto& plans) { gpu.Carry(plans); });
  std::unique_ptr<char, decltype(&std::free)> pool(  // reserved, never touched
      static_cast<char*>(std::aligned_alloc(4096, kPoolSlots * kBlock)), &std::free);
  ASSERT_NE(pool, nullptr);
  ASSERT_TRUE(reader.RegisterMemory(pool.get(), kPoolSlots * kBlock, MemoryLocationType::GPU, 0));
  while (true) {
    const auto found = reader.BatchContains(names);
    if (std::all_of(found.begin(), found.end(), [](bool v) { return v; })) break;
    std::this_thread::sleep_for(20ms);
  }
  std::vector<double> ms;
  std::mutex mutex;
  std::vector<std::thread> fetchers;
  const auto began = std::chrono::steady_clock::now();
  constexpr int kRounds = 15;
  for (size_t f = 0; f < readers; ++f)
    fetchers.emplace_back([&, f] {
      for (int round = 0; round < kRounds; ++round) {
        std::vector<std::vector<std::string>> keys(calls);
        std::vector<std::vector<std::vector<void*>>> dsts(calls);
        std::vector<std::vector<std::vector<size_t>>> sizes(calls), offsets(calls);
        for (size_t k = 0; k < kBlocks; ++k) {
          const size_t call = k * calls / kBlocks;
          const size_t slot = (k * 1009 + round * 31 + f * 517) % kPoolSlots;
          keys[call].push_back(names[k]);
          dsts[call].emplace_back();
          sizes[call].emplace_back(kParts, kPart);
          offsets[call].emplace_back();
          for (size_t r = 0; r < kParts; ++r) {
            dsts[call].back().push_back(pool.get() + (r * kPoolSlots + slot) * kPart);
            offsets[call].back().push_back(r * kPart);
          }
        }
        const auto start = std::chrono::steady_clock::now();
        std::vector<std::thread> workers;
        for (size_t c = 0; c < calls; ++c)
          workers.emplace_back([&, c] {
            const auto got = reader.BatchGetRanges(keys[c], dsts[c], sizes[c], offsets[c]);
            EXPECT_TRUE(std::all_of(got.begin(), got.end(), [](bool v) { return v; }));
          });
        for (auto& worker : workers) worker.join();
        const std::chrono::duration<double, std::milli> took =
            std::chrono::steady_clock::now() - start;
        std::lock_guard<std::mutex> lock(mutex);
        ms.push_back(took.count());
      }
    });
  for (auto& fetcher : fetchers) fetcher.join();
  const std::chrono::duration<double> all = std::chrono::steady_clock::now() - began;
  std::sort(ms.begin(), ms.end());
  const auto stats = reader.ReadStageStats();
  const double gigabytes = kBlocks * kBlock / 1e9;
  std::printf(
      "KVFETCH link=%.0f scatter=%.0f stage=%lluMiB windows=%u calls=%zu readers=%zu: median "
      "%.2f ms = %.1f GB/s a fetch, best %.2f ms; all readers %.1f GB/s; pushes %llu, ms in "
      "push %.1f scatter %.1f wait %.1f\n",
      link.gbps, gpu.gbps, static_cast<unsigned long long>(stage_bytes >> 20), windows, calls,
      readers, ms[ms.size() / 2], gigabytes / ms[ms.size() / 2] * 1e3, ms[0],
      gigabytes * kRounds * readers / all.count(), static_cast<unsigned long long>(stats.pushes),
      stats.push_us / 1e3, stats.scatter_us / 1e3, stats.wait_us / 1e3);
  reader.Shutdown();
  owner.Shutdown();
}

TEST_F(StagedReads, ANodeThatCannotHaveTheBuffersDoesNotStart) {
  reader_platform_ = std::make_shared<TestPlatform>(2);
  reader_platform_->refuse_device = 1;
  reader_ = std::make_unique<PoolClient>(Config("reader", kPage, 1 << 20, 4), reader_platform_);
  EXPECT_FALSE(reader_->Init());
  EXPECT_EQ(reader_platform_->allocated, 1);
  EXPECT_EQ(reader_platform_->freed, 1);
  reader_.reset();
}

// ---------------------------------------------------------------------------
//  Review attacks
// ---------------------------------------------------------------------------

// Part of the keys here, part at the owner, part nowhere, one key asked twice.
TEST_F(StagedReads, KeysHereAndAtTheOwnerInOneCall) {
  auto config = Config("reader", 256 * kPage, 4 * 4 * 20480, 4);
  reader_platform_ = std::make_shared<TestPlatform>(2);
  reader_ = std::make_unique<PoolClient>(config, reader_platform_);
  ASSERT_TRUE(reader_->Init());
  for (int gpu : {0, 1}) {
    pools_[gpu].assign(kSlots * kObject, 0xD3);
    ASSERT_TRUE(reader_->RegisterMemory(pools_[gpu].data(), pools_[gpu].size(),
                                        MemoryLocationType::GPU, gpu));
  }
  // Half of the keys are in this node's own DRAM too, and at the owner no more.
  auto* here = reader_->Backends().Get(TierType::DRAM);
  auto* there = owner_->Backends().Get(TierType::DRAM);
  ASSERT_NE(here, nullptr);
  size_t local = 0;
  for (size_t k = 0; k < kKeys; k += 2) {
    AllocateRequest request;
    request.key = names_[k];
    request.size = kObject;
    auto got = here->BatchAllocate({request});
    ASSERT_EQ(got.size(), 1u);
    if (got[0].outcome != AllocateOutcome::kSuccessAllocated) break;
    for (size_t p = 0; p < got[0].pages.size(); ++p) {
      const auto& page = got[0].pages[p];
      char* base = static_cast<char*>(here->BufferRef(page.buffer_index).host_ptr);
      const size_t at = p * kPage;
      std::memcpy(base + page.page_index * kPage, objects_[k].data() + at,
                  std::min(kPage, kObject - at));
    }
    ASSERT_TRUE(here->BatchCommit({CommitRequest{got[0].slot_id, names_[k]}})[0].success);
    there->Evict({names_[k]});
    ASSERT_FALSE(there->Contains(names_[k]));
    ++local;
  }
  ASSERT_GE(local, 8u);
  std::this_thread::sleep_for(6s);  // the master hears of it
  std::vector<Want> wants;
  for (size_t k = 0; k < 2 * local; ++k) wants.push_back({k, k % 4 >= 2, k});
  wants.push_back({1000, 0, 80});  // nowhere
  wants.push_back({1, 0, 81});     // twice in one call
  wants.push_back({1, 1, 82});
  std::vector<bool> expected(wants.size(), true);
  expected[2 * local] = false;
  for (int round = 0; round < 3; ++round) {
    Clear();
    EXPECT_EQ(Read(wants), expected);
    for (const Want& want : wants)
      EXPECT_TRUE(Holds(want.gpu, want.slot, want.key == 1000 ? kEmpty : want.key));
  }
  EXPECT_EQ(reader_->ReadStageStats().objects, 3u * (local + 2));
}

// The owner goes away with copies running and calls queued for a window: every
// call ends, and what the dead owner still writes hits no window in use.
TEST_F(StagedReads, OwnerDiesWithCopiesRunningAndCallsQueued) {
  MakeReader(2 * 3 * 20480, 2);
  std::mutex mutex;
  std::condition_variable cv;
  bool open = false;
  int inside = 0;
  std::atomic<int> late{0};
  owner_platform_->engine->SetHook([&](const std::vector<TransferPlan>& plans) {
    std::unique_lock<std::mutex> lock(mutex);
    ++inside;
    cv.notify_all();
    cv.wait(lock, [&] { return open; });
    // The copy itself follows the hook: after the reader has given up.
    late += static_cast<int>(!plans.empty());
  });
  std::atomic<int> threw{0}, returned{0};
  std::vector<std::thread> callers;
  for (size_t caller = 0; caller < 8; ++caller)
    callers.emplace_back([&, caller] {
      std::vector<Want> wants;
      for (size_t i = 0; i < 7; ++i) wants.push_back({i, 0, caller * 8 + i});
      try {
        const auto got = Read(wants);
        ++returned;
        EXPECT_FALSE(std::any_of(got.begin(), got.end(), [](bool v) { return v; }));
      } catch (const TransferCompletionUnknown&) {
        ++threw;
      }
    });
  {
    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(cv.wait_for(lock, 10s, [&] { return inside >= 2; }));
  }
  std::thread killer([&] { owner_->Shutdown(); });
  const auto begin = std::chrono::steady_clock::now();
  for (auto& caller : callers) caller.join();
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  std::printf("ATTACK owner died: %d threw, %d returned, %.2f s, retired %llu\n", threw.load(),
              returned.load(), seconds,
              static_cast<unsigned long long>(reader_->ReadStageStats().retired));
  EXPECT_LT(seconds, 40);
  EXPECT_GE(threw, 2);
  EXPECT_EQ(late, 0);  // nothing landed before the callers had their answer
  {
    std::lock_guard<std::mutex> lock(mutex);
    open = true;
  }
  cv.notify_all();
  killer.join();
  EXPECT_GE(late, 2);
  reader_->Shutdown();
  EXPECT_EQ(reader_platform_->freed, 1);  // GPU 1's
}

// Slow, uneven copies on both sides, a lost reply now and then, a failed scatter
// now and then: whatever a call reports as read holds the right bytes.
TEST_F(StagedReads, RandomTroubleNeverGivesWrongBytes) {
  MakeReader(24 * 3 * 20480, 24);
  std::atomic<uint32_t> tick{0};
  std::atomic<bool> trouble{true};
  // A lost push goes on in the background, as a dead owner's GPU does: it
  // writes its destination again and again until the test ends.
  std::mutex mutex;
  std::vector<std::pair<char*, size_t>> haunted;
  std::atomic<bool> stop{false};
  std::thread ghost([&] {
    while (!stop) {
      {
        std::lock_guard<std::mutex> lock(mutex);
        std::lock_guard<std::mutex> wire(FabricEngine::Wire());
        for (const auto& [at, size] : haunted) std::memset(at, 0xEE, size);
      }
      std::this_thread::sleep_for(200us);
    }
  });
  owner_platform_->engine->SetHook([&](const std::vector<TransferPlan>& plans) {
    const uint32_t n = tick.fetch_add(1);
    std::this_thread::sleep_for(std::chrono::microseconds((n * 7919u) % 1500));
    if (trouble && n % 41 == 17) {
      std::lock_guard<std::mutex> lock(mutex);
      for (const auto& plan : plans)
        for (size_t i = 0; i < plan.sizes.size(); ++i)
          haunted.push_back(
              {static_cast<char*>(plan.dst.host_ptr) + plan.dst_offsets[i], plan.sizes[i]});
      throw std::runtime_error("lost");
    }
  });
  reader_platform_->engine->SetHook([&](const std::vector<TransferPlan>&) {
    std::this_thread::sleep_for(std::chrono::microseconds((tick.fetch_add(1) * 104729u) % 1500));
  });
  std::atomic<int> bad{0}, unknown{0}, good{0};
  std::vector<std::thread> callers;
  for (size_t caller = 0; caller < 8; ++caller)
    callers.emplace_back([&, caller] {
      std::mt19937 random(static_cast<unsigned>(caller) + 99);
      for (int round = 0; round < 40; ++round) {
        std::vector<Want> wants;
        const size_t n = 1 + random() % 12;
        for (size_t i = 0; i < n; ++i)
          wants.push_back({random() % kKeys, static_cast<int>(random() % 2), caller * 12 + i});
        std::vector<bool> got;
        try {
          got = Read(wants);
        } catch (const TransferCompletionUnknown&) {
          ++unknown;
          continue;
        }
        for (size_t i = 0; i < wants.size(); ++i) {
          if (!got[i]) continue;
          Holds(wants[i].gpu, wants[i].slot, wants[i].key) ? ++good : ++bad;
        }
      }
    });
  for (auto& caller : callers) caller.join();
  std::printf("ATTACK trouble: good %d bad %d unknown %d retired %llu\n", good.load(), bad.load(),
              unknown.load(), static_cast<unsigned long long>(reader_->ReadStageStats().retired));
  EXPECT_EQ(bad, 0);
  EXPECT_GT(unknown, 3);
  stop = true;
  ghost.join();
}

// The owner refuses the request before it copies anything (it does not take
// this node's descriptor): no throw, no wait, no window lost.
TEST_F(StagedReads, AnOwnerThatRefusesIsAMissAndCostsNoWindow) {
  MakeReader(2 * 4 * 20480, 2);
  reader_platform_->engine->wrong_key = true;
  const auto begin = std::chrono::steady_clock::now();
  EXPECT_EQ(Read({{1, 0, 1}, {2, 0, 2}, {3, 1, 3}}), std::vector<bool>(3, false));
  EXPECT_LT(std::chrono::steady_clock::now() - begin, 10s);
  EXPECT_EQ(reader_->ReadStageStats().retired, 0u);
  reader_platform_->engine->wrong_key = false;
  EXPECT_EQ(Read({{1, 0, 1}, {2, 0, 2}, {3, 1, 3}}), std::vector<bool>(3, true));
  EXPECT_TRUE(Holds(0, 1, 1));
  EXPECT_TRUE(Holds(0, 2, 2));
  EXPECT_TRUE(Holds(1, 3, 3));
}

}  // namespace
}  // namespace mori::umbp
