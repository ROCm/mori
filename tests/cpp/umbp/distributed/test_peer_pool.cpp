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
// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "umbp/distributed/peer/backend/instrumented_backend.h"
#include "umbp/distributed/peer/backend/mock_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/peer/backend/ssd_backend.h"
#include "umbp/distributed/peer/ssd/peer_ssd_manager.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/transfer/local_copy_engine.h"
#include "umbp/distributed/transfer/plan_builder.h"
#include "umbp/local/tiers/segment/segment_format.h"
#include "umbp/local/tiers/tier_backend.h"

namespace mori::umbp {
namespace {

PoolPlacementRequest PutRequest(std::string key, std::string backend_name = {}) {
  PoolPlacementRequest request;
  request.key = std::move(key);
  request.size = 64;
  request.tier = TierType::DRAM;
  request.backend_name = std::move(backend_name);
  return request;
}

constexpr auto kNoExpiry = std::chrono::milliseconds(30000);

// A page backend the tier tests can move real bytes through.
void RegisterPageBackend(BackendRegistry* registry, TransferEngine* engine, const std::string& name,
                         TierType tier, uint64_t page_size, uint64_t pages,
                         std::chrono::milliseconds read_lease_ttl = kNoExpiry,
                         std::chrono::milliseconds pending_ttl = kNoExpiry) {
  PageBackend::OwnershipConfig ownership;
  ownership.buffer_sizes = {pages * page_size};
  auto backend = MakePageBackend(tier, page_size, ownership, pending_ttl, read_lease_ttl);
  backend = MakeInstrumentedBackend(std::move(backend));
  ASSERT_TRUE(backend->Init(engine));
  ASSERT_TRUE(registry->Register(name, std::move(backend)));
}

// The topology most tier tests need: a 'hot' tier that offloads to a 'cold'
// one. Watermarks are only consulted for the watermark trigger, so the same
// pair of values suits both triggers.
// A tiered policy with one tier holding `members`.
std::unique_ptr<PoolPolicy> OneTierPolicy(const BackendRegistry& registry,
                                          std::vector<LogicalTierBackendConfig> members) {
  LogicalTierConfig tier;
  tier.name = "tier";
  tier.entry = true;
  tier.members = std::move(members);
  auto compiled = LogicalTierGraph::Compile({tier}, registry);
  if (!compiled.ok()) ADD_FAILURE() << compiled.error;
  return MakeTieredPlacementPolicy(compiled.graph);
}

std::vector<LogicalTierConfig> HotColdTiers(PoolOffloadTrigger trigger) {
  LogicalTierConfig hot;
  hot.name = "hot";
  hot.entry = true;
  hot.members = {{"hot", 100}};
  hot.offload_to = {"cold"};
  hot.trigger = trigger;
  hot.high_watermark = 0.4;
  hot.low_watermark = 0.2;
  LogicalTierConfig cold;
  cold.name = "cold";
  cold.members = {{"cold", 100}};
  return {hot, cold};
}

// Puts a key through the pool and returns where it landed.
PoolAllocateResult CommitKey(PeerPool* pool, const std::string& key,
                             const std::string& backend_name = {},
                             const std::string& logical_tier = {}) {
  auto request = PutRequest(key, backend_name);
  request.logical_tier = logical_tier;
  auto allocation = pool->BatchAllocate({request}).front();
  EXPECT_EQ(allocation.allocation.outcome, AllocateOutcome::kSuccessAllocated) << key;
  EXPECT_TRUE(pool->BatchCommit({PoolCommitRequest{
                                    {allocation.backend_id, allocation.allocation.slot_id}, key}})
                  .front()
                  .commit.success)
      << key;
  return allocation;
}

// Transitions run on a worker thread, so arrival is observed rather than
// awaited.
bool WaitForKey(BackendRegistry* registry, const std::string& backend, const std::string& key) {
  for (int attempt = 0; attempt < 100 && !registry->Get(backend)->Contains(key); ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return registry->Get(backend)->Contains(key);
}

// Eviction demotions run on the transition worker, so wait for the source.
bool WaitForKeyGone(BackendRegistry* registry, const std::string& backend, const std::string& key) {
  for (int attempt = 0; attempt < 500 && registry->Get(backend)->Contains(key); ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return !registry->Get(backend)->Contains(key);
}

// Holds every copy until Release(), or 10 s so a failed test can't hang.
class GatedEngine final : public TransferEngine {
 public:
  const char* Name() const override { return "gated"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return inner_.RegisterMemory(base, size, loc, device);
  }
  void Deregister(const TransferRef& ref) override { inner_.Deregister(ref); }
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return inner_.CanHandle(src, dst);
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items) const override {
    return inner_.CreatePlanBuilder(expected_items);
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      ++held_;
      cv_.notify_all();
      cv_.wait_for(lock, std::chrono::seconds(10), [&] { return open_; });
    }
    return inner_.Submit(std::move(plans));
  }

  void Release() {
    std::lock_guard<std::mutex> lock(mutex_);
    open_ = true;
    cv_.notify_all();
  }
  // Holds the copies submitted from now on, as before the first Release().
  void Hold() {
    std::lock_guard<std::mutex> lock(mutex_);
    open_ = false;
  }
  // True once `n` copies are being held.
  bool WaitForHeld(int n) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5), [&] { return held_ >= n; });
  }

 private:
  LocalCopyEngine inner_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool open_ = false;
  int held_ = 0;
};

class NoSpaceBackend final : public MockBackend {
 public:
  explicit NoSpaceBackend(TierType tier) : MockBackend(tier) {}

  std::vector<AllocateResult> BatchAllocate(const std::vector<AllocateRequest>& entries) override {
    std::vector<AllocateResult> results(entries.size());
    for (auto& result : results) result.outcome = AllocateOutcome::kFailedNoSpace;
    return results;
  }
};

// An HBM backend on one GPU. Its buffer is never dereferenced: placement reads
// only where it lives.
class GpuBackend : public MockBackend {
 public:
  GpuBackend(int device, bool full = false)
      : MockBackend(TierType::HBM), device_(device), full_(full) {}

  size_t BufferCount() const override { return 1; }
  TransferRef BufferRef(uint32_t /*buffer_index*/) const override {
    return TransferRef::HostBytes(const_cast<char*>(&anchor_), 1, mori::io::MemoryLocationType::GPU,
                                  device_);
  }
  std::vector<AllocateResult> BatchAllocate(const std::vector<AllocateRequest>& entries) override {
    if (!full_) return MockBackend::BatchAllocate(entries);
    std::vector<AllocateResult> results(entries.size());
    for (auto& result : results) result.outcome = AllocateOutcome::kFailedNoSpace;
    return results;
  }

 private:
  int device_;
  bool full_;
  char anchor_ = 0;
};

// A policy that returns the same backends, in the order given, for every key.
class FixedOrderPolicy final : public PoolPolicy {
 public:
  explicit FixedOrderPolicy(std::vector<std::string> names) : names_(std::move(names)) {}
  std::vector<uint32_t> PutOrder(const BackendRegistry& backends,
                                 const PoolPlacementRequest&) const override {
    std::vector<uint32_t> order;
    for (const auto& name : names_) order.push_back(backends.BackendId(backends.Get(name)));
    return order;
  }
  std::vector<uint32_t> ReadOrder(const BackendRegistry& backends) const override {
    return AllBackendIds(backends);
  }

 private:
  std::vector<std::string> names_;
};

PoolPlacementRequest HbmPutFromGpu(std::string key, int device) {
  PoolPlacementRequest request = PutRequest(std::move(key));
  request.tier = TierType::HBM;
  request.preferred_device = device;
  return request;
}

// LocalCopyEngine whose next `failures` copies fail.
class FailingEngine final : public TransferEngine {
 public:
  explicit FailingEngine(int failures) : failures_(failures) {}
  void FailNext(int n) { failures_.store(n); }

  const char* Name() const override { return "failing"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return inner_.RegisterMemory(base, size, loc, device);
  }
  void Deregister(const TransferRef& ref) override { inner_.Deregister(ref); }
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return inner_.CanHandle(src, dst);
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items) const override {
    return inner_.CreatePlanBuilder(expected_items);
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    if (failures_.load() > 0) {
      failures_.fetch_sub(1);
      return nullptr;  // the copy never happened
    }
    return inner_.Submit(std::move(plans));
  }

 private:
  LocalCopyEngine inner_;
  std::atomic<int> failures_;
};

class BusyResolveBackend final : public MockBackend {
 public:
  explicit BusyResolveBackend(TierType tier) : MockBackend(tier) {}

  std::vector<ResolvedEntry> BatchResolve(
      const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs = false,
      ResolveReader reader = ResolveReader::kRemote,
      const std::vector<ObjectExtent>* extents = nullptr) override {
    if (!busy_) {
      return MockBackend::BatchResolve(keys, include_descs, allow_file_refs, reader, extents);
    }
    std::vector<ResolvedEntry> results(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      if (Contains(keys[i])) results[i].outcome = ResolveOutcome::kBusy;
    }
    return results;
  }

  void SetBusy(bool busy) { busy_ = busy; }

 private:
  bool busy_ = true;
};

// Stands in for a slow migration target: parks inside the allocation a
// transition performs, so a test can observe the pool while bytes are moving.
class BlockingAllocateBackend final : public MockBackend {
 public:
  BlockingAllocateBackend(TierType tier, uint64_t page_size) : MockBackend(tier, page_size) {}

  std::vector<AllocateResult> BatchAllocate(const std::vector<AllocateRequest>& entries) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      entered_ = true;
    }
    cv_.notify_all();
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait_for(lock, std::chrono::seconds(5), [this] { return released_; });
    }
    std::vector<AllocateResult> results(entries.size());
    for (auto& result : results) result.outcome = AllocateOutcome::kFailedNoSpace;
    return results;
  }

  bool WaitUntilEntered() {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5), [this] { return entered_; });
  }

  void Release() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      released_ = true;
    }
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool entered_ = false;
  bool released_ = false;
};

// Parks one backend resolve so the test can prove PeerPool does not retain its
// peer-wide metadata lock while a medium performs slow IO.
class BlockingResolveBackend final : public MockBackend {
 public:
  explicit BlockingResolveBackend(TierType tier) : MockBackend(tier) {}

  std::vector<ResolvedEntry> BatchResolve(
      const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs = false,
      ResolveReader reader = ResolveReader::kRemote,
      const std::vector<ObjectExtent>* extents = nullptr) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      entered_ = true;
    }
    cv_.notify_all();
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait_for(lock, std::chrono::seconds(5), [this] { return released_; });
    }
    return MockBackend::BatchResolve(keys, include_descs, allow_file_refs, reader, extents);
  }

  bool WaitUntilEntered() {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5), [this] { return entered_; });
  }

  void Release() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      released_ = true;
    }
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool entered_ = false;
  bool released_ = false;
};

// Parks one backend commit, the step where an SSD medium writes the device.
class BlockingCommitBackend final : public MockBackend {
 public:
  explicit BlockingCommitBackend(TierType tier) : MockBackend(tier) {}

  std::vector<CommitResult> BatchCommit(const std::vector<CommitRequest>& entries) override {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      entered_ = true;
      cv_.notify_all();
      cv_.wait_for(lock, std::chrono::seconds(5), [this] { return released_; });
    }
    return MockBackend::BatchCommit(entries);
  }

  bool WaitUntilEntered() {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5), [this] { return entered_; });
  }

  void Release() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool entered_ = false;
  bool released_ = false;
};

TEST(PeerPool, DefaultPolicyPreservesTierOnlySelection) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram_a", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("dram_b", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  auto allocated = pool.BatchAllocate({PutRequest("k")}).front();
  ASSERT_EQ(allocated.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_EQ(allocated.backend_id, registry.BackendId(registry.Get("dram_a")));
}

TEST(PeerPool, PreservesBusyOwnerInsteadOfTurningItIntoAMiss) {
  BackendRegistry registry;
  auto backend = std::make_unique<BusyResolveBackend>(TierType::DRAM);
  auto* busy = backend.get();
  ASSERT_TRUE(registry.Register(std::move(backend)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  CommitKey(&pool, "busy-key");

  auto first = pool.BatchResolve({"busy-key"}, false);
  ASSERT_EQ(first.size(), 1u);
  EXPECT_FALSE(first[0].resolved.found);
  EXPECT_EQ(first[0].resolved.outcome, ResolveOutcome::kBusy);

  busy->SetBusy(false);
  auto second = pool.BatchResolve({"busy-key"}, false);
  ASSERT_TRUE(second[0].resolved.found);
  EXPECT_EQ(EffectiveResolveOutcome(second[0].resolved), ResolveOutcome::kFound);
}

TEST(PeerPool, NamedBackendCommitBuildsLogicalPlacement) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram_a", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("dram_b", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  auto allocated = pool.BatchAllocate({PutRequest("k", "dram_b")}).front();
  ASSERT_EQ(allocated.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  const uint32_t second_id = registry.BackendId(registry.Get("dram_b"));
  ASSERT_EQ(allocated.backend_id, second_id);

  PoolCommitRequest commit;
  commit.slot = PoolSlotRef{allocated.backend_id, allocated.allocation.slot_id};
  commit.key = "k";
  ASSERT_TRUE(pool.BatchCommit({commit}).front().commit.success);
  EXPECT_EQ(pool.PlacementBackend("k"), std::optional<uint32_t>{second_id});
  EXPECT_EQ(pool.PlacementCount(), 1u);

  auto resolved = pool.BatchResolve({"k"}, /*include_descs=*/false).front();
  ASSERT_TRUE(resolved.resolved.found);
  EXPECT_EQ(resolved.backend_id, second_id);

  // Logical dedup happens above the physical backends: asking another instance
  // for the same committed key must not create a second copy.
  auto duplicate = pool.BatchAllocate({PutRequest("k", "dram_a")}).front();
  EXPECT_EQ(duplicate.allocation.outcome, AllocateOutcome::kSuccessAlreadyExists);
  EXPECT_EQ(duplicate.backend_id, second_id);
  EXPECT_EQ(registry.Get("dram_a")->OwnedKeyCount(), 0u);

  auto evicted = pool.Evict({"k"}, PoolEvictMode::kReclaim);
  ASSERT_EQ(evicted.size(), 1u);
  EXPECT_EQ(evicted[0].bytes_freed, 64u);
  EXPECT_EQ(pool.PlacementCount(), 0u);
}

TEST(PeerPool, ResolveFallbackRepairsPlacementIndex) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram_a", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("dram_b", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  auto* second = registry.Get("dram_b");
  auto allocated = second->BatchAllocate({AllocateRequest{"recovered", 32}}).front();
  ASSERT_TRUE(second->BatchCommit({CommitRequest{allocated.slot_id, "recovered"}}).front().success);

  auto resolved = pool.BatchResolve({"recovered"}, /*include_descs=*/false).front();
  ASSERT_TRUE(resolved.resolved.found);
  const uint32_t second_id = registry.BackendId(second);
  EXPECT_EQ(resolved.backend_id, second_id);
  EXPECT_EQ(pool.PlacementBackend("recovered"), std::optional<uint32_t>{second_id});
}

TEST(PeerPool, ColdIndexDoesNotDuplicatePersistentKey) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram_a", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("dram_b", std::make_unique<MockBackend>(TierType::DRAM)));
  auto* second = registry.Get("dram_b");
  auto physical = second->BatchAllocate({AllocateRequest{"persistent", 32}}).front();
  ASSERT_TRUE(second->BatchCommit({CommitRequest{physical.slot_id, "persistent"}}).front().success);

  PeerPool pool(&registry, MakeSingleBackendPolicy());
  auto result = pool.BatchAllocate({PutRequest("persistent", "dram_a")}).front();
  EXPECT_EQ(result.allocation.outcome, AllocateOutcome::kSuccessAlreadyExists);
  EXPECT_EQ(result.backend_id, registry.BackendId(second));
  EXPECT_EQ(registry.Get("dram_a")->OwnedKeyCount(), 0u);
}

TEST(PeerPool, ClearDropsPhysicalAndLogicalState) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  auto allocated = pool.BatchAllocate({PutRequest("k")}).front();
  PoolCommitRequest commit;
  commit.slot = PoolSlotRef{allocated.backend_id, allocated.allocation.slot_id};
  commit.key = "k";
  ASSERT_TRUE(pool.BatchCommit({commit}).front().commit.success);
  ASSERT_EQ(pool.PlacementCount(), 1u);

  pool.ClearLocal();
  EXPECT_EQ(pool.PlacementCount(), 0u);
  EXPECT_EQ(registry.Get("dram")->OwnedKeyCount(), 0u);
}

// Answers BatchStillHolds by generation parity and records what it was asked.
class ParityStillHoldsBackend final : public MockBackend {
 public:
  explicit ParityStillHoldsBackend(TierType tier) : MockBackend(tier) {}

  std::vector<bool> BatchStillHolds(const std::vector<std::string>& keys,
                                    const std::vector<uint64_t>& generations) const override {
    ++calls;
    asked.insert(asked.end(), keys.begin(), keys.end());
    std::vector<bool> out(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) out[i] = generations[i] % 2 == 0;
    return out;
  }

  // Same answers, and a record that the readers said they were done.
  std::vector<bool> BatchFinishReads(const std::vector<std::string>& keys,
                                     const std::vector<uint64_t>& generations) override {
    finished.insert(finished.end(), keys.begin(), keys.end());
    return BatchStillHolds(keys, generations);
  }

  mutable int calls = 0;
  mutable std::vector<std::string> asked;
  std::vector<std::string> finished;
};

TEST(PeerPool, ValidateResolvedAsksEachNamedBackendOnce) {
  BackendRegistry registry;
  auto a = std::make_unique<ParityStillHoldsBackend>(TierType::DRAM);
  auto b = std::make_unique<ParityStillHoldsBackend>(TierType::DRAM);
  auto* pa = a.get();
  auto* pb = b.get();
  ASSERT_TRUE(registry.Register("dram_a", std::move(a)));
  ASSERT_TRUE(registry.Register("dram_b", std::move(b)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  const uint32_t ida = registry.BackendId(pa);
  const uint32_t idb = registry.BackendId(pb);

  // Answered by the backend the reader read from, not by whichever holds the
  // key now; a backend this peer does not have cannot vouch for anything.
  const auto valid = pool.ValidateResolved({ida, idb, ida, BackendRegistry::kMaxBackends, idb},
                                           {"a1", "b1", "a2", "x", "b2"}, {2, 2, 3, 2, 5});
  EXPECT_EQ(valid, (std::vector<bool>{true, true, false, false, false}));
  EXPECT_EQ(pa->calls, 1);
  EXPECT_EQ(pb->calls, 1);
  EXPECT_EQ(pa->asked, (std::vector<std::string>{"a1", "a2"}));
  EXPECT_EQ(pb->asked, (std::vector<std::string>{"b1", "b2"}));

  // Parallel vectors that disagree are a malformed request: nothing is vouched for.
  EXPECT_EQ(pool.ValidateResolved({ida}, {"a1", "a2"}, {2, 2}), (std::vector<bool>{false, false}));
  EXPECT_TRUE(pa->finished.empty()) << "a plain check must not end anyone's lease";
  EXPECT_TRUE(pb->finished.empty());
}

// With `release` the same call also tells each backend its reader is done,
// stale answers included: a reader is finished with a copy it has to drop too.
TEST(PeerPool, ValidateResolvedWithReleaseFinishesTheReadsOnEachBackend) {
  BackendRegistry registry;
  auto a = std::make_unique<ParityStillHoldsBackend>(TierType::DRAM);
  auto b = std::make_unique<ParityStillHoldsBackend>(TierType::DRAM);
  auto* pa = a.get();
  auto* pb = b.get();
  ASSERT_TRUE(registry.Register("dram_a", std::move(a)));
  ASSERT_TRUE(registry.Register("dram_b", std::move(b)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  const uint32_t ida = registry.BackendId(pa);
  const uint32_t idb = registry.BackendId(pb);

  const auto valid = pool.ValidateResolved({ida, idb, ida}, {"a1", "b1", "a2"}, {2, 2, 3},
                                           /*release=*/true);
  EXPECT_EQ(valid, (std::vector<bool>{true, true, false}));
  EXPECT_EQ(pa->finished, (std::vector<std::string>{"a1", "a2"}));
  EXPECT_EQ(pb->finished, (std::vector<std::string>{"b1"}));
}

TEST(PeerPool, BatchResultsRemainPositionalAcrossBackends) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram_a", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("dram_b", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  auto results = pool.BatchAllocate(
      {PutRequest("a", "dram_b"), PutRequest("bad", "missing"), PutRequest("b", "dram_a")});
  ASSERT_EQ(results.size(), 3u);
  EXPECT_EQ(results[0].backend_id, registry.BackendId(registry.Get("dram_b")));
  EXPECT_EQ(results[0].allocation.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_EQ(results[1].allocation.outcome, AllocateOutcome::kFailed);
  EXPECT_FALSE(results[1].in_flight);
  EXPECT_EQ(results[2].backend_id, registry.BackendId(registry.Get("dram_a")));
  EXPECT_EQ(results[2].allocation.outcome, AllocateOutcome::kSuccessAllocated);
}

TEST(PeerPool, ReservesDuplicateKeysUntilCommitOrAbort) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram_a", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("dram_b", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  auto results = pool.BatchAllocate({PutRequest("same", "dram_a"), PutRequest("same", "dram_b")});
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[0].allocation.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_EQ(results[1].allocation.outcome, AllocateOutcome::kFailed);
  EXPECT_TRUE(results[1].in_flight);

  ASSERT_TRUE(
      pool.BatchAbort({PoolSlotRef{results[0].backend_id, results[0].allocation.slot_id}}).front());
  auto retried = pool.BatchAllocate({PutRequest("same", "dram_b")}).front();
  EXPECT_EQ(retried.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_EQ(retried.backend_id, registry.BackendId(registry.Get("dram_b")));
}

TEST(PeerPool, CommitMustMatchReservedSlotAndKey) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  auto allocated = pool.BatchAllocate({PutRequest("reserved")}).front();
  PoolCommitRequest wrong;
  wrong.slot = PoolSlotRef{allocated.backend_id, allocated.allocation.slot_id};
  wrong.key = "different";
  EXPECT_FALSE(pool.BatchCommit({wrong}).front().commit.success);

  PoolCommitRequest correct = wrong;
  correct.key = "reserved";
  EXPECT_TRUE(pool.BatchCommit({correct}).front().commit.success);
  EXPECT_EQ(pool.PlacementBackend("reserved"), std::optional<uint32_t>{allocated.backend_id});
  EXPECT_FALSE(pool.PlacementBackend("different").has_value());
}

TEST(PeerPool, StalePlacementDoesNotSuppressNewAllocation) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram_a", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("dram_b", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  auto allocated = pool.BatchAllocate({PutRequest("stale", "dram_a")}).front();
  PoolCommitRequest commit;
  commit.slot = PoolSlotRef{allocated.backend_id, allocated.allocation.slot_id};
  commit.key = "stale";
  ASSERT_TRUE(pool.BatchCommit({commit}).front().commit.success);

  // Simulate physical state being cleared/recovered outside this process-local
  // index. Allocate validates the indexed backend before claiming a duplicate.
  registry.Get("dram_a")->ClearLocal();
  auto replacement = pool.BatchAllocate({PutRequest("stale", "dram_b")}).front();
  EXPECT_EQ(replacement.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_EQ(replacement.backend_id, registry.BackendId(registry.Get("dram_b")));
}

// One node with an HBM pool on each GPU: a key whose data is on GPU 2 goes to
// the pool on GPU 2, whatever its hash would have picked.
TEST(PeerPool, HbmPutGoesToThePoolOnTheSourceGpu) {
  BackendRegistry registry;
  for (int device = 0; device < 4; ++device) {
    ASSERT_TRUE(
        registry.Register("hbm@" + std::to_string(device), std::make_unique<GpuBackend>(device)));
  }
  LocalCopyEngine engine;
  PeerPool pool(&registry,
                OneTierPolicy(registry, {{"hbm@0", 1}, {"hbm@1", 1}, {"hbm@2", 1}, {"hbm@3", 1}}),
                &engine);

  std::vector<PoolPlacementRequest> from_gpu2, no_preference;
  for (size_t i = 0; i < 64; ++i) {
    from_gpu2.push_back(HbmPutFromGpu("on-source-" + std::to_string(i), 2));
    no_preference.push_back(HbmPutFromGpu("by-hash-" + std::to_string(i), -1));
  }
  const uint32_t on_gpu2 = registry.BackendId(registry.Get("hbm@2"));
  for (const auto& result : pool.BatchAllocate(from_gpu2)) {
    ASSERT_EQ(result.allocation.outcome, AllocateOutcome::kSuccessAllocated);
    EXPECT_EQ(result.backend_id, on_gpu2);
  }
  // Without a source GPU the keys still spread by hash.
  size_t elsewhere = 0;
  for (const auto& result : pool.BatchAllocate(no_preference)) {
    ASSERT_EQ(result.allocation.outcome, AllocateOutcome::kSuccessAllocated);
    if (result.backend_id != on_gpu2) ++elsewhere;
  }
  EXPECT_GT(elsewhere, 0u);
}

// The pool on the source GPU is a preference, not a requirement.
TEST(PeerPool, HbmPutFallsBackWhenThePoolOnTheSourceGpuIsFull) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("hbm@0", std::make_unique<GpuBackend>(0)));
  ASSERT_TRUE(registry.Register("hbm@1", std::make_unique<GpuBackend>(1, /*full=*/true)));
  LocalCopyEngine engine;
  PeerPool pool(&registry, OneTierPolicy(registry, {{"hbm@0", 1}, {"hbm@1", 1}}), &engine);

  auto result = pool.BatchAllocate({HbmPutFromGpu("spills", 1)}).front();
  EXPECT_EQ(result.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_EQ(result.backend_id, registry.BackendId(registry.Get("hbm@0")));
}

// It reorders equals only: a pool the policy put behind another medium stays
// behind it.
TEST(PeerPool, SourceGpuDoesNotLiftAPoolOverAnEarlierMedium) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("hbm@1", std::make_unique<GpuBackend>(1)));
  PeerPool pool(&registry,
                std::make_unique<FixedOrderPolicy>(std::vector<std::string>{"dram", "hbm@1"}));

  auto result = pool.BatchAllocate({HbmPutFromGpu("stays", 1)}).front();
  EXPECT_EQ(result.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_EQ(result.backend_id, registry.BackendId(registry.Get("dram")));
}

TEST(TieredPlacementPolicy, SmallObjectsSkipMembersWithMinObjectSize) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("ssd", std::make_unique<MockBackend>(TierType::SSD)));
  auto compiled = LogicalTierGraph::Compile(
      {LogicalTierConfig{{{"dram", 1}, {"ssd", 1000, 64 << 10}}}}, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  const uint32_t dram = registry.BackendId(registry.Get("dram"));
  const uint32_t ssd = registry.BackendId(registry.Get("ssd"));
  for (int i = 0; i < 32; ++i) {
    const std::string key = "small-" + std::to_string(i);
    EXPECT_EQ(compiled.graph->PutOrder(key, 4096), (std::vector<uint32_t>{dram, ssd}));
    // Large and unknown sizes keep the plain weighted order.
    EXPECT_EQ(compiled.graph->PutOrder(key, 1 << 20), compiled.graph->PutOrder(key));
  }
}

// The members of a tier share new keys by weight, and a key always hashes to
// the same member, so a retry lands where the first attempt did.
TEST(TieredPlacementPolicy, SharesKeysByWeightAndKeepsAKeyOnOneMember) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram_a", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("dram_b", std::make_unique<MockBackend>(TierType::DRAM)));
  auto policy = OneTierPolicy(registry, {{"dram_a", 3}, {"dram_b", 7}});

  const uint32_t dram_a = registry.BackendId(registry.Get("dram_a"));
  const uint32_t dram_b = registry.BackendId(registry.Get("dram_b"));
  size_t on_a = 0;
  size_t on_b = 0;
  for (size_t i = 0; i < 10000; ++i) {
    auto request = PutRequest("weighted-" + std::to_string(i * 2654435761ULL));
    auto order = policy->PutOrder(registry, request);
    ASSERT_FALSE(order.empty());
    if (order.front() == dram_a) ++on_a;
    if (order.front() == dram_b) ++on_b;
  }

  EXPECT_EQ(on_a + on_b, 10000u);
  EXPECT_NEAR(static_cast<double>(on_a) / 10000.0, 0.3, 0.03);

  auto repeated = PutRequest("stable-key");
  auto first = policy->PutOrder(registry, repeated);
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(policy->PutOrder(registry, repeated), first);
  }
}

TEST(TieredPlacementPolicy, AdvertisesLowestMinObjectSizePerTier) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("ssd", std::make_unique<MockBackend>(TierType::SSD)));
  auto mixed =
      LogicalTierGraph::Compile({LogicalTierConfig{{{"dram", 1}, {"ssd", 1, 64 << 10}}}}, registry);
  auto ssd_only = LogicalTierGraph::Compile({LogicalTierConfig{{{"ssd", 1, 64 << 10}}}}, registry);
  ASSERT_TRUE(mixed.ok() && ssd_only.ok());
  EXPECT_EQ(mixed.graph->CapacitySnapshot().begin()->second.min_object_bytes, 0u);
  EXPECT_EQ(ssd_only.graph->CapacitySnapshot().begin()->second.min_object_bytes, 64u << 10);
}

TEST(TieredPlacementPolicy, RejectsTierGraphWithoutTransferEngine) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("only", std::make_unique<MockBackend>(TierType::DRAM)));
  auto compiled = LogicalTierGraph::Compile({LogicalTierConfig{{{"only", 1}}}}, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  EXPECT_THROW(PeerPool(&registry, MakeTieredPlacementPolicy(compiled.graph)),
               std::invalid_argument);
}

TEST(TieredPlacementPolicy, IgnoresPhysicalRouteAndSpillsToConfiguredTarget) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("hot", std::make_unique<NoSpaceBackend>(TierType::HBM)));
  ASSERT_TRUE(registry.Register("cold", std::make_unique<MockBackend>(TierType::SSD)));
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  auto request = PutRequest("spill");
  request.tier = TierType::DRAM;
  auto result = pool.BatchAllocate({request}).front();
  EXPECT_EQ(result.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_EQ(result.backend_id, registry.BackendId(registry.Get("cold")));
}

TEST(TieredPlacementPolicy, HonorsExplicitLogicalTierAndTagsEvents) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("hot", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("cold", std::make_unique<MockBackend>(TierType::DRAM)));
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  auto allocation = CommitKey(&pool, "named", {}, "cold");
  ASSERT_EQ(allocation.backend_id, registry.BackendId(registry.Get("cold")));

  auto events = pool.DrainPendingEvents();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events.front().logical_tier, "cold");
  auto capacities = pool.LogicalTierCapacities();
  EXPECT_TRUE(capacities.count("hot"));
  EXPECT_TRUE(capacities.count("cold"));
}

TEST(PeerPool, OnEvictMigratesBytesToConfiguredBackend) {
  constexpr uint64_t kPageSize = 64;
  GatedEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 2);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 2);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  auto allocation = pool.BatchAllocate({PutRequest("move")}).front();
  ASSERT_EQ(allocation.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  auto source_ref = registry.Get("hot")->BufferRef(allocation.allocation.pages[0].buffer_index);
  ASSERT_TRUE(source_ref.HasHostPtr());
  const std::string payload(64, 'x');
  std::memcpy(static_cast<char*>(source_ref.host_ptr) +
                  allocation.allocation.pages[0].page_index * kPageSize,
              payload.data(), payload.size());
  ASSERT_TRUE(pool.BatchCommit({PoolCommitRequest{
                                   {allocation.backend_id, allocation.allocation.slot_id}, "move"}})
                  .front()
                  .commit.success);

  // Evict returns while the copy is held, and does not queue it twice.
  auto evicted = pool.Evict({"move"}, PoolEvictMode::kReclaim);
  ASSERT_EQ(evicted.size(), 1u);
  EXPECT_EQ(evicted.front().outcome, PoolEvictOutcome::kDemotionQueued);
  EXPECT_EQ(evicted.front().bytes_freed, 0u);
  ASSERT_TRUE(engine.WaitForHeld(1)) << "the demotion never reached the copy";
  EXPECT_TRUE(registry.Get("hot")->Contains("move"));
  EXPECT_EQ(pool.Evict({"move"}, PoolEvictMode::kReclaim).front().outcome,
            PoolEvictOutcome::kInFlight);

  engine.Release();
  ASSERT_TRUE(WaitForKeyGone(&registry, "hot", "move"));
  EXPECT_TRUE(registry.Get("cold")->Contains("move"));
  EXPECT_EQ(pool.PlacementBackend("move"),
            std::optional<uint32_t>{registry.BackendId(registry.Get("cold"))});

  auto resolved = pool.BatchResolve({"move"}, false).front();
  ASSERT_TRUE(resolved.resolved.found);
  auto target_ref = registry.Get("cold")->BufferRef(resolved.resolved.pages[0].buffer_index);
  ASSERT_TRUE(target_ref.HasHostPtr());
  EXPECT_EQ(std::string(static_cast<char*>(target_ref.host_ptr) +
                            resolved.resolved.pages[0].page_index * kPageSize,
                        payload.size()),
            payload);
}

TEST(PeerPool, EvictionRetryDrainsLeasedSourceWithoutDeletingTarget) {
  constexpr uint64_t kPageSize = 64;
  // Outlives the queued demotion, so its source delete is refused.
  constexpr auto kLease = std::chrono::milliseconds(300);
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 2, kLease);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 2, kLease);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  CommitKey(&pool, "leased");
  ASSERT_TRUE(registry.Get("hot")->BatchResolve({"leased"}, false).front().found);

  auto first = pool.Evict({"leased"}, PoolEvictMode::kReclaim);
  ASSERT_EQ(first.front().bytes_freed, 0u);
  ASSERT_TRUE(WaitForKey(&registry, "cold", "leased"));
  EXPECT_TRUE(registry.Get("hot")->Contains("leased")) << "the lease did not hold the source";

  std::this_thread::sleep_for(kLease + std::chrono::milliseconds(50));
  auto retry = pool.Evict({"leased"}, PoolEvictMode::kReclaim);
  EXPECT_EQ(retry.front().bytes_freed, 64u);
  EXPECT_FALSE(registry.Get("hot")->Contains("leased"));
  EXPECT_TRUE(registry.Get("cold")->Contains("leased"));
}

TEST(PeerPool, DiscardDeletesInsteadOfDemoting) {
  constexpr uint64_t kPageSize = 64;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 2);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 2);
  // The same on_evict topology that demotes under kReclaim.
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  CommitKey(&pool, "gone");

  auto discarded = pool.Evict({"gone"}, PoolEvictMode::kDiscard);
  ASSERT_EQ(discarded.size(), 1u);
  EXPECT_EQ(discarded.front().bytes_freed, 64u);
  EXPECT_FALSE(registry.Get("hot")->Contains("gone"));
  EXPECT_FALSE(registry.Get("cold")->Contains("gone"));
  EXPECT_EQ(pool.PlacementCount(), 0u);
}

// BatchRemove's contract: a discard frees what nobody reads and leaves a copy
// under a read lease to eviction.
TEST(PeerPool, DiscardLeavesALeasedCopy) {
  constexpr uint64_t kPageSize = 64;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kPageSize, 4);
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  CommitKey(&pool, "free");
  CommitKey(&pool, "leased");
  // The read holds its copy for kNoExpiry.
  ASSERT_TRUE(registry.Get("dram")->BatchResolve({"leased"}, false).front().found);

  auto results = pool.Evict({"free", "leased", "missing"}, PoolEvictMode::kDiscard);
  ASSERT_EQ(results.size(), 3u);
  EXPECT_EQ(results[0].outcome, PoolEvictOutcome::kFreed);
  EXPECT_EQ(results[1].outcome, PoolEvictOutcome::kNone);
  EXPECT_EQ(results[2].outcome, PoolEvictOutcome::kNone);
  EXPECT_FALSE(registry.Get("dram")->Contains("free"));
  EXPECT_TRUE(registry.Get("dram")->Contains("leased"));
}

// Copy-promotes `key`: both media hold it, the placement is the hot copy, and
// the read's lease on the hot copy has lapsed.
void PromoteByCopy(PeerPool* pool, BackendRegistry* registry, const std::string& key) {
  auto request = PutRequest(key);
  request.logical_tier = "cold";
  auto allocation = pool->BatchAllocate({request}).front();
  ASSERT_EQ(allocation.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_TRUE(pool->BatchCommit({PoolCommitRequest{
                                    {allocation.backend_id, allocation.allocation.slot_id}, key}})
                  .front()
                  .commit.success);
  ASSERT_TRUE(pool->BatchResolve({key}, false).front().resolved.found);
  ASSERT_TRUE(registry->Get("hot")->Contains(key));
  ASSERT_TRUE(registry->Get("cold")->Contains(key));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

std::shared_ptr<const LogicalTierGraph> CopyPromotingHotCold(BackendRegistry* registry) {
  auto tiers = HotColdTiers(PoolOffloadTrigger::kOnEvict);
  tiers.back().promote_trigger = PoolPromoteTrigger::kOnRead;
  tiers.back().promote_mode = PoolTransitionMode::kCopy;
  auto compiled = LogicalTierGraph::Compile(tiers, *registry);
  EXPECT_TRUE(compiled.ok()) << compiled.error;
  return compiled.graph;
}

TEST(PeerPool, TierScopedEvictFreesOnlyThatMediumsCopy) {
  constexpr uint64_t kPageSize = 64;
  constexpr auto kShortLease = std::chrono::milliseconds(1);
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 4, kShortLease);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 4, kShortLease);
  PeerPool pool(&registry, MakeTieredPlacementPolicy(CopyPromotingHotCold(&registry)), &engine);
  const uint32_t hot = registry.BackendId(registry.Get("hot"));
  const uint32_t cold = registry.BackendId(registry.Get("cold"));
  PromoteByCopy(&pool, &registry, "a");
  PromoteByCopy(&pool, &registry, "b");

  // SSD scope: only the SSD copy goes; the promoted DRAM copy keeps serving.
  auto evicted = pool.Evict({PoolEvictRequest{"a", TierType::SSD}}, PoolEvictMode::kReclaim);
  EXPECT_EQ(evicted.front().bytes_freed, 64u);
  EXPECT_FALSE(registry.Get("cold")->Contains("a"));
  EXPECT_TRUE(registry.Get("hot")->Contains("a"));
  EXPECT_EQ(pool.PlacementBackend("a"), std::optional<uint32_t>{hot});

  // DRAM scope: cold already holds the key, so DRAM frees without a copy.
  evicted = pool.Evict({PoolEvictRequest{"b", TierType::DRAM}}, PoolEvictMode::kReclaim);
  EXPECT_EQ(evicted.front().outcome, PoolEvictOutcome::kDemotionQueued);
  ASSERT_TRUE(WaitForKeyGone(&registry, "hot", "b"));
  EXPECT_EQ(pool.PlacementBackend("b"), std::optional<uint32_t>{cold});
  EXPECT_TRUE(pool.BatchResolve({"b"}, false).front().resolved.found);
}

TEST(PeerPool, ScopedEvictFreesOnlyTheNamedCopy) {
  // The same key on two DRAM instances.
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram_a", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("dram_b", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  for (const char* name : {"dram_a", "dram_b"}) {
    auto* backend = registry.Get(name);
    auto allocated = backend->BatchAllocate({AllocateRequest{"k", 32}}).front();
    ASSERT_TRUE(backend->BatchCommit({CommitRequest{allocated.slot_id, "k"}}).front().success);
  }

  // A tier with no copy (stale master metadata) frees nothing.
  auto evicted = pool.Evict({PoolEvictRequest{"k", TierType::SSD}}, PoolEvictMode::kReclaim);
  EXPECT_EQ(evicted.front().bytes_freed, 0u);

  // A backend scope frees only that instance.
  PoolEvictRequest request;
  request.key = "k";
  request.backend_id = registry.BackendId(registry.Get("dram_b"));
  evicted = pool.Evict({request}, PoolEvictMode::kReclaim);
  EXPECT_EQ(evicted.front().bytes_freed, 32u);
  EXPECT_TRUE(registry.Get("dram_a")->Contains("k"));
  EXPECT_FALSE(registry.Get("dram_b")->Contains("k"));
}

TEST(PeerPool, ReclaimDemotesOnAWatermarkTierToo) {
  // Reclaim demotes whenever the tier has a downstream, whatever its trigger.
  constexpr uint64_t kPageSize = 64;
  LocalCopyEngine engine;
  BackendRegistry registry;
  // One key stays far under the watermark, so only the explicit evict moves it.
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 16);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 16);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kWatermark), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  CommitKey(&pool, "k");

  auto evicted = pool.Evict({PoolEvictRequest{"k", TierType::DRAM}}, PoolEvictMode::kReclaim);
  EXPECT_EQ(evicted.front().outcome, PoolEvictOutcome::kDemotionQueued);
  // Runs although the tier is far under its own watermark.
  ASSERT_TRUE(WaitForKeyGone(&registry, "hot", "k"));
  EXPECT_TRUE(registry.Get("cold")->Contains("k"))
      << "a watermark tier deleted instead of demoting";
}

TEST(PeerPool, DemotionWithNoRoomDownstreamDropsTheCopy) {
  // Reclaim still frees the tier when the tier below is full (cold: one page).
  constexpr uint64_t kPageSize = 4096;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 4);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 1);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  pool.SetEvictDemotionRetryBudgetForTest(std::chrono::milliseconds{50});
  // Fill cold's only page directly.
  auto* cold = registry.Get("cold");
  auto filler = cold->BatchAllocate({AllocateRequest{"filler", kPageSize}}).front();
  ASSERT_EQ(filler.outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_TRUE(cold->BatchCommit({CommitRequest{filler.slot_id, "filler"}}).front().success);
  CommitKey(&pool, "k");

  // The worker finds no room downstream and drops the copy.
  auto evicted = pool.Evict({PoolEvictRequest{"k", TierType::DRAM}}, PoolEvictMode::kReclaim);
  EXPECT_EQ(evicted.front().outcome, PoolEvictOutcome::kDemotionQueued);
  ASSERT_TRUE(WaitForKeyGone(&registry, "hot", "k")) << "a failed demotion left the copy in place";
  EXPECT_FALSE(cold->Contains("k"));
  EXPECT_TRUE(cold->Contains("filler"));
  EXPECT_FALSE(pool.PlacementBackend("k").has_value());
  EXPECT_EQ(pool.TransitionMetrics().dropped, 1u);
}

// A demotion copy that fails is retried, since the evicted copy is the only
// one; it is dropped only once the retry budget runs out, so the tier frees.
TEST(PeerPool, AFailedDemotionIsRetriedUntilItsBudgetRunsOut) {
  constexpr uint64_t kPageSize = 4096;
  FailingEngine engine(/*failures=*/0);
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 4);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 4);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  CommitKey(&pool, "a");
  CommitKey(&pool, "b");

  engine.FailNext(2);  // the first two copies fail; the third lands
  auto evicted = pool.Evict({PoolEvictRequest{"a", TierType::DRAM}}, PoolEvictMode::kReclaim);
  EXPECT_EQ(evicted.front().outcome, PoolEvictOutcome::kDemotionQueued);
  ASSERT_TRUE(WaitForKeyGone(&registry, "hot", "a"));
  EXPECT_TRUE(registry.Get("cold")->Contains("a")) << "dropped, not demoted";
  EXPECT_EQ(pool.TransitionMetrics().dropped, 0u);
  EXPECT_GE(pool.TransitionMetrics().failed, 2u) << "the failed attempts still count";
  EXPECT_GE(pool.TransitionMetrics().retried, 2u);

  pool.SetEvictDemotionRetryBudgetForTest(std::chrono::milliseconds{50});
  engine.FailNext(1000000);  // every copy fails
  pool.Evict({PoolEvictRequest{"b", TierType::DRAM}}, PoolEvictMode::kReclaim);
  ASSERT_TRUE(WaitForKeyGone(&registry, "hot", "b"));
  EXPECT_FALSE(registry.Get("cold")->Contains("b"));
  EXPECT_FALSE(pool.PlacementBackend("b").has_value());
  EXPECT_EQ(pool.TransitionMetrics().dropped, 1u);
}

// No space at the target (an SSD whose staging is full of reads) is waited
// out, not a reason to drop the only copy.
TEST(PeerPool, ADemotionWaitsOutATargetWithNoRoomForNow) {
  constexpr uint64_t kPageSize = 4096;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 4);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 1);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* cold = registry.Get("cold");
  auto filler = cold->BatchAllocate({AllocateRequest{"filler", kPageSize}}).front();
  ASSERT_EQ(filler.outcome, AllocateOutcome::kSuccessAllocated);  // cold's only page, pending
  CommitKey(&pool, "k");

  pool.Evict({PoolEvictRequest{"k", TierType::DRAM}}, PoolEvictMode::kReclaim);
  std::this_thread::sleep_for(std::chrono::milliseconds{100});
  EXPECT_TRUE(registry.Get("hot")->Contains("k")) << "dropped while the target was only busy";

  cold->BatchAbort({filler.slot_id});  // the pressure clears
  ASSERT_TRUE(WaitForKeyGone(&registry, "hot", "k"));
  EXPECT_TRUE(cold->Contains("k"));
  EXPECT_EQ(pool.TransitionMetrics().dropped, 0u);
}

TEST(PeerPool, WatermarkMigratesCommittedKey) {
  // Unlike the other tier tests, this one asserts on utilization, so the owned
  // buffer must be a whole number of host allocation granules: a smaller
  // request is rounded up by the memory source, and PageBackend adopts the
  // size it actually got, which would put utilization far below the watermark.
  constexpr uint64_t kPageSize = 4096;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 2);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 2);
  // Fails loudly if the granularity assumption above ever stops holding.
  ASSERT_EQ(registry.Get("hot")->Capacity().total_bytes, 2 * kPageSize);

  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kWatermark), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  CommitKey(&pool, "watermark");
  EXPECT_TRUE(WaitForKey(&registry, "cold", "watermark"));
  EXPECT_FALSE(registry.Get("hot")->Contains("watermark"));
}

TEST(PeerPool, WatermarkFollowsTheFullestMemberOfAMixedTier) {
  constexpr uint64_t kPageSize = 4096;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "small", TierType::DRAM, kPageSize, 2);
  RegisterPageBackend(&registry, &engine, "large", TierType::DRAM, kPageSize, 64);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 64);

  LogicalTierConfig parallel;
  parallel.members = {{"small", 1}, {"large", 1}};
  parallel.offload_to = {"cold"};
  parallel.trigger = PoolOffloadTrigger::kWatermark;
  parallel.high_watermark = 0.4;
  parallel.low_watermark = 0.2;
  auto compiled = LogicalTierGraph::Compile(
      {parallel, LogicalTierConfig{{{"cold", 1}}, {}, PoolOffloadTrigger::kOnEvict}}, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  // One page on each member. Aggregated over the tier that is ~3% used, so an
  // averaged watermark would never fire, yet "small" is half full.
  CommitKey(&pool, "on_large", "large");
  CommitKey(&pool, "on_small", "small");

  EXPECT_TRUE(WaitForKey(&registry, "cold", "on_small"));
  EXPECT_FALSE(registry.Get("small")->Contains("on_small"));
  // The roomy member is not under pressure, so its key must stay put.
  EXPECT_TRUE(registry.Get("large")->Contains("on_large"));
  EXPECT_FALSE(registry.Get("cold")->Contains("on_large"));
}

TEST(PeerPool, MigrationDoesNotBlockConcurrentPoolOperations) {
  constexpr uint64_t kPageSize = 4096;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 2);
  auto cold = std::make_unique<BlockingAllocateBackend>(TierType::SSD, kPageSize);
  auto* blocking = cold.get();
  ASSERT_TRUE(registry.Register("cold", std::move(cold)));

  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kWatermark), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  CommitKey(&pool, "blocked");
  ASSERT_TRUE(blocking->WaitUntilEntered());

  // The transition is parked mid-copy. An unrelated resolve must not wait for
  // it, which is only true while the copy runs without the pool lock.
  auto concurrent = std::async(std::launch::async,
                               [&] { return pool.BatchResolve({"unrelated"}, false).size(); });
  EXPECT_EQ(concurrent.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  blocking->Release();
  EXPECT_EQ(concurrent.get(), 1u);
}

TEST(PeerPool, SlowResolveDoesNotBlockUnrelatedPreferredBackend) {
  BackendRegistry registry;
  auto slow = std::make_unique<BlockingResolveBackend>(TierType::SSD);
  auto* blocking = slow.get();
  ASSERT_TRUE(registry.Register("slow", std::move(slow)));
  ASSERT_TRUE(registry.Register("fast", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  CommitKey(&pool, "fast-key", "fast");

  auto slow_resolve =
      std::async(std::launch::async, [&] { return pool.BatchResolve({"missing"}, false); });
  ASSERT_TRUE(blocking->WaitUntilEntered());

  // The preferred placement resolves entirely on the fast backend. It must
  // not queue behind unrelated IO already running on another medium.
  auto fast_resolve =
      std::async(std::launch::async, [&] { return pool.BatchResolve({"fast-key"}, false); });
  const auto status = fast_resolve.wait_for(std::chrono::seconds(2));
  blocking->Release();

  EXPECT_EQ(status, std::future_status::ready);
  auto fast_result = fast_resolve.get();
  ASSERT_EQ(fast_result.size(), 1u);
  EXPECT_TRUE(fast_result.front().resolved.found);
  EXPECT_EQ(slow_resolve.get().size(), 1u);
}

TEST(PeerPool, SlowCommitDoesNotBlockLookupsOrReads) {
  BackendRegistry registry;
  auto slow = std::make_unique<BlockingCommitBackend>(TierType::DRAM);
  auto* blocking = slow.get();
  ASSERT_TRUE(registry.Register("slow", std::move(slow)));
  ASSERT_TRUE(registry.Register("fast", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  CommitKey(&pool, "fast-key", "fast");

  auto allocation = pool.BatchAllocate({PutRequest("slow-key", "slow")}).front();
  ASSERT_EQ(allocation.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  auto commit = std::async(std::launch::async, [&] {
    return pool.BatchCommit(
        {PoolCommitRequest{{allocation.backend_id, allocation.allocation.slot_id}, "slow-key"}});
  });
  ASSERT_TRUE(blocking->WaitUntilEntered());

  auto lookups = std::async(std::launch::async, [&] {
    return std::make_tuple(pool.BatchContains({"fast-key"}), pool.BatchResolve({"fast-key"}, false),
                           pool.BatchAllocate({PutRequest("slow-key", "slow")}).front());
  });
  const auto status = lookups.wait_for(std::chrono::seconds(2));
  blocking->Release();

  EXPECT_EQ(status, std::future_status::ready);
  const auto [contains, resolved, second_put] = lookups.get();
  EXPECT_TRUE(contains.front());
  EXPECT_TRUE(resolved.front().resolved.found);
  EXPECT_TRUE(second_put.in_flight);  // the committing key stays reserved
  EXPECT_TRUE(commit.get().front().commit.success);
  EXPECT_EQ(pool.PlacementBackend("slow-key"),
            std::optional<uint32_t>{registry.BackendId(registry.Get("slow"))});
}

TEST(PeerPool, ResolveMissDoesNotEraseConcurrentCommit) {
  BackendRegistry registry;
  auto slow = std::make_unique<BlockingResolveBackend>(TierType::SSD);
  auto* blocking = slow.get();
  ASSERT_TRUE(registry.Register("slow", std::move(slow)));
  ASSERT_TRUE(registry.Register("fast", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  auto stale_resolve =
      std::async(std::launch::async, [&] { return pool.BatchResolve({"raced"}, false); });
  ASSERT_TRUE(blocking->WaitUntilEntered());

  auto concurrent_commit = std::async(std::launch::async, [&] {
    auto allocation = pool.BatchAllocate({PutRequest("raced", "fast")}).front();
    bool committed = false;
    if (allocation.allocation.outcome == AllocateOutcome::kSuccessAllocated) {
      committed =
          pool.BatchCommit({PoolCommitRequest{
                               {allocation.backend_id, allocation.allocation.slot_id}, "raced"}})
              .front()
              .commit.success;
    }
    return std::make_pair(allocation, committed);
  });
  const auto status = concurrent_commit.wait_for(std::chrono::seconds(2));
  blocking->Release();

  EXPECT_EQ(status, std::future_status::ready);
  const auto [allocation, committed] = concurrent_commit.get();
  EXPECT_TRUE(committed);
  EXPECT_EQ(allocation.backend_id, registry.BackendId(registry.Get("fast")));
  EXPECT_EQ(stale_resolve.get().size(), 1u);
  EXPECT_EQ(pool.PlacementBackend("raced"),
            std::optional<uint32_t>{registry.BackendId(registry.Get("fast"))});
}

TEST(PeerPool, ClearWaitsForInFlightResolveAndLeavesNoStalePlacement) {
  BackendRegistry registry;
  auto backend = std::make_unique<BlockingResolveBackend>(TierType::DRAM);
  auto* blocking = backend.get();
  ASSERT_TRUE(registry.Register("dram", std::move(backend)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  CommitKey(&pool, "clear-race", "dram");

  auto resolve =
      std::async(std::launch::async, [&] { return pool.BatchResolve({"clear-race"}, false); });
  ASSERT_TRUE(blocking->WaitUntilEntered());

  auto clear = std::async(std::launch::async, [&] { pool.ClearLocal(); });
  EXPECT_EQ(clear.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
  blocking->Release();

  ASSERT_TRUE(resolve.get().front().resolved.found);
  clear.get();
  EXPECT_EQ(pool.PlacementBackend("clear-race"), std::nullopt);
  EXPECT_FALSE(registry.Get("dram")->Contains("clear-race"));
}

TEST(PeerPool, ReadPromotesColdKeyWithoutDeletingSource) {
  constexpr uint64_t kPageSize = 64;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 2);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 2);
  std::atomic<int> dram_changes{0};
  registry.Get("hot")->SetChangeHook([&](const auto& keys) {
    if (!keys.empty()) EXPECT_EQ(keys, (std::vector<std::string>{"promote"}));
    ++dram_changes;
  });

  auto tiers = HotColdTiers(PoolOffloadTrigger::kOnEvict);
  tiers.back().promote_trigger = PoolPromoteTrigger::kOnRead;
  auto compiled = LogicalTierGraph::Compile(tiers, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  CommitKey(&pool, "promote", {}, "cold");
  EXPECT_EQ(dram_changes.load(), 0);
  ASSERT_TRUE(pool.BatchResolve({"promote"}, false).front().resolved.found);

  EXPECT_TRUE(WaitForKey(&registry, "hot", "promote"));
  EXPECT_TRUE(registry.Get("cold")->Contains("promote"));
  EXPECT_EQ(dram_changes.load(), 1);  // Promotion wakes the DRAM Indexer reporter.
  pool.ClearLocal();                  // drains the in-flight copy
  // Only the source is charged the read, not the target's post-write pin.
  const TierTransitionMetrics moves = pool.TransitionMetrics();
  EXPECT_EQ(moves.read_bytes, (std::map<std::string, uint64_t>{{"SSD", 64}}));
  EXPECT_EQ(moves.write_bytes, (std::map<std::string, uint64_t>{{"DRAM", 64}}));
}

// The on_hits trigger, which is what made promote_trigger a key-value policy
// rather than a boolean. The threshold has to be counted per key, so one key
// crossing it must not carry another one along, and the count must not survive
// the promotion it caused.
TEST(PeerPool, ReadPromotesOnlyAfterConfiguredHitCount) {
  constexpr uint64_t kPageSize = 64;
  constexpr uint32_t kHits = 3;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 4);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 4);

  auto tiers = HotColdTiers(PoolOffloadTrigger::kOnEvict);
  tiers.back().promote_trigger = PoolPromoteTrigger::kOnHits;
  tiers.back().promote_hits = kHits;
  auto compiled = LogicalTierGraph::Compile(tiers, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  CommitKey(&pool, "warm", {}, "cold");
  CommitKey(&pool, "bystander", {}, "cold");

  // Below the threshold the reads still have to be served, from the cold tier,
  // while the count builds up.
  for (uint32_t read = 1; read < kHits; ++read) {
    ASSERT_TRUE(pool.BatchResolve({"warm"}, false).front().resolved.found) << read;
  }
  EXPECT_FALSE(registry.Get("hot")->Contains("warm"))
      << "promoted after " << kHits - 1 << " reads, below the threshold of " << kHits;

  ASSERT_TRUE(pool.BatchResolve({"warm"}, false).front().resolved.found);
  EXPECT_TRUE(WaitForKey(&registry, "hot", "warm"));

  // The other cold key was read zero times and must not have been dragged along
  // by a count kept per tier instead of per key.
  EXPECT_FALSE(registry.Get("hot")->Contains("bystander"));
  EXPECT_TRUE(registry.Get("cold")->Contains("bystander"));
}

// The move half of promote_mode: the source goes away and the bytes survive
// the hop, since the promoted copy is then the only one.
TEST(PeerPool, ReadPromotesWithMoveDropsSourceAndKeepsBytes) {
  constexpr uint64_t kPageSize = 64;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 2);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 2);

  auto tiers = HotColdTiers(PoolOffloadTrigger::kOnEvict);
  tiers.back().promote_trigger = PoolPromoteTrigger::kOnRead;
  tiers.back().promote_mode = PoolTransitionMode::kMove;
  auto compiled = LogicalTierGraph::Compile(tiers, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  // Placed straight onto cold and written through its own page, so the payload
  // the promotion has to carry is known rather than incidental.
  auto request = PutRequest("moved");
  request.logical_tier = "cold";
  auto allocation = pool.BatchAllocate({request}).front();
  ASSERT_EQ(allocation.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_EQ(allocation.backend_id, registry.BackendId(registry.Get("cold")));
  auto source_ref = registry.Get("cold")->BufferRef(allocation.allocation.pages[0].buffer_index);
  ASSERT_TRUE(source_ref.HasHostPtr());
  const std::string payload(kPageSize, 'm');
  std::memcpy(static_cast<char*>(source_ref.host_ptr) +
                  allocation.allocation.pages[0].page_index * kPageSize,
              payload.data(), payload.size());
  ASSERT_TRUE(
      pool.BatchCommit(
              {PoolCommitRequest{{allocation.backend_id, allocation.allocation.slot_id}, "moved"}})
          .front()
          .commit.success);

  auto resolved = pool.BatchResolve({"moved"}, false).front();
  ASSERT_TRUE(resolved.resolved.found);
  EXPECT_EQ(resolved.backend_id, registry.BackendId(registry.Get("hot")));
  EXPECT_FALSE(registry.Get("cold")->Contains("moved"));
  EXPECT_EQ(pool.PlacementBackend("moved"),
            std::optional<uint32_t>{registry.BackendId(registry.Get("hot"))});
  auto target_ref = registry.Get("hot")->BufferRef(resolved.resolved.pages[0].buffer_index);
  ASSERT_TRUE(target_ref.HasHostPtr());
  EXPECT_EQ(std::string(static_cast<char*>(target_ref.host_ptr) +
                            resolved.resolved.pages[0].page_index * kPageSize,
                        payload.size()),
            payload);
}

// A promoting read lands the key in the hot tier and is served from there, even
// with the hot tier above its high watermark: that headroom is for this.
TEST(PeerPool, ReadPromotesAboveHighWatermarkAndServesFromHotTier) {
  constexpr uint64_t kPageSize = 64;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 4);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 4);
  PeerPool pool(&registry, MakeTieredPlacementPolicy(CopyPromotingHotCold(&registry)), &engine);

  CommitKey(&pool, "a");
  CommitKey(&pool, "b");  // hot is half full, above its 0.4 high watermark
  CommitKey(&pool, "promote", {}, "cold");

  const auto read = pool.BatchResolve({"promote"}, false).front();
  ASSERT_TRUE(read.resolved.found);
  EXPECT_EQ(read.backend_id, registry.BackendId(registry.Get("hot")));
  EXPECT_TRUE(registry.Get("cold")->Contains("promote"));  // copy mode keeps the source
}

TEST(PeerPool, PrefetchCopiesSsdKeysIntoDramWithinBudget) {
  constexpr uint64_t kPageSize = 64;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kPageSize, 4);
  RegisterPageBackend(&registry, &engine, "ssd", TierType::SSD, kPageSize, 4);
  LogicalTierConfig kv;
  kv.members = {{"dram", 1}, {"ssd", 1}};
  auto compiled = LogicalTierGraph::Compile({kv}, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  const std::optional<uint32_t> dram = registry.BackendId(registry.Get("dram"));
  const std::optional<uint32_t> ssd = registry.BackendId(registry.Get("ssd"));
  CommitKey(&pool, "a", "ssd");
  CommitKey(&pool, "b", "ssd");

  EXPECT_EQ(pool.Prefetch({"a"}, kPageSize), 1u);
  EXPECT_EQ(pool.PlacementBackend("a"), dram);
  EXPECT_TRUE(registry.Get("ssd")->Contains("a"));
  EXPECT_EQ(pool.Prefetch({"a"}, kPageSize), 0u);  // already in DRAM

  // A one-key budget: b's copy pushes a back to its SSD copy.
  EXPECT_EQ(pool.Prefetch({"b"}, kPageSize), 1u);
  EXPECT_EQ(pool.PlacementBackend("b"), dram);
  EXPECT_FALSE(registry.Get("dram")->Contains("a"));
  EXPECT_EQ(pool.PlacementBackend("a"), ssd);
  EXPECT_TRUE(pool.BatchResolve({"a"}, false).front().resolved.found);
}

TEST(PeerPool, PrefetchBudgetRetriesACopyThatWasBeingRead) {
  constexpr uint64_t kPageSize = 64;
  constexpr auto kLease = std::chrono::milliseconds(300);
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kPageSize, 4, kLease);
  RegisterPageBackend(&registry, &engine, "ssd", TierType::SSD, kPageSize, 4);
  LogicalTierConfig kv;
  kv.members = {{"dram", 1}, {"ssd", 1}};
  auto compiled = LogicalTierGraph::Compile({kv}, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  for (const char* key : {"a", "b", "c"}) CommitKey(&pool, key, "ssd");

  ASSERT_EQ(pool.Prefetch({"a"}, kPageSize), 1u);
  ASSERT_TRUE(registry.Get("dram")->BatchResolve({"a"}, false).front().found);
  ASSERT_EQ(pool.Prefetch({"b"}, kPageSize), 1u);
  EXPECT_TRUE(registry.Get("dram")->Contains("a")) << "the lease did not hold the copy";
  EXPECT_EQ(pool.PlacementBackend("a"), registry.BackendId(registry.Get("dram")));

  std::this_thread::sleep_for(kLease + std::chrono::milliseconds(50));
  ASSERT_EQ(pool.Prefetch({"c"}, kPageSize), 1u);
  EXPECT_FALSE(registry.Get("dram")->Contains("a"));
  EXPECT_TRUE(registry.Get("ssd")->Contains("a"));
}

TEST(PeerPool, PrefetchCopiesIntoAnUpperTierAndDropsWithoutDemoting) {
  constexpr uint64_t kPageSize = 64;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 4);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 4);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  CommitKey(&pool, "a", "cold");
  CommitKey(&pool, "b", "cold");

  ASSERT_EQ(pool.Prefetch({"a"}, kPageSize), 1u);
  EXPECT_EQ(pool.PlacementBackend("a"), registry.BackendId(registry.Get("hot")));
  EXPECT_TRUE(registry.Get("cold")->Contains("a"));

  // Past the budget a's copy is dropped at once, not queued for demotion.
  ASSERT_EQ(pool.Prefetch({"b"}, kPageSize), 1u);
  EXPECT_FALSE(registry.Get("hot")->Contains("a"));
  EXPECT_EQ(pool.PlacementBackend("a"), registry.BackendId(registry.Get("cold")));
}

TEST(PeerPool, PrefetchPrefersDramInTheKeysOwnTier) {
  // A system page, so 'near' really has one page (smaller buffers round up).
  constexpr uint64_t kPageSize = 4096;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 4);
  RegisterPageBackend(&registry, &engine, "near", TierType::DRAM, kPageSize, 1);
  RegisterPageBackend(&registry, &engine, "ssd", TierType::SSD, kPageSize, 4);
  auto tiers = HotColdTiers(PoolOffloadTrigger::kOnEvict);
  tiers[1].members = {{"near", 1}, {"ssd", 1}};
  auto compiled = LogicalTierGraph::Compile(tiers, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  CommitKey(&pool, "a", "ssd");
  CommitKey(&pool, "b", "ssd");

  ASSERT_EQ(pool.Prefetch({"a", "b"}, 2 * kPageSize), 2u);
  // One page in 'near', so one of them falls back to the tier above.
  const auto near = registry.BackendId(registry.Get("near"));
  const auto hot = registry.BackendId(registry.Get("hot"));
  const auto a = pool.PlacementBackend("a");
  const auto b = pool.PlacementBackend("b");
  EXPECT_TRUE((a == near && b == hot) || (a == hot && b == near));
}

// ---- Local watermark eviction (frees through Evict(), as above) ----

bool WaitUntil(const std::function<bool()>& done,
               std::chrono::milliseconds budget = std::chrono::seconds(5)) {
  const auto deadline = std::chrono::steady_clock::now() + budget;
  while (std::chrono::steady_clock::now() < deadline) {
    if (done()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return done();
}

// Host-page-sized pages, so a tier is exactly N pages; every key is one page.
constexpr uint64_t kHostPage = 4096;

TEST(PeerPoolLocalEviction, DrainsAFullBackendColdestFirstToItsLowWatermark) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  // 1 ms lease: lapsed by the time the worker looks.
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  // Enabled before any commit, as PoolClient does.
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("dram")), 0.9, 0.5));

  for (int i = 0; i < 8; ++i) CommitKey(&pool, "k" + std::to_string(i));
  // Reading the oldest key renews its recency.
  ASSERT_TRUE(pool.BatchResolve({"k0"}, false).front().resolved.found);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  CommitKey(&pool, "k8");

  // 9 of 10 pages hits the high watermark; the worker frees exactly down to 5.
  auto* dram = registry.Get("dram");
  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_EQ(dram->OwnedKeyCount(), 5u);
  EXPECT_TRUE(dram->Contains("k0")) << "a just-read key was evicted ahead of colder ones";
  for (int i = 1; i <= 4; ++i) EXPECT_FALSE(dram->Contains("k" + std::to_string(i))) << i;
  for (int i = 5; i <= 8; ++i) EXPECT_TRUE(dram->Contains("k" + std::to_string(i))) << i;
  EXPECT_EQ(pool.PlacementCount(), 5u);
  EXPECT_GE(pool.LocalEvictionStats().rounds, 1u);
  EXPECT_EQ(pool.LocalEvictionStats().keys, 4u);
}

TEST(PeerPoolLocalEviction, TouchedKeysOutliveColderOnesInTheOrderGiven) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10);
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("dram")), 0.9, 0.5));

  for (int i = 0; i < 8; ++i) CommitKey(&pool, "k" + std::to_string(i));
  // Served from the caller's own cache, so never read here.  A prefix comes
  // tail first, so that its head is the last of it to go.
  EXPECT_EQ(pool.BatchTouch({"k5", "k4", "k3", "k2", "k1", "k0", "missing"}), 6u);
  CommitKey(&pool, "k8");

  // The untouched k6 and k7 go first, then the prefix's tail.
  auto* dram = registry.Get("dram");
  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_EQ(dram->OwnedKeyCount(), 5u);
  for (int i = 4; i <= 7; ++i) EXPECT_FALSE(dram->Contains("k" + std::to_string(i))) << i;
  for (int i : {0, 1, 2, 3, 8}) EXPECT_TRUE(dram->Contains("k" + std::to_string(i))) << i;
  EXPECT_EQ(pool.LocalEvictionStats().keys, 4u);
}

// Force the legal interleaving between containment and lease acquisition.
class EvictBeforeLookupLease final : public PageBackend {
 public:
  using PageBackend::PageBackend;
  std::vector<bool> Lease(const std::vector<std::string>& keys,
                          std::chrono::milliseconds ttl) override {
    evicted = Evict(keys);
    return PageBackend::Lease(keys, ttl);
  }
  std::vector<EvictResult> evicted;
};

TEST(PeerPoolLocalEviction, LookupDoesNotReportAnObjectLostBeforeItsLease) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  PageBackend::OwnershipConfig ownership;
  ownership.buffer_sizes = {10 * kHostPage};
  auto backend = std::make_unique<EvictBeforeLookupLease>(TierType::DRAM, kHostPage, ownership,
                                                          kNoExpiry, std::chrono::milliseconds(1));
  auto* dram = backend.get();
  ASSERT_TRUE(backend->Init(&engine));
  ASSERT_TRUE(registry.Register("dram", std::move(backend)));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  CommitKey(&pool, "raced");
  ASSERT_TRUE(dram->Contains("raced"));
  EXPECT_EQ(pool.Lookup({"raced", "missing"}), (std::vector<bool>{false, false}));
  ASSERT_FALSE(dram->evicted.empty());
  EXPECT_GT(dram->evicted.front().bytes_freed, 0u);
  EXPECT_FALSE(dram->Contains("raced"));
}

TEST(PeerPoolLocalEviction, ALookupFencesTheKeysItFindsUntilTheLoad) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("dram")), 0.9, 0.5));

  for (int i = 0; i < 8; ++i) CommitKey(&pool, "k" + std::to_string(i));
  EXPECT_EQ(pool.Lookup({"k0", "missing"}), (std::vector<bool>{true, false}));
  CommitKey(&pool, "k8");

  auto* dram = registry.Get("dram");
  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_TRUE(dram->Contains("k0")) << "a looked-up key was evicted before its load";
  for (int i = 1; i <= 4; ++i) EXPECT_FALSE(dram->Contains("k" + std::to_string(i))) << i;
  for (int i = 5; i <= 8; ++i) EXPECT_TRUE(dram->Contains("k" + std::to_string(i))) << i;
}

// UMBP_LOOKUP_LEASE_MS=0, for clients that protect what they read themselves:
// a lookup fences nothing, and a looked-up key goes in its turn.
TEST(PeerPoolLocalEviction, ALookupFencesNothingWithTheLeaseOff) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  setenv("UMBP_LOOKUP_LEASE_MS", "0", 1);
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);  // reads it once
  unsetenv("UMBP_LOOKUP_LEASE_MS");
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("dram")), 0.9, 0.5));

  for (int i = 0; i < 8; ++i) CommitKey(&pool, "k" + std::to_string(i));
  EXPECT_EQ(pool.Lookup({"k0", "missing"}), (std::vector<bool>{true, false}));
  CommitKey(&pool, "k8");

  auto* dram = registry.Get("dram");
  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  for (int i = 0; i <= 3; ++i) EXPECT_FALSE(dram->Contains("k" + std::to_string(i))) << i;
  for (int i = 4; i <= 8; ++i) EXPECT_TRUE(dram->Contains("k" + std::to_string(i))) << i;
}

// A check that is not a lookup (an L1 pool asking its backing store) leases
// nothing even with the lease on, and a checked key goes in its turn.
TEST(PeerPoolLocalEviction, ACheckWithoutTheLeaseFencesNothing) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("dram")), 0.9, 0.5));

  for (int i = 0; i < 8; ++i) CommitKey(&pool, "k" + std::to_string(i));
  EXPECT_EQ(pool.BatchContains({"k0", "missing"}), (std::vector<bool>{true, false}));
  CommitKey(&pool, "k8");

  auto* dram = registry.Get("dram");
  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  for (int i = 0; i <= 3; ++i) EXPECT_FALSE(dram->Contains("k" + std::to_string(i))) << i;
  for (int i = 4; i <= 8; ++i) EXPECT_TRUE(dram->Contains("k" + std::to_string(i))) << i;
}

TEST(PeerPool, ATouchReachesEveryCopyInAMediumThatKeepsAnOrder) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  for (const char* name : {"ordered_a", "ordered_b", "unordered"}) {
    RegisterPageBackend(&registry, &engine, name, TierType::DRAM, kHostPage, 4);
  }
  registry.Get("ordered_a")->TrackEvictionOrder();
  registry.Get("ordered_b")->TrackEvictionOrder();
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  // A copy in each medium, put there directly rather than through placement.
  for (const char* name : {"ordered_a", "ordered_b", "unordered"}) {
    auto* backend = registry.Get(name);
    auto slot = backend->BatchAllocate({AllocateRequest{"k", 64}}).front();
    ASSERT_TRUE(backend->BatchCommit({CommitRequest{slot.slot_id, "k"}}).front().success) << name;
  }
  EXPECT_EQ(pool.BatchTouch({"k", "missing"}), 2u);
}

TEST(PeerPool, WatermarkOffloadMovesATouchedKeyLast) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 10);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 40);
  auto tiers = HotColdTiers(PoolOffloadTrigger::kWatermark);
  tiers.front().high_watermark = 0.9;
  tiers.front().low_watermark = 0.5;
  auto compiled = LogicalTierGraph::Compile(tiers, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  for (int i = 0; i < 8; ++i) CommitKey(&pool, "k" + std::to_string(i));
  // The oldest key, used from the caller's own cache.  The offload picks from
  // the pool's own order, not from a medium's.
  pool.BatchTouch({"k0"});
  CommitKey(&pool, "k8");  // 9 of 10 pages

  auto* hot = registry.Get("hot");
  ASSERT_TRUE(WaitUntil([&] { return hot->OwnedKeyCount() <= 5; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_TRUE(registry.Get("cold")->Contains("k1")) << "the coldest key stayed";
  EXPECT_TRUE(hot->Contains("k0")) << "the touched key was offloaded";
  EXPECT_FALSE(registry.Get("cold")->Contains("k0"));
}

TEST(PeerPoolLocalEviction, RankedCandidatesGoFirstAndTheMediumCoversTheRest) {
  // The source (the master, in peer-driven mode) ranks differently from the
  // medium's LRU, names a key this backend no longer holds, and reports value
  // sizes rather than the whole pages the budget counts.
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  std::atomic<int> queries{0};
  std::atomic<uint64_t> asked_bytes{0};
  pool.SetEvictionCandidateSource([&](TierType tier, const std::string&, uint64_t bytes) {
    ++queries;
    asked_bytes = tier == TierType::DRAM ? bytes : 0;
    return std::optional<std::vector<EvictionOffer>>({{"k8", 64}, {"gone", 64}, {"k7", 64}});
  });
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("dram")), 0.9, 0.5));

  for (int i = 0; i < 9; ++i) CommitKey(&pool, "k" + std::to_string(i));
  auto* dram = registry.Get("dram");
  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_EQ(dram->OwnedKeyCount(), 5u) << "evicted past the overage";
  EXPECT_EQ(queries.load(), 1);
  EXPECT_EQ(asked_bytes.load(), 4 * kHostPage);  // 9 pages down to 5
  // Ranked k8, k7 first; then the medium's coldest, k0 and k1.
  for (const char* gone : {"k8", "k7", "k0", "k1"}) EXPECT_FALSE(dram->Contains(gone)) << gone;
  for (int i = 2; i <= 6; ++i) EXPECT_TRUE(dram->Contains("k" + std::to_string(i))) << i;
  EXPECT_EQ(pool.LocalEvictionStats().master_keys, 2u);

  // A source slower than a pass waits for (a master with a large index): the
  // medium's order covers the overage meanwhile.
  std::atomic<bool> answered{false};
  pool.SetEvictionCandidateSource([&](TierType, const std::string&, uint64_t) {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    answered = true;
    return std::optional<std::vector<EvictionOffer>>({{"k2", 64}});
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(250));  // past the query interval
  for (int i = 9; i < 13; ++i) CommitKey(&pool, "k" + std::to_string(i));
  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  EXPECT_FALSE(answered.load()) << "the pass waited on the source";
  EXPECT_EQ(pool.LocalEvictionStats().master_keys, 2u);
}

TEST(PeerPoolLocalEviction, AnInProcessSourceIsAskedOnThePassAndUsedUntilItHasNothingLeft) {
  // The L1 pools: the keys they still hold go before the medium's coldest,
  // answer after answer, and the medium's order covers only the rest.
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  std::vector<std::string> held = {"k8", "k7", "k6"};  // most recently used first
  std::atomic<int> queries{0};
  pool.SetEvictionCandidateSource(
      [&](TierType, const std::string&, uint64_t) -> std::optional<std::vector<EvictionOffer>> {
        ++queries;
        // One key an answer, slowly: the pass has nothing better to do than wait.
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        if (held.empty()) return std::nullopt;
        std::vector<EvictionOffer> one = {{held.front(), 64}};
        held.erase(held.begin());
        return one;
      },
      /*in_process=*/true);
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("dram")), 0.9, 0.5));

  for (int i = 0; i < 9; ++i) CommitKey(&pool, "k" + std::to_string(i));
  auto* dram = registry.Get("dram");
  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_EQ(dram->OwnedKeyCount(), 5u);
  // Three from the source, in three answers; the fourth key is the medium's coldest.
  for (const char* gone : {"k8", "k7", "k6", "k0"}) EXPECT_FALSE(dram->Contains(gone)) << gone;
  for (int i = 1; i <= 5; ++i) EXPECT_TRUE(dram->Contains("k" + std::to_string(i))) << i;
  EXPECT_EQ(queries.load(), 4)
      << "asked again each time an answer ran out, once after the empty one";
  EXPECT_EQ(pool.LocalEvictionStats().master_keys, 3u);
}

TEST(PeerPoolLocalEviction, AnObserverHearsOfEveryDropBeforeAndAfterAndOfAClear) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  auto* dram = registry.Get("dram");
  std::mutex mutex;
  std::vector<std::string> events;
  PeerPool::DropObserver observer;
  observer.will_drop = [&](const std::vector<std::string>& keys) {
    std::lock_guard<std::mutex> lock(mutex);
    for (const std::string& key : keys) {
      // Told before the key goes: it can still be read.
      events.push_back("will " + key + (dram->Contains(key) ? " here" : " gone"));
    }
  };
  observer.dropped = [&](const std::vector<std::string>& keys, const std::vector<bool>& gone) {
    std::lock_guard<std::mutex> lock(mutex);
    for (size_t i = 0; i < keys.size(); ++i) {
      events.push_back("did " + keys[i] + (gone[i] ? " gone" : " kept") +
                       (dram->Contains(keys[i]) ? " here" : ""));
    }
  };
  observer.cleared = [&] {
    std::lock_guard<std::mutex> lock(mutex);
    events.push_back("cleared");
  };
  pool.SetDropObserver(observer);
  const auto seen = [&] {
    std::lock_guard<std::mutex> lock(mutex);
    return events;
  };

  for (int i = 0; i < 4; ++i) CommitKey(&pool, "k" + std::to_string(i));
  std::this_thread::sleep_for(std::chrono::milliseconds(5));  // the write's lease lapses
  // An explicit eviction, of one key held and one that is not there.
  pool.Evict(std::vector<std::string>{"k1", "missing"}, PoolEvictMode::kReclaim);
  EXPECT_EQ(seen(), (std::vector<std::string>{"will k1 here", "did k1 gone"}));

  // A key a reader holds is named, and reported kept.
  {
    const auto reading = pool.BatchResolve({"k2"}, false);
    ASSERT_TRUE(reading.front().resolved.found);
    pool.Evict(std::vector<std::string>{"k2"}, PoolEvictMode::kReclaim);
    EXPECT_EQ(seen().back(), "did k2 kept here");
  }

  // The watermark worker's drops are reported the same way.
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(dram), 0.9, 0.5));
  for (int i = 4; i < 10; ++i) CommitKey(&pool, "k" + std::to_string(i));
  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  ASSERT_TRUE(WaitUntil([&] {
    const auto now = seen();
    return std::count(now.begin(), now.end(), "did k0 gone") == 1;
  }));

  // Removed: nothing more is said.
  std::this_thread::sleep_for(std::chrono::milliseconds(30));  // the worker's pass is over
  pool.SetDropObserver(PeerPool::DropObserver{});
  const size_t said = seen().size();
  ASSERT_TRUE(dram->Contains("k9"));
  pool.Evict(std::vector<std::string>{"k9"}, PoolEvictMode::kReclaim);
  EXPECT_FALSE(dram->Contains("k9"));
  EXPECT_EQ(seen().size(), said);

  pool.SetDropObserver(observer);
  pool.ClearLocal();
  EXPECT_EQ(seen().back(), "cleared");
}

TEST(PeerPoolLocalEviction, KeysUnderAReadLeaseAreNeverOffered) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10);
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  std::vector<std::string> keys;
  for (int i = 0; i < 9; ++i) {
    keys.push_back("k" + std::to_string(i));
    CommitKey(&pool, keys.back());
  }
  // Every key is being read (the default lease outlives the test).
  for (const auto& entry : pool.BatchResolve(keys, false)) ASSERT_TRUE(entry.resolved.found);

  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("dram")), 0.9, 0.5));
  EXPECT_EQ(pool.RunLocalEvictionOnceForTest(), 0u);
  EXPECT_EQ(registry.Get("dram")->OwnedKeyCount(), 9u);
  EXPECT_GE(pool.LocalEvictionStats().no_candidate, 1u);
}

TEST(PeerPoolLocalEviction, ATierWithADownstreamDemotesJustTheOverage) {
  // A tier with a downstream demotes, and passes that run while copies are
  // held count them rather than queueing the whole tier.
  GatedEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 10);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 20);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("hot")), 0.9, 0.5));

  for (int i = 0; i < 9; ++i) CommitKey(&pool, "k" + std::to_string(i));
  auto* hot = registry.Get("hot");
  auto* cold = registry.Get("cold");
  ASSERT_TRUE(engine.WaitForHeld(1)) << "no demotion was queued";
  for (int i = 0; i < 3; ++i) pool.RunLocalEvictionOnceForTest();
  std::this_thread::sleep_for(std::chrono::milliseconds(250));  // let polls run too
  EXPECT_EQ(pool.LocalEvictionStats().keys, 4u) << "queued past the overage";
  EXPECT_EQ(hot->OwnedKeyCount(), 9u) << "a copy completed while held";

  engine.Release();
  ASSERT_TRUE(WaitUntil([&] { return hot->OwnedKeyCount() <= 5; }));
  for (int i = 0; i < 4; ++i) {
    const std::string key = "k" + std::to_string(i);
    EXPECT_FALSE(hot->Contains(key)) << key;
    EXPECT_TRUE(cold->Contains(key)) << key << " was dropped, not demoted";
    EXPECT_TRUE(pool.BatchResolve({key}, false).front().resolved.found) << key;
  }
}

class CountingPageBackend final : public PageBackend {
 public:
  using PageBackend::PageBackend;
  std::vector<EvictionOffer> EvictionCandidates(size_t max_count) override {
    ++calls;
    return PageBackend::EvictionCandidates(max_count);
  }
  std::atomic<int> calls{0};
};

TEST(PeerPoolLocalEviction, ARoundDoesNotRescanItsQueuedDemotionsPerBatch) {
  // Held demotions stay offered; refetching them for every 64-key batch made a round quadratic.
  GatedEngine engine;
  BackendRegistry registry;
  PageBackend::OwnershipConfig ownership;
  ownership.buffer_sizes = {8192 * kHostPage};
  auto counting = std::make_unique<CountingPageBackend>(TierType::DRAM, kHostPage, ownership,
                                                        kNoExpiry, kNoExpiry);
  auto* hot = counting.get();
  ASSERT_TRUE(hot->Init(&engine));
  ASSERT_TRUE(registry.Register("hot", std::move(counting)));
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 8192);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  hot->TrackEvictionOrder();
  for (int i = 0; i < 8000; ++i) CommitKey(&pool, "k" + std::to_string(i));

  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(hot), 0.9, 0.5));
  const int before = hot->calls;
  pool.RunLocalEvictionOnceForTest();
  EXPECT_EQ(pool.LocalEvictionStats().keys, 8000u - 4096u);
  EXPECT_LE(hot->calls - before, 40);  // ~13 now; ~67 when it refetched per batch
  engine.Release();
}

TEST(PeerPoolLocalEviction, NeverDeletesWhatAWatermarkOffloadWouldMove) {
  // Regression: the old in-commit round deleted keys offload was about to move.
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 10);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 40);
  auto tiers = HotColdTiers(PoolOffloadTrigger::kWatermark);
  tiers.front().high_watermark = 0.9;
  tiers.front().low_watermark = 0.5;
  auto compiled = LogicalTierGraph::Compile(tiers, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  // The same watermarks as the offload: the case that used to lose keys.
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("hot")), 0.9, 0.5));

  std::vector<std::string> keys;
  for (int i = 0; i < 20; ++i) {
    keys.push_back("k" + std::to_string(i));
    CommitKey(&pool, keys.back());
    // Let the workers keep up, as a real put rate would.
    ASSERT_TRUE(WaitUntil([&] { return registry.Get("hot")->OwnedKeyCount() < 9; }));
  }
  for (const auto& key : keys) {
    EXPECT_TRUE(registry.Get("hot")->Contains(key) || registry.Get("cold")->Contains(key))
        << key << " was deleted although the cold tier had room for it";
  }
}

TEST(PeerPoolLocalEviction, RejectsBadConfigAndLeavesAnUnorderedMediumAlone) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram", std::make_unique<MockBackend>(TierType::DRAM)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  const uint32_t id = registry.BackendId(registry.Get("dram"));
  EXPECT_FALSE(pool.EnableLocalEviction(id, 0.5, 0.7));  // low above high
  EXPECT_FALSE(pool.EnableLocalEviction(id, 1.5, 0.7));  // high above 1
  EXPECT_FALSE(pool.EnableLocalEviction(id, 0.9, 0.0));  // low not positive
  EXPECT_FALSE(pool.EnableLocalEviction(BackendRegistry::kMaxBackends - 1, 0.9, 0.7));

  // MockBackend offers no candidates, so it must be left alone.
  CommitKey(&pool, "k");
  ASSERT_TRUE(pool.EnableLocalEviction(id, 0.9, 0.5));
  pool.RunLocalEvictionOnceForTest();
  EXPECT_TRUE(registry.Get("dram")->Contains("k"));
}

// The fabric_strict shape of a node: host memory gets no descriptor (nothing
// can export it), GPU memory does. Copies are memcpy so the bytes are real.
class FabricShapedEngine final : public TransferEngine {
 public:
  const char* Name() const override { return "fabric-direct-test-copy"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    auto ref = TransferRef::HostBytes(base, size, loc, device);
    if (loc != mori::io::MemoryLocationType::GPU && !describe_host) return ref;
    ref.mem.size = size;
    ref.mem.data = reinterpret_cast<uintptr_t>(base);
    ref.mem.loc = loc;
    ref.mem.deviceId = device;
    return ref;
  }
  void Deregister(const TransferRef&) override { ++deregistrations; }
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return src.HasHostPtr() && dst.HasHostPtr();
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t) const override {
    return MakePairPlanBuilder(*this, [](TransferPlan* plan, const TransferItem& item) {
      AppendSegment(plan, item.src_offset, item.dst_offset, item.size, item.tag);
    });
  }
  // The `auto` shape instead: RDMA is there too, so host memory is described.
  bool describe_host = false;
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    class Handle final : public TransferHandle {
     public:
      Handle(std::vector<TransferPlan> plans, FabricShapedEngine* owner)
          : plans_(std::move(plans)), owner_(owner) {}
      void Wait(std::vector<TransferFailure>* failures) override {
        if (owner_->before_copy) owner_->before_copy();
        if (owner_->fail) {
          TransferFailure failure;
          failure.code = owner_->failure_code;
          for (const auto& plan : plans_)
            failure.tags.insert(failure.tags.end(), plan.tags.begin(), plan.tags.end());
          failures->push_back(std::move(failure));
          return;
        }
        for (const auto& plan : plans_)
          for (size_t i = 0; i < plan.sizes.size(); ++i)
            std::memcpy(static_cast<char*>(plan.dst.host_ptr) + plan.dst_offsets[i],
                        static_cast<const char*>(plan.src.host_ptr) + plan.src_offsets[i],
                        plan.sizes[i]);
        ++owner_->copies;
      }

     private:
      std::vector<TransferPlan> plans_;
      FabricShapedEngine* owner_;
    };
    return std::make_unique<Handle>(std::move(plans), this);
  }
  bool fail = false;
  uint32_t failure_code = 0;
  std::function<void()> before_copy;
  std::atomic<int> copies{0};
  std::atomic<int> deregistrations{0};
};

// Every remote node is reachable: these tests are about what the pool does.
class KnownPeers final : public PeerDirectory {
 public:
  std::vector<uint8_t> PackedLocalEngineDesc() const override { return {}; }
  bool EnsureRemoteEngine(const std::string& node, const std::string&) override {
    if (reachable) ensured.push_back(node);
    return reachable;
  }
  bool HasRemoteEngine(const std::string& node) const override {
    return std::find(ensured.begin(), ensured.end(), node) != ensured.end();
  }
  void ForgetRemote(const std::string&) override {}
  void CacheRemoteBuffers(const std::string&, const std::vector<BufferMemoryDescBytes>&) override {}
  bool HasRemoteBuffers(const std::string&) const override { return true; }
  std::vector<TransferRef> RemoteBufferSnapshot(const std::string&, uint32_t) const override {
    return {};
  }
  bool reachable = true;
  std::vector<std::string> ensured;
};

// A node whose only tier is host memory, with a GPU that can copy for it, and
// another tray's exportable HBM as that GPU sees it.
struct FabricDirectNode {
  explicit FabricDirectNode(uint64_t tier_pages = 4, size_t remote_bytes = 256,
                            std::chrono::milliseconds pending_ttl = kNoExpiry)
      : remote_bytes_(remote_bytes) {
    RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kPage, tier_pages, kNoExpiry,
                        pending_ttl);
    pool = std::make_unique<PeerPool>(&registry, MakeSingleBackendPolicy(), &engine);
    pool->EnableFabricDirect(&peers);
    total_bytes = registry.Get("dram")->Capacity().total_bytes;
    for (size_t i = 0; i < remote_bytes; ++i) remote_bytes_[i] = static_cast<char>(40 + i);
    remote = engine.RegisterMemory(remote_bytes_.data(), remote_bytes,
                                   mori::io::MemoryLocationType::GPU, 0);
  }
  PoolPlacementRequest Write(const std::string& key, uint64_t size, bool offer = true) const {
    auto request = PutRequest(key, "dram");
    request.size = size;
    request.remote_writer = true;
    request.writer_requires_fabric = true;
    request.writer_offers_pull = offer;
    return request;
  }
  FabricDirectRange Range(uint64_t object_offset, uint64_t size, uint64_t remote_offset) const {
    return {object_offset, size, remote, remote_offset};
  }
  static PoolCommitRequest Commit(const PoolAllocateResult& allocation, const std::string& key,
                                  std::vector<FabricDirectRange> pull) {
    return {{allocation.backend_id, allocation.allocation.slot_id}, key, std::move(pull)};
  }
  PageBackend* Backend() {
    return static_cast<PageBackend*>(
        static_cast<InstrumentedBackend*>(registry.Get("dram"))->Inner());
  }
  // The key's bytes as stored in the tier, read through its own pages.
  std::vector<char> Stored(const std::string& key) {
    auto* backend = registry.Get("dram");
    const auto resolved = backend->BatchResolve({key}, false, false, ResolveReader::kLocal).front();
    std::vector<char> out;
    if (!resolved.found) return out;
    for (const auto& page : resolved.pages) {
      const auto* base = static_cast<const char*>(backend->BufferRef(page.buffer_index).host_ptr);
      const uint64_t count = std::min<uint64_t>(kPage, resolved.size - out.size());
      out.insert(out.end(), base + page.page_index * kPage, base + page.page_index * kPage + count);
    }
    return out;
  }
  static constexpr uint64_t kPage = 64;
  FabricShapedEngine engine;
  BackendRegistry registry;
  KnownPeers peers;
  std::unique_ptr<PeerPool> pool;
  uint64_t total_bytes = 0;
  std::vector<char> remote_bytes_;
  TransferRef remote;
  const FabricDirectPeer other{"tray-b", "engine-desc"};
};

TEST(PeerPoolFabricDirect, OwnerPullReadsTheWritersHbmStraightIntoAHostTier) {
  FabricDirectNode node;
  const auto request = node.Write("kv", 100);
  const auto allocation = node.pool->BatchAllocate({request}).front();
  ASSERT_EQ(allocation.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  // No pages are handed out: the writer could not reach them anyway.
  EXPECT_TRUE(allocation.owner_pull);
  EXPECT_TRUE(allocation.allocation.pages.empty());
  EXPECT_TRUE(allocation.allocation.descs.empty());

  // The object is two source ranges, named out of order and cut off a page
  // boundary: bytes [0,70) live at source offset 30, bytes [70,100) at 0.
  const auto commit =
      FabricDirectNode::Commit(allocation, "kv", {node.Range(70, 30, 0), node.Range(0, 70, 30)});
  EXPECT_TRUE(node.pool->BatchCommit({commit}, &node.other).front().commit.success);
  EXPECT_EQ(node.peers.ensured, (std::vector<std::string>{"pull:tray-b"}));
  const auto stored = node.Stored("kv");
  ASSERT_EQ(stored.size(), 100u);
  for (size_t i = 0; i < 70; ++i) ASSERT_EQ(stored[i], node.remote_bytes_[30 + i]) << i;
  for (size_t i = 70; i < 100; ++i) ASSERT_EQ(stored[i], node.remote_bytes_[i - 70]) << i;
  const auto stats = node.pool->GetFabricDirectStats();
  EXPECT_EQ(stats.pulled_writes, 1u);
  EXPECT_EQ(stats.pulled_bytes, 100u);
  EXPECT_EQ(stats.failures, 0u);
  EXPECT_EQ(node.engine.copies, 1);
  // A repeated commit finds the slot gone; the source is not read again.
  EXPECT_FALSE(node.pool->BatchCommit({commit}, &node.other).front().commit.success);
  EXPECT_EQ(node.engine.copies, 1);
}

TEST(PeerPoolFabricDirect, OwnerPullIsOnlyForWritesThatNeedAndOfferIt) {
  FabricDirectNode node;
  // No offer: the source is not exportable, so there is nothing to read.
  const auto plain = node.pool->BatchAllocate({node.Write("plain", 64, /*offer=*/false)}).front();
  EXPECT_FALSE(plain.owner_pull);
  EXPECT_FALSE(plain.allocation.pages.empty());
  // A writer in this process copies into the tier itself.
  auto local = node.Write("local", 64);
  local.remote_writer = false;
  EXPECT_FALSE(node.pool->BatchAllocate({local}).front().owner_pull);
  // Without the fabric enabled on this node there is no GPU to copy with.
  node.pool->EnableFabricDirect(nullptr);
  EXPECT_FALSE(node.pool->BatchAllocate({node.Write("off", 64)}).front().owner_pull);

  // A tier whose pages carry a descriptor is reachable by a writer with
  // another transport, but not by one that has the fabric alone.
  FabricShapedEngine registering;
  registering.describe_host = true;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &registering, "dram", TierType::DRAM, 64, 4);
  ASSERT_TRUE(registry.Get("dram")->BufferRef(0).HasMemoryDesc());
  KnownPeers peers;
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &registering);
  pool.EnableFabricDirect(&peers);
  auto mixed = node.Write("mixed", 64);
  mixed.writer_requires_fabric = false;
  const auto reachable = pool.BatchAllocate({mixed}).front();
  EXPECT_FALSE(reachable.owner_pull);
  EXPECT_FALSE(reachable.allocation.pages.empty());
  EXPECT_TRUE(pool.BatchAllocate({node.Write("strict", 64)}).front().owner_pull);
}

TEST(PeerPoolFabricDirect, OwnerPullPublishesNothingItDidNotFill) {
  FabricDirectNode node;
  // A gap, an overlap, a short tail or no ranges would publish bytes nobody
  // wrote. Each is refused before any copy is posted and returns the pages.
  const std::vector<std::vector<FabricDirectRange>> bad{
      {},
      {node.Range(0, 60, 0), node.Range(70, 30, 60)},
      {node.Range(0, 70, 0), node.Range(60, 40, 0)},
      {node.Range(0, 99, 0)},
      {node.Range(0, 100, 0), node.Range(100, 1, 0)},
  };
  for (size_t attempt = 0; attempt < bad.size(); ++attempt) {
    SCOPED_TRACE(attempt);
    const auto allocation = node.pool->BatchAllocate({node.Write("kv", 100)}).front();
    ASSERT_TRUE(allocation.owner_pull);
    EXPECT_FALSE(
        node.pool
            ->BatchCommit({FabricDirectNode::Commit(allocation, "kv", bad[attempt])}, &node.other)
            .front()
            .commit.success);
    EXPECT_FALSE(node.registry.Get("dram")->Contains("kv"));
    EXPECT_EQ(node.registry.Get("dram")->Capacity().available_bytes, node.total_bytes);
  }
  EXPECT_EQ(node.engine.copies, 0);

  // A copy that fails, or a writer whose engine cannot be registered, also
  // publishes nothing.
  for (const bool unreachable : {false, true}) {
    SCOPED_TRACE(unreachable);
    node.engine.fail = !unreachable;
    node.peers.reachable = !unreachable;
    node.peers.ensured.clear();
    const auto allocation = node.pool->BatchAllocate({node.Write("kv", 64)}).front();
    ASSERT_TRUE(allocation.owner_pull);
    EXPECT_FALSE(
        node.pool
            ->BatchCommit({FabricDirectNode::Commit(allocation, "kv", {node.Range(0, 64, 0)})},
                          &node.other)
            .front()
            .commit.success);
    EXPECT_FALSE(node.registry.Get("dram")->Contains("kv"));
    EXPECT_EQ(node.registry.Get("dram")->Capacity().available_bytes, node.total_bytes);
  }
  EXPECT_EQ(node.pool->GetFabricDirectStats().failures, bad.size() + 2);
}

TEST(PeerPoolFabricDirect, AbortAndRepeatedCommitWaitForTheCopyInFlight) {
  FabricDirectNode node;
  const auto allocation = node.pool->BatchAllocate({node.Write("kv", 64)}).front();
  ASSERT_TRUE(allocation.owner_pull);
  const auto commit = FabricDirectNode::Commit(allocation, "kv", {node.Range(0, 64, 0)});
  // While this node's GPU is reading the writer's memory, neither an abort nor
  // a repeated commit may answer: the writer takes either as leave to reuse it.
  std::promise<void> entered, release;
  auto released = release.get_future().share();
  node.engine.before_copy = [&] {
    entered.set_value();
    released.wait();
  };
  auto committing = std::async(std::launch::async, [&] {
    return node.pool->BatchCommit({commit}, &node.other).front().commit.success;
  });
  entered.get_future().wait();
  node.engine.before_copy = nullptr;
  auto aborting = std::async(std::launch::async, [&] {
    return node.pool->BatchAbort({{allocation.backend_id, allocation.allocation.slot_id}});
  });
  auto repeating = std::async(std::launch::async, [&] {
    return node.pool->BatchCommit({commit}, &node.other).front().commit.success;
  });
  EXPECT_EQ(aborting.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
  EXPECT_EQ(repeating.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
  release.set_value();
  EXPECT_TRUE(committing.get());
  (void)aborting.get();
  EXPECT_FALSE(repeating.get());
  EXPECT_EQ(node.Stored("kv").front(), node.remote_bytes_[0]);
  EXPECT_EQ(node.engine.copies, 1);
}

TEST(PeerPoolFabricDirect, OwnerPullHoldsPagesPastTtlUntilTheCopySettles) {
  for (const bool fail : {false, true}) {
    SCOPED_TRACE(fail);
    FabricDirectNode node(1, 64, std::chrono::milliseconds(100));
    auto* backend = node.Backend();
    const auto allocation = node.pool->BatchAllocate({node.Write("kv", 64)}).front();
    ASSERT_TRUE(allocation.owner_pull);
    const auto slot = allocation.allocation.slot_id;
    node.engine.fail = fail;
    node.engine.before_copy = [&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(150));
      backend->RunReaperOnceForTest();
      EXPECT_EQ(backend->Capacity().available_bytes, node.total_bytes - FabricDirectNode::kPage);
      EXPECT_FALSE(backend->BatchAbort({slot}).front());
      EXPECT_FALSE(backend->BatchCommit({{slot, "kv"}}).front().success);
      auto competing = PutRequest("new", "dram");
      competing.size = node.total_bytes;
      EXPECT_EQ(node.pool->BatchAllocate({competing}).front().allocation.outcome,
                AllocateOutcome::kFailedNoSpace);
    };
    const auto committed = node.pool->BatchCommit(
        {FabricDirectNode::Commit(allocation, "kv", {node.Range(0, 64, 0)})}, &node.other);
    EXPECT_EQ(committed.front().commit.success, !fail);
    if (!fail) EXPECT_EQ(node.Stored("kv"), node.remote_bytes_);
    // A completed failure returns the page immediately; a completed success
    // can be cleared normally. Neither leaves a destination hold behind.
    if (fail) EXPECT_EQ(backend->Capacity().available_bytes, node.total_bytes);
    node.pool->ClearLocal();
    backend->ClearFullSyncAcked();
    EXPECT_EQ(backend->Capacity().available_bytes, node.total_bytes);
  }
}

TEST(PeerPoolFabricDirect, UnconfirmedOwnerPullKeepsPagesAcrossAbortClearAndShutdown) {
  for (const bool throws : {false, true}) {
    SCOPED_TRACE(throws);
    FabricDirectNode node(1, 64, std::chrono::milliseconds(100));
    auto* backend = node.Backend();
    const auto allocation = node.pool->BatchAllocate({node.Write("kv", 64)}).front();
    ASSERT_TRUE(allocation.owner_pull);
    const auto slot = allocation.allocation.slot_id;
    node.engine.fail = !throws;
    node.engine.failure_code = static_cast<uint32_t>(mori::io::StatusCode::ERR_GPU_OP);
    if (throws) node.engine.before_copy = [] { throw std::runtime_error("completion unknown"); };
    const auto commit = [&] {
      return node.pool->BatchCommit(
          {FabricDirectNode::Commit(allocation, "kv", {node.Range(0, 64, 0)})}, &node.other);
    };
    if (throws)
      EXPECT_THROW(commit(), std::runtime_error);
    else
      EXPECT_FALSE(commit().front().commit.success);
    EXPECT_FALSE(node.pool->BatchAbort({{allocation.backend_id, slot}}).front());
    node.pool->ClearLocal();
    backend->ClearFullSyncAcked();
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    backend->RunReaperOnceForTest();
    EXPECT_EQ(backend->Capacity().available_bytes, node.total_bytes - FabricDirectNode::kPage);
    auto competing = PutRequest("new", "dram");
    competing.size = node.total_bytes;
    EXPECT_EQ(node.pool->BatchAllocate({competing}).front().allocation.outcome,
              AllocateOutcome::kFailedNoSpace);
    backend->Shutdown();
    EXPECT_EQ(node.engine.deregistrations, 0);
    // Simulate a later confirmed completion. Clear invalidated this generation,
    // so even a successful late copy cannot publish the old key.
    EXPECT_FALSE(backend->FinishOwnerPull(slot, "kv", true).success);
    EXPECT_EQ(backend->Capacity().available_bytes, node.total_bytes);
    EXPECT_FALSE(backend->Contains("kv"));
    backend->Shutdown();
    EXPECT_EQ(node.engine.deregistrations, 1);
  }
}

TEST(PeerPoolFabricDirect, OwnerPushWritesAHostTierStraightIntoTheReadersHbm) {
  FabricDirectNode node;
  // Two keys in the tier, written through their own pages.
  for (const std::string key : {"a", "b"}) {
    auto request = PutRequest(key, "dram");
    request.size = 100;
    const auto allocation = node.pool->BatchAllocate({request}).front();
    ASSERT_EQ(allocation.allocation.outcome, AllocateOutcome::kSuccessAllocated);
    auto* backend = node.registry.Get("dram");
    for (uint64_t i = 0; i < 100; ++i) {
      const auto& page = allocation.allocation.pages[i / FabricDirectNode::kPage];
      static_cast<char*>(
          backend->BufferRef(page.buffer_index)
              .host_ptr)[page.page_index * FabricDirectNode::kPage + i % FabricDirectNode::kPage] =
          static_cast<char>((key == "a" ? 1 : 101) + i);
    }
    ASSERT_TRUE(node.pool
                    ->BatchCommit({PoolCommitRequest{
                        {allocation.backend_id, allocation.allocation.slot_id}, key}})
                    .front()
                    .commit.success);
  }
  std::fill(node.remote_bytes_.begin(), node.remote_bytes_.end(), char{0x5A});

  // Ranges that cross a page boundary, land out of order in the reader's
  // memory, and leave the rest of it untouched. "gone" is not in the tier.
  const auto pushed = node.pool->PushToReader({"a", "gone", "b"},
                                              {{node.Range(60, 30, 100), node.Range(0, 10, 0)},
                                               {node.Range(0, 8, 200)},
                                               {node.Range(90, 10, 50)}},
                                              node.other);
  EXPECT_EQ(pushed, (std::vector<bool>{true, false, true}));
  EXPECT_EQ(node.peers.ensured, (std::vector<std::string>{"push:tray-b"}));
  for (size_t i = 0; i < node.remote_bytes_.size(); ++i) {
    char want = 0x5A;
    if (i < 10) want = static_cast<char>(1 + i);
    if (i >= 100 && i < 130) want = static_cast<char>(1 + 60 + (i - 100));
    if (i >= 50 && i < 60) want = static_cast<char>(101 + 90 + (i - 50));
    ASSERT_EQ(node.remote_bytes_[i], want) << i;
  }
  const auto stats = node.pool->GetFabricDirectStats();
  EXPECT_EQ(stats.pushed_reads, 2u);
  EXPECT_EQ(stats.pushed_bytes, 50u);

  // A range past the object, or past the reader's registration, is refused
  // whole: nothing of that key is written.
  std::fill(node.remote_bytes_.begin(), node.remote_bytes_.end(), char{0x5A});
  EXPECT_EQ(node.pool->PushToReader({"a", "b"},
                                    {{node.Range(0, 10, 0), node.Range(95, 10, 20)},
                                     {node.Range(0, 10, node.remote_bytes_.size() - 5)}},
                                    node.other),
            (std::vector<bool>{false, false}));
  for (char byte : node.remote_bytes_) ASSERT_EQ(byte, 0x5A);
  // A failed copy is a failed read, and a reader that cannot be registered
  // is not written at all.
  node.engine.fail = true;
  EXPECT_EQ(node.pool->PushToReader({"a"}, {{node.Range(0, 10, 0)}}, node.other),
            (std::vector<bool>{false}));
  node.engine.fail = false;
  node.peers.reachable = false;
  EXPECT_EQ(node.pool->PushToReader({"a"}, {{node.Range(0, 10, 0)}}, {"tray-c", "engine-desc"}),
            (std::vector<bool>{false}));
}

TEST(PeerPoolLocalEviction, WatermarksCanBeReplacedWhileThePoolRuns) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("dram")), 0.9, 0.5));
  for (int i = 0; i < 8; ++i) CommitKey(&pool, "k" + std::to_string(i));
  auto* dram = registry.Get("dram");
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  ASSERT_EQ(dram->OwnedKeyCount(), 8u) << "8 of 10 pages is under the high watermark";

  // A pair that is refused changes nothing.
  std::string error;
  EXPECT_FALSE(pool.SetEvictionWatermarks(TierType::DRAM, 0.5, 0.7, &error));
  EXPECT_NE(error.find("0 < low < high <= 1"), std::string::npos) << error;
  EXPECT_FALSE(pool.SetEvictionWatermarks(TierType::SSD, 0.9, 0.5, &error));
  EXPECT_NE(error.find("no SSD backend"), std::string::npos) << error;
  ASSERT_EQ(pool.EvictionWatermarksInForce().size(), 1u);
  EXPECT_EQ(pool.EvictionWatermarksInForce().front().high, 0.9);

  // Lowered under the usage: the worker drains to the new low, coldest first.
  ASSERT_TRUE(pool.SetEvictionWatermarks(TierType::DRAM, 0.6, 0.3, &error)) << error;
  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 3; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_EQ(dram->OwnedKeyCount(), 3u);
  for (int i = 5; i < 8; ++i) EXPECT_TRUE(dram->Contains("k" + std::to_string(i))) << i;
  const auto in_force = pool.EvictionWatermarksInForce();
  ASSERT_EQ(in_force.size(), 1u);
  EXPECT_EQ(in_force.front().backend, "dram");
  EXPECT_EQ(in_force.front().tier, TierType::DRAM);
  EXPECT_EQ(in_force.front().high, 0.6);
  // The pair it started with stands, and the one accepted change is counted
  // (the two refused ones are not): what a writer needs to put it back, and to
  // see that somebody else wrote.
  EXPECT_EQ(in_force.front().high_at_start, 0.9);
  EXPECT_EQ(in_force.front().low_at_start, 0.5);
  EXPECT_EQ(in_force.front().version, 1u);
  EXPECT_EQ(in_force.front().low, 0.3);
}

TEST(PeerPoolLocalEviction, AWatermarkOffloadTierFollowsTheReplacedWatermarks) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 10);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 40);
  // The policy offloads at 0.4; eviction starts as PoolClient starts it, from the same pair.
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kWatermark), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("hot")), 0.4, 0.2));

  // Raised: 6 of 10 pages used to be over the offload watermark and is not any more.
  ASSERT_TRUE(pool.SetEvictionWatermarks(TierType::DRAM, 0.9, 0.8));
  for (int i = 0; i < 6; ++i) CommitKey(&pool, "k" + std::to_string(i));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(registry.Get("hot")->OwnedKeyCount(), 6u);
  EXPECT_EQ(registry.Get("cold")->OwnedKeyCount(), 0u) << "offload still ran at the policy's 0.4";

  // Lowered again, with no put after it: the tier is over the new pair now and moves down
  // to it at once, not when the next commit happens to look.
  ASSERT_TRUE(pool.SetEvictionWatermarks(TierType::DRAM, 0.4, 0.2));
  for (int i = 0; i < 200 && registry.Get("cold")->OwnedKeyCount() < 4; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_GE(registry.Get("cold")->OwnedKeyCount(), 4u) << "an idle node kept the old level";
  EXPECT_LE(registry.Get("hot")->OwnedKeyCount(), 2u);
}

// ---- Pool rules: the four management decisions follow the key's class ----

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

// A put that names its class: the pool and tag travel in the request.
PoolPlacementRequest ClassedRequest(std::string key, const std::string& rule_pool, uint32_t tag,
                                    std::string backend_name = {}) {
  auto request = PutRequest(std::move(key), std::move(backend_name));
  request.rule_pool = rule_pool;
  request.rule_tag = tag;
  return request;
}

PoolAllocateResult CommitClassed(PeerPool* pool, const std::string& key,
                                 const std::string& rule_pool, uint32_t tag,
                                 const std::string& backend_name = {}) {
  auto allocation =
      pool->BatchAllocate({ClassedRequest(key, rule_pool, tag, backend_name)}).front();
  EXPECT_EQ(allocation.allocation.outcome, AllocateOutcome::kSuccessAllocated) << key;
  EXPECT_TRUE(pool->BatchCommit({PoolCommitRequest{
                                    {allocation.backend_id, allocation.allocation.slot_id}, key}})
                  .front()
                  .commit.success)
      << key;
  return allocation;
}

TEST(PeerPoolRules, ADeclinedClassIsNotStoredUntilItsRuleChanges) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10);
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"7": {"admit": false}}})"));

  auto result = pool.BatchAllocate({ClassedRequest("declined", "state", 7)}).front();
  EXPECT_TRUE(result.declined);
  EXPECT_FALSE(result.in_flight);
  EXPECT_EQ(result.allocation.outcome, AllocateOutcome::kFailed);
  EXPECT_EQ(registry.Get("dram")->OwnedKeyCount(), 0u);
  CommitKey(&pool, "unclassified");           // a put without a class is unaffected
  CommitClassed(&pool, "other", "state", 1);  // and so is another class of the pool

  // Replace the table while the pool runs: the same class is stored from now on.
  ASSERT_TRUE(pool.Rules().SetTableJson("state", "{}"));
  CommitClassed(&pool, "declined", "state", 7);
  EXPECT_TRUE(pool.BatchResolve({"declined"}, false).front().resolved.found);
  EXPECT_TRUE(pool.BatchResolve({"unclassified"}, false).front().resolved.found);
}

// Found in a live run: a connector retries a put that did not store.  Each
// retry carries the class again, so it is declined again, never stored as an
// object without one.
TEST(PeerPoolRules, ADeclinedPutStaysDeclinedWhenItIsRetried) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10);
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"7": {"admit": false}}})"));

  for (int attempt = 0; attempt < 3; ++attempt) {
    auto result = pool.BatchAllocate({ClassedRequest("declined", "state", 7)}).front();
    EXPECT_TRUE(result.declined) << "attempt " << attempt;
    EXPECT_EQ(result.allocation.outcome, AllocateOutcome::kFailed) << "attempt " << attempt;
  }
  EXPECT_EQ(registry.Get("dram")->OwnedKeyCount(), 0u);
  const std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "7", {"declined"}), 3) << state;
  EXPECT_EQ(ClassNumber(state, "state", "7", {"admitted"}), 0) << state;

  ASSERT_TRUE(pool.Rules().SetTableJson("state", "{}"));
  CommitClassed(&pool, "declined", "state", 7);
  EXPECT_EQ(ClassNumber(pool.Rules().StateJson(), "state", "7", {"admitted"}), 1);
}

// The class is the put's: a key stored without one has none afterwards, and a
// put of a key that is already stored changes nothing.
TEST(PeerPoolRules, TheClassComesWithThePutThatStoresTheKey) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10);
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  EXPECT_FALSE(pool.Rules().Active());
  CommitKey(&pool, "plain");
  EXPECT_FALSE(pool.Rules().Active()) << "puts without a class leave the rules off";

  CommitClassed(&pool, "ruled", "kv", 4);
  EXPECT_TRUE(pool.Rules().Active());
  // Both keys are stored: the second put of each is answered as existing.
  for (const char* key : {"plain", "ruled"}) {
    EXPECT_EQ(pool.BatchAllocate({ClassedRequest(key, "kv", 9)}).front().allocation.outcome,
              AllocateOutcome::kSuccessAlreadyExists)
        << key;
  }
  std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"live", "DRAM", "keys"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "9", {"admitted"}), -1) << "nothing joined tag 9: " << state;

  // Re-tagging moves a key that has a class and skips the one that has none.
  EXPECT_EQ(pool.Rules().Retag("kv", {"ruled", "plain", "absent"}, {9}), 1u);
  state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"live", "DRAM", "keys"}), 0) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "9", {"live", "DRAM", "keys"}), 1) << state;
}

// The class is kept with the slot from allocation to commit, also when the
// first candidate has no room and the put moves on to the next.
TEST(PeerPoolRules, TheClassFollowsThePutToTheTierThatHasRoom) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 2);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 20);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);

  CommitClassed(&pool, "first", "kv", 4);
  CommitClassed(&pool, "second", "kv", 4);
  CommitClassed(&pool, "overflow", "kv", 4);
  ASSERT_TRUE(registry.Get("cold")->Contains("overflow"));
  const std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"admitted"}), 3) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"live", "DRAM", "keys"}), 2) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"live", "SSD", "keys"}), 1) << state;
}

// A put that is aborted stores nothing and leaves no class behind.
TEST(PeerPoolRules, AnAbortedPutLeavesNoClass) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10);
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);

  auto allocation = pool.BatchAllocate({ClassedRequest("aborted", "kv", 4)}).front();
  ASSERT_EQ(allocation.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_TRUE(
      pool.BatchAbort({PoolSlotRef{allocation.backend_id, allocation.allocation.slot_id}}).front());
  CommitKey(&pool, "aborted");  // put again, this time without a class
  const std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"declared"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"admitted"}), 0) << state;
  EXPECT_EQ(pool.Rules().Retag("kv", {"aborted"}, {4}), 0u);
}

// Found in the same run: with the entry tier full, a put used to be placed
// straight on the next tier, also for a class whose rule keeps it off that tier.
TEST(PeerPoolRules, AClassWithDemoteOffIsNotPlacedOnTheNextTierWhenItsOwnIsFull) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 2);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 20);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* hot = registry.Get("hot");
  auto* cold = registry.Get("cold");
  ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"1": {"demote": false}}})"));

  CommitKey(&pool, "fill0");
  CommitKey(&pool, "fill1");
  ASSERT_EQ(hot->OwnedKeyCount(), 2u);

  // An unclassified put overflows to the next tier, as before.
  CommitKey(&pool, "plain");
  EXPECT_TRUE(cold->Contains("plain"));

  // A put of the class does not: it fails for lack of space on its own tier.
  auto result = pool.BatchAllocate({ClassedRequest("kept-off", "state", 1)}).front();
  EXPECT_EQ(result.allocation.outcome, AllocateOutcome::kFailedNoSpace);
  EXPECT_FALSE(result.declined);
  EXPECT_FALSE(cold->Contains("kept-off"));
  EXPECT_FALSE(hot->Contains("kept-off"));
}

// "Its own tier" is the logical tier, not the medium: two tiers of one medium are two tiers.
TEST(PeerPoolRules, AClassWithDemoteOffIsNotPlacedOnANextTierOfTheSameMedium) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 2);
  RegisterPageBackend(&registry, &engine, "cold", TierType::DRAM, kHostPage, 20);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* hot = registry.Get("hot");
  auto* cold = registry.Get("cold");
  ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"1": {"demote": false}}})"));

  CommitKey(&pool, "fill0");
  CommitKey(&pool, "fill1");
  ASSERT_EQ(hot->OwnedKeyCount(), 2u);
  CommitKey(&pool, "plain");
  EXPECT_TRUE(cold->Contains("plain")) << "an unclassified put overflows to the next tier";

  auto result = pool.BatchAllocate({ClassedRequest("kept-off", "state", 1)}).front();
  EXPECT_EQ(result.allocation.outcome, AllocateOutcome::kFailedNoSpace);
  EXPECT_FALSE(cold->Contains("kept-off"));
  // The other demote setting still overflows.
  CommitClassed(&pool, "may-go-down", "state", 2);
  EXPECT_TRUE(cold->Contains("may-go-down"));
}

// ...and one tier may hold several media: a put of the class may use any member of its tier.
TEST(PeerPoolRules, AClassWithDemoteOffMayUseAnotherMediumOfItsOwnTier) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 2);
  RegisterPageBackend(&registry, &engine, "ssd", TierType::SSD, kHostPage, 20);
  LogicalTierConfig kv;
  kv.members = {{"dram", 1}, {"ssd", 1}};
  auto compiled = LogicalTierGraph::Compile({kv}, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  auto order_of = MakeTieredPlacementPolicy(compiled.graph);
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* dram = registry.Get("dram");
  auto* ssd = registry.Get("ssd");
  const uint32_t dram_id = registry.BackendId(dram);
  ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"1": {"demote": false}}})"));

  // Keys whose first choice in the tier is the DRAM member: two fill it, the third finds it full.
  std::vector<std::string> dram_first;
  for (int i = 0; dram_first.size() < 3 && i < 1000; ++i) {
    const std::string key = "k" + std::to_string(i);
    const auto order = order_of->PutOrder(registry, ClassedRequest(key, "state", 1));
    if (order.size() == 2 && order.front() == dram_id) dram_first.push_back(key);
  }
  ASSERT_EQ(dram_first.size(), 3u);
  CommitClassed(&pool, dram_first[0], "state", 1);
  CommitClassed(&pool, dram_first[1], "state", 1);
  ASSERT_EQ(dram->OwnedKeyCount(), 2u);

  CommitClassed(&pool, dram_first[2], "state", 1);
  EXPECT_TRUE(ssd->Contains(dram_first[2])) << "the tier's other member is still its own tier";
}

TEST(PeerPoolRules, AFastAgeingClassLeavesBeforeOlderUnclassifiedKeys) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  auto* dram = registry.Get("dram");
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(dram), 0.9, 0.5));
  ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"1": {"weight": 1000}}})"));

  for (int i = 0; i < 5; ++i) CommitKey(&pool, "k" + std::to_string(i));
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  for (int i = 0; i < 3; ++i) {
    CommitClassed(&pool, "s" + std::to_string(i), "state", 1);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CommitKey(&pool, "k5");  // the ninth page crosses the high watermark

  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  for (int i = 0; i < 3; ++i) {
    EXPECT_FALSE(dram->Contains("s" + std::to_string(i))) << "younger, but ages 1000x as fast";
  }
  EXPECT_FALSE(dram->Contains("k0")) << "then the oldest unclassified key";
  for (int i = 1; i <= 5; ++i) EXPECT_TRUE(dram->Contains("k" + std::to_string(i))) << i;
}

// Found in an E2E run (2026-12-09). A lookup leases the keys it finds (UMBP_LOOKUP_LEASE_MS), and
// the medium leaves leased keys out of its eviction offers. With weighted rules the pass ranks only
// what scores above the medium's coldest window: when that window is full of slow-ageing keys
// nothing in it qualifies, and the only candidates left are the fast-ageing keys from the rules'
// own list. If those are leased the pass frees nothing and gives up, although unleased keys further
// up could go.
TEST(PeerPoolRules, LeasedFastAgeingKeysDoNotHoldUpEviction) {
  setenv("UMBP_LOOKUP_LEASE_MS", "8000", 1);
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 200,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  unsetenv("UMBP_LOOKUP_LEASE_MS");
  auto* dram = registry.Get("dram");
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(dram), 0.9, 0.5));
  ASSERT_TRUE(pool.Rules().SetTableJson(
      "state", R"({"rules": {"1": {"weight": 0.001}, "9": {"weight": 1000}}})"));

  // The cold end of the tier: 100 slow-ageing keys, more than one eviction window (64).
  for (int i = 0; i < 100; ++i) CommitClassed(&pool, "slow" + std::to_string(i), "state", 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  // 70 fast-ageing keys, which a later request looks up: leased for the lookup window.
  std::vector<std::string> fast;
  for (int i = 0; i < 70; ++i) {
    fast.push_back("fast" + std::to_string(i));
    CommitClassed(&pool, fast.back(), "state", 9);
  }
  EXPECT_EQ(pool.Lookup(fast), std::vector<bool>(fast.size(), true));
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  // 10 plain keys take the tier to its high watermark (180 of 200 pages) with the last of them:
  // a pass that started one put earlier would take its budget from 180 pages and leave the
  // tier one key over the low watermark when the last put lands.
  for (int i = 0; i < 10; ++i) CommitKey(&pool, "plain" + std::to_string(i));
  ASSERT_GE(dram->OwnedKeyCount(), 180u);

  // 110 keys are unleased; reaching the low watermark (100 pages) needs 80 of them.
  EXPECT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 100; }, std::chrono::seconds(3)))
      << "owned " << dram->OwnedKeyCount() << ", stalled " << pool.LocalEvictionStats().stalled
      << ", rounds " << pool.LocalEvictionStats().rounds << ", evicted "
      << pool.LocalEvictionStats().keys;
  for (const auto& key : fast) EXPECT_TRUE(dram->Contains(key)) << key << " is leased";
}

// A weighted pass sends the keys it chose down and returns; they stay on the tier until the
// worker has copied each.  The passes that run meanwhile must not walk them again: a pass that
// re-weighed what was in flight on every fetch, to count it as covered, spent the rounds of a
// full tier (and the pool's lock) on the keys it had already sent away, the worker that moves
// them waited for that lock, and the tier stayed full.  What is in flight is counted once and
// a fetch hands the pass what it still needs, so the classes' orders are looked at about once
// a key that leaves.
// A lower tier that takes `per_copy` for each copy: the demotion worker is the slow part, as a
// drive is, and the keys it has not copied yet stay in the upper tier.
class PacedEngine final : public TransferEngine {
 public:
  explicit PacedEngine(std::chrono::microseconds per_copy) : per_copy_(per_copy) {}
  const char* Name() const override { return "paced"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return inner_.RegisterMemory(base, size, loc, device);
  }
  void Deregister(const TransferRef& ref) override { inner_.Deregister(ref); }
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return inner_.CanHandle(src, dst);
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items) const override {
    return inner_.CreatePlanBuilder(expected_items);
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    std::this_thread::sleep_for(per_copy_);
    return inner_.Submit(std::move(plans));
  }

 private:
  LocalCopyEngine inner_;
  const std::chrono::microseconds per_copy_;
};

// What a tier under steady puts gets rid of in `seconds`, with the table `rules` in force:
// (keys that reached the lower tier, puts that found no room, eviction rounds, window offers
// the rules looked up).
struct Drain {
  size_t landed = 0, no_room = 0, rounds = 0, offers = 0, puts = 0;
  size_t most_in_a_hold = 0;  // the most keys the rules looked up in one hold of the lock
};
Drain DrainUnderPuts(const char* rules, int seconds, size_t pages = 40000, double rate = 1500.0,
                     bool classed = true) {
  PacedEngine engine(std::chrono::microseconds(400));  // 2,500 copies a second at the most
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, pages,
                      std::chrono::milliseconds(1));
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 10 * pages);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  EXPECT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  if (rules[0] != 0) EXPECT_TRUE(pool.Rules().SetTableJson("kv", rules));
  auto* hot = registry.Get("hot");
  auto* cold = registry.Get("cold");
  Drain out;
  int next = 0;
  // One key in fifty is of the small class 11, the others of class 0.
  const uint32_t hot_id = registry.BackendId(hot);
  const auto put = [&] {
    const int i = next++;
    const std::string key = "k" + std::to_string(i);
    // `classed` false: only the small class names itself; the others are put with no class.
    const auto got =
        pool.BatchAllocate({i % 50 == 0 || classed ? ClassedRequest(key, "kv", i % 50 == 0 ? 11 : 0)
                                                   : PutRequest(key)})
            .front();
    ++out.puts;
    const bool stored = got.allocation.outcome == AllocateOutcome::kSuccessAllocated;
    if (!stored || got.backend_id != hot_id) ++out.no_room;  // refused, or sent past the tier
    if (stored) {
      pool.BatchCommit({PoolCommitRequest{{got.backend_id, got.allocation.slot_id}, key}});
    }
  };
  for (size_t i = 0; i < pages * 925 / 1000; ++i) put();  // up to 92.5 %, under the high watermark
  out.puts = out.no_room = 0;
  EXPECT_TRUE(pool.EnableLocalEviction(registry.BackendId(hot), 0.95, 0.90));
  // 1,500 puts a second: under what the lower tier takes, so a pass that costs nothing keeps up.
  const auto begin = std::chrono::steady_clock::now();
  const auto end = begin + std::chrono::seconds(seconds);
  size_t due = 0;
  while (std::chrono::steady_clock::now() < end) {
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin);
    for (due = static_cast<size_t>(elapsed.count() * rate); out.puts < due;) put();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  out.landed = pool.TransitionMetrics().succeeded;
  (void)cold;
  out.rounds = pool.LocalEvictionStats().rounds;
  out.offers = pool.Rules().OffersWeighedForTest();
  out.most_in_a_hold = pool.Rules().MostWeighedInAHoldForTest();
  return out;
}

TEST(PeerPoolRules, AWeightOnASmallClassDoesNotSlowTheTierDown) {
  // More puts than the lower tier takes, so keys are on their way all along.  A pass that
  // steps past all of them for every few keys put looked up thousands of the medium's offers
  // for each key that left, under the pool's lock, and the worker landed half as many.
  const Drain plain = DrainUnderPuts("", 5, 100000, 3000.0);
  const Drain weighted = DrainUnderPuts(R"({"rules": {"11": {"weight": 2}}})", 5, 100000, 3000.0);
  const std::string told =
      "plain: " + std::to_string(plain.landed) + " keys landed below in " +
      std::to_string(plain.rounds) + " rounds; weighted: " + std::to_string(weighted.landed) +
      " in " + std::to_string(weighted.rounds) + " rounds, " + std::to_string(weighted.offers) +
      " offers looked up, " + std::to_string(weighted.no_room) + " puts found no room";
  EXPECT_GE(weighted.landed * 10, plain.landed * 8) << told;
  EXPECT_LE(weighted.offers, 200 * weighted.landed) << told;
  std::cout << told << std::endl;
}

TEST(PeerPoolRules, AWeightedPassDoesNotWalkTheKeysItHasSentDown) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 2000,
                      std::chrono::milliseconds(1));
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 4000);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* hot = registry.Get("hot");
  auto* cold = registry.Get("cold");
  ASSERT_TRUE(pool.Rules().SetTableJson(
      "kv", R"({"rules": {"10": {"weight": 2}, "20": {"weight": 4}, "30": {"weight": 8}}})"));
  // Three fast-ageing classes fill the tier past its high watermark: 1,900 of 2,000 pages.
  for (int i = 0; i < 1900; ++i) {
    CommitClassed(&pool, "k" + std::to_string(i), "kv", 10 * (1 + i % 3));
  }
  ASSERT_EQ(hot->OwnedKeyCount(), 1900u);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const uint64_t weighed_before = pool.Rules().KeysWeighedForTest();

  // The pass has 900 pages to free (1,900 down to the low watermark of 1,000), key by key.
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(hot), 0.9, 0.5));
  ASSERT_TRUE(WaitUntil([&] { return hot->OwnedKeyCount() <= 1000; }, std::chrono::seconds(20)))
      << "owned " << hot->OwnedKeyCount() << ", rounds " << pool.LocalEvictionStats().rounds
      << ", stalled " << pool.LocalEvictionStats().stalled;
  // Not past the low watermark by more than a batch: what was in flight was counted, not sent
  // down a second time by the rounds that ran while the worker copied.
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  EXPECT_GE(hot->OwnedKeyCount(), 1000u - 64u);
  const size_t moved = 1900 - hot->OwnedKeyCount();
  EXPECT_EQ(cold->OwnedKeyCount(), moved);
  const uint64_t weighed = pool.Rules().KeysWeighedForTest() - weighed_before;
  EXPECT_LE(weighed, 2 * moved) << "the classes' orders were walked " << weighed << " keys for "
                                << moved << " that left, in " << pool.LocalEvictionStats().rounds
                                << " rounds";
  EXPECT_EQ(pool.Rules().LeavingBytes(registry.BackendId(hot)), 0u);
  EXPECT_EQ(pool.LocalEvictionStats().stalled, 0u);
}

// The bytes of a key whose demotion is queued are leaving its tier until the demotion is over,
// however it ends: the copy lands, a failed copy is retried and lands, or it is given up and
// the key dropped.  A count that outlived its demotion would be covered bytes that never
// leave, and a full tier the passes take for one that is draining.
TEST(PeerPoolRules, TheBytesOfAQueuedDemotionAreLeavingUntilItIsOver) {
  constexpr uint64_t kPageSize = 4096;
  FailingEngine engine(/*failures=*/0);
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPageSize, 8);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kPageSize, 8);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  const uint32_t hot = registry.BackendId(registry.Get("hot"));
  for (const char* key : {"lands", "retried", "given_up", "stays"}) {
    CommitClassed(&pool, key, "kv", 30);
  }
  EXPECT_EQ(pool.Rules().LeavingBytes(hot), 0u);

  // Held back by a copy that keeps failing: both are leaving, and a second request for one
  // of them counts nothing more.
  engine.FailNext(1000000);
  auto evicted = pool.Evict(
      {PoolEvictRequest{"lands", TierType::DRAM}, PoolEvictRequest{"retried", TierType::DRAM}},
      PoolEvictMode::kReclaim);
  EXPECT_EQ(evicted[0].outcome, PoolEvictOutcome::kDemotionQueued);
  EXPECT_EQ(evicted[1].outcome, PoolEvictOutcome::kDemotionQueued);
  EXPECT_EQ(pool.Rules().LeavingBytes(hot), 2 * kPageSize);
  evicted = pool.Evict({PoolEvictRequest{"retried", TierType::DRAM}}, PoolEvictMode::kReclaim);
  EXPECT_EQ(evicted[0].outcome, PoolEvictOutcome::kInFlight);
  EXPECT_EQ(pool.Rules().LeavingBytes(hot), 2 * kPageSize);
  // A demotion that failed and will be tried again is still leaving.
  ASSERT_TRUE(WaitUntil([&] { return pool.TransitionMetrics().retried >= 2; }));
  EXPECT_EQ(pool.Rules().LeavingBytes(hot), 2 * kPageSize);
  // The copies land: nothing is leaving, and the keys are counted where they are.
  engine.FailNext(0);
  ASSERT_TRUE(WaitForKeyGone(&registry, "hot", "lands"));
  ASSERT_TRUE(WaitForKeyGone(&registry, "hot", "retried"));
  EXPECT_TRUE(WaitUntil([&] { return pool.Rules().LeavingBytes(hot) == 0; }));

  // Given up: the key is dropped, and its bytes are leaving no more.
  pool.SetEvictDemotionRetryBudgetForTest(std::chrono::milliseconds{50});
  engine.FailNext(1000000);
  pool.Evict({PoolEvictRequest{"given_up", TierType::DRAM}}, PoolEvictMode::kReclaim);
  EXPECT_EQ(pool.Rules().LeavingBytes(hot), kPageSize);
  ASSERT_TRUE(WaitForKeyGone(&registry, "hot", "given_up"));
  EXPECT_TRUE(WaitUntil([&] { return pool.Rules().LeavingBytes(hot) == 0; }));
  EXPECT_EQ(pool.TransitionMetrics().dropped, 1u);
  EXPECT_TRUE(registry.Get("hot")->Contains("stays"));
}

TEST(PeerPoolRules, ASlowAgeingClassOutlivesYoungerUnclassifiedKeys) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  auto* dram = registry.Get("dram");
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(dram), 0.9, 0.5));
  ASSERT_TRUE(pool.Rules().SetTableJson("kv", R"({"default": {"weight": 0.001}})"));

  for (int i = 0; i < 3; ++i) {
    CommitClassed(&pool, "p" + std::to_string(i), "kv", 0);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  for (int i = 0; i < 6; ++i) {
    CommitKey(&pool, "k" + std::to_string(i));
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
  }

  ASSERT_TRUE(WaitUntil([&] { return dram->OwnedKeyCount() <= 5; }));
  for (int i = 0; i < 3; ++i) {
    EXPECT_TRUE(dram->Contains("p" + std::to_string(i))) << "oldest, but ages 1000x slower";
  }
  EXPECT_FALSE(dram->Contains("k0"));
  EXPECT_TRUE(dram->Contains("k5"));
}

TEST(PeerPoolRules, AClassWithDemoteOffIsDroppedNotWrittenToTheNextTier) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 20);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* hot = registry.Get("hot");
  auto* cold = registry.Get("cold");
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(hot), 0.9, 0.5));
  ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"1": {"demote": false}}})"));

  for (int i = 0; i < 2; ++i) {
    CommitClassed(&pool, "d" + std::to_string(i), "state", 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
  }
  for (int i = 0; i < 7; ++i) {
    CommitKey(&pool, "k" + std::to_string(i));
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
  }

  ASSERT_TRUE(WaitUntil([&] { return hot->OwnedKeyCount() <= 5; }));
  ASSERT_TRUE(WaitForKey(&registry, "cold", "k1"));
  for (int i = 0; i < 2; ++i) {
    const std::string key = "d" + std::to_string(i);
    EXPECT_FALSE(hot->Contains(key)) << key;
    EXPECT_FALSE(cold->Contains(key)) << key << " was demoted although its rule says drop";
    EXPECT_FALSE(pool.BatchResolve({key}, false).front().resolved.found) << key;
  }
  for (int i = 0; i < 2; ++i) {
    const std::string key = "k" + std::to_string(i);
    EXPECT_TRUE(cold->Contains(key)) << key << " should have been demoted as before";
  }
  const std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"dropped"}), 2) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"dropped_unread"}), 2) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"demoted"}), 0) << state;

  // The caller wanted a dropped key after all and puts it again.
  CommitClassed(&pool, "d0", "state", 1);
  EXPECT_EQ(ClassNumber(pool.Rules().StateJson(), "state", "1", {"lost"}), 1);
}

TEST(PeerPoolRules, APromoteRuleOverridesTheTiersTrigger) {
  constexpr auto kShortLease = std::chrono::milliseconds(1);
  for (const bool tier_promotes : {false, true}) {
    LocalCopyEngine engine;
    BackendRegistry registry;
    RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 8, kShortLease);
    RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 8, kShortLease);
    auto tiers = HotColdTiers(PoolOffloadTrigger::kOnEvict);
    if (tier_promotes) tiers.back().promote_trigger = PoolPromoteTrigger::kOnRead;
    auto compiled = LogicalTierGraph::Compile(tiers, registry);
    ASSERT_TRUE(compiled.ok()) << compiled.error;
    PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    // The rule says the opposite of the tier.
    ASSERT_TRUE(pool.Rules().SetTableJson(
        "state", tier_promotes ? R"({"rules": {"1": {"promote": "never"}}})"
                               : R"({"rules": {"1": {"promote": "on_read"}}})"));
    CommitClassed(&pool, "ruled", "state", 1, "cold");
    CommitKey(&pool, "plain", "cold");

    ASSERT_TRUE(pool.BatchResolve({"ruled", "plain"}, false).front().resolved.found);
    if (tier_promotes) {
      ASSERT_TRUE(WaitForKey(&registry, "hot", "plain"));
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      EXPECT_FALSE(registry.Get("hot")->Contains("ruled")) << "its rule says never";
    } else {
      ASSERT_TRUE(WaitForKey(&registry, "hot", "ruled")) << "its rule says on_read";
      EXPECT_FALSE(registry.Get("hot")->Contains("plain"));
    }
  }
}

TEST(PeerPoolRules, CountersSeeStoresReadsAndTouches) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10);
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  CommitClassed(&pool, "a", "kv", 4);
  CommitClassed(&pool, "b", "kv", 4);
  ASSERT_TRUE(pool.BatchResolve({"a"}, false).front().resolved.found);
  pool.BatchTouch({"a", "b", "absent"});
  const std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"admitted"}), 2) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"admitted_bytes"}), 2 * kHostPage) << "whole pages";
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"reads"}), 1) << state;
  const double object_bytes = static_cast<double>(PutRequest("a").size);
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"read_bytes"}), object_bytes) << "the value, not pages";
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"read_bytes_by_tier", "DRAM"}), object_bytes) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"touches"}), 2) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"live", "DRAM", "keys"}), 2) << state;

  pool.ClearLocal();
  const std::string cleared = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(cleared, "kv", "4", {"admitted"}), 2) << "totals outlive a clear";
  EXPECT_EQ(ClassNumber(cleared, "kv", "4", {"live", "DRAM", "keys"}), -1) << cleared;
}

// ---- Run-time watermarks: one call is one commit, for a medium or for one backend ----

std::pair<double, double> PairInForce(const PeerPool& pool, const std::string& backend) {
  for (const auto& w : pool.EvictionWatermarksInForce()) {
    if (w.backend == backend) return {w.high, w.low};
  }
  return {0, 0};
}

TEST(PeerPoolLocalEviction, AMixedWatermarkTierRefusesAPairForSomeOfItsMembers) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "d", TierType::DRAM, kHostPage, 10);
  RegisterPageBackend(&registry, &engine, "s", TierType::SSD, kHostPage, 10);
  RegisterPageBackend(&registry, &engine, "below", TierType::SSD, kHostPage, 40);
  LogicalTierConfig mixed;
  mixed.name = "mixed";
  mixed.entry = true;
  mixed.members = {{"d", 1}, {"s", 1}};
  mixed.offload_to = {"below"};
  mixed.trigger = PoolOffloadTrigger::kWatermark;
  mixed.high_watermark = 0.9;
  mixed.low_watermark = 0.8;
  LogicalTierConfig below;
  below.name = "below";
  below.members = {{"below", 1}};
  auto compiled = LogicalTierGraph::Compile({mixed, below}, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("d")), 0.9, 0.8));
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("s")), 0.9, 0.8));
  for (int i = 0; i < 7; ++i) CommitKey(&pool, "s" + std::to_string(i), "s");  // s at 70 %
  for (int i = 0; i < 3; ++i) CommitKey(&pool, "d" + std::to_string(i), "d");  // d at 30 %

  // The tier offloads d and s by one pair: (0.6, 0.5) for DRAM alone would offload s.
  std::string error;
  EXPECT_FALSE(pool.SetEvictionWatermarks(TierType::DRAM, 0.6, 0.5, &error));
  EXPECT_NE(error.find("holds 's' too"), std::string::npos) << error;
  EXPECT_FALSE(pool.SetEvictionWatermarks(TierType::UNKNOWN, 0.6, 0.5, &error, "d"));
  EXPECT_NE(error.find("holds 's' too"), std::string::npos) << error;
  EXPECT_EQ(PairInForce(pool, "d"), std::make_pair(0.9, 0.8));
  EXPECT_EQ(PairInForce(pool, "s"), std::make_pair(0.9, 0.8));
  EXPECT_EQ(pool.TierWatermarksForTest(0), std::make_pair(0.9, 0.8));
  CommitKey(&pool, "d3", "d");  // a commit runs the offload scan
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(registry.Get("below")->OwnedKeyCount(), 0u) << "s was offloaded at a refused pair";
}

TEST(PeerPoolLocalEviction, OneBackendOfAMediumCanBeSetAndRestoredAlone) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 10);
  RegisterPageBackend(&registry, &engine, "cold", TierType::DRAM, kHostPage, 10);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kWatermark), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("hot")), 0.9, 0.8));
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("cold")), 0.7, 0.6));

  std::string error;
  ASSERT_TRUE(pool.SetEvictionWatermarks(TierType::UNKNOWN, 0.85, 0.75, &error, "hot")) << error;
  EXPECT_EQ(PairInForce(pool, "hot"), std::make_pair(0.85, 0.75));
  EXPECT_EQ(PairInForce(pool, "cold"), std::make_pair(0.7, 0.6)) << "only the named backend";
  EXPECT_EQ(pool.TierWatermarksForTest(0), std::make_pair(0.85, 0.75)) << "its tier follows";

  // The medium form gives both one pair; each is then put back by its name.
  ASSERT_TRUE(pool.SetEvictionWatermarks(TierType::DRAM, 0.5, 0.4, &error)) << error;
  EXPECT_EQ(PairInForce(pool, "hot"), PairInForce(pool, "cold"));
  ASSERT_TRUE(pool.SetEvictionWatermarks(TierType::UNKNOWN, 0.9, 0.8, &error, "hot")) << error;
  ASSERT_TRUE(pool.SetEvictionWatermarks(TierType::UNKNOWN, 0.7, 0.6, &error, "cold")) << error;
  EXPECT_EQ(PairInForce(pool, "hot"), std::make_pair(0.9, 0.8));
  EXPECT_EQ(PairInForce(pool, "cold"), std::make_pair(0.7, 0.6));

  EXPECT_FALSE(pool.SetEvictionWatermarks(TierType::UNKNOWN, 0.9, 0.8, &error, "absent"));
  EXPECT_NE(error.find("no 'absent' backend evicts locally"), std::string::npos) << error;
}

// Two writers at once must not leave eviction on one writer's pair and offload on the other's.
TEST(PeerPoolLocalEviction, ConcurrentSettersLeaveOnePairInForce) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 64);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 64);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kWatermark), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(registry.Get("hot")), 0.95, 0.9));
  ASSERT_TRUE(pool.SetEvictionWatermarks(TierType::DRAM, 0.95, 0.9));
  for (int i = 0; i < 8; ++i) CommitKey(&pool, "k" + std::to_string(i));

  constexpr int kRounds = 20000;
  std::atomic<int> go{0};
  std::atomic<int> done{0};
  std::atomic<bool> stop{false};
  const auto setter = [&](double high, double low) {
    for (int seen = 0;; ++seen) {
      while (go.load(std::memory_order_acquire) == seen) {
        if (stop.load(std::memory_order_acquire)) return;
        std::this_thread::yield();
      }
      pool.SetEvictionWatermarks(TierType::DRAM, high, low);
      done.fetch_add(1, std::memory_order_release);
    }
  };
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {  // data-path load on the pool's lock, as a serving node has
    threads.emplace_back([&, t] {
      const std::vector<std::string> keys = {"k" + std::to_string(t), "k" + std::to_string(t + 4)};
      while (!stop.load(std::memory_order_acquire)) pool.BatchTouch(keys);
    });
  }
  threads.emplace_back(setter, 0.95, 0.9);
  threads.emplace_back(setter, 0.85, 0.8);
  int split = 0;
  for (int round = 0; round < kRounds; ++round) {
    done.store(0, std::memory_order_release);
    go.fetch_add(1, std::memory_order_release);
    while (done.load(std::memory_order_acquire) < 2) std::this_thread::yield();
    if (PairInForce(pool, "hot") != pool.TierWatermarksForTest(0)) ++split;
  }
  stop.store(true, std::memory_order_release);
  for (auto& thread : threads) thread.join();
  EXPECT_EQ(split, 0) << "rounds that ended with eviction and offload on different pairs";
}

// A page backend that stops one call at a chosen point until the test lets it go on.
class ParkingBackend final : public PageBackend {
 public:
  using PageBackend::PageBackend;
  enum class At { kNowhere, kAfterResolve, kAfterMigrationRelease };

  std::vector<ResolvedEntry> BatchResolve(
      const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs = false,
      ResolveReader reader = ResolveReader::kRemote,
      const std::vector<ObjectExtent>* extents = nullptr) override {
    auto out = PageBackend::BatchResolve(keys, include_descs, allow_file_refs, reader, extents);
    Park(At::kAfterResolve);
    return out;
  }
  void ReleaseMigrationRead(const std::string& key) override {
    PageBackend::ReleaseMigrationRead(key);
    Park(At::kAfterMigrationRelease);
  }
  void Arm(At at) {
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = at;
  }
  bool WaitUntilParked() {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5), [this] { return parked_; });
  }
  void Release() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    cv_.notify_all();
  }

 private:
  void Park(At at) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (armed_ != at) return;
    armed_ = At::kNowhere;
    parked_ = true;
    cv_.notify_all();
    cv_.wait_for(lock, std::chrono::seconds(5), [this] { return released_; });
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  At armed_ = At::kNowhere;
  bool parked_ = false;
  bool released_ = false;
};

ParkingBackend* RegisterParkingBackend(BackendRegistry* registry, TransferEngine* engine,
                                       const std::string& name, TierType tier) {
  PageBackend::OwnershipConfig ownership;
  ownership.buffer_sizes = {8 * kHostPage};
  auto backend = std::make_unique<ParkingBackend>(tier, kHostPage, ownership, kNoExpiry,
                                                  std::chrono::milliseconds(1));
  auto* raw = backend.get();
  EXPECT_TRUE(raw->Init(engine));
  EXPECT_TRUE(registry->Register(name, std::move(backend)));
  return raw;
}

// A read that got its DRAM pages, and is counted only after a demotion of the same key landed,
// is still a DRAM read.
TEST(PeerPoolRules, AReadIsCountedOnTheTierThatServedIt) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  auto* hot = RegisterParkingBackend(&registry, &engine, "hot", TierType::DRAM);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 8);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  CommitClassed(&pool, "k", "state", 1);
  const uint32_t hot_id = registry.BackendId(hot);
  const uint32_t cold_id = registry.BackendId(registry.Get("cold"));

  hot->Arm(ParkingBackend::At::kAfterResolve);
  std::vector<PoolResolvedEntry> got;
  std::thread reader([&] { got = pool.BatchResolve({"k"}, false); });
  ASSERT_TRUE(hot->WaitUntilParked());
  pool.Evict({PoolEvictRequest{"k", TierType::DRAM, hot_id}}, PoolEvictMode::kReclaim);
  const bool moved = WaitUntil([&] { return pool.PlacementBackend("k") == cold_id; });
  hot->Release();
  reader.join();
  ASSERT_TRUE(moved) << "the demotion did not land while the read was parked";

  ASSERT_EQ(got.size(), 1u);
  ASSERT_TRUE(got.front().resolved.found);
  ASSERT_EQ(got.front().tier, TierType::DRAM);
  const std::string state = pool.Rules().StateJson();
  const double bytes = static_cast<double>(PutRequest("k").size);
  EXPECT_EQ(ClassNumber(state, "state", "1", {"reads_by_tier", "DRAM"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"read_bytes_by_tier", "DRAM"}), bytes) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"reads_by_tier", "SSD"}), -1) << state;
}

// A read between "the source copy is gone" and "the transition is finished" repairs the
// placement to the target; the finish must still tell the rules the key moved.
TEST(PeerPoolRules, AMoveIsCountedWhenAReadRepairedThePlacementFirst) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 8,
                      std::chrono::milliseconds(1));
  auto* cold = RegisterParkingBackend(&registry, &engine, "cold", TierType::SSD);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  CommitClassed(&pool, "k", "state", 1);
  const uint32_t hot_id = registry.BackendId(registry.Get("hot"));

  cold->Arm(ParkingBackend::At::kAfterMigrationRelease);
  pool.Evict({PoolEvictRequest{"k", TierType::DRAM, hot_id}}, PoolEvictMode::kReclaim);
  ASSERT_TRUE(cold->WaitUntilParked());  // the bytes are on cold, hot's copy is evicted
  const auto during = pool.BatchResolve({"k"}, false);
  cold->Release();
  ASSERT_TRUE(WaitUntil([&] { return pool.TransitionMetrics().succeeded == 1; }));
  const auto after = pool.BatchResolve({"k"}, false);

  ASSERT_EQ(during.front().tier, TierType::SSD);
  ASSERT_EQ(after.front().tier, TierType::SSD);
  const std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "SSD", "keys"}), 1) << state;
  EXPECT_LE(ClassNumber(state, "state", "1", {"live", "DRAM", "keys"}), 0) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"demoted"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"reads_by_tier", "SSD"}), 2) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"reads_by_tier", "DRAM"}), -1) << state;
}

// A copy made ahead of any read is not a read of the lower tier: the read that follows is
// served from the copy and counted there.
TEST(PeerPoolRules, AReadOfAPrefetchedCopyIsCountedWhereItIsServed) {
  constexpr uint64_t kPageSize = 64;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kPageSize, 4);
  RegisterPageBackend(&registry, &engine, "ssd", TierType::SSD, kPageSize, 4);
  LogicalTierConfig kv;
  kv.members = {{"dram", 1}, {"ssd", 1}};
  auto compiled = LogicalTierGraph::Compile({kv}, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  CommitClassed(&pool, "a", "state", 1, "ssd");
  CommitClassed(&pool, "b", "state", 1, "ssd");

  ASSERT_EQ(pool.BatchResolve({"b"}, false).front().tier, TierType::SSD);  // a read of the SSD
  ASSERT_EQ(pool.Prefetch({"a"}, kPageSize), 1u);
  const auto read = pool.BatchResolve({"a"}, false);
  ASSERT_TRUE(read.front().resolved.found);
  ASSERT_EQ(read.front().tier, TierType::DRAM);

  const std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"reads"}), 2) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"reads_by_tier", "DRAM"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"reads_by_tier", "SSD"}), 1) << state;
}

// A pool of one medium answers a read without its routing.  The classed keys of a batch are
// counted all the same, the others cost the rules nothing, and so does a batch without any.
TEST(PeerPoolRules, AReadOfAMixedBatchCountsItsClassedKeys) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 10,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  ASSERT_TRUE(pool.Rules().SetTableJson("kv", R"({"rules": {"4": {"weight": 2}}})"));
  CommitKey(&pool, "plain");
  CommitKey(&pool, "other");
  EXPECT_FALSE(pool.Rules().HasRecords()) << "a table, and no key with a class yet";
  CommitClassed(&pool, "a", "kv", 4);
  EXPECT_TRUE(pool.Rules().HasRecords());

  const auto mixed = pool.BatchResolve({"plain", "a", "absent"}, false);
  ASSERT_TRUE(mixed[0].resolved.found);
  ASSERT_TRUE(mixed[1].resolved.found);
  ASSERT_FALSE(mixed[2].resolved.found);
  ASSERT_TRUE(pool.BatchResolve({"plain", "other"}, false).front().resolved.found);
  pool.BatchTouch({"plain", "a", "absent"});
  std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"reads"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"reads_by_tier", "DRAM"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"touches"}), 1) << state;
  EXPECT_EQ(pool.PlacementCount(), 3u) << "the miss placed nothing";

  std::this_thread::sleep_for(std::chrono::milliseconds(5));  // past the read's lease
  pool.Evict(std::vector<std::string>{"a"}, PoolEvictMode::kDiscard);
  EXPECT_FALSE(pool.Rules().HasRecords());
  state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"dropped"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"live", "DRAM", "keys"}), 0) << state;
  ASSERT_TRUE(pool.BatchResolve({"plain"}, false).front().resolved.found);
}

// One key of a batch is busy; the others are found.
class OneBusyKeyBackend final : public MockBackend {
 public:
  OneBusyKeyBackend(TierType tier, std::string busy) : MockBackend(tier), busy_(std::move(busy)) {}

  std::vector<ResolvedEntry> BatchResolve(
      const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs = false,
      ResolveReader reader = ResolveReader::kRemote,
      const std::vector<ObjectExtent>* extents = nullptr) override {
    auto results = MockBackend::BatchResolve(keys, include_descs, allow_file_refs, reader, extents);
    for (size_t i = 0; i < keys.size() && i < results.size(); ++i) {
      if (keys[i] == busy_ && Contains(keys[i])) {
        results[i] = ResolvedEntry{};
        results[i].outcome = ResolveOutcome::kBusy;
      }
    }
    return results;
  }

 private:
  const std::string busy_;
};

// A remote reader throws away a response that holds a busy key and asks again.  The keys that
// were found in it were not read: counting them would count every such read twice and make
// the keys look more recently used than they are.
TEST(PeerPoolRules, AResponseTheReaderDiscardsCountsNoReads) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register(std::make_unique<OneBusyKeyBackend>(TierType::DRAM, "busy")));
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  CommitClassed(&pool, "found", "kv", 4);
  CommitClassed(&pool, "busy", "kv", 4);

  const auto remote = pool.BatchResolve({"found", "busy"}, false);
  ASSERT_TRUE(remote[0].resolved.found);
  ASSERT_EQ(EffectiveResolveOutcome(remote[1].resolved), ResolveOutcome::kBusy);
  std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"reads"}), 0) << state;

  // A reader in the store's own process keeps the hits and comes back for the busy key.
  const auto local = pool.BatchResolve({"found", "busy"}, false, false, ResolveReader::kLocal);
  ASSERT_TRUE(local[0].resolved.found);
  state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "kv", "4", {"reads"}), 1) << state;
  EXPECT_EQ(pool.PlacementCount(), 2u) << "a busy key stays placed";
}

// Keeps the extents a resolve handed it: what the medium is asked to make readable.
class ExtentSeeingBackend final : public PageBackend {
 public:
  using PageBackend::PageBackend;
  std::vector<ObjectExtent> seen;
  std::vector<ResolvedEntry> BatchResolve(
      const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs = false,
      ResolveReader reader = ResolveReader::kRemote,
      const std::vector<ObjectExtent>* extents = nullptr) override {
    seen = extents == nullptr ? std::vector<ObjectExtent>{} : *extents;
    return PageBackend::BatchResolve(keys, include_descs, allow_file_refs, reader, extents);
  }
};

// Review of 2026-12-17, non-blocking item.  A ranged read names the span its ranges lie in,
// which is what a medium has to make readable, and takes back the ranges.  With a gap between
// them the span is more than the read: [0, 4) and [12, 16) are 8 bytes in a span of 16.  The
// class is counted the 8 (read_bytes is "value bytes (a ranged read counts its range)"); the
// medium is still handed the 16, and its own figure for the resolve is still the span.
TEST(PeerPoolRules, ARangedReadIsCountedForItsRangesNotForTheSpanTheyLieIn) {
  for (const bool tiers : {false, true}) {
    SCOPED_TRACE(tiers ? "a read routed through two tiers" : "the one backend of a pool");
    LocalCopyEngine engine;
    BackendRegistry registry;
    PageBackend::OwnershipConfig ownership;
    ownership.buffer_sizes = {8 * kHostPage};
    auto owned = std::make_unique<ExtentSeeingBackend>(TierType::DRAM, kHostPage, ownership,
                                                       kNoExpiry, std::chrono::milliseconds(1));
    ExtentSeeingBackend* hot = owned.get();
    ASSERT_TRUE(hot->Init(&engine));
    ASSERT_TRUE(registry.Register("hot", std::move(owned)));
    std::unique_ptr<PoolPolicy> policy = MakeSingleBackendPolicy();
    if (tiers) {
      RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 8);
      auto compiled =
          LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
      ASSERT_TRUE(compiled.ok()) << compiled.error;
      policy = MakeTieredPlacementPolicy(compiled.graph);
    }
    PeerPool pool(&registry, std::move(policy), &engine);
    CommitClassed(&pool, "k", "kv", 4);
    const double value = static_cast<double>(PutRequest("k").size);
    const auto read = [&](const std::vector<ObjectExtent>* extents) {
      auto got = pool.BatchResolve({"k"}, false, false, ResolveReader::kLocal, extents);
      EXPECT_TRUE(got.front().resolved.found);
      return std::move(got.front().resolved);
    };
    const auto counted = [&] {
      return ClassNumber(pool.Rules().StateJson(), "kv", "4", {"read_bytes"});
    };

    const std::vector<ObjectExtent> apart{ReadExtent({4, 4}, {0, 12})};
    const ResolvedEntry entry = read(&apart);
    EXPECT_EQ(counted(), 8) << "the class is counted the span, not the two ranges";
    ASSERT_EQ(hot->seen.size(), 1u);
    EXPECT_EQ(hot->seen.front().offset, 0u);
    EXPECT_EQ(hot->seen.front().length, 16u) << "the medium is handed the span, as it was";
    EXPECT_EQ(ResolvedReadBytes(entry, &apart.front()), 16u) << "the medium's own figure";

    const std::vector<ObjectExtent> adjacent{ReadExtent({4, 4}, {8, 12})};  // [8, 16): no gap
    read(&adjacent);
    EXPECT_EQ(counted(), 8 + 8);
    read(nullptr);  // the whole value
    EXPECT_EQ(counted(), 8 + 8 + value);
    EXPECT_EQ(ClassNumber(pool.Rules().StateJson(), "kv", "4", {"reads"}), 3);
  }
}

// A page backend that answers a reader that takes file refs with one and no pages, as the SSD
// does with GDS on, and any other reader with pages.
class FileRefPages final : public PageBackend {
 public:
  using PageBackend::PageBackend;
  std::vector<ResolvedEntry> BatchResolve(
      const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs = false,
      ResolveReader reader = ResolveReader::kRemote,
      const std::vector<ObjectExtent>* extents = nullptr) override {
    auto out = PageBackend::BatchResolve(keys, include_descs, false, reader, extents);
    for (auto& entry : out) {
      if (!allow_file_refs || !entry.found) continue;
      const uint64_t size = entry.size;
      entry = ResolvedEntry{};
      entry.found = true;
      entry.outcome = ResolveOutcome::kFound;
      entry.size = size;
      entry.file_ref = TransferRef::File(STDIN_FILENO, 0, size);  // never read here
    }
    return out;
  }
};

// Review of 2026-12-17, non-blocking item (the pool's half; the reader's is in
// test_pool_client_ranges.cpp).  A hit that is a file ref is a read of the key's class for a
// reader that reads through it, and none for one that says it cannot: that reader asks again
// for pages, and that resolve is its read.  A caller that is not asked is counted as it was.
TEST(PeerPoolRules, AFileRefIsCountedAsAReadOnlyForAReaderThatReadsThroughIt) {
  for (const bool tiers : {false, true}) {
    SCOPED_TRACE(tiers ? "a read routed through two tiers" : "the one backend of a pool");
    LocalCopyEngine engine;
    BackendRegistry registry;
    if (tiers) RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 8);
    PageBackend::OwnershipConfig ownership;
    ownership.buffer_sizes = {8 * kHostPage};
    auto owned = std::make_unique<FileRefPages>(tiers ? TierType::SSD : TierType::DRAM, kHostPage,
                                                ownership, kNoExpiry, std::chrono::milliseconds(1));
    ASSERT_TRUE(owned->Init(&engine));
    ASSERT_TRUE(registry.Register(tiers ? "cold" : "only", std::move(owned)));
    std::unique_ptr<PoolPolicy> policy = MakeSingleBackendPolicy();
    if (tiers) {
      auto compiled =
          LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
      ASSERT_TRUE(compiled.ok()) << compiled.error;
      policy = MakeTieredPlacementPolicy(compiled.graph);
    }
    PeerPool pool(&registry, std::move(policy), &engine);
    CommitClassed(&pool, "k", "kv", 4);
    if (tiers) {  // the key is read from the tier that answers with file refs
      const uint32_t hot_id = registry.BackendId(registry.Get("hot"));
      const uint32_t cold_id = registry.BackendId(registry.Get("cold"));
      pool.Evict({PoolEvictRequest{"k", TierType::DRAM, hot_id}}, PoolEvictMode::kReclaim);
      ASSERT_TRUE(WaitUntil([&] { return pool.PlacementBackend("k") == cold_id; }));
    }
    const auto reads = [&] { return ClassNumber(pool.Rules().StateJson(), "kv", "4", {"reads"}); };
    const std::function<bool(size_t)> through = [](size_t) { return true; };
    const std::function<bool(size_t)> not_through = [](size_t) { return false; };
    const auto resolve = [&](bool file_refs, const std::function<bool(size_t)>* reads_file_ref) {
      auto got = pool.BatchResolve({"k"}, false, file_refs, ResolveReader::kLocal, nullptr,
                                   reads_file_ref);
      EXPECT_TRUE(got.front().resolved.found);
      EXPECT_EQ(got.front().resolved.file_ref.IsFile(), file_refs);
    };
    const double before = reads();  // 0 on one backend; through two tiers, as the move left it
    resolve(true, &not_through);
    EXPECT_EQ(reads(), before) << "a file ref its reader cannot read through is no read";
    resolve(false, nullptr);  // the same reader, for pages
    EXPECT_EQ(reads(), before + 1);
    resolve(true, &through);
    EXPECT_EQ(reads(), before + 2);
    resolve(true, nullptr);  // nobody to ask: counted, as it was
    EXPECT_EQ(reads(), before + 3);
  }
}

// A prefetched copy the budget drops leaves the key on the medium it was copied from: its
// class is counted and kept in order there again, as the pool reads it from there again.
TEST(PeerPoolRules, APrefetchedCopyDroppedByTheBudgetLeavesTheClassWhereTheKeyIs) {
  constexpr uint64_t kPageSize = 64;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kPageSize, 4);
  RegisterPageBackend(&registry, &engine, "ssd", TierType::SSD, kPageSize, 4);
  LogicalTierConfig kv;
  kv.members = {{"dram", 1}, {"ssd", 1}};
  auto compiled = LogicalTierGraph::Compile({kv}, registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  const uint32_t dram = registry.BackendId(registry.Get("dram"));
  const uint32_t ssd = registry.BackendId(registry.Get("ssd"));
  CommitClassed(&pool, "a", "state", 1, "ssd");
  CommitClassed(&pool, "b", "state", 1, "ssd");

  ASSERT_EQ(pool.Prefetch({"a"}, kPageSize), 1u);
  // A one-key budget: b's copy pushes a back to its SSD copy.
  ASSERT_EQ(pool.Prefetch({"b"}, kPageSize), 1u);
  ASSERT_EQ(pool.PlacementBackend("a"), std::optional<uint32_t>{ssd});
  ASSERT_EQ(pool.PlacementBackend("b"), std::optional<uint32_t>{dram});

  std::string state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "DRAM", "keys"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "SSD", "keys"}), 1) << state;
  const auto orders = pool.Rules().OrdersForTest();
  ASSERT_EQ(orders.size(), 2u);
  EXPECT_EQ(orders.at(std::make_tuple("state", 1u, ssd)), (std::vector<std::string>{"a"}));
  EXPECT_EQ(orders.at(std::make_tuple("state", 1u, dram)), (std::vector<std::string>{"b"}));

  // ...and a later copy of it up is counted like the first one was.
  ASSERT_EQ(pool.Prefetch({"a"}, kPageSize), 1u);
  state = pool.Rules().StateJson();
  EXPECT_EQ(ClassNumber(state, "state", "1", {"promoted"}), 3) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "DRAM", "keys"}), 1) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "SSD", "keys"}), 1) << state;
}

// The class records against the pool's own placements, whatever the pool did before: puts
// with and without a class, reads that promote by copy, touches, evictions that demote or
// drop, scoped evictions of one copy, discards, prefetches with a budget, changes of class,
// new tables and clears.  At every check (every 50 operations, and after each prefetch):
//   - a classed key the pool has placed is in its class's order on the medium the placement
//     names, and in no other;
//   - no order holds a key the pool has not placed, or one stored without a class;
//   - the live counts of each class say as many keys per tier, and a listing gives as many
//     objects as there are classed keys.
// The pool keeps one entry per key for both, so none of this can come apart; before, the
// rules kept a table of their own and were told of some changes of medium and not of others.
TEST(PeerPoolRules, TheClassRecordsFollowThePlacementsWhateverThePoolDoes) {
  struct Cls {
    std::string pool;
    uint32_t tag;
  };
  using Where = std::tuple<std::string, uint32_t, uint32_t>;  // pool, tag, backend
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 12,
                      std::chrono::milliseconds(1));
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 24,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeTieredPlacementPolicy(CopyPromotingHotCold(&registry)), &engine);
  pool.SetEvictDemotionRetryBudgetForTest(std::chrono::milliseconds(0));
  const uint32_t hot = registry.BackendId(registry.Get("hot"));
  const uint32_t cold = registry.BackendId(registry.Get("cold"));
  const std::vector<std::string> pools = {"kv", "state"};
  const std::vector<const char*> tables = {
      R"({})",
      R"({"rules": {"0": {"weight": 4}, "1": {"demote": false}}})",
      R"({"rules": {"0": {"promote": "never"}, "2": {"retain_s": 1, "weight": 0.5}}})",
      R"({"default": {"promote": "on_read"}, "rules": {"1": {"weight": 8}}})",
  };
  const int names = 48;
  const int operations = 6000;
  std::map<std::string, Cls> classed;  // the class each key was last stored or re-tagged with
  std::mt19937 random(20261215);
  const auto pick = [&random](size_t n) { return static_cast<size_t>(random() % n); };
  const auto idle = [&pool] {
    return WaitUntil([&pool] { return pool.TransitionsIdleForTest(); });
  };

  const auto check = [&](int operation) {
    SCOPED_TRACE("after operation " + std::to_string(operation));
    ASSERT_TRUE(idle());
    std::map<Where, std::set<std::string>> expected;
    std::map<std::tuple<std::string, uint32_t, std::string>, double> live;
    size_t stored = 0;
    for (auto it = classed.begin(); it != classed.end();) {
      const auto placed = pool.PlacementBackend(it->first);
      if (!placed.has_value()) {  // dropped since: its class went with it
        it = classed.erase(it);
        continue;
      }
      ASSERT_TRUE(*placed == hot || *placed == cold) << it->first;
      expected[{it->second.pool, it->second.tag, *placed}].insert(it->first);
      live[{it->second.pool, it->second.tag, *placed == hot ? "DRAM" : "SSD"}] += 1;
      ++stored;
      ++it;
    }
    std::map<Where, std::set<std::string>> kept;
    for (const auto& [where, keys] : pool.Rules().OrdersForTest()) {
      kept[where].insert(keys.begin(), keys.end());
      ASSERT_EQ(kept[where].size(), keys.size()) << "a key twice in one order";
    }
    ASSERT_EQ(kept, expected);

    const std::string state = pool.Rules().StateJson();
    for (const auto& rule_pool : pools) {
      for (uint32_t tag : {0u, 1u, 2u}) {
        for (const char* tier : {"DRAM", "SSD"}) {
          const double told =
              ClassNumber(state, rule_pool, std::to_string(tag), {"live", tier, "keys"});
          ASSERT_EQ(std::max(told, 0.0), live[std::make_tuple(rule_pool, tag, std::string(tier))])
              << rule_pool << "." << tag << " " << tier << "\n"
              << state;
        }
      }
    }
    PoolObjectPage page;
    for (int call = 0; call < 100000 && !page.done; ++call) {
      pool.Rules().ListObjects(page.cursor, page.epoch, 1000, 1000000, &page);
    }
    ASSERT_TRUE(page.done);
    ASSERT_EQ(page.records.size() / sizeof(PoolObjectRecord), stored);
  };

  size_t moved_down = 0;
  size_t copied_up = 0;
  size_t prefetched = 0;
  for (int operation = 1; operation <= operations; ++operation) {
    bool look = operation % 50 == 0;
    const std::string key = "k" + std::to_string(pick(names));
    const std::string& rule_pool = pools[pick(pools.size())];
    const uint32_t tag = static_cast<uint32_t>(pick(3));
    const size_t what = pick(1000);
    if (what < 260) {  // a put, most of them with a class
      const bool with_class = what < 200;
      const auto request = with_class ? ClassedRequest(key, rule_pool, tag) : PutRequest(key);
      const auto allocation = pool.BatchAllocate({request}).front();
      if (allocation.allocation.outcome == AllocateOutcome::kSuccessAllocated) {
        const auto commit = pool.BatchCommit(
            {PoolCommitRequest{{allocation.backend_id, allocation.allocation.slot_id}, key}});
        if (commit.front().commit.success) {
          if (with_class) {
            classed[key] = Cls{rule_pool, tag};
          } else {
            classed.erase(key);
          }
        }
      }
    } else if (what < 520) {  // a read: from the cold tier it copies the key up
      const auto before = pool.PlacementBackend(key);
      pool.BatchResolve({key}, false);
      if (before == std::optional<uint32_t>{cold} &&
          pool.PlacementBackend(key) == std::optional<uint32_t>{hot}) {
        ++copied_up;
      }
    } else if (what < 580) {
      pool.BatchTouch({key, "k" + std::to_string(pick(names))});
    } else if (what < 740) {  // evict: demoted from the hot tier, or dropped by its rule
      std::this_thread::sleep_for(std::chrono::milliseconds(2));  // past a read's lease
      const auto before = pool.PlacementBackend(key);
      pool.Evict(std::vector<std::string>{key}, PoolEvictMode::kReclaim);
      ASSERT_TRUE(idle());
      if (before == std::optional<uint32_t>{hot} &&
          pool.PlacementBackend(key) == std::optional<uint32_t>{cold}) {
        ++moved_down;
      }
    } else if (what < 800) {  // one copy of the two a promotion by copy leaves
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      pool.Evict({PoolEvictRequest{key, what < 770 ? TierType::DRAM : TierType::SSD}},
                 PoolEvictMode::kReclaim);
    } else if (what < 840) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      pool.Evict(std::vector<std::string>{key}, PoolEvictMode::kDiscard);
    } else if (what < 900) {  // a copy ahead of a read; past the budget the oldest copy goes
      // The budget counts the objects' bytes: room for one copy, so a second pushes one out.
      const size_t copies =
          pool.Prefetch({key, "k" + std::to_string(pick(names))}, PutRequest(key).size);
      prefetched += copies;
      look = look || copies != 0;
    } else if (what < 970) {  // change class
      if (pool.Rules().Retag(rule_pool, {key}, {tag}) == 1) classed[key] = Cls{rule_pool, tag};
    } else if (what < 998) {
      ASSERT_TRUE(pool.Rules().SetTableJson(rule_pool, tables[pick(tables.size())]));
    } else {
      ASSERT_TRUE(idle());
      pool.ClearLocal();
      // As the master's answer to the empty full sync does: the media take puts again.
      for (auto* backend : registry.All()) backend->ClearFullSyncAcked();
      classed.clear();
    }
    ASSERT_TRUE(idle());
    if (look) {
      check(operation);
      if (::testing::Test::HasFatalFailure()) return;
    }
  }
  check(operations);
  EXPECT_GT(moved_down, 20u) << "too few demotions for the test to mean anything";
  EXPECT_GT(copied_up, 20u) << "too few promotions by copy for the test to mean anything";
  EXPECT_GT(prefetched, 20u) << "too few prefetched copies for the test to mean anything";
}

// A pool without a backend registry has nothing whose watermarks could be set.
TEST(PeerPoolLocalEviction, SettingWatermarksOnAPoolWithoutBackendsIsRefused) {
  PeerPool pool(nullptr, nullptr, nullptr);
  std::string error;
  EXPECT_FALSE(pool.SetEvictionWatermarks(TierType::DRAM, 0.9, 0.8, &error));
  EXPECT_NE(error.find("evicts locally"), std::string::npos) << error;
  EXPECT_FALSE(pool.SetEvictionWatermarks(TierType::UNKNOWN, 0.9, 0.8, &error, "x"));
}

// ---------------------------------------------------------------------------------------------
// Review of 2026-12-17 on this head (cba31a1ef). Each test states what the store should do; the
// ones that fail here reproduce a finding. Numbers are printed either way.

// Finding 1a. A weight under 1 for every key: an offer of the medium's window is kept only if it
// has been idle 1/w times as long as the window's youngest, so a window of keys of about one age
// keeps none, comes back empty and doubles, until it holds the keys half as idle as the coldest.
// Every doubling looks the whole window up under the pool's lock.
TEST(PeerPoolReview1217, F1aAWeightUnderOneForEveryKeyDoesNotMakeARoundWalkTheMedium) {
  const Drain plain = DrainUnderPuts("", 5, 100000, 3000.0);
  const Drain slow = DrainUnderPuts(R"({"default": {"weight": 0.5}})", 5, 100000, 3000.0);
  const std::string told =
      "plain: " + std::to_string(plain.landed) + " keys landed below in " +
      std::to_string(plain.rounds) + " rounds, " + std::to_string(plain.no_room) +
      " puts found no room; weight 0.5: " + std::to_string(slow.landed) + " in " +
      std::to_string(slow.rounds) + " rounds, " + std::to_string(slow.offers) +
      " offers looked up (" + std::to_string(slow.offers / std::max<size_t>(slow.landed, 1)) +
      " a key landed, " + std::to_string(slow.offers / std::max<size_t>(slow.rounds, 1)) +
      " a round), " + std::to_string(slow.no_room) + " puts found no room";
  std::cout << "[F1a] " << told
            << "; the most looked up in one hold of the lock: " << slow.most_in_a_hold << std::endl;
  EXPECT_GE(slow.landed * 10, plain.landed * 8) << told;
  // What the review asks for: a bound on the work of one hold.
  EXPECT_LE(slow.most_in_a_hold, 4096u) << told;
  // And what a round costs in all, which a bound on one hold does not change.
  EXPECT_LE(slow.offers, 200 * slow.landed) << told;
}

// Finding 1b. One call hands the pass every key the budget still needs: with the tier far over
// its low watermark that is one hold of the lock for the whole of it.
TEST(PeerPoolReview1217, F1bOneCallOfTheRulesDoesNotCollectTheWholeOverage) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 60000,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  auto* dram = registry.Get("dram");
  // Watermarks the tier stays under: the medium keeps its order, and no pass runs.
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(dram), 0.99, 0.98));
  ASSERT_TRUE(pool.Rules().SetTableJson("kv", R"({"default": {"weight": 2}})"));
  for (int i = 0; i < 50000; ++i) CommitClassed(&pool, "k" + std::to_string(i), "kv", 7);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  auto offers = dram->EvictionCandidates(64);
  ASSERT_EQ(offers.size(), 64u);
  const uint64_t before = pool.Rules().KeysWeighedForTest();
  const auto t0 = std::chrono::steady_clock::now();
  // What ReclaimBackend passes: all that the tier is over its low watermark by (here 80 %).
  pool.Rules().ApplyWeights(registry.BackendId(dram), false, &offers, 40000 * kHostPage);
  const auto us =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
          .count();
  const uint64_t weighed = pool.Rules().KeysWeighedForTest() - before;
  std::cout << "[F1b] one call: " << offers.size() << " keys handed back, " << weighed
            << " keys of the class looked at, " << us << " us for the call, at most "
            << pool.Rules().MostWeighedInAHoldForTest() << " records in one hold of the lock"
            << std::endl;
  EXPECT_LE(offers.size(), 64u + 4096u) << "one hold of the lock collected the whole overage";
  EXPECT_LE(pool.Rules().MostWeighedInAHoldForTest(), 4096u);
}

// Finding 2. The medium has offered all it has (a complete window), and all of it is of a
// fast-ageing class. Its offers leave leased keys out; the rules drop those offers and take the
// class's own order instead, which has the leased keys in it, coldest first. With the 64
// coldest leased and less than 64 keys to free, the pass is handed only keys it cannot evict.
TEST(PeerPoolReview1217, F2LeasedLeadersOfAFastClassDoNotStallATierThatHasKeysToGive) {
  for (const int leased : {63, 64}) {
    setenv("UMBP_LOOKUP_LEASE_MS", "8000", 1);
    LocalCopyEngine engine;
    BackendRegistry registry;
    RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 100,
                        std::chrono::milliseconds(1));
    PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
    unsetenv("UMBP_LOOKUP_LEASE_MS");
    auto* dram = registry.Get("dram");
    ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"9": {"weight": 1000}}})"));
    std::vector<std::string> leaders;
    for (int i = 0; i < leased; ++i) {
      leaders.push_back("lead" + std::to_string(i));
      CommitClassed(&pool, leaders.back(), "state", 9);
    }
    EXPECT_EQ(pool.Lookup(leaders), std::vector<bool>(leaders.size(), true));  // leased, 8 s
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    // 30 more of the class, not leased: 14 of them have to go (to 80 of 100 pages).
    for (int i = 0; i < 94 - leased; ++i)
      CommitClassed(&pool, "free" + std::to_string(i), "state", 9);
    ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(dram), 0.9, 0.8));
    const bool drained =
        WaitUntil([&] { return dram->OwnedKeyCount() <= 80; }, std::chrono::seconds(3));
    const auto stats = pool.LocalEvictionStats();
    std::cout << "[F2] " << leased << " coldest keys leased: owned " << dram->OwnedKeyCount()
              << " after 3 s (80 wanted), rounds " << stats.rounds << ", stalled " << stats.stalled
              << ", evicted " << stats.keys << std::endl;
    EXPECT_TRUE(drained) << leased << " leased leaders: owned " << dram->OwnedKeyCount()
                         << ", stalled " << stats.stalled;
    for (const auto& key : leaders) EXPECT_TRUE(dram->Contains(key)) << key << " is leased";
  }
}

// Codex's question: under weighted rules a pass starts with the bytes that are already on their
// way counted as covered (LeavingBytes). A ranking from the master or an in-process source can
// name those same keys; each is then answered "in flight" and its bytes are added again.
TEST(PeerPoolReview1217, QueuedBytesNamedAgainByARankingAreNotCountedTwice) {
  GatedEngine engine;  // copies to the lower tier are held: what is sent stays in flight
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 1000,
                      std::chrono::milliseconds(1));
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 4000);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* hot = registry.Get("hot");
  const uint32_t hot_id = registry.BackendId(hot);
  // Any weight other than 1 puts the pass on the weighted path; no key is of that class.
  ASSERT_TRUE(pool.Rules().SetTableJson("kv", R"({"rules": {"99": {"weight": 2}}})"));
  // The ranking names the tier's oldest keys, as a master ranking by recency does.
  std::atomic<int> answers{0};
  pool.SetEvictionCandidateSource(
      [&](TierType, const std::string&, uint64_t) -> std::optional<std::vector<EvictionOffer>> {
        ++answers;
        std::vector<EvictionOffer> oldest;
        for (int i = 0; i < 200; ++i) oldest.push_back({"k" + std::to_string(i), kHostPage});
        return oldest;
      },
      /*in_process=*/true);
  for (int i = 0; i < 600; ++i) CommitClassed(&pool, "k" + std::to_string(i), "kv", 0);
  ASSERT_TRUE(pool.EnableLocalEviction(hot_id, 0.6, 0.5));
  // 600 of 1,000 pages, low watermark 500: 100 keys are sent and held in flight.
  ASSERT_TRUE(WaitUntil([&] { return pool.Rules().LeavingBytes(hot_id) >= 100 * kHostPage; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const uint64_t first = pool.Rules().LeavingBytes(hot_id) / kHostPage;
  // 100 more keys: 700 held, 200 over. 100 are on their way; 100 more have to be sent.
  for (int i = 600; i < 700; ++i) CommitClassed(&pool, "k" + std::to_string(i), "kv", 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(700));
  const uint64_t second = pool.Rules().LeavingBytes(hot_id) / kHostPage;
  std::cout << "[queued twice] in flight after the first pass: " << first
            << " keys; after 100 more puts: " << second << " keys (200 wanted); the ranking was "
            << "asked " << answers.load() << " times" << std::endl;
  // A weighted round waits until an eighth of the band between the watermarks is missing
  // (12 of its 100 pages here), so the last few keys put may not have been sent yet.
  EXPECT_GE(second + 13, 200u)
      << "the keys in flight were counted again when the ranking named them";
  engine.Release();
}

// Finding 3. A move has copied the key to the lower tier and removed the upper copy; it has not
// finished (the placement still names the upper tier). A put of the same key in that moment finds
// the placement stale, forgets it with its record, and places the key again from the medium that
// holds it, with no record: the key is still stored, and its class and its label are gone.
TEST(PeerPoolReview1217, F3APutBetweenAMovesCopyAndItsFinishKeepsTheKeysClassAndLabel) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 8,
                      std::chrono::milliseconds(1));
  auto* cold = RegisterParkingBackend(&registry, &engine, "cold", TierType::SSD);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto request = ClassedRequest("k", "state", 1);
  request.rule_label = 42;
  const auto first = pool.BatchAllocate({request}).front();
  ASSERT_EQ(first.allocation.outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_TRUE(
      pool.BatchCommit({PoolCommitRequest{{first.backend_id, first.allocation.slot_id}, "k"}})
          .front()
          .commit.success);
  const uint32_t hot_id = registry.BackendId(registry.Get("hot"));

  cold->Arm(ParkingBackend::At::kAfterMigrationRelease);
  pool.Evict({PoolEvictRequest{"k", TierType::DRAM, hot_id}}, PoolEvictMode::kReclaim);
  ASSERT_TRUE(cold->WaitUntilParked());  // the bytes are on cold, hot's copy is evicted
  // Its writer puts the key again, naming the same class and label.
  const auto again = pool.BatchAllocate({request}).front();
  cold->Release();
  ASSERT_TRUE(WaitUntil([&] { return pool.TransitionMetrics().succeeded == 1; }));

  EXPECT_EQ(again.allocation.outcome, AllocateOutcome::kSuccessAlreadyExists);
  const std::string state = pool.Rules().StateJson();
  PoolObjectPage page;
  do {
    pool.Rules().ListObjects(page.cursor, page.epoch, 1000, 1000000, &page);
  } while (!page.done);
  const size_t listed = page.records.size() / sizeof(PoolObjectRecord);
  PoolObjectRecord record{};
  if (listed == 1) std::memcpy(&record, page.records.data(), sizeof(record));
  std::cout << "[F3] after the put: class state.1 live on SSD "
            << ClassNumber(state, "state", "1", {"live", "SSD", "keys"}) << " keys, dropped "
            << ClassNumber(state, "state", "1", {"dropped"}) << ", demoted "
            << ClassNumber(state, "state", "1", {"demoted"}) << "; objects listed " << listed
            << (listed == 1 ? ", label " + std::to_string(record.label) : std::string())
            << "; the key is on " << (registry.Get("cold")->Contains("k") ? "cold" : "no medium")
            << std::endl;
  EXPECT_TRUE(registry.Get("cold")->Contains("k"));
  EXPECT_EQ(ClassNumber(state, "state", "1", {"live", "SSD", "keys"}), 1) << state;
  EXPECT_LE(ClassNumber(state, "state", "1", {"dropped"}), 0) << state;
  EXPECT_EQ(ClassNumber(state, "state", "1", {"demoted"}), 1) << state;
  ASSERT_EQ(listed, 1u) << "the stored key is not listed: it has no record";
  EXPECT_EQ(record.label, 42u);
  EXPECT_EQ(record.tag, 1u);
}

// Finding 6. Two logical tiers of one medium: hot on GPU 0, cold on GPU 1. A put from GPU 1 has
// the pool on its own GPU moved to the front of the candidates. A class that is kept off lower
// tiers is then held to "the tier of its first candidate", which is cold: it is stored on the
// lower tier and never on its entry tier.
TEST(PeerPoolReview1217, F6AClassKeptOffLowerTiersEntersTheTierThePolicyNamesFirst) {
  for (const bool hot_full : {false, true}) {
    BackendRegistry registry;
    ASSERT_TRUE(registry.Register("hot", std::make_unique<GpuBackend>(0, hot_full)));
    ASSERT_TRUE(registry.Register("cold", std::make_unique<GpuBackend>(1)));
    auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
    ASSERT_TRUE(compiled.ok()) << compiled.error;
    LocalCopyEngine engine;
    PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"3": {"demote": false}}})"));
    const uint32_t hot_id = registry.BackendId(registry.Get("hot"));
    const uint32_t cold_id = registry.BackendId(registry.Get("cold"));
    const auto put = [&](const std::string& key, int device, uint32_t tag) {
      auto request = HbmPutFromGpu(key, device);
      request.rule_pool = "state";
      request.rule_tag = tag;
      return pool.BatchAllocate({request}).front();
    };
    const auto where = [&](const PoolAllocateResult& r) {
      if (r.allocation.outcome != AllocateOutcome::kSuccessAllocated) return std::string("refused");
      return std::string(r.backend_id == hot_id ? "hot" : r.backend_id == cold_id ? "cold" : "?");
    };
    const auto from_gpu0 = put("a", 0, 3), from_gpu1 = put("b", 1, 3), no_gpu = put("c", -1, 3);
    const auto plain_gpu1 = put("d", 1, 4);  // a class that may be written below
    std::cout << "[F6] hot " << (hot_full ? "full" : "has room")
              << ": demote=false put from GPU 0 -> " << where(from_gpu0) << ", from GPU 1 -> "
              << where(from_gpu1) << ", no GPU -> " << where(no_gpu)
              << "; a class that may go below, from GPU 1 -> " << where(plain_gpu1) << std::endl;
    // Its entry tier is hot whichever GPU the bytes come from; with hot full the put fails.
    EXPECT_EQ(where(from_gpu0), hot_full ? "refused" : "hot");
    EXPECT_EQ(where(no_gpu), hot_full ? "refused" : "hot");
    EXPECT_EQ(where(from_gpu1), hot_full ? "refused" : "hot");
  }
}

// Finding 5. "Bytes are counted as the medium charges them (whole pages), so they add up with
// the tier's capacity figures" (pool-rules.md). On the file SSD the page a class is rounded up to
// is the staging page, and the file charges a record: prefix and padded value.
TEST(PeerPoolReview1217, F5AClasssBytesOnTheSsdAddUpWithWhatTheTierSaysItUses) {
  namespace fs = std::filesystem;
  const fs::path dir =
      fs::temp_directory_path() / ("umbp_review1217_ssd_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  for (const uint64_t staging_page : {64ull * 1024, 2ull * 1024 * 1024}) {
    LocalCopyEngine engine;
    BackendRegistry registry;
    // Every backend of a node has one page size: the upper tier's pages are the staging page.
    const int keys = 100;
    const uint64_t size = 120 * 1000;  // a KV block of the serving runs: 120 kB
    RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, staging_page,
                        (size / staging_page + 1) * keys + 8, std::chrono::milliseconds(1));
    SsdBackend::Config cfg;
    cfg.page_size = staging_page;
    cfg.staging_pages = 16;
    cfg.read_lease_ttl = std::chrono::milliseconds(1);
    cfg.ssd.enabled = true;
    cfg.ssd.ssd.enabled = true;
    cfg.ssd.ssd.storage_dir = (dir / std::to_string(staging_page)).string();
    cfg.ssd.ssd.capacity_bytes = 256ull * 1024 * 1024;
    cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
    auto ssd = std::make_unique<SsdBackend>(std::move(cfg));
    ASSERT_TRUE(ssd->Init(&engine));
    ASSERT_TRUE(registry.Register("cold", std::move(ssd)));
    auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
    ASSERT_TRUE(compiled.ok()) << compiled.error;
    {
      PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
      auto* cold = registry.Get("cold");
      const uint32_t hot_id = registry.BackendId(registry.Get("hot"));
      std::vector<PoolEvictRequest> down;
      for (int i = 0; i < keys; ++i) {
        const std::string key = "k" + std::to_string(i);
        auto request = ClassedRequest(key, "kv", 0);
        request.size = size;
        const auto got = pool.BatchAllocate({request}).front();
        ASSERT_EQ(got.allocation.outcome, AllocateOutcome::kSuccessAllocated) << key;
        ASSERT_TRUE(
            pool.BatchCommit({PoolCommitRequest{{got.backend_id, got.allocation.slot_id}, key}})
                .front()
                .commit.success);
        down.push_back(PoolEvictRequest{key, TierType::DRAM, hot_id});
      }
      pool.Evict(down, PoolEvictMode::kReclaim);
      ASSERT_TRUE(WaitUntil(
          [&] { return pool.TransitionMetrics().succeeded == static_cast<uint64_t>(keys); },
          std::chrono::seconds(20)))
          << pool.TransitionMetrics().succeeded << " of " << keys << " moved";
      const std::string state = pool.Rules().StateJson();
      const double live = ClassNumber(state, "kv", "0", {"live", "SSD", "bytes"});
      const double demoted = ClassNumber(state, "kv", "0", {"demoted_bytes"});
      const TierCapacity cap = cold->Capacity();
      const double used = static_cast<double>(cap.total_bytes - cap.available_bytes);
      std::cout << "[F5] staging page " << staging_page / 1024 << " KiB, " << keys << " keys of "
                << size << " bytes on the SSD: the class counts " << live << " live bytes ("
                << live / keys << " a key) and " << demoted << " demoted; the tier uses " << used
                << " (" << used / keys << " a key); payload " << keys * size << "; the class is "
                << live / used << " times the tier's figure" << std::endl;
      EXPECT_LE(live, used * 1.05) << "the class's bytes are over what the tier says it uses";
      EXPECT_GE(live, used * 0.95);
    }
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

// Non-blocking item of the review. A key put with no class has no record, so it is never marked
// as leaving: a weighted pass does not count it as covered and meets it again on every fetch,
// which is what c81dc3a4 and cba31a1e took away for keys that have a class.
TEST(PeerPoolReview1217, NbKeysWithNoClassAreNotWalkedAgainWhileTheyAreOnTheirWay) {
  const Drain plain = DrainUnderPuts("", 5, 100000, 3000.0, /*classed=*/false);
  const Drain weighted =
      DrainUnderPuts(R"({"rules": {"11": {"weight": 2}}})", 5, 100000, 3000.0, /*classed=*/false);
  const std::string told =
      "49 keys in 50 put with no class. plain: " + std::to_string(plain.landed) +
      " keys landed below in " + std::to_string(plain.rounds) + " rounds, " +
      std::to_string(plain.no_room) +
      " puts found no room; weight 2 on the small class: " + std::to_string(weighted.landed) +
      " in " + std::to_string(weighted.rounds) + " rounds, " + std::to_string(weighted.offers) +
      " offers looked up (" +
      std::to_string(weighted.offers / std::max<size_t>(weighted.landed, 1)) + " a key landed), " +
      std::to_string(weighted.no_room) + " puts found no room";
  std::cout << "[NB unclassed] " << told << std::endl;
  EXPECT_GE(weighted.landed * 10, plain.landed * 8) << told;
  EXPECT_LE(weighted.offers, 200 * weighted.landed) << told;
}

// The same item, on a medium where NO key has a class and the weights are another pool's: the
// pass goes by the rules all the same.  The keys it sends down are told to the rules by their
// names: their bytes are in LeavingBytes, each is leaving, and a pass that runs while their
// copies are held finds everything covered and looks nothing up.
TEST(PeerPoolReview1217, NbKeysWithNoClassAreCountedAsOnTheirWayByTheirNames) {
  GatedEngine engine;  // copies to the lower tier are held: what is sent stays on its way
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 100,
                      std::chrono::milliseconds(1));
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 400);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* hot = registry.Get("hot");
  auto* cold = registry.Get("cold");
  const uint32_t hot_id = registry.BackendId(hot);
  ASSERT_TRUE(pool.Rules().SetTableJson("other", R"({"rules": {"1": {"weight": 2}}})"));
  ASSERT_TRUE(pool.Rules().Weighted());
  std::vector<std::string> keys;
  for (int i = 0; i < 94; ++i) {
    keys.push_back("k" + std::to_string(i));
    CommitKey(&pool, keys.back());
  }
  ASSERT_FALSE(pool.Rules().HasRecords());
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(pool.EnableLocalEviction(hot_id, 0.9, 0.8));  // 14 pages over the low watermark
  pool.RunLocalEvictionOnceForTest();
  ASSERT_TRUE(engine.WaitForHeld(1));
  size_t leaving = 0;
  for (const auto& key : keys) leaving += pool.Rules().IsLeaving(key) ? 1 : 0;
  std::cout << "[NB unclassed only] 94 keys of no class, 14 pages to free: "
            << pool.LocalEvictionStats().keys << " keys sent, " << leaving << " told as leaving, "
            << pool.Rules().LeavingBytes(hot_id) / kHostPage << " pages counted as on their way"
            << std::endl;
  EXPECT_EQ(pool.LocalEvictionStats().keys, 14u);
  EXPECT_EQ(leaving, 14u);
  EXPECT_EQ(pool.Rules().LeavingBytes(hot_id), 14 * kHostPage);
  EXPECT_EQ(hot->OwnedKeyCount(), 94u) << "the copies are held";

  const uint64_t visits = pool.Rules().VisitsForTest();
  EXPECT_EQ(pool.RunLocalEvictionOnceForTest(), 0u);
  EXPECT_EQ(pool.LocalEvictionStats().keys, 14u) << "keys on their way were sent again";
  EXPECT_EQ(pool.Rules().VisitsForTest(), visits) << "keys on their way were looked up again";

  engine.Release();
  ASSERT_TRUE(WaitUntil([&] { return hot->OwnedKeyCount() == 80; }));
  EXPECT_EQ(cold->OwnedKeyCount(), 14u);
  EXPECT_TRUE(WaitUntil([&] { return pool.Rules().LeavingBytes(hot_id) == 0; }));
}

// Second round (2026-12-17): every record the rules look at in one hold of the lock is counted,
// the ones passed over too, and the count is bounded.

// More keys on their way than one hold may look at. They sit at the cold end of their class's
// order, where the pass took them from; a pass that stepped over them to reach the next key did
// so under one hold, for every key it then took.
TEST(PeerPoolReview1217, R2AManyKeysOnTheirWayAreNotSteppedOverUnderTheLock) {
  GatedEngine engine;  // copies are held: what is sent stays on its way
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 20000,
                      std::chrono::milliseconds(1));
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 40000);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* hot = registry.Get("hot");
  const uint32_t hot_id = registry.BackendId(hot);
  ASSERT_TRUE(pool.Rules().SetTableJson("kv", R"({"default": {"weight": 2}})"));
  for (int i = 0; i < 16000; ++i) CommitClassed(&pool, "k" + std::to_string(i), "kv", 7);
  // 16,000 of 20,000 pages with the low watermark at 10,000: 6,000 keys are sent, and held.
  ASSERT_TRUE(pool.EnableLocalEviction(hot_id, 0.75, 0.5));
  ASSERT_TRUE(WaitUntil([&] { return pool.Rules().LeavingBytes(hot_id) >= 6000 * kHostPage; },
                        std::chrono::seconds(10)))
      << pool.Rules().LeavingBytes(hot_id) / kHostPage << " keys on their way";
  const uint64_t on_their_way = pool.Rules().LeavingBytes(hot_id) / kHostPage;
  const uint64_t most_so_far = pool.Rules().MostWeighedInAHoldForTest();
  // One more call, as the next pass makes it: the class's next keys, past the 6,000.
  auto offers = hot->EvictionCandidates(64);
  const uint64_t before = pool.Rules().KeysWeighedForTest();
  pool.Rules().ApplyWeights(hot_id, false, &offers, 10 * kHostPage, hot->OwnedKeyCount());
  const uint64_t looked = pool.Rules().KeysWeighedForTest() - before;
  size_t leaving_handed = 0;
  for (const auto& offer : offers) leaving_handed += pool.Rules().IsLeaving(offer.key) ? 1 : 0;
  std::cout << "[R2a] " << on_their_way << " keys on their way; the passes that sent them looked "
            << "at most " << most_so_far << " records up in one hold; one more call hands back "
            << offers.size() << " keys (" << leaving_handed << " of them on their way), looked at "
            << looked << " keys of the class, at most " << pool.Rules().MostWeighedInAHoldForTest()
            << " records in one hold" << std::endl;
  EXPECT_GE(on_their_way, 6000u);
  EXPECT_LE(pool.Rules().MostWeighedInAHoldForTest(), 4096u);
  EXPECT_EQ(leaving_handed, 0u);
  EXPECT_FALSE(offers.empty()) << "nothing to send past the keys on their way";
  EXPECT_LE(looked, 200u) << "the call walked the keys on their way to reach the next one";
  engine.Release();
}

// Ten thousand fast-ageing classes of two keys each. Finding each class's coldest key is one
// record a class: more than one hold may look at.
TEST(PeerPoolReview1217, R2BManySmallClassesAreLookedAtInBoundedHolds) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 30000,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  auto* dram = registry.Get("dram");
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(dram), 0.99, 0.98));  // no pass runs
  ASSERT_TRUE(pool.Rules().SetTableJson("kv", R"({"default": {"weight": 2}})"));
  const int classes = 10000;
  for (int round = 0; round < 2; ++round) {
    for (int c = 0; c < classes; ++c) {
      CommitClassed(&pool, "c" + std::to_string(c) + "." + std::to_string(round), "kv", c + 1);
    }
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  auto offers = dram->EvictionCandidates(64);
  ASSERT_EQ(offers.size(), 64u);
  pool.Rules().ApplyWeights(registry.BackendId(dram), false, &offers, 100 * kHostPage,
                            dram->OwnedKeyCount());
  std::cout << "[R2b] " << classes << " classes of 2 keys: one call hands back " << offers.size()
            << " keys, at most " << pool.Rules().MostWeighedInAHoldForTest()
            << " records in one hold of the lock" << std::endl;
  EXPECT_LE(pool.Rules().MostWeighedInAHoldForTest(), 4096u);
  // The coldest keys whatever class they are of: the first key of the first classes put.
  ASSERT_GE(offers.size(), 100u);
  for (size_t i = 0; i < 100; ++i) EXPECT_EQ(offers[i].key, "c" + std::to_string(i) + ".0") << i;
}

// Finding 2 again, with a tier below: the leased leaders stay, the others go DOWN. 94 of 100
// pages, 14 keys to send, for several splits of leased and free keys: with 64 or more free keys
// the medium's window is not all it has, and the rules name the class's coldest keys from its
// order, the leased ones first. Sent down, a leased key is copied, stays where it is until its
// lease ends, and was counted as covered.
TEST(PeerPoolReview1217, R2CLeasedLeadersOverATierBelowDoNotHoldTheOthersUp) {
  for (const auto& [leased, free_keys] :
       std::vector<std::pair<int, int>>{{64, 30}, {31, 63}, {30, 64}, {29, 65}, {6, 88}}) {
    setenv("UMBP_LOOKUP_LEASE_MS", "8000", 1);
    LocalCopyEngine engine;
    BackendRegistry registry;
    RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 100,
                        std::chrono::milliseconds(1));
    RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 400);
    auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
    ASSERT_TRUE(compiled.ok()) << compiled.error;
    PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    unsetenv("UMBP_LOOKUP_LEASE_MS");
    auto* hot = registry.Get("hot");
    auto* cold = registry.Get("cold");
    ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"9": {"weight": 1000}}})"));
    std::vector<std::string> leaders;
    for (int i = 0; i < leased; ++i) {
      leaders.push_back("lead" + std::to_string(i));
      CommitClassed(&pool, leaders.back(), "state", 9);
    }
    EXPECT_EQ(pool.Lookup(leaders), std::vector<bool>(leaders.size(), true));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    for (int i = 0; i < free_keys; ++i) {
      CommitClassed(&pool, "free" + std::to_string(i), "state", 9);
    }
    ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(hot), 0.9, 0.8));
    const bool drained =
        WaitUntil([&] { return hot->OwnedKeyCount() <= 80; }, std::chrono::seconds(3));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto stats = pool.LocalEvictionStats();
    size_t leased_copies = 0;
    for (const auto& key : leaders) leased_copies += cold->Contains(key) ? 1 : 0;
    std::cout << "[R2c] " << leased << " coldest keys leased, " << free_keys
              << " free, a tier below: hot holds " << hot->OwnedKeyCount()
              << " after 3 s (80 wanted), cold " << cold->OwnedKeyCount() << " (" << leased_copies
              << " of them copies of leased keys), rounds " << stats.rounds << ", stalled "
              << stats.stalled << ", moved down " << pool.TransitionMetrics().succeeded
              << std::endl;
    EXPECT_TRUE(drained) << leased << " leased: hot holds " << hot->OwnedKeyCount();
    EXPECT_EQ(hot->OwnedKeyCount(), 80u) << leased << " leased";
    EXPECT_EQ(cold->OwnedKeyCount(), 14u) << leased << " leased";
    EXPECT_EQ(leased_copies, 0u) << leased << " leased";
    for (const auto& key : leaders) EXPECT_TRUE(hot->Contains(key)) << key << " is leased";
  }
}

// Five thousand pools that have a table and no key. Finding the classes walks past each of them:
// records looked at under the lock, and counted as such.
TEST(PeerPoolReview1217, R3PoolsWithATableAndNoKeyAreCountedAmongTheRecordsLookedAt) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, 100,
                      std::chrono::milliseconds(1));
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  auto* dram = registry.Get("dram");
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(dram), 0.99, 0.98));  // no pass runs
  const int pools = 5000;
  for (int i = 0; i < pools; ++i) {
    ASSERT_TRUE(
        pool.Rules().SetTableJson("p" + std::to_string(i), R"({"default": {"weight": 2}})"));
  }
  for (int i = 0; i < 4; ++i) CommitClassed(&pool, "k" + std::to_string(i), "kv", 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  auto offers = dram->EvictionCandidates(64);
  ASSERT_EQ(offers.size(), 4u);
  const uint64_t before = pool.Rules().VisitsForTest();
  pool.Rules().ApplyWeights(registry.BackendId(dram), false, &offers, 0, dram->OwnedKeyCount());
  const uint64_t visits = pool.Rules().VisitsForTest() - before;
  std::cout << "[R3] " << pools << " pools with a table and no key, 4 offers: " << visits
            << " records looked at, at most " << pool.Rules().MostWeighedInAHoldForTest()
            << " in one hold of the lock; " << offers.size() << " keys handed back" << std::endl;
  EXPECT_GE(visits, static_cast<uint64_t>(pools)) << "the pools walked past were not counted";
  EXPECT_LE(pool.Rules().MostWeighedInAHoldForTest(), 4096u);
  EXPECT_EQ(offers.size(), 4u);
}

// A ranking names keys that are on their way, and they land while the pass is at work. Whatever
// the interleaving, the tier ends within one round share of its low watermark: the bytes of a key
// are covered once, by the count of what is leaving or by its answer, and never by both.
TEST(PeerPoolReview1217, R2DKeysThatLandWhileARankingNamesThemAreCoveredOnce) {
  size_t worst = 0;
  for (int trial = 0; trial < 20; ++trial) {
    PacedEngine engine(std::chrono::microseconds(150 + 40 * (trial % 5)));
    BackendRegistry registry;
    RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 1000,
                        std::chrono::milliseconds(1));
    RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 4000);
    auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
    ASSERT_TRUE(compiled.ok()) << compiled.error;
    PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    auto* hot = registry.Get("hot");
    const uint32_t hot_id = registry.BackendId(hot);
    ASSERT_TRUE(pool.Rules().SetTableJson("kv", R"({"rules": {"99": {"weight": 2}}})"));
    std::atomic<int> put{0};
    // The oldest 300 keys put so far, whatever has become of them: on their way, or landed.
    pool.SetEvictionCandidateSource(
        [&](TierType, const std::string&, uint64_t) -> std::optional<std::vector<EvictionOffer>> {
          std::vector<EvictionOffer> oldest;
          const int upto = std::min(put.load(), 300);
          for (int i = 0; i < upto; ++i) oldest.push_back({"k" + std::to_string(i), kHostPage});
          return oldest;
        },
        /*in_process=*/true);
    ASSERT_TRUE(pool.EnableLocalEviction(hot_id, 0.6, 0.5));
    // Half the keys with a class, half with none; the tier is taken to 800 of 1,000 pages while
    // the copies below land at their own pace.
    for (int i = 0; i < 800; ++i) {
      const std::string key = "k" + std::to_string(i);
      if (i % 2 == 0) {
        CommitClassed(&pool, key, "kv", 0);
      } else {
        CommitKey(&pool, key);
      }
      ++put;
      if (i % 50 == 49) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // 500 pages is the low watermark; a weighted round waits for 12 pages to be missing.
    EXPECT_TRUE(WaitUntil([&] { return hot->OwnedKeyCount() <= 513; }, std::chrono::seconds(10)))
        << "trial " << trial << ": hot holds " << hot->OwnedKeyCount() << ", on their way "
        << pool.Rules().LeavingBytes(hot_id) / kHostPage;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    worst = std::max<size_t>(worst, hot->OwnedKeyCount());
    EXPECT_GE(hot->OwnedKeyCount(), 440u) << "trial " << trial << ": sent far more than it had to";
    EXPECT_EQ(pool.Rules().LeavingBytes(hot_id), 0u) << "trial " << trial;
  }
  std::cout << "[R2d] 20 trials: the fullest the tier was left at: " << worst
            << " keys (low watermark 500, a round share 12)" << std::endl;
}

// Third round, the ranked path. A ranking (the master's, or a pool's own) names keys by its own
// knowledge: here a key the medium no longer holds, eight keys that can leave (the NEWEST ones,
// which the medium's own order would take last, so that it is the ranking that sent them), then
// six that a lookup has leased. Sent down, the
// leased ones were copied, stayed where they were and were credited: the tier ended at 86 of 80
// wanted with six leased copies below. The ranking is asked again and again and gives the same
// answer, also once its keys have moved.
TEST(PeerPoolReview1217, R4ARankingThatNamesLeasedKeysDoesNotSendThemDown) {
  for (const bool in_process : {true, false}) {
    setenv("UMBP_LOOKUP_LEASE_MS", "8000", 1);
    // Copies are held while the pass chooses its keys: none lands between two of its batches.
    GatedEngine engine;
    BackendRegistry registry;
    RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 100,
                        std::chrono::milliseconds(1));
    RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 400);
    auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
    ASSERT_TRUE(compiled.ok()) << compiled.error;
    PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    unsetenv("UMBP_LOOKUP_LEASE_MS");
    auto* hot = registry.Get("hot");
    auto* cold = registry.Get("cold");
    ASSERT_TRUE(pool.Rules().SetTableJson("state", R"({"rules": {"9": {"weight": 1000}}})"));
    std::atomic<int> asked{0};
    pool.SetEvictionCandidateSource(
        [&](TierType, const std::string&, uint64_t) -> std::optional<std::vector<EvictionOffer>> {
          ++asked;
          std::vector<EvictionOffer> named;
          named.push_back({"gone", kHostPage});
          for (int i = 80; i < 88; ++i) named.push_back({"free" + std::to_string(i), kHostPage});
          for (int i = 0; i < 6; ++i) named.push_back({"lead" + std::to_string(i), kHostPage});
          return named;
        },
        in_process);
    std::vector<std::string> leaders;
    for (int i = 0; i < 6; ++i) {
      leaders.push_back("lead" + std::to_string(i));
      CommitClassed(&pool, leaders.back(), "state", 9);
    }
    EXPECT_EQ(pool.Lookup(leaders), std::vector<bool>(leaders.size(), true));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    for (int i = 0; i < 88; ++i) CommitClassed(&pool, "free" + std::to_string(i), "state", 9);
    const uint32_t hot_id = registry.BackendId(hot);
    ASSERT_TRUE(pool.EnableLocalEviction(hot_id, 0.9, 0.8));
    // Fourteen keys are on their way (the first copy is held): the pass has chosen.
    EXPECT_TRUE(WaitUntil([&] { return pool.Rules().LeavingBytes(hot_id) >= 14 * kHostPage; },
                          std::chrono::seconds(3)));
    engine.Release();
    const bool drained =
        WaitUntil([&] { return hot->OwnedKeyCount() <= 80; }, std::chrono::seconds(3));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // more rounds, the same answer
    size_t leased_copies = 0, named_moved = 0;
    for (const auto& key : leaders) leased_copies += cold->Contains(key) ? 1 : 0;
    for (int i = 80; i < 88; ++i) named_moved += cold->Contains("free" + std::to_string(i)) ? 1 : 0;
    const size_t by_its_word = pool.LocalEvictionStats().master_keys;
    std::cout << "[R4] a ranking " << (in_process ? "asked on the pass" : "asked of a master")
              << " names a key that is gone, the 8 newest free keys and 6 leased ones: hot holds "
              << hot->OwnedKeyCount() << " (80 wanted), cold " << cold->OwnedKeyCount() << " ("
              << leased_copies << " copies of leased keys, " << named_moved
              << " of the 8 named), the ranking was "
              << "asked " << asked.load() << " times, " << by_its_word << " keys sent by its word"
              << std::endl;
    EXPECT_TRUE(drained) << "hot holds " << hot->OwnedKeyCount();
    EXPECT_EQ(hot->OwnedKeyCount(), 80u);
    EXPECT_EQ(cold->OwnedKeyCount(), 14u);
    EXPECT_EQ(leased_copies, 0u);
    for (const auto& key : leaders) EXPECT_TRUE(hot->Contains(key)) << key << " is leased";
    // Where the ranking was at hand when the pass ran, its eight valid keys went by its word
    // (the medium's own order takes the oldest keys and would have moved none of these), and
    // only those: the key that is gone and the leased ones are not counted as sent.
    if (in_process || by_its_word > 0) {
      EXPECT_EQ(named_moved, 8u);
      EXPECT_EQ(by_its_word, 8u);
    }
  }
}

// ---- A queued transition and the placement it was made for (review of 2026-12-18) ----
//
// A job in the transition queue knew its key by name alone.  A key discarded while its
// demotion waited, and the same name committed again, handed the NEW object to the old
// job; everything cleared with work queued left that work counted for its tier.

// Counts what the drop observer is told of each key.
struct DropsTold {
  std::mutex mutex;
  std::map<std::string, int> dropped;
  PeerPool::DropObserver Observer() {
    PeerPool::DropObserver observer;
    observer.dropped = [this](const std::vector<std::string>& keys, const std::vector<bool>&) {
      std::lock_guard<std::mutex> lock(mutex);
      for (const auto& key : keys) ++dropped[key];
    };
    return observer;
  }
  int Of(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex);
    return dropped[key];
  }
};

// A hot tier over a cold one, with `Engine` making the copies.  Rule table "p": every key
// may be demoted; table "new": tag 1 is dropped, not demoted.
template <typename Engine>
struct StaleJobTiers {
  // Before the pool, so that it goes after it: the pool's drop observer names `told`, and
  // the pool can call it for as long as its worker runs, which is until the pool is gone.
  DropsTold told;
  Engine engine;
  BackendRegistry registry;
  MediumBackend* hot = nullptr;
  MediumBackend* cold = nullptr;
  std::unique_ptr<PeerPool> pool;
  uint32_t id = 0;
  template <typename... Args>
  StaleJobTiers(PoolOffloadTrigger trigger, uint64_t hot_pages, uint64_t cold_pages, Args&&... args)
      : engine(std::forward<Args>(args)...) {
    RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, hot_pages);
    RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, cold_pages);
    auto compiled = LogicalTierGraph::Compile(HotColdTiers(trigger), registry);
    EXPECT_TRUE(compiled.ok()) << compiled.error;
    pool =
        std::make_unique<PeerPool>(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    hot = registry.Get("hot");
    cold = registry.Get("cold");
    id = registry.BackendId(hot);
    EXPECT_TRUE(pool->Rules().SetTableJson("p", R"({"default":{"weight":2}})"));
    EXPECT_TRUE(pool->Rules().SetTableJson("new", R"({"rules":{"1":{"demote":false}}})"));
    pool->SetDropObserver(told.Observer());
  }
  PoolEvictOutcome Send(const std::string& key, PoolEvictMode mode) {
    const auto result = pool->Evict({{key, TierType::DRAM, id, kHostPage}}, mode);
    return result.empty() ? PoolEvictOutcome::kNone : result.front().outcome;
  }
  bool Idle() {
    return WaitUntil([&] { return pool->TransitionsIdleForTest(); }, std::chrono::seconds(10));
  }
  // Puts `count` keys by one commit: the pool looks at the watermark once all of them are
  // in.  Put one at a time, the seventh of eight reaches the high watermark and wakes the
  // worker, and whether the eighth lands before the drain is over is the scheduler's
  // choice: five moves if it does (8 keys down to 3), four if not (7 down to 3, and a
  // fourth key that is under the watermark).  With or without a clear before.
  void PutAtOnce(const std::string& stem, int count) {
    std::vector<PoolPlacementRequest> requests;
    for (int i = 0; i < count; ++i) requests.push_back(PutRequest(stem + std::to_string(i)));
    const auto allocated = pool->BatchAllocate(requests);
    ASSERT_EQ(allocated.size(), requests.size());
    std::vector<PoolCommitRequest> commits;
    for (size_t i = 0; i < allocated.size(); ++i) {
      EXPECT_EQ(allocated[i].allocation.outcome, AllocateOutcome::kSuccessAllocated);
      commits.push_back(PoolCommitRequest{
          {allocated[i].backend_id, allocated[i].allocation.slot_id}, requests[i].key});
    }
    for (const auto& done : pool->BatchCommit(commits)) EXPECT_TRUE(done.commit.success);
  }
  // Everything cleared; the backends take puts again.
  void Clear() {
    pool->ClearLocal();
    for (auto* backend : registry.All()) backend->ClearFullSyncAcked();
  }
  // The same while a copy is held.  The copy is let go once the clear is seen to have
  // begun: work was counted as queued for a tier (the held copy's job at the least), and
  // none is any more, which while the copy is held only the clear does.  It is let go
  // whatever was seen, within less than the engine holds a copy by itself (10 s), so the
  // clear is not left waiting; what was not seen fails the test by name.
  void ClearThroughTheHeldCopy() {
    const auto queued = [&] {
      size_t jobs = 0;
      for (const size_t of_a_tier : pool->QueuedByTierForTest()) jobs += of_a_tier;
      return jobs;
    };
    const bool outstanding = WaitUntil([&] { return queued() > 0; }, std::chrono::seconds(2));
    bool cleared = false;
    std::thread release([&] {
      cleared = outstanding && WaitUntil([&] { return queued() == 0; }, std::chrono::seconds(5));
      engine.Release();
    });
    Clear();
    release.join();
    EXPECT_TRUE(outstanding) << "no work was counted as queued before the clear";
    if (outstanding) {
      EXPECT_TRUE(cleared) << "the clear was not seen to take the queued work off the counts "
                              "within 5 s, while the copy was held";
    }
  }
};

// Holds every copy until Release(); while `fail` is set the copy then fails.
class HeldThenFailingEngine final : public TransferEngine {
 public:
  std::atomic<bool> fail{true};
  const char* Name() const override { return "held-then-failing"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return inner_.RegisterMemory(base, size, loc, device);
  }
  void Deregister(const TransferRef& ref) override { inner_.Deregister(ref); }
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return inner_.CanHandle(src, dst);
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items) const override {
    return inner_.CreatePlanBuilder(expected_items);
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      ++held_;
      cv_.notify_all();
      cv_.wait_for(lock, std::chrono::seconds(10), [&] { return open_; });
    }
    if (fail.load()) return nullptr;
    return inner_.Submit(std::move(plans));
  }
  void Release() {
    std::lock_guard<std::mutex> lock(mutex_);
    open_ = true;
    cv_.notify_all();
  }
  bool WaitForHeld(int n) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5), [&] { return held_ >= n; });
  }

 private:
  LocalCopyEngine inner_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool open_ = false;
  int held_ = 0;
};

// A key's demotion waits behind a held copy; the key is discarded and the same name is
// committed again where it was.  The job was made for the object that is gone: the new
// one stays where it was put, although its rule forbids a demotion (it was moved) and
// although the tier below is full (it was dropped), and nothing is counted, marked or
// told for it.
TEST(PeerPoolStaleJobs, ADiscardedKeysJobDoesNotActOnTheNameCommittedAgain) {
  for (const bool classed : {true, false}) {
    for (const uint64_t cold_pages : {uint64_t{400}, uint64_t{1}}) {
      StaleJobTiers<GatedEngine> t(PoolOffloadTrigger::kOnEvict, 100, cold_pages);
      t.pool->SetEvictDemotionRetryBudgetForTest(std::chrono::milliseconds(50));
      CommitClassed(t.pool.get(), "hold", "p", 7);
      if (classed) {
        CommitClassed(t.pool.get(), "same", "p", 7);
      } else {
        CommitKey(t.pool.get(), "same");
      }
      ASSERT_EQ(t.Send("hold", PoolEvictMode::kReclaim), PoolEvictOutcome::kDemotionQueued);
      ASSERT_TRUE(t.engine.WaitForHeld(1));
      ASSERT_EQ(t.Send("same", PoolEvictMode::kReclaim), PoolEvictOutcome::kDemotionQueued);
      ASSERT_EQ(t.Send("same", PoolEvictMode::kDiscard), PoolEvictOutcome::kFreed);
      // The mark goes with the key: only the held key is leaving now.
      EXPECT_EQ(t.pool->Rules().LeavingBytes(t.id), kHostPage) << "classed=" << classed;
      CommitClassed(t.pool.get(), "same", "new", 1);  // dropped, never demoted
      t.engine.Release();
      ASSERT_TRUE(t.Idle());
      const TierTransitionMetrics moves = t.pool->TransitionMetrics();
      SCOPED_TRACE("old key classed=" + std::to_string(classed) +
                   " cold pages=" + std::to_string(cold_pages));
      EXPECT_TRUE(t.hot->Contains("same")) << "the new object was moved or dropped";
      EXPECT_FALSE(t.cold->Contains("same"));
      EXPECT_TRUE(t.cold->Contains("hold"));
      EXPECT_EQ(moves.attempted, 1u) << "only the held key's copy";
      EXPECT_EQ(moves.failed, 0u);
      EXPECT_EQ(moves.dropped, 0u);
      EXPECT_EQ(moves.retried, 0u);
      EXPECT_EQ(t.pool->Rules().LeavingBytes(t.id), 0u);
      EXPECT_FALSE(t.pool->Rules().IsLeaving("same"));
      EXPECT_EQ(t.told.Of("same"), 1) << "told of more than the discard";
    }
  }
}

// The same between a failed attempt and its retry, when the key is in no copy: the retry
// was for the object that is gone and is not made for the new one.
TEST(PeerPoolStaleJobs, ARetryIsNotMadeForTheNameCommittedAgain) {
  StaleJobTiers<FailingEngine> t(PoolOffloadTrigger::kOnEvict, 100, 400, /*failures=*/0);
  t.pool->SetEvictDemotionRetryBudgetForTest(std::chrono::seconds(5));
  CommitClassed(t.pool.get(), "same", "p", 7);
  t.engine.FailNext(1000000);
  ASSERT_EQ(t.Send("same", PoolEvictMode::kReclaim), PoolEvictOutcome::kDemotionQueued);
  ASSERT_TRUE(WaitUntil([&] { return t.pool->TransitionMetrics().retried >= 1; }));
  bool freed = false;
  for (int i = 0; i < 2000 && !freed; ++i) {  // refused while an attempt's copy is being made
    freed = t.Send("same", PoolEvictMode::kDiscard) == PoolEvictOutcome::kFreed;
    if (!freed) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(freed);
  CommitClassed(t.pool.get(), "same", "p", 7);  // may be demoted, and was not asked to be
  const TierTransitionMetrics before = t.pool->TransitionMetrics();
  t.engine.FailNext(0);
  ASSERT_TRUE(t.Idle());
  std::this_thread::sleep_for(std::chrono::milliseconds(150));  // longer than a retry's pause
  ASSERT_TRUE(t.Idle());
  const TierTransitionMetrics after = t.pool->TransitionMetrics();
  EXPECT_TRUE(t.hot->Contains("same"));
  EXPECT_FALSE(t.cold->Contains("same"));
  EXPECT_EQ(after.attempted, before.attempted) << "an attempt was made on the new object";
  EXPECT_EQ(after.dropped, 0u);
  EXPECT_EQ(t.pool->Rules().LeavingBytes(t.id), 0u);
  EXPECT_EQ(t.told.Of("same"), 1);
}

// A reclaim of the new object while the old one's job still waits is a job of its own: it
// is not answered "in flight", and the old job neither runs for it nor takes its place.
TEST(PeerPoolStaleJobs, AReclaimOfTheNameCommittedAgainIsItsOwnJob) {
  StaleJobTiers<GatedEngine> t(PoolOffloadTrigger::kOnEvict, 100, 400);
  CommitClassed(t.pool.get(), "hold", "p", 7);
  CommitClassed(t.pool.get(), "same", "p", 7);
  ASSERT_EQ(t.Send("hold", PoolEvictMode::kReclaim), PoolEvictOutcome::kDemotionQueued);
  ASSERT_TRUE(t.engine.WaitForHeld(1));
  ASSERT_EQ(t.Send("same", PoolEvictMode::kReclaim), PoolEvictOutcome::kDemotionQueued);
  ASSERT_EQ(t.Send("same", PoolEvictMode::kDiscard), PoolEvictOutcome::kFreed);
  CommitClassed(t.pool.get(), "same", "p", 7);
  EXPECT_EQ(t.Send("same", PoolEvictMode::kReclaim), PoolEvictOutcome::kDemotionQueued);
  EXPECT_EQ(t.pool->Rules().LeavingBytes(t.id), 2 * kHostPage);
  t.engine.Release();
  ASSERT_TRUE(t.Idle());
  const TierTransitionMetrics moves = t.pool->TransitionMetrics();
  EXPECT_FALSE(t.hot->Contains("same"));
  EXPECT_TRUE(t.cold->Contains("same"));
  EXPECT_EQ(moves.attempted, 2u);
  EXPECT_EQ(moves.succeeded, 2u);
  EXPECT_EQ(moves.dropped, 0u);
  EXPECT_EQ(t.pool->Rules().LeavingBytes(t.id), 0u);
}

// Everything is cleared while 0, 1 or 3 jobs wait behind a copy that is being made.  The
// work that waited is gone and counts for nothing: eight fresh keys over the high watermark
// get the attempts they get with no clear at all (five, down to the low watermark; the
// eight are put by one commit, see PutAtOnce).  The copy that ran through the clear is
// counted for what it did: one attempt that succeeded, which says the copy was made, not
// that a placement moved (there is none after a clear).
TEST(PeerPoolStaleJobs, WorkThatWaitedAtAClearDoesNotKeepNewWorkFromBeingScanned) {
  const auto eight_fresh_keys = [](StaleJobTiers<GatedEngine>& t, uint64_t attempted_before) {
    t.PutAtOnce("new", 8);
    ASSERT_TRUE(t.Idle());
    EXPECT_EQ(t.pool->TransitionMetrics().attempted - attempted_before, 5u);
    EXPECT_EQ(t.hot->OwnedKeyCount(), 3u);
    EXPECT_EQ(t.cold->OwnedKeyCount(), 5u);
    EXPECT_EQ(t.pool->Rules().LeavingBytes(t.id), 0u);
  };
  {
    SCOPED_TRACE("no clear");
    StaleJobTiers<GatedEngine> t(PoolOffloadTrigger::kWatermark, 16, 64);
    t.engine.Release();
    eight_fresh_keys(t, 0);
  }
  for (const int waiting : {0, 1, 3}) {
    StaleJobTiers<GatedEngine> t(PoolOffloadTrigger::kWatermark, 16, 64);
    for (int i = 0; i < 4; ++i) CommitKey(t.pool.get(), "old" + std::to_string(i));
    for (int i = 0; i <= waiting; ++i) {
      ASSERT_EQ(t.Send("old" + std::to_string(i), PoolEvictMode::kReclaim),
                PoolEvictOutcome::kDemotionQueued);
      if (i == 0) ASSERT_TRUE(t.engine.WaitForHeld(1));
    }
    t.ClearThroughTheHeldCopy();
    ASSERT_TRUE(t.Idle());
    const TierTransitionMetrics through = t.pool->TransitionMetrics();
    SCOPED_TRACE("jobs waiting at the clear: " + std::to_string(waiting));
    EXPECT_EQ(through.attempted, 1u);
    EXPECT_EQ(through.succeeded, 1u) << "the copy was made";
    EXPECT_EQ(through.failed, 0u);
    EXPECT_EQ(through.retried, 0u);
    EXPECT_EQ(through.dropped, 0u);
    EXPECT_EQ(t.hot->OwnedKeyCount() + t.cold->OwnedKeyCount(), 0u) << "the clear wipes the copy";
    eight_fresh_keys(t, through.attempted);
  }
}

// The same where the copy that is held, and the jobs behind it, are the watermark's own.
// The worker, done with a copy whose placement was cleared, does not top the queue up
// again (it went on copying keys that were about to be wiped), and the names committed
// again are moved by new work only.
TEST(PeerPoolStaleJobs, AClearDuringAWatermarkDrivenCopy) {
  StaleJobTiers<GatedEngine> t(PoolOffloadTrigger::kWatermark, 16, 64);
  for (int i = 0; i < 8; ++i) CommitKey(t.pool.get(), "k" + std::to_string(i));
  ASSERT_TRUE(t.engine.WaitForHeld(1));
  t.ClearThroughTheHeldCopy();
  ASSERT_TRUE(t.Idle());
  const TierTransitionMetrics through = t.pool->TransitionMetrics();
  EXPECT_EQ(through.attempted, 1u) << "copies were made of keys the clear was wiping";
  EXPECT_EQ(through.succeeded, 1u);
  t.PutAtOnce("k", 8);
  ASSERT_TRUE(t.Idle());
  const TierTransitionMetrics after = t.pool->TransitionMetrics();
  EXPECT_EQ(after.attempted - through.attempted, 5u);
  EXPECT_EQ(t.hot->OwnedKeyCount(), 3u);
  EXPECT_EQ(t.cold->OwnedKeyCount(), 5u);
  EXPECT_EQ(after.dropped, 0u);
  for (int i = 0; i < 8; ++i) EXPECT_EQ(t.told.Of("k" + std::to_string(i)), 0);
}

// A copy that is held through a clear and then FAILS: one attempt that failed, and that is
// all.  It is not retried (the retry acted on the name committed again), it drops nothing
// and nobody is told; the name committed again stays until it is asked to go.
TEST(PeerPoolStaleJobs, ACopyThatFailsThroughAClearIsNotRetriedForTheNameCommittedAgain) {
  StaleJobTiers<HeldThenFailingEngine> t(PoolOffloadTrigger::kOnEvict, 100, 400);
  t.pool->SetEvictDemotionRetryBudgetForTest(std::chrono::seconds(5));
  CommitClassed(t.pool.get(), "same", "p", 7);
  ASSERT_EQ(t.Send("same", PoolEvictMode::kReclaim), PoolEvictOutcome::kDemotionQueued);
  ASSERT_TRUE(t.engine.WaitForHeld(1));
  t.ClearThroughTheHeldCopy();
  t.engine.fail = false;
  CommitClassed(t.pool.get(), "same", "p", 7);
  std::this_thread::sleep_for(std::chrono::milliseconds(150));  // longer than a retry's pause
  ASSERT_TRUE(t.Idle());
  const TierTransitionMetrics through = t.pool->TransitionMetrics();
  EXPECT_EQ(through.attempted, 1u);
  EXPECT_EQ(through.failed, 1u) << "the copy was tried and failed";
  EXPECT_EQ(through.succeeded, 0u);
  EXPECT_EQ(through.retried, 0u);
  EXPECT_EQ(through.dropped, 0u);
  EXPECT_EQ(t.told.Of("same"), 0);
  EXPECT_TRUE(t.hot->Contains("same"));
  EXPECT_FALSE(t.cold->Contains("same"));
  EXPECT_EQ(t.Send("same", PoolEvictMode::kReclaim), PoolEvictOutcome::kDemotionQueued);
  ASSERT_TRUE(t.Idle());
  EXPECT_TRUE(t.cold->Contains("same"));
  EXPECT_EQ(t.pool->TransitionMetrics().succeeded, 1u);
}

// The control: a retry for the SAME object still runs and lands, and one that runs out
// still drops the copy and says so.
TEST(PeerPoolStaleJobs, ARetryForTheSameObjectStillRuns) {
  {
    StaleJobTiers<FailingEngine> t(PoolOffloadTrigger::kOnEvict, 100, 400, /*failures=*/0);
    CommitClassed(t.pool.get(), "a", "p", 7);
    t.engine.FailNext(2);
    ASSERT_EQ(t.Send("a", PoolEvictMode::kReclaim), PoolEvictOutcome::kDemotionQueued);
    ASSERT_TRUE(t.Idle());
    const TierTransitionMetrics moves = t.pool->TransitionMetrics();
    EXPECT_TRUE(t.cold->Contains("a"));
    EXPECT_FALSE(t.hot->Contains("a"));
    EXPECT_EQ(moves.attempted, 3u);
    EXPECT_EQ(moves.failed, 2u);
    EXPECT_EQ(moves.retried, 2u);
    EXPECT_EQ(moves.succeeded, 1u);
    EXPECT_EQ(moves.dropped, 0u);
    EXPECT_EQ(t.told.Of("a"), 0);
  }
  {
    StaleJobTiers<FailingEngine> t(PoolOffloadTrigger::kOnEvict, 100, 400, /*failures=*/0);
    t.pool->SetEvictDemotionRetryBudgetForTest(std::chrono::milliseconds(50));
    CommitClassed(t.pool.get(), "b", "p", 7);
    t.engine.FailNext(1000000);
    ASSERT_EQ(t.Send("b", PoolEvictMode::kReclaim), PoolEvictOutcome::kDemotionQueued);
    ASSERT_TRUE(t.Idle());
    EXPECT_FALSE(t.hot->Contains("b"));
    EXPECT_FALSE(t.cold->Contains("b"));
    EXPECT_EQ(t.pool->TransitionMetrics().dropped, 1u);
    EXPECT_EQ(t.told.Of("b"), 1);
  }
}

// ---- What a weighted eviction pass counts (review of 2026-12-18) ----
//
// A pass frees what its medium has over the low watermark when it starts.  Keys that are
// on their way out already count towards that, whoever sent them; these cases are other
// callers acting while the pass waits (in a ranking, in a fetch of the medium's order),
// and marks that say less or more than the medium does.

// A page backend whose first fetch of its eviction order waits: the pass has counted and
// is inside its fetch when another caller acts.
class HeldOrderBackend final : public PageBackend {
 public:
  using PageBackend::PageBackend;
  std::atomic<bool> held{false}, release{false};
  std::vector<EvictionOffer> EvictionCandidates(size_t max_count) override {
    if (!held.exchange(true)) EXPECT_TRUE(WaitUntil([&] { return release.load(); }));
    return PageBackend::EvictionCandidates(max_count);
  }
};

// 94 keys on a hot tier of 100 pages (watermarks 0.9 and 0.8: 14 pages to free) over a
// cold one, every key ageing at 2; the copies wait for engine.Release().  `plain`: the last
// six keys have no class.  `tier_below`: without one the hot tier is the only medium.
struct WeightedHot {
  GatedEngine engine;
  BackendRegistry registry;
  HeldOrderBackend* hot = nullptr;
  MediumBackend* cold = nullptr;
  std::unique_ptr<PeerPool> pool;
  uint32_t id = 0;
  explicit WeightedHot(bool plain = false, bool tier_below = true) {
    PageBackend::OwnershipConfig ownership;
    ownership.buffer_sizes = {100 * kHostPage};
    auto backend = std::make_unique<HeldOrderBackend>(TierType::DRAM, kHostPage, ownership,
                                                      kNoExpiry, kNoExpiry);
    hot = backend.get();
    EXPECT_TRUE(hot->Init(&engine));
    EXPECT_TRUE(registry.Register(tier_below ? "hot" : "dram", std::move(backend)));
    if (tier_below) {
      RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 400);
      cold = registry.Get("cold");
      auto compiled =
          LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
      EXPECT_TRUE(compiled.ok()) << compiled.error;
      pool =
          std::make_unique<PeerPool>(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    } else {
      pool = std::make_unique<PeerPool>(&registry, MakeSingleBackendPolicy(), &engine);
    }
    id = registry.BackendId(hot);
    EXPECT_TRUE(pool->Rules().SetTableJson("p", R"({"default":{"weight":2}})"));
    for (int i = 0; i < 94; ++i) {
      if (plain && i >= 88) {
        CommitKey(pool.get(), Key(i));
      } else {
        CommitClassed(pool.get(), Key(i), "p", 7);
      }
    }
  }
  static std::string Key(int i) { return "k" + std::to_string(i); }
  // Another caller sends keys [from, to) down, with or without a size.
  std::vector<std::string> Send(int from, int to, bool sized = true) {
    std::vector<PoolEvictRequest> demand;
    std::vector<std::string> names;
    for (int i = from; i < to; ++i) {
      names.push_back(Key(i));
      demand.push_back({names.back(), TierType::DRAM, id, sized ? kHostPage : uint64_t{0}});
    }
    for (const auto& result : pool->Evict(demand, PoolEvictMode::kReclaim)) {
      EXPECT_EQ(result.outcome, PoolEvictOutcome::kDemotionQueued);
    }
    return names;
  }
  uint64_t OnTheirWay() { return pool->Rules().LeavingBytes(id) / kHostPage; }
  bool Idle() {
    return WaitUntil([&] { return pool->TransitionsIdleForTest(); }, std::chrono::seconds(10));
  }
};

// Where each name is.  A name counts once, so a key held twice cannot stand in for one
// that is lost.
struct Whereabouts {
  std::vector<std::string> hot_only, cold_only, both, neither;
};

Whereabouts Locate(MediumBackend* hot, MediumBackend* cold, const std::vector<std::string>& names) {
  Whereabouts at;
  for (const auto& name : names) {
    const bool up = hot->Contains(name), down = cold->Contains(name);
    (up && down ? at.both : up ? at.hot_only : down ? at.cold_only : at.neither).push_back(name);
  }
  return at;
}

// Every name is on the hot medium or on the cold one, and on both exactly where a lease
// kept the source of a copy that landed (`kept`, in the order of `names`); the media hold
// nothing else.
void ExpectEachKeyOnce(MediumBackend* hot, MediumBackend* cold,
                       const std::vector<std::string>& names,
                       const std::vector<std::string>& kept) {
  const auto at = Locate(hot, cold, names);
  EXPECT_EQ(at.neither, std::vector<std::string>{}) << "keys that are nowhere";
  EXPECT_EQ(at.both, kept) << "keys on both media";
  EXPECT_EQ(at.hot_only.size() + at.both.size(), hot->OwnedKeyCount());
  EXPECT_EQ(at.cold_only.size() + at.both.size(), cold->OwnedKeyCount());
}

// The medium holds every one of `keys` and a lease keeps it.
bool AllLeased(MediumBackend* medium, const std::vector<std::string>& keys) {
  const auto now = medium->Holdings(keys);
  return std::all_of(now.begin(), now.end(), [](const MediumBackend::Holding& holding) {
    return holding.held && !holding.evictable;
  });
}

// The one-page puts that take a medium from what it holds now to its high watermark: the
// least that starts a pass (the pass's own comparison).
int PutsToHighWatermark(MediumBackend* medium, double high) {
  const TierCapacity capacity = medium->Capacity();
  const uint64_t used = capacity.total_bytes - capacity.available_bytes;
  int puts = 0;
  while (static_cast<double>(used + puts * kHostPage) <
         high * static_cast<double>(capacity.total_bytes)) {
    ++puts;
  }
  return puts;
}

// Another caller sends the 14 keys the ranking is about to name while the pass waits for
// the ranking.  They were counted as covered before the pass began although they were
// not, and not again when they were: the pass sent 14 more.  14 on their way, 80 left.
TEST(PeerPoolReview1218, AnothersReclaimDuringARankingsWaitIsCountedOnce) {
  WeightedHot t;
  t.hot->release = true;
  std::atomic<bool> ranking_started{false}, external_done{false};
  t.pool->SetEvictionCandidateSource(
      [&](TierType, const std::string&, uint64_t) -> std::optional<std::vector<EvictionOffer>> {
        ranking_started = true;
        EXPECT_TRUE(WaitUntil([&] { return external_done.load(); }));
        std::vector<EvictionOffer> named;
        for (int i = 0; i < 14; ++i) named.push_back({WeightedHot::Key(i), kHostPage});
        return named;
      },
      true);
  ASSERT_TRUE(t.pool->EnableLocalEviction(t.id, 0.9, 0.8));
  ASSERT_TRUE(WaitUntil([&] { return ranking_started.load(); }));
  t.Send(0, 14);
  ASSERT_TRUE(t.engine.WaitForHeld(1));
  external_done = true;
  t.pool->RunLocalEvictionOnceForTest();
  EXPECT_EQ(t.OnTheirWay(), 14u);
  t.engine.Release();
  ASSERT_TRUE(t.Idle());
  EXPECT_EQ(t.hot->OwnedKeyCount(), 80u);
  EXPECT_EQ(t.cold->OwnedKeyCount(), 14u);
}

// A key of a fast-ageing class that was moved to a medium is scored there by its own last
// use, which a move keeps, not by when it arrived: with the whole medium in the window it
// was scored by its arrival and the older key outlived the younger.
TEST(PeerPoolReview1218, AFastKeyMovedToAMediumIsScoredByItsOwnLastUse) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 100);
  RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 4);
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* cold = registry.Get("cold");
  cold->TrackEvictionOrder();
  ASSERT_TRUE(pool.Rules().SetTableJson("p", R"({"default":{"weight":2}})"));
  CommitClassed(&pool, "old", "p", 7);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CommitKey(&pool, "young", "cold", "cold");
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  pool.Evict(std::vector<std::string>{"old"}, PoolEvictMode::kReclaim);  // arrives last
  ASSERT_TRUE(WaitUntil([&] { return pool.TransitionsIdleForTest(); }));
  auto whole = cold->EvictionCandidates(64);
  ASSERT_EQ(whole.size(), 2u);
  auto part = whole;
  const uint32_t id = registry.BackendId(cold);
  pool.Rules().ApplyWeights(id, /*complete=*/true, &whole);
  pool.Rules().ApplyWeights(id, /*complete=*/false, &part);
  EXPECT_EQ(whole.front().key, "old") << "scored by its arrival";
  EXPECT_EQ(part.front().key, "old");
  ASSERT_TRUE(pool.EnableLocalEviction(id, 0.5, 0.25));
  ASSERT_TRUE(WaitUntil([&] { return cold->OwnedKeyCount() == 1; }));
  EXPECT_TRUE(cold->Contains("young"));
}

// One copy is held and six demotions wait behind it when another caller discards six keys:
// six others (they are simply gone), or the six that wait (queued, then gone).  Either way
// 14 pages had to go and each of them is counted once: 80 left, 8 moved down, and no
// discarded key comes back on either tier.
TEST(PeerPoolReview1218, QueuedKeysThatAreDiscardedAreCountedOnce) {
  for (const bool plain : {false, true}) {
    for (const bool the_queued_ones : {false, true}) {
      WeightedHot t;
      t.hot->release = true;
      if (plain) {  // keys 1 to 6 again, with no class
        for (int i = 1; i <= 6; ++i) {
          t.pool->Evict(std::vector<std::string>{WeightedHot::Key(i)}, PoolEvictMode::kDiscard);
          CommitKey(t.pool.get(), WeightedHot::Key(i));
        }
      }
      std::atomic<int> calls{0};
      std::atomic<bool> done{false};
      const int first = the_queued_ones ? 1 : 7;
      t.pool->SetEvictionCandidateSource(
          [&](TierType, const std::string&, uint64_t) -> std::optional<std::vector<EvictionOffer>> {
            if (++calls > 1) return std::nullopt;
            t.Send(0, 1);
            EXPECT_TRUE(t.engine.WaitForHeld(1));
            t.Send(1, 7);
            std::vector<std::string> gone;
            for (int i = first; i < first + 6; ++i) gone.push_back(WeightedHot::Key(i));
            for (const auto& result : t.pool->Evict(gone, PoolEvictMode::kDiscard)) {
              EXPECT_EQ(result.outcome, PoolEvictOutcome::kFreed);
            }
            std::vector<EvictionOffer> named;
            for (int i = 20; i < 34; ++i) named.push_back({WeightedHot::Key(i), kHostPage});
            done = true;
            return named;
          },
          true);
      ASSERT_TRUE(t.pool->EnableLocalEviction(t.id, 0.9, 0.8));
      ASSERT_TRUE(WaitUntil([&] { return done.load(); }));
      t.pool->RunLocalEvictionOnceForTest();
      t.engine.Release();
      ASSERT_TRUE(t.Idle());
      SCOPED_TRACE("of no class=" + std::to_string(plain) +
                   " the queued ones discarded=" + std::to_string(the_queued_ones));
      EXPECT_EQ(t.hot->OwnedKeyCount(), 80u);
      EXPECT_EQ(t.cold->OwnedKeyCount(), 8u);
      for (int i = first; i < first + 6; ++i) {
        EXPECT_FALSE(t.hot->Contains(WeightedHot::Key(i)));
        EXPECT_FALSE(t.cold->Contains(WeightedHot::Key(i)));
      }
    }
  }
}

// A key's source is removed and its mark not yet cleared when the pass begins (the worker
// is parked between the two): the mark is in the rules' count and the key is not in the
// bytes in use.  The pass takes the mark for a key on its way, so it may stop over the low
// watermark by that page, no more, and never under it.  With the mark cleared before the
// pass, two pages over the low watermark are two keys gone.  Either way the key sent down
// is below once and the others are here or dropped by their rule; and once the mark is
// cleared, pressure up to the high watermark is reclaimed to the low one.
TEST(PeerPoolReview1218, AMarkWhoseSourceIsGoneCostsAtMostItsOwnPage) {
  for (const bool stale : {true, false}) {
    SCOPED_TRACE(stale ? "the mark stands" : "the mark is cleared");
    LocalCopyEngine engine;
    BackendRegistry registry;
    RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kHostPage, 8);
    auto* cold = RegisterParkingBackend(&registry, &engine, "cold", TierType::SSD);
    auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
    ASSERT_TRUE(compiled.ok()) << compiled.error;
    PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    auto* hot = registry.Get("hot");
    const uint32_t id = registry.BackendId(hot);
    ASSERT_TRUE(pool.Rules().SetTableJson(
        "p", R"({"default":{"weight":2},"rules":{"8":{"demote":false}}})"));
    std::vector<std::string> names;
    for (int i = 0; i < 5; ++i) {
      names.push_back("k" + std::to_string(i));
      CommitClassed(&pool, names.back(), "p", i == 0 ? 7 : 8);
    }
    const auto idle = [&] { return WaitUntil([&] { return pool.TransitionsIdleForTest(); }); };
    // k0 is below, once; a key of the class that is not demoted is here or was dropped.
    const auto expect_each_key_once = [&] {
      const auto at = Locate(hot, cold, names);
      EXPECT_EQ(at.cold_only, std::vector<std::string>{"k0"});
      EXPECT_EQ(at.both, std::vector<std::string>{});
      EXPECT_EQ(at.hot_only.size(), hot->OwnedKeyCount());
      EXPECT_EQ(cold->OwnedKeyCount(), 1u);
    };
    if (stale) cold->Arm(ParkingBackend::At::kAfterMigrationRelease);
    pool.Evict({PoolEvictRequest{"k0", TierType::DRAM, id}}, PoolEvictMode::kReclaim);
    if (stale) {
      ASSERT_TRUE(cold->WaitUntilParked());
    } else {
      ASSERT_TRUE(idle());
    }
    ASSERT_EQ(hot->OwnedKeyCount(), 4u);
    // What the rules count as on its way of a key the medium no longer holds.
    const uint64_t stale_pages = pool.Rules().LeavingBytes(id) / kHostPage;
    ASSERT_EQ(stale_pages, stale ? 1u : 0u);
    ASSERT_TRUE(pool.EnableLocalEviction(id, 0.50, 0.25));  // four pages and two
    pool.RunLocalEvictionOnceForTest();
    if (stale) cold->Release();
    ASSERT_TRUE(idle());
    EXPECT_GE(hot->OwnedKeyCount(), 2u) << "under the low watermark";
    EXPECT_LE(hot->OwnedKeyCount(), 2u + stale_pages) << "over it by more than the stale mark";
    expect_each_key_once();

    // The mark is cleared.  As many puts as take the medium to its high watermark from
    // where it is, and a pass: two pages again.
    const int puts = PutsToHighWatermark(hot, 0.50);
    EXPECT_GT(puts, 0);
    for (int i = 0; i < puts; ++i) {
      names.push_back("r" + std::to_string(i));
      CommitClassed(&pool, names.back(), "p", 8);
    }
    pool.RunLocalEvictionOnceForTest();
    ASSERT_TRUE(idle());
    EXPECT_EQ(hot->OwnedKeyCount(), 2u);
    expect_each_key_once();
  }
}

// Another caller discards 0, 6 or 14 keys while the pass waits in its fetch of the
// medium's order.  The pass frees what the medium still has over its low watermark, not
// what it had when it began: it freed its 14 on top of the six.  With and without a tier
// below (keys queued, or freed at once).
TEST(PeerPoolReview1218, ADiscardWhileThePassFetchesIsNotFreedASecondTime) {
  for (const bool tier_below : {false, true}) {
    for (const int drops : {0, 6, 14}) {
      WeightedHot t(/*plain=*/false, tier_below);
      ASSERT_TRUE(t.pool->EnableLocalEviction(t.id, 0.9, 0.8));
      ASSERT_TRUE(WaitUntil([&] { return t.hot->held.load(); }));
      std::vector<std::string> gone;
      for (int i = 0; i < drops; ++i) gone.push_back(WeightedHot::Key(93 - i));
      if (drops > 0) t.pool->Evict(gone, PoolEvictMode::kDiscard);
      t.hot->release = true;
      t.pool->RunLocalEvictionOnceForTest();
      const uint64_t sent = t.OnTheirWay();
      t.engine.Release();
      ASSERT_TRUE(t.Idle());
      SCOPED_TRACE("tier below=" + std::to_string(tier_below) +
                   " discarded=" + std::to_string(drops));
      EXPECT_EQ(t.hot->OwnedKeyCount(), 80u);
      if (tier_below) EXPECT_EQ(sent, static_cast<uint64_t>(14 - drops));
    }
  }
}

// Six queued sends are leased when the pass counts (a lease keeps the source after the
// copy, so they are not on their way), and the leases end while the pass waits in its
// fetch.  They are on their way now: the pass sends the eight that are missing, not 14.
TEST(PeerPoolReview1218, LeasesThatEndWhileThePassFetchesAreNotCountedAsStaying) {
  for (const bool leased : {false, true}) {
    WeightedHot t;
    const auto keys = t.Send(88, 94, /*sized=*/false);
    ASSERT_TRUE(t.engine.WaitForHeld(1));
    if (leased) {
      for (const bool ok : t.hot->Lease(keys, std::chrono::milliseconds(300))) EXPECT_TRUE(ok);
    }
    ASSERT_TRUE(t.pool->EnableLocalEviction(t.id, 0.9, 0.8));
    ASSERT_TRUE(WaitUntil([&] { return t.hot->held.load(); }));
    ASSERT_TRUE(WaitUntil([&] {
      return std::all_of(keys.begin(), keys.end(),
                         [&](const std::string& key) { return t.hot->CanEvictNow(key); });
    }));
    t.hot->release = true;
    t.pool->RunLocalEvictionOnceForTest();
    const uint64_t on_their_way = t.OnTheirWay();
    t.engine.Release();
    ASSERT_TRUE(t.Idle());
    SCOPED_TRACE("leased=" + std::to_string(leased));
    EXPECT_EQ(on_their_way, 14u);
    EXPECT_EQ(t.hot->OwnedKeyCount(), 80u);
    EXPECT_EQ(t.cold->OwnedKeyCount(), 14u);
  }
}

// Eight sends of a class and six of no class, with no size, are queued before the pass
// begins: 14 keys on their way for 14 pages to free, and the pass sends none (the six with
// no size were not counted at all, and 14 more went): 80 left and 14 below.  Where a lease
// keeps the six, their copies land and the sources stay.  The pass took them for keys on
// their way, so the medium may stay over the low watermark by those six pages, no more,
// and never under it; every leased key is still in it, and every key is in one place, the
// six in both.  The copies landed, pressure up to the high watermark is reclaimed to the
// low one with the leases still on.
TEST(PeerPoolReview1218, QueuedKeysALeaseKeepsCostAtMostTheirOwnPages) {
  for (const bool leased : {false, true}) {
    SCOPED_TRACE("leased=" + std::to_string(leased));
    WeightedHot t(/*plain=*/true);
    t.hot->release = true;
    std::vector<std::string> names, kept;
    for (int i = 0; i < 94; ++i) names.push_back(WeightedHot::Key(i));
    if (leased) {
      for (int i = 88; i < 94; ++i) kept.push_back(WeightedHot::Key(i));
      for (const bool ok : t.hot->Lease(kept, std::chrono::seconds(30))) EXPECT_TRUE(ok);
    }
    t.Send(80, 94, /*sized=*/false);
    ASSERT_TRUE(t.engine.WaitForHeld(1));
    ASSERT_TRUE(t.pool->EnableLocalEviction(t.id, 0.94, 0.80));
    t.pool->RunLocalEvictionOnceForTest();
    t.engine.Release();
    ASSERT_TRUE(t.Idle());
    // What a lease keeps of the keys that were queued: six pages, or none.
    const uint64_t kept_pages = kept.size();
    EXPECT_GE(t.hot->OwnedKeyCount(), 80u) << "under the low watermark";
    EXPECT_LE(t.hot->OwnedKeyCount(), 80u + kept_pages) << "over it by more than the leased keys";
    if (!leased) EXPECT_EQ(t.cold->OwnedKeyCount(), 14u);
    ASSERT_TRUE(AllLeased(t.hot, kept)) << "a leased key is gone, or its lease is";
    ExpectEachKeyOnce(t.hot, t.cold, names, kept);

    // As many puts as take the medium to its high watermark from where it is, every copy
    // held while the pass chooses: 14 pages to free, 80 left, the leased keys among them.
    t.engine.Hold();
    const int puts = PutsToHighWatermark(t.hot, 0.94);
    EXPECT_GT(puts, 0);
    for (int i = 0; i < puts; ++i) {
      names.push_back("r" + std::to_string(i));
      CommitClassed(t.pool.get(), names.back(), "p", 7);
    }
    t.pool->RunLocalEvictionOnceForTest();
    EXPECT_EQ(t.OnTheirWay(), 14u);
    t.engine.Release();
    ASSERT_TRUE(t.Idle());
    EXPECT_EQ(t.hot->OwnedKeyCount(), 80u);
    ASSERT_TRUE(AllLeased(t.hot, kept)) << "a leased key is gone, or its lease is";
    ExpectEachKeyOnce(t.hot, t.cold, names, kept);
  }
}

// 16,384 leased keys at the cold end of a fast-ageing class, 16,384 free keys of no class
// behind them, 8,192 pages to free.  A pass passes the leased keys over once, where it
// left off in the class's order, not again for every call that hands it keys: about one
// look for a leased key and one for a key handed (it was 90,000 and more).
TEST(PeerPoolReview1218, LeasedLeadersArePassedOverOnceAPass) {
  constexpr int kLeased = 16384, kFree = 16384, kDeficit = 8192;
  LocalCopyEngine engine;
  BackendRegistry registry;
  RegisterPageBackend(&registry, &engine, "dram", TierType::DRAM, kHostPage, kLeased + kFree);
  setenv("UMBP_LOOKUP_LEASE_MS", "120000", 1);
  PeerPool pool(&registry, MakeSingleBackendPolicy(), &engine);
  unsetenv("UMBP_LOOKUP_LEASE_MS");
  auto* hot = registry.Get("dram");
  ASSERT_TRUE(pool.Rules().SetTableJson("p", R"({"default":{"weight":2}})"));
  std::vector<std::string> leaders;
  for (int i = 0; i < kLeased; ++i) {
    leaders.push_back("lead" + std::to_string(i));
    CommitClassed(&pool, leaders.back(), "p", 9);
  }
  ASSERT_EQ(pool.Lookup(leaders), std::vector<bool>(leaders.size(), true));
  for (int i = 0; i < kFree; ++i) CommitKey(&pool, "free" + std::to_string(i));
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  const size_t goal = kLeased + kFree - kDeficit;
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(hot), 1.0,
                                       static_cast<double>(goal) / (kLeased + kFree)));
  ASSERT_TRUE(WaitUntil([&] { return hot->OwnedKeyCount() <= goal; }, std::chrono::seconds(25)));
  const uint64_t visits = pool.Rules().VisitsForTest();
  std::cout << "[R5] " << kLeased << " leased leaders, " << kDeficit << " pages to free: " << visits
            << " records looked at, " << pool.Rules().MostWeighedInAHoldForTest()
            << " in one hold of the lock" << std::endl;
  EXPECT_EQ(hot->OwnedKeyCount(), goal);
  EXPECT_LE(visits, static_cast<uint64_t>(kLeased + 2 * kDeficit));
  EXPECT_LE(pool.Rules().MostWeighedInAHoldForTest(), 4096u);
  for (const auto& key : leaders) ASSERT_TRUE(hot->Contains(key));
}

// A page backend that waits, the first time the pass asks it about `trigger` alone (the
// first key a ranking names), until the leases on `ending` have ended.
class LeaseEndBackend final : public PageBackend {
 public:
  using PageBackend::PageBackend;
  std::string trigger;
  std::vector<std::string> ending;
  std::atomic<bool> asked{false};
  std::vector<Holding> Holdings(const std::vector<std::string>& keys,
                                uint64_t* used = nullptr) override {
    if (keys.size() == 1 && keys.front() == trigger && !asked.exchange(true) && !ending.empty()) {
      EXPECT_TRUE(WaitUntil([&] {
        const auto now = PageBackend::Holdings(ending);
        return std::all_of(now.begin(), now.end(), [](const Holding& h) { return h.evictable; });
      }));
    }
    return PageBackend::Holdings(keys, used);
  }
};

// 960 keys on 1,024 pages, 704 the low watermark: 256 pages to free, which a ranking names
// as four batches.  Another caller has sent 64, 65, 128 or 192 keys, all leased when the
// pass begins.  The leases end inside the first batch, before it has sent anything: no
// later batch sends keys on leases that are gone, and 704 are left in each case (639, 576
// and 512 when exclusions were asked about once a fetch).  Where the leases last, the
// copies land and the 128 sources stay.  The pass took them for keys on their way, so the
// medium may stay over the low watermark by those 128 pages, no more, and never under it;
// every leased key is still in it, and every key is in one place, the 128 in both.  The
// copies landed, pressure up to the high watermark is reclaimed to 704 in every case, with
// the leases that last still on.
TEST(PeerPoolReview1218, LeasesThatEndInsideABatchAreNotUsedByTheNext) {
  for (const int n : {64, 65, 128, 192, -128}) {
    const bool ends = n > 0;
    const int count = std::abs(n);
    SCOPED_TRACE(std::to_string(count) + " leased, leases " + (ends ? "end" : "last"));
    GatedEngine engine;
    BackendRegistry registry;
    PageBackend::OwnershipConfig pages;
    pages.buffer_sizes = {1024 * kHostPage};
    auto backend =
        std::make_unique<LeaseEndBackend>(TierType::DRAM, kHostPage, pages, kNoExpiry, kNoExpiry);
    auto* hot = backend.get();
    ASSERT_TRUE(hot->Init(&engine));
    ASSERT_TRUE(registry.Register("hot", std::move(backend)));
    RegisterPageBackend(&registry, &engine, "cold", TierType::SSD, kHostPage, 1024);
    auto* cold = registry.Get("cold");
    auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
    ASSERT_TRUE(compiled.ok()) << compiled.error;
    PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    const uint32_t id = registry.BackendId(hot);
    ASSERT_TRUE(pool.Rules().SetTableJson("p", R"({"default":{"weight":2}})"));
    std::vector<std::string> names;
    for (int i = 0; i < 960; ++i) {
      names.push_back("k" + std::to_string(i));
      CommitClassed(&pool, names.back(), "p", 7);
    }
    std::vector<PoolEvictRequest> demand;
    std::vector<std::string> leased;
    for (int i = 0; i < count; ++i) {
      leased.push_back("k" + std::to_string(i));
      demand.push_back({leased.back(), TierType::DRAM, id, kHostPage});
    }
    hot->trigger = "k300";
    if (ends) hot->ending = leased;
    for (const auto& result : pool.Evict(demand, PoolEvictMode::kReclaim)) {
      ASSERT_EQ(result.outcome, PoolEvictOutcome::kDemotionQueued);
    }
    ASSERT_TRUE(engine.WaitForHeld(1));
    for (const bool ok : hot->Lease(leased, std::chrono::milliseconds(ends ? 250 : 30000))) {
      ASSERT_TRUE(ok);
    }
    pool.SetEvictionCandidateSource(
        [&](TierType, const std::string&, uint64_t) -> std::optional<std::vector<EvictionOffer>> {
          std::vector<EvictionOffer> named;
          for (int i = 300; i < 556; ++i) named.push_back({"k" + std::to_string(i), kHostPage});
          return named;
        },
        true);
    ASSERT_TRUE(pool.EnableLocalEviction(id, 0.9, 704.0 / 1024));
    pool.RunLocalEvictionOnceForTest();
    const uint64_t on_their_way = pool.Rules().LeavingBytes(id) / kHostPage;
    engine.Release();
    const auto idle = [&] { return WaitUntil([&] { return pool.TransitionsIdleForTest(); }); };
    ASSERT_TRUE(idle());
    // What a lease keeps of the keys that were queued, once their copies have landed: the
    // sources of the leases that last, nothing of the ones that ended.
    const std::vector<std::string> kept = ends ? std::vector<std::string>{} : leased;
    const uint64_t kept_pages = kept.size();
    EXPECT_GE(hot->OwnedKeyCount(), 704u) << "under the low watermark";
    EXPECT_LE(hot->OwnedKeyCount(), 704u + kept_pages) << "over it by more than the leased keys";
    EXPECT_GE(on_their_way, 256u);
    EXPECT_LE(on_their_way, 256u + kept_pages);
    ASSERT_TRUE(AllLeased(hot, kept)) << "a leased key is gone, or its lease is";
    ExpectEachKeyOnce(hot, cold, names, kept);

    // As many puts as take the medium to its high watermark from where it is, every copy
    // held while the pass chooses (the ranking still names its 256 keys, most of them
    // gone): 704 left, the leased keys among them.
    engine.Hold();
    const int puts = PutsToHighWatermark(hot, 0.9);
    EXPECT_GT(puts, 0);
    for (int i = 0; i < puts; ++i) {
      names.push_back("r" + std::to_string(i));
      CommitClassed(&pool, names.back(), "p", 7);
    }
    const uint64_t to_free = hot->OwnedKeyCount() - 704;
    pool.RunLocalEvictionOnceForTest();
    EXPECT_EQ(pool.Rules().LeavingBytes(id) / kHostPage, to_free);
    engine.Release();
    ASSERT_TRUE(idle());
    EXPECT_EQ(hot->OwnedKeyCount(), 704u);
    ASSERT_TRUE(AllLeased(hot, kept)) << "a leased key is gone, or its lease is";
    ExpectEachKeyOnce(hot, cold, names, kept);
  }
}

// ---- What a class is charged for a key on an SSD (review findings 3 and 4) ----
// The pool charges a class what the medium says a key takes, and the SSD medium says what the
// tier under it charges.  A key the pool starts reading from another of its copies is counted on
// that medium for that medium's bytes.

// A tier that charges as a device written in whole blocks does (the SPDK tiers): the value
// rounded up to 4 KiB, the key nothing.  No SPDK, no device: only the charge is like theirs.
class BlockTier final : public TierBackend {
 public:
  static constexpr size_t kBlock = 4096;
  explicit BlockTier(size_t capacity) : TierBackend(StorageTier::LOCAL_SSD), capacity_(capacity) {}
  static size_t Blocks(size_t size) { return (size + kBlock - 1) & ~(kBlock - 1); }

  bool Write(const std::string& key, const void* data, size_t size) override {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = store_.find(key);
    const size_t before = it == store_.end() ? 0 : Blocks(it->second.size());
    if (used_ - before + Blocks(size) > capacity_) return false;
    store_[key].assign(static_cast<const char*>(data), static_cast<const char*>(data) + size);
    used_ = used_ - before + Blocks(size);
    return true;
  }
  bool ReadIntoPtr(const std::string& key, uintptr_t dst, size_t size) override {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = store_.find(key);
    if (it == store_.end() || it->second.size() != size) return false;
    std::memcpy(reinterpret_cast<void*>(dst), it->second.data(), size);
    return true;
  }
  bool Exists(const std::string& key) const override {
    std::lock_guard<std::mutex> lock(mu_);
    return store_.count(key) != 0;
  }
  bool Evict(const std::string& key) override {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = store_.find(key);
    if (it == store_.end()) return false;
    used_ -= Blocks(it->second.size());
    store_.erase(it);
    return true;
  }
  std::pair<size_t, size_t> Capacity() const override {
    std::lock_guard<std::mutex> lock(mu_);
    return {used_, capacity_};
  }
  void Clear() override {
    std::lock_guard<std::mutex> lock(mu_);
    store_.clear();
    used_ = 0;
  }
  uint64_t ChargedBytes(const std::string& /*key*/, size_t size) const override {
    return Blocks(size);
  }

 private:
  mutable std::mutex mu_;
  std::unordered_map<std::string, std::string> store_;
  size_t used_ = 0;
  size_t capacity_;
};

uint64_t UsedOf(MediumBackend* backend) {
  const TierCapacity cap = backend->Capacity();
  return cap.total_bytes - cap.available_bytes;
}

// Puts a classed key of `size` bytes on the hot tier.
void PutClassed(PeerPool* pool, const std::string& key, uint64_t size) {
  auto request = ClassedRequest(key, "kv", 0);
  request.size = size;
  const auto got = pool->BatchAllocate({request}).front();
  ASSERT_EQ(got.allocation.outcome, AllocateOutcome::kSuccessAllocated) << key;
  ASSERT_TRUE(pool->BatchCommit({PoolCommitRequest{{got.backend_id, got.allocation.slot_id}, key}})
                  .front()
                  .commit.success);
}

double Live(PeerPool* pool, const char* tier, const char* what) {
  return ClassNumber(pool->Rules().StateJson(), "kv", "0", {"live", tier, what});
}

// Finding 3.  The pool charges a class what the medium says a key takes.  A medium over a tier
// that charges whole blocks of the value must say that, not the record of a segment file.
TEST(PeerPoolSsdCharge, ABlockChargingTierIsChargedAsItCharges) {
  LocalCopyEngine engine;
  BackendRegistry registry;
  constexpr uint64_t kPage = 4096;
  RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, kPage, 256,
                      std::chrono::milliseconds(1));
  SsdBackend::Config cfg;
  cfg.page_size = kPage;
  cfg.staging_pages = 64;
  cfg.read_lease_ttl = std::chrono::milliseconds(1);
  cfg.ssd.enabled = true;  // the manager is handed in: only the switch is read
  auto tier = std::make_unique<BlockTier>(64ull * 1024 * 1024);
  auto ssd = std::make_unique<SsdBackend>(
      std::move(cfg), std::make_unique<PeerSsdManager>(std::move(tier)), nullptr);
  ASSERT_TRUE(ssd->Init(&engine));
  ASSERT_TRUE(registry.Register("cold", std::move(ssd)));
  auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
  ASSERT_TRUE(compiled.ok()) << compiled.error;
  PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
  auto* cold = registry.Get("cold");
  const uint32_t hot_id = registry.BackendId(registry.Get("hot"));

  uint64_t moved = 0;
  for (const uint64_t size : {4096ull, 1ull, 4097ull, 120000ull}) {
    const std::string key = "v" + std::to_string(size);
    PutClassed(&pool, key, size);
    const uint64_t used_before = UsedOf(cold);
    const double live_before = std::max(0.0, Live(&pool, "SSD", "bytes"));
    pool.Evict({PoolEvictRequest{key, TierType::DRAM, hot_id}}, PoolEvictMode::kReclaim);
    ++moved;
    ASSERT_TRUE(WaitUntil([&] { return pool.TransitionMetrics().succeeded == moved; },
                          std::chrono::seconds(20)));
    const uint64_t tier_took = UsedOf(cold) - used_before;
    const double class_took = Live(&pool, "SSD", "bytes") - live_before;
    const uint64_t says = cold->ChargedBytes(key, size);
    std::cout << "block tier: value " << size << " bytes: the tier took " << tier_took
              << ", the medium says " << says << ", the class counts " << class_took << std::endl;
    EXPECT_EQ(tier_took, BlockTier::Blocks(size));
    EXPECT_EQ(says, tier_took) << "the medium does not say what its tier charges";
    EXPECT_EQ(class_took, static_cast<double>(tier_took));
  }
  EXPECT_EQ(Live(&pool, "SSD", "bytes"), static_cast<double>(UsedOf(cold)));
}

// Control for finding 3: the file tier charges a record (prefix and padded value), and the
// class is charged that, at either staging page.
TEST(PeerPoolSsdCharge, TheFileTierIsChargedARecord) {
  namespace fs = std::filesystem;
  auto tmp = (fs::temp_directory_path() / "umbp-ssd-charge-file-XXXXXX").string();
  ASSERT_NE(::mkdtemp(tmp.data()), nullptr);
  const fs::path dir(tmp);
  for (const uint64_t staging_page : {64ull * 1024, 2ull * 1024 * 1024}) {
    LocalCopyEngine engine;
    BackendRegistry registry;
    RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, staging_page, 16,
                        std::chrono::milliseconds(1));
    SsdBackend::Config cfg;
    cfg.page_size = staging_page;
    cfg.staging_pages = 16;
    cfg.read_lease_ttl = std::chrono::milliseconds(1);
    cfg.ssd.enabled = true;
    cfg.ssd.ssd.enabled = true;
    cfg.ssd.ssd.storage_dir = (dir / std::to_string(staging_page)).string();
    cfg.ssd.ssd.capacity_bytes = 256ull * 1024 * 1024;
    cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
    auto ssd = std::make_unique<SsdBackend>(std::move(cfg));
    ASSERT_TRUE(ssd->Init(&engine));
    ASSERT_TRUE(registry.Register("cold", std::move(ssd)));
    auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
    ASSERT_TRUE(compiled.ok()) << compiled.error;
    {
      PeerPool pool(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
      auto* cold = registry.Get("cold");
      const uint32_t hot_id = registry.BackendId(registry.Get("hot"));
      uint64_t moved = 0;
      for (const uint64_t size : {4096ull, 1ull, 4097ull, 120000ull}) {
        const std::string key = "v" + std::to_string(size);
        PutClassed(&pool, key, size);
        const uint64_t used_before = UsedOf(cold);
        const double live_before = std::max(0.0, Live(&pool, "SSD", "bytes"));
        pool.Evict({PoolEvictRequest{key, TierType::DRAM, hot_id}}, PoolEvictMode::kReclaim);
        ++moved;
        ASSERT_TRUE(WaitUntil([&] { return pool.TransitionMetrics().succeeded == moved; },
                              std::chrono::seconds(20)));
        const uint64_t tier_took = UsedOf(cold) - used_before;
        const double class_took = Live(&pool, "SSD", "bytes") - live_before;
        std::cout << "file tier, staging page " << staging_page / 1024 << " KiB: value " << size
                  << " bytes: the tier took " << tier_took << ", the medium says "
                  << cold->ChargedBytes(key, size) << ", the class counts " << class_took
                  << std::endl;
        EXPECT_EQ(tier_took, segment::RecordBytes(key.size(), size));
        EXPECT_EQ(cold->ChargedBytes(key, size), tier_took);
        EXPECT_EQ(class_took, static_cast<double>(tier_took));
      }
    }
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

// What the repoint cases share: `keys` classed keys of 120 kB put on the hot tier and sent
// down to a file SSD, with the staging page the hot tier's page.
struct Repoint {
  static constexpr uint64_t kSize = 120 * 1000;
  LocalCopyEngine engine;
  BackendRegistry registry;
  std::unique_ptr<PeerPool> pool;
  MediumBackend* hot = nullptr;
  MediumBackend* cold = nullptr;
  uint64_t page = 0;
  uint64_t record = 0;      // what the file charges for one key
  uint64_t dram_bytes = 0;  // what the hot tier charges for one key

  void Start(const std::filesystem::path& dir, uint64_t staging_page, int keys,
             std::chrono::milliseconds hot_lease = std::chrono::milliseconds(1)) {
    page = staging_page;
    RegisterPageBackend(&registry, &engine, "hot", TierType::DRAM, staging_page,
                        (kSize / staging_page + 1) * keys + 8, hot_lease);
    SsdBackend::Config cfg;
    cfg.page_size = staging_page;
    cfg.staging_pages = 16;
    cfg.read_lease_ttl = std::chrono::milliseconds(1);
    cfg.ssd.enabled = true;
    cfg.ssd.ssd.enabled = true;
    cfg.ssd.ssd.storage_dir = (dir / std::to_string(staging_page)).string();
    cfg.ssd.ssd.capacity_bytes = 256ull * 1024 * 1024;
    cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
    auto ssd = std::make_unique<SsdBackend>(std::move(cfg));
    ASSERT_TRUE(ssd->Init(&engine));
    ASSERT_TRUE(registry.Register("cold", std::move(ssd)));
    auto compiled = LogicalTierGraph::Compile(HotColdTiers(PoolOffloadTrigger::kOnEvict), registry);
    ASSERT_TRUE(compiled.ok()) << compiled.error;
    pool =
        std::make_unique<PeerPool>(&registry, MakeTieredPlacementPolicy(compiled.graph), &engine);
    hot = registry.Get("hot");
    cold = registry.Get("cold");
    const uint32_t hot_id = registry.BackendId(hot);
    std::vector<PoolEvictRequest> down;
    for (int i = 0; i < keys; ++i) {
      const std::string key = "k" + std::to_string(i);
      PutClassed(pool.get(), key, kSize);
      down.push_back(PoolEvictRequest{key, TierType::DRAM, hot_id});
    }
    pool->Evict(down, PoolEvictMode::kReclaim);
    ASSERT_TRUE(WaitUntil(
        [&] { return pool->TransitionMetrics().succeeded == static_cast<uint64_t>(keys); },
        std::chrono::seconds(20)));
    record = UsedOf(cold) / keys;
    dram_bytes = (kSize + staging_page - 1) / staging_page * staging_page;
    ASSERT_EQ(record, segment::RecordBytes(2, kSize));
    ASSERT_EQ(Live(pool.get(), "SSD", "bytes"), static_cast<double>(record * keys));
  }
};

// Finding 4.  A key copied up ahead of a read and then dropped for the budget is read from its
// SSD copy again: the class counts it on the SSD for what the SSD charges, not for the pages
// its copy took in DRAM.
TEST(PeerPoolSsdCharge, ACopyDroppedForTheBudgetIsCountedOnTheSsdForWhatTheSsdCharges) {
  namespace fs = std::filesystem;
  auto tmp = (fs::temp_directory_path() / "umbp-ssd-charge-drop-XXXXXX").string();
  ASSERT_NE(::mkdtemp(tmp.data()), nullptr);
  const fs::path dir(tmp);
  for (const uint64_t staging_page : {64ull * 1024, 2ull * 1024 * 1024}) {
    Repoint r;
    r.Start(dir, staging_page, 2);
    if (::testing::Test::HasFatalFailure()) break;
    ASSERT_EQ(r.pool->Prefetch({"k0"}, Repoint::kSize), 1u);
    EXPECT_EQ(Live(r.pool.get(), "DRAM", "bytes"), static_cast<double>(r.dram_bytes));
    EXPECT_EQ(Live(r.pool.get(), "SSD", "bytes"), static_cast<double>(r.record));
    // A one-key budget: k1's copy pushes k0 back to its SSD copy.
    ASSERT_EQ(r.pool->Prefetch({"k1"}, Repoint::kSize), 1u);
    EXPECT_EQ(r.pool->PlacementBackend("k0").value(), r.registry.BackendId(r.cold));
    EXPECT_FALSE(r.hot->Contains("k0"));
    std::cout << "dropped for the budget, staging page " << staging_page / 1024
              << " KiB: SSD keys=" << Live(r.pool.get(), "SSD", "keys")
              << " bytes=" << Live(r.pool.get(), "SSD", "bytes") << " (a record is " << r.record
              << "); DRAM keys=" << Live(r.pool.get(), "DRAM", "keys")
              << " bytes=" << Live(r.pool.get(), "DRAM", "bytes") << " (a key takes "
              << r.dram_bytes << ")" << std::endl;
    EXPECT_EQ(Live(r.pool.get(), "SSD", "keys"), 1);
    EXPECT_EQ(Live(r.pool.get(), "SSD", "bytes"), static_cast<double>(r.record));
    EXPECT_EQ(Live(r.pool.get(), "DRAM", "keys"), 1);
    EXPECT_EQ(Live(r.pool.get(), "DRAM", "bytes"), static_cast<double>(r.dram_bytes));
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

// The other direction.  The copy cannot be dropped (a read holds it), so the key is read from
// its DRAM copy after all: the class counts it in DRAM again, for DRAM's pages.
TEST(PeerPoolSsdCharge, ACopyAReadHoldsIsCountedInDramForWhatDramCharges) {
  namespace fs = std::filesystem;
  auto tmp = (fs::temp_directory_path() / "umbp-ssd-charge-held-XXXXXX").string();
  ASSERT_NE(::mkdtemp(tmp.data()), nullptr);
  const fs::path dir(tmp);
  for (const uint64_t staging_page : {64ull * 1024, 2ull * 1024 * 1024}) {
    Repoint r;
    r.Start(dir, staging_page, 2, /*hot_lease=*/std::chrono::seconds(30));
    if (::testing::Test::HasFatalFailure()) break;
    ASSERT_EQ(r.pool->Prefetch({"k0"}, Repoint::kSize), 1u);
    ASSERT_TRUE(r.hot->BatchResolve({"k0"}, false).front().found);  // a read holds the copy
    ASSERT_EQ(r.pool->Prefetch({"k1"}, Repoint::kSize), 1u);
    EXPECT_TRUE(r.hot->Contains("k0")) << "the lease did not hold the copy";
    EXPECT_EQ(r.pool->PlacementBackend("k0").value(), r.registry.BackendId(r.hot));
    std::cout << "held by a read, staging page " << staging_page / 1024
              << " KiB: SSD keys=" << Live(r.pool.get(), "SSD", "keys")
              << " bytes=" << Live(r.pool.get(), "SSD", "bytes")
              << "; DRAM keys=" << Live(r.pool.get(), "DRAM", "keys")
              << " bytes=" << Live(r.pool.get(), "DRAM", "bytes") << " (a key takes "
              << r.dram_bytes << ")" << std::endl;
    EXPECT_LE(Live(r.pool.get(), "SSD", "keys"), 0);
    EXPECT_LE(Live(r.pool.get(), "SSD", "bytes"), 0);
    EXPECT_EQ(Live(r.pool.get(), "DRAM", "keys"), 2);
    EXPECT_EQ(Live(r.pool.get(), "DRAM", "bytes"), static_cast<double>(2 * r.dram_bytes));
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

// A read that finds the key gone from the medium the pool had it on, and still on the SSD,
// repairs the placement: the class counts the key where it is read from, for what that medium
// charges.
TEST(PeerPoolSsdCharge, AReadThatFindsTheKeyOnTheSsdCountsItThere) {
  namespace fs = std::filesystem;
  auto tmp = (fs::temp_directory_path() / "umbp-ssd-charge-read-XXXXXX").string();
  ASSERT_NE(::mkdtemp(tmp.data()), nullptr);
  const fs::path dir(tmp);
  for (const uint64_t staging_page : {64ull * 1024, 2ull * 1024 * 1024}) {
    Repoint r;
    r.Start(dir, staging_page, 2);
    if (::testing::Test::HasFatalFailure()) break;
    ASSERT_EQ(r.pool->Prefetch({"k0"}, 4 * Repoint::kSize), 1u);
    ASSERT_EQ(r.pool->PlacementBackend("k0").value(), r.registry.BackendId(r.hot));
    // The DRAM copy goes behind the pool's back (as an eviction by the medium would take it).
    ASSERT_EQ(r.hot->Evict({"k0"}).front().bytes_freed > 0, true);
    const auto read = r.pool->BatchResolve({"k0"}, false).front();
    ASSERT_TRUE(read.resolved.found);
    EXPECT_EQ(r.pool->PlacementBackend("k0").value(), r.registry.BackendId(r.cold));
    std::cout << "found on the SSD by a read, staging page " << staging_page / 1024
              << " KiB: SSD keys=" << Live(r.pool.get(), "SSD", "keys")
              << " bytes=" << Live(r.pool.get(), "SSD", "bytes") << " (two records are "
              << 2 * r.record << "); DRAM keys=" << Live(r.pool.get(), "DRAM", "keys")
              << " bytes=" << Live(r.pool.get(), "DRAM", "bytes") << std::endl;
    EXPECT_EQ(Live(r.pool.get(), "SSD", "keys"), 2);
    EXPECT_EQ(Live(r.pool.get(), "SSD", "bytes"), static_cast<double>(2 * r.record));
    EXPECT_LE(Live(r.pool.get(), "DRAM", "keys"), 0);
    EXPECT_LE(Live(r.pool.get(), "DRAM", "bytes"), 0);
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

}  // namespace
}  // namespace mori::umbp
