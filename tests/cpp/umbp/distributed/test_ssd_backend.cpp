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

// SsdBackend: the staged path (spill on Commit, fill on Resolve, the arena both
// borrow from) and the in-place path a local file engine takes.

#include <gtest/gtest.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "scoped_env.h"
#include "umbp/common/fd_limit.h"
#include "umbp/distributed/peer/backend/instrumented_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/peer/backend/ssd_backend.h"
#include "umbp/distributed/peer/ssd/peer_ssd_manager.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/pool/tier_transition.h"
#include "umbp/distributed/routing/route_put_strategy.h"
#include "umbp/distributed/transfer/composite_transfer_engine.h"
#include "umbp/distributed/transfer/local_copy_engine.h"
#include "umbp/distributed/transfer/posix_engine.h"
#include "umbp/local/tiers/offset/offset_allocator.h"
#include "umbp/local/tiers/segment/segment_format.h"
#include "umbp/local/tiers/tier_backend.h"
#ifdef UMBP_ENABLE_GDS
#include <hip/hip_runtime.h>

#include "umbp/distributed/transfer/gds_engine.h"
#include "umbp/distributed/transfer/hbm_copy_engine.h"
#endif

namespace mori::umbp {
namespace {

using test::ScopedEnv;

namespace fs = std::filesystem;

constexpr uint64_t kPageSize = 64 * 1024;

// Hands back process-local refs only — what CompositeTransferEngine degrades to
// on a node with no RDMA, and enough to exercise ownership without an IOEngine.
class LocalOnlyRegistrar final : public MemoryRegistrar {
 public:
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    ++registrations;
    last_loc = loc;
    return TransferRef::HostBytes(base, size, loc, device);
  }
  void Deregister(const TransferRef&) override { ++deregistrations; }

  int registrations = 0;
  int deregistrations = 0;
  mori::io::MemoryLocationType last_loc = mori::io::MemoryLocationType::GPU;
};

// `name`'s samples keyed by their one label's value.
std::map<std::string, uint64_t> Samples(const MediumBackend& backend, const char* name) {
  std::map<std::string, uint64_t> out;
  for (const auto& m : backend.SampleMetrics()) {
    if (std::string(m.name) == name) out[m.labels.at(0).second] = m.value;
  }
  return out;
}

class SsdBackendTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static std::atomic<uint64_t> counter{0};
    dir_ = fs::temp_directory_path() / ("umbp_ssd_backend_test_" + std::to_string(::getpid()) +
                                        "_" + std::to_string(counter.fetch_add(1)));
    fs::remove_all(dir_);
  }

  void TearDown() override {
    if (backend_ != nullptr) backend_->Shutdown();
    backend_.reset();
    std::error_code ec;
    fs::remove_all(dir_, ec);
  }

  // `staging_pages` is the backend's real concurrency limit, so tests that care
  // about exhaustion set it small.
  SsdBackend* Start(uint32_t staging_pages = 8,
                    std::chrono::milliseconds read_lease_ttl = std::chrono::milliseconds{500},
                    uint64_t ssd_capacity = 64ULL * 1024 * 1024,
                    std::chrono::milliseconds pending_ttl = std::chrono::milliseconds{30000},
                    UMBPSsdLayoutMode layout = UMBPSsdLayoutMode::SegmentedLog) {
    SsdBackend::Config cfg;
    cfg.page_size = kPageSize;
    cfg.staging_pages = staging_pages;
    cfg.read_lease_ttl = read_lease_ttl;
    cfg.pending_ttl = pending_ttl;
    cfg.ssd.enabled = true;
    cfg.ssd.ssd.enabled = true;
    cfg.ssd.ssd.storage_dir = dir_.string();
    cfg.ssd.ssd.capacity_bytes = ssd_capacity;
    cfg.ssd.ssd.layout_mode = layout;
    cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;  // avoid io_uring container flakiness

    auto owned = std::make_unique<SsdBackend>(std::move(cfg));
    backend_ = std::move(owned);
    EXPECT_TRUE(backend_->Init(&registrar_));
    return backend_.get();
  }

  bool Put(SsdBackend* backend, const std::string& key, const std::vector<char>& payload) {
    auto allocated = backend->BatchAllocate({AllocateRequest{key, payload.size()}});
    if (allocated.size() != 1 || allocated[0].outcome != AllocateOutcome::kSuccessAllocated) {
      return false;
    }
    const TransferRef pool = backend->BufferRef(allocated[0].pages[0].buffer_index);
    const uint64_t off = static_cast<uint64_t>(allocated[0].pages[0].page_index) * kPageSize;

    TransferItem item;
    item.src = TransferRef::HostBytes(const_cast<char*>(payload.data()), payload.size());
    item.dst = pool;
    item.dst_offset = off;
    item.size = payload.size();
    std::vector<size_t> failed;
    if (!engine_.Transfer({item}, &failed)) return false;

    auto committed = backend->BatchCommit({CommitRequest{allocated[0].slot_id, key}});
    return committed.size() == 1 && committed[0].success;
  }

  bool Get(SsdBackend* backend, const std::string& key, std::vector<char>* out) {
    auto resolved = backend->BatchResolve({key}, /*include_descs=*/false);
    if (resolved.size() != 1 || !resolved[0].found) return false;
    out->assign(resolved[0].size, 0);

    const TransferRef pool = backend->BufferRef(resolved[0].pages[0].buffer_index);
    const uint64_t off = static_cast<uint64_t>(resolved[0].pages[0].page_index) * kPageSize;

    TransferItem item;
    item.src = pool;
    item.src_offset = off;
    item.dst = TransferRef::HostBytes(out->data(), out->size());
    item.size = resolved[0].size;
    std::vector<size_t> failed;
    return engine_.Transfer({item}, &failed);
  }

  static std::vector<char> Payload(size_t n, char seed) {
    std::vector<char> v(n);
    std::iota(v.begin(), v.end(), seed);
    return v;
  }

  void CheckCharges(SsdBackend* backend, bool blocks);

  uint64_t PagesInUse() {
    return Samples(*backend_, MORI_UMBP_METRIC_BACKEND_MEDIUM_STATE)["staging_pages_in_use"];
  }

  SsdBackendTest() {
    engine_.AddEngine(std::make_unique<LocalCopyEngine>());
    engine_.AddEngine(std::make_unique<PosixEngine>());
  }

  fs::path dir_;
  LocalOnlyRegistrar registrar_;
  CompositeTransferEngine engine_;
  std::unique_ptr<SsdBackend> backend_;
};

// A local file engine writes and reads the SSD file in place: with the only
// staging page held by a reader, the file slot, its commit and a file-ref
// migration read still go through, while a staged write cannot.
TEST_F(SsdBackendTest, FileEngineWritesAndReadsWithoutStaging) {
  SsdBackend* backend = Start(/*staging_pages=*/1, std::chrono::seconds{60});
  ASSERT_TRUE(Put(backend, "blocker", Payload(100, 1)));
  ASSERT_TRUE(backend->BatchResolve({"blocker"}, false)[0].found);
  EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"staged", 100}})[0].outcome,
            AllocateOutcome::kFailedNoSpace);

  const auto payload = Payload(10000, 7);
  const auto slot = backend->BatchAllocate({AllocateRequest{"k", payload.size(), -1, true}})[0];
  ASSERT_EQ(slot.outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_TRUE(slot.file_ref.IsFile());
  EXPECT_TRUE(slot.pages.empty());
  TransferItem put;
  put.src = TransferRef::HostBytes(const_cast<char*>(payload.data()), payload.size());
  put.dst = slot.file_ref;
  put.size = payload.size();
  ASSERT_TRUE(engine_.Transfer({put}, nullptr));
  ASSERT_TRUE(backend->BatchCommit({CommitRequest{slot.slot_id, "k"}})[0].success);

  ResolvedEntry moved;
  ASSERT_TRUE(backend->AcquireMigrationRead("k", &moved, /*allow_file_ref=*/true));
  ASSERT_TRUE(moved.file_ref.IsFile());
  std::vector<char> out(payload.size());
  TransferItem get;
  get.src = moved.file_ref;
  get.dst = TransferRef::HostBytes(out.data(), out.size());
  get.size = out.size();
  ASSERT_TRUE(engine_.Transfer({get}, nullptr));
  backend->ReleaseMigrationRead("k");
  EXPECT_EQ(out, payload);
}

// DRAM -> SSD -> DRAM through the executor while the SSD's only staging page is
// held: both directions go through the file.
TEST_F(SsdBackendTest, ExecutorDemotesAndPromotesWithoutStaging) {
  Start(/*staging_pages=*/1, std::chrono::seconds{60});
  ASSERT_TRUE(Put(backend_.get(), "blocker", Payload(100, 1)));
  ASSERT_TRUE(backend_->BatchResolve({"blocker"}, false)[0].found);

  PageBackend::OwnershipConfig ownership;
  ownership.buffer_sizes = {4 * kPageSize};
  auto dram_owned = MakePageBackend(TierType::DRAM, kPageSize, ownership, std::chrono::seconds{30},
                                    std::chrono::seconds{30});
  ASSERT_TRUE(dram_owned->Init(&engine_));
  BackendRegistry registry;
  MediumBackend* dram = dram_owned.get();
  MediumBackend* ssd = backend_.get();
  ASSERT_TRUE(registry.Register("dram", std::move(dram_owned)));
  ASSERT_TRUE(registry.Register("ssd", std::move(backend_)));
  const uint32_t dram_id = registry.BackendId(dram);
  const uint32_t ssd_id = registry.BackendId(ssd);

  const auto payload = Payload(10000, 3);
  const auto slot = dram->BatchAllocate({AllocateRequest{"k", payload.size()}})[0];
  ASSERT_EQ(slot.outcome, AllocateOutcome::kSuccessAllocated);
  TransferItem put;
  put.src = TransferRef::HostBytes(const_cast<char*>(payload.data()), payload.size());
  put.dst = dram->BufferRef(slot.pages[0].buffer_index);
  put.dst_offset = static_cast<uint64_t>(slot.pages[0].page_index) * kPageSize;
  put.size = payload.size();
  ASSERT_TRUE(engine_.Transfer({put}, nullptr));
  ASSERT_TRUE(dram->BatchCommit({CommitRequest{slot.slot_id, "k"}})[0].success);

  TierTransitionExecutor executor(&registry, &engine_);
  ASSERT_TRUE(executor.Execute("k", dram_id, {ssd_id}, /*remove_source=*/true).success);
  EXPECT_FALSE(dram->Contains("k"));
  ASSERT_TRUE(executor.Execute("k", ssd_id, {dram_id}, /*remove_source=*/true).success);
  EXPECT_FALSE(ssd->Contains("k"));

  const auto got = dram->BatchResolve({"k"}, false)[0];
  ASSERT_TRUE(got.found);
  std::vector<char> out(payload.size());
  TransferItem get;
  get.src = dram->BufferRef(got.pages[0].buffer_index);
  get.src_offset = static_cast<uint64_t>(got.pages[0].page_index) * kPageSize;
  get.dst = TransferRef::HostBytes(out.data(), out.size());
  get.size = out.size();
  ASSERT_TRUE(engine_.Transfer({get}, nullptr));
  EXPECT_EQ(out, payload);

  auto events = Samples(*ssd, MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL);
  EXPECT_EQ(events["write_in_place"], 1u);
  EXPECT_GE(events["migration_in_place"], 1u);
  EXPECT_EQ(events["migration_staged"], 0u);
  ssd->Shutdown();
}

// What the staged path publishes is ordinary registered HOST memory, so a
// remote peer reads and writes it with no SSD awareness.
TEST_F(SsdBackendTest, PublishesPlainHostMemorySoNoNewEngineIsNeeded) {
  SsdBackend* backend = Start();

  EXPECT_EQ(backend->Tier(), TierType::SSD);
  EXPECT_EQ(registrar_.registrations, 1);  // one arena, one registration
  EXPECT_EQ(registrar_.last_loc, mori::io::MemoryLocationType::CPU);

  ASSERT_EQ(backend->BufferCount(), 1u);
  const TransferRef ref = backend->BufferRef(0);
  ASSERT_TRUE(ref.Valid());
  EXPECT_TRUE(ref.HasHostPtr());
  EXPECT_EQ(ref.loc, mori::io::MemoryLocationType::CPU);

  LocalCopyEngine local;
  EXPECT_TRUE(local.CanHandle(ref, ref));
}

TEST_F(SsdBackendTest, ReportsAnOutOfRangeBufferAsInvalid) {
  SsdBackend* backend = Start();
  EXPECT_FALSE(backend->BufferRef(1).Valid());
}

// ---------------------------------------------------------------------------
//  Put / Get
// ---------------------------------------------------------------------------

// The tier also runs inside other programs (sglang, embedded), so it leaves the
// process-wide fd limit alone; UMBP's executables raise it in main().
TEST_F(SsdBackendTest, LeavesTheOpenFileLimitToTheExecutable) {
  struct rlimit original{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &original), 0);
  if (original.rlim_max == RLIM_INFINITY || original.rlim_max <= 1024) {
    GTEST_SKIP() << "hard RLIMIT_NOFILE " << original.rlim_max << " leaves nothing to test";
  }
  struct Restore {
    rlimit rl;
    ~Restore() { setrlimit(RLIMIT_NOFILE, &rl); }
  } restore{original};
  struct rlimit low = original;
  low.rlim_cur = 1024;  // docker's default
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &low), 0);

  Start();
  struct rlimit now{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &now), 0);
  EXPECT_EQ(now.rlim_cur, 1024u);

  RaiseOpenFileLimit();
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &now), 0);
  EXPECT_EQ(now.rlim_cur, original.rlim_max);
}

TEST_F(SsdBackendTest, PutThenGetReturnsTheSameBytes) {
  SsdBackend* backend = Start();
  const auto payload = Payload(4096, 5);

  ASSERT_TRUE(Put(backend, "key-a", payload));

  std::vector<char> readback;
  ASSERT_TRUE(Get(backend, "key-a", &readback));
  ASSERT_EQ(readback.size(), payload.size());
  EXPECT_EQ(std::memcmp(readback.data(), payload.data(), payload.size()), 0);
}

TEST_F(SsdBackendTest, MultiPageObjectRoundTripsWithoutChangingPageSize) {
  SsdBackend* backend = Start(/*staging_pages=*/4);
  const auto payload = Payload(2 * kPageSize + 123, 17);

  auto allocated = backend->BatchAllocate({AllocateRequest{"large", payload.size()}});
  ASSERT_EQ(allocated.size(), 1u);
  ASSERT_EQ(allocated[0].outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_EQ(allocated[0].pages.size(), 3u);
  EXPECT_EQ(allocated[0].page_size, kPageSize);
  EXPECT_EQ(allocated[0].pages[1].page_index, allocated[0].pages[0].page_index + 1);
  EXPECT_EQ(allocated[0].pages[2].page_index, allocated[0].pages[1].page_index + 1);
  ASSERT_TRUE(backend->BatchAbort({allocated[0].slot_id})[0]);

  ASSERT_TRUE(Put(backend, "large", payload));
  auto resolved = backend->BatchResolve({"large"}, false);
  ASSERT_TRUE(resolved[0].found);
  EXPECT_EQ(resolved[0].pages.size(), 3u);
  std::vector<char> readback;
  ASSERT_TRUE(Get(backend, "large", &readback));
  EXPECT_EQ(readback, payload);
}

TEST_F(SsdBackendTest, DsV4SizedObjectRoundTripsWith64KiBPages) {
  constexpr size_t kDsV4SwaObjectSize = 9135360;
  SsdBackend* backend = Start(/*staging_pages=*/160);
  const auto payload = Payload(kDsV4SwaObjectSize, 23);

  ASSERT_TRUE(Put(backend, "deepseek-v4-swa", payload));
  auto resolved = backend->BatchResolve({"deepseek-v4-swa"}, false);
  ASSERT_TRUE(resolved[0].found);
  EXPECT_EQ(resolved[0].pages.size(), (kDsV4SwaObjectSize + kPageSize - 1) / kPageSize);

  std::vector<char> readback;
  ASSERT_TRUE(Get(backend, "deepseek-v4-swa", &readback));
  EXPECT_EQ(readback, payload);
}

// BatchTouch reaches the SSD tier for the keys it holds, and moves no bytes.
TEST_F(SsdBackendTest, TouchCountsTheKeysTheTierHolds) {
  SsdBackend* backend = Start();
  ASSERT_TRUE(backend->OwnsEvictionOrder());
  ASSERT_TRUE(Put(backend, "key-a", Payload(4096, 1)));
  ASSERT_TRUE(Put(backend, "key-b", Payload(4096, 2)));

  EXPECT_EQ(backend->Touch({"key-a", "missing", "key-b"}), 2u);
  EXPECT_EQ(backend->Touch({}), 0u);
  EXPECT_EQ(PagesInUse(), 0u) << "a touch staged something";
  EXPECT_FALSE(backend->Contains("missing"));
}

TEST_F(SsdBackendTest, TheColdestKeySaysHowLongItHasBeenIdle) {
  SsdBackend* backend = Start(8, std::chrono::milliseconds{500}, 64ULL << 20,
                              std::chrono::seconds{30}, UMBPSsdLayoutMode::OffsetAllocator);
  ASSERT_FALSE(backend->OwnsEvictionOrder());
  EXPECT_FALSE(backend->ColdestIdle().has_value());
  ASSERT_TRUE(Put(backend, "key-a", Payload(4096, 1)));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  ASSERT_TRUE(Put(backend, "key-b", Payload(4096, 2)));
  EXPECT_GE(backend->ColdestIdle(), std::chrono::milliseconds(100));
  EXPECT_EQ(backend->Touch({"key-a", "key-b"}), 2u);
  EXPECT_LT(backend->ColdestIdle(), std::chrono::milliseconds(100));
}

// A segment goes as a whole: the coldest key says nothing of what goes next.
TEST_F(SsdBackendTest, WhereSegmentsGoAsAWholeNoKeyIsTheColdest) {
  SsdBackend* backend = Start();
  ASSERT_TRUE(backend->OwnsEvictionOrder());
  ASSERT_TRUE(Put(backend, "key-a", Payload(4096, 1)));
  EXPECT_FALSE(backend->ColdestIdle().has_value());
}

TEST_F(SsdBackendTest, GetOfAnUnknownKeyMisses) {
  SsdBackend* backend = Start();
  auto resolved = backend->BatchResolve({"never-written"}, false);
  ASSERT_EQ(resolved.size(), 1u);
  EXPECT_FALSE(resolved[0].found);
}

TEST_F(SsdBackendTest, CommitQueuesAnSsdAddEvent) {
  SsdBackend* backend = Start();
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));

  const auto events = backend->DrainPendingEvents();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].kind, KvEvent::Kind::ADD);
  EXPECT_EQ(events[0].key, "key-a");
  EXPECT_EQ(events[0].tier, TierType::SSD);

  EXPECT_TRUE(backend->DrainPendingEvents().empty());  // outbox cleared
}

TEST_F(SsdBackendTest, MultipleKeysRoundTripIndependently) {
  SsdBackend* backend = Start();
  const auto a = Payload(2048, 1);
  const auto b = Payload(4096, 64);

  ASSERT_TRUE(Put(backend, "key-a", a));
  ASSERT_TRUE(Put(backend, "key-b", b));
  EXPECT_EQ(backend->OwnedKeyCount(), 2u);

  std::vector<char> got_a, got_b;
  ASSERT_TRUE(Get(backend, "key-a", &got_a));
  ASSERT_TRUE(Get(backend, "key-b", &got_b));
  EXPECT_EQ(got_a, a);
  EXPECT_EQ(got_b, b);
}

// ---------------------------------------------------------------------------
//  The staging arena — what actually differs from DRAM
// ---------------------------------------------------------------------------

// A staging page is BORROWED for a write, not the key's home.  If Commit leaked
// it the backend would wedge after `staging_pages` puts, which is the bug this
// guards: with 2 pages, 10 sequential puts must all succeed.
TEST_F(SsdBackendTest, CommitReturnsTheStagingPageToTheArena) {
  SsdBackend* backend = Start(/*staging_pages=*/2);
  for (int i = 0; i < 10; ++i) {
    ASSERT_TRUE(Put(backend, "key-" + std::to_string(i), Payload(512, static_cast<char>(i))))
        << "put " << i << " failed — staging page leaked?";
  }
  EXPECT_EQ(backend->OwnedKeyCount(), 10u);
}

TEST_F(SsdBackendTest, HeldWriteOutlivesOrdinaryTtlAndCommitsEveryPage) {
  using namespace std::chrono_literals;
  auto* backend = Start(3, 500ms, 64ULL << 20, 1ms);
  const auto payload = Payload(kPageSize + 1, 'a');
  AllocateRequest held{"gpu", payload.size()};
  held.hold_until_commit = true;
  held.allow_file_ref = true;  // A held GPU write must still get addressable staging.
  const auto slots = backend->BatchAllocate({held, {"ordinary", 32}});
  ASSERT_EQ(slots[0].outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_EQ(slots[0].pages.size(), 2u);
  EXPECT_EQ(slots[0].pending_ttl_ms, 0u);
  ASSERT_EQ(slots[1].outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_EQ(slots[1].pending_ttl_ms, 1u);
  std::this_thread::sleep_for(3ms);
  backend->RunReaperOnceForTest();
  EXPECT_EQ(PagesInUse(), 2u);
  EXPECT_FALSE(backend->BeginOwnerPull(slots[1].slot_id));
  const auto page = slots[0].pages.front();
  const auto buffer = backend->BufferRef(page.buffer_index);
  ASSERT_TRUE(buffer.HasHostPtr());
  std::memcpy(static_cast<char*>(buffer.host_ptr) + page.page_index * kPageSize, payload.data(),
              payload.size());
  const auto results =
      backend->BatchCommit({{slots[0].slot_id, "gpu"}, {slots[1].slot_id, "ordinary"}});
  EXPECT_TRUE(results[0].success);
  EXPECT_EQ(results[0].bytes_committed, payload.size());
  EXPECT_FALSE(results[1].success);
  EXPECT_EQ(PagesInUse(), 0u);
  std::vector<char> read;
  ASSERT_TRUE(Get(backend, "gpu", &read));
  EXPECT_EQ(read, payload);
}

TEST_F(SsdBackendTest, OwnerPullOnlyReleasesOnConfirmedCompletion) {
  auto* backend = Start(1);
  AllocateRequest request{"pull", 128};
  const auto allocation = backend->BatchAllocate({request}).front();
  ASSERT_EQ(allocation.outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_GT(allocation.pending_ttl_ms, 0u);
  const auto id = allocation.slot_id;
  ASSERT_TRUE(backend->BeginOwnerPull(id));
  EXPECT_FALSE(backend->BeginOwnerPull(id));
  EXPECT_FALSE(backend->BatchAbort({id}).front());
  EXPECT_FALSE(backend->BatchCommit({{id, "pull"}}).front().success);
  EXPECT_EQ(PagesInUse(), 1u);
  EXPECT_FALSE(backend->FinishOwnerPull(id, "pull", false).success);
  EXPECT_EQ(PagesInUse(), 0u);
  EXPECT_FALSE(backend->FinishOwnerPull(id, "pull", true).success);
  EXPECT_FALSE(backend->Contains("pull"));
  EXPECT_TRUE(backend->DrainPendingEvents().empty());
}

TEST_F(SsdBackendTest, ClearInvalidatesHeldWritesWithoutRecyclingTheirSpans) {
  auto* backend = Start(2);
  const auto slots = backend->BatchAllocate({{"direct", 64, -1, false, true}, {"pull", 64}});
  ASSERT_EQ(slots[0].outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_EQ(slots[1].outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_TRUE(backend->BeginOwnerPull(slots[1].slot_id));
  backend->ClearLocal();
  backend->ClearFullSyncAcked();
  backend->RunReaperOnceForTest();
  EXPECT_EQ(PagesInUse(), 2u);
  EXPECT_EQ(backend->BatchAllocate({{"new", 64}}).front().outcome, AllocateOutcome::kFailedNoSpace);
  EXPECT_FALSE(backend->BeginOwnerPull(slots[0].slot_id));
  EXPECT_FALSE(backend->BatchCommit({{slots[0].slot_id, "direct"}}).front().success);
  EXPECT_EQ(PagesInUse(), 1u);
  backend->Shutdown();
  EXPECT_EQ(registrar_.deregistrations, 0);
  EXPECT_FALSE(backend->FinishOwnerPull(slots[1].slot_id, "pull", true).success);
  EXPECT_EQ(PagesInUse(), 0u);
  EXPECT_EQ(backend->OwnedKeyCount(), 0u);
  EXPECT_TRUE(backend->DrainPendingEvents().empty());
  backend->Shutdown();
  EXPECT_EQ(registrar_.deregistrations, 1);
}

TEST_F(SsdBackendTest, AbortReturnsTheStagingPage) {
  SsdBackend* backend = Start(/*staging_pages=*/1);

  auto first = backend->BatchAllocate({AllocateRequest{"key-a", 1024}});
  ASSERT_EQ(first[0].outcome, AllocateOutcome::kSuccessAllocated);

  auto blocked = backend->BatchAllocate({AllocateRequest{"key-b", 1024}});
  EXPECT_EQ(blocked[0].outcome, AllocateOutcome::kFailedNoSpace);

  ASSERT_TRUE(backend->BatchAbort({first[0].slot_id})[0]);

  auto after = backend->BatchAllocate({AllocateRequest{"key-b", 1024}});
  EXPECT_EQ(after[0].outcome, AllocateOutcome::kSuccessAllocated);
}

TEST_F(SsdBackendTest, APutRefusedForAFullArenaIsCounted) {
  SsdBackend* backend = Start(/*staging_pages=*/1);
  auto held = backend->BatchAllocate({AllocateRequest{"key-a", 1024}});
  ASSERT_EQ(held[0].outcome, AllocateOutcome::kSuccessAllocated);

  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"key-b", 1024}})[0].outcome,
              AllocateOutcome::kFailedNoSpace);
  }
  auto events = Samples(*backend, MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL);
  EXPECT_EQ(events["staging_put_full_reject"], 3u);
  EXPECT_EQ(events["staging_slot_full_reject"], 0u);
}

TEST_F(SsdBackendTest, AbortIsIdempotent) {
  SsdBackend* backend = Start();
  auto allocated = backend->BatchAllocate({AllocateRequest{"key-a", 1024}});
  ASSERT_TRUE(backend->BatchAbort({allocated[0].slot_id})[0]);
  EXPECT_TRUE(backend->BatchAbort({allocated[0].slot_id})[0]);  // already gone
  EXPECT_TRUE(backend->BatchAbort({99999})[0]);                 // never existed
}

TEST_F(SsdBackendTest, CommitOfAnAbortedSlotFails) {
  SsdBackend* backend = Start();
  auto allocated = backend->BatchAllocate({AllocateRequest{"key-a", 1024}});
  ASSERT_TRUE(backend->BatchAbort({allocated[0].slot_id})[0]);

  auto committed = backend->BatchCommit({CommitRequest{allocated[0].slot_id, "key-a"}});
  EXPECT_FALSE(committed[0].success);
}

TEST_F(SsdBackendTest, AbortReturnsEveryPageOfAMultiPageSpan) {
  SsdBackend* backend = Start(/*staging_pages=*/3);
  auto allocated = backend->BatchAllocate({AllocateRequest{"large", 2 * kPageSize}});
  ASSERT_EQ(allocated[0].outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_EQ(allocated[0].pages.size(), 2u);

  EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"also-large", 2 * kPageSize}})[0].outcome,
            AllocateOutcome::kFailedNoSpace);
  ASSERT_TRUE(backend->BatchAbort({allocated[0].slot_id})[0]);

  auto all_pages = backend->BatchAllocate({AllocateRequest{"largest", 3 * kPageSize}});
  ASSERT_EQ(all_pages[0].outcome, AllocateOutcome::kSuccessAllocated);
  EXPECT_EQ(all_pages[0].pages.size(), 3u);
}

// An object larger than the entire arena is a permanent shape failure, not
// transient pressure that another allocation retry could solve.
TEST_F(SsdBackendTest, RejectsAKeyLargerThanTheStagingArena) {
  SsdBackend* backend = Start(/*staging_pages=*/2);
  auto allocated = backend->BatchAllocate({AllocateRequest{"too-big", 2 * kPageSize + 1}});
  ASSERT_EQ(allocated.size(), 1u);
  EXPECT_EQ(allocated[0].outcome, AllocateOutcome::kFailed);
}

TEST_F(SsdBackendTest, RejectsAKeyLargerThanSsdEvenWhenItFitsStaging) {
  SsdBackend* backend =
      Start(/*staging_pages=*/4, std::chrono::milliseconds{500}, /*ssd_capacity=*/2 * kPageSize);
  auto allocated = backend->BatchAllocate({AllocateRequest{"too-big", 2 * kPageSize + 1}});
  ASSERT_EQ(allocated.size(), 1u);
  EXPECT_EQ(allocated[0].outcome, AllocateOutcome::kFailed);
  EXPECT_EQ(backend->Capacity().max_allocatable_bytes, 2 * kPageSize);
}

// Eviction makes free bytes but not a larger staging arena, so the arena is part
// of the hard limit.  segmented_log has no free ranges.  There the limit is the
// same as max_allocatable_bytes, so the router has no reason to send a value
// that does not fit now.
TEST_F(SsdBackendTest, TheObjectLimitIsTheStagingArenaOnBothLayouts) {
  for (const auto layout : {UMBPSsdLayoutMode::SegmentedLog, UMBPSsdLayoutMode::OffsetAllocator}) {
    SsdBackend::Config cfg;
    cfg.page_size = kPageSize;
    cfg.staging_pages = 2;
    cfg.ssd.enabled = true;
    cfg.ssd.ssd.enabled = true;
    cfg.ssd.ssd.storage_dir = dir_.string();
    cfg.ssd.ssd.capacity_bytes = 64 * kPageSize;
    cfg.ssd.ssd.layout_mode = layout;
    cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
    cfg.ssd.ssd.direct_io = false;
    SsdBackend backend(std::move(cfg));
    ASSERT_TRUE(backend.Init(&registrar_));
    const TierCapacity cap = backend.Capacity();
    EXPECT_GT(cap.available_bytes, 2 * kPageSize);
    EXPECT_EQ(cap.object_limit_bytes, 2 * kPageSize);
    EXPECT_EQ(cap.max_allocatable_bytes, 2 * kPageSize);
    backend.Shutdown();
  }
}

TEST_F(SsdBackendTest, RejectsAnOverflowingStagingArenaConfiguration) {
  SsdBackend::Config cfg;
  cfg.page_size = std::numeric_limits<uint64_t>::max();
  cfg.staging_pages = 2;
  EXPECT_THROW((void)SsdBackend(std::move(cfg)), std::invalid_argument);
}

TEST_F(SsdBackendTest, DedupsAKeyAlreadyOnTheTier) {
  SsdBackend* backend = Start();
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));

  auto again = backend->BatchAllocate({AllocateRequest{"key-a", 1024}});
  EXPECT_EQ(again[0].outcome, AllocateOutcome::kSuccessAlreadyExists);
}

// The read lease is what keeps staged bytes alive while a reader consumes them;
// the reaper is what stops that from being a leak.
TEST_F(SsdBackendTest, ReaperReclaimsStagingPagesFromExpiredReadLeases) {
  SsdBackend* backend = Start(/*staging_pages=*/1, /*read_lease_ttl=*/std::chrono::milliseconds{1});
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));

  auto resolved = backend->BatchResolve({"key-a"}, false);
  ASSERT_TRUE(resolved[0].found);

  EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"key-b", 512}})[0].outcome,
            AllocateOutcome::kFailedNoSpace);

  std::this_thread::sleep_for(std::chrono::milliseconds{10});
  backend->RunReaperOnceForTest();

  EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"key-b", 512}})[0].outcome,
            AllocateOutcome::kSuccessAllocated);
}

// A second reader of an already-staged key reuses the page rather than issuing
// a redundant SSD read — and, with one page configured, could not get a second
// page even if it tried.
TEST_F(SsdBackendTest, ConcurrentResolvesShareOneStagedPage) {
  SsdBackend* backend = Start(/*staging_pages=*/1);
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 9)));

  auto first = backend->BatchResolve({"key-a"}, false);
  ASSERT_TRUE(first[0].found);
  auto second = backend->BatchResolve({"key-a"}, false);
  ASSERT_TRUE(second[0].found);

  EXPECT_EQ(first[0].pages[0].page_index, second[0].pages[0].page_index);
  EXPECT_EQ(first[0].size, second[0].size);
}

TEST_F(SsdBackendTest, DuplicateKeysInOneBatchShareOneMultiPageSpan) {
  SsdBackend* backend = Start(/*staging_pages=*/3);
  ASSERT_TRUE(Put(backend, "large", Payload(2 * kPageSize + 1, 9)));

  auto resolved = backend->BatchResolve({"large", "large"}, false);
  ASSERT_EQ(resolved.size(), 2u);
  ASSERT_TRUE(resolved[0].found);
  ASSERT_TRUE(resolved[1].found);
  ASSERT_EQ(resolved[0].pages.size(), 3u);
  EXPECT_EQ(resolved[0].pages, resolved[1].pages);
  EXPECT_EQ(resolved[0].size, resolved[1].size);
}

TEST_F(SsdBackendTest, ResolveReportsBusyWhenStagingIsExhausted) {
  SsdBackend* backend = Start(/*staging_pages=*/1);
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));
  ASSERT_TRUE(Put(backend, "key-b", Payload(1024, 2)));

  auto a = backend->BatchResolve({"key-a"}, false);
  ASSERT_TRUE(a[0].found);  // takes the only page and holds it under a lease

  auto b = backend->BatchResolve({"key-b"}, false);
  EXPECT_FALSE(b[0].found);
  EXPECT_EQ(b[0].outcome, ResolveOutcome::kBusy);
}

TEST_F(SsdBackendTest, BusyBatchRollsBackEveryNewReservation) {
  SsdBackend* backend = Start(/*staging_pages=*/4);
  ASSERT_TRUE(Put(backend, "blocker", Payload(1024, 1)));
  ASSERT_TRUE(Put(backend, "large-a", Payload(2 * kPageSize, 2)));
  ASSERT_TRUE(Put(backend, "large-b", Payload(2 * kPageSize, 3)));
  ASSERT_TRUE(backend->BatchResolve({"blocker"}, false)[0].found);  // one page remains leased

  auto resolved = backend->BatchResolve({"large-a", "absent", "large-b"}, false);
  ASSERT_EQ(resolved.size(), 3u);
  EXPECT_EQ(resolved[0].outcome, ResolveOutcome::kBusy);
  EXPECT_EQ(resolved[1].outcome, ResolveOutcome::kMissing);
  EXPECT_EQ(resolved[2].outcome, ResolveOutcome::kBusy);

  // The first two-page reservation was returned when the second could not fit.
  EXPECT_EQ(PagesInUse(), 1u);
}

TEST_F(SsdBackendTest, BatchLargerThanArenaFailsWithoutRetryLoop) {
  SsdBackend* backend = Start(/*staging_pages=*/3);
  ASSERT_TRUE(Put(backend, "large-a", Payload(2 * kPageSize, 2)));
  ASSERT_TRUE(Put(backend, "large-b", Payload(2 * kPageSize, 3)));

  auto resolved = backend->BatchResolve({"large-a", "large-b"}, false);
  ASSERT_EQ(resolved.size(), 2u);
  EXPECT_EQ(resolved[0].outcome, ResolveOutcome::kFailed);
  EXPECT_EQ(resolved[1].outcome, ResolveOutcome::kFailed);
}

// A local reader copies what it gets, so its batch is staged up to half the
// arena and the rest comes back kBusy for its next call.
TEST_F(SsdBackendTest, ALocalBatchOverHalfTheArenaIsStagedInParts) {
  SsdBackend* backend = Start(/*staging_pages=*/3);
  ASSERT_TRUE(Put(backend, "large-a", Payload(2 * kPageSize, 2)));
  ASSERT_TRUE(Put(backend, "large-b", Payload(2 * kPageSize, 3)));

  auto first = backend->BatchResolve({"large-a", "large-b"}, false, false, ResolveReader::kLocal);
  ASSERT_EQ(first.size(), 2u);
  EXPECT_TRUE(first[0].found);  // the first key may pass the half, so calls progress
  EXPECT_NE(first[0].hold, nullptr);
  EXPECT_EQ(first[1].outcome, ResolveOutcome::kBusy);

  first.clear();  // copied
  EXPECT_TRUE(backend->BatchResolve({"large-b"}, false, false, ResolveReader::kLocal)[0].found);
}

TEST_F(SsdBackendTest, LocalStagingLivesAsLongAsItsHolds) {
  SsdBackend* backend = Start(/*staging_pages=*/1, /*read_lease_ttl=*/std::chrono::milliseconds{1});
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));
  auto first = backend->BatchResolve({"key-a"}, false, false, ResolveReader::kLocal);
  auto second = backend->BatchResolve({"key-a"}, false, false, ResolveReader::kLocal);
  ASSERT_TRUE(first[0].found);
  ASSERT_EQ(first[0].pages, second[0].pages);  // one staged read, shared

  std::this_thread::sleep_for(std::chrono::milliseconds{10});
  backend->RunReaperOnceForTest();
  first.clear();
  EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"key-b", 512}})[0].outcome,
            AllocateOutcome::kFailedNoSpace)
      << "freed under a local reader";

  second.clear();
  EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"key-b", 512}})[0].outcome,
            AllocateOutcome::kSuccessAllocated);
  double peak = 0;
  for (const auto& m : backend->SampleMetrics()) {
    if (std::string(m.name) == MORI_UMBP_METRIC_BACKEND_MEDIUM_STATE &&
        m.labels.at(0).second == "staging_pages_peak") {
      peak = m.value;
    }
  }
  EXPECT_EQ(peak, 1.0);
}

// A remote reader cannot say when it is done: its lease outlives a local hold.
TEST_F(SsdBackendTest, ARemoteLeaseOutlivesALocalHold) {
  SsdBackend* backend =
      Start(/*staging_pages=*/1, /*read_lease_ttl=*/std::chrono::milliseconds{300});
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));
  ASSERT_TRUE(backend->BatchResolve({"key-a"}, false)[0].found);
  ASSERT_TRUE(backend->BatchResolve({"key-a"}, false, false, ResolveReader::kLocal)[0].found);
  EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"key-b", 512}})[0].outcome,
            AllocateOutcome::kFailedNoSpace)
      << "freed under a remote reader";

  std::this_thread::sleep_for(std::chrono::milliseconds{350});
  EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"key-b", 512}})[0].outcome,
            AllocateOutcome::kSuccessAllocated);
}

// The #749 window on SSD: a remote reader's lease lapses and its staging page
// is handed to another key.  The key is still on the drive, so only the lease
// can answer whether the page the reader copied from still held it.
TEST_F(SsdBackendTest, StillHoldsTracksTheStagingLeaseNotTheDrive) {
  SsdBackend* backend = Start(/*staging_pages=*/1, /*read_lease_ttl=*/std::chrono::milliseconds{1});
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));
  ASSERT_TRUE(Put(backend, "key-b", Payload(1024, 2)));

  const auto first = backend->BatchResolve({"key-a"}, false);
  ASSERT_TRUE(first[0].found);
  const uint64_t gen = first[0].generation;
  ASSERT_NE(gen, 0u) << "SSD must stamp its staged copies";
  EXPECT_EQ(backend->BatchResolve({"key-a"}, false)[0].generation, gen)
      << "a shared lease is one copy";
  EXPECT_EQ(backend->BatchStillHolds({"key-a"}, {gen}), std::vector<bool>{true});

  std::this_thread::sleep_for(std::chrono::milliseconds{10});
  backend->RunReaperOnceForTest();
  EXPECT_EQ(backend->BatchStillHolds({"key-a"}, {gen}), std::vector<bool>{false});

  // The only page now holds key-b: the bytes a stale key-a reader would get.
  const auto other = backend->BatchResolve({"key-b"}, false);
  ASSERT_TRUE(other[0].found);
  EXPECT_EQ(other[0].pages[0].page_index, first[0].pages[0].page_index);
  EXPECT_NE(other[0].generation, gen);

  std::this_thread::sleep_for(std::chrono::milliseconds{10});
  backend->RunReaperOnceForTest();
  const auto again = backend->BatchResolve({"key-a"}, false);
  ASSERT_TRUE(again[0].found);
  EXPECT_NE(again[0].generation, gen) << "a re-stage is a new copy";
  EXPECT_EQ(backend->BatchStillHolds({"key-a", "key-a"}, {gen, again[0].generation}),
            (std::vector<bool>{false, true}));

  backend->ClearLocal();
  EXPECT_EQ(backend->BatchStillHolds({"key-a"}, {again[0].generation}), std::vector<bool>{false});
}

// A completion report makes the staging span reusable before lease expiry.
TEST_F(SsdBackendTest, ARemoteReaderThatReportsBackFreesItsStagingAtOnce) {
  SsdBackend* backend = Start(/*staging_pages=*/1, /*read_lease_ttl=*/std::chrono::seconds{60});
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));
  ASSERT_TRUE(Put(backend, "key-b", Payload(1024, 2)));

  const auto first = backend->BatchResolve({"key-a"}, false);
  ASSERT_TRUE(first[0].found);
  const uint64_t gen = first[0].generation;
  EXPECT_EQ(backend->BatchResolve({"key-b"}, false)[0].outcome, ResolveOutcome::kBusy)
      << "the only staging page is leased to key-a's reader";

  EXPECT_EQ(backend->BatchFinishReads({"key-a"}, {gen}), std::vector<bool>{true})
      << "the copy was still in place when the reader finished";

  // No reaper sweep and no wait: the span search that finds no room takes it.
  const auto other = backend->BatchResolve({"key-b"}, false);
  ASSERT_TRUE(other[0].found);
  EXPECT_EQ(other[0].pages[0].page_index, first[0].pages[0].page_index);
  EXPECT_EQ(backend->BatchStillHolds({"key-a"}, {gen}), std::vector<bool>{false});
}

// A lease is shared by every remote reader of the key, and a key asked twice
// in one batch is two answers.  The span goes back only when all are done.
TEST_F(SsdBackendTest, ASharedStagingLeaseWaitsForItsLastRemoteReader) {
  SsdBackend* backend = Start(/*staging_pages=*/1, /*read_lease_ttl=*/std::chrono::seconds{60});
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));
  ASSERT_TRUE(Put(backend, "key-b", Payload(1024, 2)));

  const auto twice = backend->BatchResolve({"key-a", "key-a"}, false);
  ASSERT_TRUE(twice[0].found);
  ASSERT_TRUE(twice[1].found);
  const uint64_t gen = twice[0].generation;
  ASSERT_EQ(twice[1].generation, gen);
  ASSERT_EQ(backend->BatchResolve({"key-a"}, false)[0].generation, gen) << "a second reader";

  EXPECT_EQ(backend->BatchFinishReads({"key-a", "key-a"}, {gen, gen}),
            (std::vector<bool>{true, true}));
  EXPECT_EQ(backend->BatchResolve({"key-b"}, false)[0].outcome, ResolveOutcome::kBusy)
      << "freed under the second reader";

  EXPECT_EQ(backend->BatchFinishReads({"key-a"}, {gen}), std::vector<bool>{true});
  EXPECT_TRUE(backend->BatchResolve({"key-b"}, false)[0].found);
}

// A report that names another copy ends nothing, and one that arrives when no
// remote reader is counted leaves the count at zero for the next reader.
TEST_F(SsdBackendTest, AStrayFinishDoesNotEndAnotherReadersLease) {
  SsdBackend* backend = Start(/*staging_pages=*/1, /*read_lease_ttl=*/std::chrono::seconds{60});
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));
  ASSERT_TRUE(Put(backend, "key-b", Payload(1024, 2)));

  const uint64_t gen = backend->BatchResolve({"key-a"}, false)[0].generation;
  ASSERT_NE(gen, 0u);
  EXPECT_EQ(backend->BatchFinishReads({"key-a", "key-b"}, {gen + 1, gen}),
            (std::vector<bool>{false, false}))
      << "not this copy; no lease at all";
  EXPECT_EQ(backend->BatchResolve({"key-b"}, false)[0].outcome, ResolveOutcome::kBusy)
      << "a finish for another generation ended this lease";

  {
    // A local hold keeps the span staged whatever the timer says, so the lease
    // below stays the same copy while its remote readers come and go.
    const auto local = backend->BatchResolve({"key-a"}, false, false, ResolveReader::kLocal);
    ASSERT_TRUE(local[0].found);
    EXPECT_EQ(backend->BatchFinishReads({"key-a"}, {gen}), std::vector<bool>{true});
    EXPECT_EQ(backend->BatchFinishReads({"key-a"}, {gen}), std::vector<bool>{true})
        << "still the same copy, with no remote reader left to count out";
    ASSERT_EQ(backend->BatchResolve({"key-a"}, false)[0].generation, gen) << "a new remote reader";
  }
  EXPECT_EQ(backend->BatchResolve({"key-b"}, false)[0].outcome, ResolveOutcome::kBusy)
      << "the extra finish counted the new reader out in advance";
  EXPECT_EQ(backend->BatchFinishReads({"key-a"}, {gen}), std::vector<bool>{true});
  EXPECT_TRUE(backend->BatchResolve({"key-b"}, false)[0].found);
}

// A local reader holds its bytes by refcount (#762); a remote reader's report
// ends the timer, not that hold.
TEST_F(SsdBackendTest, ALocalHoldOutlivesTheRemoteReadersReport) {
  SsdBackend* backend = Start(/*staging_pages=*/1, /*read_lease_ttl=*/std::chrono::seconds{60});
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));
  ASSERT_TRUE(Put(backend, "key-b", Payload(1024, 2)));

  const auto remote = backend->BatchResolve({"key-a"}, false);
  ASSERT_TRUE(remote[0].found);
  {
    const auto local = backend->BatchResolve({"key-a"}, false, false, ResolveReader::kLocal);
    ASSERT_TRUE(local[0].found);
    EXPECT_EQ(backend->BatchFinishReads({"key-a"}, {remote[0].generation}),
              std::vector<bool>{true});
    EXPECT_EQ(backend->BatchResolve({"key-b"}, false)[0].outcome, ResolveOutcome::kBusy)
        << "freed under a local reader";
  }
  EXPECT_TRUE(backend->BatchResolve({"key-b"}, false)[0].found);
}

// ---------------------------------------------------------------------------
//  Eviction and Clear
// ---------------------------------------------------------------------------

TEST_F(SsdBackendTest, EvictFreesTheKeyAndReportsItsBytes) {
  SsdBackend* backend = Start();
  const auto payload = Payload(2048, 3);
  ASSERT_TRUE(Put(backend, "key-a", payload));
  backend->DrainPendingEvents();  // discard the ADD

  auto evicted = backend->Evict({"key-a"});
  ASSERT_EQ(evicted.size(), 1u);
  EXPECT_EQ(evicted[0].key, "key-a");
  EXPECT_EQ(evicted[0].bytes_freed, payload.size());

  EXPECT_FALSE(backend->BatchResolve({"key-a"}, false)[0].found);

  const auto events = backend->DrainPendingEvents();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].kind, KvEvent::Kind::REMOVE);
  EXPECT_EQ(events[0].tier, TierType::SSD);
}

TEST_F(SsdBackendTest, EvictOfAnUnknownKeyFreesNothing) {
  SsdBackend* backend = Start();
  auto evicted = backend->Evict({"nope"});
  ASSERT_EQ(evicted.size(), 1u);
  EXPECT_EQ(evicted[0].bytes_freed, 0u);
}

// A staged read holds the bytes live; master retries on a later round.
TEST_F(SsdBackendTest, EvictSkipsAKeyWithALiveReadLease) {
  SsdBackend* backend = Start();
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));
  ASSERT_TRUE(backend->BatchResolve({"key-a"}, false)[0].found);

  auto evicted = backend->Evict({"key-a"});
  EXPECT_EQ(evicted[0].bytes_freed, 0u);
  EXPECT_TRUE(backend->BatchResolve({"key-a"}, false)[0].found);  // still there
}

TEST_F(SsdBackendTest, EvictResultsAreOnePerKeyInRequestOrder) {
  SsdBackend* backend = Start();
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));

  auto evicted = backend->Evict({"missing-1", "key-a", "missing-2"});
  ASSERT_EQ(evicted.size(), 3u);
  EXPECT_EQ(evicted[0].key, "missing-1");
  EXPECT_EQ(evicted[1].key, "key-a");
  EXPECT_EQ(evicted[2].key, "missing-2");
  EXPECT_EQ(evicted[1].bytes_freed, 1024u);
}

// ---- Local eviction: the backend offers order; the pool decides ----

TEST_F(SsdBackendTest, CandidatesAreColdestFirstAndSkipALeasedKey) {
  SsdBackend* backend = Start();
  ASSERT_TRUE(Put(backend, "a", Payload(1024, 1)));
  ASSERT_TRUE(Put(backend, "b", Payload(2048, 2)));
  ASSERT_TRUE(Put(backend, "c", Payload(1024, 3)));

  // The file tier frees disk a segment at a time, so it owns the order and an
  // offer carries the key's share of its segment on disk: here, all live, the
  // padded record (a 4 KiB prefix plus the value padded to 4 KiB).
  EXPECT_TRUE(backend->OwnsEvictionOrder());
  constexpr uint64_t kRecord = 8 * 1024;
  auto offers = backend->EvictionCandidates(10);
  ASSERT_EQ(offers.size(), 3u);
  EXPECT_EQ(offers[0], (EvictionOffer{"a", kRecord}));
  EXPECT_EQ(offers[1], (EvictionOffer{"b", kRecord}));
  EXPECT_EQ(offers[2], (EvictionOffer{"c", kRecord}));

  // A staged read's lease makes "b" unevictable, so it is not offered.
  ASSERT_TRUE(backend->BatchResolve({"b"}, false)[0].found);
  offers = backend->EvictionCandidates(10);
  for (const auto& offer : offers) EXPECT_NE(offer.key, "b");
  EXPECT_EQ(offers.size(), 2u);
}

// A client loads what its lookup found seconds later; evicting it in between fails the load.
TEST_F(SsdBackendTest, PoolLookupRenewsTheKeysEvictionOrder) {
  SsdBackend* ssd = Start();
  ASSERT_TRUE(Put(ssd, "a", Payload(1024, 1)));
  ASSERT_TRUE(Put(ssd, "b", Payload(1024, 2)));
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("ssd", std::move(backend_)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  ASSERT_TRUE(pool.Lookup({"a"})[0]);
  const auto offers = ssd->EvictionCandidates(10);
  ASSERT_EQ(offers.size(), 2u);
  EXPECT_EQ(offers[0].key, "b");
}

// A read served from a staging copy is a use of the key.  "a" is read from the
// drive, then "b", then "a" again from its staging copy.  So "a" is the newest
// and "c" the oldest.  Before, the staging read did not refresh "a", and "a"
// was the next victim after "c".
TEST_F(SsdBackendTest, AReadFromStagingRenewsTheKeysEvictionOrder) {
  SsdBackend* ssd = Start(/*staging_pages=*/8, /*read_lease_ttl=*/std::chrono::milliseconds{100});
  ASSERT_TRUE(Put(ssd, "a", Payload(1024, 1)));
  ASSERT_TRUE(Put(ssd, "b", Payload(1024, 2)));
  ASSERT_TRUE(Put(ssd, "c", Payload(1024, 3)));

  ASSERT_TRUE(ssd->BatchResolve({"a"}, false)[0].found);
  ASSERT_TRUE(ssd->BatchResolve({"b"}, false)[0].found);
  ASSERT_TRUE(ssd->BatchResolve({"a"}, false)[0].found);  // from staging

  // The leases end, so every key can be offered again.
  std::this_thread::sleep_for(std::chrono::milliseconds{200});
  ssd->RunReaperOnceForTest();
  const auto offers = ssd->EvictionCandidates(10);
  ASSERT_EQ(offers.size(), 3u);
  EXPECT_EQ(offers[0].key, "c");
  EXPECT_EQ(offers[1].key, "b");
  EXPECT_EQ(offers[2].key, "a");
}

// Hands out a file ref with a handle, as GdsEngine does, without a GPU.
class FakeGdsRegistrar final : public MemoryRegistrar {
 public:
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return TransferRef::HostBytes(base, size, loc, device);
  }
  void Deregister(const TransferRef&) override {}
  TransferRef RegisterFile(int fd, uint64_t offset, uint64_t size) override {
    return TransferRef::File(fd, offset, size, &handle_);
  }

 private:
  int handle_ = 0;
};

// The offset_allocator layout evicts by this backend's LRU and gives a freed
// range to the next record.  So a GDS read must refresh the LRU like any read,
// and the reader must hold the record until its DMA returns: a late read must
// not see the bytes of a key written after the grace.
TEST_F(SsdBackendTest, AGdsReadRenewsTheOrderAndHoldsTheRecord) {
  struct GdsEnvGuard {
    GdsEnvGuard() { ::setenv("UMBP_ENABLE_GDS", "1", /*overwrite=*/1); }
    ~GdsEnvGuard() { ::unsetenv("UMBP_ENABLE_GDS"); }
  } gds_env_guard;
  constexpr uint64_t kRecord = 8 * 1024;  // a 4 KiB value's record
  FakeGdsRegistrar registrar;
  SsdBackend::Config cfg;
  cfg.page_size = kPageSize;
  cfg.staging_pages = 8;
  cfg.read_lease_ttl = std::chrono::milliseconds{1};  // the grace of a freed range
  cfg.ssd.enabled = true;
  cfg.ssd.ssd.enabled = true;
  cfg.ssd.ssd.storage_dir = dir_.string();
  cfg.ssd.ssd.capacity_bytes = 3 * kRecord;
  cfg.ssd.ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
  cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
  cfg.ssd.ssd.direct_io = true;
  SsdBackend ssd(std::move(cfg));
  ASSERT_TRUE(ssd.Init(&registrar));
  ASSERT_TRUE(Put(&ssd, "a", Payload(4096, 1)));
  ASSERT_TRUE(Put(&ssd, "b", Payload(4096, 2)));
  ASSERT_TRUE(Put(&ssd, "c", Payload(4096, 3)));

  auto resolved = ssd.BatchResolve({"a"}, /*include_descs=*/false, /*allow_file_refs=*/true,
                                   ResolveReader::kLocal);
  ASSERT_EQ(resolved.size(), 1u);
  ASSERT_TRUE(resolved[0].found);
  if (!resolved[0].file_ref.IsFile()) GTEST_SKIP() << "no O_DIRECT in TMPDIR, so no GDS branch";
  EXPECT_NE(resolved[0].hold, nullptr);

  const auto offers = ssd.EvictionCandidates(10);
  ASSERT_EQ(offers.size(), 3u);
  EXPECT_EQ(offers[0].key, "b");
  EXPECT_EQ(offers[2].key, "a") << "the GDS read did not refresh the LRU";

  // The read is late: "a" goes and the grace ends, but the range stays "a"'s.
  ASSERT_EQ(ssd.Evict({"a"}).size(), 1u);
  std::this_thread::sleep_for(std::chrono::milliseconds{20});
  EXPECT_FALSE(Put(&ssd, "d", Payload(4096, 4))) << "a held range went to another key";
  resolved.clear();  // the DMA returns
  ssd.Capacity();    // the tier unpins the range, which then waits out the grace
  std::this_thread::sleep_for(std::chrono::milliseconds{20});
  EXPECT_TRUE(Put(&ssd, "d", Payload(4096, 4)));
  ssd.Shutdown();
}

TEST_F(SsdBackendTest, PoolLookupLeavesTheOrderAloneWithTheLeaseOff) {
  SsdBackend* ssd = Start();
  ASSERT_TRUE(Put(ssd, "a", Payload(1024, 1)));
  ASSERT_TRUE(Put(ssd, "b", Payload(1024, 2)));
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("ssd", std::move(backend_)));
  setenv("UMBP_LOOKUP_LEASE_MS", "0", 1);
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  unsetenv("UMBP_LOOKUP_LEASE_MS");

  ASSERT_TRUE(pool.Lookup({"a"})[0]);
  const auto offers = ssd->EvictionCandidates(10);
  ASSERT_EQ(offers.size(), 2u);
  EXPECT_EQ(offers[0].key, "a");
}

TEST_F(SsdBackendTest, PoolLocalEvictionDrainsTheSsdMediumThroughEvict) {
  // SSD's watermark eviction now runs in the pool and reaches it via Evict().
  constexpr uint64_t kCapacity = 1024 * 1024;
  SsdBackend::Config cfg;
  cfg.page_size = kPageSize;
  cfg.staging_pages = 8;
  cfg.read_lease_ttl = std::chrono::milliseconds{500};
  cfg.ssd.enabled = true;
  cfg.ssd.ssd.enabled = true;
  cfg.ssd.ssd.storage_dir = dir_.string();
  cfg.ssd.ssd.capacity_bytes = kCapacity;
  cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
  auto owned = std::make_unique<SsdBackend>(std::move(cfg));
  ASSERT_TRUE(owned->Init(&registrar_));
  SsdBackend* ssd = owned.get();
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("ssd", std::move(owned)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  // Fill past the high watermark by measurement (record overhead varies).
  std::vector<std::string> keys;
  const auto used = [&] { return ssd->Capacity().total_bytes - ssd->Capacity().available_bytes; };
  while (used() < kCapacity * 9 / 10) {
    keys.push_back("k" + std::to_string(keys.size()));
    ASSERT_TRUE(Put(ssd, keys.back(), Payload(32 * 1024, static_cast<char>(keys.size()))))
        << "filled to " << used() << " of " << kCapacity;
  }
  ASSERT_GE(keys.size(), 8u);

  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(ssd), 0.9, 0.5));
  pool.RunLocalEvictionOnceForTest();

  EXPECT_LE(used(), kCapacity / 2) << "not drained to the low watermark";
  EXPECT_FALSE(ssd->Contains(keys.front())) << "the coldest key survived";
  EXPECT_TRUE(ssd->Contains(keys.back())) << "drained past the low watermark";
  EXPECT_GE(pool.LocalEvictionStats().keys, 1u);
}

// The parameter: with weighted pool rules, which limit a pass by the usage over
// the low watermark.  This tier is under it.
class SsdBackendReclaimTest : public SsdBackendTest, public ::testing::WithParamInterface<bool> {};
INSTANTIATE_TEST_SUITE_P(WeightedRules, SsdBackendReclaimTest, ::testing::Bool());

// An offset_allocator tier that no free range can serve reports a contiguous
// need, although half of it is free and it sits under its watermarks.  So the
// eviction pass a refused put wakes frees a hole at once.  Otherwise the tier
// would refuse every write of that size until the demotion retry budget is
// exhausted.  Capacity() reports the real use, and the largest free range as
// the largest value that the tier can place.
TEST_P(SsdBackendReclaimTest, PoolEvictsAFragmentedOffsetAllocatorTierUnderItsWatermark) {
  constexpr uint64_t kRecord = 8 * 1024;  // a 4 KiB value's record
  constexpr uint64_t kCapacity = 16 * kRecord;
  SsdBackend::Config cfg;
  cfg.page_size = kPageSize;
  cfg.staging_pages = 8;
  cfg.read_lease_ttl = std::chrono::milliseconds{500};
  cfg.ssd.enabled = true;
  cfg.ssd.ssd.enabled = true;
  cfg.ssd.ssd.storage_dir = dir_.string();
  cfg.ssd.ssd.capacity_bytes = kCapacity;
  cfg.ssd.ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
  cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
  cfg.ssd.ssd.direct_io = false;
  auto owned = std::make_unique<SsdBackend>(std::move(cfg));
  ASSERT_TRUE(owned->Init(&registrar_));
  SsdBackend* ssd = owned.get();
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("ssd", std::move(owned)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  if (GetParam()) {
    ASSERT_TRUE(pool.Rules().SetTableJson("p", R"({"rules": {"1": {"weight": 2}}})"));
    ASSERT_TRUE(pool.Rules().Weighted());
  }

  for (int i = 0; i < 16; ++i) {
    ASSERT_TRUE(Put(ssd, "k" + std::to_string(i), Payload(4096, static_cast<char>(i))));
  }
  for (int i = 1; i < 16; i += 2) ASSERT_EQ(ssd->Evict({"k" + std::to_string(i)}).size(), 1u);

  // Eight 8 KiB holes: a 12 KiB value (a 16 KiB record) fits none of them.
  const auto big = Payload(12 * 1024, 42);
  ASSERT_FALSE(Put(ssd, "big", big));
  const TierCapacity cap = ssd->Capacity();
  EXPECT_EQ(cap.available_bytes, 8 * kRecord);
  EXPECT_EQ(cap.max_allocatable_bytes, kRecord);
  EXPECT_EQ(cap.object_limit_bytes, std::min<uint64_t>(8 * kRecord, 8 * kPageSize));
  EXPECT_EQ(cap.contiguous_need_bytes, 2 * kRecord);
  // Only now: the pool's worker polls every 100 ms, and the tier is over its
  // high watermark while it fills.  So a worker pass during the setup would
  // evict keys it needs.  Whichever of that worker and this call takes the
  // pass, the state after it and the round count are the same.
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(ssd), 0.97, 0.9));
  pool.RunLocalEvictionOnceForTest();  // the pass the refused put wakes
  EXPECT_EQ(pool.LocalEvictionStats().rounds, 1u) << "a fragmented tier did not trigger eviction";
  EXPECT_EQ(ssd->Capacity().contiguous_need_bytes, 0u);
  ASSERT_TRUE(Put(ssd, "big", big));
  EXPECT_FALSE(ssd->Contains("k0")) << "the coldest key survived";
  EXPECT_TRUE(ssd->Contains("k14")) << "evicted past the hole it needed";
  std::vector<char> out;
  ASSERT_TRUE(Get(ssd, "big", &out));
  EXPECT_EQ(out, big);
}

// The same fragmented tier behind a master.  The router reads the heartbeat
// capacity, where max_allocatable_bytes is the largest free range.  No tier can
// place the value now, so the router sends it to the SSD tier with enough free
// bytes.  The owner refuses it, records the need, and one eviction pass makes a
// free range.  The retry reads the same heartbeat, because the next heartbeat
// comes later.  It gets the same route, and the owner stores the value.
TEST_F(SsdBackendTest, RouterSendsAValueToAFragmentedTierSoItsRetryFits) {
  constexpr uint64_t kRecord = 8 * 1024;  // a 4 KiB value's record
  constexpr uint64_t kCapacity = 16 * kRecord;
  SsdBackend::Config cfg;
  cfg.page_size = kPageSize;
  cfg.staging_pages = 8;
  cfg.read_lease_ttl = std::chrono::milliseconds{500};
  cfg.ssd.enabled = true;
  cfg.ssd.ssd.enabled = true;
  cfg.ssd.ssd.storage_dir = dir_.string();
  cfg.ssd.ssd.capacity_bytes = kCapacity;
  cfg.ssd.ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
  cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
  cfg.ssd.ssd.direct_io = false;
  auto owned = std::make_unique<SsdBackend>(std::move(cfg));
  ASSERT_TRUE(owned->Init(&registrar_));
  SsdBackend* ssd = owned.get();
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("ssd", std::move(owned)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  for (int i = 0; i < 16; ++i) {
    ASSERT_TRUE(Put(ssd, "k" + std::to_string(i), Payload(4096, static_cast<char>(i))));
  }
  for (int i = 1; i < 16; i += 2) ASSERT_EQ(ssd->Evict({"k" + std::to_string(i)}).size(), 1u);

  ClientRecord owner;
  owner.node_id = "owner";
  owner.node_address = owner.peer_address = "owner-addr";
  owner.status = ClientStatus::ALIVE;
  owner.tier_capacities[TierType::SSD] = ssd->Capacity();  // the heartbeat
  ASSERT_EQ(owner.tier_capacities[TierType::SSD].max_allocatable_bytes, kRecord);
  ConfigurableRoutePutStrategy router(ConfigurableRoutePutStrategy::SelectAlgo::kMostAvailable,
                                      ConfigurableRoutePutStrategy::NodeAffinity::kNone);
  const auto route = [&] {
    auto out = router.SelectBatch("client", {12 * 1024}, {false}, {owner}, {});
    return out.size() == 1 && out[0] && out[0]->node_id == "owner" && out[0]->tier == TierType::SSD;
  };

  // Eight 8 KiB holes: a 12 KiB value (a 16 KiB record) fits none of them.
  const auto big = Payload(12 * 1024, 42);
  ASSERT_TRUE(route()) << "the router did not send the value to the owner";
  ASSERT_FALSE(Put(ssd, "big", big));
  EXPECT_EQ(ssd->Capacity().contiguous_need_bytes, 2 * kRecord) << "no need recorded";
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(ssd), 0.97, 0.9));
  pool.RunLocalEvictionOnceForTest();  // the pass the refused put wakes
  EXPECT_EQ(pool.LocalEvictionStats().rounds, 1u);
  EXPECT_EQ(ssd->Capacity().contiguous_need_bytes, 0u);

  ASSERT_TRUE(route()) << "the retry got no route";
  ASSERT_TRUE(Put(ssd, "big", big));
  std::vector<char> out;
  ASSERT_TRUE(Get(ssd, "big", &out));
  EXPECT_EQ(out, big);
  EXPECT_FALSE(ssd->Contains("k0")) << "the coldest key survived";
  EXPECT_TRUE(ssd->Contains("k14")) << "evicted past the hole it needed";
}

// Under GDS a freed allocation waits for the end of the read lease before it
// can hold another record.  Those bytes are already on their way back.  So the
// pass that evicted them must not evict again for them on every poll of the
// lease.  And placement must not get them until they are back.
TEST_F(SsdBackendTest, PoolEvictsOnceWhileFreedAllocationsWaitOutTheReadLease) {
  struct GdsEnvGuard {  // Init then parks freed allocations for read_lease_ttl
    GdsEnvGuard() { ::setenv("UMBP_ENABLE_GDS", "1", /*overwrite=*/1); }
    ~GdsEnvGuard() { ::unsetenv("UMBP_ENABLE_GDS"); }
  } gds_env_guard;
  constexpr uint64_t kRecord = 8 * 1024;  // a 4 KiB value's record
  constexpr uint64_t kCapacity = 100 * kRecord;
  SsdBackend::Config cfg;
  cfg.page_size = kPageSize;
  cfg.staging_pages = 8;
  cfg.read_lease_ttl = std::chrono::seconds{60};
  cfg.ssd.enabled = true;
  cfg.ssd.ssd.enabled = true;
  cfg.ssd.ssd.storage_dir = dir_.string();
  cfg.ssd.ssd.capacity_bytes = kCapacity;
  cfg.ssd.ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
  cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
  cfg.ssd.ssd.direct_io = false;
  auto owned = std::make_unique<SsdBackend>(std::move(cfg));
  ASSERT_TRUE(owned->Init(&registrar_));
  SsdBackend* ssd = owned.get();
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("ssd", std::move(owned)));
  PeerPool pool(&registry, MakeSingleBackendPolicy());

  for (int i = 0; i < 95; ++i) {
    ASSERT_TRUE(Put(ssd, "k" + std::to_string(i), Payload(4096, static_cast<char>(i))));
  }
  ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(ssd), 0.9, 0.7));
  pool.RunLocalEvictionOnceForTest();
  const uint64_t evicted = pool.LocalEvictionStats().keys;
  ASSERT_GT(evicted, 0u);
  // Ten more passes inside the lease (the worker polls every 100 ms too).
  for (int pass = 0; pass < 10; ++pass) pool.RunLocalEvictionOnceForTest();
  EXPECT_EQ(pool.LocalEvictionStats().rounds, 1u) << "evicted again for bytes already freed";
  EXPECT_EQ(pool.LocalEvictionStats().keys, evicted);
  EXPECT_TRUE(ssd->Contains("k94"));

  // Freed but waiting bytes count as free.  But placement gets only what is
  // not allocated: the 5 records never written.
  const TierCapacity cap = ssd->Capacity();
  EXPECT_EQ(cap.total_bytes - cap.available_bytes, (95 - evicted) * kRecord);
  EXPECT_EQ(cap.max_allocatable_bytes, 5 * kRecord);
}

TEST_F(SsdBackendTest, ClearLocalDropsEverythingAndGatesAllocation) {
  SsdBackend* backend = Start();
  ASSERT_TRUE(Put(backend, "key-a", Payload(1024, 1)));

  backend->ClearLocal();
  EXPECT_TRUE(backend->IsClearFullSyncPending());
  EXPECT_EQ(backend->OwnedKeyCount(), 0u);

  // Gated: no new owned key may appear before master acks the empty full sync.
  EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"key-b", 512}})[0].outcome,
            AllocateOutcome::kFailed);

  backend->ClearFullSyncAcked();
  EXPECT_FALSE(backend->IsClearFullSyncPending());
  EXPECT_EQ(backend->BatchAllocate({AllocateRequest{"key-b", 512}})[0].outcome,
            AllocateOutcome::kSuccessAllocated);
}

TEST_F(SsdBackendTest, ShutdownDeregistersTheArena) {
  SsdBackend* backend = Start();
  backend->Shutdown();
  EXPECT_EQ(registrar_.deregistrations, 1);
  backend->Shutdown();  // idempotent
  EXPECT_EQ(registrar_.deregistrations, 1);
}

#ifdef UMBP_ENABLE_GDS
// End to end: with a GdsEngine in the transfer stack and an O_DIRECT-capable
// filesystem, Resolve publishes a FileRef (not a staging page) and the engine
// reads the segment range straight into GPU memory. Point TMPDIR at ext4/xfs
// (e.g. /mnt/gds); skips without a GPU or where the filesystem rejects O_DIRECT.
TEST(SsdBackendGds, ResolvePublishesFileRefAndReadsIntoDeviceMemory) {
  // GDS is opt-in at runtime (default off).  Enable it for this test only and
  // restore on every exit path (including GTEST_SKIP), so sibling staging tests
  // in this binary keep their default-off behaviour.
  struct GdsEnvGuard {
    GdsEnvGuard() { ::setenv("UMBP_ENABLE_GDS", "1", /*overwrite=*/1); }
    ~GdsEnvGuard() { ::unsetenv("UMBP_ENABLE_GDS"); }
  } gds_env_guard;

  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) GTEST_SKIP() << "no HIP device";

  const auto dir = fs::temp_directory_path() / ("umbp_ssd_gds_" + std::to_string(::getpid()));
  fs::remove_all(dir);

  // A transfer stack that can move a file into GPU memory: the memory engines
  // for the Put, the GdsEngine for the zero-copy Get.
  CompositeTransferEngine composite;
  composite.AddEngine(std::make_unique<LocalCopyEngine>());
  composite.AddEngine(std::make_unique<HbmCopyEngine>());
  composite.AddEngine(std::make_unique<GdsEngine>());

  SsdBackend::Config cfg;
  cfg.page_size = kPageSize;
  cfg.staging_pages = 8;
  cfg.ssd.enabled = true;
  cfg.ssd.ssd.enabled = true;
  cfg.ssd.ssd.storage_dir = dir.string();
  cfg.ssd.ssd.capacity_bytes = 64ULL * 1024 * 1024;
  cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
  SsdBackend backend(std::move(cfg));
  ASSERT_TRUE(backend.Init(&composite));

  std::vector<char> payload(8192);
  std::iota(payload.begin(), payload.end(), 3);
  auto alloc = backend.BatchAllocate({AllocateRequest{"k/gds", payload.size()}});
  ASSERT_EQ(1u, alloc.size());
  ASSERT_EQ(AllocateOutcome::kSuccessAllocated, alloc[0].outcome);
  {
    TransferRef pool = backend.BufferRef(alloc[0].pages[0].buffer_index);
    TransferItem in;
    in.src = TransferRef::HostBytes(payload.data(), payload.size());
    in.dst = pool;
    in.dst_offset = static_cast<uint64_t>(alloc[0].pages[0].page_index) * kPageSize;
    in.size = payload.size();
    ASSERT_TRUE(composite.Transfer({in}, nullptr));
  }
  auto commit = backend.BatchCommit({CommitRequest{alloc[0].slot_id, "k/gds"}});
  ASSERT_EQ(1u, commit.size());
  ASSERT_TRUE(commit[0].success);

  auto resolved = backend.BatchResolve({"k/gds"}, /*include_descs=*/false,
                                       /*allow_file_refs=*/true, ResolveReader::kLocal);
  ASSERT_EQ(1u, resolved.size());
  ASSERT_TRUE(resolved[0].found);
  if (!resolved[0].file_ref.IsFile()) {
    backend.Shutdown();
    fs::remove_all(dir);
    GTEST_SKIP() << "GDS branch inactive (filesystem rejects O_DIRECT?)";
  }
  EXPECT_EQ(resolved[0].size, payload.size());

  void* dbuf = nullptr;
  ASSERT_EQ(hipSuccess, hipMalloc(&dbuf, payload.size()));
  ASSERT_EQ(hipSuccess, hipMemset(dbuf, 0, payload.size()));
  TransferItem out;
  out.src = resolved[0].file_ref;
  out.dst = TransferRef::HostBytes(dbuf, payload.size(), mori::io::MemoryLocationType::GPU, 0);
  out.size = resolved[0].size;
  std::vector<size_t> failed;
  ASSERT_TRUE(composite.Transfer({out}, &failed));
  EXPECT_TRUE(failed.empty());

  std::vector<char> got(payload.size(), 0);
  ASSERT_EQ(hipSuccess, hipMemcpy(got.data(), dbuf, payload.size(), hipMemcpyDeviceToHost));
  EXPECT_EQ(payload, got);

  (void)hipFree(dbuf);
  backend.Shutdown();
  fs::remove_all(dir);
}

// offset_allocator layout, real GdsEngine and GPU.  A GDS read of "a" refreshes
// the LRU.  Then "a" is evicted, the grace ends and another key is written, all
// before the read's DMA starts.  The DMA must still see "a"'s bytes: the reader's
// hold keeps the range from the new key.
TEST(SsdBackendGds, ALateGdsReadOfAnEvictedRecordSeesItsOwnBytes) {
  struct GdsEnvGuard {
    GdsEnvGuard() { ::setenv("UMBP_ENABLE_GDS", "1", /*overwrite=*/1); }
    ~GdsEnvGuard() { ::unsetenv("UMBP_ENABLE_GDS"); }
  } gds_env_guard;
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) GTEST_SKIP() << "no HIP device";

  const auto dir = fs::temp_directory_path() / ("umbp_ssd_gds_late_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  CompositeTransferEngine composite;
  composite.AddEngine(std::make_unique<LocalCopyEngine>());
  composite.AddEngine(std::make_unique<HbmCopyEngine>());
  composite.AddEngine(std::make_unique<GdsEngine>());

  constexpr size_t kValue = 4096;  // its record: 4 KiB prefix + 4 KiB value
  constexpr uint64_t kRecord = 2 * kValue;
  SsdBackend::Config cfg;
  cfg.page_size = kPageSize;
  cfg.staging_pages = 8;
  cfg.read_lease_ttl = std::chrono::milliseconds{1};  // the grace of a freed range
  cfg.ssd.enabled = true;
  cfg.ssd.ssd.enabled = true;
  cfg.ssd.ssd.storage_dir = dir.string();
  cfg.ssd.ssd.capacity_bytes = 3 * kRecord;
  cfg.ssd.ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
  cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;
  cfg.ssd.ssd.direct_io = true;
  SsdBackend backend(std::move(cfg));
  ASSERT_TRUE(backend.Init(&composite));

  auto payload = [](char seed) {
    std::vector<char> v(kValue);
    std::iota(v.begin(), v.end(), seed);
    return v;
  };
  auto put = [&](const std::string& key, const std::vector<char>& v) {
    auto alloc = backend.BatchAllocate({AllocateRequest{key, v.size()}});
    if (alloc.size() != 1 || alloc[0].outcome != AllocateOutcome::kSuccessAllocated) return false;
    TransferItem in;
    in.src = TransferRef::HostBytes(const_cast<char*>(v.data()), v.size());
    in.dst = backend.BufferRef(alloc[0].pages[0].buffer_index);
    in.dst_offset = static_cast<uint64_t>(alloc[0].pages[0].page_index) * kPageSize;
    in.size = v.size();
    if (!composite.Transfer({in}, nullptr)) return false;
    auto commit = backend.BatchCommit({CommitRequest{alloc[0].slot_id, key}});
    return commit.size() == 1 && commit[0].success;
  };
  void* dbuf = nullptr;
  ASSERT_EQ(hipSuccess, hipMalloc(&dbuf, kValue));
  auto dma = [&](const ResolvedEntry& entry) {
    EXPECT_EQ(hipSuccess, hipMemset(dbuf, 0, kValue));
    TransferItem out;
    out.src = entry.file_ref;
    out.dst = TransferRef::HostBytes(dbuf, kValue, mori::io::MemoryLocationType::GPU, 0);
    out.size = entry.size;
    std::vector<size_t> failed;
    EXPECT_TRUE(composite.Transfer({out}, &failed));
    EXPECT_TRUE(failed.empty());
    std::vector<char> got(kValue, 0);
    EXPECT_EQ(hipSuccess, hipMemcpy(got.data(), dbuf, kValue, hipMemcpyDeviceToHost));
    return got;
  };
  const auto va = payload(1), vb = payload(2), vc = payload(3), vd = payload(4);
  ASSERT_TRUE(put("a", va));
  ASSERT_TRUE(put("b", vb));
  ASSERT_TRUE(put("c", vc));

  auto resolved = backend.BatchResolve({"a"}, /*include_descs=*/false, /*allow_file_refs=*/true,
                                       ResolveReader::kLocal);
  ASSERT_EQ(1u, resolved.size());
  ASSERT_TRUE(resolved[0].found);
  if (!resolved[0].file_ref.IsFile()) {
    (void)hipFree(dbuf);
    backend.Shutdown();
    fs::remove_all(dir);
    GTEST_SKIP() << "GDS branch inactive (filesystem rejects O_DIRECT?)";
  }
  const auto offers = backend.EvictionCandidates(10);
  ASSERT_EQ(3u, offers.size());
  EXPECT_EQ("b", offers[0].key);
  EXPECT_EQ("a", offers[2].key) << "the GDS read did not refresh the LRU";

  ASSERT_EQ(1u, backend.Evict({"a"}).size());
  std::this_thread::sleep_for(std::chrono::milliseconds{20});  // the grace ends
  const bool d_stored = put("d", vd);
  EXPECT_FALSE(d_stored) << "the held range went to another key";
  EXPECT_EQ(va, dma(resolved[0])) << (d_stored ? "the late read saw the bytes of \"d\""
                                               : "the late read saw wrong bytes");

  resolved.clear();    // the DMA returned
  backend.Capacity();  // the tier unpins the range, which then waits out the grace
  std::this_thread::sleep_for(std::chrono::milliseconds{20});
  if (!d_stored) EXPECT_TRUE(put("d", vd));
  auto rd = backend.BatchResolve({"d"}, false, true, ResolveReader::kLocal);
  ASSERT_EQ(1u, rd.size());
  ASSERT_TRUE(rd[0].found && rd[0].file_ref.IsFile());
  EXPECT_EQ(vd, dma(rd[0]));
  rd.clear();

  (void)hipFree(dbuf);
  backend.Shutdown();
  fs::remove_all(dir);
}
#endif  // UMBP_ENABLE_GDS

// ---------------------------------------------------------------------------
//  Extent-scoped staging (design-ssd-ranged-io.md D1b).  These assert the
//  DEVICE read size: a whole-object stage hands back the right bytes too.
// ---------------------------------------------------------------------------

// Aperiodic, so a window staged at the wrong 4 KiB boundary cannot match.
std::vector<char> Aperiodic(size_t n) {
  std::vector<char> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = static_cast<char>(((i * 131) ^ (i >> 8) ^ (i >> 16) ^ (i / 4093)) & 0xff);
  }
  return v;
}

class SsdBackendExtentTest : public SsdBackendTest {
 protected:
  static constexpr size_t kObject = 1 << 20;  // 16 staging pages

  uint64_t DeviceReadBytes() {
    return Samples(*backend_, MORI_UMBP_METRIC_BACKEND_MEDIUM_BYTES_TOTAL)["device_read"];
  }

  std::vector<ResolvedEntry> ResolveExtents(const std::vector<std::string>& keys,
                                            const std::vector<ObjectExtent>& extents,
                                            ResolveReader reader = ResolveReader::kLocal) {
    return backend_->BatchResolve(keys, /*include_descs=*/false, /*allow_file_refs=*/false, reader,
                                  &extents);
  }

  // The first `n` bytes the entry's pages hold (a staging span is contiguous).
  std::vector<char> Staged(const ResolvedEntry& entry, size_t n) {
    std::vector<char> out(n, 0);
    TransferItem item;
    item.src = backend_->BufferRef(entry.pages[0].buffer_index);
    item.src_offset = static_cast<uint64_t>(entry.pages[0].page_index) * kPageSize;
    item.dst = TransferRef::HostBytes(out.data(), out.size());
    item.size = n;
    std::vector<size_t> failed;
    EXPECT_TRUE(engine_.Transfer({item}, &failed));
    return out;
  }

  static std::vector<char> Slice(const std::vector<char>& v, size_t off, size_t n) {
    return std::vector<char>(v.begin() + off, v.begin() + off + n);
  }
};

TEST_F(SsdBackendExtentTest, LocalExtentResolveReadsOnlyTheWindow) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const uint64_t before = DeviceReadBytes();

  auto got = ResolveExtents({"k"}, {ObjectExtent{300000, 100000}});
  ASSERT_EQ(got.size(), 1u);
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].size, kObject) << "size stays the OBJECT's";
  EXPECT_EQ(got[0].covered_offset, 299008u);  // 300000 down to 4 KiB
  EXPECT_EQ(got[0].covered_size, 102400u);    // 400000 up to 4 KiB, minus the start
  EXPECT_EQ(got[0].pages.size(), 2u);
  EXPECT_EQ(DeviceReadBytes() - before, 102400u) << "the drive read the whole object";
  EXPECT_EQ(Staged(got[0], got[0].covered_size), Slice(object, 299008, 102400));
  EXPECT_EQ(Samples(*backend_, MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL)["extent_stage"], 1u);

  EXPECT_EQ(PagesInUse(), 2u);
  got.clear();
  backend_->RunReaperOnceForTest();
  EXPECT_EQ(PagesInUse(), 0u) << "an extent stage goes back with its last hold";
}

TEST_F(SsdBackendExtentTest, ADroppedHoldFreesItsSpanWithoutTheReaper) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  ASSERT_TRUE(Put(backend_.get(), "a", Aperiodic(kObject)));
  ASSERT_TRUE(Put(backend_.get(), "b", Aperiodic(kObject)));
  ASSERT_TRUE(ResolveExtents({"a"}, {ObjectExtent{0, 4096}})[0].found);  // hold dropped here
  auto held = ResolveExtents({"b"}, {ObjectExtent{0, 4096}});
  ASSERT_TRUE(held[0].found);
  EXPECT_EQ(PagesInUse(), 1u);
}

// A Clear must not hand a span to the next reader while a local reader copies out of it.
TEST_F(SsdBackendExtentTest, ClearKeepsSpansALocalReaderHolds) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  ASSERT_TRUE(Put(backend_.get(), "a", Aperiodic(kObject)));
  ASSERT_TRUE(Put(backend_.get(), "b", Aperiodic(kObject)));
  auto whole = backend_->BatchResolve({"a"}, false, false, ResolveReader::kLocal);
  auto window = ResolveExtents({"b"}, {ObjectExtent{0, 4096}});
  ASSERT_TRUE(whole[0].found);
  ASSERT_TRUE(window[0].found);
  ASSERT_EQ(PagesInUse(), 17u);

  backend_->ClearLocal();
  EXPECT_EQ(PagesInUse(), 17u);
  whole.clear();
  window.clear();
  backend_->RunReaperOnceForTest();
  EXPECT_EQ(PagesInUse(), 0u);
}

// The last window of an object that is not a 4 KiB multiple stops at its end.
TEST_F(SsdBackendExtentTest, TailWindowIsClampedToTheObject) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  constexpr size_t kOdd = 1000000;
  const auto object = Aperiodic(kOdd);
  ASSERT_TRUE(Put(backend_.get(), "odd", object));
  const uint64_t before = DeviceReadBytes();

  const auto got = ResolveExtents({"odd"}, {ObjectExtent{998000, 2000}});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].covered_offset, 995328u);
  EXPECT_EQ(got[0].covered_size, kOdd - 995328u);
  EXPECT_EQ(DeviceReadBytes() - before, kOdd - 995328u);
  EXPECT_EQ(Staged(got[0], got[0].covered_size), Slice(object, 995328, kOdd - 995328));
}

// Identical windows in one call share a read; different ones of the same key do not.
TEST_F(SsdBackendExtentTest, WindowsOfOneKeyShareAReadOnlyWhenIdentical) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const uint64_t before = DeviceReadBytes();

  auto got = ResolveExtents({"k", "k", "k"}, {ObjectExtent{0, 65536}, ObjectExtent{0, 65536},
                                              ObjectExtent{720896, 65536}});
  for (const auto& entry : got) ASSERT_TRUE(entry.found);
  EXPECT_EQ(got[0].hold, got[1].hold);
  EXPECT_NE(got[0].hold, got[2].hold);
  EXPECT_EQ(got[2].covered_offset, 720896u);
  EXPECT_EQ(DeviceReadBytes() - before, 2u * 65536);
  EXPECT_EQ(Staged(got[1], 65536), Slice(object, 0, 65536));
  EXPECT_EQ(Staged(got[2], 65536), Slice(object, 720896, 65536));
  got.clear();
  backend_->RunReaperOnceForTest();
  EXPECT_EQ(PagesInUse(), 0u);
}

// Local readers of one window across calls (the TP ranks) share one staged copy.
TEST_F(SsdBackendExtentTest, LocalReadersOfOneWindowShareOneStage) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const uint64_t before = DeviceReadBytes();

  std::vector<std::vector<ResolvedEntry>> got(4);
  std::vector<std::thread> readers;
  for (auto& out : got) {
    readers.emplace_back([this, &out] { out = ResolveExtents({"k"}, {ObjectExtent{0, 65536}}); });
  }
  for (auto& reader : readers) reader.join();
  for (const auto& out : got) {
    ASSERT_TRUE(out[0].found);
    EXPECT_EQ(out[0].pages, got[0][0].pages);
  }
  EXPECT_EQ(DeviceReadBytes() - before, 65536u);
  EXPECT_EQ(Staged(got[3][0], 65536), Slice(object, 0, 65536));
  got.clear();
  backend_->RunReaperOnceForTest();
  EXPECT_EQ(PagesInUse(), 0u);
}

// A whole-object lease already staged covers any window: no second read.
TEST_F(SsdBackendExtentTest, WholeObjectLeaseServesAnExtentWithoutReading) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));

  const auto whole = backend_->BatchResolve({"k"}, false, false, ResolveReader::kLocal);
  ASSERT_TRUE(whole[0].found);
  EXPECT_EQ(whole[0].covered_size, 0u);
  const uint64_t before = DeviceReadBytes();

  const auto got = ResolveExtents({"k"}, {ObjectExtent{500000, 1000}});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].covered_size, 0u) << "served from the whole-object lease";
  EXPECT_EQ(got[0].hold, whole[0].hold);
  EXPECT_EQ(DeviceReadBytes(), before);
}

// A staged tier move is counted by the pool, so device_read stays loads only.
TEST_F(SsdBackendExtentTest, StagedMigrationReadIsNotADeviceRead) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  ASSERT_TRUE(Put(backend_.get(), "k", Aperiodic(kObject)));
  const uint64_t before = DeviceReadBytes();

  ResolvedEntry moved;
  ASSERT_TRUE(backend_->AcquireMigrationRead("k", &moved, /*allow_file_ref=*/false));
  EXPECT_FALSE(moved.pages.empty()) << "staged, not a file ref";
  backend_->ReleaseMigrationRead("k");
  EXPECT_EQ(DeviceReadBytes(), before);
}

// A remote reader's extent does not travel on the wire (D2): it stages whole.
TEST_F(SsdBackendExtentTest, RemoteReaderStagesTheWholeObject) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const uint64_t before = DeviceReadBytes();

  const auto got = ResolveExtents({"k"}, {ObjectExtent{0, 4096}}, ResolveReader::kRemote);
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].covered_size, 0u);
  EXPECT_EQ(DeviceReadBytes() - before, kObject);
  EXPECT_EQ(Staged(got[0], kObject), object);
}

// UMBP_SSD_EXTENT_STAGING=0 restores whole-object staging.
TEST_F(SsdBackendExtentTest, KillSwitchRestoresWholeObjectStaging) {
  ASSERT_EQ(setenv("UMBP_SSD_EXTENT_STAGING", "0", 1), 0);
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  unsetenv("UMBP_SSD_EXTENT_STAGING");  // read once, at Init
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const uint64_t before = DeviceReadBytes();

  const auto got = ResolveExtents({"k"}, {ObjectExtent{300000, 100000}});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].covered_size, 0u);
  EXPECT_EQ(DeviceReadBytes() - before, kObject);
}

// A tier move writes the object into the SSD's file ahead of its commit.  The commit's
// duration, which the metrics decorator's latency buckets hold, has to carry that write.
TEST_F(SsdBackendTest, ACommitAfterAnInPlaceWriteCarriesTheWriteTime) {
  constexpr uint64_t kObject = 8ull << 20;
  Start(/*staging_pages=*/static_cast<uint32_t>(2 * kObject / kPageSize),
        std::chrono::milliseconds{500}, /*ssd_capacity=*/64 * kObject);
  auto ssd_owned = MakeInstrumentedBackend(std::move(backend_));
  MediumBackend* ssd = ssd_owned.get();
  PageBackend::OwnershipConfig ownership;
  ownership.buffer_sizes = {2 * kObject};
  auto dram_owned = MakePageBackend(TierType::DRAM, kPageSize, ownership, std::chrono::seconds{30},
                                    std::chrono::seconds{30});
  ASSERT_TRUE(dram_owned->Init(&engine_));
  MediumBackend* dram = dram_owned.get();
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram", std::move(dram_owned)));
  ASSERT_TRUE(registry.Register("ssd", std::move(ssd_owned)));

  const auto payload = Payload(kObject, 5);
  const auto slot = dram->BatchAllocate({AllocateRequest{"k", payload.size()}})[0];
  ASSERT_EQ(slot.outcome, AllocateOutcome::kSuccessAllocated);
  std::vector<TransferItem> items;
  for (size_t page = 0; page < slot.pages.size(); ++page) {
    TransferItem item;
    item.tag = page;
    item.size = std::min<uint64_t>(kPageSize, payload.size() - page * kPageSize);
    item.src =
        TransferRef::HostBytes(const_cast<char*>(payload.data()) + page * kPageSize, item.size);
    item.dst = dram->BufferRef(slot.pages[page].buffer_index);
    item.dst_offset = static_cast<uint64_t>(slot.pages[page].page_index) * kPageSize;
    items.push_back(item);
  }
  ASSERT_TRUE(engine_.Transfer(items, nullptr));
  ASSERT_TRUE(dram->BatchCommit({CommitRequest{slot.slot_id, "k"}})[0].success);

  TierTransitionExecutor executor(&registry, &engine_);
  const auto start = std::chrono::steady_clock::now();
  ASSERT_TRUE(executor
                  .Execute("k", registry.BackendId(dram), {registry.BackendId(ssd)},
                           /*remove_source=*/true)
                  .success);
  const auto wall_nanos = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
          .count());

  EXPECT_EQ(Samples(*ssd, MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL)["write_in_place"], 1u);
  uint64_t commit_nanos = 0;
  for (const auto& m : ssd->SampleMetrics()) {
    if (std::string(m.name) != MORI_UMBP_METRIC_BACKEND_OP_SECONDS_TOTAL) continue;
    for (const auto& label : m.labels) {
      if (label.first == "op" && label.second == "commit") commit_nanos = m.value;
    }
  }
  EXPECT_GE(commit_nanos, wall_nanos / 2)
      << "the commit of a " << kObject << "-byte object took " << commit_nanos << " ns of a "
      << wall_nanos << " ns move";
  ssd->Shutdown();
}

// Exercise the SPDK tier's accounting without a device. Only allocations matter here.
class BlockChargingTier final : public TierBackend {
 public:
  static constexpr size_t kCapacity = 16 * 8192;
  BlockChargingTier() : TierBackend(StorageTier::LOCAL_SSD) {}

  uint64_t ChargedBytes(const std::string&, size_t size) const override {
    return BlockChargedBytes(size, 4096);
  }
  bool Write(const std::string& key, const void*, size_t size) override {
    std::lock_guard lock(mu_);
    auto allocation = allocator_->allocate(ChargedBytes(key, size));
    return allocation && held_.emplace(key, std::move(*allocation)).second;
  }
  bool ReadIntoPtr(const std::string&, uintptr_t, size_t) override { return false; }
  bool Exists(const std::string& key) const override {
    std::lock_guard lock(mu_);
    return held_.count(key) != 0;
  }
  bool Evict(const std::string& key) override {
    std::lock_guard lock(mu_);
    return held_.erase(key) != 0;
  }
  std::pair<size_t, size_t> Capacity() const override {
    return {allocator_->get_metrics().allocated_size_, kCapacity};
  }
  void Clear() override {
    std::lock_guard lock(mu_);
    held_.clear();
  }

 private:
  mutable std::mutex mu_;
  std::shared_ptr<::umbp::offset_allocator::OffsetAllocator> allocator_ =
      ::umbp::offset_allocator::OffsetAllocator::createAligned(0, kCapacity, 4096);
  std::unordered_map<std::string, ::umbp::offset_allocator::OffsetAllocationHandle> held_;
};

class BlockSsd final : public SsdBackend {
 public:
  using SsdBackend::SsdBackend;
  bool ranked_only = false;
  std::vector<EvictionOffer> EvictionCandidates(size_t count) override {
    if (ranked_only) return {};
    return SsdBackend::EvictionCandidates(count);
  }
};

std::unique_ptr<BlockSsd> MakeBlockSsd() {
  SsdBackend::Config cfg;
  cfg.page_size = kPageSize;
  cfg.staging_pages = 8;
  cfg.ssd.enabled = true;
  auto manager = std::make_unique<PeerSsdManager>(std::make_unique<BlockChargingTier>());
  return std::make_unique<BlockSsd>(std::move(cfg), std::move(manager), nullptr);
}

uint64_t UsedBytesOf(const MediumBackend& backend) {
  const auto cap = backend.Capacity();
  return cap.total_bytes - cap.available_bytes;
}

void SsdBackendTest::CheckCharges(SsdBackend* backend, bool blocks) {
  for (size_t size : {1u, 4096u, 4097u, 60000u}) {
    SCOPED_TRACE(size);
    const std::string key = "v" + std::to_string(size);
    const auto before = UsedBytesOf(*backend);
    ASSERT_TRUE(Put(backend, key, Payload(size, 'a')));
    const auto took = UsedBytesOf(*backend) - before;
    const auto record = segment::RecordBytes(key.size(), size);
    EXPECT_EQ(took, blocks ? BlockChargedBytes(size, 4096) : record);
    if (blocks) EXPECT_NE(took, record);
    EXPECT_EQ(backend->ChargedBytes(key, size), took);
    const auto holding = backend->GetHolding(key);
    EXPECT_TRUE(holding.held);
    EXPECT_EQ(holding.charged_bytes, took);
  }
  const auto absent = backend->GetHolding("absent");
  EXPECT_FALSE(absent.held);
  EXPECT_EQ(absent.charged_bytes, 0u);
}

TEST_F(SsdBackendTest, SaysAKeyTakesARecordOfTheFile) { CheckCharges(Start(), /*blocks=*/false); }

TEST_F(SsdBackendTest, SaysAKeyTakesWhatATierOfWholeBlocksCharges) {
  backend_ = MakeBlockSsd();
  ASSERT_TRUE(backend_->Init(&registrar_));
  CheckCharges(backend_.get(), /*blocks=*/true);
}

// Each 4,097-byte value costs two blocks. A missing size costs one staging page,
// the whole 64 KiB reclaim budget. Disable local fallback when testing a ranking.
TEST_F(SsdBackendTest, OffersAKeyForWhatTheTierCharges) {
  enum Order { Local, Ranked, Deferred, Withheld, Unsized };
  const struct {
    Order order;
    size_t freed;
    size_t ranked;
    uint64_t reported_bytes = 4097;
  } cases[] = {{Local, 8, 0},
               {Ranked, 8, 8},
               {Deferred, 8, 8, 4096},  // stale ranking says one block, the key now costs two
               {Withheld, 0, 0},
               {Unsized, 1, 1, 0}};
  for (const auto& test : cases) {
    SCOPED_TRACE(test.order);
    auto owned = MakeBlockSsd();
    auto* ssd = owned.get();
    ASSERT_TRUE(ssd->Init(&registrar_));
    BackendRegistry registry;
    ASSERT_TRUE(registry.Register("ssd", std::move(owned)));
    std::vector<EvictionOffer> named;
    for (int i = 0; i < 16; ++i) {
      const std::string key = "b" + std::to_string(i);
      ASSERT_TRUE(Put(ssd, key, Payload(4097, 's')));
      named.push_back({key, test.reported_bytes});
    }
    ASSERT_EQ(UsedBytesOf(*ssd), BlockChargingTier::kCapacity);
    const auto offers = ssd->EvictionCandidates(16);
    ASSERT_EQ(offers.size(), 16u);
    for (const auto& offer : offers) EXPECT_EQ(offer.bytes, 8192u);

    std::promise<void> release;
    auto ready = release.get_future().share();
    std::atomic<bool> answered{false};
    PeerPool pool(&registry, MakeSingleBackendPolicy());
    if (test.order != Local) {
      ssd->ranked_only = true;
      pool.SetEvictionCandidateSource(
          [&](TierType, const std::string&, uint64_t) -> std::optional<std::vector<EvictionOffer>> {
            if (test.order == Withheld) return std::nullopt;
            // Keep a second worker pass from consuming another unsized answer.
            if (test.order == Unsized && answered.exchange(true)) return std::nullopt;
            if (test.order == Deferred &&
                ready.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
              ADD_FAILURE() << "Timed out waiting to release the ranking";
              return std::nullopt;
            }
            return named;
          },
          /*in_process=*/test.order != Deferred);
    }
    ASSERT_TRUE(pool.EnableLocalEviction(registry.BackendId(ssd), 0.9, 0.5));
    pool.RunLocalEvictionOnceForTest();
    if (test.order == Deferred) {
      EXPECT_EQ(ssd->OwnedKeyCount(), 16u);
      release.set_value();
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2500);
      while (ssd->OwnedKeyCount() == 16 && std::chrono::steady_clock::now() < deadline) {
        pool.RunLocalEvictionOnceForTest();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      // Passes are serialized. Wait for any worker pass to publish its counters.
      pool.RunLocalEvictionOnceForTest();
    }
    EXPECT_EQ(ssd->OwnedKeyCount(), 16 - test.freed);
    EXPECT_EQ(UsedBytesOf(*ssd), (16 - test.freed) * 8192);
    EXPECT_EQ(pool.LocalEvictionStats().keys, test.freed);
    EXPECT_EQ(pool.LocalEvictionStats().master_keys, test.ranked);
  }
}

TEST(SsdBackendCharge, TheBlockChargeIsWhatTheOffsetAllocatorCounts) {
  for (uint32_t block : {512u, 4096u}) {
    auto allocator = ::umbp::offset_allocator::OffsetAllocator::createAligned(0, 1ULL << 30, block);
    ASSERT_NE(allocator, nullptr);
    std::vector<::umbp::offset_allocator::OffsetAllocationHandle> held;
    for (uint64_t size : {1u, 511u, 512u, 513u, 4095u, 4096u, 4097u, 120000u, (2u << 20) + 1}) {
      SCOPED_TRACE(size);
      const uint64_t charge = BlockChargedBytes(size, block);
      EXPECT_EQ(charge % block, 0u);
      EXPECT_GE(charge, size);
      EXPECT_LT(charge, size + block);
      const uint64_t before = allocator->get_metrics().allocated_size_;
      auto handle = allocator->allocate(charge);
      ASSERT_TRUE(handle.has_value());
      EXPECT_EQ(allocator->get_metrics().allocated_size_ - before, charge);
      held.push_back(std::move(*handle));
    }
  }
  EXPECT_EQ(BlockChargedBytes(4096, 0), 4096u);
}

// ---------------------------------------------------------------------------
//  Two-window extents: the packed draft layout's head + tail, without the gap.
// ---------------------------------------------------------------------------

// SGLang's packed draft layout: layer 0 at the front, its draft at the back.
ObjectExtent HeadAndTail(uint64_t head_end, uint64_t tail_begin, uint64_t object) {
  return ObjectExtent{0, object, /*ranged_bytes=*/0, head_end, tail_begin - head_end};
}

// The bytes a split stage holds: head, then tail, back to back.
std::vector<char> Packed(const std::vector<char>& object, uint64_t hole_lo, uint64_t hole_hi) {
  std::vector<char> out(object.begin(), object.begin() + hole_lo);
  out.insert(out.end(), object.begin() + hole_hi, object.end());
  return out;
}

uint64_t Metric(SsdBackend& backend, const char* family, const char* name) {
  return Samples(backend, family)[name];
}

// The packed case's covering window is the whole object; the split reads only the ends.
// Splitting is off by default; these tests turn it on at the suggested 256 KiB
// (read at backend Init; a test may override it in a narrower scope).
class SsdBackendExtentSplitTest : public SsdBackendExtentTest {
 protected:
  void SetUp() override {
    split_on_.emplace("UMBP_SSD_EXTENT_SPLIT_MIN_GAP", "262144");
    SsdBackendExtentTest::SetUp();
  }
  void TearDown() override {
    SsdBackendExtentTest::TearDown();
    split_on_.reset();
  }
  std::optional<ScopedEnv> split_on_;
};

TEST_F(SsdBackendExtentSplitTest, PackedHeadAndTailStageBackToBackWithoutTheGap) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const uint64_t before = DeviceReadBytes();

  // Unaligned ends: the head widens up to 73728, the tail down to 995328.
  auto got = ResolveExtents({"k"}, {HeadAndTail(70000, kObject - 50000, kObject)});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].size, kObject);
  EXPECT_EQ(got[0].covered_offset, 0u);
  EXPECT_EQ(got[0].covered_size, kObject);
  EXPECT_EQ(got[0].covered_hole_offset, 73728u);
  EXPECT_EQ(got[0].covered_hole_size, 995328u - 73728u);
  const uint64_t staged = 73728 + (kObject - 995328);
  EXPECT_EQ(got[0].pages.size(), (staged + kPageSize - 1) / kPageSize)
      << "the span is sized to the bytes read, not to the gap";
  EXPECT_EQ(PagesInUse(), got[0].pages.size());
  EXPECT_EQ(DeviceReadBytes() - before, staged) << "the drive read the gap";
  EXPECT_EQ(Staged(got[0], staged), Packed(object, 73728, 995328));
  EXPECT_EQ(Metric(*backend_, MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL, "extent_split"), 1u);
  EXPECT_EQ(Metric(*backend_, MORI_UMBP_METRIC_BACKEND_MEDIUM_BYTES_TOTAL, "extent_hole_skipped"),
            995328u - 73728u);

  got.clear();
  backend_->RunReaperOnceForTest();
  EXPECT_EQ(PagesInUse(), 0u) << "a split stage goes back with its last hold";
}

// The offset_allocator layout places each record on its own; the split reads
// through the same ranged tier read, so it skips the gap there too.
TEST_F(SsdBackendExtentSplitTest, ThePackedReadSplitsOnTheOffsetAllocatorLayout) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60}, /*ssd_capacity=*/64ULL * 1024 * 1024,
        /*pending_ttl=*/std::chrono::milliseconds{30000}, UMBPSsdLayoutMode::OffsetAllocator);
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const uint64_t before = DeviceReadBytes();

  auto got = ResolveExtents({"k"}, {HeadAndTail(70000, kObject - 50000, kObject)});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].covered_hole_offset, 73728u);
  EXPECT_EQ(got[0].covered_hole_size, 995328u - 73728u);
  const uint64_t staged = 73728 + (kObject - 995328);
  EXPECT_EQ(DeviceReadBytes() - before, staged) << "the drive read the gap";
  EXPECT_EQ(Staged(got[0], staged), Packed(object, 73728, 995328));
  EXPECT_EQ(Metric(*backend_, MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL, "extent_split"), 1u);
}

// Below the threshold, the hole is read through: one window, as before.
TEST_F(SsdBackendExtentSplitTest, AHoleBelowTheThresholdIsReadThrough) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const uint64_t before = DeviceReadBytes();

  // A 60 KiB aligned hole inside [0, 200 KiB): under the default floor.
  const ObjectExtent want{0, 204800, /*ranged_bytes=*/0, 40960, 61440};
  auto got = ResolveExtents({"k"}, {want});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].covered_size, 204800u);
  EXPECT_EQ(got[0].covered_hole_size, 0u);
  EXPECT_EQ(DeviceReadBytes() - before, 204800u);
  EXPECT_EQ(Staged(got[0], 204800), Slice(object, 0, 204800));
}

// The threshold applies to the hole after it is aligned inward.
TEST_F(SsdBackendExtentSplitTest, AHoleShrunkToTheAlignmentIsMeasuredAfterShrinking) {
  {
    const ScopedEnv floor("UMBP_SSD_EXTENT_SPLIT_MIN_GAP", "4096");
    Start(/*staging_pages=*/32, std::chrono::seconds{60});  // read once, at Init
  }
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));

  // A 7000-byte gap [5000, 12000) shrinks inward to [8192, 8192): empty, no split.
  auto got = ResolveExtents({"k"}, {ObjectExtent{100, 20000, /*ranged_bytes=*/0, 5000, 7000}});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].covered_hole_size, 0u);

  // The same with 9000 bytes: 8192 .. 12288 is one aligned record, at the 4 KiB floor.
  got = ResolveExtents({"k"}, {ObjectExtent{100, 20000, /*ranged_bytes=*/0, 5000, 9000}});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].covered_offset, 0u);
  EXPECT_EQ(got[0].covered_size, 20480u);
  EXPECT_EQ(got[0].covered_hole_offset, 8192u);
  EXPECT_EQ(got[0].covered_hole_size, 4096u);
  EXPECT_EQ(Staged(got[0], 16384), Packed(Slice(object, 0, 20480), 8192, 12288));
}

// Splitting is off unless UMBP_SSD_EXTENT_SPLIT_MIN_GAP turns it on: unset, 0,
// negative and malformed values all keep the one-window path (here, a
// whole-object read); a positive value splits.
TEST_F(SsdBackendExtentTest, SplittingIsOffUnlessMinGapIsSet) {
  const ObjectExtent packed = HeadAndTail(70000, kObject - 50000, kObject);
  std::error_code ec;
  struct Seen {
    uint64_t hole = 0;
    uint64_t device_bytes = 0;
    uint64_t splits = 0;
  };
  const auto read_with = [&](const char* value) {
    {
      std::optional<ScopedEnv> env;
      if (value != nullptr) env.emplace("UMBP_SSD_EXTENT_SPLIT_MIN_GAP", value);
      Start(/*staging_pages=*/32, std::chrono::seconds{60});  // read once, at Init
    }
    Seen seen;
    EXPECT_TRUE(Put(backend_.get(), "k", Aperiodic(kObject)));
    const uint64_t before = DeviceReadBytes();
    const auto got = ResolveExtents({"k"}, {packed});
    EXPECT_TRUE(got[0].found);
    seen.hole = got[0].covered_hole_size;
    seen.device_bytes = DeviceReadBytes() - before;
    seen.splits = Metric(*backend_, MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL, "extent_split");
    backend_->Shutdown();
    backend_.reset();
    fs::remove_all(dir_, ec);
    return seen;
  };

  for (const char* off : {static_cast<const char*>(nullptr), "0", "-1", "256K"}) {
    const Seen seen = read_with(off);
    const std::string label = off == nullptr ? "unset" : off;
    EXPECT_EQ(seen.hole, 0u) << label << " must leave splitting off";
    EXPECT_EQ(seen.device_bytes, kObject) << label;
    EXPECT_EQ(seen.splits, 0u) << label;
  }
  const Seen on = read_with("262144");
  EXPECT_EQ(on.hole, 995328u - 73728u);
  EXPECT_EQ(on.device_bytes, kObject - (995328u - 73728u));
  EXPECT_EQ(on.splits, 1u);
}

// A floor below the alignment is the alignment: the smallest hole is one record.
TEST_F(SsdBackendExtentSplitTest, MinGapBelowTheAlignmentIsRaisedToIt) {
  {
    const ScopedEnv one("UMBP_SSD_EXTENT_SPLIT_MIN_GAP", "1");
    Start(/*staging_pages=*/32, std::chrono::seconds{60});
  }
  ASSERT_TRUE(Put(backend_.get(), "k", Aperiodic(kObject)));
  // [5000, 14000) shrinks inward to one 4 KiB record, [8192, 12288).
  const auto got =
      ResolveExtents({"k"}, {ObjectExtent{100, 20000, /*ranged_bytes=*/0, 5000, 9000}});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].covered_hole_offset, 8192u);
  EXPECT_EQ(got[0].covered_hole_size, 4096u);
}

// An object that is not a 4 KiB multiple: the tail window ends at the object's end.
TEST_F(SsdBackendExtentSplitTest, ASplitOfAnUnalignedObjectEndsItsTailAtTheObject) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  constexpr size_t kOdd = 1000000;
  const auto object = Aperiodic(kOdd);
  ASSERT_TRUE(Put(backend_.get(), "odd", object));

  const auto got = ResolveExtents({"odd"}, {HeadAndTail(70000, 999000, kOdd)});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(got[0].covered_offset, 0u);
  EXPECT_EQ(got[0].covered_size, kOdd);
  EXPECT_EQ(got[0].covered_hole_offset, 73728u);
  EXPECT_EQ(got[0].covered_hole_size, 995328u - 73728u);
  EXPECT_EQ(Staged(got[0], 73728 + (kOdd - 995328)), Packed(object, 73728, 995328));
}

// The same key twice in one batch: identical splits share a stage, and another
// window of the key gets its own bytes.
TEST_F(SsdBackendExtentSplitTest, TheSameKeyTwiceInABatchSplitsOnceAndReadsItsOtherWindow) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const ObjectExtent split = HeadAndTail(70000, kObject - 50000, kObject);

  const auto got = ResolveExtents({"k", "k", "k"}, {split, ObjectExtent{4096, 4096}, split});
  ASSERT_TRUE(got[0].found);
  ASSERT_TRUE(got[1].found);
  ASSERT_TRUE(got[2].found);
  const uint64_t staged = 73728 + (kObject - 995328);
  EXPECT_EQ(Staged(got[0], staged), Packed(object, 73728, 995328));
  EXPECT_EQ(Staged(got[2], staged), Packed(object, 73728, 995328));
  EXPECT_EQ(got[0].pages[0].page_index, got[2].pages[0].page_index) << "one stage";
  EXPECT_EQ(Staged(got[1], 4096), Slice(object, 4096, 4096));
  EXPECT_EQ(Metric(*backend_, MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL, "extent_split"), 1u);
}

// Concurrent identical split requests (TP ranks) share one read and one stage.
TEST_F(SsdBackendExtentSplitTest, IdenticalSplitReadersShareOneStage) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const uint64_t before = DeviceReadBytes();
  const ObjectExtent want = HeadAndTail(65536, kObject - 65536, kObject);

  std::vector<std::vector<ResolvedEntry>> got(4);
  std::vector<std::thread> readers;
  for (auto& out : got) {
    readers.emplace_back([this, &out, want] { out = ResolveExtents({"k"}, {want}); });
  }
  for (auto& reader : readers) reader.join();
  for (const auto& out : got) {
    ASSERT_TRUE(out[0].found);
    EXPECT_EQ(out[0].pages, got[0][0].pages);
    EXPECT_EQ(out[0].covered_hole_size, kObject - 2 * 65536);
  }
  EXPECT_EQ(DeviceReadBytes() - before, 2u * 65536);
  EXPECT_EQ(Staged(got[2][0], 2 * 65536), Packed(object, 65536, kObject - 65536));
  got.clear();
  backend_->RunReaperOnceForTest();
  EXPECT_EQ(PagesInUse(), 0u);
}

// In one batch, a reader of the gap never shares the split's stage.
TEST_F(SsdBackendExtentSplitTest, AReaderOfTheGapNeverSharesASplitStage) {
  Start(/*staging_pages=*/32, std::chrono::seconds{60});
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const uint64_t before = DeviceReadBytes();
  const ObjectExtent split = HeadAndTail(65536, kObject - 65536, kObject);

  auto got = ResolveExtents({"k", "k", "k"}, {split, split, ObjectExtent{500000, 1000}});
  for (const auto& entry : got) ASSERT_TRUE(entry.found);
  EXPECT_EQ(got[0].hold, got[1].hold);
  EXPECT_NE(got[0].hold, got[2].hold);
  EXPECT_EQ(got[2].covered_hole_size, 0u);
  EXPECT_EQ(got[2].covered_offset, 499712u);
  EXPECT_EQ(DeviceReadBytes() - before, 2u * 65536 + 4096);
  EXPECT_EQ(Staged(got[2], 4096), Slice(object, 499712, 4096));
}

// A tier whose reads can be held open, or failed from an object offset on.
class GatedRangedTier : public TierBackend {
 public:
  GatedRangedTier() : TierBackend(StorageTier::LOCAL_SSD) {}

  bool Write(const std::string& key, const void* data, size_t size) override {
    std::lock_guard<std::mutex> lk(mu_);
    store_[key].assign(static_cast<const char*>(data), static_cast<const char*>(data) + size);
    return true;
  }
  bool ReadIntoPtr(const std::string& key, uintptr_t dst, size_t size) override {
    return ReadBatchRangesIntoPtr({key}, {{dst}}, {{size}}, {{0}})[0];
  }
  TierCapabilities Capabilities() const override {
    TierCapabilities caps;
    caps.ranged_read = true;
    return caps;
  }
  std::vector<bool> ReadBatchRangesIntoPtr(
      const std::vector<std::string>& keys, const std::vector<std::vector<uintptr_t>>& dsts,
      const std::vector<std::vector<size_t>>& sizes,
      const std::vector<std::vector<size_t>>& offsets) override {
    {
      std::unique_lock<std::mutex> lk(gate_mu_);
      ++batches_started_;
      started_cv_.notify_all();
      gate_cv_.wait(lk, [this] { return !blocked_; });
    }
    std::vector<bool> out(keys.size(), false);
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t k = 0; k < keys.size(); ++k) {
      auto it = store_.find(keys[k]);
      if (it == store_.end()) continue;
      bool ok = true;
      for (size_t r = 0; r < dsts[k].size(); ++r) {
        if (offsets[k][r] >= fail_from_ || offsets[k][r] < fail_below_) ok = false;
      }
      ++reads_;
      if (!ok) continue;
      for (size_t r = 0; r < dsts[k].size(); ++r) {
        std::memcpy(reinterpret_cast<void*>(dsts[k][r]), it->second.data() + offsets[k][r],
                    sizes[k][r]);
      }
      out[k] = true;
    }
    return out;
  }
  bool Exists(const std::string& key) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return store_.count(key) != 0;
  }
  bool Evict(const std::string& key) override {
    std::lock_guard<std::mutex> lk(mu_);
    return store_.erase(key) != 0;
  }
  std::pair<size_t, size_t> Capacity() const override { return {0, 1ULL << 30}; }
  void Clear() override {
    std::lock_guard<std::mutex> lk(mu_);
    store_.clear();
  }

  void Block() {
    std::lock_guard<std::mutex> lk(gate_mu_);
    blocked_ = true;
  }
  void Unblock() {
    {
      std::lock_guard<std::mutex> lk(gate_mu_);
      blocked_ = false;
    }
    gate_cv_.notify_all();
  }
  void WaitBatchesStarted(int n) {
    std::unique_lock<std::mutex> lk(gate_mu_);
    started_cv_.wait(lk, [&] { return batches_started_ >= n; });
  }
  // Every read window starting at or past `offset` fails.
  void FailFrom(uint64_t offset) {
    std::lock_guard<std::mutex> lk(mu_);
    fail_from_ = offset;
  }
  // Every read window starting below `offset` fails.
  void FailBelow(uint64_t offset) {
    std::lock_guard<std::mutex> lk(mu_);
    fail_below_ = offset;
  }
  int reads() const {
    std::lock_guard<std::mutex> lk(mu_);
    return reads_;
  }
  int batches() const {
    std::lock_guard<std::mutex> lk(gate_mu_);
    return batches_started_;
  }

 private:
  mutable std::mutex mu_;
  std::unordered_map<std::string, std::vector<char>> store_;
  uint64_t fail_from_ = UINT64_MAX;
  uint64_t fail_below_ = 0;
  int reads_ = 0;
  mutable std::mutex gate_mu_;
  std::condition_variable gate_cv_;
  std::condition_variable started_cv_;
  bool blocked_ = false;
  int batches_started_ = 0;
};

class SsdBackendSplitTest : public SsdBackendExtentSplitTest {
 protected:
  void StartGated(uint32_t staging_pages = 32) {
    auto tier = std::make_unique<GatedRangedTier>();
    tier_ = tier.get();
    SsdBackend::Config cfg;
    cfg.page_size = kPageSize;
    cfg.staging_pages = staging_pages;
    cfg.read_lease_ttl = std::chrono::seconds{60};
    cfg.ssd.enabled = true;
    backend_ = std::make_unique<SsdBackend>(
        std::move(cfg), std::make_unique<PeerSsdManager>(std::move(tier)), nullptr);
    ASSERT_TRUE(backend_->Init(&registrar_));
  }

  GatedRangedTier* tier_ = nullptr;
};

// Both windows go down as two reads of one batch.
TEST_F(SsdBackendSplitTest, BothWindowsGoDownInOneBatch) {
  StartGated();
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const int reads_before = tier_->reads();
  const int batches_before = tier_->batches();

  auto got = ResolveExtents({"k"}, {HeadAndTail(65536, kObject - 65536, kObject)});
  ASSERT_TRUE(got[0].found);
  EXPECT_EQ(tier_->reads() - reads_before, 2);
  EXPECT_EQ(tier_->batches() - batches_before, 1);
  EXPECT_EQ(Staged(got[0], 2 * 65536), Packed(object, 65536, kObject - 65536));
}

// While a split is in flight, a gap reader must read the drive itself; a
// head-only reader may follow the split's head window.  Both get their bytes.
TEST_F(SsdBackendSplitTest, GapAndSubsetReadersDuringASplitReadGetTheirOwnBytes) {
  StartGated();
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const ObjectExtent split = HeadAndTail(65536, kObject - 65536, kObject);

  tier_->Block();
  std::vector<ResolvedEntry> split_got, gap_got, head_got;
  std::thread split_reader([&] { split_got = ResolveExtents({"k"}, {split}); });
  tier_->WaitBatchesStarted(1);
  std::thread gap_reader([&] { gap_got = ResolveExtents({"k"}, {ObjectExtent{500000, 1000}}); });
  std::thread head_reader([&] { head_got = ResolveExtents({"k"}, {ObjectExtent{0, 65536}}); });
  tier_->WaitBatchesStarted(2);  // the gap reader went to the tier: nothing in flight covers it
  std::this_thread::sleep_for(std::chrono::milliseconds(50));  // let the head reader arrive
  tier_->Unblock();
  split_reader.join();
  gap_reader.join();
  head_reader.join();

  ASSERT_TRUE(split_got[0].found);
  ASSERT_TRUE(gap_got[0].found);
  ASSERT_TRUE(head_got[0].found);
  EXPECT_NE(gap_got[0].hold, split_got[0].hold);
  EXPECT_EQ(Staged(split_got[0], 2 * 65536), Packed(object, 65536, kObject - 65536));
  EXPECT_EQ(Staged(gap_got[0], 4096), Slice(object, 499712, 4096));
  EXPECT_EQ(Staged(head_got[0], 65536), Slice(object, 0, 65536));
}

// A failed tail fails the key and any joined reader, and frees the span once.
TEST_F(SsdBackendSplitTest, AFailedTailFailsTheKeyAndFreesItsSpanOnce) {
  StartGated(/*staging_pages=*/24);  // a put stages the whole 16-page object
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const ObjectExtent split = HeadAndTail(65536, kObject - 65536, kObject);

  tier_->FailFrom(kObject / 2);  // the tail window only
  tier_->Block();
  std::vector<ResolvedEntry> first, joiner;
  std::thread a([&] { first = ResolveExtents({"k"}, {split}); });
  tier_->WaitBatchesStarted(1);
  std::thread b([&] { joiner = ResolveExtents({"k"}, {split}); });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));  // b joins, or reads and fails too
  tier_->Unblock();
  a.join();
  b.join();

  EXPECT_EQ(first[0].outcome, ResolveOutcome::kFailed);
  EXPECT_FALSE(first[0].found);
  EXPECT_EQ(joiner[0].outcome, ResolveOutcome::kFailed);
  EXPECT_EQ(PagesInUse(), 0u) << "the span of a failed split goes back";
  EXPECT_GE(Metric(*backend_, MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL, "device_read_error"),
            1u);

  // Released once: occupancy is exact afterwards.
  tier_->FailFrom(UINT64_MAX);
  auto again = ResolveExtents({"k"}, {split});
  ASSERT_TRUE(again[0].found);
  EXPECT_EQ(PagesInUse(), 2u);
  auto other = ResolveExtents({"k"}, {ObjectExtent{0, 2 * kPageSize}});
  ASSERT_TRUE(other[0].found);
  EXPECT_EQ(PagesInUse(), 4u);
  EXPECT_EQ(Staged(again[0], 2 * 65536), Packed(object, 65536, kObject - 65536));
}

// A failed head fails the key even though its tail landed, and frees the span once.
TEST_F(SsdBackendSplitTest, AFailedHeadFailsTheKeyAndFreesItsSpanOnce) {
  StartGated(/*staging_pages=*/24);
  const auto object = Aperiodic(kObject);
  ASSERT_TRUE(Put(backend_.get(), "k", object));
  const ObjectExtent split = HeadAndTail(65536, kObject - 65536, kObject);

  tier_->FailBelow(kObject / 2);  // the head window only
  const auto first = ResolveExtents({"k"}, {split});
  EXPECT_EQ(first[0].outcome, ResolveOutcome::kFailed);
  EXPECT_FALSE(first[0].found);
  EXPECT_EQ(PagesInUse(), 0u) << "the span of a failed split goes back";

  tier_->FailBelow(0);
  const auto again = ResolveExtents({"k"}, {split});
  ASSERT_TRUE(again[0].found);
  EXPECT_EQ(PagesInUse(), 2u);
  EXPECT_EQ(Staged(again[0], 2 * 65536), Packed(object, 65536, kObject - 65536));
}

// Split keys beyond the local budget are staged in parts, one page each.
TEST_F(SsdBackendSplitTest, SplitKeysUnderASmallArenaAreStagedInParts) {
  // Puts need 16 pages; a local resolve takes up to 12 of the 24, so 30 keys need 3 rounds.
  StartGated(/*staging_pages=*/24);
  std::vector<std::string> keys;
  std::vector<std::vector<char>> objects;
  for (int k = 0; k < 30; ++k) {
    keys.push_back("k" + std::to_string(k));
    objects.push_back(Aperiodic(kObject));
    objects.back()[0] = static_cast<char>(k);  // tell them apart
    ASSERT_TRUE(Put(backend_.get(), keys.back(), objects.back()));
  }
  const std::vector<ObjectExtent> wants(keys.size(), HeadAndTail(4096, kObject - 4096, kObject));

  size_t served = 0;
  std::vector<std::string> left = keys;
  for (int round = 0; round < 10 && !left.empty(); ++round) {
    auto got = ResolveExtents(left, std::vector<ObjectExtent>(left.size(), wants[0]));
    std::vector<std::string> busy;
    for (size_t j = 0; j < left.size(); ++j) {
      if (got[j].outcome == ResolveOutcome::kBusy) {
        busy.push_back(left[j]);
        continue;
      }
      ASSERT_TRUE(got[j].found) << left[j];
      EXPECT_EQ(got[j].pages.size(), 1u) << "8 KiB of split staging is one page";
      const size_t index = std::stoul(left[j].substr(1));
      EXPECT_EQ(Staged(got[j], 8192), Packed(objects[index], 4096, kObject - 4096));
      ++served;
    }
    EXPECT_LE(PagesInUse(), 12u) << "a split stage reserved the gap";
    if (round == 0) EXPECT_FALSE(busy.empty()) << "the batch was meant to exceed the budget";
    left = std::move(busy);
  }
  EXPECT_EQ(served, keys.size());
}

}  // namespace
}  // namespace mori::umbp
