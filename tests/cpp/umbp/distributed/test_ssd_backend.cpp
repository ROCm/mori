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
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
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

#include "umbp/common/fd_limit.h"
#include "umbp/distributed/peer/backend/instrumented_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/peer/backend/ssd_backend.h"
#include "umbp/distributed/peer/ssd/peer_ssd_manager.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/pool/tier_transition.h"
#include "umbp/distributed/transfer/composite_transfer_engine.h"
#include "umbp/distributed/transfer/local_copy_engine.h"
#include "umbp/distributed/transfer/posix_engine.h"
#include "umbp/local/tiers/segment/segment_format.h"
#include "umbp/local/tiers/tier_backend.h"
#include "umbp/storage/spdk/offset_allocator.hpp"
#ifdef UMBP_ENABLE_GDS
#include <hip/hip_runtime.h>

#include "umbp/distributed/transfer/gds_engine.h"
#include "umbp/distributed/transfer/hbm_copy_engine.h"
#endif

namespace mori::umbp {
namespace {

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
                    uint64_t ssd_capacity = 64ULL * 1024 * 1024) {
    SsdBackend::Config cfg;
    cfg.page_size = kPageSize;
    cfg.staging_pages = staging_pages;
    cfg.read_lease_ttl = read_lease_ttl;
    cfg.ssd.enabled = true;
    cfg.ssd.ssd.enabled = true;
    cfg.ssd.ssd.storage_dir = dir_.string();
    cfg.ssd.ssd.capacity_bytes = ssd_capacity;
    cfg.ssd.ssd.io.backend = UMBPIoBackend::Posix;  // avoid io_uring container flakiness

    auto owned = std::make_unique<SsdBackend>(std::move(cfg));
    backend_ = std::move(owned);
    EXPECT_TRUE(backend_->Init(&registrar_));
    return backend_.get();
  }

  // The full Put path a real writer takes: reserve a page, move bytes into it
  // through the transfer layer, commit.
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

  // The full Get path: resolve (which stages off the SSD), then move bytes out.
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

// ---------------------------------------------------------------------------
//  The design invariant
// ---------------------------------------------------------------------------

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

  // Which means the plain host engine claims its pairs, with nothing new added.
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

TEST_F(SsdBackendTest, AbortReturnsTheStagingPage) {
  SsdBackend* backend = Start(/*staging_pages=*/1);

  auto first = backend->BatchAllocate({AllocateRequest{"key-a", 1024}});
  ASSERT_EQ(first[0].outcome, AllocateOutcome::kSuccessAllocated);

  // The only page is taken, so a second reservation must report exhaustion.
  auto blocked = backend->BatchAllocate({AllocateRequest{"key-b", 1024}});
  EXPECT_EQ(blocked[0].outcome, AllocateOutcome::kFailedNoSpace);

  ASSERT_TRUE(backend->BatchAbort({first[0].slot_id})[0]);

  auto after = backend->BatchAllocate({AllocateRequest{"key-b", 1024}});
  EXPECT_EQ(after[0].outcome, AllocateOutcome::kSuccessAllocated);
}

// A full arena fails puts with NO_SPACE, and nothing else on the peer reports
// it: this counter (plus a sampled WARN) is the trace, and the reader-side
// staging_slot_full_reject does not move.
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

  // The single page is now leased, so a write cannot get one.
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

  auto resolved = backend->BatchResolve({"large-a", "large-b"}, false);
  ASSERT_EQ(resolved.size(), 2u);
  EXPECT_EQ(resolved[0].outcome, ResolveOutcome::kBusy);
  EXPECT_EQ(resolved[1].outcome, ResolveOutcome::kBusy);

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

// Local staging lives exactly as long as its holds, whatever the lease clock
// and the reaper say.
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

// The other half of #749: a staging span stayed claimed for the whole read
// lease however fast the read was.  A remote reader that reports back
// (ValidateReads with release) ends its lease there and then.  The leases here
// are a minute long, so only the report can free the one staging page.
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

// With UMBP_LOOKUP_LEASE_MS=0 a lookup leaves SSD's order alone too.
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

  // Put: allocate a staging page, move the payload in, commit (spills to SSD).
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

  // Read the file range straight into device memory through GdsEngine.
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

// A window of a 1 MiB object, widened to 4 KiB, is all that comes off the drive.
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

// A dropped extent hold frees its span at the next resolve, not at the next reaper sweep.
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

// A tier move writes the object into the SSD's file ahead of its commit. The commit's
// duration (what the latency buckets of the metrics decorator hold) has to carry that write:
// without it the SSD's write histogram shows only the sealing of the record.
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

// ---- What the SSD medium says a key takes (review finding 3) ----

// A tier that charges as a device written in whole blocks does (the SPDK tiers): the value
// rounded up to 4 KiB, the key nothing.  No SPDK, no device: only the charge is like theirs.
class BlockChargingTier final : public TierBackend {
 public:
  static constexpr uint32_t kBlock = 4096;
  explicit BlockChargingTier(size_t capacity)
      : TierBackend(StorageTier::LOCAL_SSD), capacity_(capacity) {}

  bool Write(const std::string& key, const void* data, size_t size) override {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = store_.find(key);
    const size_t before = it == store_.end() ? 0 : Charge(it->second.size());
    if (used_ - before + Charge(size) > capacity_) return false;
    store_[key].assign(static_cast<const char*>(data), static_cast<const char*>(data) + size);
    used_ = used_ - before + Charge(size);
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
    used_ -= Charge(it->second.size());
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
    return Charge(size);
  }

 private:
  static size_t Charge(size_t size) { return static_cast<size_t>(BlockChargedBytes(size, kBlock)); }

  mutable std::mutex mu_;
  std::unordered_map<std::string, std::string> store_;
  size_t used_ = 0;
  size_t capacity_;
};

uint64_t UsedBytesOf(const MediumBackend& backend) {
  const TierCapacity cap = backend.Capacity();
  return cap.total_bytes - cap.available_bytes;
}

// On a segment file a key takes a record: the prefix (header and key) and the padded value.
// The medium says that, for a value it is asked about and for a key it holds.
TEST_F(SsdBackendTest, SaysAKeyTakesARecordOfTheFile) {
  auto* backend = Start();
  for (const size_t size : {size_t{1}, size_t{4096}, size_t{4097}, size_t{60000}}) {
    const std::string key = "v" + std::to_string(size);
    const uint64_t before = UsedBytesOf(*backend);
    ASSERT_TRUE(Put(backend, key, Payload(size, 'a')));
    const uint64_t took = UsedBytesOf(*backend) - before;
    EXPECT_EQ(took, segment::RecordBytes(key.size(), size));
    EXPECT_EQ(backend->ChargedBytes(key, size), took) << size;
    const auto holding = backend->Holdings({key}).front();
    EXPECT_TRUE(holding.held);
    EXPECT_EQ(holding.charged_bytes, took) << size;
  }
  const auto absent = backend->Holdings({"absent"}).front();
  EXPECT_FALSE(absent.held);
  EXPECT_EQ(absent.charged_bytes, 0u);
}

// Over a tier that charges whole blocks of the value the medium says that, not a record of a
// file: a 4,096-byte value takes 4,096 bytes there, where a record is 8,192.
TEST_F(SsdBackendTest, SaysAKeyTakesWhatATierOfWholeBlocksCharges) {
  SsdBackend::Config cfg;
  cfg.page_size = kPageSize;
  cfg.staging_pages = 8;
  cfg.read_lease_ttl = std::chrono::milliseconds{500};
  cfg.ssd.enabled = true;  // the manager is handed in: only the switch is read
  backend_ = std::make_unique<SsdBackend>(
      std::move(cfg),
      std::make_unique<PeerSsdManager>(std::make_unique<BlockChargingTier>(64ULL * 1024 * 1024)),
      nullptr);
  ASSERT_TRUE(backend_->Init(&registrar_));
  auto* backend = backend_.get();
  for (const size_t size : {size_t{1}, size_t{4096}, size_t{4097}, size_t{60000}}) {
    const std::string key = "v" + std::to_string(size);
    const uint64_t before = UsedBytesOf(*backend);
    ASSERT_TRUE(Put(backend, key, Payload(size, 'a')));
    const uint64_t took = UsedBytesOf(*backend) - before;
    EXPECT_EQ(took, BlockChargedBytes(size, BlockChargingTier::kBlock));
    EXPECT_EQ(backend->ChargedBytes(key, size), took) << size;
    EXPECT_NE(took, segment::RecordBytes(key.size(), size)) << "not the file's record";
    EXPECT_EQ(backend->Holdings({key}).front().charged_bytes, took) << size;
  }
}

// ---- What an eviction offer of an SSD counts for ----

// An SSD medium whose own eviction order can be shut, so that a pass can free only the keys
// a ranking names: whatever goes then went by the ranking's word.
class ShutOrderSsd final : public SsdBackend {
 public:
  using SsdBackend::SsdBackend;
  std::atomic<bool> shut{false};
  std::vector<EvictionOffer> EvictionCandidates(size_t max_count) override {
    if (shut.load()) return {};
    return SsdBackend::EvictionCandidates(max_count);
  }
};

// How a pass is given the keys to free.
enum class Ranked {
  kNotAtAll,       // the medium's own order
  kInThePass,      // a ranking asked on the pass
  kBesideThePass,  // a ranking asked beside it, its answer taken by a later pass
  kWithheld,       // a ranking that has nothing to name
  kWithNoSizes,    // a ranking that names keys and no sizes
};

struct BlockReclaim {
  bool offers_are_the_charge = false;  // every offer of the medium's own order reads 8,192
  size_t keys_before_the_answer = 0;   // kBesideThePass: left by a pass while the answer waited
  size_t keys_left = 0;
  uint64_t used = 0;
  uint64_t sent_by_the_ranking = 0;  // LocalEvictionStats().master_keys
};

// 16 values of 4,097 bytes fill a tier of 4 KiB blocks (8,192 each), and half of it is to
// be freed.  With a ranking the medium's own order is shut: a key can go only if the
// ranking named it, so the outcome cannot be the own order's.  The ranking asked beside
// the pass is held back until a pass has run, then let go; later passes take its answer
// when it is there, however long that takes (no pass's wait decides the outcome).  It is
// held for 10 s at the most: one that is not let go by then names nothing and fails the
// test.  The figures are read once the passes' counters tell of every key that has gone:
// a pass adds to them as it ends, and the pool's own worker makes passes too.
BlockReclaim ReclaimHalfOfABlockTier(
    MemoryRegistrar* registrar, const std::function<bool(SsdBackend*, const std::string&)>& put,
    Ranked ranked) {
  constexpr size_t kCapacity = 16 * 8192;
  BlockReclaim out;
  SsdBackend::Config cfg;
  cfg.page_size = kPageSize;
  cfg.staging_pages = 8;
  cfg.ssd.enabled = true;  // the manager is handed in: only the switch is read
  auto owned = std::make_unique<ShutOrderSsd>(
      std::move(cfg),
      std::make_unique<PeerSsdManager>(std::make_unique<BlockChargingTier>(kCapacity)), nullptr);
  EXPECT_TRUE(owned->Init(registrar));
  ShutOrderSsd* ssd = owned.get();
  BackendRegistry registry;
  EXPECT_TRUE(registry.Register("ssd", std::move(owned)));
  std::promise<void> let_go;
  const std::shared_future<void> answer_may_come = let_go.get_future().share();
  // The ranking's own, so that it is there for as long as the pool may ask the ranking.
  struct Asked {
    std::atomic<bool> never_let_go{false};
    std::atomic<bool> answered{false};
  };
  const auto asked = std::make_shared<Asked>();
  PeerPool pool(&registry, MakeSingleBackendPolicy());
  std::vector<EvictionOffer> named;  // as a ranking names keys: with the value's size
  for (int i = 0; i < 16; ++i) {
    const std::string key = "b" + std::to_string(i);
    EXPECT_TRUE(put(ssd, key));
    named.push_back(EvictionOffer{key, ranked == Ranked::kWithNoSizes ? 0u : 4097u});
  }
  EXPECT_EQ(UsedBytesOf(*ssd), kCapacity);
  const auto offers = ssd->EvictionCandidates(16);
  out.offers_are_the_charge = offers.size() == 16;
  for (const auto& offer : offers) out.offers_are_the_charge &= offer.bytes == 8192;
  if (ranked != Ranked::kNotAtAll) {
    ssd->shut = true;
    pool.SetEvictionCandidateSource(
        [named, ranked, answer_may_come, asked](
            TierType, const std::string&, uint64_t) -> std::optional<std::vector<EvictionOffer>> {
          if (ranked == Ranked::kWithheld) return std::nullopt;
          // With no sizes one key is a pass's whole budget, and the tier is still over its
          // watermark: the keys are named to one pass, or the pool's own worker takes
          // another by the same answer when it next looks (100 ms on).
          if (ranked == Ranked::kWithNoSizes && asked->answered.exchange(true)) return std::nullopt;
          if (ranked == Ranked::kBesideThePass &&
              answer_may_come.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
            asked->never_let_go.store(true);
            return std::nullopt;
          }
          return named;
        },
        /*in_process=*/ranked != Ranked::kBesideThePass);
  }
  EXPECT_TRUE(pool.EnableLocalEviction(registry.BackendId(ssd), 0.9, 0.5));
  pool.RunLocalEvictionOnceForTest();
  out.keys_before_the_answer = ssd->OwnedKeyCount();
  let_go.set_value();
  if (ranked == Ranked::kBesideThePass) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2500);
    while (ssd->OwnedKeyCount() > 8 && std::chrono::steady_clock::now() < deadline) {
      pool.RunLocalEvictionOnceForTest();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  // A pass that ends has added to the counters, and passes run one at a time: this one
  // returns after any that the pool's worker was in (with half the tier free it frees
  // nothing itself).
  if (ranked == Ranked::kBesideThePass) pool.RunLocalEvictionOnceForTest();
  bool told_of_every_key = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  do {
    out.keys_left = ssd->OwnedKeyCount();
    out.used = UsedBytesOf(*ssd);
    const LocalEvictionMetrics passes = pool.LocalEvictionStats();
    out.sent_by_the_ranking = passes.master_keys;
    told_of_every_key = passes.keys == 16 - out.keys_left;
    if (!told_of_every_key) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  } while (!told_of_every_key && std::chrono::steady_clock::now() < deadline);
  EXPECT_TRUE(told_of_every_key) << "the passes' counters did not come to tell of the "
                                 << 16 - out.keys_left << " keys that went within 5 s: read with "
                                 << pool.LocalEvictionStats().keys;
  EXPECT_FALSE(asked->never_let_go.load())
      << "the ranking asked beside the pass waited 10 s and was not let go";
  return out;
}

// A pass frees the bytes in use over the low watermark, in the medium's charge, and adds up
// the bytes of the offers it takes: an offer has to count for what the medium charges for
// the key.  The SSD manager's own order offered the value's length (4,097 for 8,192: all 16
// keys went), and a ranking's offers were rounded up to the staging page (64 KiB: one key
// was the whole budget, 15 were left).  Eight keys go on each path, and with a ranking they
// are the eight it named.
TEST_F(SsdBackendTest, OffersAKeyForWhatTheTierCharges) {
  constexpr uint64_t kHalf = 8 * 8192;
  const auto put = [this](SsdBackend* ssd, const std::string& key) {
    return Put(ssd, key, Payload(4097, 's'));
  };
  {
    const BlockReclaim own = ReclaimHalfOfABlockTier(&registrar_, put, Ranked::kNotAtAll);
    EXPECT_TRUE(own.offers_are_the_charge);
    EXPECT_EQ(own.keys_left, 8u);
    EXPECT_EQ(own.used, kHalf);
    EXPECT_EQ(own.sent_by_the_ranking, 0u);
  }
  for (const Ranked ranked : {Ranked::kInThePass, Ranked::kBesideThePass}) {
    const BlockReclaim r = ReclaimHalfOfABlockTier(&registrar_, put, ranked);
    SCOPED_TRACE(ranked == Ranked::kInThePass ? "asked on the pass" : "asked beside the pass");
    EXPECT_EQ(r.keys_left, 8u);
    EXPECT_EQ(r.used, kHalf);
    EXPECT_EQ(r.sent_by_the_ranking, 8u) << "the keys did not go by the ranking's word";
    if (ranked == Ranked::kBesideThePass) {
      EXPECT_EQ(r.keys_before_the_answer, 16u) << "a key went before the ranking answered";
    }
  }
  {
    // The check on the two cases above: with nothing named and the own order shut, nothing
    // goes.  They did not pass by the medium's own order.
    const BlockReclaim none = ReclaimHalfOfABlockTier(&registrar_, put, Ranked::kWithheld);
    EXPECT_EQ(none.keys_left, 16u);
    EXPECT_EQ(none.used, 2 * kHalf);
    EXPECT_EQ(none.sent_by_the_ranking, 0u);
  }
  {
    // Unchanged: a key the ranking gives no size for counts as one page of the medium, which
    // for an SSD is its staging page.  One key is the whole budget here.
    const BlockReclaim blind = ReclaimHalfOfABlockTier(&registrar_, put, Ranked::kWithNoSizes);
    EXPECT_EQ(blind.keys_left, 15u);
    EXPECT_EQ(blind.sent_by_the_ranking, 1u);
  }
}

// The SPDK tiers ask their allocator for the value in whole device blocks (SpdkSsdTier::AlignUp
// is BlockChargedBytes, and the proxy's client reads the block size the daemon publishes), and
// the allocator's allocated bytes, which are those tiers' used bytes, move by what was asked.
// The real allocator, no device and no daemon: the arithmetic only.
TEST(SsdBackendCharge, TheBlockChargeIsWhatTheOffsetAllocatorCounts) {
  for (const uint32_t block : {512u, 4096u}) {
    auto allocator = ::umbp::offset_allocator::OffsetAllocator::createAligned(0, 1ULL << 30, block);
    ASSERT_NE(allocator, nullptr);
    std::vector<::umbp::offset_allocator::OffsetAllocationHandle> held;
    for (const uint64_t size :
         {uint64_t{1}, uint64_t{511}, uint64_t{512}, uint64_t{513}, uint64_t{4095}, uint64_t{4096},
          uint64_t{4097}, uint64_t{120000}, (uint64_t{2} << 20) + 1}) {
      const uint64_t charge = BlockChargedBytes(size, block);
      EXPECT_EQ(charge % block, 0u) << size;
      EXPECT_GE(charge, size);
      EXPECT_LT(charge, size + block);
      const uint64_t before = allocator->get_metrics().allocated_size_;
      auto handle = allocator->allocate(charge);
      ASSERT_TRUE(handle.has_value()) << size;
      EXPECT_EQ(allocator->get_metrics().allocated_size_ - before, charge)
          << "block " << block << ", value " << size;
      held.push_back(std::move(*handle));
    }
  }
  EXPECT_EQ(BlockChargedBytes(4096, 0), 4096u) << "no block: the value's own bytes";
}

}  // namespace
}  // namespace mori::umbp
