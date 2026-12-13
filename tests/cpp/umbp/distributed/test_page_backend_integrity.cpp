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

// PageBackend integrity, the owner's half: a commit that carries the writer's
// checksum is checked against what landed and stored with it, a resolve hands
// it to the reader, and VerifyCopies checks a copy on request.  Fault injection
// flips a bit in a committed object's page, the way bad memory or a stray
// write would, and checks that VerifyCopies withdraws the copy -- a miss on
// every later read, a REMOVE for the master, a counted and logged mismatch --
// while its neighbours stay, and that its pages wait for whoever still reads
// them.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "umbp/common/checksum.h"
#include "umbp/common/config.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/peer/backend/instrumented_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/range_map.h"

namespace mori::umbp {
namespace {

constexpr uint64_t kPage = 4096;
// Two full pages and a partial third: the last page's tail is not the object's.
constexpr size_t kValueSize = 2 * kPage + 100;

std::unique_ptr<PageBackend> MakeHostBackend(
    std::chrono::milliseconds read_lease_ttl = std::chrono::milliseconds{500}) {
  PageBackend::OwnershipConfig cfg;
  cfg.buffer_sizes = {64 * kPage};
  auto backend = std::make_unique<PageBackend>(TierType::DRAM, kPage, cfg,
                                               /*pending_ttl=*/std::chrono::seconds(30),
                                               read_lease_ttl,
                                               /*reaper_interval=*/std::chrono::milliseconds(10));
  return backend->Init(nullptr) ? std::move(backend) : nullptr;
}

std::vector<uint8_t> Value(uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(kValueSize);
  for (auto& b : v) b = static_cast<uint8_t>(rng());
  return v;
}

uint8_t* PageBytes(PageBackend& backend, const PageLocation& page) {
  return static_cast<uint8_t*>(backend.BufferRef(page.buffer_index).host_ptr) +
         PageOffset(page, kPage);
}

void Land(PageBackend& backend, const std::vector<PageLocation>& pages,
          const std::vector<uint8_t>& value) {
  for (size_t i = 0; i < pages.size(); ++i) {
    std::memcpy(PageBytes(backend, pages[i]), value.data() + i * kPage,
                LogicalPageBytes(i, pages.size(), kPage, value.size()));
  }
}

// Allocate, write `value` the way a writer's RDMA would, commit -- with the
// checksum a writer that checksums would send, unless `with_checksum` is false.
void Put(PageBackend& backend, const std::string& key, const std::vector<uint8_t>& value,
         std::vector<PageLocation>* pages, bool with_checksum = true) {
  auto alloc = backend.BatchAllocate({AllocateRequest{key, value.size()}}).front();
  ASSERT_EQ(alloc.outcome, AllocateOutcome::kSuccessAllocated);
  Land(backend, alloc.pages, value);
  std::optional<uint32_t> checksum;
  if (with_checksum) checksum = ObjectChecksum(key, value.data(), value.size());
  ASSERT_TRUE(backend.BatchCommit({CommitRequest{alloc.slot_id, key, checksum}}).front().success);
  *pages = alloc.pages;
}

void FlipBit(PageBackend& backend, const std::vector<PageLocation>& pages, size_t bit) {
  PageBytes(backend, pages[(bit / 8) / kPage])[(bit / 8) % kPage] ^=
      static_cast<uint8_t>(1u << (bit % 8));
}

uint64_t Event(const PageBackend& backend, const std::string& name) {
  for (const auto& sample : backend.SampleMetrics()) {
    if (std::string(sample.name) != MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL) continue;
    for (const auto& [label, value] : sample.labels) {
      if (label == "event" && value == name) return sample.value;
    }
  }
  return 0;
}

bool Found(const ResolvedEntry& entry) {
  return EffectiveResolveOutcome(entry) == ResolveOutcome::kFound;
}

size_t RemovesFor(PageBackend& backend, const std::string& key) {
  size_t n = 0;
  for (const auto& event : backend.DrainPendingEvents()) {
    if (event.kind == KvEvent::Kind::REMOVE && event.key == key) ++n;
  }
  return n;
}

uint64_t Available(const PageBackend& backend) { return backend.Capacity().available_bytes; }

// The reaper runs every 10 ms; give it far longer than that before failing.
bool WaitForAvailable(const PageBackend& backend, uint64_t bytes) {
  for (int i = 0; i < 500; ++i) {
    if (Available(backend) >= bytes) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// Every way of resolving hands out the writer's checksum, and none of them
// reads the bytes: checking is the reader's job.
TEST(PageBackendIntegrity, ResolveHandsOutTheStoredChecksum) {
  auto backend = MakeHostBackend();
  ASSERT_NE(backend, nullptr);
  const auto value = Value(1);
  const uint32_t good = ObjectChecksum("a", value.data(), value.size());
  std::vector<PageLocation> pages, plain;
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "a", value, &pages));
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "p", Value(2), &plain, /*with_checksum=*/false));
  EXPECT_EQ(Event(*backend, "checksum_put"), 1u);

  for (ResolveReader reader : {ResolveReader::kLocal, ResolveReader::kRemote}) {
    auto got = backend->BatchResolve({"a", "p"}, false, false, reader);
    ASSERT_TRUE(Found(got[0]));
    EXPECT_EQ(got[0].checksum, good);
    ASSERT_TRUE(Found(got[1]));
    EXPECT_FALSE(got[1].checksum);
  }
  EXPECT_EQ(backend->Resolve("a").checksum, good);
  EXPECT_EQ(Event(*backend, "checksum_verify_ok"), 0u);

  // A bad copy still resolves, with the checksum that gives it away.
  FlipBit(*backend, pages, 5);
  auto got = backend->BatchResolve({"a"}, false, false, ResolveReader::kLocal);
  ASSERT_TRUE(Found(got[0]));
  EXPECT_EQ(got[0].checksum, good);
}

// The acceptance case: a flipped bit in one object of a batch.  That copy is
// withdrawn -- a miss on the next read, the master told, the mismatch counted
// -- and its neighbours stay.
TEST(PageBackendIntegrity, VerifyCopiesWithdrawsABadCopy) {
  auto backend = MakeHostBackend();
  ASSERT_NE(backend, nullptr);
  std::vector<PageLocation> pa, pb, pc;
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "a", Value(1), &pa));
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "b", Value(2), &pb));
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "c", Value(3), &pc));
  backend->DrainPendingEvents();
  const uint64_t before = Available(*backend);

  FlipBit(*backend, pb, 8 * kPage + 3);  // in the partial last page
  EXPECT_EQ(backend->VerifyCopies({"a", "b", "c"}, {0, 0, 0}),
            (std::vector<CopyCheck>{CopyCheck::kIntact, CopyCheck::kWithdrawn,
                                    CopyCheck::kIntact}));
  EXPECT_EQ(Event(*backend, "checksum_verify_ok"), 2u);
  EXPECT_EQ(Event(*backend, "checksum_verify_mismatch"), 1u);
  EXPECT_FALSE(backend->Contains("b"));
  EXPECT_TRUE(backend->Contains("a"));
  EXPECT_EQ(RemovesFor(*backend, "b"), 1u);
  // Nobody holds it: freed at once.
  EXPECT_EQ(Available(*backend), before + pb.size() * kPage);

  // Gone for every later reader; not counted twice.
  EXPECT_FALSE(Found(backend->BatchResolve({"b"}, false, false, ResolveReader::kLocal)[0]));
  EXPECT_EQ(backend->VerifyCopies({"b"}, {0}), std::vector<CopyCheck>{CopyCheck::kGone});
  EXPECT_EQ(Event(*backend, "checksum_verify_mismatch"), 1u);

  // The key can be written again, and the new copy verifies.
  std::vector<PageLocation> pb2;
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "b", Value(4), &pb2));
  EXPECT_EQ(backend->VerifyCopies({"b"}, {0}), std::vector<CopyCheck>{CopyCheck::kIntact});
}

// Every bit position of the object is covered, the key bytes included by way
// of the checksum's definition.
TEST(PageBackendIntegrity, EveryPageIsCovered) {
  auto backend = MakeHostBackend();
  ASSERT_NE(backend, nullptr);
  const std::vector<size_t> bits = {0, 8 * kPage - 1, 8 * kPage, 16 * kPage + 7,
                                    8 * kValueSize - 1};
  for (size_t i = 0; i < bits.size(); ++i) {
    const std::string key = "k" + std::to_string(i);
    std::vector<PageLocation> pages;
    ASSERT_NO_FATAL_FAILURE(Put(*backend, key, Value(static_cast<uint32_t>(10 + i)), &pages));
    FlipBit(*backend, pages, bits[i]);
    EXPECT_EQ(backend->VerifyCopies({key}, {0}), std::vector<CopyCheck>{CopyCheck::kWithdrawn})
        << "bit " << bits[i];
  }
  EXPECT_EQ(Event(*backend, "checksum_verify_mismatch"), bits.size());
}

// A generation names one copy: a reader's report about a copy since replaced
// says nothing about the copy held now.
TEST(PageBackendIntegrity, VerifyCopiesChecksOnlyTheCopyNamed) {
  auto backend = MakeHostBackend();
  ASSERT_NE(backend, nullptr);
  std::vector<PageLocation> pages;
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "a", Value(1), &pages));
  const uint64_t generation = backend->Resolve("a").generation;
  ASSERT_NE(generation, 0u);
  FlipBit(*backend, pages, 11);
  EXPECT_EQ(backend->VerifyCopies({"a"}, {generation + 1}),
            std::vector<CopyCheck>{CopyCheck::kGone});
  EXPECT_TRUE(backend->Contains("a"));
  EXPECT_EQ(backend->VerifyCopies({"a"}, {generation}),
            std::vector<CopyCheck>{CopyCheck::kWithdrawn});
}

// A remote reader may still be reading the pages when the copy is found bad:
// it stops resolving at once, but its pages wait out the lease.
TEST(PageBackendIntegrity, RemoteLeaseKeepsWithdrawnPagesUntilItLapses) {
  const auto lease = std::chrono::milliseconds{300};
  auto backend = MakeHostBackend(lease);
  ASSERT_NE(backend, nullptr);
  std::vector<PageLocation> pages;
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "a", Value(1), &pages));
  const uint64_t before = Available(*backend);

  ASSERT_TRUE(Found(backend->BatchResolve({"a"}, false, false, ResolveReader::kRemote)[0]));
  FlipBit(*backend, pages, 5);
  EXPECT_EQ(backend->VerifyCopies({"a"}, {0}), std::vector<CopyCheck>{CopyCheck::kWithdrawn});
  EXPECT_FALSE(backend->Contains("a"));
  EXPECT_EQ(Available(*backend), before);  // the resolve's lease covers them
  EXPECT_TRUE(WaitForAvailable(*backend, before + pages.size() * kPage));
}

// A local reader that resolved the copy before it went bad still holds it.
TEST(PageBackendIntegrity, LocalHoldKeepsWithdrawnPagesUntilReleased) {
  auto backend = MakeHostBackend();
  ASSERT_NE(backend, nullptr);
  std::vector<PageLocation> pages;
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "a", Value(1), &pages));
  const uint64_t before = Available(*backend);

  auto earlier = backend->BatchResolve({"a"}, false, false, ResolveReader::kLocal);
  ASSERT_TRUE(Found(earlier[0]));
  FlipBit(*backend, pages, 77);
  EXPECT_EQ(backend->VerifyCopies({"a"}, {0}), std::vector<CopyCheck>{CopyCheck::kWithdrawn});
  EXPECT_EQ(Available(*backend), before);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(Available(*backend), before);  // reaper ran; the hold still stands

  earlier.clear();
  EXPECT_TRUE(WaitForAvailable(*backend, before + pages.size() * kPage));
}

// Evict refuses a pinned key; a withdrawn copy must not free a migration's
// source pages from under it either.
TEST(PageBackendIntegrity, MigrationPinKeepsWithdrawnPagesUntilReleased) {
  auto backend = MakeHostBackend();
  ASSERT_NE(backend, nullptr);
  std::vector<PageLocation> pages;
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "a", Value(1), &pages));
  const uint64_t before = Available(*backend);

  ResolvedEntry pinned;
  ASSERT_TRUE(backend->AcquireMigrationRead("a", &pinned, false));
  FlipBit(*backend, pages, 9);
  EXPECT_EQ(backend->VerifyCopies({"a"}, {0}), std::vector<CopyCheck>{CopyCheck::kWithdrawn});
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(Available(*backend), before);

  backend->ReleaseMigrationRead("a");
  EXPECT_TRUE(WaitForAvailable(*backend, before + pages.size() * kPage));
}

// A move that finds its source bad withdraws it; through the metrics decorator
// that is announced as a change, as VerifyCopies' withdrawals are.
TEST(PageBackendIntegrity, AWithdrawnMoveSourceIsAnnounced) {
  auto inner = MakeHostBackend();
  ASSERT_NE(inner, nullptr);
  PageBackend* page = inner.get();
  auto backend = MakeInstrumentedBackend(std::move(inner));
  std::vector<std::string> changed;
  backend->SetChangeHook([&changed](const std::vector<std::string>& keys) {
    changed.insert(changed.end(), keys.begin(), keys.end());
  });
  std::vector<PageLocation> pages;
  ASSERT_NO_FATAL_FAILURE(Put(*page, "a", Value(1), &pages));
  changed.clear();

  FlipBit(*page, pages, 21);
  ResolvedEntry entry;
  EXPECT_FALSE(backend->AcquireMigrationRead("a", &entry, false));
  EXPECT_FALSE(backend->Contains("a"));
  EXPECT_EQ(changed, std::vector<std::string>{"a"});

  // A key that was never there is no change.
  changed.clear();
  EXPECT_FALSE(backend->AcquireMigrationRead("absent", &entry, false));
  EXPECT_TRUE(changed.empty());
}

// An owner-pull put publishes through FinishOwnerPull, not BatchCommit, and is
// held to the writer's checksum the same way.
TEST(PageBackendIntegrity, OwnerPullCommitChecksTheWritersChecksum) {
  auto backend = MakeHostBackend();
  ASSERT_NE(backend, nullptr);
  const auto value = Value(1);
  const uint32_t good = ObjectChecksum("a", value.data(), value.size());
  for (bool match : {false, true}) {
    auto alloc = backend->BatchAllocate({AllocateRequest{"a", value.size()}}).front();
    ASSERT_EQ(alloc.outcome, AllocateOutcome::kSuccessAllocated);
    ASSERT_TRUE(backend->BeginOwnerPull(alloc.slot_id));
    Land(*backend, alloc.pages, value);
    EXPECT_EQ(backend->FinishOwnerPull(alloc.slot_id, "a", /*copied=*/true,
                                       match ? good : good ^ 1u)
                  .success,
              match);
    EXPECT_EQ(backend->Contains("a"), match);
  }
  EXPECT_EQ(Event(*backend, "checksum_commit_mismatch"), 1u);
  EXPECT_EQ(Event(*backend, "checksum_put"), 1u);
  EXPECT_EQ(backend->Resolve("a").checksum, good);
}

// A commit that names the checksum its bytes must have (a writer's, or a tier
// move's source) publishes only if they do.
TEST(PageBackendIntegrity, CommitChecksTheExpectedChecksum) {
  auto backend = MakeHostBackend();
  ASSERT_NE(backend, nullptr);
  const uint64_t before = Available(*backend);
  for (bool match : {false, true}) {
    const auto value = Value(1);
    const uint32_t good = ObjectChecksum("a", value.data(), value.size());
    auto alloc = backend->BatchAllocate({AllocateRequest{"a", value.size()}}).front();
    ASSERT_EQ(alloc.outcome, AllocateOutcome::kSuccessAllocated);
    Land(*backend, alloc.pages, value);
    backend->DrainPendingEvents();
    const bool ok =
        backend->BatchCommit({CommitRequest{alloc.slot_id, "a", match ? good : good ^ 1u}})
            .front()
            .success;
    EXPECT_EQ(ok, match);
    EXPECT_EQ(backend->Contains("a"), match);
    if (!match) {
      EXPECT_EQ(Available(*backend), before);  // the slot's pages are back
      EXPECT_TRUE(backend->DrainPendingEvents().empty());
    }
  }
  EXPECT_EQ(Event(*backend, "checksum_commit_mismatch"), 1u);
}

// A commit without a checksum (a writer with checksums off, or an old one)
// costs nothing and stores none: nothing to check the copy against later.
TEST(PageBackendIntegrity, CommitWithoutChecksumStoresNone) {
  auto backend = MakeHostBackend();
  ASSERT_NE(backend, nullptr);
  std::vector<PageLocation> pages;
  ASSERT_NO_FATAL_FAILURE(Put(*backend, "a", Value(1), &pages, /*with_checksum=*/false));
  FlipBit(*backend, pages, 3);
  EXPECT_EQ(backend->VerifyCopies({"a"}, {0}), std::vector<CopyCheck>{CopyCheck::kUnchecked});
  EXPECT_TRUE(Found(backend->BatchResolve({"a"}, false, false, ResolveReader::kLocal)[0]));
  EXPECT_EQ(Event(*backend, "checksum_put"), 0u);
  EXPECT_EQ(Event(*backend, "checksum_verify_unchecked"), 1u);
}

// A medium whose bytes this host cannot read keeps the checksum a commit
// brought, unchecked, so the object still has one to hand on.
TEST(PageBackendIntegrity, UnreadableTargetKeepsTheCarriedChecksum) {
  PageBackend::TierConfig cfg;
  cfg.buffer_sizes = {16 * kPage};
  cfg.buffer_descs = {{0xA0}};
  PageBackend backend(TierType::DRAM, kPage, cfg, std::chrono::seconds(30));
  auto alloc = backend.BatchAllocate({AllocateRequest{"a", kValueSize}}).front();
  ASSERT_EQ(alloc.outcome, AllocateOutcome::kSuccessAllocated);
  ASSERT_TRUE(backend.BatchCommit({CommitRequest{alloc.slot_id, "a", 0x1234u}}).front().success);
  ResolvedEntry moved;
  ASSERT_TRUE(backend.AcquireMigrationRead("a", &moved, false));
  EXPECT_EQ(moved.checksum, 0x1234u);
  backend.ReleaseMigrationRead("a");
  EXPECT_EQ(backend.BatchResolve({"a"}, false, false, ResolveReader::kLocal)[0].checksum, 0x1234u);

  // ...and a copy it cannot read is reported unchecked, never corrupt.
  EXPECT_EQ(backend.VerifyCopies({"a"}, {0}), std::vector<CopyCheck>{CopyCheck::kUnchecked});
  EXPECT_TRUE(backend.Contains("a"));
  EXPECT_EQ(Event(backend, "checksum_verify_mismatch"), 0u);
}

}  // namespace
}  // namespace mori::umbp
