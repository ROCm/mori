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
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "umbp/l1/l1_pool.h"
#include "umbp/l1/l1_service.h"
#include "umbp_l1.grpc.pb.h"

namespace mori::umbp::l1 {
namespace {

// Host memory that remembers each pool's base, so a test can play the engine
// writing into its slots.
class RecordingApi final : public MemoryApi {
 public:
  bool Allocate(int device, uint64_t bytes, void** base, ExportedMemory* exported,
                std::string* error) override {
    if (!host_->Allocate(device, bytes, base, exported, error)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    ++allocations;
    allocated_.insert(*base);
    bases[device] = static_cast<uint8_t*>(*base);
    return true;
  }
  void Free(int device, void* base, uint64_t bytes) override {
    if (on_free) on_free(device);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++frees;
      // Memory this api did not allocate is its owner's to free, not ours.
      if (allocated_.erase(base) == 0) {
        ++foreign_frees;
        return;
      }
    }
    host_->Free(device, base, bytes);
  }
  bool Import(int device, const std::string& handle, uint64_t offset, void** base, void** mapped,
              std::string* error) override {
    if (!host_->Import(device, handle, offset, base, mapped, error)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    bases[device] = static_cast<uint8_t*>(*base);
    return true;
  }
  void Unimport(int device, void* mapped) override {
    ++unimports;
    host_->Unimport(device, mapped);
  }
  bool Copy(int dst_device, void* dst, int src_device, const void* src, uint64_t bytes,
            std::string* error) override {
    ++copies;
    if (fail_copies) {
      *error = "injected";
      return false;
    }
    return host_->Copy(dst_device, dst, src_device, src, bytes, error);
  }

  bool Synchronize(int device, std::string* error) override {
    ++synchronizes;
    if (on_synchronize) on_synchronize(device);
    if (device == fail_drain_device) {
      *error = "injected unknown completion";
      return false;
    }
    return host_->Synchronize(device, error);
  }

  std::map<int, uint8_t*> bases;
  // Counted from several threads: a pool's parts copy side by side.
  std::atomic<int> copies{0};
  std::atomic<int> synchronizes{0};
  int frees = 0;
  int unimports = 0;
  int allocations = 0;
  int foreign_frees = 0;  // Free of memory Allocate never returned
  bool fail_copies = false;
  int fail_drain_device = -1;
  std::function<void(int)> on_synchronize;
  std::function<void(int)> on_free;

 private:
  std::mutex mutex_;
  std::set<void*> allocated_;
  std::shared_ptr<MemoryApi> host_ = MakeHostMemoryApi();
};

constexpr uint32_t kSlots = 8;
constexpr uint64_t kUnitA = 16;
constexpr uint64_t kUnitB = 4;
constexpr uint64_t kBytes = kSlots * (kUnitA + kUnitB);

Layout TestLayout() {
  Layout layout;
  layout.num_slots = kSlots;
  layout.regions = {Region{0, kUnitA}, Region{kSlots * kUnitA, kUnitB}};
  return layout;
}

class L1PoolTest : public ::testing::Test {
 protected:
  void SetUp() override {
    api = std::make_shared<RecordingApi>();
    manager = std::make_unique<PoolManager>(api);
    BringPools();
  }

  // Pools p0 and p1 of group "g", attached, bound and opened.
  void BringPools() {
    for (int device : {0, 1}) {
      const std::string id = "p" + std::to_string(device);
      ASSERT_TRUE(manager->Attach(id, "g", device, kBytes).status.ok);
      ASSERT_TRUE(manager->BindLayout(id, TestLayout()).ok);
      ASSERT_EQ(manager->Open(id).num_slots, kSlots);
    }
  }

  // Write a recognisable pattern into both regions of a slot.
  void Fill(int device, uint32_t slot, uint8_t value) {
    std::memset(api->bases[device] + slot * kUnitA, value, kUnitA);
    std::memset(api->bases[device] + kSlots * kUnitA + slot * kUnitB, value + 100, kUnitB);
  }
  bool Holds(int device, uint32_t slot, uint8_t value) {
    const uint8_t* a = api->bases[device] + slot * kUnitA;
    const uint8_t* b = api->bases[device] + kSlots * kUnitA + slot * kUnitB;
    for (uint64_t i = 0; i < kUnitA; ++i) {
      if (a[i] != value) return false;
    }
    for (uint64_t i = 0; i < kUnitB; ++i) {
      if (b[i] != static_cast<uint8_t>(value + 100)) return false;
    }
    return true;
  }

  // Allocate, fill, publish and release `keys` in pool p<device>.
  std::vector<uint32_t> Cache(int device, const std::vector<std::string>& keys, uint8_t first) {
    const std::string id = "p" + std::to_string(device);
    AllocateResult got = manager->Allocate(id, static_cast<uint32_t>(keys.size()));
    EXPECT_EQ(got.slots.size(), keys.size());
    std::vector<Op> ops;
    for (size_t i = 0; i < keys.size(); ++i) {
      Fill(device, got.slots[i], static_cast<uint8_t>(first + i));
      ops.push_back(Op{OpKind::kPublish, got.slots[i], keys[i]});
    }
    for (uint32_t slot : got.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
    EXPECT_TRUE(manager->Apply(id, ops).ok);
    return got.slots;
  }

  PoolStats StatsOf(const std::string& id) {
    for (const PoolStats& stats : manager->Stats()) {
      if (stats.pool_id == id) return stats;
    }
    return PoolStats{};
  }

  std::shared_ptr<RecordingApi> api;
  std::unique_ptr<PoolManager> manager;
};

TEST_F(L1PoolTest, AllocatesLowestVacantFirstAndStopsWhenFull) {
  AllocateResult first = manager->Allocate("p0", 3);
  EXPECT_EQ(first.slots, (std::vector<uint32_t>{0, 1, 2}));
  EXPECT_TRUE(first.evicted_keys.empty());
  AllocateResult rest = manager->Allocate("p0", 100);
  EXPECT_EQ(rest.slots.size(), kSlots - 3);
  EXPECT_TRUE(manager->Allocate("p0", 1).slots.empty());
  EXPECT_EQ(StatsOf("p0").held, kSlots);
}

TEST_F(L1PoolTest, ReleasedKeylessSlotIsVacantAgain) {
  AllocateResult got = manager->Allocate("p0", 2);
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kRelease, got.slots[1], ""}}).ok);
  EXPECT_EQ(manager->Allocate("p0", 1).slots, (std::vector<uint32_t>{1}));
}

TEST_F(L1PoolTest, EvictsCachedContentColdestFirstOnlyAfterVacantRunsOut) {
  Cache(0, {"a", "b"}, 1);  // slots 0, 1 cached; a released before b
  AllocateResult vacant = manager->Allocate("p0", kSlots - 2);
  EXPECT_TRUE(vacant.evicted_keys.empty());
  AllocateResult evicting = manager->Allocate("p0", 1);
  EXPECT_EQ(evicting.slots, (std::vector<uint32_t>{0}));
  EXPECT_EQ(evicting.evicted_keys, (std::vector<std::string>{"a"}));
  EXPECT_EQ(StatsOf("p0").evicted, 1u);
}

TEST_F(L1PoolTest, KeepCopiesEvictsWhatAnotherPoolAlsoHoldsBeforeTheColdestSlot) {
  manager->SetEvictionPolicy(/*keep_copies=*/1);
  Cache(0, {"only", "spare"}, 1);                               // "only" is the colder of the two
  ASSERT_EQ(manager->Fetch("p1", {"spare"}).slots.size(), 1u);  // p1 holds "spare" as well
  manager->Allocate("p0", kSlots - 2);
  // The copy p1 also has goes first, although "only" is colder.
  EXPECT_EQ(manager->Allocate("p0", 1).evicted_keys, (std::vector<std::string>{"spare"}));
  // p1's is the last copy of "spare" now, and p1 has nothing else to give up.
  manager->Allocate("p1", kSlots - 1);
  EXPECT_EQ(manager->Allocate("p1", 1).evicted_keys, (std::vector<std::string>{"spare"}));
  // No spare copy left in p0 either: coldest first, as without the policy.
  EXPECT_EQ(manager->Allocate("p0", 1).evicted_keys, (std::vector<std::string>{"only"}));
}

TEST_F(L1PoolTest, KeepCopiesReachesASpareCopyBehindARunOfLastCopies) {
  manager->SetEvictionPolicy(/*keep_copies=*/1);
  Cache(0, {"a", "b", "c", "spare"}, 1);  // a prefix nobody else holds, then one that p1 copies
  ASSERT_EQ(manager->Fetch("p1", {"spare"}).slots.size(), 1u);
  manager->Allocate("p0", kSlots - 4);
  EXPECT_EQ(manager->Allocate("p0", 1).evicted_keys, (std::vector<std::string>{"spare"}));
  // With no spare copy left the last copies go, oldest first.
  EXPECT_EQ(manager->Allocate("p0", 3).evicted_keys, (std::vector<std::string>{"a", "b", "c"}));
}

TEST_F(L1PoolTest, KeepCopiesTakesALastCopyThatAnotherPoolHasSinceCopied) {
  manager->SetEvictionPolicy(/*keep_copies=*/1);
  Cache(0, {"x", "y", "spare"}, 1);
  ASSERT_EQ(manager->Fetch("p1", {"spare"}).slots.size(), 1u);
  manager->Allocate("p0", kSlots - 3);
  // Passes over "x" and "y", the last copies, to take "spare".
  EXPECT_EQ(manager->Allocate("p0", 1).evicted_keys, (std::vector<std::string>{"spare"}));
  // p1 copies "y": p0's copy of it is spare now and goes before the older "x".
  ASSERT_EQ(manager->Fetch("p1", {"y"}).slots.size(), 1u);
  EXPECT_EQ(manager->Allocate("p0", 1).evicted_keys, (std::vector<std::string>{"y"}));
  EXPECT_EQ(manager->Allocate("p0", 1).evicted_keys, (std::vector<std::string>{"x"}));
}

TEST_F(L1PoolTest, KeepTwoCopiesTreatsTheSecondCopyAsWorthKeeping) {
  manager->SetEvictionPolicy(/*keep_copies=*/2);
  Cache(0, {"only", "pair"}, 1);
  ASSERT_EQ(manager->Fetch("p1", {"pair"}).slots.size(), 1u);
  manager->Allocate("p0", kSlots - 2);
  // Two pools hold "pair": neither copy is spare, so the coldest slot goes.
  EXPECT_EQ(manager->Allocate("p0", 1).evicted_keys, (std::vector<std::string>{"only"}));
}

TEST_F(L1PoolTest, KeepCopiesKeepsTheCopyJustFetchedAndGivesUpTheSourcesCopy) {
  manager->SetEvictionPolicy(/*keep_copies=*/1);
  Cache(1, {"own"}, 50);
  Cache(0, {"k"}, 1);
  ASSERT_EQ(manager->Fetch("p1", {"k"}).slots.size(), 1u);
  // p1's copy of "k" was fetched for a request that is about to use it: it is
  // the one to keep, so p1 gives up its older content instead.
  manager->Allocate("p1", kSlots - 2);
  EXPECT_EQ(manager->Allocate("p1", 1).evicted_keys, (std::vector<std::string>{"own"}));
  // p0's copy is the spare one, however recently p0 released it.
  manager->Allocate("p0", kSlots - 1);
  EXPECT_EQ(manager->Allocate("p0", 1).evicted_keys, (std::vector<std::string>{"k"}));
}

TEST_F(L1PoolTest, KeepCopiesTreatsTheCopyAnEngineLastTookAsTheOneToKeep) {
  manager->SetEvictionPolicy(/*keep_copies=*/1);
  const std::vector<uint32_t> source = Cache(0, {"k"}, 1);
  ASSERT_EQ(manager->Fetch("p1", {"k"}).slots.size(), 1u);
  // p0 serves the next request from its own copy: that one is the newest again.
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kHold, source[0], ""}}).ok);
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kRelease, source[0], ""}}).ok);
  manager->Allocate("p1", kSlots - 1);
  EXPECT_EQ(manager->Allocate("p1", 1).evicted_keys, (std::vector<std::string>{"k"}));
  EXPECT_EQ(StatsOf("p0").cached, 1u);
}

TEST_F(L1PoolTest, AskingAheadOfNeedDoesNotEvict) {
  Cache(0, {"a", "b"}, 1);
  manager->Allocate("p0", kSlots - 3);  // one vacant slot left
  // Four wanted, one needed: the vacant slot only.
  AllocateResult ahead = manager->Allocate("p0", 4, 1);
  EXPECT_EQ(ahead.slots.size(), 1u);
  EXPECT_TRUE(ahead.evicted_keys.empty());
  // Four wanted, two needed, none vacant: exactly two evictions.
  AllocateResult needed = manager->Allocate("p0", 4, 2);
  EXPECT_EQ(needed.slots.size(), 2u);
  EXPECT_EQ(needed.evicted_keys, (std::vector<std::string>{"a", "b"}));
}

TEST_F(L1PoolTest, HeldCachedSlotIsNotEvicted) {
  std::vector<uint32_t> slots = Cache(0, {"a", "b"}, 1);
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kHold, slots[0], ""}}).ok);
  manager->Allocate("p0", kSlots - 2);
  AllocateResult evicting = manager->Allocate("p0", 2);
  EXPECT_EQ(evicting.slots, (std::vector<uint32_t>{slots[1]}));
  EXPECT_EQ(evicting.evicted_keys, (std::vector<std::string>{"b"}));
}

TEST_F(L1PoolTest, RepublishingAKeyMovesItAndFreesTheOldCopy) {
  std::vector<uint32_t> slots = Cache(0, {"a"}, 1);
  AllocateResult got = manager->Allocate("p0", 1);
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kPublish, got.slots[0], "a"}}).ok);
  // The old copy is vacant now, so it is handed out before anything is evicted.
  AllocateResult next = manager->Allocate("p0", 1);
  EXPECT_EQ(next.slots, (std::vector<uint32_t>{slots[0]}));
  EXPECT_TRUE(next.evicted_keys.empty());
  // And a fetch from the other pool reads the new copy.
  Fill(0, got.slots[0], 42);
  FetchResult fetched = manager->Fetch("p1", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 42));
}

TEST_F(L1PoolTest, RejectsOpsOnSlotsInTheWrongState) {
  EXPECT_FALSE(manager->Apply("p0", {Op{OpKind::kRelease, 0, ""}}).ok);
  EXPECT_FALSE(manager->Apply("p0", {Op{OpKind::kPublish, 0, "a"}}).ok);
  EXPECT_FALSE(manager->Apply("p0", {Op{OpKind::kHold, kSlots, ""}}).ok);
}

TEST_F(L1PoolTest, FetchCopiesEveryRegionAndCachesTheSlots) {
  Cache(0, {"a", "b", "c"}, 10);
  FetchResult fetched = manager->Fetch("p1", {"a", "b", "c"});
  ASSERT_TRUE(fetched.status.ok);
  ASSERT_EQ(fetched.slots.size(), 3u);
  EXPECT_EQ(fetched.copied_slots, 3u);
  EXPECT_EQ(fetched.copied_bytes, 3 * (kUnitA + kUnitB));
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_TRUE(Holds(1, fetched.slots[i], static_cast<uint8_t>(10 + i)));
  }
  // Consecutive slots on both sides are one copy per region, all in one batch
  // waited for once, on the destination, before the slots are handed over.
  EXPECT_EQ(api->copies, 2);
  EXPECT_EQ(api->synchronizes, 1);
  PoolStats p1 = StatsOf("p1");
  EXPECT_EQ(p1.cached, 3u);
  EXPECT_EQ(p1.held, 0u);
  EXPECT_EQ(p1.fetched_in_slots, 3u);
  EXPECT_EQ(StatsOf("p0").served_out_slots, 3u);
}

TEST_F(L1PoolTest, FetchStopsAtTheFirstKeyNobodyHolds) {
  Cache(0, {"a", "c"}, 10);
  FetchResult fetched = manager->Fetch("p1", {"a", "b", "c"});
  EXPECT_EQ(fetched.slots.size(), 1u);
  EXPECT_EQ(StatsOf("p1").cached, 1u);
}

TEST_F(L1PoolTest, FetchOfLocalContentCopiesNothing) {
  Cache(0, {"a"}, 10);
  FetchResult first = manager->Fetch("p1", {"a"});
  const int copies = api->copies;
  FetchResult again = manager->Fetch("p1", {"a"});
  EXPECT_EQ(again.slots, first.slots);
  EXPECT_EQ(again.copied_slots, 0u);
  EXPECT_EQ(api->copies, copies);
}

TEST_F(L1PoolTest, FetchedContentIsServedOnwardAndSurvivesSourceEviction) {
  Cache(0, {"a"}, 10);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  // Evict "a" from p0 by filling the pool.
  AllocateResult all = manager->Allocate("p0", kSlots);
  EXPECT_EQ(all.evicted_keys, (std::vector<std::string>{"a"}));
  std::vector<Op> release;
  for (uint32_t slot : all.slots) release.push_back(Op{OpKind::kRelease, slot, ""});
  ASSERT_TRUE(manager->Apply("p0", release).ok);
  // p0 gets it back from p1.
  FetchResult back = manager->Fetch("p0", {"a"});
  ASSERT_EQ(back.slots.size(), 1u);
  EXPECT_TRUE(Holds(0, back.slots[0], 10));
}

TEST_F(L1PoolTest, FetchEvictsToMakeRoomAndReportsWhatItDestroyed) {
  Cache(0, {"a", "b"}, 10);
  // p1 is full of cached content of its own.
  std::vector<std::string> own;
  for (uint32_t i = 0; i < kSlots; ++i) own.push_back("own" + std::to_string(i));
  Cache(1, own, 50);
  FetchResult fetched = manager->Fetch("p1", {"a", "b"});
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_EQ(fetched.evicted_keys, (std::vector<std::string>{"own0", "own1"}));
  EXPECT_TRUE(Holds(1, fetched.slots[0], 10));
  EXPECT_TRUE(Holds(1, fetched.slots[1], 11));
}

TEST_F(L1PoolTest, FetchStopsWhenThePoolHasNoFreeSlot) {
  Cache(0, {"a", "b", "c"}, 10);
  manager->Allocate("p1", kSlots - 2);  // two free slots left
  FetchResult fetched = manager->Fetch("p1", {"a", "b", "c"});
  EXPECT_EQ(fetched.slots.size(), 2u);
}

TEST_F(L1PoolTest, FailedCopyLeavesNothingBehind) {
  Cache(0, {"a", "b"}, 10);
  api->fail_copies = true;
  FetchResult fetched = manager->Fetch("p1", {"a", "b"});
  EXPECT_TRUE(fetched.slots.empty());
  PoolStats p1 = StatsOf("p1");
  EXPECT_EQ(p1.cached, 0u);
  EXPECT_EQ(p1.vacant, kSlots);
  // The source is unpinned again: it can be evicted.
  api->fail_copies = false;
  EXPECT_EQ(manager->Allocate("p0", kSlots).slots.size(), kSlots);
}

TEST_F(L1PoolTest, UnsettledPublishIsNotASourceUntilCommitted) {
  AllocateResult got = manager->Allocate("p0", 1);
  Fill(0, got.slots[0], 7);
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kPublish, got.slots[0], "a"}}, /*stamp=*/100).ok);
  // The owner's device may still be writing it.
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
  ASSERT_TRUE(manager->Commit("p0", 99).ok);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
  ASSERT_TRUE(manager->Commit("p0", 100).ok);
  FetchResult fetched = manager->Fetch("p1", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 7));
  // A commit never moves backwards.
  ASSERT_TRUE(manager->Commit("p0", 5).ok);
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kRelease, got.slots[0], ""}}, 100).ok);
  EXPECT_EQ(manager->Fetch("p1", {"a"}).copied_slots, 0u);
}

TEST_F(L1PoolTest, ReleasingAPublishedSlotKeepsItReadable) {
  AllocateResult got = manager->Allocate("p0", 1);
  Fill(0, got.slots[0], 7);
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kPublish, got.slots[0], "a"}}, 100).ok);
  ASSERT_TRUE(manager->Commit("p0", 100).ok);
  // The request ends: its blocks are released, later than any commit so far.
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kRelease, got.slots[0], ""}}, 200).ok);
  FetchResult fetched = manager->Fetch("p1", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 7));
}

TEST_F(L1PoolTest, FetchDoesNotFillASlotTheOwnerJustReleased) {
  Cache(0, {"a", "b"}, 10);
  // p1 has exactly one free slot, released a moment ago: a forward of p1's
  // owner may still be writing it.
  AllocateResult all = manager->Allocate("p1", kSlots);
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kRelease, all.slots[3], ""}}, 100).ok);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
  // The owner itself may take it at once.
  EXPECT_EQ(manager->Allocate("p1", 1).slots, (std::vector<uint32_t>{all.slots[3]}));
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kRelease, all.slots[3], ""}}, 100).ok);
  ASSERT_TRUE(manager->Commit("p1", 100).ok);
  FetchResult fetched = manager->Fetch("p1", {"a"});
  EXPECT_EQ(fetched.slots, (std::vector<uint32_t>{all.slots[3]}));
}

TEST_F(L1PoolTest, AGrantLeavesAJustReleasedSlotUntilItsOwnersWritesHaveLanded) {
  Cache(1, {"old0", "old1"}, 20);            // slots 0 and 1, cached and settled
  ASSERT_TRUE(manager->Commit("p1", 1).ok);  // its owner reports progress
  // Slots 2 and 3 are released without a key while a forward may still be
  // writing them: vacant, but not yet for anyone else to fill.
  AllocateResult two = manager->Allocate("p1", 2);
  ASSERT_EQ(two.slots, (std::vector<uint32_t>{2, 3}));
  ASSERT_TRUE(
      manager->Apply("p1", {Op{OpKind::kRelease, 2, ""}, Op{OpKind::kRelease, 3, ""}}, 100).ok);
  EXPECT_EQ(StatsOf("p1").vacant, kSlots - 2);
  // Grants pass over them: the settled vacant slots first...
  EXPECT_EQ(manager->Allocate("p1", 4).slots, (std::vector<uint32_t>{4, 5, 6, 7}));
  // ...then cold content, rather than a slot a fetch would have to wait for...
  AllocateResult evicting = manager->Allocate("p1", 1);
  EXPECT_EQ(evicting.slots, (std::vector<uint32_t>{0}));
  EXPECT_EQ(evicting.evicted_keys, (std::vector<std::string>{"old0"}));
  // ...and asked ahead of need, nothing at all.
  EXPECT_TRUE(manager->Allocate("p1", 4, 0).slots.empty());
  // Once the owner's device has caught up they are ordinary vacant slots,
  // taken before anything is evicted.
  ASSERT_TRUE(manager->Commit("p1", 100).ok);
  AllocateResult settled = manager->Allocate("p1", 4, 0);
  EXPECT_EQ(settled.slots, (std::vector<uint32_t>{2, 3}));
  EXPECT_TRUE(settled.evicted_keys.empty());
  EXPECT_EQ(StatsOf("p1").cached, 1u);
}

TEST_F(L1PoolTest, AGrantTakesAnUnsettledSlotOnlyWhenNothingElseIsFree) {
  AllocateResult all = manager->Allocate("p1", kSlots);
  ASSERT_EQ(all.slots.size(), kSlots);
  ASSERT_TRUE(manager->Commit("p1", 1).ok);
  ASSERT_TRUE(
      manager->Apply("p1", {Op{OpKind::kRelease, 5, ""}, Op{OpKind::kRelease, 6, ""}}, 100).ok);
  // Nothing settled is free and nothing is cached: what the caller must have
  // comes from the unsettled slots, oldest release first; what it only asked
  // ahead for does not.
  EXPECT_EQ(manager->Allocate("p1", 2, 1).slots, (std::vector<uint32_t>{5}));
  // The owner can also take one back by name.
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kHold, 6, ""}}).ok);
  EXPECT_EQ(StatsOf("p1").held, kSlots);
  EXPECT_EQ(StatsOf("p1").vacant, 0u);
  EXPECT_TRUE(manager->Allocate("p1", 1).slots.empty());
}

TEST_F(L1PoolTest, AGrantHoldsNothingBackWithThePolicyOffOrAnOwnerThatNeverCommits) {
  // p0's owner has never reported progress: nothing of p0 can be filled from
  // outside anyway, and a just-released slot is granted like any other.
  ASSERT_EQ(manager->Allocate("p0", 1).slots, (std::vector<uint32_t>{0}));
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kRelease, 0, ""}}, 100).ok);
  EXPECT_EQ(manager->Allocate("p0", 1).slots, (std::vector<uint32_t>{0}));
  // p1's owner does, and the policy is off.
  manager->SetGrantSettledFirst(false);
  ASSERT_TRUE(manager->Commit("p1", 1).ok);
  ASSERT_EQ(manager->Allocate("p1", 1).slots, (std::vector<uint32_t>{0}));
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kRelease, 0, ""}}, 100).ok);
  EXPECT_EQ(manager->Allocate("p1", 1).slots, (std::vector<uint32_t>{0}));
}

TEST_F(L1PoolTest, FetchIntoDefersUntilPreviousOwnersWritesComplete) {
  Cache(0, {"a"}, 10);
  const uint32_t dst = manager->Allocate("p1", 1).slots.at(0);
  Fill(1, dst, 77);
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kRelease, dst, ""}}, 100).ok);
  // Taking it back is safe for the owner's own stream. It does not settle that
  // stream for an external background fetch, which is what dst_slots starts.
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kHold, dst, ""}}).ok);
  FetchOptions options;
  options.dst_slots = {dst};
  bool old_write_finished = false;
  api->on_synchronize = [&](int device) {
    if (device == 1 && !old_write_finished) {
      Fill(1, dst, 88);  // the previous owner's queued write lands after Copy
      old_write_finished = true;
    }
  };
  FetchResult before = manager->Fetch("p1", {"a"}, options);
  EXPECT_TRUE(before.status.ok);
  EXPECT_TRUE(before.slots.empty());
  EXPECT_EQ(before.copied_slots, 0u);
  EXPECT_EQ(api->copies, 0);
  EXPECT_FALSE(old_write_finished);
  EXPECT_TRUE(Holds(1, dst, 77));
  EXPECT_EQ(StatsOf("p1").held, 1u);

  // Once the actual owner reports completion the caller retries the same
  // held destination. The service never publishes/releases caller-held slots.
  Fill(1, dst, 88);
  old_write_finished = true;
  ASSERT_TRUE(manager->Commit("p1", 100).ok);
  FetchResult after = manager->Fetch("p1", {"a"}, options);
  EXPECT_TRUE(after.status.ok);
  EXPECT_EQ(after.slots, (std::vector<uint32_t>{dst}));
  EXPECT_EQ(after.copied_slots, 1u);
  EXPECT_TRUE(Holds(1, dst, 10));
  EXPECT_EQ(StatsOf("p1").held, 1u);
}

TEST_F(L1PoolTest, IpcFetchIntoPreservesIndexedAndRepeatedDestinations) {
  Cache(0, {"new"}, 10);
  const uint32_t dst = manager->Allocate("p1", 1).slots.at(0);
  Fill(1, dst, 77);
  ASSERT_TRUE(manager->Apply("p1", {{OpKind::kPublish, dst, "old"}}).ok);
  FetchOptions options;
  options.dst_slots = {dst, dst};
  FetchResult result = manager->Fetch("p1", {"new", "new"}, options);
  EXPECT_TRUE(result.status.ok);
  EXPECT_EQ(result.copied_slots, 2u);
  EXPECT_EQ(result.slots, options.dst_slots);
  EXPECT_TRUE(Holds(1, dst, 10));
}

TEST_F(L1PoolTest, FetchIntoWaitsForTheOwnersCommitThenCopiesEverything) {
  Cache(0, {"a", "b"}, 10);
  const auto dst = manager->Allocate("p1", 2).slots;
  ASSERT_EQ(dst.size(), 2u);
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kRelease, dst[1], ""}}, 100).ok);
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kHold, dst[1], ""}}).ok);
  FetchOptions options;
  options.dst_slots = dst;
  // The owner's device catches up while the fetch waits.
  std::thread owner([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ASSERT_TRUE(manager->Commit("p1", 100).ok);
  });
  FetchResult fetched = manager->Fetch("p1", {"a", "b"}, options);
  owner.join();
  EXPECT_TRUE(fetched.status.ok);
  EXPECT_EQ(fetched.slots, dst);
  EXPECT_EQ(fetched.copied_slots, 2u);
  EXPECT_TRUE(Holds(1, dst[1], 11));
}

TEST_F(L1PoolTest, FetchIntoReturnsOnlyTheLeadingSettledDestinations) {
  Cache(0, {"a", "b", "c"}, 10);
  const auto dst = manager->Allocate("p1", 3).slots;
  ASSERT_EQ(dst.size(), 3u);
  Fill(1, dst[0], 77);
  Fill(1, dst[1], 88);
  Fill(1, dst[2], 99);
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kRelease, dst[1], ""}}, 100).ok);
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kHold, dst[1], ""}}).ok);
  FetchOptions options;
  options.dst_slots = dst;
  FetchResult partial = manager->Fetch("p1", {"a", "b", "c"}, options);
  EXPECT_TRUE(partial.status.ok);
  EXPECT_EQ(partial.slots, (std::vector<uint32_t>{dst[0]}));
  EXPECT_EQ(partial.copied_slots, 1u);
  EXPECT_TRUE(Holds(1, dst[0], 10));
  EXPECT_TRUE(Holds(1, dst[1], 88));
  // The third destination is settled, but a fetch must not skip the gap.
  EXPECT_TRUE(Holds(1, dst[2], 99));
  EXPECT_EQ(StatsOf("p1").held, 3u);
  // Mirrors ATOM poll_fetches: publish only the landed prefix, release all
  // grants, and leave the unfilled suffix invisible to prefix lookup.
  ASSERT_TRUE(manager
                  ->Apply("p1",
                          {Op{OpKind::kPublish, dst[0], "a"}, Op{OpKind::kRelease, dst[0], ""},
                           Op{OpKind::kRelease, dst[1], ""}, Op{OpKind::kRelease, dst[2], ""}},
                          200)
                  .ok);
  EXPECT_EQ(StatsOf("p1").held, 0u);
  EXPECT_EQ(StatsOf("p1").cached, 1u);
}

TEST_F(L1PoolTest, FetchedContentIsSettledForTheNextPool) {
  ASSERT_TRUE(manager->Attach("p2", "g", 2, kBytes).status.ok);
  ASSERT_TRUE(manager->BindLayout("p2", TestLayout()).ok);
  ASSERT_TRUE(manager->Open("p2").status.ok);
  Cache(0, {"a"}, 10);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  ASSERT_TRUE(manager->Detach("p0").ok);
  // p1 never committed anything; the copy UMBP made into it is complete anyway.
  FetchResult onward = manager->Fetch("p2", {"a"});
  ASSERT_EQ(onward.slots.size(), 1u);
  EXPECT_TRUE(Holds(2, onward.slots[0], 10));
}

TEST_F(L1PoolTest, ClearDropsKeysButKeepsHeldSlots) {
  std::vector<uint32_t> slots = Cache(0, {"a", "b"}, 10);
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kHold, slots[0], ""}}).ok);
  ASSERT_TRUE(manager->Clear("p0").ok);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
  PoolStats p0 = StatsOf("p0");
  EXPECT_EQ(p0.held, 1u);
  EXPECT_EQ(p0.cached, 0u);
  EXPECT_EQ(p0.vacant, kSlots - 1);
}

TEST_F(L1PoolTest, PoolsOfDifferentGroupsDoNotShare) {
  ASSERT_TRUE(manager->Attach("other", "g2", 2, kBytes).status.ok);
  ASSERT_TRUE(manager->BindLayout("other", TestLayout()).ok);
  ASSERT_TRUE(manager->Open("other").status.ok);
  Cache(0, {"a"}, 10);
  EXPECT_TRUE(manager->Fetch("other", {"a"}).slots.empty());
}

TEST_F(L1PoolTest, GroupRejectsADifferentSlotSize) {
  ASSERT_TRUE(manager->Attach("odd", "g", 2, kBytes).status.ok);
  Layout layout;
  layout.num_slots = kSlots;
  layout.regions = {Region{0, kUnitA + 1}};
  EXPECT_FALSE(manager->BindLayout("odd", layout).ok);
}

TEST_F(L1PoolTest, ReattachWithTheSameShapeKeepsThePool) {
  uint8_t* before = api->bases[0];
  AttachResult again = manager->Attach("p0", "g", 0, kBytes);
  EXPECT_TRUE(again.status.ok);
  EXPECT_FALSE(again.created);
  EXPECT_EQ(api->bases[0], before);
}

TEST_F(L1PoolTest, DetachRemovesThePoolAsASource) {
  Cache(0, {"a"}, 10);
  ASSERT_TRUE(manager->Detach("p0").ok);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
  EXPECT_FALSE(manager->Allocate("p0", 1).status.ok);
}

TEST_F(L1PoolTest, AdoptedMemoryIsSharedButNeverZeroedOrFreed) {
  // The owner's allocation: a header before the pool, and content already in it.
  std::vector<uint8_t> owned(64 + kBytes, 0xEE);
  const uint64_t address = reinterpret_cast<uint64_t>(owned.data());
  ExternalMemory external{std::string(reinterpret_cast<const char*>(&address), sizeof(address)),
                          64};
  ASSERT_TRUE(manager->Attach("adopted", "g", 2, kBytes, external).status.ok);
  EXPECT_EQ(api->bases[2], owned.data() + 64);
  EXPECT_EQ(owned[64], 0xEE);  // not zeroed
  ASSERT_TRUE(manager->BindLayout("adopted", TestLayout()).ok);
  ASSERT_EQ(manager->Open("adopted").num_slots, kSlots);
  // Its blocks are a source for other pools and a destination like any slot.
  Cache(0, {"k"}, 7);
  ASSERT_TRUE(manager->Commit("p0", UINT64_MAX).ok);
  FetchResult got = manager->Fetch("adopted", {"k"});
  ASSERT_EQ(got.slots.size(), 1u);
  EXPECT_TRUE(Holds(2, got.slots[0], 7));
  const int frees = api->frees;
  ASSERT_TRUE(manager->Detach("adopted").ok);
  EXPECT_EQ(api->frees, frees);  // the owner frees it
  EXPECT_EQ(api->unimports, 1);
}

TEST_F(L1PoolTest, DestroyingTheManagerUnmapsAdoptedMemoryAndNeverFreesIt) {
  std::vector<uint8_t> owned(64 + kBytes, 0xEE);
  const uint64_t address = reinterpret_cast<uint64_t>(owned.data());
  ExternalMemory external{std::string(reinterpret_cast<const char*>(&address), sizeof(address)),
                          64};
  ASSERT_TRUE(manager->Attach("adopted", "g", 2, kBytes, external).status.ok);
  // The server goes away while the engine is still attached.
  manager.reset();
  EXPECT_EQ(api->foreign_frees, 0);
  EXPECT_EQ(api->unimports, 1);
  EXPECT_EQ(api->frees, 2);  // p0 and p1, which the manager allocated
}

TEST_F(L1PoolTest, ReattachingAdoptedMemoryAtAnotherOffsetMovesThePool) {
  std::vector<uint8_t> owned(128 + kBytes, 0xEE);
  const uint64_t address = reinterpret_cast<uint64_t>(owned.data());
  const std::string handle(reinterpret_cast<const char*>(&address), sizeof(address));
  ASSERT_TRUE(manager->Attach("adopted", "g", 2, kBytes, ExternalMemory{handle, 0}).created);
  EXPECT_EQ(api->bases[2], owned.data());
  // The engine re-created its KV tensor elsewhere in the same allocation.
  AttachResult moved = manager->Attach("adopted", "g", 2, kBytes, ExternalMemory{handle, 128});
  ASSERT_TRUE(moved.status.ok);
  EXPECT_TRUE(moved.created);
  EXPECT_EQ(api->bases[2], owned.data() + 128);
  // The same handle and offset again is the same pool.
  EXPECT_FALSE(manager->Attach("adopted", "g", 2, kBytes, ExternalMemory{handle, 128}).created);
  ASSERT_TRUE(manager->Detach("adopted").ok);
}

TEST_F(L1PoolTest, BindLayoutRejectsARegionWhoseExtentOverflows) {
  ASSERT_TRUE(manager->Attach("odd", "g2", 2, kBytes).status.ok);
  Layout wraps;
  wraps.num_slots = 2;
  wraps.regions = {Region{0, uint64_t{1} << 63}};  // 2 * 2^63 wraps to 0
  EXPECT_FALSE(manager->BindLayout("odd", wraps).ok);
  Layout far;
  far.num_slots = kSlots;
  far.regions = {Region{UINT64_MAX - 7, kUnitA}};  // offset + extent wraps past zero
  EXPECT_FALSE(manager->BindLayout("odd", far).ok);
  Layout past;
  past.num_slots = kSlots;
  past.regions = {Region{kBytes + 1, kUnitA}};
  EXPECT_FALSE(manager->BindLayout("odd", past).ok);
}

TEST_F(L1PoolTest, FetchDoesNotEvictAKeyTheSameCallAsksForLater) {
  Cache(1, {"k2"}, 20);  // the coldest slot of p1
  Cache(1, {"x1", "x2", "x3", "x4", "x5", "x6", "x7"}, 30);
  ASSERT_EQ(StatsOf("p1").vacant, 0u);
  Cache(0, {"k1"}, 10);
  FetchResult got = manager->Fetch("p1", {"k1", "k2"});
  // Room for "k1" comes from content this call does not ask for.
  EXPECT_EQ(got.slots.size(), 2u);
  EXPECT_EQ(got.evicted_keys, (std::vector<std::string>{"x1"}));
  ASSERT_FALSE(got.slots.empty());
  EXPECT_TRUE(Holds(1, got.slots[0], 10));
  if (got.slots.size() == 2) EXPECT_TRUE(Holds(1, got.slots[1], 20));
}

TEST_F(L1PoolTest, FetchThatCopiesNothingLeavesNoPinBehindWhenThePoolIsReopened) {
  // Engines read their own copy of "k" while the pool is re-opened. A fetch
  // that copies nothing used to leave the lock with a pin taken and nothing
  // marking the pool busy: Open reset the pin under it, the fetch released it
  // once more, and the slot stayed pinned -- never to be allocated again.
  std::atomic<bool> stop{false};
  std::vector<std::thread> readers;
  for (int i = 0; i < 4; ++i) {
    readers.emplace_back([&] {
      while (!stop.load()) (void)manager->Fetch("p0", {"k"});
    });
  }
  bool stuck = false;
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < until && !stuck) {
    if (!manager->Open("p0").status.ok) break;
    // Looked at before the next Open, which would reset a stuck pin again. The
    // second pass catches a pin released after the first one took its slots.
    for (int pass = 0; pass < 2 && !stuck; ++pass) {
      AllocateResult all = manager->Allocate("p0", kSlots);
      stuck = all.slots.size() != kSlots;
      std::vector<Op> ops;
      if (pass == 1 && !stuck) ops.push_back(Op{OpKind::kPublish, all.slots[0], "k"});
      for (uint32_t slot : all.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
      (void)manager->Apply("p0", ops);
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  stop.store(true);
  for (std::thread& reader : readers) reader.join();
  EXPECT_FALSE(stuck) << "a slot of p0 stayed pinned after Open";
}

TEST_F(L1PoolTest, TwoAttachesReplacingABusyPoolAllocateItOnce) {
  Cache(0, {"a"}, 10);
  std::mutex gate;
  std::condition_variable gate_cv;
  bool copying = false;
  bool release = false;
  api->on_synchronize = [&](int device) {
    if (device != 1) return;
    std::unique_lock<std::mutex> lock(gate);
    copying = true;
    gate_cv.notify_all();
    gate_cv.wait(lock, [&] { return release; });
  };
  std::thread fetch([&] { (void)manager->Fetch("p1", {"a"}); });
  {
    std::unique_lock<std::mutex> lock(gate);
    gate_cv.wait(lock, [&] { return copying; });
  }
  // p1 is busy: both attaches wait for the copy before they replace it.
  const int allocations = api->allocations;
  AttachResult first, second;
  std::thread a([&] { first = manager->Attach("p1", "g", 1, 2 * kBytes); });
  std::thread b([&] { second = manager->Attach("p1", "g", 1, 2 * kBytes); });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  {
    std::lock_guard<std::mutex> lock(gate);
    release = true;
  }
  gate_cv.notify_all();
  fetch.join();
  a.join();
  b.join();
  api->on_synchronize = nullptr;
  // One of them replaced the pool; the other found that done or under way.
  EXPECT_EQ(api->allocations, allocations + 1);
  EXPECT_EQ(int{first.created} + int{second.created}, 1);
  EXPECT_EQ(StatsOf("p1").bytes, 2 * kBytes);
}

// A pool of two parts, as an engine rank with tensor-parallel attention has:
// slot i is on both devices, a different shard on each, in a different layout.
constexpr uint64_t kUnitC = 8;
constexpr uint64_t kBytesC = kSlots * kUnitC;

Layout ShardLayout() {
  Layout layout;
  layout.num_slots = kSlots;
  layout.regions = {Region{0, kUnitC}};
  return layout;
}

class L1PartsTest : public L1PoolTest {
 protected:
  // Pool r<rank>: part 0 on device 10 * rank + 10, part 1 on the next device.
  static int Device(int rank, uint32_t part) { return 10 * rank + 10 + static_cast<int>(part); }
  static std::string Id(int rank) { return "r" + std::to_string(rank); }

  Status AttachPart(int rank, uint32_t part) {
    return manager
        ->Attach(Id(rank), "tp", Device(rank, part), part == 0 ? kBytes : kBytesC, {},
                 PartSpec{part, 2})
        .status;
  }
  void Bring(int rank) {
    for (uint32_t part : {0u, 1u}) {
      ASSERT_TRUE(AttachPart(rank, part).ok);
      ASSERT_TRUE(manager->BindLayout(Id(rank), part == 0 ? TestLayout() : ShardLayout(), part).ok);
    }
    ASSERT_EQ(manager->Open(Id(rank)).num_slots, kSlots);
  }
  void FillShard(int rank, uint32_t slot, uint8_t value) {
    std::memset(api->bases[Device(rank, 1)] + slot * kUnitC, value, kUnitC);
  }
  bool ShardHolds(int rank, uint32_t slot, uint8_t value) {
    const uint8_t* c = api->bases[Device(rank, 1)] + slot * kUnitC;
    for (uint64_t i = 0; i < kUnitC; ++i) {
      if (c[i] != value) return false;
    }
    return true;
  }
  // Allocate one slot of r<rank>, write both parts of it, publish and release.
  uint32_t CacheOne(int rank, const std::string& key, uint8_t value, uint64_t stamp = 0) {
    AllocateResult got = manager->Allocate(Id(rank), 1);
    EXPECT_EQ(got.slots.size(), 1u);
    Fill(Device(rank, 0), got.slots[0], value);
    FillShard(rank, got.slots[0], static_cast<uint8_t>(value + 50));
    EXPECT_TRUE(manager
                    ->Apply(Id(rank),
                            {Op{OpKind::kPublish, got.slots[0], key},
                             Op{OpKind::kRelease, got.slots[0], ""}},
                            stamp)
                    .ok);
    return got.slots[0];
  }
};

TEST_F(L1PartsTest, APoolServesOnlyOnceEveryPartIsBound) {
  ASSERT_TRUE(AttachPart(0, 0).ok);
  ASSERT_TRUE(manager->BindLayout("r0", TestLayout(), 0).ok);
  EXPECT_FALSE(manager->Open("r0").status.ok);
  EXPECT_FALSE(manager->Allocate("r0", 1).status.ok);
  // A layout for a part that has not arrived is refused, not remembered.
  EXPECT_FALSE(manager->BindLayout("r0", ShardLayout(), 1).ok);
  ASSERT_TRUE(AttachPart(0, 1).ok);
  EXPECT_FALSE(manager->Open("r0").status.ok);
  ASSERT_TRUE(manager->BindLayout("r0", ShardLayout(), 1).ok);
  EXPECT_EQ(manager->Open("r0").num_slots, kSlots);
  const PoolStats stats = StatsOf("r0");
  EXPECT_EQ(stats.parts, 2u);
  EXPECT_EQ(stats.bytes, kBytes + kBytesC);
  EXPECT_EQ(stats.device, Device(0, 0));
}

TEST_F(L1PartsTest, PartsMayArriveInAnyOrder) {
  ASSERT_TRUE(AttachPart(0, 1).ok);
  ASSERT_TRUE(manager->BindLayout("r0", ShardLayout(), 1).ok);
  ASSERT_TRUE(AttachPart(0, 0).ok);
  ASSERT_TRUE(manager->BindLayout("r0", TestLayout(), 0).ok);
  EXPECT_EQ(manager->Open("r0").num_slots, kSlots);
}

TEST_F(L1PartsTest, AttachRejectsAPartOutsideItsCount) {
  EXPECT_FALSE(manager->Attach("r0", "tp", 10, kBytes, {}, PartSpec{2, 2}).status.ok);
  EXPECT_FALSE(manager->Attach("r0", "tp", 10, kBytes, {}, PartSpec{0, 0}).status.ok);
  EXPECT_FALSE(manager->Attach("r0", "tp", 10, kBytes, {}, PartSpec{0, PoolManager::kMaxParts + 1})
                   .status.ok);
}

TEST_F(L1PartsTest, EveryPartDeclaresTheSameSlotCount) {
  ASSERT_TRUE(AttachPart(0, 0).ok);
  ASSERT_TRUE(AttachPart(0, 1).ok);
  ASSERT_TRUE(manager->BindLayout("r0", TestLayout(), 0).ok);
  Layout fewer = ShardLayout();
  fewer.num_slots = kSlots - 1;
  EXPECT_FALSE(manager->BindLayout("r0", fewer, 1).ok);
  EXPECT_FALSE(manager->Open("r0").status.ok);
}

TEST_F(L1PartsTest, FetchCopiesEveryPartOfASlotToTheSamePart) {
  Bring(0);
  Bring(1);
  CacheOne(1, "filler", 90);  // so the slot numbers of the two pools differ
  const uint32_t src = CacheOne(0, "k", 7);
  FetchResult fetched = manager->Fetch("r1", {"k"});
  ASSERT_TRUE(fetched.status.ok) << fetched.status.error;
  ASSERT_EQ(fetched.slots.size(), 1u);
  const uint32_t dst = fetched.slots[0];
  EXPECT_NE(dst, src);
  EXPECT_TRUE(Holds(Device(1, 0), dst, 7));
  EXPECT_TRUE(ShardHolds(1, dst, 57));
  EXPECT_EQ(fetched.copied_slots, 1u);
  EXPECT_EQ(fetched.copied_bytes, kUnitA + kUnitB + kUnitC);
  EXPECT_EQ(StatsOf("r1").fetched_in_bytes, kUnitA + kUnitB + kUnitC);
}

TEST_F(L1PartsTest, FetchIntoHeldSlotsFillsEveryPart) {
  Bring(0);
  Bring(1);
  CacheOne(0, "a", 3);
  CacheOne(0, "b", 4);
  AllocateResult held = manager->Allocate("r1", 2);
  ASSERT_EQ(held.slots.size(), 2u);
  FetchOptions into;
  into.dst_slots = held.slots;
  FetchResult fetched = manager->Fetch("r1", {"a", "b"}, into);
  ASSERT_TRUE(fetched.status.ok) << fetched.status.error;
  EXPECT_EQ(fetched.copied_slots, 2u);
  EXPECT_TRUE(Holds(Device(1, 0), held.slots[0], 3));
  EXPECT_TRUE(ShardHolds(1, held.slots[0], 53));
  EXPECT_TRUE(Holds(Device(1, 0), held.slots[1], 4));
  EXPECT_TRUE(ShardHolds(1, held.slots[1], 54));
}

TEST_F(L1PartsTest, ASlotSettlesOnlyWhenEveryPartHasCommitted) {
  Bring(0);
  Bring(1);
  CacheOne(0, "k", 7, /*stamp=*/500);
  EXPECT_TRUE(manager->Fetch("r1", {"k"}).slots.empty());
  ASSERT_TRUE(manager->Commit("r0", 500, 0).ok);
  // Part 1's device may still be writing its shard of the slot.
  EXPECT_TRUE(manager->Fetch("r1", {"k"}).slots.empty());
  ASSERT_TRUE(manager->Commit("r0", 499, 1).ok);
  EXPECT_TRUE(manager->Fetch("r1", {"k"}).slots.empty());
  ASSERT_TRUE(manager->Commit("r0", 500, 1).ok);
  EXPECT_EQ(manager->Fetch("r1", {"k"}).slots.size(), 1u);
  EXPECT_FALSE(manager->Commit("r0", 600, 2).ok);
}

TEST_F(L1PartsTest, APartThatFailsToCopyLeavesNothingBehind) {
  Bring(0);
  Bring(1);
  CacheOne(0, "k", 7);
  api->fail_copies = true;
  FetchResult failed = manager->Fetch("r1", {"k"});
  EXPECT_TRUE(failed.slots.empty());
  EXPECT_EQ(failed.copied_bytes, 0u);
  EXPECT_EQ(StatsOf("r1").vacant, kSlots);
  api->fail_copies = false;
  EXPECT_EQ(manager->Fetch("r1", {"k"}).slots.size(), 1u);
}

TEST_F(L1PartsTest, UnknownCompletionOfOnePartRetainsAllPartsAndSourcePins) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(([&] {
                Bring(0);
                Bring(1);
                CacheOne(0, "k", 7);
                api->fail_drain_device = Device(1, 1);
                const auto failed = manager->Fetch("r1", {"k"});
                const auto available = manager->Allocate("r0", kSlots, 0);
                const int frees = api->frees;
                auto clear = std::async(std::launch::async, [&] { return manager->Clear("r0"); });
                if (clear.wait_for(std::chrono::seconds(1)) != std::future_status::ready) _exit(1);
                const bool clear_failed = !clear.get().ok;
                auto detach = std::async(std::launch::async, [&] { return manager->Detach("r0"); });
                if (detach.wait_for(std::chrono::seconds(1)) != std::future_status::ready) _exit(1);
                const bool detach_failed = !detach.get().ok;
                const bool retained = !failed.status.ok && failed.completion_unknown &&
                                      failed.slots.empty() && failed.copied_bytes == 0 &&
                                      !available.status.ok && !manager->Detach("r1").ok &&
                                      !manager->Allocate("r1", 1).status.ok && clear_failed &&
                                      detach_failed && api->frees == frees;
                _exit(retained ? 0 : 1);
              }()),
              ::testing::ExitedWithCode(0), "");
}

TEST_F(L1PartsTest, PoolsWithADifferentNumberOfPartsDoNotExchangeSlots) {
  Bring(0);
  // One part, in the same group and with part 0's layout.
  ASSERT_TRUE(manager->Attach("single", "tp", 30, kBytes).status.ok);
  ASSERT_TRUE(manager->BindLayout("single", TestLayout()).ok);
  ASSERT_EQ(manager->Open("single").num_slots, kSlots);
  CacheOne(0, "k", 7);
  EXPECT_TRUE(manager->Fetch("single", {"k"}).slots.empty());
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("single", {"k"}, probe).available, 0u);
}

TEST_F(L1PartsTest, GroupChecksSlotSizesPartByPart) {
  Bring(0);
  ASSERT_TRUE(AttachPart(1, 0).ok);
  ASSERT_TRUE(AttachPart(1, 1).ok);
  ASSERT_TRUE(manager->BindLayout("r1", TestLayout(), 0).ok);
  // Part 0's layout is not part 1's.
  ASSERT_TRUE(manager->Attach("r2", "tp", 41, kBytes, {}, PartSpec{1, 2}).status.ok);
  EXPECT_FALSE(manager->BindLayout("r2", TestLayout(), 1).ok);
  EXPECT_TRUE(manager->BindLayout("r1", ShardLayout(), 1).ok);
}

TEST_F(L1PartsTest, APartAttachedWithAnotherShapeReplacesTheWholePool) {
  Bring(0);
  Bring(1);
  CacheOne(0, "k", 7);
  const int frees = api->frees;
  // The rank restarted: its first part comes back larger.
  ASSERT_TRUE(manager->Attach("r0", "tp", Device(0, 1), 2 * kBytesC, {}, PartSpec{1, 2}).status.ok);
  EXPECT_EQ(api->frees, frees + 2);  // both parts of the old pool
  EXPECT_FALSE(manager->Open("r0").status.ok);
  EXPECT_TRUE(manager->Fetch("r1", {"k"}).slots.empty());  // its content went with it
  ASSERT_TRUE(manager->BindLayout("r0", ShardLayout(), 1).ok);
  ASSERT_TRUE(AttachPart(0, 0).ok);
  ASSERT_TRUE(manager->BindLayout("r0", TestLayout(), 0).ok);
  EXPECT_EQ(manager->Open("r0").num_slots, kSlots);
  // The same part again, unchanged: the pool stays.
  AttachResult again = manager->Attach("r0", "tp", Device(0, 0), kBytes, {}, PartSpec{0, 2});
  EXPECT_TRUE(again.status.ok);
  EXPECT_FALSE(again.created);
}

TEST_F(L1PartsTest, DetachReleasesEveryPart) {
  Bring(0);
  const int frees = api->frees;
  ASSERT_TRUE(manager->Detach("r0").ok);
  EXPECT_EQ(api->frees, frees + 2);
  EXPECT_TRUE(manager->Detach("r0").ok);  // the rank's other runner detaching the same pool
  EXPECT_EQ(api->frees, frees + 2);
}

TEST_F(L1PartsTest, ConcurrentIpcDetachWaitsForTheLastPart) {
  using namespace std::chrono_literals;
  Bring(0);
  std::promise<void> freeing, joining, resume;
  api->on_free = [&](int device) {
    if (device != Device(0, 1)) return;
    freeing.set_value();
    EXPECT_EQ(resume.get_future().wait_for(2s), std::future_status::ready);
  };
  auto first = std::async(std::launch::async, [&] { return manager->Detach("r0"); });
  EXPECT_EQ(freeing.get_future().wait_for(2s), std::future_status::ready);
  auto second = std::async(std::launch::async, [&] {
    joining.set_value();
    return manager->Detach("r0");
  });
  joining.get_future().wait();
  EXPECT_EQ(second.wait_for(50ms), std::future_status::timeout);
  resume.set_value();
  EXPECT_TRUE(first.get().ok);
  EXPECT_TRUE(second.get().ok);
  api->on_free = {};
  EXPECT_EQ(api->frees, 2);
}

// A backing store over a map: what the pools ask of it is counted, and a test
// decides what it refuses, drops and how much it holds.
class FakeStore final : public BackingStore {
 public:
  bool AddMemory(void* base, uint64_t bytes, int device, std::string* error,
                 const ExternalMemory* = nullptr) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (refuse_memory) {
      *error = "injected";
      return false;
    }
    memory_[static_cast<uint8_t*>(base)] = {bytes, device};
    ++adds;
    return true;
  }
  void RemoveMemory(void* base) override {
    std::lock_guard<std::mutex> lock(mutex_);
    memory_.erase(static_cast<uint8_t*>(base));
    ++removes;
  }

  std::vector<bool> Write(const std::string& space, const std::vector<Block>& blocks) override {
    if (on_call) on_call();
    std::lock_guard<std::mutex> lock(mutex_);
    ++write_calls;
    if (unknown_write) throw BackingStoreCompletionUnknown("");
    largest_write = std::max(largest_write, blocks.size());
    std::vector<bool> stored(blocks.size(), false);
    for (size_t i = 0; i < blocks.size(); ++i) {
      const Block& block = blocks[i];
      fragments_of_last_block = block.fragments.size();
      if (refuse_writes || !InsideMemoryLocked(block)) continue;
      const std::string name = space + '\n' + block.key;
      stored[i] = true;
      if (objects_.count(name) != 0) continue;  // already there: nothing is copied
      std::vector<uint8_t> bytes;
      for (const Fragment& f : block.fragments) {
        const auto* at = static_cast<const uint8_t*>(f.address);
        bytes.insert(bytes.end(), at, at + f.bytes);
      }
      objects_[name] = std::move(bytes);
      order_.push_back(name);
      ++written;
      // Room for `capacity` objects: the oldest goes, as a store's eviction would.
      while (capacity != 0 && order_.size() > capacity) {
        objects_.erase(order_.front());
        order_.pop_front();
      }
    }
    return stored;
  }

  std::vector<bool> Read(const std::string& space, const std::vector<Block>& blocks) override {
    if (on_call) on_call();
    if (on_read) on_read();
    std::lock_guard<std::mutex> lock(mutex_);
    ++read_calls;
    if (unknown_read) throw BackingStoreCompletionUnknown("");
    std::vector<bool> filled(blocks.size(), false);
    for (size_t i = 0; i < blocks.size(); ++i) {
      const Block& block = blocks[i];
      const auto found = objects_.find(space + '\n' + block.key);
      if (found == objects_.end() || !InsideMemoryLocked(block)) continue;
      uint64_t total = 0;
      for (const Fragment& f : block.fragments) total += f.bytes;
      if (total != found->second.size()) continue;
      const uint8_t* from = found->second.data();
      for (const Fragment& f : block.fragments) {
        std::memcpy(f.address, from, f.bytes);
        from += f.bytes;
      }
      filled[i] = true;
      ++read;
    }
    return filled;
  }

  std::vector<bool> Contains(const std::string& space,
                             const std::vector<std::string>& keys) override {
    if (on_call) on_call();
    std::vector<bool> found(keys.size(), false);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++lookups;
      for (size_t i = 0; i < keys.size(); ++i) {
        found[i] = objects_.count(space + '\n' + keys[i]) != 0;
      }
    }
    if (after_lookup) after_lookup();
    return found;
  }

  std::vector<bool> Lookup(const std::string& space,
                           const std::vector<std::string>& keys) override {
    ++probe_lookups;
    return Contains(space, keys);
  }

  // Load and remove: the store gives up what it is asked to, unless told to
  // keep it (as a real one keeps a key a reader still leases).
  std::vector<bool> Remove(const std::string& space,
                           const std::vector<std::string>& keys) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ++remove_calls;
    std::vector<bool> gone(keys.size(), false);
    if (keep_on_remove) return gone;
    for (size_t i = 0; i < keys.size(); ++i) {
      const std::string name = space + '\n' + keys[i];
      if (objects_.erase(name) == 0) continue;
      order_.erase(std::find(order_.begin(), order_.end(), name));
      gone[i] = true;
      ++removed;
    }
    return gone;
  }

  // The store evicts `key`, in whichever space it is.
  void Drop(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = objects_.begin(); it != objects_.end();) {
      const bool match = it->first.substr(it->first.find('\n') + 1) == key;
      if (match) order_.erase(std::find(order_.begin(), order_.end(), it->first));
      it = match ? objects_.erase(it) : std::next(it);
    }
  }
  size_t Objects() {
    std::lock_guard<std::mutex> lock(mutex_);
    return objects_.size();
  }
  size_t Spaces() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::set<std::string> spaces;
    for (const auto& object : objects_) {
      spaces.insert(object.first.substr(0, object.first.find('\n')));
    }
    return spaces.size();
  }
  std::vector<uint8_t> Object(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& object : objects_) {
      if (object.first.substr(object.first.find('\n') + 1) == key) return object.second;
    }
    return {};
  }
  size_t Regions() {
    std::lock_guard<std::mutex> lock(mutex_);
    return memory_.size();
  }
  // The keys of the objects held, in the order they were written.
  std::vector<std::string> Order() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> keys;
    for (const std::string& name : order_) keys.push_back(name.substr(name.find('\n') + 1));
    return keys;
  }
  std::string Describe() override { return "a fake with nothing to wait for"; }

  std::atomic<int> adds{0};
  std::atomic<int> removes{0};
  std::atomic<int> write_calls{0};
  std::atomic<int> read_calls{0};
  std::atomic<int> lookups{0};
  // Of `lookups`, those a probe made, which may keep the keys for a later read.
  std::atomic<int> probe_lookups{0};
  std::atomic<int> remove_calls{0};
  std::atomic<int> removed{0};  // objects given up to a Remove
  bool keep_on_remove = false;
  std::atomic<int> written{0};  // objects copied in; a key already there is not
  std::atomic<int> read{0};
  size_t largest_write = 0;
  size_t fragments_of_last_block = 0;
  size_t capacity = 0;  // objects; 0: no bound
  bool unknown_write = false;
  bool unknown_read = false;
  bool refuse_memory = false;
  bool refuse_writes = false;
  std::function<void()> on_call;  // on entry to Write, Read and Contains
  std::function<void()> on_read;
  std::function<void()> after_lookup;  // once Contains has its answer

 private:
  // Every fragment lies in memory a pool registered: the store is never
  // handed an address it was not told about.
  bool InsideMemoryLocked(const Block& block) const {
    for (const Fragment& f : block.fragments) {
      const auto* at = static_cast<const uint8_t*>(f.address);
      auto region = memory_.upper_bound(const_cast<uint8_t*>(at));
      if (region == memory_.begin()) return false;
      --region;
      if (at + f.bytes > region->first + region->second.first) return false;
    }
    return true;
  }

  std::mutex mutex_;
  std::map<uint8_t*, std::pair<uint64_t, int>> memory_;
  std::map<std::string, std::vector<uint8_t>> objects_;
  std::deque<std::string> order_;
};

// A store under the pools: the last L1 copy of a key is written there when its
// slot is taken, and a fetch finds it there when no pool holds it.
class L1StoreTest : public L1PoolTest {
 protected:
  void SetUp() override {}  // each test brings its own store

  static constexpr uint64_t kSlotBytes = kUnitA + kUnitB;

  void Bring(double ahead = 0.0, bool write_at_eviction = true, bool write_at_publish = false) {
    api = std::make_shared<RecordingApi>();
    store = std::make_shared<FakeStore>();
    manager = std::make_unique<PoolManager>(api);
    BackingStoreOptions options;
    options.ahead = ahead;
    options.write_at_eviction = write_at_eviction;
    options.write_at_publish = write_at_publish;
    options.adaptive = adaptive;
    options.threads = 2;
    options.release_held = release_held;
    options.remove_on_load = remove_on_load;
    options.remove_delay_ms = remove_delay_ms;
    manager->SetBackingStore(store, options);
    L1PoolTest::BringPools();
  }
  // Write-through (UMBP_L1_DRAM_WRITE=publish), with or without the fallbacks.
  void BringWriteThrough(double ahead = 0.0, bool write_at_eviction = true) {
    Bring(ahead, write_at_eviction, /*write_at_publish=*/true);
  }
  // Allocate one slot of p<device>, fill it and publish it under `key`; the
  // owner keeps holding it, as a request that is still running does.
  uint32_t PublishHeld(int device, const std::string& key, uint8_t value, uint64_t stamp = 0) {
    const std::string id = "p" + std::to_string(device);
    AllocateResult got = manager->Allocate(id, 1);
    EXPECT_EQ(got.slots.size(), 1u);
    Fill(device, got.slots[0], value);
    EXPECT_TRUE(manager->Apply(id, {Op{OpKind::kPublish, got.slots[0], key}}, stamp).ok);
    return got.slots[0];
  }

  template <typename Fn>
  static bool Eventually(Fn&& done) {
    for (int i = 0; i < 5000; ++i) {
      if (done()) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }

  // Take every slot of the pool, which evicts all it caches, and give the
  // slots back empty.
  void EvictAll(int device) {
    const std::string id = "p" + std::to_string(device);
    AllocateResult got = manager->Allocate(id, kSlots);
    ASSERT_EQ(got.slots.size(), kSlots);
    std::vector<Op> ops;
    for (uint32_t slot : got.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
    ASSERT_TRUE(manager->Apply(id, ops).ok);
  }

  uint64_t Written() { return StatsOf("p0").written_back_slots + StatsOf("p1").written_back_slots; }

  // The key space the pools write under: what a report of the store's own
  // eviction names its keys in.
  std::string Space() {
    const std::vector<std::string> spaces = manager->StoreSpaces();
    EXPECT_EQ(spaces.size(), 1u);
    return spaces.empty() ? std::string() : spaces[0];
  }
  // The store evicts `key` on its own, and says so before and after.
  void StoreEvicts(const std::string& key) {
    manager->StoreWillDrop(Space(), {key});
    store->Drop(key);
    manager->StoreDropped(Space(), {key}, {true});
  }
  // The keys a store that must free `slots` slots' worth is named, in order.
  std::vector<std::string> Released(size_t slots) {
    std::vector<std::string> keys;
    for (const PoolManager::StoreKeys& named : manager->ReleaseToStore(slots * kSlotBytes)) {
      EXPECT_EQ(named.space, Space());
      EXPECT_EQ(named.key_bytes, kSlotBytes);
      keys.insert(keys.end(), named.keys.begin(), named.keys.end());
    }
    return keys;
  }

  std::shared_ptr<FakeStore> store;
  bool adaptive = false;
  bool release_held = true;      // UMBP_L1_STORE_EVICT_HELD
  bool remove_on_load = false;   // UMBP_L1_DRAM_LOAD_REMOVE
  uint32_t remove_delay_ms = 0;  // UMBP_L1_DRAM_LOAD_REMOVE_DELAY_MS
};

TEST_F(L1StoreTest, ReservationProtectsOldBytesAndExpiresOnRelease) {
  Bring();
  const auto ids = Cache(0, {"a", "b"}, 17);
  ASSERT_EQ(manager->Allocate("p0", kSlots - 2).slots.size(), kSlots - 2);
  std::promise<void> allow_copy;
  store->on_call = [gate = allow_copy.get_future().share()] {
    gate.wait_for(std::chrono::seconds(5));
  };
  const auto grant = manager->Reserve("p0", 2);
  ASSERT_TRUE(grant.status.ok);
  ASSERT_NE(grant.reservation, 0u);
  ASSERT_EQ(grant.slots, ids);
  EXPECT_EQ(grant.pending_slots, ids);
  EXPECT_TRUE(manager->HasPendingCopies());
  EXPECT_FALSE(manager->Apply("p0", {{OpKind::kRelease, ids[0], ""}}).ok);
  EXPECT_FALSE(manager->Apply("p0", {{OpKind::kPublish, ids[0], "new"}}).ok);
  FetchOptions into;
  into.dst_slots = ids;
  EXPECT_FALSE(manager->Fetch("p0", {"a", "b"}, into).status.ok);
  EXPECT_FALSE(manager->WaitWritable("p0", grant.reservation + 1, ids).ok);
  EXPECT_FALSE(manager->WaitWritable("p1", grant.reservation, ids).ok);
  EXPECT_FALSE(manager->WaitWritable("p0", grant.reservation, {ids[0], kSlots}).ok);
  auto wait = std::async(std::launch::async,
                         [&] { return manager->WaitWritable("p0", grant.reservation, {ids[0]}); });
  EXPECT_EQ(wait.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  allow_copy.set_value();
  EXPECT_TRUE(wait.get().ok);
  EXPECT_TRUE(manager->WaitWritable("p0", grant.reservation, ids).ok);
  Fill(0, ids[0], 90);
  std::vector<uint8_t> old(kUnitA, 17);
  old.insert(old.end(), kUnitB, 117);
  EXPECT_EQ(store->Object("a"), old);
  ASSERT_TRUE(
      manager->Apply("p0", {{OpKind::kPublish, ids[0], "new"}, {OpKind::kRelease, ids[0], ""}}).ok);
  EXPECT_FALSE(manager->WaitWritable("p0", grant.reservation, ids).ok);
  const auto again = manager->Reserve("p0", 1);
  ASSERT_EQ(again.pending_slots, std::vector<uint32_t>{ids[0]});
  EXPECT_NE(again.reservation, grant.reservation);
  EXPECT_TRUE(manager->WaitWritable("p0", again.reservation, {ids[0]}).ok);
  EXPECT_FALSE(manager->WaitWritable("p0", grant.reservation, {ids[0]}).ok);
  EXPECT_TRUE(manager->WaitWritable("p0", grant.reservation, {ids[1]}).ok);
  ASSERT_TRUE(manager->Open("p0").status.ok);
  EXPECT_FALSE(manager->WaitWritable("p0", grant.reservation, {ids[1]}).ok);
}

TEST_F(L1StoreTest, ReservationOnlyFencesDirtyRequiredVictims) {
  Bring();
  const auto ids = Cache(0, {"a", "b"}, 1);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  const auto clean = manager->Reserve("p0", kSlots, kSlots - 2);
  ASSERT_EQ(clean.slots.size(), kSlots - 2);
  EXPECT_EQ(clean.reservation, 0u);
  EXPECT_TRUE(clean.pending_slots.empty());
  const auto mixed = manager->Reserve("p0", 2);
  ASSERT_TRUE(mixed.status.ok);
  EXPECT_EQ(mixed.slots.size(), 2u);
  EXPECT_EQ(mixed.pending_slots, std::vector<uint32_t>{ids[1]});
  EXPECT_FALSE(manager->WaitWritable("p0", mixed.reservation, {ids[0]}).ok);
  ASSERT_TRUE(manager->WaitWritable("p0", mixed.reservation, {ids[1]}).ok);
  EXPECT_EQ(store->written, 1);
  EXPECT_EQ(Written(), 1u);
}

TEST_F(L1StoreTest, ReservationMakesEarlierBatchesWritableBeforeLaterCopiesFinish) {
  Bring();
  constexpr uint32_t kMany = 257;
  constexpr uint64_t kUnit = 8;
  Layout layout;
  layout.num_slots = kMany;
  layout.regions = {Region{0, kUnit}};
  ASSERT_TRUE(manager->Attach("big", "many", 2, kMany * kUnit).status.ok);
  ASSERT_TRUE(manager->BindLayout("big", layout).ok);
  ASSERT_EQ(manager->Open("big").num_slots, kMany);
  const auto original = manager->Allocate("big", kMany);
  ASSERT_EQ(original.slots.size(), kMany);
  std::vector<Op> ops;
  for (uint32_t id : original.slots) {
    std::memset(api->bases[2] + id * kUnit, 7, kUnit);
    ops.push_back(Op{OpKind::kPublish, id, "k" + std::to_string(id)});
    ops.push_back(Op{OpKind::kRelease, id, ""});
  }
  ASSERT_TRUE(manager->Apply("big", ops).ok);
  // Two store calls in the first 128-slot batch. Block all later calls.
  auto calls = std::make_shared<std::atomic<int>>(0);
  std::promise<void> allow_tail;
  store->on_call = [calls, gate = allow_tail.get_future().share()] {
    if (++*calls > 2) gate.wait_for(std::chrono::seconds(5));
  };
  const auto grant = manager->Reserve("big", kMany);
  ASSERT_EQ(grant.pending_slots.size(), kMany);
  ASSERT_TRUE(manager->WaitWritable("big", grant.reservation, {grant.pending_slots[0]}).ok);
  EXPECT_EQ(store->written, 128);
  EXPECT_FALSE(manager->Apply("big", {{OpKind::kRelease, grant.pending_slots.back(), ""}}).ok);
  auto detach = std::async(std::launch::async, [&] { return manager->Detach("big"); });
  EXPECT_EQ(detach.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  allow_tail.set_value();
  EXPECT_TRUE(detach.get().ok);
  EXPECT_EQ(store->written, kMany);
  EXPECT_EQ(store->removes, 1);
  EXPECT_FALSE(manager->WaitWritable("big", grant.reservation, grant.pending_slots).ok);
}

// Signal entry to the fake store before it reads any bytes. The 5 s bound
// lets a failing test unwind even if a wait unexpectedly blocks the caller.
struct ReservationStoreGate {
  explicit ReservationStoreGate(FakeStore& store) {
    auto entered = std::make_shared<std::promise<void>>();
    started = entered->get_future();
    store.on_call = [entered, first = std::make_shared<std::atomic<bool>>(true),
                     gate = resume.get_future().share()] {
      if (first->exchange(false)) entered->set_value();
      gate.wait_for(std::chrono::seconds(5));
    };
  }
  std::future<void> started;
  std::promise<void> resume;
};

TEST_F(L1StoreTest, ReservationDropQueuedIsSelectiveAtomicAndSafeAcrossReuse) {
  Bring();
  const auto ids = Cache(0, {"head", "keep-a", "drop", "keep-b", "tail"}, 10);
  ASSERT_EQ(manager->Allocate("p0", kSlots - 5).slots.size(), kSlots - 5);
  ReservationStoreGate gate(*store);
  const auto head = manager->Reserve("p0", 1);
  ASSERT_EQ(head.pending_slots, std::vector<uint32_t>{ids[0]});
  ASSERT_EQ(gate.started.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  const auto middle = manager->Reserve("p0", 3);
  const auto tail = manager->Reserve("p0", 1);
  ASSERT_EQ(middle.pending_slots, (std::vector<uint32_t>{ids[1], ids[2], ids[3]}));
  ASSERT_EQ(tail.pending_slots, std::vector<uint32_t>{ids[4]});

  // Validate every ID before dropping any. A valid prefix followed by a
  // foreign ticket or an invalid ID must leave the entire batch protected.
  EXPECT_FALSE(manager->WaitWritable("p0", middle.reservation, {ids[1], ids[4]}, true).ok);
  EXPECT_FALSE(manager->WaitWritable("p0", middle.reservation, {ids[3], kSlots}, true).ok);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  EXPECT_FALSE(manager->Apply("p0", {{OpKind::kRelease, ids[1], ""}}).ok);
  EXPECT_FALSE(manager->Apply("p0", {{OpKind::kRelease, ids[3], ""}}).ok);

  // Drop the middle entry twice and then an entire queued batch. Neither
  // duplicates nor repeated waits can count a slot as lost more than once.
  ASSERT_TRUE(manager->WaitWritable("p0", middle.reservation, {ids[2], ids[2]}, true).ok);
  ASSERT_TRUE(manager->WaitWritable("p0", middle.reservation, {ids[2]}, true).ok);
  EXPECT_EQ(StatsOf("p0").lost_slots, 1u);
  ASSERT_TRUE(manager->WaitWritable("p0", tail.reservation, tail.pending_slots, true).ok);
  EXPECT_EQ(StatsOf("p0").lost_slots, 2u);
  EXPECT_EQ(store->write_calls, 0);

  // Requeue the very same physical address under a new key and ticket
  // before the worker has a chance to dequeue the old batch.
  Fill(0, ids[2], 77);
  ASSERT_TRUE(
      manager
          ->Apply("p0", {{OpKind::kPublish, ids[2], "replacement"}, {OpKind::kRelease, ids[2], ""}})
          .ok);
  const auto next = manager->Reserve("p0", 1);
  ASSERT_EQ(next.pending_slots, std::vector<uint32_t>{ids[2]});
  EXPECT_FALSE(manager->WaitWritable("p0", middle.reservation, {ids[2]}, true).ok);
  EXPECT_FALSE(manager->Apply("p0", {{OpKind::kRelease, ids[2], ""}}).ok);

  gate.resume.set_value();
  manager->StopBackingStore();
  EXPECT_TRUE(manager->WaitWritable("p0", next.reservation, next.pending_slots).ok);
  EXPECT_TRUE(manager->WaitWritable("p0", middle.reservation, {ids[1], ids[3]}).ok);
  EXPECT_FALSE(manager->HasPendingCopies());
  EXPECT_EQ(StatsOf("p0").lost_slots, 2u);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 4u);
  EXPECT_EQ(store->Order(), (std::vector<std::string>{"head", "keep-a", "keep-b", "replacement"}));
  std::vector<uint8_t> expected(kUnitA, 77);
  expected.insert(expected.end(), kUnitB, 177);
  EXPECT_EQ(store->Object("replacement"), expected);
  EXPECT_TRUE(store->Object("drop").empty());
}

TEST_F(L1StoreTest, ReservationDropQueuedStillFencesInFlightPartOfSameTicket) {
  Bring();
  constexpr uint32_t kMany = 129;  // one active batch of 128, one queued slot
  constexpr uint64_t kUnit = 8;
  Layout layout;
  layout.num_slots = kMany;
  layout.regions = {Region{0, kUnit}};
  ASSERT_TRUE(manager->Attach("big", "many", 2, kMany * kUnit).status.ok);
  ASSERT_TRUE(manager->BindLayout("big", layout).ok);
  ASSERT_EQ(manager->Open("big").num_slots, kMany);
  const auto original = manager->Allocate("big", kMany);
  ASSERT_EQ(original.slots.size(), kMany);
  std::memset(api->bases[2], 9, kMany * kUnit);
  std::vector<Op> ops;
  for (uint32_t id : original.slots) {
    ops.push_back(Op{OpKind::kPublish, id, "k" + std::to_string(id)});
    ops.push_back(Op{OpKind::kRelease, id, ""});
  }
  ASSERT_TRUE(manager->Apply("big", ops).ok);
  ReservationStoreGate gate(*store);
  const auto grant = manager->Reserve("big", kMany);
  ASSERT_EQ(grant.pending_slots.size(), kMany);
  ASSERT_EQ(gate.started.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  const auto first = grant.pending_slots.front();
  const auto last = grant.pending_slots.back();
  auto waiter = std::async(std::launch::async, [&] {
    return manager->WaitWritable("big", grant.reservation, {first, last}, /*drop_queued=*/true);
  });
  // Seeing the loss proves the mixed wait has acquired the pool lock and
  // processed the request, so this check needs no scheduler timing guess.
  EXPECT_TRUE(Eventually([&] { return StatsOf("big").lost_slots == 1; }));
  EXPECT_EQ(waiter.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
  EXPECT_FALSE(manager->Apply("big", {{OpKind::kRelease, first, ""}}).ok);
  EXPECT_TRUE(manager->WaitWritable("big", grant.reservation, {last}).ok);
  std::memset(api->bases[2] + last * kUnit, 42, kUnit);
  EXPECT_TRUE(manager->Apply("big", {{OpKind::kPublish, last, "new-tail"}}).ok);
  gate.resume.set_value();
  EXPECT_TRUE(waiter.get().ok);
  EXPECT_TRUE(manager->WaitWritable("big", grant.reservation, {first}, true).ok);
  EXPECT_EQ(StatsOf("big").written_back_slots, 128u);
  EXPECT_EQ(StatsOf("big").lost_slots, 1u);
  EXPECT_TRUE(store->Object("k128").empty());
  EXPECT_FALSE(manager->HasPendingCopies());
}

TEST_F(L1StoreTest, ReservationKnownRefusalReleasesSourceAndCountsLoss) {
  Bring();
  Cache(0, {"a"}, 1);
  store->refuse_writes = true;
  const auto grant = manager->Reserve("p0", kSlots);
  ASSERT_EQ(grant.pending_slots.size(), 1u);
  manager->StopBackingStore();
  EXPECT_TRUE(manager->WaitWritable("p0", grant.reservation, grant.pending_slots).ok);
  EXPECT_EQ(StatsOf("p0").lost_slots, 1u);
  EXPECT_FALSE(manager->HasPendingCopies());
}

TEST_F(L1StoreTest, ReservationUnknownCompletionQuarantinesSourceAndRegistration) {
  Bring();
  Cache(0, {"a"}, 1);
  store->unknown_write = true;
  const auto grant = manager->Reserve("p0", kSlots);
  ASSERT_EQ(grant.pending_slots.size(), 1u);
  EXPECT_FALSE(manager->WaitWritable("p0", grant.reservation, grant.pending_slots).ok);
  EXPECT_TRUE(manager->HasPendingCopies());
  EXPECT_FALSE(manager->Open("p0").status.ok);
  EXPECT_FALSE(manager->Detach("p0").ok);
  EXPECT_EQ(store->removes, 0);
}

TEST_F(L1StoreTest, UnknownStoreReadRetainsDestinationAndRegistration) {
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  const auto slots = manager->Allocate("p1", 1).slots;
  ASSERT_EQ(slots.size(), 1u);
  store->unknown_read = true;
  FetchOptions options;
  options.dst_slots = slots;
  const auto result = manager->Fetch("p1", {"a"}, options);
  EXPECT_FALSE(result.status.ok);
  EXPECT_TRUE(result.completion_unknown);
  EXPECT_TRUE(result.slots.empty());
  EXPECT_TRUE(manager->HasPendingCopies());
  EXPECT_FALSE(manager->Apply("p1", {{OpKind::kRelease, slots[0], ""}}).ok);
  EXPECT_FALSE(manager->Detach("p1").ok);
  EXPECT_EQ(store->removes, 0);
}

// One call copies "a" from p0 and reads "b" from the store. Only the store's
// read is unknown: p0's copy has landed, so p0 is released and stays usable,
// while the destination keeps its writers and is quarantined.
TEST_F(L1StoreTest, UnknownStoreReadReleasesTheSourceOfALandedPeerCopy) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(([&] {
                Bring();
                Cache(1, {"b"}, 2);
                EvictAll(1);  // "b" is held by the store only
                Cache(0, {"a"}, 1);
                store->unknown_read = true;
                const auto failed = manager->Fetch("p1", {"a", "b"});
                const bool unknown =
                    !failed.status.ok && failed.completion_unknown && failed.slots.empty();
                // The destination is retained: its slots may still be written.
                const bool destination_retained = manager->HasPendingCopies() &&
                                                  !manager->Allocate("p1", 1).status.ok &&
                                                  !manager->Detach("p1").ok;
                // The source is neither pinned nor quarantined: its slot can be
                // taken again, and Clear and Detach return instead of waiting.
                const bool source_free = manager->Allocate("p0", kSlots).slots.size() == kSlots;
                auto clear = std::async(std::launch::async, [&] { return manager->Clear("p0"); });
                if (clear.wait_for(std::chrono::seconds(1)) != std::future_status::ready) _exit(1);
                const bool cleared = clear.get().ok;
                auto detach = std::async(std::launch::async, [&] { return manager->Detach("p0"); });
                if (detach.wait_for(std::chrono::seconds(1)) != std::future_status::ready) _exit(1);
                const bool detached = detach.get().ok;
                const bool released = source_free && cleared && detached;
                _exit(unknown && destination_retained && released ? 0 : 1);
              }()),
              ::testing::ExitedWithCode(0), "");
}

TEST_F(L1StoreTest, UnknownEvictionWriteRetainsSourceAndRegistration) {
  Bring();
  Cache(0, {"a"}, 1);
  store->unknown_write = true;
  const auto result = manager->Allocate("p0", kSlots);
  EXPECT_FALSE(result.status.ok);
  EXPECT_TRUE(result.slots.empty());
  EXPECT_TRUE(manager->HasPendingCopies());
  EXPECT_FALSE(manager->Allocate("p0", 1).status.ok);
  EXPECT_FALSE(manager->Detach("p0").ok);
  EXPECT_EQ(store->removes, 0);
}

TEST_F(L1StoreTest, UnknownPublishWriteQuarantinesWithoutStoppingTheWorker) {
  BringWriteThrough();
  store->unknown_write = true;
  const uint32_t slot = PublishHeld(0, "a", 1);
  ASSERT_TRUE(Eventually([&] { return !manager->Apply("p0", {{OpKind::kHold, slot, ""}}).ok; }));
  EXPECT_TRUE(manager->HasPendingCopies());
  EXPECT_FALSE(manager->Detach("p0").ok);
  manager->StopBackingStore();
  EXPECT_EQ(store->removes, 0);
}

TEST_F(L1StoreTest, ContentAnEngineJustComputedIsNotWrittenToTheStore) {
  Bring();
  Cache(0, {"a", "b", "c"}, 1);
  EXPECT_EQ(store->write_calls, 0);
  EXPECT_EQ(Written(), 0u);
}

TEST_F(L1StoreTest, AnEvictedLastCopyGoesToTheStoreAndComesBackOnFetch) {
  Bring();
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 2u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  EXPECT_EQ(store->write_calls, 1) << "the slots one call evicts go out together";
  // One object a slot: its regions end to end.
  std::vector<uint8_t> expected(kUnitA, 1);
  expected.insert(expected.end(), kUnitB, 101);
  EXPECT_EQ(store->Object("a"), expected);
  std::memset(api->bases[0], 0xEE, kBytes);  // the engine has since reused its pool
  FetchResult fetched = manager->Fetch("p1", {"a", "b", "missing"});
  ASSERT_TRUE(fetched.status.ok) << fetched.status.error;
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
  EXPECT_TRUE(Holds(1, fetched.slots[1], 2));
  EXPECT_EQ(fetched.copied_slots, 2u);
  EXPECT_EQ(fetched.copied_bytes, 2 * kSlotBytes);
  EXPECT_EQ(StatsOf("p1").loaded_slots, 2u);
  EXPECT_EQ(store->read_calls, 1);
  // The pool that evicted it finds it there too.
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u);
}

TEST_F(L1StoreTest, ACopyAnotherPoolStillHoldsIsDroppedNotWritten) {
  Bring();
  Cache(0, {"a"}, 1);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);  // two pools hold "a"
  EvictAll(0);
  EXPECT_EQ(Written(), 0u);
  EXPECT_EQ(store->write_calls, 0);
  // p1's is the last copy in L1 now: that one goes to the store.
  EvictAll(1);
  EXPECT_EQ(StatsOf("p1").written_back_slots, 1u);
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u);
}

TEST_F(L1StoreTest, WithTwoCopiesToKeepOnlyTheLastOneLeftIsWritten) {
  Bring();
  manager->SetEvictionPolicy(2);
  Cache(0, {"a"}, 1);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  EvictAll(0);
  EXPECT_EQ(Written(), 0u) << "p1 still holds it";
  EvictAll(1);
  EXPECT_EQ(Written(), 1u);
  EXPECT_EQ(store->written, 1);
}

TEST_F(L1StoreTest, AKeyLoadedFromTheStoreIsNotWrittenAgain) {
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);  // back in L1, still in the store
  EvictAll(1);
  EXPECT_EQ(Written(), 1u);
  EXPECT_EQ(store->write_calls, 1);
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
}

TEST_F(L1StoreTest, AdaptiveKeepsEarlyLoadsAndRemovesOnlyLoadsAfterPressure) {
  adaptive = true;
  remove_on_load = true;
  remove_delay_ms = 10;  // allow the engine to publish before the first removal attempt
  Bring();
  Cache(0, {"early", "early-held", "late", "late-held"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 4; }));
  EvictAll(0);
  EXPECT_EQ(Written(), 0u);

  // Exercise both store read paths. For an engine-owned destination the
  // engine itself publishes the key after the copy completes.
  const auto load_held = [&](const std::string& key) {
    FetchOptions into;
    into.dst_slots = manager->Allocate("p1", 1).slots;
    ASSERT_EQ(into.dst_slots.size(), 1u);
    ASSERT_EQ(manager->Fetch("p1", {key}, into).copied_slots, 1u);
    ASSERT_TRUE(manager
                    ->Apply("p1", {{OpKind::kPublish, into.dst_slots[0], key},
                                   {OpKind::kRelease, into.dst_slots[0], ""}})
                    .ok);
  };
  ASSERT_EQ(manager->Fetch("p1", {"early"}).copied_slots, 1u);
  load_held("early-held");
  ASSERT_TRUE(Eventually([&] { return StatsOf("p1").unstored_slots == 0; }));
  manager->ReleaseToStore(kSlotBytes, 1);
  ASSERT_EQ(manager->Fetch("p1", {"late"}).copied_slots, 1u);
  load_held("late-held");
  // The later removals give the worker a chance to process any earlier
  // loads. No sleep is needed to check that those copies were kept.
  ASSERT_TRUE(Eventually(
      [&] { return store->Object("late").empty() && store->Object("late-held").empty(); }));
  EXPECT_EQ(store->removed, 2);
  EXPECT_FALSE(store->Object("early").empty());
  EXPECT_FALSE(store->Object("early-held").empty());
  EvictAll(1);
  EXPECT_EQ(Written(), 2u);
  EXPECT_EQ(store->Objects(), 4u);
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
}

TEST_F(L1StoreTest, AdaptiveEmptyHintsAreIgnoredAndStoreClearRestartsPublish) {
  adaptive = true;
  Bring(/*ahead=*/1.0);
  EXPECT_TRUE(manager->ReleaseToStore(0, 1).empty());
  EXPECT_TRUE(manager->ReleaseToStore(kSlotBytes, 0).empty());
  manager->StoreWillDrop(Space(), {});
  PublishHeld(0, "initial", 1);
  ASSERT_TRUE(Eventually([&] { return !store->Object("initial").empty(); }));
  // Even with nothing eligible to name, a positive request means pressure.
  EXPECT_TRUE(manager->ReleaseToStore(kSlotBytes, 1).empty());
  PublishHeld(0, "held", 2);
  Cache(0, {"cold"}, 3);
  // A held block is only eligible for publish. A cached one can still be
  // written by the regular ahead worker after the publish queue is idle.
  ASSERT_TRUE(Eventually([&] { return !store->Object("cold").empty(); }));
  EXPECT_TRUE(store->Object("held").empty());
  store->Drop("initial");
  store->Drop("cold");
  manager->StoreCleared();
  PublishHeld(0, "restart", 4);
  ASSERT_TRUE(Eventually([&] { return !store->Object("restart").empty(); }));
}

TEST_F(L1StoreTest, AdaptiveStoreDropTriggersEvenWithReleaseAndLoadRemoveDisabled) {
  adaptive = true;
  release_held = false;
  Bring(/*ahead=*/1.0);
  EXPECT_TRUE(manager->ReleaseToStore(kSlotBytes, 1).empty());
  PublishHeld(0, "initial", 1);
  ASSERT_TRUE(Eventually([&] { return !store->Object("initial").empty(); }));
  StoreEvicts("initial");
  PublishHeld(0, "held", 2);
  Cache(1, {"cold"}, 3);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p1").written_ahead_slots == 1; }));
  EXPECT_TRUE(store->Object("held").empty());
  EvictAll(1);
  ASSERT_EQ(manager->Fetch("p0", {"cold"}).copied_slots, 1u);
  manager->StopBackingStore();
  EXPECT_EQ(store->remove_calls, 0);
  EXPECT_FALSE(store->Object("cold").empty());
}

// What the startup warning is about: adaptive with no write path for after the
// switch. A block published before the store asks for space is written; one
// published after it is written by nobody, and is lost when L1 evicts it.
TEST_F(L1StoreTest, AdaptiveWithoutAheadOrEvictionWritesLosesWhatIsPublishedAfterPressure) {
  adaptive = true;
  Bring(/*ahead=*/0.0, /*write_at_eviction=*/false);
  Cache(0, {"before"}, 1);
  ASSERT_TRUE(Eventually([&] { return !store->Object("before").empty(); }));
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  manager->ReleaseToStore(kSlotBytes, 1);
  Cache(0, {"after"}, 2);
  EvictAll(0);
  manager->StopBackingStore();
  EXPECT_FALSE(store->Object("before").empty());
  EXPECT_TRUE(store->Object("after").empty());
  EXPECT_EQ(StatsOf("p0").lost_slots, 1u);
}

TEST_F(L1StoreTest, LoadAndRemoveGivesUpTheStoresCopyAndWritesTheBlockAgainAtEviction) {
  remove_on_load = true;
  Bring();
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);
  ASSERT_EQ(store->Objects(), 2u);
  ASSERT_EQ(manager->Fetch("p1", {"a", "b"}).slots.size(), 2u);  // back in L1
  ASSERT_TRUE(Eventually([&] { return store->removed == 2; })) << "the store keeps what it served";
  EXPECT_EQ(store->Objects(), 0u) << "a loaded block is in L1 or in the store, never both";
  EXPECT_EQ(Written(), 2u);
  EvictAll(1);  // the last L1 copies go: nothing else holds the content now
  EXPECT_EQ(Written(), 4u) << "a block the store gave up is written again";
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
  EXPECT_EQ(store->Objects(), 2u);
  FetchResult back = manager->Fetch("p0", {"a", "b"});
  ASSERT_EQ(back.slots.size(), 2u);
  EXPECT_TRUE(Holds(0, back.slots[0], 1));
  EXPECT_TRUE(Holds(0, back.slots[1], 2));
}

// As an engine loads: into slots it holds, which it then publishes itself.
TEST_F(L1StoreTest, LoadAndRemoveGivesUpTheCopyOfABlockLoadedIntoHeldSlots) {
  remove_on_load = true;
  Bring();
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);
  ASSERT_EQ(store->Objects(), 2u);
  AllocateResult held = manager->Allocate("p1", 2);
  ASSERT_EQ(held.slots.size(), 2u);
  FetchOptions into;
  into.dst_slots = held.slots;
  FetchResult filled = manager->Fetch("p1", {"a", "b"}, into);
  ASSERT_EQ(filled.copied_slots, 2u);
  ASSERT_TRUE(manager
                  ->Apply("p1", {Op{OpKind::kPublish, held.slots[0], "a"},
                                 Op{OpKind::kPublish, held.slots[1], "b"}})
                  .ok);
  bool gone = false;
  for (int i = 0; i < 12000 && !gone; ++i) {
    gone = store->removed == 2;
    if (!gone) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(gone) << "the store keeps what the engine loaded";
  EXPECT_EQ(store->Objects(), 0u);
  ASSERT_TRUE(manager
                  ->Apply("p1", {Op{OpKind::kRelease, held.slots[0], ""},
                                 Op{OpKind::kRelease, held.slots[1], ""}})
                  .ok);
  const int written_before = store->written;
  EvictAll(1);
  EXPECT_EQ(store->written, written_before + 2) << "a real write, not one the store already had";
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
  FetchResult back = manager->Fetch("p0", {"a", "b"});
  ASSERT_EQ(back.slots.size(), 2u);
  EXPECT_TRUE(Holds(0, back.slots[0], 1));
  EXPECT_TRUE(Holds(0, back.slots[1], 2));
}

// Without the switch the same load leaves the store's copy where it is, and
// the write of the block when it leaves L1 copies nothing.
TEST_F(L1StoreTest, WithoutLoadAndRemoveABlockLoadedIntoHeldSlotsIsNotCopiedAgain) {
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  AllocateResult held = manager->Allocate("p1", 1);
  FetchOptions into;
  into.dst_slots = held.slots;
  ASSERT_EQ(manager->Fetch("p1", {"a"}, into).copied_slots, 1u);
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kPublish, held.slots[0], "a"}}).ok);
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kRelease, held.slots[0], ""}}).ok);
  const int written_before = store->written;
  EvictAll(1);
  EXPECT_EQ(store->written, written_before) << "the store had it: nothing is copied";
  EXPECT_EQ(store->remove_calls, 0);
}

TEST_F(L1StoreTest, LoadAndRemoveLeavesAKeyNoPoolHoldsAnyMore) {
  remove_on_load = true;
  remove_delay_ms = 300;
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  EvictAll(1);  // gone from L1 before the removal is due: the store has the only copy
  std::this_thread::sleep_for(std::chrono::milliseconds(6500));  // every retry has run
  EXPECT_EQ(store->removed, 0);
  EXPECT_EQ(store->Objects(), 1u);
  EXPECT_EQ(Written(), 1u);
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u) << "the last copy was removed";
}

TEST_F(L1StoreTest, LoadAndRemoveKeepsTheMarkOfAKeyTheStoreKeeps) {
  remove_on_load = true;
  Bring();
  store->keep_on_remove = true;  // as a store whose reader still leases the key
  Cache(0, {"a"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  ASSERT_TRUE(Eventually([&] { return store->remove_calls >= 1; }));
  EvictAll(1);
  EXPECT_EQ(Written(), 1u) << "the store still has it: evicting the copy writes nothing";
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u);
}

// Without a write at eviction a block the store gave up would never come back:
// the switch is ignored, and the store keeps what a pool loads.
TEST_F(L1StoreTest, LoadAndRemoveIsIgnoredWhenEvictionCannotWrite) {
  remove_on_load = true;
  BringWriteThrough(/*ahead=*/0.0, /*write_at_eviction=*/false);
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(store->remove_calls, 0);
  EvictAll(1);
  FetchResult back = manager->Fetch("p0", {"a"});
  ASSERT_EQ(back.slots.size(), 1u);
  EXPECT_TRUE(Holds(0, back.slots[0], 1));
}

TEST_F(L1StoreTest, WithoutLoadAndRemoveTheStoreIsNeverAskedToGiveAKeyUp) {
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(store->remove_calls, 0);
  EXPECT_EQ(store->Objects(), 1u);
}

TEST_F(L1StoreTest, FetchIntoHeldSlotsFillsThemFromTheStore) {
  Bring();
  Cache(0, {"a", "b"}, 5);
  EvictAll(0);
  AllocateResult held = manager->Allocate("p1", 2);
  FetchOptions into;
  into.dst_slots = held.slots;
  FetchResult fetched = manager->Fetch("p1", {"a", "b"}, into);
  ASSERT_TRUE(fetched.status.ok) << fetched.status.error;
  EXPECT_EQ(fetched.copied_slots, 2u);
  EXPECT_TRUE(Holds(1, held.slots[0], 5));
  EXPECT_TRUE(Holds(1, held.slots[1], 6));
  EXPECT_EQ(StatsOf("p1").loaded_slots, 2u);
}

TEST_F(L1StoreTest, AProbeCountsWhatTheStoreHoldsAndCopiesNothing) {
  Bring();
  Cache(0, {"a", "b"}, 5);
  EvictAll(0);         // "a" and "b" are in the store only
  Cache(0, {"c"}, 7);  // "c" is in p0 only
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("p1", {"a", "b", "c", "missing", "a"}, probe).available, 3u);
  EXPECT_EQ(store->lookups, 1) << "one lookup for the keys no pool holds";
  EXPECT_EQ(store->probe_lookups, 1) << "a probe asks as a lookup: its fetch may come later";
  EXPECT_EQ(store->read_calls, 0);
  // Keys the pools hold are not asked about at all.
  EXPECT_EQ(manager->Fetch("p1", {"c"}, probe).available, 1u);
  EXPECT_EQ(store->lookups, 1);
}

TEST_F(L1StoreTest, AFetchTakesWhatPoolsHoldFromThemAndTheRestFromTheStore) {
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);         // "a" is in the store only
  Cache(0, {"b"}, 2);  // "b" is in p0 only
  FetchResult fetched = manager->Fetch("p1", {"a", "b"});
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
  EXPECT_TRUE(Holds(1, fetched.slots[1], 2));
  EXPECT_EQ(store->probe_lookups, 0) << "a fetch reads at once and asks without a lookup's hold";
  EXPECT_EQ(fetched.copied_bytes, 2 * kSlotBytes);
  EXPECT_EQ(StatsOf("p1").loaded_slots, 1u);
  EXPECT_EQ(StatsOf("p0").served_out_slots, 1u);
}

TEST_F(L1StoreTest, WhatTheStoreKeepsIsTheStoresDecision) {
  Bring();
  store->capacity = 4;
  Cache(0, {"a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"}, 1);
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 8u);
  EXPECT_EQ(store->Objects(), 4u);
  // The pools kept no index of their own to disagree with the store's.
  EXPECT_TRUE(manager->Fetch("p1", {"a0"}).slots.empty());
  FetchResult kept = manager->Fetch("p1", {"a4", "a7"});
  ASSERT_EQ(kept.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, kept.slots[0], 5));
  EXPECT_TRUE(Holds(1, kept.slots[1], 8));
}

TEST_F(L1StoreTest, AKeyTheStoreDropsBeforeItIsReadEndsTheFetchThere) {
  Bring();
  Cache(0, {"a", "b", "c", "d"}, 1);
  EvictAll(0);
  store->after_lookup = [&] { store->Drop("b"); };  // evicted between lookup and read
  FetchResult fetched = manager->Fetch("p1", {"a", "b", "c"});
  store->after_lookup = nullptr;
  ASSERT_TRUE(fetched.status.ok) << fetched.status.error;
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
  EXPECT_EQ(fetched.copied_slots, 1u);
  EXPECT_EQ(fetched.copied_bytes, kSlotBytes);
  // The slots taken for "b" and "c" are free again, and nothing is pinned.
  EXPECT_EQ(StatsOf("p1").cached, 1u);
  EXPECT_EQ(StatsOf("p1").vacant, kSlots - 1);
  // Into held slots, the same: the leading keys that landed.
  store->after_lookup = [&] { store->Drop("d"); };
  AllocateResult held = manager->Allocate("p0", 2);
  FetchOptions into;
  into.dst_slots = held.slots;
  FetchResult filled = manager->Fetch("p0", {"c", "d"}, into);
  store->after_lookup = nullptr;
  EXPECT_EQ(filled.slots.size(), 1u);
  EXPECT_EQ(filled.copied_slots, 1u);
  EXPECT_TRUE(Holds(0, held.slots[0], 3));
  // What the store still has is still served.
  EXPECT_EQ(manager->Fetch("p1", {"c"}).slots.size(), 1u);
}

TEST_F(L1StoreTest, WritingAheadLeavesTheEvictionNothingToWrite) {
  Bring(/*ahead=*/1.0);
  Cache(0, {"a", "b", "c"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 3; }));
  const int calls = store->write_calls;
  EvictAll(0);
  EXPECT_EQ(store->write_calls, calls);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 0u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  FetchResult fetched = manager->Fetch("p1", {"a", "b", "c"});
  ASSERT_EQ(fetched.slots.size(), 3u);
  EXPECT_TRUE(Holds(1, fetched.slots[2], 3));
}

TEST_F(L1StoreTest, AKeyWrittenAheadIsNotWrittenAgainByThePoolThatEvictsItsLastCopy) {
  Bring(/*ahead=*/1.0);
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 1; }));
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);  // p1 holds a copy as well
  EvictAll(0);                                              // a spare copy: dropped
  EvictAll(1);  // the last copy, of a key the store was already given
  EXPECT_EQ(Written(), 0u);
  EXPECT_EQ(store->written, 1);
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
}

TEST_F(L1StoreTest, WritingAheadSkipsWhatItsOwnerIsStillWriting) {
  Bring(/*ahead=*/1.0);
  AllocateResult got = manager->Allocate("p0", 1);
  ASSERT_TRUE(manager
                  ->Apply("p0",
                          {Op{OpKind::kPublish, got.slots[0], "late"},
                           Op{OpKind::kRelease, got.slots[0], ""}},
                          /*stamp=*/900)
                  .ok);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(StatsOf("p0").written_ahead_slots, 0u);
  Fill(0, got.slots[0], 9);  // the forward lands
  ASSERT_TRUE(manager->Commit("p0", 900).ok);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 1; }));
  EvictAll(0);
  FetchResult fetched = manager->Fetch("p1", {"late"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 9));
}

TEST_F(L1StoreTest, AnEvictedSlotItsOwnerIsStillWritingIsLostNotWritten) {
  Bring();
  AllocateResult got = manager->Allocate("p0", 1);
  ASSERT_TRUE(manager
                  ->Apply("p0",
                          {Op{OpKind::kPublish, got.slots[0], "late"},
                           Op{OpKind::kRelease, got.slots[0], ""}},
                          /*stamp=*/900)
                  .ok);
  EvictAll(0);  // before the owner's Commit reaches the stamp
  EXPECT_EQ(store->write_calls, 0);
  EXPECT_EQ(StatsOf("p0").lost_slots, 1u);
}

TEST_F(L1StoreTest, AnEvictionThatMayNotWaitForTheStoreLosesWhatWasNotWrittenAhead) {
  // A writer ahead whose share, a tenth of eight slots, is no whole slot: it
  // runs and writes nothing. (With no writer at all the pools never write, and
  // what they evict is dropped, not lost: see below.)
  Bring(/*ahead=*/0.1, /*write_at_eviction=*/false);
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);
  EXPECT_EQ(store->write_calls, 0);
  EXPECT_EQ(StatsOf("p0").lost_slots, 2u);
  EXPECT_EQ(StatsOf("p0").dropped_unwritten_slots, 0u);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
}

TEST_F(L1StoreTest, AWriteTheStoreRefusesLosesTheContentAndSaysSo) {
  Bring();
  Cache(0, {"a"}, 1);
  store->refuse_writes = true;
  EvictAll(0);
  store->refuse_writes = false;
  EXPECT_EQ(StatsOf("p0").written_back_slots, 0u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 1u);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
}

// ------------------- pools that never write to the store ------------------- //

// The variables `BackingStoreOptionsFromEnv` reads the write paths from, set
// for one scope and put back after it. nullptr: unset.
class WriteEnv {
 public:
  WriteEnv(const char* write, const char* ahead, const char* at_eviction) {
    const char* values[] = {write, ahead, at_eviction};
    for (size_t i = 0; i < 3; ++i) {
      const char* old = std::getenv(kNames[i]);
      had_[i] = old != nullptr;
      if (had_[i]) old_[i] = old;
      Set(kNames[i], values[i]);
    }
  }
  ~WriteEnv() {
    for (size_t i = 0; i < 3; ++i) Set(kNames[i], had_[i] ? old_[i].c_str() : nullptr);
  }
  WriteEnv(const WriteEnv&) = delete;
  WriteEnv& operator=(const WriteEnv&) = delete;

 private:
  static void Set(const char* name, const char* value) {
    if (value == nullptr) {
      unsetenv(name);
    } else {
      setenv(name, value, 1);
    }
  }
  static constexpr const char* kNames[3] = {"UMBP_L1_DRAM_WRITE", "UMBP_L1_DRAM_AHEAD",
                                            "UMBP_L1_DRAM_WRITE_AT_EVICTION"};
  bool had_[3] = {false, false, false};
  std::string old_[3];
};

BackingStoreOptions OptionsFromEnv(const char* write, const char* ahead, const char* at_eviction) {
  WriteEnv env(write, ahead, at_eviction);
  return BackingStoreOptionsFromEnv();
}

TEST(L1StoreOptionsTest, TheWritePathsAreReadAsBeforeFromEveryOldValue) {
  for (const char* write : {static_cast<const char*>(nullptr), "", "ahead", "neither"}) {
    SCOPED_TRACE(write == nullptr ? "(unset)" : write);
    BackingStoreOptions options = OptionsFromEnv(write, nullptr, nullptr);
    EXPECT_EQ(options.ahead, 0.0);
    EXPECT_TRUE(options.write_at_eviction);
    EXPECT_FALSE(options.write_at_publish);
    EXPECT_TRUE(options.Writes());
    options = OptionsFromEnv(write, "0.25", "0");
    EXPECT_EQ(options.ahead, 0.25);
    EXPECT_FALSE(options.write_at_eviction);
    EXPECT_FALSE(options.write_at_publish);
    EXPECT_TRUE(options.Writes());
  }
  BackingStoreOptions options = OptionsFromEnv("publish", nullptr, nullptr);
  EXPECT_EQ(options.ahead, 0.0);
  EXPECT_TRUE(options.write_at_eviction);
  EXPECT_TRUE(options.write_at_publish);
  // Write-through with neither fallback still writes.
  options = OptionsFromEnv("publish", "0", "0");
  EXPECT_EQ(options.ahead, 0.0);
  EXPECT_FALSE(options.write_at_eviction);
  EXPECT_TRUE(options.write_at_publish);
  EXPECT_TRUE(options.Writes());
  options = OptionsFromEnv("publish", "0.5", "1");
  EXPECT_EQ(options.ahead, 0.5);
  EXPECT_TRUE(options.write_at_eviction);
  EXPECT_TRUE(options.write_at_publish);
  // Main's adaptive policy still starts with publish writes without a fallback.
  options = OptionsFromEnv("adaptive", "0", "0");
  EXPECT_TRUE(options.adaptive);
  EXPECT_FALSE(options.write_at_publish);
  EXPECT_FALSE(options.write_at_eviction);
  EXPECT_TRUE(options.Writes());
}

TEST(L1StoreOptionsTest, OffLeavesNoWritePathOnWhateverTheOtherVariablesSay) {
  for (const char* ahead : {static_cast<const char*>(nullptr), "0", "0.5", "1"}) {
    for (const char* at_eviction : {static_cast<const char*>(nullptr), "0", "1"}) {
      SCOPED_TRACE(std::string(ahead == nullptr ? "(unset)" : ahead) + " / " +
                   (at_eviction == nullptr ? "(unset)" : at_eviction));
      const BackingStoreOptions options = OptionsFromEnv("off", ahead, at_eviction);
      EXPECT_EQ(options.ahead, 0.0);
      EXPECT_FALSE(options.write_at_eviction);
      EXPECT_FALSE(options.write_at_publish);
      EXPECT_FALSE(options.Writes());
    }
  }
}

TEST(L1StoreOptionsTest, TheThreeVariablesThatUsedToSpellItGiveTheSameOptionsAsOff) {
  const BackingStoreOptions off = OptionsFromEnv("off", "1", "1");
  const BackingStoreOptions spelled = OptionsFromEnv("ahead", "0", "0");
  EXPECT_FALSE(spelled.Writes());
  EXPECT_EQ(spelled.ahead, off.ahead);
  EXPECT_EQ(spelled.write_at_eviction, off.write_at_eviction);
  EXPECT_EQ(spelled.write_at_publish, off.write_at_publish);
  EXPECT_EQ(spelled.threads, off.threads);
  EXPECT_EQ(spelled.release_held, off.release_held);
  // Unset is `ahead`.
  EXPECT_FALSE(OptionsFromEnv(nullptr, "0", "0").Writes());
}

// The startup line: what it said before for every setting that writes, and
// the plain truth for one that does not.
TEST(L1StoreOptionsTest, TheStartupLineSaysWhatIsWrittenAndWhenNothingIs) {
  BackingStoreOptions options;
  EXPECT_EQ(DescribeBackingStoreWrites(options),
            "a key's last L1 copy is written at its eviction, over 4 store calls at once");
  options.ahead = 0.25;
  EXPECT_EQ(DescribeBackingStoreWrites(options),
            "a key's last L1 copy is written at its eviction and ahead of it, over 4 store calls "
            "at once");
  options.write_at_eviction = false;
  EXPECT_EQ(
      DescribeBackingStoreWrites(options),
      "a key's last L1 copy is written only ahead of its eviction, over 4 store calls at once");
  options = BackingStoreOptions{};
  options.write_at_publish = true;
  options.threads = 2;
  EXPECT_EQ(DescribeBackingStoreWrites(options),
            "every block is written once its publish has landed (UMBP_L1_DRAM_WRITE=publish); "
            "what that misses, a key's last L1 copy is written at its eviction, over 2 store "
            "calls at once");
  options.write_at_eviction = false;
  EXPECT_EQ(DescribeBackingStoreWrites(options),
            "every block is written once its publish has landed (UMBP_L1_DRAM_WRITE=publish); "
            "what that misses, no fallback write is enabled, over 2 store calls at once");
  const std::string never =
      "this server's L1 pools never write to the store (UMBP_L1_DRAM_WRITE=off, or "
      "UMBP_L1_DRAM_AHEAD=0 with UMBP_L1_DRAM_WRITE_AT_EVICTION=0): a block whose last L1 copy "
      "is evicted is dropped; what the store holds is still fetched from it, over 4 store calls "
      "at once";
  EXPECT_EQ(DescribeBackingStoreWrites(OptionsFromEnv("off", "1", "1")), never);
  EXPECT_EQ(DescribeBackingStoreWrites(OptionsFromEnv("ahead", "0", "0")), never);
  EXPECT_EQ(DescribeBackingStoreWrites(OptionsFromEnv("adaptive", "0", "0")),
            "publish and retain loaded copies until pressure (UMBP_L1_DRAM_WRITE=adaptive); "
            "after pressure no block is written, over 4 store calls at once");
}

// The two ways to have pools that never write: the switch, here over
// variables that ask for writes, and the three variables that used to spell
// it. Everything below holds for both.
struct NoWrites {
  const char* name;
  const char* write;
  const char* ahead;
  const char* at_eviction;
};
void PrintTo(const NoWrites& how, std::ostream* os) { *os << how.name; }

class L1StoreNoWritesTest : public L1StoreTest, public ::testing::WithParamInterface<NoWrites> {
 protected:
  void BringNoWrites() {
    const NoWrites& how = GetParam();
    BackingStoreOptions options = OptionsFromEnv(how.write, how.ahead, how.at_eviction);
    options.threads = 2;
    options.release_held = release_held;
    api = std::make_shared<RecordingApi>();
    store = std::make_shared<FakeStore>();
    manager = std::make_unique<PoolManager>(api);
    manager->SetBackingStore(store, options);
    L1PoolTest::BringPools();
  }

  // Another server's pool over the same store, one that writes -- the prefill
  // tray's -- caches `keys` and evicts them: they are in the store, put there
  // by someone else, and in no pool.
  void AnotherServerStores(const std::vector<std::string>& keys, uint8_t first) {
    auto other_api = std::make_shared<RecordingApi>();
    PoolManager other(other_api);
    BackingStoreOptions writes;
    writes.threads = 2;
    other.SetBackingStore(store, writes);
    ASSERT_TRUE(other.Attach("q0", "g", 0, kBytes).status.ok);
    ASSERT_TRUE(other.BindLayout("q0", TestLayout()).ok);
    ASSERT_EQ(other.Open("q0").num_slots, kSlots);
    AllocateResult got = other.Allocate("q0", static_cast<uint32_t>(keys.size()));
    ASSERT_EQ(got.slots.size(), keys.size());
    std::vector<Op> ops;
    for (size_t i = 0; i < keys.size(); ++i) {
      const uint8_t value = static_cast<uint8_t>(first + i);
      std::memset(other_api->bases[0] + got.slots[i] * kUnitA, value, kUnitA);
      std::memset(other_api->bases[0] + kSlots * kUnitA + got.slots[i] * kUnitB, value + 100,
                  kUnitB);
      ops.push_back(Op{OpKind::kPublish, got.slots[i], keys[i]});
    }
    for (uint32_t slot : got.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
    ASSERT_TRUE(other.Apply("q0", ops).ok);
    ASSERT_EQ(other.Allocate("q0", kSlots).slots.size(), kSlots);
    ASSERT_EQ(store->Objects(), keys.size());
  }
};

TEST_P(L1StoreNoWritesTest, NothingIsOfferedToTheStoreAndNoWriterIsStarted) {
  BringNoWrites();
  EXPECT_FALSE(manager->StoreWriterStarted());
  Cache(0, {"a", "b"}, 1);
  // Held and landed: what write-through takes at once, and a writer ahead next.
  const uint32_t held = PublishHeld(1, "c", 3);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(store->write_calls, 0);
  EvictAll(0);
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kRelease, held, ""}}).ok);
  EvictAll(1);
  EXPECT_EQ(store->write_calls, 0);
  EXPECT_EQ(store->Objects(), 0u);
  for (const char* id : {"p0", "p1"}) {
    const PoolStats stats = StatsOf(id);
    EXPECT_EQ(stats.offered_slots, 0u) << id;
    EXPECT_EQ(stats.written_back_slots + stats.written_ahead_slots, 0u) << id;
  }
  EXPECT_FALSE(manager->StoreWriterStarted());
}

TEST_P(L1StoreNoWritesTest, AnEvictedLastCopyIsCountedDroppedUnwrittenAndNotLost) {
  BringNoWrites();
  Cache(0, {"a", "b"}, 1);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);  // two pools hold "a"
  EvictAll(0);                                              // "a": a spare copy; "b": the last
  EXPECT_EQ(StatsOf("p0").dropped_unwritten_slots, 1u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  EXPECT_TRUE(manager->Fetch("p0", {"b"}).slots.empty()) << "dropped: it is nowhere";
  EvictAll(1);  // p1's is the last copy of "a" now
  EXPECT_EQ(StatsOf("p1").dropped_unwritten_slots, 1u);
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
  // Content its owner is still writing could not have been written either
  // way: with no write due, that is a drop like the others.
  AllocateResult got = manager->Allocate("p0", 1);
  ASSERT_TRUE(manager
                  ->Apply("p0",
                          {Op{OpKind::kPublish, got.slots[0], "late"},
                           Op{OpKind::kRelease, got.slots[0], ""}},
                          /*stamp=*/900)
                  .ok);
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").dropped_unwritten_slots, 2u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  EXPECT_EQ(store->write_calls, 0);
}

TEST_P(L1StoreNoWritesTest, AFetchStillFindsAndLoadsWhatAnotherServerPutInTheStore) {
  BringNoWrites();
  AnotherServerStores({"a", "b"}, 1);
  const int writes = store->write_calls;
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("p0", {"a", "b", "missing"}, probe).available, 2u);
  FetchResult fetched = manager->Fetch("p0", {"a", "b", "missing"});
  ASSERT_TRUE(fetched.status.ok) << fetched.status.error;
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_TRUE(Holds(0, fetched.slots[0], 1));
  EXPECT_TRUE(Holds(0, fetched.slots[1], 2));
  EXPECT_EQ(StatsOf("p0").loaded_slots, 2u);
  // In L1 again and still in the store: evicting it drops nothing.
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").dropped_unwritten_slots, 0u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  FetchResult again = manager->Fetch("p1", {"a", "b"});
  ASSERT_EQ(again.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, again.slots[1], 2));
  EXPECT_EQ(store->write_calls, writes) << "read, never written";
}

TEST_P(L1StoreNoWritesTest, TheStoresOwnEvictionIsStillToldToThePoolsAndAskedOfThem) {
  BringNoWrites();
  AnotherServerStores({"a", "b"}, 1);
  const int writes = store->write_calls;
  ASSERT_EQ(manager->Fetch("p0", {"a", "b"}).slots.size(), 2u);
  // A store that must evict is still named what the pools hold of its keys.
  EXPECT_EQ(Released(8), (std::vector<std::string>{"b", "a"}));
  StoreEvicts("a");
  EXPECT_EQ(StatsOf("p0").store_dropped_held_slots, 1u);
  EXPECT_EQ(StatsOf("p0").store_dropped_keys, 1u);
  // "a" is in L1 alone now, and is not written again: its eviction drops it.
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").dropped_unwritten_slots, 1u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  EXPECT_EQ(store->write_calls, writes);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
  EXPECT_EQ(manager->Fetch("p1", {"b"}).slots.size(), 1u);
}

// Enough evictions for the line that reports them, and with it the line of
// a pool that never reaches the one a write-back logs.
TEST_P(L1StoreNoWritesTest, EveryDroppedLastCopyIsCountedOverManyEvictions) {
  BringNoWrites();
  const uint64_t rounds = 16384 / kSlots + 1;
  const std::vector<std::string> keys = {"k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7"};
  for (uint64_t round = 0; round < rounds; ++round) {
    Cache(0, keys, 1);
    EvictAll(0);
  }
  const PoolStats stats = StatsOf("p0");
  EXPECT_EQ(stats.evicted, rounds * kSlots);
  EXPECT_EQ(stats.dropped_unwritten_slots, rounds * kSlots);
  EXPECT_EQ(stats.lost_slots, 0u);
  EXPECT_EQ(store->write_calls, 0);
}

INSTANTIATE_TEST_SUITE_P(
    WriteOff, L1StoreNoWritesTest,
    ::testing::Values(NoWrites{"Off", "off", "1", "1"},
                      NoWrites{"AheadZeroAndNoWriteAtEviction", "ahead", "0", "0"}),
    [](const ::testing::TestParamInfo<NoWrites>& info) { return std::string(info.param.name); });

// With a write path on, the counters mean what they meant: a write that was
// due and was refused, or could not be made, is lost.
TEST_F(L1StoreTest, WithAWritePathOnARefusedOrImpossibleWriteIsLostAndNothingIsDroppedUnwritten) {
  Bring();
  EXPECT_FALSE(manager->StoreWriterStarted()) << "writes at eviction need no writer";
  Cache(0, {"a"}, 1);
  store->refuse_writes = true;
  EvictAll(0);
  store->refuse_writes = false;
  EXPECT_EQ(store->write_calls, 1);
  EXPECT_EQ(StatsOf("p0").lost_slots, 1u);
  AllocateResult got = manager->Allocate("p0", 1);
  ASSERT_TRUE(manager
                  ->Apply("p0",
                          {Op{OpKind::kPublish, got.slots[0], "late"},
                           Op{OpKind::kRelease, got.slots[0], ""}},
                          /*stamp=*/900)
                  .ok);
  EvictAll(0);  // before the owner's Commit reaches the stamp: nothing to read out
  EXPECT_EQ(StatsOf("p0").lost_slots, 2u);
  EXPECT_EQ(StatsOf("p0").dropped_unwritten_slots, 0u);
}

TEST_F(L1StoreTest, AWriterIsStartedOnlyForAWriterAheadOrWriteThrough) {
  Bring(/*ahead=*/0.5);
  EXPECT_TRUE(manager->StoreWriterStarted());
  BringWriteThrough(/*ahead=*/0.0, /*write_at_eviction=*/false);
  EXPECT_TRUE(manager->StoreWriterStarted());
}

TEST_F(L1StoreTest, ClearingAPoolPutsWhatItsGroupWroteOutOfReach) {
  Bring(/*ahead=*/1.0);
  Cache(0, {"a"}, 1);
  EvictAll(0);
  Cache(1, {"kept"}, 4);  // p1 has it written ahead, and still holds it
  ASSERT_TRUE(Eventually([&] { return StatsOf("p1").written_ahead_slots == 1; }));
  ASSERT_EQ(store->Objects(), 2u);
  ASSERT_TRUE(manager->Clear("p0").ok);
  // The store cannot delete: the objects are still there, and not found.
  EXPECT_EQ(store->Objects(), 2u);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("p0", {"a"}, probe).available, 0u);
  // What the group still holds in L1 is written again, where it now looks.
  ASSERT_TRUE(Eventually([&] { return StatsOf("p1").written_ahead_slots == 2; }));
  EXPECT_EQ(store->Spaces(), 2u);
  EvictAll(1);
  FetchResult fetched = manager->Fetch("p0", {"kept"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(0, fetched.slots[0], 4));
}

TEST_F(L1StoreTest, WithoutAStoreAnEvictedSlotIsGone) {
  api = std::make_shared<RecordingApi>();
  manager = std::make_unique<PoolManager>(api);
  L1PoolTest::BringPools();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 0u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
}

TEST_F(L1StoreTest, APoolsMemoryIsMadeKnownToTheStoreWhenItAttachesAndNeverOnACopy) {
  Bring();
  EXPECT_EQ(store->adds, 2);  // one allocation a pool
  EXPECT_EQ(store->Regions(), 2u);
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a", "b"}).slots.size(), 2u);
  EXPECT_EQ(store->adds, 2);
  EXPECT_EQ(store->removes, 0);
  ASSERT_TRUE(manager->Detach("p0").ok);
  EXPECT_EQ(store->removes, 1);
  manager.reset();
  EXPECT_EQ(store->removes, 2);
  EXPECT_EQ(store->Regions(), 0u);
}

TEST_F(L1StoreTest, APoolTheStoreDidNotTakeKeepsNoEvictedContent) {
  api = std::make_shared<RecordingApi>();
  store = std::make_shared<FakeStore>();
  store->refuse_memory = true;
  manager = std::make_unique<PoolManager>(api);
  manager->SetBackingStore(store);
  L1PoolTest::BringPools();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  EXPECT_EQ(store->write_calls, 0);
  EXPECT_EQ(store->lookups, 0);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
}

TEST_F(L1StoreTest, EveryStoreCallIsMadeWithoutThePoolsLock) {
  Bring();
  // Anything that takes the pool manager's lock: it would never return if a
  // store call were made with the lock held.
  int calls = 0;
  store->on_call = [&] {
    ++calls;
    (void)manager->Stats();
  };
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);                                                   // Write
  ASSERT_EQ(manager->Fetch("p1", {"a", "b"}).slots.size(), 2u);  // Contains, Read
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("p0", {"a", "nope"}, probe).available, 1u);  // Contains
  EXPECT_EQ(calls, 4);
  store->on_call = nullptr;
}

TEST_F(L1StoreTest, AStoppedStoreIsNotWrittenOrReadButStillGetsItsMemoryBack) {
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  manager->StopBackingStore();
  Cache(0, {"b"}, 2);
  EvictAll(0);
  EXPECT_EQ(store->write_calls, 1);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
  EXPECT_EQ(store->lookups, 0);
  manager.reset();
  EXPECT_EQ(store->removes, 2);
}

// A burst of evictions goes out as a few store calls side by side, and comes
// back the same way.
TEST_F(L1StoreTest, ABurstIsSplitOverSeveralStoreCalls) {
  constexpr uint32_t kMany = 70;
  constexpr uint64_t kUnit = 8;
  api = std::make_shared<RecordingApi>();
  store = std::make_shared<FakeStore>();
  manager = std::make_unique<PoolManager>(api);
  BackingStoreOptions options;
  options.threads = 3;
  manager->SetBackingStore(store, options);
  Layout layout;
  layout.num_slots = kMany;
  layout.regions = {Region{0, kUnit}};
  for (int device : {0, 1}) {
    const std::string id = "big" + std::to_string(device);
    ASSERT_TRUE(manager->Attach(id, "many", device, kMany * kUnit).status.ok);
    ASSERT_TRUE(manager->BindLayout(id, layout).ok);
    ASSERT_EQ(manager->Open(id).num_slots, kMany);
  }
  AllocateResult got = manager->Allocate("big0", kMany);
  ASSERT_EQ(got.slots.size(), kMany);
  std::vector<Op> ops;
  std::vector<std::string> keys;
  for (uint32_t i = 0; i < kMany; ++i) {
    std::memset(api->bases[0] + got.slots[i] * kUnit, static_cast<int>(i + 1), kUnit);
    keys.push_back("k" + std::to_string(i));
    ops.push_back(Op{OpKind::kPublish, got.slots[i], keys.back()});
  }
  for (uint32_t slot : got.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
  ASSERT_TRUE(manager->Apply("big0", ops).ok);
  ASSERT_EQ(manager->Allocate("big0", kMany).slots.size(), kMany);  // evicts all 70
  EXPECT_EQ(StatsOf("big0").written_back_slots, kMany);
  EXPECT_EQ(store->write_calls, 3);
  EXPECT_EQ(store->largest_write, 24u);  // 24 + 23 + 23
  FetchResult fetched = manager->Fetch("big1", keys);
  ASSERT_EQ(fetched.slots.size(), kMany);
  EXPECT_EQ(store->read_calls, 3);
  for (uint32_t i = 0; i < kMany; ++i) {
    const uint8_t* at = api->bases[1] + fetched.slots[i] * kUnit;
    EXPECT_EQ(at[0], static_cast<uint8_t>(i + 1)) << "key " << i;
    EXPECT_EQ(at[kUnit - 1], static_cast<uint8_t>(i + 1)) << "key " << i;
  }
}

// Two owners caching, evicting, fetching each other's keys and clearing, with
// the writer ahead running beside them: whatever a fetch returns holds the
// bytes of its key, wherever they came from, and nothing is left pinned, held
// or registered that should not be.
TEST_F(L1StoreTest, OwnersWorkingAtOnceGetTheRightBytesAndLeaveNothingBehind) {
  Bring(/*ahead=*/0.5);
  store->capacity = 24;
  std::atomic<int> published[2] = {{0}, {0}};
  std::atomic<int> checked{0};
  std::atomic<int> wrong{0};
  std::atomic<bool> stop{false};
  const auto seed_of = [](int index) { return static_cast<uint8_t>(1 + index % 90); };
  const auto owner = [&](int device) {
    const std::string id = "p" + std::to_string(device);
    const char mine = device == 0 ? 'a' : 'b';
    const char theirs = device == 0 ? 'b' : 'a';
    uint32_t round = 0;
    while (!stop.load()) {
      ++round;
      // Two new keys of this owner's: evicts its coldest slots once it is full.
      AllocateResult got = manager->Allocate(id, 2);
      if (got.slots.size() == 2) {
        std::vector<Op> ops;
        for (uint32_t slot : got.slots) {
          const int index = published[device].load();
          Fill(device, slot, seed_of(index));
          ops.push_back(Op{OpKind::kPublish, slot, mine + std::to_string(index)});
          ops.push_back(Op{OpKind::kRelease, slot, ""});
          if (!manager->Apply(id, {ops.end() - 2, ops.end()}).ok) ++wrong;
          published[device].store(index + 1);
        }
      } else {
        std::vector<Op> ops;
        for (uint32_t slot : got.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
        (void)manager->Apply(id, ops);
      }
      // Two of the other owner's keys, from its pool or from the store.
      const int known = published[1 - device].load();
      if (known >= 2) {
        const int first = static_cast<int>((round * 7919u) % static_cast<uint32_t>(known - 1));
        const std::vector<std::string> keys = {theirs + std::to_string(first),
                                               theirs + std::to_string(first + 1)};
        FetchOptions probe;
        probe.probe_only = true;
        (void)manager->Fetch(id, keys, probe);
        FetchResult fetched = manager->Fetch(id, keys);
        for (size_t i = 0; i < fetched.slots.size(); ++i) {
          ++checked;
          if (!Holds(device, fetched.slots[i], seed_of(first + static_cast<int>(i)))) ++wrong;
        }
      }
      if (device == 0 && round % 64 == 0 && !manager->Clear(id).ok) ++wrong;
    }
  };
  std::thread first(owner, 0);
  std::thread second(owner, 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  stop = true;
  first.join();
  second.join();
  EXPECT_EQ(wrong, 0);
  EXPECT_GT(checked, 0);
  EXPECT_GT(store->read, 0) << "nothing came back from the store";
  for (int device : {0, 1}) {
    const std::string id = "p" + std::to_string(device);
    // Wait out a write ahead in flight, which pins the slots it copies.
    ASSERT_TRUE(Eventually([&] {
      AllocateResult all = manager->Allocate(id, kSlots);
      std::vector<Op> ops;
      for (uint32_t slot : all.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
      EXPECT_TRUE(manager->Apply(id, ops).ok);
      return all.slots.size() == kSlots;
    })) << id
        << " has a slot that is neither free nor evictable";
    const PoolStats stats = StatsOf(id);
    EXPECT_EQ(stats.held, 0u);
    EXPECT_EQ(stats.cached + stats.vacant, kSlots);
  }
  manager.reset();
  EXPECT_EQ(store->Regions(), 0u);
}

// Pools that are not each other's fetch sources (UMBP_L1_PEER_SOURCE=0): the
// group shares the backing store and nothing else.
TEST_F(L1StoreTest, WithoutPeerSourcesAKeyAnotherPoolHoldsIsNeitherFetchedNorProbed) {
  Bring();
  manager->SetPeerSource(false);
  Cache(0, {"a"}, 1);
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("p1", {"a"}, probe).available, 0u);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
  AllocateResult held = manager->Allocate("p1", 1);
  FetchOptions into;
  into.dst_slots = held.slots;
  FetchResult filled = manager->Fetch("p1", {"a"}, into);
  EXPECT_TRUE(filled.status.ok) << filled.status.error;
  EXPECT_EQ(filled.copied_slots, 0u);
  EXPECT_EQ(store->lookups, 3) << "each call asked the store, the only place left to look";
  EXPECT_EQ(api->copies, 0);
  // A pool's own copy counts as ever.
  EXPECT_EQ(manager->Fetch("p0", {"a"}, probe).available, 1u);
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u);
  EXPECT_EQ(StatsOf("p0").served_out_slots, 0u);
  EXPECT_EQ(StatsOf("p1").fetched_in_slots, 0u);
}

TEST_F(L1StoreTest, WithoutPeerSourcesAKeyIsFetchedOnceItsEvictionPutItInTheStore) {
  Bring();
  manager->SetPeerSource(false);
  Cache(0, {"a", "b"}, 1);
  ASSERT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 2u);
  std::memset(api->bases[0], 0xEE, kBytes);
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("p1", {"a", "b"}, probe).available, 2u);
  FetchResult fetched = manager->Fetch("p1", {"a", "b"});
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
  EXPECT_TRUE(Holds(1, fetched.slots[1], 2));
  EXPECT_EQ(fetched.copied_bytes, 2 * kSlotBytes);
  // Every slot that came in came from the store; no pool served another.
  EXPECT_EQ(StatsOf("p1").loaded_slots, 2u);
  EXPECT_EQ(StatsOf("p1").fetched_in_slots, 2u);
  EXPECT_EQ(StatsOf("p0").served_out_slots, 0u);
  EXPECT_EQ(StatsOf("p1").served_out_slots, 0u);
  EXPECT_EQ(api->copies, 0) << "nothing was copied between pools";
}

TEST_F(L1StoreTest, WithoutPeerSourcesAKeyIsFetchedOnceTheWriterAheadPutItInTheStore) {
  Bring(/*ahead=*/1.0);
  manager->SetPeerSource(false);
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 1; }));
  // p0 still holds it: p1's copy comes from the store all the same.
  FetchResult fetched = manager->Fetch("p1", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
  EXPECT_EQ(StatsOf("p1").loaded_slots, 1u);
  EXPECT_EQ(StatsOf("p0").served_out_slots, 0u);
  EXPECT_EQ(api->copies, 0);
}

// The counterpart of ACopyAnotherPoolStillHoldsIsDroppedNotWritten: a copy no
// fetch can reach protects nothing, so each one is written as a last copy is
// -- and once, whichever pool gets there first.
TEST_F(L1StoreTest, WithoutPeerSourcesACopyAnotherPoolAlsoHoldsIsWrittenToTheStore) {
  Bring();
  manager->SetPeerSource(false);
  Cache(0, {"a"}, 1);
  Cache(1, {"a"}, 1);  // both ranks computed it
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 1u);
  EXPECT_EQ(store->written, 1);
  // The store has it now: p1's copy needs no write, and none is counted lost.
  EvictAll(1);
  EXPECT_EQ(StatsOf("p1").written_back_slots, 0u);
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
  EXPECT_EQ(store->write_calls, 1);
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u);
}

TEST_F(L1StoreTest, WithoutPeerSourcesTheWriterAheadWritesACopyAnotherPoolAlsoHoldsOnce) {
  Bring(/*ahead=*/1.0);
  manager->SetPeerSource(false);
  Cache(0, {"a"}, 1);
  Cache(1, {"a"}, 1);
  ASSERT_TRUE(Eventually(
      [&] { return StatsOf("p0").written_ahead_slots + StatsOf("p1").written_ahead_slots == 1; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(60));  // a few more rounds
  EXPECT_EQ(StatsOf("p0").written_ahead_slots + StatsOf("p1").written_ahead_slots, 1u);
  EXPECT_EQ(store->written, 1);
  const int calls = store->write_calls;
  EvictAll(0);
  EvictAll(1);
  EXPECT_EQ(store->write_calls, calls);
  EXPECT_EQ(Written(), 0u);
}

TEST_F(L1StoreTest, WithoutPeerSourcesEvictionIsLeastRecentlyReleasedWhateverCopiesAreKept) {
  Bring();
  manager->SetPeerSource(false);
  manager->SetEvictionPolicy(/*keep_copies=*/1);
  Cache(0, {"only", "both"}, 1);  // "only" is the colder of the two
  Cache(1, {"both"}, 2);          // p1 holds "both" as well, the newer copy
  manager->Allocate("p0", kSlots - 2);
  // With peer sources p0's copy of "both" would be the spare one and go first.
  EXPECT_EQ(manager->Allocate("p0", 1).evicted_keys, (std::vector<std::string>{"only"}));
  EXPECT_EQ(manager->Allocate("p0", 1).evicted_keys, (std::vector<std::string>{"both"}));
  EXPECT_EQ(StatsOf("p0").written_back_slots, 2u);
}

TEST_F(L1StoreTest, WithoutPeerSourcesOrAStoreAnEvictionIsADropAndNothingIsShared) {
  api = std::make_shared<RecordingApi>();
  manager = std::make_unique<PoolManager>(api);
  manager->SetPeerSource(false);
  L1PoolTest::BringPools();
  Cache(0, {"a"}, 1);
  Cache(1, {"a"}, 1);
  EXPECT_TRUE(manager->Fetch("p1", {"missing"}).slots.empty());
  EvictAll(0);
  // Counted as any eviction without a store is, in either mode: evicted, and
  // neither written nor lost.
  EXPECT_EQ(StatsOf("p0").evicted, 1u);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 0u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  EXPECT_TRUE(manager->Fetch("p0", {"a"}).slots.empty()) << "p1 holds it, out of reach";
  EXPECT_EQ(StatsOf("p1").served_out_slots, 0u);
}

// Write-through (UMBP_L1_DRAM_WRITE=publish): a block is in the store as soon
// as its publish has landed, not when it has gone cold or is about to go.
TEST_F(L1StoreTest, WriteThroughStoresABlockOnceItsPublishHasLandedThoughItsOwnerStillHoldsIt) {
  BringWriteThrough();
  PublishHeld(0, "a", 1);
  ASSERT_TRUE(Eventually([&] { return store->Objects() == 1; }));
  std::vector<uint8_t> expected(kUnitA, 1);
  expected.insert(expected.end(), kUnitB, 101);
  EXPECT_EQ(store->Object("a"), expected);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  const PoolStats stats = StatsOf("p0");
  EXPECT_EQ(stats.held, 1u) << "nothing was released, nothing evicted";
  EXPECT_EQ(stats.evicted, 0u);
  EXPECT_EQ(stats.published_slots, 1u);
  EXPECT_EQ(stats.offered_slots, 1u);
  EXPECT_EQ(stats.written_ahead_slots, 1u);
  EXPECT_EQ(stats.written_back_slots, 0u);
  // Another pool reads it from the store's copy or the owner's, as it likes.
  EXPECT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
}

TEST_F(L1StoreTest, WriteThroughLeavesABlockItsOwnerIsStillWritingUntilTheCommit) {
  BringWriteThrough();
  AllocateResult got = manager->Allocate("p0", 1);
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kPublish, got.slots[0], "late"}}, /*stamp=*/900).ok);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(store->write_calls, 0);
  EXPECT_EQ(StatsOf("p0").published_slots, 1u);
  EXPECT_EQ(StatsOf("p0").offered_slots, 0u);
  EXPECT_EQ(StatsOf("p0").unstored_slots, 1u) << "the backlog, read off the stats";
  Fill(0, got.slots[0], 9);  // the forward lands
  ASSERT_TRUE(manager->Commit("p0", 900).ok);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  std::vector<uint8_t> expected(kUnitA, 9);
  expected.insert(expected.end(), kUnitB, 109);
  EXPECT_EQ(store->Object("late"), expected);
}

TEST_F(L1StoreTest, WriteThroughWritesTheNewestBlockFirst) {
  BringWriteThrough();
  AllocateResult got = manager->Allocate("p0", 3);
  ASSERT_EQ(got.slots.size(), 3u);
  for (uint32_t i = 0; i < 3; ++i) Fill(0, got.slots[i], static_cast<uint8_t>(1 + i));
  ASSERT_TRUE(manager
                  ->Apply("p0",
                          {Op{OpKind::kPublish, got.slots[0], "oldest"},
                           Op{OpKind::kPublish, got.slots[1], "middle"},
                           Op{OpKind::kPublish, got.slots[2], "newest"}},
                          /*stamp=*/5)
                  .ok);
  ASSERT_TRUE(manager->Commit("p0", 5).ok);  // all three land together
  ASSERT_TRUE(Eventually([&] { return store->Objects() == 3; }));
  EXPECT_EQ(store->Order(), (std::vector<std::string>{"newest", "middle", "oldest"}));
}

// In the default mode too every published block is written, by the first
// holder whose copy has landed, and once: not only a last copy, which a key
// two ranks publish within seconds of each other never is.
TEST_F(L1StoreTest, WriteThroughWritesAKeyTwoPoolsPublishOnceByTheFirstWhoseCopyHasLanded) {
  BringWriteThrough();
  PublishHeld(0, "a", 1, /*stamp=*/900);  // p0's device has not got there yet
  PublishHeld(1, "a", 1);                 // p1's copy has landed
  ASSERT_TRUE(Eventually([&] { return store->Objects() == 1; }));
  EXPECT_EQ(StatsOf("p1").written_ahead_slots, 1u);
  ASSERT_TRUE(manager->Commit("p0", 900).ok);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(StatsOf("p0").offered_slots, 0u) << "the key was in the store already";
  EXPECT_EQ(store->write_calls, 1);
  EXPECT_EQ(StatsOf("p0").unstored_slots, 0u);
  EXPECT_EQ(StatsOf("p1").unstored_slots, 0u);
  // Evicting either copy, or both, writes nothing and loses nothing.
  ASSERT_TRUE(manager->Apply("p0", {Op{OpKind::kRelease, 0, ""}}).ok);
  ASSERT_TRUE(manager->Apply("p1", {Op{OpKind::kRelease, 0, ""}}).ok);
  EvictAll(0);
  EvictAll(1);
  EXPECT_EQ(store->write_calls, 1);
  EXPECT_EQ(Written(), 0u);
  EXPECT_EQ(StatsOf("p0").lost_slots + StatsOf("p1").lost_slots, 0u);
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u);
}

TEST_F(L1StoreTest, WriteThroughWithoutPeerSourcesLetsAnotherPoolFetchWhatARankJustPublished) {
  BringWriteThrough();
  manager->SetPeerSource(false);
  PublishHeld(0, "a", 4);
  PublishHeld(1, "a", 4);  // every holder publishes; the store is still written once
  ASSERT_TRUE(
      Eventually([&] { return StatsOf("p0").unstored_slots + StatsOf("p1").unstored_slots == 0; }));
  EXPECT_EQ(store->written, 1);
  EXPECT_EQ(StatsOf("p0").offered_slots + StatsOf("p1").offered_slots, 1u);
  PublishHeld(0, "b", 5);
  ASSERT_TRUE(Eventually([&] { return store->Objects() == 2; }));
  // p0 still holds "b" and has evicted nothing: p1 gets it from the store.
  FetchResult fetched = manager->Fetch("p1", {"b"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 5));
  EXPECT_EQ(StatsOf("p1").loaded_slots, 1u);
  EXPECT_EQ(StatsOf("p0").served_out_slots, 0u);
  EXPECT_EQ(StatsOf("p0").evicted, 0u);
}

TEST_F(L1StoreTest, WriteThroughSavesWhatAnEvictionThatDoesNotWaitWouldLose) {
  BringWriteThrough(/*ahead=*/0.0, /*write_at_eviction=*/false);
  Cache(0, {"a", "b"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  FetchResult fetched = manager->Fetch("p1", {"a", "b"});
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, fetched.slots[1], 2));
}

TEST_F(L1StoreTest, WhatWriteThroughWasRefusedTheWriterAheadStillCatches) {
  BringWriteThrough(/*ahead=*/1.0);
  store->refuse_writes = true;
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").offered_slots >= 1; }));
  EXPECT_EQ(store->Objects(), 0u);
  EXPECT_EQ(StatsOf("p0").unstored_slots, 1u);
  store->refuse_writes = false;
  // Not taken from the queue a second time: found among the cached slots.
  ASSERT_TRUE(Eventually([&] { return store->Objects() == 1; }));
  EXPECT_EQ(StatsOf("p0").written_ahead_slots, 1u);
  EXPECT_EQ(StatsOf("p0").unstored_slots, 0u);
}

TEST_F(L1StoreTest, WhatWriteThroughWasRefusedTheEvictionStillWrites) {
  BringWriteThrough(/*ahead=*/0.0);
  store->refuse_writes = true;
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").offered_slots == 1; }));
  store->refuse_writes = false;
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 1u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  EXPECT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
}

TEST_F(L1StoreTest, WriteThroughWritesAgainWhatTheGroupStillHoldsAfterAClear) {
  BringWriteThrough();
  PublishHeld(1, "kept", 4);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p1").unstored_slots == 0; }));
  ASSERT_TRUE(manager->Clear("p0").ok);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p1").written_ahead_slots == 2; }));
  EXPECT_EQ(store->Spaces(), 2u);
  EXPECT_EQ(StatsOf("p1").unstored_slots, 0u);
}

TEST_F(L1StoreTest, WriteThroughMakesItsStoreCallsWithoutThePoolsLockAndThePinnedSlotsStay) {
  BringWriteThrough();
  std::atomic<int> calls{0};
  store->on_call = [&] {
    ++calls;
    (void)manager->Stats();  // would never return with the lock held
    // The slot being read cannot be taken from under the write: its owner
    // releases it and asks for every slot, and gets all but that one.
    if (calls == 1) {
      EXPECT_TRUE(manager->Apply("p0", {Op{OpKind::kRelease, 0, ""}}).ok);
    }
  };
  PublishHeld(0, "a", 1);
  ASSERT_TRUE(Eventually([&] { return store->Objects() == 1; }));
  store->on_call = nullptr;
  EXPECT_GE(calls, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  EXPECT_EQ(manager->Allocate("p0", kSlots).slots.size(), kSlots);
}

TEST_F(L1StoreTest, TheUnstoredCountFollowsEveryHolderAndEveryWrite) {
  Bring();  // written only at eviction: nothing moves by itself
  Cache(0, {"a", "b"}, 1);
  EXPECT_EQ(StatsOf("p0").unstored_slots, 2u);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);  // a second holder
  EXPECT_EQ(StatsOf("p1").unstored_slots, 1u);
  EvictAll(0);  // "a" is a spare copy and dropped, "b" the last and written
  EXPECT_EQ(StatsOf("p0").unstored_slots, 0u);
  EXPECT_EQ(StatsOf("p0").offered_slots, 1u);
  EXPECT_EQ(StatsOf("p1").unstored_slots, 1u);
  ASSERT_EQ(manager->Fetch("p1", {"b"}).slots.size(), 1u);  // loaded: the store has it
  EXPECT_EQ(StatsOf("p1").unstored_slots, 1u);
  ASSERT_TRUE(manager->Clear("p0").ok);  // nothing the group wrote can be found
  EXPECT_EQ(StatsOf("p1").unstored_slots, 2u);
  EvictAll(1);
  EXPECT_EQ(StatsOf("p1").unstored_slots, 0u);
  EXPECT_EQ(StatsOf("p1").written_back_slots, 2u);
  EXPECT_EQ(StatsOf("p0").published_slots, 2u);
  EXPECT_EQ(StatsOf("p1").published_slots, 0u);
}

TEST_F(L1StoreTest, TheWriterAheadReachesEverySlotOfAPoolItWalksInSlices) {
  constexpr uint32_t kMany = 5000;
  constexpr uint64_t kUnit = 8;
  api = std::make_shared<RecordingApi>();
  store = std::make_shared<FakeStore>();
  manager = std::make_unique<PoolManager>(api);
  BackingStoreOptions options;
  options.ahead = 1.0;
  manager->SetBackingStore(store, options);
  Layout layout;
  layout.num_slots = kMany;
  layout.regions = {Region{0, kUnit}};
  ASSERT_TRUE(manager->Attach("big", "many", 0, kMany * kUnit).status.ok);
  ASSERT_TRUE(manager->BindLayout("big", layout).ok);
  ASSERT_EQ(manager->Open("big").num_slots, kMany);
  AllocateResult got = manager->Allocate("big", kMany);
  ASSERT_EQ(got.slots.size(), kMany);
  std::vector<Op> ops;
  for (uint32_t i = 0; i < kMany; ++i) {
    std::memset(api->bases[0] + got.slots[i] * kUnit, static_cast<int>(i % 251), kUnit);
    ops.push_back(Op{OpKind::kPublish, got.slots[i], "k" + std::to_string(i)});
  }
  for (uint32_t slot : got.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
  ASSERT_TRUE(manager->Apply("big", ops).ok);
  ASSERT_TRUE(Eventually([&] { return StatsOf("big").written_ahead_slots == kMany; }));
  EXPECT_EQ(store->Objects(), kMany);
  EXPECT_EQ(StatsOf("big").unstored_slots, 0u);
  EXPECT_EQ(store->Object("k4999"), std::vector<uint8_t>(kUnit, static_cast<uint8_t>(4999 % 251)));
  // And again, slots that turn up behind where a walk has been.
  ASSERT_TRUE(manager->Clear("big").ok);
  EXPECT_EQ(StatsOf("big").cached, 0u);
}

// Always on: a store call or a copy between pools that takes long is named
// when it returns, and while it is still out.
TEST_F(L1StoreTest, ASlowStoreCallIsReportedWhenItReturnsAndWhileItIsStillInFlight) {
  Bring();
  manager->SetStallThresholds(std::chrono::milliseconds(20), std::chrono::milliseconds(60));
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);
  EXPECT_EQ(manager->Diagnostics().slow_calls, 0u) << "a fast call is not news";
  Cache(0, {"c", "d", "e"}, 3);
  store->on_call = [] { std::this_thread::sleep_for(std::chrono::milliseconds(200)); };
  EvictAll(0);  // the write of three slots takes 200 ms
  store->on_call = nullptr;
  StallDiagnostics seen = manager->Diagnostics();
  EXPECT_EQ(seen.slow_calls, 1u);
  EXPECT_EQ(seen.stuck_calls, 1u);
  EXPECT_NE(seen.last.find("slow call: store write at eviction pool=p0 slots=3 bytes=" +
                           std::to_string(3 * kSlotBytes) + " took 0.2"),
            std::string::npos)
      << seen.last;
}

TEST_F(L1StoreTest, ACallStillInFlightIsReportedWithWhatElseIsGoingOn) {
  Bring();
  manager->SetStallThresholds(std::chrono::milliseconds(500), std::chrono::milliseconds(40));
  Cache(0, {"a"}, 1);
  EvictAll(0);
  std::atomic<bool> release{false};
  store->on_call = [&] {
    for (int i = 0; i < 2000 && !release; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  };
  std::thread fetcher([&] { EXPECT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u); });
  ASSERT_TRUE(Eventually([&] { return manager->Diagnostics().stuck_calls >= 1; }));
  const std::string line = manager->Diagnostics().last;
  release = true;
  fetcher.join();
  store->on_call = nullptr;
  // The lookup a Fetch starts with, named while it had not come back.
  EXPECT_NE(line.find("store lookup pool=p1 slots=1"), std::string::npos) << line;
  EXPECT_NE(line.find("in flight now: 1 store lookup"), std::string::npos) << line;
  EXPECT_NE(line.find("calls inside the pool manager: Fetch 1"), std::string::npos) << line;
  EXPECT_NE(line.find("the pool manager's lock can be had"), std::string::npos) << line;
  EXPECT_NE(line.find("store: a fake with nothing to wait for"), std::string::npos) << line;
}

TEST_F(L1PoolTest, ASlowCopyBetweenPoolsIsReported) {
  manager->SetStallThresholds(std::chrono::milliseconds(20), std::chrono::milliseconds(10000));
  Cache(0, {"a", "b"}, 1);
  api->on_synchronize = [](int) { std::this_thread::sleep_for(std::chrono::milliseconds(60)); };
  ASSERT_EQ(manager->Fetch("p1", {"a", "b"}).slots.size(), 2u);
  api->on_synchronize = nullptr;
  const StallDiagnostics seen = manager->Diagnostics();
  EXPECT_EQ(seen.slow_calls, 1u);
  EXPECT_NE(seen.last.find("slow call: copy between pools pool=p1 slots=2 bytes=" +
                           std::to_string(2 * (kUnitA + kUnitB))),
            std::string::npos)
      << seen.last;
}

// ---- The store evicts on its own, and tells the pools. ----

TEST_F(L1StoreTest, AKeyTheStoreDroppedWhileAPoolHeldItIsWrittenAgainBeforeItsLastCopyGoes) {
  Bring(/*ahead=*/1.0);
  Cache(0, {"a", "b"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 2; }));
  StoreEvicts("a");
  EXPECT_EQ(StatsOf("p0").store_dropped_held_slots, 1u) << "held in L1: nothing was lost";
  EXPECT_EQ(StatsOf("p0").store_dropped_keys, 1u);
  EXPECT_EQ(StatsOf("p1").store_dropped_keys, 1u) << "a count of the group";
  // No longer remembered as written, so the writer ahead writes it again.
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 3; }));
  EXPECT_EQ(store->written, 3);
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  FetchResult fetched = manager->Fetch("p1", {"a", "b"});
  ASSERT_EQ(fetched.slots.size(), 2u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
  EXPECT_TRUE(Holds(1, fetched.slots[1], 2));
}

TEST_F(L1StoreTest, AKeyTheStoreDroppedIsWrittenAtItsEvictionWhenNothingWritesAhead) {
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);                                              // in the store only
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);  // back in L1, still in the store
  StoreEvicts("a");
  EXPECT_EQ(StatsOf("p1").unstored_slots, 1u);
  EvictAll(1);  // the last copy, of a key the store no longer has
  EXPECT_EQ(StatsOf("p1").written_back_slots, 1u);
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
  FetchResult fetched = manager->Fetch("p0", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(0, fetched.slots[0], 1));
}

TEST_F(L1StoreTest, AStoreThatSaysNothingLosesTheKeyUnseen) {
  // What the reports are for: the same steps without them.
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  store->Drop("a");
  EvictAll(1);
  EXPECT_EQ(StatsOf("p1").written_back_slots, 0u) << "believed to be in the store";
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u) << "and so not even counted";
  EXPECT_TRUE(manager->Fetch("p0", {"a"}).slots.empty());
}

TEST_F(L1StoreTest, AKeyTheStoreDroppedThatNoPoolHoldsIsOnlyCounted) {
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  StoreEvicts("a");
  EXPECT_EQ(StatsOf("p0").store_dropped_keys, 1u);
  EXPECT_EQ(StatsOf("p0").store_dropped_held_slots + StatsOf("p1").store_dropped_held_slots, 0u);
  EXPECT_TRUE(manager->Fetch("p1", {"a"}).slots.empty());
}

TEST_F(L1StoreTest, ALastCopyEvictedWhileTheStoreIsDroppingItsKeyIsCountedLost) {
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  const int writes = store->write_calls;
  manager->StoreWillDrop(Space(), {"a"});
  // The store would still answer that it has the key: it is not asked.
  EvictAll(1);
  EXPECT_EQ(store->write_calls, writes);
  EXPECT_EQ(StatsOf("p1").lost_slots, 1u);
}

TEST_F(L1StoreTest, AKeyTheStoreIsDroppingIsNotOfferedUntilTheStoreSaysWhatBecameOfIt) {
  Bring(/*ahead=*/1.0);
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 1; }));
  manager->StoreWillDrop(Space(), {"a"});
  EXPECT_EQ(StatsOf("p0").unstored_slots, 1u);
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  EXPECT_EQ(StatsOf("p0").written_ahead_slots, 1u) << "the writer ahead leaves it alone";
  store->Drop("a");
  manager->StoreDropped(Space(), {"a"}, {true});
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 2; }));
  EXPECT_EQ(StatsOf("p0").unstored_slots, 0u);
}

TEST_F(L1StoreTest, AKeyTheStoreKeptAfterAllCountsAsStoredAgain) {
  Bring();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  const int writes = store->write_calls;
  manager->StoreWillDrop(Space(), {"a"});
  manager->StoreDropped(Space(), {"a"}, {false});  // a reader held it: not dropped
  EXPECT_EQ(StatsOf("p1").unstored_slots, 0u);
  EXPECT_EQ(StatsOf("p1").store_dropped_keys, 0u);
  EvictAll(1);
  EXPECT_EQ(store->write_calls, writes);
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u);
}

TEST_F(L1StoreTest, AWriteTheStoreDroppedItsKeyDuringDoesNotCountAsStored) {
  Bring(/*ahead=*/1.0);
  const std::string space = Space();
  std::atomic<bool> reported{false};
  // The store reports that it dropped the key while the first write of it is
  // inside the store: it may have dropped what that write put there.
  store->on_call = [&] {
    if (!reported.exchange(true)) manager->StoreDropped(space, {"a"}, {true});
  };
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return store->write_calls >= 2; })) << "offered again";
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  EXPECT_EQ(store->written, 1) << "the store had it: the second offer copied nothing";
}

TEST_F(L1StoreTest, AWriteTheStoreDroppedAnotherKeyDuringCountsAsStored) {
  Bring(/*ahead=*/1.0);
  const std::string space = Space();
  // Every write runs while the store reports the drop of some other key, as
  // every one does while a store over its watermark evicts.
  store->on_call = [&] {
    manager->StoreWillDrop(space, {"another"});
    manager->StoreDropped(space, {"another"}, {true});
  };
  Cache(0, {"a", "b"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(StatsOf("p0").offered_slots, 2u) << "each key offered once: neither write forgotten";
  EXPECT_EQ(StatsOf("p0").written_ahead_slots, 2u);
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 0u);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
}

TEST_F(L1StoreTest, ALoadTheStoreDroppedItsKeyDuringIsWrittenAgainAtItsEviction) {
  Bring();
  const std::string space = Space();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  store->on_read = [&] { manager->StoreDropped(space, {"a"}, {true}); };
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  store->on_read = nullptr;
  EXPECT_EQ(StatsOf("p1").unstored_slots, 1u) << "the store may have dropped it since";
  EvictAll(1);
  EXPECT_EQ(StatsOf("p1").written_back_slots, 1u);
  EXPECT_EQ(store->written, 1) << "it had not: the write copied nothing";
}

TEST_F(L1StoreTest, ALoadTheStoreDroppedAnotherKeyDuringCountsAsStored) {
  Bring();
  const std::string space = Space();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  store->on_read = [&] {
    manager->StoreWillDrop(space, {"another"});
    manager->StoreDropped(space, {"another"}, {true});
  };
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  store->on_read = nullptr;
  EXPECT_EQ(StatsOf("p1").unstored_slots, 0u) << "the drop was of another key";
  const int writes = store->write_calls;
  EvictAll(1);
  EXPECT_EQ(store->write_calls, writes) << "in the store: its eviction writes nothing";
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u);
}

TEST_F(L1StoreTest, OfTwoEvictionsOfOneKeyTheOneThatDroppedItIsBelieved) {
  Bring();
  const std::string space = Space();
  Cache(0, {"a"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);  // held, and in the store
  // Two of the store's evictions name the key; one drops it, and the other,
  // which had looked before that, reports afterwards that the key was kept.
  manager->StoreWillDrop(space, {"a"});
  manager->StoreWillDrop(space, {"a"});
  store->Drop("a");
  manager->StoreDropped(space, {"a"}, {true});
  manager->StoreDropped(space, {"a"}, {false});
  EXPECT_EQ(StatsOf("p1").unstored_slots, 1u) << "the stale report made it stored again";
  EvictAll(1);
  EXPECT_EQ(StatsOf("p1").written_back_slots, 1u);
  EXPECT_EQ(StatsOf("p1").lost_slots, 0u);
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u);
}

TEST_F(L1StoreTest, AClearedStoreHoldsNothingThePoolsCountOn) {
  Bring(/*ahead=*/1.0);
  Cache(0, {"a", "b"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 2; }));
  store->Drop("a");
  store->Drop("b");
  manager->StoreCleared();
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 4; }));
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  EXPECT_EQ(manager->Fetch("p1", {"a", "b"}).slots.size(), 2u);
}

TEST_F(L1StoreTest, AReportForAKeySpaceAClearLeftBehindChangesNothing) {
  Bring(/*ahead=*/1.0);
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 1; }));
  const std::string old_space = Space();
  ASSERT_TRUE(manager->Clear("p1").ok);  // the group moves to a new key space
  ASSERT_NE(Space(), old_space);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  manager->StoreWillDrop(old_space, {"a"});
  manager->StoreDropped(old_space, {"a"}, {true});
  EXPECT_EQ(StatsOf("p0").unstored_slots, 0u);
  EXPECT_EQ(StatsOf("p0").store_dropped_keys, 0u);
}

// ---- A store that must evict is named the keys the pools still hold. ----

TEST_F(L1StoreTest, AStoreThatMustEvictIsNamedTheKeysAPoolHoldsTheMostRecentlyUsedFirst) {
  BringWriteThrough();
  Cache(0, {"k0", "k1", "k2", "k3", "k4"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  EXPECT_EQ(Released(2), (std::vector<std::string>{"k4", "k3"}));
  EXPECT_EQ(StatsOf("p0").store_released_slots, 2u);
  EXPECT_EQ(StatsOf("p0").unstored_slots, 0u) << "naming a key changes nothing";
  // The walk goes on from where it stopped: each key is named once in it.
  EXPECT_EQ(Released(1), (std::vector<std::string>{"k2"}));
  EXPECT_EQ(Released(8), (std::vector<std::string>{"k1", "k0"}));
  EXPECT_TRUE(Released(8).empty()) << "the walk is over; the pool is left alone for a while";
  EXPECT_EQ(StatsOf("p0").store_released_slots, 5u);
}

TEST_F(L1StoreTest, ANamedKeyTheStoreDoesNotDropStaysStored) {
  BringWriteThrough();
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  ASSERT_EQ(Released(1), (std::vector<std::string>{"a"}));
  // The store had enough without it: nothing is reported, nothing to correct.
  EXPECT_EQ(StatsOf("p0").unstored_slots, 0u);
  const int writes = store->write_calls;
  EvictAll(0);
  EXPECT_EQ(store->write_calls, writes) << "still in the store: its eviction writes nothing";
  EXPECT_EQ(StatsOf("p0").lost_slots, 0u);
  FetchResult fetched = manager->Fetch("p1", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 1));
}

TEST_F(L1StoreTest, ANamedKeyEvictedFromL1BeforeTheStoreDropsItIsCountedAsDroppedUnheld) {
  BringWriteThrough();
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  ASSERT_EQ(Released(1), (std::vector<std::string>{"a"}));
  EvictAll(0);       // believed stored, and it is
  StoreEvicts("a");  // the store then drops what it was named
  EXPECT_EQ(StatsOf("p0").store_dropped_keys, 1u);
  EXPECT_EQ(StatsOf("p0").store_dropped_held_slots + StatsOf("p1").store_dropped_held_slots, 0u)
      << "no pool held it any more: the counters say the key is gone";
}

TEST_F(L1StoreTest, ACallLooksAtABoundedNumberOfSlotsAndGoesOnWhereTheLastOneStopped) {
  BringWriteThrough();
  manager->SetReleaseWalkLimits(/*slice_slots=*/2, /*call_slices=*/2);
  Cache(0, {"k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  std::vector<std::string> named;
  for (int call = 0; call < 8; ++call) {
    const uint64_t before = manager->ReleaseWalked().slots;
    const std::vector<std::string> keys = Released(100);  // far more than a call may look at
    EXPECT_LE(manager->ReleaseWalked().slots - before, 4u) << "two slices of two slots a call";
    EXPECT_LE(keys.size(), 4u);
    named.insert(named.end(), keys.begin(), keys.end());
  }
  // Each call went on at the slot the one before stopped at: every slot was
  // looked at once, never the pool from its newest slot again.
  EXPECT_EQ(named, (std::vector<std::string>{"k7", "k6", "k5", "k4", "k3", "k2", "k1", "k0"}));
  EXPECT_EQ(manager->ReleaseWalked().slots, 8u);
  EXPECT_EQ(manager->ReleaseWalked().longest_hold, 2u) << "slots looked at in one hold of the lock";
}

TEST_F(L1StoreTest, EvictionsSinceAWalkBeganCountAgainstItsBudget) {
  BringWriteThrough();
  manager->SetReleaseWalkLimits(/*slice_slots=*/2, /*call_slices=*/1);
  Cache(0, {"k0", "k1", "k2", "k3", "k4", "k5"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  ASSERT_EQ(Released(100), (std::vector<std::string>{"k5", "k4"}));
  // p0 evicts its four coldest: the slot the walk would look at next is gone,
  // and what is left stands where the kept share would have begun.
  AllocateResult taken = manager->Allocate("p0", 2 + 4);  // two vacant slots, four evictions
  ASSERT_EQ(taken.slots.size(), 6u);
  std::vector<Op> ops;
  for (uint32_t slot : taken.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
  ASSERT_TRUE(manager->Apply("p0", ops).ok);
  ASSERT_EQ(StatsOf("p0").cached, 2u);
  const uint64_t before = manager->ReleaseWalked().slots;
  // Six slots stood before the walk; two were looked at and four evicted
  // since: nothing is left of its budget, so it does not start over at the
  // two it has named already.
  for (int call = 0; call < 4; ++call) EXPECT_TRUE(Released(100).empty());
  EXPECT_EQ(manager->ReleaseWalked().slots, before);
}

TEST_F(L1StoreTest, AWalkNotAskedForLongerThanTheRestStartsAnew) {
  BringWriteThrough();
  manager->SetReleaseRest(std::chrono::milliseconds(100));
  manager->SetReleaseWalkLimits(/*slice_slots=*/2, /*call_slices=*/1);
  Cache(0, {"k0", "k1", "k2", "k3", "k4", "k5"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  ASSERT_EQ(Released(100), (std::vector<std::string>{"k5", "k4"}));
  // The store's eviction is over, and another begins much later: from the
  // slots used since, not from where the old walk had got to.
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  EXPECT_EQ(Released(100), (std::vector<std::string>{"k5", "k4"}));
  EXPECT_EQ(Released(100), (std::vector<std::string>{"k3", "k2"}));
}

TEST_F(L1StoreTest, APoolWhoseWalkHasEndedIsLeftAloneForAWhile) {
  BringWriteThrough();
  manager->SetReleaseRest(std::chrono::milliseconds(150));
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  EXPECT_EQ(Released(8), (std::vector<std::string>{"a"}));  // fewer than asked for
  Cache(0, {"b"}, 2);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").written_ahead_slots == 2; }));
  EXPECT_TRUE(Released(8).empty()) << "its slots are not walked again at once";
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  // A new walk: the key named before and not dropped is still the store's to drop.
  EXPECT_EQ(Released(8), (std::vector<std::string>{"b", "a"}));
}

TEST_F(L1StoreTest, AKeyTwoPoolsHoldIsNamedOnce) {
  BringWriteThrough();
  Cache(0, {"a"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  ASSERT_EQ(manager->Fetch("p1", {"a"}).slots.size(), 1u);
  EXPECT_EQ(Released(8), (std::vector<std::string>{"a"}));
  EXPECT_EQ(StatsOf("p0").store_released_slots + StatsOf("p1").store_released_slots, 1u);
}

TEST_F(L1StoreTest, OnlyKeysTheStoreWasGivenAreNamed) {
  Bring();  // nothing is written before an eviction
  Cache(0, {"a", "b"}, 1);
  EXPECT_TRUE(Released(8).empty());
}

TEST_F(L1StoreTest, TheShareOfAPoolTheWriterAheadKeepsWrittenIsNeverNamed) {
  // A quarter of the pool written ahead: twice that, its coldest slots, stay
  // the store's to keep. They are what L1 evicts next.
  BringWriteThrough(/*ahead=*/0.25);
  Cache(0, {"k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  EXPECT_EQ(Released(100), (std::vector<std::string>{"k7", "k6", "k5", "k4"}));
  EXPECT_TRUE(Released(100).empty());
  EXPECT_EQ(StatsOf("p0").unstored_slots, 0u);
}

TEST_F(L1StoreTest, AKeyACopyIsReadingIsNotNamed) {
  BringWriteThrough();
  Cache(0, {"a", "b"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  manager->SetReleaseRest(std::chrono::milliseconds(0));
  std::vector<std::string> during;
  bool asked = false;
  // While p1 copies "b" out of p0, that slot is pinned.
  api->on_synchronize = [&](int) {
    if (asked) return;
    asked = true;
    during = Released(8);
  };
  ASSERT_EQ(manager->Fetch("p1", {"b"}).slots.size(), 1u);
  api->on_synchronize = nullptr;
  ASSERT_TRUE(asked);
  EXPECT_EQ(during, (std::vector<std::string>{"a"}));
  std::vector<std::string> after = Released(8);
  std::sort(after.begin(), after.end());
  EXPECT_EQ(after, (std::vector<std::string>{"a", "b"})) << "once the copy is done";
}

TEST_F(L1StoreTest, AKeyBeingWrittenOrDroppedIsNotNamed) {
  Bring(/*ahead=*/0.0);
  Cache(0, {"a", "b"}, 1);
  EvictAll(0);
  ASSERT_EQ(manager->Fetch("p1", {"a", "b"}).slots.size(), 2u);  // held and stored
  manager->SetReleaseRest(std::chrono::milliseconds(0));
  manager->StoreWillDrop(Space(), {"b"});
  EXPECT_EQ(Released(8), (std::vector<std::string>{"a"}));
  manager->StoreDropped(Space(), {"b"}, {false});
  EXPECT_EQ(Released(8), (std::vector<std::string>{"b", "a"}));
}

TEST_F(L1StoreTest, WithTheSwitchOffNoKeyIsNamedAndTheReportsStillCount) {
  release_held = false;  // UMBP_L1_STORE_EVICT_HELD=0
  BringWriteThrough();
  Cache(0, {"a", "b"}, 1);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  EXPECT_TRUE(Released(8).empty());
  EXPECT_EQ(StatsOf("p0").store_released_slots, 0u);
  StoreEvicts("a");
  EXPECT_EQ(StatsOf("p0").store_dropped_held_slots, 1u);
  EvictAll(0);
  EXPECT_EQ(StatsOf("p0").written_back_slots, 1u) << "written again at its eviction";
}

TEST_F(L1StoreTest, AKeyNamedToTheStoreAndDroppedComesBackFromL1AndIsWrittenAgainWhenItCools) {
  BringWriteThrough();
  Cache(0, {"a"}, 7);
  ASSERT_TRUE(Eventually([&] { return StatsOf("p0").unstored_slots == 0; }));
  ASSERT_EQ(Released(1), (std::vector<std::string>{"a"}));
  StoreEvicts("a");
  EXPECT_EQ(store->Objects(), 0u);
  // Still served: the copy in L1 is the one that was kept.
  FetchResult fetched = manager->Fetch("p1", {"a"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(1, fetched.slots[0], 7));
  EXPECT_EQ(StatsOf("p1").loaded_slots, 0u);
  EvictAll(0);  // a spare copy
  EvictAll(1);  // the last one: back to the store
  EXPECT_EQ(StatsOf("p1").written_back_slots, 1u);
  EXPECT_EQ(StatsOf("p0").lost_slots + StatsOf("p1").lost_slots, 0u);
  EXPECT_EQ(manager->Fetch("p0", {"a"}).slots.size(), 1u);
}

// The reports and the naming against owners at work: whatever the order of
// events, a key L1 or the store still has when things settle is not lost when
// L1 then evicts it -- nothing is believed stored that the store dropped.
TEST_F(L1StoreTest, TheStoreEvictingWhileOwnersWorkLosesNothingItWasNotToldToDrop) {
  // Write-through, so that what a pool has just published is in the store
  // while still hot in L1: the keys there are to name.
  BringWriteThrough(/*ahead=*/0.25);
  manager->SetReleaseRest(std::chrono::milliseconds(0));
  const std::string space = Space();
  std::atomic<bool> stop{false};
  std::atomic<int> published{0};
  // p0 computes new keys, evicting its oldest as it goes.
  std::thread owner([&] {
    for (int i = 0; !stop; ++i) {
      AllocateResult got = manager->Allocate("p0", 1);
      if (got.slots.size() != 1) continue;
      Fill(0, got.slots[0], static_cast<uint8_t>(i % 200));
      const std::string key = "s" + std::to_string(i);
      if (!manager
               ->Apply("p0", {Op{OpKind::kPublish, got.slots[0], key},
                              Op{OpKind::kRelease, got.slots[0], ""}})
               .ok) {
        ADD_FAILURE() << "publish of " << key;
      }
      published = i + 1;
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  // p1 copies recent ones, from p0 or from the store.
  std::thread reader([&] {
    for (uint32_t round = 0; !stop; ++round) {
      const int known = published.load();
      if (known < 4) continue;
      const int at = known - 1 - static_cast<int>((round * 7919u) % 12u);
      if (at >= 0) (void)manager->Fetch("p1", {"s" + std::to_string(at)});
      std::this_thread::sleep_for(std::chrono::microseconds(300));
    }
  });
  // The store evicts: the keys the pools name to it, and now and then one of
  // its own choosing, each reported before and after.
  std::atomic<uint64_t> dropped_named{0};
  std::thread evictor([&] {
    for (uint32_t round = 0; !stop; ++round) {
      std::vector<std::string> keys = Released(2);
      dropped_named += keys.size();
      const int known = published.load();
      if (round % 5 == 0 && known > 0) {
        keys.push_back("s" + std::to_string((round * 104729u) % static_cast<uint32_t>(known)));
      }
      if (!keys.empty()) {
        manager->StoreWillDrop(space, keys);
        for (const std::string& key : keys) store->Drop(key);
        manager->StoreDropped(space, keys, std::vector<bool>(keys.size(), true));
      }
      std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  stop = true;
  owner.join();
  reader.join();
  evictor.join();
  EXPECT_GT(dropped_named.load(), 0u) << "the pools never named a key";
  // Settled: the writer ahead has nothing in flight.
  ASSERT_TRUE(Eventually([&] {
    const uint64_t before = StatsOf("p0").offered_slots + StatsOf("p1").offered_slots;
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    return StatsOf("p0").offered_slots + StatsOf("p1").offered_slots == before;
  }));
  for (const char* id : {"p0", "p1"}) {
    EXPECT_LE(StatsOf(id).unstored_slots, kSlots) << id << ": the count went below zero";
  }
  // What can be found now, in a pool or in the store...
  FetchOptions probe;
  probe.probe_only = true;
  std::vector<std::string> present;
  for (int i = 0; i < published.load(); ++i) {
    const std::string key = "s" + std::to_string(i);
    if (manager->Fetch("p0", {key}, probe).available == 1) present.push_back(key);
  }
  ASSERT_FALSE(present.empty());
  const uint64_t lost = StatsOf("p0").lost_slots + StatsOf("p1").lost_slots;
  // ...is still there once L1 has evicted all it holds: every last copy the
  // store did not have was written, none was skipped as "already stored".
  ASSERT_TRUE(Eventually([&] {
    AllocateResult all = manager->Allocate("p0", kSlots);
    std::vector<Op> ops;
    for (uint32_t slot : all.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
    EXPECT_TRUE(manager->Apply("p0", ops).ok);
    return all.slots.size() == kSlots;
  }));
  ASSERT_TRUE(Eventually([&] {
    AllocateResult all = manager->Allocate("p1", kSlots);
    std::vector<Op> ops;
    for (uint32_t slot : all.slots) ops.push_back(Op{OpKind::kRelease, slot, ""});
    EXPECT_TRUE(manager->Apply("p1", ops).ok);
    return all.slots.size() == kSlots;
  }));
  EXPECT_EQ(StatsOf("p0").lost_slots + StatsOf("p1").lost_slots, lost);
  EXPECT_EQ(StatsOf("p0").cached + StatsOf("p1").cached, 0u);
  for (const std::string& key : present) {
    EXPECT_EQ(manager->Fetch("p0", {key}, probe).available, 1u) << key << " was lost unseen";
  }
}

// The store under pools of two parts: a slot is one object, a piece per part.
TEST_F(L1PartsTest, EveryPartOfAnEvictedSlotGoesToTheStoreAndBack) {
  api = std::make_shared<RecordingApi>();
  auto store = std::make_shared<FakeStore>();
  manager = std::make_unique<PoolManager>(api);
  manager->SetBackingStore(store);
  Bring(0);
  Bring(1);
  EXPECT_EQ(store->adds, 4);  // each part is an allocation of its own
  CacheOne(0, "k", 7);
  AllocateResult all = manager->Allocate("r0", kSlots);  // evicts "k", the last copy
  ASSERT_EQ(all.slots.size(), kSlots);
  EXPECT_EQ(StatsOf("r0").written_back_slots, 1u);
  EXPECT_EQ(store->fragments_of_last_block, 3u);  // two regions of part 0, one of part 1
  std::vector<uint8_t> expected(kUnitA, 7);
  expected.insert(expected.end(), kUnitB, 107);
  expected.insert(expected.end(), kUnitC, 57);
  EXPECT_EQ(store->Object("k"), expected);
  std::memset(api->bases[Device(0, 0)], 0xEE, kBytes);
  std::memset(api->bases[Device(0, 1)], 0xEE, kBytesC);
  FetchResult fetched = manager->Fetch("r1", {"k"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(Device(1, 0), fetched.slots[0], 7));
  EXPECT_TRUE(ShardHolds(1, fetched.slots[0], 57));
  EXPECT_EQ(fetched.copied_bytes, kUnitA + kUnitB + kUnitC);
  EXPECT_EQ(StatsOf("r1").loaded_slots, 1u);
}

// A pool of one part and a pool of two do not read each other's slots out of
// the store either: the bytes of a slot mean something else.
TEST_F(L1PartsTest, PoolsWithADifferentNumberOfPartsDoNotShareStoreContent) {
  api = std::make_shared<RecordingApi>();
  auto store = std::make_shared<FakeStore>();
  manager = std::make_unique<PoolManager>(api);
  manager->SetBackingStore(store);
  Bring(0);
  ASSERT_TRUE(manager->Attach("single", "tp", 5, kBytes).status.ok);
  ASSERT_TRUE(manager->BindLayout("single", TestLayout()).ok);
  ASSERT_EQ(manager->Open("single").num_slots, kSlots);
  CacheOne(0, "k", 7);
  ASSERT_EQ(manager->Allocate("r0", kSlots).slots.size(), kSlots);
  ASSERT_EQ(store->Objects(), 1u);
  EXPECT_TRUE(manager->Fetch("single", {"k"}).slots.empty());
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("single", {"k"}, probe).available, 0u);
}

TEST_F(L1PartsTest, WithoutPeerSourcesEveryPartComesFromTheStoreAndNoneFromTheOtherRank) {
  api = std::make_shared<RecordingApi>();
  auto store = std::make_shared<FakeStore>();
  manager = std::make_unique<PoolManager>(api);
  manager->SetBackingStore(store);
  manager->SetPeerSource(false);
  Bring(0);
  Bring(1);
  CacheOne(0, "k", 7);
  FetchOptions probe;
  probe.probe_only = true;
  EXPECT_EQ(manager->Fetch("r1", {"k"}, probe).available, 0u);
  EXPECT_TRUE(manager->Fetch("r1", {"k"}).slots.empty());
  ASSERT_EQ(manager->Allocate("r0", kSlots).slots.size(), kSlots);  // evicts "k"
  EXPECT_EQ(StatsOf("r0").written_back_slots, 1u);
  std::memset(api->bases[Device(0, 0)], 0xEE, kBytes);
  std::memset(api->bases[Device(0, 1)], 0xEE, kBytesC);
  EXPECT_EQ(manager->Fetch("r1", {"k"}, probe).available, 1u);
  FetchResult fetched = manager->Fetch("r1", {"k"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(Device(1, 0), fetched.slots[0], 7));
  EXPECT_TRUE(ShardHolds(1, fetched.slots[0], 57));
  EXPECT_EQ(fetched.copied_bytes, kUnitA + kUnitB + kUnitC);
  EXPECT_EQ(StatsOf("r1").loaded_slots, 1u);
  EXPECT_EQ(StatsOf("r1").fetched_in_slots, 1u);
  EXPECT_EQ(StatsOf("r0").served_out_slots, 0u);
  EXPECT_EQ(api->copies, 0);
}

TEST_F(L1PartsTest, WriteThroughWritesEveryPartOnceEveryPartsDeviceHasLanded) {
  api = std::make_shared<RecordingApi>();
  auto store = std::make_shared<FakeStore>();
  manager = std::make_unique<PoolManager>(api);
  BackingStoreOptions options;
  options.write_at_publish = true;
  manager->SetBackingStore(store, options);
  manager->SetPeerSource(false);
  Bring(0);
  Bring(1);
  AllocateResult got = manager->Allocate("r0", 1);
  ASSERT_EQ(got.slots.size(), 1u);
  Fill(Device(0, 0), got.slots[0], 7);
  FillShard(0, got.slots[0], 57);
  ASSERT_TRUE(manager->Apply("r0", {Op{OpKind::kPublish, got.slots[0], "k"}}, /*stamp=*/3).ok);
  ASSERT_TRUE(manager->Commit("r0", 3, /*part=*/0).ok);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(store->Objects(), 0u) << "part 1 has not landed";
  ASSERT_TRUE(manager->Commit("r0", 3, /*part=*/1).ok);
  for (int i = 0; i < 5000 && store->Objects() != 1; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::vector<uint8_t> expected(kUnitA, 7);
  expected.insert(expected.end(), kUnitB, 107);
  expected.insert(expected.end(), kUnitC, 57);
  EXPECT_EQ(store->Object("k"), expected);
  // The other rank has it from the store while r0 still holds its slot.
  FetchResult fetched = manager->Fetch("r1", {"k"});
  ASSERT_EQ(fetched.slots.size(), 1u);
  EXPECT_TRUE(Holds(Device(1, 0), fetched.slots[0], 7));
  EXPECT_TRUE(ShardHolds(1, fetched.slots[0], 57));
  EXPECT_EQ(StatsOf("r1").loaded_slots, 1u);
  EXPECT_EQ(StatsOf("r0").served_out_slots, 0u);
}

TEST_F(L1PoolTest, AKeyHeldByManyPoolsIsTrackedThroughEveryHolderComingAndGoing) {
  // Six pools: more holders of one key than an index entry keeps in place.
  const int pools = 6;
  for (int device = 2; device < pools; ++device) {
    const std::string id = "p" + std::to_string(device);
    ASSERT_TRUE(manager->Attach(id, "g", device, kBytes).status.ok);
    ASSERT_TRUE(manager->BindLayout(id, TestLayout()).ok);
    ASSERT_EQ(manager->Open(id).num_slots, kSlots);
  }
  auto pool = [](int device) { return "p" + std::to_string(device); };
  FetchOptions probe;
  probe.probe_only = true;
  // p0 publishes; every other pool copies it in turn, each from the last.
  Cache(0, {"shared", "tail"}, 10);
  for (int device = 1; device < pools; ++device) {
    FetchResult got = manager->Fetch(pool(device), {"shared", "tail"});
    ASSERT_EQ(got.slots.size(), 2u) << device;
    EXPECT_EQ(got.copied_slots, 2u);
    EXPECT_TRUE(Holds(device, got.slots[0], 10));
    EXPECT_TRUE(Holds(device, got.slots[1], 11));
  }
  // Holders leave one at a time, oldest first, then from the middle: whoever
  // is left still serves the key, and a pool that dropped it sees it as
  // another pool's again.
  for (int device : {0, 1, 4, 2}) {
    AllocateResult all = manager->Allocate(pool(device), kSlots);
    ASSERT_EQ(all.slots.size(), kSlots);
    EXPECT_EQ(all.evicted_keys.size(), 2u) << device;
    std::vector<Op> back;
    for (uint32_t slot : all.slots) back.push_back(Op{OpKind::kRelease, slot, ""});
    ASSERT_TRUE(manager->Apply(pool(device), back).ok);
    EXPECT_EQ(StatsOf(pool(device)).cached, 0u);
    EXPECT_EQ(manager->Fetch(pool(device), {"shared", "tail"}, probe).available, 2u) << device;
  }
  // Two holders left (p3, p5). One of them republishes the key in another
  // slot: the old slot is free again, and the key still has two holders.
  AllocateResult extra = manager->Allocate("p3", 1);
  ASSERT_EQ(extra.slots.size(), 1u);
  ASSERT_TRUE(manager
                  ->Apply("p3", {Op{OpKind::kPublish, extra.slots[0], "shared"},
                                 Op{OpKind::kRelease, extra.slots[0], ""}})
                  .ok);
  EXPECT_EQ(StatsOf("p3").cached, 2u);
  EXPECT_EQ(StatsOf("p3").vacant, kSlots - 2);
  // The last holders go; then nobody has it.
  for (int device : {3, 5}) {
    ASSERT_TRUE(manager->Clear(pool(device)).ok);
  }
  EXPECT_EQ(manager->Fetch("p0", {"shared"}, probe).available, 0u);
  // And it can come back.
  Cache(1, {"shared"}, 40);
  FetchResult again = manager->Fetch("p0", {"shared"});
  ASSERT_EQ(again.slots.size(), 1u);
  EXPECT_TRUE(Holds(0, again.slots[0], 40));
}

TEST(L1ServiceTest, RoundTripsOverAUnixSocket) {
  const std::string path = "/tmp/umbp_l1_test_" + std::to_string(getpid()) + ".sock";
  unlink(path.c_str());
  const std::string address = "unix://" + path;
  {
    L1Server server(address, MakeHostMemoryApi());
    ASSERT_TRUE(server.ok());
    L1Client client(address);
    for (int device : {0, 1}) {
      const std::string id = "p" + std::to_string(device);
      AttachResult attached = client.Attach(id, "g", device, kBytes);
      ASSERT_TRUE(attached.status.ok) << attached.status.error;
      EXPECT_EQ(attached.memory.kind, "host");
      EXPECT_TRUE(attached.created);
      ASSERT_TRUE(client.BindLayout(id, TestLayout()).ok);
      EXPECT_EQ(client.Open(id).num_slots, kSlots);
    }
    AllocateResult got = client.Allocate("p0", 2, 2);
    ASSERT_EQ(got.slots, (std::vector<uint32_t>{0, 1}));
    const std::string binary_key("\x00\xff\x01key", 6);
    ASSERT_TRUE(client
                    .Apply("p0", {Op{OpKind::kPublish, 0, binary_key},
                                  Op{OpKind::kPublish, 1, "k1"}, Op{OpKind::kRelease, 0, ""}})
                    .ok);
    // Stamped ops stay invisible to other pools until the commit arrives.
    AllocateResult late = client.Allocate("p0", 1, 1);
    ASSERT_TRUE(client.Apply("p0", {Op{OpKind::kPublish, late.slots[0], "late"}}, 500).ok);
    EXPECT_TRUE(client.Fetch("p1", {"late"}).slots.empty());
    ASSERT_TRUE(client.Commit("p0", 500).ok);
    EXPECT_EQ(client.Fetch("p1", {"late"}).slots.size(), 1u);
    FetchResult fetched = client.Fetch("p1", {binary_key, "k1", "missing"});
    ASSERT_TRUE(fetched.status.ok) << fetched.status.error;
    EXPECT_EQ(fetched.slots.size(), 2u);
    EXPECT_EQ(fetched.copied_slots, 2u);
    EXPECT_FALSE(client.Apply("p0", {Op{OpKind::kRelease, 5, ""}}).ok);
    std::vector<PoolStats> stats;
    ASSERT_TRUE(client.Stats(&stats).ok);
    ASSERT_EQ(stats.size(), 2u);
    EXPECT_EQ(stats[1].fetched_in_slots, 3u);
    // Three blocks published by p0, each held by p0 and p1, none in a store.
    EXPECT_EQ(stats[0].published_slots, 3u);
    EXPECT_EQ(stats[0].offered_slots, 0u);
    EXPECT_EQ(stats[0].unstored_slots, 3u);
    EXPECT_EQ(stats[1].unstored_slots, 3u);
    EXPECT_TRUE(client.Detach("p0").ok);
    EXPECT_FALSE(client.Open("p0").status.ok);
    // A pool of two parts: each part attaches, binds and commits by its index.
    for (const std::string id : {"r0", "r1"}) {
      for (uint32_t part : {0u, 1u}) {
        AttachResult attached =
            client.Attach(id, "tp", 2 + static_cast<int>(part), kBytes, {}, PartSpec{part, 2});
        ASSERT_TRUE(attached.status.ok) << attached.status.error;
        EXPECT_EQ(client.Open(id).status.ok, false);
        ASSERT_TRUE(client.BindLayout(id, TestLayout(), part).ok);
      }
      EXPECT_EQ(client.Open(id).num_slots, kSlots);
    }
    AllocateResult shard = client.Allocate("r0", 1, 1);
    ASSERT_TRUE(client.Apply("r0", {Op{OpKind::kPublish, shard.slots[0], "s"}}, 700).ok);
    ASSERT_TRUE(client.Commit("r0", 700, 0, 120000).ok);
    EXPECT_TRUE(client.Fetch("r1", {"s"}).slots.empty());
    ASSERT_TRUE(client.Commit("r0", 700, 1, 120000).ok);
    FetchResult both = client.Fetch("r1", {"s"});
    EXPECT_EQ(both.slots.size(), 1u);
    EXPECT_EQ(both.copied_bytes, 2 * (kUnitA + kUnitB));
    ASSERT_TRUE(client.Stats(&stats).ok);
    ASSERT_EQ(stats.size(), 3u);
    EXPECT_EQ(stats[1].parts, 2u);
  }
  unlink(path.c_str());
}

// The reservation calls as an owner makes them, over the wire: a grant that
// evicts nothing carries no ticket; a save in flight keeps its slot pending and
// refuses a release; another grant's ticket is refused; a queued save can be
// dropped, and the stats report it.
TEST(L1ServiceTest, ReservationsRoundTripOverAUnixSocket) {
  const std::string path = "/tmp/umbp_l1_reserve_test_" + std::to_string(getpid()) + ".sock";
  unlink(path.c_str());
  const std::string address = "unix://" + path;
  auto api = std::make_shared<RecordingApi>();
  auto store = std::make_shared<FakeStore>();
  auto manager = std::make_shared<PoolManager>(api);
  manager->SetBackingStore(store, BackingStoreOptions{});  // written at eviction only
  auto service = MakeL1PoolService(manager);
  grpc::ServerBuilder builder;
  builder.AddListeningPort(address, grpc::InsecureServerCredentials());
  builder.RegisterService(service.get());
  std::unique_ptr<grpc::Server> server = builder.BuildAndStart();
  ASSERT_NE(server, nullptr);
  {
    L1Client client(address);
    ASSERT_TRUE(client.Attach("p0", "g", 0, kBytes).status.ok);
    ASSERT_TRUE(client.BindLayout("p0", TestLayout()).ok);
    ASSERT_EQ(client.Open("p0").num_slots, kSlots);
    // Nothing is cached yet, so nothing is evicted: no ticket, nothing pending.
    AllocateResult all = client.Reserve("p0", kSlots, kSlots);
    ASSERT_TRUE(all.status.ok) << all.status.error;
    ASSERT_EQ(all.slots.size(), kSlots);
    EXPECT_EQ(all.reservation, 0u);
    EXPECT_TRUE(all.pending_slots.empty());
    std::vector<Op> ops;
    for (uint32_t slot : all.slots) {
      ops.push_back(Op{OpKind::kPublish, slot, "k" + std::to_string(slot)});
      ops.push_back(Op{OpKind::kRelease, slot, ""});
    }
    ASSERT_TRUE(client.Apply("p0", ops).ok);

    // The first save blocks in the store; the second queues behind it, unclaimed.
    ReservationStoreGate gate(*store);
    AllocateResult head = client.Reserve("p0", 1, 1);
    ASSERT_TRUE(head.status.ok) << head.status.error;
    ASSERT_NE(head.reservation, 0u);
    ASSERT_EQ(head.slots.size(), 1u);
    ASSERT_EQ(head.pending_slots, head.slots);
    ASSERT_EQ(head.evicted_keys.size(), 1u);
    ASSERT_EQ(gate.started.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    AllocateResult tail = client.Reserve("p0", 1, 1);
    ASSERT_TRUE(tail.status.ok) << tail.status.error;
    ASSERT_EQ(tail.pending_slots, tail.slots);
    ASSERT_EQ(tail.evicted_keys.size(), 1u);
    EXPECT_NE(tail.reservation, head.reservation);

    EXPECT_FALSE(client.WaitWritable("p0", tail.reservation, head.pending_slots).ok);
    EXPECT_FALSE(client.Apply("p0", {Op{OpKind::kRelease, head.slots[0], ""}}).ok);
    auto waiter = std::async(std::launch::async, [&] {
      return client.WaitWritable("p0", head.reservation, head.pending_slots);
    });
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);

    // The queued save is dropped at once; the one in flight is still waited for.
    EXPECT_TRUE(
        client.WaitWritable("p0", tail.reservation, tail.pending_slots, /*drop_queued=*/true).ok);
    std::vector<PoolStats> stats;
    ASSERT_TRUE(client.Stats(&stats).ok);
    ASSERT_EQ(stats.size(), 1u);
    EXPECT_EQ(stats[0].dropped_queued_slots, 1u);
    EXPECT_EQ(stats[0].lost_slots, 1u);
    EXPECT_EQ(waiter.wait_for(std::chrono::seconds(0)), std::future_status::timeout);

    gate.resume.set_value();
    const Status waited = waiter.get();
    EXPECT_TRUE(waited.ok) << waited.error;
    ASSERT_TRUE(client.Stats(&stats).ok);
    EXPECT_EQ(stats[0].written_back_slots, 1u);
    EXPECT_EQ(stats[0].dropped_queued_slots, 1u);
    EXPECT_EQ(stats[0].lost_slots, 1u);
    EXPECT_EQ(store->written, 1);
    EXPECT_FALSE(store->Object(head.evicted_keys[0]).empty());
    EXPECT_TRUE(store->Object(tail.evicted_keys[0]).empty());
    // A finished ticket still answers for its slot until the slot is released.
    EXPECT_TRUE(client.WaitWritable("p0", head.reservation, head.pending_slots).ok);
    ASSERT_TRUE(client.Apply("p0", {Op{OpKind::kRelease, head.slots[0], ""}}).ok);
    EXPECT_FALSE(client.WaitWritable("p0", head.reservation, head.pending_slots).ok);
  }
  server->Shutdown();
  unlink(path.c_str());
}

// Canonical slots retain each region's semantic identity across unequal PP/DP
// partitions. Equal-sized fields deliberately contain different bytes.
TEST(L1NamedLayout, RepartitionsEveryRegionThroughLocalHbmAndBackingStore) {
  for (bool dram : {false, true}) {
    for (uint32_t source_parts : {1u, 4u}) {
      const uint32_t destination_parts = source_parts == 1 ? 4 : 1;
      auto api = std::make_shared<RecordingApi>();
      auto store = std::make_shared<FakeStore>();
      PoolManager manager(api);
      manager.SetPeerSource(!dram);
      if (dram) manager.SetBackingStore(store);
      std::vector<Layout> src(source_parts), dst(destination_parts);
      const auto bring = [&](const std::string& id, int device_start, std::vector<Layout>& layouts,
                             bool reverse) {
        for (uint32_t i = 0; i < 14; ++i) {
          const uint32_t logical = reverse ? 13 - i : i;
          // Unequal 4/4/4/2 split, including a separately named draft field.
          const uint32_t p = layouts.size() == 1 ? 0 : i / 4;
          Layout& layout = layouts[p];
          layout.num_slots = kSlots;
          const uint64_t offset =
              layout.regions.empty()
                  ? 16
                  : layout.regions.back().offset + kSlots * layout.regions.back().unit_bytes + 16;
          layout.regions.push_back(
              {offset, 4 * (1 + logical % 3), "region-" + std::to_string(logical)});
        }
        for (uint32_t p = layouts.size(); p-- > 0;) {
          ASSERT_TRUE(manager
                          .Attach(id, "canonical", device_start + p, 4096, {},
                                  {p, static_cast<uint32_t>(layouts.size())})
                          .status.ok);
          auto status = manager.BindLayout(id, layouts[p], p);
          ASSERT_TRUE(status.ok) << status.error;
          std::memset(api->bases[device_start + p], 0xED, 4096);
        }
        ASSERT_EQ(manager.Open(id).num_slots, kSlots);
      };
      bring("src", 0, src, false);
      bring("dst", 10, dst, true);
      const auto slot = manager.Allocate("src", 1).slots.at(0);
      for (uint32_t p = 0; p < src.size(); ++p)
        for (const auto& r : src[p].regions)
          std::memset(api->bases[p] + r.offset + slot * r.unit_bytes,
                      1 + std::stoi(r.identity.substr(7)), r.unit_bytes);
      ASSERT_TRUE(manager.Apply("src", {{OpKind::kPublish, slot, "key"}}, 100).ok);
      for (uint32_t p = 0; p + 1 < src.size(); ++p) ASSERT_TRUE(manager.Commit("src", 100, p).ok);
      FetchOptions probe;
      probe.probe_only = true;
      EXPECT_EQ(manager.Fetch("dst", {"key"}, probe).available, 0u);
      ASSERT_TRUE(manager.Commit("src", 100, src.size() - 1).ok);
      if (dram) {
        ASSERT_TRUE(manager.Apply("src", {{OpKind::kRelease, slot, ""}}).ok);
        ASSERT_EQ(manager.Allocate("src", kSlots).slots.size(), kSlots);
        ASSERT_EQ(store->Objects(), 1u);
        ASSERT_TRUE(manager.Detach("src").ok);  // No source HBM remains.
      }
      const auto got = manager.Fetch("dst", {"key", "missing"});
      ASSERT_TRUE(got.status.ok) << got.status.error;
      ASSERT_EQ(got.slots.size(), 1u);
      uint64_t bytes = 0;
      for (uint32_t p = 0; p < dst.size(); ++p) {
        std::vector<uint8_t> expected(4096, 0xED);
        for (const auto& r : dst[p].regions) {
          std::memset(expected.data() + r.offset + got.slots[0] * r.unit_bytes,
                      1 + std::stoi(r.identity.substr(7)), r.unit_bytes);
          bytes += r.unit_bytes;
        }
        EXPECT_EQ(std::memcmp(api->bases[10 + p], expected.data(), expected.size()), 0);
      }
      EXPECT_EQ(got.copied_bytes, bytes);
      ASSERT_TRUE(manager.Detach("dst").ok);
      if (!dram) ASSERT_TRUE(manager.Detach("src").ok);
      EXPECT_TRUE(manager.Stats().empty());
    }
  }
}

TEST(L1NamedLayout, RejectsMissingDuplicateMixedAndMismatchedFieldsBeforeOpening) {
  auto api = std::make_shared<RecordingApi>();
  PoolManager manager(api);
  ASSERT_TRUE(manager.Attach("dp", "g", 0, 512).status.ok);
  ASSERT_TRUE(manager.BindLayout("dp", {8, {{0, 4, "K"}, {64, 4, "V"}}}).ok);
  ASSERT_TRUE(manager.Attach("pp", "g", 1, 512, {}, {0, 2}).status.ok);
  ASSERT_TRUE(manager.Attach("pp", "g", 2, 512, {}, {1, 2}).status.ok);
  ASSERT_TRUE(manager.BindLayout("pp", {8, {{0, 4, "K"}}}, 0).ok);
  EXPECT_FALSE(manager.BindLayout("pp", {8, {{0, 4, "K"}}}, 1).ok);
  EXPECT_FALSE(manager.BindLayout("pp", {8, {{0, 4, ""}}}, 1).ok);
  EXPECT_FALSE(manager.BindLayout("pp", {8, {{0, 8, "V"}}}, 1).ok);
  EXPECT_FALSE(manager.BindLayout("pp", {8, {{0, 4, "other"}}}, 1).ok);
  EXPECT_FALSE(manager.Open("pp").status.ok);
  ASSERT_TRUE(manager.BindLayout("pp", {8, {{0, 4, "V"}}}, 1).ok);
  ASSERT_TRUE(manager.Open("pp").status.ok);
  // A failed rebind preserves the complete usable schema and slot table.
  EXPECT_FALSE(manager.BindLayout("pp", {8, {{0, 4, "missing"}}}, 1).ok);
  EXPECT_TRUE(manager.Open("pp").status.ok);
}

TEST(L1NamedLayout, GroupCanChangeSchemaOnlyAfterLastBoundPoolDetaches) {
  PoolManager manager(std::make_shared<RecordingApi>());
  const Layout named{8, {{0, 4, "K"}}};
  const Layout changed{8, {{0, 4, "V"}}};
  for (const auto& id : {"a", "b", "c"}) {
    ASSERT_TRUE(manager.Attach(id, "g", 0, 512).status.ok);
  }
  ASSERT_TRUE(manager.BindLayout("a", TestLayout()).ok);
  EXPECT_FALSE(manager.BindLayout("b", named).ok);
  ASSERT_TRUE(manager.Detach("a").ok);
  ASSERT_TRUE(manager.BindLayout("b", named).ok);
  ASSERT_TRUE(manager.BindLayout("c", named).ok);
  ASSERT_TRUE(manager.Detach("b").ok);
  EXPECT_FALSE(manager.BindLayout("c", changed).ok);
  EXPECT_FALSE(manager.BindLayout("c", TestLayout()).ok);
  ASSERT_TRUE(manager.Detach("c").ok);
  ASSERT_TRUE(manager.Attach("a", "g", 0, 512).status.ok);
  ASSERT_TRUE(manager.BindLayout("a", changed).ok);
  ASSERT_TRUE(manager.Detach("a").ok);
  ASSERT_TRUE(manager.Attach("b", "g", 0, 512).status.ok);
  EXPECT_TRUE(manager.BindLayout("b", TestLayout()).ok);
}

TEST(L1NamedLayout, PartiallyBoundPositionalLayoutRetiresWithItsPool) {
  PoolManager manager(std::make_shared<RecordingApi>());
  ASSERT_TRUE(manager.Attach("pp", "g", 0, 512, {}, {0, 2}).status.ok);
  ASSERT_TRUE(manager.Attach("dp", "g", 1, 512).status.ok);
  const Layout named{8, {{0, 4, "K"}}};
  ASSERT_TRUE(manager.BindLayout("pp", named).ok);
  ASSERT_TRUE(manager.BindLayout("pp", TestLayout()).ok);
  EXPECT_FALSE(manager.BindLayout("dp", named).ok);
  ASSERT_TRUE(manager.Detach("pp").ok);
  EXPECT_TRUE(manager.BindLayout("dp", named).ok);
}

}  // namespace
}  // namespace mori::umbp::l1
