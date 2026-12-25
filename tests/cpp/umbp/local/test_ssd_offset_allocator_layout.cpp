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
//
// ssd.layout_mode=OffsetAllocator: one preallocated file per drive, each
// record at an OffsetAllocator allocation, freed as soon as its key is gone.
// Records are small (64 KiB) so the whole file writes well under 1 GB.
#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "umbp/local/tiers/segment/segment_format.h"
#include "umbp/local/tiers/sharded_ssd_tier.h"
#include "umbp/local/tiers/ssd_tier.h"

namespace mori::umbp {
namespace {

namespace fs = std::filesystem;

constexpr size_t kKiB = 1024;
constexpr size_t kMiB = 1024 * kKiB;
// A 60 KiB value plus its 4 KiB prefix is exactly a 64 KiB record.
constexpr size_t kValue = 60 * kKiB;
constexpr size_t kRecord = 64 * kKiB;
// A KV-block-like value: its record is 209 units of 4 KiB, one over a size
// class of the allocator.  A real 13,631,488 B KV block's 3,329 units are also
// one over a size class.
constexpr size_t kKvValue = 208 * 4096;

std::string Key(int i) { return "k" + std::to_string(i); }

std::vector<char> ValueFor(int i, size_t size = kValue) {
  std::vector<char> v(size);
  for (size_t b = 0; b < size; ++b) v[b] = static_cast<char>((i * 131 + b * 7) & 0xff);
  return v;
}

UMBPSsdConfig OffsetAllocatorConfig(const std::string& dir, size_t capacity,
                                    bool io_uring = false) {
  UMBPSsdConfig cfg;
  cfg.enabled = true;
  cfg.storage_dir = dir;
  cfg.capacity_bytes = capacity;
  cfg.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
  cfg.io.backend = io_uring ? UMBPIoBackend::IoUring : UMBPIoBackend::Posix;
  cfg.direct_io = io_uring;  // io_uring + O_DIRECT (uses a fallback if the fs refuses)
  cfg.durability.mode = UMBPDurabilityMode::Relaxed;
  return cfg;
}

std::unique_ptr<SSDTier> MakeTier(const std::string& dir, size_t capacity, bool io_uring = false) {
  UMBPSsdConfig cfg = OffsetAllocatorConfig(dir, capacity, io_uring);
  return std::make_unique<SSDTier>(dir, capacity, cfg);
}

size_t FilesIn(const std::string& dir) {
  size_t n = 0;
  for (const auto& e : fs::directory_iterator(dir)) n += e.is_regular_file() ? 1 : 0;
  return n;
}

// Blocks the files in `dir` actually hold.
uint64_t BytesOnDisk(const std::string& dir) {
  uint64_t total = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    struct stat st;
    if (stat(e.path().c_str(), &st) == 0) total += static_cast<uint64_t>(st.st_blocks) * 512;
  }
  return total;
}

size_t SegmentFilesIn(const std::string& dir) {
  size_t n = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    n += e.path().filename().string().rfind("segment_", 0) == 0 ? 1 : 0;
  }
  return n;
}

bool ReadsBack(TierBackend& tier, const std::string& key, const std::vector<char>& want) {
  std::vector<char> out(want.size(), 0);
  return tier.ReadIntoPtr(key, reinterpret_cast<uintptr_t>(out.data()), out.size()) && out == want;
}

// Each test's directories live under TMPDIR, named per process and test, and
// go when the test ends, passed or not.
class OffsetAllocatorLayout : public ::testing::Test {
 public:
  std::string TestDir(const std::string& name) { return Dir(name); }

 protected:
  std::string Dir(const std::string& name) {
    static std::atomic<int> counter{0};
    const fs::path dir =
        fs::temp_directory_path() / ("umbp_offset_allocator_" + std::to_string(getpid()) + "_" +
                                     std::to_string(counter.fetch_add(1)) + "_" + name);
    fs::remove_all(dir);
    fs::create_directories(dir);
    dirs_.push_back(dir);
    return dir.string();
  }
  void TearDown() override {
    std::error_code ec;
    for (const auto& d : dirs_) fs::remove_all(d, ec);
  }

 private:
  std::vector<fs::path> dirs_;
};

TEST_F(OffsetAllocatorLayout, WriteReadVerify) {
  for (bool io_uring : {false, true}) {
    SCOPED_TRACE(io_uring ? "io_uring" : "posix");
    const std::string dir = Dir("rw");
    auto tier = MakeTier(dir, 1 * kMiB, io_uring);
    std::vector<std::string> keys;
    std::vector<std::vector<char>> values;
    for (int i = 0; i < 6; ++i) {
      values.push_back(ValueFor(i, (i + 1) * 6 * kKiB + 17));
      keys.push_back(Key(i));
      ASSERT_TRUE(tier->Write(keys.back(), values.back().data(), values.back().size()));
    }
    // One batch, too: its records go to separate allocations in one critical section.
    std::vector<std::string> bkeys = {"b0", "b1", "b2"};
    std::vector<std::vector<char>> bvals = {ValueFor(10, 4096), ValueFor(11, 1),
                                            ValueFor(12, kValue)};
    std::vector<const void*> ptrs;
    std::vector<size_t> sizes;
    for (const auto& v : bvals) {
      ptrs.push_back(v.data());
      sizes.push_back(v.size());
    }
    ASSERT_EQ(tier->BatchWrite(bkeys, ptrs, sizes), std::vector<bool>(3, true));
    for (size_t i = 0; i < bkeys.size(); ++i) {
      keys.push_back(bkeys[i]);
      values.push_back(bvals[i]);
    }

    for (size_t i = 0; i < keys.size(); ++i) {
      EXPECT_TRUE(ReadsBack(*tier, keys[i], values[i])) << keys[i];
      EXPECT_EQ(tier->Read(keys[i]), values[i]) << keys[i];
    }
    std::vector<std::vector<char>> outs;
    std::vector<uintptr_t> dsts;
    std::vector<size_t> all_sizes;
    for (const auto& v : values) {
      outs.emplace_back(v.size(), 0);
      all_sizes.push_back(v.size());
    }
    for (auto& o : outs) dsts.push_back(reinterpret_cast<uintptr_t>(o.data()));
    const auto read_ok = tier->ReadBatchIntoPtr(keys, dsts, all_sizes);
    for (size_t i = 0; i < keys.size(); ++i) EXPECT_TRUE(read_ok[i] && outs[i] == values[i]);

    // Ranged read, checksum-free by design, off the same allocations.
    std::vector<char> part(1000);
    EXPECT_TRUE(tier->ReadBatchRangesIntoPtr(
        {keys[2]}, {{reinterpret_cast<uintptr_t>(part.data())}}, {{part.size()}}, {{5000}})[0]);
    EXPECT_TRUE(std::equal(part.begin(), part.end(), values[2].begin() + 5000));

    // One data file, preallocated to capacity.  No segment files.
    EXPECT_EQ(FilesIn(dir), 1u);
    EXPECT_EQ(fs::file_size(dir + "/offset_allocator.dat"), 1 * kMiB);
  }
}

TEST_F(OffsetAllocatorLayout, EvictFreesAtOnce) {
  const std::string dir = Dir("evict");
  auto tier = MakeTier(dir, 8 * kRecord);
  for (int i = 0; i < 8; ++i) {
    const auto v = ValueFor(i);
    ASSERT_TRUE(tier->Write(Key(i), v.data(), v.size()));
  }
  EXPECT_EQ(tier->Capacity().first, 8 * kRecord);
  const auto v8 = ValueFor(8);
  EXPECT_FALSE(tier->Write(Key(8), v8.data(), v8.size()));  // full
  EXPECT_FALSE(tier->Exists(Key(8)));

  // Evicting any one key, here a middle one, frees its bytes immediately.
  ASSERT_TRUE(tier->Evict(Key(3)));
  EXPECT_EQ(tier->Capacity().first, 7 * kRecord);
  ASSERT_TRUE(tier->Write(Key(8), v8.data(), v8.size()));
  EXPECT_EQ(tier->Capacity().first, 8 * kRecord);
  EXPECT_TRUE(ReadsBack(*tier, Key(8), v8));
  for (int i : {0, 1, 2, 4, 5, 6, 7}) EXPECT_TRUE(ReadsBack(*tier, Key(i), ValueFor(i)));
  EXPECT_EQ(tier->SpaceStats().files, 1u);
  EXPECT_EQ(FilesIn(dir), 1u);
}

TEST_F(OffsetAllocatorLayout, ChurnBounded) {
  // Two drives, like UMBP_SSD_DIR=a,b: 8 records per drive, 10x capacity written.
  const std::string a = Dir("churn_a"), b = Dir("churn_b");
  std::vector<std::unique_ptr<TierBackend>> shards;
  shards.push_back(MakeTier(a, 8 * kRecord));
  shards.push_back(MakeTier(b, 8 * kRecord));
  ShardedSsdTier tier(std::move(shards));
  EXPECT_FALSE(tier.Capabilities().orders_eviction);

  std::deque<int> resident;  // oldest first
  for (int i = 0; i < 10 * 16; ++i) {
    const auto v = ValueFor(i);
    while (!tier.Write(Key(i), v.data(), v.size())) {
      ASSERT_FALSE(resident.empty());
      ASSERT_TRUE(tier.Evict(Key(resident.front())));
      resident.pop_front();
    }
    resident.push_back(i);
    if (i % 16 == 0) {
      ASSERT_LE(tier.Capacity().first, 16 * kRecord);
      ASSERT_EQ(FilesIn(a), 1u);
      ASSERT_EQ(FilesIn(b), 1u);
      ASSERT_LE(BytesOnDisk(a), 8 * kRecord + 64 * kKiB);
      ASSERT_LE(BytesOnDisk(b), 8 * kRecord + 64 * kKiB);
    }
  }
  // Per-key reclaim lets both drives fill completely.
  EXPECT_GE(resident.size(), 15u);
  for (int i : resident) EXPECT_TRUE(ReadsBack(tier, Key(i), ValueFor(i)));
  const auto stats = tier.SpaceStats();
  EXPECT_EQ(stats.files, 2u);
  EXPECT_EQ(stats.files_deleted, 0u);
  EXPECT_EQ(stats.allocated_bytes, resident.size() * kRecord);
}

// Arms SSDTier's payload observer (read once per process), which the pin test
// uses as a hook.
const bool kTimingArmed = setenv("UMBP_SSD_TIMING", "1", 1) == 0;

TEST_F(OffsetAllocatorLayout, NotReusedWhileReadHolds) {
  ASSERT_TRUE(kTimingArmed);
  // The payload observer runs after the read's I/O but before it drops its pins.
  const std::string dir = Dir("pin");
  auto tier = MakeTier(dir, 2 * kRecord);
  const auto va = ValueFor(1), vb = ValueFor(2), vc = ValueFor(3), vd = ValueFor(4);
  ASSERT_TRUE(tier->Write("a", va.data(), va.size()));
  ASSERT_TRUE(tier->Write("b", vb.data(), vb.size()));

  // "a" is evicted mid-read.
  bool ran = false;
  tier->SetPayloadTimingObserver([&](uint64_t) {
    if (ran) return;
    ran = true;
    EXPECT_TRUE(tier->Evict("a"));
    EXPECT_FALSE(tier->Exists("a"));
    // Still held by the read: not free, so a new record cannot land on it.
    EXPECT_EQ(tier->Capacity().first, 2 * kRecord);
    EXPECT_FALSE(tier->Write("c", vc.data(), vc.size()));
    // A free range elsewhere is still usable.
    EXPECT_TRUE(tier->Evict("b"));
    EXPECT_TRUE(tier->Write("c", vc.data(), vc.size()));
  });
  std::vector<char> out(va.size());
  const auto ok =
      tier->ReadBatchIntoPtr({"a"}, {reinterpret_cast<uintptr_t>(out.data())}, {out.size()});
  EXPECT_TRUE(ran);
  EXPECT_TRUE(ok[0] && out == va);  // the read saw its own bytes, not "c"'s
  tier->SetPayloadTimingObserver(nullptr);

  // The read is done: "a"'s allocation is back.
  EXPECT_EQ(tier->Capacity().first, 1 * kRecord);
  ASSERT_TRUE(tier->Write("d", vd.data(), vd.size()));
  EXPECT_TRUE(ReadsBack(*tier, "c", vc));
  EXPECT_TRUE(ReadsBack(*tier, "d", vd));
}

// Under GDS a freed allocation is not reused until the retired-file grace
// ends.  Meanwhile its bytes count as free (they return without more eviction)
// but no record can use them.
TEST_F(OffsetAllocatorLayout, FreedAfterRetiredGrace) {
  const auto va = ValueFor(1), vb = ValueFor(2);
  {
    const std::string dir = Dir("grace_held");
    auto tier = MakeTier(dir, 1 * kRecord);
    tier->SetRetiredFileHook(nullptr, std::chrono::seconds(60));
    ASSERT_TRUE(tier->Write("a", va.data(), va.size()));
    auto loc = tier->LocateRecord("a");
    ASSERT_TRUE(loc.has_value());
    EXPECT_EQ(loc->value_size, va.size());
    loc->hold.reset();  // the reader is done: only the grace keeps the range
    ASSERT_TRUE(tier->Evict("a"));
    EXPECT_EQ(tier->Capacity().first, 0u);
    EXPECT_EQ(tier->SpaceStats().allocated_bytes, kRecord);
    EXPECT_FALSE(tier->Write("b", vb.data(), vb.size()));
  }
  const std::string dir = Dir("grace_ends");
  auto tier = MakeTier(dir, 1 * kRecord);
  tier->SetRetiredFileHook(nullptr, std::chrono::milliseconds(100));
  ASSERT_TRUE(tier->Write("a", va.data(), va.size()));
  ASSERT_TRUE(tier->Evict("a"));
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  bool written = false;
  while (!(written = tier->Write("b", vb.data(), vb.size())) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(written);
  EXPECT_TRUE(ReadsBack(*tier, "b", vb));
}

TEST_F(OffsetAllocatorLayout, OverwriteAndAbortFree) {
  const std::string dir = Dir("overwrite");
  auto tier = MakeTier(dir, 4 * kRecord);
  const auto v1 = ValueFor(1), v2 = ValueFor(2), big = ValueFor(3, 2 * kRecord - 4 * kKiB);
  ASSERT_TRUE(tier->Write("k", v1.data(), v1.size()));
  ASSERT_TRUE(tier->Write("k", v2.data(), v2.size()));
  EXPECT_EQ(tier->Capacity().first, kRecord);  // the replaced record's allocation is free
  EXPECT_TRUE(ReadsBack(*tier, "k", v2));
  ASSERT_TRUE(tier->Write("k", big.data(), big.size()));
  EXPECT_EQ(tier->Capacity().first, 2 * kRecord);
  EXPECT_TRUE(ReadsBack(*tier, "k", big));
  ASSERT_TRUE(tier->Write("k", v1.data(), v1.size()));
  EXPECT_EQ(tier->Capacity().first, kRecord);

  // A reservation holds an allocation until commit or abort.
  auto r = tier->ReserveRecord("x", kValue);
  ASSERT_TRUE(r.has_value());
  EXPECT_EQ(tier->Capacity().first, 2 * kRecord);
  tier->AbortRecord("x", *r);
  EXPECT_FALSE(tier->Exists("x"));
  EXPECT_EQ(tier->Capacity().first, kRecord);

  // The tier refuses to reserve a key that it holds, and keeps the old record.
  EXPECT_FALSE(tier->ReserveRecord("k", kValue).has_value());
  EXPECT_EQ(tier->Capacity().first, kRecord);
  EXPECT_TRUE(ReadsBack(*tier, "k", v1));

  // A committed record, value written in place as a file engine would.
  ASSERT_TRUE(tier->Evict("k"));
  r = tier->ReserveRecord("k", kValue);
  ASSERT_TRUE(r.has_value());
  ASSERT_EQ(
      pwrite(r->location.fd, v2.data(), v2.size(), static_cast<off_t>(r->location.value_offset)),
      static_cast<ssize_t>(v2.size()));
  ASSERT_TRUE(tier->CommitRecord("k", *r));
  EXPECT_EQ(tier->Capacity().first, kRecord);
  EXPECT_EQ(tier->Read("k"), v2);
}

// A read that fails the CRC check drops the key.  Each read path then frees the
// allocation of the record.
TEST_F(OffsetAllocatorLayout, ACorruptRecordFreesItsAllocation) {
  const std::string dir = Dir("corrupt");
  auto tier = MakeTier(dir, 4 * kRecord);
  const auto v = ValueFor(1);
  std::vector<char> out(v.size());
  const auto ptr = reinterpret_cast<uintptr_t>(out.data());
  const std::vector<std::function<bool()>> reads = {
      [&] { return !tier->Read("k").empty(); },
      [&] { return tier->ReadIntoPtr("k", ptr, out.size()); },
      [&] { return static_cast<bool>(tier->ReadBatchIntoPtr({"k"}, {ptr}, {out.size()})[0]); },
  };
  for (size_t i = 0; i < reads.size(); ++i) {
    ASSERT_TRUE(tier->Write("k", v.data(), v.size()));
    const auto offset = static_cast<off_t>(tier->LocateRecord("k")->value_offset);
    const int fd = open((dir + "/offset_allocator.dat").c_str(), O_RDWR);
    ASSERT_GE(fd, 0);
    const char bad = static_cast<char>(~v[0]);
    ASSERT_EQ(pwrite(fd, &bad, 1, offset), 1);
    fsync(fd);
    close(fd);

    EXPECT_FALSE(reads[i]()) << i;
    EXPECT_FALSE(tier->Exists("k")) << i;
    EXPECT_EQ(tier->SpaceStats().crc_failures, i + 1);
    EXPECT_EQ(tier->SpaceStats().allocated_bytes, 0u) << i;
  }
}

TEST_F(OffsetAllocatorLayout, FragmentationFailsCleanly) {
  const std::string dir = Dir("frag");
  auto tier = MakeTier(dir, 16 * kRecord);
  for (int i = 0; i < 16; ++i) {
    const auto v = ValueFor(i);
    ASSERT_TRUE(tier->Write(Key(i), v.data(), v.size()));
  }
  for (int i = 0; i < 16; i += 2) ASSERT_TRUE(tier->Evict(Key(i)));
  auto stats = tier->SpaceStats();
  EXPECT_EQ(stats.allocated_bytes, 8 * kRecord);
  EXPECT_EQ(stats.largest_free_bytes, kRecord);

  // Half the tier is free, but in 1-record holes: a 2-record record cannot go anywhere.
  const auto big = ValueFor(100, 2 * kRecord - 4 * kKiB);
  EXPECT_FALSE(tier->Write("big", big.data(), big.size()));
  EXPECT_FALSE(tier->Exists("big"));
  const std::vector<bool> batch = tier->BatchWrite({"big"}, {big.data()}, {big.size()});
  EXPECT_FALSE(batch[0]);
  EXPECT_FALSE(tier->Exists("big"));
  EXPECT_FALSE(tier->ReserveRecord("big", big.size()).has_value());
  EXPECT_EQ(tier->SpaceStats().allocated_bytes, 8 * kRecord);  // nothing leaked
  EXPECT_EQ(tier->SpaceStats().node_limit_refusals, 0u);       // bytes, not nodes
  // Half free, yet the record has nowhere to go.  The tier reports its real
  // use and a need of the record's size.  So watermark eviction runs and frees
  // a hole, and the tier does not wedge.
  EXPECT_EQ(tier->Capacity().first, 8 * kRecord);
  EXPECT_EQ(tier->ContiguousNeedBytes(), 2 * kRecord);
  for (int i = 1; i < 16; i += 2) EXPECT_TRUE(ReadsBack(*tier, Key(i), ValueFor(i)));

  // A record that fits a hole still goes, and freeing a neighbour merges holes.
  const auto v = ValueFor(50);
  ASSERT_TRUE(tier->Write("fits", v.data(), v.size()));
  ASSERT_TRUE(tier->Evict(Key(1)) && tier->Evict(Key(3)) && tier->Evict("fits"));
  EXPECT_GE(tier->SpaceStats().largest_free_bytes, 2 * kRecord);
  EXPECT_EQ(tier->Capacity().first, 6 * kRecord);
  EXPECT_EQ(tier->ContiguousNeedBytes(), 0u);  // the eviction cleared it
  ASSERT_TRUE(tier->Write("big", big.data(), big.size()));
  EXPECT_TRUE(ReadsBack(*tier, "big", big));
}

// The largest free range is exact, not the lower bound of the allocator's
// bin.  A record of exactly that size fits.  A record one unit larger does not.
TEST_F(OffsetAllocatorLayout, LargestFreeRangeIsExact) {
  const uint64_t capacity = 8 * kMiB;
  auto tier = MakeTier(Dir("largest"), capacity);
  std::mt19937 rng(3);
  std::vector<std::pair<std::string, size_t>> live;
  for (int i = 0;; ++i) {
    const size_t size = (1 + rng() % 40) * 4096 - 1000;  // records of 2 to 41 units
    const auto v = ValueFor(i, size);
    if (!tier->Write(Key(i), v.data(), v.size())) break;
    live.emplace_back(Key(i), size);
  }
  // Free half of the records at random: holes of many sizes, some of them merged.
  std::shuffle(live.begin(), live.end(), rng);
  for (size_t j = live.size() / 2; j < live.size(); ++j) ASSERT_TRUE(tier->Evict(live[j].first));
  live.resize(live.size() / 2);

  // Brute force: the gaps between the live records, in file order.
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  for (const auto& [key, size] : live) {
    const auto loc = tier->LocateRecord(key);
    ASSERT_TRUE(loc.has_value());
    const uint64_t start = loc->value_offset - segment::PrefixBytes(key.size());
    spans.emplace_back(start, start + segment::RecordBytes(key.size(), size));
  }
  std::sort(spans.begin(), spans.end());
  uint64_t largest = 0;
  uint64_t at = 0;
  for (const auto& [start, end] : spans) {
    ASSERT_GE(start, at);
    largest = std::max(largest, start - at);
    at = end;
  }
  largest = std::max(largest, capacity - at);
  ASSERT_GT(largest, 4 * kKiB);
  EXPECT_EQ(tier->SpaceStats().largest_free_bytes, largest);

  const std::string key = "exact";
  const auto over = ValueFor(1, largest - segment::PrefixBytes(key.size()) + 4096);
  EXPECT_FALSE(tier->Write(key, over.data(), over.size()));
  const auto fits = ValueFor(2, largest - segment::PrefixBytes(key.size()));
  ASSERT_TRUE(tier->Write(key, fits.data(), fits.size()));
  EXPECT_TRUE(ReadsBack(*tier, key, fits));
}

TEST_F(OffsetAllocatorLayout, MixedSizes) {
  const std::string dir = Dir("mixed");
  const size_t capacity = 2 * kMiB;
  auto tier = MakeTier(dir, capacity);
  std::mt19937 rng(7);
  std::uniform_int_distribution<size_t> size_dist(1, 192 * kKiB);
  std::deque<std::pair<int, size_t>> resident;  // {key, size}, oldest first
  for (int i = 0; i < 1000; ++i) {
    const size_t size = (i % 5 == 0) ? 4096 : size_dist(rng);  // plenty of tiny ones too
    const auto v = ValueFor(i, size);
    while (!tier->Write(Key(i), v.data(), v.size())) {
      ASSERT_FALSE(resident.empty());
      ASSERT_TRUE(tier->Evict(Key(resident.front().first)));
      resident.pop_front();
    }
    resident.emplace_back(i, size);
    // Exact fit: what the records hold in the allocator is their own bytes.
    uint64_t live = 0;
    for (const auto& [k, s] : resident) live += segment::RecordBytes(Key(k).size(), s);
    ASSERT_EQ(tier->Capacity().first, live);
    ASSERT_LE(live, capacity);
    const auto stats = tier->SpaceStats();
    ASSERT_EQ(stats.live_bytes, live);
    ASSERT_EQ(stats.allocated_bytes, live);
    ASSERT_EQ(stats.padding_bytes, 0u);
  }
  for (const auto& [k, s] : resident) EXPECT_TRUE(ReadsBack(*tier, Key(k), ValueFor(k, s)));
  EXPECT_EQ(FilesIn(dir), 1u);
}

// Fills a tier of 32.5 KV-like records until a write is refused.  A drive of
// same-size records must hold them without padding.  The refusal comes only
// when not one more record fits, and evicting one makes room for the next.
// (The allocator's size classes alone would hold 224 units for a 209-unit
// record: 7.2% padding, 30 records instead of 32.)
TEST_F(OffsetAllocatorLayout, KvRecordsFillToCapacity) {
  const std::string dir = Dir("kv_fill");
  const uint64_t record = segment::RecordBytes(Key(0).size(), kKvValue);
  ASSERT_EQ(record, kKvValue + 4096);
  const uint64_t capacity = 32 * record + record / 2;  // a tail no record fits
  auto tier = MakeTier(dir, capacity);
  std::vector<char> v(kKvValue, 0x5a);
  std::deque<int> resident;
  int i = 0;
  for (;; ++i) {
    std::memcpy(v.data(), &i, sizeof(i));
    if (!tier->Write(Key(i), v.data(), v.size())) break;
    resident.push_back(i);
  }
  const auto stats = tier->SpaceStats();
  EXPECT_EQ(resident.size(), 32u);
  EXPECT_EQ(stats.live_bytes, 32 * record);
  EXPECT_EQ(stats.padding_bytes, 0u);
  EXPECT_EQ(stats.allocated_bytes, stats.live_bytes);
  EXPECT_GT(tier->Capacity().first + record, capacity);  // eviction sees it full

  for (int round = 0; round < 3; ++round, ++i) {
    ASSERT_TRUE(tier->Evict(Key(resident.front())));
    resident.pop_front();
    std::memcpy(v.data(), &i, sizeof(i));
    ASSERT_TRUE(tier->Write(Key(i), v.data(), v.size()));
    resident.push_back(i);
  }
  EXPECT_TRUE(ReadsBack(*tier, Key(i - 1), v));
}

struct ChurnStats {
  uint64_t refusals = 0;
  uint64_t wedged = 0;      // refused while Capacity() had room for the record
  double min_fill = 100.0;  // live % of capacity when a write was first refused
  double sum_fill = 0.0;
  uint64_t fills = 0;
};

// Writes `bytes` of values drawn from `value_sizes` through a tier.  Whenever a
// write is refused, evicts a resident key until the write goes.  The victim is
// the oldest key, or a random one, which LRU over a mixed workload resembles
// more.  Every refusal must start watermark eviction.  So Capacity() + the
// record is over the capacity, or the tier reports a contiguous need.  Another
// refusal is the wedge: no eviction would follow.
void Churn(TierBackend& tier, uint64_t capacity, std::deque<std::pair<int, size_t>>& resident,
           int& next_key, const std::vector<size_t>& value_sizes, uint64_t bytes,
           bool random_victim, std::mt19937& rng, ChurnStats& st) {
  std::vector<char> v(*std::max_element(value_sizes.begin(), value_sizes.end()), 0x33);
  for (uint64_t written = 0; written < bytes; ++next_key) {
    const int i = next_key;
    const size_t size = value_sizes[rng() % value_sizes.size()];
    const uint64_t record = segment::RecordBytes(Key(i).size(), size);
    std::memcpy(v.data(), &i, sizeof(i));
    bool first = true;
    while (!tier.Write(Key(i), v.data(), size)) {
      ++st.refusals;
      if (first) {
        const double fill = 100.0 * tier.SpaceStats().live_bytes / capacity;
        st.min_fill = std::min(st.min_fill, fill);
        st.sum_fill += fill;
        ++st.fills;
        first = false;
      }
      const uint64_t used = tier.Capacity().first;
      if (used + record <= capacity && tier.ContiguousNeedBytes() == 0 && st.wedged++ < 3) {
        ADD_FAILURE() << "refused a " << record << "B record at used " << used << " of " << capacity
                      << " (live " << tier.SpaceStats().live_bytes << "B)";
      }
      if (resident.empty()) {
        ADD_FAILURE() << "refused with nothing left to evict";
        return;
      }
      const size_t victim = random_victim ? rng() % resident.size() : 0;
      EXPECT_TRUE(tier.Evict(Key(resident[victim].first)));
      resident.erase(resident.begin() + static_cast<long>(victim));
    }
    resident.emplace_back(i, size);
    written += size;
  }
}

void ChurnNeverRefusesWithRoom(const std::string& dir, uint64_t capacity,
                               const std::vector<size_t>& value_sizes, int writes_x,
                               bool random_victim) {
  SCOPED_TRACE(dir);
  auto tier = MakeTier(dir, capacity);
  std::mt19937 rng(11);
  std::deque<std::pair<int, size_t>> resident;
  int next_key = 0;
  ChurnStats st;
  Churn(*tier, capacity, resident, next_key, value_sizes, writes_x * capacity, random_victim, rng,
        st);
  std::cout << "  [" << fs::path(dir).filename().string() << ": " << st.refusals << " refusals, "
            << st.wedged << " under capacity, live at refusal min " << st.min_fill << "% mean "
            << st.sum_fill / st.fills << "%]" << std::endl;
  EXPECT_GT(st.refusals, 0u);
  EXPECT_EQ(st.wedged, 0u);
  const auto& [k, s] = resident.back();
  std::vector<char> want(s, 0x33);
  std::memcpy(want.data(), &k, sizeof(k));
  EXPECT_TRUE(ReadsBack(*tier, Key(k), want));
}

TEST_F(OffsetAllocatorLayout, ChurnNeverRefusesWithRoom) {
  const uint64_t kv_record = segment::RecordBytes(3, kKvValue);
  // 1 / 2.5 / 13 MiB, scaled to 1/16 as the records are.
  const std::vector<size_t> mix = {64 * kKiB, 160 * kKiB, 832 * kKiB};
  for (bool random_victim : {false, true}) {
    ChurnNeverRefusesWithRoom(Dir(random_victim ? "churn_kv_rand" : "churn_kv"), 32 * kv_record,
                              {kKvValue}, 4, random_victim);
    ChurnNeverRefusesWithRoom(Dir(random_victim ? "churn_mixed_rand" : "churn_mixed"), 16 * kMiB,
                              mix, 4, random_victim);
  }
}

// Space freed by one record size goes to another as soon as it is free.  A
// tier of KV-like records becomes a tier of 64 KiB records, then a tier of
// KV-like records again.  Every refusal starts eviction (full, or a contiguous
// need), and there is no wedge either way.  Evicting oldest first (LRU under streaming
// writes) moves nearly all of it.  Random victims leave the old size's
// survivors scattered for longer.
void SpaceMovesBetweenSizes(const std::string& dir, bool random_victim, double min_moved_pct) {
  SCOPED_TRACE(dir);
  const uint64_t capacity = 16 * kMiB;
  auto tier = MakeTier(dir, capacity);
  std::mt19937 rng(5);
  std::deque<std::pair<int, size_t>> resident;
  int next_key = 0;
  auto pct_of = [&](size_t size) {
    uint64_t sum = 0;
    for (const auto& [k, s] : resident) {
      if (s == size) sum += segment::RecordBytes(Key(k).size(), s);
    }
    return 100.0 * sum / capacity;
  };
  for (const size_t size : {kKvValue, kValue, kKvValue}) {
    ChurnStats st;
    Churn(*tier, capacity, resident, next_key, {size}, 3 * capacity, random_victim, rng, st);
    std::cout << "  [" << (random_victim ? "random" : "oldest") << " victim, " << size
              << "B: " << st.refusals << " refusals, " << st.wedged
              << " under capacity, live at refusal min " << st.min_fill << "% mean "
              << st.sum_fill / st.fills << "%, now " << pct_of(size) << "% that size]" << std::endl;
    EXPECT_EQ(st.wedged, 0u);
    EXPECT_GE(pct_of(size), min_moved_pct);
  }
  for (const auto& [k, s] : resident) {
    std::vector<char> want(s, 0x33);
    std::memcpy(want.data(), &k, sizeof(k));
    EXPECT_TRUE(ReadsBack(*tier, Key(k), want));
  }
}

TEST_F(OffsetAllocatorLayout, SpaceMovesBetweenSizes) {
  SpaceMovesBetweenSizes(Dir("move"), /*random_victim=*/false, 90.0);
  SpaceMovesBetweenSizes(Dir("move_rand"), /*random_victim=*/true, 70.0);
}

// PeerPool::ReclaimBackend between writes: once Capacity() reaches `high`,
// evict oldest first until the victims cover the overage or Capacity() is
// back at `low`.  A contiguous need also starts a pass.  The pass then gets
// the band from full to `low`, and it stops when the need clears and
// Capacity() is at `low`.  Returns the keys evicted.
size_t WatermarkPass(TierBackend& tier, uint64_t capacity, double high, double low,
                     std::deque<std::pair<int, size_t>>& resident) {
  const uint64_t used = tier.Capacity().first;
  const auto low_bytes = static_cast<uint64_t>(low * capacity);
  const bool need = tier.ContiguousNeedBytes() != 0;
  if (!need && (used < high * capacity || used <= low_bytes)) return 0;
  const uint64_t budget = need ? capacity - low_bytes : used - low_bytes;
  uint64_t covered = 0;
  size_t evicted = 0;
  while (covered < budget &&
         (tier.Capacity().first > low_bytes || tier.ContiguousNeedBytes() != 0) &&
         !resident.empty()) {
    const auto [k, s] = resident.front();
    resident.pop_front();
    EXPECT_TRUE(tier.Evict(Key(k)));
    covered += segment::RecordBytes(Key(k).size(), s);
    ++evicted;
  }
  return evicted;
}

// A refused record makes the tier report a contiguous need until a free range
// holds it.  Then watermark eviction makes a hole, also when few bytes are
// allocated.
// But one refused write must not keep the tier evicting.  An eviction clears
// the refused record, so one refusal gets one eviction batch.  It does not get
// a pass on every poll until LRU order makes the hole.  The tier never makes a
// hole for a record over 1/8 of the drive.
TEST_F(OffsetAllocatorLayout, RefusedRecordsDoNotKeepTheTierEvicting) {
  const uint64_t capacity = 128 * kRecord;  // 1/8: 16 records
  auto tier = MakeTier(Dir("refused"), capacity);
  std::deque<std::pair<int, size_t>> resident;
  for (int i = 0; i < 124; ++i) {
    const auto v = ValueFor(i);
    ASSERT_TRUE(tier->Write(Key(i), v.data(), v.size()));
    resident.emplace_back(i, kValue);
  }
  EXPECT_EQ(tier->Capacity().first, 124 * kRecord);

  const auto huge = ValueFor(1000, 40 * kRecord);
  EXPECT_FALSE(tier->Write("huge", huge.data(), huge.size()));
  EXPECT_EQ(tier->Capacity().first, 124 * kRecord);
  EXPECT_EQ(tier->ContiguousNeedBytes(), 0u);  // over 1/8 of the drive: no need
  size_t evicted = 0;
  for (int pass = 0; pass < 10; ++pass)
    evicted += WatermarkPass(*tier, capacity, 0.99, 0.97, resident);
  EXPECT_EQ(evicted, 0u);

  // 1-record holes everywhere, and an LRU order unrelated to placement.
  for (int i = 0; i < 124; i += 2) ASSERT_TRUE(tier->Evict(Key(i)));
  resident.erase(std::remove_if(resident.begin(), resident.end(),
                                [](const auto& r) { return r.first % 2 == 0; }),
                 resident.end());
  std::mt19937 rng(9);
  std::shuffle(resident.begin(), resident.end(), rng);
  // Half the drive is free, but no free range holds 8 records.
  const auto wide = ValueFor(1001, 8 * kRecord - 4 * kKiB);
  EXPECT_FALSE(tier->Write("wide", wide.data(), wide.size()));
  EXPECT_EQ(tier->Capacity().first, 62 * kRecord);      // the real use
  EXPECT_EQ(tier->ContiguousNeedBytes(), 8 * kRecord);  // so a pass makes a hole
  EXPECT_EQ(tier->ContiguousNeedBytes(), 8 * kRecord);  // and it stays until it does
  for (int pass = 0; pass < 10; ++pass)
    evicted += WatermarkPass(*tier, capacity, 0.99, 0.97, resident);
  EXPECT_EQ(evicted, 1u);
  EXPECT_EQ(tier->Capacity().first, 61 * kRecord);
  EXPECT_EQ(tier->ContiguousNeedBytes(), 0u);
  // One eviction makes a hole of at most 6 records (next to the free tail).  The
  // write that is tried again is refused again and gets one more batch.
  EXPECT_FALSE(tier->Write("wide", wide.data(), wide.size()));
  EXPECT_EQ(tier->Capacity().first, 61 * kRecord);
  EXPECT_EQ(tier->ContiguousNeedBytes(), 8 * kRecord);
  for (int pass = 0; pass < 10; ++pass)
    evicted += WatermarkPass(*tier, capacity, 0.99, 0.97, resident);
  EXPECT_EQ(evicted, 2u);
  EXPECT_EQ(tier->Capacity().first, 60 * kRecord);
}

// Under GDS, freed allocations wait for the end of the read lease.  A record
// refused while they wait makes the tier report a contiguous need.  The pass evicts
// one batch: it does not evict again on each poll of the lease.  When the lease
// ends, the record fits without a second pass.
TEST_F(OffsetAllocatorLayout, RefusedRecordUnderTheReadLeaseGetsOneBatch) {
  const uint64_t capacity = 128 * kRecord;  // 1/8: 16 records
  auto tier = MakeTier(Dir("refused_lease"), capacity);
  std::deque<std::pair<int, size_t>> resident;
  for (int i = 0; i < 128; ++i) {
    const auto v = ValueFor(i);
    ASSERT_TRUE(tier->Write(Key(i), v.data(), v.size()));
    resident.emplace_back(i, kValue);
  }
  tier->SetRetiredFileHook(nullptr, std::chrono::milliseconds(300));
  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(tier->Evict(Key(i)));
    resident.pop_front();
  }
  EXPECT_EQ(tier->Capacity().first, 120 * kRecord);  // the 8 that wait count as free
  const auto wide = ValueFor(1001, 8 * kRecord - 4 * kKiB);
  EXPECT_FALSE(tier->Write("wide", wide.data(), wide.size()));  // they are not free yet
  EXPECT_EQ(tier->Capacity().first, 120 * kRecord);
  EXPECT_EQ(tier->ContiguousNeedBytes(), 8 * kRecord);
  size_t evicted = 0;
  for (int pass = 0; pass < 10; ++pass)
    evicted += WatermarkPass(*tier, capacity, 0.99, 0.97, resident);
  EXPECT_EQ(evicted, 1u);
  EXPECT_EQ(tier->Capacity().first, 119 * kRecord);
  EXPECT_EQ(tier->ContiguousNeedBytes(), 0u);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  ASSERT_TRUE(tier->Write("wide", wide.data(), wide.size()));
  EXPECT_TRUE(ReadsBack(*tier, "wide", wide));
}

// Two shards that each report a contiguous need for a refused record still
// take a record that fits one of their holes.  The sharded tier reports the
// need until one shard has a free range for it.
TEST_F(OffsetAllocatorLayout, ShardsWithANeedStillTakeARecordThatFits) {
  const uint64_t capacity = 16 * kRecord;
  std::vector<std::unique_ptr<TierBackend>> shards;
  std::vector<TierBackend*> raw;
  for (const char* name : {"full_a", "full_b"}) {
    auto tier = MakeTier(Dir(name), capacity);
    for (int i = 0; i < 16; ++i) {
      const auto v = ValueFor(i);
      ASSERT_TRUE(tier->Write(Key(i), v.data(), v.size()));
    }
    for (int i = 0; i < 16; i += 2) ASSERT_TRUE(tier->Evict(Key(i)));
    const auto big = ValueFor(100, 2 * kRecord - 4 * kKiB);
    ASSERT_FALSE(tier->Write("big", big.data(), big.size()));
    ASSERT_EQ(tier->Capacity().first, 8 * kRecord);
    ASSERT_EQ(tier->ContiguousNeedBytes(), 2 * kRecord);
    raw.push_back(tier.get());
    shards.push_back(std::move(tier));
  }
  ShardedSsdTier sharded(std::move(shards));
  EXPECT_EQ(sharded.Capacity().first, 16 * kRecord);
  EXPECT_EQ(sharded.ContiguousNeedBytes(), 2 * kRecord);
  const auto v = ValueFor(200);
  ASSERT_TRUE(sharded.Write("fits", v.data(), v.size()));
  EXPECT_TRUE(ReadsBack(sharded, "fits", v));
  // Shard b frees keys 1 and 3: one free range of keys 0 to 3.  Shard a keeps
  // its need, but shard b can place the record, so the sharded tier has none.
  ASSERT_TRUE(raw[1]->Evict(Key(1)) && raw[1]->Evict(Key(3)));
  EXPECT_EQ(raw[0]->ContiguousNeedBytes(), 2 * kRecord);
  EXPECT_EQ(raw[1]->ContiguousNeedBytes(), 0u);
  EXPECT_EQ(sharded.ContiguousNeedBytes(), 0u);
}

// An overwrite stays on the shard of its key.  Shard s has only 64 KiB free
// ranges and the other shard is empty.  Shard s refuses an overwrite that
// needs 128 KiB.  The sharded tier must report that need, because a free range
// on the other shard does not help it.  Before, the empty shard hid the need, so no
// eviction ran and the overwrite failed again and again.  When a neighbour on
// s is evicted, the overwrite fits.
void OverwriteOnAFullShardReportsItsNeed(OffsetAllocatorLayout* fixture, bool batch,
                                         const std::string& tag) {
  std::vector<std::unique_ptr<TierBackend>> shards;
  for (const char* name : {"ow_a", "ow_b"}) {
    shards.push_back(MakeTier(fixture->TestDir(tag + name), 16 * kRecord));
  }
  ShardedSsdTier sharded(std::move(shards));
  for (int i = 0; i < 32; ++i) {
    const auto v = ValueFor(i);
    ASSERT_TRUE(sharded.Write(Key(i), v.data(), v.size()));
  }
  const int s = sharded.ShardOf(Key(0));
  ASSERT_GE(s, 0);
  // The keys of shard s in write order hold its offsets 0, 64 KiB, 128 KiB...
  std::vector<std::string> on_s;
  for (int i = 0; i < 32; ++i) {
    if (sharded.ShardOf(Key(i)) == s) {
      on_s.push_back(Key(i));
    } else {
      ASSERT_TRUE(sharded.Evict(Key(i)));
    }
  }
  ASSERT_EQ(on_s.size(), 16u);
  for (size_t j = 0; j < on_s.size(); j += 2) ASSERT_TRUE(sharded.Evict(on_s[j]));
  ASSERT_EQ(sharded.ContiguousNeedBytes(), 0u);

  const std::string& key = on_s[5];
  const auto big = ValueFor(300, 2 * kRecord - 4 * kKiB);
  const auto refused = [&] {
    if (!batch) return !sharded.Write(key, big.data(), big.size());
    const auto ok = sharded.BatchWrite({key}, {big.data()}, {big.size()});
    return !ok[0];
  };
  ASSERT_TRUE(refused());
  EXPECT_EQ(sharded.ShardOf(key), s);
  EXPECT_EQ(sharded.ContiguousNeedBytes(), 2 * kRecord);
  EXPECT_TRUE(ReadsBack(sharded, key, ValueFor(static_cast<int>(std::stoi(key.substr(1))))));

  // on_s[1] sits between the free ranges of on_s[0] and on_s[2]: 192 KiB.
  ASSERT_TRUE(sharded.Evict(on_s[1]));
  EXPECT_EQ(sharded.ContiguousNeedBytes(), 0u);
  if (batch) {
    ASSERT_TRUE(sharded.BatchWrite({key}, {big.data()}, {big.size()})[0]);
  } else {
    ASSERT_TRUE(sharded.Write(key, big.data(), big.size()));
  }
  EXPECT_TRUE(ReadsBack(sharded, key, big));
}

TEST_F(OffsetAllocatorLayout, OverwriteOnAFullShardReportsItsNeed) {
  OverwriteOnAFullShardReportsItsNeed(this, /*batch=*/false, "write_");
}

TEST_F(OffsetAllocatorLayout, BatchOverwriteOnAFullShardReportsItsNeed) {
  OverwriteOnAFullShardReportsItsNeed(this, /*batch=*/true, "batch_");
}

// A 4 KiB value and its 4 KiB prefix: an 8 KiB record.
constexpr size_t kSmallValue = 4 * kKiB;

// Fills a 512 KiB tier with 8 KiB records, then frees 4 adjacent records: one
// free range of 32 KiB.  A refused 40 KiB record gives the tier a need.  Thus
// ShardedSsdTier places by the largest free range of each shard.
void LeaveOne32KiBRange(SSDTier& tier) {
  for (int i = 0; i < 64; ++i) {
    const auto v = ValueFor(i, kSmallValue);
    ASSERT_TRUE(tier.Write(Key(i), v.data(), v.size()));
  }
  for (int i = 10; i < 14; ++i) ASSERT_TRUE(tier.Evict(Key(i)));
  const auto big = ValueFor(100, 36 * kKiB);
  ASSERT_FALSE(tier.Write("big", big.data(), big.size()));
  ASSERT_EQ(tier.SpaceStats().largest_free_bytes, 32 * kKiB);
  ASSERT_EQ(tier.ContiguousNeedBytes(), 40 * kKiB);
}

// Each tier tells the largest record it can place now.  The segment layout
// places a record in any free bytes.  The offset_allocator layout needs one free
// range.  The sharded tier gives the best shard, because a record goes to one
// shard.  SsdBackend gives this number to the router.
TEST_F(OffsetAllocatorLayout, EachTierTellsTheLargestRecordItCanPlace) {
  const std::string seg_dir = Dir("placeable_segment");
  UMBPSsdConfig seg_cfg = OffsetAllocatorConfig(seg_dir, 512 * kKiB);
  seg_cfg.layout_mode = UMBPSsdLayoutMode::SegmentedLog;
  SSDTier segment(seg_dir, 512 * kKiB, seg_cfg);
  const auto v = ValueFor(1, kSmallValue);
  ASSERT_TRUE(segment.Write("s", v.data(), v.size()));
  const auto [seg_used, seg_total] = segment.Capacity();
  EXPECT_EQ(segment.LargestPlaceableBytes(), seg_total - seg_used);

  auto offset = MakeTier(Dir("placeable_offset"), 512 * kKiB);
  ASSERT_NO_FATAL_FAILURE(LeaveOne32KiBRange(*offset));
  const auto [used, total] = offset->Capacity();
  EXPECT_EQ(total - used, 4 * 8 * kKiB + 0u) << "4 free 8 KiB records";
  EXPECT_EQ(offset->LargestPlaceableBytes(), 32 * kKiB);

  std::vector<std::unique_ptr<TierBackend>> shards;
  shards.push_back(std::move(offset));
  auto empty = MakeTier(Dir("placeable_empty"), 256 * kKiB);
  shards.push_back(std::move(empty));
  ShardedSsdTier sharded(std::move(shards));
  EXPECT_EQ(sharded.LargestPlaceableBytes(), 256 * kKiB);
}

// Two shards, each with one free range of 4 records.  The records of one batch
// count against that range, so 4 records go to each shard and all 8 fit.
// Before, each record saw the full range of the first shard: 8 records went
// there and 4 failed.
TEST_F(OffsetAllocatorLayout, ShardFallbackCountsTheRecordsOfABatch) {
  std::vector<std::unique_ptr<TierBackend>> shards;
  for (const char* name : {"batch_a", "batch_b"}) {
    auto tier = MakeTier(Dir(name), 512 * kKiB);
    ASSERT_NO_FATAL_FAILURE(LeaveOne32KiBRange(*tier));
    shards.push_back(std::move(tier));
  }
  ShardedSsdTier sharded(std::move(shards));
  std::vector<std::string> keys;
  std::vector<std::vector<char>> values;
  std::vector<const void*> ptrs;
  for (int i = 0; i < 8; ++i) {
    keys.push_back("b" + std::to_string(i));
    values.push_back(ValueFor(200 + i, kSmallValue));
  }
  for (const auto& v : values) ptrs.push_back(v.data());
  const auto ok = sharded.BatchWrite(keys, ptrs, std::vector<size_t>(8, kSmallValue));
  int per_shard[2] = {0, 0};
  for (int i = 0; i < 8; ++i) {
    EXPECT_TRUE(ok[i]) << keys[i];
    EXPECT_TRUE(ReadsBack(sharded, keys[i], values[i])) << keys[i];
    if (const int s = sharded.ShardOf(keys[i]); s >= 0) ++per_shard[s];
  }
  EXPECT_EQ(per_shard[0], 4);
  EXPECT_EQ(per_shard[1], 4);
}

// When armed, holds each Write until `writers` writes arrive.  Thus each
// write has its shard before a write ends.
struct WriteGate {
  std::mutex mu;
  std::condition_variable cv;
  int writers = 0;
  int arrived = 0;
  void Arm(int n) {
    std::lock_guard<std::mutex> lock(mu);
    writers = n;
    arrived = 0;
  }
  void Arrive() {
    std::unique_lock<std::mutex> lock(mu);
    ++arrived;
    cv.notify_all();
    cv.wait_for(lock, std::chrono::seconds(10), [&] { return arrived >= writers; });
  }
};

class GatedTier : public SSDTier {
 public:
  GatedTier(const std::string& dir, size_t capacity, WriteGate* gate)
      : SSDTier(dir, capacity, OffsetAllocatorConfig(dir, capacity)), gate_(gate) {}
  bool Write(const std::string& key, const void* data, size_t size) override {
    gate_->Arrive();
    return SSDTier::Write(key, data, size);
  }

 private:
  WriteGate* gate_;
};

// The same as ShardFallbackCountsTheRecordsOfABatch, with 8 concurrent Write
// calls.  The gate holds each write until all 8 have a shard.
TEST_F(OffsetAllocatorLayout, ShardFallbackCountsConcurrentWrites) {
  WriteGate gate;
  std::vector<std::unique_ptr<TierBackend>> shards;
  for (const char* name : {"gate_a", "gate_b"}) {
    auto tier = std::make_unique<GatedTier>(Dir(name), 512 * kKiB, &gate);
    ASSERT_NO_FATAL_FAILURE(LeaveOne32KiBRange(*tier));
    shards.push_back(std::move(tier));
  }
  ShardedSsdTier sharded(std::move(shards));
  gate.Arm(8);
  std::atomic<int> ok{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([&, i] {
      const auto v = ValueFor(300 + i, kSmallValue);
      if (sharded.Write("w" + std::to_string(i), v.data(), v.size())) ++ok;
    });
  }
  for (auto& t : threads) t.join();
  EXPECT_EQ(ok.load(), 8);
  int per_shard[2] = {0, 0};
  for (int i = 0; i < 8; ++i) {
    if (const int s = sharded.ShardOf("w" + std::to_string(i)); s >= 0) ++per_shard[s];
  }
  EXPECT_EQ(per_shard[0], 4);
  EXPECT_EQ(per_shard[1], 4);
}

// 71 free ranges in one bin of the allocator (4 KiB units): one of 219 units,
// then 70 of 209 units.  get_metrics() reads only the first 64 nodes of a bin,
// and the 219-unit range is the last node.  The tier reports the exact largest
// free range.  So ShardedSsdTier places a 219-unit record, as SSDTier does.
TEST_F(OffsetAllocatorLayout, ShardFallbackSeesEveryRangeOfTheTopBin) {
  constexpr size_t kUnit = 4 * kKiB;
  constexpr int kRanges = 71;
  constexpr size_t kLargest = 219 * kUnit;  // 897,024 B
  constexpr size_t kOther = 209 * kUnit;    // 856,064 B
  constexpr size_t kGap = 2 * kUnit;
  const uint64_t capacity = kLargest + (kRanges - 1) * kOther + kRanges * kGap;
  const auto largest_v = ValueFor(1, kLargest - kUnit);
  const auto other_v = ValueFor(2, kOther - kUnit);
  const auto gap_v = ValueFor(3, kGap - kUnit);
  std::vector<std::unique_ptr<TierBackend>> shards;
  for (const char* name : {"bin_a", "bin_b"}) {
    auto tier = MakeTier(Dir(name), capacity);
    for (int i = 0; i < kRanges; ++i) {
      const auto& v = i == 0 ? largest_v : other_v;
      ASSERT_TRUE(tier->Write("r" + std::to_string(i), v.data(), v.size()));
      ASSERT_TRUE(tier->Write("g" + std::to_string(i), gap_v.data(), gap_v.size()));
    }
    ASSERT_EQ(tier->SpaceStats().largest_free_bytes, 0u);
    // A freed range goes to the head of its bin list.  So the range that the test
    // frees first is the last node.
    for (int i = 0; i < kRanges; ++i) ASSERT_TRUE(tier->Evict("r" + std::to_string(i)));
    EXPECT_EQ(tier->SpaceStats().largest_free_bytes, kLargest);
    const auto wide = ValueFor(4, 230 * kUnit - kUnit);
    ASSERT_FALSE(tier->Write("wide", wide.data(), wide.size()));
    ASSERT_EQ(tier->ContiguousNeedBytes(), 230 * kUnit);
    shards.push_back(std::move(tier));
  }
  ShardedSsdTier sharded(std::move(shards));
  EXPECT_EQ(sharded.SpaceStats().largest_free_bytes, kLargest);
  ASSERT_TRUE(sharded.Write("fits", largest_v.data(), largest_v.size()));
  EXPECT_TRUE(ReadsBack(sharded, "fits", largest_v));
}

// One node per record and one per free range: small records use all the nodes
// before all the bytes.  The tier says so instead of calling it fragmentation.
TEST_F(OffsetAllocatorLayout, NodeLimitIsReportedApart) {
  const uint64_t capacity = 16 * kMiB;  // 1024 nodes: 64 KiB records would fill it
  auto tier = MakeTier(Dir("nodes"), capacity);
  int n = 0;
  for (;; ++n) {
    const auto v = ValueFor(n, 4096);  // 8 KiB records
    if (!tier->Write(Key(n), v.data(), v.size())) break;
  }
  EXPECT_EQ(n, 1023);  // and the free tail
  const auto stats = tier->SpaceStats();
  EXPECT_EQ(stats.allocated_bytes, 1023 * 8 * kKiB);
  EXPECT_EQ(stats.node_limit_refusals, 1u);
  EXPECT_EQ(stats.largest_free_bytes, 0u);  // no node for a new allocation
  // The real use, and a need of one record: eviction frees nodes.
  EXPECT_EQ(tier->Capacity().first, 1023 * 8 * kKiB);
  EXPECT_EQ(tier->ContiguousNeedBytes(), 8 * kKiB);
  // A freed record frees a node when it merges with a free neighbour: here
  // the last one, next to the free tail.
  ASSERT_TRUE(tier->Evict(Key(n - 1)));
  const auto v = ValueFor(n, 4096);
  EXPECT_TRUE(tier->Write(Key(n), v.data(), v.size()));
}

TEST_F(OffsetAllocatorLayout, OrdersEvictionFalse) {
  auto tier = MakeTier(Dir("caps"), 4 * kRecord);
  const auto v = ValueFor(1);
  ASSERT_TRUE(tier->Write("a", v.data(), v.size()));
  EXPECT_FALSE(tier->Capabilities().orders_eviction);
  EXPECT_TRUE(tier->EvictionOrder(16).empty());

  // The segment layout keeps its own order.  The flag is the only difference.
  const std::string seg_dir = Dir("caps_seg");
  UMBPSsdConfig seg_cfg = OffsetAllocatorConfig(seg_dir, 4 * kRecord);
  seg_cfg.layout_mode = UMBPSsdLayoutMode::SegmentedLog;
  SSDTier seg(seg_dir, 4 * kRecord, seg_cfg);
  EXPECT_TRUE(seg.Capabilities().orders_eviction);
}

// A zero-copy reader keeps RecordLocation::hold until its read returns.  Until
// then the range stays the record's, also after the grace: a late read must
// not see another key's bytes.
TEST_F(OffsetAllocatorLayout, LocateRecordHoldKeepsTheRangeFromReuse) {
  const std::string dir = Dir("hold");
  auto tier = MakeTier(dir, 2 * kRecord);
  tier->SetRetiredFileHook(nullptr, std::chrono::milliseconds(1));
  const auto va = ValueFor(1), vb = ValueFor(2), vc = ValueFor(3);
  ASSERT_TRUE(tier->Write("a", va.data(), va.size()));
  ASSERT_TRUE(tier->Write("b", vb.data(), vb.size()));
  auto loc = tier->LocateRecord("a");
  ASSERT_TRUE(loc.has_value());
  ASSERT_NE(loc->hold, nullptr);

  ASSERT_TRUE(tier->Evict("a"));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));  // the grace ends
  EXPECT_FALSE(tier->Write("c", vc.data(), vc.size())) << "a held range went to another key";
  std::vector<char> raw(va.size());
  ASSERT_EQ(pread(loc->fd, raw.data(), raw.size(), static_cast<off_t>(loc->value_offset)),
            static_cast<ssize_t>(raw.size()));
  EXPECT_EQ(raw, va) << "the late read did not see its own bytes";

  const uint64_t held_offset = loc->value_offset;
  loc.reset();       // the read returns
  tier->Capacity();  // the tier unpins the range, which then waits out the grace
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  ASSERT_TRUE(tier->Write("c", vc.data(), vc.size()));
  const auto loc_c = tier->LocateRecord("c");
  ASSERT_TRUE(loc_c.has_value());
  EXPECT_EQ(loc_c->value_offset, held_offset);
  EXPECT_TRUE(ReadsBack(*tier, "c", vc));
}

// Two zero-copy readers of one record: the range stays held until the last
// one is done.
TEST_F(OffsetAllocatorLayout, TwoHoldsKeepTheRangeUntilBothAreDone) {
  const std::string dir = Dir("two_holds");
  auto tier = MakeTier(dir, 2 * kRecord);
  const auto va = ValueFor(1), vb = ValueFor(2), vc = ValueFor(3);
  ASSERT_TRUE(tier->Write("a", va.data(), va.size()));
  ASSERT_TRUE(tier->Write("b", vb.data(), vb.size()));
  auto first = tier->LocateRecord("a");
  auto second = tier->LocateRecord("a");
  ASSERT_TRUE(first && second);
  ASSERT_TRUE(tier->Evict("a"));
  first.reset();
  EXPECT_FALSE(tier->Write("c", vc.data(), vc.size())) << "one reader is still reading";
  second.reset();
  EXPECT_TRUE(tier->Write("c", vc.data(), vc.size()));
  EXPECT_TRUE(ReadsBack(*tier, "c", vc));
}

// A reader can finish after the tier is gone.  Its release then reaches no
// tier.
TEST_F(OffsetAllocatorLayout, HoldOutlivesTheTier) {
  const std::string dir = Dir("hold_outlives");
  auto tier = MakeTier(dir, 2 * kRecord);
  const auto va = ValueFor(1);
  ASSERT_TRUE(tier->Write("a", va.data(), va.size()));
  auto loc = tier->LocateRecord("a");
  ASSERT_TRUE(loc.has_value());
  tier.reset();
  loc.reset();  // no crash, no use of the destroyed tier
}

// Clear replaces the allocator.  A hold handed out before the Clear must not
// unpin a record that the new allocator placed at the same offset.
TEST_F(OffsetAllocatorLayout, HoldFromBeforeClearDoesNotUnpinAfterIt) {
  const std::string dir = Dir("hold_clear");
  auto tier = MakeTier(dir, 2 * kRecord);
  const auto va = ValueFor(1), vb = ValueFor(2), vx = ValueFor(3), vc = ValueFor(4);
  ASSERT_TRUE(tier->Write("a", va.data(), va.size()));
  auto old_loc = tier->LocateRecord("a");
  ASSERT_TRUE(old_loc.has_value());
  tier->Clear();

  ASSERT_TRUE(tier->Write("b", vb.data(), vb.size()));
  ASSERT_TRUE(tier->Write("x", vx.data(), vx.size()));
  auto loc_b = tier->LocateRecord("b");
  ASSERT_TRUE(loc_b.has_value());
  EXPECT_EQ(loc_b->value_offset, old_loc->value_offset);  // same offset, new record
  old_loc.reset();                                        // the stale release
  ASSERT_TRUE(tier->Evict("b"));
  EXPECT_FALSE(tier->Write("c", vc.data(), vc.size())) << "the stale release unpinned \"b\"";
  loc_b.reset();
  EXPECT_TRUE(tier->Write("c", vc.data(), vc.size()));
}

// Each layout removes the files of the other at startup, so a restart on the
// same directory with the other layout has the whole share of the drive.
TEST_F(OffsetAllocatorLayout, EachLayoutRemovesTheFilesOfTheOther) {
  const std::string dir = Dir("back_to_segments");
  {
    auto tier = MakeTier(dir, 4 * kRecord);
  }
  ASSERT_TRUE(fs::exists(dir + "/offset_allocator.dat"));
  UMBPSsdConfig seg_cfg = OffsetAllocatorConfig(dir, 4 * kRecord);
  seg_cfg.layout_mode = UMBPSsdLayoutMode::SegmentedLog;
  seg_cfg.segment_size_bytes = 2 * kRecord;
  const auto v = ValueFor(1);
  {
    SSDTier seg(dir, 4 * kRecord, seg_cfg);
    EXPECT_FALSE(fs::exists(dir + "/offset_allocator.dat"));
    for (int i = 0; i < 3; ++i) {  // two segment files
      const auto w = ValueFor(i);
      ASSERT_TRUE(seg.Write(Key(i), w.data(), w.size()));
    }
    EXPECT_TRUE(ReadsBack(seg, Key(2), ValueFor(2)));
  }
  ASSERT_GE(SegmentFilesIn(dir), 2u);
  auto tier = MakeTier(dir, 4 * kRecord);
  EXPECT_EQ(SegmentFilesIn(dir), 0u) << "segment files stayed";
  EXPECT_FALSE(tier->Exists(Key(2)));
  ASSERT_TRUE(tier->Write("a", v.data(), v.size()));
  EXPECT_TRUE(ReadsBack(*tier, "a", v));
}

TEST_F(OffsetAllocatorLayout, RestartStartsEmpty) {
  const std::string dir = Dir("restart");
  const auto v = ValueFor(1);
  // Segment-layout records left in the directory are not loaded, and their
  // files are removed.
  {
    UMBPSsdConfig seg_cfg = OffsetAllocatorConfig(dir, 4 * kRecord);
    seg_cfg.layout_mode = UMBPSsdLayoutMode::SegmentedLog;
    SSDTier seg(dir, 4 * kRecord, seg_cfg);
    ASSERT_TRUE(seg.Write("from_segment", v.data(), v.size()));
  }
  {
    auto tier = MakeTier(dir, 4 * kRecord);
    EXPECT_FALSE(tier->Exists("from_segment"));
    EXPECT_EQ(SegmentFilesIn(dir), 0u) << "segment files stayed";
    ASSERT_TRUE(tier->Write("a", v.data(), v.size()));
    EXPECT_TRUE(tier->Exists("a"));
  }
  auto tier = MakeTier(dir, 4 * kRecord);
  EXPECT_FALSE(tier->Exists("a"));
  EXPECT_EQ(tier->Capacity().first, 0u);
  ASSERT_TRUE(tier->Write("b", v.data(), v.size()));
  EXPECT_TRUE(ReadsBack(*tier, "b", v));
  // Clear keeps the data file and restarts on it.
  tier->Clear();
  EXPECT_FALSE(tier->Exists("b"));
  EXPECT_EQ(tier->Capacity().first, 0u);
  for (int i = 0; i < 4; ++i) {
    const auto w = ValueFor(i);
    ASSERT_TRUE(tier->Write(Key(i), w.data(), w.size()));
  }
  EXPECT_TRUE(ReadsBack(*tier, Key(3), ValueFor(3)));
  EXPECT_EQ(fs::file_size(dir + "/offset_allocator.dat"), 4 * kRecord);
}

// A tier that cannot open or preallocate its data file could hold nothing:
// construction fails, as it does for a directory it cannot create.
TEST_F(OffsetAllocatorLayout, DataFileFailureThrows) {
  const std::string dir = Dir("no_file");
  fs::create_directories(dir + "/offset_allocator.dat");  // a directory in the way
  EXPECT_THROW(MakeTier(dir, 4 * kRecord), std::runtime_error);
}

// The layout's watermark band comes with the layout however it is chosen.
// UMBP_SSD_HIGH_WM / UMBP_SSD_LOW_WM override one or both.
TEST(OffsetAllocatorLayoutConfig, WatermarksFollowTheLayout) {
  using Band = std::pair<double, double>;
  UMBPSsdConfig ssd;
  EXPECT_EQ(ssd.EffectiveWatermarks(), Band(0.9, 0.7));
  ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;  // from code or Python
  EXPECT_EQ(ssd.EffectiveWatermarks(), Band(0.99, 0.97));
  ssd.ssd_backend = "spdk";  // ignores layout_mode
  EXPECT_EQ(ssd.EffectiveWatermarks(), Band(0.9, 0.7));
  ssd.ssd_backend = "file";
  // One set alone: the other takes its default.  Validate() rejects an
  // inverted band.  It does not change a value the user set.
  ssd.high_watermark = 0.995;
  EXPECT_EQ(ssd.EffectiveWatermarks(), Band(0.995, 0.97));
  ssd.high_watermark = 0.95;
  EXPECT_EQ(ssd.EffectiveWatermarks(), Band(0.95, 0.97));
  std::string error;
  EXPECT_FALSE(ssd.Validate(&error));
  EXPECT_NE(error.find("offset_allocator"), std::string::npos) << error;
  ssd.high_watermark.reset();
  ssd.low_watermark = 0.98;
  EXPECT_EQ(ssd.EffectiveWatermarks(), Band(0.99, 0.98));
  ssd.low_watermark = 0.995;
  EXPECT_FALSE(ssd.Validate());
  ssd.high_watermark = 1.0;
  EXPECT_TRUE(ssd.Validate());  // both set: used as given

  UMBPSsdConfig seg;  // the segment layout, as before
  seg.high_watermark = 0.95;
  EXPECT_EQ(seg.EffectiveWatermarks(), Band(0.95, 0.7));
}

TEST(OffsetAllocatorLayoutConfig, EnvFlag) {
  using Band = std::pair<double, double>;
  setenv("UMBP_SSD_LAYOUT", "offset_allocator", 1);
  UMBPConfig env;
  EXPECT_EQ(env.ssd.layout_mode, UMBPSsdLayoutMode::OffsetAllocator);
  EXPECT_FALSE(env.ssd.high_watermark.has_value());
  EXPECT_EQ(env.ssd.EffectiveWatermarks(), Band(0.99, 0.97));
  // A caller that switches back to the segment log gets its band, not this one.
  env.ssd.layout_mode = UMBPSsdLayoutMode::SegmentedLog;
  EXPECT_EQ(env.ssd.EffectiveWatermarks(), Band(0.9, 0.7));
  setenv("UMBP_SSD_HIGH_WM", "0.95", 1);
  setenv("UMBP_SSD_LOW_WM", "0.9", 1);
  EXPECT_EQ(UMBPConfig().ssd.EffectiveWatermarks(), Band(0.95, 0.9));
  unsetenv("UMBP_SSD_LOW_WM");
  EXPECT_FALSE(UMBPConfig().ssd.Validate());  // 0.95 alone is below the default low
  unsetenv("UMBP_SSD_HIGH_WM");
  setenv("UMBP_SSD_LAYOUT", "segmented_log", 1);
  UMBPConfig segment;
  EXPECT_EQ(segment.ssd.layout_mode, UMBPSsdLayoutMode::SegmentedLog);
  EXPECT_EQ(segment.ssd.EffectiveWatermarks(), Band(0.9, 0.7));
  setenv("UMBP_SSD_LAYOUT", "OFFSET_ALLOCATOR", 1);
  EXPECT_EQ(UMBPConfig().ssd.layout_mode, UMBPSsdLayoutMode::OffsetAllocator);
  // Empty keeps the default.  A typo, the old "segment" included, is an error.
  setenv("UMBP_SSD_LAYOUT", "", 1);
  EXPECT_EQ(UMBPConfig().ssd.layout_mode, UMBPSsdLayoutMode::SegmentedLog);
  for (const char* typo : {"segment", "bogus", "offset-allocator"}) {
    setenv("UMBP_SSD_LAYOUT", typo, 1);
    EXPECT_THROW(UMBPConfig(), std::invalid_argument) << typo;
  }
  unsetenv("UMBP_SSD_LAYOUT");
  EXPECT_EQ(UMBPConfig().ssd.layout_mode, UMBPSsdLayoutMode::SegmentedLog);
}

}  // namespace
}  // namespace mori::umbp
