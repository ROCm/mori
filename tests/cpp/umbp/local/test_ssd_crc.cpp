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
// CRC checks of the SSD tier: a CRC mismatch on a read drops the key, an I/O
// error keeps it, and the races between a failed read and a write of the same
// key keep a key that a write put back.  An in-place record committed with a
// CRC is checked like any other record.
#include <gtest/gtest.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "umbp/local/tiers/segment/segment_format.h"
#include "umbp/local/tiers/sharded_ssd_tier.h"
#include "umbp/local/tiers/ssd_tier.h"

namespace mori::umbp {
namespace {

namespace fs = std::filesystem;

constexpr size_t kMiB = 1024 * 1024;
constexpr size_t kValue = 60 * 1024;

std::string Key(int i) { return "k" + std::to_string(i); }

std::vector<char> ValueFor(int i) {
  std::vector<char> v(kValue);
  for (size_t b = 0; b < v.size(); ++b) v[b] = static_cast<char>((i * 131 + b * 7) & 0xff);
  return v;
}

class SsdCrcTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() /
           ("umbp_ssd_crc_" + std::to_string(getpid()) + "_" +
            ::testing::UnitTest::GetInstance()->current_test_info()->name());
    fs::remove_all(dir_);
    fs::create_directories(dir_);
  }
  void TearDown() override {
    std::error_code ec;
    fs::remove_all(dir_, ec);
  }

  UMBPSsdConfig Config(const fs::path& dir) const {
    UMBPSsdConfig cfg;
    cfg.enabled = true;
    cfg.storage_dir = dir.string();
    cfg.capacity_bytes = 8 * kMiB;
    cfg.segment_size_bytes = 1 * kMiB;
    cfg.direct_io = false;
    cfg.io.backend = UMBPIoBackend::Posix;
    cfg.durability.mode = UMBPDurabilityMode::Relaxed;
    return cfg;
  }

  std::unique_ptr<SSDTier> MakeTier(const fs::path& dir) const {
    return std::make_unique<SSDTier>(dir.string(), 8 * kMiB, Config(dir));
  }
  std::unique_ptr<SSDTier> MakeTier() const { return MakeTier(dir_); }

  static bool Write(TierBackend& tier, int i) {
    const auto v = ValueFor(i);
    return tier.Write(Key(i), v.data(), v.size());
  }
  static bool ReadsBack(TierBackend& tier, int i) {
    std::vector<char> buf(kValue);
    return tier.ReadIntoPtr(Key(i), reinterpret_cast<uintptr_t>(buf.data()), buf.size()) &&
           buf == ValueFor(i);
  }
  // Flips one value byte on disk, under the tier.
  static void FlipValueByte(TierBackend& tier, int i) {
    const auto loc = tier.LocateRecord(Key(i));
    ASSERT_TRUE(loc.has_value());
    char b = 0;
    ASSERT_EQ(pread(loc->fd, &b, 1, loc->value_offset + 100), 1);
    b = static_cast<char>(b ^ 0x5a);
    ASSERT_EQ(pwrite(loc->fd, &b, 1, loc->value_offset + 100), 1);
  }

  fs::path dir_;
};

// A CRC mismatch is a miss, and the key leaves the index: it does not stay
// mapped and fail every later read.  The other keys are unaffected.
TEST_F(SsdCrcTest, ACorruptValueIsAMissAndDropsTheKey) {
  auto tier = MakeTier();
  for (int i = 0; i < 4; ++i) ASSERT_TRUE(Write(*tier, i));
  FlipValueByte(*tier, 1);
  EXPECT_FALSE(ReadsBack(*tier, 1));
  EXPECT_FALSE(tier->Exists(Key(1)));
  EXPECT_EQ(tier->SpaceStats().crc_failures, 1u);
  for (int i : {0, 2, 3}) EXPECT_TRUE(ReadsBack(*tier, i)) << i;
}

// The batch read path drops a corrupt key the same way.
TEST_F(SsdCrcTest, BatchReadDropsOnlyTheCorruptKey) {
  auto tier = MakeTier();
  for (int i = 0; i < 4; ++i) ASSERT_TRUE(Write(*tier, i));
  FlipValueByte(*tier, 2);
  std::vector<std::vector<char>> bufs(4, std::vector<char>(kValue));
  std::vector<std::string> keys;
  std::vector<uintptr_t> ptrs;
  std::vector<size_t> sizes;
  for (int i = 0; i < 4; ++i) {
    keys.push_back(Key(i));
    ptrs.push_back(reinterpret_cast<uintptr_t>(bufs[i].data()));
    sizes.push_back(kValue);
  }
  const auto ok = tier->ReadBatchIntoPtr(keys, ptrs, sizes);
  EXPECT_EQ(ok, (std::vector<bool>{true, true, false, true}));
  EXPECT_FALSE(tier->Exists(Key(2)));
  EXPECT_TRUE(tier->Exists(Key(3)));
}

// An in-place record committed with its CRC is checked on read, like a record
// the tier wrote itself.  Before, such records never carried a CRC.
TEST_F(SsdCrcTest, AnInPlaceRecordWithItsCrcIsChecked) {
  auto tier = MakeTier();
  const auto v = ValueFor(7);
  auto r = tier->ReserveRecord(Key(7), v.size());
  ASSERT_TRUE(r.has_value());
  ASSERT_EQ(pwrite(r->location.fd, v.data(), v.size(), r->location.value_offset),
            static_cast<ssize_t>(v.size()));
  r->crc32 = segment::ComputeRecordCrc32(Key(7), v.data(), v.size());
  ASSERT_TRUE(tier->CommitRecord(Key(7), *r));
  EXPECT_TRUE(ReadsBack(*tier, 7));
  FlipValueByte(*tier, 7);
  EXPECT_FALSE(ReadsBack(*tier, 7)) << "the stored CRC must catch the flipped byte";
  EXPECT_FALSE(tier->Exists(Key(7)));
}

// A second reservation of a key would replace the meta of the key with one
// that has no CRC, so a read would get the bytes of the second record.  The
// tier refuses it, and a read gets the value of the first commit.
TEST_F(SsdCrcTest, ASecondReservationOfAKeyIsRefused) {
  auto tier = MakeTier();
  const auto v = ValueFor(7);
  auto first = tier->ReserveRecord(Key(7), v.size());
  ASSERT_TRUE(first.has_value());
  auto second = tier->ReserveRecord(Key(7), v.size());
  EXPECT_FALSE(second.has_value());
  ASSERT_EQ(pwrite(first->location.fd, v.data(), v.size(), first->location.value_offset),
            static_cast<ssize_t>(v.size()));
  first->crc32 = segment::ComputeRecordCrc32(Key(7), v.data(), v.size());
  ASSERT_TRUE(tier->CommitRecord(Key(7), *first));
  EXPECT_TRUE(ReadsBack(*tier, 7)) << "the read did not get the committed value";
  if (second) tier->AbortRecord(Key(7), *second);
}

// Fails every read while `armed` is true, as a drive with a media error does.
class FailingReads : public StorageIoDriver {
 public:
  FailingReads() : inner_(CreateStorageIoDriver(UMBPIoBackend::Posix, 64)) {}
  IoStatus WriteAt(int fd, const void* data, size_t size, uint64_t offset) override {
    return inner_->WriteAt(fd, data, size, offset);
  }
  IoStatus ReadAt(int fd, void* data, size_t size, uint64_t offset) override {
    if (armed) return IoStatus::IoError("injected read error", EIO);
    return inner_->ReadAt(fd, data, size, offset);
  }
  IoStatus Sync(int fd) override { return inner_->Sync(fd); }
  IoCapabilities Capabilities() const override { return inner_->Capabilities(); }

  bool armed = false;

 private:
  std::unique_ptr<StorageIoDriver> inner_;
};

// An I/O error is not damage: the key stays, and it reads back when the drive
// works again.
TEST_F(SsdCrcTest, AReadErrorKeepsTheKey) {
  auto driver = std::make_unique<FailingReads>();
  FailingReads* reads = driver.get();
  SSDTier tier(dir_.string(), 8 * kMiB, Config(dir_), std::move(driver));
  ASSERT_TRUE(Write(tier, 0));
  reads->armed = true;
  EXPECT_FALSE(ReadsBack(tier, 0));
  reads->armed = false;
  EXPECT_TRUE(tier.Exists(Key(0)));
  EXPECT_EQ(tier.SpaceStats().crc_failures, 0u);
  EXPECT_TRUE(ReadsBack(tier, 0));
}

// The sharded tier forgets a key that its shard dropped.
TEST_F(SsdCrcTest, ShardedTierForgetsADroppedKey) {
  std::vector<std::unique_ptr<TierBackend>> shards;
  for (const char* name : {"d0", "d1"}) {
    fs::create_directories(dir_ / name);
    shards.push_back(MakeTier(dir_ / name));
  }
  ShardedSsdTier tier(std::move(shards));
  for (int i = 0; i < 8; ++i) ASSERT_TRUE(Write(tier, i));
  FlipValueByte(tier, 5);
  EXPECT_FALSE(ReadsBack(tier, 5));
  EXPECT_FALSE(tier.Exists(Key(5)));
  EXPECT_EQ(tier.SpaceStats().crc_failures, 1u);
  EXPECT_TRUE(ReadsBack(tier, 4));
}

// Holds the first write until Release(), then writes it.  Other writes go
// through.
class HeldFirstWrite : public StorageIoDriver {
 public:
  HeldFirstWrite() : inner_(CreateStorageIoDriver(UMBPIoBackend::Posix, 64)) {}
  IoStatus WriteAt(int fd, const void* data, size_t size, uint64_t offset) override {
    std::unique_lock<std::mutex> lock(mu_);
    if (!first_seen_) {
      first_seen_ = true;
      cv_.notify_all();
      cv_.wait(lock, [this] { return released_; });
    }
    lock.unlock();
    return inner_->WriteAt(fd, data, size, offset);
  }
  IoStatus ReadAt(int fd, void* data, size_t size, uint64_t offset) override {
    return inner_->ReadAt(fd, data, size, offset);
  }
  IoStatus Sync(int fd) override { return inner_->Sync(fd); }
  IoCapabilities Capabilities() const override { return inner_->Capabilities(); }
  void WaitForFirst() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [this] { return first_seen_; });
  }
  void Release() {
    std::lock_guard<std::mutex> lock(mu_);
    released_ = true;
    cv_.notify_all();
  }

 private:
  std::unique_ptr<StorageIoDriver> inner_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool first_seen_ = false, released_ = false;
};

// A read of a record whose bytes are still being written fails the CRC check.
// That read is a miss, not damage: the key stays, and it reads back when the
// write lands.  Two puts of one new key with a read between them do this.
TEST_F(SsdCrcTest, AReadBeforeTheBytesOfAWriteKeepsTheKey) {
  auto driver = std::make_unique<HeldFirstWrite>();
  HeldFirstWrite* held = driver.get();
  SSDTier tier(dir_.string(), 8 * kMiB, Config(dir_), std::move(driver));
  std::thread first([&] { EXPECT_TRUE(Write(tier, 0)); });
  held->WaitForFirst();
  // The next record lands after the bytes of key 0, so they read as zeros.
  ASSERT_TRUE(Write(tier, 1));
  EXPECT_FALSE(ReadsBack(tier, 0));
  held->Release();
  first.join();
  EXPECT_TRUE(ReadsBack(tier, 0)) << "the early read dropped the key";
  EXPECT_EQ(tier.SpaceStats().crc_failures, 0u);
}

// Stops each thread that reaches it while it is armed, until Open().
struct Gate {
  std::mutex mu;
  std::condition_variable cv;
  bool armed = false, open = false;
  int waiting = 0;
  void Pass() {
    std::unique_lock<std::mutex> lock(mu);
    if (!armed) return;
    ++waiting;
    cv.notify_all();
    cv.wait(lock, [this] { return open; });
  }
  bool WaitForOne() {
    std::unique_lock<std::mutex> lock(mu);
    return cv.wait_for(lock, std::chrono::seconds(10), [this] { return waiting > 0; });
  }
  void Open() {
    std::lock_guard<std::mutex> lock(mu);
    open = true;
    cv.notify_all();
  }
};

// One drive of a sharded tier.  A write stops at `writes` before it reaches
// the drive.  Exists() stops at `exists` after it looked at the drive.
class GatedShard : public TierBackend {
 public:
  GatedShard(std::unique_ptr<TierBackend> inner, Gate* writes, Gate* exists)
      : TierBackend(StorageTier::LOCAL_SSD),
        inner_(std::move(inner)),
        writes_(writes),
        exists_(exists) {}
  bool Write(const std::string& key, const void* data, size_t size) override {
    writes_->Pass();
    return inner_->Write(key, data, size);
  }
  bool Exists(const std::string& key) const override {
    const bool held = inner_->Exists(key);
    exists_->Pass();
    return held;
  }
  bool ReadIntoPtr(const std::string& key, uintptr_t dst_ptr, size_t size) override {
    return inner_->ReadIntoPtr(key, dst_ptr, size);
  }
  bool Evict(const std::string& key) override { return inner_->Evict(key); }
  std::pair<size_t, size_t> Capacity() const override { return inner_->Capacity(); }
  void Clear() override { inner_->Clear(); }
  std::optional<RecordLocation> LocateRecord(const std::string& key) override {
    return inner_->LocateRecord(key);
  }

 private:
  std::unique_ptr<TierBackend> inner_;
  Gate* writes_;
  Gate* exists_;
};

class ShardedRaceTest : public SsdCrcTest {
 protected:
  // One gated drive, with key 5 on it.  Its value has a flipped byte, so the
  // next read of key 5 fails the CRC check and the drive drops the key.
  std::unique_ptr<ShardedSsdTier> TierWithADamagedKey() {
    fs::create_directories(dir_ / "d0");
    std::vector<std::unique_ptr<TierBackend>> shards;
    shards.push_back(std::make_unique<GatedShard>(MakeTier(dir_ / "d0"), &writes_, &exists_));
    auto tier = std::make_unique<ShardedSsdTier>(std::move(shards));
    EXPECT_TRUE(Write(*tier, 5));
    FlipValueByte(*tier, 5);
    return tier;
  }
  Gate writes_, exists_;
};

// A failed read forgets key 5 while a write of key 5 is on its way to the
// drive.  The write maps the key again when it lands.
TEST_F(ShardedRaceTest, AWriteThatLandsAfterAFailedReadKeepsItsKey) {
  auto tier = TierWithADamagedKey();
  writes_.armed = true;
  std::thread writer([&] { EXPECT_TRUE(Write(*tier, 5)); });
  EXPECT_TRUE(writes_.WaitForOne());
  EXPECT_FALSE(ReadsBack(*tier, 5));
  writes_.Open();
  writer.join();
  EXPECT_TRUE(tier->Exists(Key(5))) << "the write landed, but the key is not mapped";
  EXPECT_TRUE(ReadsBack(*tier, 5));
}

// A failed read finds that the drive dropped key 5, and stops before it
// forgets the key.  Then a write of key 5 starts.  The check and the forget
// hold the map lock together, so the write cannot finish between them.
TEST_F(ShardedRaceTest, AWriteDuringTheForgetOfAFailedReadKeepsItsKey) {
  auto tier = TierWithADamagedKey();
  exists_.armed = true;
  std::thread reader([&] { EXPECT_FALSE(ReadsBack(*tier, 5)); });
  EXPECT_TRUE(exists_.WaitForOne());
  auto writer = std::async(std::launch::async, [&] { return Write(*tier, 5); });
  // Without the lock, the write finishes in this wait.  With it, the write
  // waits for the reader, and the wait runs out.
  (void)writer.wait_for(std::chrono::seconds(1));
  exists_.Open();
  reader.join();
  EXPECT_TRUE(writer.get());
  EXPECT_TRUE(tier->Exists(Key(5))) << "the read forgot the key that the write put back";
  EXPECT_TRUE(ReadsBack(*tier, 5));
}

}  // namespace
}  // namespace mori::umbp
