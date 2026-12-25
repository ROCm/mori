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
#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "umbp/distributed/peer/ssd/peer_ssd_manager.h"
#include "umbp/local/tiers/ssd_tier.h"

namespace mori::umbp {
namespace {

namespace fs = std::filesystem;

// Unique temp dir per fixture instance; backend uses Posix I/O to avoid
// io_uring availability differences inside the build container.
class PeerSsdManagerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static std::atomic<uint64_t> counter{0};
    dir_ = fs::temp_directory_path() / ("umbp_ssd_test_" + std::to_string(::getpid()) + "_" +
                                        std::to_string(counter.fetch_add(1)));
    fs::remove_all(dir_);
  }

  void TearDown() override {
    std::error_code ec;
    fs::remove_all(dir_, ec);
  }

  PeerSsdConfig MakeConfig(size_t capacity = 64ULL * 1024 * 1024) const {
    PeerSsdConfig cfg;
    cfg.enabled = true;
    cfg.ssd.enabled = true;
    cfg.ssd.storage_dir = dir_.string();
    cfg.ssd.capacity_bytes = capacity;
    cfg.ssd.io.backend = UMBPIoBackend::Posix;  // avoid io_uring container flakiness
    return cfg;
  }

  static bool Put(PeerSsdManager& mgr, const std::string& key, const std::string& value) {
    return mgr.WriteBatch({key}, {value.data()}, {value.size()})[0];
  }

  fs::path dir_;
};

TEST_F(PeerSsdManagerTest, WriteRecordsOwnershipAndQueuesAddEvent) {
  PeerSsdManager mgr(MakeConfig());
  const std::string key = "key-1";
  const std::string value = "hello-ssd-payload";

  ASSERT_TRUE(Put(mgr, key, value));
  EXPECT_TRUE(mgr.Exists(key));

  auto events = mgr.DrainPendingEvents();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].kind, KvEvent::Kind::ADD);
  EXPECT_EQ(events[0].key, key);
  EXPECT_EQ(events[0].tier, TierType::SSD);
  EXPECT_EQ(events[0].size, value.size());

  // Drain is destructive.
  EXPECT_TRUE(mgr.DrainPendingEvents().empty());

  auto snap = mgr.SnapshotOwnedKeys();
  ASSERT_EQ(snap.size(), 1u);
  EXPECT_EQ(snap[0].key, key);
  EXPECT_EQ(snap[0].tier, TierType::SSD);
  EXPECT_EQ(snap[0].size, value.size());
}

TEST_F(PeerSsdManagerTest, CapacityReportsTotalAndGrowsWithWrites) {
  const size_t cap = 32ULL * 1024 * 1024;
  PeerSsdManager mgr(MakeConfig(cap));

  auto [used_before, total_before] = mgr.Capacity();
  EXPECT_EQ(total_before, cap);

  std::string value(4096, 'x');
  ASSERT_TRUE(Put(mgr, "big", value));

  auto [used_after, total_after] = mgr.Capacity();
  EXPECT_EQ(total_after, cap);
  EXPECT_GE(used_after, used_before);
}

TEST_F(PeerSsdManagerTest, EvictRemovesOwnershipAndQueuesRemoveEvent) {
  PeerSsdManager mgr(MakeConfig());
  const std::string key = "key-evict";
  const std::string value = "payload";
  ASSERT_TRUE(Put(mgr, key, value));
  mgr.DrainPendingEvents();  // discard the ADD

  EXPECT_TRUE(mgr.Evict(key));
  EXPECT_FALSE(mgr.Exists(key));

  auto events = mgr.DrainPendingEvents();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].kind, KvEvent::Kind::REMOVE);
  EXPECT_EQ(events[0].key, key);
  EXPECT_EQ(events[0].tier, TierType::SSD);

  // Evicting an unknown key is a no-op (no event, returns false).
  EXPECT_FALSE(mgr.Evict("never-written"));
  EXPECT_TRUE(mgr.DrainPendingEvents().empty());
}

TEST_F(PeerSsdManagerTest, PrepareReadReturnsBytesForOwnedKey) {
  PeerSsdManager mgr(MakeConfig());
  const std::string key = "key-read";
  const std::string value = "hello-ssd-read-path";
  ASSERT_TRUE(Put(mgr, key, value));

  std::vector<char> staging(value.size());
  auto out = mgr.PrepareRead(key, staging.data(), staging.size());
  EXPECT_EQ(out.status, SsdReadStatus::kOk);
  EXPECT_EQ(out.size, value.size());
  EXPECT_EQ(std::string(staging.data(), out.size), value);
}

TEST_F(PeerSsdManagerTest, PrepareReadUnknownKeyIsNotFound) {
  PeerSsdManager mgr(MakeConfig());
  std::vector<char> staging(64);
  auto out = mgr.PrepareRead("never-written", staging.data(), staging.size());
  EXPECT_EQ(out.status, SsdReadStatus::kNotFound);
}

TEST_F(PeerSsdManagerTest, PrepareReadRejectsOverCapBeforeIo) {
  PeerSsdManager mgr(MakeConfig());
  const std::string key = "key-big";
  const std::string value(4096, 'z');
  ASSERT_TRUE(Put(mgr, key, value));

  // Capacity smaller than the actual size must be rejected as kSizeTooLarge
  // (and the reported size is the real size) without reading into the buffer.
  std::vector<char> staging(value.size() / 2);
  auto out = mgr.PrepareRead(key, staging.data(), staging.size());
  EXPECT_EQ(out.status, SsdReadStatus::kSizeTooLarge);
  EXPECT_EQ(out.size, value.size());
}

// A read that finds a corrupt record: the tier drops the key, so the manager
// forgets it and tells the master.  The other keys stay.
TEST_F(PeerSsdManagerTest, ACorruptReadDropsTheKeyAndQueuesARemove) {
  auto cfg = MakeConfig();
  cfg.ssd.direct_io = false;  // the 1-byte pread and pwrite below need a buffered fd
  auto tier = std::make_unique<SSDTier>(dir_.string(), cfg.ssd.capacity_bytes, cfg.ssd);
  SSDTier* raw = tier.get();
  PeerSsdManager mgr(std::move(tier));
  const std::string a(4096, 'a'), b(4096, 'b');
  ASSERT_TRUE(Put(mgr, "a", a));
  ASSERT_TRUE(Put(mgr, "b", b));
  mgr.DrainPendingEvents();

  const auto loc = raw->LocateRecord("a");
  ASSERT_TRUE(loc.has_value());
  char byte = 0;
  ASSERT_EQ(pread(loc->fd, &byte, 1, loc->value_offset + 100), 1);
  byte = static_cast<char>(byte ^ 0x5a);
  ASSERT_EQ(pwrite(loc->fd, &byte, 1, loc->value_offset + 100), 1);

  std::vector<char> staging(a.size());
  EXPECT_EQ(mgr.PrepareRead("a", staging.data(), staging.size()).status, SsdReadStatus::kError);
  EXPECT_FALSE(mgr.Exists("a"));
  EXPECT_EQ(mgr.ReadDropped(), 1u);
  const auto events = mgr.DrainPendingEvents();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].kind, KvEvent::Kind::REMOVE);
  EXPECT_EQ(events[0].key, "a");
  EXPECT_EQ(mgr.PrepareRead("b", staging.data(), staging.size()).status, SsdReadStatus::kOk);
}

// In-memory tier that drops keys as SSDTier does after a failed CRC check.
// HoldEvicts stops each Evict in the tier until ReleaseEvicts.
class DroppingTier : public TierBackend {
 public:
  DroppingTier() : TierBackend(StorageTier::LOCAL_SSD) {}

  bool Write(const std::string& key, const void* /*data*/, size_t size) override {
    std::lock_guard<std::mutex> lock(mu_);
    sizes_[key] = size;
    return true;
  }
  bool ReadIntoPtr(const std::string& key, uintptr_t /*dst*/, size_t /*size*/) override {
    std::lock_guard<std::mutex> lock(mu_);
    return sizes_.count(key) != 0;
  }
  bool Exists(const std::string& key) const override {
    std::lock_guard<std::mutex> lock(mu_);
    return sizes_.count(key) != 0;
  }
  bool Evict(const std::string& key) override {
    std::unique_lock<std::mutex> lock(mu_);
    ++evicts_entered_;
    cv_.notify_all();
    cv_.wait(lock, [this] { return !hold_evicts_; });
    return sizes_.erase(key) != 0;
  }
  std::pair<size_t, size_t> Capacity() const override { return {0, size_t{1} << 30}; }
  void Clear() override {
    std::lock_guard<std::mutex> lock(mu_);
    sizes_.clear();
  }
  bool DropsCorruptKeys() const override { return true; }

  void Drop(const std::string& key) {
    std::lock_guard<std::mutex> lock(mu_);
    sizes_.erase(key);
  }
  void HoldEvicts() {
    std::lock_guard<std::mutex> lock(mu_);
    hold_evicts_ = true;
  }
  void ReleaseEvicts() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      hold_evicts_ = false;
    }
    cv_.notify_all();
  }
  void WaitEvictsEntered(int n) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return evicts_entered_ >= n; });
  }

 private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_map<std::string, uint64_t> sizes_;
  bool hold_evicts_ = false;
  int evicts_entered_ = 0;
};

// A read drops K while the evictor holds K in evicting_, so ForgetDropped
// skips it.  The delete of the evictor then fails.  K must still leave owned_
// with a REMOVE: else the master sends readers to bytes that are gone.
TEST(PeerSsdManagerDrop, AnEvictThatRacesADropForgetsTheKey) {
  auto tier = std::make_unique<DroppingTier>();
  DroppingTier* raw = tier.get();
  PeerSsdManager mgr(std::move(tier));
  const std::string value = "payload";
  ASSERT_TRUE(mgr.WriteBatch({"k"}, {value.data()}, {value.size()})[0]);
  mgr.DrainPendingEvents();

  raw->HoldEvicts();
  std::thread evictor([&] { mgr.Evict("k"); });
  raw->WaitEvictsEntered(1);  // "k" is in evicting_ now
  raw->Drop("k");             // the tier drops "k", as after a failed CRC check
  mgr.ForgetDropped({"k"});   // skips "k": it is in evicting_
  raw->ReleaseEvicts();
  evictor.join();

  EXPECT_FALSE(mgr.Exists("k"));
  const auto events = mgr.DrainPendingEvents();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].kind, KvEvent::Kind::REMOVE);
  EXPECT_EQ(events[0].key, "k");
  EXPECT_EQ(mgr.EvictionBackendFailures(), 0u);
}

}  // namespace
}  // namespace mori::umbp
