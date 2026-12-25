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
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "umbp/distributed/peer/ssd/peer_ssd_manager.h"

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

  PeerSsdConfig MakeOffsetConfig() const {
    auto cfg = MakeConfig(3 * 8192);  // Three 4 KiB values plus their record headers.
    cfg.ssd.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
    cfg.ssd.direct_io = false;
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

TEST_F(PeerSsdManagerTest, OffsetReuseBonusDefaultsToLru) {
  const auto cfg = MakeOffsetConfig();
  ASSERT_EQ(cfg.ssd.reuse_bonus_pct, 0u);
  PeerSsdManager mgr(cfg);
  std::string data(4096, 'a');
  ASSERT_TRUE(Put(mgr, "A", data));
  ASSERT_EQ(mgr.PrepareRead("A", data.data(), data.size()).status, SsdReadStatus::kOk);
  ASSERT_TRUE(Put(mgr, "B", data));

  const auto offers = mgr.EvictionCandidates(1);
  ASSERT_EQ(offers.size(), 1u);
  EXPECT_EQ(offers[0].key, "A");
  EXPECT_EQ(offers[0].bytes, 8192u);
}

TEST_F(PeerSsdManagerTest, OffsetReuseBonusProtectsReadsForABoundedNumberOfAccesses) {
  auto cfg = MakeOffsetConfig();
  cfg.ssd.reuse_bonus_pct = 100;
  PeerSsdManager mgr(cfg);
  std::string data(4096, 'a');
  ASSERT_TRUE(Put(mgr, "A", data));
  ASSERT_TRUE(Put(mgr, "B", data));
  ASSERT_TRUE(Put(mgr, "C", data));
  ASSERT_EQ(mgr.PrepareRead("A", data.data(), data.size()).status, SsdReadStatus::kOk);
  ASSERT_EQ(mgr.Touch({"B"}), 1u);
  ASSERT_TRUE(Put(mgr, "C", data));

  // Only A was read. A touch and a duplicate write refresh recency without earning reuse.
  EXPECT_TRUE(mgr.EvictionCandidates(0).empty());
  const auto offers = mgr.EvictionCandidates(3);
  ASSERT_EQ(offers.size(), 3u);
  EXPECT_EQ(offers[0].key, "B");
  EXPECT_EQ(offers[1].key, "C");
  EXPECT_EQ(offers[2].key, "A");
  for (const auto& offer : offers) EXPECT_EQ(offer.bytes, 8192u);

  // With three owned keys the bonus covers B's three-tick lead but not C's four.
  ASSERT_EQ(mgr.Touch({"B", "C"}), 2u);
  const auto limited = mgr.EvictionCandidates(2);
  ASSERT_EQ(limited.size(), 2u);
  EXPECT_EQ(limited[0].key, "B");
  EXPECT_EQ(limited[1].key, "A");
}

TEST_F(PeerSsdManagerTest, SegmentReclaimOrderAndCreditTakePrecedenceOverReuse) {
  auto cfg = MakeConfig();
  cfg.ssd.layout_mode = UMBPSsdLayoutMode::SegmentedLog;
  cfg.ssd.segment_size_bytes = 2 * 8192;
  cfg.ssd.direct_io = false;
  cfg.ssd.reuse_bonus_pct = 500;
  PeerSsdManager mgr(cfg);
  ASSERT_TRUE(mgr.OrdersEviction());
  std::string data(4096, 'a');
  ASSERT_TRUE(Put(mgr, "A", data));
  ASSERT_TRUE(Put(mgr, "B", data));
  ASSERT_TRUE(Put(mgr, "C", data));
  ASSERT_TRUE(mgr.Evict("B"));
  ASSERT_EQ(mgr.PrepareRead("A", data.data(), data.size()).status, SsdReadStatus::kOk);

  // Even after the read, A frees the entire sealed segment. C is still in the active one.
  const auto offers = mgr.EvictionCandidates(1);
  ASSERT_EQ(offers.size(), 1u);
  EXPECT_EQ(offers[0].key, "A");
  EXPECT_EQ(offers[0].bytes, 2u * 8192);
}

}  // namespace
}  // namespace mori::umbp
