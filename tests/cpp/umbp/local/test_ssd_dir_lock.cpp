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
// One store per SSD directory: the file SSD tier locks its directory
// (umbp_ssd.lock) for its whole life.  A caller that discards what a previous
// process left gets the segment files unlinked without a scan.
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "umbp/local/tiers/ssd_backend_factory.h"
#include "umbp/local/tiers/ssd_tier.h"

namespace mori::umbp {
namespace {

namespace fs = std::filesystem;

constexpr size_t kMiB = 1024 * 1024;
// A 60 KiB value plus its 4 KiB prefix is a 64 KiB record, so a 1 MiB segment
// holds 16 records.
constexpr size_t kValue = 60 * 1024;
constexpr int kPerSegment = 16;

std::string Key(int i) { return "k" + std::to_string(i); }

std::vector<char> ValueFor(int i) {
  std::vector<char> v(kValue);
  for (size_t b = 0; b < v.size(); ++b) v[b] = static_cast<char>((i * 131 + b * 7) & 0xff);
  return v;
}

class SsdDirLockTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() /
           ("umbp_ssd_dir_lock_" + std::to_string(getpid()) + "_" +
            ::testing::UnitTest::GetInstance()->current_test_info()->name());
    fs::remove_all(dir_);
    fs::create_directories(dir_);
  }
  void TearDown() override {
    std::error_code ec;
    fs::remove_all(dir_, ec);
  }

  UMBPSsdConfig Config(size_t capacity) const {
    UMBPSsdConfig cfg;
    cfg.enabled = true;
    cfg.storage_dir = dir_.string();
    cfg.capacity_bytes = capacity;
    cfg.segment_size_bytes = 1 * kMiB;
    cfg.direct_io = false;
    cfg.io.backend = UMBPIoBackend::Posix;
    cfg.durability.mode = UMBPDurabilityMode::Relaxed;
    return cfg;
  }

  std::unique_ptr<SSDTier> MakeTier() const {
    return std::make_unique<SSDTier>(dir_.string(), 8 * kMiB, Config(8 * kMiB));
  }

  static bool Write(TierBackend& tier, int i) {
    const auto v = ValueFor(i);
    return tier.Write(Key(i), v.data(), v.size());
  }
  static size_t SegmentFiles(const fs::path& dir) {
    size_t n = 0;
    for (const auto& e : fs::directory_iterator(dir)) {
      if (e.path().filename().string().rfind("segment_", 0) == 0) ++n;
    }
    return n;
  }
  static bool ReadsBack(TierBackend& tier, int i) {
    std::vector<char> buf(kValue);
    return tier.ReadIntoPtr(Key(i), reinterpret_cast<uintptr_t>(buf.data()), buf.size()) &&
           buf == ValueFor(i);
  }

  fs::path dir_;
};

// A second tier on a directory that a live tier holds fails to construct,
// after the lock wait.  The first tier is unaffected.
TEST_F(SsdDirLockTest, ASecondTierOnTheSameDirectoryIsRefused) {
  // A short wait keeps the test fast.  The default wait is 10 s.
  SSDTier::SetDirLockWaitForTest(std::chrono::seconds(1));
  struct Restore {
    ~Restore() { SSDTier::SetDirLockWaitForTest(std::chrono::seconds(10)); }
  } restore;
  auto tier = MakeTier();
  ASSERT_TRUE(Write(*tier, 1));
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_THROW(MakeTier(), std::runtime_error);
  EXPECT_GE(std::chrono::steady_clock::now() - t0, std::chrono::milliseconds(900))
      << "no lock wait";
  EXPECT_TRUE(ReadsBack(*tier, 1));
  tier.reset();
  EXPECT_NO_THROW(MakeTier()) << "the lock outlived its tier";
}

// A restart right after a stop: the new tier waits for the old one to close.
TEST_F(SsdDirLockTest, ANewTierWaitsForTheOldOneToClose) {
  auto old_tier = MakeTier();
  std::thread closer([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    old_tier.reset();
  });
  std::unique_ptr<SSDTier> new_tier;
  EXPECT_NO_THROW(new_tier = MakeTier());
  closer.join();
  ASSERT_NE(new_tier, nullptr);
  EXPECT_TRUE(Write(*new_tier, 2));
}

// A child that fork() makes does not hold the directory lock.  A new tier on
// the directory does not wait for a child that outlives the old tier.
TEST_F(SsdDirLockTest, AForkedChildDoesNotHoldTheDirectoryLock) {
  auto tier = MakeTier();
  int pipe_fds[2];
  ASSERT_EQ(pipe(pipe_fds), 0);
  const pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    close(pipe_fds[1]);
    char c = 0;
    const ssize_t n = read(pipe_fds[0], &c, 1);  // returns when the parent closes its end
    _exit(n < 0 ? 1 : 0);
  }
  close(pipe_fds[0]);
  tier.reset();
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_NO_THROW(MakeTier()) << "the child holds the directory lock";
  EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(5));
  close(pipe_fds[1]);
  int status = 0;
  waitpid(pid, &status, 0);
}

// discard_existing unlinks what a previous process left without loading it,
// and keeps files that are not segments.  Without it, the tier still scans and
// keeps the keys.
TEST_F(SsdDirLockTest, DiscardExistingUnlinksSegmentsWithoutAScan) {
  {
    auto tier = MakeTier();
    for (int i = 0; i < 3 * kPerSegment; ++i) ASSERT_TRUE(Write(*tier, i));
  }
  ASSERT_GE(SegmentFiles(dir_), 3u);
  {
    std::ofstream(dir_ / "not_a_segment.txt") << "keep";
  }

  {
    auto kept = MakeTier();
    EXPECT_TRUE(ReadsBack(*kept, 0)) << "the default must still scan";
  }

  SSDTier fresh(dir_.string(), 8 * kMiB, Config(8 * kMiB), /*discard_existing=*/true);
  EXPECT_FALSE(fresh.Exists(Key(0)));
  EXPECT_FALSE(fresh.Exists(Key(3 * kPerSegment - 1)));
  EXPECT_EQ(fresh.SpaceStats().live_bytes, 0u);
  EXPECT_EQ(SegmentFiles(dir_), 1u) << "only the new active segment";
  EXPECT_TRUE(fs::exists(dir_ / "not_a_segment.txt"));
  EXPECT_TRUE(Write(fresh, 7));
  EXPECT_TRUE(ReadsBack(fresh, 7));
}

// The factory passes discard_existing to every drive of a sharded tier.
TEST_F(SsdDirLockTest, FactoryDiscardsOnEveryDrive) {
  const fs::path a = dir_ / "a", b = dir_ / "b";
  UMBPSsdConfig cfg = Config(16 * kMiB);
  cfg.storage_dir = a.string() + "," + b.string();
  {
    auto backend = MakeFileSsdBackend(cfg);
    for (int i = 0; i < 32; ++i) ASSERT_TRUE(Write(*backend, i));
  }
  ASSERT_GE(SegmentFiles(a), 1u);
  ASSERT_GE(SegmentFiles(b), 1u);

  auto backend = MakeFileSsdBackend(cfg, /*discard_existing=*/true);
  for (int i = 0; i < 32; ++i) EXPECT_FALSE(backend->Exists(Key(i))) << Key(i);
  EXPECT_EQ(backend->Capacity().first, 0u);
}

}  // namespace
}  // namespace mori::umbp
