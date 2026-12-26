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
#include <fcntl.h>
#include <gtest/gtest.h>
#include <pthread.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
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
  std::string error;
  try {
    MakeTier();
  } catch (const std::runtime_error& e) {
    error = e.what();
  }
  EXPECT_GE(std::chrono::steady_clock::now() - t0, std::chrono::milliseconds(900))
      << "no lock wait";
  // The error tells what to do.
  EXPECT_NE(error.find("its own ssd.storage_dir"), std::string::npos) << error;
  EXPECT_NE(error.find("one for each TP rank"), std::string::npos) << error;
  EXPECT_TRUE(ReadsBack(*tier, 1));
  tier.reset();
  EXPECT_NO_THROW(MakeTier()) << "the lock outlived its tier";
}

// Each layout removes the files of the other layout at startup.  The lock comes
// first, so a tier of the other layout cannot remove the files of a live tier.
TEST_F(SsdDirLockTest, ATierOfTheOtherLayoutKeepsTheFilesOfALiveTier) {
  SSDTier::SetDirLockWaitForTest(std::chrono::milliseconds(50));
  struct Restore {
    ~Restore() { SSDTier::SetDirLockWaitForTest(std::chrono::seconds(10)); }
  } restore;
  auto offset = Config(8 * kMiB);
  offset.layout_mode = UMBPSsdLayoutMode::OffsetAllocator;
  const auto data_file = dir_ / "offset_allocator.dat";

  auto tier = MakeTier();
  ASSERT_TRUE(Write(*tier, 1));
  EXPECT_THROW(SSDTier(dir_.string(), 8 * kMiB, offset), std::runtime_error);
  EXPECT_EQ(SegmentFiles(dir_), 1u);
  EXPECT_FALSE(fs::exists(data_file));
  tier.reset();

  tier = std::make_unique<SSDTier>(dir_.string(), 8 * kMiB, offset);
  ASSERT_TRUE(Write(*tier, 2));
  EXPECT_THROW(MakeTier(), std::runtime_error);
  EXPECT_TRUE(fs::exists(data_file));
  EXPECT_TRUE(ReadsBack(*tier, 2));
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

// The hook below runs in a fork() by another thread at the last moment of the
// close of a tier: right after the tier releases the registry lock of the fork
// handler.  The child waits until the parent closes the write end of the pipe.
int fork_pipe[2] = {-1, -1};
pid_t forked_child = -1;
void ForkAChildThatWaits() {
  forked_child = fork();
  if (forked_child == 0) {
    close(fork_pipe[1]);
    char c = 0;
    const ssize_t n = read(fork_pipe[0], &c, 1);
    _exit(n < 0 ? 1 : 0);
  }
}

// A fork() while a tier closes does not give the child the directory lock.  A
// new tier on the directory does not wait for that child.
TEST_F(SsdDirLockTest, AForkDuringTheCloseOfATierDoesNotKeepTheLock) {
  SSDTier::SetDirLockWaitForTest(std::chrono::milliseconds(500));
  struct Restore {
    ~Restore() {
      SSDTier::SetDirLockReleaseHookForTest(nullptr);
      SSDTier::SetDirLockWaitForTest(std::chrono::seconds(10));
    }
  } restore;
  ASSERT_EQ(pipe(fork_pipe), 0);
  auto tier = MakeTier();
  SSDTier::SetDirLockReleaseHookForTest(&ForkAChildThatWaits);
  tier.reset();
  SSDTier::SetDirLockReleaseHookForTest(nullptr);
  ASSERT_GT(forked_child, 0);
  EXPECT_NO_THROW(MakeTier()) << "the child holds the directory lock";
  close(fork_pipe[1]);
  close(fork_pipe[0]);
  int status = 0;
  waitpid(forked_child, &status, 0);
}

// A slow fork handler, as another library can register.  It holds the fork
// until the main thread has made its first tier, at most 5 s.
std::atomic<bool> slow_prepare_started{false};
std::atomic<bool> first_tier_made{false};
void SlowPrepare() {
  slow_prepare_started = true;
  for (int i = 0; i < 500 && !first_tier_made; ++i) usleep(10 * 1000);
}

// The fork handlers of the lock exist before the first tier of a process.  A
// fork() skips a handler that another thread registers while the fork runs
// (glibc 2.36 and later).  If the first tier registered them, a fork by
// another thread at that time would give the child the lock.
TEST_F(SsdDirLockTest, AForkDuringTheFirstTierOfAProcessDoesNotKeepTheLock) {
  // The check needs a process that has made no tier.  The threadsafe style
  // runs the statement in a new process of this test binary.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(([&] {
                pthread_atfork(&SlowPrepare, nullptr, nullptr);
                if (pipe(fork_pipe) != 0) _exit(2);
                pid_t child = -1;
                std::thread forker([&] {
                  child = fork();
                  if (child == 0) {
                    close(fork_pipe[1]);
                    char c = 0;
                    const ssize_t n = read(fork_pipe[0], &c, 1);
                    _exit(n < 0 ? 1 : 0);
                  }
                });
                while (!slow_prepare_started) usleep(1000);
                auto tier = MakeTier();  // the first tier of this process
                first_tier_made = true;
                forker.join();
                tier.reset();
                // A child closes the lock file in its fork handler.  Give it time.
                SSDTier::SetDirLockWaitForTest(std::chrono::seconds(2));
                bool lock_free = true;
                try {
                  MakeTier();
                } catch (const std::runtime_error&) {
                  lock_free = false;  // the child holds the directory lock
                }
                close(fork_pipe[1]);
                waitpid(child, nullptr, 0);
                std::error_code ec;
                fs::remove_all(dir_, ec);
                _exit(lock_free ? 0 : 1);
              }()),
              ::testing::ExitedWithCode(0), "");
}

int flock_errno = 0;
int FailingFlock(int /*fd*/, int /*operation*/) {
  errno = flock_errno;
  return -1;
}

// On a flock error that tells that the filesystem or its server cannot lock,
// the tier starts without the lock.
TEST_F(SsdDirLockTest, ATierStartsWithoutTheLockWhenTheFilesystemCannotLock) {
  struct Restore {
    ~Restore() { SSDTier::SetDirLockFlockForTest(nullptr); }
  } restore;
  SSDTier::SetDirLockFlockForTest(&FailingFlock);
  for (int err : {ENOLCK, EOPNOTSUPP, ENOSYS, EINVAL}) {
    flock_errno = err;
    std::unique_ptr<SSDTier> tier;
    EXPECT_NO_THROW(tier = MakeTier()) << std::strerror(err);
    if (tier) EXPECT_TRUE(Write(*tier, err)) << std::strerror(err);
  }
}

// Another flock error stops the startup at once, without the lock wait.  The
// error gives the errno number, because strerror() gives only "Unknown error"
// for a kernel-internal value such as 524.
TEST_F(SsdDirLockTest, AnUnexpectedLockErrorStopsTheStartupAtOnce) {
  SSDTier::SetDirLockWaitForTest(std::chrono::seconds(2));
  struct Restore {
    ~Restore() {
      SSDTier::SetDirLockFlockForTest(nullptr);
      SSDTier::SetDirLockWaitForTest(std::chrono::seconds(10));
    }
  } restore;
  SSDTier::SetDirLockFlockForTest(&FailingFlock);
  for (int err : {EIO, ETIMEDOUT, ESTALE, EBADF, ENOMEM, 524}) {
    flock_errno = err;
    const auto t0 = std::chrono::steady_clock::now();
    std::string error;
    try {
      MakeTier();
    } catch (const std::runtime_error& e) {
      error = e.what();
    }
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(1)) << err;
    EXPECT_NE(error.find("(errno " + std::to_string(err) + ")"), std::string::npos)
        << err << ": " << error;
  }
}

// SMB reports a lock that another client holds as EACCES.  The tier waits as for
// a held lock, and then fails with an error that names EACCES.
TEST_F(SsdDirLockTest, AnEaccesLockWaitsAndThenFails) {
  SSDTier::SetDirLockWaitForTest(std::chrono::milliseconds(300));
  struct Restore {
    ~Restore() {
      SSDTier::SetDirLockFlockForTest(nullptr);
      SSDTier::SetDirLockWaitForTest(std::chrono::seconds(10));
    }
  } restore;
  SSDTier::SetDirLockFlockForTest(&FailingFlock);
  flock_errno = EACCES;
  const auto t0 = std::chrono::steady_clock::now();
  std::string error;
  try {
    MakeTier();
  } catch (const std::runtime_error& e) {
    error = e.what();
  }
  EXPECT_GE(std::chrono::steady_clock::now() - t0, std::chrono::milliseconds(250))
      << "no lock wait";
  EXPECT_NE(error.find("failed with EACCES"), std::string::npos) << error;
  EXPECT_NE(error.find("SMB reports a held lock as EACCES"), std::string::npos) << error;
}

// Another thread forks children that outlive the tiers, while this thread
// makes and closes tiers.  No child keeps the directory lock.
TEST_F(SsdDirLockTest, ForksWhileTiersOpenAndCloseLeaveTheLockFree) {
  SSDTier::SetDirLockWaitForTest(std::chrono::milliseconds(300));
  struct Restore {
    ~Restore() { SSDTier::SetDirLockWaitForTest(std::chrono::seconds(10)); }
  } restore;
  const std::string lock_file = (dir_ / "umbp_ssd.lock").string();
  for (int round = 0; round < 10; ++round) {
    std::atomic<bool> stop{false};
    std::vector<pid_t> children;
    std::thread forker([&] {
      while (!stop && children.size() < 20) {
        const pid_t pid = fork();
        if (pid == 0) {
          pause();
          _exit(0);
        }
        if (pid > 0) children.push_back(pid);
      }
    });
    for (int i = 0; i < 20; ++i) {
      try {
        MakeTier();
      } catch (const std::runtime_error&) {
        break;  // a child holds the lock
      }
    }
    stop = true;
    forker.join();
    // A new child closes the lock file in its fork handler.  Give it time.
    const int fd = open(lock_file.c_str(), O_RDWR | O_CLOEXEC);
    bool lock_free = false;
    for (int w = 0; w < 500 && !lock_free; ++w) {
      lock_free = fd >= 0 && ::flock(fd, LOCK_EX | LOCK_NB) == 0;
      if (!lock_free) usleep(10 * 1000);
    }
    if (fd >= 0) close(fd);
    for (const pid_t pid : children) {
      kill(pid, SIGKILL);
      waitpid(pid, nullptr, 0);
    }
    ASSERT_TRUE(lock_free) << "round " << round << ": a child keeps the directory lock";
  }
}

// Fails with EINTR until eintr_until, then locks.
std::chrono::steady_clock::time_point eintr_until;
int InterruptedFlock(int fd, int operation) {
  if (std::chrono::steady_clock::now() < eintr_until) {
    errno = EINTR;
    return -1;
  }
  return ::flock(fd, operation);
}

// An interrupted flock retries until the end of the lock wait, not longer.
TEST_F(SsdDirLockTest, AnInterruptedLockStopsAtTheEndOfTheWait) {
  SSDTier::SetDirLockWaitForTest(std::chrono::milliseconds(200));
  struct Restore {
    ~Restore() {
      SSDTier::SetDirLockFlockForTest(nullptr);
      SSDTier::SetDirLockWaitForTest(std::chrono::seconds(10));
    }
  } restore;
  const auto t0 = std::chrono::steady_clock::now();
  eintr_until = t0 + std::chrono::seconds(2);
  SSDTier::SetDirLockFlockForTest(&InterruptedFlock);
  std::string error;
  try {
    MakeTier();
  } catch (const std::runtime_error& e) {
    error = e.what();
  }
  // No store holds the lock, so the error does not say that one does.
  EXPECT_NE(error.find("was interrupted (EINTR)"), std::string::npos) << error;
  EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::milliseconds(1500));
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

// A tier with discard_existing takes the lock before it deletes a file.  On a
// directory that a live tier holds, it fails and keeps the segment files of
// that tier.
TEST_F(SsdDirLockTest, ADiscardOnAHeldDirectoryDeletesNothing) {
  SSDTier::SetDirLockWaitForTest(std::chrono::milliseconds(200));
  struct Restore {
    ~Restore() { SSDTier::SetDirLockWaitForTest(std::chrono::seconds(10)); }
  } restore;
  auto live = MakeTier();
  for (int i = 0; i < 3 * kPerSegment; ++i) ASSERT_TRUE(Write(*live, i));
  const size_t files = SegmentFiles(dir_);
  ASSERT_GE(files, 3u);
  EXPECT_THROW(std::make_unique<SSDTier>(dir_.string(), 8 * kMiB, Config(8 * kMiB),
                                         /*discard_existing=*/true),
               std::runtime_error);
  EXPECT_EQ(SegmentFiles(dir_), files) << "the refused tier deleted segment files";
  EXPECT_TRUE(ReadsBack(*live, 0));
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

// One directory named twice in ssd.storage_dir fails at once, with an error
// that names the directory.  It does not wait for its own lock.
TEST_F(SsdDirLockTest, ADirectoryNamedTwiceIsRefused) {
  SSDTier::SetDirLockWaitForTest(std::chrono::milliseconds(200));
  struct Restore {
    ~Restore() { SSDTier::SetDirLockWaitForTest(std::chrono::seconds(10)); }
  } restore;
  const fs::path a = dir_ / "a";
  fs::create_directories(a);
  fs::create_symlink(a, dir_ / "link");
  for (const std::string& twice : {a.string(), a.string() + "/", (dir_ / "link").string()}) {
    UMBPSsdConfig cfg = Config(16 * kMiB);
    cfg.storage_dir = a.string() + "," + twice;
    std::string error;
    try {
      MakeFileSsdBackend(cfg);
    } catch (const std::runtime_error& e) {
      error = e.what();
    }
    EXPECT_NE(error.find("names one directory twice"), std::string::npos) << twice << ": " << error;
  }
}

}  // namespace
}  // namespace mori::umbp
