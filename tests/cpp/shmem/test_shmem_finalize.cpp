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

// ShmemFinalize between two processes on two GPUs of one node. Each rank's mappings of the peer's
// heap must be closed, or the finalized heaps stay resident, and allocations that are still live
// must be released without leaving a HIP error behind (ROCm/mori#1169).
//
// Needs two GPUs; not a ctest.
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "mori/shmem/shmem_api.hpp"

using namespace mori::shmem;

namespace {

constexpr int kRanks = 2;
constexpr int kCycles = 3;
constexpr long long kHeapBytes = 1LL << 30;

// Returns once every rank has arrived, or ends the rank after a minute.
void Arrive(std::atomic<int>& count) {
  count.fetch_add(1);
  for (int ms = 0; count.load() < kRanks; ++ms) {
    if (ms > 60000) _exit(2);
    usleep(1000);
  }
}

long long FreeVram() {
  size_t free = 0, total = 0;
  if (hipMemGetInfo(&free, &total) != hipSuccess) _exit(3);
  return static_cast<long long>(free);
}

int RunRank(int rank, std::vector<mori_shmem_uniqueid_t>& uids, std::atomic<int>* arrived) {
  if (hipSetDevice(rank) != hipSuccess) return 4;
  void* warmup = nullptr;
  if (hipMalloc(&warmup, 4096) != hipSuccess || hipFree(warmup) != hipSuccess) return 4;

  int failures = 0;
  for (int cycle = 0; cycle < kCycles; ++cycle) {
    // Cycle 0 frees everything first, the others finalize with allocations live.
    const bool freeFirst = cycle == 0;

    Arrive(arrived[2 * cycle]);
    const long long before = FreeVram();

    mori_shmem_init_attr_t attr{};
    ShmemSetAttrUniqueIdArgs(rank, kRanks, &uids[cycle], &attr);
    if (ShmemInitAttr(MORI_SHMEM_INIT_WITH_UNIQUEID, &attr) != 0) return 5;
    std::vector<void*> ptrs;
    for (int i = 0; i < 4; ++i) {
      ptrs.push_back(ShmemMalloc(16 << 10));
      if (ptrs.back() == nullptr) return 6;
    }
    if (freeFirst) {
      for (void* ptr : ptrs) ShmemFree(ptr);
    }
    (void)hipGetLastError();
    ShmemFinalize();
    const hipError_t lastError = hipGetLastError();

    Arrive(arrived[2 * cycle + 1]);
    const long long held = before - FreeVram();
    std::printf("rank %d cycle %d (%s): finalize left %s, %lld MiB still held\n", rank, cycle,
                freeFirst ? "all freed" : "4 live", hipGetErrorName(lastError), held >> 20);
    std::fflush(stdout);
    if (lastError != hipSuccess || held > kHeapBytes / 2) ++failures;
  }
  return failures == 0 ? 0 : 1;
}

void RunTwoRanks(const char* mode) {
  setenv("MORI_SHMEM_MODE", mode, 1);
  setenv("MORI_SHMEM_HEAP_SIZE", "1G", 1);
  setenv("MORI_SOCKET_IFNAME", "lo", 0);

  // Sockets only: HIP must not be initialized before the fork.
  std::vector<mori_shmem_uniqueid_t> uids(kCycles);
  for (auto& uid : uids) ASSERT_EQ(ShmemGetUniqueId(&uid), 0);

  void* shared = mmap(nullptr, sizeof(std::atomic<int>) * 2 * kCycles, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(shared, MAP_FAILED);
  auto* arrived = static_cast<std::atomic<int>*>(shared);

  std::fflush(stdout);
  pid_t pids[kRanks];
  for (int rank = 0; rank < kRanks; ++rank) {
    pids[rank] = fork();
    ASSERT_GE(pids[rank], 0);
    if (pids[rank] == 0) _exit(RunRank(rank, uids, arrived));
  }
  for (int rank = 0; rank < kRanks; ++rank) {
    int status = 0;
    ASSERT_EQ(waitpid(pids[rank], &status, 0), pids[rank]);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0)
        << "rank " << rank << " wait status " << status;
  }
  munmap(shared, sizeof(std::atomic<int>) * 2 * kCycles);
}

TEST(ShmemFinalize, StaticHeapReleasesPeerMappings) { RunTwoRanks("static_heap"); }

TEST(ShmemFinalize, VmmHeapReleasesLiveAllocations) { RunTwoRanks("vmm_heap"); }

}  // namespace
