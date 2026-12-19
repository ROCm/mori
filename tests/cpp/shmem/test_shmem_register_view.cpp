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

// ShmemSymmetricRegister of a pointer inside an allocation, between two processes on two GPUs of
// one node. What a peer writes through the symmetric object has to land at that pointer, not at the
// base of the allocation, and deregistering the view must leave other mappings of the allocation
// alone.
//
// Needs two GPUs; not a ctest.
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "mori/shmem/shmem_api.hpp"

using namespace mori::shmem;
using mori::application::SymmMemObjPtr;

namespace {

constexpr int kRanks = 2;
constexpr size_t kUserBytes = 1ULL << 30;
constexpr size_t kHeapAllocBytes = 4ULL << 20;
constexpr size_t kCheckedBytes = 4ULL << 20;
constexpr size_t kViewBytes = 4096;
// The ranks register at different offsets, so each needs the other's.
constexpr size_t kViewOffset[kRanks] = {64 << 10, 1 << 20};

#define CHECK_HIP(call)                                                     \
  do {                                                                      \
    hipError_t err_ = (call);                                               \
    if (err_ != hipSuccess) {                                               \
      std::printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorName(err_)); \
      std::fflush(stdout);                                                  \
      _exit(3);                                                             \
    }                                                                       \
  } while (0)

// Returns once every rank has arrived, or ends the rank after a minute.
void Arrive(std::atomic<int>* bar) {
  static int next = 0;
  std::atomic<int>& count = bar[next++];
  count.fetch_add(1);
  for (int ms = 0; count.load() < kRanks; ++ms) {
    if (ms > 60000) _exit(2);
    usleep(1000);
  }
}

long long FreeVram() {
  size_t free = 0, total = 0;
  CHECK_HIP(hipMemGetInfo(&free, &total));
  return static_cast<long long>(free);
}

// Writes `tag` over the peer's view through `peerPtr`, then checks that the peer's write to this
// rank's view landed there and nowhere else in the first `bytes` of `base`. Returns 1 if not.
int Exchange(int rank, const char* what, char* base, size_t bytes, uintptr_t peerPtr,
             std::atomic<int>* bar) {
  const int peer = 1 - rank;
  CHECK_HIP(hipMemset(base, 0, bytes));
  CHECK_HIP(hipDeviceSynchronize());
  Arrive(bar);
  std::vector<uint32_t> out(kViewBytes / 4, 0xA0000000u + rank);
  CHECK_HIP(
      hipMemcpy(reinterpret_cast<void*>(peerPtr), out.data(), kViewBytes, hipMemcpyHostToDevice));
  CHECK_HIP(hipDeviceSynchronize());
  Arrive(bar);

  std::vector<uint32_t> got(bytes / 4);
  CHECK_HIP(hipMemcpy(got.data(), base, bytes, hipMemcpyDeviceToHost));
  const size_t first = kViewOffset[rank] / 4, end = first + kViewBytes / 4;
  size_t wrong = 0;
  long long landed = -1;
  for (size_t i = 0; i < got.size(); ++i) {
    const uint32_t want = (i >= first && i < end) ? 0xA0000000u + peer : 0;
    if (got[i] != want) ++wrong;
    if (got[i] != 0 && landed < 0) landed = static_cast<long long>(i * 4);
  }
  std::printf("rank %d %s: peer write expected at offset %zu, found at %lld, %zu wrong words\n",
              rank, what, kViewOffset[rank], landed, wrong);
  std::fflush(stdout);
  Arrive(bar);
  return wrong == 0 ? 0 : 1;
}

int RunRank(int rank, mori_shmem_uniqueid_t& uid, std::atomic<int>* bar) {
  const int peer = 1 - rank;
  CHECK_HIP(hipSetDevice(rank));
  mori_shmem_init_attr_t attr{};
  ShmemSetAttrUniqueIdArgs(rank, kRanks, &uid, &attr);
  if (ShmemInitAttr(MORI_SHMEM_INIT_WITH_UNIQUEID, &attr) != 0) return 5;
  int failures = 0;

  // A view inside a buffer the application allocated itself.
  const long long before = FreeVram();
  void* raw = nullptr;
  CHECK_HIP(hipMalloc(&raw, kUserBytes));
  char* user = static_cast<char*>(raw);
  char* view = user + kViewOffset[rank];
  SymmMemObjPtr obj = ShmemSymmetricRegister(view, kViewBytes);
  failures += Exchange(rank, "user buffer", user, kCheckedBytes, obj->p2pPeerPtrs[peer], bar);
  (void)hipGetLastError();
  ShmemSymmetricDeregister(view, kViewBytes);
  const hipError_t userErr = hipGetLastError();
  Arrive(bar);
  CHECK_HIP(hipFree(user));
  CHECK_HIP(hipDeviceSynchronize());
  Arrive(bar);
  const long long held = before - FreeVram();
  std::printf("rank %d user buffer: deregister left %s, %lld MiB still held after hipFree\n", rank,
              hipGetErrorName(userErr), held >> 20);
  if (userErr != hipSuccess || held > static_cast<long long>(kUserBytes / 2)) ++failures;

  // A view inside a symmetric heap allocation, which the peer has mapped already.
  char* sym = static_cast<char*>(ShmemMalloc(kHeapAllocBytes));
  if (sym == nullptr) return 6;
  SymmMemObjPtr symObj = ShmemQueryMemObjPtr(sym);
  view = sym + kViewOffset[rank];
  obj = ShmemSymmetricRegister(view, kViewBytes);
  failures += Exchange(rank, "heap allocation", sym, kHeapAllocBytes, obj->p2pPeerPtrs[peer], bar);
  (void)hipGetLastError();
  ShmemSymmetricDeregister(view, kViewBytes);
  const hipError_t heapErr = hipGetLastError();
  std::printf("rank %d heap allocation: deregister left %s\n", rank, hipGetErrorName(heapErr));
  if (heapErr != hipSuccess) ++failures;
  // The heap's own mapping of the peer is still usable.
  failures += Exchange(rank, "heap after deregister", sym, kHeapAllocBytes,
                       symObj->p2pPeerPtrs[peer] + kViewOffset[peer], bar);

  std::fflush(stdout);
  Arrive(bar);
  ShmemFinalize();
  return failures == 0 ? 0 : 1;
}

// Counted in a child, because HIP must not be initialized before the ranks fork.
int VisibleGpus() {
  const pid_t pid = fork();
  if (pid == 0) {
    int count = 0;
    _exit(hipGetDeviceCount(&count) == hipSuccess ? count : 0);
  }
  int status = 0;
  if (pid < 0 || waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) return 0;
  return WEXITSTATUS(status);
}

TEST(ShmemSymmetricRegister, ViewInsideAllocation) {
  if (VisibleGpus() < kRanks) GTEST_SKIP() << "needs two GPUs";

  setenv("MORI_SHMEM_MODE", "static_heap", 1);
  setenv("MORI_SHMEM_HEAP_SIZE", "256M", 1);
  setenv("MORI_SOCKET_IFNAME", "lo", 0);

  // Sockets only: HIP must not be initialized before the fork.
  mori_shmem_uniqueid_t uid;
  ASSERT_EQ(ShmemGetUniqueId(&uid), 0);

  constexpr size_t kBarriers = 64;
  void* shared = mmap(nullptr, sizeof(std::atomic<int>) * kBarriers, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(shared, MAP_FAILED);
  auto* bar = static_cast<std::atomic<int>*>(shared);

  std::fflush(stdout);
  pid_t pids[kRanks];
  for (int rank = 0; rank < kRanks; ++rank) {
    pids[rank] = fork();
    ASSERT_GE(pids[rank], 0);
    if (pids[rank] == 0) _exit(RunRank(rank, uid, bar));
  }
  for (int rank = 0; rank < kRanks; ++rank) {
    int status = 0;
    ASSERT_EQ(waitpid(pids[rank], &status, 0), pids[rank]);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0)
        << "rank " << rank << " wait status " << status;
  }
  munmap(shared, sizeof(std::atomic<int>) * kBarriers);
}

}  // namespace
