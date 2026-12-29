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
// Puts and gets longer than one RDMA message, through the NIC. A work request's length field is
// 32 bits wide and a port takes at most max_msg_sz per message, so shmem has to split them: 4 GiB
// + 64 KiB posted as one request moves 64 KiB and reports success, 1 GiB + 64 KiB is refused.
//
// Needs MPI, two GPUs with 20 GiB free each and an RDMA NIC, so it is not registered with ctest.
// Two PEs on one host are enough: MORI_DISABLE_P2P sends them through the NIC.
//
//   cmake -B build -DBUILD_TESTS=ON -DWITH_MPI=ON
//   cmake --build build --target test_shmem_large_transfer
//   mpirun -np 2 ./build/tests/cpp/test_shmem_large_transfer
//
// MORI_ENABLE_HOST_PROXY=1 runs the cases the CPU host proxy supports.

#include <mpi.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "mori/application/utils/check.hpp"
#include "mori/shmem/shmem.hpp"

using namespace mori::application;
using namespace mori::core;
using namespace mori::shmem;

namespace {

constexpr size_t kKiB = 1ULL << 10;
constexpr size_t kGiB = 1ULL << 30;
constexpr size_t kMaxBytes = 4 * kGiB + 64 * kKiB;
// The second lane's transfer, right after the first lane's
constexpr size_t kShortBytes = 64 * kKiB;
constexpr size_t kBufferBytes = kMaxBytes + kShortBytes;
constexpr uint64_t kUntouched = ~0ULL;
constexpr int kDeadlineSeconds = 60;

enum class Op {
  kPut,
  kPutAddr,
  kGet,
  kGetAddr,
  kSignal,
  kSignalAddr,
  kSignalEach,
  kSignalEachAddr
};

struct Case {
  const char* name;
  Op op;
  size_t bytes;
};

// The 4 GiB cases come first: a refused message can leave the QP unusable for the cases after it.
constexpr Case kCases[] = {
    {"put, 64 KiB", Op::kPut, 64 * kKiB},
    {"put, 4 GiB + 64 KiB", Op::kPut, kMaxBytes},
    {"put by address, 4 GiB + 64 KiB", Op::kPutAddr, kMaxBytes},
    {"get, 4 GiB + 64 KiB", Op::kGet, kMaxBytes},
    {"get by address, 4 GiB + 64 KiB", Op::kGetAddr, kMaxBytes},
    {"put, one signal, 4 GiB + 64 KiB", Op::kSignal, kMaxBytes},
    {"put by address, one signal, 4 GiB + 64 KiB", Op::kSignalAddr, kMaxBytes},
    {"put, a signal per lane, 4 GiB + 64 KiB", Op::kSignalEach, kMaxBytes},
    {"put by address, a signal per lane, 4 GiB + 64 KiB", Op::kSignalEachAddr, kMaxBytes},
    {"put, 1 GiB + 64 KiB", Op::kPut, kGiB + 64 * kKiB},
    {"get, 1 GiB + 64 KiB", Op::kGet, kGiB + 64 * kKiB},
};

bool HasSignal(Op op) { return op >= Op::kSignal; }
// The host proxy has neither gets nor puts by address.
bool ProxySupports(Op op) { return op == Op::kPut || op == Op::kSignal || op == Op::kSignalEach; }
// The host proxy writes the signal's value instead of adding it.
uint64_t ExpectedSignal(Op op, bool proxy) {
  if (!HasSignal(op)) return 0;
  if (proxy) return 1;
  return (op == Op::kSignalEach || op == Op::kSignalEachAddr) ? 2 : 1;
}

__host__ __device__ uint64_t ExpectedWord(size_t index, int sourcePe) {
  return (index * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(sourcePe + 1);
}

__global__ void FillKernel(uint64_t* src, uint64_t* dst, size_t words, int pe) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
       i += stride) {
    src[i] = ExpectedWord(i, pe);
    dst[i] = kUntouched;
  }
}

// Counts the words of dst that are right: [0, sent) holds the peer's pattern and the rest is
// untouched. Counting the right ones means a check that did not run cannot pass.
__global__ void CountRightKernel(const uint64_t* dst, size_t words, size_t sent, int sourcePe,
                                 uint64_t* right) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint64_t count = 0;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
       i += stride) {
    if (dst[i] == (i < sent ? ExpectedWord(i, sourcePe) : kUntouched)) count++;
  }
  __hip_atomic_fetch_add(right, count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__global__ void TransportKernel(int peer, int* transport) {
  *transport = static_cast<int>(GetGlobalGpuStatesPtr()->transportTypes[peer]);
}

// Lane 0 moves `bytes`. With a signal, lane 1 moves the kShortBytes after them in the same call,
// so the two lanes of the warp need different numbers of messages.
__global__ void TransferKernel(Op op, SymmMemObjPtr dstObj, SymmMemObjPtr srcObj,
                               SymmMemObjPtr signalObj, size_t bytes, int peer) {
  const size_t offset = threadIdx.x == 0 ? 0 : bytes;
  const size_t length = threadIdx.x == 0 ? bytes : kShortBytes;
  char* dst = static_cast<char*>(dstObj->localPtr) + offset;
  char* src = static_cast<char*>(srcObj->localPtr) + offset;
  void* signal = signalObj->localPtr;
  constexpr atomicType kAdd = atomicType::AMO_ADD;
  switch (op) {
    case Op::kPut:
      ShmemPutMemNbiThread(dstObj, offset, srcObj, offset, length, peer);
      break;
    case Op::kPutAddr:
      ShmemPutMemNbiThread(dst, src, length, peer);
      break;
    case Op::kGet:
      ShmemGetMemNbiThread(dstObj, offset, srcObj, offset, length, peer);
      break;
    case Op::kGetAddr:
      ShmemGetMemNbiThread(dst, src, length, peer);
      break;
    case Op::kSignal:
      ShmemPutMemNbiSignalThread<true>(dstObj, offset, srcObj, offset, length, signalObj, 0, 1,
                                       kAdd, peer);
      break;
    case Op::kSignalAddr:
      ShmemPutMemNbiSignalThread<true>(dst, src, length, signal, 1, kAdd, peer);
      break;
    case Op::kSignalEach:
      ShmemPutMemNbiSignalThread<false>(dstObj, offset, srcObj, offset, length, signalObj, 0, 1,
                                        kAdd, peer);
      break;
    case Op::kSignalEachAddr:
      ShmemPutMemNbiSignalThread<false>(dst, src, length, signal, 1, kAdd, peer);
      break;
  }
  if (threadIdx.x == 0) ShmemQuietThread(peer);
}

// A kernel waiting for a completion that never comes cannot be cancelled.
bool FinishesInTime() {
  for (int ms = 0; ms < kDeadlineSeconds * 1000; ms += 10) {
    const hipError_t status = hipStreamQuery(nullptr);
    if (status == hipSuccess) return true;
    if (status != hipErrorNotReady) HIP_RUNTIME_CHECK(status);
    usleep(10 * 1000);
  }
  return false;
}

bool RunCase(const Case& c, bool proxy, int myPe, uint64_t* src, uint64_t* dst, uint64_t* signal,
             uint64_t* scratch) {
  constexpr size_t kWords = kBufferBytes / sizeof(uint64_t);
  const int peer = 1 - myPe;
  FillKernel<<<1024, 256>>>(src, dst, kWords, myPe);
  HIP_RUNTIME_CHECK(hipMemset(signal, 0, sizeof(uint64_t)));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  MPI_Barrier(MPI_COMM_WORLD);

  TransferKernel<<<1, HasSignal(c.op) ? 2 : 1>>>(c.op, ShmemQueryMemObjPtr(dst),
                                                 ShmemQueryMemObjPtr(src),
                                                 ShmemQueryMemObjPtr(signal), c.bytes, peer);
  HIP_RUNTIME_CHECK(hipGetLastError());
  int finished = FinishesInTime();
  if (!finished) {
    std::printf("PE %d: %s: FAILED, still running after %d s\n", myPe, c.name, kDeadlineSeconds);
    std::fflush(stdout);
  }
  MPI_Allreduce(MPI_IN_PLACE, &finished, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!finished) MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);

  const size_t sent = c.bytes + (HasSignal(c.op) ? kShortBytes : 0);
  HIP_RUNTIME_CHECK(hipMemset(scratch, 0, sizeof(uint64_t)));
  CountRightKernel<<<1024, 256>>>(dst, kWords, sent / sizeof(uint64_t), peer, scratch);
  HIP_RUNTIME_CHECK(hipGetLastError());
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  uint64_t right = 0;
  HIP_RUNTIME_CHECK(hipMemcpy(&right, scratch, sizeof(right), hipMemcpyDeviceToHost));
  uint64_t signals = 0;
  HIP_RUNTIME_CHECK(hipMemcpy(&signals, signal, sizeof(signals), hipMemcpyDeviceToHost));

  const uint64_t expectedSignal = ExpectedSignal(c.op, proxy);
  const bool ok = right == kWords && signals == expectedSignal;
  std::printf("PE %d: %s: %s", myPe, c.name, ok ? "passed" : "FAILED");
  if (right != kWords) {
    std::printf(", %llu of %llu bytes are wrong",
                static_cast<unsigned long long>((kWords - right) * sizeof(uint64_t)),
                static_cast<unsigned long long>(kBufferBytes));
  }
  if (signals != expectedSignal) {
    std::printf(", signal is %llu, expected %llu", static_cast<unsigned long long>(signals),
                static_cast<unsigned long long>(expectedSignal));
  }
  std::printf("\n");
  std::fflush(stdout);
  return ok;
}

}  // namespace

int main() {
  setenv("MORI_DISABLE_P2P", "1", 1);
  setenv("MORI_SHMEM_MODE", "static_heap", 1);
  setenv("MORI_SHMEM_HEAP_SIZE", "9G", 1);
  MPI_Init(nullptr, nullptr);

  MPI_Comm localComm;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &localComm);
  int localRank = 0;
  MPI_Comm_rank(localComm, &localRank);
  MPI_Comm_free(&localComm);
  int deviceCount = 0;
  HIP_RUNTIME_CHECK(hipGetDeviceCount(&deviceCount));
  if (localRank >= deviceCount) {
    std::fprintf(stderr, "Large transfer test requires one GPU per PE\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  HIP_RUNTIME_CHECK(hipSetDevice(localRank));
  if (ShmemMpiInit(MPI_COMM_WORLD) != 0) {
    std::fprintf(stderr, "ShmemMpiInit failed\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  const int myPe = ShmemMyPe();
  if (ShmemNPes() != 2) {
    if (myPe == 0) std::fprintf(stderr, "Large transfer test requires exactly two PEs\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  auto* src = static_cast<uint64_t*>(ShmemMalloc(kBufferBytes));
  auto* dst = static_cast<uint64_t*>(ShmemMalloc(kBufferBytes));
  auto* signal = static_cast<uint64_t*>(ShmemMalloc(sizeof(uint64_t)));
  uint64_t* scratch = nullptr;
  HIP_RUNTIME_CHECK(hipMalloc(&scratch, sizeof(uint64_t)));
  if (src == nullptr || dst == nullptr || signal == nullptr) {
    std::fprintf(stderr, "PE %d failed to allocate symmetric memory\n", myPe);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  int transport = 0;
  TransportKernel<<<1, 1>>>(1 - myPe, reinterpret_cast<int*>(scratch));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
  HIP_RUNTIME_CHECK(hipMemcpy(&transport, scratch, sizeof(transport), hipMemcpyDeviceToHost));
  const bool proxy = transport == static_cast<int>(TransportType::PROXY);
  if (!proxy && transport != static_cast<int>(TransportType::RDMA)) {
    std::fprintf(stderr, "PE %d does not reach its peer over RDMA (transport %d)\n", myPe,
                 transport);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  int cases = 0;
  int failures = 0;
  for (const Case& c : kCases) {
    if (proxy && !ProxySupports(c.op)) continue;
    cases++;
    failures += RunCase(c, proxy, myPe, src, dst, signal, scratch) ? 0 : 1;
  }
  MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (myPe == 0) {
    std::printf("%s: %d cases, %d failures over both PEs\n", proxy ? "host proxy" : "RDMA", cases,
                failures);
  }

  HIP_RUNTIME_CHECK(hipFree(scratch));
  ShmemFree(signal);
  ShmemFree(dst);
  ShmemFree(src);
  ShmemFinalize();
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
