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
// Stress test for ccoMemAllocEx (CACHED / UNCACHED / DEFAULT), ccoMemIsUncached,
// slot reuse across varied free orders, and peer read-back on both cacheability modes.

#include <cstdint>
#include <cstdio>

#include "cco_test_harness.hpp"

using namespace mori::cco;

namespace {

constexpr size_t kPerRankVmmSize = 256ULL * 1024 * 1024;
constexpr size_t kWindowBytes = 4096;
constexpr int kElems = 64;
constexpr int kRounds = 24;

__global__ void write_pattern_kernel(uint64_t* dst, uint64_t baseVal, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = baseVal + static_cast<uint64_t>(i);
  }
  __threadfence_system();
}

__global__ void read_peer_kernel(const uint64_t* peerSrc, uint64_t* out, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out[i] = peerSrc[i];
  }
}

uint64_t pattern_base(int rank, int round, int slot) {
  return (static_cast<uint64_t>(rank + 1) << 40) ^ (static_cast<uint64_t>(round + 1) << 20) ^
         (static_cast<uint64_t>(slot + 1) << 12);
}

bool verify_peer_rw(ccoComm* comm, void* localPtr, int rank, int nranks, int round, int slot,
                    uint64_t* dOut, uint64_t* hOut) {
  const uint64_t myBase = pattern_base(rank, round, slot);
  write_pattern_kernel<<<1, kElems>>>(static_cast<uint64_t*>(localPtr), myBase, kElems);
  HIP_CHECK(hipDeviceSynchronize());

  if (ccoBarrierAll(comm) != 0) {
    fprintf(stderr, "[rank %d] round %d slot %d: pre-read ccoBarrierAll failed\n", rank, round,
            slot);
    return false;
  }

  const int peer = (rank + 1) % nranks;
  void* peerPtr = ccoGetPeerPtr(comm, localPtr, peer);
  if (peerPtr == nullptr) {
    fprintf(stderr, "[rank %d] round %d slot %d: ccoGetPeerPtr(peer=%d) returned nullptr\n", rank,
            round, slot, peer);
    fflush(stderr);
    _exit(1);
  }

  read_peer_kernel<<<1, kElems>>>(static_cast<const uint64_t*>(peerPtr), dOut, kElems);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(hOut, dOut, kElems * sizeof(uint64_t), hipMemcpyDeviceToHost));

  const uint64_t peerBase = pattern_base(peer, round, slot);
  bool ok = true;
  for (int i = 0; i < kElems; ++i) {
    const uint64_t want = peerBase + static_cast<uint64_t>(i);
    if (hOut[i] != want) {
      fprintf(stderr, "[rank %d] round %d slot %d idx %d: got 0x%llx want 0x%llx\n", rank, round,
              slot, i, static_cast<unsigned long long>(hOut[i]),
              static_cast<unsigned long long>(want));
      ok = false;
      break;
    }
  }

  if (ccoBarrierAll(comm) != 0) {
    fprintf(stderr, "[rank %d] round %d slot %d: post-read ccoBarrierAll failed\n", rank, round,
            slot);
    return false;
  }
  return ok;
}

}  // namespace

int run_test(int rank, int nranks, const ccoUniqueId& uid) {
  g_rank = rank;
  int numDevices = 0;
  HIP_CHECK(hipGetDeviceCount(&numDevices));
  HIP_CHECK(hipSetDevice(rank % numDevices));

  ccoComm* comm = nullptr;
  if (ccoCommCreate(uid, nranks, rank, kPerRankVmmSize, &comm) != 0) {
    fprintf(stderr, "[rank %d] ccoCommCreate failed\n", rank);
    return 1;
  }

  uint64_t* dOut = nullptr;
  HIP_CHECK(hipMalloc(&dOut, kElems * sizeof(uint64_t)));
  uint64_t hOut[kElems];

  const ccoMemType types[3] = {CCO_MEM_CACHED, CCO_MEM_UNCACHED, CCO_MEM_DEFAULT};
  const int freeOrders[4][3] = {
      {0, 1, 2},  // forward
      {2, 1, 0},  // reverse
      {1, 0, 2},  // interleaved A
      {2, 0, 1},  // interleaved B
  };

  const int defaultUncached = ccoWindowUncached();
  int hipRuntimeVer = 0;
  const bool runtimeHonoursUncached =
#if HIP_VERSION > 70051831
      hipRuntimeGetVersion(&hipRuntimeVer) == hipSuccess && hipRuntimeVer >= 71400000;
#else
      false;
#endif
  const bool mustBeUncached = (defaultUncached == 1) || runtimeHonoursUncached;
  int observedUncached = -1;
  void* firstPtrs[3] = {nullptr, nullptr, nullptr};

  auto fail_now = [&]() {
    fflush(stderr);
    _exit(1);
  };

  for (int r = 0; r < kRounds; ++r) {
    void* ptrs[3] = {nullptr, nullptr, nullptr};
    ccoWindow_t wins[3] = {nullptr, nullptr, nullptr};

    for (int i = 0; i < 3; ++i) {
      if (ccoMemAllocEx(comm, kWindowBytes, types[i], &ptrs[i]) != 0 || ptrs[i] == nullptr) {
        fprintf(stderr, "[rank %d] round %d: ccoMemAllocEx(%d) failed\n", rank, r,
                static_cast<int>(types[i]));
        fail_now();
      }

      bool isUncached = (types[i] == CCO_MEM_CACHED);
      const int queryRc = ccoMemIsUncached(comm, ptrs[i], &isUncached);
      if (queryRc != 0) {
        fprintf(stderr, "[rank %d] round %d slot %d: ccoMemIsUncached failed rc=%d\n", rank, r, i,
                queryRc);
        fail_now();
      }
      if (i == 0 && isUncached) {
        fprintf(stderr, "[rank %d] round %d: CACHED reported isUncached=%d\n", rank, r,
                static_cast<int>(isUncached));
        fail_now();
      }
      if (i == 1) {
        if (mustBeUncached && !isUncached) {
          fprintf(stderr,
                  "[rank %d] round %d: UNCACHED reported isUncached=%d (default=%d, hipVer=%d)\n",
                  rank, r, static_cast<int>(isUncached), defaultUncached, hipRuntimeVer);
          fail_now();
        }
        const int observed = static_cast<int>(isUncached);
        if (observedUncached < 0) {
          observedUncached = observed;
        } else if (observed != observedUncached) {
          fprintf(stderr, "[rank %d] round %d: UNCACHED changed from %d to %d\n", rank, r,
                  observedUncached, observed);
          fail_now();
        }
      }
      if (i == 2 && isUncached != (defaultUncached != 0)) {
        fprintf(stderr, "[rank %d] round %d: DEFAULT reported isUncached=%d want %d\n", rank, r,
                static_cast<int>(isUncached), defaultUncached);
        fail_now();
      }

      if (r == 0) {
        firstPtrs[i] = ptrs[i];
      } else if (ptrs[i] != firstPtrs[i]) {
        fprintf(stderr, "[rank %d] round %d slot %d: pointer leak/drift %p != %p\n", rank, r, i,
                ptrs[i], firstPtrs[i]);
        fail_now();
      }

      if (ccoWindowRegister(comm, ptrs[i], kWindowBytes, &wins[i]) != 0) {
        fprintf(stderr, "[rank %d] round %d slot %d: ccoWindowRegister failed\n", rank, r, i);
        fail_now();
      }
    }

    // Exercise peer GPU write + read-back on both CACHED (slot 0) and UNCACHED (slot 1)
    // in every iteration, without short-circuiting collective barriers across slots.
    const bool cachedOk = verify_peer_rw(comm, ptrs[0], rank, nranks, r, 0, dOut, hOut);
    const bool uncachedOk = verify_peer_rw(comm, ptrs[1], rank, nranks, r, 1, dOut, hOut);
    if (!cachedOk || !uncachedOk) {
      fail_now();
    }

    const int* order = freeOrders[r % 4];
    for (int k = 0; k < 3; ++k) {
      const int idx = order[k];
      if (ccoWindowDeregister(comm, wins[idx]) != 0) {
        fprintf(stderr, "[rank %d] round %d slot %d: ccoWindowDeregister failed\n", rank, r, idx);
        fail_now();
      }
      void* freedPtr = ptrs[idx];
      if (ccoMemFree(comm, freedPtr) != 0) {
        fprintf(stderr, "[rank %d] round %d slot %d: ccoMemFree failed\n", rank, r, idx);
        fail_now();
      }
      const bool sentinel = (k % 2 == 0);
      bool afterFreeUncached = sentinel;
      if (ccoMemIsUncached(comm, freedPtr, &afterFreeUncached) >= 0 ||
          afterFreeUncached != sentinel) {
        fprintf(stderr,
                "[rank %d] round %d slot %d: ccoMemIsUncached succeeded after free or modified "
                "out-param\n",
                rank, r, idx);
        fail_now();
      }
    }
  }

  HIP_CHECK(hipFree(dOut));
  ccoCommDestroy(comm);

  if (rank == 0) {
    printf("PASS: %d rounds (nranks=%d, defaultUncached=%d, explicitUncached=%d)\n", kRounds,
           nranks, defaultUncached, observedUncached);
  }
  return 0;
}

int main(int argc, char** argv) {
  return ccoTestMain(argc, argv, "CCO mem_alloc_ex stress", "/tmp/cco_mem_alloc_ex_stress_uid", 0);
}
