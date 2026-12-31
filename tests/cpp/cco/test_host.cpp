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
// Test: CCO host-side API lifecycle
// Single process, N threads (one per GPU) via SocketBootstrapNetwork.
// Validates: CommCreate → MemAlloc → WindowRegister → DevCommCreate → P2P read → teardown.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "hip/hip_runtime.h"
#include "mori/application/bootstrap/base_bootstrap.hpp"
#include "mori/cco/cco.hpp"
#include "mori/utils/mori_log.hpp"

#define HIP_CHECK(cmd)                                                                            \
  do {                                                                                            \
    hipError_t e = (cmd);                                                                         \
    if (e != hipSuccess) {                                                                        \
      fprintf(stderr, "[rank ?] HIP error %d (%s) at %s:%d\n", e, hipGetErrorString(e), __FILE__, \
              __LINE__);                                                                          \
      exit(1);                                                                                    \
    }                                                                                             \
  } while (0)

static const size_t PER_RANK_VMM_SIZE = 256ULL * 1024 * 1024;
static const size_t WINDOW_SIZE = 4096;

struct ThreadResult {
  int rank;
  bool passed;
  char detail[512];
};

static void run_rank(int rank, int nranks, const mori::cco::ccoUniqueId& uid,
                     ThreadResult* result) {
  result->rank = rank;
  result->passed = false;

  int numDevices = 0;
  HIP_CHECK(hipGetDeviceCount(&numDevices));
  int dev = rank % numDevices;
  HIP_CHECK(hipSetDevice(dev));

  for (int i = 0; i < numDevices; i++) {
    if (i == dev) continue;
    int canAccess = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&canAccess, dev, i));
    if (canAccess) {
      hipError_t err = hipDeviceEnablePeerAccess(i, 0);
      (void)err;
    }
  }

  printf("[rank %d] GPU %d\n", rank, dev);

  // Phase 1: CommCreate (cco builds its own socket bootstrap from the uid)
  mori::cco::ccoComm* comm = nullptr;
  int ret = mori::cco::ccoCommCreate(uid, nranks, rank, PER_RANK_VMM_SIZE, &comm);
  if (ret != 0) {
    snprintf(result->detail, sizeof(result->detail), "CommCreate failed: %d", ret);
    return;
  }
  printf("[rank %d] CommCreate OK\n", rank);

  // Phase 1.5: MemAlloc
  void* buf = nullptr;
  ret = mori::cco::ccoMemAlloc(comm, WINDOW_SIZE, &buf);
  if (ret != 0) {
    snprintf(result->detail, sizeof(result->detail), "MemAlloc failed: %d", ret);
    mori::cco::ccoCommDestroy(comm);
    return;
  }
  printf("[rank %d] MemAlloc OK: buf=%p\n", rank, buf);

  // Phase 1.6: Allocator path coverage (size==0 + freelist reuse).
  {
    void* z = reinterpret_cast<void*>(0x1);
    if (mori::cco::ccoMemAlloc(comm, 0, &z) != 0 || z != nullptr) {
      snprintf(result->detail, sizeof(result->detail), "size==0 alloc didn't return nullptr");
      mori::cco::ccoMemFree(comm, buf);
      mori::cco::ccoCommDestroy(comm);
      return;
    }
    void* a = nullptr;
    void* b = nullptr;
    if (mori::cco::ccoMemAlloc(comm, WINDOW_SIZE, &a) != 0 || mori::cco::ccoMemFree(comm, a) != 0 ||
        mori::cco::ccoMemAlloc(comm, WINDOW_SIZE, &b) != 0) {
      snprintf(result->detail, sizeof(result->detail), "alloc/free churn failed");
      mori::cco::ccoMemFree(comm, buf);
      mori::cco::ccoCommDestroy(comm);
      return;
    }
    if (a != b) {
      snprintf(result->detail, sizeof(result->detail), "slot reuse: a=%p b=%p", a, b);
      mori::cco::ccoMemFree(comm, b);
      mori::cco::ccoMemFree(comm, buf);
      mori::cco::ccoCommDestroy(comm);
      return;
    }
    mori::cco::ccoMemFree(comm, b);
  }

  // Phase 1.7: ccoMemAllocEx (DEFAULT/CACHED/UNCACHED), ccoMemIsUncached, and WindowRegister.
  {
    auto allRanksAgree = [&](bool vote) {
      int v = vote ? 1 : 0;
      std::vector<int> all(nranks, 0);
      comm->bootNet->Allgather(&v, all.data(), sizeof(int));
      return std::all_of(all.begin(), all.end(), [](int x) { return x != 0; });
    };

    void* invalid = nullptr;
    bool outUncached = true;
    bool ok = mori::cco::ccoMemAllocEx(comm, WINDOW_SIZE, static_cast<mori::cco::ccoMemType>(99),
                                       &invalid) != 0 &&
              mori::cco::ccoMemIsUncached(comm, nullptr, &outUncached) < 0 && outUncached &&
              mori::cco::ccoMemIsUncached(comm, buf, nullptr) < 0;
    if (!ok) {
      snprintf(result->detail, sizeof(result->detail), "MemAllocEx/IsUncached guard failed");
      mori::cco::ccoMemFree(comm, invalid);
    }
    const int defaultUncached = mori::cco::ccoWindowUncached();
    bool supportsUncached = false;
    size_t cachedAlignedSize = 0;
    for (mori::cco::ccoMemType type :
         {mori::cco::CCO_MEM_DEFAULT, mori::cco::CCO_MEM_CACHED, mori::cco::CCO_MEM_UNCACHED}) {
      void* cbuf = nullptr;
      mori::cco::ccoWindow_t cwin = nullptr;
      bool isUncached = (type == mori::cco::CCO_MEM_CACHED);
      if (ok) {
        if (mori::cco::ccoMemAllocEx(comm, WINDOW_SIZE, type, &cbuf) != 0 || cbuf == nullptr) {
          snprintf(result->detail, sizeof(result->detail), "MemAllocEx(%d) failed",
                   static_cast<int>(type));
          ok = false;
        } else {
          const int queryRc = mori::cco::ccoMemIsUncached(comm, cbuf, &isUncached);
          ok = queryRc == 0 &&
               ((type == mori::cco::CCO_MEM_DEFAULT && isUncached == (defaultUncached != 0)) ||
                (type == mori::cco::CCO_MEM_CACHED && !isUncached) ||
                (type == mori::cco::CCO_MEM_UNCACHED && (!defaultUncached || isUncached)));
          if (!ok) {
            snprintf(result->detail, sizeof(result->detail),
                     "MemIsUncached(%d) rc=%d val=%d unexpected", static_cast<int>(type), queryRc,
                     static_cast<int>(isUncached));
          }
        }
      }
      // WindowRegister is collective, so a local failure must make every rank skip it.
      if (!allRanksAgree(ok)) {
        mori::cco::ccoMemFree(comm, cbuf);
        break;
      }

      const int registerRc = mori::cco::ccoWindowRegister(comm, cbuf, WINDOW_SIZE, &cwin);
      // Keep exported handles alive until every rank has finished registering.
      const bool allRegistered = allRanksAgree(registerRc == 0);
      const int barrierRc = allRegistered ? mori::cco::ccoBarrierAll(comm) : 0;
      if (type == mori::cco::CCO_MEM_CACHED) cachedAlignedSize = comm->allocTable.at(cbuf).size;
      if (type == mori::cco::CCO_MEM_UNCACHED) {
        supportsUncached = isUncached && comm->allocTable.at(cbuf).size == cachedAlignedSize;
      }
      const int deregisterRc = registerRc == 0 ? mori::cco::ccoWindowDeregister(comm, cwin) : 0;
      const int freeRc = mori::cco::ccoMemFree(comm, cbuf);
      ok = registerRc == 0 && barrierRc == 0 && deregisterRc == 0 && freeRc == 0;
      bool afterFreeUncached = false;
      if (!ok) {
        snprintf(result->detail, sizeof(result->detail),
                 "type=%d register=%d barrier=%d deregister=%d free=%d", static_cast<int>(type),
                 registerRc, barrierRc, deregisterRc, freeRc);
      } else if (mori::cco::ccoMemIsUncached(comm, cbuf, &afterFreeUncached) >= 0 ||
                 afterFreeUncached) {
        snprintf(result->detail, sizeof(result->detail),
                 "MemIsUncached after free did not fail or modified out-param");
        ok = false;
      }
      if (!allRegistered) break;
    }

    if (!allRanksAgree(ok)) {
      if (ok) {
        snprintf(result->detail, sizeof(result->detail), "Phase 1.7 failed on another rank");
      }
      mori::cco::ccoMemFree(comm, buf);
      mori::cco::ccoCommDestroy(comm);
      return;
    }

    if (nranks > 1) {
      const auto checkRegister = [&](const char* label, size_t allocSize, size_t registerSize,
                                     mori::cco::ccoMemType type, bool twoSlots, int expected) {
        void* ptrA = nullptr;
        void* ptrB = nullptr;
        mori::cco::ccoWindow_t win = nullptr;
        const bool allocated =
            mori::cco::ccoMemAllocEx(comm, allocSize, type, &ptrA) == 0 && ptrA != nullptr &&
            (!twoSlots || (mori::cco::ccoMemAlloc(comm, allocSize, &ptrB) == 0 && ptrB));
        // Do not let a different backing size mask the cacheability rejection.
        const bool ready = allocated && (type != mori::cco::CCO_MEM_UNCACHED ||
                                         comm->allocTable.at(ptrA).size == cachedAlignedSize);
        const bool allReady = allRanksAgree(ready);
        const int rc = allReady ? mori::cco::ccoWindowRegister(
                                      comm, twoSlots && rank != 0 ? ptrB : ptrA, registerSize, &win)
                                : -1;
        const bool allRegistered = allRanksAgree(allReady && rc == 0);
        const int barrierRc = (expected == 0 && allRegistered) ? mori::cco::ccoBarrierAll(comm) : 0;
        const int deregisterRc = rc == 0 ? mori::cco::ccoWindowDeregister(comm, win) : 0;
        const int freeB = mori::cco::ccoMemFree(comm, ptrB);
        const int freeA = mori::cco::ccoMemFree(comm, ptrA);

        const bool caseOk = allReady && rc == expected && barrierRc == 0 && deregisterRc == 0 &&
                            freeA == 0 && freeB == 0;
        if (!allRanksAgree(caseOk)) {
          snprintf(result->detail, sizeof(result->detail),
                   "%s: ready=%d allReady=%d register=%d (expected %d) barrier=%d deregister=%d "
                   "free=%d/%d; at least one rank failed",
                   label, ready, allReady, rc, expected, barrierRc, deregisterRc, freeA, freeB);
          return false;
        }
        printf("[rank %d] %s: %s\n", rank, label, expected == -1 ? "rejected" : "OK");
        return true;
      };

      const size_t gran = comm->vmmGranularity;
      // The live Phase 1.5 buffer plus either one two-granule or two one-granule allocations.
      const bool testMultiGranule =
          allRanksAgree(gran >= WINDOW_SIZE && gran <= comm->perRankSize / 3);
      const bool testUncached = allRanksAgree(supportsUncached);
      if (rank == 0 && !testMultiGranule) {
        printf("alignedSize/slotOffset mismatch: SKIPPED (VMM granularity)\n");
      }
      if (rank == 0 && !testUncached) {
        printf("uncached mismatch: SKIPPED (uncached VMM unavailable or different aligned size)\n");
      }

      if (!checkRegister("size mismatch", WINDOW_SIZE, rank == 0 ? WINDOW_SIZE / 2 : WINDOW_SIZE,
                         mori::cco::CCO_MEM_DEFAULT, false, -1) ||
          (testMultiGranule &&
           !checkRegister("alignedSize mismatch", rank == 0 ? gran + 1 : gran, WINDOW_SIZE,
                          mori::cco::CCO_MEM_DEFAULT, false, -1)) ||
          (testMultiGranule && !checkRegister("slotOffset mismatch", WINDOW_SIZE, WINDOW_SIZE,
                                              mori::cco::CCO_MEM_DEFAULT, true, -1)) ||
          (testUncached &&
           !checkRegister("uncached mismatch", WINDOW_SIZE, WINDOW_SIZE,
                          rank == 0 ? mori::cco::CCO_MEM_CACHED : mori::cco::CCO_MEM_UNCACHED,
                          false, -1)) ||
          !checkRegister("post-rejection recovery", WINDOW_SIZE, WINDOW_SIZE,
                         mori::cco::CCO_MEM_CACHED, false, 0)) {
        mori::cco::ccoMemFree(comm, buf);
        mori::cco::ccoCommDestroy(comm);
        return;
      }
    }
  }

  // Write unique pattern: byte[0] = (rank+1)*10
  std::vector<uint8_t> pattern(WINDOW_SIZE);
  for (size_t i = 0; i < WINDOW_SIZE; i++) {
    pattern[i] = static_cast<uint8_t>((rank + 1) * 10 + (i % 256));
  }
  HIP_CHECK(hipMemcpy(buf, pattern.data(), WINDOW_SIZE, hipMemcpyHostToDevice));

  // Phase 2: WindowRegister (ptr overload)
  mori::cco::ccoWindow_t win = nullptr;
  ret = mori::cco::ccoWindowRegister(comm, buf, WINDOW_SIZE, &win);
  if (ret != 0) {
    snprintf(result->detail, sizeof(result->detail), "WindowRegister failed: %d", ret);
    mori::cco::ccoMemFree(comm, buf);
    mori::cco::ccoCommDestroy(comm);
    return;
  }

  // Phase 2: WindowRegister (convenience overload)
  mori::cco::ccoWindow_t win2 = nullptr;
  void* buf2 = nullptr;
  ret = mori::cco::ccoWindowRegister(comm, WINDOW_SIZE, &win2, &buf2);
  if (ret != 0) {
    snprintf(result->detail, sizeof(result->detail), "WindowRegister(convenience) failed: %d", ret);
    mori::cco::ccoWindowDeregister(comm, win);
    mori::cco::ccoMemFree(comm, buf);
    mori::cco::ccoCommDestroy(comm);
    return;
  }
  printf("[rank %d] WindowRegister x2 OK\n", rank);

  // Phase 3: DevCommCreate with default requirements + all barrier handles.
  mori::cco::ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaBarrierCount = 4;      // standalone LSA barrier (resource-window slab)
  reqs.railGdaBarrierCount = 2;  // standalone GDA-Rail barrier (signal pool)
  reqs.barrierCount = 3;         // hybrid LSA + GDA-Rail two-stage barrier
  mori::cco::ccoDevComm devComm{};
  ret = mori::cco::ccoDevCommCreate(comm, &reqs, &devComm);
  if (ret != 0) {
    snprintf(result->detail, sizeof(result->detail), "DevCommCreate failed: %d", ret);
    mori::cco::ccoWindowDeregister(comm, win2);
    mori::cco::ccoWindowDeregister(comm, win);
    mori::cco::ccoMemFree(comm, buf);
    mori::cco::ccoCommDestroy(comm);
    return;
  }

  // Verify DevComm on GPU
  if (devComm.rank != rank || devComm.worldSize != nranks) {
    snprintf(result->detail, sizeof(result->detail),
             "DevComm mismatch: rank=%d(want %d) world=%d(want %d)", devComm.rank, rank,
             devComm.worldSize, nranks);
    goto cleanup;
  }
  // lsaBarrier handle populated and resource window allocated.
  if (devComm.lsaBarrier.nBarriers != reqs.lsaBarrierCount ||
      devComm.resourceWindow_inlined.winBase == nullptr) {
    snprintf(result->detail, sizeof(result->detail),
             "lsaBarrier handle bad: nBarriers=%d (want %d) resourceWindow base=%p",
             devComm.lsaBarrier.nBarriers, reqs.lsaBarrierCount,
             devComm.resourceWindow_inlined.winBase);
    goto cleanup;
  }
  // hybridLsaBarrier handle populated.
  if (devComm.hybridLsaBarrier.nBarriers != reqs.barrierCount) {
    snprintf(result->detail, sizeof(result->detail),
             "hybridLsaBarrier handle bad: nBarriers=%d (want %d)",
             devComm.hybridLsaBarrier.nBarriers, reqs.barrierCount);
    goto cleanup;
  }
  // Single-node test: nNodes==1 → rail GDA handles must collapse to disabled.
  if (devComm.railGdaBarrier.nBarriers != 0 || devComm.hybridRailGdaBarrier.nBarriers != 0) {
    snprintf(result->detail, sizeof(result->detail),
             "rail GDA handles must collapse on single-node: rail=%d hyb=%d",
             devComm.railGdaBarrier.nBarriers, devComm.hybridRailGdaBarrier.nBarriers);
    goto cleanup;
  }

  {
    // Verify WindowDevice on GPU — uses LSA-sized flat VA, addressed by lsaRank.
    mori::cco::ccoWindowDevice winHost;
    HIP_CHECK(hipMemcpy(&winHost, win, sizeof(winHost), hipMemcpyDeviceToHost));

    // Verify local ptr via flat addressing (uses lsaRank now).
    void* localVa =
        winHost.winBase + (static_cast<uint64_t>(winHost.lsaRank) * winHost.stride4G << 32);
    if (localVa != buf) {
      snprintf(result->detail, sizeof(result->detail), "flat localVa mismatch: %p != %p", localVa,
               buf);
      goto cleanup;
    }

    // Barrier before P2P cross-read
    mori::cco::ccoBarrierAll(comm);

    // P2P read from every LSA peer via flat addressing (intra-node only;
    // cross-node peers would need RDMA path, not exercised by this test).
    int p2pChecked = 0;
    int lsaSize = devComm.lsaSize;
    int myNodeStart = devComm.myNodeStart;
    for (int lsa = 0; lsa < lsaSize; lsa++) {
      if (lsa == winHost.lsaRank) continue;
      int pe = myNodeStart + lsa;
      void* peerVa = winHost.winBase + (static_cast<uint64_t>(lsa) * winHost.stride4G << 32);
      uint8_t got = 0;
      HIP_CHECK(hipMemcpy(&got, peerVa, 1, hipMemcpyDeviceToHost));
      uint8_t want = static_cast<uint8_t>((pe + 1) * 10);
      if (got != want) {
        snprintf(result->detail, sizeof(result->detail), "P2P read PE %d (lsa=%d): got %u want %u",
                 pe, lsa, got, want);
        goto cleanup;
      }
      p2pChecked++;
    }
    printf("[rank %d] P2P read OK from %d LSA peers\n", rank, p2pChecked);
  }

  result->passed = true;
  snprintf(result->detail, sizeof(result->detail), "all OK (%d ranks)", nranks);

cleanup:
  mori::cco::ccoDevCommDestroy(comm, &devComm);
  mori::cco::ccoWindowDeregister(comm, win2);
  mori::cco::ccoWindowDeregister(comm, win);
  mori::cco::ccoMemFree(comm, buf2);
  mori::cco::ccoMemFree(comm, buf);
  mori::cco::ccoCommDestroy(comm);

  if (result->passed) printf("[rank %d] PASSED\n", rank);
}

int main(int argc, char** argv) {
  // Pre-init loggers to avoid spdlog thread-safety race
  mori::ModuleLogger::GetInstance().GetLogger(mori::modules::APPLICATION);
  mori::ModuleLogger::GetInstance().GetLogger(mori::modules::SHMEM);

  int numDevices = 0;
  HIP_CHECK(hipGetDeviceCount(&numDevices));

  int nranks = numDevices;
  if (argc > 1) nranks = std::min(atoi(argv[1]), numDevices);
  if (nranks < 1) {
    printf("No GPUs available.\n");
    return 1;
  }

  printf("=== CCO Host API Test (%d ranks on %d GPUs) ===\n\n", nranks, numDevices);

  mori::cco::ccoUniqueId uid;
  if (mori::cco::ccoGetUniqueId(&uid) != 0) {
    printf("ccoGetUniqueId failed (set MORI_SOCKET_IFNAME=<iface>)\n");
    return 1;
  }

  std::vector<ThreadResult> results(nranks);
  std::vector<std::thread> threads;
  for (int r = 0; r < nranks; r++) {
    threads.emplace_back(run_rank, r, nranks, std::cref(uid), &results[r]);
  }
  for (auto& t : threads) t.join();

  printf("\n=== Summary ===\n");
  int pass = 0, fail = 0;
  for (auto& r : results) {
    printf("  rank %d: [%s] %s\n", r.rank, r.passed ? "PASS" : "FAIL", r.detail);
    r.passed ? pass++ : fail++;
  }
  printf("\n%d passed, %d failed\n", pass, fail);
  return fail > 0 ? 1 : 0;
}
