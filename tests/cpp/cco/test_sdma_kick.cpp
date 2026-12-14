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
// test: cco sdma drain re-ring (ccoSdmaKickQueue) -- a lost doorbell must not hang quiet:
//
//   1. Lost doorbell. Lane p posts one put to peer p on queue 0 and publishes it the way
//      submitPacket does, minus the doorbell, as if the doorbell write had been dropped (what KFD
//      remapping the queues did to fused gemm_ar on MI355X). quietQueue must still return, about
//      CCO_SDMA_KICK_TICKS later, and the data must land. Without the kick this hangs.
//   2. The same, with all 64 lanes of a block draining that one queue (thread scope). Only one
//      lane may kick at a time: a kick that waited on the queue's chain would deadlock the wave.
//   3. Kicks racing posts. Block 0's lane p posts KICK_POSTS puts to peer p through the chain;
//      every lane of block 1 kicks the queue of peer (lane % nRanks) back to back until those posts
//      are done, so the RINGING bit and the cachedWptr CAS contend with the posts and with each
//      other. Then the queue must drain, its pointers must agree (committed == reserved == wptr, no
//      RINGING bit left), the queue must hold exactly the posts' bytes (a kick posts nothing), and
//      the data must be the posts'.
//   4. The same with poster runs (ccoSdmaPoster, a COPY as two halves per run) in place of the
//   puts:
//      a poster publishes without the chain's wait when it holds the position, so a kick that rang
//      the old position must not land after that publish.
//
// Requires MORI_ENABLE_SDMA=1; otherwise the comm has no SDMA queues and SKIPs.

#include "cco_test_harness.hpp"

static const size_t PER_RANK_VMM_SIZE = 256ULL * 1024 * 1024;
static const size_t COUNT = 64 * 1024;  // floats per rank pair: 256 KB per put
static const int KICK_POSTS = 2048;
static const int MAX_RANKS = 64;

using mori::cco::ccoDevComm;
using mori::cco::ccoWindowDevice;

// Publish one put on (peer p, queue 0) without ringing: an aggregate put reserves and fills its
// slot, then wptr and committedWptr move as submitPacket would move them, but the doorbell stays
// silent.
__device__ void PostWithoutDoorbell(const ccoDevComm& devComm, int p, ccoWindowDevice* recvWin,
                                    ccoWindowDevice* sendWin, size_t perPair) {
  using namespace mori::cco;
  ccoSdma sdma{devComm};
  sdma.put<ccoCoopThread, false, false, ccoSdmaOptFlagsAggregate>(
      p, reinterpret_cast<ccoWindow_t>(recvWin), devComm.rank * perPair,
      reinterpret_cast<ccoWindow_t>(sendWin), p * perPair, perPair, 0);
  ccoSdmaQueueDeviceHandle h =
      ccoSdmaLoadQueueHandle(devComm.sdma.deviceHandles + p * devComm.sdma.sdmaNumQueue);
  const uint64_t end = __hip_atomic_load(h.cachedWptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(h.wptr, end, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(h.committedWptr, end, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// 1. One lane per peer.
__global__ void SdmaLostDoorbellKernel(ccoWindowDevice* sendWin, ccoWindowDevice* recvWin,
                                       size_t count, ccoDevComm devComm, uint64_t* ticks) {
  mori::cco::ccoSdma sdma{devComm};
  const int p = threadIdx.x;
  if (p >= devComm.lsaSize || p == devComm.rank) return;
  PostWithoutDoorbell(devComm, p, recvWin, sendWin, count * sizeof(float));
  const uint64_t t0 = __builtin_readsteadycounter();
  sdma.quietQueue(p, 0);  // hangs here without the kick
  ticks[p] = __builtin_readsteadycounter() - t0;
}

// 2. One block per peer, every lane draining.
__global__ void SdmaLostDoorbellWaveKernel(ccoWindowDevice* sendWin, ccoWindowDevice* recvWin,
                                           size_t count, ccoDevComm devComm, uint64_t* ticks) {
  mori::cco::ccoSdma sdma{devComm};
  const int p = blockIdx.x;
  if (p >= devComm.lsaSize || p == devComm.rank) return;  // uniform per block
  if (threadIdx.x == 0) PostWithoutDoorbell(devComm, p, recvWin, sendWin, count * sizeof(float));
  __syncthreads();
  const uint64_t t0 = __builtin_readsteadycounter();
  sdma.quietQueue(p, 0);  // all 64 lanes on one queue
  __syncthreads();
  if (threadIdx.x == 0) ticks[p] = __builtin_readsteadycounter() - t0;
}

// Ring bytes of one signal-less put from one lane (a lone COPY is two halves), and of a poster run.
__global__ void SdmaPutBytesKernel(uint64_t* out) {
  out[0] = mori::cco::ccoSdmaGroupBytes<false, false, false>(1);
  out[1] = 2 * mori::cco::CCO_SDMA_COPY_BYTES;
}

// 3./4. Posts (puts, or poster runs) in block 0, kicks in block 1.
template <bool kPoster>
__global__ void SdmaKickRaceKernel(ccoWindowDevice* sendWin, ccoWindowDevice* recvWin, size_t count,
                                   int posts, ccoDevComm devComm, uint32_t* done,
                                   unsigned long long* attempts) {
  using namespace mori::cco;
  ccoSdma sdma{devComm};
  const int myRank = devComm.rank;
  const int nRanks = devComm.lsaSize;
  const size_t perPair = count * sizeof(float);
  if (blockIdx.x == 0) {
    const int p = threadIdx.x;
    if (p >= nRanks || p == myRank) return;
    if constexpr (kPoster) {
      ccoSdmaQueueDeviceHandle* q = sdma.queueHandle(p, 0);
      uint32_t* ring = ccoSdma::ring(q);
      void* dst = ccoGetLsaPeerPtr(reinterpret_cast<ccoWindow_t>(recvWin), p, myRank * perPair);
      void* src = ccoGetLocalPtr(reinterpret_cast<ccoWindow_t>(sendWin), p * perPair);
      ccoSdmaPoster poster{};
      poster.open(q);
      for (int it = 0; it < posts; it++) {
        const uint64_t at = poster.reserve(2 * CCO_SDMA_COPY_BYTES, q);
        ccoSdma::placeCopyHalves(ring, at, dst, src, perPair);
        ccoSdmaPublishStores();
        poster.publish();
      }
    } else {
      for (int it = 0; it < posts; it++) {
        sdma.put(p, reinterpret_cast<ccoWindow_t>(recvWin), myRank * perPair,
                 reinterpret_cast<ccoWindow_t>(sendWin), p * perPair, perPair);
      }
    }
    __hip_atomic_store(&done[p], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    sdma.quietQueue(p, 0);
    return;
  }
  const int p = threadIdx.x % nRanks;
  if (p == myRank) return;
  ccoSdmaQueueDeviceHandle h =
      ccoSdmaLoadQueueHandle(devComm.sdma.deviceHandles + p * devComm.sdma.sdmaNumQueue);
  unsigned long long k = 0;
  while (!__hip_atomic_load(&done[p], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) {
    ccoSdmaKickQueue(h);
    k++;
  }
  atomicAdd(&attempts[p], k);
}

// Queue 0 of every peer: committedWptr, cachedWptr, wptr, rptr.
__global__ void SdmaReadPointersKernel(ccoDevComm devComm, uint64_t* out) {
  using namespace mori::cco;
  const int p = threadIdx.x;
  if (p >= devComm.lsaSize || p == devComm.rank) return;
  ccoSdmaQueueDeviceHandle h =
      ccoSdmaLoadQueueHandle(devComm.sdma.deviceHandles + p * devComm.sdma.sdmaNumQueue);
  out[4 * p + 0] = __hip_atomic_load(h.committedWptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  out[4 * p + 1] = __hip_atomic_load(h.cachedWptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  out[4 * p + 2] = __hip_atomic_load(h.wptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  out[4 * p + 3] = __hip_atomic_load(h.rptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

static bool CheckRecv(int rank, int nranks, const void* recvBuf, const char* what) {
  std::vector<float> host(COUNT * nranks);
  HIP_CHECK(hipMemcpy(host.data(), recvBuf, host.size() * sizeof(float), hipMemcpyDeviceToHost));
  for (int s = 0; s < nranks; s++) {
    if (s == rank) continue;
    for (size_t i = 0; i < COUNT; i++) {
      const float expected = static_cast<float>(s * 1000 + rank * 100 + (i % 97));
      if (host[s * COUNT + i] != expected) {
        fprintf(stderr, "[rank %d] %s mismatch [src=%d][%zu]: got %.0f expected %.0f\n", rank, what,
                s, i, host[s * COUNT + i], expected);
        return false;
      }
    }
  }
  return true;
}

int run_test(int rank, int nranks, const mori::cco::ccoUniqueId& uid) {
  g_rank = rank;
  int numDevices = 0;
  HIP_CHECK(hipGetDeviceCount(&numDevices));
  HIP_CHECK(hipSetDevice(rank % numDevices));
  if (nranks > MAX_RANKS) return 1;

  mori::cco::ccoComm* comm = nullptr;
  if (mori::cco::ccoCommCreate(uid, nranks, rank, PER_RANK_VMM_SIZE, &comm) != 0) {
    fprintf(stderr, "[rank %d] CommCreate failed\n", rank);
    return 1;
  }
  const size_t bufSize = COUNT * nranks * sizeof(float);
  void* sendBuf = nullptr;
  void* recvBuf = nullptr;
  if (mori::cco::ccoMemAlloc(comm, bufSize, &sendBuf) != 0 ||
      mori::cco::ccoMemAlloc(comm, bufSize, &recvBuf) != 0) {
    fprintf(stderr, "[rank %d] MemAlloc failed\n", rank);
    return 1;
  }
  std::vector<float> hostSend(COUNT * nranks);
  for (int p = 0; p < nranks; p++)
    for (size_t i = 0; i < COUNT; i++)
      hostSend[p * COUNT + i] = static_cast<float>(rank * 1000 + p * 100 + (i % 97));
  HIP_CHECK(hipMemcpy(sendBuf, hostSend.data(), bufSize, hipMemcpyHostToDevice));
  mori::cco::ccoWindow_t sendWin = nullptr, recvWin = nullptr;
  if (mori::cco::ccoWindowRegister(comm, sendBuf, bufSize, &sendWin) != 0 ||
      mori::cco::ccoWindowRegister(comm, recvBuf, bufSize, &recvWin) != 0) {
    fprintf(stderr, "[rank %d] WindowRegister failed\n", rank);
    return 1;
  }
  mori::cco::ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.sdmaQueueCount = 1;
  reqs.gdaConnectionType = mori::cco::CCO_GDA_CONNECTION_NONE;
  reqs.gdaContextCount = 0;
  reqs.gdaSignalCount = 0;
  reqs.gdaCounterCount = 0;
  mori::cco::ccoDevComm devComm{};
  if (mori::cco::ccoDevCommCreate(comm, &reqs, &devComm) != 0) {
    fprintf(stderr, "[rank %d] DevCommCreate failed\n", rank);
    return 1;
  }

  bool ok = true;
  if (devComm.sdma.sdmaNumQueue == 0) {
    printf("[rank %d] SKIP -- no SDMA queues (set MORI_ENABLE_SDMA=1)\n", rank);
  } else {
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    uint64_t* ticks = nullptr;
    uint64_t* ptrs = nullptr;
    uint32_t* done = nullptr;
    unsigned long long* attempts = nullptr;
    HIP_CHECK(hipMalloc(&ticks, MAX_RANKS * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&ptrs, 4 * MAX_RANKS * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&done, MAX_RANKS * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&attempts, MAX_RANKS * sizeof(unsigned long long)));
    std::vector<uint64_t> hTicks(MAX_RANKS);
    auto maxTicks = [&]() {
      HIP_CHECK(
          hipMemcpy(hTicks.data(), ticks, MAX_RANKS * sizeof(uint64_t), hipMemcpyDeviceToHost));
      uint64_t m = 0;
      for (int p = 0; p < nranks; p++)
        if (p != rank) m = std::max(m, hTicks[p]);
      return m;
    };

    // ── phase 1: lost doorbell, one lane per queue ───────────────────────────
    HIP_CHECK(hipMemset(recvBuf, 0xff, bufSize));
    HIP_CHECK(hipMemset(ticks, 0, MAX_RANKS * sizeof(uint64_t)));
    HIP_CHECK(hipDeviceSynchronize());
    mori::cco::ccoBarrierAll(comm);
    SdmaLostDoorbellKernel<<<1, 64, 0, stream>>>(sendWin, recvWin, COUNT, devComm, ticks);
    HIP_CHECK(hipStreamSynchronize(stream));
    mori::cco::ccoBarrierAll(comm);
    const bool ok_lost = CheckRecv(rank, nranks, recvBuf, "LOST");
    const uint64_t lostTicks = maxTicks();

    // ── phase 2: lost doorbell, a whole block draining each queue ────────────
    HIP_CHECK(hipMemset(recvBuf, 0xff, bufSize));
    HIP_CHECK(hipMemset(ticks, 0, MAX_RANKS * sizeof(uint64_t)));
    HIP_CHECK(hipDeviceSynchronize());
    mori::cco::ccoBarrierAll(comm);
    SdmaLostDoorbellWaveKernel<<<nranks, 64, 0, stream>>>(sendWin, recvWin, COUNT, devComm, ticks);
    HIP_CHECK(hipStreamSynchronize(stream));
    mori::cco::ccoBarrierAll(comm);
    const bool ok_wave = CheckRecv(rank, nranks, recvBuf, "WAVE");
    const uint64_t waveTicks = maxTicks();

    // ── phases 3 and 4: kicks racing puts, then poster runs ──────────────────
    std::vector<uint64_t> before(4 * MAX_RANKS), after(4 * MAX_RANKS);
    std::vector<unsigned long long> hAttempts(MAX_RANKS);
    uint64_t runBytes[2] = {0, 0};  // a put, a poster run
    SdmaPutBytesKernel<<<1, 1, 0, stream>>>(ptrs);
    HIP_CHECK(hipMemcpyAsync(runBytes, ptrs, sizeof(runBytes), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    struct RaceResult {
      bool ok;
      unsigned long long attempts;
      uint64_t minBytes, maxBytes;
    };
    auto race = [&](bool poster, const char* what) {
      HIP_CHECK(hipMemset(recvBuf, 0xff, bufSize));
      HIP_CHECK(hipMemset(ptrs, 0, 4 * MAX_RANKS * sizeof(uint64_t)));
      HIP_CHECK(hipMemset(done, 0, MAX_RANKS * sizeof(uint32_t)));
      HIP_CHECK(hipMemset(attempts, 0, MAX_RANKS * sizeof(unsigned long long)));
      HIP_CHECK(hipDeviceSynchronize());
      SdmaReadPointersKernel<<<1, 64, 0, stream>>>(devComm, ptrs);
      HIP_CHECK(hipMemcpyAsync(before.data(), ptrs, before.size() * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
      mori::cco::ccoBarrierAll(comm);
      if (poster)
        SdmaKickRaceKernel<true>
            <<<2, 64, 0, stream>>>(sendWin, recvWin, COUNT, KICK_POSTS, devComm, done, attempts);
      else
        SdmaKickRaceKernel<false>
            <<<2, 64, 0, stream>>>(sendWin, recvWin, COUNT, KICK_POSTS, devComm, done, attempts);
      HIP_CHECK(hipStreamSynchronize(stream));
      mori::cco::ccoBarrierAll(comm);
      SdmaReadPointersKernel<<<1, 64, 0, stream>>>(devComm, ptrs);
      HIP_CHECK(hipMemcpyAsync(after.data(), ptrs, after.size() * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream));
      HIP_CHECK(hipMemcpyAsync(hAttempts.data(), attempts, MAX_RANKS * sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
      const uint64_t wantBytes = static_cast<uint64_t>(KICK_POSTS) * runBytes[poster ? 1 : 0];
      RaceResult r{CheckRecv(rank, nranks, recvBuf, what), 0, ~0ull, 0};
      for (int p = 0; p < nranks; p++) {
        if (p == rank) continue;
        const uint64_t committed = after[4 * p], reserved = after[4 * p + 1],
                       wptr = after[4 * p + 2], rptr = after[4 * p + 3];
        if (committed != reserved || wptr != committed || rptr < committed ||
            (committed & mori::cco::CCO_SDMA_RINGING)) {
          fprintf(stderr,
                  "[rank %d] %s pointers peer %d: committed %#lx reserved %#lx wptr %#lx rptr "
                  "%#lx\n",
                  rank, what, p, (unsigned long)committed, (unsigned long)reserved,
                  (unsigned long)wptr, (unsigned long)rptr);
          r.ok = false;
        }
        const uint64_t bytes = committed - before[4 * p];
        if (bytes != wantBytes) {
          fprintf(stderr, "[rank %d] %s bytes peer %d: %lu, want %lu (a kick posts nothing)\n",
                  rank, what, p, (unsigned long)bytes, (unsigned long)wantBytes);
          r.ok = false;
        }
        r.minBytes = std::min(r.minBytes, bytes);
        r.maxBytes = std::max(r.maxBytes, bytes);
        r.attempts += hAttempts[p];
      }
      return r;
    };
    const RaceResult rPut = race(false, "RACE");
    const RaceResult rPoster = race(true, "POSTER");
    const bool ok_race = rPut.ok, ok_poster = rPoster.ok;

    ok = ok_lost && ok_wave && ok_race && ok_poster;
    printf(
        "[rank %d] lost=%s (%.2f ms) wave=%s (%.2f ms) race=%s (%d posts/queue, %llu kick "
        "attempts, %lu-%lu B per queue) poster=%s (%llu kick attempts, %lu-%lu B per queue) %s\n",
        rank, ok_lost ? "PASS" : "FAIL", lostTicks / 1e5, ok_wave ? "PASS" : "FAIL",
        waveTicks / 1e5, ok_race ? "PASS" : "FAIL", KICK_POSTS, rPut.attempts,
        (unsigned long)rPut.minBytes, (unsigned long)rPut.maxBytes, ok_poster ? "PASS" : "FAIL",
        rPoster.attempts, (unsigned long)rPoster.minBytes, (unsigned long)rPoster.maxBytes,
        ok ? "PASSED" : "FAILED");
    fflush(stdout);
    HIP_CHECK(hipFree(ticks));
    HIP_CHECK(hipFree(ptrs));
    HIP_CHECK(hipFree(done));
    HIP_CHECK(hipFree(attempts));
    HIP_CHECK(hipStreamDestroy(stream));
  }

  mori::cco::ccoDevCommDestroy(comm, &devComm);
  mori::cco::ccoWindowDeregister(comm, recvWin);
  mori::cco::ccoWindowDeregister(comm, sendWin);
  mori::cco::ccoMemFree(comm, recvBuf);
  mori::cco::ccoMemFree(comm, sendBuf);
  mori::cco::ccoCommDestroy(comm);
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  return ccoTestMain(argc, argv, "CCO SDMA drain re-ring", "/tmp/cco_sdma_kick_uid", 19894);
}
