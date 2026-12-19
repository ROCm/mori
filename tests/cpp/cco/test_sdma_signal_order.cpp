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

// A put's signal must not be seen before its data. Rank 0 fills a buffer with the round number and
// puts it to rank 1 with a remote signal; rank 1 waits for the signal and at once reads the last
// and first dwords of the destination. Also checks a ready word sent as its own small put right
// after the payload on the same queue, the way a notify word is posted, and that the word lands in
// one write.
#include "cco_test_harness.hpp"

static const size_t PER_RANK_VMM_SIZE = 256ULL * 1024 * 1024;
static const size_t BYTES = 4ULL << 20;

using namespace mori::cco;

// mode 0: payload put with remote signal; mode 1: payload put, then an 8 B put of the round number
// in both halves as a ready word (no signals).
__global__ void Sender(ccoWindow_t send, ccoWindow_t recv, ccoWindow_t word, ccoWindow_t ack,
                       ccoDevComm dc, uint32_t* sendBuf, uint64_t* wordBuf, uint32_t* ackBuf,
                       int rounds, int mode) {
  ccoSdma sdma{dc};
  const size_t n = BYTES / 4;
  for (int r = 1; r <= rounds; r++) {
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) sendBuf[i] = (uint32_t)r;
    if (threadIdx.x == 0) wordBuf[0] = (uint64_t)r * 0x100000001ull;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      if (mode == 0) {
        sdma.put<ccoCoopThread, false, true>(1, recv, 0, send, 0, BYTES, 0);
      } else {
        sdma.put(1, recv, 0, send, 0, BYTES, 0);
        sdma.put(1, word, 0, word, 0, sizeof(uint64_t), 0);
      }
      while (__hip_atomic_load(ackBuf, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) !=
             (uint32_t)r) {
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) sdma.quiet<ccoCoopThread>(1);
}

// stale[0]: rounds whose data was stale; stale[1]: rounds whose ready word was seen half-written.
__global__ void Receiver(ccoWindow_t ack, ccoDevComm dc, const uint32_t* recvBuf,
                         const uint64_t* wordBuf, int rounds, int mode, unsigned long long* stale) {
  if (threadIdx.x != 0) return;
  ccoSdma sdma{dc};
  uint32_t* peerAck = static_cast<uint32_t*>(ccoGetLsaPeerPtr(ack, 0, 0));
  const size_t n = BYTES / 4;
  for (int r = 1; r <= rounds; r++) {
    if (mode == 0) {
      sdma.waitSignal(0, 0, (uint64_t)r);
    } else {
      // Anything but the old or the new word has one half of each.
      const uint64_t want = (uint64_t)r * 0x100000001ull, old = want - 0x100000001ull;
      bool torn = false;
      for (uint64_t v;
           (v = __hip_atomic_load(wordBuf, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) != want;)
        torn |= v != old;
      if (torn) atomicAdd(stale + 1, 1ull);
    }
    const uint32_t last =
        __hip_atomic_load(recvBuf + n - 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint32_t first = __hip_atomic_load(recvBuf, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (last != (uint32_t)r || first != (uint32_t)r) atomicAdd(stale, 1ull);
    __hip_atomic_store(peerAck, (uint32_t)r, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

int run_test(int rank, int nranks, const ccoUniqueId& uid) {
  g_rank = rank;
  int ndev = 0;
  HIP_CHECK(hipGetDeviceCount(&ndev));
  HIP_CHECK(hipSetDevice(rank % ndev));
  ccoComm* comm = nullptr;
  if (ccoCommCreate(uid, nranks, rank, PER_RANK_VMM_SIZE, &comm) != 0) return 1;
  void *s = nullptr, *d = nullptr, *w = nullptr, *a = nullptr;
  if (ccoMemAlloc(comm, BYTES, &s) || ccoMemAlloc(comm, BYTES, &d) ||
      ccoMemAlloc(comm, BYTES, &w) || ccoMemAlloc(comm, BYTES, &a))
    return 1;
  HIP_CHECK(hipMemset(s, 0, BYTES));
  HIP_CHECK(hipMemset(d, 0, BYTES));
  HIP_CHECK(hipMemset(w, 0, BYTES));
  HIP_CHECK(hipMemset(a, 0, BYTES));
  HIP_CHECK(hipDeviceSynchronize());
  ccoWindow_t sw = nullptr, rw = nullptr, ww = nullptr, aw = nullptr;
  if (ccoWindowRegister(comm, s, BYTES, &sw) || ccoWindowRegister(comm, d, BYTES, &rw) ||
      ccoWindowRegister(comm, w, BYTES, &ww) || ccoWindowRegister(comm, a, BYTES, &aw))
    return 1;
  ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.sdmaQueueCount = 1;
  reqs.gdaConnectionType = CCO_GDA_CONNECTION_NONE;
  reqs.gdaContextCount = 0;
  reqs.gdaSignalCount = 0;
  reqs.gdaCounterCount = 0;
  ccoDevComm dc{};
  if (ccoDevCommCreate(comm, &reqs, &dc) != 0) return 1;
  int fails = 0;
  if (dc.sdma.sdmaNumQueue == 0)
    printf("[rank %d] SKIP: no SDMA queues (set MORI_ENABLE_SDMA=1)\n", rank);
  const int rounds = getenv("ORDER_ROUNDS") ? atoi(getenv("ORDER_ROUNDS")) : 2000;
  unsigned long long* stale = nullptr;
  HIP_CHECK(hipMalloc(&stale, 16));
  for (int mode = 0; mode < 2 && dc.sdma.sdmaNumQueue > 0; mode++) {
    HIP_CHECK(hipMemset(stale, 0, 16));
    HIP_CHECK(hipMemset(d, 0, BYTES));
    HIP_CHECK(hipMemset(w, 0, BYTES));
    HIP_CHECK(hipMemset(a, 0, BYTES));
    HIP_CHECK(hipDeviceSynchronize());
    ccoBarrierAll(comm);
    if (rank == 0)
      Sender<<<1, 256>>>(sw, rw, ww, aw, dc, static_cast<uint32_t*>(s), static_cast<uint64_t*>(w),
                         static_cast<uint32_t*>(a), rounds, mode);
    else if (rank == 1)
      Receiver<<<1, 64>>>(aw, dc, static_cast<const uint32_t*>(d), static_cast<const uint64_t*>(w),
                          rounds, mode, stale);
    HIP_CHECK(hipDeviceSynchronize());
    ccoBarrierAll(comm);
    if (rank == 1) {
      unsigned long long st[2] = {};
      HIP_CHECK(hipMemcpy(st, stale, 16, hipMemcpyDeviceToHost));
      const char* what = mode == 0 ? "put+signal" : "put, then ready-word put";
      printf("[rank 1] %s: %llu of %d rounds saw stale data after the %s", what, st[0], rounds,
             mode == 0 ? "signal" : "ready word");
      if (mode == 1) printf(", %llu saw the word half-written", st[1]);
      printf("\n");
      fflush(stdout);
      fails += st[0] != 0 || st[1] != 0;
    }
  }
  HIP_CHECK(hipFree(stale));
  ccoBarrierAll(comm);
  ccoDevCommDestroy(comm, &dc);
  for (auto win : {aw, ww, rw, sw}) ccoWindowDeregister(comm, win);
  for (void* p : {a, w, d, s}) ccoMemFree(comm, p);
  ccoCommDestroy(comm);
  printf("[rank %d] %s\n", rank, fails ? "FAILED" : "PASSED");
  fflush(stdout);
  return fails ? 1 : 0;
}

int main(int argc, char** argv) {
  return ccoTestMain(argc, argv, "CCO SDMA signal order", "/tmp/cco_sdma_signal_order_uid", 19892);
}
