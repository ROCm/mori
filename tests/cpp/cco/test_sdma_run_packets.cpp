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

// Every SDMA run holds at least two packets (see the layout comment in cco.hpp). Each case makes
// one API call on an idle queue toward peer 1, then decodes the ring between committedWptr before
// and after: the run must parse exactly into known packets, and there must be two or more. A lone
// put must be two COPYs, or one if it is under 32 B, so a small word lands in one write. The
// copies themselves are checked too.
#include "cco_test_harness.hpp"

static const size_t PER_RANK_VMM_SIZE = 256ULL * 1024 * 1024;
static const size_t BUF = 4ULL << 20;

using namespace mori::cco;

enum Case : int {
  kPut,        // one lane, no signal
  kPutTiny,    // one lane, no signal, one byte
  kPutWord,    // one lane, no signal, 8 B
  kPutSignal,  // one lane, remote signal
  kPutAgg,     // one lane, Aggregate, then commit
  kPut2D,      // one rectangle of several rows
  kPut2DRow,   // one rectangle of one row
  kPut2DTiny,  // one rectangle too small to split
  kWait,       // engine-side wait alone (the flag is already set)
  kBroadcast,  // broadcast without signals
  kNumCases
};
static const char* kNames[kNumCases] = {"put",         "put-1B",      "put-8B",    "put+signal",
                                        "put-agg",     "put2d",       "put2d-row", "put2d-4B",
                                        "postWaitMem", "putBroadcast"};
// Linear COPYs the run must hold (-1: not checked).
static const int kCopies[kNumCases] = {2, 1, 1, -1, 2, -1, -1, -1, -1, -1};

__device__ __forceinline__ uint64_t Committed(const ccoDevComm& dc) {
  ccoSdmaQueueDeviceHandle* sh = *impl::global(dc.sdma.deviceHandles + 1 * dc.sdma.sdmaNumQueue);
  return __hip_atomic_load(sh->committedWptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) &
         ~CCO_SDMA_RINGING;
}

// Packet length from its header, or 0 if unknown.
__device__ uint32_t PacketBytes(uint32_t h) {
  const uint32_t op = h & 0xff, sub = (h >> 8) & 0xff;
  if (op == 0) return 4;  // NOP
  if (op == CCO_SDMA_OP_ATOMIC) return sizeof(CCO_SDMA_PKT_ATOMIC);
  if (op == CCO_SDMA_OP_POLL_REGMEM) return sizeof(CCO_SDMA_PKT_POLL_REGMEM);
  if (op == CCO_SDMA_OP_COPY && (sub == CCO_SDMA_SUBOP_COPY_LINEAR_LARGE_SUB_WINDOW ||
                                 sub == CCO_SDMA_SUBOP_COPY_LINEAR_RECT))
    return sizeof(ccoSdmaCopy2DPacket);  // gfx9 large sub-window, gfx12.5 linear rect
  if (op == CCO_SDMA_OP_COPY && sub == 0) {
    CCO_SDMA_PKT_COPY_BROADCAST b;
    b.HEADER_UNION.DW_0_DATA = h;
    return b.HEADER_UNION.broadcast ? sizeof(CCO_SDMA_PKT_COPY_BROADCAST)
                                    : sizeof(CCO_SDMA_PKT_COPY_LINEAR);
  }
  return 0;
}

// out: [0] packets, [1] bytes walked, [2] run bytes, [3] first unknown header (0 if none),
// [4] linear COPYs
__global__ void RunCase(ccoWindow_t send, ccoWindow_t recv, ccoWindow_t flag, ccoDevComm dc, int c,
                        uint64_t* out) {
  if (threadIdx.x != 0) return;
  ccoSdma sdma{dc};
  const uint64_t before = Committed(dc);
  switch (c) {
    case kPut:
      sdma.put(1, recv, 0, send, 0, 64 * 1024, 0);
      break;
    case kPutTiny:
      sdma.put(1, recv, 0, send, 0, 1, 0);
      break;
    case kPutWord:
      sdma.put(1, recv, 0, send, 0, 8, 0);
      break;
    case kPutSignal:
      sdma.put<ccoCoopThread, false, true>(1, recv, 0, send, 0, 64 * 1024, 0);
      break;
    case kPutAgg:
      sdma.put<ccoCoopThread, false, false, ccoSdmaOptFlagsAggregate>(1, recv, 0, send, 0,
                                                                      64 * 1024, 0);
      sdma.commit<ccoCoopThread>(1, 0);
      break;
    case kPut2D:
      sdma.put2d(1, recv, 0, 2048, send, 0, 2048, 1024, 16, 0);
      break;
    case kPut2DRow:
      sdma.put2d(1, recv, 0, 8192, send, 0, 8192, 4096, 1, 0);
      break;
    case kPut2DTiny:
      sdma.put2d(1, recv, 0, 64, send, 0, 64, 4, 1, 0);
      break;
    case kWait:
      sdma.postWaitMem(1, 0, flag, 0, 1u);
      break;
    case kBroadcast:
      sdma.putBroadcast(1, recv, 0, 1, recv, 1 << 20, send, 0, 64 * 1024, 0);
      break;
  }
  sdma.quiet<ccoCoopThread>(1);
  const uint64_t after = Committed(dc);
  ccoSdmaQueueDeviceHandle* sh = *impl::global(dc.sdma.deviceHandles + 1 * dc.sdma.sdmaNumQueue);
  const uint32_t* ring = sh->queueBuf;
  uint64_t at = before, n = 0, bad = 0, copies = 0;
  while (at < after) {
    const uint32_t h = ring[(at / 4) & (CCO_SDMA_QUEUE_SIZE / 4 - 1)];
    const uint32_t len = PacketBytes(h);
    if (len == 0) {
      bad = h | (1ull << 63);
      break;
    }
    copies += (h & 0xffff) == CCO_SDMA_OP_COPY && len == sizeof(CCO_SDMA_PKT_COPY_LINEAR);
    at += len;
    n++;
  }
  out[0] = n;
  out[1] = at - before;
  out[2] = after - before;
  out[3] = bad;
  out[4] = copies;
}

int run_test(int rank, int nranks, const ccoUniqueId& uid) {
  g_rank = rank;
  int ndev = 0;
  HIP_CHECK(hipGetDeviceCount(&ndev));
  HIP_CHECK(hipSetDevice(rank % ndev));
  if (nranks < 2) {
    printf("[rank %d] needs 2 ranks\n", rank);
    return 1;
  }
  auto fail = [&](const char* what) {
    fprintf(stderr, "[rank %d] %s failed\n", rank, what);
    return 1;
  };
  ccoComm* comm = nullptr;
  if (ccoCommCreate(uid, nranks, rank, PER_RANK_VMM_SIZE, &comm) != 0) return fail("CommCreate");
  void *s = nullptr, *d = nullptr, *f = nullptr;
  if (ccoMemAlloc(comm, BUF, &s) || ccoMemAlloc(comm, BUF, &d) || ccoMemAlloc(comm, BUF, &f))
    return fail("MemAlloc");
  std::vector<uint8_t> pat(BUF);
  for (size_t i = 0; i < BUF; i++) pat[i] = static_cast<uint8_t>(i * 7 + rank);
  HIP_CHECK(hipMemcpy(s, pat.data(), BUF, hipMemcpyHostToDevice));
  const uint32_t one = 1;
  HIP_CHECK(hipMemcpy(f, &one, 4, hipMemcpyHostToDevice));  // postWaitMem passes at once
  ccoWindow_t sw = nullptr, rw = nullptr, fw = nullptr;
  if (ccoWindowRegister(comm, s, BUF, &sw) || ccoWindowRegister(comm, d, BUF, &rw) ||
      ccoWindowRegister(comm, f, BUF, &fw))
    return fail("WindowRegister");
  ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.sdmaQueueCount = 1;
  reqs.gdaConnectionType = CCO_GDA_CONNECTION_NONE;
  reqs.gdaContextCount = 0;
  reqs.gdaSignalCount = 0;
  reqs.gdaCounterCount = 0;
  ccoDevComm dc{};
  if (ccoDevCommCreate(comm, &reqs, &dc) != 0) return fail("DevCommCreate");
  int fails = 0;
  if (dc.sdma.sdmaNumQueue == 0) {
    printf("[rank %d] SKIP: no SDMA queues (set MORI_ENABLE_SDMA=1)\n", rank);
  } else if (rank == 0) {
    uint64_t* out = nullptr;
    HIP_CHECK(hipMalloc(&out, 64));
    for (int c = 0; c < kNumCases; c++) {
      RunCase<<<1, 64>>>(sw, rw, fw, dc, c, out);
      HIP_CHECK(hipDeviceSynchronize());
      uint64_t o[5];
      HIP_CHECK(hipMemcpy(o, out, sizeof(o), hipMemcpyDeviceToHost));
      const bool copiesOk = kCopies[c] < 0 || o[4] == static_cast<uint64_t>(kCopies[c]);
      const bool ok = o[3] == 0 && o[1] == o[2] && o[0] >= 2 && copiesOk;
      fails += !ok;
      printf("[rank 0] %-13s packets=%lu copies=%lu run=%luB %s%s%s\n", kNames[c], o[0], o[4], o[2],
             ok ? "PASS" : "FAIL", o[3] ? " (unknown header)" : "",
             copiesOk ? "" : " (copy count)");
      fflush(stdout);
    }
    HIP_CHECK(hipFree(out));
  }
  ccoBarrierAll(comm);
  if (rank == 1 && dc.sdma.sdmaNumQueue > 0) {
    // The last copy into us was the broadcast's: 64 KB at 0 and at 1 MB, from rank 0's pattern.
    std::vector<uint8_t> got(BUF);
    HIP_CHECK(hipMemcpy(got.data(), d, BUF, hipMemcpyDeviceToHost));
    for (size_t base : {size_t{0}, size_t{1} << 20})
      for (size_t i = 0; i < 64 * 1024; i++)
        if (got[base + i] != static_cast<uint8_t>(i * 7 + 0)) {
          printf("[rank 1] broadcast data mismatch at %zu+%zu\n", base, i);
          fails++;
          break;
        }
  }
  ccoBarrierAll(comm);
  ccoDevCommDestroy(comm, &dc);
  ccoWindowDeregister(comm, fw);
  ccoWindowDeregister(comm, rw);
  ccoWindowDeregister(comm, sw);
  ccoMemFree(comm, f);
  ccoMemFree(comm, d);
  ccoMemFree(comm, s);
  ccoCommDestroy(comm);
  printf("[rank %d] %s\n", rank, fails ? "FAILED" : "PASSED");
  fflush(stdout);
  return fails ? 1 : 0;
}

int main(int argc, char** argv) {
  return ccoTestMain(argc, argv, "CCO SDMA run packets", "/tmp/cco_sdma_run_packets_uid", 19891);
}
