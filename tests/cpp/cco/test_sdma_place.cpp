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

// ccoSdma placement and ccoSdmaPoster, rank 0 toward peer 1 (gfx9: CONST_FILL and FENCE packets).
//   runs:   each case places one run through a poster on an idle queue; the ring between
//           committedWptr before and after must parse into known packets, two or more.
//   data:   the copies, CONST_FILL values (a dword, and a 64-bit word as two) and FENCE values
//           land at peer 1.
//   shared: several waves post COPY+FENCE runs through their own posters on one queue while
//           another wave puts on it, past the ring end; every copy and the last FENCE of each
//           wave land.
#include <string>

#include "cco_test_harness.hpp"

static const size_t PER_RANK_VMM_SIZE = 256ULL * 1024 * 1024;
static const size_t BUF = 8ULL << 20;

using namespace mori::cco;

enum Case : int {
  kCopyHalves,     // a lone COPY as two
  kFenceNop,       // a lone FENCE with a NOP behind it
  kCopyFillFence,  // COPY, CONST_FILL, FENCE
  kFill64Fence,    // two CONST_FILLs (a 64-bit word), FENCE
  kNumCases
};
static const char* kNames[kNumCases] = {"copy-halves", "fence+nop", "copy+fill+fence",
                                        "fill64+fence"};

// Flag words at peer 1 (u32 index into the flag window).
constexpr int kFlagFill32 = 0, kFlagFill64 = 2, kFlagFence = 4;  // fences: 4 + case
constexpr uint32_t kFill32 = 0x5a5a1234u, kFence = 0x0f0f0f0fu;
constexpr uint64_t kFill64 = 0x1122334455667788ull;
// Copy destinations per case, and the shared test's slots.
constexpr size_t kCaseBytes = 64 * 1024;
constexpr size_t kSharedBase = 1 << 20;
constexpr int kWaves = 4, kRuns = 1600;  // 4 * 1600 runs of 44 B: past the 256 KB ring
constexpr size_t kSlot = 1024;           // bytes a wave copies per run
constexpr int kPutRounds = 256;

__device__ __forceinline__ uint64_t Committed(ccoSdmaQueueDeviceHandle* q) {
  return __hip_atomic_load(impl::global(q)->committedWptr, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT) &
         ~CCO_SDMA_RINGING;
}

// Packet length from its header, or 0 if unknown.
__device__ uint32_t PacketBytes(uint32_t h, uint32_t next) {
  const uint32_t op = h & 0xff;
  if (op == 0) return 4;  // NOP
  if (op == CCO_SDMA_OP_COPY) return sizeof(CCO_SDMA_PKT_COPY_LINEAR);
  if (op == CCO_SDMA_OP_FENCE) return sizeof(CCO_SDMA_PKT_FENCE);
  if (op == CCO_SDMA_OP_CONST_FILL) return sizeof(CCO_SDMA_PKT_CONST_FILL);
  return 0;
}

// out: [0] packets, [1] bytes walked, [2] run bytes, [3] first unknown header (0 if none)
__global__ void RunCase(ccoWindow_t send, ccoWindow_t recv, ccoWindow_t flag, ccoDevComm dc, int c,
                        uint64_t* out) {
  if (threadIdx.x != 0) return;
  ccoSdma sdma{dc};
  ccoSdmaQueueDeviceHandle* q = sdma.queueHandle(1, 0);
  uint32_t* ring = ccoSdma::ring(q);
  void* dst = ccoGetLsaPeerPtr(recv, 1, c * kCaseBytes);
  void* src = ccoGetLocalPtr(send, c * kCaseBytes);
  ccoSdmaPoster p{};
  p.open(q);
  const uint64_t before = Committed(q);
  uint64_t at = 0;
  switch (c) {
    case kCopyHalves:
      at = p.reserve(2 * CCO_SDMA_COPY_BYTES, q);
      ccoSdma::placeCopyHalves(ring, at, dst, src, kCaseBytes);
      break;
    case kFenceNop:
      at = p.reserve(CCO_SDMA_FENCE_BYTES + CCO_SDMA_NOP_BYTES, q);
      ccoSdma::placeFence(ring, at, ccoGetLsaPeerPtr(flag, 1, (kFlagFence + c) * 4), kFence);
      ccoSdma::placeNop(ring, at + CCO_SDMA_FENCE_BYTES);
      break;
    case kCopyFillFence:
      at = p.reserve(CCO_SDMA_COPY_BYTES + CCO_SDMA_FILL_BYTES + CCO_SDMA_FENCE_BYTES, q);
      ccoSdma::placeCopy(ring, at, dst, src, kCaseBytes);
      ccoSdma::placeFill32(ring, at + CCO_SDMA_COPY_BYTES,
                           ccoGetLsaPeerPtr(flag, 1, kFlagFill32 * 4), kFill32);
      ccoSdma::placeFence(ring, at + CCO_SDMA_COPY_BYTES + CCO_SDMA_FILL_BYTES,
                          ccoGetLsaPeerPtr(flag, 1, (kFlagFence + c) * 4), kFence + 1);
      break;
    case kFill64Fence:
      at = p.reserve(2 * CCO_SDMA_FILL_BYTES + CCO_SDMA_FENCE_BYTES, q);
      ccoSdma::placeFill32(ring, at, ccoGetLsaPeerPtr(flag, 1, kFlagFill64 * 4),
                           static_cast<uint32_t>(kFill64));
      ccoSdma::placeFill32(ring, at + CCO_SDMA_FILL_BYTES,
                           ccoGetLsaPeerPtr(flag, 1, (kFlagFill64 + 1) * 4),
                           static_cast<uint32_t>(kFill64 >> 32));
      ccoSdma::placeFence(ring, at + 2 * CCO_SDMA_FILL_BYTES,
                          ccoGetLsaPeerPtr(flag, 1, (kFlagFence + c) * 4), kFence + 2);
      break;
  }
  ccoSdmaPublishStores();
  p.publish();
  sdma.quietQueue<ccoCoopThread>(1, 0);
  const uint64_t after = Committed(q);
  uint64_t walk = before, n = 0, bad = 0;
  while (walk < after) {
    const uint32_t h = ring[(walk / 4) & (CCO_SDMA_RING_DWORDS - 1)];
    const uint32_t len = PacketBytes(h, ring[(walk / 4 + 3) & (CCO_SDMA_RING_DWORDS - 1)]);
    if (len == 0) {
      bad = h | (1ull << 63);
      break;
    }
    walk += len;
    n++;
  }
  out[0] = n;
  out[1] = walk - before;
  out[2] = after - before;
  out[3] = bad;
}

// Waves 0..kWaves-1: kRuns runs of COPY + FENCE (run r writes r + 1 to the wave's word) through
// their own posters. Wave kWaves: puts with the chain's own path on the same queue.
__global__ void SharedQueue(ccoWindow_t send, ccoWindow_t recv, ccoWindow_t flag, ccoDevComm dc) {
  const int wave = threadIdx.x / warpSize;
  if ((threadIdx.x & (warpSize - 1)) != 0) return;
  ccoSdma sdma{dc};
  ccoSdmaQueueDeviceHandle* q = sdma.queueHandle(1, 0);
  uint32_t* ring = ccoSdma::ring(q);
  if (wave == kWaves) {
    for (int r = 0; r < kPutRounds; ++r) {
      const size_t off = kSharedBase + (kWaves * kRuns + r) * kSlot;
      sdma.put<ccoCoopThread, false, false>(1, recv, off, send, off, kSlot, 0);
    }
    return;
  }
  ccoSdmaPoster p{};
  p.open(q);
  void* word = ccoGetLsaPeerPtr(flag, 1, (16 + wave) * 4);
  for (int r = 0; r < kRuns; ++r) {
    const size_t off = kSharedBase + (wave * kRuns + r) * kSlot;
    const uint64_t at = p.reserve(CCO_SDMA_COPY_BYTES + CCO_SDMA_FENCE_BYTES, q);
    ccoSdma::placeCopy(ring, at, ccoGetLsaPeerPtr(recv, 1, off), ccoGetLocalPtr(send, off), kSlot);
    ccoSdma::placeFence(ring, at + CCO_SDMA_COPY_BYTES, word, static_cast<uint32_t>(r + 1));
    ccoSdmaPublishStores();
    p.publish();
  }
}

__global__ void Drain(ccoDevComm dc) {
  ccoSdma sdma{dc};
  if (threadIdx.x == 0) sdma.quietQueue<ccoCoopThread>(1, 0);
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
  if (ccoMemAlloc(comm, BUF, &s) || ccoMemAlloc(comm, BUF, &d) || ccoMemAlloc(comm, 4096, &f))
    return fail("MemAlloc");
  std::vector<uint8_t> pat(BUF);
  for (size_t i = 0; i < BUF; i++) pat[i] = static_cast<uint8_t>(i * 7 + 3 * rank + 1);
  HIP_CHECK(hipMemcpy(s, pat.data(), BUF, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d, 0, BUF));
  HIP_CHECK(hipMemset(f, 0, 4096));
  ccoWindow_t sw = nullptr, rw = nullptr, fw = nullptr;
  if (ccoWindowRegister(comm, s, BUF, &sw) || ccoWindowRegister(comm, d, BUF, &rw) ||
      ccoWindowRegister(comm, f, 4096, &fw))
    return fail("WindowRegister");
  ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.sdmaQueueCount = 2;
  reqs.gdaConnectionType = CCO_GDA_CONNECTION_NONE;
  reqs.gdaContextCount = 0;
  reqs.gdaSignalCount = 0;
  reqs.gdaCounterCount = 0;
  ccoDevComm dc{};
  if (ccoDevCommCreate(comm, &reqs, &dc) != 0) return fail("DevCommCreate");
  int fails = 0;
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, rank % ndev));
  const bool gfx9 = std::string(prop.gcnArchName).rfind("gfx9", 0) == 0;
  ccoBarrierAll(comm);
  if (!gfx9) {
    printf("[rank %d] %s: the WRITE and FENCE packets are gfx9 only\n", rank, prop.gcnArchName);
  } else if (dc.sdma.sdmaNumQueue == 0) {
    printf("[rank %d] SKIP: no SDMA queues (set MORI_ENABLE_SDMA=1)\n", rank);
  } else {
    if (rank == 0) {
      printf("[rank 0] sdmaPairedEngines=%u\n", dc.sdma.sdmaPairedEngines);
      uint64_t* out = nullptr;
      HIP_CHECK(hipMalloc(&out, 64));
      for (int c = 0; c < kNumCases; c++) {
        RunCase<<<1, 64>>>(sw, rw, fw, dc, c, out);
        HIP_CHECK(hipDeviceSynchronize());
        uint64_t o[4];
        HIP_CHECK(hipMemcpy(o, out, sizeof(o), hipMemcpyDeviceToHost));
        const bool ok = o[3] == 0 && o[1] == o[2] && o[0] >= 2;
        fails += !ok;
        printf("[rank 0] %-18s packets=%lu run=%luB %s%s\n", kNames[c], o[0], o[2],
               ok ? "PASS" : "FAIL", o[3] ? " (unknown header)" : "");
      }
      HIP_CHECK(hipFree(out));
      SharedQueue<<<1, (kWaves + 1) * 64>>>(sw, rw, fw, dc);
      HIP_CHECK(hipDeviceSynchronize());
      Drain<<<1, 64>>>(dc);
      HIP_CHECK(hipDeviceSynchronize());
      fflush(stdout);
    }
    ccoBarrierAll(comm);
    if (rank == 1) {
      // Every byte rank 0 copied, from its pattern; the immediates; each wave's last FENCE.
      std::vector<uint8_t> got(BUF);
      HIP_CHECK(hipMemcpy(got.data(), d, BUF, hipMemcpyDeviceToHost));
      auto check = [&](const char* what, size_t base, size_t n) {
        for (size_t i = base; i < base + n; i++)
          if (got[i] != static_cast<uint8_t>(i * 7 + 1)) {
            printf("[rank 1] %s: data mismatch at %zu\n", what, i);
            fails++;
            return;
          }
      };
      check("copy-halves", kCopyHalves * kCaseBytes, kCaseBytes);
      check("copy+fill+fence", kCopyFillFence * kCaseBytes, kCaseBytes);
      check("shared", kSharedBase, (kWaves * kRuns + kPutRounds) * kSlot);
      uint32_t words[32];
      HIP_CHECK(hipMemcpy(words, f, sizeof(words), hipMemcpyDeviceToHost));
      uint64_t w64 = words[kFlagFill64] | (uint64_t(words[kFlagFill64 + 1]) << 32);
      const uint32_t* fence = words + kFlagFence;  // one word per case
      const bool imm = words[kFlagFill32] == kFill32 && w64 == kFill64 &&
                       fence[kFenceNop] == kFence && fence[kCopyFillFence] == kFence + 1 &&
                       fence[kFill64Fence] == kFence + 2;
      fails += !imm;
      printf("[rank 1] fill32=%#x fill64=%#lx fences=%#x/%#x/%#x %s\n", words[kFlagFill32], w64,
             fence[kFenceNop], fence[kCopyFillFence], fence[kFill64Fence], imm ? "PASS" : "FAIL");
      for (int w = 0; w < kWaves; w++) {
        if (words[16 + w] != static_cast<uint32_t>(kRuns)) {
          printf("[rank 1] shared: wave %d fence %u, want %d\n", w, words[16 + w], kRuns);
          fails++;
        }
      }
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
  return ccoTestMain(argc, argv, "CCO SDMA placement", "/tmp/cco_sdma_place_uid", 19893);
}
