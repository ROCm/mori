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

// M2N P0 substrate proof: the staged copy, completion signalling and slot reuse
// that staged DIRECT is built on, over CCO alone.
//
// Ranks [0, S) only send and ranks [S, N) only receive, as M2N's disjoint meshes
// do. Each (sender, receiver) pair runs --channels independent channels, one
// block on each side, over a ring of --slots staging slots of --chunk-bytes in
// the receiver's window. For every chunk:
//   sender    waits until credit[k] reaches the slot's round (the receiver freed it);
//             on GDA, also waits for the put that last read its source slot;
//             writes the chunk into its own staging slot (the producer);
//             LSA:  copies it into the peer's slot over XGMI, drains its stores,
//                   releases at system scope and adds 1 to the peer's ready[k];
//             SDMA: releases at system scope, then posts the copy on the
//                   channel's queue with a trailing remote signal;
//             GDA:  releases at system scope, then puts the chunk with a fused
//                   ccoGda_WindowSignalAdd on the peer's ready[k].
//   receiver  polls ready[k] until it reaches round + 1 (LSA, GDA) or the SDMA
//             signal of (sender, queue) until it reaches chunk + 1, acquires at
//             system scope, checks every word, then adds 1 to the sender's
//             credit[k].
// The window counters are monotonic and sit in its control area, where
// readSignal and waitSignal never look. A credit follows the receiver's check
// of the slot's last chunk, so on SDMA it also proves the engine is done
// reading that source slot. Every counter wait is bounded by --timeout-ms and
// raises the rank's abort flag when it expires. CCO has no timed form of
// ccoGda::wait, ccoGda::flush or ccoSdma::quietQueue: a block that stopped
// skips the final drains, but a NIC that never completes a put can still hang
// the in-loop ccoGda::wait.
//
// Launch modes (MORI_SOCKET_IFNAME selects the rendezvous interface):
//   one node, one process per GPU:  test_m2n_substrate [nranks] [flags]
//   mpirun, when built with MPI:    mpirun -np N test_m2n_substrate [flags]
//   one process per rank, no MPI:   --gen-uid IFACE PORT FILE once, then
//                                   --rank R --world N --uid-file FILE [flags]
//   one process per node, a thread and a communicator per GPU:
//                                   --threads G [--rank FIRST --world N
//                                   --uid-file FILE] [flags]
//
// Flags: --senders S (default N/2), --channels C, --slots K (<= 16),
//   --chunk-bytes B, --iters I, --transport auto|lsa|sdma|gda, --pattern all|pair,
//   --consumer-load plain|system, --timeout-ms T, --producer-delay-us U,
//   --receiver-delay-us U, --late-rank R --late-ms M, --missing-rank R,
//   --stale-iter I (sender 0 skips producing chunk I to receiver S, which must
//   report it), --rounds R (R window register/run/free cycles on one communicator).
// Transports: auto is LSA on the node and GDA across nodes; sdma is SDMA on
// the node and GDA across nodes, and sets MORI_ENABLE_SDMA=1 unless it is set;
// gda reaches every peer through the NIC, the node's own over loopback.

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>

#include "cco_test_harness.hpp"
#include "mori/cco/cco_scale_out.hpp"

using namespace mori::cco;

namespace {

constexpr int kMaxSlots = 16;
constexpr int kBlockThreads = 512;
constexpr unsigned long long kNone = ~0ull;

enum Transport : int { kAuto = 0, kLsa = 1, kSdma = 2, kGda = 3 };
enum Path : int { kPathLsa = 0, kPathSdma = 1, kPathGda = 2 };
enum ConsumerLoad : int { kPlain = 0, kSystemScope = 1 };

struct Config {
  int senders = 0;  // 0: half the ranks
  int channels = 1;
  int slots = 4;
  uint64_t chunkBytes = 1 << 20;
  int iters = 256;
  int transport = kAuto;
  bool pairOnly = false;
  int consumerLoad = kPlain;
  int timeoutMs = 10000;
  int producerDelayUs = 0;
  int receiverDelayUs = 0;
  int lateRank = -1;
  int lateMs = 0;
  int missingRank = -1;
  int staleIter = -1;
  int threads = 0;
  int rounds = 1;   // window register/run/free cycles on one communicator
  int churnMb = 0;  // after each round, this much new memory, checked for stray writes
};
// Parsed in main before any rank starts; read-only afterwards.
Config g_cfg;

struct ChannelResult {
  unsigned long long chunks;
  unsigned long long mismatches;
  unsigned long long firstBadIter;
  unsigned long long firstBadWord;
  unsigned long long timedOut;
  unsigned long long aborted;
  unsigned long long stuckIter;
  unsigned long long startTick;
  unsigned long long endTick;
  unsigned long long waitTicks;
};

struct Args {
  ccoDevComm devComm;
  ccoWindow_t win;
  char* local;
  int rank;
  int senders;
  int channels;
  int slots;
  int iters;
  int transport;
  int pairOnly;
  int consumerLoad;
  int staleIter;
  uint64_t chunkBytes;
  uint64_t sendBase;
  uint64_t readyBase;
  uint64_t creditBase;
  uint64_t timeoutTicks;
  uint64_t producerDelayTicks;
  uint64_t receiverDelayTicks;
  ChannelResult* results;
  int* abortFlag;
  uint64_t round;  // folded into every pattern, so a stale round never verifies
};

// Chunk (peer, channel, slot) of a window area, indexed by world rank so every
// rank registers the same size.
__host__ __device__ inline uint64_t ChunkIndex(const Args& a, int peer, int ch, int k) {
  return (static_cast<uint64_t>(peer) * a.channels + ch) * a.slots + k;
}

__host__ __device__ inline uint64_t Pattern(int src, int dst, int ch, uint64_t iter,
                                            uint64_t word) {
  uint64_t x = (static_cast<uint64_t>(src) << 40) ^ (static_cast<uint64_t>(dst) << 20) ^
               static_cast<uint64_t>(ch);
  x ^= (iter + 1) * 0x9E3779B97F4A7C15ull;
  x ^= (word + 1) * 0xD1B54A32D192ED03ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

__host__ __device__ inline int PathTo(int transport, const ccoDevComm& dc, int peer) {
  const int lsaRank = peer - dc.myNodeStart;
  const bool sameNode = lsaRank >= 0 && lsaRank < dc.lsaSize;
  if (transport == kGda || !sameNode) return kPathGda;
  return transport == kSdma ? kPathSdma : kPathLsa;
}

// Polls a monotonic counter until it reaches `target`. Returns false when the
// wait expires, raising the rank's abort flag, or when another block raised it.
__device__ bool WaitCounter(uint64_t* counter, uint64_t target, const Args& a, ChannelResult& r,
                            int iter) {
  const uint64_t t0 = wall_clock64();
  while (__hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
    if (__hip_atomic_load(a.abortFlag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
      r.aborted = 1;
      r.stuckIter = iter;
      return false;
    }
    if (wall_clock64() - t0 > a.timeoutTicks) {
      __hip_atomic_store(a.abortFlag, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      r.timedOut = 1;
      r.stuckIter = iter;
      return false;
    }
    __builtin_amdgcn_s_sleep(1);
  }
  r.waitTicks += wall_clock64() - t0;
  return true;
}

__device__ void Delay(uint64_t maxTicks, uint64_t salt) {
  if (maxTicks == 0) return;
  const uint64_t ticks = Pattern(0, 0, 0, salt, 0) % (maxTicks + 1);
  const uint64_t t0 = wall_clock64();
  while (wall_clock64() - t0 < ticks) __builtin_amdgcn_s_sleep(2);
}

template <mori::core::ProviderType P>
__global__ void __launch_bounds__(kBlockThreads) SenderKernel(Args a) {
  const int tid = threadIdx.x;
  const int ch = blockIdx.x % a.channels;
  const int dst = a.senders + (a.pairOnly ? a.rank : static_cast<int>(blockIdx.x) / a.channels);
  const int path = PathTo(a.transport, a.devComm, dst);
  const int dstLsa = dst - a.devComm.myNodeStart;
  const uint64_t words = a.chunkBytes / sizeof(uint64_t);
  ChannelResult& r = a.results[blockIdx.x];
  ccoGda<P> gda{a.devComm, ch};
  ccoGdaRequest_t reqs[kMaxSlots];  // thread 0: the last put out of each source slot
#if BUILD_CCO_SDMA
  ccoSdma sdma{a.devComm};
#endif
  __shared__ int sStop;

  if (tid == 0) r.startTick = wall_clock64();
  for (int it = 0; it < a.iters; ++it) {
    const int k = it % a.slots;
    const uint64_t round = it / a.slots;
    if (tid == 0) {
      uint64_t* credit =
          reinterpret_cast<uint64_t*>(a.local + a.creditBase) + ChunkIndex(a, dst, ch, k);
      bool ok = WaitCounter(credit, round, a, r, it);
      if (ok && path == kPathGda && it >= a.slots) gda.wait(reqs[k], ccoCoopThread{});
      if (ok)
        Delay(a.producerDelayTicks, (uint64_t(a.rank) << 40) ^ (uint64_t(blockIdx.x) << 24) ^ it);
      sStop = !ok;
    }
    __syncthreads();
    if (sStop) break;

    const uint64_t srcOff = a.sendBase + ChunkIndex(a, dst, ch, k) * a.chunkBytes;
    const uint64_t recvOff = ChunkIndex(a, a.rank, ch, k) * a.chunkBytes;
    const uint64_t readyOff = a.readyBase + ChunkIndex(a, a.rank, ch, k) * sizeof(uint64_t);
    uint64_t* chunk = reinterpret_cast<uint64_t*>(a.local + srcOff);
    const bool stale = it == a.staleIter && a.rank == 0 && blockIdx.x == 0;
    if (!stale) {
      for (uint64_t w = tid; w < words; w += blockDim.x)
        chunk[w] = Pattern(a.rank, dst, ch, it + a.round * a.iters, w);
    }

    if (path == kPathLsa) {
      __syncthreads();
      const uint4* s = reinterpret_cast<const uint4*>(chunk);
      uint4* d = reinterpret_cast<uint4*>(ccoGetLsaPeerPtr(a.win, dstLsa, recvOff));
      for (uint64_t i = tid; i < a.chunkBytes / sizeof(uint4); i += blockDim.x) d[i] = s[i];
    }
    // Every warp's stores must reach its L2 before the release below writes that
    // L2 back; __syncthreads() alone does not wait for them. (gfx12 has no
    // s_waitcnt; the helper waits on its store counter there.)
    impl::waitStoresComplete();
    __syncthreads();
    if (tid == 0) {
      // __scoped_atomic_* take clang's __MEMORY_SCOPE_* values, not HIP's:
      // __HIP_MEMORY_SCOPE_SYSTEM is 5, which newer clang reads as cluster scope.
      __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      if (path == kPathLsa) {
        uint64_t* ready = reinterpret_cast<uint64_t*>(ccoGetLsaPeerPtr(a.win, dstLsa, readyOff));
        __hip_atomic_fetch_add(ready, uint64_t{1}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      } else if (path == kPathSdma) {
#if BUILD_CCO_SDMA
        sdma.put<ccoCoopThread, /*localSignal=*/false, /*remoteSignal=*/true>(
            dstLsa, a.win, recvOff, a.win, srcOff, a.chunkBytes, ch);
#endif
      } else {
        gda.put(dst, a.win, recvOff, a.win, srcOff, a.chunkBytes,
                ccoGda_WindowSignalAdd{a.win, readyOff, 1});
        gda.flushAsync(dst, &reqs[k], ccoCoopThread{});
      }
      r.chunks = it + 1;
    }
  }
  // The drains have no timeout, so a block that stopped skips them: it has
  // already failed, and a dead peer or engine would hang it here.
  if (!sStop) {
    if (path == kPathGda && tid < warpSize) gda.flush(dst, ccoCoopWarp{});
#if BUILD_CCO_SDMA
    if (path == kPathSdma && tid == 0) sdma.quietQueue(dstLsa, ch);
#endif
  }
  if (tid == 0) r.endTick = wall_clock64();
}

template <mori::core::ProviderType P>
__global__ void __launch_bounds__(kBlockThreads) ReceiverKernel(Args a) {
  const int tid = threadIdx.x;
  const int ch = blockIdx.x % a.channels;
  const int src = a.pairOnly ? a.rank - a.senders : static_cast<int>(blockIdx.x) / a.channels;
  const int path = PathTo(a.transport, a.devComm, src);
  const int srcLsa = src - a.devComm.myNodeStart;
  const uint64_t words = a.chunkBytes / sizeof(uint64_t);
  ChannelResult& r = a.results[blockIdx.x];
  ccoGda<P> gda{a.devComm, ch};
  // SDMA counts this sender's chunks on the channel's queue, in order.
  uint64_t* sdmaSignal = nullptr;
#if BUILD_CCO_SDMA
  if (path == kPathSdma) sdmaSignal = ccoSdma{a.devComm}.signalSlot(srcLsa, ch);
#endif
  __shared__ int sStop;
  __shared__ unsigned long long sBad;
  __shared__ unsigned long long sFirstBad;

  if (tid == 0) r.startTick = wall_clock64();
  for (int it = 0; it < a.iters; ++it) {
    const int k = it % a.slots;
    const uint64_t round = it / a.slots;
    if (tid == 0) {
      uint64_t* ready =
          reinterpret_cast<uint64_t*>(a.local + a.readyBase) + ChunkIndex(a, src, ch, k);
      sStop = sdmaSignal ? !WaitCounter(sdmaSignal, uint64_t(it) + 1, a, r, it)
                         : !WaitCounter(ready, round + 1, a, r, it);
      sBad = 0;
      sFirstBad = kNone;
    }
    __syncthreads();
    if (sStop) break;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);

    uint64_t* chunk =
        reinterpret_cast<uint64_t*>(a.local + ChunkIndex(a, src, ch, k) * a.chunkBytes);
    unsigned long long bad = 0, first = kNone;
    // Four independent 16-byte loads per thread before any compare: one block
    // checks the whole chunk, and one load at a time would leave it
    // latency-bound well below the link.
    constexpr int kUnroll = 4;
    const uint64_t pairs = words / 2;
    for (uint64_t base = tid; base < pairs; base += kUnroll * blockDim.x) {
      uint64_t v[kUnroll][2];
#pragma unroll
      for (int j = 0; j < kUnroll; ++j) {
        const uint64_t p = base + j * blockDim.x;
        if (p >= pairs) break;
        if (a.consumerLoad == kSystemScope) {
          v[j][0] = __hip_atomic_load(chunk + 2 * p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          v[j][1] =
              __hip_atomic_load(chunk + 2 * p + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        } else {
          const uint4 q = reinterpret_cast<const uint4*>(chunk)[p];
          v[j][0] = (uint64_t(q.y) << 32) | q.x;
          v[j][1] = (uint64_t(q.w) << 32) | q.z;
        }
      }
#pragma unroll
      for (int j = 0; j < kUnroll; ++j) {
        const uint64_t p = base + j * blockDim.x;
        if (p >= pairs) break;
        for (int h = 0; h < 2; ++h) {
          const uint64_t w = 2 * p + h;
          if (v[j][h] != Pattern(src, a.rank, ch, it + a.round * a.iters, w)) {
            ++bad;
            first = first < w ? first : w;
          }
        }
      }
    }
    if (bad) {
      atomicAdd(&sBad, bad);
      atomicMin(&sFirstBad, first);
    }
    __syncthreads();

    if (tid == 0) {
      if (sBad) {
        if (r.mismatches == 0) {
          r.firstBadIter = it;
          r.firstBadWord = sFirstBad;
        }
        r.mismatches += sBad;
      }
      Delay(a.receiverDelayTicks, (uint64_t(a.rank) << 40) ^ (uint64_t(blockIdx.x) << 24) ^ it);
      const uint64_t creditOff = a.creditBase + ChunkIndex(a, a.rank, ch, k) * sizeof(uint64_t);
      if (path == kPathGda) {
        gda.signal(src, ccoGda_WindowSignalAdd{a.win, creditOff, 1});
      } else {
        uint64_t* credit = reinterpret_cast<uint64_t*>(ccoGetLsaPeerPtr(a.win, srcLsa, creditOff));
        __hip_atomic_fetch_add(credit, uint64_t{1}, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      }
      r.chunks = it + 1;
    }
  }
  if (path == kPathGda && tid < warpSize && !sStop) gda.flush(src, ccoCoopWarp{});
  if (tid == 0) r.endTick = wall_clock64();
}

uint64_t RoundUp(uint64_t x, uint64_t to) { return (x + to - 1) / to * to; }

// A rank that fails a collective setup step leaves its peers blocked in the next
// collective, which has no timeout; in --threads mode they share this process,
// and under mpirun the job would never end. End the process instead of returning.
[[noreturn]] void SetupFailed(int rank, const char* what) {
  fprintf(stderr, "[rank %d] %s failed\n", rank, what);
  fflush(stdout);
  fflush(stderr);
  _exit(1);
}

}  // namespace

int run_test(int rank, int nranks, const ccoUniqueId& uid) {
  g_rank = rank;
  const Config& c = g_cfg;
  int numDevices = 0;
  HIP_CHECK(hipGetDeviceCount(&numDevices));
  const int dev = rank % numDevices;
  HIP_CHECK(hipSetDevice(dev));

  const int senders = c.senders > 0 ? c.senders : nranks / 2;
  const int receivers = nranks - senders;
  if (senders < 1 || receivers < 1 || (c.pairOnly && senders != receivers)) {
    fprintf(stderr, "[rank %d] bad split: %d senders, %d receivers%s\n", rank, senders, receivers,
            c.pairOnly ? " (--pattern pair needs equal sides)" : "");
    return 1;
  }
  if (c.missingRank >= nranks || c.lateRank >= nranks) {
    fprintf(stderr, "[rank %d] --missing-rank / --late-rank must name a rank below %d\n", rank,
            nranks);
    return 1;
  }
  const bool isSender = rank < senders;
  const int peers = c.pairOnly ? 1 : (isSender ? receivers : senders);
  const int blocks = peers * c.channels;
  int numCus = 0, clockKhz = 0;
  HIP_CHECK(hipDeviceGetAttribute(&numCus, hipDeviceAttributeMultiprocessorCount, dev));
  HIP_CHECK(hipDeviceGetAttribute(&clockKhz, hipDeviceAttributeWallClockRate, dev));
  if (clockKhz <= 0) clockKhz = 100000;
  // Every block spins on remote progress, so all of them must be resident. The
  // check uses the larger side on every rank: the checks above run before the
  // collective ccoCommCreate, and a rank that alone gave up there would leave
  // the others waiting in the bootstrap until it times out.
  const int maxBlocks = (c.pairOnly ? 1 : std::max(senders, receivers)) * c.channels;
  if (maxBlocks > numCus) {
    fprintf(stderr, "[rank %d] %d blocks exceed %d CUs; use fewer channels\n", rank, maxBlocks,
            numCus);
    return 1;
  }

  ccoComm* comm = nullptr;
  if (ccoCommCreate(uid, nranks, rank, 0, &comm) != 0) SetupFailed(rank, "ccoCommCreate");

  // Every round registers a fresh window, runs the protocol and frees the window
  // again; with --rounds > 1 the later windows reuse the first one's VA.
  bool allPass = true;
  std::vector<void*> churn;
  for (int round = 0; round < c.rounds; ++round) {
    if (c.rounds > 1) printf("[rank %d] round %d\n", rank, round);
    Args a{};
    a.rank = rank;
    a.round = static_cast<uint64_t>(round);
    a.senders = senders;
    a.channels = c.channels;
    a.slots = c.slots;
    a.iters = c.iters;
    a.transport = c.transport;
    a.pairOnly = c.pairOnly;
    a.consumerLoad = c.consumerLoad;
    a.staleIter = c.staleIter;
    a.chunkBytes = c.chunkBytes;
    const uint64_t numChunks = static_cast<uint64_t>(nranks) * c.channels * c.slots;
    a.sendBase = numChunks * c.chunkBytes;
    a.readyBase = 2 * a.sendBase;
    a.creditBase = a.readyBase + numChunks * sizeof(uint64_t);
    const uint64_t winBytes = RoundUp(a.creditBase + numChunks * sizeof(uint64_t), 2ull << 20);
    a.timeoutTicks = static_cast<uint64_t>(c.timeoutMs) * clockKhz;
    a.producerDelayTicks = static_cast<uint64_t>(c.producerDelayUs) * clockKhz / 1000;
    a.receiverDelayTicks = static_cast<uint64_t>(c.receiverDelayUs) * clockKhz / 1000;

    void* local = nullptr;
    if (ccoWindowRegister(comm, winBytes, &a.win, &local) != 0) {
      fprintf(stderr, "[rank %d] window of %llu B\n", rank, (unsigned long long)winBytes);
      SetupFailed(rank, "ccoWindowRegister");
    }
    a.local = static_cast<char*>(local);
    HIP_CHECK(hipMemset(local, 0, winBytes));
    HIP_CHECK(hipDeviceSynchronize());

    ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.gdaConnectionType = c.transport == kGda   ? CCO_GDA_CONNECTION_FULL
                             : c.transport == kLsa ? CCO_GDA_CONNECTION_NONE
                                                   : CCO_GDA_CONNECTION_CROSSNODE;
    reqs.gdaContextCount = std::min(c.channels, 4);
    reqs.sdmaQueueCount = c.transport == kSdma ? c.channels : 0;  // one queue per channel
    if (ccoDevCommCreate(comm, &reqs, &a.devComm) != 0) SetupFailed(rank, "ccoDevCommCreate");
    const ccoDevComm& dc = a.devComm;

    // CCO's rank-layout contract: each node's ranks are contiguous, and every node
    // has the same count. LSA peer pointers rely on it.
    const bool layoutOk = dc.lsaSize > 0 && dc.myNodeStart == rank - dc.lsaRank &&
                          nranks % dc.lsaSize == 0 && dc.myNodeStart % dc.lsaSize == 0;
    int pathPeers[3] = {};
    for (int p = 0; p < peers; ++p) {
      const int peer =
          isSender ? senders + (c.pairOnly ? rank : p) : (c.pairOnly ? rank - senders : p);
      ++pathPeers[PathTo(c.transport, dc, peer)];
    }
    printf(
        "[rank %d] GPU %d %s of %d peer(s) x %d channel(s): lsaSize %d lsaRank %d nodeStart %d, "
        "%d over LSA, %d over SDMA (%u queues/peer), %d over GDA (conn %d, %d QP/peer), "
        "window %.1f MiB %s, %llu counters, layout contract %s\n",
        rank, dev, isSender ? "sender" : "receiver", peers, c.channels, dc.lsaSize, dc.lsaRank,
        dc.myNodeStart, pathPeers[kPathLsa], pathPeers[kPathSdma], dc.sdma.sdmaNumQueue,
        pathPeers[kPathGda], (int)dc.gdaConnType, dc.ibgda.numQpPerPe, winBytes / 1048576.0,
        ccoWindowUncached() ? "uncached" : "cached", (unsigned long long)(2 * numChunks),
        layoutOk ? "ok" : "VIOLATED");
    fflush(stdout);
    bool setupOk = layoutOk;
    if (c.transport == kLsa && pathPeers[kPathGda] > 0) {
      fprintf(stderr, "[rank %d] --transport lsa needs every peer on this node\n", rank);
      setupOk = false;
    }
    if (pathPeers[kPathGda] > 0 && dc.gdaConnType == CCO_GDA_CONNECTION_NONE) {
      fprintf(stderr, "[rank %d] %d peer(s) need GDA but the DevComm has no QPs (no RDMA NIC?)\n",
              rank, pathPeers[kPathGda]);
      setupOk = false;
    }
    if (pathPeers[kPathSdma] > 0 &&
        (!BUILD_CCO_SDMA || dc.sdma.sdmaNumQueue < uint32_t(c.channels))) {
      fprintf(stderr,
              "[rank %d] SDMA needs %d queue(s) per peer but has %u (MORI_ENABLE_SDMA=0, or a "
              "build with BUILD_CCO_SDMA=OFF?)\n",
              rank, c.channels, dc.sdma.sdmaNumQueue);
      setupOk = false;
    }

    std::vector<ChannelResult> results(blocks);
    for (auto& r : results) {
      r = {};
      r.firstBadIter = kNone;
      r.firstBadWord = kNone;
      r.stuckIter = kNone;
    }
    HIP_CHECK(hipMalloc(&a.results, blocks * sizeof(ChannelResult)));
    HIP_CHECK(hipMemcpy(a.results, results.data(), blocks * sizeof(ChannelResult),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&a.abortFlag, sizeof(int)));
    HIP_CHECK(hipMemset(a.abortFlag, 0, sizeof(int)));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    ccoBarrierAll(comm);
    const bool withheld = rank == c.missingRank;
    if (withheld) {
      printf("[rank %d] withholding its kernel (--missing-rank)\n", rank);
    } else if (setupOk) {
      if (rank == c.lateRank) std::this_thread::sleep_for(std::chrono::milliseconds(c.lateMs));
      if (isSender) {
        CCO_GDA_DISPATCH(SenderKernel<P><<<blocks, kBlockThreads, 0, stream>>>(a));
      } else {
        CCO_GDA_DISPATCH(ReceiverKernel<P><<<blocks, kBlockThreads, 0, stream>>>(a));
      }
      HIP_CHECK(hipGetLastError());
      HIP_CHECK(hipStreamSynchronize(stream));
    }
    HIP_CHECK(hipMemcpy(results.data(), a.results, blocks * sizeof(ChannelResult),
                        hipMemcpyDeviceToHost));

    // Outcome. No incomplete transfer may count as a success.
    unsigned long long minChunks = kNone, mismatches = 0, timeouts = 0, aborts = 0, waitTicks = 0;
    unsigned long long t0 = kNone, t1 = 0;
    for (const auto& r : results) {
      minChunks = std::min(minChunks, r.chunks);
      mismatches += r.mismatches;
      timeouts += r.timedOut;
      aborts += r.aborted;
      waitTicks += r.waitTicks;
      t0 = std::min(t0, r.startTick);
      t1 = std::max(t1, r.endTick);
    }
    const bool complete = !withheld && setupOk && minChunks == (unsigned long long)c.iters &&
                          timeouts == 0 && aborts == 0;
    const double ms = t1 > t0 ? double(t1 - t0) / clockKhz : 0.0;
    const double bytes = double(blocks) * double(minChunks == kNone ? 0 : minChunks) * c.chunkBytes;

    bool pass;
    std::string verdict;
    const bool staleTarget = c.staleIter >= 0 && rank == senders;
    if (withheld) {
      pass = true;
      verdict = "withheld";
    } else if (c.missingRank >= 0) {
      const bool missingIsSender = c.missingRank < senders;
      const bool directPeer =
          isSender ? !missingIsSender && (!c.pairOnly || c.missingRank == senders + rank)
                   : missingIsSender && (!c.pairOnly || c.missingRank == rank - senders);
      const bool stopped = timeouts + aborts > 0;
      // A block facing the missing rank must stop exactly where the protocol says:
      // a sender once its slots are full (no credit ever comes back), a receiver
      // before its first chunk. Anything earlier or later is a protocol bug.
      bool stoppedRight = true;
      for (int b = 0; directPeer && b < blocks; ++b) {
        const int peer = isSender ? senders + (c.pairOnly ? rank : b / c.channels)
                                  : (c.pairOnly ? rank - senders : b / c.channels);
        if (peer != c.missingRank) continue;
        const unsigned long long expect = isSender ? (unsigned long long)c.slots : 0ull;
        if (!(results[b].timedOut || results[b].aborted) || results[b].stuckIter != expect) {
          stoppedRight = false;
        }
      }
      // Pairs that do not involve the missing rank are independent and must finish;
      // with --pattern all, the abort flag may stop the rest of a rank too.
      pass = mismatches == 0 && (directPeer ? stopped && stoppedRight
                                            : (c.pairOnly ? complete : (complete || stopped)));
      verdict = stopped ? (stoppedRight ? "stopped by bounded wait" : "STOPPED AT THE WRONG CHUNK")
                        : (complete ? "complete" : "INCOMPLETE");
    } else if (staleTarget) {
      // Block 0 receives from sender 0 on channel 0: exactly the stale chunk fails.
      const auto& r = results[0];
      unsigned long long others = mismatches - r.mismatches;
      pass = complete && r.firstBadIter == (unsigned long long)c.staleIter &&
             r.mismatches == c.chunkBytes / sizeof(uint64_t) && others == 0;
      verdict = pass ? "stale chunk caught" : "STALE CHUNK MISSED";
    } else {
      pass = complete && mismatches == 0;
      verdict = pass ? "verified" : (complete ? "CORRUPT" : "INCOMPLETE");
    }
    printf(
        "[rank %d] %s: %llu/%d chunks per channel of %llu B, %.3f ms, %.2f GB/s, "
        "%.2f us/chunk, wait %.0f%%, mismatches %llu, timeouts %llu, aborts %llu -> %s\n",
        rank, isSender ? "sender" : "receiver", minChunks == kNone ? 0ull : minChunks, c.iters,
        (unsigned long long)c.chunkBytes, ms, ms > 0 ? bytes / (ms * 1e6) : 0.0,
        ms > 0 && c.iters ? ms * 1000.0 / c.iters : 0.0,
        ms > 0 ? 100.0 * waitTicks / clockKhz / blocks / ms : 0.0, mismatches, timeouts, aborts,
        verdict.c_str());
    for (int b = 0; b < blocks; ++b) {
      const auto& r = results[b];
      if (r.mismatches) {
        printf("[rank %d]   block %d: %llu bad words, the first at chunk %llu word %llu\n", rank, b,
               r.mismatches, r.firstBadIter, r.firstBadWord);
      }
      if (r.timedOut || r.aborted) {
        printf("[rank %d]   block %d: %s waiting at chunk %llu\n", rank, b,
               r.timedOut ? "timed out" : "aborted", r.stuckIter);
      }
    }
    fflush(stdout);

    ccoBarrierAll(comm);
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(a.results));
    HIP_CHECK(hipFree(a.abortFlag));
    ccoDevCommDestroy(comm, &a.devComm);
    ccoWindowDeregister(comm, a.win);
    ccoMemFree(comm, local);
    allPass = allPass && pass;
    // The freed window's pages likely back this allocation now. Nothing may write
    // into it: a write through a stale mapping of the old window would.
    if (c.churnMb > 0 && round + 1 < c.rounds) {
      void* buf = nullptr;
      HIP_CHECK(hipMalloc(&buf, size_t(c.churnMb) << 20));
      HIP_CHECK(hipMemset(buf, 0xAB, size_t(c.churnMb) << 20));
      HIP_CHECK(hipDeviceSynchronize());
      churn.push_back(buf);
    }
  }
  // Stray writes into memory allocated after a window was freed.
  for (size_t i = 0; i < churn.size(); ++i) {
    std::vector<unsigned char> h(size_t(c.churnMb) << 20);
    HIP_CHECK(hipMemcpy(h.data(), churn[i], h.size(), hipMemcpyDeviceToHost));
    size_t bad = 0, first = h.size();
    for (size_t k = 0; k < h.size(); ++k) {
      if (h[k] != 0xAB) {
        ++bad;
        first = std::min(first, k);
      }
    }
    printf("[rank %d] churn buffer %zu (after round %zu): %zu bytes changed%s\n", rank, i, i, bad,
           bad ? " -> STRAY WRITES" : "");
    if (bad) {
      printf("[rank %d]   first changed byte at %zu (%zu MiB in)\n", rank, first, first >> 20);
      allPass = false;
    }
    HIP_CHECK(hipFree(churn[i]));
  }
  ccoCommDestroy(comm);
  return allPass ? 0 : 1;
}

namespace {

bool ParseInt(const char* s, long long lo, long long hi, long long* out) {
  if (!s || !*s) return false;  // an empty value is not 0
  char* end = nullptr;
  const long long v = strtoll(s, &end, 10);  // base 10: "0100" is not octal 64
  if (!end || *end || v < lo || v > hi) return false;
  *out = v;
  return true;
}

// Strips this test's flags into g_cfg and returns the rest for ccoTestMain.
bool ParseFlags(int argc, char** argv, std::vector<char*>* rest) {
  rest->push_back(argv[0]);
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    auto value = [&](long long lo, long long hi, long long* out) {
      if (i + 1 >= argc || !ParseInt(argv[i + 1], lo, hi, out)) {
        fprintf(stderr, "bad or missing value for %s\n", f.c_str());
        return false;
      }
      ++i;
      return true;
    };
    auto word = [&](std::initializer_list<const char*> choices, int* out) {
      if (i + 1 < argc) {
        int n = 0;
        for (const char* ch : choices) {
          if (!strcmp(argv[i + 1], ch)) {
            *out = n;
            ++i;
            return true;
          }
          ++n;
        }
      }
      fprintf(stderr, "bad or missing value for %s\n", f.c_str());
      return false;
    };
    long long v = 0;
    int w = 0;
    Config& c = g_cfg;
    if (f == "--senders") {
      if (!value(1, 1 << 20, &v)) return false;
      c.senders = int(v);
    } else if (f == "--channels") {
      if (!value(1, 256, &v)) return false;
      c.channels = int(v);
    } else if (f == "--slots") {
      if (!value(1, kMaxSlots, &v)) return false;
      c.slots = int(v);
    } else if (f == "--chunk-bytes") {
      // A GDA chunk is one RDMA WRITE: WQE lengths are 32-bit and mori's mlx5 QPs
      // allow at most 1 GiB per message, and ccoGda::put does not split.
      if (!value(16, 1ll << 30, &v) || v % 16) {
        fprintf(stderr, "--chunk-bytes must be a multiple of 16, at most 1 GiB\n");
        return false;
      }
      c.chunkBytes = uint64_t(v);
    } else if (f == "--iters") {
      if (!value(1, 1 << 30, &v)) return false;
      c.iters = int(v);
    } else if (f == "--transport") {
      if (!word({"auto", "lsa", "sdma", "gda"}, &c.transport)) return false;
    } else if (f == "--pattern") {
      if (!word({"all", "pair"}, &w)) return false;
      c.pairOnly = w == 1;
    } else if (f == "--consumer-load") {
      if (!word({"plain", "system"}, &c.consumerLoad)) return false;
    } else if (f == "--timeout-ms") {
      if (!value(1, 3600000, &v)) return false;
      c.timeoutMs = int(v);
    } else if (f == "--producer-delay-us") {
      if (!value(0, 10000000, &v)) return false;
      c.producerDelayUs = int(v);
    } else if (f == "--receiver-delay-us") {
      if (!value(0, 10000000, &v)) return false;
      c.receiverDelayUs = int(v);
    } else if (f == "--late-rank") {
      if (!value(0, 1 << 20, &v)) return false;
      c.lateRank = int(v);
    } else if (f == "--late-ms") {
      if (!value(0, 3600000, &v)) return false;
      c.lateMs = int(v);
    } else if (f == "--missing-rank") {
      if (!value(0, 1 << 20, &v)) return false;
      c.missingRank = int(v);
    } else if (f == "--stale-iter") {
      if (!value(0, 1 << 30, &v)) return false;
      c.staleIter = int(v);
    } else if (f == "--rounds") {
      if (!value(1, 1000, &v)) return false;
      c.rounds = int(v);
    } else if (f == "--churn-mb") {
      if (!value(0, 65536, &v)) return false;
      c.churnMb = int(v);
    } else if (f == "--threads") {
      if (!value(1, 1024, &v)) return false;
      c.threads = int(v);
    } else if (f.rfind("--", 0) == 0 && f != "--rank" && f != "--world" && f != "--uid-file" &&
               f != "--gpu-offset" && f != "--gen-uid") {
      // Anything else that looks like a flag is a typo or a --flag=value form;
      // passing it on would silently run the defaults and still pass.
      fprintf(stderr, "unknown flag %s\n", f.c_str());
      return false;
    } else {
      rest->push_back(argv[i]);
    }
  }
  if (g_cfg.staleIter >= g_cfg.iters) {
    fprintf(stderr, "--stale-iter must be below --iters\n");
    return false;
  }
  // A sender only notices a missing receiver once it needs a slot back.
  if (g_cfg.missingRank >= 0 && g_cfg.iters <= g_cfg.slots) {
    fprintf(stderr, "--missing-rank needs --iters above --slots\n");
    return false;
  }
  // Queues are built only when SDMA is enabled at communicator creation.
  if (g_cfg.transport == kSdma) setenv("MORI_ENABLE_SDMA", "1", /*overwrite=*/0);
  rest->push_back(nullptr);
  return true;
}

const char* FindArg(const std::vector<char*>& args, const char* name) {
  for (size_t i = 1; i + 1 < args.size() && args[i + 1]; ++i) {
    if (!strcmp(args[i], name)) return args[i + 1];
  }
  return nullptr;
}

// One process drives `n` consecutive ranks, a thread and a communicator per GPU,
// as a JAX or single-controller front end does. With --rank FIRST --world N
// --uid-file FILE it is one of several such processes, e.g. one per node.
int ThreadMode(int n, const std::vector<char*>& args) {
  const char* firstArg = FindArg(args, "--rank");
  const char* worldArg = FindArg(args, "--world");
  const char* uidPath = FindArg(args, "--uid-file");
  const int first = firstArg ? atoi(firstArg) : 0;
  const int world = worldArg ? atoi(worldArg) : n;
  int numDevices = 0;
  HIP_CHECK(hipGetDeviceCount(&numDevices));
  if (first < 0 || first + n > world || world < 2 || n > numDevices || (world > n && !uidPath)) {
    fprintf(stderr,
            "--threads %d: ranks [%d, %d) of %d on %d GPUs (several processes need "
            "--uid-file)\n",
            n, first, first + n, world, numDevices);
    return 2;
  }
  ccoUniqueId uid;
  bool haveUid = false;
  if (uidPath) {
    for (int tries = 0; tries < 600 && !haveUid; ++tries) {
      haveUid = ccoTestReadFile(uidPath, &uid, sizeof(uid));
      if (!haveUid) usleep(100000);
    }
  } else {
    haveUid = ccoGetUniqueId(&uid) == 0;
  }
  if (!haveUid) {
    fprintf(stderr, "no unique id: %s\n",
            uidPath ? "the uid file never appeared" : "set MORI_SOCKET_IFNAME=<iface>");
    return 1;
  }
  printf("=== M2N substrate Test (threads, ranks [%d, %d) of %d in one process) ===\n", first,
         first + n, world);
  fflush(stdout);
  std::vector<int> rc(n, 1);
  std::vector<std::thread> threads;
  for (int i = 0; i < n; ++i) {
    threads.emplace_back([&, i] { rc[i] = run_test(first + i, world, uid); });
  }
  for (auto& t : threads) t.join();
  const int failed = int(std::count_if(rc.begin(), rc.end(), [](int x) { return x != 0; }));
  printf("\n=== %d/%d PASSED ===\n", n - failed, n);
  return failed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<char*> rest;
  if (!ParseFlags(argc, argv, &rest)) return 2;
  if (g_cfg.threads > 0) {
    // ccoTestUnderMpi() is also true for a plain srun (SLURM_PROCID, PMI_*). With
    // --uid-file the ranks rendezvous without MPI, so only refuse without one.
    if (ccoTestUnderMpi() && !FindArg(rest, "--uid-file")) {
      fprintf(stderr,
              "--threads starts its own ranks; launch it without mpirun, or pass --uid-file\n");
      return 2;
    }
    return ThreadMode(g_cfg.threads, rest);
  }
  const int rc =
      ccoTestMain(int(rest.size()) - 1, rest.data(), "M2N substrate", "/tmp/m2n_substrate_uid", 0);
#ifdef MORI_WITH_MPI
  int initialized = 0, finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized && !finalized) MPI_Finalize();
#endif
  return rc;
}
