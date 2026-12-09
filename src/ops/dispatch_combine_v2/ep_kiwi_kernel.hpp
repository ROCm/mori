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

// DEVICE ONLY. Included by the generated TU, never by a host source.
//
// The kiwi kernels (src/ops/dispatch_combine_kiwi) as an EPv2 family: one
// dispatch and one combine launch on EpInterNodeArgs. Cross-node rows go out as
// ccoProxy puts on the wavefront's own SPSC queue, each carrying a readiness flag
// (ccoGda_WindowSignalSet) behind it on the same QP; intra-node rows are stored
// through LSA and flagged after a system fence.
//
// Layout (kiwi_regions, internode_regions.py; must match KiwiLayout below):
//   kiwi_send       [M] slots       this rank's packed cross-node rows, by token
//   kiwi_recv       [W*M] slots     dispatch rows, srcRank * M + srcSlot; reused
//                                   as combine's cross-node send staging
//   kiwi_comb_recv  [W*M] rows      combine rows, producerRank * M + srcTokId
//   kiwi_flags      [2*W*M] u64     one per row, 64 B apart: dispatch then combine
//   kiwi_cells      per source      count + epoch, combine barrier, probe
//
// Every flag, epoch and barrier cell holds the round's epoch e and is waited with
// `>= e`, so nothing is ever cleared. The epoch lives in crossDeviceBarrierFlag:
// dispatch runs round E + 1 and stores it, combine runs round E. A slot is
// written for round e + 1 only once its reader is done with round e: a sender
// starts dispatch e + 1 after its combine e, which ends on every rank's barrier
// post, which each rank makes after its own dispatch e unpack and combine e
// reduce, and after flushing the combine puts that read its staging.
//
// The local buffers are the internode family's fields, repurposed:
//   destPeTokenCounter     int32 [2W + 1]: per-destination slot allocators [W],
//                          then the receive prefix begin[W] and the total
//   dispatchGridBarrier    u64 grid barrier word (phase << 32 | arrivals)
//   crossDeviceBarrierFlag u64 epoch E
//   dispDestTokIdMap       [tokens * topk] FlatTokenIndex(destPe, myPe * M + slot),
//                          NullFlatTokenIndex for duplicates and invalid experts

#pragma once

#include "src/ops/dispatch_combine_v2/ep_internode_kernel.hpp"

namespace mori {
namespace ops {
namespace v2 {

namespace kiwi {

using ::mori::cco::ccoCoopLaneMasked;
using ::mori::cco::ccoCoopWarp;
using ::mori::cco::ccoGda_NoSignal;
using ::mori::cco::ccoGda_WindowSignalSet;
using ::mori::cco::ccoWindow_t;
using KiwiProxy = ::mori::cco::ccoProxy<::mori::cco::ccoProxySpsc>;

constexpr int kWarpPerBlock = 16;
constexpr int kMaxTopk = 16;
constexpr int kMaxWorldSize = 64;
constexpr size_t kFlagStride = 64;
// Bounds the probe's flush and its wait for each peer's probe (~8 s at 2 GHz).
constexpr uint64_t kProbeTimeoutCycles = uint64_t{1} << 34;

template <EpInterNodeKernelCfg kConfig>
struct KiwiLayout {
  static constexpr int W = kConfig.worldSize;
  static constexpr int M = kConfig.maxNumInpTokenPerRank;
  static constexpr int K = kConfig.numExpertPerToken;
  static constexpr size_t kHiddenCap =
      static_cast<size_t>(kConfig.hiddenDim) * static_cast<size_t>(kConfig.maxTokenTypeSize);
  static constexpr size_t kScaleBytes =
      static_cast<size_t>(kConfig.scaleDim) * static_cast<size_t>(kConfig.scaleTypeSize);
  // hidden | indices | weights | scales | srcTokId, padded to 16 B: the same size
  // as XferBytesPerToken(maxTokenTypeSize), so xfer_bytes_per_token sizes it.
  static constexpr size_t kIdxOff = kHiddenCap;
  static constexpr size_t kWtsOff = kIdxOff + K * sizeof(ep_index_t);
  static constexpr size_t kScaleOff = kWtsOff + K * sizeof(float);
  static constexpr size_t kSrcIdOff = kScaleOff + kScaleBytes;
  static constexpr size_t kSlot = (kSrcIdOff + sizeof(ep_index_t) + 15) / 16 * 16;
  static constexpr size_t kCombSlot = (kHiddenCap + 15) / 16 * 16;

  static constexpr size_t DispFlag(int row) { return static_cast<size_t>(row) * kFlagStride; }
  static constexpr size_t CombFlag(int row) {
    return (static_cast<size_t>(W) * M + row) * kFlagStride;
  }
  static constexpr size_t CountCell(int src) { return static_cast<size_t>(src) * 16; }
  static constexpr size_t CountEpochCell(int src) { return static_cast<size_t>(src) * 16 + 8; }
  static constexpr size_t BarrierCell(int src) {
    return static_cast<size_t>(16) * W + static_cast<size_t>(src) * 8;
  }
  static constexpr size_t ProbeCell(int src) {
    return static_cast<size_t>(24) * W + static_cast<size_t>(src) * 8;
  }

  static_assert(W <= kMaxWorldSize, "kiwi keeps one lane per rank in its count exchange");
  static_assert(K <= kMaxTopk, "kiwi keeps one lane per expert in its routing");
  static_assert(kHiddenCap % 16 == 0 && kScaleBytes % 4 == 0, "kiwi slot fields misaligned");
};

__device__ __forceinline__ uint64_t LoadSys(const uint64_t* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void StoreSys(uint64_t* p, uint64_t v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void WaitAtLeast(const uint64_t* p, uint64_t e) {
  while (LoadSys(p) < e) {
  }
}

// Reconverges the wave after a lane-divergent wait and orders what the waiting
// lanes saw before what the whole wave reads next.
__device__ __forceinline__ void WaveSyncAcquire() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

// One grid barrier per launch at most: the word persists across launches, and the
// last arrival moves the phase and clears the count in one store.
__device__ __forceinline__ void GridBarrier(uint64_t* word) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const uint64_t old = atomicAdd(reinterpret_cast<unsigned long long*>(word), 1ull);
    const uint64_t phase = old >> 32;
    if (static_cast<uint32_t>(old) + 1 == gridDim.x) {
      __hip_atomic_store(word, (phase + 1) << 32, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      while ((__hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >> 32) == phase) {
      }
    }
  }
  __syncthreads();
}

// Lane k < topk: the destination rank of expert k, or -1 when the expert is
// invalid or an earlier expert of the token already goes to that rank. Every
// lane of the wave must call it.
template <EpInterNodeKernelCfg kConfig>
__device__ __forceinline__ int UniqueDest(const ep_index_t* indices, int laneId) {
  constexpr int K = kConfig.numExpertPerToken;
  constexpr int numExperts = kConfig.worldSize * kConfig.numExpertPerRank;
  int dest = -1;
  if (laneId < K) {
    const ep_index_t expert = indices[laneId];
    if (expert >= 0 && expert < numExperts) dest = expert / kConfig.numExpertPerRank;
  }
  bool dup = false;
#pragma unroll
  for (int j = 0; j < K; ++j) {
    const int other = __shfl(dest, j);
    dup |= (j < laneId) && (other == dest);
  }
  return dup ? -1 : dest;
}

// The packed row for token t: hidden | indices | weights | scales | srcTokId.
template <EpInterNodeKernelCfg kConfig, typename T>
__device__ __forceinline__ void WriteRow(uint8_t* dst, const EpInterNodeArgs& args, int t,
                                         int laneId) {
  using L = KiwiLayout<kConfig>;
  constexpr size_t hiddenBytes = static_cast<size_t>(kConfig.hiddenDim) * sizeof(T);
  core::WarpCopy<uint8_t, 4>(dst, static_cast<const uint8_t*>(args.inpTokenBuf) + t * hiddenBytes,
                             hiddenBytes);
  if (laneId < L::K) {
    reinterpret_cast<ep_index_t*>(dst + L::kIdxOff)[laneId] = args.tokenIndices[t * L::K + laneId];
    reinterpret_cast<float*>(dst + L::kWtsOff)[laneId] = args.weightsBuf[t * L::K + laneId];
  }
  if constexpr (L::kScaleBytes > 0) {
    core::WarpCopy<uint8_t, 4>(dst + L::kScaleOff, args.scalesBuf + t * L::kScaleBytes,
                               L::kScaleBytes);
  }
  if (laneId == 0) *reinterpret_cast<ep_index_t*>(dst + L::kSrcIdOff) = t;
}

}  // namespace kiwi

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpKiwiDispatch_body(EpInterNodeArgs args, const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;
  using namespace kiwi;
  using L = KiwiLayout<kConfig>;
  (void)hiddenDim;
  (void)indexBytes;
  (void)weightBytes;
  (void)srcTokenIdBytes;
  (void)xferBytes;
  (void)combXferBytes;
  (void)nNodes;
  const ccoWindow_t win = reinterpret_cast<ccoWindow_t>(args.window);
  const EpInterNodeRegion cells = args.reg(args.offKiwiCells);
  const EpInterNodeRegion flags = args.reg(args.offKiwiFlags);
  const EpInterNodeRegion recv = args.reg(args.offKiwiRecv);
  index_t* alloc = args.destPeTokenCounter;
  index_t* begin = args.destPeTokenCounter + npes;
  uint64_t* gridWord = reinterpret_cast<uint64_t*>(args.dispatchGridBarrier);
  const uint64_t e =
      __hip_atomic_load(args.crossDeviceBarrierFlag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) +
      1;
  const int numTok = args.curRankNumToken;
  const int gpn = config.gpuPerNode;
  KiwiProxy proxy{comm, globalWarpId};

  // Counts first, so the receivers' wait overlaps the token loop.
  __shared__ int sendCount[kMaxWorldSize];
  if (blockId == 0) {
    for (int i = thdId; i < npes; i += thdNum) sendCount[i] = 0;
    __syncthreads();
    for (int t = warpId; t < numTok; t += warpNum) {
      const int dest = UniqueDest<kConfig>(args.tokenIndices + t * L::K, laneId);
      if (dest >= 0) atomicAdd(&sendCount[dest], 1);
    }
    __syncthreads();
    if (warpId == 0) {
      const bool active = laneId < npes;
      const bool remote = active && (laneId / gpn != myNode);
      const uint64_t count = active ? static_cast<uint64_t>(sendCount[laneId]) : 0;
      if (active && !remote) {
        uint64_t* peer = cells.template GetAs<uint64_t*>(laneId);
        StoreSys(reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(peer) + L::CountCell(myPe)),
                 count);
        __threadfence_system();
        StoreSys(
            reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(peer) + L::CountEpochCell(myPe)),
            e);
      }
      if (__ballot(remote)) {
        proxy.putValue(laneId, win, EpInterNodeOffset(cells, L::CountCell(myPe)), count,
                       ccoGda_WindowSignalSet{win, EpInterNodeOffset(cells, L::CountEpochCell(myPe)),
                                              e},
                       ccoCoopLaneMasked{remote});
      }
    }
  }

  // One wavefront per token: allocate a receive slot on each destination, record
  // it for combine, then deliver the row.
  uint8_t* sendBase = args.reg(args.offKiwiSend).template GetAs<uint8_t*>();
  for (int t = globalWarpId; t < numTok; t += globalWarpNum) {
    const int dest = UniqueDest<kConfig>(args.tokenIndices + t * L::K, laneId);
    int slot = 0;
    if (dest >= 0) slot = atomicAdd(&alloc[dest], 1);
    if (laneId < L::K) {
      args.dispDestTokIdMap[t * L::K + laneId] =
          dest >= 0 ? FlatTokenIndex(config, dest, myPe * L::M + slot) : nullTokenId;
    }
    const bool remote = dest >= 0 && dest / gpn != myNode;
    const uint64_t remoteMask = __ballot(remote);
    if (remoteMask) {
      uint8_t* staged = sendBase + static_cast<size_t>(t) * L::kSlot;
      WriteRow<kConfig, T>(staged, args, t, laneId);
      __threadfence_system();
      const int row = myPe * L::M + slot;
      proxy.put(dest, win, EpInterNodeOffset(recv, static_cast<size_t>(row) * L::kSlot), win,
                EpInterNodeOffset(args.reg(args.offKiwiSend), static_cast<size_t>(t) * L::kSlot),
                L::kSlot, ccoGda_WindowSignalSet{win, EpInterNodeOffset(flags, L::DispFlag(row)), e},
                ccoCoopLaneMasked{remote});
    }
    uint64_t localMask = __ballot(dest >= 0 && !remote);
    while (localMask) {
      const int lane = __ffsll(static_cast<unsigned long long>(localMask)) - 1;
      localMask &= localMask - 1;
      const int d = __shfl(dest, lane);
      const int row = myPe * L::M + __shfl(slot, lane);
      WriteRow<kConfig, T>(recv.template GetAs<uint8_t*>(d) + static_cast<size_t>(row) * L::kSlot,
                           args, t, laneId);
      __threadfence_system();
      if (laneId == 0) {
        StoreSys(reinterpret_cast<uint64_t*>(flags.template GetAs<uint8_t*>(d) + L::DispFlag(row)),
                 e);
      }
    }
  }

  // The receive prefix: lane s holds what source s sends this round.
  if (blockId == 0 && warpId == 0) {
    uint64_t count = 0;
    if (laneId < npes) {
      const uint8_t* mine = cells.template GetAs<const uint8_t*>();
      WaitAtLeast(reinterpret_cast<const uint64_t*>(mine + L::CountEpochCell(laneId)), e);
      count = LoadSys(reinterpret_cast<const uint64_t*>(mine + L::CountCell(laneId)));
    }
    int inclusive = static_cast<int>(count);
#pragma unroll
    for (int d = 1; d < warpSize; d <<= 1) {
      const int up = __shfl_up(inclusive, d);
      if (laneId >= d) inclusive += up;
    }
    if (laneId < npes) begin[laneId] = inclusive - static_cast<int>(count);
    if (laneId == npes - 1) {
      begin[npes] = inclusive;
      args.totalRecvTokenNum[0] = inclusive;
    }
  }

  GridBarrier(gridWord);
  if (blockId == 0) {
    for (int i = thdId; i < npes; i += thdNum) alloc[i] = 0;
    if (thdId == 0)
      __hip_atomic_store(args.crossDeviceBarrierFlag, e, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
  }

  // Unpack: output row r is slot r - begin[src] of source src.
  const int total = begin[npes];
  const uint8_t* recvLocal = recv.template GetAs<const uint8_t*>();
  const uint8_t* flagsLocal = flags.template GetAs<const uint8_t*>();
  uint8_t* outTok = args.reg(args.offDispatchOut).template GetAs<uint8_t*>();
  uint8_t* outIdx = args.reg(args.offOutIndices).template GetAs<uint8_t*>();
  uint8_t* outWts = args.reg(args.offDispatchOutWeights).template GetAs<uint8_t*>();
  index_t* recvToSrc = args.reg(args.offDispTokIdToSrcTokId).template GetAs<index_t*>();
  for (int r = globalWarpId; r < total; r += globalWarpNum) {
    const bool started = laneId < npes && begin[laneId] <= r;
    const int src = __popcll(__ballot(started)) - 1;
    const int row = src * L::M + (r - begin[src]);
    if (laneId == 0) {
      WaitAtLeast(reinterpret_cast<const uint64_t*>(flagsLocal + L::DispFlag(row)), e);
    }
    WaveSyncAcquire();
    const uint8_t* slotPtr = recvLocal + static_cast<size_t>(row) * L::kSlot;
    core::WarpCopy<uint8_t, 4>(outTok + static_cast<size_t>(r) * hiddenBytes, slotPtr, hiddenBytes);
    if (laneId < L::K) {
      reinterpret_cast<ep_index_t*>(outIdx)[r * L::K + laneId] =
          reinterpret_cast<const ep_index_t*>(slotPtr + L::kIdxOff)[laneId];
      reinterpret_cast<float*>(outWts)[r * L::K + laneId] =
          reinterpret_cast<const float*>(slotPtr + L::kWtsOff)[laneId];
    }
    if constexpr (L::kScaleBytes > 0) {
      core::WarpCopy<uint8_t, 4>(
          args.reg(args.offOutScales).template GetAs<uint8_t*>() + r * L::kScaleBytes,
          slotPtr + L::kScaleOff, L::kScaleBytes);
    }
    if (laneId == 0) {
      recvToSrc[r] = FlatTokenIndex(
          config, src, *reinterpret_cast<const ep_index_t*>(slotPtr + L::kSrcIdOff));
    }
  }
  // Cross-node rows need no flush here: every one is waited for by its receiver,
  // and this send slot is not rewritten before every receiver's combine barrier.
}

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpKiwiCombine_body(EpInterNodeArgs args, const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;
  using namespace kiwi;
  using L = KiwiLayout<kConfig>;
  (void)indexBytes;
  (void)weightBytes;
  (void)srcTokenIdBytes;
  (void)scaleBytes;
  (void)xferBytes;
  (void)combXferBytes;
  (void)nNodes;
  const ccoWindow_t win = reinterpret_cast<ccoWindow_t>(args.window);
  const EpInterNodeRegion cells = args.reg(args.offKiwiCells);
  const EpInterNodeRegion flags = args.reg(args.offKiwiFlags);
  const EpInterNodeRegion recv = args.reg(args.offKiwiRecv);
  const EpInterNodeRegion combRecv = args.reg(args.offKiwiCombRecv);
  const uint64_t e =
      __hip_atomic_load(args.crossDeviceBarrierFlag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  const int gpn = config.gpuPerNode;
  KiwiProxy proxy{comm, globalWarpId};

  // Send each received row back to its source, at producer * M + srcTokId there.
  const int total = args.totalRecvTokenNum[0];
  const index_t* recvToSrc = args.reg(args.offDispTokIdToSrcTokId).template GetAs<const index_t*>();
  const T* input = static_cast<const T*>(args.inpTokenBuf);
  bool pushed = false;
  for (int r = globalWarpId; r < total; r += globalWarpNum) {
    const int flat = recvToSrc[r];
    const int src = PeFromFlatTokenIndex(config, flat);
    const int row = myPe * L::M + LocalTokIdFromFlatTokenIndex(config, flat);
    const uint8_t* rowIn = reinterpret_cast<const uint8_t*>(input + static_cast<size_t>(r) * hiddenDim);
    if (src / gpn == myNode) {
      core::WarpCopy<uint8_t, 4>(
          combRecv.template GetAs<uint8_t*>(src) + static_cast<size_t>(row) * L::kCombSlot, rowIn,
          hiddenBytes);
      __threadfence_system();
      if (laneId == 0) {
        StoreSys(reinterpret_cast<uint64_t*>(flags.template GetAs<uint8_t*>(src) + L::CombFlag(row)),
                 e);
      }
    } else {
      core::WarpCopy<uint8_t, 4>(
          recv.template GetAs<uint8_t*>() + static_cast<size_t>(r) * L::kSlot, rowIn, hiddenBytes);
      __threadfence_system();
      proxy.put(src, win, EpInterNodeOffset(combRecv, static_cast<size_t>(row) * L::kCombSlot), win,
                EpInterNodeOffset(recv, static_cast<size_t>(r) * L::kSlot), hiddenBytes,
                ccoGda_WindowSignalSet{win, EpInterNodeOffset(flags, L::CombFlag(row)), e},
                ccoCoopWarp{});
      pushed = true;
    }
  }
  // The staging rows are kiwi_recv, which peers write next dispatch: they must be
  // read out before this rank posts its barrier below.
  if (pushed) proxy.flush(ccoCoopWarp{});

  // Reduce: token t's rows come from the ranks its dest_map entries name.
  __shared__ T* srcPtrs[kWarpPerBlock][kMaxTopk];
  const uint8_t* combLocal = combRecv.template GetAs<const uint8_t*>();
  const uint8_t* flagsLocal = flags.template GetAs<const uint8_t*>();
  T* out = args.reg(args.offCombineOut).template GetAs<T*>();
  for (int t = globalWarpId; t < args.curRankNumToken; t += globalWarpNum) {
    if (laneId < L::K) {
      const int flat = args.dispDestTokIdMap[t * L::K + laneId];
      T* ptr = nullptr;
      if (flat != nullTokenId) {
        const int row = PeFromFlatTokenIndex(config, flat) * L::M + t;
        WaitAtLeast(reinterpret_cast<const uint64_t*>(flagsLocal + L::CombFlag(row)), e);
        ptr = reinterpret_cast<T*>(const_cast<uint8_t*>(combLocal) +
                                   static_cast<size_t>(row) * L::kCombSlot);
      }
      srcPtrs[warpId][laneId] = ptr;
    }
    WaveSyncAcquire();
    core::WarpAccum<T, 16>(out + static_cast<size_t>(t) * hiddenDim, srcPtrs[warpId], nullptr, L::K,
                           hiddenDim);
    __builtin_amdgcn_wave_barrier();
  }

  // Barrier: every rank has reduced and flushed, so its slots may be rewritten.
  GridBarrier(reinterpret_cast<uint64_t*>(args.dispatchGridBarrier));
  if (blockId == 0 && warpId == 0) {
    const bool active = laneId < npes;
    const bool remote = active && (laneId / gpn != myNode);
    if (active && !remote) {
      StoreSys(reinterpret_cast<uint64_t*>(cells.template GetAs<uint8_t*>(laneId) +
                                           L::BarrierCell(myPe)),
               e);
    }
    if (__ballot(remote)) {
      proxy.putValue(laneId, win, EpInterNodeOffset(cells, L::BarrierCell(myPe)), e,
                     ccoGda_NoSignal{}, ccoCoopLaneMasked{remote});
    }
    if (active) {
      WaitAtLeast(reinterpret_cast<const uint64_t*>(cells.template GetAs<const uint8_t*>() +
                                                    L::BarrierCell(laneId)),
                  e);
    }
  }
}

// Construction check: one write to every cross-node peer over the proxy, then a
// bounded wait for theirs. totalRecvTokenNum[0] = 0 ok, 1 flush timed out, 2 the
// DevComm failed, 3 a peer's write never arrived.
template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpKiwiProbe_body(EpInterNodeArgs args, const ::mori::cco::ccoDevComm& comm) {
  using namespace kiwi;
  using L = KiwiLayout<kConfig>;
  if (blockIdx.x != 0 || threadIdx.x >= warpSize) return;
  const int laneId = threadIdx.x;
  const int myPe = args.rank;
  const int gpn = kConfig.gpuPerNode;
  const ccoWindow_t win = reinterpret_cast<ccoWindow_t>(args.window);
  const EpInterNodeRegion cells = args.reg(args.offKiwiCells);
  const bool remote = laneId < L::W && laneId / gpn != myPe / gpn;
  int rc = 0;
  {
    KiwiProxy proxy{comm, 0};
    if (__ballot(remote)) {
      proxy.putValue(laneId, win, EpInterNodeOffset(cells, L::ProbeCell(myPe)), uint64_t{1},
                     ccoGda_NoSignal{}, ccoCoopLaneMasked{remote});
    }
    rc = proxy.flush(ccoCoopWarp{}, kProbeTimeoutCycles);
  }
  bool missing = false;
  if (rc == 0 && remote) {
    const uint64_t* cell = reinterpret_cast<const uint64_t*>(
        cells.template GetAs<const uint8_t*>() + L::ProbeCell(laneId));
    ::mori::cco::impl::TimeoutClock clock;
    clock.start();
    while (LoadSys(cell) < 1) {
      if (clock.expired(kProbeTimeoutCycles)) {
        missing = true;
        break;
      }
    }
  }
  if (rc == 0 && __ballot(missing)) rc = 3;
  if (laneId == 0) args.totalRecvTokenNum[0] = rc;
}

}  // namespace v2
}  // namespace ops
}  // namespace mori
