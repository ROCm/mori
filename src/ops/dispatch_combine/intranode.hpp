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
#pragma once

#include <type_traits>

#include "mori/core/core.hpp"
#include "mori/core/profiler/constants.hpp"
#include "mori/core/profiler/kernel_profiler.hpp"
#include "mori/ops/dispatch_combine/dispatch_combine.hpp"
#include "mori/shmem/shmem.hpp"
#include "src/ops/dispatch_combine/common.hpp"
#include "src/ops/dispatch_combine/convert.hpp"
#ifdef ENABLE_PROFILER
#include "mori/profiler/profiler.hpp"
#endif

namespace mori {
namespace moe {

#define MAX_GPUS_PER_NODE 8

/* ---------------------------------------------------------------------------------------------- */
/*                                          BarrierKernel                                         */
/* ---------------------------------------------------------------------------------------------- */
struct NothingMeanwhile {
  __device__ void operator()() const {}
};

// `meanwhile` runs in every thread while its block has only the others to wait for.
template <typename T, typename Meanwhile = NothingMeanwhile>
inline __device__ void CrossDeviceBarrierIntraNodeKernel(EpDispatchCombineArgs<T> args,
                                                         const uint64_t crossDeviceBarrierFlag,
                                                         Meanwhile meanwhile = {}) {
  int thdId = threadIdx.x;
  int laneId = threadIdx.x & (warpSize - 1);
  int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;

  int warpNum = blockDim.x / warpSize;
  int globalWarpNum = gridDim.x * warpNum;

  __syncthreads();
  // Release side, deliberately left alone: the fence at ~396 runs only on block 0's first worldSize
  // threads, so on paper another block's stores could still be in flight when the peer flag goes
  // up.
  if (thdId == 0) atomicAdd(args.combineGridBarrier, 1);

  if (globalThdId < args.config.worldSize) {
    // Set remote flag after all copies are done
    shmem::ShmemUint32WaitUntilEquals(args.combineGridBarrier, gridDim.x);
    __hip_atomic_store(args.combineGridBarrier, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    __threadfence_system();
    core::AtomicStoreRelaxedSystem(
        args.crossDeviceBarrierMemObj->template GetAs<uint64_t*>(globalThdId) + args.config.rank,
        crossDeviceBarrierFlag);
  }

  if (globalThdId == 0) atomicAdd(args.crossDeviceBarrierFlag, 1);
  meanwhile();

  uint64_t* localBarrierPtr = args.crossDeviceBarrierMemObj->template GetAs<uint64_t*>();
  if (thdId < args.config.worldSize) {
    while (core::AtomicLoadRelaxedSystem(localBarrierPtr + thdId) != crossDeviceBarrierFlag) {
      __builtin_amdgcn_s_sleep(1);
    }
    // Acquire here, inside the wait, instead of after a block-wide rendezvous. worldSize <=
    // warpSize, so these threads are all in wave 0 and the wave does not leave the loop above until
    // every one of its active lanes has seen its own flag -- which is exactly the condition the
    // extra __syncthreads used to buy.
    __threadfence_system();
  }
  __syncthreads();
}

/* ---------------------------------------------------------------------------------------------- */
/*                                 EpDispatchIntraNodeKernel_body                                 */
/* ---------------------------------------------------------------------------------------------- */
template <typename T, bool EnableStdMoE = false>
__device__ void EpDispatchIntraNodeKernel_body(EpDispatchCombineArgs<T> args) {
  const EpDispatchCombineConfig& config = args.config;
  int thdId = threadIdx.x;
  int laneId = threadIdx.x & (warpSize - 1);
  int warpId = thdId / warpSize;
  int warpNum = blockDim.x / warpSize;
  int globalWarpId = blockIdx.x * warpNum + warpId;
  int globalWarpNum = gridDim.x * warpNum;
  int myPe = config.rank;
  int npes = config.worldSize;
  EpCall<warpSize> call(args.trafficStats, npes, 0, 0, 0, args.curRankNumToken, nullptr,
                        EpCallReporter() && warpId == warpNum - 1, laneId);
  call.Load();
  size_t hiddenDim = config.HiddenDimSz();
  const int topk = config.numExpertPerToken;
  const int Npair = args.curRankNumToken * topk;

  // Sentinel bit set in dispDestTokIdMap during Phase 1 to mark kept (non-deduped) pairs.
  // Phase 3 tests this bit to skip dropped pairs without re-reading tokenIndices.
  // Safe because FlatTokenIndex values are bounded by worldSize * MaxNumTokensToSend(),
  // which is well below 2^30 for any practical configuration.
  constexpr index_t kCachedRoutingSentinel = 0x40000000;

  constexpr int kMaxNpes = MAX_GPUS_PER_NODE;
  __shared__ index_t s_N[kMaxNpes];     // block's committed count per destPe
  __shared__ index_t s_base[kMaxNpes];  // reserved contiguous base slot on destPe
  __shared__ index_t s_run[kMaxNpes];   // block-local running distribution index

  // ---- Phase 1: block-local count committed tokens per destPe (+ drop sentinels) ----
  for (int p = thdId; p < npes; p += blockDim.x) {
    s_N[p] = 0;
    s_run[p] = 0;
  }
  __syncthreads();
  if (args.tokenIndices && args.inpTokenBuf && !args.replayMode) {
    for (int i = globalWarpId; i < Npair; i += globalWarpNum) {
      index_t destExpert = args.tokenIndices[i];
      if (destExpert < 0) {
        if (laneId == 0) args.dispDestTokIdMap[i] = FlatTokenIndex(config, config.worldSize, 0);
        continue;
      }
      index_t destPe = destExpert / config.numExpertPerRank;
      if (destPe < 0 || destPe >= config.worldSize) {
        if (laneId == 0) args.dispDestTokIdMap[i] = FlatTokenIndex(config, config.worldSize, 0);
        continue;
      }
      index_t srcTokId = i / topk;
      int condition = 0;
      if (laneId < (i % topk)) {
        index_t otherExpert = args.tokenIndices[srcTokId * topk + laneId];
        condition = (otherExpert >= 0) && (destPe == (otherExpert / config.numExpertPerRank));
      }
      if (__any(condition)) {
        if (laneId == 0) args.dispDestTokIdMap[i] = FlatTokenIndex(config, config.worldSize, 0);
        continue;
      }
      if (laneId == 0) {
        atomicAdd(&s_N[destPe], 1);
        args.dispDestTokIdMap[i] = FlatTokenIndex(config, destPe, 0) | kCachedRoutingSentinel;
      }
    }
  }
  __syncthreads();

  // ---- Phase 2: reserve N contiguous slots per destPe with ONE remote atomic each ----
  for (int p = thdId; p < npes; p += blockDim.x) {
    if (s_N[p] > 0) {
      s_base[p] = __hip_atomic_fetch_add(args.dispTokOffsetMemObj->template GetAs<index_t*>(p),
                                         s_N[p], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      atomicAdd(args.destPeTokenCounter + p, s_N[p]);
    }
  }
  __syncthreads();

  // ---- Phase 3: distribute LOCAL slots + copy metadata and payload ----
  // INVARIANT: this loop MUST have the same bounds, stride, and guard as Phase 1's loop
  // (globalWarpId .. Npair, step globalWarpNum, gated by tokenIndices && inpTokenBuf &&
  // !replayMode). The cached-routing scheme relies on each warp reading back the same
  // dispDestTokIdMap[i] entry it wrote in Phase 1 — same warp, same block, guaranteed
  // visible after __syncthreads. Changing one loop without the other silently corrupts
  // routing because a different block's stale or unwritten entry would be read instead.
  if (args.tokenIndices && args.inpTokenBuf && !args.replayMode) {
    for (int i = globalWarpId; i < Npair; i += globalWarpNum) {
      index_t cached = 0;
      if (laneId == 0) cached = args.dispDestTokIdMap[i];
      cached = __shfl(cached, 0);
      if (!(cached & kCachedRoutingSentinel)) continue;

      index_t destPe = PeFromFlatTokenIndex(config, cached & ~kCachedRoutingSentinel);
      index_t srcTokId = i / topk;

      index_t destTokId = 0;
      if (laneId == 0) {
        index_t j = atomicAdd(&s_run[destPe], 1);
        destTokId = s_base[destPe] + j;
        args.dispDestTokIdMap[i] = FlatTokenIndex(config, destPe, destTokId);
        args.dispTokIdToSrcTokIdMemObj->template GetAs<index_t*>(destPe)[destTokId] =
            FlatTokenIndex(config, myPe, srcTokId);
      }
      destTokId = __shfl(destTokId, 0);

      if (args.weightsBuf) {
        core::WarpCopy(args.shmemDispatchOutWeightsMemObj->template GetAs<float*>(destPe) +
                           (size_t)destTokId * config.numExpertPerToken,
                       args.weightsBuf + (size_t)srcTokId * config.numExpertPerToken,
                       (size_t)config.numExpertPerToken);
      }
      core::WarpCopy(args.shmemOutIndicesMemObj->template GetAs<index_t*>(destPe) +
                         (size_t)destTokId * config.numExpertPerToken,
                     args.tokenIndices + (size_t)srcTokId * config.numExpertPerToken,
                     (size_t)config.numExpertPerToken);
      if (args.scalesBuf && (config.scaleDim > 0) && (config.scaleTypeSize > 0)) {
        size_t destScaleOffset = (size_t)destTokId * config.scaleDim * config.scaleTypeSize;
        size_t srcScaleOffset = (size_t)srcTokId * config.scaleDim * config.scaleTypeSize;
        core::WarpCopy(
            args.shmemOutScalesMemObj->template GetAs<uint8_t*>(destPe) + destScaleOffset,
            args.scalesBuf + srcScaleOffset, config.scaleDim * config.scaleTypeSize);
      }
      size_t destTokOffset = (size_t)destTokId * hiddenDim;
      core::WarpCopy<T, 2>(
          args.intraNodeTokBufs.dispatchOut->template GetAs<T*>(destPe) + destTokOffset,
          args.inpTokenBuf + (size_t)srcTokId * hiddenDim, hiddenDim);
    }
  }

  // ---- Replay routing: reuse cached dispDestTokIdMap to scatter payload (backward dispatch) ----
  // #532 (gfx1250 bring-up) split dispatch into the three !replayMode phases above and dropped the
  // replay branch, so replay-mode dispatch (MoriCombine.backward's op.dispatch(routing=...)) moved
  // no payload -> dispatchOut / grad_x stayed stale -> exploding grad norm while the forward (which
  // uses cache-routing dispatch + replay-routing combine) stayed correct. Recover (destPe,
  // destTokId) from the routing map written by the matching cache-routing dispatch -- exactly the
  // pre-#532 else-branch -- and copy metadata + payload. dispTokOffset is left untouched: in replay
  // mode the host takes total_recv from the routing handle, not the kernel's signal, and the
  // completion handshake below is an ordering barrier. destPeTokenCounter, and so the signal,
  // carries the token counts only for the traffic statistics.
  if (args.tokenIndices && args.inpTokenBuf && args.replayMode) {
    const bool counts = args.trafficStats != nullptr;
    for (int i = globalWarpId; i < Npair; i += globalWarpNum) {
      index_t flat = args.dispDestTokIdMap[i];
      index_t destPe = PeFromFlatTokenIndex(config, flat);
      if (destPe >= config.worldSize) continue;  // dropped/deduped by the cached dispatch
      if (counts && laneId == 0) atomicAdd(&s_N[destPe], 1);
      index_t destTokId = LocalTokIdFromFlatTokenIndex(config, flat);
      index_t srcTokId = i / topk;

      if (args.weightsBuf) {
        core::WarpCopy(args.shmemDispatchOutWeightsMemObj->template GetAs<float*>(destPe) +
                           (size_t)destTokId * config.numExpertPerToken,
                       args.weightsBuf + (size_t)srcTokId * config.numExpertPerToken,
                       (size_t)config.numExpertPerToken);
      }
      core::WarpCopy(args.shmemOutIndicesMemObj->template GetAs<index_t*>(destPe) +
                         (size_t)destTokId * config.numExpertPerToken,
                     args.tokenIndices + (size_t)srcTokId * config.numExpertPerToken,
                     (size_t)config.numExpertPerToken);
      if (args.scalesBuf && (config.scaleDim > 0) && (config.scaleTypeSize > 0)) {
        size_t destScaleOffset = (size_t)destTokId * config.scaleDim * config.scaleTypeSize;
        size_t srcScaleOffset = (size_t)srcTokId * config.scaleDim * config.scaleTypeSize;
        core::WarpCopy(
            args.shmemOutScalesMemObj->template GetAs<uint8_t*>(destPe) + destScaleOffset,
            args.scalesBuf + srcScaleOffset, config.scaleDim * config.scaleTypeSize);
      }
      size_t destTokOffset = (size_t)destTokId * hiddenDim;
      core::WarpCopy<T, 2>(
          args.intraNodeTokBufs.dispatchOut->template GetAs<T*>(destPe) + destTokOffset,
          args.inpTokenBuf + (size_t)srcTokId * hiddenDim, hiddenDim);
    }
    if (counts) {
      __syncthreads();
      for (int p = thdId; p < npes; p += blockDim.x) {
        if (s_N[p] == 0) continue;
        const int before = atomicAdd(args.destPeTokenCounter + p, s_N[p]);
        // Performed before this block arrives on dispatchGridBarrier below.
        asm volatile("" ::"v"(before) : "memory");
      }
    }
  }
  call.Settle();
  __syncthreads();
  // ---- Completion: all blocks arrive, then per-peer release-signal ----------------------------
  // THESE TWO WAITS ARE INDEPENDENT, WHICH IS WHY THE SLOT ONE GOES FIRST.
  // Whether the peer has drained last launch's mailbox has nothing to do with whether this
  // rank's slowest block has finished, so running them in that order used to cost cbar + cslot
  // where it can cost max(cbar, cslot). Instrumented at 512: cbar 6.60 -> 1.50 and cslot 3.38
  // -> 4.55, i.e. the sum 9.98 became 6.05; isolated A/B was +8.7% at 512 and +1.6% at 4096
  // on the gfx1250 body (intranode_1250x.hpp lines 811-826).
  //
  // The slot read is against uncached peer memory, so it pays a full fabric round trip even
  // when the slot has long been zero -- issuing it while the grid barrier is still spinning is
  // what hides it. Its address depends only on destPe, so nothing here needs the barrier
  // satisfied.
  //
  // THE WIRE FORMAT IS BYTE-FOR-BYTE UNCHANGED: both are pure spin-waits that write nothing,
  // and the signal store below still happens after BOTH. This is only the order of two reads.
  if (thdId == 0) atomicAdd(args.dispatchGridBarrier, 1);
  call.Report();  // this block has arrived: nothing else waits for it
  index_t* recvTokenNums = args.recvTokenNumMemObj->template GetAs<index_t*>();
  if (globalWarpId == 0) {
    for (int destPe = laneId; destPe < npes; destPe += warpSize) {
      index_t* signal = args.recvTokenNumMemObj->template GetAs<index_t*>(destPe) + myPe;
      shmem::ShmemInt32WaitUntilEquals(signal, 0);
      shmem::ShmemUint32WaitUntilEquals(args.dispatchGridBarrier, gridDim.x);
      __hip_atomic_store(args.dispatchGridBarrier, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      index_t numTokenSignal = core::AtomicLoadRelaxed(args.destPeTokenCounter + destPe) + 1;
      __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      core::AtomicStoreRelaxedSystem(signal, numTokenSignal);
      EpCallSent(args.trafficStats, npes, 0, destPe, static_cast<uint64_t>(numTokenSignal - 1));
      if (laneId == 0)
        EpCallAt(args.trafficStats, npes, 0, npes, static_cast<uint32_t>(EpCallClock()));
    }
  }
  if (globalWarpId == 0) {
    for (int destPe = laneId; destPe < npes; destPe += warpSize) {
      index_t* signal = recvTokenNums + destPe;
      uint32_t at = 0;
      index_t recvTokenNum = EpCallWait(signal, [](index_t v) { return v > 0; }, at) - 1;
      EpCallAt(args.trafficStats, npes, 0, destPe, at);
      __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
      core::AtomicStoreRelaxedSystem(signal, 0);
      // A replay's total is the routing handle's; its signal counts for the statistics only.
      if (!args.replayMode) atomicAdd(args.totalRecvTokenNum, recvTokenNum);
      EpCallRecv(args.trafficStats, npes, 0, destPe, static_cast<uint64_t>(recvTokenNum));
      args.destPeTokenCounter[destPe] = 0;
    }
    if (laneId == 0) {
      args.dispTokOffsetMemObj->template GetAs<index_t*>()[0] = 0;
      EpCallOver(args.trafficStats, npes, 0, EpCallClock());
    }
  }
#ifdef ENABLE_STANDARD_MOE_ADAPT
  if constexpr (EnableStdMoE) {
    InvokeConvertDispatchOutput<T>(args, myPe);
  }
#endif
}

// The statistics of a combine while the reporting block waits for the peers: its last warp reports,
// its first notes when each peer came. Out of line, and nothing kept over the body: the quantized
// combines already spill registers.
#ifdef MORI_ENABLE_METRICS
static __device__ __attribute__((noinline)) void EpCombineWaits(uint64_t* stats, int npes, int myPe,
                                                                int tokens, uint64_t* barrier,
                                                                uint64_t flag) {
  if (stats == nullptr) return;
  const int laneId = threadIdx.x & (warpSize - 1);
  if (threadIdx.x / warpSize == blockDim.x / warpSize - 1) {
    EpCall<warpSize> call(stats, npes, 1, 0, 0, tokens, nullptr, true, laneId);
    call.Report();
  }
  if (threadIdx.x >= npes) return;
  uint32_t at = 0;
  EpCallWait(barrier + laneId, [&](uint64_t v) { return v == flag; }, at);
  EpCallAt(stats, npes, 1, laneId, at);
  // This rank's own flag goes up once all its blocks are here.
  if (laneId == myPe) EpCallAt(stats, npes, 1, npes, at);
}
#else
static __device__ __forceinline__ void EpCombineWaits(uint64_t*, int, int, int, uint64_t*,
                                                      uint64_t) {}
#endif

/* ---------------------------------------------------------------------------------------------- */
/*                                    EpCombineIntraNodeKernel                                    */
/* ---------------------------------------------------------------------------------------------- */
template <typename T, bool UseP2PRead = true, bool EnableStdMoE = false,
          bool UseFp8BlockwiseQuant = false, bool UseWeights = true, int Vec8Top8BlockElems = 0,
          int Vec8AccumNum = 8, bool UseFp4Combine = false>
__device__ __forceinline__ void EpCombineIntraNodeKernel_body(EpDispatchCombineArgs<T> args) {
  using TokT = std::conditional_t<UseFp8BlockwiseQuant, core::CombineInternalFp8, T>;
  // UseFp4Combine reuses the FP8-blockwise staging/scale layout but transports each element as
  // packed FP4 (E2M1, 2/byte -> half the combine bytes). It is a variant of blockwise combine.
  static_assert(!UseFp4Combine || UseFp8BlockwiseQuant,
                "UseFp4Combine builds on the FP8-blockwise combine path");
  static_assert(!UseFp8BlockwiseQuant || std::is_same_v<T, hip_bfloat16>,
                "Fp8 combine quant currently only supports bf16 input");
  static_assert((Vec8Top8BlockElems & (Vec8Top8BlockElems - 1)) == 0,
                "Vec8Top8BlockElems must be 0 or a power of two");
  const EpDispatchCombineConfig& config = args.config;
  int thdId = threadIdx.x;
  int thdNum = blockDim.x;

  int laneId = threadIdx.x & (warpSize - 1);
  int warpId = thdId / warpSize;
  int warpNum = blockDim.x / warpSize;

  int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;
  int globalWarpId = blockIdx.x * warpNum + warpId;
  int globalWarpNum = gridDim.x * warpNum;
  int globalThdNum = gridDim.x * warpNum * warpSize;

  int myPe = config.rank;
  int npes = config.worldSize;
  EpCallEnd<> callEnd(args.trafficStats, npes, 1);
  // The warp that reports leaves the start.
  const bool reports = EpCallReporter() && warpId == warpNum - 1;
  if (reports && laneId == 0) EpCallBegin(args.trafficStats);

  IF_ENABLE_PROFILER(
      INTRANODE_PROFILER_INIT_CONTEXT(profiler, args.profilerConfig, globalWarpId, laneId));
  MORI_TRACE_SEQ(seq, profiler);
  MORI_TRACE_NEXT(seq, Slot::CombineStageInput);

  const uint64_t crossDeviceBarrierFlag = args.crossDeviceBarrierFlag[0];
  // Copy input to shmem registered buffer so that other GPUs can access directly
  index_t totalRecvTokenNum = args.totalRecvTokenNum[0];
  // When TokT != T (e.g. fp8 combine), staging layout uses TokT-sized tokens. FP4 blockwise packs
  // two E2M1 values per byte, so its token region is half the FP8 one -- keep this in sync with
  // EpDispatchCombineConfig::CombineTokenRegionBytes() used by the host staging allocator.
  const size_t hiddenDim = config.HiddenDimSz();
  const size_t hiddenBytes =
      UseFp4Combine ? ((hiddenDim + 1) / 2) * sizeof(TokT) : hiddenDim * sizeof(TokT);
  const size_t weightBytes =
      (UseWeights && args.weightsBuf != nullptr) ? config.numExpertPerToken * sizeof(float) : 0;
  const size_t scaleBytes =
      UseFp8BlockwiseQuant ? static_cast<size_t>(args.fp8BlockwiseCombineScaleDim) * sizeof(float)
                           : 0;
  const size_t combXferBytes = hiddenBytes + scaleBytes + weightBytes;

  if constexpr (EnableStdMoE) {
#ifdef ENABLE_STANDARD_MOE_ADAPT
    InvokeConvertCombineInput<T, UseP2PRead>(args, myPe);
#endif
  } else if constexpr (UseP2PRead) {
    if (args.config.useExternalInpBuffer) {
      for (int i = globalWarpId; i < totalRecvTokenNum; i += globalWarpNum) {
        if constexpr (UseFp8BlockwiseQuant) {
          core::WarpQuantizeToFp8Blockwise<core::CombineInternalFp8>(
              args.intraNodeTokBufs.combineInp->template GetAs<TokT*>() + i * hiddenDim,
              args.shmemInpScalesMemObj->template GetAs<float*>() +
                  i * args.fp8BlockwiseCombineScaleDim,
              args.inpTokenBuf + i * hiddenDim, hiddenDim, args.fp8BlockwiseCombineScaleDim);
        } else {
          core::WarpCopy(args.intraNodeTokBufs.combineInp->template GetAs<T*>() + i * hiddenDim,
                         args.inpTokenBuf + i * hiddenDim, hiddenDim);
        }
      }
    }
    if constexpr (UseWeights) {
      MORI_TRACE_NEXT(seq, Slot::CombineCopyWeights);
      if (args.weightsBuf) {
        for (int i = globalWarpId; i < totalRecvTokenNum; i += globalWarpNum) {
          core::WarpCopy(
              args.shmemInpWeightsMemObj->template GetAs<float*>() + i * config.numExpertPerToken,
              args.weightsBuf + i * config.numExpertPerToken, config.numExpertPerToken);
        }
      }
    }
  } else {
    // When the caller passes a routing handle, args.dispTokIdToSrcTokIdLocal
    // holds a per-call snapshot of the symmetric local view. Otherwise fall
    // back to the shared symmetric buffer.
    const index_t* localSrcMap =
        args.dispTokIdToSrcTokIdLocal != nullptr
            ? args.dispTokIdToSrcTokIdLocal
            : args.dispTokIdToSrcTokIdMemObj->template GetAs<index_t*>(myPe);
    const decltype(totalRecvTokenNum) _cPushEnd = totalRecvTokenNum;
#ifdef ENABLE_PROFILER
    for (int tokenIdx = globalWarpId; tokenIdx < totalRecvTokenNum; tokenIdx += globalWarpNum) {
      index_t destTokId = localSrcMap[tokenIdx];
      index_t destPe = PeFromFlatTokenIndex(config, destTokId);
      index_t destLocalTokId = LocalTokIdFromFlatTokenIndex(config, destTokId);
      uint8_t* destStagingPtr = args.intraNodeTokBufs.combineInp->template GetAs<uint8_t*>(destPe) +
                                SendBufSlotOffset(config, myPe, destLocalTokId) * combXferBytes;
      if constexpr (UseFp8BlockwiseQuant) {
        core::WarpQuantizeToCombineBlockwise<UseFp4Combine, core::CombineInternalFp8>(
            reinterpret_cast<core::CombineInternalFp8*>(destStagingPtr),
            reinterpret_cast<float*>(destStagingPtr + hiddenBytes),
            args.inpTokenBuf + tokenIdx * hiddenDim, hiddenDim, args.fp8BlockwiseCombineScaleDim);
      } else {
        core::WarpCopy(reinterpret_cast<T*>(destStagingPtr),
                       args.inpTokenBuf + tokenIdx * hiddenDim, hiddenDim);
      }
    }
    if constexpr (UseWeights) {
      MORI_TRACE_NEXT(seq, Slot::CombineCopyWeights);
      if (args.weightsBuf) {
        for (int tokenIdx = globalWarpId; tokenIdx < totalRecvTokenNum; tokenIdx += globalWarpNum) {
          index_t destTokId = localSrcMap[tokenIdx];
          index_t destPe = PeFromFlatTokenIndex(config, destTokId);
          index_t destLocalTokId = LocalTokIdFromFlatTokenIndex(config, destTokId);
          uint8_t* destStagingPtr =
              args.intraNodeTokBufs.combineInp->template GetAs<uint8_t*>(destPe) +
              SendBufSlotOffset(config, myPe, destLocalTokId) * combXferBytes;
          core::WarpCopy(reinterpret_cast<float*>(destStagingPtr + hiddenBytes + scaleBytes),
                         args.weightsBuf + tokenIdx * config.numExpertPerToken,
                         config.numExpertPerToken);
        }
      }
    }
#else
    auto _cSendTok = [&](const int tokenIdx) {
      index_t destTokId = localSrcMap[tokenIdx];
      index_t destPe = PeFromFlatTokenIndex(config, destTokId);
      index_t destLocalTokId = LocalTokIdFromFlatTokenIndex(config, destTokId);
      uint8_t* destStagingPtr = args.intraNodeTokBufs.combineInp->template GetAs<uint8_t*>(destPe) +
                                SendBufSlotOffset(config, myPe, destLocalTokId) * combXferBytes;
      if constexpr (UseFp8BlockwiseQuant) {
        core::WarpQuantizeToCombineBlockwise<UseFp4Combine, core::CombineInternalFp8>(
            reinterpret_cast<core::CombineInternalFp8*>(destStagingPtr),
            reinterpret_cast<float*>(destStagingPtr + hiddenBytes),
            args.inpTokenBuf + tokenIdx * hiddenDim, hiddenDim, args.fp8BlockwiseCombineScaleDim);
      } else {
        core::WarpCopy(reinterpret_cast<T*>(destStagingPtr),
                       args.inpTokenBuf + tokenIdx * hiddenDim, hiddenDim);
      }
      if constexpr (UseWeights) {
        if (args.weightsBuf) {
          core::WarpCopy(reinterpret_cast<float*>(destStagingPtr + hiddenBytes + scaleBytes),
                         args.weightsBuf + tokenIdx * config.numExpertPerToken,
                         config.numExpertPerToken);
        }
      }
    };

    constexpr int kRRTile = 512;
    __shared__ int s_rrIdx[kRRTile];
    __shared__ int s_rrCnt[MAX_GPUS_PER_NODE];
    __shared__ int s_rrOff[MAX_GPUS_PER_NODE];
    __shared__ int s_rrFill[MAX_GPUS_PER_NODE];
    __shared__ int s_rrTake[MAX_GPUS_PER_NODE];
    const int _rrEnd = (int)_cPushEnd;
    const int _rrMine =
        (_rrEnd > (int)blockIdx.x) ? ((_rrEnd - 1 - (int)blockIdx.x) / (int)gridDim.x + 1) : 0;
    // Tiles interleave the block's subset rather than cutting consecutive chunks from it, so that
    // every tile still spans the whole recv space once the share outgrows kRRTile. Recv space is
    // clustered by source rank, which is exactly the destination peer here, so a tile covering only
    // part of it holds no token at all for some peers and drives 2-3 links instead of 4. The share
    // is ~0.0565 * maxtok at EP4 / 64 blocks, so a consecutive cut first bites between maxtok 8192
    // and 10240; at 16384 it cost the push phase 822.0us against 497.7us for this form. _rrNT is 1
    // whenever the share fits one tile, and this then reduces to the plain strided draw.
    const int _rrNT = (_rrMine + kRRTile - 1) / kRRTile;
    for (int _rrT = 0; _rrT < _rrNT; ++_rrT) {
      const int _rrTileN = (_rrMine - _rrT + _rrNT - 1) / _rrNT;
      for (int p = thdId; p < npes; p += blockDim.x) {
        s_rrCnt[p] = 0;
        s_rrFill[p] = 0;
        s_rrTake[p] = 0;
      }
      __syncthreads();
      for (int i = thdId; i < _rrTileN; i += blockDim.x) {
        const int t = (int)blockIdx.x + (_rrT + i * _rrNT) * (int)gridDim.x;
        atomicAdd(&s_rrCnt[(int)PeFromFlatTokenIndex(config, localSrcMap[t])], 1);
      }
      __syncthreads();
      if (thdId == 0) {
        int acc = 0;
        for (int p = 0; p < npes; ++p) {
          s_rrOff[p] = acc;
          acc += s_rrCnt[p];
        }
      }
      __syncthreads();
      for (int i = thdId; i < _rrTileN; i += blockDim.x) {
        const int t = (int)blockIdx.x + (_rrT + i * _rrNT) * (int)gridDim.x;
        const int p = (int)PeFromFlatTokenIndex(config, localSrcMap[t]);
        s_rrIdx[s_rrOff[p] + atomicAdd(&s_rrFill[p], 1)] = t;
      }
      __syncthreads();
      for (int _rrIter = 0;; ++_rrIter) {
        int _rrGot = -1;
        if (laneId == 0) {
          for (int s = 0; s < npes; ++s) {
            const int p = (warpId + _rrIter + s) % npes;
            const int e = atomicAdd(&s_rrTake[p], 1);
            if (e < s_rrCnt[p]) {
              _rrGot = s_rrOff[p] + e;
              break;
            }
          }
        }
        _rrGot = __shfl(_rrGot, 0);
        if (_rrGot < 0) break;
        _cSendTok(s_rrIdx[_rrGot]);
      }
      __syncthreads();  // s_rrIdx is reused by the next tile
    }
#endif
  }

  if constexpr (UseP2PRead) {
    if (args.config.useExternalInpBuffer) __threadfence_system();
  }
  // Make sure copy on all GPUs are finished
  MORI_TRACE_NEXT(seq, Slot::CombineBarrier);
  CrossDeviceBarrierIntraNodeKernel(args, crossDeviceBarrierFlag, [&]() {
    if (reports || (EpCallReporter() && warpId == 0))
      EpCombineWaits(args.trafficStats, npes, myPe, args.curRankNumToken,
                     args.crossDeviceBarrierMemObj->template GetAs<uint64_t*>(),
                     crossDeviceBarrierFlag);
  });
  // With a routing handle, the caller owns this tensor (it may still be alive in autograd ctx),
  // so we skip the reset. The next dispatch will allocate or replay its own.
  if (args.dispTokIdToSrcTokIdLocal == nullptr) {
    *args.totalRecvTokenNum = 0;
  }
  if (args.curRankNumToken == 0) return;

  MORI_TRACE_NEXT(seq, Slot::CombineAccumSetup);
  extern __shared__ char sharedMem[];
  // Layout: [srcPtrs] [srcWeightsPtr if UseWeights] [srcScalePtrs if UseFp8BlockwiseQuant];
  // host-side combine_shared_mem() must use the same flags.
  TokT** srcPtrs = reinterpret_cast<TokT**>(sharedMem) + warpId * config.numExpertPerToken;
  float** srcWeightsPtr = nullptr;
  if constexpr (UseWeights) {
    srcWeightsPtr = reinterpret_cast<float**>(sharedMem) + warpNum * config.numExpertPerToken +
                    warpId * config.numExpertPerToken;
  }
  float** srcScalePtrs = nullptr;
  if constexpr (UseFp8BlockwiseQuant) {
    constexpr int scalePtrArrayOffset = UseWeights ? 2 : 1;
    srcScalePtrs = reinterpret_cast<float**>(sharedMem) +
                   scalePtrArrayOffset * warpNum * config.numExpertPerToken +
                   warpId * config.numExpertPerToken;
  }

  MultiWarpIter mwIter(globalWarpNum, args.curRankNumToken, hiddenDim);

  assert(config.numExpertPerToken < warpSize);
  for (int i = globalWarpId; i < (args.curRankNumToken * mwIter.warpsPerItem); i += globalWarpNum) {
    int tokenId, inTokenPartId;
    size_t hiddenDimOffset, hiddenDimSize;
    mwIter.Decode(i, tokenId, inTokenPartId, hiddenDimOffset, hiddenDimSize);

    // Prepare data pointers on different GPUs
    MORI_TRACE_NEXT(seq, Slot::CombinePreparePtrs);
    for (int j = laneId; j < config.numExpertPerToken; j += warpSize) {
      index_t destTokId = args.dispDestTokIdMap[tokenId * config.numExpertPerToken + j];
      index_t destPe = PeFromFlatTokenIndex(config, destTokId);

      if (destPe < config.worldSize) {
        if constexpr (UseP2PRead) {
          index_t destLocalTokId = LocalTokIdFromFlatTokenIndex(config, destTokId);
          srcPtrs[j] = args.intraNodeTokBufs.combineInp->template GetAs<TokT*>(destPe) +
                       destLocalTokId * hiddenDim + hiddenDimOffset;
          if constexpr (UseWeights) {
            srcWeightsPtr[j] = args.shmemInpWeightsMemObj->template GetAs<float*>(destPe) +
                               destLocalTokId * config.numExpertPerToken;
          }
          if constexpr (UseFp8BlockwiseQuant) {
            float* scalePtr = args.shmemInpScalesMemObj->template GetAs<float*>(destPe) +
                              destLocalTokId * args.fp8BlockwiseCombineScaleDim;
            srcScalePtrs[j] = (scalePtr[0] < 0.0f) ? scalePtr : nullptr;
          }
        } else {
          srcPtrs[j] = reinterpret_cast<TokT*>(
                           args.intraNodeTokBufs.combineInp->template GetAs<uint8_t*>(myPe) +
                           SendBufSlotOffset(config, destPe, tokenId) * combXferBytes) +
                       hiddenDimOffset;
          if constexpr (UseWeights) {
            srcWeightsPtr[j] = reinterpret_cast<float*>(
                args.intraNodeTokBufs.combineInp->template GetAs<uint8_t*>(myPe) +
                SendBufSlotOffset(config, destPe, tokenId) * combXferBytes + hiddenBytes +
                scaleBytes);
          }
          if constexpr (UseFp8BlockwiseQuant) {
            float* scalePtr = reinterpret_cast<float*>(
                args.intraNodeTokBufs.combineInp->template GetAs<uint8_t*>(myPe) +
                SendBufSlotOffset(config, destPe, tokenId) * combXferBytes + hiddenBytes);
            srcScalePtrs[j] = (scalePtr[0] < 0.0f) ? scalePtr : nullptr;
          }
        }
      } else {
        srcPtrs[j] = nullptr;
        if constexpr (UseWeights) {
          srcWeightsPtr[j] = nullptr;
        }
        if constexpr (UseFp8BlockwiseQuant) {
          srcScalePtrs[j] = nullptr;
        }
      }
    }

    T* outPtr = args.intraNodeTokBufs.combineOut->template GetAs<T*>() + tokenId * hiddenDim +
                hiddenDimOffset;

    int validAccumCount = config.numExpertPerToken;
    if (config.worldSize <= 4) {
      {
        int isValid = 0;
        TokT* myTokPtr = nullptr;
        float* myScalePtr = nullptr;
        if (laneId < config.numExpertPerToken) {
          myTokPtr = srcPtrs[laneId];
          if constexpr (UseFp8BlockwiseQuant) {
            myScalePtr = srcScalePtrs[laneId];
          }
          isValid = (myTokPtr != nullptr) ? 1 : 0;
        }
        unsigned long long validMask = __ballot(isValid);
        validAccumCount = __popcll(validMask);
        if (validAccumCount < config.numExpertPerToken && isValid) {
          int myPos = __popcll(validMask & ((1ULL << laneId) - 1));
          srcPtrs[myPos] = myTokPtr;
          if constexpr (UseFp8BlockwiseQuant) {
            srcScalePtrs[myPos] = myScalePtr;
          }
        }
      }
    }

    if constexpr (UseFp8BlockwiseQuant) {
      MORI_TRACE_NEXT(seq, Slot::CombineDequantAccum);
      if constexpr (Vec8Top8BlockElems != 0) {
        if (mwIter.warpsPerItem == 1) {
          core::WarpAccumCombineDequantFullBlockVec8Top8<UseFp4Combine, T, core::CombineInternalFp8,
                                                         Vec8Top8BlockElems, Vec8AccumNum>(
              outPtr, reinterpret_cast<const core::CombineInternalFp8* const*>(srcPtrs),
              reinterpret_cast<const float* const*>(srcScalePtrs), hiddenDim);
        } else if ((hiddenDimOffset & 0x7) == 0 && (hiddenDimSize & 0x7) == 0) {
          core::WarpAccumCombineDequantSegmentBlockVec8Top8<
              UseFp4Combine, T, core::CombineInternalFp8, Vec8Top8BlockElems, Vec8AccumNum>(
              outPtr, reinterpret_cast<const core::CombineInternalFp8* const*>(srcPtrs),
              reinterpret_cast<const float* const*>(srcScalePtrs), hiddenDimOffset, hiddenDimSize);
        } else {
          // Misaligned segment: vec8 helper would fault on the load. Tiny scalar fallback.
          core::WarpAccumCombineDequantSegmentScalarTop8<UseFp4Combine, T, core::CombineInternalFp8,
                                                         Vec8Top8BlockElems, Vec8AccumNum>(
              outPtr, reinterpret_cast<const core::CombineInternalFp8* const*>(srcPtrs),
              reinterpret_cast<const float* const*>(srcScalePtrs), hiddenDimOffset, hiddenDimSize,
              hiddenDim, args.fp8BlockwiseCombineScaleDim);
        }
      } else {
        if (mwIter.warpsPerItem == 1) {
          core::WarpAccumCombineDequantFull<UseFp4Combine, T, core::CombineInternalFp8>(
              outPtr, reinterpret_cast<const core::CombineInternalFp8* const*>(srcPtrs),
              reinterpret_cast<const float* const*>(srcScalePtrs), validAccumCount, hiddenDim,
              args.fp8BlockwiseCombineScaleDim);
        } else {
          core::WarpAccumCombineDequantSegment<UseFp4Combine, T, core::CombineInternalFp8>(
              outPtr, reinterpret_cast<const core::CombineInternalFp8* const*>(srcPtrs),
              reinterpret_cast<const float* const*>(srcScalePtrs), validAccumCount, hiddenDimOffset,
              hiddenDimSize, hiddenDim, args.fp8BlockwiseCombineScaleDim);
        }
      }
    } else {
      MORI_TRACE_NEXT(seq, Slot::CombineDequantAccum);
      // 16B vec load + load-first/unroll gather: keep AccumNum*Unroll remote peer reads in flight
      // to hide the interconnect latency.
      core::WarpAccumLF<T, 16>(outPtr, srcPtrs, nullptr, validAccumCount, hiddenDimSize);
    }

    if constexpr (UseWeights) {
      MORI_TRACE_NEXT(seq, Slot::CombineAccumWeights);
      if (args.weightsBuf && inTokenPartId == mwIter.warpsPerItem - 1) {
        core::WarpAccum<float, 4>(args.shmemCombineOutWeightsMemObj->template GetAs<float*>() +
                                      tokenId * config.numExpertPerToken,
                                  srcWeightsPtr, nullptr, config.numExpertPerToken,
                                  config.numExpertPerToken);
      }
    }
  }
}

}  // namespace moe
}  // namespace mori
