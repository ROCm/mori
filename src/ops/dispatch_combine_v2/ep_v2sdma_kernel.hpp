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
// intranode_kernel="v2_sdma": a single-node dispatch and combine that move every byte between
// ranks with the SDMA copy engines (gfx942/gfx950).
//
// Dispatch is one launch, block p for peer p (p == myPe over the loopback queue). Block p reserves
// its rows in p's packed output with one fetch_add on p's counter, then posts runs of adjacent
// tokens from the input straight to base + slot, then the field rows (index, weight, scale,
// source token) and a count FENCE. Combine sends each source's rows back from the expert output:
// a send launch plus a receive launch (pair), or one launch that reduces tokens as their rows land
// (stream). All posts go through ccoSdmaPoster, so other SDMA users of the queues stay correct.
//
// Memory, by EpDispatchCombineArgs region:
//   offSendCount           the words (v2sdma::RowsSlot ... SyncProgress2Slot; v2sdma_words() in
//                          v2_sdma_regions.py mirrors them)
//   offRecvTokenNum        each source's count trigger (RecvCountSlot)
//   offCrossDeviceBarrier  each source's combine epoch ([0, W), the q ^ 1 half at [W, 2W)) and
//                          this rank's round marker at [4W]
//   offDispatchOut         the packed received rows; offOutIndices, offDispatchOutWeights,
//                          offOutScales, offDispTokIdToSrcTokId their fields
//   offStaging             the field rows of each peer, gathered for its tail COPYs
//   offCombineInp          the replies, then the weight fold's landing
//   offCombineOut, offCombineOutWeights   the combine output

#pragma once

#include "src/ops/dispatch_combine_v2/ep_internode_kernel.hpp"

#if defined(CCO_GFX125X)
#error "intranode_kernel=v2_sdma uses the gfx9 SDMA WRITE/FENCE packets"
#endif

// Built as two plans per combine pass: 0 without the weight fold, 1 with it (its registers stay out
// of the plain combines).
#ifndef MORI_V2SDMA_FOLD
#define MORI_V2SDMA_FOLD 0
#endif
// Two queues per peer link, q and q ^ 1, used only when they sit on different engines on every
// rank (ccoSdmaContext.sdmaPairedEngines), from a round hint. Not on gfx942: one engine fills a
// link there, and the second queue's posts and trigger only cost (MI300X: +1..6% at 512-3072).
#if defined(__gfx942__)
#define MORI_V2SDMA_TWO_ENGINES 0
#else
#define MORI_V2SDMA_TWO_ENGINES 1
#endif
#ifndef MORI_V2SDMA_DUAL
#define MORI_V2SDMA_DUAL MORI_V2SDMA_TWO_ENGINES  // dispatch: runs r % 16 < DUAL_B on q ^ 1
#endif
#ifndef MORI_V2SDMA_DUAL_MIN
#define MORI_V2SDMA_DUAL_MIN 512
#endif
#ifndef MORI_V2SDMA_DUAL_B
#define MORI_V2SDMA_DUAL_B 6
#endif
#ifndef MORI_V2SDMA_FIELDQ
#define MORI_V2SDMA_FIELDQ MORI_V2SDMA_TWO_ENGINES  // dispatch: fields + count on q ^ 1
#endif
#ifndef MORI_V2SDMA_FIELDQ_MIN
#define MORI_V2SDMA_FIELDQ_MIN 512
#endif
#ifndef MORI_V2SDMA_CDUAL
#define MORI_V2SDMA_CDUAL MORI_V2SDMA_TWO_ENGINES  // combine: rows split over q and q ^ 1
#endif
#ifndef MORI_V2SDMA_CDUAL_MIN
#define MORI_V2SDMA_CDUAL_MIN 512
#endif
#ifndef MORI_V2SDMA_COOP_MIN
#define MORI_V2SDMA_COOP_MIN 2048  // dispatch: from this many tokens the blocks split the count
#endif
#ifndef MORI_V2SDMA_SMALL
#define MORI_V2SDMA_SMALL 0  // DispatchSmall: few rows to a peer go as one post
#endif
#ifndef MORI_V2SDMA_SMALL_ROWS
#define MORI_V2SDMA_SMALL_ROWS 8  // small dispatch: at most this many rows to a peer go as one post
#endif
#ifndef MORI_V2SDMA_COMBINE_COMPACT
#define MORI_V2SDMA_COMBINE_COMPACT 1  // reduce over at most worldSize rows when topk is larger
#endif
static_assert(MORI_V2SDMA_DUAL_B >= 0 && MORI_V2SDMA_DUAL_B <= 16, "DUAL_B in [0, 16]");

namespace mori {
namespace ops {
namespace v2 {
namespace v2sdma {

// ---------------------------------------------------------------------------------------------
// Words. In the offSendCount region, u64 unless noted:
//   rows[W]       each source's rows this round (combine reads them)
//   errors[2]     counters: [kErrHint] a source's round hint differed from this rank's
//   base[W]       where source s's rows start in this rank's packed output (combine reads it)
//   place[W]      this rank's base at peer d this round, staged for d's COPY and a replay
//   tag[W]        the rows d accepted this round, kept for a replay
//   counter       u32, alone on a 256 B line: the counter peers reserve this rank's rows from
//   then u32 words, one per source: progress (streamed combine), trigger2 (dispatch, q ^ 1),
//   progress2 (streamed combine, q ^ 1), mark (dispatch: the engine has read p's round); then
//   marktag (u32: the round's mark value, the mark COPYs' source)
// Must match v2sdma_words() in python/mori/ops/dispatch_combine_v2/v2_sdma_regions.py.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ size_t RowsSlot(const EpInterNodeDeviceCfg& config, int srcPe) {
  return static_cast<size_t>(srcPe) * sizeof(uint64_t);
}
constexpr int kErrHint = 0;
__device__ __forceinline__ size_t ErrSlot(const EpInterNodeDeviceCfg& config, int which) {
  return (static_cast<size_t>(config.worldSize) + which) * sizeof(uint64_t);
}
__device__ __forceinline__ size_t ReserveBaseSlot(const EpInterNodeDeviceCfg& config, int srcPe) {
  return (static_cast<size_t>(config.worldSize) + 2 + srcPe) * sizeof(uint64_t);
}
__device__ __forceinline__ size_t ReservePlaceSlot(const EpInterNodeDeviceCfg& config, int destPe) {
  return (static_cast<size_t>(config.worldSize) * 2 + 2 + destPe) * sizeof(uint64_t);
}
__device__ __forceinline__ size_t ReserveTagSlot(const EpInterNodeDeviceCfg& config, int destPe) {
  return (static_cast<size_t>(config.worldSize) * 3 + 2 + destPe) * sizeof(uint64_t);
}
__device__ __forceinline__ size_t ReserveCounterSlot(const EpInterNodeDeviceCfg& config) {
  return ((static_cast<size_t>(config.worldSize) * 4 + 2 + 31) / 32 * 32) * sizeof(uint64_t);
}
__device__ __forceinline__ size_t SyncWordsSlot(const EpInterNodeDeviceCfg& config, int which,
                                                int srcPe) {
  return ReserveCounterSlot(config) + 32 * sizeof(uint64_t) +
         static_cast<size_t>(which) * ((config.worldSize + 1) / 2) * sizeof(uint64_t) +
         static_cast<size_t>(srcPe) * sizeof(uint32_t);
}
// SyncProgress[srcPe]: the streamed combine's progress words srcPe's FENCEs write.
__device__ __forceinline__ size_t SyncProgressSlot(const EpInterNodeDeviceCfg& config, int srcPe) {
  return SyncWordsSlot(config, 0, srcPe);
}
// SyncTrigger2[srcPe]: the trigger srcPe's second queue writes (DUAL, FIELDQ).
__device__ __forceinline__ size_t SyncTrigger2Slot(const EpInterNodeDeviceCfg& config, int srcPe) {
  return SyncWordsSlot(config, 1, srcPe);
}
// SyncProgress2[srcPe]: the streamed combine's q ^ 1 progress (CDUAL).
__device__ __forceinline__ size_t SyncProgress2Slot(const EpInterNodeDeviceCfg& config, int srcPe) {
  return SyncWordsSlot(config, 2, srcPe);
}
// Mark[p] (u32): where block p's engine copies MarkTag (u32, the round's epoch + 1) behind every
// read of p's round on q, ahead of its trigger.
__device__ __forceinline__ size_t MarkSlot(const EpInterNodeDeviceCfg& config, int destPe) {
  return SyncWordsSlot(config, 3, destPe);
}
__device__ __forceinline__ size_t MarkTagSlot(const EpInterNodeDeviceCfg& config) {
  return SyncWordsSlot(config, 4, 0);
}
// Each source's count trigger, in the offRecvTokenNum region.
__device__ __forceinline__ size_t RecvCountSlot(int srcPe) {
  return static_cast<size_t>(srcPe) * sizeof(uint64_t);
}

// Counters, not sticky bits: the host keeps what it last saw, so it never has to clear a word the
// device may be adding to.
__device__ __forceinline__ void CountError(const EpDispatchCombineArgs& args,
                                           const EpInterNodeDeviceCfg& config, int which) {
  atomicAdd(reinterpret_cast<unsigned long long*>(
                args.reg(args.offSendCount)->template GetAs<uint8_t*>() + ErrSlot(config, which)),
            1ull);
}

// The round hint (max_num_inp_token_across_ranks, else the capacity), in args.segStride; clamped
// to the per-source receive capacity.
__device__ __forceinline__ int HintOf(const EpDispatchCombineArgs& args,
                                      const EpInterNodeDeviceCfg& config) {
  const uint64_t hint = args.segStride & 0xffffffffull;
  const uint64_t cap = static_cast<uint64_t>(config.MaxNumTokensToRecvPerRank());
  return static_cast<int>(hint < cap ? hint : cap);
}

// The reverse map's encoding: recv slot -> which rank's which input token (srcPe * M + tok), as
// the intranode kernels publish it.
__device__ __forceinline__ int SrcTokenIndex(const EpInterNodeDeviceCfg& config, int pe,
                                             int srcTokId) {
  return pe * config.MaxNumTokensToSendPerRank() + srcTokId;
}

// The queue for traffic to `destPe`: the even channel of (destPe + offset) % n (n even), so
// single-queue traffic stays on the link's first engine and q ^ 1 is the second queue (on another
// engine when ccoSdmaContext.sdmaPairedEngines says so).
// `offset` (args.sdmaQueueOffset) is per op; ops that ask for their own queues get even offsets
// when n is even.
__device__ __forceinline__ int QueueForPe(const ::mori::cco::ccoDevComm& comm, int destPe,
                                          int offset) {
  const uint32_t n = comm.sdma.sdmaNumQueue;
  if (n == 0) return 0;
  const uint32_t q = (static_cast<uint32_t>(destPe) + static_cast<uint32_t>(offset)) % n;
  return static_cast<int>(n % 2 == 0 ? q & ~1u : q);
}

// A region's address in LSA rank `peer`'s memory as mapped here, and in this rank's.
__device__ __forceinline__ void* RegionPeerPtr(const EpInterNodeRegion region, int peer,
                                               size_t offset) {
  return ::mori::cco::ccoGetLsaPeerPtr(EpInterNodeWindow(region), peer,
                                       EpInterNodeOffset(region, offset));
}
__device__ __forceinline__ void* RegionLocalPtr(const EpInterNodeRegion region, size_t offset) {
  return ::mori::cco::ccoGetLocalPtr(EpInterNodeWindow(region), EpInterNodeOffset(region, offset));
}

// ---------------------------------------------------------------------------------------------
// Posting. A run, the packets one doorbell covers, holds at least two packets (cco's rule: an
// engine whose doorbells each cover one packet can stop): a lone COPY goes as two halves, a lone
// FENCE gets a NOP behind it.
// ---------------------------------------------------------------------------------------------
using Poster = ::mori::cco::ccoSdmaPoster;
constexpr uint64_t kCopyBytes = ::mori::cco::CCO_SDMA_COPY_BYTES;
constexpr uint64_t kFenceBytes = ::mori::cco::CCO_SDMA_FENCE_BYTES;
constexpr uint64_t kNopBytes = ::mori::cco::CCO_SDMA_NOP_BYTES;
// A 64-bit trigger: high dword by CONST_FILL, then low dword by FENCE, written once every earlier
// operation on the queue has completed. A poller seeing new-high/old-low never matches: an epoch's
// low half changes every round. No WRITE_LINEAR (see cco.hpp).
constexpr uint64_t kTriggerBytes = ::mori::cco::CCO_SDMA_FILL_BYTES + kFenceBytes;
__device__ __forceinline__ void PlaceTrigger(uint32_t* ring, uint64_t at, void* dst,
                                             uint64_t value) {
  ::mori::cco::ccoSdma::placeFill32(ring, at, static_cast<uint8_t*>(dst) + sizeof(uint32_t),
                                    static_cast<uint32_t>(value >> 32));
  ::mori::cco::ccoSdma::placeFence(ring, at + ::mori::cco::CCO_SDMA_FILL_BYTES, dst,
                                   static_cast<uint32_t>(value));
}

// CDUAL in this round: q ^ 1 is a queue on the link's other engine, on every rank
// (sdmaPairedEngines; one engine would only slow both halves).
__device__ __forceinline__ bool SyncCombineDual(const ::mori::cco::ccoDevComm& comm, int hint) {
  return MORI_V2SDMA_CDUAL != 0 && comm.sdma.sdmaPairedEngines != 0 &&
         hint >= MORI_V2SDMA_CDUAL_MIN;
}
// The dispatch marks its round (cross_device_barrier[4 npes], local) with the epoch the combine
// runs at, bit 63 set so a never-written slot cannot match.
constexpr uint64_t kSyncRoundBit = 1ull << 63;
__device__ __forceinline__ uint64_t* SyncRoundSlot(const EpDispatchCombineArgs& args, int npes) {
  return args.reg(args.offCrossDeviceBarrier)->template GetAs<uint64_t*>() + 4 * npes;
}
__device__ __forceinline__ bool SyncRoundCombineDual(const EpDispatchCombineArgs& args,
                                                     const ::mori::cco::ccoDevComm& comm, int npes,
                                                     int hint, uint64_t flag) {
  return SyncCombineDual(comm, hint) && *SyncRoundSlot(args, npes) == (flag | kSyncRoundBit);
}

// A combine reply: lane 0 places the rows, an optional second payload (the weight fold's rows)
// and the epoch trigger in one reservation with one doorbell. Warp-collective; `bytes`
// warp-uniform. kLoFence: the slot's high half already holds this epoch's (the previous round
// wrote it), so one FENCE of the low half suffices except on the round the low half wraps to 0.
// A payload past one COPY's reach goes through the chunked put first.
template <bool kLoFence>
__device__ __forceinline__ void PostReply(const ::mori::cco::ccoDevComm& comm, int peer,
                                          int queueId, void* dst, void* src, size_t bytes,
                                          void* notifyDst, uint64_t notifyValue,
                                          Poster* opened = nullptr, void* dst2 = nullptr,
                                          void* src2 = nullptr, size_t bytes2 = 0) {
  const int lane = threadIdx.x & (warpSize - 1);
  const bool big =
      bytes > ::mori::cco::CCO_SDMA_MAX_COPY_BYTES || bytes2 > ::mori::cco::CCO_SDMA_MAX_COPY_BYTES;
  if (big) {
    ::mori::cco::ccoSdma sdma{comm};
    sdma.putPtr<::mori::cco::ccoCoopWarp>(peer, dst, src, bytes, queueId);
    if (bytes2 != 0) sdma.putPtr<::mori::cco::ccoCoopWarp>(peer, dst2, src2, bytes2, queueId);
  }
  if (lane != 0) return;
  ::mori::cco::ccoSdma sdma{comm};
  ::mori::cco::ccoSdmaQueueDeviceHandle* qh = sdma.queueHandle(peer, queueId);
  const uint64_t copy1 = (bytes != 0 && !big) ? kCopyBytes : 0;
  const uint64_t copyBytes = copy1 + ((bytes2 != 0 && !big) ? kCopyBytes : 0);
  const bool lo = kLoFence && static_cast<uint32_t>(notifyValue) != 0;
  const uint64_t trigBytes = lo ? kFenceBytes : kTriggerBytes;
  // A lone FENCE (no rows) gets a NOP: two packets per run.
  const uint64_t nopBytes = (lo && copyBytes == 0) ? kNopBytes : 0;
  Poster sq;
  if (opened)
    sq = *opened;
  else
    sq.open(qh);
  const uint64_t base = sq.reserve(copyBytes + trigBytes + nopBytes, qh);
  if (copy1 != 0) ::mori::cco::ccoSdma::placeCopy(sq.h.queueBuf, base, dst, src, bytes);
  if (copyBytes != copy1)
    ::mori::cco::ccoSdma::placeCopy(sq.h.queueBuf, base + copy1, dst2, src2, bytes2);
  if (lo)
    ::mori::cco::ccoSdma::placeFence(sq.h.queueBuf, base + copyBytes, notifyDst,
                                     static_cast<uint32_t>(notifyValue));
  else
    PlaceTrigger(sq.h.queueBuf, base + copyBytes, notifyDst, notifyValue);
  if (nopBytes != 0) ::mori::cco::ccoSdma::placeNop(sq.h.queueBuf, base + copyBytes + trigBytes);
  sq.publish();
}

// The field rows staged for each peer: index, weight, scale and source-token blocks of
// worldSize * MaxNumTokensToSendPerRank rows each, 256 B aligned (v2sdma_staging_layout()).
constexpr int kFields = 5;  // lane 0: the base; lanes 1..4: index, weight, scale, source token
struct FieldLayout {
  size_t index;
  size_t weight;
  size_t scale;
  size_t srcTok;
};
__device__ __forceinline__ size_t Align256(size_t bytes) {
  return (bytes + 255) & ~static_cast<size_t>(255);
}
__device__ __forceinline__ FieldLayout StagingLayoutOf(const EpInterNodeDeviceCfg& config) {
  const size_t rows = static_cast<size_t>(config.MaxNumTokensToSend());
  FieldLayout layout;
  layout.index = 0;
  layout.weight = Align256(layout.index + rows * config.IndexBytes());
  layout.scale = Align256(layout.weight + rows * config.WeightBytes());
  layout.srcTok = Align256(layout.scale + rows * config.ScaleBytes());
  return layout;
}

// A dispatch tail: lanes < kFields carry a COPY each (zero bytes: none), then the count FENCE, in
// one reservation in lane order; a run with no COPY gets a NOP behind the FENCE. Warp-collective;
// lane 0 posts through `sp`. `countDst` is a peer address as mapped here. A COPY past one packet's
// reach goes through the chunked put first.
__device__ __forceinline__ void PostFields(const ::mori::cco::ccoDevComm& comm, int peer,
                                           int queueId, ::mori::cco::ccoWindow_t win,
                                           size_t dstOffset, size_t srcOffset, size_t bytes,
                                           void* countDst, uint32_t count, Poster* sp,
                                           ::mori::cco::ccoSdmaQueueDeviceHandle* qh,
                                           uint32_t* ring, uint8_t* peerBase, uint8_t* localBase,
                                           void* markDst = nullptr, void* markSrc = nullptr) {
  ::mori::cco::ccoSdma sdma{comm};
  const int lane = threadIdx.x & (warpSize - 1);
  const bool big = __ballot(bytes > ::mori::cco::CCO_SDMA_MAX_COPY_BYTES) != 0;
  if (big) {
    for (int f = 0; f < kFields; ++f) {
      const size_t n = __shfl(static_cast<unsigned long long>(bytes), f);
      const size_t dst = __shfl(static_cast<unsigned long long>(dstOffset), f);
      const size_t src = __shfl(static_cast<unsigned long long>(srcOffset), f);
      if (n != 0) sdma.put<::mori::cco::ccoCoopWarp>(peer, win, dst, win, src, n, queueId);
    }
  }
  // markDst: one more COPY (local, 4 bytes), the last before the FENCE.
  const unsigned long long copies = (big ? 0ull : __ballot(lane < kFields && bytes != 0)) |
                                    (markDst != nullptr ? (1ull << kFields) : 0ull);
  const uint64_t copyBytes = static_cast<uint64_t>(__popcll(copies)) * kCopyBytes;
  const uint64_t nopBytes = copies == 0 ? kNopBytes : 0;
  const uint64_t total = copyBytes + kFenceBytes + nopBytes;
  uint64_t base = 0;
  if (lane == 0) base = sp->reserve(total, qh);
  base = __shfl(static_cast<unsigned long long>(base), 0);
  const uint64_t at =
      base + static_cast<uint64_t>(__popcll(copies & ((1ull << lane) - 1ull))) * kCopyBytes;
  if (lane < kFields && ((copies >> lane) & 1ull))
    ::mori::cco::ccoSdma::placeCopy(ring, at, peerBase + dstOffset, localBase + srcOffset, bytes);
  if (lane == kFields && markDst != nullptr)
    ::mori::cco::ccoSdma::placeCopy(ring, at, markDst, markSrc, sizeof(uint32_t));
  if (lane == 0) {
    ::mori::cco::ccoSdma::placeFence(ring, base + copyBytes, countDst, count);
    if (nopBytes != 0) ::mori::cco::ccoSdma::placeNop(ring, base + copyBytes + kFenceBytes);
  }
  ::mori::cco::ccoSdmaPublishStores();  // every placer's stores before the doorbell
  __builtin_amdgcn_wave_barrier();
  if (lane == 0) sp->publish();
}

// A lone FENCE on (q, its poster): FENCE + NOP in one run.
__device__ __forceinline__ void PostFence(Poster& sp, ::mori::cco::ccoSdmaQueueDeviceHandle* qh,
                                          uint32_t* ring, void* dst, uint32_t value) {
  const uint64_t at = sp.reserve(kFenceBytes + kNopBytes, qh);
  ::mori::cco::ccoSdma::placeFence(ring, at, dst, value);
  ::mori::cco::ccoSdma::placeNop(ring, at + kFenceBytes);
  sp.publish();
}

// ---------------------------------------------------------------------------------------------
// The reduce, on source pointers held in registers (static indexing, null = no source).
// ---------------------------------------------------------------------------------------------
// The wave's value of a pointer every lane holds the same of, in scalar registers: a null test on
// it is then a scalar branch.
__device__ __forceinline__ uint64_t WaveUniformU64(uint64_t v) {
  const uint64_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
  const uint64_t hi =
      static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v >> 32)));
  return (hi << 32) | lo;
}
template <typename P>
__device__ __forceinline__ P* WaveUniform(P* p) {
  return reinterpret_cast<P*>(WaveUniformU64(reinterpret_cast<uint64_t>(p)));
}

// E floats to E T's in a 16-byte vector. bf16 on gfx950 uses the packed hardware convert (same
// round-to-nearest-even as hip_bfloat16's, without its branchy software path).
template <typename T, int E>
__device__ __forceinline__ uint4 PackAccum(const float (&acc)[E]) {
  uint4 r;
#if defined(__gfx950__)
  if constexpr (std::is_same_v<T, hip_bfloat16> || std::is_same_v<T, __hip_bfloat16>) {
    typedef float F2 __attribute__((ext_vector_type(2)));
    typedef __bf16 B2 __attribute__((ext_vector_type(2)));
    uint32_t* w = reinterpret_cast<uint32_t*>(&r);
#pragma unroll
    for (int p = 0; p < E / 2; ++p)
      w[p] =
          __builtin_bit_cast(uint32_t, __builtin_convertvector(F2{acc[2 * p], acc[2 * p + 1]}, B2));
    return r;
  }
#endif
  T* y = reinterpret_cast<T*>(&r);
#pragma unroll
  for (int e = 0; e < E; ++e) y[e] = T(acc[e]);
  return r;
}

// out = sum of the non-null rows, 16 B per lane per step through buffer loads and stores off
// wave-uniform row bases (generic accesses make the compiler wait for every outstanding access
// before each load, since a flat store may hit LDS).
template <typename T, int kTopk>
__device__ __forceinline__ void CombineReduceRegs(T* out_, const T* const (&src_)[kTopk],
                                                  size_t nelems) {
  constexpr int E = 16 / sizeof(T);
  constexpr int kRsrcWord3 = 0x00020000;
  const int lane = threadIdx.x & (warpSize - 1);
  const int bytes = static_cast<int>(nelems * sizeof(T));
  __amdgpu_buffer_rsrc_t rs[kTopk];
  bool has[kTopk];
#pragma unroll
  for (int k = 0; k < kTopk; ++k) {
    const T* p = WaveUniform(src_[k]);
    has[k] = p != nullptr;
    rs[k] = __builtin_amdgcn_make_buffer_rsrc(const_cast<T*>(p), 0, bytes, kRsrcWord3);
  }
  T* out = WaveUniform(out_);
  const __amdgpu_buffer_rsrc_t ro = __builtin_amdgcn_make_buffer_rsrc(out, 0, bytes, kRsrcWord3);
  const size_t span = static_cast<size_t>(warpSize) * E;
  size_t off = 0;
  for (; off + span <= nelems; off += span) {
    const int voff = static_cast<int>((off + lane * E) * sizeof(T));
    uint4 v[kTopk];
#pragma unroll
    for (int k = 0; k < kTopk; ++k)
      if (has[k]) {
        const auto x = __builtin_amdgcn_raw_buffer_load_b128(rs[k], voff, 0, 0);
        v[k] = *reinterpret_cast<const uint4*>(&x);
      }
    float acc[E] = {};
#pragma unroll
    for (int k = 0; k < kTopk; ++k)
      if (has[k]) {
        const T* x = reinterpret_cast<const T*>(&v[k]);
#pragma unroll
        for (int e = 0; e < E; ++e) acc[e] += float(x[e]);
      }
    uint4 r = PackAccum<T, E>(acc);
    __builtin_amdgcn_raw_buffer_store_b128(
        *reinterpret_cast<decltype(__builtin_amdgcn_raw_buffer_load_b128(ro, 0, 0, 0))*>(&r), ro,
        voff, 0, 0);
  }
  for (size_t e = off + lane; e < nelems; e += warpSize) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < kTopk; ++k)
      if (has[k]) acc += float(src_[k][e]);
    out[e] = T(acc);
  }
}

// A token has at most one row per PE (dispatch nulls the rest), so with topk > npes the rows fit
// in npes registers: the non-null ones, in order, packed by wave-uniform selects.
template <int kTopk, int kNpes>
inline constexpr int CombineRows = (MORI_V2SDMA_COMBINE_COMPACT && kTopk > kNpes) ? kNpes : kTopk;
template <typename T, int kTopk, int kN>
__device__ __forceinline__ void CompactRows(const T* const (&all)[kTopk], const T* (&out)[kN]) {
  if constexpr (kN == kTopk) {
#pragma unroll
    for (int j = 0; j < kTopk; ++j) out[j] = all[j];
  } else {
#pragma unroll
    for (int k = 0; k < kN; ++k) out[k] = nullptr;
    int c = 0;
#pragma unroll
    for (int j = 0; j < kTopk; ++j) {
      if (all[j] != nullptr) {
#pragma unroll
        for (int k = 0; k < kN; ++k)
          if (k == c) out[k] = all[j];
        ++c;
      }
    }
  }
}
// A warp's slice of a token's row: whole 16 B x 64-lane steps, so no slice ends in the scalar tail.
template <typename T>
__device__ __forceinline__ constexpr size_t CombineGranularity() {
  return 64 * (16 / sizeof(T));
}

// v2_sdma's weight fold: a reply's weight rows (topk floats) land past offCombineInp's hidden rows,
// at [slot] = SendBufSlotOffset(pe, j) (v2_sdma_regions sizes it).
__device__ __forceinline__ size_t SyncWeightLanding(const EpInterNodeDeviceCfg& config,
                                                    size_t slot) {
  return static_cast<size_t>(config.MaxNumTokensToSend()) * config.hiddenDim *
             config.maxTokenTypeSize +
         slot * config.numExpertPerToken * sizeof(float);
}
// The weight fold for one token (wave-uniform ids, one per top-k entry; later entries for a rank
// are null): lane k sums element k of the token's weight row over its distinct destination ranks,
// a peer's from the reply at landing[destTokId], own rows' from `own` at [destTokId] (the staged
// received weights, shifted by the own rows' base).
template <int kTopk>
__device__ __forceinline__ void SyncFoldWeights(const EpInterNodeDeviceCfg& config,
                                                const index_t (&ids)[kTopk], int token, int myPe,
                                                const float* landing, const float* own,
                                                float* out) {
  const int lane = threadIdx.x & (warpSize - 1);
  if (lane >= kTopk) return;
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < kTopk; ++j) {
    const int d = PeFromSendBufSlotOffset(config, ids[j]);
    if (d < config.worldSize)
      acc += (d != myPe ? landing : own)[static_cast<size_t>(ids[j]) * kTopk + lane];
  }
  out[static_cast<size_t>(token) * kTopk + lane] = acc;
}

// The count trigger: (epoch + 1) & 0xff << 24 | hint % 251 << 16 | rows + 1 (rows <= 65534),
// written by one FENCE. The hint (args.segStride) is a per-round value every rank shares: it picks
// the queues and the combine, so ranks that disagree hang; the trigger carries it as hint % 251 to
// count a mismatch.

__device__ __forceinline__ uint32_t SyncHintFold(int hint) {
  return static_cast<uint32_t>(hint) % 251u;
}
__device__ __forceinline__ uint32_t SyncTrigger(uint64_t flag, int hint, int rows) {
  return ((static_cast<uint32_t>(flag + 1) & 0xffu) << 24) | (SyncHintFold(hint) << 16) |
         static_cast<uint32_t>(rows + 1);
}

// The pass's field rows as flat gathers (tok[r] -> row0 + r), kU loads in flight per thread.
template <typename V, int kU = 4, typename Src>
__device__ __forceinline__ void SyncGather(V* dst, Src src, int n, int t, int nt) {
  for (int e0 = t; e0 < n; e0 += nt * kU) {
    V v[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int e = e0 + u * nt;
      if (e < n) v[u] = src(e);
    }
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int e = e0 + u * nt;
      if (e < n) dst[e] = v[u];
    }
  }
}

// A token's routing row in as few loads as its alignment allows: `vec` says the routing starts
// on a 16-byte boundary (int4 rows when K % 4 == 0, int2 when K % 2 == 0).
template <int K>
__device__ __forceinline__ void SyncLoadIds(const index_t* row, index_t (&ids)[K], bool vec) {
  static_assert(sizeof(index_t) == 4, "32-bit expert ids");
  if constexpr (K % 4 == 0) {
    if (vec) {
#pragma unroll
      for (int i = 0; i < K / 4; ++i) {
        const int4 v = reinterpret_cast<const int4*>(row)[i];
        ids[4 * i] = v.x, ids[4 * i + 1] = v.y, ids[4 * i + 2] = v.z, ids[4 * i + 3] = v.w;
      }
      return;
    }
  } else if constexpr (K % 2 == 0) {
    if (vec) {
#pragma unroll
      for (int i = 0; i < K / 2; ++i) {
        const int2 v = reinterpret_cast<const int2*>(row)[i];
        ids[2 * i] = v.x, ids[2 * i + 1] = v.y;
      }
      return;
    }
  }
#pragma unroll
  for (int k = 0; k < K; ++k) ids[k] = row[k];
}

// Wait for a count trigger of this round (8-bit epoch tag, nonzero count); returns it.
__device__ __forceinline__ uint32_t SyncAwaitTrigger(uint32_t* word, uint32_t tag) {
  uint32_t v;
  while (((v = __hip_atomic_load(word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) >> 24) !=
             tag ||
         (v & 0xffffu) == 0)
    __builtin_amdgcn_s_sleep(1);
  return v;
}

#ifndef MORI_V2SDMA_KMAX
#define MORI_V2SDMA_KMAX 5  // most chunks per peer
#endif
#ifndef MORI_V2SDMA_LMIN
#define MORI_V2SDMA_LMIN 32  // fewest rows in the last chunk
#endif
#ifndef MORI_V2SDMA_NO_GATE
#define MORI_V2SDMA_NO_GATE 0  // negative control: reduce without waiting for the rows
#endif
static_assert(MORI_V2SDMA_KMAX >= 1 && MORI_V2SDMA_KMAX <= 16 && MORI_V2SDMA_LMIN >= 1 &&
                  MORI_V2SDMA_LMIN <= (1 << 14),
              "MORI_V2SDMA_KMAX in [1, 16], MORI_V2SDMA_LMIN in [1, 16384]");

// Progress after the last chunk: above any row count (S <= 65534).
constexpr uint32_t kSyncDone = 0xffffu;

// Chunks of an n-row segment: the fewest with LMIN << K >= n, at most KMAX.
__host__ __device__ constexpr int SyncChunks(int n) {
  int k = 1;
  while (k < MORI_V2SDMA_KMAX && (MORI_V2SDMA_LMIN << k) < n) ++k;
  return k;
}
// Chunk k's first row: from the end lmin, 2 lmin, 4 lmin, ...; chunk 0 the rest.
__host__ __device__ constexpr int SyncChunkBound(int n, int k) {
  const int chunks = SyncChunks(n);
  if (k <= 0) return 0;
  if (k >= chunks) return n;
  const int span = (1 << chunks) - 1, fit = (n + span - 1) / span;
  const int lmin = fit > MORI_V2SDMA_LMIN ? fit : MORI_V2SDMA_LMIN;  // grows past KMAX
  return n - lmin * ((1 << (chunks - k)) - 1);
}

#ifndef MORI_V2SDMA_SPLIT
#define MORI_V2SDMA_SPLIT 1024  // streamed combine: items of at most this many hidden elements
#endif

}  // namespace v2sdma

/* ------------------------------- EpV2SdmaDispatch ---------------------------------------------
 */

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpV2SdmaDispatch_body(EpDispatchCombineArgs args,
                                      const ::mori::cco::ccoDevComm& comm) {
  // The exit ticket counts 2 grid arrivals in 8 bits, the received rows in 24.
  static_assert(kConfig.worldSize <= 64, "ticket arrivals fit 8 bits");
  DEF_COMMON_VARS;
  constexpr int numEpt = kConfig.numExpertPerToken;
  constexpr uint64_t kPkt = ::mori::cco::CCO_SDMA_COPY_BYTES;
  // As ReservePostRows: a receive cap below the send capacity can refuse rows.
  constexpr bool kCapped =
      kConfig.maxTotalRecvTokens > 0 &&
      (kConfig.maxTotalRecvTokens + kConfig.worldSize - 1) / kConfig.worldSize <
          kConfig.maxNumInpTokenPerRank;
  __shared__ int waveRows[16], waveRuns[16], waveCount[16];
  __shared__ int passTok[1024];  // per pass row (slot - carry): its token
  __shared__ uint64_t passBase, passBase2, epochFlag;
  __shared__ uint32_t rowBase, rowCount;  // this rank's rows in p's output: first, accepted

  const int p = blockId;
  const int peer = p - args.lsaBase;
  const bool self = p == myPe;
  const int q = v2sdma::QueueForPe(comm, p, args.sdmaQueueOffset);
  const int hint = v2sdma::HintOf(args, config);
  const int tokens = args.curRankNumToken;
  const index_t null = NullSendBufSlotOffset(config);
  const unsigned long long below = (1ull << laneId) - 1ull;
  const unsigned long long above = laneId + 1 < warpSize ? ~0ull << (laneId + 1) : 0ull;
  const EpInterNodeRegion counts = args.reg(args.offRecvTokenNum);
  const EpInterNodeRegion wordRegion = args.reg(args.offSendCount);
  const uint8_t* input = static_cast<const uint8_t*>(args.inpTokenBuf);
  uint8_t* rows =
      static_cast<uint8_t*>(v2sdma::RegionPeerPtr(args.reg(args.offDispatchOut), peer, 0));
  constexpr bool kSmall = MORI_V2SDMA_SMALL != 0;
  // The window's bases, read here: past the first store a load waits for every earlier store's ack,
  // so the posts' and the receive's addresses are these plus offsets.
  uint8_t* const winPeer =
      static_cast<uint8_t*>(::mori::cco::ccoGetLsaPeerPtr(EpInterNodeWindow(wordRegion), peer, 0));
  uint8_t* const winLocal =
      static_cast<uint8_t*>(::mori::cco::ccoGetLocalPtr(EpInterNodeWindow(wordRegion), 0));
  uint8_t* const wordsLocal = winLocal + EpInterNodeOffset(wordRegion, 0);
  // Addresses in p's window (computed where used: held across the kernel they would spill).
  auto peerAt = [&](uint64_t region, size_t offset) {
    return winPeer + EpInterNodeOffset(args.reg(region), offset);
  };
  ::mori::cco::ccoSdma sdma{comm};
  ::mori::cco::ccoSdmaQueueDeviceHandle* const qh = v2sdma::WaveUniform(sdma.queueHandle(peer, q));
  uint32_t* const ring = v2sdma::WaveUniform(::mori::cco::ccoSdma::ring(qh));
  // Thread 0 posts block p's packets on (peer, q) (v2sdma::Poster).
  v2sdma::Poster sq{};
  // DUAL: some runs go on q ^ 1, a queue on the link's other engine (sdmaPairedEngines, the same
  // on every rank).
  constexpr bool kDual = MORI_V2SDMA_DUAL != 0;
  constexpr bool kFieldQ = MORI_V2SDMA_FIELDQ != 0;
  constexpr bool kTwoQ = kDual || kFieldQ;
  const int q2 = kTwoQ && comm.sdma.sdmaPairedEngines != 0 ? (q ^ 1) : q;
  // FIELDQ: p's field rows and count go on q2 (the link's other engine) so they land while the runs
  // are still in flight; q's FENCE then only says the runs landed. Same rule on both ends.
  const bool fq = kFieldQ && q2 != q && !self && hint >= MORI_V2SDMA_FIELDQ_MIN;
  // DUAL: some runs on q2, behind which q2 writes its own trigger. Same rule on both ends.
  // Not the loopback segment: both its queues sit on engine 0.
  const bool dq = kDual && q2 != q && !self && hint >= MORI_V2SDMA_DUAL_MIN;
  // Loaded only for a two-queue round: below the thresholds they would sit on the critical path.
  [[maybe_unused]] ::mori::cco::ccoSdmaQueueDeviceHandle* const qh2 =
      kTwoQ && (dq || fq) ? v2sdma::WaveUniform(sdma.queueHandle(peer, q2)) : qh;
  [[maybe_unused]] uint32_t* const ring2 =
      kTwoQ && (dq || fq) ? v2sdma::WaveUniform(::mori::cco::ccoSdma::ring(qh2)) : ring;

  [[maybe_unused]] v2sdma::Poster sq2{};
  // Only thread 0 reads the epoch, so every read precedes its block's exit ticket.
  if (thdId == 0) {
    sq.open(qh);
    if (dq || fq) sq2.open(qh2);
    epochFlag = args.crossDeviceBarrierFlag[0];
    rowBase = 0;  // a rank with no tokens never reserves
    rowCount = 0;
  }

  // Count: this rank's tokens with an entry for p, ahead of the first placement (it needs the
  // base). Up to warpSize tokens pass 0 holds them all and counts them itself. From COOP_MIN
  // tokens block b counts its 1 / gridDim share for every peer into destPeTokenCounter (zero
  // between rounds), then the blocks meet once on dispatchGridBarrier (the exit ticket then ends
  // at 2 gridDim).
  // Replay (args.replayMode): the routing is the dest map the last fresh round wrote (the
  // handle's), not the indices; no count and no reservation; the slots come out the same, and the
  // rows go to the bases that round staged.
  const bool replay = args.replayMode != 0;
  const bool early = !replay && tokens <= warpSize;
  const bool coop = !replay && !early && tokens >= MORI_V2SDMA_COOP_MIN;
  const bool vecIds = (reinterpret_cast<uintptr_t>(args.tokenIndices) & 15) == 0;
  constexpr int kCountU = 4;  // coop: tokens per thread per step, their loads issued together
  int want = 0;
  if (replay) {
    // Every row lives unless a receive cap refused some last time (rowCount, set below).
    want = tokens;
  } else if (early) {
  } else if (!coop) {
    int mine = 0;
    for (int b = 0; b < tokens; b += thdNum) {
      const int tok = b + thdId;
      bool hit = false;
      if (tok < tokens) {
        index_t ids[numEpt];
        v2sdma::SyncLoadIds<numEpt>(args.tokenIndices + tok * numEpt, ids, vecIds);
#pragma unroll
        for (int k = 0; k < numEpt; ++k)
          hit |= ids[k] >= 0 && ids[k] < npes * config.numExpertPerRank &&
                 ids[k] / config.numExpertPerRank == p;
      }
      mine += __popcll(__ballot(hit));
    }
    if (laneId == 0) waveCount[warpId] = mine;
    __syncthreads();
    for (int w = 0; w < warpNum; ++w) want += waveCount[w];
  } else {
    const int share = (tokens + gridDim.x - 1) / gridDim.x;
    const int t0 = blockId * share, t1 = min(tokens, t0 + share);
    constexpr int kNpes = kConfig.worldSize;
    static_assert(kNpes <= 64, "one peer bit per entry");
    int perPeer[kNpes] = {};
    for (int b = t0; b < t1; b += thdNum * kCountU) {
      index_t ids[kCountU][numEpt];
#pragma unroll
      for (int u = 0; u < kCountU; ++u) {
        const int tok = b + u * thdNum + thdId;
        if (tok < t1) {
          v2sdma::SyncLoadIds<numEpt>(args.tokenIndices + tok * numEpt, ids[u], vecIds);
        } else {
#pragma unroll
          for (int k = 0; k < numEpt; ++k) ids[u][k] = -1;
        }
      }
#pragma unroll
      for (int u = 0; u < kCountU; ++u) {
        uint64_t peers = 0;
#pragma unroll
        for (int k = 0; k < numEpt; ++k)
          if (ids[u][k] >= 0 && ids[u][k] < npes * config.numExpertPerRank)
            peers |= 1ull << (ids[u][k] / config.numExpertPerRank);
#pragma unroll
        for (int d = 0; d < kNpes; ++d) perPeer[d] += __popcll(__ballot((peers >> d) & 1ull));
      }
    }
    if (laneId == 0) {
#pragma unroll
      for (int d = 0; d < kNpes; ++d)
        if (perPeer[d]) atomicAdd(args.destPeTokenCounter + d, static_cast<index_t>(perPeer[d]));
      __threadfence();
    }
    __syncthreads();
    if (thdId == 0) {
      __hip_atomic_fetch_add(args.dispatchGridBarrier, 1u, __ATOMIC_RELEASE,
                             __HIP_MEMORY_SCOPE_AGENT);
      while (
          (__hip_atomic_load(args.dispatchGridBarrier, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) &
           0xffu) < gridDim.x)
        __builtin_amdgcn_s_sleep(1);
      waveCount[0] = __hip_atomic_load(args.destPeTokenCounter + p, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
      args.destPeTokenCounter[p] = 0;  // every block added before it arrived
    }
    __syncthreads();
    want = waveCount[0];
  }
  // Thread 0 reserves; the base is read (the round trip waited for) only at the first placement.
  [[maybe_unused]] uint32_t pending = 0;
  auto reserve = [&]() {
    if (want > 0)
      pending = __hip_atomic_fetch_add(static_cast<uint32_t*>(v2sdma::RegionPeerPtr(
                                           wordRegion, peer, v2sdma::ReserveCounterSlot(config))),
                                       static_cast<uint32_t>(want), __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
    if constexpr (kCapped) {
      // What fits under the receive cap; nothing placed is base 0, inside the receiver's check.
      const int64_t room = static_cast<int64_t>(config.MaxNumTokensToRecv()) - pending;
      const uint32_t ok =
          room <= 0 ? 0u
                    : (room < want ? static_cast<uint32_t>(room) : static_cast<uint32_t>(want));
      rowCount = ok;
      rowBase = ok ? pending : 0u;
    } else {
      rowBase = 0;
    }
  };
  if (replay && thdId == 0) {
    // What the last fresh round staged at its tail for p: base and rows accepted.
    const uint8_t* staged = wordRegion->template GetAs<const uint8_t*>();
    rowBase = static_cast<uint32_t>(
        *reinterpret_cast<const uint64_t*>(staged + (self ? v2sdma::ReserveBaseSlot(config, myPe)
                                                          : v2sdma::ReservePlaceSlot(config, p))));
    if constexpr (kCapped)
      rowCount = static_cast<uint32_t>(
          *reinterpret_cast<const uint64_t*>(staged + v2sdma::ReserveTagSlot(config, p)));
  } else if (!early && thdId == 0) {
    reserve();
  }
  // Rows accepted (a shared read, past the first pass's barrier when capped).
  auto accepted = [&]() { return kCapped ? static_cast<int>(rowCount) : want; };

  // Small: a one-pass round with few rows to p posts them as one reservation and one doorbell: the
  // runs, each run's index, weight and scale rows straight from the inputs, the source-token rows
  // (staged while the base is coming), the base, then the trigger. posted: that post went out.
  bool onePost = false, posted = false;
  const int nf = 1 + (args.weightsBuf != nullptr) + (args.scalesBuf != nullptr && scaleBytes > 0);
  int carry = 0;  // p's tokens before this pass
  for (int base = 0, width = warpSize; base < tokens; base += width, width = thdNum) {
    // Lane = token: its first entry for p. Block p nulls p's later entries, block 0 the dropped.
    const int tok = base + thdId;
    int first = -1;
    if (thdId < width && tok < tokens && replay) {
      // p's entry for tok, if the round kept one (null otherwise, as for a refused row).
      index_t ds[numEpt];
#pragma unroll
      for (int k = 0; k < numEpt; ++k) ds[k] = args.dispDestTokIdMap[tok * numEpt + k];
#pragma unroll
      for (int k = 0; k < numEpt; ++k)
        if (first < 0 && PeFromSendBufSlotOffset(config, ds[k]) == p) first = k;
    } else if (thdId < width && tok < tokens) {
      index_t ids[numEpt];
#pragma unroll
      for (int k = 0; k < numEpt; ++k) ids[k] = args.tokenIndices[tok * numEpt + k];
#pragma unroll
      for (int k = 0; k < numEpt; ++k) {
        const bool valid = ids[k] >= 0 && ids[k] < npes * config.numExpertPerRank;
        const bool mine = valid && ids[k] / config.numExpertPerRank == p;
        if (mine && first < 0)
          first = k;
        else if (mine || (!valid && p == 0))
          args.dispDestTokIdMap[tok * numEpt + k] = null;
      }
    }
    const unsigned long long members = __ballot(first >= 0);
    if (laneId == 0) waveRows[warpId] = __popcll(members);
    __syncthreads();
    int slot = carry + __popcll(members & below), total = 0;
    for (int w = 0; w < warpNum; ++w) {
      if (w < warpId) slot += waveRows[w];
      total += waveRows[w];
    }
    if (early) {  // the only pass: its count reserves
      want = total;
      if (thdId == 0) reserve();
      if constexpr (kCapped) __syncthreads();
      onePost = kSmall && !kCapped && !self && !dq && !fq && total <= MORI_V2SDMA_SMALL_ROWS;
    }
    // Past the accepted rows (a receive cap): dropped, so combine does not wait for them.
    const bool live = first >= 0 && slot < accepted();
    if (first >= 0 && !replay)
      args.dispDestTokIdMap[tok * numEpt + first] =
          live ? SendBufSlotOffset(config, p, slot) : null;
    // A run of adjacent live tokens, cut at the wave edge, is one COPY.
    const unsigned long long lives = __ballot(live);
    const unsigned long long heads = lives & ~(lives << 1);
    if (laneId == 0) waveRuns[warpId] = __popcll(heads);
    if (live) passTok[slot - carry] = tok;
    __syncthreads();
    int run = __popcll(heads & below), runs = 0;
    for (int w = 0; w < warpNum; ++w) {
      if (w < warpId) run += waveRuns[w];
      runs += waveRuns[w];
    }
    if (onePost && thdId >= warpSize) {  // wave 0 waits for the base meanwhile
      index_t* tDst =
          reinterpret_cast<index_t*>(winLocal + EpInterNodeOffset(args.reg(args.offStaging), 0) +
                                     v2sdma::StagingLayoutOf(config).srcTok) +
          SendBufSlotOffset(config, p, 0);
      for (int r = thdId - warpSize; r < total; r += thdNum - warpSize)
        tDst[r] = static_cast<index_t>(v2sdma::SrcTokenIndex(config, myPe, passTok[r]));
    }
    if (runs > 0) {
      // DUAL: run r goes on q2 when r % 16 < DUAL_B; q2's runs before r: runsOnB(r).
      constexpr int kB = MORI_V2SDMA_DUAL_B;
      auto runsOnB = [](int r) { return (r >> 4) * kB + min(r & 15, kB); };
      const int runsB = dq ? runsOnB(runs) : 0, runsA = runs - runsB;
      // One post: runsA COPYs, nf field COPYs per run, the base, source-token and mark COPYs, the
      // FENCE.
      const int tailAt = runsA * (1 + nf);
      if (thdId == 0) {
        // The queue reservations first, so their round trips overlap the row reservation's. A
        // queue with no runs this pass takes no chain position; a lone run goes as two halves.
        if (runsA > 0)
          passBase =
              sq.reserve(onePost ? static_cast<uint64_t>(tailAt + 3) * kPkt + v2sdma::kFenceBytes
                                 : static_cast<uint64_t>(max(runsA, 2)) * kPkt,
                         qh);
        if (dq && runsB > 0)
          passBase2 = sq2.reserve(static_cast<uint64_t>(max(runsB, 2)) * kPkt, qh2);
        if (!kCapped && !replay && carry == 0) rowBase = pending;  // the first pass with rows

        // One post: the base COPY's source, and the mark's.
        if (onePost) {
          *reinterpret_cast<uint64_t*>(wordsLocal + v2sdma::ReservePlaceSlot(config, p)) = rowBase;
          *reinterpret_cast<uint32_t*>(wordsLocal + v2sdma::MarkTagSlot(config)) =
              static_cast<uint32_t>(epochFlag + 1);
        }
      }
      __syncthreads();
      if ((heads >> laneId) & 1ull) {
        const unsigned long long ends = ~lives & above;
        const int end = ends ? __ffsll(static_cast<long long>(ends)) - 1 : warpSize;
        const bool second = dq && (run & 15) < kB;
        const int idx = second ? runsOnB(run) : run - (dq ? runsOnB(run) : 0);
        uint32_t* const r = second ? ring2 : ring;
        const uint64_t at = (second ? passBase2 : passBase) + static_cast<uint64_t>(idx) * kPkt;
        void* const d = rows + (static_cast<size_t>(rowBase) + slot) * hiddenBytes;
        void* const s = const_cast<uint8_t*>(input + static_cast<size_t>(tok) * hiddenBytes);
        const size_t n = static_cast<size_t>(end - laneId) * hiddenBytes;
        if (!onePost && (second ? runsB : runsA) == 1)
          ::mori::cco::ccoSdma::placeCopyHalves(r, at, d, s, n);
        else
          ::mori::cco::ccoSdma::placeCopy(r, at, d, s, n);
        if (onePost) {  // the run's index, weight and scale rows, from the inputs
          const size_t at0 = static_cast<size_t>(rowBase) + slot;
          const size_t len = static_cast<size_t>(end - laneId);
          uint64_t af = passBase + static_cast<uint64_t>(runsA + idx * nf) * kPkt;
          ::mori::cco::ccoSdma::placeCopy(ring, af, peerAt(args.offOutIndices, at0 * indexBytes),
                                          args.tokenIndices + static_cast<size_t>(tok) * numEpt,
                                          len * indexBytes);
          if (args.weightsBuf != nullptr) {
            af += kPkt;
            ::mori::cco::ccoSdma::placeCopy(
                ring, af, peerAt(args.offDispatchOutWeights, at0 * weightBytes),
                args.weightsBuf + static_cast<size_t>(tok) * numEpt, len * weightBytes);
          }
          if (args.scalesBuf != nullptr && scaleBytes > 0) {
            af += kPkt;
            ::mori::cco::ccoSdma::placeCopy(
                ring, af, peerAt(args.offOutScales, at0 * scaleBytes),
                reinterpret_cast<uint8_t*>(args.scalesBuf) + static_cast<size_t>(tok) * scaleBytes,
                len * scaleBytes);
          }
        }
      }
      if (onePost && warpId == 0) {
        // Behind the runs: lane 0 the base, lane 1 the source-token rows, lane 2 the mark, then the
        // trigger.
        const uint64_t at = passBase + static_cast<uint64_t>(tailAt + laneId) * kPkt;
        if (laneId == 0)
          ::mori::cco::ccoSdma::placeCopy(
              ring, at, peerAt(args.offSendCount, v2sdma::ReserveBaseSlot(config, myPe)),
              wordsLocal + v2sdma::ReservePlaceSlot(config, p), sizeof(uint64_t));
        if (laneId == 1)
          ::mori::cco::ccoSdma::placeCopy(
              ring, at,
              peerAt(args.offDispTokIdToSrcTokId, static_cast<size_t>(rowBase) * srcTokenIdBytes),
              winLocal + EpInterNodeOffset(args.reg(args.offStaging), 0) +
                  v2sdma::StagingLayoutOf(config).srcTok +
                  static_cast<size_t>(SendBufSlotOffset(config, p, 0)) * srcTokenIdBytes,
              static_cast<size_t>(total) * srcTokenIdBytes);
        if (laneId == 2)
          ::mori::cco::ccoSdma::placeCopy(ring, at, wordsLocal + v2sdma::MarkSlot(config, p),
                                          wordsLocal + v2sdma::MarkTagSlot(config),
                                          sizeof(uint32_t));
        if (laneId == 0)
          ::mori::cco::ccoSdma::placeFence(
              ring, passBase + static_cast<uint64_t>(tailAt + 3) * kPkt,
              peerAt(args.offRecvTokenNum, v2sdma::RecvCountSlot(myPe)),
              v2sdma::SyncTrigger(epochFlag, hint, total));
      }
      if (onePost)
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");  // staged rows and base past L2, packets
      else
        ::mori::cco::ccoSdmaPublishStores();
      __syncthreads();
      posted = onePost;
      if (thdId == 0) {
        if (runsA > 0) sq.publish();
        if (dq && runsB > 0) sq2.publish();
      }
    }
    // p's field rows for the pass, flat gathers by the whole block: own rows straight into the
    // packed output, peers' into the staging (their tail packets carry them). One post: none.
    if (!onePost) {
      const int nRows = max(0, min(carry + total, accepted()) - carry);
      const v2sdma::FieldLayout lay = v2sdma::StagingLayoutOf(config);
      uint8_t* stage = args.reg(args.offStaging)->template GetAs<uint8_t*>();
      const size_t row0 = self ? static_cast<size_t>(rowBase) + carry
                               : static_cast<size_t>(SendBufSlotOffset(config, p, carry));
      index_t* idxDst = (self ? args.reg(args.offOutIndices)->template GetAs<index_t*>()
                              : reinterpret_cast<index_t*>(stage + lay.index)) +
                        row0 * numEpt;
      v2sdma::SyncGather<index_t>(
          idxDst,
          [&](int e) { return args.tokenIndices[passTok[e / numEpt] * numEpt + e % numEpt]; },
          nRows * numEpt, thdId, thdNum);
      if (args.weightsBuf) {
        float* wDst = (self ? args.reg(args.offDispatchOutWeights)->template GetAs<float*>()
                            : reinterpret_cast<float*>(stage + lay.weight)) +
                      row0 * numEpt;
        v2sdma::SyncGather<float>(
            wDst, [&](int e) { return args.weightsBuf[passTok[e / numEpt] * numEpt + e % numEpt]; },
            nRows * numEpt, thdId, thdNum);
      }
      if (args.scalesBuf != nullptr && scaleBytes > 0) {
        uint8_t* sOut =
            (self ? args.reg(args.offOutScales)->template GetAs<uint8_t*>() : stage + lay.scale) +
            row0 * scaleBytes;
        if (scaleBytes % 16 == 0) {
          const int chunks = static_cast<int>(scaleBytes / 16);
          const uint4* sSrc = reinterpret_cast<const uint4*>(args.scalesBuf);
          v2sdma::SyncGather<uint4>(
              reinterpret_cast<uint4*>(sOut),
              [&](int e) { return sSrc[passTok[e / chunks] * chunks + e % chunks]; },
              nRows * chunks, thdId, thdNum);
        } else {
          const int words = static_cast<int>(scaleBytes / 4);
          const uint32_t* sSrc = reinterpret_cast<const uint32_t*>(args.scalesBuf);
          v2sdma::SyncGather<uint32_t>(
              reinterpret_cast<uint32_t*>(sOut),
              [&](int e) { return sSrc[passTok[e / words] * words + e % words]; }, nRows * words,
              thdId, thdNum);
        }
      }
      index_t* tDst = (self ? args.reg(args.offDispTokIdToSrcTokId)->template GetAs<index_t*>()
                            : reinterpret_cast<index_t*>(stage + lay.srcTok)) +
                      row0;
      for (int r = thdId; r < nRows; r += thdNum)
        tDst[r] = static_cast<index_t>(v2sdma::SrcTokenIndex(config, myPe, passTok[r]));
    }
    carry += total;
  }

  // The tail: field rows and the base (peers only; own rows are in place), then the trigger,
  // which the FENCE writes once every run and field row on the queue has landed.
  ::mori::cco::ccoSdmaPublishStores();
  __syncthreads();
  const uint64_t flag = epochFlag;
  const int sent = min(carry, accepted());  // a replay's want is only a bound
  const uint32_t first = rowBase;
  uint8_t* const words = wordsLocal;
  // One queue: the round ends with a local mark behind its reads, which wave 1 waits for.
  const bool marked = !dq && !fq;
  if (warpId == 0) {
    // The base: staged for p's COPY, or own rows' stored where combine reads it; with the rows
    // accepted, both kept for a replay of this round.
    if (laneId == 0) {
      *reinterpret_cast<uint64_t*>(words + (self ? v2sdma::ReserveBaseSlot(config, myPe)
                                                 : v2sdma::ReservePlaceSlot(config, p))) = first;
      *reinterpret_cast<uint64_t*>(words + v2sdma::ReserveTagSlot(config, p)) =
          static_cast<uint64_t>(sent);
      *reinterpret_cast<uint32_t*>(words + v2sdma::MarkTagSlot(config)) =
          static_cast<uint32_t>(flag + 1);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");  // the staged field rows and base past L2
    size_t dst = 0, src = 0, bytes = 0;
    // Lane 0: the base, staged in this rank's place slot for p, into p's base slot for this rank
    // (a COPY with the fields: an immediate ahead of the FENCE costs a remote write's latency).
    // Lanes 1..4: index, weight, scale, source-token rows, staging -> p's packed output.
    if (!self && laneId == 0 && sent > 0) {
      dst = EpInterNodeOffset(wordRegion, v2sdma::ReserveBaseSlot(config, myPe));
      src = EpInterNodeOffset(wordRegion, v2sdma::ReservePlaceSlot(config, p));
      bytes = sizeof(uint64_t);
    }
    if (!self && laneId >= 1 && laneId < v2sdma::kFields) {
      const v2sdma::FieldLayout lay = v2sdma::StagingLayoutOf(config);
      const size_t stagingOffsets[v2sdma::kFields] = {0, lay.index, lay.weight, lay.scale,
                                                      lay.srcTok};
      const size_t rowBytes[v2sdma::kFields] = {0, indexBytes, weightBytes, scaleBytes,
                                                srcTokenIdBytes};
      const uint64_t outOffsets[v2sdma::kFields] = {0, args.offOutIndices,
                                                    args.offDispatchOutWeights, args.offOutScales,
                                                    args.offDispTokIdToSrcTokId};
      const size_t fieldBytes = rowBytes[laneId];
      dst = EpInterNodeOffset(args.reg(outOffsets[laneId]), first * fieldBytes);
      src = EpInterNodeOffset(args.reg(args.offStaging),
                              stagingOffsets[laneId] + static_cast<size_t>(p) *
                                                           config.MaxNumTokensToSendPerRank() *
                                                           fieldBytes);
      // No weights given, none sent (the compact receive has none either).
      const bool noWeights = laneId == 2 && args.weightsBuf == nullptr;
      bytes = noWeights ? 0 : static_cast<size_t>(sent) * fieldBytes;
    }
    const ::mori::cco::ccoWindow_t win = EpInterNodeWindow(wordRegion);
    uint8_t* const peerTrigger = peerAt(args.offRecvTokenNum, v2sdma::RecvCountSlot(myPe));
    uint8_t* const peerTrigger2 = peerAt(args.offSendCount, v2sdma::SyncTrigger2Slot(config, myPe));
    // A small round's one post already carried all of it.
    if (!posted) {
      if (fq) {  // fields + base + count on q2 first, then q's runs-landed FENCE
        v2sdma::PostFields(comm, peer, q2, win, dst, src, bytes, peerTrigger2,
                           v2sdma::SyncTrigger(flag, hint, sent), &sq2, qh2, ring2, winPeer,
                           winLocal);
        bytes = 0;
      }
      v2sdma::PostFields(comm, peer, q, win, dst, src, bytes, peerTrigger,
                         v2sdma::SyncTrigger(flag, hint, sent), &sq, qh, ring, winPeer, winLocal,
                         marked ? words + v2sdma::MarkSlot(config, p) : nullptr,
                         words + v2sdma::MarkTagSlot(config));
      if (laneId == 0 && dq && !fq)  // q2's own trigger, behind its runs (FIELDQ: its fields)
        v2sdma::PostFence(sq2, qh2, ring2, peerTrigger2, v2sdma::SyncTrigger(flag, hint, sent));
    }
    ::mori::cco::ccoSdmaPublishStores();  // committedWptr stored before wave 1 reads it
  }
  __syncthreads();

  // Wave 1 waits until the engine has read everything this round sent to p (the input is free on
  // return): the mark on one queue, the drain of both on two. Wave 0 waits for p.
  const int wave = __builtin_amdgcn_readfirstlane(warpId);
  if (wave == 1) {
    if (laneId == 0 && marked) {
      const uint32_t* mark = reinterpret_cast<const uint32_t*>(words + v2sdma::MarkSlot(config, p));
      const uint32_t want = static_cast<uint32_t>(flag + 1);
      while (__hip_atomic_load(mark, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != want)
        __builtin_amdgcn_s_sleep(1);
    } else if (laneId == 0) {
      sdma.quietQueue<::mori::cco::ccoCoopThread>(peer, q);
      sdma.quietQueue<::mori::cco::ccoCoopThread>(peer, q2);
    }
    return;
  }
  if (wave != 0 || laneId != 0) return;
  uint32_t* trigger = reinterpret_cast<uint32_t*>(winLocal + EpInterNodeOffset(counts, 0) +
                                                  v2sdma::RecvCountSlot(p));
  uint32_t* const fields = reinterpret_cast<uint32_t*>(words + v2sdma::SyncTrigger2Slot(config, p));
  const uint32_t tag = static_cast<uint32_t>(flag + 1) & 0xffu;
  // p's count: FIELDQ's on q2 with the fields, else q's behind the runs. Own rows: known here.
  const uint32_t got = self ? 0u : v2sdma::SyncAwaitTrigger(fq ? fields : trigger, tag);
  if (dq && !fq) v2sdma::SyncAwaitTrigger(fields, tag);  // and p's second queue's runs
  // The rest of p's rows: q's runs (FIELDQ), the loopback copy (own rows).
  if (fq || self) v2sdma::SyncAwaitTrigger(trigger, tag);
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  // Cleared: only some rounds write it, and an 8-bit tag would match one 256 rounds back. p
  // writes the next one only after this round's combine reply, so after this kernel.
  if (dq || fq) __hip_atomic_store(fields, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  // p's rows (its engine copied their base ahead of the count; the reservation keeps it inside
  // the output). A hint that differs only counts: the rows are in place.
  const uint32_t n = self ? static_cast<uint32_t>(sent) : (got & 0xffffu) - 1;
  if (!self && ((got >> 16) & 0xffu) != v2sdma::SyncHintFold(hint))
    v2sdma::CountError(args, config, v2sdma::kErrHint);
  // Exit ticket, n in the high 24 bits: the last block publishes the sum (every source's accepted
  // rows, the counter's value without reading it back), resets the counter and moves the epoch
  // on. Every source's fetch_add returned before it queued its count; no peer reserves for the
  // next round before this rank's combine reply. Relaxed: nothing the blocks wrote is read
  // through it (combine reads the rows words after this kernel).
  const uint32_t ticket = __hip_atomic_fetch_add(args.dispatchGridBarrier, (n << 8) | 1u,
                                                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  // Combine's row count for p, past the ticket: waiting for the ticket then waits for no store.
  *reinterpret_cast<uint64_t*>(words + v2sdma::RowsSlot(config, p)) = n;
  if ((ticket & 0xffu) == (coop ? 2 : 1) * gridDim.x - 1) {
    args.totalRecvTokenNum[0] = static_cast<index_t>((ticket >> 8) + n);
    __hip_atomic_store(reinterpret_cast<uint32_t*>(words + v2sdma::ReserveCounterSlot(config)), 0u,
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    args.dispatchGridBarrier[0] = 0;
    *v2sdma::SyncRoundSlot(args, npes) = (flag + 1) | v2sdma::kSyncRoundBit;
    atomicAdd(args.crossDeviceBarrierFlag, 1ull);
  }
}

/* ------------------------------- EpV2SdmaCombineSend ------------------------------------------
 */
// The pair combine's send, after EpV2SdmaDispatch: block d (one wave) sends the rows d's dispatch
// reserved in this rank's packed output, [ReserveBase(d), + Rows(d)) of the expert output, back
// to d's offCombineInp at SendBufSlotOffset(myPe, 0), then the epoch trigger: one FENCE of its low
// half at d's cross_device_barrier[myPe] (the slot's high half is already this epoch's: the
// previous round, pair or streamed, left the slot at epoch - 1). CDUAL: the second half of the rows
// on q ^ 1 with a full-epoch trigger at [npes + myPe]. kFold: the replies also carry the rows'
// weights (the staged received weights) into d's fold landing.
template <EpInterNodeKernelCfg kConfig, typename T, bool kFold>
__device__ void EpV2SdmaCombineSendImpl(EpDispatchCombineArgs args,
                                        const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;
  ::mori::cco::ccoSdma sdma{comm};
  const int hint = v2sdma::HintOf(args, config);
  const uint8_t* words = args.reg(args.offSendCount)->template GetAs<uint8_t*>();
  const uint64_t flag = args.crossDeviceBarrierFlag[0];
  constexpr size_t kWtsRow = kConfig.numExpertPerToken * sizeof(float);

  for (int destPe = blockId; destPe < npes; destPe += blockNum) {
    if (warpId != 0) continue;
    if (destPe == myPe) {  // own rows are read in place
      if (laneId == 0) {
        uint64_t* barrier = args.reg(args.offCrossDeviceBarrier)->template GetAs<uint64_t*>();
        core::AtomicStoreReleaseSystem(barrier + myPe, flag);
      }
      continue;
    }
    const int peer = destPe - args.lsaBase;
    const int q = v2sdma::QueueForPe(comm, destPe, args.sdmaQueueOffset);
    // Open the queue first, so its dependent loads overlap the count's.
    v2sdma::Poster sq{};
    if (laneId == 0) sq.open(sdma.queueHandle(peer, q));
    const uint64_t tokenNum =
        *reinterpret_cast<const uint64_t*>(words + v2sdma::RowsSlot(config, destPe));
    const uint64_t first =
        *reinterpret_cast<const uint64_t*>(words + v2sdma::ReserveBaseSlot(config, destPe));
    uint8_t* src =
        const_cast<uint8_t*>(static_cast<const uint8_t*>(args.inpTokenBuf)) + first * hiddenBytes;
    [[maybe_unused]] uint8_t* wts = nullptr;
    if constexpr (kFold) wts = reinterpret_cast<uint8_t*>(args.weightsBuf) + first * kWtsRow;
    const size_t remoteBase = static_cast<size_t>(SendBufSlotOffset(config, myPe, 0)) * hiddenBytes;
    const bool cd = v2sdma::SyncCombineDual(comm, hint);
    const uint64_t mid = cd ? (tokenNum + 1) / 2 : tokenNum;
    // Weight fold: rows [l, h)'s weights as a second payload, ahead of the trigger.
    [[maybe_unused]] auto wDst = [&](uint64_t l) {
      return v2sdma::RegionPeerPtr(
          args.reg(args.offCombineInp), peer,
          v2sdma::SyncWeightLanding(config, SendBufSlotOffset(config, myPe, 0) + l));
    };
    v2sdma::PostReply<true>(
        comm, peer, q, v2sdma::RegionPeerPtr(args.reg(args.offCombineInp), peer, remoteBase), src,
        static_cast<size_t>(mid) * hiddenBytes,
        v2sdma::RegionPeerPtr(args.reg(args.offCrossDeviceBarrier), peer, myPe * sizeof(uint64_t)),
        flag, &sq, kFold ? wDst(0) : nullptr, wts, kFold ? mid * kWtsRow : 0);
    if (cd) {
      const size_t off = static_cast<size_t>(mid) * hiddenBytes;
      v2sdma::PostReply<false>(
          comm, peer, q ^ 1,
          v2sdma::RegionPeerPtr(args.reg(args.offCombineInp), peer, remoteBase + off), src + off,
          static_cast<size_t>(tokenNum - mid) * hiddenBytes,
          v2sdma::RegionPeerPtr(args.reg(args.offCrossDeviceBarrier), peer,
                                (npes + myPe) * sizeof(uint64_t)),
          flag, nullptr, kFold ? wDst(mid) : nullptr, kFold ? wts + mid * kWtsRow : nullptr,
          kFold ? (tokenNum - mid) * kWtsRow : 0);
    }
  }
  // Only streamed rounds write the progress words, so clear them (after the doorbells: nothing
  // writes them in a pair round): a word left from the last streamed round would match a later one
  // whose 16-bit epoch tag wrapped onto it.
  if (threadIdx.x == 0) {
    uint32_t* progress =
        reinterpret_cast<uint32_t*>(args.reg(args.offSendCount)->template GetAs<uint8_t*>() +
                                    v2sdma::SyncProgressSlot(config, 0));
    uint32_t* progress2 =
        reinterpret_cast<uint32_t*>(args.reg(args.offSendCount)->template GetAs<uint8_t*>() +
                                    v2sdma::SyncProgress2Slot(config, 0));
    for (int s = blockIdx.x; s < config.worldSize; s += gridDim.x) {
      __hip_atomic_store(progress + s, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      __hip_atomic_store(progress2 + s, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
}

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpV2SdmaCombineSend_body(EpDispatchCombineArgs args,
                                         const ::mori::cco::ccoDevComm& comm) {
  EpV2SdmaCombineSendImpl<kConfig, T, MORI_V2SDMA_FOLD != 0>(args, comm);
}

/* ------------------------------- EpV2SdmaCombineRecv ------------------------------------------
 */
// The queues this rank posted its dispatch and replies on, drained from wave 1 of the last block
// beside its poll (that block has rows only when a round fills the whole grid). Called first,
// before any block-size load; kSolo: a one-wave block drains from wave 0.
template <EpInterNodeKernelCfg kConfig, bool kSolo>
__device__ __forceinline__ void V2SdmaDrain(const EpDispatchCombineArgs& args,
                                            const ::mori::cco::ccoDevComm& comm) {
  if (blockIdx.x != gridDim.x - 1) return;
  if constexpr (kSolo) {
    if (threadIdx.x >= warpSize || blockDim.x > warpSize) return;
  } else {
    if (threadIdx.x / warpSize != 1) return;
  }
  const int lane = threadIdx.x & (warpSize - 1);
  if (lane >= kConfig.worldSize) return;
  ::mori::cco::ccoSdma sdma{comm};
  const int q = v2sdma::QueueForPe(comm, lane, args.sdmaQueueOffset);
  sdma.quietQueue<::mori::cco::ccoCoopThread>(lane - args.lsaBase, q);
  if (MORI_V2SDMA_CDUAL != 0 && lane != args.rank &&
      v2sdma::SyncRoundCombineDual(args, comm, kConfig.worldSize,
                                   v2sdma::HintOf(args, EpInterNodeDeviceCfgOf(kConfig)),
                                   args.crossDeviceBarrierFlag[0]))
    sdma.quietQueue<::mori::cco::ccoCoopThread>(lane - args.lsaBase, q ^ 1);
}

// The pair combine's receive: once every source's epoch trigger (barrier[src], and under CDUAL
// barrier[npes + src]) holds this round's epoch, each token's rows are reduced in registers: a
// peer's reply at [destTokId] of offCombineInp, this rank's own rows in place at [base + slot] of
// the expert output. Block 0 always waits, so the kernel ends after every epoch; blocks with no
// work exit. kFold: the weight fold (SyncFoldWeights) at each token's first slice.
template <EpInterNodeKernelCfg kConfig, typename T, bool kFold>
__device__ void EpV2SdmaCombineRecvImpl(EpDispatchCombineArgs args,
                                        const ::mori::cco::ccoDevComm& comm) {
  V2SdmaDrain<kConfig, false>(args, comm);
  DEF_COMMON_VARS;
  constexpr int kTopk = kConfig.numExpertPerToken;

  const uint64_t flag = args.crossDeviceBarrierFlag[0];
  const uint8_t* words = args.reg(args.offSendCount)->template GetAs<const uint8_t*>();
  T* peerBase = args.reg(args.offCombineInp)->template GetAs<T*>();
  // Own slot j at [ownFirst + j] of the input, i.e. at [destTokId] of selfBase shifted by
  // ownFirst - SendBufSlotOffset(myPe, 0), so a row is one base select and one multiply.
  const int64_t ownShift = static_cast<int64_t>(*reinterpret_cast<const uint64_t*>(
                               words + v2sdma::ReserveBaseSlot(config, myPe))) -
                           static_cast<int64_t>(SendBufSlotOffset(config, myPe, 0));
  T* selfBase = const_cast<T*>(static_cast<const T*>(args.inpTokenBuf)) +
                ownShift * static_cast<int64_t>(hiddenDim);
  T* outBase = args.reg(args.offCombineOut)->template GetAs<T*>();
  uint64_t* barrier = args.reg(args.offCrossDeviceBarrier)->template GetAs<uint64_t*>();
  // The weight fold (weightsBuf: the received weights, staged): see SyncFoldWeights.
  [[maybe_unused]] const float* foldLanding = nullptr;
  [[maybe_unused]] const float* foldOwn = nullptr;
  if constexpr (kFold) {
    foldLanding = reinterpret_cast<const float*>(
        args.reg(args.offCombineInp)->template GetAs<const uint8_t*>() +
        v2sdma::SyncWeightLanding(config, 0));
    foldOwn = static_cast<const float*>(args.weightsBuf) + ownShift * kTopk;
  }
  V2SdmaDrain<kConfig, true>(args, comm);
  // A warp's work in 32-bit arithmetic (size_t divisions cost ~400 instructions).
  const int tokens = args.curRankNumToken;
  const int dim = static_cast<int>(hiddenDim);
  constexpr int kGran = static_cast<int>(v2sdma::CombineGranularity<T>());
  int perItem = (globalWarpNum + (tokens > 0 ? tokens : 1) - 1) / (tokens > 0 ? tokens : 1);
  int dimPerWarp = (dim + perItem - 1) / perItem;
  dimPerWarp = (dimPerWarp + kGran - 1) / kGran * kGran;
  perItem = (dim + dimPerWarp - 1) / dimPerWarp;
  const int items = tokens > 0 ? tokens * perItem : 0;
  if (blockId != 0 && blockId * warpNum >= items) return;

  // A work item: token, hidden slice, and its map entries.
  struct Item {
    int tokenId;
    size_t dimOffset, dimSize;
    index_t ids[kTopk];
  };
  auto load = [&](int i, Item& it) {
    it.tokenId = i / perItem;
    const int offset = (i - it.tokenId * perItem) * dimPerWarp;
    it.tokenId = __builtin_amdgcn_readfirstlane(it.tokenId);
    it.dimOffset = v2sdma::WaveUniformU64(static_cast<size_t>(offset));
    it.dimSize = v2sdma::WaveUniformU64(
        static_cast<size_t>(offset < dim ? min(dim - offset, dimPerWarp) : 0));
#pragma unroll
    for (int j = 0; j < kTopk; ++j) it.ids[j] = args.dispDestTokIdMap[it.tokenId * kTopk + j];
  };
  auto reduce = [&](const Item& it) {
    T* outPtr = outBase + it.tokenId * hiddenDim + it.dimOffset;
    const T* all[kTopk];
#pragma unroll
    for (int j = 0; j < kTopk; ++j) {
      const index_t destPe = PeFromSendBufSlotOffset(config, it.ids[j]);
      all[j] = destPe < npes ? ((destPe != myPe) ? peerBase : selfBase) +
                                   static_cast<size_t>(it.ids[j]) * hiddenDim + it.dimOffset
                             : nullptr;
    }
    constexpr int kN = v2sdma::CombineRows<kTopk, kConfig.worldSize>;
    const T* src[kN];
    v2sdma::CompactRows<T, kTopk, kN>(all, src);
    // Uniform again: the conditional reload hides it, and a per-lane size waterfalls each load.
    v2sdma::CombineReduceRegs<T, kN>(outPtr, src, v2sdma::WaveUniformU64(it.dimSize));
    if constexpr (kFold)
      if (it.dimOffset == 0)
        v2sdma::SyncFoldWeights<kTopk>(
            config, it.ids, it.tokenId, myPe, foldLanding, foldOwn,
            args.reg(args.offCombineOutWeights)->template GetAs<float*>());
  };

  // The first item's map entries load beside the poll: this rank's dispatch wrote them.
  Item item{};
  if (globalWarpId < items) load(globalWarpId, item);
  if (warpId == 0) {
    // CDUAL: lanes npes.. wait each peer's second half (barrier[npes + src]).
    const bool cd =
        MORI_V2SDMA_CDUAL != 0 &&
        v2sdma::SyncRoundCombineDual(args, comm, npes, v2sdma::HintOf(args, config), flag);
    if (laneId < npes || (cd && laneId < 2 * npes && laneId != npes + myPe)) {
      while (__hip_atomic_load(barrier + laneId, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) !=
             flag)
        __builtin_amdgcn_s_sleep(1);
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  __syncthreads();
  for (int i = globalWarpId; i < items; i += globalWarpNum) {
    if (i != globalWarpId) load(i, item);
    reduce(item);
  }
}

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpV2SdmaCombineRecv_body(EpDispatchCombineArgs args,
                                         const ::mori::cco::ccoDevComm& comm) {
  EpV2SdmaCombineRecvImpl<kConfig, T, MORI_V2SDMA_FOLD != 0>(args, comm);
}

/* ------------------------------- EpV2SdmaCombineStream ----------------------------------------
 */
template <EpInterNodeKernelCfg kConfig, typename T, bool kFold>
__device__ void EpV2SdmaCombineStreamImpl(EpDispatchCombineArgs args,
                                          const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;
  constexpr int kTopk = kConfig.numExpertPerToken;
  constexpr uint64_t kMaxCopy = ::mori::cco::CCO_SDMA_MAX_COPY_BYTES;

  // The epoch dispatch moved the flag to; nothing in combine moves it.
  const uint32_t tag = static_cast<uint32_t>(args.crossDeviceBarrierFlag[0]) & 0xffffu;
  const int hint = v2sdma::HintOf(args, config);
  // Peers' replies at [SendBufSlotOffset(d, slot)] of inter_combine_inp; own rows in place, at
  // [ReserveBase(myPe) + slot] of the combine input.
  T* peerBase = args.reg(args.offCombineInp)->template GetAs<T*>();
  const EpInterNodeRegion wordRegion = args.reg(args.offSendCount);
  uint8_t* words = wordRegion->template GetAs<uint8_t*>();
  // Shifted so own rows, like peers', sit at [destTokId] (see the compact reserve receive).
  T* selfBase = const_cast<T*>(static_cast<const T*>(args.inpTokenBuf)) +
                (static_cast<int64_t>(*reinterpret_cast<const uint64_t*>(
                     words + v2sdma::ReserveBaseSlot(config, myPe))) -
                 static_cast<int64_t>(SendBufSlotOffset(config, myPe, 0))) *
                    static_cast<int64_t>(hiddenDim);
  T* outBase = args.reg(args.offCombineOut)->template GetAs<T*>();
  uint32_t* progress = reinterpret_cast<uint32_t*>(words + v2sdma::SyncProgressSlot(config, 0));
  ::mori::cco::ccoSdma sdma{comm};
  const bool poster = warpId == 0 && laneId == 0;

  // CDUAL: chunk k's [lo, mid) on q, [mid, hi) on q ^ 1; q's progress says its rows below hi
  // landed, q ^ 1's its rows below the next chunk's mid, so the rows landed are below the smaller.
  const bool cd = v2sdma::SyncCombineDual(comm, hint);
  // Weight fold (weightsBuf: the received weights, staged): replies carry their weight rows.
  constexpr bool fold = kFold;
  constexpr size_t kWtsRow = kTopk * sizeof(float);
  [[maybe_unused]] uint32_t* progress2 =
      reinterpret_cast<uint32_t*>(words + v2sdma::SyncProgress2Slot(config, 0));
  // Without CDUAL nothing writes or reads progress2 this round: clear what the last CDUAL round
  // left, or a later one whose 16-bit tag equals it takes it for its own (a pair round clears both
  // words; a streamed one rewrites progress).
  if (!cd && threadIdx.x == 0)
    for (int b = blockId; b < npes; b += blockNum)
      __hip_atomic_store(progress2 + b, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);

  // Post: the rows received from b, back to b, in one reservation with one doorbell (per queue).
  // The block's first wave places the chunks, lane k chunk k (one COPY each per queue); lane 0
  // reserves and rings. A chunk past one COPY's reach goes through lane 0 alone.
  if (warpId == 0) {
    constexpr uint64_t kCB = ::mori::cco::CCO_SDMA_COPY_BYTES;
    constexpr uint64_t kFB = ::mori::cco::CCO_SDMA_FENCE_BYTES;
    const unsigned long long below = (1ull << laneId) - 1ull;
    for (int b = blockId; b < npes; b += blockNum) {
      if (b == myPe) continue;
      const int n =
          static_cast<int>(*reinterpret_cast<const uint64_t*>(words + v2sdma::RowsSlot(config, b)));
      const int chunks = v2sdma::SyncChunks(n);
      const int peer = b - args.lsaBase;
      const int q = v2sdma::QueueForPe(comm, b, args.sdmaQueueOffset);
      ::mori::cco::ccoSdmaQueueDeviceHandle* qh = sdma.queueHandle(peer, q);
      ::mori::cco::ccoSdmaQueueDeviceHandle* qh2 = cd ? sdma.queueHandle(peer, q ^ 1) : qh;
      auto midOf = [&](int k) {  // chunk k's split row
        const int l = v2sdma::SyncChunkBound(n, k), h = v2sdma::SyncChunkBound(n, k + 1);
        return cd ? l + (h - l + 1) / 2 : h;
      };
      const bool mine = laneId < chunks;
      const int lo = mine ? v2sdma::SyncChunkBound(n, laneId) : 0;
      const int hi = mine ? v2sdma::SyncChunkBound(n, laneId + 1) : 0;
      const int mid = mine ? midOf(laneId) : 0;
      const int nextMid = mine && laneId + 1 < chunks ? midOf(laneId + 1) : 0;
      const bool wide =
          __ballot(mine && static_cast<uint64_t>(max(mid - lo, hi - mid)) * hiddenBytes > kMaxCopy);
      const bool hasA = mine && mid > lo, hasB = cd && mine && hi > mid;
      const unsigned long long cmA = __ballot(hasA), cmB = __ballot(hasB);
      // Weight fold: each part's weight rows follow its rows, one more COPY.
      const uint64_t perPart = (fold ? 2 : 1) * kCB;
      uint64_t bytesA =
          static_cast<uint64_t>(__popcll(cmA)) * perPart + static_cast<uint64_t>(chunks) * kFB;
      uint64_t bytesB =
          cd ? static_cast<uint64_t>(__popcll(cmB)) * perPart + static_cast<uint64_t>(chunks) * kFB
             : 0;
      if (wide) {  // lane 0 alone, as many COPYs as each chunk needs
        bytesA = static_cast<uint64_t>(chunks) * kFB;
        bytesB = cd ? static_cast<uint64_t>(chunks) * kFB : 0;
        for (int k = 0; k < chunks; ++k) {
          const uint64_t l = v2sdma::SyncChunkBound(n, k), h = v2sdma::SyncChunkBound(n, k + 1),
                         m = midOf(k);
          bytesA +=
              ((m - l) * hiddenBytes + kMaxCopy - 1) / kMaxCopy * kCB + (fold && m > l ? kCB : 0);
          if (cd)
            bytesB +=
                ((h - m) * hiddenBytes + kMaxCopy - 1) / kMaxCopy * kCB + (fold && h > m ? kCB : 0);
        }
      }
      // A queue whose run is one FENCE (no rows on it) gets a NOP behind it: two packets per run.
      const bool nopA = bytesA == kFB, nopB = cd && bytesB == kFB;
      bytesA += nopA ? v2sdma::kNopBytes : 0;
      bytesB += nopB ? v2sdma::kNopBytes : 0;
      v2sdma::Poster sq{}, sq2{};
      uint64_t base = 0, base2 = 0;
      if (laneId == 0) {
        sq.open(qh);
        base = sq.reserve(bytesA, qh);
        if (cd) {
          sq2.open(qh2);
          base2 = sq2.reserve(bytesB, qh2);
        }
      }
      base = __shfl(static_cast<unsigned long long>(base), 0);
      base2 = __shfl(static_cast<unsigned long long>(base2), 0);
      uint32_t* ring = ::mori::cco::ccoSdma::ring(qh);
      uint32_t* ring2 = ::mori::cco::ccoSdma::ring(qh2);
      uint8_t* dst = static_cast<uint8_t*>(v2sdma::RegionPeerPtr(
          args.reg(args.offCombineInp), peer,
          static_cast<size_t>(SendBufSlotOffset(config, myPe, 0)) * hiddenBytes));
      // The rows b's dispatch reserved in this rank's packed output, and their weights.
      const uint64_t first =
          *reinterpret_cast<const uint64_t*>(words + v2sdma::ReserveBaseSlot(config, b));
      uint8_t* src =
          const_cast<uint8_t*>(static_cast<const uint8_t*>(args.inpTokenBuf)) + first * hiddenBytes;
      [[maybe_unused]] uint8_t* wsrc =
          fold ? reinterpret_cast<uint8_t*>(args.weightsBuf) + first * kWtsRow : nullptr;
      [[maybe_unused]] uint8_t* wdst = static_cast<uint8_t*>(v2sdma::RegionPeerPtr(
          args.reg(args.offCombineInp), peer,
          v2sdma::SyncWeightLanding(config, SendBufSlotOffset(config, myPe, 0))));
      // Weight rows [l, h): one COPY at `at`, past it.
      auto placeWts = [&](uint32_t* r, uint64_t& at, int l, int h) {
        if (!fold || h <= l) return;
        ::mori::cco::ccoSdma::placeCopy(r, at, wdst + static_cast<size_t>(l) * kWtsRow,
                                        wsrc + static_cast<size_t>(l) * kWtsRow,
                                        static_cast<size_t>(h - l) * kWtsRow);
        at += kCB;
      };
      void* done = v2sdma::RegionPeerPtr(wordRegion, peer, v2sdma::SyncProgressSlot(config, myPe));
      void* done2 =
          v2sdma::RegionPeerPtr(wordRegion, peer, v2sdma::SyncProgress2Slot(config, myPe));
      if (!wide && mine) {
        const bool last = laneId + 1 >= chunks;
        uint64_t at = base + static_cast<uint64_t>(__popcll(cmA & below)) * perPart +
                      static_cast<uint64_t>(laneId) * kFB;
        if (hasA) {
          ::mori::cco::ccoSdma::placeCopy(ring, at, dst + static_cast<size_t>(lo) * hiddenBytes,
                                          src + static_cast<size_t>(lo) * hiddenBytes,
                                          static_cast<size_t>(mid - lo) * hiddenBytes);
          at += kCB;
          placeWts(ring, at, lo, mid);
        }
        ::mori::cco::ccoSdma::placeFence(
            ring, at, done, (tag << 16) | (last ? v2sdma::kSyncDone : static_cast<uint32_t>(hi)));
        if (cd) {
          uint64_t at2 = base2 + static_cast<uint64_t>(__popcll(cmB & below)) * perPart +
                         static_cast<uint64_t>(laneId) * kFB;
          if (hasB) {
            ::mori::cco::ccoSdma::placeCopy(ring2, at2,
                                            dst + static_cast<size_t>(mid) * hiddenBytes,
                                            src + static_cast<size_t>(mid) * hiddenBytes,
                                            static_cast<size_t>(hi - mid) * hiddenBytes);
            at2 += kCB;
            placeWts(ring2, at2, mid, hi);
          }
          ::mori::cco::ccoSdma::placeFence(
              ring2, at2, done2,
              (tag << 16) | (last ? v2sdma::kSyncDone : static_cast<uint32_t>(nextMid)));
        }
      } else if (wide && laneId == 0) {
        uint64_t at = base, at2 = base2;
        for (int k = 0; k < chunks; ++k) {
          const bool last = k + 1 >= chunks;
          const size_t l = static_cast<size_t>(v2sdma::SyncChunkBound(n, k)) * hiddenBytes;
          const size_t h = static_cast<size_t>(v2sdma::SyncChunkBound(n, k + 1)) * hiddenBytes;
          const size_t m = static_cast<size_t>(midOf(k)) * hiddenBytes;
          for (size_t off = l; off < m; off += kMaxCopy, at += kCB)
            ::mori::cco::ccoSdma::placeCopy(ring, at, dst + off, src + off,
                                            min(static_cast<size_t>(kMaxCopy), m - off));
          placeWts(ring, at, v2sdma::SyncChunkBound(n, k), midOf(k));
          ::mori::cco::ccoSdma::placeFence(
              ring, at, done,
              (tag << 16) | (last ? v2sdma::kSyncDone
                                  : static_cast<uint32_t>(v2sdma::SyncChunkBound(n, k + 1))));
          at += kFB;
          if (cd) {
            for (size_t off = m; off < h; off += kMaxCopy, at2 += kCB)
              ::mori::cco::ccoSdma::placeCopy(ring2, at2, dst + off, src + off,
                                              min(static_cast<size_t>(kMaxCopy), h - off));
            placeWts(ring2, at2, midOf(k), v2sdma::SyncChunkBound(n, k + 1));
            ::mori::cco::ccoSdma::placeFence(
                ring2, at2, done2,
                (tag << 16) | (last ? v2sdma::kSyncDone : static_cast<uint32_t>(midOf(k + 1))));
            at2 += kFB;
          }
        }
      }
      if (laneId == 0) {
        if (nopA) ::mori::cco::ccoSdma::placeNop(ring, base + kFB);
        if (nopB) ::mori::cco::ccoSdma::placeNop(ring2, base2 + kFB);
      }
      ::mori::cco::ccoSdmaPublishStores();
      __builtin_amdgcn_wave_barrier();
      if (laneId == 0) {
        sq.publish();
        if (cd) sq2.publish();
      }
    }
  }
  // The pair receive's item split; self rows are read in place.
  const int tokens = args.curRankNumToken;
  const int dim = static_cast<int>(hiddenDim);
  constexpr int kGran = static_cast<int>(v2sdma::CombineGranularity<T>());
  int perItem = (globalWarpNum + (tokens > 0 ? tokens : 1) - 1) / (tokens > 0 ? tokens : 1);
  // SPLIT: at most this many elements per item, so each round of items spans fewer tokens.
  if (MORI_V2SDMA_SPLIT > 0)
    perItem = max(perItem, (dim + MORI_V2SDMA_SPLIT - 1) / MORI_V2SDMA_SPLIT);
  int dimPerWarp = (dim + perItem - 1) / perItem;
  dimPerWarp = (dimPerWarp + kGran - 1) / kGran * kGran;
  perItem = (dim + dimPerWarp - 1) / dimPerWarp;
  const int items = tokens > 0 ? tokens * perItem : 0;

  [[maybe_unused]] uint32_t seen = 0;  // lane d < npes: rows of d's reply seen landed
  for (int i = globalWarpId; i < items; i += globalWarpNum) {
    const int tokenId = __builtin_amdgcn_readfirstlane(i / perItem);
    const int offset = (i - tokenId * perItem) * dimPerWarp;
    const size_t dimOffset = v2sdma::WaveUniformU64(static_cast<size_t>(offset));
    const size_t dimSize = v2sdma::WaveUniformU64(
        static_cast<size_t>(offset < dim ? min(dim - offset, dimPerWarp) : 0));
    index_t ids[kTopk];
#pragma unroll
    for (int j = 0; j < kTopk; ++j) ids[j] = args.dispDestTokIdMap[tokenId * kTopk + j];
#if !MORI_V2SDMA_NO_GATE
    // Gate: lane d needs d's rows up to this token's slot; refresh only when short.
    uint32_t need = 0;
#pragma unroll
    for (int j = 0; j < kTopk; ++j) {
      const int d = PeFromSendBufSlotOffset(config, ids[j]);
      if (d == laneId && d < npes && d != myPe)
        need = max(need, static_cast<uint32_t>(SlotIdFromSendBufSlotOffset(config, ids[j]) + 1));
    }
    if (__ballot(seen < need) != 0) {
      for (;;) {
        if (seen < need) {
          const uint32_t v =
              __hip_atomic_load(progress + laneId, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          uint32_t landed = (v >> 16) == tag ? v & 0xffffu : 0u;
          if (cd) {
            const uint32_t v2 =
                __hip_atomic_load(progress2 + laneId, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            landed = min(landed, (v2 >> 16) == tag ? v2 & 0xffffu : 0u);
          }
          seen = max(seen, landed);
        }
        if (__ballot(seen < need) == 0) break;
        __builtin_amdgcn_s_sleep(1);
      }
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
#endif
    const T* all[kTopk];
#pragma unroll
    for (int j = 0; j < kTopk; ++j) {
      const index_t destPe = PeFromSendBufSlotOffset(config, ids[j]);
      all[j] = destPe < npes ? ((destPe != myPe) ? peerBase : selfBase) +
                                   static_cast<size_t>(ids[j]) * hiddenDim + dimOffset
                             : nullptr;
    }
    constexpr int kN = v2sdma::CombineRows<kTopk, kConfig.worldSize>;
    const T* src[kN];
    v2sdma::CompactRows<T, kTopk, kN>(all, src);
    v2sdma::CombineReduceRegs<T, kN>(outBase + tokenId * hiddenDim + dimOffset, src,
                                     v2sdma::WaveUniformU64(dimSize));
    if constexpr (fold)
      if (dimOffset == 0)
        v2sdma::SyncFoldWeights<kTopk>(
            config, ids, tokenId, myPe,
            reinterpret_cast<const float*>(
                args.reg(args.offCombineInp)->template GetAs<const uint8_t*>() +
                v2sdma::SyncWeightLanding(config, 0)),
            static_cast<const float*>(args.weightsBuf) +
                (static_cast<int64_t>(*reinterpret_cast<const uint64_t*>(
                     words + v2sdma::ReserveBaseSlot(config, myPe))) -
                 static_cast<int64_t>(SendBufSlotOffset(config, myPe, 0))) *
                    kTopk,
            args.reg(args.offCombineOutWeights)->template GetAs<float*>());
  }

  // Our copies are done (the expert output is free on return) and so are b's to us.
  if (poster) {
    for (int b = blockId; b < npes; b += blockNum) {
      if (b == myPe) continue;
      const int q = v2sdma::QueueForPe(comm, b, args.sdmaQueueOffset);
      sdma.quietQueue<::mori::cco::ccoCoopThread>(b - args.lsaBase, q);
      if (cd) sdma.quietQueue<::mori::cco::ccoCoopThread>(b - args.lsaBase, q ^ 1);
      uint32_t v;
      while (((v = __hip_atomic_load(progress + b, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) >>
              16) != tag ||
             (v & 0xffffu) != v2sdma::kSyncDone)
        __builtin_amdgcn_s_sleep(1);
      while (
          cd &&
          (((v = __hip_atomic_load(progress2 + b, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) >>
            16) != tag ||
           (v & 0xffffu) != v2sdma::kSyncDone))
        __builtin_amdgcn_s_sleep(1);
    }
    // A pair round sends only the epoch's low half (CombineSendTransferSeg kSync), so leave the
    // slots this round's epoch.
    uint64_t* barrier = args.reg(args.offCrossDeviceBarrier)->template GetAs<uint64_t*>();
    for (int b = blockId; b < npes; b += blockNum)
      __hip_atomic_store(barrier + b, args.crossDeviceBarrierFlag[0], __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpV2SdmaCombineStream_body(EpDispatchCombineArgs args,
                                           const ::mori::cco::ccoDevComm& comm) {
  EpV2SdmaCombineStreamImpl<kConfig, T, MORI_V2SDMA_FOLD != 0>(args, comm);
}

}  // namespace v2
}  // namespace ops
}  // namespace mori
