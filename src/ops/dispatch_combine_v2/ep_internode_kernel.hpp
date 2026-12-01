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
// Two parts, in this order:
//
//   1. the transport shim -- the EpInterNode* functions over ccoGda: one per shmem
//      call the port replaced, plus the RDMA WRITE forms the atomic-free mode
//      signals with. New code; nothing in the original corresponds to it.
//   2. EP internode v1 dispatch + combine, ported from
//      src/ops/dispatch_combine/internode_v1.cpp.
//
// Part 2 started as a mechanical port and has since diverged from v1: the
// atomic-free signalling (chunk flags and per-QP pieces written by RDMA WRITE),
// the per-warp receive, the parallel relays and barrier posts, and the batched
// relay gather are v2-only. The proxy-PE topology is still v1's.
//
// mori/shmem is deliberately not included. It reaches its endpoints through a
// device global that the host fills on every hipModuleLoad, and a JIT module
// would have to be taught that handshake; cco takes the communicator as a
// kernel argument, which is the whole reason this port exists.

#pragma once

#include "mori/core/core.hpp"
#include "mori/metrics/traffic_counters.hpp"
// The cfg half only. ep_internode_spec.hpp is host-only -- it pulls in the
// Compiler, which this TU is the OUTPUT of and must not depend on.
#include "mori/ops/dispatch_combine_v2/ep_internode_cfg.hpp"
// The argument surface, the config the bodies read, the flat-index helpers and
// MultiWarpIter.
#include "mori/ops/dispatch_combine_v2/ep_internode_args.hpp"

// mori/core/utils/utils.hpp defines `warpSize` as an object-like macro, while
// cco.hpp declares mori::cco::impl::warpSize(). Whichever lands first wins, so
// including cco from EP code is otherwise include-order dependent. Hide the
// macro across the cco headers -- cco never wants it, it uses its own
// wavefront-size builtin -- and restore it for the kernel, which does.
#pragma push_macro("warpSize")
#undef warpSize
#include "mori/cco/cco.hpp"
#include "mori/cco/cco_scale_out.hpp"
#pragma pop_macro("warpSize")

namespace mori {
namespace ops {
namespace v2 {

// v2 types introduced under the names the ported bodies already use.
using index_t = ep_index_t;

// v1's spelling, now a plain alias: the struct stopped depending on T when
// inpTokenBuf became void*, matching the intranode EpArgs.
using EpDispatchCombineArgs = EpInterNodeArgs;

// The traffic counter block of this op; null when statistics are off.
__device__ __forceinline__ uint64_t* EpInterNodeStats(const EpInterNodeArgs& args) {
  return reinterpret_cast<uint64_t*>(args.trafficStats);
}

// v1's common.hpp macro, with the config type swapped and the runtime assert
// promoted to a static_assert: numExpertPerToken must fit in a ballot.
#define DEF_COMMON_VARS                                                                          \
  constexpr EpInterNodeDeviceCfg config = EpInterNodeDeviceCfgOf(kConfig);                       \
  int thdId = threadIdx.x;                                                                       \
  int thdNum = blockDim.x;                                                                       \
  int laneId = threadIdx.x & (warpSize - 1);                                                     \
  int warpId = thdId / warpSize;                                                                 \
  int warpNum = blockDim.x / warpSize;                                                           \
  int blockNum = gridDim.x;                                                                      \
  int blockId = blockIdx.x;                                                                      \
  int globalThdId = blockIdx.x * blockDim.x + threadIdx.x;                                       \
  int globalThdNum = gridDim.x * blockDim.x;                                                     \
  int globalWarpId = blockIdx.x * warpNum + warpId;                                              \
  int globalWarpNum = gridDim.x * warpNum;                                                       \
  int nullTokenId = NullFlatTokenIndex(config);                                                  \
  int myPe = args.rank;                                                                          \
  int npes = config.worldSize;                                                                   \
  int myNode = myPe / config.gpuPerNode;                                                         \
  int nNodes = npes / config.gpuPerNode;                                                         \
  int numExpertPerToken = config.numExpertPerToken;                                              \
  static_assert(kConfig.numExpertPerToken < warpSize, "numExpertPerToken must fit in a ballot"); \
  size_t hiddenDim = config.HiddenDimSz();                                                       \
  size_t hiddenBytes = config.HiddenBytes(sizeof(T));                                            \
  size_t indexBytes = config.IndexBytes();                                                       \
  size_t weightBytes = config.WeightBytes();                                                     \
  size_t srcTokenIdBytes = config.SrcTokenIdBytes();                                             \
  size_t scaleBytes = config.ScaleBytes();                                                       \
  size_t xferBytes = config.XferBytesPerToken(sizeof(T));                                        \
  size_t combXferBytes = (args.weightsBuf == nullptr) ? hiddenBytes : hiddenBytes + weightBytes;

/* ---------------------------------------------------------------------------------------------- */
/*                                    Transport shim (cco-GDA)                                    */
/* ---------------------------------------------------------------------------------------------- */
// The cross-node operations the kernel below needs. Those that replaced a shmem
// call keep its argument order, so the call sites read the same.
//
// Only cross-node traffic is here. Intra-node peer access is untouched: it was
// always a direct store through the flat LSA VA, and the arena window covers
// those from ccoGetPeerPtr on the cco backend, so GetAs<T*>(pe) keeps working.
//
// Scope, matching what the replaced shmem calls actually did:
//
//   EpInterNodePutSignal / EpInterNodePut / EpInterNodeAtomicAdd /
//   EpInterNodeWriteValue / EpInterNodePutThenWrite   thread scope: every active lane
//       posts its own data WQE, and the flag comes once from the group leader.
//       Callers are divergent (they sit under `if (laneId == 0)` and inside the
//       deduplication ballot), so these must not contain a group barrier.
//       EpInterNodeChunkPut / EpInterNodeCountSignal pick the atomic or the
//       WRITE form at compile time (kConfig.noRdmaAtomics).
//   EpInterNodeQuiet                                 warp-collective. Its call sites
//       are warp-uniform, and ccoGda::flush requires at least warp scope because
//       it takes a warp-level CQ poll lock.
//
// EpInterNodePut replaces ShmemPutTypeNbiWarp, whose RDMA implementation is
// `if (laneId == 0) <thread put>` -- the warp never split the transfer -- so it
// keeps that shape rather than promising a group barrier it could not honour
// under divergence.

// The NIC provider is fixed at compile time. The JIT toolchain passes the
// matching -DMORI_DEVICE_NIC_*; without it cco_scale_out.hpp falls through to
// its mlx5 #else and a bnxt host silently builds mlx5 WQEs.
inline constexpr ::mori::core::ProviderType kEpInterNodeProvider = CCO_GDA_BUILD_PROVIDER;

// A buffer's position in the arena window. Every EP buffer is a sub-region of
// one registered window (EpDispatchCombineHandle::MallocSymm), and RDMA names a
// remote buffer as (window, byte offset) with iova=0 -- there is no peer VA to
// hand the NIC, which is why a region is (window, offset).
__device__ __forceinline__ ::mori::cco::ccoWindow_t EpInterNodeWindow(
    const EpInterNodeRegion region) {
  return reinterpret_cast<::mori::cco::ccoWindow_t>(region->win);
}

__device__ __forceinline__ size_t EpInterNodeOffset(const EpInterNodeRegion region,
                                                    size_t byteOffset) {
  return region->off + byteOffset;
}

// ── the remote actions ───────────────────────────────────────────────────────
//
// v1's chunk-flag protocol needs a remote atomic add at an *arbitrary* window
// offset: one slot per (node, chunk) in EP's own arena, count scaling with the
// token capacity, polled and cleared by the receiver. ccoGda_SignalInc /
// ccoGda_SignalAdd cannot name that target -- they resolve to
// `signalId * sizeof(uint64_t)` in the DevComm's own resourceWindow -- so EP
// passes ccoGda_WindowSignalAdd, which carries (window, offset, value) instead
// of a slot id. Same NIC atomic, same single reservation; only the raddr/rkey
// lookup differs.
//
// The tradeoff that comes with naming your own window: waitSignal / readSignal /
// resetSignal do not see these, because they are written against the resource
// window's signal pool and its consume-on-read shadow. EP polls and clears the
// flags itself, which is what its protocol did anyway.

__device__ __forceinline__ ::mori::cco::ccoGda_WindowSignalAdd EpInterNodeFlagAdd(
    const EpInterNodeRegion flag, size_t flagOffset, uint64_t value) {
  return ::mori::cco::ccoGda_WindowSignalAdd{EpInterNodeWindow(flag),
                                             EpInterNodeOffset(flag, flagOffset), value};
}

__device__ __forceinline__ void EpInterNodeAtomicAdd(const ::mori::cco::ccoDevComm& comm,
                                                     const EpInterNodeRegion dst, size_t dstOffset,
                                                     uint64_t value, int pe, int qpId = 0) {
  ::mori::cco::ccoGda<kEpInterNodeProvider> gda{comm, qpId};
  gda.template signal<::mori::cco::CCO_TEAM_WORLD>(pe, EpInterNodeFlagAdd(dst, dstOffset, value),
                                                   ::mori::cco::ccoCoopThread{});
}

// RDMA write with the flag atomic fused into the same reservation. The ordering
// the protocol wants -- a receiver that sees the counter move has the payload
// too -- comes from the QP: an RC responder executes requests in PSN order, and
// putImpl places the signal WQE at base + numActiveLanes, after every lane's
// write, with the slot index doubling as the PSN (BNXT reserves its signal PSN
// behind the data PSNs for the same reason).
//
// This is the signalled put shmem had, and it stays ONE reservation: issuing a
// bare put and posting the atomic separately would cost an extra doorbell and
// CQE per chunk, on the critical path of a latency-bound kernel.
//
// ccoGdaThreadAggregate, not ThreadIndependent: the latter runs a group-by-peer
// ballot before posting, which every call site here would resolve in a single
// iteration anyway -- all three are warp-uniform in pe and qpId (proxyPe follows
// the warp's node, and startTokenIdx is a multiple of warpSize so
// tokenId / warpSize is too). Aggregate skips the ballot and posts directly,
// which is the shape shmem had. The warp aggregation itself is unaffected: it
// lives in putImpl, below the ThreadMode branch, so one atomic per warp group
// from the leader lane either way -- the shape the deduplication call site
// depends on, since its active lanes carry the same flag slot and the same
// value.
__device__ __forceinline__ void EpInterNodePutSignal(const ::mori::cco::ccoDevComm& comm,
                                                     const EpInterNodeRegion dst, size_t dstOffset,
                                                     const EpInterNodeRegion src, size_t srcOffset,
                                                     size_t bytes, const EpInterNodeRegion signal,
                                                     size_t signalOffset, uint64_t signalValue,
                                                     int pe, int qpId) {
  ::mori::cco::ccoGda<kEpInterNodeProvider> gda{comm, qpId};
  gda.template put<::mori::cco::CCO_TEAM_WORLD, ::mori::cco::ccoGdaThreadAggregate>(
      pe, EpInterNodeWindow(dst), EpInterNodeOffset(dst, dstOffset), EpInterNodeWindow(src),
      EpInterNodeOffset(src, srcOffset), bytes,
      EpInterNodeFlagAdd(signal, signalOffset, signalValue), ::mori::cco::ccoCoopThread{});
}

__device__ __forceinline__ void EpInterNodePut(const ::mori::cco::ccoDevComm& comm,
                                               const EpInterNodeRegion dst, size_t dstOffset,
                                               const EpInterNodeRegion src, size_t srcOffset,
                                               size_t bytes, int pe, int qpId) {
  // Nothing to send; mlx5 also reads a zero byte_count as 2^31 and errors the QP.
  if (bytes == 0) return;
  if ((threadIdx.x & (warpSize - 1)) != 0) return;
  ::mori::cco::ccoGda<kEpInterNodeProvider> gda{comm, qpId};
  gda.template put<::mori::cco::CCO_TEAM_WORLD, ::mori::cco::ccoGdaThreadIndependent>(
      pe, EpInterNodeWindow(dst), EpInterNodeOffset(dst, dstOffset), EpInterNodeWindow(src),
      EpInterNodeOffset(src, srcOffset), bytes, ::mori::cco::ccoGda_NoSignal{},
      ::mori::cco::ccoCoopThread{});
}

// Atomic-free counterparts (kConfig.noRdmaAtomics), for NICs whose RDMA atomics cannot target GPU
// memory. A flag WRITE replaces the add because every flag slot has a single writer per round
// and its owner zeroes it before the next round, so the add always lands on zero. The flag
// goes on the same QP after the data: RC executes them in order, so it lands last as long as the
// NIC's writes reach GPU memory in that order (this mode refuses relaxed ordering).
__device__ __forceinline__ void EpInterNodeWriteValue(const ::mori::cco::ccoDevComm& comm,
                                                      const EpInterNodeRegion dst, size_t dstOffset,
                                                      uint64_t value, int pe, int qpId = 0) {
  ::mori::cco::ccoGda<kEpInterNodeProvider> gda{comm, qpId};
  gda.template putValue<::mori::cco::CCO_TEAM_WORLD>(pe, EpInterNodeWindow(dst),
                                                     EpInterNodeOffset(dst, dstOffset), value);
}

// Same reservation shape as EpInterNodePutSignal for the data; the group leader then posts the
// flag in a second reservation, so it lands behind every lane's write on this QP.
__device__ __forceinline__ void EpInterNodePutThenWrite(
    const ::mori::cco::ccoDevComm& comm, const EpInterNodeRegion dst, size_t dstOffset,
    const EpInterNodeRegion src, size_t srcOffset, size_t bytes, const EpInterNodeRegion signal,
    size_t signalOffset, uint64_t signalValue, int pe, int qpId) {
  ::mori::cco::ccoGda<kEpInterNodeProvider> gda{comm, qpId};
  gda.template put<::mori::cco::CCO_TEAM_WORLD, ::mori::cco::ccoGdaThreadAggregate>(
      pe, EpInterNodeWindow(dst), EpInterNodeOffset(dst, dstOffset), EpInterNodeWindow(src),
      EpInterNodeOffset(src, srcOffset), bytes, ::mori::cco::ccoGda_NoSignal{},
      ::mori::cco::ccoCoopThread{});
  const uint64_t active = __ballot(1);
  if (static_cast<int>(threadIdx.x & (warpSize - 1)) ==
      __ffsll(static_cast<unsigned long long>(active)) - 1) {
    EpInterNodeWriteValue(comm, signal, signalOffset, signalValue, pe, qpId);
  }
}

template <bool NoRdmaAtomics>
__device__ __forceinline__ void EpInterNodeChunkPut(const ::mori::cco::ccoDevComm& comm,
                                                    const EpInterNodeRegion dst, size_t dstOffset,
                                                    const EpInterNodeRegion src, size_t srcOffset,
                                                    size_t bytes, const EpInterNodeRegion signal,
                                                    size_t signalOffset, uint64_t signalValue,
                                                    int pe, int qpId) {
  if constexpr (NoRdmaAtomics) {
    EpInterNodePutThenWrite(comm, dst, dstOffset, src, srcOffset, bytes, signal, signalOffset,
                            signalValue, pe, qpId);
  } else {
    EpInterNodePutSignal(comm, dst, dstOffset, src, srcOffset, bytes, signal, signalOffset,
                         signalValue, pe, qpId);
  }
}

template <bool NoRdmaAtomics>
__device__ __forceinline__ void EpInterNodeCountSignal(const ::mori::cco::ccoDevComm& comm,
                                                       const EpInterNodeRegion dst,
                                                       size_t dstOffset, uint64_t value, int pe) {
  if constexpr (NoRdmaAtomics) {
    EpInterNodeWriteValue(comm, dst, dstOffset, value, pe);
  } else {
    EpInterNodeAtomicAdd(comm, dst, dstOffset, value, pe);
  }
}

// Every QP a kernel of this op may post on: numQpToDrain, the op's largest active count (this
// kernel's own count when the request leaves it 0). Dispatch drains them all, and the atomic-free
// dispatch pieces and combine barrier slots follow it, so ranks agree on those whatever counts
// their buckets picked.
template <EpInterNodeKernelCfg kConfig>
__device__ __forceinline__ constexpr int EpInterNodeOpQps() {
  return kConfig.numQpToDrain > kConfig.numQpPerPe ? kConfig.numQpToDrain : kConfig.numQpPerPe;
}

// Drains one stripe: flush(peer) only polls the QP belonging to its own
// context, so each QP a peer was sent on has to be flushed separately.
__device__ __forceinline__ void EpInterNodeQuiet(const ::mori::cco::ccoDevComm& comm, int pe,
                                                 int qpId) {
  ::mori::cco::ccoGda<kEpInterNodeProvider> gda{comm, qpId};
  gda.template flush<::mori::cco::CCO_TEAM_WORLD>(pe, ::mori::cco::ccoCoopWarp{});
}

// Spin on a local symmetric slot until a peer publishes a positive value. No
// transport of its own: the write arrives either by intra-node store or by the
// NIC, and ShmemInt32WaitUntilGreaterThan was the same system-scope relaxed load
// in a loop.
__device__ __forceinline__ int32_t EpInterNodeWaitGt(int32_t* addr, int32_t val) {
  int32_t observed;
  while ((observed = core::AtomicLoadRelaxedSystem(addr)) <= val) {
  }
  return observed;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                   EpDispatchInterNodeV2                                  */
/* ---------------------------------------------------------------------------------------------- */
// A staged token is [hidden | indices | weights | scales], contiguous: forward it as one round of
// 16 B loads, then the stores. Needs every part 16 B-sized and at most 8 vectors per lane.
template <EpInterNodeKernelCfg kConfig, typename T>
struct ForwardTokenVec16 {
  static constexpr size_t kHidden = EpInterNodeDeviceCfgOf(kConfig).HiddenBytes(sizeof(T));
  static constexpr size_t kIndex = EpInterNodeDeviceCfgOf(kConfig).IndexBytes();
  static constexpr size_t kWeight = EpInterNodeDeviceCfgOf(kConfig).WeightBytes();
  static constexpr size_t kScale = EpInterNodeDeviceCfgOf(kConfig).ScaleBytes();
  static constexpr int kVecs = static_cast<int>((kHidden + kIndex + kWeight + kScale) / 16);
  static constexpr int kPerLane = (kVecs + warpSize - 1) / warpSize;
  static constexpr bool kUsable = (kHidden % 16 == 0) && (kIndex % 16 == 0) &&
                                  (kWeight % 16 == 0) && (kScale % 16 == 0) && (kPerLane <= 8);
  // A native vector, not uint4: HIP's uint4 is a union wrapper copied with memcpy, which keeps
  // the array out of registers -- AMDGPU then promotes it to LDS and each 16 B load waits for the
  // previous one's LDS write.
  using Vec = unsigned int __attribute__((ext_vector_type(4)));
  Vec regs[kPerLane];

  __device__ __forceinline__ void Load(const uint8_t* src) {
    const int lane = threadIdx.x & (warpSize - 1);
#pragma unroll
    for (int u = 0; u < kPerLane; u++) {
      const int v = lane + u * warpSize;
      if (v < kVecs) regs[u] = reinterpret_cast<const Vec*>(src)[v];
    }
  }

  // The staging direction: gather the parts, then store the token contiguously. A null part
  // (no weights or no scales) is neither loaded nor stored.
  __device__ __forceinline__ void LoadParts(const uint8_t* hidden, const uint8_t* index,
                                            const uint8_t* weight, const uint8_t* scale) {
    constexpr int h = kHidden / 16, ix = kIndex / 16, w = kWeight / 16;
    const int lane = threadIdx.x & (warpSize - 1);
#pragma unroll
    for (int u = 0; u < kPerLane; u++) {
      const int v = lane + u * warpSize;
      const uint8_t* src = v >= kVecs       ? nullptr
                           : v < h          ? hidden + 16 * v
                           : v < h + ix     ? index + 16 * (v - h)
                           : v < h + ix + w ? (weight ? weight + 16 * (v - h - ix) : nullptr)
                           : scale          ? scale + 16 * (v - h - ix - w)
                                            : nullptr;
      if (src) regs[u] = *reinterpret_cast<const Vec*>(src);
    }
  }

  __device__ __forceinline__ void StoreContig(uint8_t* dst, bool weight, bool scale) const {
    constexpr int h = kHidden / 16, ix = kIndex / 16, w = kWeight / 16;
    const int lane = threadIdx.x & (warpSize - 1);
#pragma unroll
    for (int u = 0; u < kPerLane; u++) {
      const int v = lane + u * warpSize;
      if (v >= kVecs || (!weight && v >= h + ix && v < h + ix + w) || (!scale && v >= h + ix + w))
        continue;
      *reinterpret_cast<Vec*>(dst + 16 * v) = regs[u];
    }
  }

  __device__ __forceinline__ void Store(uint8_t* hidden, uint8_t* index, uint8_t* weight,
                                        uint8_t* scale) const {
    constexpr int h = kHidden / 16, ix = kIndex / 16, w = kWeight / 16;
    const int lane = threadIdx.x & (warpSize - 1);
#pragma unroll
    for (int u = 0; u < kPerLane; u++) {
      const int v = lane + u * warpSize;
      if (v >= kVecs) continue;
      uint8_t* dst = v < h            ? hidden + 16 * v
                     : v < h + ix     ? index + 16 * (v - h)
                     : v < h + ix + w ? weight + 16 * (v - h - ix)
                                      : scale + 16 * (v - h - ix - w);
      *reinterpret_cast<Vec*>(dst) = regs[u];
    }
  }
};

namespace internode {

// Atomic-free v2_ll dispatch splits a chunk into pieces of at least kDispatchPieceMinTokens
// tokens: up to kMaxDispatchPieces for a full chunk (one warp's tokens), never more than the op's
// QPs (EpInterNodeOpQps, the same on every rank). Piece p goes on this kernel's QP (chunk + p).
// The chunk flag follows piece 0 and still carries the chunk's token count; each later piece
// writes its own flag, after the chunk flags, with a tag that changes every dispatch, so it never
// needs clearing. Those flags are WRITEs, which only the atomic-free path may use (it refuses
// relaxed ordering); with atomics a chunk is one piece behind its fused atomic.
constexpr int kDispatchPieceMinTokens = 32;
constexpr int kMaxDispatchPieces = warpSize / kDispatchPieceMinTokens;

template <EpInterNodeKernelCfg kConfig>
__device__ __forceinline__ int DispatchPieceTokens(int chunkTokens) {
  if constexpr (!kConfig.noRdmaAtomics) {
    return chunkTokens;
  } else {
    constexpr int kPieces = EpInterNodeOpQps<kConfig>() < kMaxDispatchPieces
                                ? EpInterNodeOpQps<kConfig>()
                                : kMaxDispatchPieces;
    int pieces = chunkTokens / kDispatchPieceMinTokens;
    pieces = pieces < 1 ? 1 : (pieces > kPieces ? kPieces : pieces);
    return (chunkTokens + pieces - 1) / pieces;
  }
}

// The flag slot of a chunk's piece >= 1, after the nNodes * maxChunkNum chunk flags.
__device__ __forceinline__ size_t DispatchPieceFlagSlot(int nNodes, int maxChunkNum, int node,
                                                        int chunk, int piece) {
  return static_cast<size_t>(nNodes) * maxChunkNum +
         (static_cast<size_t>(node) * maxChunkNum + chunk) * (kMaxDispatchPieces - 1) + (piece - 1);
}

// A later piece's flag value: the dispatch's number + 1, never 0 and never the previous round's.
__device__ __forceinline__ uint64_t DispatchPieceTag(uint64_t* dispatchNumber) {
  return core::AtomicLoadRelaxed(dispatchNumber) + 1;
}

// A received token past its chunk's piece 0 waits for its own piece's flag.
template <EpInterNodeKernelCfg kConfig>
__device__ __forceinline__ void DispatchWaitPiece(uint64_t* chunkFlag, int nNodes, int maxChunkNum,
                                                  int node, int chunk, int tokenInChunk,
                                                  uint64_t chunkTokens, uint64_t* dispatchNumber) {
  if constexpr (kConfig.noRdmaAtomics) {
    if (tokenInChunk < kDispatchPieceMinTokens) return;  // always in piece 0
    const int piece = tokenInChunk / DispatchPieceTokens<kConfig>(static_cast<int>(chunkTokens));
    if (piece == 0) return;
    if ((threadIdx.x & (warpSize - 1)) == 0) {
      const uint64_t tag = DispatchPieceTag(dispatchNumber);
      uint64_t* flag = chunkFlag + DispatchPieceFlagSlot(nNodes, maxChunkNum, node, chunk, piece);
      while (core::AtomicLoadRelaxedSystem(flag) != tag) {
        __builtin_amdgcn_s_sleep(1);
      }
    }
  }
}

// What a warp copies to the PEs of its own node (XGMI), for the traffic statistics: the kernels
// take their slots on the destination and keep no count per peer. Lane p counts the node's p-th
// PE in a register; Flush adds the counts up, once a warp, before it reaches DispatchSync.
struct LocalSentCount {
  int tokens = 0;

  __device__ __forceinline__ void Add(int destPe, int gpuPerNode) {
    tokens += (static_cast<int>(threadIdx.x & (warpSize - 1)) == destPe % gpuPerNode) ? 1 : 0;
  }
  __device__ __forceinline__ void Flush(const EpDispatchCombineArgs& args, int npes,
                                        int gpuPerNode) const {
    const int lane = threadIdx.x & (warpSize - 1);
    if (lane >= gpuPerNode) return;
    ::mori::moe::EpStatsPendingAdd(EpInterNodeStats(args), npes,
                                   args.rank / gpuPerNode * gpuPerNode + lane,
                                   static_cast<uint64_t>(tokens));
  }
};

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void DispatchIntraNodeBlock(EpDispatchCombineArgs& args, int tokenId, int expId,
                                              int destPe) {
  DEF_COMMON_VARS;

  index_t tokenExpertId = tokenId * config.numExpertPerToken + expId;
  index_t destTokId = 0;
  if (!args.replayMode) {
    if (laneId == 0) {
      // decide token id in dest pe
      destTokId = atomicAdd(args.reg(args.offDispTokOffset)->template GetAs<index_t*>(destPe), 1);
      assert(destTokId < config.MaxNumTokensToRecv() &&
             "Total recv token overflow: increase maxTotalRecvTokens");
      args.dispDestTokIdMap[tokenExpertId] = FlatTokenIndex(config, destPe, destTokId);

      core::AtomicStoreRelaxedSystem(
          args.reg(args.offDispTokIdToSrcTokId)->template GetAs<index_t*>(destPe) + destTokId,
          static_cast<index_t>(FlatTokenIndex(config, myPe, tokenId)));
    }
    destTokId = __shfl(destTokId, 0);
  } else {
    // Replay routing: reuse the slot recorded by a prior cache-routing dispatch.
    index_t flat = args.dispDestTokIdMap[tokenExpertId];
    destTokId = LocalTokIdFromFlatTokenIndex(config, flat);
  }
  size_t srcTokOffset = tokenId * hiddenDim;
  size_t destTokOffset = destTokId * hiddenDim;

  T* remoteTokenPtr = args.reg(args.offDispatchOut)->template GetAs<T*>(destPe);
  const T* localTokenPtr = static_cast<const T*>(args.inpTokenBuf);
  core::WarpCopy(remoteTokenPtr + destTokOffset, localTokenPtr + srcTokOffset, hiddenDim);

  index_t* remoteIndexPtr = args.reg(args.offOutIndices)->template GetAs<index_t*>(destPe);
  const index_t* localIndexPtr = args.tokenIndices;
  core::WarpCopy(remoteIndexPtr + destTokId * config.numExpertPerToken,
                 localIndexPtr + tokenId * config.numExpertPerToken, config.numExpertPerToken);

  // weightsBuf is null when the caller dispatches without weights.
  if (args.weightsBuf) {
    float* remoteWeightPtr = args.reg(args.offDispatchOutWeights)->template GetAs<float*>(destPe);
    const float* localWeightPtr = args.weightsBuf;
    core::WarpCopy(remoteWeightPtr + destTokId * config.numExpertPerToken,
                   localWeightPtr + tokenId * config.numExpertPerToken, config.numExpertPerToken);
  }

  if (args.scalesBuf && (scaleBytes > 0)) {
    core::WarpCopy(
        args.reg(args.offOutScales)->template GetAs<uint8_t*>(destPe) + destTokId * scaleBytes,
        args.scalesBuf + tokenId * scaleBytes, scaleBytes);
  }
}

// Atomic-free v2_ll intra-node blocks wait for this rank's RDMA posts, which their XGMI stores
// would slow; bounded, so a grid that is not fully resident cannot deadlock on it.
template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void WaitLLPostsIssued(EpDispatchCombineArgs& args) {
  DEF_COMMON_VARS;
  if (laneId != 0) return;
  const int expected = (nNodes - 1) * core::CeilDiv(args.curRankNumToken, warpSize);
  const uint64_t deadline = wall_clock64() + 5000;  // 50 us at the 100 MHz wall clock
  while (wall_clock64() < deadline) {
    int posted = 0;
    for (int n = 0; n < nNodes; n++) posted += core::AtomicLoadRelaxed(args.blockFlagCounter + n);
    if (posted >= expected) break;
    __builtin_amdgcn_s_sleep(16);  // these pollers are idle; keep their loads off the fabric
  }
}

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void DispatchIntraNode(EpDispatchCombineArgs& args) {
  DEF_COMMON_VARS;

  int blockOffset = args.rdmaBlockNum;
  int xgmiBlockNum = blockNum - args.rdmaBlockNum;
  int tokenPerBlock = (args.curRankNumToken + xgmiBlockNum - 1) / xgmiBlockNum;
  int startTokenIdx = (blockId - blockOffset) * tokenPerBlock;
  int endTokenIdx = std::min(startTokenIdx + tokenPerBlock, args.curRankNumToken);
  LocalSentCount localSent;

  for (int i = warpId; i < (endTokenIdx - startTokenIdx) * config.numExpertPerToken; i += warpNum) {
    index_t tokenId = i / config.numExpertPerToken + startTokenIdx;
    index_t expertOffset = startTokenIdx * config.numExpertPerToken + i;
    index_t destExpert = args.tokenIndices[expertOffset];
    if (destExpert < 0) {
      if (!args.replayMode && laneId == 0)
        args.dispDestTokIdMap[expertOffset] = NullFlatTokenIndex(config);
      continue;
    }
    index_t destPe = destExpert / config.numExpertPerRank;
    int destNode = destPe / config.gpuPerNode;

    int lanePe = -1;
    if (laneId < numExpertPerToken) {
      index_t laneExpert = args.tokenIndices[tokenId * numExpertPerToken + laneId];
      // Sentinel lanes get a unique impossible destPe so dedup cannot false-match.
      lanePe = (laneExpert < 0) ? (-1 - static_cast<int>(laneId))
                                : (laneExpert / config.numExpertPerRank);
    }

    // Deduplicate
    index_t inTokenExpertId = i % numExpertPerToken;
    if (destNode == myNode) {
      if (__any((laneId < inTokenExpertId) && (destPe == lanePe))) {
        if (!args.replayMode && laneId == 0)
          args.dispDestTokIdMap[expertOffset] = NullFlatTokenIndex(config);
        continue;
      }
      DispatchIntraNodeBlock<kConfig, T>(args, tokenId, inTokenExpertId, destPe);
      localSent.Add(destPe, config.gpuPerNode);
    }
  }
  localSent.Flush(args, npes, config.gpuPerNode);
}

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void DispatchInterNodeSend(EpDispatchCombineArgs& args,
                                             const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;

  int maxChunkNum = core::CeilDiv(config.MaxNumTokensToSendPerRank(), warpSize);
  int totalChunkNum = core::CeilDiv(args.curRankNumToken, warpSize);
  int blockChunkNum = core::CeilDiv(totalChunkNum, args.rdmaBlockNum);

  int startTokenIdx = blockChunkNum * blockId * warpSize;
  int endTokenIdx = std::min(startTokenIdx + blockChunkNum * warpSize, args.curRankNumToken);

  // Then send to other nodes
  for (int i = warpId; i < nNodes; i += warpNum) {
    if (i == myNode) continue;
    int proxyPe = i * config.gpuPerNode + (myPe % config.gpuPerNode);
    for (int tokenId = startTokenIdx + laneId; tokenId < endTokenIdx; tokenId += warpSize) {
      bool shouldSend = false;
      for (int e = 0; e < config.numExpertPerToken; e++) {
        index_t laneExpert = args.tokenIndices[tokenId * numExpertPerToken + e];
        if (laneExpert < 0) continue;
        int destNode = laneExpert / config.numExpertPerRank / config.gpuPerNode;
        if (destNode == i) {
          shouldSend |= true;
          if (!args.replayMode)
            args.dispDestTokIdMap[tokenId * numExpertPerToken + e] = NullFlatTokenIndex(config);
        }
      }
      uint64_t mask = __ballot(shouldSend) & __activemask();
      uint64_t num = __popcll(mask);

      if (num == 0) continue;

      if (laneId == 0)
        ::mori::moe::EpStatsDispatchSentChunk(EpInterNodeStats(args), npes, proxyPe, num);

      // atomicAdd runs in both paths so blockFlagCounter stays in sync with cache routing.
      index_t flag = 0;
      index_t flagSlotId = 0;
      if (laneId == 0) {
        flagSlotId = atomicAdd(args.blockFlagCounter + i, 1);
        flag = num + 1;
      }
      flag = __shfl(flag, 0);
      flagSlotId = __shfl(flagSlotId, 0);

      if (args.replayMode) {
        // Recover the deterministic flag slot from the cached send map.
        int firstSender = __ffsll(static_cast<unsigned long long>(mask)) - 1;
        index_t myCached = shouldSend ? args.interNodeDispSendMap[nNodes * tokenId + i] : 0;
        flagSlotId = __shfl(myCached, firstSender) / warpSize;
      }

      index_t destTokIdOffset = flagSlotId * warpSize;

      uint64_t warpOffset = 0;
      if (laneId > 0) warpOffset = __popcll(mask << (warpSize - laneId));
      index_t destTokId = destTokIdOffset + warpOffset;

      if (shouldSend) {
        bool prev = (laneId > 0) ? ((mask >> (laneId - 1)) & 1ULL) : 0;
        int count = 0;
        if (!prev) {
          count = 1;
          for (int i = laneId + 1; i < warpSize; i++) {
            if ((mask >> i) & 1ULL) {
              count++;
            } else {
              break;
            }
          }
        }
        size_t remoteIdx = SendBufSlotOffset(config, myNode, destTokId);
        if (count > 0) {
          size_t stagingTokOffset = tokenId * xferBytes;
          int qpId = (tokenId / warpSize) % config.numQpPerPe;
          EpInterNodeChunkPut<kConfig.noRdmaAtomics>(
              comm, args.reg(args.offDispatchInp), remoteIdx * xferBytes,
              args.reg(args.offDispatchStaging), stagingTokOffset, count * xferBytes,
              args.reg(args.offChunkFlag), (myNode * maxChunkNum + flagSlotId) * sizeof(uint64_t),
              flag, proxyPe, qpId);
        }
        if (!args.replayMode) args.interNodeDispSendMap[nNodes * tokenId + i] = destTokId;
      }
    }
  }

  int finishedWarp = 0;
  if (laneId == 0) finishedWarp = atomicAdd(args.interNodeBlocksBarrier, 1);
  finishedWarp = __shfl(finishedWarp, 0);
  if ((finishedWarp + 1) == (args.rdmaBlockNum * warpNum)) {
    // laneId == myNode would signal slot myNode on a proxy that shares our node,
    // and DispatchInterNodeRecv only ever polls slots of remote nodes, so that
    // write is dead. It is also unroutable: RAIL connects cross-node same-rail
    // peers only, so a local peer has no QP and EpInterNodeCountSignal would fault.
    // v1 needed no guard because shmem dispatches per peer on
    // globalGpuStates->transportTypes[pe] (shmem_device_api.hpp): a same-node
    // peer is TransportType::P2P, so the atomic became a local XGMI atomic and
    // never touched a NIC. ccoGda has no such dispatch -- cco_scale_out.hpp
    // mentions neither P2P nor locality -- so scale-out is the only path it can
    // take, and it has nowhere to send this.
    if ((laneId < nNodes) && (laneId != myNode)) {
      int proxyPe = laneId * config.gpuPerNode + (myPe % config.gpuPerNode);
      index_t numTokenSignal =
          core::AtomicLoadRelaxed(args.blockFlagCounter + laneId) * warpSize + 1;
      EpInterNodeCountSignal<kConfig.noRdmaAtomics>(comm, args.reg(args.offNodeRecvTokenNum),
                                                    myNode * sizeof(uint64_t), numTokenSignal,
                                                    proxyPe);
    }
    if (laneId == 0) args.interNodeBlocksBarrier[0] = 0;
  }
}

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void DispatchInterNodeLLSend(EpDispatchCombineArgs& args,
                                               const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;

  // Then send to other nodes
  int maxChunkNum = core::CeilDiv(config.MaxNumTokensToSendPerRank(), warpSize);
  int totalChunkNum = core::CeilDiv(args.curRankNumToken, warpSize);
  int blockChunkNum = core::CeilDiv(totalChunkNum, args.rdmaBlockNum);
  int chunkStartTokenIdx = blockChunkNum * blockId * warpSize;
  int chunkEndTokenIdx =
      std::min(chunkStartTokenIdx + blockChunkNum * warpSize, args.curRankNumToken);
  for (int i = warpId; i < nNodes; i += warpNum) {
    if (i == myNode) continue;
    int proxyPe = i * config.gpuPerNode + (myPe % config.gpuPerNode);

    for (int tokenId = chunkStartTokenIdx + laneId; tokenId < chunkEndTokenIdx;
         tokenId += warpSize) {
      // Every chunk goes to every node here, so chunk k takes slot k: the slots are exactly
      // 0 .. S-1 without an atomic to hand them out, and a token keeps its index at the receiver.
      const int chunk = tokenId / warpSize;

      // Post first: the routing bookkeeping below is read only by combine, and its dependent
      // load per expert would otherwise hold back the chunk's RDMA write.
      if (laneId == 0) {
        const int tokenNum = std::min(tokenId + warpSize, chunkEndTokenIdx) - tokenId;
        const size_t remoteOffset = SendBufSlotOffset(config, myNode, tokenId) * xferBytes;
        const size_t stagingOffset = tokenId * xferBytes;
        const int pieceTokens = DispatchPieceTokens<kConfig>(tokenNum);
        // Piece 0, the whole chunk with RDMA atomics, carries the chunk flag.
        EpInterNodeChunkPut<kConfig.noRdmaAtomics>(
            comm, args.reg(args.offDispatchInp), remoteOffset, args.reg(args.offDispatchStaging),
            stagingOffset, std::min(pieceTokens, tokenNum) * xferBytes, args.reg(args.offChunkFlag),
            (myNode * maxChunkNum + chunk) * sizeof(uint64_t), tokenNum + 1, proxyPe,
            chunk % config.numQpPerPe);
        if constexpr (kConfig.noRdmaAtomics) {
          const uint64_t tag = DispatchPieceTag(args.crossDeviceBarrierFlag);
          for (int first = pieceTokens, piece = 1; first < tokenNum;
               first += pieceTokens, piece++) {
            EpInterNodePutThenWrite(
                comm, args.reg(args.offDispatchInp), remoteOffset + first * xferBytes,
                args.reg(args.offDispatchStaging), stagingOffset + first * xferBytes,
                std::min(pieceTokens, tokenNum - first) * xferBytes, args.reg(args.offChunkFlag),
                DispatchPieceFlagSlot(nNodes, maxChunkNum, myNode, chunk, piece) * sizeof(uint64_t),
                tag, proxyPe, (chunk + piece) % config.numQpPerPe);
          }
        }
        // Counted once posted: WaitLLPostsIssued waits on it, and whoever posts node i's last
        // chunk sends its token count, so no barrier over every RDMA warp is needed.
        const int posted = atomicAdd(args.blockFlagCounter + i, 1) + 1;
        if (posted == totalChunkNum) {
          EpInterNodeCountSignal<kConfig.noRdmaAtomics>(
              comm, args.reg(args.offNodeRecvTokenNum), myNode * sizeof(uint64_t),
              static_cast<uint64_t>(posted) * warpSize + 1, proxyPe);
        }
        // The whole chunk is counted, whichever of its tokens are for that node.
        ::mori::moe::EpStatsDispatchSentChunk(EpInterNodeStats(args), npes, proxyPe,
                                              static_cast<uint64_t>(tokenNum));
      }

      bool shouldSend = false;
      for (int e = 0; e < config.numExpertPerToken; e++) {
        int destNode = args.tokenIndices[tokenId * numExpertPerToken + e] /
                       config.numExpertPerRank / config.gpuPerNode;
        if (destNode == i) {
          shouldSend |= true;
          args.dispDestTokIdMap[tokenId * numExpertPerToken + e] = NullFlatTokenIndex(config);
        }
      }
      if (shouldSend) args.interNodeDispSendMap[nNodes * tokenId + i] = tokenId;
    }
  }

  // Nothing to post: the count (zero chunks) still has to reach every remote node.
  if (totalChunkNum == 0 && globalWarpId == 0 && laneId < nNodes && laneId != myNode) {
    int proxyPe = laneId * config.gpuPerNode + (myPe % config.gpuPerNode);
    EpInterNodeCountSignal<kConfig.noRdmaAtomics>(comm, args.reg(args.offNodeRecvTokenNum),
                                                  myNode * sizeof(uint64_t), 1, proxyPe);
  }
}

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void DispatchInterNodeRecv(EpDispatchCombineArgs& args) {
  DEF_COMMON_VARS;

  constexpr int numRecvBlock = 8;
  int maxChunkNum = core::CeilDiv(config.MaxNumTokensToSendPerRank(), warpSize);

  uint64_t* chunkFlag = args.reg(args.offChunkFlag)->template GetAs<uint64_t*>();
  uint64_t* nodeRecvTokenNum = args.reg(args.offNodeRecvTokenNum)->template GetAs<uint64_t*>();
  uint8_t* stagingPtr = args.reg(args.offDispatchInp)->template GetAs<uint8_t*>();
  LocalSentCount localSent;

  for (int bid = blockId; bid < numRecvBlock * maxChunkNum * (nNodes - 1);
       bid += args.rdmaBlockNum) {
    int k = bid / (numRecvBlock * (nNodes - 1));
    int i = (bid / numRecvBlock) % (nNodes - 1);

    int node = (myNode + 1 + i) % nNodes;
    int startTokenIdx = k * warpSize;

    uint64_t thisChunkTokenNum = 0;
    index_t nodeFlag = 0;
    if (laneId == 0) {
      while (1) {
        thisChunkTokenNum = core::AtomicLoadRelaxedSystem(&chunkFlag[node * maxChunkNum + k]);
        if (thisChunkTokenNum > 0) break;

        nodeFlag = core::AtomicLoadRelaxedSystem(&nodeRecvTokenNum[node]);
        if ((nodeFlag > 0) && (startTokenIdx >= (nodeFlag - 1))) {
          thisChunkTokenNum = 1;
          break;
        }
      }
    }
    thisChunkTokenNum = __shfl(thisChunkTokenNum, 0) - 1;

    // numRecvBlock blocks and all their warps share the chunk: one thread counts it.
    if (laneId == 0 && warpId == 0 && (bid % numRecvBlock) == 0) {
      ::mori::moe::EpStatsDispatchRecvChunk(EpInterNodeStats(args), npes,
                                            node * config.gpuPerNode + (myPe % config.gpuPerNode),
                                            thisChunkTokenNum);
    }

    int endTokenIdx = startTokenIdx + thisChunkTokenNum;

    // bid, NOT blockId: bid strides by rdmaBlockNum, so the two agree only when
    // rdmaBlockNum % numRecvBlock == 0. With any other rdmaBlockNum the eight
    // blocks cooperating on a chunk collide on some sub-indices and never issue
    // others -- tokens silently dropped, and others delivered twice. The combine
    // twin in CombineInterNodeTyped already uses bid.
    for (int j = startTokenIdx + (bid % numRecvBlock) * warpNum + warpId; j < endTokenIdx;
         j += numRecvBlock * warpNum) {
      int tokIdx = SendBufSlotOffset(config, node, j);
      index_t* indices = reinterpret_cast<index_t*>(stagingPtr + tokIdx * xferBytes + hiddenBytes);
      // Sentinel lanes (-1 expert) get a unique impossible destPe to avoid false dup-matches.
      int lanePe = -1;
      if (laneId < config.numExpertPerToken) {
        index_t laneExpert = indices[laneId];
        lanePe = (laneExpert < 0) ? (-1 - static_cast<int>(laneId))
                                  : (laneExpert / config.numExpertPerRank);
        assert((laneExpert < 0) || ((lanePe < config.worldSize) && (lanePe >= 0)));
      }
      index_t srcTokId = reinterpret_cast<index_t*>(stagingPtr + tokIdx * xferBytes + hiddenBytes +
                                                    indexBytes + weightBytes + scaleBytes)[0];

      // Allocate slots in parallel across distinct destination PEs after deduplication.
      // Payload copies remain sequential per peer.
      bool laneValid = false;
      if (laneId < config.numExpertPerToken) {
        // Validate the peer before GetAs/atomicAdd, including Release builds.
        bool oob = (lanePe < 0) || (lanePe >= config.worldSize);
        laneValid = !oob && (lanePe / config.gpuPerNode == myNode);
      }
      for (int e = 0; e < config.numExpertPerToken; e++) {
        int peOfE = __shfl(lanePe, e);
        // Keep only the first expert slot for each destination PE.
        bool dup = __any((laneId < e) && (peOfE == lanePe));
        if (dup && laneId == e) laneValid = false;
      }

      index_t laneDestTokId = 0;
      if (laneId < config.numExpertPerToken) {
        index_t* mapSlot =
            args.interNodeDispDestTokIdMap + tokIdx * config.numExpertPerToken + laneId;
        if (!args.replayMode) {
          if (laneValid) {
            laneDestTokId =
                atomicAdd(args.reg(args.offDispTokOffset)->template GetAs<index_t*>(lanePe), 1);
            assert(laneDestTokId < config.MaxNumTokensToRecv() &&
                   "Total recv token overflow: increase maxTotalRecvTokens");
            *mapSlot = FlatTokenIndex(config, lanePe, laneDestTokId);
            args.reg(args.offDispTokIdToSrcTokId)->template GetAs<index_t*>(lanePe)[laneDestTokId] =
                srcTokId;
          } else {
            *mapSlot = NullFlatTokenIndex(config);
          }
        } else if (laneValid) {
          laneDestTokId = LocalTokIdFromFlatTokenIndex(config, *mapSlot);
        }
      }

      for (int e = 0; e < config.numExpertPerToken; e++) {
        if (!__shfl(static_cast<int>(laneValid), e)) continue;
        int destPe = __shfl(lanePe, e);
        localSent.Add(destPe, config.gpuPerNode);
        index_t destTokId = __shfl(laneDestTokId, e);
        core::WarpCopy<uint8_t, 4>(args.reg(args.offDispatchOut)->template GetAs<uint8_t*>(destPe) +
                                       destTokId * hiddenBytes,
                                   stagingPtr + tokIdx * xferBytes, hiddenBytes);
        core::WarpCopy<uint8_t, 4>(
            args.reg(args.offOutIndices)->template GetAs<uint8_t*>(destPe) + destTokId * indexBytes,
            stagingPtr + tokIdx * xferBytes + hiddenBytes, indexBytes);
        core::WarpCopy<uint8_t, 4>(
            args.reg(args.offDispatchOutWeights)->template GetAs<uint8_t*>(destPe) +
                destTokId * weightBytes,
            stagingPtr + tokIdx * xferBytes + hiddenBytes + indexBytes, weightBytes);
        if ((scaleBytes > 0)) {
          core::WarpCopy<uint8_t, 4>(
              args.reg(args.offOutScales)->template GetAs<uint8_t*>(destPe) +
                  destTokId * scaleBytes,
              stagingPtr + tokIdx * xferBytes + hiddenBytes + indexBytes + weightBytes, scaleBytes);
        }
      }
    }
  }
  localSent.Flush(args, npes, config.gpuPerNode);
}

// The token count of chunk k from node, polled by lane 0 and broadcast; 0 means the chunk lies
// past the node's last one. The node's count is checked before the chunk flag, which is only safe
// because DispatchInterNodeLLSend numbers its slots 0 .. S-1 by chunk index and sends
// nodeRecvTokenNum = S * warpSize + 1: a slot at or past that bound was never handed out and can
// never get a flag. Numbering the slots any other way would make this drop tokens silently.
// nodeRecvTokenNum[node] does not change again this round once seen non-zero, so it is cached,
// one node at a time: a warp walks the nodes in order. kSleep spaces out the waiting warps' loads.
template <int kSleep>
__device__ __forceinline__ uint64_t PollLLChunk(uint64_t* chunkFlag, uint64_t* nodeRecvTokenNum,
                                                int maxChunkNum, int node, int k, int& cachedNode,
                                                uint64_t& cachedNodeFlag) {
  const int startTokenIdx = k * warpSize;
  uint64_t chunkTokenNum = 0;
  if ((threadIdx.x & (warpSize - 1)) == 0) {
    if (node != cachedNode) {
      cachedNode = node;
      cachedNodeFlag = 0;
    }
    while (true) {
      if ((cachedNodeFlag > 0) && (startTokenIdx >= (cachedNodeFlag - 1))) {
        chunkTokenNum = 1;
        break;
      }
      chunkTokenNum = core::AtomicLoadRelaxedSystem(&chunkFlag[node * maxChunkNum + k]);
      if (chunkTokenNum > 0) break;
      if (cachedNodeFlag == 0)
        cachedNodeFlag = core::AtomicLoadRelaxedSystem(&nodeRecvTokenNum[node]);
      if constexpr (kSleep > 0) __builtin_amdgcn_s_sleep(kSleep);
    }
  }
  return __shfl(chunkTokenNum, 0) - 1;
}

// After PollLLChunk returned 0: a flag the sender writes is tokenNum + 1 with tokenNum >= 1, so
// this slot is at or past the node's last one -- and, the slots being 0 .. S-1 and k never
// decreasing as the loop walks a node, so is every later item of this node. The loop is bounded
// by capacity, not by what arrived, so at capacity >> load nearly all items land there. Returns
// the loop index of this warp's first item of the next node, less the stride the loop adds back.
__device__ __forceinline__ int LLNextNodeIndex(int nodeId, int itemsPerNode, int firstItem,
                                               int stride) {
  const int nextNodeStart = (nodeId + 1) * itemsPerNode;
  const int offset = ((firstItem - nextNodeStart) % stride + stride) % stride;
  return nextNodeStart + offset - stride;
}

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void DispatchInterNodeLLRecv(EpDispatchCombineArgs& args) {
  DEF_COMMON_VARS;

  int maxChunkNum = core::CeilDiv(config.MaxNumTokensToSendPerRank(), warpSize);

  uint64_t* chunkFlag = args.reg(args.offChunkFlag)->template GetAs<uint64_t*>();
  uint64_t* nodeRecvTokenNum = args.reg(args.offNodeRecvTokenNum)->template GetAs<uint64_t*>();
  uint8_t* stagingPtr = args.reg(args.offDispatchInp)->template GetAs<uint8_t*>();

  int cachedNode = -1;
  uint64_t cachedNodeFlag = 0;
  LocalSentCount localSent;

  // expert -> token -> node
  const int itemsPerNode = config.MaxNumTokensToSendPerRank() * config.numExpertPerToken;
  const int stride = args.rdmaBlockNum * warpNum;
  for (int i = globalWarpId; i < itemsPerNode * (nNodes - 1); i += stride) {
    int expertId = i % config.numExpertPerToken;
    int tokenId = i / config.numExpertPerToken % config.MaxNumTokensToSendPerRank();
    int nodeId = i / config.numExpertPerToken / config.MaxNumTokensToSendPerRank();

    int node = (myNode + 1 + nodeId) % nNodes;
    int k = tokenId / warpSize;
    int startTokenIdx = k * warpSize;

    const uint64_t thisChunkTokenNum = PollLLChunk<0>(chunkFlag, nodeRecvTokenNum, maxChunkNum,
                                                      node, k, cachedNode, cachedNodeFlag);
    if (thisChunkTokenNum == 0) {
      i = LLNextNodeIndex(nodeId, itemsPerNode, globalWarpId, stride);
      continue;
    }
    // Every (token, expert) is an iteration of its own: count the chunk at its first.
    if (laneId == 0 && expertId == 0 && tokenId == startTokenIdx) {
      ::mori::moe::EpStatsDispatchRecvChunk(EpInterNodeStats(args), npes,
                                            node * config.gpuPerNode + (myPe % config.gpuPerNode),
                                            thisChunkTokenNum);
    }
    int endTokenIdx = startTokenIdx + thisChunkTokenNum;
    if (tokenId >= endTokenIdx) continue;
    DispatchWaitPiece<kConfig>(chunkFlag, nNodes, maxChunkNum, node, k, tokenId - startTokenIdx,
                               thisChunkTokenNum, args.crossDeviceBarrierFlag);

    int globalTokenId = SendBufSlotOffset(config, node, tokenId);
    index_t* indices =
        reinterpret_cast<index_t*>(stagingPtr + globalTokenId * xferBytes + hiddenBytes);
    // Sentinel lanes (-1 expert) get a unique impossible destPe to avoid false
    // dup-matches, exactly as DispatchInterNodeRecv does. -1 / numExpertPerRank
    // truncates toward zero, so without this an unfilled slot reads as PE 0.
    int lanePe = -1;
    if (laneId < config.numExpertPerToken) {
      index_t laneExpert = indices[laneId];
      lanePe = (laneExpert < 0) ? (-1 - static_cast<int>(laneId))
                                : (laneExpert / config.numExpertPerRank);
      assert((laneExpert < 0) || ((lanePe < config.worldSize) && (lanePe >= 0)));
    }
    index_t srcTokId =
        reinterpret_cast<index_t*>(stagingPtr + globalTokenId * xferBytes + hiddenBytes +
                                   indexBytes + weightBytes + scaleBytes)[0];

    int destPe = __shfl(lanePe, expertId);
    int destNode = destPe / config.gpuPerNode;
    // HSA-RCA Signature 1 guard, mirroring the DispatchInterNodeRecv site: an
    // out-of-range destPe (the assert above is stripped under NDEBUG) is dropped
    // instead of writing OOB.
    bool peOutOfRange = (destPe < 0) || (destPe >= config.worldSize);
    bool shouldSkip =
        peOutOfRange || (destNode != myNode) || __any((laneId < expertId) && (destPe == lanePe));
    if (shouldSkip) {
      if (laneId == 0)
        args.interNodeDispDestTokIdMap[globalTokenId * config.numExpertPerToken + expertId] =
            NullFlatTokenIndex(config);
      continue;
    }

    localSent.Add(destPe, config.gpuPerNode);
    int destTokId = 0;
    if (laneId == 0) {
      destTokId = atomicAdd(args.reg(args.offDispTokOffset)->template GetAs<index_t*>(destPe), 1);
      assert(destTokId < config.MaxNumTokensToRecv() &&
             "Total recv token overflow: increase maxTotalRecvTokens");
      args.interNodeDispDestTokIdMap[globalTokenId * config.numExpertPerToken + expertId] =
          FlatTokenIndex(config, destPe, destTokId);
      args.reg(args.offDispTokIdToSrcTokId)->template GetAs<index_t*>(destPe)[destTokId] = srcTokId;
    }
    destTokId = __shfl(destTokId, 0);
    core::WarpCopy<uint8_t, 4>(
        args.reg(args.offDispatchOut)->template GetAs<uint8_t*>(destPe) + destTokId * hiddenBytes,
        stagingPtr + globalTokenId * xferBytes, hiddenBytes);
    core::WarpCopy<uint8_t, 4>(
        args.reg(args.offOutIndices)->template GetAs<uint8_t*>(destPe) + destTokId * indexBytes,
        stagingPtr + globalTokenId * xferBytes + hiddenBytes, indexBytes);
    core::WarpCopy<uint8_t, 4>(
        args.reg(args.offDispatchOutWeights)->template GetAs<uint8_t*>(destPe) +
            destTokId * weightBytes,
        stagingPtr + globalTokenId * xferBytes + hiddenBytes + indexBytes, weightBytes);
    if ((scaleBytes > 0)) {
      core::WarpCopy<uint8_t, 4>(
          args.reg(args.offOutScales)->template GetAs<uint8_t*>(destPe) + destTokId * scaleBytes,
          stagingPtr + globalTokenId * xferBytes + hiddenBytes + indexBytes + weightBytes,
          scaleBytes);
    }
  }
  localSent.Flush(args, npes, config.gpuPerNode);
}

// v2_ll receive, one token per warp: indices read once, one slot atomic per distinct local PE,
// the token loaded once and stored to each. Tokens ForwardTokenVec16 cannot hold take
// DispatchInterNodeLLRecv.
template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void DispatchInterNodeLLRecvTok(EpDispatchCombineArgs& args) {
  DEF_COMMON_VARS;
  using Forward = ForwardTokenVec16<kConfig, T>;
  constexpr size_t kH = Forward::kHidden, kI = Forward::kIndex, kW = Forward::kWeight,
                   kS = Forward::kScale;
  constexpr int kTopk = kConfig.numExpertPerToken;

  const int maxTok = config.MaxNumTokensToSendPerRank();
  int maxChunkNum = core::CeilDiv(maxTok, warpSize);
  uint64_t* chunkFlag = args.reg(args.offChunkFlag)->template GetAs<uint64_t*>();
  uint64_t* nodeRecvTokenNum = args.reg(args.offNodeRecvTokenNum)->template GetAs<uint64_t*>();
  uint8_t* stagingPtr = args.reg(args.offDispatchInp)->template GetAs<uint8_t*>();

  int cachedNode = -1;
  uint64_t cachedNodeFlag = 0;
  LocalSentCount localSent;

  const int stride = args.rdmaBlockNum * warpNum;
  for (int i = globalWarpId; i < maxTok * (nNodes - 1); i += stride) {
    int tokenId = i % maxTok;
    int nodeId = i / maxTok;
    int node = (myNode + 1 + nodeId) % nNodes;
    int k = tokenId / warpSize;
    int startTokenIdx = k * warpSize;

    // Most of the warps wait here.
    const uint64_t thisChunkTokenNum = PollLLChunk<4>(chunkFlag, nodeRecvTokenNum, maxChunkNum,
                                                      node, k, cachedNode, cachedNodeFlag);
    if (thisChunkTokenNum == 0) {
      i = LLNextNodeIndex(nodeId, maxTok, globalWarpId, stride);
      continue;
    }
    // One iteration a token: count the chunk at its first.
    if (laneId == 0 && tokenId == startTokenIdx) {
      ::mori::moe::EpStatsDispatchRecvChunk(EpInterNodeStats(args), npes,
                                            node * config.gpuPerNode + (myPe % config.gpuPerNode),
                                            thisChunkTokenNum);
    }
    if (tokenId >= startTokenIdx + static_cast<int>(thisChunkTokenNum)) continue;
    DispatchWaitPiece<kConfig>(chunkFlag, nNodes, maxChunkNum, node, k, tokenId - startTokenIdx,
                               thisChunkTokenNum, args.crossDeviceBarrierFlag);

    const int globalTokenId = SendBufSlotOffset(config, node, tokenId);
    const uint8_t* slot = stagingPtr + globalTokenId * xferBytes;
    Forward fwd;
    fwd.Load(slot);

    // Lane e < topk is expert e. A representative lane is the first expert of a local PE;
    // sentinel (-1) experts get a unique impossible PE, as in DispatchInterNodeLLRecv.
    int lanePe = -1;
    if (laneId < kTopk) {
      index_t laneExpert = reinterpret_cast<const index_t*>(slot + kH)[laneId];
      lanePe = (laneExpert < 0) ? (-1 - static_cast<int>(laneId))
                                : (laneExpert / config.numExpertPerRank);
    }
    const index_t srcTokId = reinterpret_cast<const index_t*>(slot + kH + kI + kW + kS)[0];
    bool isRep = (laneId < kTopk) && (lanePe >= 0) && (lanePe < config.worldSize) &&
                 (lanePe / config.gpuPerNode == myNode);
#pragma unroll
    for (int j = 0; j < kTopk; j++) {
      const int pj = __shfl(lanePe, j);
      if (j < laneId && pj == lanePe) isRep = false;
    }

    int destTokId = 0;
    if (isRep) {
      destTokId = atomicAdd(args.reg(args.offDispTokOffset)->template GetAs<index_t*>(lanePe), 1);
      assert(destTokId < config.MaxNumTokensToRecv() &&
             "Total recv token overflow: increase maxTotalRecvTokens");
      args.interNodeDispDestTokIdMap[globalTokenId * kTopk + laneId] =
          FlatTokenIndex(config, lanePe, destTokId);
      args.reg(args.offDispTokIdToSrcTokId)->template GetAs<index_t*>(lanePe)[destTokId] = srcTokId;
    } else if (laneId < kTopk) {
      args.interNodeDispDestTokIdMap[globalTokenId * kTopk + laneId] = NullFlatTokenIndex(config);
    }

    uint64_t reps = __ballot(isRep);
    while (reps) {
      const int j = __ffsll(static_cast<unsigned long long>(reps)) - 1;
      reps &= reps - 1;
      const int destPe = __shfl(lanePe, j);
      const int dt = __shfl(destTokId, j);
      localSent.Add(destPe, config.gpuPerNode);
      fwd.Store(args.reg(args.offDispatchOut)->template GetAs<uint8_t*>(destPe) + dt * kH,
                args.reg(args.offOutIndices)->template GetAs<uint8_t*>(destPe) + dt * kI,
                args.reg(args.offDispatchOutWeights)->template GetAs<uint8_t*>(destPe) + dt * kW,
                kS > 0 ? args.reg(args.offOutScales)->template GetAs<uint8_t*>(destPe) + dt * kS
                       : nullptr);
    }
  }
  localSent.Flush(args, npes, config.gpuPerNode);
}

// Wait until this wave's stores have completed (gfx9's vmcnt counts them; gfx12 has storecnt).
__device__ __forceinline__ void WaitStoresComplete() {
#if defined(MORI_GFX125X) || defined(__GFX12__)
  __asm__ volatile("s_wait_storecnt 0x0" ::: "memory");
#else
  __builtin_amdgcn_s_waitcnt(0);
#endif
}

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void DispatchSync(EpDispatchCombineArgs& args,
                                    const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;

  // Senders take slots with atomics on the destination's dispTokOffset, so once every local PE
  // is done a PE's own counter is its received total. A warp's slot atomics have returned and
  // its forwarded stores complete here, before its block's one arrival. Completed means visible
  // at the peer on an uncached window; on a cached one (CCO_UNCACHED_WINDOW=0, or a runtime that
  // ignores the uncached type) this relies on drained XGMI peer stores being visible.
  WaitStoresComplete();
  __syncthreads();
  if (warpId == 0) {
    int finishedBlock = 0;
    if (laneId == 0) finishedBlock = atomicAdd(args.dispatchGridBarrier, 1);
    finishedBlock = __shfl(finishedBlock, 0);
    if ((finishedBlock + 1) == blockNum) {
      const int nodePeOffset = myNode * config.gpuPerNode;
      index_t* doneFlags = args.reg(args.offRecvTokenNum)->template GetAs<index_t*>();
      if (laneId < config.gpuPerNode) {
        // Any value > 0 says done. With traffic statistics it is 1 + the tokens this rank sent
        // the peer over XGMI (its own and those forwarded for other nodes), 1 without.
        const int destPe = nodePeOffset + laneId;
        const uint64_t sent = ::mori::moe::EpStatsPendingTake(EpInterNodeStats(args), npes, destPe);
        ::mori::moe::EpStatsDispatchSent(EpInterNodeStats(args), npes, destPe, sent);
        __hip_atomic_store(args.reg(args.offRecvTokenNum)->template GetAs<index_t*>(destPe) + myPe,
                           static_cast<index_t>(1 + sent), __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
      }
      if (laneId == 0) {
        __hip_atomic_store(args.dispatchGridBarrier, 0u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
        ::mori::moe::EpStatsCall(EpInterNodeStats(args), npes, ::mori::moe::kEpStatsDispatch);
      }
      if (laneId < config.gpuPerNode) {
        index_t* done = doneFlags + nodePeOffset + laneId;
        const index_t told = EpInterNodeWaitGt(done, 0);
        ::mori::moe::EpStatsDispatchRecv(EpInterNodeStats(args), npes, nodePeOffset + laneId,
                                         static_cast<uint64_t>(told - 1));
        __hip_atomic_store(done, index_t{0}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      }
      // Read after every local PE said it is done (the wave reconverges past the waits).
      if (laneId == 0) {
        index_t* slots = args.reg(args.offDispTokOffset)->template GetAs<index_t*>();
        args.totalRecvTokenNum[0] =
            __hip_atomic_load(slots, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(slots, index_t{0}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        atomicAdd(args.crossDeviceBarrierFlag, 1);
      }
    }
  }

  // Drain every QP any kernel of this op may send on (a combine may have used more
  // than this dispatch), capped by the allocation; one (remote node, QP) per warp.
  // Skip the local node: under RAIL its endpoint is null and flush() would fault.
  const int drainQps = min(EpInterNodeOpQps<kConfig>(), comm.ibgda.numQpPerPe);
  for (int pair = globalWarpId; pair < (nNodes - 1) * drainQps; pair += globalWarpNum) {
    int node = (myNode + 1 + pair / drainQps) % nNodes;
    int proxyPe = node * config.gpuPerNode + (myPe % config.gpuPerNode);
    EpInterNodeQuiet(comm, proxyPe, pair % drainQps);
  }
}

}  // namespace internode

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpDispatchInterNodeV2_body(EpDispatchCombineArgs args,
                                           const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;
  // A dispatch is timed in its last launch.
  ::mori::moe::EpStatsSpan statsSpan(EpInterNodeStats(args), npes, ::mori::moe::kEpStatsDispatch,
                                     thdId, blockId, warpSize, blockNum);
  if (blockId < args.rdmaBlockNum) {
    internode::DispatchInterNodeSend<kConfig, T>(args, comm);
    internode::DispatchInterNodeRecv<kConfig, T>(args);
  } else {
    internode::DispatchIntraNode<kConfig, T>(args);
  }
  internode::DispatchSync<kConfig, T>(args, comm);
}

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpDispatchCopyToStaging_body(EpDispatchCombineArgs args) {
  DEF_COMMON_VARS;
  if (globalThdId == 0) {
    ::mori::moe::EpStatsSeqBegin(EpInterNodeStats(args), npes, ::mori::moe::kEpStatsDispatch);
  }

  if (args.curRankNumToken == 0) return;

  // A warp per token, every part's loads in one round: the part-by-part copy below waits on
  // each load before the next. Needs 16 B-aligned inputs.
  using Stage = ForwardTokenVec16<kConfig, T>;
  const uintptr_t inputBits = reinterpret_cast<uintptr_t>(args.inpTokenBuf) |
                              reinterpret_cast<uintptr_t>(args.tokenIndices) |
                              reinterpret_cast<uintptr_t>(args.weightsBuf) |
                              reinterpret_cast<uintptr_t>(args.scalesBuf);
  if (Stage::kUsable && (inputBits % 16) == 0) {
    uint8_t* stagingPtr = args.reg(args.offDispatchStaging)->template GetAs<uint8_t*>();
    const bool hasScales = args.scalesBuf && (scaleBytes > 0);
    for (int tokenId = globalWarpId; tokenId < args.curRankNumToken; tokenId += globalWarpNum) {
      Stage tok;
      tok.LoadParts(static_cast<const uint8_t*>(args.inpTokenBuf) + tokenId * hiddenBytes,
                    reinterpret_cast<const uint8_t*>(args.tokenIndices) + tokenId * indexBytes,
                    args.weightsBuf
                        ? reinterpret_cast<const uint8_t*>(args.weightsBuf) + tokenId * weightBytes
                        : nullptr,
                    hasScales ? args.scalesBuf + tokenId * scaleBytes : nullptr);
      uint8_t* dst = stagingPtr + tokenId * xferBytes;
      tok.StoreContig(dst, args.weightsBuf != nullptr, hasScales);
      if (laneId == 0)
        reinterpret_cast<index_t*>(dst + hiddenBytes + indexBytes + weightBytes + scaleBytes)[0] =
            static_cast<index_t>(FlatTokenIndex(config, myPe, tokenId));
    }
    return;
  }

  MultiWarpIter mwIter(globalWarpNum, args.curRankNumToken, hiddenDim);

  // First copy to staging buffer
  for (int i = globalWarpId; i < (args.curRankNumToken * mwIter.warpsPerItem); i += globalWarpNum) {
    int tokenId, inTokenPartId;
    size_t hiddenDimOffset, hiddenDimSize;
    mwIter.Decode(i, tokenId, inTokenPartId, hiddenDimOffset, hiddenDimSize);

    uint8_t* stagingPtr = args.reg(args.offDispatchStaging)->template GetAs<uint8_t*>();
    size_t stagingTokOffset = tokenId * xferBytes;
    core::WarpCopy<uint8_t, 4>(stagingPtr + stagingTokOffset + hiddenDimOffset * sizeof(T),
                               static_cast<const uint8_t*>(args.inpTokenBuf) +
                                   tokenId * hiddenBytes + hiddenDimOffset * sizeof(T),
                               hiddenDimSize * sizeof(T));
    if (inTokenPartId != 0) continue;
    core::WarpCopy<uint8_t, 4>(stagingPtr + stagingTokOffset + hiddenBytes,
                               reinterpret_cast<uint8_t*>(args.tokenIndices) + tokenId * indexBytes,
                               indexBytes);
    // weightsBuf is null when the caller dispatches without weights; the slot's
    // weight bytes are then only forwarded, never accumulated -- every reader of
    // the weights regions is itself weightsBuf-guarded.
    if (args.weightsBuf)
      core::WarpCopy<uint8_t, 4>(
          stagingPtr + stagingTokOffset + hiddenBytes + indexBytes,
          reinterpret_cast<uint8_t*>(args.weightsBuf) + tokenId * weightBytes, weightBytes);
    if (args.scalesBuf && (scaleBytes > 0))
      core::WarpCopy<uint8_t, 4>(
          stagingPtr + stagingTokOffset + hiddenBytes + indexBytes + weightBytes,
          reinterpret_cast<uint8_t*>(args.scalesBuf) + tokenId * scaleBytes, scaleBytes);
    if (laneId == 0)
      reinterpret_cast<index_t*>(stagingPtr + stagingTokOffset + hiddenBytes + indexBytes +
                                 weightBytes + scaleBytes)[0] =
          static_cast<index_t>(FlatTokenIndex(config, myPe, tokenId));
  }
}

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpDispatchInterNodeV2LL_body(EpDispatchCombineArgs args,
                                             const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;
  ::mori::moe::EpStatsSpan statsSpan(EpInterNodeStats(args), npes, ::mori::moe::kEpStatsDispatch,
                                     thdId, blockId, warpSize, blockNum);
  if (blockId < args.rdmaBlockNum) {
    internode::DispatchInterNodeLLSend<kConfig, T>(args, comm);
    if constexpr (ForwardTokenVec16<kConfig, T>::kUsable) {
      internode::DispatchInterNodeLLRecvTok<kConfig, T>(args);
    } else {
      internode::DispatchInterNodeLLRecv<kConfig, T>(args);
    }
  } else {
    // Atomic-free only: with RDMA atomics the intra-node blocks start at once.
    if constexpr (kConfig.noRdmaAtomics) internode::WaitLLPostsIssued<kConfig, T>(args);
    internode::DispatchIntraNode<kConfig, T>(args);
  }
  internode::DispatchSync<kConfig, T>(args, comm);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                   EpCombineInterNodeV2                                   */
/* ---------------------------------------------------------------------------------------------- */
namespace internode {

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void CombineSync(EpDispatchCombineArgs& args) {
  DEF_COMMON_VARS;

  index_t totalRecvTokenNum = args.totalRecvTokenNum[0];
  int tokenPerBlock = core::CeilDiv(totalRecvTokenNum, blockNum);
  int startTokenIdx = blockId * tokenPerBlock;
  int endTokenIdx = std::min(startTokenIdx + tokenPerBlock, totalRecvTokenNum);
  T* combineInp = args.reg(args.offCombineInp)->template GetAs<T*>();
  // A caller that wrote into combine_in_view() already put the rows here.
  if (args.inpTokenBuf != combineInp) {
    for (int tokenId = startTokenIdx + warpId; tokenId < endTokenIdx; tokenId += warpNum) {
      core::WarpCopy(combineInp + tokenId * hiddenDim,
                     static_cast<const T*>(args.inpTokenBuf) + tokenId * hiddenDim, hiddenDim);
    }
  }
  if (args.weightsBuf) {
    for (int tokenId = startTokenIdx + warpId; tokenId < endTokenIdx; tokenId += warpNum) {
      core::WarpCopy(args.reg(args.offInpWeights)->template GetAs<float*>() +
                         tokenId * config.numExpertPerToken,
                     args.weightsBuf + tokenId * config.numExpertPerToken,
                     config.numExpertPerToken);
    }
  }
}

// The combine's intra-node barrier, at the start of the combine pass: block 0 tells each
// same-node PE that this PE's combine input is in place, and every block waits until each of them
// has said the same, before it reads their inputs.
template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void CombineIntraNodeBarrier(EpDispatchCombineArgs& args) {
  DEF_COMMON_VARS;
  if (warpId == 0) {
    uint64_t barrierFlag = 0;
    if (laneId == 0) barrierFlag = core::AtomicLoadRelaxed(args.crossDeviceBarrierFlag);
    barrierFlag = __shfl(barrierFlag, 0);
    uint64_t* localBarrierPtr = args.reg(args.offCrossDeviceBarrier)->template GetAs<uint64_t*>();
    if (laneId < config.gpuPerNode) {
      const int destPe = myNode * config.gpuPerNode + laneId;
      if (blockId == 0) {
        core::AtomicStoreRelaxedSystem(
            args.reg(args.offCrossDeviceBarrier)->template GetAs<uint64_t*>(destPe) + args.rank,
            barrierFlag);
      }
      while (core::AtomicLoadRelaxedSystem(localBarrierPtr + destPe) != barrierFlag) {
      }
    }
  }
  __syncthreads();
}

// The value a combine adds on QP qpId; see kCombineBarrierMarkerTotal.
__device__ __forceinline__ constexpr uint64_t CombineBarrierMarker(int qpId, int activeQps) {
  return qpId == 0 ? uint64_t(kCombineBarrierMarkerTotal - (activeQps - 1)) : uint64_t{1};
}

// Atomic-free combine barrier. Writes cannot accumulate, so each (sender, qp) gets its own slot,
// after the worldSize per-rank slots the intra-node barrier and the atomic path use. Every rank
// marks every QP of the op (EpInterNodeOpQps), so peers whose buckets picked different active
// counts still agree on which slots to wait for.
template <EpInterNodeKernelCfg kConfig>
__device__ __forceinline__ constexpr size_t CombineBarrierQpSlot(int senderPe, int qpId) {
  return kConfig.worldSize + static_cast<size_t>(senderPe) * EpInterNodeOpQps<kConfig>() + qpId;
}

// Ends a relay pass, on every RDMA warp: the combine's cross-node barrier. The last warp to
// arrive runs clearLast (the pass's own flag cleanup), resets the node token counts and moves
// the epoch; then one warp per (remote node, QP) posts that QP's mark and waits for the peer's,
// so the posts go out in parallel.
template <EpInterNodeKernelCfg kConfig, typename T, typename ClearLast>
inline __device__ void CombineInterNodeBarrier(EpDispatchCombineArgs& args,
                                               const ::mori::cco::ccoDevComm& comm,
                                               ClearLast clearLast) {
  DEF_COMMON_VARS;
  // This warp's flag resets reach memory before its arrival counts: the barrier lets peers write
  // the next round's flags, which a late reset would erase.
  __threadfence_system();
  int finishedWarp = 0;
  uint64_t barrierFlag = 0;
  if (laneId == 0) {
    finishedWarp = atomicAdd(&args.interNodeBlocksBarrier[0], 1);
    barrierFlag = core::AtomicLoadRelaxed(args.crossDeviceBarrierFlag);
  }
  finishedWarp = __shfl(finishedWarp, 0);
  barrierFlag = __shfl(barrierFlag, 0);
  // Each dispatch bumps the flag, so it also numbers this combine's local release.
  const uint32_t epoch = static_cast<uint32_t>(barrierFlag);

  if ((finishedWarp + 1) == (args.rdmaBlockNum * warpNum)) {
    clearLast();
    if (laneId < nNodes) {
      core::AtomicStoreSeqCstSystem(
          args.reg(args.offNodeRecvTokenNum)->template GetAs<uint64_t*>() + laneId, uint64_t{0});
    }
    if (laneId == 0) {
      args.interNodeBlocksBarrier[0] = 0;
      __threadfence_system();  // the resets above, before any barrier post
      __hip_atomic_store(&args.interNodeBlocksBarrier[1], epoch, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
    }
  }

  constexpr int kQps = kConfig.noRdmaAtomics ? EpInterNodeOpQps<kConfig>() : kConfig.numQpPerPe;
  const int pairs = (nNodes - 1) * kQps;
  const int stride = args.rdmaBlockNum * warpNum;
  if (laneId != 0 || globalWarpId >= pairs) return;
  auto proxyPeOf = [&](int p) {
    return ((myNode + 1 + p / kQps) % nNodes) * config.gpuPerNode + (myPe % config.gpuPerNode);
  };
  while (__hip_atomic_load(&args.interNodeBlocksBarrier[1], __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT) != epoch) {
  }
  // Every pair this warp owns is posted before any is waited on: a peer's mark can sit behind
  // its own wait on a third node, so post-then-wait per pair deadlocks around the ring.
  for (int p = globalWarpId; p < pairs; p += stride) {
    if constexpr (kConfig.noRdmaAtomics) {
      EpInterNodeWriteValue(comm, args.reg(args.offCrossDeviceBarrier),
                            CombineBarrierQpSlot<kConfig>(args.rank, p % kQps) * sizeof(uint64_t),
                            barrierFlag, proxyPeOf(p), p % kQps);
    } else {
      EpInterNodeAtomicAdd(comm, args.reg(args.offCrossDeviceBarrier), args.rank * sizeof(uint64_t),
                           CombineBarrierMarker(p % kQps, kQps), proxyPeOf(p), p % kQps);
    }
  }
  uint64_t* localBarrierPtr = args.reg(args.offCrossDeviceBarrier)->template GetAs<uint64_t*>();
  for (int p = globalWarpId; p < pairs; p += stride) {
    if constexpr (kConfig.noRdmaAtomics) {
      // A peer cannot write round r+1 before this rank leaves round r, so each slot is exactly
      // barrierFlag; == turns a desync into a hang instead of an early, silent pass.
      while (core::AtomicLoadRelaxedSystem(localBarrierPtr +
                                           CombineBarrierQpSlot<kConfig>(proxyPeOf(p), p % kQps)) !=
             barrierFlag) {
      }
    } else if (p % kQps == 0) {
      // One wait per peer, for the sum of every QP's marker.
      while (core::AtomicLoadRelaxedSystem(localBarrierPtr + proxyPeOf(p)) !=
             (barrierFlag * kCombineBarrierMarkerTotal)) {
      }
    }
  }
}

// A combine relay publishes its staging stores to the poster, whose RDMA read must see them. In an
// uncached cco window they bypass L2, so completing them is enough; otherwise each producer
// writes back its own XCD's L2, which the poster's cannot do for it.
template <EpInterNodeKernelCfg kConfig>
__device__ __forceinline__ void PublishStaging() {
#if defined(__gfx942__) || defined(__gfx950__)
  if constexpr (kConfig.windowUncached) {
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
    return;
  }
#endif
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
}

namespace combine_impl {

// The LL gather uses 16-byte loads per lane. Gathering a token from its experts
// can be limited by xGMI peer-read latency: for a topk with its own WarpAccum
// case (1, 2, 4, 6, 8, 10), core::WarpAccum issues AccumNum loads before
// accumulating, and wider loads put more bytes in flight. Other topk (e.g. 9,
// 16) go through WarpAccumDynamic, which loads 16-byte vectors one source at a
// time, in the intra-node gather; the relays use CombineGatherRelay below for
// every topk, unless a v2 bucket picks the 4-byte load-first gather
// (CombineGatherNormal).
//
// Alignment and slice sizing matter here:
//   - Both ends must be 16B-aligned. A combine staging slot interleaves the
//     hidden payload with the per-token weights, so its stride is only aligned
//     for some topk/dtype combinations; CombineVecAligned() decides per launch
//     and the caller falls back to the 4B path when it cannot.
//   - A partial vector step is handled by a per-lane scalar tail. LL slices are
//     rounded to CombineVecStep() to avoid short scalar-only gathers. This is a
//     performance choice; a tail does not make the gather incorrect.
// CombineVecStep() controls how work is divided between warps for each token.
// CombineGather() chooses the vector width from the alignment check.
constexpr size_t kCombineVecBytes = 16;

// How many vector rounds (warpSize * kCombineVecBytes each) of a token's hidden
// dimension go into one warp's slice, through CombineVecStep(). This only sets
// how the LL passes split a token across warps: the gathers still advance one
// round per inner iteration, so a slice of 2 rounds means two iterations per warp.
// 2 measures faster than 1 at every token count tried.
constexpr int kCombineStepsPerWarpSlice = 2;
// A v2_ll relay chunk goes out in pieces of at least this many tokens, one per QP; a chunk's
// last piece may be shorter.
constexpr int kCombinePieceMinTokens = 8;

inline __device__ bool CombineVecAligned(size_t tokHiddenBytes, size_t tokCombXferBytes) {
  return ((tokHiddenBytes % kCombineVecBytes) == 0) && ((tokCombXferBytes % kCombineVecBytes) == 0);
}

template <typename TokT>
inline __device__ size_t CombineVecStep(int warpSizeRt) {
  return static_cast<size_t>(kCombineStepsPerWarpSlice) * warpSizeRt *
         (kCombineVecBytes / sizeof(TokT));
}

template <typename TokT>
inline __device__ void CombineGather(TokT* dest, TokT** srcPtrs, int accumNum, size_t nelems,
                                     bool vecAligned) {
  if (vecAligned) {
    core::WarpAccum<TokT, kCombineVecBytes>(dest, srcPtrs, nullptr, accumNum, nelems);
  } else {
    core::WarpAccum<TokT, 4>(dest, srcPtrs, nullptr, accumNum, nelems);
  }
}

// The relays' gather: the sources go to the front of srcPtrs and are read kRelayLoadBatch at a
// time, a batch's loads all in flight before any is accumulated. WarpAccum's 16 B path for topk
// without its own case reads one source at a time. The intra-node gather keeps WarpAccum: batched,
// its peer reads compete with the relay's, which are on the critical path.
constexpr int kRelayLoadBatch = 4;

template <typename TokT>
inline __device__ void CombineGatherRelay(TokT* dest, TokT** srcPtrs, int accumNum, size_t nelems,
                                          bool vecAligned) {
  constexpr int kElems = static_cast<int>(kCombineVecBytes / sizeof(TokT));
  if constexpr (sizeof(TokT) != 2 && sizeof(TokT) != 4) {
    CombineGather<TokT>(dest, srcPtrs, accumNum, nelems, vecAligned);
  } else {
    if (!vecAligned || (nelems % kElems) != 0) {
      CombineGather<TokT>(dest, srcPtrs, accumNum, nelems, vecAligned);
      return;
    }
    const int laneId = threadIdx.x & (warpSize - 1);
    TokT* src = (laneId < accumNum) ? srcPtrs[laneId] : nullptr;
    const uint64_t set = __ballot(src != nullptr);
    const int count = __popcll(set);
    if (src != nullptr) srcPtrs[__popcll(set & ((uint64_t{1} << laneId) - 1))] = src;
    using Vec = unsigned int __attribute__((ext_vector_type(4)));
    const int vecs = static_cast<int>(nelems / kElems);
    for (int v = laneId; v < vecs; v += warpSize) {
      float acc[kElems];
#pragma unroll
      for (int j = 0; j < kElems; j++) acc[j] = 0.0f;
      for (int first = 0; first < count; first += kRelayLoadBatch) {
        Vec regs[kRelayLoadBatch];
#pragma unroll
        for (int u = 0; u < kRelayLoadBatch; u++)
          if (first + u < count) regs[u] = reinterpret_cast<const Vec*>(srcPtrs[first + u])[v];
#pragma unroll
        for (int u = 0; u < kRelayLoadBatch; u++) {
          if (first + u >= count) continue;
          const TokT* elems = reinterpret_cast<const TokT*>(&regs[u]);
#pragma unroll
          for (int j = 0; j < kElems; j++) acc[j] += float(elems[j]);
        }
      }
      Vec out;
      TokT* outElems = reinterpret_cast<TokT*>(&out);
#pragma unroll
      for (int j = 0; j < kElems; j++) outElems[j] = TokT(acc[j]);
      reinterpret_cast<Vec*>(dest)[v] = out;
    }
  }
}

// Ordinary gather: load-first or plain, fixed at compile time per token bucket
// by the tuning table's combine_load_first. The LL gather uses its separate path.
template <EpInterNodeKernelCfg kConfig, typename TokT>
__forceinline__ __device__ void CombineGatherNormal(TokT* dest, TokT** srcPtrs, int accumNum,
                                                    size_t nelems) {
  if constexpr (kConfig.combineLoadFirst) {
    core::WarpAccumLF<TokT, 4, 2>(dest, srcPtrs, nullptr, accumNum, nelems);
  } else {
    core::WarpAccum<TokT, 4>(dest, srcPtrs, nullptr, accumNum, nelems);
  }
}

template <EpInterNodeKernelCfg kConfig, typename TokT, typename T>
__forceinline__ __device__ void CombineIntraNodeTyped(EpDispatchCombineArgs& args,
                                                      size_t tokHiddenBytes,
                                                      size_t tokCombXferBytes) {
  DEF_COMMON_VARS;

  int blockOffset = args.rdmaBlockNum;
  int xgmiBlockNum = blockNum - args.rdmaBlockNum;

  extern __shared__ char sharedMem[];
  TokT** srcPtrs = reinterpret_cast<TokT**>(sharedMem) + warpId * config.numExpertPerToken;
  float** srcWeightsPtr = reinterpret_cast<float**>(sharedMem) +
                          warpNum * config.numExpertPerToken + warpId * config.numExpertPerToken;
  uint8_t* stagingPtr = args.reg(args.offStaging)->template GetAs<uint8_t*>() +
                        SendBufSlotOffset(config, nNodes + myNode, 0) * tokCombXferBytes;

  int tokenPerBlock = (args.curRankNumToken + xgmiBlockNum - 1) / xgmiBlockNum;
  int startTokenIdx = (blockId - blockOffset) * tokenPerBlock;
  int endTokenIdx = std::min(startTokenIdx + tokenPerBlock, args.curRankNumToken);

  for (int tokenId = startTokenIdx + warpId; tokenId < endTokenIdx; tokenId += warpNum) {
    if (laneId < config.numExpertPerToken) {
      srcPtrs[laneId] = nullptr;
      srcWeightsPtr[laneId] = nullptr;
      index_t destTokId = args.dispDestTokIdMap[tokenId * config.numExpertPerToken + laneId];
      index_t destPe = PeFromFlatTokenIndex(config, destTokId);
      index_t destNode = destPe / config.gpuPerNode;
      if (destNode == myNode) {
        index_t destLocalTokId = LocalTokIdFromFlatTokenIndex(config, destTokId);
        srcPtrs[laneId] = args.reg(args.offCombineInp)->template GetAs<TokT*>(destPe) +
                          destLocalTokId * hiddenDim;
        srcWeightsPtr[laneId] = args.reg(args.offInpWeights)->template GetAs<float*>(destPe) +
                                destLocalTokId * config.numExpertPerToken;
      }
    }
    CombineGatherNormal<kConfig, TokT>(
        reinterpret_cast<TokT*>(stagingPtr + tokenId * tokCombXferBytes), srcPtrs,
        config.numExpertPerToken, hiddenDim);
    if (args.weightsBuf) {
      core::WarpAccum<float, 4>(
          reinterpret_cast<float*>(stagingPtr + tokenId * tokCombXferBytes + tokHiddenBytes),
          srcWeightsPtr, nullptr, config.numExpertPerToken, config.numExpertPerToken);
    }
  }
}

template <EpInterNodeKernelCfg kConfig, typename TokT, typename T>
__forceinline__ __device__ void CombineIntraNodeLLTyped(EpDispatchCombineArgs& args,
                                                        size_t tokHiddenBytes,
                                                        size_t tokCombXferBytes) {
  DEF_COMMON_VARS;

  // Distribute tokens evenly to all blocks
  int blockOffset = args.rdmaBlockNum;
  int xgmiBlockNum = blockNum - args.rdmaBlockNum;
  int xgmiWarpNum = xgmiBlockNum * warpNum;

  extern __shared__ char sharedMem[];
  TokT** srcPtrs = reinterpret_cast<TokT**>(sharedMem) + warpId * config.numExpertPerToken;
  float** srcWeightsPtr = reinterpret_cast<float**>(sharedMem) +
                          warpNum * config.numExpertPerToken + warpId * config.numExpertPerToken;
  uint8_t* stagingPtr = args.reg(args.offStaging)->template GetAs<uint8_t*>() +
                        SendBufSlotOffset(config, nNodes + myNode, 0) * tokCombXferBytes;

  // Slices are snapped to a whole vector step so the gather below stays on
  // WarpAccum's vector path instead of its scalar tail.
  MultiWarpIter mwIter(xgmiWarpNum, args.curRankNumToken, hiddenDim,
                       CombineVecStep<TokT>(warpSize));
  const bool vecAligned = CombineVecAligned(tokHiddenBytes, tokCombXferBytes);

  for (int i = globalWarpId - blockOffset * warpNum;
       i < (args.curRankNumToken * mwIter.warpsPerItem); i += xgmiWarpNum) {
    int tokenId, inTokenPartId;
    size_t hiddenDimOffset, hiddenDimSize;
    mwIter.Decode(i, tokenId, inTokenPartId, hiddenDimOffset, hiddenDimSize);

    if (laneId < config.numExpertPerToken) {
      srcPtrs[laneId] = nullptr;
      srcWeightsPtr[laneId] = nullptr;
      index_t destTokId = args.dispDestTokIdMap[tokenId * config.numExpertPerToken + laneId];
      index_t destPe = PeFromFlatTokenIndex(config, destTokId);
      index_t destNode = destPe / config.gpuPerNode;
      if (destNode == myNode) {
        index_t destLocalTokId = LocalTokIdFromFlatTokenIndex(config, destTokId);
        srcPtrs[laneId] = args.reg(args.offCombineInp)->template GetAs<TokT*>(destPe) +
                          destLocalTokId * hiddenDim + hiddenDimOffset;
        srcWeightsPtr[laneId] = args.reg(args.offInpWeights)->template GetAs<float*>(destPe) +
                                destLocalTokId * config.numExpertPerToken;
      }
    }
    CombineGather<TokT>(
        reinterpret_cast<TokT*>(stagingPtr + tokenId * tokCombXferBytes) + hiddenDimOffset, srcPtrs,
        config.numExpertPerToken, hiddenDimSize, vecAligned);
    if (args.weightsBuf && (inTokenPartId == mwIter.warpsPerItem - 1)) {
      core::WarpAccum<float, 4>(
          reinterpret_cast<float*>(stagingPtr + tokenId * tokCombXferBytes + tokHiddenBytes),
          srcWeightsPtr, nullptr, config.numExpertPerToken, config.numExpertPerToken);
    }
  }
}

template <EpInterNodeKernelCfg kConfig, typename TokT, typename T>
__forceinline__ __device__ void CombineInterNodeTyped(EpDispatchCombineArgs& args,
                                                      size_t tokHiddenBytes,
                                                      size_t tokCombXferBytes,
                                                      const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;

  constexpr int numRecvBlock = 8;
  int maxChunkNum = core::CeilDiv(config.MaxNumTokensToSendPerRank(), warpSize);

  uint64_t* chunkFlag = args.reg(args.offChunkFlag)->template GetAs<uint64_t*>();
  uint64_t* nodeRecvTokenNum = args.reg(args.offNodeRecvTokenNum)->template GetAs<uint64_t*>();

  extern __shared__ char sharedMem[];
  TokT** srcPtrs = reinterpret_cast<TokT**>(sharedMem) + warpId * config.numExpertPerToken;
  float** srcWeightsPtr = reinterpret_cast<float**>(sharedMem) +
                          warpNum * config.numExpertPerToken + warpId * config.numExpertPerToken;
  uint8_t* stagingPtr = args.reg(args.offStaging)->template GetAs<uint8_t*>();

  int totalBids = 0;
  for (int bid = blockId; bid < numRecvBlock * maxChunkNum * (nNodes - 1);
       bid += args.rdmaBlockNum) {
    totalBids++;
  }

  int processedCount = 0;
  int batchStart = 0;
  while (processedCount < totalBids) {
    uint32_t processedMask = 0;
    int currentBatchSize = std::min(totalBids - processedCount, 32);

    while (processedMask !=
           ((currentBatchSize == 32) ? 0xFFFFFFFF : ((1u << currentBatchSize) - 1))) {
      int bidIdx = 0;
      for (int bid = blockId; bid < numRecvBlock * maxChunkNum * (nNodes - 1);
           bid += args.rdmaBlockNum) {
        if (bidIdx < batchStart) {
          bidIdx++;
          continue;
        }
        if (bidIdx >= batchStart + currentBatchSize) break;

        int relativeIdx = bidIdx - batchStart;
        if (!((processedMask >> relativeIdx) & 1)) {
          int k = bid / (numRecvBlock * (nNodes - 1));
          int i = (bid / numRecvBlock) % (nNodes - 1);
          int node = (myNode + 1 + i) % nNodes;

          uint64_t thisChunkTokenNum = 0;
          int startTokenIdx = k * warpSize;

          if (laneId == 0) {
            thisChunkTokenNum = chunkFlag[node * maxChunkNum + k];
            if (thisChunkTokenNum == 0) {
              uint64_t nodeFlag = core::AtomicLoadRelaxedSystem(&nodeRecvTokenNum[node]);
              if ((nodeFlag > 0) && (startTokenIdx >= (nodeFlag - 1))) {
                thisChunkTokenNum = 1;
              }
            }
          }
          thisChunkTokenNum = __shfl(thisChunkTokenNum, 0);

          if (thisChunkTokenNum > 0) {
            thisChunkTokenNum -= 1;
            int endTokenIdx = startTokenIdx + thisChunkTokenNum;

            for (int j = startTokenIdx + (bid % numRecvBlock) * warpNum + warpId; j < endTokenIdx;
                 j += numRecvBlock * warpNum) {
              int tokIdx = SendBufSlotOffset(config, node, j);

              if (laneId < config.numExpertPerToken) {
                srcPtrs[laneId] = nullptr;
                srcWeightsPtr[laneId] = nullptr;
                index_t destTokId =
                    args.interNodeDispDestTokIdMap[tokIdx * config.numExpertPerToken + laneId];
                index_t destPe = PeFromFlatTokenIndex(config, destTokId);
                index_t destNode = destPe / config.gpuPerNode;
                if (destNode == myNode) {
                  index_t destLocalTokId = LocalTokIdFromFlatTokenIndex(config, destTokId);
                  srcPtrs[laneId] = args.reg(args.offCombineInp)->template GetAs<TokT*>(destPe) +
                                    destLocalTokId * hiddenDim;
                  srcWeightsPtr[laneId] =
                      args.reg(args.offInpWeights)->template GetAs<float*>(destPe) +
                      destLocalTokId * config.numExpertPerToken;
                }
                args.interNodeDispDestTokIdMap[tokIdx * config.numExpertPerToken + laneId] = 0;
              }

              // The batched gather unless the bucket asks for the 4-byte load-first one.
              if constexpr (kConfig.combineLoadFirst) {
                CombineGatherNormal<kConfig, TokT>(
                    reinterpret_cast<TokT*>(stagingPtr + tokIdx * tokCombXferBytes), srcPtrs,
                    config.numExpertPerToken, hiddenDim);
              } else {
                CombineGatherRelay<TokT>(
                    reinterpret_cast<TokT*>(stagingPtr + tokIdx * tokCombXferBytes), srcPtrs,
                    config.numExpertPerToken, hiddenDim,
                    CombineVecAligned(tokHiddenBytes, tokCombXferBytes));
              }

              if (args.weightsBuf) {
                core::WarpAccum<float, 4>(
                    reinterpret_cast<float*>(stagingPtr + tokIdx * tokCombXferBytes +
                                             tokHiddenBytes),
                    srcWeightsPtr, nullptr, config.numExpertPerToken, config.numExpertPerToken);
              }
            }

            // Join the lanes, then publish their staging stores to the poster.
            ::mori::cco::ccoCoopWarp{}.sync();
            PublishStaging<kConfig>();
            index_t finished = 0;
            if (laneId == 0)
              finished = atomicAdd(&args.interNodeChunkFlagCombine[node * maxChunkNum + k], 1);
            finished = __shfl(finished, 0);
            if ((finished + 1) >= (numRecvBlock * warpNum)) {
              if (laneId == 0) {
                // Acquire all producers through the completion-counter RMW chain.
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                core::AtomicStoreSeqCstSystem(
                    args.reg(args.offChunkFlag)->template GetAs<uint64_t*>() + node * maxChunkNum +
                        k,
                    uint64_t{0});
                core::AtomicStoreRelaxedSystem(
                    args.interNodeChunkFlagCombine + node * maxChunkNum + k, index_t{0});
              }
              int proxyPe = node * config.gpuPerNode + (myPe % config.gpuPerNode);
              int qpId = k % config.numQpPerPe;
              EpInterNodePut(
                  comm, args.reg(args.offStaging),
                  SendBufSlotOffset(config, myNode + nNodes, startTokenIdx) * tokCombXferBytes,
                  args.reg(args.offStaging),
                  SendBufSlotOffset(config, node, startTokenIdx) * tokCombXferBytes,
                  thisChunkTokenNum * tokCombXferBytes, proxyPe, qpId);
            }
          }
          processedMask |= (1u << relativeIdx);
        }
        bidIdx++;
      }
    }
    processedCount += currentBatchSize;
    batchStart += currentBatchSize;
  }

  // The chunk flags were cleared above. Neither dispatch nor this combine reads the node count
  // when every slot is flagged; consume it before it is cleared, or a late arrival leaks into the
  // next round.
  CombineInterNodeBarrier<kConfig, T>(args, comm, [&] {
    if ((laneId < nNodes) && (laneId != myNode)) {
      while (core::AtomicLoadRelaxedSystem(nodeRecvTokenNum + laneId) == 0) {
      }
    }
  });
}

template <EpInterNodeKernelCfg kConfig, typename TokT, typename T>
__forceinline__ __device__ void CombineInterNodeLLTyped(EpDispatchCombineArgs& args,
                                                        size_t tokHiddenBytes,
                                                        size_t tokCombXferBytes,
                                                        const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;

  constexpr int numRecvBlock = 8;
  int maxChunkNum = core::CeilDiv(config.MaxNumTokensToSendPerRank(), warpSize);

  uint64_t* chunkFlag = args.reg(args.offChunkFlag)->template GetAs<uint64_t*>();
  uint64_t* nodeRecvTokenNum = args.reg(args.offNodeRecvTokenNum)->template GetAs<uint64_t*>();

  extern __shared__ char sharedMem[];
  TokT** srcPtrs = reinterpret_cast<TokT**>(sharedMem) + warpId * config.numExpertPerToken;
  float** srcWeightsPtr = reinterpret_cast<float**>(sharedMem) +
                          warpNum * config.numExpertPerToken + warpId * config.numExpertPerToken;
  uint8_t* stagingPtr = args.reg(args.offStaging)->template GetAs<uint8_t*>();

  int rdmaWarpNum = args.rdmaBlockNum * warpNum;
  for (int n = 0; n < (nNodes - 1); n++) {
    int node = (myNode + n + 1) % nNodes;
    // Full chunk flags can arrive before the final node count. Zero means
    // unpublished, whereas one is the completed empty-node sentinel.
    uint64_t nodeCount = 0;
    if (laneId == 0) {
      do {
        nodeCount = core::AtomicLoadRelaxedSystem(&nodeRecvTokenNum[node]);
      } while (nodeCount == 0);
    }
    nodeCount = __shfl(nodeCount, 0) - 1;
    if (nodeCount == 0) continue;

    // Parts of CombineVecStep() elements, so only a token's last part can be short and none
    // falls to the gather's scalar tail: bf16 hidden 3584 splits 1024/1024/1024/512.
    const size_t vecStep = CombineVecStep<TokT>(warpSize);
    const int warpsPerToken = static_cast<int>(core::CeilDiv(hiddenDim, vecStep));
    const size_t hiddenDimPerWarp = vecStep;
    const bool vecAligned = CombineVecAligned(tokHiddenBytes, tokCombXferBytes);

    // Each node's items start on a different warp, so a small batch's nodes are gathered by
    // different warps at once rather than by the same warps one node after another.
    const int first = (globalWarpId + n * (rdmaWarpNum - rdmaWarpNum / (nNodes - 1))) % rdmaWarpNum;
    for (int i = first; i < (nodeCount * warpsPerToken); i += rdmaWarpNum) {
      int tokenId = i / warpsPerToken;
      int k = tokenId / warpSize;
      int startTokenIdx = k * warpSize;
      uint64_t thisChunkTokenNum = chunkFlag[node * maxChunkNum + k];
      thisChunkTokenNum -= (thisChunkTokenNum > 0) ? 1 : 0;
      // Padding (past the chunk's tokens) neither gathers nor counts: every real item reads the
      // flag before its own increment, so all of them compute the same completion target. The
      // flags are cleared only after every item has read them (end of this pass).
      if ((tokenId - startTokenIdx) >= thisChunkTokenNum) continue;
      int inTokenPartId = i % warpsPerToken;
      size_t hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;
      size_t hiddenDimSize = std::min(hiddenDim - hiddenDimOffset, hiddenDimPerWarp);

      int globalTokenId = SendBufSlotOffset(config, node, tokenId);
      if (laneId < config.numExpertPerToken) {
        srcPtrs[laneId] = nullptr;
        srcWeightsPtr[laneId] = nullptr;
        index_t destTokId =
            args.interNodeDispDestTokIdMap[globalTokenId * config.numExpertPerToken + laneId];
        index_t destPe = PeFromFlatTokenIndex(config, destTokId);
        index_t destNode = destPe / config.gpuPerNode;
        if (destNode == myNode) {
          index_t destLocalTokId = LocalTokIdFromFlatTokenIndex(config, destTokId);
          srcPtrs[laneId] = args.reg(args.offCombineInp)->template GetAs<TokT*>(destPe) +
                            destLocalTokId * hiddenDim + hiddenDimOffset;
          srcWeightsPtr[laneId] = args.reg(args.offInpWeights)->template GetAs<float*>(destPe) +
                                  destLocalTokId * config.numExpertPerToken;
        }
      }
      CombineGatherRelay<TokT>(
          reinterpret_cast<TokT*>(stagingPtr + globalTokenId * tokCombXferBytes) + hiddenDimOffset,
          srcPtrs, config.numExpertPerToken, hiddenDimSize, vecAligned);
      if (args.weightsBuf && (inTokenPartId == warpsPerToken - 1)) {
        core::WarpAccum<float, 4>(
            reinterpret_cast<float*>(stagingPtr + globalTokenId * tokCombXferBytes +
                                     tokHiddenBytes),
            srcWeightsPtr, nullptr, config.numExpertPerToken, config.numExpertPerToken);
      }

      // Join the lanes, then publish their staging stores to the poster.
      ::mori::cco::ccoCoopWarp{}.sync();
      PublishStaging<kConfig>();
      // A chunk goes out in pieces of max(kCombinePieceMinTokens, chunk / QPs) tokens, piece i on
      // QP (k + i), each posted once its own items are done, so a node's tokens spread over the
      // QPs.
      const int chunkTokens = static_cast<int>(thisChunkTokenNum);
      const int pieceTokens =
          max(kCombinePieceMinTokens, core::CeilDiv(chunkTokens, config.numQpPerPe));
      const int piece = (tokenId - startTokenIdx) / pieceTokens;
      const int pieceStart = startTokenIdx + piece * pieceTokens;
      const int pieceCount = min(pieceTokens, startTokenIdx + chunkTokens - pieceStart);
      index_t* pieceDone =
          args.interNodeChunkFlagCombine + (node * maxChunkNum + k) * config.numQpPerPe + piece;
      index_t finished = 0;
      if (laneId == 0) finished = atomicAdd(pieceDone, 1);
      finished = __shfl(finished, 0);
      if ((finished + 1) >= (pieceCount * warpsPerToken)) {
        // Acquire all producers through the completion-counter RMW chain.
        if (laneId == 0) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        int proxyPe = node * config.gpuPerNode + (myPe % config.gpuPerNode);
        int qpId = (k + piece) % config.numQpPerPe;
        EpInterNodePut(comm, args.reg(args.offStaging),
                       SendBufSlotOffset(config, myNode + nNodes, pieceStart) * tokCombXferBytes,
                       args.reg(args.offStaging),
                       SendBufSlotOffset(config, node, pieceStart) * tokCombXferBytes,
                       pieceCount * tokCombXferBytes, proxyPe, qpId);
        if (laneId == 0) core::AtomicStoreRelaxedSystem(pieceDone, index_t{0});
      }
    }
  }

  // Every item has read its chunk's flag: clear them all, before the barrier posts let the next
  // dispatch write them again.
  CombineInterNodeBarrier<kConfig, T>(args, comm, [&] {
    for (int n = 0; n < (nNodes - 1); n++) {
      const int node = (myNode + n + 1) % nNodes;
      const int chunks =
          static_cast<int>((core::AtomicLoadRelaxedSystem(&nodeRecvTokenNum[node]) - 1) / warpSize);
      for (int c = laneId; c < chunks; c += warpSize) {
        core::AtomicStoreRelaxedSystem(chunkFlag + node * maxChunkNum + c, uint64_t{0});
      }
    }
  });
}

}  // namespace combine_impl

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void CombineIntraNode(EpDispatchCombineArgs& args) {
  DEF_COMMON_VARS;

  combine_impl::CombineIntraNodeTyped<kConfig, T, T>(args, hiddenBytes, combXferBytes);
}

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void CombineIntraNodeLL(EpDispatchCombineArgs& args) {
  DEF_COMMON_VARS;

  if (args.curRankNumToken == 0) return;
  combine_impl::CombineIntraNodeLLTyped<kConfig, T, T>(args, hiddenBytes, combXferBytes);
}

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void CombineInterNode(EpDispatchCombineArgs& args,
                                        const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;

  combine_impl::CombineInterNodeTyped<kConfig, T, T>(args, hiddenBytes, combXferBytes, comm);
}

template <EpInterNodeKernelCfg kConfig, typename T>
inline __device__ void CombineInterNodeLL(EpDispatchCombineArgs& args,
                                          const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;
  combine_impl::CombineInterNodeLLTyped<kConfig, T, T>(args, hiddenBytes, combXferBytes, comm);
}
}  // namespace internode

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpCombineInterNodeV2_body(EpDispatchCombineArgs args,
                                          const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;
  internode::CombineIntraNodeBarrier<kConfig, T>(args);

  // Combine totals come from the per-peer counts the dispatch before it left.
  if (globalWarpId == 0) {
    for (int pe = laneId; pe < npes; pe += warpSize)
      ::mori::moe::EpStatsCombinePeer(EpInterNodeStats(args), npes, pe);
    if (laneId == 0)
      ::mori::moe::EpStatsCall(EpInterNodeStats(args), npes, ::mori::moe::kEpStatsCombine);
  }

  if (blockId < args.rdmaBlockNum) {
    internode::CombineInterNode<kConfig, T>(args, comm);
  } else {
    internode::CombineIntraNode<kConfig, T>(args);
  }
}

namespace combine_all_impl {

template <EpInterNodeKernelCfg kConfig, typename T>
__forceinline__ __device__ void EpCombineAllGeneric(EpDispatchCombineArgs& args) {
  DEF_COMMON_VARS;

  extern __shared__ char sharedMem[];
  T** srcPtrs = reinterpret_cast<T**>(sharedMem) + warpId * config.numExpertPerToken;
  float** srcWeightsPtrs = reinterpret_cast<float**>(sharedMem) +
                           warpNum * config.numExpertPerToken + warpId * config.numExpertPerToken;
  uint8_t* stagingPtr = args.reg(args.offStaging)->template GetAs<uint8_t*>() +
                        SendBufSlotOffset(config, nNodes, 0) * combXferBytes;

  // Aligned rows take 16 B loads on slices of whole vector rounds, every node's load in flight,
  // so no part falls to the gather's serial scalar tail.
  const bool vecAligned = internode::combine_impl::CombineVecAligned(hiddenBytes, combXferBytes);
  MultiWarpIter mwIter(
      globalWarpNum, args.curRankNumToken, hiddenDim,
      vecAligned ? warpSize * (internode::combine_impl::kCombineVecBytes / sizeof(T)) : 1);

  for (int i = globalWarpId; i < (args.curRankNumToken * mwIter.warpsPerItem); i += globalWarpNum) {
    int tokenId, inTokenPartId;
    size_t hiddenDimOffset, hiddenDimSize;
    mwIter.Decode(i, tokenId, inTokenPartId, hiddenDimOffset, hiddenDimSize);

    int lanePe = -1, laneNode = -1;
    if (laneId < config.numExpertPerToken) {
      index_t laneExpert = args.tokenIndices[tokenId * numExpertPerToken + laneId];
      if (laneExpert >= 0) {
        lanePe = laneExpert / config.numExpertPerRank;
        laneNode = lanePe / config.gpuPerNode;
      }
    }

    if (laneId < nNodes) {
      srcPtrs[laneId] = nullptr;
      srcWeightsPtrs[laneId] = nullptr;
    }

    for (int n = 0; n < nNodes; n++) {
      if (__any(laneNode == n) && (laneId == 0)) {
        int mappedId = (n == myNode) ? tokenId : args.interNodeDispSendMap[nNodes * tokenId + n];
        uint8_t* base = stagingPtr + SendBufSlotOffset(config, n, mappedId) * combXferBytes;
        srcPtrs[n] = reinterpret_cast<T*>(base) + hiddenDimOffset;
        srcWeightsPtrs[n] = reinterpret_cast<float*>(base + hiddenBytes);
      }
    }
    internode::combine_impl::CombineGather<T>(
        args.reg(args.offCombineOut)->template GetAs<T*>() + tokenId * hiddenDim + hiddenDimOffset,
        srcPtrs, nNodes, hiddenDimSize, vecAligned);
    if (args.weightsBuf && (inTokenPartId == mwIter.warpsPerItem - 1)) {
      core::WarpAccum<float, 4>(args.reg(args.offCombineOutWeights)->template GetAs<float*>() +
                                    tokenId * config.numExpertPerToken,
                                srcWeightsPtrs, nullptr, nNodes, config.numExpertPerToken);
    }
  }
}

}  // namespace combine_all_impl

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpCombineAll_body(EpDispatchCombineArgs args) {
  DEF_COMMON_VARS;
  // A combine is timed in its last launch.
  ::mori::moe::EpStatsSpan statsSpan(EpInterNodeStats(args), npes, ::mori::moe::kEpStatsCombine,
                                     thdId, blockId, warpSize, blockNum);

  if (globalWarpId == 0) {
    if (laneId == 0) args.totalRecvTokenNum[0] = 0;
    if (laneId < nNodes) args.blockFlagCounter[laneId] = 0;
  }
  if (args.curRankNumToken == 0) return;
  combine_all_impl::EpCombineAllGeneric<kConfig, T>(args);
}

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpCombineInterNodeV2LL_body(EpDispatchCombineArgs args,
                                            const ::mori::cco::ccoDevComm& comm) {
  DEF_COMMON_VARS;
  internode::CombineIntraNodeBarrier<kConfig, T>(args);

  if (globalWarpId == 0) {
    for (int pe = laneId; pe < npes; pe += warpSize)
      ::mori::moe::EpStatsCombinePeer(EpInterNodeStats(args), npes, pe);
    if (laneId == 0)
      ::mori::moe::EpStatsCall(EpInterNodeStats(args), npes, ::mori::moe::kEpStatsCombine);
  }

  if (blockId < args.rdmaBlockNum) {
    internode::CombineInterNodeLL<kConfig, T>(args, comm);
  } else {
    internode::CombineIntraNodeLL<kConfig, T>(args);
  }
}

template <EpInterNodeKernelCfg kConfig, typename T>
__device__ void EpCombineSync_body(EpDispatchCombineArgs args) {
  DEF_COMMON_VARS;
  if (globalThdId == 0) {
    ::mori::moe::EpStatsSeqBegin(EpInterNodeStats(args), npes, ::mori::moe::kEpStatsCombine);
  }
  internode::CombineSync<kConfig, T>(args);
}

}  // namespace v2
}  // namespace ops
}  // namespace mori

// ---------------------------------------------------------------------------
// JIT entry points.
//
// The AOT build wraps each body in a `template <typename T> __global__` and lets
// ep_common.hip stamp out one symbol per dtype. A JIT module compiles exactly
// one kernel, so the generated TU invokes one of these macros instead.
//
// The argument is the v1 POD block plus the communicator. Passing the comm by
// value is the whole point of the port: mori-shmem would have needed a device
// global filled by the host after every hipModuleLoad.
// ---------------------------------------------------------------------------

// `kConfig` and `TokT` are not macro arguments. The generated TU defines both
// under those names just above the entry, exactly as ep_spec.cpp emits
// `constexpr EpCfg kCfg` / `using TokT` and then instantiates
// `EpDispatchBody<kCfg, TokT>`. A Cfg could not be a macro argument in any case:
// the commas inside its brace initialiser would be taken as argument separators.

// Kernels that reach the network.
#define MORI_EP_INTERNODE_CCO_ENTRY(entry, body)                                     \
  extern "C" __global__ void entry(::mori::ops::v2::EpInterNodeCcoArgs kernelArgs) { \
    ::mori::ops::v2::body<kConfig, TokT>(kernelArgs.args, kernelArgs.devComm);       \
  }

// Staging, sync and the final reduction: local or intra-node only, so they take
// no communicator. They still take the same argument struct, so the host has one
// launch path for the whole sequence.
#define MORI_EP_INTERNODE_CCO_ENTRY_LOCAL(entry, body)                               \
  extern "C" __global__ void entry(::mori::ops::v2::EpInterNodeCcoArgs kernelArgs) { \
    ::mori::ops::v2::body<kConfig, TokT>(kernelArgs.args);                           \
  }
