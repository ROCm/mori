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

// ===========================================================================
// reduce_scatter_kernels.hpp
//
// Device/template kernels for the reduce-scatter example. Both modes share the
// same streaming load/store, reduction op functors (see reduce_ops.hpp), and the
// generic vectorized reduce core (ReduceVecGroup):
//
//   * ReduceScatterPushKernel  — fused SDMA "push" scatter + receiver-side
//                                completion signal + grid-strided reduce.
//   * ReduceScatterPullKernel  — direct P2P "pull": read each peer's shard over
//                                XGMI and reduce in one pass (no staging/SDMA).
//
// All host-only test code (fill/verify, threading, main) stays in the .cpp.
// ===========================================================================
#pragma once

#include <array>
#include <cstdint>

#include "mori/collective/XLA/collectives_common.hpp"
#include "mori/collective/XLA/push_timing.hpp"
#include "mori/collective/XLA/reduce_ops.hpp"

namespace mori {
namespace ccl {

namespace detail {

// Reduce one group of NV vectors (each NV-member at vector index g + i*gstride)
// across all npes staging slots into the output. Callers guarantee every member
// index is in-bounds, so there are NO per-lane guards here. Used with NV=NumVecs
// for the full-group fast path and NV=1 for the single trailing partial group.
// Generic core: srcBase(pe) returns the base pointer of peer pe's contribution
// to THIS PE's shard. Peer 0 seeds the accumulators, peers 1..npes-1 reduce in.
template <int NV, class ReduceOp, StreamScope Scope,
          class T = typename ReduceOp::Type>
__device__ __forceinline__ void ReduceVecGroup(const T* __restrict__ input, 
                                               const T* __restrict__ staging, 
                                  T* __restrict__ output, int npes, int myPe,
                                  size_t v, size_t lstride, size_t inputStride,
                                  size_t slotStride) {
  constexpr int vecSize = VecBytes / sizeof(T);
  using Vec = core::VecTypeT<VecBytes>;
  using AccType = typename AccumulatorType<T>::type;
  using Data = std::array<T, vecSize>;

  AccType acc[NV][vecSize];
  Vec vec[NV];
  const T* p[NV];
  // Seed accumulators from peer 0: load its NV vectors, then upcast lanes.
  // input base uses the uniform shard stride; staging slots use this PE's own
  // shard length (slotStride) -- they differ when shards are variable-length.
  p[0] = input + myPe * inputStride;
#pragma unroll
  for (int i = 0; i < NV; i++) {
    const size_t idx = (v + i * lstride) * vecSize;
    vec[i] = StreamLoad<Scope>(p[0] + idx);
  }
#pragma unroll
  for (int i = 0; i < NV; i++) {
    Data lanes = __builtin_bit_cast(Data, vec[i]);
#pragma unroll
    for (int j = 0; j < vecSize; j++) acc[i][j] = UpcastF<T>(lanes[j]);
  }
  
  #pragma unroll
  for (int i = 0; i < NV; i++) {
    p[i] = staging + (v + i*lstride) * vecSize; // do manual hoisting
  }
  // Reduce peers 1..npes-1 in: load their NV vectors, then fold lanes into acc.
  for (int pe = 1; pe < npes; pe++) {
#pragma unroll
    for (int i = 0; i < NV; i++) {
      vec[i] = StreamLoad<Scope>(p[i]);
      p[i] += slotStride;
    }
#pragma unroll
    for (int i = 0; i < NV; i++) {
      Data lanes = __builtin_bit_cast(Data, vec[i]);
#pragma unroll
      for (int j = 0; j < vecSize; j++) {
        acc[i][j] = ReduceOp()(acc[i][j], UpcastF<T>(lanes[j]));
      }
    }
  }
  // Downcast the accumulators back into NV vectors and store them.
#pragma unroll
  for (int i = 0; i < NV; i++) {
    const size_t idx = v + i * lstride;
    Data lanes;
#pragma unroll
    for (int j = 0; j < vecSize; j++) lanes[j] = DowncastF<T>(acc[i][j]);
    StreamStore<Scope>(output + idx * vecSize, __builtin_bit_cast(Vec, lanes));
  }
}

// ---------------------------------------------------------------------------
// Fused reduce-scatter kernel ("push", sliced into S = 1<<logS slices)
//
//   input         : raw symmetric-heap pointer, N = npes*chunkElems elements
//   staging       : raw symmetric-heap pointer, npes slots of chunkElems elements
//   output        : raw symmetric-heap pointer, chunkElems elements
//   groupCtr : plain device buffer (kGroupCtrTotal uint32), local-only.
//                   [kArrivalIdx] elects the last block (atomicInc wraps it back
//                   to 0) to advance the push generation
//   barrierCtr    : symmetric-heap uint64[npes] gen-barrier flags of this communicator
//                   (PostArrival in block 0; each peer's queue polls for it
//                   before Phase 1's copies), so back-to-back launches need no
//                   host barrier
//   arrived       : symmetric-heap SDMA completion slots (see kArrivedStride)
//
// Each shard is split into S slices. A sender issues S separate SDMA copies; copy
// s is trailed by an atomic swap storing this launch's push generation into slot s of
// the sender's row of the receiver's `arrived` (one copy + one swap per
// (sender,slice)). On the receive side EVERY block loops the S slices itself
// and calls the shared per-slice reduce (detail::WaitAndReduceSlice): for slice s
// it spins until all npes-1 senders' slot s reached the generation, then the WHOLE
// grid reduces slice s. Slice order matches the senders' packet order, so the
// waits are satisfied in the order they are performed and each slice's reduce
// overlaps the still-in-flight transfer of the later slices (pipelining). The
// last block to finish the loop advances the generation for the next launch.
// Block 0 also waits until its last slice has landed at every peer, so the
// kernel never retires while its SDMA still reads input.
//
// There is no block-to-slice mapping, so gridDim.x is unconstrained. All-reduce
// loops the same per-slice reduce and appends its pipelined per-slice broadcast to
// each iteration (see all_reduce_kernels.hpp).
//
// Phase 1: block 0, four consecutive lanes per peer (nWork = npes*4). sub==0
// snapshots that peer's queue handle and reserves all of its packets at once:
// the POLL_REGMEM entry gate on that peer's arrival, then one fused copy+signal
// per slice, each written by the four lanes. sub==0 rings the gate + slice 0
// first, so the engine starts as early as possible, then slices 1..S-1 with a
// second doorbell. One leader per queue (peers map to distinct queues) so the
// commit chain cannot deadlock; occupancy (rptr) is still checked, with
// cachedHwReadIndex kept local and written back once if it moved. Wrap/NOP pad
// is gone: packets are 64B and the ring is a 64B multiple.
//
// Phases 2 + 3 for ONE slice: wait until slice `slice` has landed from every
// sender, then reduce its element range [sOfs, sOfs+sCnt) of my shard with the
// WHOLE grid. There is no block-to-slice mapping -- every block strides over all
// of every slice -- so gridDim.x is unconstrained (need not be a multiple of S).
//
// The pointers are taken by value, so advancing them by the slice offset is
// local to this call and the caller passes the same bases on every slice.
//
// `gen` is this launch's push generation: every sender's swap for this slice
// stores it into its row of my `arrived` copy.
template <int NumVecs, class ReduceOp, class T = typename ReduceOp::Type>
__device__ __forceinline__ void WaitAndReduceSlice(
    const uint64_t* arrived, uint64_t gen, uint32_t slice, int myPe, int npes,
    const T* __restrict__ input, const T* __restrict__ staging,
    T* __restrict__ shardOut, size_t sOfs, size_t sCnt, size_t inputStride,
    size_t slotStride, uint32_t lstride) {

  const uint32_t BlockDimX = blockDim.x;
  constexpr int vecSize = VecBytes / sizeof(T);

  // === Phase 2: wait until all npes-1 senders signalled this slice =============
  // The slots live in my local HBM (written by remote SDMA swaps). The first
  // wave of every block polls them itself (one lane per sender); self-copy is
  // skipped, so row myPe is not waited on. At npes==1 there is nothing to wait for.
  if (threadIdx.x < warpSize) {
    WaitArrived(arrived, static_cast<int>(slice), gen, myPe, npes, /*skipSelf=*/true
                MORI_PT_ARGS(blockIdx.x == PtArrBlock() ? PT().arr[slice] : nullptr));
  }
  __syncthreads();
  // System-scope ACQUIRE (not the full seq_cst __threadfence_system): the staging
  // was written by peers' SDMA over XGMI, so we must invalidate against another
  // device's writes -- scope "" (system) is required -- but only the acquire half
  // is needed here (we publish nothing at this point), so drop the release/waitcnt.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  MORI_PT(if (PtTimedBlock() && threadIdx.x == 0) PT().t3[blockIdx.x][slice] = wall_clock64();)

  // === Phase 3: grid-strided vectorized reduce over this slice =================
  // Streaming reduction over the slice only, strided over the whole grid. Uses
  // the nontemporal load<16>/store<16> primitives (single-use, bypass L2).
  input += sOfs;
  staging += sOfs;
  shardOut += sOfs;

  // Push path: every source (input + staging) is LOCAL HBM and the Phase-2
  // __threadfence_system() already made the remote-DMA'd staging visible, so the
  // per-access loads/stores use agent scope (scope=EAgentScope).
  const size_t totalVecs = sCnt / vecSize;
  // Grid-strided thread id / stride. The grid is capped by CU count
  size_t v = blockIdx.x * BlockDimX + threadIdx.x;
  for (; v + (NumVecs - 1) * lstride < totalVecs; v += lstride * NumVecs) {
    ReduceVecGroup<NumVecs, ReduceOp, EAgentScope>(input, staging, shardOut, 
                                        npes, myPe, v, lstride, inputStride, slotStride);
  }
  // Trailing partial group: the remaining in-bounds vectors for this thread.
  for (; v < totalVecs; v += lstride) {
    ReduceVecGroup<1, ReduceOp, EAgentScope>(input, staging, shardOut, 
                                        npes, myPe, v, lstride, inputStride, slotStride);
  }
  // Scalar tail (only the last slice can be non-vecSize-aligned).
  v = blockIdx.x * BlockDimX + threadIdx.x + totalVecs * vecSize;
  for (; v < sCnt; v += lstride) {
    using Vec = core::VecTypeT<sizeof(T)>;
    using AccType = typename AccumulatorType<T>::type;
    const T *ptr = input + myPe * inputStride;
    Vec V = StreamLoad<EAgentScope, sizeof(T)>(ptr + v);
    AccType a = UpcastF<T>(__builtin_bit_cast(T, V));
    ptr = staging + v;
    for (int pe = 1; pe < npes; pe++, ptr += slotStride) {
      V = StreamLoad<EAgentScope, sizeof(T)>(ptr);
      a = ReduceOp()(a, UpcastF<T>(__builtin_bit_cast(T, V)));
    }
    V = __builtin_bit_cast(Vec, DowncastF<T>(a));
    StreamStore<EAgentScope, sizeof(T)>(shardOut + v, V);
  }
  // Block-uniform: only the timed blocks pay the extra barrier.
  MORI_PT(if (PtTimedBlock()) {
    __syncthreads();
    if (threadIdx.x == 0) PT().t4[blockIdx.x][slice] = wall_clock64();
  })
}

// Load M output positions x NPES peers ALL up front into distinct registers, then
// reduce each position. Unlike ReduceVecGroup (which reuses one buffer per peer and
// so serializes the remote loads peer-by-peer via a WAR dependency), every load
// here is independent: with all indices compile-time the regs[][] array stays in
// VGPRs and the M*NPES loads issue back-to-back, so the long remote-load latency is
// paid once and the per-position reductions overlap with still-in-flight loads.
// Callers guarantee every member index (g + m*gstride) is in-bounds.
//
// The reduced vector is handed to store(elemIdx, vec) rather than written to a
// fixed destination: reduce-scatter drops it in one local buffer, while the fused
// all-reduce fans the same registers out to every peer, which is what lets it skip
// a second pass over the shard entirely.
template <int M, int NPES, class ReduceOp, StreamScope LoadScope, class SrcBaseFn, class StoreFn,
          class T = typename ReduceOp::Type>
__device__ __forceinline__ void ReduceAllPeersGroup(SrcBaseFn srcBase, StoreFn store, size_t g,
                                                    size_t gstride) {
  constexpr int vecSize = VecBytes / sizeof(T);
  using Vec = core::VecTypeT<VecBytes>;
  using AccType = typename AccumulatorType<T>::type;
  using Data = std::array<T, vecSize>;
  Vec regs[M][NPES];
#pragma unroll
  for (int m = 0; m < M; m++) {
    size_t idx = g + m * gstride;
#pragma unroll
    for (int pe = 0; pe < NPES; pe++)
      regs[m][pe] = StreamLoad<LoadScope>(srcBase(pe) + idx * vecSize);
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    AccType acc[vecSize];
    Data l0 = __builtin_bit_cast(Data, regs[m][0]);
#pragma unroll
    for (int j = 0; j < vecSize; j++) acc[j] = UpcastF<T>(l0[j]);
#pragma unroll
    for (int pe = 1; pe < NPES; pe++) {
      Data l = __builtin_bit_cast(Data, regs[m][pe]);
#pragma unroll
      for (int j = 0; j < vecSize; j++) {
        acc[j] = ReduceOp()(acc[j], UpcastF<T>(l[j]));
      }
    }
    Data o;
#pragma unroll
    for (int j = 0; j < vecSize; j++) o[j] = DowncastF<T>(acc[j]);
    store((g + m * gstride) * vecSize, __builtin_bit_cast(Vec, o));
  }
}

// Core of the pull collectives: reduce THIS PE's shard by reading it straight
// out of every peer's input over the P2P fabric (XGMI), with no staging buffer,
// no SDMA and no cross-block handoff:
//
//   store( j, REDUCE_p( input_p[ myPe*chunkElems + j ] ) )
//
// The fast path uses ReduceAllPeersGroup: each group reduces M = NumVecs/NPES
// output positions and issues all M*NPES remote loads up front, for maximum
// memory-level parallelism across peers (the long XGMI read latency is paid once
// per group instead of once per peer). NPES is a compile-time template arg so the
// per-position/per-peer register tile stays in VGPRs.
//
// Where the reduced vector goes is the caller's business: store(elemIdx, v) is
// handed each finished position, with v either a 16-byte vector or a single T on
// the scalar tail, so one generic lambda covers both. Reduce-scatter stores once
// at system scope (its caller reads the shard remotely); the fused all-reduce
// stores locally at agent scope and fans the same registers out to every peer.
// Generalized core: the shard's base offset within each peer's buffer
// (baseElems) and its length (lenElems) are independent, so every PE can share a
// uniform stride base (myPe*stride) while the last PE processes a shorter shard.
// baseElems/lenElems are in T (= ComputeT) units. store(elemIdx, v) receives
// elemIdx relative to the shard start (0..lenElems).
template <int NumVecs, int NPES, class ReduceOp, class StoreFn,
          class T = typename ReduceOp::Type>
__device__ __forceinline__ void PullReduceShard(int myPe, uint32_t stride4G,
                                    const T* __restrict__ input, StoreFn store,
                                    size_t baseElems, size_t lenElems) {
  constexpr int vecSize = VecBytes / sizeof(T);
  constexpr int M = NumVecs / NPES;  // output positions per group (M >= 1 for NPES <= NumVecs)
  const size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t gstride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t totalVecs = lenElems / vecSize;

  const T* __restrict__ myShard = input + baseElems;
  auto srcBase = [myShard, myPe, stride4G](int pe) -> const T* {
    return PeerPtr(myShard, pe, myPe, stride4G);
  };

  // Fast path: M positions per group, all M*NPES loads issued up front.
  size_t g = gtid;
  for (; g + (M - 1) * gstride < totalVecs; g += gstride * M) {
    ReduceAllPeersGroup<M, NPES, ReduceOp, ESystemScope>(srcBase, store, g, gstride);
  }
  // Trailing in-bounds vectors for this thread (fewer than M left). Reuse the
  // all-peers primitive with M=1 (one position, NPES loads up front) so the pull
  // path stays on a single reduction path and needs no runtime-npes helper.
  for (size_t idx = g; idx < totalVecs; idx += gstride) {
    ReduceAllPeersGroup<1, NPES, ReduceOp, ESystemScope>(srcBase, store, idx, gstride);
  }

  // Scalar tail for elements not covered by the vectorized loop.
  for (size_t i = totalVecs * vecSize + gtid; i < lenElems; i += gstride) {
    using Vec = core::VecTypeT<sizeof(T)>;
    using AccType = typename AccumulatorType<T>::type;
    auto V = StreamLoad<ESystemScope, sizeof(T)>(srcBase(0) + i);
    AccType a = UpcastF<T>(__builtin_bit_cast(T, V));
    for (int pe = 1; pe < NPES; pe++) {
      V = StreamLoad<ESystemScope, sizeof(T)>(srcBase(pe) + i);
      a = ReduceOp()(a, UpcastF<T>(__builtin_bit_cast(T, V)));
    }
    store(i, __builtin_bit_cast(Vec, DowncastF<T>(a)));
  }
}

// Phase 1 of the push reduce-scatter: post my arrival, then queue my S slices
// to every peer. Run by one block.
template <class T>
__device__ __forceinline__ void IssueRs(int myPe, int npes, int logS, size_t chunkElems,
                                        bool async, cco::ccoDevComm devComm, uint32_t stride4G,
                                        const T* input, T* staging, uint64_t* barrierCtr,
                                        uint64_t* arrived, uint64_t pushGen) {
  MORI_PT_IF(
    PtShape(PushTimingKind::kReduceScatter, npes, 1u << logS, chunkElems * sizeof(T), async);
  )
  // Finishing the previous launch only proves peers SENT to us, not that they
  // are done reducing what we sent them: each peer's queue polls for its
  // arrival in this launch before writing into its staging.
  PostArrival(barrierCtr, pushGen - 1, myPe, npes, stride4G);
  __syncthreads();
  MORI_PT_IF(PT().tPost = wall_clock64();)
  // reduce-scatter: per-peer source slice (stride=chunkElems), dst=staging,
  // no self-copy (self is folded in by the Phase-3 reduce reading local input).
  // Staging is packed densely (no self hole): slot = myPe<peer?myPe:myPe-1, a
  // bijection over the npes-1 non-self peers.
  StartSdmaScatter<sizeof(T), /*AlwaysGated=*/true>(
      devComm.sdma, npes, logS, pushGen,
      [=](int peer) {
        const int slot = (myPe < peer ? myPe : myPe - 1);   // my slot in peer's staging
        auto [stagingP, arrivedP] = PeerPtrs(staging + slot * chunkElems,
                      arrived + myPe * kArrivedStride, peer, myPe, stride4G);
        return ScatterPeer{
            peer != myPe, chunkElems,
            reinterpret_cast<const uint8_t*>(input + peer * chunkElems),
            reinterpret_cast<uint8_t*>(stagingP), arrivedP,
            BarrierGate(barrierCtr, peer), static_cast<uint32_t>(pushGen - 1)};
      });
  MORI_PT_IF(PT().tIssue = wall_clock64();)
}

// Phase 1 of the batched push: post my arrival, then queue every entry's slices
// to every peer. Run by one block.
template <size_t ElemBytes>
__device__ __forceinline__ void IssueRsBatch(int myPe, int npes, const RsBatch& batch,
                                             bool async, cco::ccoDevComm devComm,
                                             uint32_t stride4G, uint8_t* staging,
                                             uint64_t* barrierCtr, uint64_t* arrived,
                                             uint64_t pushGen) {
  MORI_PT_IF(
    size_t bytes = 0;
    for (int e = 0; e < batch.n; ++e) bytes += batch.p[e].elems * ElemBytes;
    PtShape(PushTimingKind::kReduceScatter, npes, batch.totalSlices, bytes, async);
  )
  PostArrival(barrierCtr, pushGen - 1, myPe, npes, stride4G);
  __syncthreads();
  MORI_PT_IF(PT().tPost = wall_clock64();)
  StartSdmaBatchScatter(devComm.sdma, npes, batch, ElemBytes, pushGen, [=](int peer) {
    auto [stagingP, arrivedP] =
        PeerPtrs(staging, arrived + myPe * kArrivedStride, peer, myPe, stride4G);
    return BatchPeer{peer != myPe, static_cast<size_t>(myPe < peer ? myPe : myPe - 1),
                     stagingP, arrivedP, BarrierGate(barrierCtr, peer),
                     static_cast<uint32_t>(pushGen - 1)};
  });
  MORI_PT_IF(PT().tIssue = wall_clock64();)
}

}  // namespace detail

template <int NumVecs, class ReduceOp, class T = typename ReduceOp::Type>
__global__ void __launch_bounds__(256, 1)
ReduceScatterPushKernel(int myPe, int npes, int logS, T* __restrict__ output,
                                    uint32_t* __restrict__ groupCtr, size_t chunkElems,
                                    cco::ccoDevComm devComm, cco::ccoWindow_t heapWin,
                                    const T* __restrict__ input, T* __restrict__ staging,
                                    uint64_t* __restrict__ barrierCtr,
                                    uint64_t* __restrict__ arrived, bool doScatter) {
  // An async start recorded the shape with its own 1-block grid.
  MORI_PT(if (PtTimedBlock() && threadIdx.x == 0) {
    PT().t0[blockIdx.x] = wall_clock64();
    if (blockIdx.x == 0) PT().grid = gridDim.x;
  })
  // Every block reads the launch generation before counting in; only the last
  // block out advances it, after every block has counted in.
  const uint64_t pushGen = LoadPushGen(barrierCtr, myPe);
  const uint32_t stride4G = heapWin->stride4G;
  // Phase 1: scatter the input to the staging buffer (already done by
  // ReduceScatterPushStart when doScatter is false)
  if (doScatter && blockIdx.x == 0) {
    detail::IssueRs(myPe, npes, logS, chunkElems, /*async=*/false, devComm, stride4G, input,
                    staging, barrierCtr, arrived, pushGen);
  }
  
  // Phase 2-3: walk all S slices in the order the senders queued them, reducing
  // each into this PE's shard-sized output buffer.
  constexpr int vecSize = VecBytes / sizeof(T);
  const uint32_t S = 1u << logS;
  // vecSize-aligned slice length; the last slice absorbs the remainder.
  const size_t sliceLen = ((chunkElems >> logS) / vecSize) * vecSize;
  const uint32_t lstride = FORCE_SGPR(gridDim.x * blockDim.x);  // loop-invariant
  for (uint32_t s = 0; s < S; s++) {
    const size_t sOfs = FORCE_SGPR(s * sliceLen);
    const size_t sCnt = FORCE_SGPR(s == S - 1 ? chunkElems - sOfs : sliceLen);
    detail::WaitAndReduceSlice<NumVecs, ReduceOp>(arrived, pushGen, s, myPe,
                                                 npes, input, staging, output, sOfs, sCnt,
                                                 chunkElems, chunkElems, lstride);
  }

  // Block 0 issued the copies: it returns only once its last slice has landed
  // at every peer, so "kernel done" means input is reusable.
  if (blockIdx.x == 0 && threadIdx.x < warpSize) {
    WaitDelivered(arrived, S - 1, pushGen, myPe, npes, stride4G,
                  [=](int peer) { return peer != myPe; } MORI_PT_ARGS(PT().dlv));
    MORI_PT_IF(PT().tDlv = wall_clock64();)
  }

  // === Gen bump: the last block of the grid advances the push generation =======
  // Every block read pushGen at entry, before counting in here, so no block of
  // this launch can see the new value. atomicInc wraps the arrival counter back
  // to 0 on the last block, so it needs no reset of its own.
  if (threadIdx.x == 0 &&
      atomicInc(&groupCtr[kArrivalIdx], gridDim.x - 1) == gridDim.x - 1) {
    AtomicStore<ESystemScope>(&barrierCtr[myPe], pushGen);
  }
}

// Async start of the push reduce-scatter: Phase 1 of ReduceScatterPushKernel
// only, launched with a single block. Exits with the copies in flight; finish
// with ReduceScatterPushKernel(doScatter=false).
template <class T>
__global__ void ReduceScatterPushStart(int myPe, int npes, int logS, size_t chunkElems,
                                         cco::ccoDevComm devComm, cco::ccoWindow_t heapWin,
                                         const T* __restrict__ input,
                                         T* __restrict__ staging,
                                         uint64_t* __restrict__ barrierCtr,
                                         uint64_t* __restrict__ arrived) {
  MORI_PT_IF(PT().tStart = wall_clock64();)
  const uint64_t pushGen = LoadPushGen(barrierCtr, myPe);
  detail::IssueRs(myPe, npes, logS, chunkElems, /*async=*/true, devComm, heapWin->stride4G,
                  input, staging, barrierCtr, arrived, pushGen);
}

// ---------------------------------------------------------------------------
// Batched push reduce-scatter: batch.n (<= RsBatch::Size) independent
// reduce-scatters of the same type and op in one launch. The host chooses S
// independently for each entry. Block 0 queues entry e's slices before e+1's;
// every block waits and reduces in that same order, overlapping later copies.
//
// Entry e's staging is its own region at stagingOfs_e (npes-1 slots of
// elems_e, densely packed as in ReduceScatterPushKernel); the host lays the
// regions out and checks they fit. Generation, gate and completion handling are
// ReduceScatterPushKernel's: block 0 returns only once the last slice landed at
// every peer (the queue is in-order, so that covers every entry), and the last
// block out advances the generation.
//
// doScatter=false: the copies were already issued by ReduceScatterBatchPushStart.
// ---------------------------------------------------------------------------
template <int NumVecs, class ReduceOp, class T = typename ReduceOp::Type>
__global__ void __launch_bounds__(256, 1)
ReduceScatterBatchPushKernel(int myPe, int npes, RsBatch batch, uint32_t* __restrict__ groupCtr,
                             cco::ccoDevComm devComm, cco::ccoWindow_t heapWin,
                             T* __restrict__ staging, uint64_t* __restrict__ barrierCtr,
                             uint64_t* __restrict__ arrived, bool doScatter) {
  MORI_PT(if (PtTimedBlock() && threadIdx.x == 0) {
    PT().t0[blockIdx.x] = wall_clock64();
    if (blockIdx.x == 0) PT().grid = gridDim.x;
  })
  const uint64_t pushGen = LoadPushGen(barrierCtr, myPe);
  const uint32_t stride4G = heapWin->stride4G;

  if (doScatter && blockIdx.x == 0) {
    detail::IssueRsBatch<sizeof(T)>(myPe, npes, batch, /*async=*/false, devComm, stride4G,
                                    reinterpret_cast<uint8_t*>(staging), barrierCtr, arrived,
                                    pushGen);
  }

  const uint32_t lstride = FORCE_SGPR(gridDim.x * blockDim.x);
  for (int e = 0; e < batch.n; e++) {
    const auto& en = batch.p[e];
    const T* entryStaging = reinterpret_cast<const T*>(
        reinterpret_cast<const uint8_t*>(staging) + en.stagingOfs);
    for (uint32_t s = 0; s < en.slices; ++s) {
      const size_t ofs = s * en.sliceLen;
      const size_t count = s + 1 == en.slices ? en.elems - ofs : en.sliceLen;
      detail::WaitAndReduceSlice<NumVecs, ReduceOp>(
          arrived, pushGen, en.firstSlot + s, myPe, npes, static_cast<const T*>(en.input),
          entryStaging, static_cast<T*>(en.output), ofs, count, en.elems, en.elems, lstride);
    }
  }

  if (blockIdx.x == 0 && threadIdx.x < warpSize) {
    WaitDelivered(arrived, batch.totalSlices - 1, pushGen, myPe, npes, stride4G,
                  [=](int peer) { return peer != myPe; } MORI_PT_ARGS(PT().dlv));
    MORI_PT_IF(PT().tDlv = wall_clock64();)
  }

  __syncthreads();
  if (threadIdx.x == 0 &&
      atomicInc(&groupCtr[kArrivalIdx], gridDim.x - 1) == gridDim.x - 1) {
    AtomicStore<ESystemScope>(&barrierCtr[myPe], pushGen);
  }
}

// Async start of the batched push reduce-scatter: Phase 1 of
// ReduceScatterBatchPushKernel only, launched with a single block. It depends
// only on the compute element size, so it is shared by every reduction op.
// Finish with ReduceScatterBatchPushKernel(doScatter=false).
template <size_t ElemBytes>
__global__ void ReduceScatterBatchPushStart(int myPe, int npes, RsBatch batch,
                                            cco::ccoDevComm devComm, cco::ccoWindow_t heapWin,
                                            uint8_t* __restrict__ staging,
                                            uint64_t* __restrict__ barrierCtr,
                                            uint64_t* __restrict__ arrived) {
  MORI_PT_IF(PT().tStart = wall_clock64();)
  const uint64_t pushGen = LoadPushGen(barrierCtr, myPe);
  detail::IssueRsBatch<ElemBytes>(myPe, npes, batch, /*async=*/true, devComm,
                                  heapWin->stride4G, staging, barrierCtr, arrived, pushGen);
}

// ---------------------------------------------------------------------------
// Direct "pull" reduce-scatter kernel (no staging, no SDMA scatter) — CCO/LSA.
//
// A thin wrapper over detail::PullReduceShard, which is the whole collective
// here: every PE reads its shard out of every peer's input over XGMI and
// reduces it in one fused grid-strided pass. There is no staging buffer and no
// cross-block data handoff. The all-reduce pull kernel runs the same core as its
// shot 1.
//
// Two GenBarrier rounds per launch on `arrived` make back-to-back launches and
// input reuse safe without a host barrier: entry posts gen+1, exit posts gen+2.
// The launch gen needs no counter: my own slot arrived[myPe] holds gen (even,
// left by the previous launch) or gen+1 (this launch's entry, already posted by
// block 0), so arrived[myPe] & ~1 is gen in every block. gen+2 is posted only
// after every block has counted in, so no block of this launch can read it.
//   * entry: no block may read a peer's input before that peer has entered this
//     launch (its producer kernels have retired). GenBarrier<Block0Only>: block 0
//     posts; every block waits on the local slots itself, so blocks never wait
//     on each other.
//   * exit: the last block out waits until every peer has finished reading MY
//     input, so the kernel completing means the caller may overwrite it.
//
//   groupCtr : plain device buffer, zeroed once by the host. [0] elects the
//                   last block; atomicInc wraps it back to 0, so no reset.
//   arrived       : symmetric-heap uint64[npes] gen-barrier flags of this communicator
//                   (see GenBarrier).
// ---------------------------------------------------------------------------
template <int NumVecs, int NPES, class ReduceOp, class T = typename ReduceOp::Type>
__global__ void __launch_bounds__(256, 1)
ReduceScatterPullKernel(int myPe, cco::ccoWindow_t heapWin,
                        const T* __restrict__ input, T* __restrict__ output,
                        size_t chunkElems, uint32_t* __restrict__ groupCtr,
                        uint64_t* __restrict__ arrived) {
  const uint32_t stride4G = heapWin->stride4G;
  // In block 0's first wave every lane loads this before lane myPe posts.
  const uint64_t gen = AtomicLoad<EAgentScope>(&arrived[myPe]) & ~1ULL;
  GenBarrier<true>(arrived, gen + 1, myPe, NPES, stride4G);
  __syncthreads();

  // System scope: the caller hands output to a remote reader after the kernel,
  // so it must not linger in a local cache line.
  auto store = [output](size_t elemIdx, auto v) {
    StreamStore<ESystemScope, sizeof(v)>(output + elemIdx, v);
  };
  // Equal shards: shard myPe lives at myPe*chunkElems and is chunkElems long.
  detail::PullReduceShard<NumVecs, NPES, ReduceOp>(
      myPe, stride4G, input, store, static_cast<size_t>(myPe) * chunkElems, chunkElems);

  // A block counts in only once all its waves are done reading peer inputs.
  __syncthreads();
  if (LastBlockOut(groupCtr)) GenBarrier(arrived, gen + 2, myPe, NPES, stride4G);
}

} // namespace ccl
} // namespace mori