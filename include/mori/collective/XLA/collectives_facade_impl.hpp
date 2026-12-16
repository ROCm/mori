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
// collectives_facade_impl.hpp
//
// Out-of-line definitions for CollectivesFacade (the XLA push/pull collectives):
// the Run* enum entry points, the templated reduceScatterImpl/allReduceImpl, and
// the host-side resolveMode/resolveLogS helpers. These contain kernel-launch
// syntax and pull in the __global__ kernel headers, so they are compiled only by
// the single translation unit that defines MORI_KERNELS_IMPL (a HIP compiler) --
// e.g. the XLA device TU mori_kernels.cu.cc, or each standalone MORI example
// binary. Every other TU sees only the declarations in collectives_facade.hpp
// and links against this TU's symbols.
//
// NOTE: do not include this header directly. It is included from the bottom of
// collectives_facade.hpp, guarded by `#if defined(MORI_KERNELS_IMPL)`, and
// depends on everything that header declares (CollectivesFacade, RsMode,
// FACADE_PRINTF, the detail:: reduce helpers, VecBytes, ...).
// ===========================================================================
#pragma once

// Device compilation is restricted to gfx942 / gfx950 / gfx1250: the host pass
// and those three arches get the real kernel-launch definitions (and pull in the
// reduction-op templates SumOp/MaxOp/... from the kernel headers below). Every
// other offload arch skips the kernel headers and gets the Run* stubs in the
// #else branch, so fatbin builds do not pull SDMA/b128 device code.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx942__) || defined(__gfx950__) || \
    defined(__gfx1250__)

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include "mori/collective/XLA/all_gather_kernels.hpp"
#include "mori/collective/XLA/all_reduce_kernels.hpp"
#include "mori/collective/XLA/all_to_all_kernels.hpp"
#include "mori/collective/XLA/collective_permute_kernels.hpp"
#include "mori/collective/XLA/reduce_scatter_kernels.hpp"

// ---------------------------------------------------------------------------
// Real Run* definitions: the host pass and gfx942/gfx950/gfx1250 device compile
// land here and get the actual kernel launches. (The #else branch below stubs
// every Run* to hipErrorNotSupported for the other device arches.)
// ---------------------------------------------------------------------------

namespace mori {
namespace ccl {
namespace detail {

// The pull kernels take the peer count as a template argument so their
// per-peer register tile (M positions x NPES peers) stays in VGPRs, so the
// runtime npes has to be turned into a compile-time constant. 
template <class F>
hipError_t DispatchNpes(int npes, F&& f) {
#define FACADE_NPES_CASE(n) \
  case n:                   \
    return std::forward<F>(f)(std::integral_constant<int, n>{});
  switch (npes) {
    FACADE_NPES_CASE(2)
    FACADE_NPES_CASE(4)
    FACADE_NPES_CASE(8)
    default:
      FACADE_PRINTF("pull mode supports npes 2, 4 or 8, got %d", npes);
      return hipErrorInvalidConfiguration;
  }
#undef FACADE_NPES_CASE
}

}  // namespace detail

// Loads kept in flight per thread by PullCopySegments.
static constexpr int kPullCopyVecs = 8;

// The pull copy kernels run a fixed 16B (b128) body, valid only when every
// per-segment base is 16B-aligned. Peer pointers differ from local ones by
// multiples of 4GB, so OR-ing the byte count with the local pointers decides it.
static bool PullCopy16Aligned(uintptr_t bits) { return (bits & (VecBytes - 1)) == 0; }

// Grid for a pull copy of totalBytes in 16B units: enough blocks for
// kPullCopyVecs units per thread, capped to the CU count (the kernels spin on
// in-kernel flags, so every block must be co-resident) and MORI_CCL_MAX_NBLOCKS.
static int PullCopyBlocks(size_t totalBytes, int threads, int mpCount, int maxNBlocks) {
  const size_t perBlock = static_cast<size_t>(threads) * VecBytes * kPullCopyVecs;
  int blocks = static_cast<int>(
      std::min<size_t>((totalBytes + perBlock - 1) / perBlock, std::max(1, mpCount)));
  if (maxNBlocks > 0) blocks = std::min(blocks, maxNBlocks);
  return std::max(1, blocks);
}

auto CollectivesFacade::resolveCopyMode(size_t totalBytes, size_t pullMaxBytes) const -> RsMode {
  if (mode_ != RsMode::kAuto) return mode_;
  return totalBytes < pullMaxBytes ? RsMode::kPull : RsMode::kPush;
}

auto CollectivesFacade::resolveMode(size_t totalBytes, bool allReduce) const -> RsMode
{
  if (mode_ != RsMode::kAuto) return mode_;
  if (nPes_ != 2 && nPes_ != 4 && nPes_ != 8) return RsMode::kPush;
  size_t pullMax = kAutoPullMaxBytes;
  if (allReduce && nPes_ == 4) pullMax = kAutoPullMaxBytesAr4;
  if (!allReduce && nPes_ == 8) pullMax = kAutoPullMaxBytesRs;
  return totalBytes < pullMax ? RsMode::kPull : RsMode::kPush;
}

int CollectivesFacade::resolveLogS(size_t chunkBytes, bool allReduce) const {
  if (logS_ >= 0) return logS_;
  if (allReduce) return kAutoAllReduceLogS;
  int logS = 0;
  while (logS < kAutoMaxLogS && (chunkBytes >> (logS + 1)) >= kAutoMinSliceBytes) logS++;
  return logS;
}

// Largest slice StartSdmaScatter copies from a shard of `elems` elements at
// logS: the last slice, which absorbs the remainder of the vecSize-aligned split.
static size_t MaxPushSliceBytes(size_t elems, int logS, size_t vecSize, size_t elemBytes) {
  const size_t sliceLen = ((elems >> logS) / vecSize) * vecSize;
  return (elems - (sliceLen << logS) + sliceLen) * elemBytes;
}

// Raises logS until every push scatter slice of shards up to `elems` long fits
// one SDMA copy (kSdmaMaxCopyBytes); each slice is a single COPY_LINEAR.
// Returns -1 if even kPushMaxSlices slices do not fit.
static int FitPushLogS(int logS, size_t elems, size_t vecSize, size_t elemBytes) {
  constexpr int kMaxLogS = __builtin_ctz(kPushMaxSlices);
  while (logS < kMaxLogS && MaxPushSliceBytes(elems, logS, vecSize, elemBytes) > kSdmaMaxCopyBytes) {
    logS++;
  }
  return MaxPushSliceBytes(elems, logS, vecSize, elemBytes) > kSdmaMaxCopyBytes ? -1 : logS;
}

template <class T, class Op>
hipError_t CollectivesFacade::reduceScatterImpl(const void* input_v, void* output_v, size_t count,
                                                hipStream_t stream, int phase) {
  const T* input = static_cast<const T*>(input_v);
  T* output = static_cast<T*>(output_v);
  using ComputeT = typename detail::ReduceComputeType<T>::type;
  using ReduceOp = Op;

  // Shards are addressed in ComputeT packs, so a shard must hold whole packs.
  constexpr size_t kPack = sizeof(ComputeT) / sizeof(T);
  if (count % kPack != 0) {
    FACADE_PRINTF("ReduceScatter: count %zu must be a multiple of %zu for %zu-byte elements",
                  count, kPack, sizeof(T));
    return hipErrorInvalidValue;
  }
  const size_t chunkElems = count;
  const size_t chunkBytes = chunkElems * sizeof(T);
  // Async always pushes: only the push path splits into start and done.
  const RsMode mode =
      phase != kSync ? RsMode::kPush : resolveMode(chunkBytes * nPes_, /*allReduce=*/false);

  // The reduce runs on a compute type derived from T (float reduces as float,
  // bf16 reduces as a packed pair). Data buffers stay physically T; counts
  // passed to the kernels are in packs (kPack = sizeof(ComputeT)/sizeof(T)).
  // Round the per-shard pack count UP (ceil) so an odd bf16/f16 count keeps its
  // final straddling pack instead of truncating it; for a pack-aligned count
  // (the common case: caller guarantees count % kPack == 0) this is a no-op.
  const size_t chunkElemsC = (chunkBytes + sizeof(ComputeT) - 1) / sizeof(ComputeT);
  const size_t chunkBytesC = chunkElemsC * sizeof(ComputeT);

  // Staging is only needed by the push path; pull reads peers directly (no
  // staging). Size it by the rounded pack bytes the scatter actually copies.
  if (mode != RsMode::kPull && (nPes_ - 1) * chunkBytesC > state_.stagingBytes) {
    FACADE_PRINTF("ReduceScatter: staging too small; increase maxStagingBytes");
    return hipErrorInvalidConfiguration;
  }

  constexpr int NumVecs = 8;
  constexpr int VecSize = VecBytes / sizeof(ComputeT);
  constexpr int kThreads = 256;
  size_t totalVecs = chunkElemsC / (VecSize * NumVecs);
  int wantBlocks = static_cast<int>(std::max<size_t>(1, (totalVecs + kThreads - 1) / kThreads));
  int blocks = std::min(wantBlocks, std::max(1, state_.MP_count));
  // MORI_CCL_MAX_NBLOCKS tightens (never raises) the grid; it stays co-resident.
  if (state_.maxNBlocks > 0) blocks = std::min(blocks, state_.maxNBlocks);

  int logS = resolveLogS(chunkBytes, /*allReduce=*/false);
  const size_t maxSlicesByData = std::max<size_t>(1, chunkElemsC / VecSize);
  while (logS > 0 && (1ULL << logS) > maxSlicesByData) logS--;
  // Slicing only helps the SYNC path, where it overlaps SDMA-copy latency with
  // the reduction. 
  //if (phase != kSync) logS = 0;
  if (mode != RsMode::kPull) {
    logS = FitPushLogS(logS, chunkElemsC, VecSize, sizeof(ComputeT));
    if (logS < 0) {
      FACADE_PRINTF("ReduceScatter: shard of %zu bytes exceeds %d SDMA copies of %zu bytes",
                    chunkBytesC, kPushMaxSlices, kSdmaMaxCopyBytes);
      return hipErrorInvalidConfiguration;
    }
  }

  if (mode == RsMode::kPull) {
    // The kernel resolves peer pe's copy of `input` device-side by the same
    // flat-VA rank delta the push path uses: input + (pe - myPe)*stride4G<<32,
    // with stride4G read from heapWin_.
    return detail::DispatchNpes(nPes_, [&](auto NPES_c) {
      ReduceScatterPullKernel<NumVecs, decltype(NPES_c)::value, ReduceOp>
          <<<blocks, kThreads, 0, stream>>>(myPe_, state_.heapWin,
                                  reinterpret_cast<const ComputeT*>(input),
                                  reinterpret_cast<ComputeT*>(output), chunkElemsC,
                                  state_.groupCtr, barrierCtr_);
      return hipGetLastError();
    });
  } else if (phase == kAsyncStart) {
    // Start only: issue the SDMA scatter and exit; AsyncDone reduces.
    ReduceScatterPushStart<ComputeT><<<1, 64, 0, stream>>>(
        myPe_, nPes_, logS, chunkElemsC, devComm_, state_.heapWin,
        reinterpret_cast<const ComputeT*>(input),
        reinterpret_cast<ComputeT*>(state_.staging), barrierCtr_, arrived_);
  } else {
    // Every block loops over all S slices (no block-to-slice mapping), so the
    // grid needs no rounding to a multiple of S. blocks/logS depend only on
    // count and facade state, so a kAsyncDone launch matches its start.
    ReduceScatterPushKernel<NumVecs, ReduceOp><<<blocks, kThreads, 0, stream>>>(
        myPe_, nPes_, logS, reinterpret_cast<ComputeT*>(output),
        state_.groupCtr, chunkElemsC, devComm_, state_.heapWin,
        reinterpret_cast<const ComputeT*>(input),
        reinterpret_cast<ComputeT*>(state_.staging), barrierCtr_, arrived_,
        /*doScatter=*/phase == kSync);
  }
  return hipGetLastError();
}

template <class T, class Op>
hipError_t CollectivesFacade::reduceScatterBatchImpl(const RsBatch& calls, hipStream_t stream,
                                                     int phase) {
  using ComputeT = typename detail::ReduceComputeType<T>::type;
  constexpr int NumVecs = 8;
  constexpr int VecSize = VecBytes / sizeof(ComputeT);
  constexpr int kThreads = 256;

  // Counts become ComputeT packs (rounded up, as in reduceScatterImpl), and
  // entry e's npes-1 staging slots get their own kDefAlign-aligned region.
  RsBatch batch = calls;
  size_t stagingEnd = 0, maxElemsC = 0;
  for (int e = 0; e < batch.n; e++) {
    auto& en = batch.p[e];
    en.elems = (en.elems * sizeof(T) + sizeof(ComputeT) - 1) / sizeof(ComputeT);
    en.stagingOfs = (stagingEnd + kDefAlign - 1) & ~(kDefAlign - 1);
    stagingEnd = en.stagingOfs + (nPes_ - 1) * en.elems * sizeof(ComputeT);
    maxElemsC = std::max(maxElemsC, en.elems);
  }
  if (stagingEnd > state_.stagingBytes) {
    FACADE_PRINTF("ReduceScatter: batch of %d needs %zu staging bytes but only %zu are "
                  "available; increase maxStagingBytes (batches are never split)",
                  batch.n, stagingEnd, state_.stagingBytes);
    for (int e = 0; e < batch.n; e++) {
      const size_t shardBytes = batch.p[e].elems * sizeof(ComputeT);
      FACADE_PRINTF("  entry %d: shard %zu bytes, staging %zu bytes at offset %zu", e,
                    shardBytes, (nPes_ - 1) * shardBytes, batch.p[e].stagingOfs);
    }
    return hipErrorInvalidConfiguration;
  }

  const size_t totalVecs = maxElemsC / (VecSize * NumVecs);
  int wantBlocks = static_cast<int>(std::max<size_t>(1, (totalVecs + kThreads - 1) / kThreads));
  int blocks = std::min(wantBlocks, std::max(1, state_.MP_count));
  if (state_.maxNBlocks > 0) blocks = std::min(blocks, state_.maxNBlocks);

  auto* staging = reinterpret_cast<ComputeT*>(state_.staging);
  if (phase == kAsyncStart) {
    ReduceScatterBatchPushKernel<kAsyncStart, NumVecs, Op><<<1, 64, 0, stream>>>(
        myPe_, nPes_, batch, state_.groupCtr, devComm_, state_.heapWin, staging, barrierCtr_,
        arrived_);
  } else if (phase == kAsyncDone) {
    ReduceScatterBatchPushKernel<kAsyncDone, NumVecs, Op><<<blocks, kThreads, 0, stream>>>(
        myPe_, nPes_, batch, state_.groupCtr, devComm_, state_.heapWin, staging, barrierCtr_,
        arrived_);
  } else {
    ReduceScatterBatchPushKernel<kSync, NumVecs, Op><<<blocks, kThreads, 0, stream>>>(
        myPe_, nPes_, batch, state_.groupCtr, devComm_, state_.heapWin, staging, barrierCtr_,
        arrived_);
  }
  return hipGetLastError();
}

// MORI_ENABLE_ASYNC gates the async collective path: async is on by default and
// MORI_ENABLE_ASYNC=0 forces every async collective to run synchronously.
bool AsyncEnabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("MORI_ENABLE_ASYNC");
    return e == nullptr || e[0] != '0';
  }();
  return enabled;
}

// Enum entry point: dispatch (dt, op) to reduceScatterImpl for F32/BF16/F16/S32/S64/U8
// and all four reduction ops.
hipError_t CollectivesFacade::RunReduceScatter(const void* input, void* output, size_t count,
                                               DataType dt, ReduceOpKind op, hipStream_t stream,
                                               bool isAsync) {
  isAsync = isAsync && AsyncEnabled();
  if (groupDepth_ == 0) {
    return runReduceScatter(input, output, count, dt, op, stream, isAsync);
  }
  // Every batch entry must emit a copy and its completion signal.
  if (count == 0) return hipSuccess;

  // Inside a group: collect into the batch, issued when the group flushes it.
  // The pack check runs here so a bad call fails at its own call site.
  hipError_t err = detail::DispatchReduceType(dt, [&](auto typeTag) -> hipError_t {
    using T = decltype(typeTag);
    constexpr size_t kPack = sizeof(typename detail::ReduceComputeType<T>::type) / sizeof(T);
    if (count % kPack != 0) {
      FACADE_PRINTF("ReduceScatter: count %zu must be a multiple of %zu for %zu-byte elements",
                    count, kPack, sizeof(T));
      return hipErrorInvalidValue;
    }
    return hipSuccess;
  });
  if (err != hipSuccess) return err;
  RsGroup& g = rsGroup_;
  if (g.batch.n > 0 && (g.stream != stream || g.isAsync != isAsync)) {
    FACADE_PRINTF("ReduceScatter: grouped reduce-scatters disagree (async %d/%d, or stream)",
                  g.isAsync, isAsync);
    return hipErrorInvalidValue;
  }
  // The batched kernel is per type and op, so another dt/op starts a new batch.
  if (g.batch.n == 0 || g.batch.n == RsBatch::Size || g.dt != dt || g.op != op) {
    err = deferAsync([this](bool a) {
      const RsGroup batch = std::exchange(rsGroup_, RsGroup{});
      return launchReduceScatterBatch(batch, a && batch.isAsync);
    });
    if (err != hipSuccess) return err;
    g.dt = dt;
    g.op = op;
    g.stream = stream;
    g.isAsync = isAsync;
  }
  g.batch.p[g.batch.n++] = {.input = input, .output = output, .elems = count, .stagingOfs = 0};
  return hipSuccess;
}

hipError_t CollectivesFacade::launchReduceScatterBatch(const RsGroup& g, bool isAsync) {
  if (g.batch.n == 1) {
    const auto& en = g.batch.p[0];
    return runReduceScatter(en.input, en.output, en.elems, g.dt, g.op, g.stream, isAsync);
  }
  const int phase = isAsync ? kAsyncStart : kSync;
  hipError_t err = detail::DispatchReduceType(g.dt, [&](auto typeTag) {
    using T = decltype(typeTag);
    return detail::DispatchReduceOp<T>(g.op, [&](auto reduceOp) {
      return this->reduceScatterBatchImpl<T, decltype(reduceOp)>(g.batch, g.stream, phase);
    });
  });
  if (isAsync && err == hipSuccess) {
    pending_ = {AsyncOp::kReduceScatterBatch};
    pending_.dt = g.dt;
    pending_.reduceOp = g.op;
    pending_.batch = g.batch;
  }
  return err;
}

hipError_t CollectivesFacade::runReduceScatter(const void* input, void* output, size_t count,
                                               DataType dt, ReduceOpKind op, hipStream_t stream,
                                               bool isAsync) {
  const int phase = isAsync ? kAsyncStart : kSync;
  auto go = [=](auto typeTag) {
    using T = decltype(typeTag);
    return detail::DispatchReduceOp<T>(op, [=](auto reduceOp) {
      using Op = decltype(reduceOp);
      return this->reduceScatterImpl<T, Op>(input, output, count, stream, phase);
    });
  };
  hipError_t err = detail::DispatchReduceType(dt, go);
  if (isAsync && err == hipSuccess) {
    pending_ = {AsyncOp::kReduceScatter};
    pending_.input = input;
    pending_.output = output;
    pending_.count = count;
    pending_.dt = dt;
    pending_.reduceOp = op;
  }
  return err;
}

template <class T, class Op>
hipError_t CollectivesFacade::allReduceImpl(const void* input_v, void* output_v, size_t numElems,
                                            hipStream_t stream) {
  const T* input = static_cast<const T*>(input_v);
  T* output = static_cast<T*>(output_v);
  using ComputeT = typename detail::ReduceComputeType<T>::type;
  using ReduceOp = Op;

  // 16B-aligned uniform shard STRIDE. Ceil-divide by nPes_ BEFORE the 16B
  // round-up so chunkBytes*nPes_ >= msgBytes always (floor would drop up to
  // nPes_-1 bytes the round-up may not recover -- e.g. msgBytes/nPes_ already
  // 16B). The last active PE's shard is shorter; both pull and push tile
  // [0, msgBytes) exactly with this, avoiding the old numElems/nPes_ truncation.
  const size_t msgBytes = numElems * sizeof(T);
  const size_t chunkBytes = ((msgBytes + nPes_ - 1) / nPes_ + 15) & ~15ULL;
  const size_t myOfs = chunkBytes * myPe_;
  const size_t myBytes = msgBytes <= myOfs ? 0 : std::min(chunkBytes, msgBytes - myOfs);
  RsMode mode = resolveMode(chunkBytes * nPes_, /*allReduce=*/true);

  // Shard sizes in ComputeT packs. strideElemsC is the uniform stride (16B is a
  // whole number of packs); myElemsC rounds my own length UP to a whole pack so
  // the final straddling pack (last real elem + <=1 pad past numElems) is
  // processed, not dropped. The pad write stays inside my 16B stride slot and
  // relies on allocations being padded to a 4B multiple (symmetric heap rounds
  // up); totalElemsC is the whole-message pack count for the push shard split.
  const size_t strideElemsC = chunkBytes / sizeof(ComputeT);
  const size_t totalElemsC = (msgBytes + sizeof(ComputeT) - 1) / sizeof(ComputeT);

  // Push's barrier/broadcast handshake counts all nPes_ PEs and assumes each
  // owns a non-empty shard. When the 16B shard rounding leaves fewer shards
  // than PEs (tiny messages), some PEs would be idle and deadlock waiting for a
  // scatter that never comes, so fall back to pull (which idles empty PEs via
  // barriers only). This only triggers below ~nPes_ packs of data.
  const size_t activePes = (totalElemsC + strideElemsC - 1) / strideElemsC;
  if (activePes < static_cast<size_t>(nPes_)) {
    mode = RsMode::kPull;
  }
  // Push stages through peer-writable scratch sized by the max (full) shard.
  // chunkBytes is the stride in bytes (16B-aligned == strideElemsC packs).
  if (mode != RsMode::kPull && (nPes_ - 1) * chunkBytes > state_.stagingBytes) {
    FACADE_PRINTF("AllReduce: staging too small; increase maxStagingBytes");
    return hipErrorInvalidConfiguration;
  }

  constexpr int NumVecs = 8, VecSize = VecBytes / sizeof(ComputeT);
  constexpr int kThreads = 256;
  size_t totalVecs = strideElemsC / (VecSize * NumVecs);
  int wantBlocks = static_cast<int>(std::max<size_t>(1, (totalVecs + kThreads - 1) / kThreads));
  // Cap the grid to the SM count so all blocks are co-resident: push needs it
  // for the multi-producer broadcast submitPacket ordering, pull for the
  // entry go-flag spin.
  int blocks = std::min(wantBlocks, std::max(1, state_.MP_count));
  // MORI_CCL_MAX_NBLOCKS tightens (never raises) the grid; it stays co-resident.
  if (state_.maxNBlocks > 0) blocks = std::min(blocks, state_.maxNBlocks);

  if (mode == RsMode::kPull) {
    const size_t myElemsC = (myBytes + sizeof(ComputeT) - 1) / sizeof(ComputeT);
    // Fused pull: reduce my shard straight off the peers' inputs and fan the
    // result out to every peer, in one pass. Leading PEs get full stride shards,
    // one boundary PE the remainder, trailing PEs idle (myElemsC==0, barriers
    // only). No SDMA/staging; entry+exit GenBarrier rounds on barrierCtr.
    return detail::DispatchNpes(nPes_, [&](auto NPES_c) {
      AllReducePullKernel<NumVecs, decltype(NPES_c)::value, ReduceOp>
          <<<blocks, kThreads, 0, stream>>>(myPe_, state_.heapWin,
                                            reinterpret_cast<const ComputeT*>(input),
                                            reinterpret_cast<ComputeT*>(output),
                                            strideElemsC, myElemsC,
                                            state_.groupCtr, barrierCtr_);
      return hipGetLastError();
    });
  }

  // Sliced push reduce-scatter + pipelined per-slice broadcast, all in one kernel.
  // Every block loops over all S slices; the grid needs no rounding to S.
  // Clamp the slice count by the SMALLEST active shard so no slice is empty (the
  // receiver still waits on all S slices).
  const size_t minShardC =
      std::min(strideElemsC, totalElemsC - (nPes_ - 1) * strideElemsC);

  int logS = resolveLogS(chunkBytes, /*allReduce=*/true);
  const size_t maxSlicesByData = std::max<size_t>(1, minShardC / VecSize);
  while (logS > 0 && (1ULL << logS) > maxSlicesByData) logS--;
  // Both shard lengths: the shorter last shard splits on its own slice length.
  logS = FitPushLogS(logS, strideElemsC, VecSize, sizeof(ComputeT));
  if (logS >= 0) logS = FitPushLogS(logS, minShardC, VecSize, sizeof(ComputeT));
  if (logS < 0) {
    FACADE_PRINTF("AllReduce: shard of %zu bytes exceeds %d SDMA copies of %zu bytes",
                  chunkBytes, kPushMaxSlices, kSdmaMaxCopyBytes);
    return hipErrorInvalidConfiguration;
  }

  // input/output/staging all live in the static heap (heapWin_); the kernel
  // derives each intra-heap offset from the raw pointer via ccoGetLocalPtr.
  AllReducePushKernel<NumVecs, ReduceOp><<<blocks, kThreads, 0, stream>>>(
        myPe_, nPes_, logS, reinterpret_cast<const ComputeT*>(input),
        reinterpret_cast<ComputeT*>(output), state_.groupCtr, strideElemsC, totalElemsC,
        devComm_, reinterpret_cast<ComputeT*>(state_.staging), state_.heapWin,
        barrierCtr_, arrived_);
  return hipGetLastError();
}

// Enum entry point: dispatch (dt, op) to allReduceImpl for F32/BF16/F16/S32/S64/U8
// and all four reduction ops.
hipError_t CollectivesFacade::RunAllReduce(const void* input, void* output, size_t numElems,
                                           DataType dt, ReduceOpKind op, hipStream_t stream,
                                           bool /*isAsync*/) {
  auto go = [&](auto typeTag) {
    using T = decltype(typeTag);
    return detail::DispatchReduceOp<T>(op, [&](auto reduceOp) {
      using Op = decltype(reduceOp);
      return this->allReduceImpl<T, Op>(input, output, numElems, stream);
    });
  };
  return detail::DispatchReduceType(dt, go);
}

hipError_t CollectivesFacade::RunAllGather(const void* input, void* output, size_t chunkBytes,
                                           hipStream_t stream, bool isAsync) {
  isAsync = isAsync && AsyncEnabled();
  // Every tuple entry must emit a copy: the completion signal trails the last one.
  if (chunkBytes == 0) return hipSuccess;
  if (groupDepth_ == 0) {
    AllGatherGroup g;
    g.tuple.p[0] = {.send = input, .recv = output, .bytes = chunkBytes};
    g.tuple.n = 1;
    g.stream = stream;
    return launchAllGather(g, isAsync);
  }

  // Inside a group: collect into the tuple, issued when the group flushes it.
  // A full tuple is flushed by registering the next one (deferAsync runs the
  // held flush synchronously first, which empties agGroup_).
  AllGatherGroup& g = agGroup_;
  if (g.tuple.n > 0 && (g.stream != stream || g.isAsync != isAsync)) {
    FACADE_PRINTF("AllGather: grouped all-gathers disagree (async %d/%d, or stream)",
                  g.isAsync, isAsync);
    return hipErrorInvalidValue;
  }
  if (g.tuple.n == 0 || g.tuple.n == CopyTuple::Size) {
    hipError_t err = deferAsync([this](bool a) {
      const AllGatherGroup tuple = std::exchange(agGroup_, AllGatherGroup{});
      return launchAllGather(tuple, a && tuple.isAsync);
    });
    if (err != hipSuccess) return err;
    g.stream = stream;
    g.isAsync = isAsync;
  }
  g.tuple.p[g.tuple.n++] = {.send = input, .recv = output, .bytes = chunkBytes};
  return hipSuccess;
}

hipError_t CollectivesFacade::launchAllGather(const AllGatherGroup& g, bool isAsync) {
  constexpr int kThreads = 64;
  const CopyTuple& tuple = g.tuple;
  hipStream_t stream = g.stream;
  if (isAsync) {
    // Start only: issue the SDMA scatter and exit; AsyncDone waits for it.
    AllGatherPushKernel<kAsyncStart><<<1, kThreads, 0, stream>>>(myPe_, nPes_, tuple,
                                     devComm_, state_.heapWin, barrierCtr_, arrived_);
    hipError_t err = hipGetLastError();
    if (err == hipSuccess) pending_ = {AsyncOp::kAllGather};
    return err;
  }
  // A tuple always pushes.
  const void* input = tuple.p[0].send;
  void* output = tuple.p[0].recv;
  const size_t chunkBytes = tuple.p[0].bytes;
  const size_t totalBytes = chunkBytes * nPes_;
  // Pull needs every peer slot (output + peer*chunkBytes) 16B-aligned, i.e.
  // chunkBytes and both bases 16B-aligned; otherwise fall through to push.
  const uintptr_t bits = chunkBytes/* | reinterpret_cast<uintptr_t>(input) |
                         reinterpret_cast<uintptr_t>(output)*/;
  if (tuple.n == 1 && resolveCopyMode(totalBytes, kAutoPullMaxBytesAg) == RsMode::kPull &&
      PullCopy16Aligned(bits) && PullNpesSupported(nPes_)) {
    constexpr int kPullThreads = 256;
    const int blocks =
        PullCopyBlocks(totalBytes, kPullThreads, state_.MP_count, state_.maxNBlocks);
    // Peer-interleaved kernels for the supported peer counts (NPES divides
    // kPullCopyVecs), so all NPES XGMI read links run concurrently. The gate
    // above guarantees nPes_ is 2/4/8, so DispatchNpes never hits its default.
    return detail::DispatchNpes(nPes_, [&](auto NPES_c) {
      AllGatherPullKernel<decltype(NPES_c)::value, kPullCopyVecs><<<blocks, kPullThreads, 0, stream>>>(
          myPe_, nPes_, state_.heapWin, input, output, chunkBytes, state_.groupCtr,
          barrierCtr_);
      return hipGetLastError();
    });
  }
  // Single block: SDMA pushes every entry's shard to every peer's output[myPe]
  // slot (+ self).
  AllGatherPushKernel<kSync><<<1, kThreads, 0, stream>>>(myPe_, nPes_, tuple,
                                     devComm_, state_.heapWin, barrierCtr_, arrived_);
  return hipGetLastError();
}

hipError_t CollectivesFacade::AsyncDone(hipStream_t stream) {
  const PendingAsync p = pending_;
  pending_ = {};
  constexpr int kThreads = 64;
  // Only the reduce-scatter done phase reads buffer / size arguments.
  switch (p.op) {
    case AsyncOp::kNone:
      return hipSuccess;
    case AsyncOp::kAllGather:
      AllGatherPushKernel<kAsyncDone><<<1, kThreads, 0, stream>>>(myPe_, nPes_, CopyTuple{},
                       devComm_, state_.heapWin, barrierCtr_, arrived_);
      break;
    case AsyncOp::kAllToAll:
      AllToAllPushKernel<kAsyncDone><<<1, kThreads, 0, stream>>>(myPe_, nPes_, AddressPairs{}, 0,
                       devComm_, state_.heapWin, barrierCtr_, arrived_);
      break;
    case AsyncOp::kRaggedAllToAll:
      RaggedAllToAllPushKernel<kAsyncDone><<<1, kThreads, 0, stream>>>(myPe_, nPes_, nullptr,
                       nullptr, nullptr, nullptr, nullptr, 0, 0, devComm_, state_.heapWin,
                       barrierCtr_, arrived_);
      break;
    case AsyncOp::kPermute:
      CollectivePermutePushKernel<kAsyncDone><<<1, kThreads, 0, stream>>>(
                       p.npes, p.dstPe, p.srcPe, CopyTuple{}, state_.devComm,
                       state_.heapWin, state_.permuteCtr, state_.permuteNum);
      break;
    case AsyncOp::kReduceScatter:
      // Redo the start's dispatch: the done kernel is per type and op.
      return detail::DispatchReduceType(p.dt, [&](auto typeTag) {
        using T = decltype(typeTag);
        return detail::DispatchReduceOp<T>(p.reduceOp, [&](auto reduceOp) {
          return this->reduceScatterImpl<T, decltype(reduceOp)>(p.input, p.output, p.count,
                                                                stream, kAsyncDone);
        });
      });
    case AsyncOp::kReduceScatterBatch:
      return detail::DispatchReduceType(p.dt, [&](auto typeTag) {
        using T = decltype(typeTag);
        return detail::DispatchReduceOp<T>(p.reduceOp, [&](auto reduceOp) {
          return this->reduceScatterBatchImpl<T, decltype(reduceOp)>(p.batch, stream,
                                                                     kAsyncDone);
        });
      });
  }
  return hipGetLastError();
}

hipError_t CollectivesFacade::RunAllToAll(const AddressVector& addrs, size_t chunkBytes,
                                          hipStream_t stream, bool isAsync) {
  isAsync = isAsync && AsyncEnabled();
  // The push path must emit a copy per peer: the completion signal trails it.
  if (chunkBytes == 0) return hipSuccess;
  if (isAsync && groupDepth_ > 0) {
    return deferAsync([this, addrs, chunkBytes, stream](bool a) {
      return RunAllToAll(addrs, chunkBytes, stream, a);
    });
  }
  assert(static_cast<int>(addrs.size()) == nPes_ && "addrs size must equal npes");
  // The endpoints travel in the launch's kernel arguments, so a later call (or
  // a graph replay) cannot change the pointers a queued launch reads.
  AddressPairs pairs{};
  for (int p = 0; p < nPes_; ++p) {
    pairs.p[p].source = addrs[p].first;
    pairs.p[p].dest = addrs[p].second;
  }

  constexpr int kThreads = 64;
  if (isAsync) {
    // Start only: issue the SDMA scatter and exit; AsyncDone waits for it.
    AllToAllPushKernel<kAsyncStart><<<1, kThreads, 0, stream>>>(myPe_, nPes_,
                      pairs, chunkBytes, devComm_,
                      state_.heapWin, barrierCtr_, arrived_);
    hipError_t err = hipGetLastError();
    if (err == hipSuccess) pending_ = {AsyncOp::kAllToAll};
    return err;
  }

  const size_t totalBytes = chunkBytes * nPes_;
  uintptr_t bits = chunkBytes;
  // for (int p = 0; p < nPes_; ++p) {
  //   bits |= reinterpret_cast<uintptr_t>(addrs[p].first) |
  //           reinterpret_cast<uintptr_t>(addrs[p].second);
  // }
  // Pull needs every send/recv slot 16B-aligned; otherwise fall through to push.
  if (resolveCopyMode(totalBytes, kAutoPullMaxBytesA2a) == RsMode::kPull &&
      PullCopy16Aligned(bits) && PullNpesSupported(nPes_)) {
    constexpr int kPullThreads = 256;
    const int blocks =
        PullCopyBlocks(totalBytes, kPullThreads, state_.MP_count, state_.maxNBlocks);
    // Peer-interleaved kernels for the supported peer counts (NPES divides
    // kPullCopyVecs), so all NPES XGMI read links run concurrently. The gate
    // above guarantees nPes_ is 2/4/8, so DispatchNpes never hits its default.
    return detail::DispatchNpes(nPes_, [&](auto NPES_c) {
      AllToAllPullKernel<decltype(NPES_c)::value, kPullCopyVecs><<<blocks, kPullThreads, 0, stream>>>(
          myPe_, nPes_, state_.heapWin, pairs, chunkBytes, state_.groupCtr,
          barrierCtr_);
      return hipGetLastError();
    });
  }
  // Single block: SDMA pushes each send slot p to peer p's recv slot (+ self).
  AllToAllPushKernel<kSync><<<1, kThreads, 0, stream>>>(myPe_, nPes_, 
                    pairs, chunkBytes, devComm_,
                    state_.heapWin, barrierCtr_, arrived_);
  return hipGetLastError();
}

hipError_t CollectivesFacade::RunRaggedAllToAll(const void* input, void* output,
                                                const int64_t* inOffs, const int64_t* sendSizes,
                                                const int64_t* outOffs, int numUpdates,
                                                size_t rowBytes, hipStream_t stream,
                                                bool isAsync) {
  if (numUpdates < 1 || numUpdates > kRaggedMaxUpdates) {
    return hipErrorInvalidValue;
  }
  isAsync = isAsync && AsyncEnabled();
  if (isAsync && groupDepth_ > 0) {
    return deferAsync([=](bool a) {
      return RunRaggedAllToAll(input, output, inOffs, sendSizes, outOffs, numUpdates,
                               rowBytes, stream, a);
    });
  }
  // 4 issue lanes per peer: nPes_ <= kCCLMaxPeers fills at most one wave.
  constexpr int kThreads = 64;
  static_assert(kCCLMaxPeers * 4 <= kThreads);
  if (isAsync) {
    RaggedAllToAllPushKernel<kAsyncStart><<<1, kThreads, 0, stream>>>(myPe_, nPes_, input,
                      output, inOffs, sendSizes, outOffs, numUpdates, rowBytes, devComm_,
                      state_.heapWin, barrierCtr_, arrived_);
    hipError_t err = hipGetLastError();
    if (err == hipSuccess) pending_ = {AsyncOp::kRaggedAllToAll};
    return err;
  }
  RaggedAllToAllPushKernel<kSync><<<1, kThreads, 0, stream>>>(myPe_, nPes_, input, output,
                    inOffs, sendSizes, outOffs, numUpdates, rowBytes, devComm_,
                    state_.heapWin, barrierCtr_, arrived_);
  return hipGetLastError();
}

hipError_t CollectivesFacade::RunBarrier(hipStream_t stream) {
  return hipErrorNotSupported;
}

hipError_t CollectivesFacade::RunSend(const void* /*sendBuf*/, size_t /*numBytes*/,
                                      int /*peer*/, hipStream_t /*stream*/,
                                      bool /*isAsync*/) {
  // TODO: dummy placeholder; real P2P send push kernel goes here.
  return hipErrorNotSupported;
}

hipError_t CollectivesFacade::RunRecv(void* /*recvBuf*/, size_t /*numBytes*/,
                                      int /*peer*/, hipStream_t /*stream*/,
                                      bool /*isAsync*/) {
  // TODO: dummy placeholder; real P2P recv kernel goes here.
  return hipErrorNotSupported;
}

hipError_t CollectivesFacade::RunCollectivePermute(const void* sendBuf, void* recvBuf,
                                                   size_t numBytes, int srcPe,
                                                   const std::vector<int>& dstPes,
                                                   hipStream_t stream, bool isAsync) {
  isAsync = isAsync && AsyncEnabled();
  if (dstPes.size() > 1) {
    FACADE_PRINTF("CollectivePermute: unsupported dstPes.size()=%zu", dstPes.size());
    return hipErrorNotSupported;
  }
  // Empty dstPes: receive-only rank (nobody receives from us).
  const int dstPe = dstPes.empty() ? -1 : dstPes[0];
  // Every tuple entry must emit a copy: the completion signal trails the last one.
  if ((dstPe < 0 && srcPe < 0) || numBytes == 0) {
    return hipSuccess;
  }
  if (dstPe >= nPes_ || srcPe >= nPes_) {
    FACADE_PRINTF("CollectivePermute: peer out of range (src=%d, dst=%d, npes=%d)", srcPe,
                  dstPe, nPes_);
    return hipErrorInvalidValue;
  }

  if (groupDepth_ == 0) {
    PermuteGroup g;
    g.tuple.p[0] = {.send = sendBuf, .recv = recvBuf, .bytes = numBytes};
    g.tuple.n = 1;
    g.srcPe = srcPe;
    g.dstPe = dstPe;
    g.stream = stream;
    return launchPermute(g, isAsync);
  }

  // Inside a group: collect into the tuple, issued when the group flushes it.
  // A full tuple is flushed by registering the next one (deferAsync runs the
  // held flush synchronously first, which empties permGroup_).
  PermuteGroup& g = permGroup_;
  if (g.tuple.n > 0 && (g.srcPe != srcPe || g.dstPe != dstPe || g.stream != stream ||
                        g.isAsync != isAsync)) {
    FACADE_PRINTF("CollectivePermute: grouped permutes disagree (src %d/%d, dst %d/%d, "
                  "async %d/%d, or stream)", g.srcPe, srcPe, g.dstPe, dstPe, g.isAsync,
                  isAsync);
    return hipErrorInvalidValue;
  }
  if (g.tuple.n == 0 || g.tuple.n == CopyTuple::Size) {
    hipError_t err = deferAsync([this](bool a) {
      const PermuteGroup tuple = std::exchange(permGroup_, PermuteGroup{});
      return launchPermute(tuple, a && tuple.isAsync);
    });
    if (err != hipSuccess) return err;
    g.srcPe = srcPe;
    g.dstPe = dstPe;
    g.stream = stream;
    g.isAsync = isAsync;
  }
  g.tuple.p[g.tuple.n++] = {.send = sendBuf, .recv = recvBuf, .bytes = numBytes};
  return hipSuccess;
}

hipError_t CollectivesFacade::launchPermute(const PermuteGroup& g, bool isAsync) {
  const CopyTuple& tuple = g.tuple;
  hipStream_t stream = g.stream;
  // The permute kernels address peers by global LSA rank (heapWin->lsaRank) with
  // the unshifted devComm, so map the communicator-local ranks to global PEs.
  const int dstPe = g.dstPe >= 0 ? g.dstPe + peBase_ : -1;
  const int srcPe = g.srcPe >= 0 ? g.srcPe + peBase_ : -1;
  const int npes = peBase_ + nPes_;
  constexpr int kThreads = 64;
  if (isAsync) {
    // Start only: issue the SDMA copies and exit; AsyncDone waits for them.
    CollectivePermutePushKernel<kAsyncStart><<<1, kThreads, 0, stream>>>(
                npes, dstPe, srcPe, tuple, state_.devComm, state_.heapWin,
                state_.permuteCtr, state_.permuteNum);
    hipError_t err = hipGetLastError();
    if (err == hipSuccess) pending_ = {AsyncOp::kPermute, npes, dstPe, srcPe};
    return err;
  }
  // A tuple always pushes. Pull needs the buffer bases 16B-aligned; the
  // kernel's byte tail covers a non-16B numBytes, so the size is not part of
  // the gate. Else fall to push.
  const uintptr_t bits =
      reinterpret_cast<uintptr_t>(tuple.p[0].send) | reinterpret_cast<uintptr_t>(tuple.p[0].recv);
  if (resolveCopyMode(tuple.p[0].bytes, kAutoPullMaxBytesPermute) == RsMode::kPull &&
      PullCopy16Aligned(bits) && tuple.n == 1) {
    constexpr int kPullThreads = 256;
    // A send-only rank copies nothing: one block runs the handshake.
    const int blocks =
        srcPe < 0 ? 1
                  : PullCopyBlocks(tuple.p[0].bytes, kPullThreads, state_.MP_count,
                                   state_.maxNBlocks);
    CollectivePermutePullKernel<kPullCopyVecs><<<blocks, kPullThreads, 0, stream>>>(
        npes, dstPe, srcPe, state_.heapWin, tuple.p[0].send, tuple.p[0].recv, tuple.p[0].bytes,
        state_.permuteCtr, state_.permuteNum, state_.groupCtr);
    return hipGetLastError();
  }
  CollectivePermutePushKernel<kSync><<<1, kThreads, 0, stream>>>(
                npes, dstPe, srcPe, tuple, state_.devComm, state_.heapWin,
                state_.permuteCtr, state_.permuteNum);
  return hipGetLastError();
}

hipError_t CollectivesFacade::RunQuiet(hipStream_t /*stream*/) {
  // TODO: dummy placeholder; real quiet/drain goes here.
  return hipSuccess;
}

hipError_t CollectivesFacade::RunFence() {
  // TODO: dummy placeholder; real device fence goes here.
  return hipSuccess;
}

}  // namespace ccl
}  // namespace mori

#else // !__HIP_DEVICE_COMPILE__ || __gfx942__ || __gfx950__ || __gfx1250__

namespace mori {
namespace ccl {

hipError_t CollectivesFacade::RunReduceScatter(const void*, void*, size_t, DataType, ReduceOpKind,
                                               hipStream_t, bool) {
  return hipErrorNotSupported;
}
hipError_t CollectivesFacade::RunAllReduce(const void*, void*, size_t, DataType, ReduceOpKind,
                                           hipStream_t, bool) {
  return hipErrorNotSupported;
}
hipError_t CollectivesFacade::RunAllGather(const void*, void*, size_t, hipStream_t, bool) {
  return hipErrorNotSupported;
}
hipError_t CollectivesFacade::AsyncDone(hipStream_t) { return hipErrorNotSupported; }
hipError_t CollectivesFacade::RunAllToAll(const AddressVector&, size_t, hipStream_t, bool) {
  return hipErrorNotSupported;
}
hipError_t CollectivesFacade::RunBarrier(hipStream_t) { return hipErrorNotSupported; }
hipError_t CollectivesFacade::RunSend(const void*, size_t, int, hipStream_t, bool) {
  return hipErrorNotSupported;
}
hipError_t CollectivesFacade::RunRecv(void*, size_t, int, hipStream_t, bool) {
  return hipErrorNotSupported;
}
hipError_t CollectivesFacade::RunCollectivePermute(const void*, void*, size_t, int,
                                                   const std::vector<int>&, hipStream_t, bool) {
  return hipErrorNotSupported;
}
hipError_t CollectivesFacade::RunQuiet(hipStream_t) { return hipErrorNotSupported; }
hipError_t CollectivesFacade::RunFence() { return hipErrorNotSupported; }

}  // namespace ccl
}  // namespace mori

#endif // !__HIP_DEVICE_COMPILE__ || __gfx942__ || __gfx950__ || __gfx1250__
