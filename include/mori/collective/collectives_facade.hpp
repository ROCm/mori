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
// collectives_facade.hpp
//
// Header-only central facade for the XLA push/pull collectives. It owns the
// per-device staging buffer (symmetric heap) and the per-slice group counters,
// and exposes Run* entry points that hoist all the host-side sizing/launch
// logic (block count, slice count, push/pull mode) that used to be duplicated
// in each test.
//
// CollectivesFacade is a per-device singleton, mirroring ShmemStatesSingleton
// (one slot per GPU, indexed by hipGetDevice(); the SPMT contract is one thread
// per GPU so each slot is accessed serially by its owning thread -- no lock).
//
// Fully header-only on purpose: all MORI device code (the templated __global__
// kernels) is compiled only by the translation unit that includes this header,
// so no MORI .cpp ever needs device compilation (keeps the Bazel/XLA wiring
// simple -- headers are enough).
// ===========================================================================
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include "mori/cco/cco.hpp"                  // ccoComm / ccoWindow_t
#include "mori/application/memory/va_manager.hpp"  // HeapVAManager
#include "mori/application/utils/check.hpp"  // HIP_RUNTIME_CHECK
#include "mori/core/utils/utils.hpp"         // MORI_UNLIKELY

#include "mori/collective/XLA/reduce_ops.hpp"
#include "mori/collective/XLA/collectives_common.hpp"

#define FACADE_PRINTF(fmt, ...) \
      std::fprintf(stderr, "CollectivesFacade: " fmt "\n", ##__VA_ARGS__)
namespace mori {
namespace ccl {

class CollectivesFacade {

 public:
  // Push/pull algorithm selection for every collective (reduce-scatter,
  // all-reduce, all-gather, all-to-all, collective-permute; default auto: pull
  // or push chosen per call by message size). Env overrides read in
  // Create: MORI_CCL_FORCE_PUSH_N_SLICES=<S> (a power of two in {1,2,4,8})
  // forces push mode and pins the slice count, <=0/unset means no preference,
  // anything else is an error; MORI_CCL_FORCE_PULL!=0 forces pull (npes 4 or 8).
  // Set at runtime via SetReduceMode(); the push slice count via
  // SetPushLogSlices() (-1 = auto). MORI_CCL_MAX_NBLOCKS caps the launch grid
  // (default 128; <= 0 = no cap, use the full CU count).
  enum class RsMode { kPush, kPull, kAuto };

  static constexpr size_t kDefAlign = 256;
  // Auto tuning: pull wins below kAutoPullMaxBytes of total input, except
  // 8-PE reduce-scatter (kAutoPullMaxBytesRs) and 4-PE all-reduce
  // (kAutoPullMaxBytesAr4), which cross over earlier (pull is only
  // instantiated for npes 4 and 8); push reduce-scatter keeps each slice
  // >= kAutoMinSliceBytes with at most 1<<kAutoMaxLogS slices; push all-reduce
  // always uses 1<<kAutoAllReduceLogS slices.
  static constexpr size_t kAutoPullMaxBytes = 32ull << 20;
  static constexpr size_t kAutoPullMaxBytesRs = 24ull << 20;
  static constexpr size_t kAutoPullMaxBytesAr4 = 16ull << 20;
  static constexpr size_t kAutoMinSliceBytes = 8ull << 20;
  static constexpr int kAutoMaxLogS = 2;
  static constexpr int kAutoAllReduceLogS = 1;
  // Auto tuning of the copy collectives: pull below these total byte counts
  // (all-gather/all-to-all: npes*chunkBytes, permute: numBytes).
  static constexpr size_t kAutoPullMaxBytesAg = 4ull << 20;
  static constexpr size_t kAutoPullMaxBytesA2a = 4ull << 20;
  static constexpr size_t kAutoPullMaxBytesPermute = 1536ull << 10;

  // Per-peer all-to-all endpoints: addrs[p] = {chunk sent to peer p, recv slot
  // for sender p}. The facade copies these into the launch's kernel arguments.
  using AddressVector = std::vector<std::pair<const void*, void*>>;

  CollectivesFacade(const CollectivesFacade&) = delete;
  CollectivesFacade& operator=(const CollectivesFacade&) = delete;

  // This device's rank within the (sub-)communicator, the communicator size,
  // and the global PE of rank 0 and PE stride (rank r is PE
  // PeBase() + r * PeStride()).
  int MyPe() const { return myPe_; }
  int NumPes() const { return nPes_; }
  int PeBase() const { return peBase_; }
  int PeStride() const { return peStride_; }

  static bool PullNpesSupported(int n) { return n == 2 || n == 4 || n == 8; }

  // Creates a facade for rank `myPe` of a (sub-)communicator of `nPes` ranks,
  // where rank r maps to global PE rank_to_pe[r]. Only mappings with a constant
  // positive stride (rank_to_pe[r] == rank_to_pe[0] + r * stride) within this
  // node's LSA team are supported. Collectives of different communicators on
  // the same device may interleave but must not run concurrently: they share
  // staging and SDMA queues. Gen-barrier and completion flags are per PE set
  // (kCommCtlWords); permute flags are pairwise and global.
  static std::unique_ptr< CollectivesFacade > Get(int myPe, int nPes,
                                                const int *rank_to_pe) {
    auto *state = GetState();
    if (MORI_UNLIKELY(state == nullptr)) {
      FACADE_PRINTF("Get: no instance");
      return nullptr;
    }
    if (nPes <= 0 || nPes > kCCLMaxPeers) {
      FACADE_PRINTF("nPes must be in [1, %d], got %d", kCCLMaxPeers, nPes);
      return nullptr;
    }
    if (myPe < 0 || myPe >= nPes || rank_to_pe == nullptr) {
      FACADE_PRINTF("invalid rank %d of %d or null rank_to_pe", myPe, nPes);
      return nullptr;
    }
    const int peBase = rank_to_pe[0];
    const int peStride = nPes > 1 ? rank_to_pe[1] - peBase : 1;
    if (peStride < 1) {
      FACADE_PRINTF("rank_to_pe must ascend: rank_to_pe[0]=%d, rank_to_pe[1]=%d", peBase,
                    rank_to_pe[1]);
      return nullptr;
    }
    for (int i = 0; i < nPes; ++i) {
      if (rank_to_pe[i] != peBase + i * peStride) {
        FACADE_PRINTF("rank_to_pe must have a constant stride: rank_to_pe[%d]=%d, expected %d",
                      i, rank_to_pe[i], peBase + i * peStride);
        return nullptr;
      }
    }
    const int lsaSize = std::min(state->devComm.lsaSize, kCCLMaxPeers);
    const int lastPe = peBase + (nPes - 1) * peStride;
    if (peBase < 0 || lastPe >= lsaSize) {
      FACADE_PRINTF("PEs %d..%d (stride %d) exceed the LSA team size %d", peBase, lastPe,
                    peStride, lsaSize);
      return nullptr;
    }
    if (peBase + myPe * peStride != state->devComm.lsaRank) {
      FACADE_PRINTF("rank %d maps to PE %d, but this device is PE %d", myPe,
                    peBase + myPe * peStride, state->devComm.lsaRank);
      return nullptr;
    }
    auto** handles = SdmaHandles(*state, peBase, peStride);
    if (handles == nullptr) {
      FACADE_PRINTF("failed to build the SDMA queue table for PE base %d, stride %d", peBase,
                    peStride);
      return nullptr;
    }

    // Tuning (reduce-scatter mode / push slice count) defaults to auto for both;
    // MORI_CCL_FORCE_PUSH_N_SLICES / MORI_CCL_FORCE_PULL replace the mode default.
    // Callers override at runtime via SetReduceMode() / SetPushLogSlices().
    // Reset here: a device's facade is reused across Create/TearDown.
    //
    // MORI_CCL_FORCE_PUSH_N_SLICES is the actual push slice count S: a
    // power-of-two value in {1, 2, ..., kPushMaxSlices} forces push mode AND
    // pins the slice count (logS_ = log2(S)); a value <= 0 (or unset) means no
    // preference; any other value is an error.
    RsMode mode = RsMode::kAuto;
    int logS = -1;
    bool pushOk = true;
    const long forcePushS = EnvInt("MORI_CCL_FORCE_PUSH_N_SLICES", 0, &pushOk);
    bool forcePull = EnvInt("MORI_CCL_FORCE_PULL", 0) != 0;
    
    if (forcePushS <= 0) pushOk = false;
    if (pushOk && (forcePushS > kPushMaxSlices || 
                  (forcePushS & (forcePushS - 1)) != 0)) {
      FACADE_PRINTF("MORI_CCL_FORCE_PUSH_N_SLICES must be a power of two in range [1,%d]",
                    kPushMaxSlices);
      pushOk = false;
    }
    if (pushOk) {
      mode = RsMode::kPush;
      logS = __builtin_ctz(static_cast<uint32_t>(forcePushS));  // log2(S)
    } else if (forcePull) {
      if (PullNpesSupported(nPes)) {
        mode = RsMode::kPull;
      } else {
        FACADE_PRINTF("MORI_CCL_FORCE_PULL needs nPes 2, 4 or 8; using auto");
      }
    }
    return std::unique_ptr<CollectivesFacade>(
                   new CollectivesFacade(*state, myPe, nPes, peBase, peStride, handles,
                                         logS, mode));
  }

  // CCO-backed factory. Records the device's CCO comm, and registers ONE big 
  // symmetric CCO "heap" window based on CCO comm size.
  // Need to be called by every rank in parallel.
  static int Create(cco::ccoComm* comm, size_t heapBytes, 
                                                 size_t maxStagingBytes = 0) {
    if (comm == nullptr) {
      FACADE_PRINTF("NULL comm for CCO create");
      return -1;
    }
    if (maxStagingBytes == 0) {
      maxStagingBytes = heapBytes / 4;
    }
    maxStagingBytes = (maxStagingBytes + kDefAlign - 1) & ~(kDefAlign - 1);
    if (heapBytes == 0 || maxStagingBytes >= heapBytes) {
      FACADE_PRINTF("wrong heap size or maxStagingBytes");
      return -1;
    }

    int dev = 0;
    HIP_RUNTIME_CHECK(hipGetDevice(&dev));
    auto& state = GetOrCreateState(dev);
    state.ccoComm = comm;
    int ret = cco::ccoWindowRegister(comm, heapBytes, &state.heapWin,
                                     reinterpret_cast<void**>(&state.heapBase));
    if (ret != 0 || state.heapBase == nullptr) {
      FACADE_PRINTF("failed to register heap window (%zu bytes, ret=%d)",
                    heapBytes, ret);
      return -1;
    }
    state.heapSize = heapBytes;
    // First-fit allocator over the registered window. baseAddr is the real
    // (non-zero) window pointer, so Allocate() returns dereferenceable local
    // pointers directly and 0 unambiguously means "exhausted".
    state.heapVA = std::make_unique<application::HeapVAManager>(
        reinterpret_cast<uintptr_t>(state.heapBase), heapBytes, /*granularity=*/0);

    hipDeviceProp_t prop;
    HIP_RUNTIME_CHECK(hipGetDeviceProperties(&prop, dev));
    state.MP_count = prop.multiProcessorCount;

    // Hard cap on the launch grid of the reduce-scatter/all-reduce kernels
    // (tightens, never raises, the CU-count cap). Defaults to 128: large-message
    // push/pull saturate XGMI bandwidth well below the full CU count, and a
    // smaller co-resident grid cuts per-block barrier/atomic contention (measured
    // ~1-4% faster than the full 256-CU grid on gfx950, never slower). Override
    // with MORI_CCL_MAX_NBLOCKS; <= 0 disables the cap (use the full CU count).
    state.maxNBlocks = static_cast<int>(EnvInt("MORI_CCL_MAX_NBLOCKS", 128));

    state.stagingBytes = maxStagingBytes;
    if (CarveStagingAndControl(state) != 0) {
      return -1;
    }

    // One local, zeroed-once buffer: the uint64 per-peer permute counts first
    // (see CollectivePermutePushKernel: [p] sends to p, [kCCLMaxPeers + p]
    // receives from p), then the uint32 groupCtr.
    const size_t permuteNumBytes = 2 * kCCLMaxPeers * sizeof(uint64_t);
    const size_t localCtrBytes = permuteNumBytes + kGroupCtrTotal * sizeof(uint32_t);
    HIP_RUNTIME_CHECK(hipMalloc(reinterpret_cast<void**>(&state.permuteNum), localCtrBytes));
    HIP_RUNTIME_CHECK(hipMemset(state.permuteNum, 0, localCtrBytes));
    state.groupCtr = reinterpret_cast<uint32_t*>(state.permuteNum + 2 * kCCLMaxPeers);

    // SDMA device comm for the push path (passed by value into the push kernel).
    cco::ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.gdaConnectionType = cco::CCO_GDA_CONNECTION_NONE;
    reqs.gdaContextCount = 0;
    reqs.gdaSignalCount = 0;
    reqs.gdaCounterCount = 0;
    reqs.sdmaQueueCount = 1; // The push/scatter kernels only ever use queue 0;
                             // 0 means "all of the context's queues" and just
                             // slows ccoDevCommCreate (more queues to set up).
    
    ret = cco::ccoDevCommCreate(comm, &reqs, &state.devComm);
    if (ret != 0 || state.devComm.sdma.sdmaNumQueue == 0) {
      FACADE_PRINTF("ccoDevCommCreate failed or no SDMA queues allocated.");
      return -1;
    }
    // The kernels index deviceHandles by peer alone (queue 0 of each peer).
    if (state.devComm.sdma.sdmaNumQueue != 1) {
      FACADE_PRINTF("expected exactly one SDMA queue per peer, got %u",
                    state.devComm.sdma.sdmaNumQueue);
      return -1;
    }
    // The window descriptor is device memory.
    cco::ccoWindowDevice win;
    HIP_RUNTIME_CHECK(hipMemcpy(&win, state.heapWin, sizeof(win), hipMemcpyDeviceToHost));
    state.stride4G = win.stride4G;
    return 0;
  }

  // Tear down all collectives instances (should be safe to be called from 
  // a single thread).
  static void TearDown() {
    std::lock_guard<std::mutex> lock(GetMutex());
    GetStates().clear();
  }

  // Allocate a peer-visible buffer from the static heap window. Returns a raw
  // local pointer (heapBase_ + offset). Every rank MUST issue the same
  // Allocate/Deallocate sequence (same sizes/order) so a given buffer sits at
  // the same heap offset on all ranks (symmetric addressing).
  static void* Allocate(size_t bytes, size_t align = kDefAlign) {
    auto *state = GetState();
    if (MORI_UNLIKELY(state == nullptr)) {
      FACADE_PRINTF("Allocate: no instance");
      return nullptr;
    }
    const uintptr_t addr = state->heapVA->Allocate(bytes, align);
    if (MORI_UNLIKELY(addr == 0)) {
      FACADE_PRINTF("Allocate: heap exhausted (need %zu, size %zu)",
                    bytes, state->heapSize);
      return nullptr;
    }
    return reinterpret_cast<void*>(addr);
  }

  // Free a buffer returned by Allocate; the range (and any adjacent free
  // ranges) is reclaimed for later allocations. A no-op for nullptr.
  static int Deallocate(void* ptr) {
    auto *state = GetState();
    if (MORI_UNLIKELY(state == nullptr)) {
      FACADE_PRINTF("Deallocate: no instance");
      return -1;
    }
    if (ptr == nullptr) {
      return 0;
    }
    return state->heapVA->Free(reinterpret_cast<uintptr_t>(ptr)) ? 0 : -1;
  }

  // Reclaim every user buffer between phases, re-pinning the staging/control
  // region as the first allocation (outstanding user buffers become invalid).
  static void Reset() {
    auto *state = GetState();
    if (MORI_UNLIKELY(state == nullptr)) {
      FACADE_PRINTF("Reset: no instance");
      return;
    }
    state->heapVA->Reset();
    CarveStagingAndControl(*state);
  }

  // Runtime tuning "backdoors" (replace the former RS_MODE / RS_LOG_PUSH_SLICES
  // env vars). Call after Create, before the Run*. Both return false and leave
  // the current value unchanged on an invalid request.
  bool SetReduceMode(RsMode mode) {
    if (mode == RsMode::kPull && nPes_ > 8) {
      FACADE_PRINTF("pull mode supports npes in [1,8]");
      return false;
    }
    mode_ = mode;
    return true;
  }
  // logS < 0 selects the slice count automatically per call.
  bool SetPushLogSlices(int logS) {
    if (logS > __builtin_ctz(kPushMaxSlices)) {
      FACADE_PRINTF("logS out of range!");
      return false;
    }
    logS_ = logS < 0 ? -1 : logS;
    return true;
  }
  RsMode GetReduceMode() const { return mode_; }

  // Reduce-scatter: input is the full N = npes*chunk vector (symmetric heap),
  // output is this PE's reduced shard. `count` is the per-rank shard element
  // count (chunk = count); the full input is npes*count. SetReduceMode() selects
  // push|pull; SetPushLogSlices() tunes the push slice count. `dt` and `op`
  // select the element type and reduction; F32/BF16/F16/S32/S64/U8 support all four
  // ops (SUM/PRODUCT/MIN/MAX). `count` must be a multiple of the reduce pack
  // (2 for BF16/F16, 4 for U8). isAsync always pushes and returns once the SDMA
  // scatter is issued; the reduce runs in AsyncDone. Input must stay untouched
  // and output unread until then, and no other collective may run on this
  // communicator in between.
  // Inside a group, consecutive calls are collected into batches of at most
  // RsBatch::Size (all with the same stream and isAsync, else
  // hipErrorInvalidValue; a call with another dt or op, or one that finds the
  // batch full, flushes it synchronously and starts the next one). A batch of
  // one runs as above; two or more always push. Each nonempty entry uses
  // standalone RS slice selection and (npes-1)*shardBytes of staging at a
  // kDefAlign-aligned offset. If any shard exceeds the per-slice copy limit at
  // kPushMaxSlices or the batch doesn't fit in maxStagingBytes, the flush
  // returns hipErrorInvalidConfiguration without launching or splitting it.
  hipError_t RunReduceScatter(const void* input, void* output, size_t count,
                              DataType dt, ReduceOpKind op, hipStream_t stream,
                              bool isAsync = false);

  // All-reduce: input is the full N = npes*chunk vector (symmetric heap), output
  // is the full reduced N vector (symmetric heap). numElems is the TOTAL element
  // count (chunk = numElems / npes). npes in [1,8]. SetReduceMode() selects
  // push (sliced SDMA reduce-scatter + pipelined broadcast) or pull (two-shot:
  // reduce-scatter pull then all-gather pull, no SDMA). `dt`/`op` select the
  // element type and reduction; F32/BF16/F16/S32/S64/U8 support all four ops.
  // `isAsync` is currently a no-op placeholder (unlike the other Run* entry
  // points, it is not yet wired to an async start/done split).
  hipError_t RunAllReduce(const void* input, void* output, size_t numElems,
                          DataType dt, ReduceOpKind op, hipStream_t stream,
                          bool isAsync = false);

  // All-gather: input is this PE's single shard (symmetric heap), output is the
  // gathered npes*chunk buffer (symmetric heap). Pure byte movement (element type
  // irrelevant); `chunkBytes` is this PE's per-rank shard size in bytes (the
  // gathered output is npes*chunkBytes). SetReduceMode() selects push (SDMA, one
  // block) or pull (every PE reads the peers' shards over XGMI, multi-block).
  // isAsync always pushes and returns once the SDMA copies are issued: input
  // must stay untouched and output unread until AsyncDone, and no other
  // collective may run on this communicator in between.
  // Inside a group, consecutive calls are collected into tuples of at most
  // CopyTuple::Size (all with the same stream and isAsync, else
  // hipErrorInvalidValue) and issued when the group flushes them: a single call
  // as above, two or more as one SDMA push launch. A call that finds the tuple
  // full flushes it (synchronously) and starts the next one.
  hipError_t RunAllGather(const void* input, void* output, size_t chunkBytes, hipStream_t stream,
                          bool isAsync = false);

  // Completes the pending async collective (all-gather, all-to-all,
  // collective-permute or reduce-scatter) on `stream`, waiting for its SDMA
  // copies (and reducing, for reduce-scatter); a no-op if none is pending.
  hipError_t AsyncDone(hipStream_t stream);

  // Whether an async start awaits AsyncDone.
  bool AsyncPending() const { return pending_.op != AsyncOp::kNone; }

  // All-to-all: addrs[p] = {chunk sent to peer p, recv slot for sender p}, one
  // pair per peer (addrs.size() == npes). Pure byte movement, so chunkBytes is
  // the per-peer chunk byte count. Push needs the recv slots in the symmetric
  // heap at the same offset on every rank; pull needs the same of the send slots.
  // isAsync: as for RunAllGather (send slots untouched, recv slots unread until
  // AsyncDone).
  hipError_t RunAllToAll(const AddressVector& addrs, size_t chunkBytes, hipStream_t stream,
                         bool isAsync = false);

  // Ragged all-to-all (XLA ragged-all-to-all semantics, SDMA push). For peer p
  // and update u (idx = p*numUpdates + u), rows [inOffs[idx], +sendSizes[idx])
  // of input go to rows starting at outOffs[idx] of peer p's output; outOffs
  // index the receiver's buffer. inOffs/sendSizes/outOffs are device int64
  // arrays of npes*numUpdates rows, read by the kernel (no host sync). rowBytes
  // is the byte size of one row. output must be in the symmetric heap at the
  // same offset on every rank; input may be any local buffer.
  // isAsync: as for RunAllGather (input untouched, output unread until AsyncDone).
  hipError_t RunRaggedAllToAll(const void* input, void* output, const int64_t* inOffs,
                               const int64_t* sendSizes, const int64_t* outOffs,
                               int numUpdates, size_t rowBytes, hipStream_t stream,
                               bool isAsync = false);

  // Device-wide barrier across all PEs on the given stream.
  hipError_t RunBarrier(hipStream_t stream);

  // Point-to-point send: push numBytes from sendBuf to PE `peer`. Dummy no-op.
  // `isAsync` is currently a no-op placeholder.
  hipError_t RunSend(const void* sendBuf, size_t numBytes, int peer, hipStream_t stream,
                     bool isAsync = false);

  // Point-to-point recv: receive numBytes into recvBuf from PE `peer`. Dummy no-op.
  // `isAsync` is currently a no-op placeholder.
  hipError_t RunRecv(void* recvBuf, size_t numBytes, int peer, hipStream_t stream,
                     bool isAsync = false);

  // Collective-permute: send my buffer to each target PE, recv from srcPe
  // (srcPe < 0 means no source). v1: dstPes.size() <= 1. SetReduceMode() selects
  // push (SDMA) or pull (the receiver reads srcPe's sendBuf over XGMI).
  // isAsync: as for RunAllGather (sendBuf untouched, recvBuf unread until
  // AsyncDone).
  // Inside a group, consecutive calls are collected into tuples of at most
  // CopyTuple::Size (all with the same srcPe, dstPes, stream and isAsync, else
  // hipErrorInvalidValue) and issued when the group flushes them: a single call
  // as above, two or more as one SDMA push launch. A call that finds the tuple
  // full flushes it (synchronously) and starts the next one.
  hipError_t RunCollectivePermute(const void* sendBuf, void* recvBuf, size_t numBytes,
                                  int srcPe, const std::vector<int>& dstPes,
                                  hipStream_t stream, bool isAsync = false);

  // Drain outstanding operations on `stream`. Dummy no-op.
  hipError_t RunQuiet(hipStream_t stream);

  // Memory fence across the device. Dummy no-op.
  hipError_t RunFence();

  // Batches the collectives issued between GroupStart() and the matching
  // GroupEnd() (groups may nest). Inside a group an async Run* call is held
  // back: the next async call flushes it synchronously, and the outermost
  // GroupEnd() issues the last one async, so at most one collective is left
  // pending for AsyncDone. Sync calls run immediately, except collective-permutes,
  // all-gathers and reduce-scatters, which are batched into tuples (see
  // RunCollectivePermute, RunAllGather, RunReduceScatter). GroupEnd(discard=true)
  // drops the held call instead of issuing it (e.g. when the group failed).
  hipError_t GroupStart() {
    ++groupDepth_;
    return hipSuccess;
  }

  hipError_t GroupEnd(bool discard = false) {
    if (groupDepth_ == 0) {
      FACADE_PRINTF("GroupEnd without a matching GroupStart");
      return hipErrorInvalidValue;
    }
    if (--groupDepth_ > 0 || !deferred_) return hipSuccess;
    auto last = std::exchange(deferred_, nullptr);
    if (discard) {
      permGroup_ = {};
      agGroup_ = {};
      rsGroup_ = {};
      return hipSuccess;
    }
    return last(/*isAsync=*/true);
  }

 private:
   struct SharedState {
    void* staging{nullptr};
    size_t stagingBytes{0};
    uint64_t* permuteNum{nullptr};    // local, per-peer permute send/recv counts (owns the buffer)
    uint32_t* groupCtr{nullptr};  // local, sub-region of the permuteNum buffer
    uint64_t* permuteCtr{nullptr};  // symmetric, consolidated permute handshake flags
                                      // [kPermuteFlagSlots][kCCLMaxPeers] (slot [idx][p] written by PE p)
    uint64_t* commCtl{nullptr};  // symmetric, [kCommCtlSlots][kCommCtlWords] per-PE-set
                                 // gen-barrier flags + SDMA completion slots
    cco::ccoComm* ccoComm{nullptr};
    // Static heap: one symmetric window backing all user buffers. Sub-allocated
    // by heapVA (first-fit + coalescing) so individual frees reclaim space.
    cco::ccoWindow_t heapWin{nullptr};
    uint8_t* heapBase{nullptr};
    size_t heapSize{0};
    std::unique_ptr<application::HeapVAManager> heapVA;
    // CCO-backed push: staging (above) is a sub-region of heapWin (peer-writable
    // SDMA target); devComm is the SDMA device comm.
    cco::ccoDevComm devComm{};
    uint32_t stride4G{0};  // heapWin's flat-VA stride between consecutive PEs
    // SDMA queue tables of the strided communicators (see SdmaHandles), kept
    // until teardown: queued launches hold the pointers.
    struct StridedHandles {
      int peBase, peStride;
      cco::ccoSdmaQueueDeviceHandle** table;
    };
    std::vector<StridedHandles> stridedHandles;
    int MP_count{0};    // Number of CUs per device
    int maxNBlocks{0};  // MORI_CCL_MAX_NBLOCKS grid cap (default 128); <= 0 means no cap

    // Release this device's heap window, counters, and SDMA comm. Staging is a
    // sub-region of heapWin, so it needs no separate deregistration.
    ~SharedState() {
      for (const auto& h : stridedHandles) {
        HIP_RUNTIME_CHECK(hipFree(h.table));
      }
      // heapVA holds only VA bookkeeping (no device memory); release it before
      // the window it indexes into is torn down.
      heapVA.reset();
      if (heapWin != nullptr) {
        cco::ccoWindowDeregister(ccoComm, heapWin);
      }
      if (ccoComm != nullptr) {
        cco::ccoDevCommDestroy(ccoComm, &devComm);
        cco::ccoCommDestroy(ccoComm);
      }
      if (permuteNum != nullptr) {  // also backs groupCtr
        HIP_RUNTIME_CHECK(hipFree(permuteNum));
      }
    }
  };

  // Carve the staging buffer plus the permute/comm-control flags as the first
  // heap allocation (offset 0) and zero the control region. Shared by Create
  // and Reset. Staging is never freed, so it stays pinned at the heap base on
  // every rank; permuteCtr/commCtl are fixed sub-regions of it. `stagingBytes`
  // must already be set on `state`.
  static int CarveStagingAndControl(SharedState& state) {
    const size_t maxStagingBytes = state.stagingBytes;
    const size_t controlBytes =
        kCCLMaxPeers * sizeof(uint64_t) * kPermuteFlagSlots + kCommCtlBytes;
    const size_t totalBytes = maxStagingBytes + controlBytes;
    const uintptr_t stagingAddr = state.heapVA->Allocate(totalBytes, kDefAlign);
    if (stagingAddr == 0) {
      FACADE_PRINTF("failed to carve staging and control flags from heap (%zu bytes)",
                    totalBytes);
      return -1;
    }
    state.staging = reinterpret_cast<void*>(stagingAddr);
    // Collective-permute handshake flags (see PermuteFlagIdx / CollectivePermute*
    // kernels), consolidated into one [kPermuteFlagSlots][kCCLMaxPeers] buffer.
    // Slot [idx][p] of my copy is written only by PE p; never reset.
    state.permuteCtr = reinterpret_cast<uint64_t*>(
        static_cast<uint8_t*>(state.staging) + maxStagingBytes);
    // Per-communicator gen-barrier flags and SDMA completion slots, one slot per
    // PE set (see kCommCtlWords); never reset after this.
    state.commCtl = state.permuteCtr + kPermuteFlagSlots * kCCLMaxPeers;
    HIP_RUNTIME_CHECK(hipMemset(state.permuteCtr, 0, controlBytes));
    return 0;
  }

  using StateMap = std::deque< std::unique_ptr<SharedState> >;
  static std::mutex& GetMutex() {
    static std::mutex mutex;
    return mutex;
  }

  static StateMap& GetStates() {
    static StateMap states(8);
    return states;
  }

  static SharedState *GetState() {
    int dev = 0;
    HIP_RUNTIME_CHECK(hipGetDevice(&dev));
    std::lock_guard<std::mutex> lock(GetMutex());
    if (MORI_UNLIKELY(GetStates().size() <= static_cast<size_t>(dev))) {
      return nullptr;
    }
    return GetStates()[dev].get();
  }

  static SharedState& GetOrCreateState(uint32_t ordinal) {
    std::lock_guard<std::mutex> lock(GetMutex());
    if (MORI_UNLIKELY(ordinal >= GetStates().size())) {
      GetStates().resize(ordinal + 1);
    }
    auto& state = GetStates()[ordinal];
    if (state == nullptr) {
      state = std::make_unique<SharedState>();
    }
    return *state;
  }
  
  static long EnvInt(const char* name, long defaultVal, bool* ok = nullptr) {
    if (ok != nullptr) *ok = true;
    const char* e = std::getenv(name);
    if (e == nullptr || *e == '\0') return defaultVal;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0') {
      if (ok != nullptr) *ok = false;
      return defaultVal;
    }
    return v;
  }

  // The SDMA queue table of the PEs peBase + r * peStride, indexed by r: a
  // suffix of the device's own table at stride 1, else a gathered copy that is
  // built once per (peBase, peStride) and owned by `state`.
  static cco::ccoSdmaQueueDeviceHandle** SdmaHandles(SharedState& state, int peBase,
                                                     int peStride) {
    auto** all = state.devComm.sdma.deviceHandles;
    if (peStride == 1) return all + peBase;
    for (const auto& h : state.stridedHandles) {
      if (h.peBase == peBase && h.peStride == peStride) return h.table;
    }
    const int n = (state.devComm.lsaSize - 1 - peBase) / peStride + 1;
    cco::ccoSdmaQueueDeviceHandle** table = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&table), n * sizeof(*table)) != hipSuccess) {
      return nullptr;
    }
    for (int r = 0; r < n; ++r) {
      HIP_RUNTIME_CHECK(hipMemcpy(table + r, all + peBase + r * peStride, sizeof(*table),
                                  hipMemcpyDeviceToDevice));
    }
    state.stridedHandles.push_back({peBase, peStride, table});
    return table;
  }

  // The kernels run in the communicator's local rank space [0, nPes), where
  // rank r is global PE peBase + r * peStride: the flat-VA delta between two
  // ranks is their rank delta times stride4G_, the SDMA queue table `handles`
  // is indexed by rank, and the barrier and completion slots come from this PE
  // set's own control slot.
  CollectivesFacade(SharedState& state, int myPe, int nPes, int peBase, int peStride,
                    cco::ccoSdmaQueueDeviceHandle** handles, int logS, RsMode mode) :
           state_(state), myPe_(myPe), nPes_(nPes), peBase_(peBase), peStride_(peStride),
           logS_(logS), mode_(mode), stride4G_(state.stride4G * peStride),
           devComm_(state.devComm),
           barrierCtr_(state.commCtl +
                       CommCtlSlot(peBase, peStride, nPes) * kCommCtlWords),
           arrived_(barrierCtr_ + kCCLMaxPeers) {
    devComm_.sdma.deviceHandles = handles;
  }

  RsMode resolveMode(size_t totalBytes, bool allReduce) const;
  RsMode resolveCopyMode(size_t totalBytes, size_t pullMaxBytes) const;
  int resolveLogS(size_t chunkBytes, bool allReduce) const;

  // Real reduce implementations, keyed by element type T and reduction Op. Defined
  // only in the MORI_KERNELS_IMPL TU; the enum Run* entry points dispatch to them.
  // `phase` is kSync, kAsyncStart or kAsyncDone (PhaseFlags).
  template <class T, class Op>
  hipError_t reduceScatterImpl(const void* input, void* output, size_t count, hipStream_t stream,
                               int phase);
  template <class T, class Op>
  hipError_t allReduceImpl(const void* input, void* output, size_t numElems, hipStream_t stream);

  // A collective-permute launch: srcPe/dstPe are communicator-local ranks (< 0:
  // none) and tuple holds the buffers. Inside a group, permGroup_ accumulates
  // the calls until the group flushes them.
  struct PermuteGroup {
    CopyTuple tuple{};
    int srcPe = -1, dstPe = -1;
    hipStream_t stream = nullptr;
    bool isAsync = false;
  };
  hipError_t launchPermute(const PermuteGroup& g, bool isAsync);

  // An all-gather launch: tuple holds the (input, output, chunkBytes) entries.
  // Inside a group, agGroup_ accumulates the calls until the group flushes them.
  struct AllGatherGroup {
    CopyTuple tuple{};
    hipStream_t stream = nullptr;
    bool isAsync = false;
  };
  hipError_t launchAllGather(const AllGatherGroup& g, bool isAsync);

  // A batched reduce-scatter launch: batch holds the calls' (input, output,
  // count) with count in T elements (stagingOfs unset). Inside a group,
  // rsGroup_ accumulates the calls until the group flushes them.
  struct RsGroup {
    RsBatch batch{};
    DataType dt{};
    ReduceOpKind op{};
    hipStream_t stream = nullptr;
    bool isAsync = false;
  };
  hipError_t launchReduceScatterBatch(RsGroup& g, bool isAsync);
  // One ungrouped reduce-scatter (RunReduceScatter outside a group).
  hipError_t runReduceScatter(const void* input, void* output, size_t count, DataType dt,
                              ReduceOpKind op, hipStream_t stream, bool isAsync);
  // Prepared batch in compute packs; `phase` as in reduceScatterImpl.
  template <class T, class Op>
  hipError_t reduceScatterBatchImpl(const RsBatch& batch, hipStream_t stream, int phase);

  // Holds `launch` until the next async call or the outermost GroupEnd(),
  // first flushing the previously held one synchronously.
  hipError_t deferAsync(std::function<hipError_t(bool isAsync)> launch) {
    if (deferred_) {
      hipError_t err = std::exchange(deferred_, nullptr)(/*isAsync=*/false);
      if (err != hipSuccess) return err;
    }
    deferred_ = std::move(launch);
    return hipSuccess;
  }

  // One async start awaits AsyncDone at a time: while one is pending, a launch
  // runs synchronously instead, and the next AsyncDone completes the pending one.
  bool startAsync(bool isAsync) const { return isAsync && pending_.op == AsyncOp::kNone; }

private:
  SharedState& state_;
  int myPe_, nPes_, peBase_, peStride_, logS_;
  RsMode mode_;
  uint32_t stride4G_;        // flat-VA stride between consecutive ranks
  cco::ccoDevComm devComm_;  // state_.devComm with this communicator's SDMA queue table
  uint64_t* barrierCtr_;     // this PE set's control slot in state_.commCtl
  uint64_t* arrived_;        // barrierCtr_ + kCCLMaxPeers
  // The async collective awaiting AsyncDone.
  enum class AsyncOp {
    kNone, kAllGather, kAllToAll, kRaggedAllToAll, kPermute, kReduceScatter, kReduceScatterBatch
  };
  struct PendingAsync {
    AsyncOp op = AsyncOp::kNone;
    int npes = 0, dstPe = -1, srcPe = -1;  // kPermute only: global PE ranks
    // kReduceScatter only: the call's arguments, to redo its dispatch in AsyncDone.
    const void* input = nullptr;
    void* output = nullptr;
    size_t count = 0;
    // kReduceScatter and kReduceScatterBatch.
    DataType dt{};
    ReduceOpKind reduceOp{};
    // kReduceScatterBatch only: retain the start's exact slice and staging layout.
    RsBatch batch{};
  };
  PendingAsync pending_;
  // GroupStart nesting depth and the async call held back within the group.
  int groupDepth_ = 0;
  std::function<hipError_t(bool isAsync)> deferred_;
  // Collective-permutes / all-gathers / reduce-scatters collected in the current
  // group (n == 0: none).
  PermuteGroup permGroup_;
  AllGatherGroup agGroup_;
  RsGroup rsGroup_;
};

}  // namespace ccl
}  // namespace mori

#if defined(MORI_KERNELS_IMPL)
#include "mori/collective/XLA/collectives_facade_impl.hpp"
#endif // MORI_KERNELS_IMPL
