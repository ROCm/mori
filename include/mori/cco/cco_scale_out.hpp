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
// cco_scale_out.hpp — CCO scale-out (GDA / cross-node IBGDA RDMA) device layer.
//
// The sole consumer of the RDMA core, split from cco.hpp so host-only and
// LSA-only TUs can include cco.hpp without the heavy provider RDMA headers.
// Includes cco.hpp and adds the GDA device layer (ccoGda<PrvdType> + the
// provider-specialized primitives in mori::cco::impl) and ccoProxy, the
// host-proxy RDMA transport with the same window API (section 6). Include this
// (not cco.hpp) when you need GDA or ccoProxy.
#pragma once

#include "mori/cco/cco.hpp"

// GDA (RDMA) device layer pulls in the core RDMA device aggregator (provider
// primitives + core::RdmaEndpointDevice/WorkQueueHandle/...). Device-only; no
// application headers — cco's GDA path depends only on core.
#if defined(__HIPCC__) || defined(__CUDACC__)
#include "mori/core/transport/rdma/rdma_device.hpp"
#endif

// ccoProxy pushes its ops through the KIWI device-to-host queues (vendored in
// mori/cco/proxy); device-only.
#if defined(__HIPCC__)
#include "mori/cco/proxy/invoke/device_context.hip.hpp"
#endif

namespace mori {
namespace cco {

#if defined(__HIPCC__) || defined(__CUDACC__)

/* ════════════════════════════════════════════════════════════════════════════
 *  5. GDA (RDMA) device layer.
 *
 *  Cross-node one-sided RDMA (put/get/signal/counter) over IBGDA QPs, plus
 *  the provider-specialized primitive layer it builds on. Lives directly in
 *  mori::cco (like the LSA layer above) — the ccoGda* prefix is the namespace;
 *  device-only (uses RDMA core + device builtins).
 * ════════════════════════════════════════════════════════════════════════════ */

// ── Compile-time GDA provider dispatch (per-NIC build, like shmem) ───────────
// Provider is fixed at build time from the NIC auto-detected by
// cmake/MoriDetectDevice.cmake (MORI_DEVICE_NIC_*; the python/mori/jit path
// mirrors it), so only the one ccoGda<P> specialization is built.
#if defined(MORI_DEVICE_NIC_BNXT)
#define CCO_GDA_BUILD_PROVIDER ::mori::core::ProviderType::BNXT
#elif defined(MORI_DEVICE_NIC_IONIC)
#define CCO_GDA_BUILD_PROVIDER ::mori::core::ProviderType::PSD
#else
#define CCO_GDA_BUILD_PROVIDER ::mori::core::ProviderType::MLX5  // default
#endif

// Launch a GDA kernel against the build's provider; `P` is a constexpr provider:
//   CCO_GDA_DISPATCH(MyKernel<P, float><<<g, b, 0, s>>>(win, win, n, devComm));
#define CCO_GDA_DISPATCH(...)                  \
  do {                                         \
    constexpr auto P = CCO_GDA_BUILD_PROVIDER; \
    __VA_ARGS__;                               \
  } while (0)

// ── low-level type aliases / enums + ccoGda<PrvdType> class declaration ──
// Window handles use the shared ccoWindow_t (= ccoWindowDevice*) declared above.
typedef struct {
  int qpIdx;
  uint64_t postIdx;
} ccoGdaRequest_t;

typedef uint32_t ccoGdaSignal_t;
typedef uint32_t ccoGdaCounter_t;

enum ccoGdaThreadMode : uint32_t {
  ccoGdaThreadIndependent = 0,
  ccoGdaThreadAggregate = 1,
};

// How a ccoGda handle's posts reach the doorbell: its second template argument,
// so the mode is fixed at compile time for every put / putValue / get on it.
// The mode belongs to the handle, the doorbell state to the QP: one per (peer,
// context % numQpPerPe), numQpPerPe being the devcomm's gdaContextCount (or the
// communicator default). Handles on one context share its QPs whatever their mode.
enum ccoGdaDoorbellMode : uint32_t {
  // Default: a post rings its own doorbell, coalesced with the posts behind it.
  ccoGdaDoorbellImmediate = 0,
  // A post writes its WQEs and a ready mark but does not ring. The next ring that
  // reaches it releases it: an Immediate post or signal reserved after it, flush,
  // flushAsync, counter, or an SQ-space wait. Pays when one warp posts many WQEs
  // to a QP and releases them once. Mixes freely with Immediate on one QP.
  ccoGdaDoorbellDeferred = 1,
  // A post writes its WQEs only (no ready mark, no system fence) and returns once
  // its stores have completed. Only a CallerOrdered flush(peer) / flushAsync /
  // flush() / counter() releases it, ringing straight up to its postIdx snapshot.
  // Contract, unchecked: (a) when such a flush starts, every post on that QP has
  // returned -- e.g. posters bump a counter after the post returns and the
  // flusher waits for it; (b) while CallerOrdered posts are pending on a QP, only
  // CallerOrdered handles post to or flush it (other modes wait for ready marks
  // that never come), so give such traffic its own contexts; (c) fewer than
  // sqWqeNum WQEs (one per posting lane, plus one per signal) between two
  // flushes. flush() and counter() ring every peer's QP on the context, so (a)
  // and (b) then cover all of them. No signal(): it rings on its own.
  ccoGdaDoorbellCallerOrdered = 2,
};

typedef enum ccoGdaSignalOp_t {
  ccoGdaSignalInc = 0,
  ccoGdaSignalAdd,
} ccoGdaSignalOp_t;

struct ccoGda_NoSignal {};

struct ccoGda_SignalInc {
  ccoGdaSignal_t signalId;
  __device__ inline ccoGda_SignalInc(ccoGdaSignal_t id) : signalId(id) {}
};

struct ccoGda_SignalAdd {
  ccoGdaSignal_t signalId;
  uint64_t value;
  __device__ inline ccoGda_SignalAdd(ccoGdaSignal_t id, uint64_t val) : signalId(id), value(val) {}
};

// Atomic add at an arbitrary offset in a caller-owned window, rather than at a
// signal slot in the DevComm's resource window.
//
// ccoGda_SignalInc / ccoGda_SignalAdd cannot express that: they resolve to
// signalId * sizeof(uint64_t) in the DevComm's own resource window.
//
// The remote op is identical (a NIC atomic add); only the target resolution
// differs, so this rides the same single-reservation path as ccoGda_SignalAdd --
// fused into `put`'s own doorbell when passed to put, no extra WQE. `offset` is
// window-relative with iova=0, the same convention as put's dstOffset.
//
// waitSignal/readSignal/resetSignal do NOT see these: the target is the caller's
// window, so the caller polls it directly.
struct ccoGda_WindowSignalAdd {
  ccoWindow_t win;
  size_t offset;
  uint64_t value;
  __device__ inline ccoGda_WindowSignalAdd(ccoWindow_t w, size_t off, uint64_t val)
      : win(w), offset(off), value(val) {}
};

// Atomic-free signal (ccoProxy only): an 8-byte RDMA write of `value` into the
// slot, after the data on the same QP. Contract: MORI-CCO-GUIDE.md §10.
struct ccoGda_SignalSet {
  ccoGdaSignal_t signalId;
  uint64_t value;
  __device__ inline ccoGda_SignalSet(ccoGdaSignal_t id, uint64_t val) : signalId(id), value(val) {}
};

// ccoGda_SignalSet into a caller window at a window-relative offset (as
// ccoGda_WindowSignalAdd); the caller polls it.
struct ccoGda_WindowSignalSet {
  ccoWindow_t win;
  size_t offset;
  uint64_t value;
  __device__ inline ccoGda_WindowSignalSet(ccoWindow_t w, size_t off, uint64_t val)
      : win(w), offset(off), value(val) {}
};

struct ccoGda_CounterInc {
  ccoGdaCounter_t counterId;
  __device__ inline ccoGda_CounterInc(ccoGdaCounter_t id) : counterId(id) {}
};

struct ccoGdaCtx {
  int rank;
  int worldSize;
  void* handle;
  int contextId;
};

template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell = ccoGdaDoorbellImmediate>
struct ccoGda {
  static_assert(Doorbell <= ccoGdaDoorbellCallerOrdered, "unknown ccoGdaDoorbellMode");
  // The doorbell mode as the impl:: posting switches.
  static constexpr bool kDeferDoorbell = Doorbell != ccoGdaDoorbellImmediate;
  static constexpr bool kCallerOrdered = Doorbell == ccoGdaDoorbellCallerOrdered;

  ccoDevComm const& comm;
  int rank;    // my index in the GDA team [0, nRanks)
  int nRanks;  // GDA team size, derived from gdaConnType at construction
  uint32_t contextId;
  void* _gdaHandle;

  // constructor
  __device__ inline ccoGda(ccoDevComm const&, int contextIndex);

  template <ccoTeamMode TeamMode>
  __device__ inline int resolveWorldPeer(int peer) const;

  // put / putValue / get reach the doorbell as the handle's Doorbell mode says.

  // put: rdma write with optional remote signal.
  template <ccoTeamMode TeamMode = CCO_TEAM_WORLD,
            ccoGdaThreadMode ThreadMode = ccoGdaThreadIndependent,
            typename RemoteAction = ccoGda_NoSignal, typename Coop = ccoCoopThread>
  __device__ inline void put(int peer, ccoWindow_t dstWin, size_t dstOffset, ccoWindow_t srcWin,
                             size_t srcOffset, size_t bytes,
                             RemoteAction remoteAction = ccoGda_NoSignal{}, Coop coop = Coop{});

  // putValue: write an immediate value (≤8 bytes) with optional remote signal.
  // `bytes` (1 to sizeof(T), else trap): write only that many low bytes of `value`.
  template <ccoTeamMode TeamMode = CCO_TEAM_WORLD,
            ccoGdaThreadMode ThreadMode = ccoGdaThreadIndependent, typename T,
            typename RemoteAction = ccoGda_NoSignal, typename Coop = ccoCoopThread>
  __device__ inline void putValue(int peer, ccoWindow_t dstWin, size_t dstOffset, T value,
                                  RemoteAction remoteAction = ccoGda_NoSignal{}, Coop coop = Coop{},
                                  size_t bytes = sizeof(T));

  // get: rdma read — pull peer's window content into our local window.
  template <ccoTeamMode TeamMode = CCO_TEAM_WORLD,
            ccoGdaThreadMode ThreadMode = ccoGdaThreadIndependent, typename Coop = ccoCoopThread>
  __device__ inline void get(int peer, ccoWindow_t remoteWin, size_t remoteOffset,
                             ccoWindow_t localWin, size_t localOffset, size_t bytes,
                             Coop coop = Coop{});

  // ── signal ──────────────────────────────────────────────────────────────

  // signal: send a signal-only message to peer (no data payload). Always rings,
  // so not on a CallerOrdered handle.
  template <ccoTeamMode TeamMode = CCO_TEAM_WORLD, typename RemoteAction = ccoGda_NoSignal,
            typename Coop = ccoCoopThread>
  __device__ inline void signal(int peer, RemoteAction remoteAction, Coop coop = Coop{});

  // readSignal: the unconsumed amount of one local signal slot (its value minus
  // what waitSignal consumed).
  __device__ inline uint64_t readSignal(ccoGdaSignal_t signalId, int bits = 64);

  // waitSignal: block until `least` more than already consumed have arrived in
  // the local signal slot, then consume them (not an absolute target). One
  // waiter per slot at a time.
  template <typename Coop = ccoCoopThread>
  __device__ inline void waitSignal(ccoGdaSignal_t signalId, uint64_t least, Coop coop = Coop{},
                                    int bits = 64);

  // resetSignal: zero one local signal slot.
  __device__ inline void resetSignal(ccoGdaSignal_t signalId);

  // ── counter ─────────────────────────────────────────────────────────────
  // counter: ring and drain every GDA-team peer's QP (as flush), then increment
  // counterBuf[localAction.counterId]. Requires ≥warp coop.
  template <typename LocalAction, typename Coop = ccoCoopWarp>
  __device__ inline void counter(LocalAction localAction, Coop coop = Coop{});

  // readCounter: read the local value of one counter slot.
  __device__ inline uint64_t readCounter(ccoGdaCounter_t counterId, int bits = 56);

  // waitCounter: block until the local counter slot reaches `least`.
  template <typename Coop = ccoCoopThread>
  __device__ inline void waitCounter(ccoGdaCounter_t counterId, uint64_t least, Coop coop = Coop{},
                                     int bits = 56);

  // resetCounter: zero one local counter slot.
  __device__ inline void resetCounter(ccoGdaCounter_t counterId);

  // ── completion ──────────────────────────────────────────────────────────

  // flush = flushAsync + wait per peer.
  // flushAsync snapshots the reservation counter and rings the doorbell up to it,
  // which covers deferred posts; wait polls the CQ until the WQEs up to that
  // snapshot complete. On a CallerOrdered handle flush / flushAsync / counter
  // ring straight up to the snapshot (see ccoGdaDoorbellCallerOrdered).

  // flush: poll CQ for every peer.
  // peers are distributed across the Coop group (default: warp).
  // all threads in the group must call flush together.
  template <typename Coop = ccoCoopWarp>
  __device__ inline void flush(Coop coop = Coop{});

  // flush(peer): ring this peer's QP up to a postIdx snapshot, then poll its CQ
  // until those WQEs complete.
  template <ccoTeamMode TeamMode = CCO_TEAM_WORLD, typename Coop = ccoCoopWarp>
  __device__ inline void flush(int peer, Coop coop = Coop{});

  // flushAsync: snapshot this peer's QP progress and return a request handle
  // that wait() can later be used to wait on individually. It rings up to the
  // snapshot, so it may wait for posts on the QP still writing their WQEs (not on
  // a CallerOrdered handle); only the CQ drain is left to wait(). The request is
  // valid in the coop leader.
  template <ccoTeamMode TeamMode = CCO_TEAM_WORLD, typename Coop = ccoCoopThread>
  __device__ inline void flushAsync(int peer, ccoGdaRequest_t* outRequest, Coop coop = Coop{});

  // wait: block on a request handle previously returned by flushAsync. Pass
  // flushAsync's Coop explicitly: the defaults differ (Thread vs Warp), and only
  // the coop leader's request is waited on.
  template <typename Coop = ccoCoopWarp>
  __device__ inline void wait(ccoGdaRequest_t& request, Coop coop = Coop{});
};

// ── GDA barrier session ──────────────────────────────────────────────────
//
// Signal-based cross-node barrier. Each rank sends a signal (NIC atomic-add)
// to every peer, then polls for the reciprocal signals. Uses the signal
// slots reserved by ccoGdaBarrierHandle (allocated at DevComm creation via
// railGdaBarrierCount / barrierCount in ccoDevCommRequirements).
//
// Usage:
//   ccoGdaBarrierSession<PrvdType, ccoCoopBlock> session(ccoCoopBlock{}, gda,
//       devComm.railGdaBarrier, /*index=*/0);
//   session.sync(ccoCoopBlock{});
//
// Or one-shot:
//   ccoGdaBarrier(ccoCoopBlock{}, gda, devComm.railGdaBarrier, 0);

template <core::ProviderType PrvdType, typename Coop>
struct ccoGdaBarrierSession {
  Coop coop;
  ccoGda<PrvdType>& gda;
  ccoGdaBarrierHandle handle;
  uint32_t index;

  __device__ inline ccoGdaBarrierSession(Coop coop, ccoGda<PrvdType>& gda,
                                         ccoGdaBarrierHandle handle, uint32_t index);
  __device__ inline ~ccoGdaBarrierSession() {}

  ccoGdaBarrierSession(ccoGdaBarrierSession const&) = delete;

  __device__ inline void sync(Coop);
};

template <core::ProviderType PrvdType, typename Coop>
__device__ inline void ccoGdaBarrier(Coop coop, ccoGda<PrvdType>& gda, ccoGdaBarrierHandle handle,
                                     uint32_t index);

// ── provider-specialized primitive layer (putImpl/getImpl/...) ──
//
// Internal implementation. Device kernels use the public ccoGda<> facade
// (declared above) and the cco:: types — never these directly. Kept in a
// dedicated `impl` namespace so the public surface stays clean and these
// helpers don't leak into ADL or autocomplete.
namespace impl {

// Signal RemoteActions by target: a slot of the resource window, or an offset
// in a caller window; kSignalSet: the atomic-free sets (ccoProxy only).
template <typename RemoteAction>
inline constexpr bool kSlotSignal = std::is_same_v<RemoteAction, ccoGda_SignalInc> ||
                                    std::is_same_v<RemoteAction, ccoGda_SignalAdd> ||
                                    std::is_same_v<RemoteAction, ccoGda_SignalSet>;
template <typename RemoteAction>
inline constexpr bool kWindowSignal = std::is_same_v<RemoteAction, ccoGda_WindowSignalAdd> ||
                                      std::is_same_v<RemoteAction, ccoGda_WindowSignalSet>;
template <typename RemoteAction>
inline constexpr bool kSignalSet = std::is_same_v<RemoteAction, ccoGda_SignalSet> ||
                                   std::is_same_v<RemoteAction, ccoGda_WindowSignalSet>;

// RemoteActions ccoGda resolves. Any other type would post an atomic to address
// 0, as would signal() with ccoGda_NoSignal (rejected there).
template <typename RemoteAction>
__device__ inline void checkGdaRemoteAction() {
  static_assert(!kSignalSet<RemoteAction>,
                "ccoGda does not take ccoGda_SignalSet / ccoGda_WindowSignalSet (ccoProxy only): "
                "use ccoGda_SignalAdd / ccoGda_WindowSignalAdd");
  static_assert(std::is_same_v<RemoteAction, ccoGda_NoSignal> || kSlotSignal<RemoteAction> ||
                    kWindowSignal<RemoteAction>,
                "ccoGda RemoteAction must be ccoGda_NoSignal, ccoGda_SignalInc, ccoGda_SignalAdd "
                "or ccoGda_WindowSignalAdd");
}

template <typename Coop>
__device__ inline void checkGdaCoop() {
  static_assert(!kLaneMaskedCoop<Coop>,
                "ccoGda does not take ccoCoopLaneMasked / ccoCoopLaneMaskedGroup (ccoProxy only): "
                "it ignores `active`, so every lane would issue its op. Call with ccoCoopThread "
                "from the active lanes");
}

// Poll the CQ until wq.doneIdx reaches targetIdx. Collapsed-CQ model:
// reconstruct the completed WQE count directly from the CQE counter (no
// outstandingWqe[] table); exits at the caller's targetIdx.
template <core::ProviderType PrvdType>
__device__ inline static void quietUntil(core::RdmaEndpointDevice* ep, uint32_t targetIdx) {
  core::WorkQueueHandle* wq = &ep->wqHandle;
  core::CompletionQueueHandle* cq = &ep->cqHandle;

  if constexpr (PrvdType == core::ProviderType::PSD) {
    constexpr uint32_t PENDING_WORK_MASK = 0x800000;
    constexpr uint32_t MSN_MASK = 0xFFFFFF;  // ionic reports a 24-bit MSN
    if (MORI_IONIC_CQ_COLLAPSED) {
      // CCQE: cqeNum==1, NIC overwrites CQE[0] with latest MSN.
      volatile ionic_v1_cqe* cqe = reinterpret_cast<volatile ionic_v1_cqe*>(cq->cqAddr);
      while ((wq->doneIdx - targetIdx) & PENDING_WORK_MASK) {
        uint32_t msn = BE32TOH(*(volatile uint32_t*)(&cqe->send.msg_msn));
        asm volatile("" ::: "memory");
        if (!((msn - targetIdx) & PENDING_WORK_MASK)) {
          // Widen the 24-bit MSN into doneIdx's 32-bit serial space: advance by the
          // masked forward delta instead of storing msn raw, else doneIdx ends up in
          // a different modulus than dbTouchIdx and the in-flight count goes bad past
          // 2^24. Never advance beyond what was doorbelled -- a WQE the NIC was never
          // told about cannot have completed, and skipping over it recycles live SQ
          // slots.
          // doneIdx is read once into `cur` and written once, so concurrent pollers
          // computing off the same CQE all land on the same value, as they did when
          // this was a bare `doneIdx = msn`. A read-modify-write here could reload
          // between the two and apply delta twice, running doneIdx past the NIC.
          uint32_t dbTouched =
              __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          uint32_t cur = wq->doneIdx;
          uint32_t delta = (msn - cur) & MSN_MASK;
          if (delta != 0 && static_cast<int32_t>(delta) <= static_cast<int32_t>(dbTouched - cur)) {
            wq->doneIdx = cur + delta;
          }
        }
      }
    } else {
      // Non-CCQE: warp-parallel poll with color bit alternation.
      //
      // The poll below is only correct when every participating lane shares one
      // CQ: the pollCqLock is acquired by the first active lane and broadcast to
      // the rest, each lane derives its CQ slot from its index within the active
      // mask, and a ballot elects a single lane to commit cq_consumer/doneIdx.
      // Callers can legitimately arrive with lanes on different endpoints (e.g.
      // flush() fans peers across the cooperative group), so group the active
      // lanes by CQ and give each distinct CQ its own turn.
      const int myLaneId = core::WarpLaneId();
      constexpr uint32_t MAX_GREED = 10;
      constexpr uint32_t CQ_DOORBELL_GRACE = 100;
      const unsigned long long myCqKey = reinterpret_cast<unsigned long long>(cq);

      bool needTurn = true;
      for (uint64_t turns = __ballot(needTurn); turns != 0; turns = __ballot(needTurn)) {
        const int lead = __ffsll(static_cast<unsigned long long>(turns)) - 1;
        if (myCqKey != __shfl(myCqKey, lead)) continue;
        needTurn = false;

        const uint64_t activeMask = core::GetActiveLaneMask();
        const uint32_t myLogicalLaneId = core::GetActiveLaneNum(activeMask);
        uint32_t wqeCounter;

        // The poll needs every group lane until the end, so wait for the group's
        // furthest target (thread-scope wait passes one per lane).
        uint32_t target = __shfl(targetIdx, lead);
        for (uint64_t rest = activeMask; rest != 0; rest &= rest - 1) {
          uint32_t t = __shfl(targetIdx, __ffsll(static_cast<unsigned long long>(rest)) - 1);
          if (static_cast<int32_t>(t - target) > 0) target = t;
        }

        while ((wq->doneIdx - target) & PENDING_WORK_MASK) {
          if (!core::spin_lock_try_acquire_shared(&cq->pollCqLock, activeMask)) continue;
          uint32_t greedRemaining = MAX_GREED;
          while ((wq->doneIdx - target) & PENDING_WORK_MASK) {
            const uint64_t oldDoneIdx = wq->doneIdx;
            const uint32_t curConsIdx = cq->cq_consumer;
            uint32_t myCqPos = curConsIdx + myLogicalLaneId;
            const int opcode = core::PollCq<core::ProviderType::PSD>(cq->cqAddr, cq->cqeNum,
                                                                     &myCqPos, &wqeCounter);
            if (opcode > 0) {
              MORI_PRINTF("quietUntil[PSD]: poll err %d\n", opcode);
              assert(false);
            }
            asm volatile("" ::: "memory");
            const uint64_t successMask = __ballot(opcode == 0);
            const int highestLane = core::GetLastActiveLaneID(successMask);
            if (highestLane == -1) continue;
            if (myLaneId == highestLane) {
              // Widen the 24-bit MSN into doneIdx's 32-bit serial space; see the CCQE
              // branch above for why the raw store is wrong and why dbTouchIdx caps it.
              uint32_t dbTouched =
                  __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
              uint32_t cur = wq->doneIdx;
              uint32_t delta = (wqeCounter - cur) & MSN_MASK;

              // Decide before consuming: the doorbell is rung before dbTouchIdx is
              // published (ringAndPublish), so a live MSN can be ahead of the cap, and the
              // color bit is keyed on cq_consumer -- moving it first would drop that
              // completion for good. Left in place, a later pass takes it.
              bool aheadOfDoorbell =
                  delta != 0 && static_cast<int32_t>(delta) > static_cast<int32_t>(dbTouched - cur);
              if (!aheadOfDoorbell) {
                if (delta != 0) wq->doneIdx = cur + delta;

                cq->cq_consumer = myCqPos + 1;
                if (((cq->cq_consumer - cq->cq_dbpos) & (cq->cqeNum - 1)) >= CQ_DOORBELL_GRACE) {
                  cq->cq_dbpos = cq->cq_consumer;
                  core::UpdateCqDbrRecord<core::ProviderType::PSD>(*cq, myCqPos + 1);
                }
              }
            }
            if (!((wq->doneIdx - target) & PENDING_WORK_MASK)) {
              if (wq->doneIdx == oldDoneIdx) break;
              if (greedRemaining == 0) break;
              --greedRemaining;
            }
          }
          core::spin_lock_release_shared(&cq->pollCqLock, activeMask);
          break;
        }
      }
    }
  } else if constexpr (PrvdType == core::ProviderType::MLX5) {
    // MLX5: collapsed CQ — read CQE[0] (volatile), reconstruct the 16-bit
    // wqe_counter against doneIdx, advance via max.
    auto done = [&]() {
      return (int32_t)(__hip_atomic_load(&wq->doneIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) -
                       targetIdx) >= 0;
    };
    volatile core::Mlx5Cqe64* cqe = reinterpret_cast<volatile core::Mlx5Cqe64*>(cq->cqAddr);
    __threadfence();
    while (!done()) {
      uint32_t cons = __hip_atomic_load(&wq->doneIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      uint16_t wqeCounter = BE16TOH(cqe->wqe_counter);
      uint8_t opcode =
          (reinterpret_cast<volatile uint8_t*>(cq->cqAddr)[sizeof(core::Mlx5Cqe64) - 1]) >> 4;
      if (opcode == core::MORI_MLX5_CQE_REQ_ERR || opcode == core::MORI_MLX5_CQE_RESP_ERR) {
        auto error = core::Mlx5HandleErrorCqe(reinterpret_cast<core::Mlx5ErrCqe*>(cq->cqAddr));
        MORI_PRINTF("quietUntil[MLX5]: CQE error %s\n", core::WcStatusString(error));
        assert(false);
        break;
      }
      // Rebuild the 32-bit completion from the 16-bit wqe_counter via the forward
      // delta, accepted only within (cons, dbTouchIdx] to drop stale CQEs. window
      // is signed: once doneIdx reaches dbTouchIdx it is <= 0 and rejects all.
      uint16_t comp16 = static_cast<uint16_t>(wqeCounter + 1);
      uint16_t delta = static_cast<uint16_t>(comp16 - static_cast<uint16_t>(cons));
      uint32_t dbTouched =
          __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      int32_t window = static_cast<int32_t>(dbTouched - cons);
      uint32_t completed = cons;
      if (delta != 0 && static_cast<int32_t>(delta) <= window) {
        completed = cons + delta;
      }
      core::AtomicMaxSerial(&wq->doneIdx, completed);
      asm volatile("" ::: "memory");
    }
    __threadfence();
  } else if constexpr (PrvdType == core::ProviderType::BNXT) {
    // BNXT: collapsed CQ (cqeNum==1) — single poller (pollCqLock); others spin
    // re-reading doneIdx (the holder advances it). Reconstruct the completed count
    // from CQE con_indx against dbTouchIdx, advance doneIdx via max. Non-blocking
    // PollCqOnce (cco flow-control may wait on slots not yet doorbelled, so a
    // blocking poll would deadlock).
    const uint32_t mask = wq->sqWqeNum - 1;  // sqWqeNum is a power of two
    auto done = [&]() {
      return (int32_t)(__hip_atomic_load(&wq->doneIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) -
                       targetIdx) >= 0;
    };
    while (!done()) {
      if (!core::AcquireLockOnce(&cq->pollCqLock)) continue;
      __threadfence();
      while (!done()) {
        uint32_t consIdxIgnored = 0;  // cqeNum==1 always reads CQE[0]
        uint32_t wqeCounter = 0;
        int opcode = core::PollCqOnce<core::ProviderType::BNXT>(cq->cqAddr, cq->cqeNum,
                                                                consIdxIgnored, &wqeCounter);
        if (opcode < 0) continue;  // no new completion yet
        if (opcode != BNXT_RE_REQ_ST_OK) {
          MORI_PRINTF("quietUntil[BNXT]: CQE error opcode=%d\n", opcode);
          assert(false);
          break;
        }
        // con_indx is the consumed count mod sqWqeNum: rebuild the serial as a
        // forward delta from doneIdx, as the mlx5 drain does with wqe_counter.
        // Anchoring on dbTouchIdx instead (largest congruent V <= dbTouchIdx, minus
        // sqWqeNum when it overshot) went a whole queue depth *backwards* whenever
        // the CQE ran ahead of dbTouchIdx -- routine, since the doorbell is rung
        // before dbTouchIdx is published -- and as a raw word that value won the
        // atomic max this used to be and pinned doneIdx for good. Issue #626.
        // Flow control never leaves sqWqeNum WQEs outstanding, so delta == 0 is
        // unambiguously "nothing new" rather than a full queue.
        uint32_t cur = __hip_atomic_load(&wq->doneIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        uint32_t dbTouch =
            __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        uint32_t delta = (wqeCounter - cur) & mask;
        // Still capped at what was doorbelled: con_indx alone cannot tell a live
        // completion from a stale one. Refusing one costs nothing -- PollSingleCqe is
        // level-triggered for cqeNum == 1, so the next pass re-reads the same value.
        if (delta != 0 && static_cast<int32_t>(delta) <= static_cast<int32_t>(dbTouch - cur)) {
          // Sole writer under pollCqLock, and delta > 0 is already an advance.
          __hip_atomic_store(&wq->doneIdx, cur + delta, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
      }
      __threadfence();
      core::ReleaseLock(&cq->pollCqLock);
    }
  }
}

// BNXT: exclusive prefix-sum of psnCnt over active lanes. Returns this lane's
// prefix; *outTotal = warp total. All active lanes must call together.
__device__ inline static uint32_t warpActivePsnPrefix(uint32_t psnCnt, uint64_t activemask,
                                                      uint32_t* outTotal) {
  const uint32_t myPhys = static_cast<uint32_t>(__lane_id());
  uint32_t excl = 0, total = 0;
  uint64_t m = activemask;
  while (m) {
    int l = __ffsll(static_cast<unsigned long long>(m)) - 1;
    uint32_t v = __shfl(psnCnt, l);
    total += v;
    if (static_cast<uint32_t>(l) < myPhys) excl += v;
    m &= m - 1;
  }
  *outTotal = total;
  return excl;
}

// BNXT warp-aggregate PSN: each active lane contributes dataPsnCnt data packets,
// the leader optionally one signal packet. The leader advances wq->msnPack once by
// the warp totals; returns this lane's data-PSN base and the signal PSN (outSignalPsn).
// BNXT PSN advances by PACKET count, not WQE count.
__device__ inline static uint32_t warpAggregateBnxtPsn(core::WorkQueueHandle* wq,
                                                       uint32_t dataPsnCnt, bool hasSignalPacket,
                                                       uint32_t totalWqes, uint64_t activemask,
                                                       int leaderLane, bool isLeader,
                                                       uint32_t* outSignalPsn) {
  uint32_t warpDataPsnTotal = 0;
  uint32_t myExcl = warpActivePsnPrefix(dataPsnCnt, activemask, &warpDataPsnTotal);
  uint32_t warpTotalPsn = warpDataPsnTotal + (hasSignalPacket ? 1u : 0u);
  uint32_t warpPsnBase = 0;
  if (isLeader) {
    uint32_t slotIgnored = 0;
    core::atomic_add_packed_msn_and_psn(&wq->msnPack, totalWqes, warpTotalPsn, &slotIgnored,
                                        &warpPsnBase);
  }
  warpPsnBase = __shfl(warpPsnBase, leaderLane);
  if (outSignalPsn) *outSignalPsn = warpPsnBase + warpDataPsnTotal;
  return warpPsnBase + myExcl;
}

// ── Doorbell coalescing ──────────────────────────────────────────────────────
//
// A post reserves SQ slots (postIdx) and writes its WQEs. An Immediate post first
// in line (dbTouchIdx == its first slot) rings for itself. Otherwise it
// publishes a ready mark in wq->readyMarks at its first slot:
// tag = (first index << 32) | count, plus the doorbell value its last WQE
// produced. Whoever holds the QP's doorbell lock (wq->postSendLock) walks the
// marks forward from dbTouchIdx, rings ONCE for the whole contiguous ready run,
// and publishes the new dbTouchIdx. A post is done when dbTouchIdx has passed
// its last WQE, whoever rang.
//
// So a post behind others does not wait for each of them to ring in turn, a
// burst of posts on one QP shares doorbells, and a Deferred post skips ringing:
// the next ring to sweep past it picks it up.
//
// dbTouchIdx keeps its meaning, "the NIC has been told about every WQE below
// this", which quietUntil's MSN cap and the SQ space check rely on. The sweep
// only crosses a slot whose mark carries that slot's own index, so it never rings
// for a WQE that is reserved but not yet written (#625). Every post rewrites the
// tag at its first slot -- its
// mark, or count 0 on the fast path and for CallerOrdered posts -- so a stale tag
// carries the index of the last post that started there, and a never-written one
// has count 0. A stale tag matches only if no post started at that slot for
// exactly a multiple of 2^32 WQEs.
//
// A CallerOrdered post neither marks nor rings, and its flush rings straight up
// to a postIdx snapshot without reading marks: by contract every post below the
// snapshot has returned, and only CallerOrdered handles touch such a QP.

// Wait until this wave's stores have completed: enough for coherent targets
// (agent-scope atomics, the uncached SQ rings), with no L2 write-back.
__device__ inline static void waitStoresComplete() {
#if defined(__GFX12__)
  __asm__ volatile("s_wait_storecnt 0x0" ::: "memory");  // gfx12 has no s_waitcnt
#else
  __builtin_amdgcn_s_waitcnt(0);
#endif
}

// The fence a post takes after its WQE stores, at agent or system scope. A PSD WQE ends with a
// system-scope release store of its flags, which has already written back L2 and waited for this
// wave's stores, so for PSD only the wait is left: a second write-back costs a round trip per post
// and orders nothing more. The other providers' WQE stores are plain, so they keep the fence.
// This relies on every PSD post cco issues being a WRITE/inline/atomic WQE, whose flags store is
// system scope (ionic_device_primitives.hpp). IonicPostSend's flags store is only agent scope: a
// cco PSD SEND would need the full fence back.
template <core::ProviderType PrvdType, bool kSystem>
__device__ inline static void fenceAfterWqes() {
  if constexpr (PrvdType == core::ProviderType::PSD) {
    waitStoresComplete();
  } else if constexpr (kSystem) {
    __threadfence_system();
  } else {
    __threadfence();
  }
}

__device__ inline static uint64_t readyTag(uint32_t base, uint32_t count) {
  return (static_cast<uint64_t>(base) << 32) | count;
}

// Retire the old mark at a post's first slot: count 0 never matches.
__device__ inline static void retireReadyTag(core::WorkQueueHandle* wq, uint32_t base) {
  __hip_atomic_store(&wq->readyMarks[base & (wq->sqWqeNum - 1)].tag, readyTag(base, 0),
                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Memory ordering here follows the rest of this file: relaxed agent-scope atomics
// (coherent across XCDs without flushing L2) ordered by explicit system fences.
// Acquire/release at agent scope would add an L2 invalidate or write-back to
// every post, which measured at ~2 us on MI308X.

// Publish [base, base + count) as written. Called by one lane per post, after
// every lane's WQE stores: the fence makes them, and dbrVal, visible to the NIC
// and to other waves before the tag is.
template <core::ProviderType PrvdType>
__device__ inline static void markWqesReady(core::WorkQueueHandle* wq, uint32_t base,
                                            uint32_t count, uint64_t dbrVal) {
  core::WqeReadyMark* mark = &wq->readyMarks[base & (wq->sqWqeNum - 1)];
  __hip_atomic_store(&mark->dbrVal, dbrVal, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  fenceAfterWqes<PrvdType, true>();
  __hip_atomic_store(&mark->tag, readyTag(base, count), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// The WQE count of the post at `idx` if it has published its mark, else 0.
__device__ inline static uint32_t readyCount(core::WorkQueueHandle* wq, uint32_t idx) {
  uint64_t tag = __hip_atomic_load(&wq->readyMarks[idx & (wq->sqWqeNum - 1)].tag, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
  return static_cast<uint32_t>(tag >> 32) == idx ? static_cast<uint32_t>(tag) : 0;
}

// Walk the active lane mask, ringing one lane's doorbell at a time. Needed by
// ALL providers when several lanes ring different QPs together: PSD/BNXT share
// one dbrAddr across QPs (Ionic per ibv_context; BNXT per UAR page), and MLX5 —
// despite a per-QP dbrAddr — still loses doorbell stores when multiple lanes
// issue them in a single SIMT step (the stores coalesce and only one survives,
// leaving the other QPs' WQEs unfetched → hang). Serializing per lane avoids it.
// No __syncwarp: wavefronts are lock-step (predication already orders the stores)
// and a __syncwarp would deadlock on divergent entry.
template <core::ProviderType PrvdType>
__device__ inline static void ringDoorbellWalk(core::WorkQueueHandle* wq, uint32_t dbrRecVal,
                                               uint64_t dbrVal) {
  if constexpr (PrvdType == core::ProviderType::BNXT) {
    // BNXT: single shared DBR record for the UAR page → update once up front.
    core::UpdateSendDbrRecord<PrvdType>(wq->dbrRecAddr, dbrRecVal);
    __threadfence_system();
  }
  uint64_t mask = core::GetActiveLaneMask();
  while (mask) {
    int lane = __ffsll(static_cast<unsigned long long>(mask)) - 1;
    if (__lane_id() == lane) {
      // MLX5 keeps a *per-QP* DBR record, so each lane must publish its own
      // producer index right before its doorbell store (BNXT did this once
      // above; PSD has no separate DBR-record write on this path).
      if constexpr (PrvdType == core::ProviderType::MLX5) {
        core::UpdateSendDbrRecord<PrvdType>(wq->dbrRecAddr, dbrRecVal);
        __threadfence_system();
      }
      core::RingDoorbell<PrvdType>(wq->dbrAddr, dbrVal);
    }
    mask &= ~(1ull << lane);
  }
}

__device__ inline static bool tryLockDoorbell(core::WorkQueueHandle* wq) {
  uint32_t unlocked = 0;
  return __hip_atomic_compare_exchange_strong(&wq->postSendLock, &unlocked, 1u, __ATOMIC_RELAXED,
                                              __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// The next holder must see the dbTouchIdx this one published. That store is a
// coherent (agent-scope atomic) store, so waiting for it to complete is enough;
// a release here would also write back L2.
__device__ inline static void unlockDoorbell(core::WorkQueueHandle* wq) {
  waitStoresComplete();
  __hip_atomic_store(&wq->postSendLock, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// The right to ring from dbTouchIdx: held by the doorbell lock, or by the post
// whose first WQE is at dbTouchIdx and which has not marked it (nobody else can
// move dbTouchIdx past an unmarked slot -- bar a CallerOrdered flush, which by
// contract runs with no post in flight). With it, and the WQEs in [from, to)
// written and visible to the NIC: ring once for them and publish `to`.
template <core::ProviderType PrvdType>
__device__ inline static void ringAndPublish(core::RdmaEndpointDevice* ep, uint32_t from,
                                             uint32_t to, uint64_t dbrVal) {
  core::WorkQueueHandle* wq = &ep->wqHandle;
  ringDoorbellWalk<PrvdType>(wq, to, dbrVal);
  // The doorbell must land before whoever sees the new dbTouchIdx rings a later one. PSD rings
  // with the doorbell store alone (no DBR record), so waiting for it to complete is enough.
  fenceAfterWqes<PrvdType, true>();
  __hip_atomic_fetch_add(&ep->cqHandle.needConsIdx, to - from, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(&wq->dbTouchIdx, to, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Walk the ready marks from `to` and return where the contiguous ready run ends;
// *lastBase is the first index of its last post. Each mark read is a coherent
// load (~1 us on MI308X), so read kScanBatch slots at once and walk them in
// registers: a run of single-WQE posts costs one round trip per batch instead
// of one per post. A slot inside a multi-WQE post holds a stale mark, which is
// harmless; the walk only looks at slots where a post starts.
__device__ inline static uint32_t scanReady(core::WorkQueueHandle* wq, uint32_t to,
                                            uint32_t* lastBase) {
  constexpr uint32_t kScanBatch = 8;
  const uint32_t mask = wq->sqWqeNum - 1;
  while (true) {
    uint64_t tags[kScanBatch];
#pragma unroll
    for (uint32_t i = 0; i < kScanBatch; i++) {
      tags[i] = __hip_atomic_load(&wq->readyMarks[(to + i) & mask].tag, __ATOMIC_RELAXED,
                                  __HIP_MEMORY_SCOPE_AGENT);
    }
    const uint32_t start = to;
#pragma unroll
    for (uint32_t i = 0; i < kScanBatch; i++) {
      if (to - start != i) continue;  // `to` is not at this slot
      if (static_cast<uint32_t>(tags[i] >> 32) != to || static_cast<uint32_t>(tags[i]) == 0) {
        return to;
      }
      *lastBase = to;
      to += static_cast<uint32_t>(tags[i]);
    }
  }
}

// If the post at dbTouchIdx is ready and the doorbell lock is free, ring for the
// contiguous ready run and publish dbTouchIdx. Returns without waiting otherwise:
// either the lock holder will cover the run, or the post at dbTouchIdx is still
// being written and its owner will. Lanes on different QPs may call this
// together; lanes on the same QP contend for its lock and one wins.
//
// No fence before ringing: every marked post fenced its WQEs to system scope
// before publishing its mark, and the doorbell store depends on having read it.
template <core::ProviderType PrvdType>
__device__ inline static void ringReady(core::RdmaEndpointDevice* ep) {
  core::WorkQueueHandle* wq = &ep->wqHandle;
  if (wq->readyMarks == nullptr) return;  // a hand-built endpoint with no SQ (unit tests)
  uint32_t from = __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  if (readyCount(wq, from) == 0 || !tryLockDoorbell(wq)) return;
  // Re-read under the lock: the previous holder may have moved it.
  from = __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  uint32_t lastBase = from;
  uint32_t to = scanReady(wq, from, &lastBase);
  if (to != from) {
    // The address depends on the marks just read, so this load comes after them.
    uint64_t dbrVal = __hip_atomic_load(&wq->readyMarks[lastBase & (wq->sqWqeNum - 1)].dbrVal,
                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    ringAndPublish<PrvdType>(ep, from, to, dbrVal);
  }
  unlockDoorbell(wq);
}

// Ring until the NIC has been told about every WQE below `target`. Each
// non-CallerOrdered post below a postIdx snapshot eventually rings for itself or
// marks, so this terminates; CallerOrdered posts never mark (contract (b)).
template <core::ProviderType PrvdType>
__device__ inline static void ringUntil(core::RdmaEndpointDevice* ep, uint32_t target) {
  core::WorkQueueHandle* wq = &ep->wqHandle;
  while (static_cast<int32_t>(
             __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) -
             target) < 0) {
    ringReady<PrvdType>(ep);
  }
}

// Finish a post of `count` WQEs at `base` whose last WQE yielded `dbrVal`: mark
// it ready and, unless deferred, return once a doorbell covers it.
//
// Fast path: a post that is first in line (dbTouchIdx == base) rings for itself
// without a mark or the lock: one system fence before the doorbell, as when every
// post rang its own. It does not look for ready posts behind it -- that read
// costs as much as the doorbell -- they ring for themselves once it publishes.
//
// CallerOrdered: no mark, no ring; retire the slot's old tag and return once the
// stores have completed, so the caller can order this post before its flush.
template <core::ProviderType PrvdType, bool DeferDoorbell, bool CallerOrdered = false>
__device__ inline static void submitWqes(core::RdmaEndpointDevice* ep, uint32_t base,
                                         uint32_t count, uint64_t dbrVal) {
  static_assert(!CallerOrdered || DeferDoorbell, "CallerOrdered posts are deferred");
  if constexpr (CallerOrdered) {
    retireReadyTag(&ep->wqHandle, base);
    __asm__ volatile("" ::: "memory");  // keep the WQE stores above the wait
    waitStoresComplete();
    return;
  }
  core::WorkQueueHandle* wq = &ep->wqHandle;
  bool rang = false;
  if constexpr (!DeferDoorbell) {
    if (__hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == base) {
      retireReadyTag(wq, base);          // see "Doorbell coalescing"
      fenceAfterWqes<PrvdType, true>();  // our WQEs, before the doorbell
      ringAndPublish<PrvdType>(ep, base, base + count, dbrVal);
      rang = true;
    }
  }
  if (!rang) markWqesReady<PrvdType>(wq, base, count, dbrVal);
  // Lanes of one wave can post to one QP (thread-scope signal): all of them ring
  // or mark before any spins. Convergent, so -O2 cannot fold this back into an
  // if/else that runs the spin while the ringing lane is masked off.
  __builtin_amdgcn_wave_barrier();
  if constexpr (!DeferDoorbell) {
    if (!rang) ringUntil<PrvdType>(ep, base + count);
  }
}

// Wait until the SQ has room for the WQEs up to `end`. Each pass first rings for
// whatever is ready, then drains to dbTouchIdx: waiting on a reservation instead
// could wait on WQEs nobody will ring -- a deferred post's, or our own.
template <core::ProviderType PrvdType>
__device__ inline static void waitSqSpaceUntil(core::RdmaEndpointDevice* ep, uint32_t end) {
  core::WorkQueueHandle* wq = &ep->wqHandle;
  while (true) {
    // All uint32_t: widening to uint64_t leaves `end` wrapping in 32 bits while
    // dbTouched does not, so the difference underflows and this loop spins forever
    // on an empty SQ. Issue #626.
    uint32_t dbTouched =
        __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    uint32_t dbDone = __hip_atomic_load(&wq->doneIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    uint32_t numActiveSqEntries = dbTouched - dbDone;
    uint32_t numFreeEntries = wq->sqWqeNum - numActiveSqEntries;
    uint32_t entriesUntilEnd = end - dbTouched;
    if (numFreeEntries > entriesUntilEnd) break;
    ringReady<PrvdType>(ep);
    quietUntil<PrvdType>(
        ep, __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
  }
}

// Reserve numWqesNeeded SQ slots (per-lane) and wait for SQ space. BNXT also
// reserves lanePsnCnt packet PSNs on wq->msnPack and returns the base via
// outPsnBase (advances by PACKET count); lanePsnCnt/outPsnBase ignored elsewhere.
template <core::ProviderType PrvdType>
__device__ inline static uint32_t reserveWqeSlots(core::RdmaEndpointDevice* ep,
                                                  uint32_t numWqesNeeded, uint32_t lanePsnCnt = 0,
                                                  uint32_t* outPsnBase = nullptr) {
  core::WorkQueueHandle* wq = &ep->wqHandle;

  uint32_t curPostIdx = atomicAdd(&wq->postIdx, numWqesNeeded);
  if constexpr (PrvdType == core::ProviderType::BNXT) {
    uint32_t slotIgnored = 0;
    uint32_t psnBase = 0;
    core::atomic_add_packed_msn_and_psn(&wq->msnPack, numWqesNeeded, lanePsnCnt, &slotIgnored,
                                        &psnBase);
    if (outPsnBase) *outPsnBase = psnBase;
  }
  waitSqSpaceUntil<PrvdType>(ep, curPostIdx + numWqesNeeded);
  return curPostIdx;
}

// Warp-aggregate flow control: wait until the SQ has room for [base, base+totalWqes).
template <core::ProviderType PrvdType>
__device__ inline static void waitSqSpace(core::RdmaEndpointDevice* ep, uint32_t base,
                                          uint32_t totalWqes) {
  waitSqSpaceUntil<PrvdType>(ep, base + totalWqes);
}

template <core::ProviderType PrvdType>
__device__ inline static uint32_t getAtomicWqeCount(core::atomicType amo_op, uint32_t bytes) {
  if constexpr (PrvdType == core::ProviderType::MLX5) {
    // MLX5: some extended atomic ops need 2 WQEs (64-bit masked CAS)
    return core::get_num_wqes_in_atomic(amo_op, bytes);
  } else {
    // PSD/BNXT: always 1 WQE per atomic
    return 1;
  }
}

// putImpl - post one warp-aggregated put for the active lanes (all targeting this
// ep/qpn; the facade groups by QP). Each lane posts its data WQE into a contiguous
// reservation; the leader posts the shared signal WQE and submits once (per mode).
template <core::ProviderType PrvdType, bool DeferDoorbell = false, bool CallerOrdered = false>
__device__ inline static void putImpl(
    // Hardware resources (already selected endpoint)
    core::RdmaEndpointDevice* ep, uint32_t qpn,

    // Data transfer parameters (already parsed addresses and keys)
    uintptr_t localAddr, uint32_t localKey,    // local buffer
    uintptr_t remoteAddr, uint32_t remoteKey,  // remote buffer
    size_t bytes,

    // Signal parameters (already parsed)
    bool hasSignal, uintptr_t signalRemoteAddr, uint32_t signalRemoteKey, ccoGdaSignalOp_t signalOp,
    uint64_t signalOpArg) {
  core::WorkQueueHandle* wq = &ep->wqHandle;
  uint32_t signalWqes =
      hasSignal ? getAtomicWqeCount<PrvdType>(core::AMO_FETCH_ADD, sizeof(uint64_t)) : 0;

  uint64_t activemask = core::GetActiveLaneMask();
  int leaderLane = core::GetLastActiveLaneID(activemask);
  uint32_t numActiveLanes = core::GetActiveLaneCount(activemask);
  uint32_t myLogicalLaneId = core::GetActiveLaneNum(activemask);
  bool isLeader = (myLogicalLaneId == numActiveLanes - 1);
  uint32_t totalWqes = numActiveLanes + signalWqes;

  uint32_t base = 0;
  if (isLeader) base = atomicAdd(&wq->postIdx, totalWqes);
  base = __shfl(base, leaderLane);
  uint32_t mySlot = base + myLogicalLaneId;
  uint32_t signalSlot = base + numActiveLanes;
  uintptr_t atomicLaddr = reinterpret_cast<uintptr_t>(ep->atomicIbuf.addr);
  uint32_t atomicLkey = ep->atomicIbuf.lkey;

  if constexpr (PrvdType == core::ProviderType::BNXT) {
    // Reserve per-packet PSNs before the SQ-space wait so PSN order matches slot
    // order across concurrent warps, then post with packet PSN.
    uint32_t dataPsnCnt = (bytes == 0) ? 1 : (bytes + wq->mtuSize - 1) / wq->mtuSize;
    uint32_t sigPsn = 0;
    uint32_t dataPsn = warpAggregateBnxtPsn(wq, dataPsnCnt, hasSignal, totalWqes, activemask,
                                            leaderLane, isLeader, &sigPsn);
    waitSqSpace<PrvdType>(ep, base, totalWqes);
    uint64_t dbrVal =
        core::PostWrite<PrvdType>(*wq, mySlot, mySlot, dataPsn, true /*cqeSignal*/, qpn, localAddr,
                                  localKey, remoteAddr, remoteKey, bytes);
    __threadfence();
    if (isLeader) {
      if (hasSignal) {
        dbrVal = core::PostAtomic<PrvdType, uint64_t>(
            *wq, signalSlot, signalSlot, sigPsn, true /*cqeSignal*/, qpn, atomicLaddr, atomicLkey,
            signalRemoteAddr, signalRemoteKey, signalOpArg, 0 /*compare*/, core::AMO_FETCH_ADD);
      }
      submitWqes<PrvdType, DeferDoorbell, CallerOrdered>(ep, base, totalWqes, dbrVal);
    }
  } else {
    // MLX5/PSD: the WQE slot index doubles as the PSN.
    waitSqSpace<PrvdType>(ep, base, totalWqes);
    uint64_t dbrVal =
        core::PostWrite<PrvdType>(*wq, mySlot, mySlot, mySlot, true /*cqeSignal*/, qpn, localAddr,
                                  localKey, remoteAddr, remoteKey, bytes);
    fenceAfterWqes<PrvdType, false>();
    if (isLeader) {
      if (hasSignal) {
        dbrVal = core::PostAtomic<PrvdType, uint64_t>(
            *wq, signalSlot, signalSlot, signalSlot, true /*cqeSignal*/, qpn, atomicLaddr,
            atomicLkey, signalRemoteAddr, signalRemoteKey, signalOpArg, 0 /*compare*/,
            core::AMO_FETCH_ADD);
      }
      submitWqes<PrvdType, DeferDoorbell, CallerOrdered>(ep, base, totalWqes, dbrVal);
    }
  }
}

// putValueImpl - Inline write of the low `bytes` of a small value. One group per
// call (the facade groups lanes by QP); same warp-aggregate posting as putImpl.
template <core::ProviderType PrvdType, typename T, bool DeferDoorbell = false,
          bool CallerOrdered = false>
__device__ inline static void putValueImpl(core::RdmaEndpointDevice* ep, uint32_t qpn,
                                           uintptr_t remoteAddr, uint32_t remoteKey, T value,
                                           bool hasSignal, uintptr_t signalRemoteAddr,
                                           uint32_t signalRemoteKey, ccoGdaSignalOp_t signalOp,
                                           uint64_t signalOpArg, size_t bytes) {
  static_assert(sizeof(T) <= 8, "putValue only supports types <= 8 bytes");

  core::WorkQueueHandle* wq = &ep->wqHandle;
  uint32_t signalWqes =
      hasSignal ? getAtomicWqeCount<PrvdType>(core::AMO_FETCH_ADD, sizeof(uint64_t)) : 0;

  uint64_t activemask = core::GetActiveLaneMask();
  int leaderLane = core::GetLastActiveLaneID(activemask);
  uint32_t numActiveLanes = core::GetActiveLaneCount(activemask);
  uint32_t myLogicalLaneId = core::GetActiveLaneNum(activemask);
  bool isLeader = (myLogicalLaneId == numActiveLanes - 1);
  uint32_t totalWqes = numActiveLanes + signalWqes;

  uint32_t base = 0;
  if (isLeader) base = atomicAdd(&wq->postIdx, totalWqes);
  base = __shfl(base, leaderLane);
  uint32_t mySlot = base + myLogicalLaneId;
  uint32_t signalSlot = base + numActiveLanes;
  uintptr_t atomicLaddr = reinterpret_cast<uintptr_t>(ep->atomicIbuf.addr);
  uint32_t atomicLkey = ep->atomicIbuf.lkey;

  if constexpr (PrvdType == core::ProviderType::BNXT) {
    // Reserve per-packet PSNs first (inline write is 1 packet), then post.
    uint32_t sigPsn = 0;
    uint32_t dataPsn = warpAggregateBnxtPsn(wq, /*dataPsnCnt=*/1, hasSignal, totalWqes, activemask,
                                            leaderLane, isLeader, &sigPsn);
    waitSqSpace<PrvdType>(ep, base, totalWqes);
    uint64_t dbrVal =
        core::PostWriteInline<PrvdType>(*wq, mySlot, mySlot, dataPsn, true /*cqeSignal*/, qpn,
                                        &value, remoteAddr, remoteKey, bytes);
    __threadfence();
    if (isLeader) {
      if (hasSignal) {
        dbrVal = core::PostAtomic<PrvdType, uint64_t>(
            *wq, signalSlot, signalSlot, sigPsn, true /*cqeSignal*/, qpn, atomicLaddr, atomicLkey,
            signalRemoteAddr, signalRemoteKey, signalOpArg, 0, core::AMO_FETCH_ADD);
      }
      submitWqes<PrvdType, DeferDoorbell, CallerOrdered>(ep, base, totalWqes, dbrVal);
    }
  } else {
    // MLX5/PSD: the WQE slot index doubles as the PSN.
    waitSqSpace<PrvdType>(ep, base, totalWqes);
    uint64_t dbrVal = core::PostWriteInline<PrvdType>(
        *wq, mySlot, mySlot, mySlot, true /*cqeSignal*/, qpn, &value, remoteAddr, remoteKey, bytes);
    fenceAfterWqes<PrvdType, false>();
    if (isLeader) {
      if (hasSignal) {
        dbrVal = core::PostAtomic<PrvdType, uint64_t>(
            *wq, signalSlot, signalSlot, signalSlot, true /*cqeSignal*/, qpn, atomicLaddr,
            atomicLkey, signalRemoteAddr, signalRemoteKey, signalOpArg, 0, core::AMO_FETCH_ADD);
      }
      submitWqes<PrvdType, DeferDoorbell, CallerOrdered>(ep, base, totalWqes, dbrVal);
    }
  }
}

// getImpl - RDMA read. One group per call (the facade groups lanes by QP):
// each active lane posts its read WQE into a contiguous reservation, the leader
// submits once (per mode).
template <core::ProviderType PrvdType, bool DeferDoorbell = false, bool CallerOrdered = false>
__device__ inline static void getImpl(core::RdmaEndpointDevice* ep, uint32_t qpn,
                                      uintptr_t localAddr, uint32_t localKey, uintptr_t remoteAddr,
                                      uint32_t remoteKey, size_t bytes) {
  core::WorkQueueHandle* wq = &ep->wqHandle;
  uint64_t activemask = core::GetActiveLaneMask();
  int leaderLane = core::GetLastActiveLaneID(activemask);
  uint32_t numActiveLanes = core::GetActiveLaneCount(activemask);
  uint32_t myLogicalLaneId = core::GetActiveLaneNum(activemask);
  bool isLeader = (myLogicalLaneId == numActiveLanes - 1);
  uint32_t totalWqes = numActiveLanes;

  uint32_t base = 0;
  if (isLeader) base = atomicAdd(&wq->postIdx, totalWqes);
  base = __shfl(base, leaderLane);
  uint32_t mySlot = base + myLogicalLaneId;

  if constexpr (PrvdType == core::ProviderType::BNXT) {
    // Reserve per-packet PSNs first (read consumes response-packet PSNs), then post.
    uint32_t dataPsnCnt = (bytes == 0) ? 1 : (bytes + wq->mtuSize - 1) / wq->mtuSize;
    uint32_t dataPsn = warpAggregateBnxtPsn(wq, dataPsnCnt, /*hasSignalPacket=*/false, totalWqes,
                                            activemask, leaderLane, isLeader,
                                            /*outSignalPsn=*/nullptr);
    waitSqSpace<PrvdType>(ep, base, totalWqes);
    uint64_t dbrVal =
        core::PostRead<PrvdType>(*wq, mySlot, mySlot, dataPsn, true /*cqeSignal*/, qpn, localAddr,
                                 localKey, remoteAddr, remoteKey, bytes);
    __threadfence();
    if (isLeader) submitWqes<PrvdType, DeferDoorbell, CallerOrdered>(ep, base, totalWqes, dbrVal);
  } else {
    // MLX5/PSD: the WQE slot index doubles as the PSN.
    waitSqSpace<PrvdType>(ep, base, totalWqes);
    uint64_t dbrVal = core::PostRead<PrvdType>(*wq, mySlot, mySlot, mySlot, true /*cqeSignal*/, qpn,
                                               localAddr, localKey, remoteAddr, remoteKey, bytes);
    __threadfence();
    if (isLeader) submitWqes<PrvdType, DeferDoorbell, CallerOrdered>(ep, base, totalWqes, dbrVal);
  }
}

// FlushAsync: snapshot the reservation counter and make sure the NIC has been
// told about every WQE below it, deferred ones included, so a later wait() can
// drain to it.
//
// postIdx is a *reservation* counter: a snapshot routinely covers slots whose
// owner is still writing them, and ringUntil waits for those owners.
template <core::ProviderType PrvdType>
__device__ inline static void flushAsyncImpl(core::RdmaEndpointDevice* ep, uint32_t* outPostIdx) {
  core::WorkQueueHandle* wq = &ep->wqHandle;

  uint32_t postIdx = __hip_atomic_load(&wq->postIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  *outPostIdx = postIdx;

  // Keep flush's release semantics: prior local writes must be visible before the
  // caller treats the transfer as handed off.
  __threadfence_system();
  ringUntil<PrvdType>(ep, postIdx);
}

// The doorbell value that tells the NIC about every WQE below postIdx (the
// pre-#625 flush computed it the same way).
template <core::ProviderType PrvdType>
__device__ inline static uint64_t buildFlushDbrVal(core::WorkQueueHandle* wq, uint32_t postIdx,
                                                   uint32_t qpn) {
  uint32_t lastWqeIdx = (postIdx - 1) & (wq->sqWqeNum - 1);
  if constexpr (PrvdType == core::ProviderType::PSD) {
    return wq->sq_dbval | (postIdx & (wq->sqWqeNum - 1));
  } else if constexpr (PrvdType == core::ProviderType::MLX5) {
    uintptr_t wqeAddr =
        reinterpret_cast<uintptr_t>(wq->sqAddr) + (lastWqeIdx << core::MORI_MLX5_SEND_WQE_SHIFT);
    return *reinterpret_cast<volatile uint64_t*>(wqeAddr);
  } else {
    uint8_t flags = (postIdx >> (__ffs(wq->sqWqeNum) - 1)) & 0x1;
    uint32_t epoch = (flags & BNXT_RE_FLAG_EPOCH_TAIL_MASK) << BNXT_RE_DB_EPOCH_TAIL_SHIFT;
    return core::bnxt_re_init_db_hdr(
        ((postIdx & (wq->sqWqeNum - 1)) * BNXT_RE_NUM_SLOT_PER_WQE) | epoch, 0, qpn,
        BNXT_RE_QUE_TYPE_SQ);
  }
}

// flushAsync on a CallerOrdered handle: every post below the snapshot has
// returned (the caller's contract), so ring once straight up to it without
// reading marks, under the doorbell lock, which orders us against another
// flusher. Lanes of one
// wave may flush one QP: a loser retries in the loop rather than spinning on the
// lock while the winner waits for it to reconverge.
template <core::ProviderType PrvdType>
__device__ inline static void flushAsyncOrderedImpl(core::RdmaEndpointDevice* ep,
                                                    uint32_t* outPostIdx) {
  core::WorkQueueHandle* wq = &ep->wqHandle;
  uint32_t postIdx = __hip_atomic_load(&wq->postIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  *outPostIdx = postIdx;
  __threadfence_system();  // our prior writes, before the doorbell; each post waited for its WQEs
  while (static_cast<int32_t>(
             __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) -
             postIdx) < 0) {
    if (!tryLockDoorbell(wq)) continue;
    uint32_t from = __hip_atomic_load(&wq->dbTouchIdx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (static_cast<int32_t>(postIdx - from) > 0) {
      ringAndPublish<PrvdType>(ep, from, postIdx, buildFlushDbrVal<PrvdType>(wq, postIdx, ep->qpn));
    }
    unlockDoorbell(wq);
  }
}

// flushAsync as a handle in this doorbell mode does it.
template <core::ProviderType PrvdType, bool CallerOrdered>
__device__ inline static void flushAsyncFor(core::RdmaEndpointDevice* ep, uint32_t* outPostIdx) {
  if constexpr (CallerOrdered) {
    flushAsyncOrderedImpl<PrvdType>(ep, outPostIdx);
  } else {
    flushAsyncImpl<PrvdType>(ep, outPostIdx);
  }
}

template <core::ProviderType PrvdType>
__device__ inline static void waitImpl(core::RdmaEndpointDevice* ep, uint32_t postIdx) {
  quietUntil<PrvdType>(ep, postIdx);
}

template <core::ProviderType PrvdType>
__device__ inline static void signalImpl(core::RdmaEndpointDevice* ep, uint32_t qpn,
                                         uintptr_t signalRemoteAddr, uint32_t signalRemoteKey,
                                         ccoGdaSignalOp_t signalOp, uint64_t signalOpArg) {
  core::WorkQueueHandle* wq = &ep->wqHandle;
  // RDMA atomic requires a local buffer for the FetchAdd result (even if unused).
  uintptr_t atomicLaddr = reinterpret_cast<uintptr_t>(ep->atomicIbuf.addr);
  uint32_t atomicLkey = ep->atomicIbuf.lkey;
  uint64_t addValue = (signalOp == ccoGdaSignalInc) ? 1 : signalOpArg;

  if constexpr (PrvdType == core::ProviderType::BNXT) {
    // Reserve a WQE slot + 1 packet PSN; post the atomic with the packet PSN.
    uint32_t psnBase = 0;
    uint32_t curPostIdx = reserveWqeSlots<PrvdType>(ep, 1, /*lanePsnCnt=*/1, &psnBase);
    uint64_t dbrVal = core::PostAtomic<PrvdType, uint64_t>(
        *wq, curPostIdx, curPostIdx, psnBase, true /*cqeSignal*/, qpn, atomicLaddr, atomicLkey,
        signalRemoteAddr, signalRemoteKey, addValue, 0 /*compare*/, core::AMO_FETCH_ADD);
    submitWqes<PrvdType, /*DeferDoorbell=*/false>(ep, curPostIdx, 1, dbrVal);
  } else {
    // MLX5/PSD: the WQE slot index doubles as the PSN.
    uint32_t curPostIdx = reserveWqeSlots<PrvdType>(ep, 1);
    uint64_t dbrVal = core::PostAtomic<PrvdType, uint64_t>(
        *wq, curPostIdx, curPostIdx, curPostIdx, true /*cqeSignal*/, qpn, atomicLaddr, atomicLkey,
        signalRemoteAddr, signalRemoteKey, addValue, 0 /*compare*/, core::AMO_FETCH_ADD);
    submitWqes<PrvdType, /*DeferDoorbell=*/false>(ep, curPostIdx, 1, dbrVal);
  }
}

template <core::ProviderType PrvdType>
__device__ inline static uint64_t readSignalImpl(volatile uint64_t* signalBuf,
                                                 volatile uint64_t* signalShadows,
                                                 ccoGdaSignal_t signalId, int bits) {
  uint64_t val =
      __hip_atomic_load(&signalBuf[signalId], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  uint64_t shadow = signalShadows[signalId];
  uint64_t mask = (bits >= 64) ? UINT64_MAX : ((1ULL << bits) - 1);
  return (val - shadow) & mask;
}

template <core::ProviderType PrvdType>
__device__ inline static void waitSignalImpl(volatile uint64_t* signalBuf,
                                             volatile uint64_t* signalShadows,
                                             ccoGdaSignal_t signalId, uint64_t least, int bits) {
  uint64_t mask = (bits >= 64) ? UINT64_MAX : ((1ULL << bits) - 1);
  uint64_t shadow = signalShadows[signalId];

  while (true) {
    uint64_t val =
        __hip_atomic_load(&signalBuf[signalId], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    uint64_t delta = (val - shadow) & mask;
    if (delta >= least) {
      // Update shadow to consume
      signalShadows[signalId] = (shadow + least) & mask;
      break;
    }
    asm volatile("" ::: "memory");
  }
}

template <core::ProviderType PrvdType>
__device__ inline static void resetSignalImpl(volatile uint64_t* signalBuf,
                                              volatile uint64_t* signalShadows,
                                              ccoGdaSignal_t signalId) {
  signalBuf[signalId] = 0;
  signalShadows[signalId] = 0;
}

template <core::ProviderType PrvdType>
__device__ inline static uint64_t readCounterImpl(volatile uint64_t* counterBuf,
                                                  ccoGdaCounter_t counterId, int bits) {
  uint64_t val =
      __hip_atomic_load(&counterBuf[counterId], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  uint64_t mask = (bits >= 64) ? UINT64_MAX : ((1ULL << bits) - 1);
  return val & mask;
}

template <core::ProviderType PrvdType>
__device__ inline static void waitCounterImpl(volatile uint64_t* counterBuf,
                                              ccoGdaCounter_t counterId, uint64_t least, int bits) {
  uint64_t mask = (bits >= 64) ? UINT64_MAX : ((1ULL << bits) - 1);

  while (true) {
    uint64_t val =
        __hip_atomic_load(&counterBuf[counterId], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if ((val & mask) >= least) {
      break;
    }
    asm volatile("" ::: "memory");
  }
}

template <core::ProviderType PrvdType>
__device__ inline static void resetCounterImpl(volatile uint64_t* counterBuf,
                                               ccoGdaCounter_t counterId) {
  counterBuf[counterId] = 0;
}

// peer<->world translation (internal helpers, used by the ccoGda methods below).
// translate a GDA team-local peer index to a global rank.
// FULL:      identity
// RAIL:      teamPeer is node_id; global = teamPeer * lsaSize + lsaRank
// CROSSNODE: team = [0,nodeStart) ∪ {self at nodeStart} ∪ [nodeStart+lsaSize,worldSize)
// NONE:      returns -1
// connType: the team's ccoGdaConnectionType (ccoProxy passes its own).
__device__ inline int GdaPeerToWorld(ccoDevComm const& comm, int connType, int teamPeer) {
  switch (connType) {
    case CCO_GDA_CONNECTION_FULL:
      return teamPeer;
    case CCO_GDA_CONNECTION_RAIL:
      return teamPeer * comm.lsaSize + comm.lsaRank;
    case CCO_GDA_CONNECTION_CROSSNODE: {
      int nodeStart = (comm.rank / comm.lsaSize) * comm.lsaSize;
      if (teamPeer < nodeStart) return teamPeer;
      if (teamPeer == nodeStart) return comm.rank;
      return teamPeer + comm.lsaSize - 1;
    }
    default:
      return -1;
  }
}

__device__ inline int GdaPeerToWorld(ccoDevComm const& comm, int teamPeer) {
  return GdaPeerToWorld(comm, comm.gdaConnType, teamPeer);
}

// A put / signal `peer` as a world rank: CCO_TEAM_WORLD takes world ranks,
// CCO_TEAM_GDA indexes the GDA team of connType.
template <ccoTeamMode TeamMode>
__device__ inline int ResolveWorldPeer(ccoDevComm const& comm, int connType, int peer) {
  static_assert(TeamMode != CCO_TEAM_LSA,
                "GDA / ccoProxy peers are world ranks (CCO_TEAM_WORLD) or GDA-team indices "
                "(CCO_TEAM_GDA)");
  if constexpr (TeamMode == CCO_TEAM_WORLD) {
    return peer;
  } else {
    return GdaPeerToWorld(comm, connType, peer);
  }
}

// My index and the size of the GDA team of connType; 0 and 0 for NONE.
__device__ inline void GdaTeamRankSize(ccoDevComm const& comm, int connType, int& rank,
                                       int& nRanks) {
  switch (connType) {
    case CCO_GDA_CONNECTION_FULL:
      rank = comm.rank;
      nRanks = comm.worldSize;
      break;
    case CCO_GDA_CONNECTION_RAIL:
      rank = comm.rank / comm.lsaSize;
      nRanks = comm.worldSize / comm.lsaSize;
      break;
    case CCO_GDA_CONNECTION_CROSSNODE:
      rank = (comm.rank / comm.lsaSize) * comm.lsaSize;
      nRanks = comm.worldSize - comm.lsaSize + 1;
      break;
    default:  // CCO_GDA_CONNECTION_NONE
      rank = 0;
      nRanks = 0;
      break;
  }
}

// translate a global rank to a GDA team-local peer index (inverse of GdaPeerToWorld).
// FULL:      identity
// RAIL:      teamPeer = globalPeer / lsaSize (node_id of globalPeer)
// CROSSNODE: reverse the team layout described above
// NONE:      returns -1
__device__ inline int WorldPeerToGda(ccoDevComm const& comm, int globalPeer) {
  switch (comm.gdaConnType) {
    case CCO_GDA_CONNECTION_FULL:
      return globalPeer;
    case CCO_GDA_CONNECTION_RAIL:
      return globalPeer / comm.lsaSize;
    case CCO_GDA_CONNECTION_CROSSNODE: {
      int nodeStart = (comm.rank / comm.lsaSize) * comm.lsaSize;
      if (globalPeer < nodeStart) return globalPeer;
      if (globalPeer == comm.rank) return nodeStart;
      return globalPeer - comm.lsaSize + 1;
    }
    default:
      return -1;
  }
}

}  // namespace impl

// ── ccoGda<PrvdType, Doorbell> method definitions ──
// Public facade: thin per-method wrappers that select the endpoint and dispatch
// to the impl:: primitive layer above.
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <ccoTeamMode TeamMode>
__device__ inline int ccoGda<PrvdType, Doorbell>::resolveWorldPeer(int peer) const {
  return impl::ResolveWorldPeer<TeamMode>(comm, comm.gdaConnType, peer);
}

template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
__device__ inline ccoGda<PrvdType, Doorbell>::ccoGda(ccoDevComm const& comm_, int contextIndex)
    : comm(comm_), contextId(contextIndex) {
  this->_gdaHandle = (void*)&comm.ibgda;
  impl::GdaTeamRankSize(comm, comm.gdaConnType, this->rank, this->nRanks);
}

// put: RDMA write with optional signal
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <ccoTeamMode TeamMode, ccoGdaThreadMode ThreadMode, typename RemoteAction, typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::put(int peer, ccoWindow_t dstWin,
                                                       size_t dstOffset, ccoWindow_t srcWin,
                                                       size_t srcOffset, size_t bytes,
                                                       RemoteAction remoteAction, Coop coop) {
  impl::checkGdaCoop<Coop>();
  impl::checkGdaRemoteAction<RemoteAction>();
  if constexpr (ThreadMode == ccoGdaThreadAggregate) {
    static_assert(
        std::is_same_v<Coop, ccoCoopThread>,
        "ccoGdaThreadAggregate requires ccoCoopThread — all warp lanes must enter putImpl.");
  }
  coop.sync();
  if (coop.thread_rank() == 0) {
    // Each active lane resolves its own peer endpoint/keys.
    int worldPeer = resolveWorldPeer<TeamMode>(peer);

    ccoWindowDevice* dstWinDev = reinterpret_cast<ccoWindowDevice*>(dstWin);
    ccoWindowDevice* srcWinDev = reinterpret_cast<ccoWindowDevice*>(srcWin);

    uint32_t srcLkey = srcWinDev->ibgdaWin.lkey;
    uint32_t dstRkey = dstWinDev->ibgdaWin.peerRkeys[worldPeer];

    uintptr_t localAddr = srcOffset + srcWinDev->ibgdaWin.iovaBias;
    uintptr_t remoteAddr = dstOffset + dstWinDev->ibgdaWin.iovaBias;

    ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
    int qpIdx = worldPeer * ibgda->numQpPerPe + (contextId % ibgda->numQpPerPe);
    core::RdmaEndpointDevice* ep = &ibgda->endpoints[qpIdx];
    uint32_t qpn = ep->qpn;

    constexpr bool hasSignal = !std::is_same_v<RemoteAction, ccoGda_NoSignal>;
    uintptr_t signalRaddr = 0;
    uint32_t signalRkey = 0;
    ccoGdaSignalOp_t signalOp = ccoGdaSignalInc;
    uint64_t signalOpArg = 0;

    if constexpr (std::is_same_v<RemoteAction, ccoGda_SignalInc>) {
      signalRaddr = remoteAction.signalId * sizeof(uint64_t);
      signalRkey = comm.resourceWindow_inlined.ibgdaWin.peerRkeys[worldPeer];
      signalOp = ccoGdaSignalInc;
      signalOpArg = 1;
    } else if constexpr (std::is_same_v<RemoteAction, ccoGda_SignalAdd>) {
      signalRaddr = remoteAction.signalId * sizeof(uint64_t);
      signalRkey = comm.resourceWindow_inlined.ibgdaWin.peerRkeys[worldPeer];
      signalOp = ccoGdaSignalAdd;
      signalOpArg = remoteAction.value;
    } else if constexpr (std::is_same_v<RemoteAction, ccoGda_WindowSignalAdd>) {
      // Caller's window, not the resource window: raddr is its offset plus that window's bias.
      ccoWindowDevice* sigWinDev = reinterpret_cast<ccoWindowDevice*>(remoteAction.win);
      signalRaddr = remoteAction.offset + sigWinDev->ibgdaWin.iovaBias;
      signalRkey = sigWinDev->ibgdaWin.peerRkeys[worldPeer];
      signalOp = ccoGdaSignalAdd;
      signalOpArg = remoteAction.value;
    }

    // Only mixed-QP thread scope needs per-QP grouping; ThreadAggregate and
    // CoopWarp/CoopBlock are a single group.
    if constexpr (ThreadMode == ccoGdaThreadIndependent && std::is_same_v<Coop, ccoCoopThread>) {
      // Group active lanes by QP (peer and context): each reserves contiguously.
      bool needTurn = true;
      for (uint64_t turns = __ballot(needTurn); turns != 0; turns = __ballot(needTurn)) {
        int lead = __ffsll(static_cast<unsigned long long>(turns)) - 1;
        if (qpIdx != __shfl(qpIdx, lead)) continue;
        needTurn = false;
        impl::putImpl<PrvdType, kDeferDoorbell, kCallerOrdered>(
            ep, qpn, localAddr, srcLkey, remoteAddr, dstRkey, bytes, hasSignal, signalRaddr,
            signalRkey, signalOp, signalOpArg);
      }
    } else {
      impl::putImpl<PrvdType, kDeferDoorbell, kCallerOrdered>(
          ep, qpn, localAddr, srcLkey, remoteAddr, dstRkey, bytes, hasSignal, signalRaddr,
          signalRkey, signalOp, signalOpArg);
    }
  }
  coop.sync();
}

// putValue: write immediate value (≤8 bytes)
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <ccoTeamMode TeamMode, ccoGdaThreadMode ThreadMode, typename T, typename RemoteAction,
          typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::putValue(int peer, ccoWindow_t dstWin,
                                                            size_t dstOffset, T value,
                                                            RemoteAction remoteAction, Coop coop,
                                                            size_t bytes) {
  impl::checkGdaCoop<Coop>();
  static_assert(sizeof(T) <= 8, "putValue only supports types <= 8 bytes");
  impl::checkGdaRemoteAction<RemoteAction>();
  if (bytes == 0 || bytes > sizeof(T)) __builtin_trap();
  if constexpr (ThreadMode == ccoGdaThreadAggregate) {
    static_assert(
        std::is_same_v<Coop, ccoCoopThread>,
        "ccoGdaThreadAggregate requires ccoCoopThread — all warp lanes must enter putValueImpl.");
  }

  coop.sync();
  if (coop.thread_rank() == 0) {
    int worldPeer = resolveWorldPeer<TeamMode>(peer);

    ccoWindowDevice* dstWinDev = reinterpret_cast<ccoWindowDevice*>(dstWin);
    uint32_t dstRkey = dstWinDev->ibgdaWin.peerRkeys[worldPeer];
    uintptr_t remoteAddr = dstOffset + dstWinDev->ibgdaWin.iovaBias;

    ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
    int qpIdx = worldPeer * ibgda->numQpPerPe + (contextId % ibgda->numQpPerPe);
    core::RdmaEndpointDevice* ep = &ibgda->endpoints[qpIdx];
    uint32_t qpn = ep->qpn;

    constexpr bool hasSignal = !std::is_same_v<RemoteAction, ccoGda_NoSignal>;
    uintptr_t signalRaddr = 0;
    uint32_t signalRkey = 0;
    ccoGdaSignalOp_t signalOp = ccoGdaSignalInc;
    uint64_t signalOpArg = 0;

    if constexpr (std::is_same_v<RemoteAction, ccoGda_SignalInc>) {
      signalRaddr = remoteAction.signalId * sizeof(uint64_t);
      signalRkey = comm.resourceWindow_inlined.ibgdaWin.peerRkeys[worldPeer];
      signalOp = ccoGdaSignalInc;
      signalOpArg = 1;
    } else if constexpr (std::is_same_v<RemoteAction, ccoGda_SignalAdd>) {
      signalRaddr = remoteAction.signalId * sizeof(uint64_t);
      signalRkey = comm.resourceWindow_inlined.ibgdaWin.peerRkeys[worldPeer];
      signalOp = ccoGdaSignalAdd;
      signalOpArg = remoteAction.value;
    } else if constexpr (std::is_same_v<RemoteAction, ccoGda_WindowSignalAdd>) {
      // Caller's window, not the resource window: raddr is its offset plus that window's bias.
      ccoWindowDevice* sigWinDev = reinterpret_cast<ccoWindowDevice*>(remoteAction.win);
      signalRaddr = remoteAction.offset + sigWinDev->ibgdaWin.iovaBias;
      signalRkey = sigWinDev->ibgdaWin.peerRkeys[worldPeer];
      signalOp = ccoGdaSignalAdd;
      signalOpArg = remoteAction.value;
    }

    // Only mixed-QP thread scope needs per-QP grouping; else a single group.
    if constexpr (ThreadMode == ccoGdaThreadIndependent && std::is_same_v<Coop, ccoCoopThread>) {
      bool needTurn = true;
      for (uint64_t turns = __ballot(needTurn); turns != 0; turns = __ballot(needTurn)) {
        int lead = __ffsll(static_cast<unsigned long long>(turns)) - 1;
        if (qpIdx != __shfl(qpIdx, lead)) continue;
        needTurn = false;
        impl::putValueImpl<PrvdType, T, kDeferDoorbell, kCallerOrdered>(
            ep, qpn, remoteAddr, dstRkey, value, hasSignal, signalRaddr, signalRkey, signalOp,
            signalOpArg, bytes);
      }
    } else {
      impl::putValueImpl<PrvdType, T, kDeferDoorbell, kCallerOrdered>(
          ep, qpn, remoteAddr, dstRkey, value, hasSignal, signalRaddr, signalRkey, signalOp,
          signalOpArg, bytes);
    }
  }
  coop.sync();
}

// get: RDMA read
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <ccoTeamMode TeamMode, ccoGdaThreadMode ThreadMode, typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::get(int peer, ccoWindow_t remoteWin,
                                                       size_t remoteOffset, ccoWindow_t localWin,
                                                       size_t localOffset, size_t bytes,
                                                       Coop coop) {
  impl::checkGdaCoop<Coop>();
  if constexpr (ThreadMode == ccoGdaThreadAggregate) {
    static_assert(
        std::is_same_v<Coop, ccoCoopThread>,
        "ccoGdaThreadAggregate requires ccoCoopThread — all warp lanes must enter getImpl.");
  }
  coop.sync();
  if (coop.thread_rank() == 0) {
    int worldPeer = resolveWorldPeer<TeamMode>(peer);

    ccoWindowDevice* remoteWinDev = reinterpret_cast<ccoWindowDevice*>(remoteWin);
    ccoWindowDevice* localWinDev = reinterpret_cast<ccoWindowDevice*>(localWin);

    uint32_t remoteRkey = remoteWinDev->ibgdaWin.peerRkeys[worldPeer];
    uint32_t localLkey = localWinDev->ibgdaWin.lkey;

    uintptr_t remoteAddr = remoteOffset + remoteWinDev->ibgdaWin.iovaBias;
    uintptr_t localAddr = localOffset + localWinDev->ibgdaWin.iovaBias;

    ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
    int qpIdx = worldPeer * ibgda->numQpPerPe + (contextId % ibgda->numQpPerPe);
    core::RdmaEndpointDevice* ep = &ibgda->endpoints[qpIdx];
    uint32_t qpn = ep->qpn;

    // Only mixed-QP thread scope needs per-QP grouping; else a single group.
    if constexpr (ThreadMode == ccoGdaThreadIndependent && std::is_same_v<Coop, ccoCoopThread>) {
      bool needTurn = true;
      for (uint64_t turns = __ballot(needTurn); turns != 0; turns = __ballot(needTurn)) {
        int lead = __ffsll(static_cast<unsigned long long>(turns)) - 1;
        if (qpIdx != __shfl(qpIdx, lead)) continue;
        needTurn = false;
        impl::getImpl<PrvdType, kDeferDoorbell, kCallerOrdered>(ep, qpn, localAddr, localLkey,
                                                                remoteAddr, remoteRkey, bytes);
      }
    } else {
      impl::getImpl<PrvdType, kDeferDoorbell, kCallerOrdered>(ep, qpn, localAddr, localLkey,
                                                              remoteAddr, remoteRkey, bytes);
    }
  }
  coop.sync();
}

// signal: send to remote peer
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <ccoTeamMode TeamMode, typename RemoteAction, typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::signal(int peer, RemoteAction remoteAction,
                                                          Coop coop) {
  impl::checkGdaCoop<Coop>();
  static_assert(Doorbell != ccoGdaDoorbellCallerOrdered,
                "signal() rings on its own, which a CallerOrdered QP does not allow: use put / "
                "putValue with a RemoteAction signal, or flush this handle first and then "
                "signal through an Immediate handle");
  impl::checkGdaRemoteAction<RemoteAction>();
  static_assert(!std::is_same_v<RemoteAction, ccoGda_NoSignal>, "signal() needs a remote action");
  coop.sync();
  if (coop.thread_rank() == 0) {
    int worldPeer = resolveWorldPeer<TeamMode>(peer);

    ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
    int qpIdx = worldPeer * ibgda->numQpPerPe + (contextId % ibgda->numQpPerPe);
    core::RdmaEndpointDevice* ep = &ibgda->endpoints[qpIdx];
    uint32_t qpn = ep->qpn;

    ccoGdaSignalOp_t signalOp = ccoGdaSignalInc;
    uint64_t signalOpArg = 0;
    uintptr_t signalRaddr = 0;
    uint32_t signalRkey = 0;

    if constexpr (std::is_same_v<RemoteAction, ccoGda_SignalInc>) {
      signalRaddr = remoteAction.signalId * sizeof(uint64_t);
      signalRkey = comm.resourceWindow_inlined.ibgdaWin.peerRkeys[worldPeer];
      signalOp = ccoGdaSignalInc;
      signalOpArg = 1;
    } else if constexpr (std::is_same_v<RemoteAction, ccoGda_SignalAdd>) {
      signalRaddr = remoteAction.signalId * sizeof(uint64_t);
      signalRkey = comm.resourceWindow_inlined.ibgdaWin.peerRkeys[worldPeer];
      signalOp = ccoGdaSignalAdd;
      signalOpArg = remoteAction.value;
    } else if constexpr (std::is_same_v<RemoteAction, ccoGda_WindowSignalAdd>) {
      // Caller's window, not the resource window: raddr is its offset plus that window's bias.
      ccoWindowDevice* sigWinDev = reinterpret_cast<ccoWindowDevice*>(remoteAction.win);
      signalRaddr = remoteAction.offset + sigWinDev->ibgdaWin.iovaBias;
      signalRkey = sigWinDev->ibgdaWin.peerRkeys[worldPeer];
      signalOp = ccoGdaSignalAdd;
      signalOpArg = remoteAction.value;
    }

    impl::signalImpl<PrvdType>(ep, qpn, signalRaddr, signalRkey, signalOp, signalOpArg);
  }
  coop.sync();
}

// flush all peers: distribute peers across the Coop group (default: warp).
// all threads in the group must call flush together.
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::flush(Coop coop) {
  impl::checkGdaCoop<Coop>();
  static_assert(!std::is_same_v<Coop, ccoCoopThread>,
                "flush() requires at least ccoCoopWarp. "
                "ccoCoopThread reports size()==1, so every thread walks every peer and "
                "flushes each QP once per thread, duplicating doorbell rings and "
                "advancing cq->needConsIdx once per thread.");
  coop.sync();
  ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
  for (int teamPeer = coop.thread_rank(); teamPeer < this->nRanks; teamPeer += coop.size()) {
    if (teamPeer == this->rank) continue;
    // endpoints are world-indexed; the loop walks the GDA team.
    int worldPeer = impl::GdaPeerToWorld(comm, teamPeer);
    int qpIdx = worldPeer * ibgda->numQpPerPe + (contextId % ibgda->numQpPerPe);
    core::RdmaEndpointDevice* ep = &ibgda->endpoints[qpIdx];
    uint32_t postIdx = 0;
    impl::flushAsyncFor<PrvdType, kCallerOrdered>(ep, &postIdx);
    impl::waitImpl<PrvdType>(ep, postIdx);
  }
  coop.sync();
}

// flush single peer: snapshot the QP's postIdx, then poll CQ until it completes.
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <ccoTeamMode TeamMode, typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::flush(int peer, Coop coop) {
  impl::checkGdaCoop<Coop>();
  static_assert(!std::is_same_v<Coop, ccoCoopThread>,
                "flush(peer) requires at least ccoCoopWarp. "
                "With ccoCoopThread every thread runs the body, so two threads passing the "
                "same peer each flush that QP and advance cq->needConsIdx twice. "
                "(Lanes on *different* QPs are fine: quietUntil groups active lanes by CQ.)");
  coop.sync();
  if (coop.thread_rank() == 0) {
    int worldPeer = resolveWorldPeer<TeamMode>(peer);
    ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
    int qpIdx = worldPeer * ibgda->numQpPerPe + (contextId % ibgda->numQpPerPe);
    core::RdmaEndpointDevice* ep = &ibgda->endpoints[qpIdx];
    uint32_t postIdx = 0;
    impl::flushAsyncFor<PrvdType, kCallerOrdered>(ep, &postIdx);
    impl::waitImpl<PrvdType>(ep, postIdx);
  }
  coop.sync();
}

// flushAsync: snapshot this peer's QP, return a request handle for wait().
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <ccoTeamMode TeamMode, typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::flushAsync(int peer, ccoGdaRequest_t* outRequest,
                                                              Coop coop) {
  impl::checkGdaCoop<Coop>();
  coop.sync();
  if (coop.thread_rank() == 0) {
    int worldPeer = resolveWorldPeer<TeamMode>(peer);
    ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
    int qpIdx = worldPeer * ibgda->numQpPerPe + (contextId % ibgda->numQpPerPe);
    core::RdmaEndpointDevice* ep = &ibgda->endpoints[qpIdx];

    uint32_t postIdx = 0;
    impl::flushAsyncFor<PrvdType, kCallerOrdered>(ep, &postIdx);

    outRequest->qpIdx = qpIdx;
    outRequest->postIdx = static_cast<uint64_t>(postIdx);
  }
  coop.sync();
}

// wait: poll CQ until the request returned by flushAsync completes.
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::wait(ccoGdaRequest_t& request, Coop coop) {
  impl::checkGdaCoop<Coop>();
  // ccoCoopThread: each lane passes its own request; lanes on one CQ wait for the furthest.
  coop.sync();
  if (coop.thread_rank() == 0) {
    ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
    impl::waitImpl<PrvdType>(&ibgda->endpoints[request.qpIdx],
                             static_cast<uint32_t>(request.postIdx));
  }
  coop.sync();
}

// counter: poll CQ for all GDA-team peers, then software-increment counterBuf.
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <typename LocalAction, typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::counter(LocalAction localAction, Coop coop) {
  impl::checkGdaCoop<Coop>();
  static_assert(!std::is_same_v<Coop, ccoCoopThread>,
                "counter() requires at least ccoCoopWarp. "
                "ccoCoopThread reports size()==1 and makes thread_rank()==0 true for every "
                "thread, so every thread walks every peer and counterBuf is incremented "
                "once per thread instead of once.");
  coop.sync();

  ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);

  for (int teamPeer = coop.thread_rank(); teamPeer < this->nRanks; teamPeer += coop.size()) {
    if (teamPeer == this->rank) continue;
    // endpoints are world-indexed; the loop walks the GDA team.
    int worldPeer = impl::GdaPeerToWorld(comm, teamPeer);
    int qpIdx = worldPeer * ibgda->numQpPerPe + (contextId % ibgda->numQpPerPe);
    core::RdmaEndpointDevice* ep = &ibgda->endpoints[qpIdx];
    uint32_t postIdx = 0;
    impl::flushAsyncFor<PrvdType, kCallerOrdered>(ep, &postIdx);  // rings for deferred posts first
    impl::waitImpl<PrvdType>(ep, postIdx);
  }

  coop.sync();

  if (coop.thread_rank() == 0) {
    if constexpr (std::is_same_v<LocalAction, ccoGda_CounterInc>) {
      atomicAdd(&ibgda->counterBuf[localAction.counterId], (uint64_t)1);
    }
  }

  coop.sync();
}

template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
__device__ inline uint64_t ccoGda<PrvdType, Doorbell>::readSignal(ccoGdaSignal_t signalId,
                                                                  int bits) {
  ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
  return impl::readSignalImpl<PrvdType>(ibgda->signalBuf, ibgda->signalShadows, signalId, bits);
}

template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::waitSignal(ccoGdaSignal_t signalId,
                                                              uint64_t least, Coop coop, int bits) {
  impl::checkGdaCoop<Coop>();
  coop.sync();
  if (coop.thread_rank() == 0) {
    ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
    impl::waitSignalImpl<PrvdType>(ibgda->signalBuf, ibgda->signalShadows, signalId, least, bits);
  }
  coop.sync();
}

// resetSignal: reset local signal to zero
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
__device__ inline void ccoGda<PrvdType, Doorbell>::resetSignal(ccoGdaSignal_t signalId) {
  ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
  impl::resetSignalImpl<PrvdType>(ibgda->signalBuf, ibgda->signalShadows, signalId);
}

// readCounter: read local counter value
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
__device__ inline uint64_t ccoGda<PrvdType, Doorbell>::readCounter(ccoGdaCounter_t counterId,
                                                                   int bits) {
  ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
  return impl::readCounterImpl<PrvdType>(ibgda->counterBuf, counterId, bits);
}

// waitCounter: wait until local counter reaches specified value
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
template <typename Coop>
__device__ inline void ccoGda<PrvdType, Doorbell>::waitCounter(ccoGdaCounter_t counterId,
                                                               uint64_t least, Coop coop,
                                                               int bits) {
  impl::checkGdaCoop<Coop>();
  coop.sync();
  if (coop.thread_rank() == 0) {
    ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
    impl::waitCounterImpl<PrvdType>(ibgda->counterBuf, counterId, least, bits);
  }
  coop.sync();
}

// resetCounter: reset local counter to zero
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell>
__device__ inline void ccoGda<PrvdType, Doorbell>::resetCounter(ccoGdaCounter_t counterId) {
  ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(_gdaHandle);
  impl::resetCounterImpl<PrvdType>(ibgda->counterBuf, counterId);
}

// ── ccoGdaBarrierSession method definitions ──

template <core::ProviderType PrvdType, typename Coop>
__device__ inline ccoGdaBarrierSession<PrvdType, Coop>::ccoGdaBarrierSession(
    Coop coop_, ccoGda<PrvdType>& gda_, ccoGdaBarrierHandle handle_, uint32_t index_)
    : coop(coop_), gda(gda_), handle(handle_), index(index_) {}

template <core::ProviderType PrvdType, typename Coop>
__device__ inline void ccoGdaBarrierSession<PrvdType, Coop>::sync(Coop) {
  impl::checkGdaCoop<Coop>();
  static_assert(!std::is_same_v<Coop, ccoCoopThread>,
                "GDA barrier requires at least ccoCoopWarp. "
                "ccoCoopThread reports size()==1, so every thread signals every peer and the "
                "remote signal is incremented once per thread; coop.sync() also degenerates "
                "to a no-op, removing the phase-1/phase-2 separation.");
  this->coop.sync();

  ccoIbgdaContext* ibgda = reinterpret_cast<ccoIbgdaContext*>(gda._gdaHandle);
  int myRank = gda.rank;
  int nRanks = gda.nRanks;

  // Each barrier instance uses nRanks signal slots starting at signalBase.
  // slot[peer] at our rank: peer writes here to notify us.
  // slot[myRank] at peer's rank: we write here to notify peer.
  ccoGdaSignal_t signalBase = handle.signal0 + index * nRanks;

  // Phase 1: signal every peer (distribute across coop lanes).
  // Peer rotation: (myRank+1+i) % nRanks spreads load evenly.
  for (int i = this->coop.thread_rank(); i < nRanks - 1; i += this->coop.size()) {
    int peer = 1 + myRank + i;
    if (peer >= nRanks) peer -= nRanks;

    // endpoints/peerRkeys are world-indexed; peer is GDA team-local.
    int worldPeer = impl::GdaPeerToWorld(gda.comm, peer);
    int qpIdx = worldPeer * ibgda->numQpPerPe + (gda.contextId % ibgda->numQpPerPe);
    core::RdmaEndpointDevice* ep = &ibgda->endpoints[qpIdx];

    uintptr_t signalRaddr = (signalBase + myRank) * sizeof(uint64_t);
    uint32_t signalRkey = gda.comm.resourceWindow_inlined.ibgdaWin.peerRkeys[worldPeer];

    impl::signalImpl<PrvdType>(ep, ep->qpn, signalRaddr, signalRkey, ccoGdaSignalInc, 1);
  }

  this->coop.sync();

  // Phase 2: wait for every peer's reciprocal signal.
  for (int i = this->coop.thread_rank(); i < nRanks - 1; i += this->coop.size()) {
    int peer = 1 + myRank + i;
    if (peer >= nRanks) peer -= nRanks;

    ccoGdaSignal_t slotId = signalBase + peer;
    impl::waitSignalImpl<PrvdType>(ibgda->signalBuf, ibgda->signalShadows, slotId, 1, 64);
  }

  this->coop.sync();
}

template <core::ProviderType PrvdType, typename Coop>
__device__ inline void ccoGdaBarrier(Coop coop, ccoGda<PrvdType>& gda, ccoGdaBarrierHandle handle,
                                     uint32_t index) {
  ccoGdaBarrierSession<PrvdType, Coop> session(coop, gda, handle, index);
  session.sync(coop);
}

// Any other mode: reject with a readable error rather than a deduction failure.
// A Deferred caller can sync through an Immediate handle on the same context; a
// CallerOrdered one must flush first.
template <core::ProviderType PrvdType, ccoGdaDoorbellMode Doorbell, typename Coop>
__device__ inline void ccoGdaBarrier(Coop, ccoGda<PrvdType, Doorbell>&, ccoGdaBarrierHandle,
                                     uint32_t) {
  static_assert(Doorbell == ccoGdaDoorbellImmediate,
                "ccoGdaBarrier takes an Immediate handle (ccoGda<P>): flush a CallerOrdered "
                "handle first, then sync through an Immediate one on the same context");
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

/* ════════════════════════════════════════════════════════════════════════════
 *  6. ccoProxy: host-proxy RDMA transport with the ccoGda window API.
 * ════════════════════════════════════════════════════════════════════════════ */

// Kernels push each op as a descriptor message into a KIWI device-to-host
// queue; host proxy threads post it as ibverbs WRs on host-created RC QPs (a
// put and its signal: two WRs on one QP). Keys and remote addresses are
// resolved on the GPU as in ccoGda (window offset + iovaBias), so the proxy
// needs no key tables. ccoProxy<> (ccoProxySpsc) uses the DevComm's SPSC pool,
// ccoProxy<ccoProxyMpsc> its MPSC pool. mori::cco::proxy (KIWI) is internal.
// Caller rules: docs/MORI-CCO-GUIDE.md §10.
// Requires a BUILD_CCO_PROXY build and a gfx942/gfx950 target.

/* ────────────────────────────────────────────────────────────────────────────
 *  Wire format (shared by the device API and the host proxy engine)
 *
 *  The op is the KIWI callback id (the message metadata) and the descriptor
 *  its single argument (FLUSH has none). The host engine registers the
 *  callbacks in enum order, so the ids match. A put / putValue descriptor is
 *  the prefix of its *SignalDesc, so one struct can carry either.
 * ──────────────────────────────────────────────────────────────────────────── */

enum ccoProxyOp : uint8_t {
  ccoProxyOpPut = 0,             // ccoProxyPutDesc: RDMA write
  ccoProxyOpPutSignal = 1,       // ccoProxyPutSignalDesc: RDMA write + signal, same QP
  ccoProxyOpSignal = 2,          // ccoProxySignalDesc: signal
  ccoProxyOpFlush = 3,           // no arguments: flushDone += 1 once satisfied
  ccoProxyOpPutValue = 4,        // ccoProxyPutValueDesc: inline RDMA write
  ccoProxyOpPutValueSignal = 5,  // ccoProxyPutValueSignalDesc: inline RDMA write + signal
  ccoProxyOpActiveQueues = 6,    // ccoProxyActiveQueuesDesc: SPSC queues polled
  ccoProxyOpPutMulticast4 = 7,   // ccoProxyPutMulticastDesc<4>: one source to <= 4 peers
  ccoProxyOpPutMulticast8 = 8,   // ccoProxyPutMulticastDesc<8>: one source to <= 8 peers
  ccoProxyOpCount
};

namespace impl {

struct ccoProxyPutDesc {
  uint64_t laddr;  // local MR address: window offset + iovaBias
  uint64_t raddr;  // remote MR address: window offset + iovaBias
  uint32_t lkey;
  uint32_t rkey;
  uint32_t bytes;
  uint32_t peer;  // world rank
};

struct ccoProxySignalDesc {
  uint64_t raddr;  // remote signal slot, as ccoProxyPutDesc::raddr
  uint64_t value;  // atomic add operand, or the value written (set)
  uint32_t rkey;
  uint32_t peer;  // world rank
  uint32_t set;   // 0: atomic fetch-add; 1: 8-byte inline write of value
  uint32_t slot;  // 1: raddr = slot id * 8; the engine checks id < gdaSignalCount
};

struct ccoProxyPutSignalDesc {
  ccoProxyPutDesc put;
  ccoProxySignalDesc signal;  // signal.peer == put.peer
};

struct ccoProxyPutValueDesc {
  uint64_t raddr;  // as ccoProxyPutDesc::raddr
  uint64_t value;  // the low `bytes` bytes are written (little endian)
  uint32_t rkey;
  uint32_t bytes;  // 1..8
  uint32_t peer;   // world rank
  uint32_t pad;
};

struct ccoProxyPutValueSignalDesc {
  ccoProxyPutValueDesc put;
  ccoProxySignalDesc signal;  // signal.peer == put.peer
};

// The SPSC queues [0, count) a launch may push to; see ccoProxy::setActiveQueues.
struct ccoProxyActiveQueuesDesc {
  uint32_t count;
  uint32_t pad;
};

// One destination of a multicast put: the data, then an 8-byte inline write of
// the descriptor's signalValue at signalRaddr, on the same QP.
struct ccoProxyMulticastDest {
  uint64_t raddr;        // as ccoProxyPutDesc::raddr
  uint64_t signalRaddr;  // as ccoProxySignalDesc::raddr (a window signal)
  uint32_t rkey;         // the peer's rkey of the window holding both
  uint32_t peer;         // world rank
};

// The same `bytes` from laddr to each of dests[0, count); see ccoProxy::putMulticast.
template <int N>
struct ccoProxyPutMulticastDesc {
  uint64_t laddr;
  uint32_t lkey;
  uint32_t bytes;  // <= maxPutBytes
  uint64_t signalValue;
  uint32_t count;  // 1..N
  uint32_t pad;
  ccoProxyMulticastDest dests[N];
};

// Ring lines per descriptor: a 64-byte LL8 line carries 32 payload bytes.
static_assert(sizeof(ccoProxyPutDesc) == 32, "one ring line");
static_assert(sizeof(ccoProxySignalDesc) == 32, "one ring line");
static_assert(sizeof(ccoProxyPutSignalDesc) == 64, "two ring lines");
static_assert(sizeof(ccoProxyPutValueDesc) == 32, "one ring line");
static_assert(sizeof(ccoProxyPutValueSignalDesc) == 64, "two ring lines");
static_assert(sizeof(ccoProxyMulticastDest) == 24, "three descriptor words per destination");
static_assert(sizeof(ccoProxyPutMulticastDesc<4>) == 128, "four ring lines");
static_assert(sizeof(ccoProxyPutMulticastDesc<8>) == 224, "seven ring lines");

// Cap on one RDMA write; see ccoProxyContext::maxPutBytes.
inline constexpr uint64_t ccoProxyMaxPutBytes = 1ull << 30;
static_assert(ccoProxyMaxPutBytes <= UINT32_MAX, "ccoProxyContext::maxPutBytes is 32-bit");

// Set in every flushDone word once the DevComm has failed (see
// ccoDevCommGetError); the low bits keep the satisfied-FLUSH count.
inline constexpr uint64_t ccoProxyFailedBit = 1ull << 63;

}  // namespace impl

#if defined(__HIPCC__)

// Queue types for ccoProxy<Queue>.
using ccoProxySpsc = mori::cco::proxy::queue::SPSCD2HQueue;
using ccoProxyMpsc = mori::cco::proxy::queue::MPSCD2HQueue;

// Usage error or failed DevComm: print the message from the lanes where `who`
// holds (builds without NDEBUG only: a device printf adds registers to every
// kernel), then trap.
#ifndef NDEBUG
#define CCO_PROXY_TRAP(who, ...)  \
  do {                            \
    if (who) printf(__VA_ARGS__); \
    __builtin_trap();             \
  } while (0)
#else
#define CCO_PROXY_TRAP(who, ...) __builtin_trap()
#endif

namespace impl {

// Linear thread id in the block (x fastest): wavefront w holds ids
// [64w, 64w + 64) in 1-D, 2-D and 3-D blocks alike.
__device__ inline unsigned proxyLinearTid() {
  return __builtin_amdgcn_workitem_id_x() +
         __builtin_amdgcn_workgroup_size_x() *
             (__builtin_amdgcn_workitem_id_y() +
              __builtin_amdgcn_workgroup_size_y() * __builtin_amdgcn_workitem_id_z());
}

// Whether this is the lowest lane in `lanes` (default: the executing lanes):
// the one lane that reports.
__device__ inline bool proxyFirstLane(uint64_t lanes = __builtin_amdgcn_read_exec()) {
  return __lane_id() == static_cast<unsigned>(__builtin_ctzll(lanes));
}

// Traps on device targets that cannot push (not gfx942/gfx950);
// ccoDevCommCreate rejects proxy queues on such GPUs.
__device__ inline void proxyCheckTarget() {
#ifdef MORI_CCO_PROXY_PUSH_UNSUPPORTED
  CCO_PROXY_TRAP(proxyFirstLane(),
                 "ccoProxy: unsupported GPU target; ccoProxy needs a gfx942/gfx950 GPU\n");
#endif
}

// Resolve a remote action to a signal descriptor, as ccoGda::put does.
template <typename RemoteAction>
__device__ inline ccoProxySignalDesc proxyResolveSignal(ccoDevComm const& comm, int worldPeer,
                                                        const RemoteAction& action) {
  static_assert(std::is_same_v<RemoteAction, ccoGda_NoSignal> || kSlotSignal<RemoteAction> ||
                    kWindowSignal<RemoteAction>,
                "ccoProxy supports ccoGda_NoSignal / SignalInc / SignalAdd / WindowSignalAdd / "
                "SignalSet / WindowSignalSet");
  ccoProxySignalDesc s{};
  s.peer = static_cast<uint32_t>(worldPeer);
  if constexpr (kSlotSignal<RemoteAction>) {
    s.raddr = static_cast<uint64_t>(action.signalId) * sizeof(uint64_t);
    s.rkey = comm.resourceWindow_inlined.ibgdaWin.peerRkeys[worldPeer];
    s.slot = 1;
  } else if constexpr (kWindowSignal<RemoteAction>) {
    const ccoWindowDevice* w = reinterpret_cast<ccoWindowDevice*>(action.win);
    s.raddr = action.offset + w->ibgdaWin.iovaBias;
    s.rkey = w->ibgdaWin.peerRkeys[worldPeer];
  }
  if constexpr (std::is_same_v<RemoteAction, ccoGda_SignalInc>) {
    s.value = 1;
  } else if constexpr (kSlotSignal<RemoteAction> || kWindowSignal<RemoteAction>) {
    s.value = action.value;
  }
  if constexpr (kSignalSet<RemoteAction>) s.set = 1;
  return s;
}

// Put descriptor from window offsets (bytes left 0).
__device__ inline ccoProxyPutDesc proxyPutDesc(int worldPeer, ccoWindow_t dstWin, size_t dstOffset,
                                               ccoWindow_t srcWin, size_t srcOffset) {
  const ccoWindowDevice* sw = reinterpret_cast<ccoWindowDevice*>(srcWin);
  const ccoWindowDevice* dw = reinterpret_cast<ccoWindowDevice*>(dstWin);
  ccoProxyPutDesc d{};
  d.lkey = sw->ibgdaWin.lkey;
  d.rkey = dw->ibgdaWin.peerRkeys[worldPeer];
  d.laddr = srcOffset + sw->ibgdaWin.iovaBias;
  d.raddr = dstOffset + dw->ibgdaWin.iovaBias;
  d.peer = static_cast<uint32_t>(worldPeer);
  return d;
}

// putValue descriptor: the low sizeof(T) bytes of value.
template <typename T>
__device__ inline ccoProxyPutValueDesc proxyPutValueDesc(int worldPeer, ccoWindow_t dstWin,
                                                         size_t dstOffset, const T& value) {
  const ccoWindowDevice* dw = reinterpret_cast<ccoWindowDevice*>(dstWin);
  ccoProxyPutValueDesc d{};
  d.raddr = dstOffset + dw->ibgdaWin.iovaBias;
  d.rkey = dw->ibgdaWin.peerRkeys[worldPeer];
  __builtin_memcpy(&d.value, &value, sizeof(T));
  d.bytes = sizeof(T);
  d.peer = static_cast<uint32_t>(worldPeer);
  return d;
}

}  // namespace impl

// Device-side transport handle. Construct per thread; call put / signal /
// flush from the whole Coop group. Not copyable: two copies of an SPSC handle
// would push from, and save, the same producer state.
template <typename Queue = ccoProxySpsc>
struct ccoProxy {
  static constexpr bool kSpsc = std::is_same_v<Queue, ccoProxySpsc>;
  static_assert(kSpsc || std::is_same_v<Queue, ccoProxyMpsc>,
                "ccoProxy queue must be ccoProxySpsc or ccoProxyMpsc");

  ccoDevComm const& comm;
  int rank;             // my index in the proxy's GDA team (comm.proxy.connType) [0, nRanks)
  int nRanks;           // that team's size
  uint32_t queueId;     // queue index in this handle's pool
  uint64_t* flushDone;  // this queue's satisfied-FLUSH count (fine-grained device memory)

  // Traps if the pool is empty or an SPSC queueIndex is out of range; MPSC wraps.
  __device__ inline ccoProxy(ccoDevComm const& comm_, int queueIndex);
  __device__ inline ~ccoProxy() { release(); }
  ccoProxy(const ccoProxy&) = delete;
  ccoProxy& operator=(const ccoProxy&) = delete;

  // SPSC: save the producer state for the queue's next owner; called by the
  // destructor, no-op for MPSC or if nothing was pushed.
  __device__ inline void release() {
    if constexpr (kSpsc) {
      if (dirty) ctx->save_device_handle(queueId, handle);
      dirty = false;
    }
  }

  // As ccoGda::put, but Coop has no default: ccoCoopWarp, ccoCoopBlock,
  // ccoCoopLaneMasked, ccoCoopLaneMaskedGroup or (MPSC) ccoCoopThread.
  template <ccoTeamMode TeamMode = CCO_TEAM_WORLD,
            ccoGdaThreadMode ThreadMode = ccoGdaThreadIndependent, typename RemoteAction,
            typename Coop>
  __device__ inline void put(int peer, ccoWindow_t dstWin, size_t dstOffset, ccoWindow_t srcWin,
                             size_t srcOffset, size_t bytes, RemoteAction remoteAction, Coop coop);

  // As ccoGda::putValue (T: 1..8 bytes, no padding); Coop as in put().
  template <ccoTeamMode TeamMode = CCO_TEAM_WORLD,
            ccoGdaThreadMode ThreadMode = ccoGdaThreadIndependent, typename T,
            typename RemoteAction, typename Coop>
  __device__ inline void putValue(int peer, ccoWindow_t dstWin, size_t dstOffset, T value,
                                  RemoteAction remoteAction, Coop coop);

  // Remote signal only. Coop as in put().
  template <ccoTeamMode TeamMode = CCO_TEAM_WORLD, typename RemoteAction, typename Coop>
  __device__ inline void signal(int peer, RemoteAction remoteAction, Coop coop);

  // Wait until every op pushed to this queue earlier has completed on every
  // peer (sources reusable). ccoCoopBlock: every wavefront that pushed since
  // its last completed flush, plus wavefront 0 on MPSC. Traps if the DevComm
  // failed before this flush completed.
  template <typename Coop = ccoCoopWarp, std::enable_if_t<!std::is_integral_v<Coop>, int> = 0>
  __device__ inline void flush(Coop coop = Coop{});

  // flush() that never traps: 0 = done, 1 = timed out after timeoutCycles
  // (impl::clock64 cycles; earlier puts may still be in flight, and a later
  // flush covers them), 2 = the DevComm failed. Every thread of the Coop gets
  // the same value (ccoCoopBlock: 2 if any flushing wavefront got 2, else 1 if
  // any got 1).
  template <typename Coop = ccoCoopWarp, std::enable_if_t<!std::is_integral_v<Coop>, int> = 0>
  [[nodiscard]] __device__ inline int flush(Coop coop, uint64_t timeoutCycles);

  // SPSC: this launch pushes only to queues [0, count) of the pool, so the proxy
  // stops polling the rest once their earlier messages are drained, and polls
  // them again as soon as a later launch asks for more. Queue 0 is always
  // polled. Call it from the full wavefront that owns queue 0, before that
  // queue's first op of the launch.
  __device__ inline void setActiveQueues(uint32_t count) {
    static_assert(kSpsc, "setActiveQueues: SPSC pools only");
    checkFullWave();
    pushRetried([&] {
      return handle.queue.push_lanes(uint64_t{count}, sizeof(impl::ccoProxyActiveQueuesDesc),
                                     ccoProxyOpActiveQueues);
    });
  }

  // From the full issuing wavefront: each lane with `active` puts the same `bytes`
  // (<= maxPutBytes) of srcWin + srcOffset to its own peer at dstWin + dstOffset,
  // then sets `signal` there on the same QP, as put(..., ccoCoopLaneMasked{active}),
  // but as one descriptor per up to 8 peers. Every active lane passes the same
  // srcWin, srcOffset, bytes and signal value, and signal.win must be dstWin.
  __device__ inline void putMulticast(int peer, ccoWindow_t dstWin, size_t dstOffset,
                                      ccoWindow_t srcWin, size_t srcOffset, uint32_t bytes,
                                      ccoGda_WindowSignalSet signal, bool active);

  // Whether the DevComm has failed (one load).
  __device__ inline bool failed() const {
    return (__hip_atomic_load(flushDone, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) &
            impl::ccoProxyFailedBit) != 0;
  }

  // Waits for every peer, as flush(); `peer` keeps ccoGda's signature.
  template <ccoTeamMode TeamMode = CCO_TEAM_WORLD, typename Coop = ccoCoopWarp>
  __device__ inline void flush(int peer, Coop coop = Coop{}) {
    static_assert(!std::is_integral_v<Coop>,
                  "flush(peer, coop) takes a Coop; for a timeout use flush(coop, timeoutCycles)");
    (void)peer;
    flush(coop);  // rejects ccoCoopThread, as ccoGda::flush(peer)
  }

  // Local signal slots: identical to ccoGda (remote signals land there).
  __device__ inline uint64_t readSignal(ccoGdaSignal_t signalId, int bits = 64) {
    return impl::readSignalImpl<CCO_GDA_BUILD_PROVIDER>(comm.ibgda.signalBuf,
                                                        comm.ibgda.signalShadows, signalId, bits);
  }
  // As ccoGda::waitSignal (64-bit slots, no `bits`), ending with an acquire;
  // traps once the DevComm failed.
  template <typename Coop = ccoCoopThread>
  __device__ inline void waitSignal(ccoGdaSignal_t signalId, uint64_t least, Coop coop = Coop{}) {
    checkWaitCoop<Coop>();
    syncGroup(coop);
    if (groupLeader(coop) && waitSignalLeader</*kTimeout=*/false>(signalId, least, 0) != 0) {
      CCO_PROXY_TRAP(true,
                     "ccoProxy: waitSignal: the DevComm failed; see the host's stderr or "
                     "ccoDevCommGetError\n");
    }
    syncGroup(coop);
  }

  // waitSignal() that never traps: 0 = consumed, 1 = timed out after
  // timeoutCycles (impl::clock64 cycles), 2 = the DevComm failed; nothing is
  // consumed unless it returns 0. Every thread of a ccoCoopWarp / ccoCoopBlock
  // group gets the same value.
  template <typename Coop>
  [[nodiscard]] __device__ inline int waitSignal(ccoGdaSignal_t signalId, uint64_t least, Coop coop,
                                                 uint64_t timeoutCycles);
  __device__ inline void resetSignal(ccoGdaSignal_t signalId) {
    impl::resetSignalImpl<CCO_GDA_BUILD_PROVIDER>(comm.ibgda.signalBuf, comm.ibgda.signalShadows,
                                                  signalId);
  }

 private:
  using DeviceContext = mori::cco::proxy::invoke::DeviceContext<Queue>;

  uint64_t maxPutBytes;   // largest RDMA write one descriptor carries
  DeviceContext* ctx;     // this pool's invoke context
  uint64_t* flushTicket;  // this queue's flush ticket counter (device memory)
  bool dirty;             // SPSC: pushed since the handle was loaded / saved
  bool unflushed;         // pushed since the last completed flush (or construction)
  uint64_t creditSeen;    // MPSC: the credit last published to comm.proxy.mpscCredit
  typename DeviceContext::DeviceHandle handle;

  // ── Coop checks and selection ──

  template <typename Coop>
  __device__ static inline void checkOpCoop() {
    static_assert(!std::is_same_v<Coop, ccoCoopThread> || !kSpsc,
                  "ccoProxy<> (SPSC) does not take ccoCoopThread: an SPSC push is "
                  "wavefront-collective. Use an MPSC queue (ccoProxy<ccoProxyMpsc>), or call "
                  "from all 64 lanes (converged) with ccoCoopLaneMasked{active}.");
    static_assert(std::is_same_v<Coop, ccoCoopThread> || std::is_same_v<Coop, ccoCoopWarp> ||
                      std::is_same_v<Coop, ccoCoopBlock> || impl::kLaneMaskedCoop<Coop>,
                  "ccoProxy supports ccoCoopWarp, ccoCoopBlock, ccoCoopLaneMasked, "
                  "ccoCoopLaneMaskedGroup and (MPSC) ccoCoopThread");
  }

  template <typename Coop>
  __device__ static inline void checkFlushCoop() {
    static_assert(!std::is_same_v<Coop, ccoCoopThread>,
                  "ccoProxy::flush takes ccoCoopWarp or ccoCoopBlock, as ccoGda::flush: after "
                  "ccoCoopThread ops, call flush() (ccoCoopWarp) from the converged wavefront");
    static_assert(
        !impl::kLaneMaskedCoop<Coop>,
        "ccoProxy::flush takes ccoCoopWarp or ccoCoopBlock: after lane-masked put/signal, "
        "call flush() (ccoCoopWarp) from all 64 lanes");
    static_assert(std::is_same_v<Coop, ccoCoopThread> || impl::kLaneMaskedCoop<Coop> ||
                      std::is_same_v<Coop, ccoCoopWarp> || std::is_same_v<Coop, ccoCoopBlock>,
                  "ccoProxy::flush takes ccoCoopWarp or ccoCoopBlock");
  }

  template <typename Coop>
  __device__ static inline void checkWaitCoop() {
    static_assert(!impl::kLaneMaskedCoop<Coop>,
                  "ccoProxy::waitSignal takes ccoCoopThread, ccoCoopWarp or ccoCoopBlock: one "
                  "waiter per slot, so not every lane of a ccoCoopLaneMasked group");
    static_assert(impl::kLaneMaskedCoop<Coop> || std::is_same_v<Coop, ccoCoopThread> ||
                      std::is_same_v<Coop, ccoCoopWarp> || std::is_same_v<Coop, ccoCoopBlock>,
                  "ccoProxy::waitSignal takes ccoCoopThread, ccoCoopWarp or ccoCoopBlock");
  }

  // ccoGdaThreadAggregate promises one peer, which only per-lane Coops need.
  template <ccoGdaThreadMode ThreadMode, typename Coop>
  __device__ static inline void checkThreadMode() {
    static_assert(ThreadMode == ccoGdaThreadIndependent || std::is_same_v<Coop, ccoCoopThread> ||
                      std::is_same_v<Coop, ccoCoopLaneMaskedGroup>,
                  "ccoGdaThreadAggregate requires ccoCoopThread or ccoCoopLaneMaskedGroup");
  }

  // The Coop's group barrier (lane-masked: none; the wavefront is converged).
  template <typename Coop>
  __device__ static inline void syncGroup(Coop& coop) {
    if constexpr (!impl::kLaneMaskedCoop<Coop>) coop.sync();
  }

  // Whether this wavefront issues a put / putValue / signal: for ccoCoopBlock
  // wavefront 0 by linear id (wave64 only), else the calling wavefront.
  template <typename Coop>
  __device__ static inline bool issuingWave() {
    return !std::is_same_v<Coop, ccoCoopBlock> || impl::proxyLinearTid() < 64u;
  }

  // Whether this wavefront flushes for flush(Coop): the calling one, or for
  // ccoCoopBlock each wavefront that pushed since its last completed flush,
  // plus wavefront 0 on MPSC. On SPSC, wavefront 0 may not own the queue, and
  // a second producer would corrupt it.
  template <typename Coop>
  __device__ inline bool flushingWave() const {
    if constexpr (std::is_same_v<Coop, ccoCoopBlock>) {
      // Any lane: ccoCoopThread pushes set `unflushed` in the pushing lanes only.
      const bool pushed = __ballot(unflushed) != 0;
      if constexpr (kSpsc) {
        return pushed;
      } else {
        return issuingWave<Coop>() || pushed;
      }
    } else {
      return true;
    }
  }

  // The one thread of the group that waits: ccoCoopWarp and ccoCoopBlock
  // count lanes / threads by threadIdx.x only, wrong in 2-D blocks.
  template <typename Coop>
  __device__ static inline bool groupLeader(const Coop&) {
    if constexpr (std::is_same_v<Coop, ccoCoopBlock>) {
      return impl::proxyLinearTid() == 0;
    } else if constexpr (std::is_same_v<Coop, ccoCoopWarp>) {
      return __lane_id() == 0;
    } else {
      return true;  // ccoCoopThread: each caller waits for itself
    }
  }

  template <typename Coop>
  __device__ static inline bool laneActive(const Coop& coop) {
    if constexpr (impl::kLaneMaskedCoop<Coop>) {
      return coop.active;
    } else {
      return true;
    }
  }

  // Loop condition of put()'s split. ccoCoopThread: this lane's `more`;
  // lane-masked: whether any lane has `more`; otherwise every lane must agree
  // (they pass the same `bytes`), and lanes that do not trap.
  template <typename Coop>
  __device__ static inline bool morePieces(bool more) {
    if constexpr (std::is_same_v<Coop, ccoCoopThread>) {
      return more;
    } else {
      const uint64_t lanes = __ballot(more);
      if constexpr (!impl::kLaneMaskedCoop<Coop>) {
        const uint64_t exec = __builtin_amdgcn_read_exec();
        if (__builtin_expect(lanes != 0 && lanes != exec, 0)) {
          CCO_PROXY_TRAP(impl::proxyFirstLane(exec),
                         "ccoProxy: put: lanes 0x%llx of 0x%llx have another piece left; every "
                         "issuing lane must pass identical arguments\n",
                         static_cast<unsigned long long>(lanes),
                         static_cast<unsigned long long>(exec));
        }
      }
      return lanes != 0;
    }
  }

  // ── Push layer ──

  // Push `op` after a system-scope release (the proxy may post the WR as soon
  // as the descriptor lands). ccoCoopThread: pushThread(). Otherwise from the
  // full issuing wavefront: one descriptor, or (lane-masked) one per lane with
  // `active`, each the first `bytes` of `desc`.
  template <typename Coop, typename Desc>
  __device__ inline void pushOp([[maybe_unused]] bool active, ccoProxyOp op, const Desc& desc,
                                [[maybe_unused]] uint32_t bytes = sizeof(Desc)) {
    if constexpr (std::is_same_v<Coop, ccoCoopThread>) {
      pushThread(op, desc, bytes);
    } else {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
      checkFullWave();
#ifndef NDEBUG
      if constexpr (!impl::kLaneMaskedCoop<Coop>) checkUniformDesc(op, desc);
#endif
      pushRetried([&] {
        if constexpr (impl::kLaneMaskedCoop<Coop>) {
          return handle.queue.push_lane_masked(desc, bytes, static_cast<uint32_t>(op), active);
        } else {
          return handle.queue.push_reg(desc, static_cast<uint32_t>(op));
        }
      });
      noteCredit(handle.queue.consumer_index_cached);
      unflushed = true;
    }
  }

  // ccoCoopThread (MPSC): every executing lane, from any subset of the
  // wavefront, pushes op with the first `bytes` of `desc`, after a system-scope
  // release. flushPush() relies on push_active_lanes() returning only after
  // its claim, so a later flush ticket follows it.
  template <typename Desc>
  __device__ inline void pushThread(ccoProxyOp op, const Desc& desc, uint32_t bytes) {
    if constexpr (!kSpsc) {  // SPSC: rejected by checkOpCoop
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
      handle.queue.push_active_lanes(desc, bytes, static_cast<uint32_t>(op));
      noteCredit(handle.queue.divergent_consumer_index_cached);
      unflushed = true;
    }
  }

  // Header-only FLUSH push (issuing wavefront, all 64 lanes).
  __device__ inline void pushFlush() {
    checkFullWave();
    pushRetried([&] { return handle.queue.push_lanes(0, 0, ccoProxyOpFlush); });
    noteCredit(handle.queue.consumer_index_cached);
  }

  // MPSC: a push that refreshed its credit from host memory publishes the new consumer line, so
  // later handles of this queue start from it instead of re-reading host memory on every push
  // once the ring has wrapped. Any consumer line read earlier is a safe lower bound. `cached` is
  // the same on every executing lane.
  __device__ inline void noteCredit([[maybe_unused]] uint64_t cached) {
    if constexpr (!kSpsc) {
      if (cached > creditSeen) {
        if (impl::proxyFirstLane()) {
          __hip_atomic_fetch_max(comm.proxy.mpscCredit + queueId, cached, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_AGENT);
        }
        creditSeen = cached;
      }
    }
  }

  // Retries a full SPSC ring, and drops the op once the DevComm failed. MPSC
  // waits inside KIWI; a failure does not end that wait, but the proxy keeps
  // draining, so only a corrupted ring stalls it.
  template <typename Push>
  __device__ inline void pushRetried(Push push) {
    if constexpr (kSpsc) {
      while (!push()) {
        if (__builtin_amdgcn_readfirstlane(failed() ? 1 : 0)) return;
        __builtin_amdgcn_s_sleep(1);
      }
      dirty = true;
    } else {
      push();
    }
  }

  __device__ static inline void checkFullWave() {
    const uint64_t exec = __builtin_amdgcn_read_exec();
    if (__builtin_expect(exec != ~uint64_t{0}, 0)) {
      CCO_PROXY_TRAP(impl::proxyFirstLane(exec),
                     "ccoProxy: put/signal/flush called with a partial wavefront (exec 0x%llx); "
                     "all 64 lanes of the issuing wavefront must call it\n",
                     static_cast<unsigned long long>(exec));
    }
  }

#ifndef NDEBUG
  // Trap unless every lane of the (full) issuing wavefront passes lane 0's
  // descriptor: lane i pushes 8-byte word i, so a mismatch would mix lanes.
  template <typename Desc>
  __device__ static inline void checkUniformDesc(ccoProxyOp op, const Desc& desc) {
    static_assert(
        sizeof(Desc) % sizeof(uint64_t) == 0 && std::has_unique_object_representations_v<Desc>,
        "descriptor must be whole 8-byte words without padding");
    constexpr int kWords = sizeof(Desc) / sizeof(uint64_t);
    uint64_t w[kWords];
    __builtin_memcpy(w, &desc, sizeof(Desc));
    int badWord = -1;  // first descriptor word differing from lane 0's
    for (int i = 0; i < kWords && badWord < 0; ++i) {
      const uint32_t lo = static_cast<uint32_t>(w[i]);
      const uint32_t hi = static_cast<uint32_t>(w[i] >> 32);
      if (lo != __builtin_amdgcn_readfirstlane(lo) || hi != __builtin_amdgcn_readfirstlane(hi)) {
        badWord = i;
      }
    }
    const uint64_t badLanes = __ballot(badWord >= 0);
    if (__builtin_expect(badLanes != 0, 0)) {
      CCO_PROXY_TRAP(impl::proxyFirstLane(badLanes),
                     "ccoProxy: op %u: lane %u passed arguments that differ from lane 0's "
                     "(descriptor word %d); every issuing lane must pass identical arguments\n",
                     static_cast<unsigned>(op), __lane_id(), badWord);
    }
  }
#endif

  // put / putValue's last descriptor `d` with the remote action. ccoCoopThread
  // and ccoCoopLaneMaskedGroup signal once per peer group, on the put of its
  // highest lane taking part (`on`), as ccoGda's putImpl; the call's puts enter
  // the queue in lane order, so the signal follows the group's data. Other
  // Coops signal per lane.
  template <ccoGdaThreadMode ThreadMode, typename Coop, typename SignalDesc, typename RemoteAction>
  __device__ inline void pushLast(bool on, int worldPeer, ccoProxyOp op, ccoProxyOp opSignal,
                                  const decltype(SignalDesc::put)& d,
                                  const RemoteAction& remoteAction) {
    if constexpr (std::is_same_v<RemoteAction, ccoGda_NoSignal>) {
      pushOp<Coop>(on, op, d);
    } else if constexpr (std::is_same_v<Coop, ccoCoopThread> ||
                         std::is_same_v<Coop, ccoCoopLaneMaskedGroup>) {
      const bool leader = threadSignalLeader<ThreadMode>(worldPeer, on);
      SignalDesc ds{};
      ds.put = d;
      if (leader) ds.signal = impl::proxyResolveSignal(comm, worldPeer, remoteAction);
      pushOp<Coop>(on, leader ? opSignal : op, ds,
                   static_cast<uint32_t>(leader ? sizeof(ds) : sizeof(d)));
    } else {
      SignalDesc ds{};
      ds.put = d;
      if (on) ds.signal = impl::proxyResolveSignal(comm, worldPeer, remoteAction);
      pushOp<Coop>(on, opSignal, ds);
    }
  }

  // Whether this lane signals for its group: the highest lane taking part
  // (`on`) of those with its peer (Independent), or of all of them (Aggregate,
  // which promises a single peer).
  template <ccoGdaThreadMode ThreadMode>
  __device__ static inline bool threadSignalLeader(int worldPeer, bool on) {
    const uint64_t lanes = __ballot(on);
    if constexpr (ThreadMode == ccoGdaThreadAggregate) {
#ifndef NDEBUG
      const int first = lanes ? __builtin_ctzll(lanes) : 0;
      const int firstPeer = __shfl(worldPeer, first);
      if (on && worldPeer != firstPeer) {
        CCO_PROXY_TRAP(true,
                       "ccoProxy: ccoGdaThreadAggregate: lane %u targets peer %d, lane %d peer "
                       "%d; Aggregate needs one peer for all calling lanes\n",
                       __lane_id(), worldPeer, first, firstPeer);
      }
#endif
      return on && __lane_id() == 63u - static_cast<unsigned>(__builtin_clzll(lanes));
    } else {
      bool leader = false;
      bool need = on;  // not yet in a peer group
      for (uint64_t turns = __ballot(need); turns != 0; turns = __ballot(need)) {
        const bool same = need && worldPeer == __shfl(worldPeer, __builtin_ctzll(turns));
        const uint64_t group = __ballot(same);
        if (same) {
          need = false;
          leader = __lane_id() == 63u - static_cast<unsigned>(__builtin_clzll(group));
        }
      }
      return leader;
    }
  }

  // ── Flush and wait ──

  // Take ticket t and push a FLUSH (issuing wavefront, all 64 lanes); returns t
  // in lane 0. flushDone >= t means this flush is covered (proof below).
  __device__ inline uint64_t flushPush();

  // Push a FLUSH, then lane 0 waits for flushDone to reach its ticket and the
  // wavefront acquires. Returns 0 done, 1 timed out (kTimeout only), 2 failed;
  // the same in every lane.
  template <bool kTimeout>
  __device__ inline int flushIssue(uint64_t timeoutCycles);

  // flush(Coop) between its group barriers: each flushing wavefront runs
  // flushIssue(). Returns this wavefront's result (0 if it did not flush).
  template <bool kTimeout, typename Coop>
  __device__ inline int flushWaves(uint64_t timeoutCycles) {
    int result = 0;
    if (flushingWave<Coop>()) {
      result = flushIssue<kTimeout>(timeoutCycles);
      if (result == 0) unflushed = false;  // else a later flush must still cover it
    }
    return result;
  }

  // A timeout overload's result to the whole group: ccoCoopBlock gets the worst
  // (2 over 1), ccoCoopWarp lane 0's.
  template <typename Coop>
  __device__ static inline int groupResult(int result) {
    if constexpr (std::is_same_v<Coop, ccoCoopBlock>) {
      if (__syncthreads_or(result != 0)) result = __syncthreads_or(result == 2) ? 2 : 1;
    } else if constexpr (std::is_same_v<Coop, ccoCoopWarp>) {
      result = __shfl(result, 0);
    }
    return result;
  }

  // The group leader's wait. Returns 0 consumed, 1 timed out (kTimeout only),
  // 2 failed.
  template <bool kTimeout>
  __device__ inline int waitSignalLeader(ccoGdaSignal_t signalId, uint64_t least,
                                         uint64_t timeoutCycles);
};

template <typename Queue>
__device__ inline ccoProxy<Queue>::ccoProxy(ccoDevComm const& comm_, int queueIndex)
    : comm(comm_),
      flushDone(nullptr),
      maxPutBytes(comm_.proxy.maxPutBytes),
      ctx(nullptr),
      flushTicket(nullptr),
      dirty(false),
      unflushed(false),
      creditSeen(0) {
  impl::proxyCheckTarget();
  impl::GdaTeamRankSize(comm, comm.proxy.connType, rank, nRanks);
  const int poolSize = kSpsc ? comm.proxy.numSpscQueues : comm.proxy.numMpscQueues;
  if (__builtin_expect(poolSize <= 0, 0)) {
    CCO_PROXY_TRAP(impl::proxyFirstLane(),
                   "ccoProxy: the DevComm has no %s proxy queues (set %s in "
                   "ccoDevCommRequirements)\n",
                   kSpsc ? "SPSC" : "MPSC", kSpsc ? "proxySpscQueueCount" : "proxyMpscQueueCount");
  }
  if constexpr (kSpsc) {
    // No wrap: two wavefronts sharing an SPSC queue would write the same ring
    // lines and corrupt it. One unsigned compare also catches a negative index.
    if (__builtin_expect(static_cast<uint32_t>(queueIndex) >= static_cast<uint32_t>(poolSize), 0)) {
      CCO_PROXY_TRAP(impl::proxyFirstLane(),
                     "ccoProxy: SPSC queueIndex %d out of range [0, %d) (proxySpscQueueCount)\n",
                     queueIndex, poolSize);
    }
    queueId = static_cast<uint32_t>(queueIndex);
  } else {
    queueId = static_cast<uint32_t>(queueIndex) % static_cast<uint32_t>(poolSize);
  }
  ctx = static_cast<DeviceContext*>(kSpsc ? comm.proxy.spscContext : comm.proxy.mpscContext);
  handle = ctx->get_device_handle(queueId);
  // flushDone and flushTicket: SPSC pool, then MPSC pool.
  const int pool = kSpsc ? 0 : comm.proxy.numSpscQueues;
  flushDone = comm.proxy.flushDone + pool + queueId;
  flushTicket = comm.proxy.flushTicket + pool + queueId;
  if constexpr (!kSpsc) {
    // Start both credit caches at the queue's last published consumer line (wave-uniform).
    const uint64_t seen = __hip_atomic_load(comm.proxy.mpscCredit + queueId, __ATOMIC_RELAXED,
                                            __HIP_MEMORY_SCOPE_AGENT);
    creditSeen =
        (static_cast<uint64_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(seen >> 32)))
         << 32) |
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(seen));
    if (creditSeen > handle.queue.consumer_index_cached)
      handle.queue.consumer_index_cached = creditSeen;
    if (creditSeen > handle.queue.divergent_consumer_index_cached) {
      handle.queue.divergent_consumer_index_cached = creditSeen;
    }
  }
}

template <typename Queue>
template <ccoTeamMode TeamMode, ccoGdaThreadMode ThreadMode, typename RemoteAction, typename Coop>
__device__ inline void ccoProxy<Queue>::put(int peer, ccoWindow_t dstWin, size_t dstOffset,
                                            ccoWindow_t srcWin, size_t srcOffset, size_t bytes,
                                            RemoteAction remoteAction, Coop coop) {
  checkOpCoop<Coop>();
  checkThreadMode<ThreadMode, Coop>();
  syncGroup(coop);
  const bool on = laneActive(coop);
  if (issuingWave<Coop>()) {
    int worldPeer = 0;
    impl::ccoProxyPutDesc d{};
    if (on) {  // an inactive lane's arguments are not read
      worldPeer = impl::ResolveWorldPeer<TeamMode>(comm, comm.proxy.connType, peer);
      d = impl::proxyPutDesc(worldPeer, dstWin, dstOffset, srcWin, srcOffset);
    } else {
      bytes = 0;
    }
    // Split transfers one WR cannot carry; the signal rides the last piece.
    // Lane-masked: the wavefront pushes while any lane has more than a piece
    // left, and only those lanes take part; ccoCoopThread lanes loop alone.
    while (morePieces<Coop>(bytes > maxPutBytes)) {
      const bool piece = !impl::kLaneMaskedCoop<Coop> || bytes > maxPutBytes;
      d.bytes = static_cast<uint32_t>(maxPutBytes);
      pushOp<Coop>(piece, ccoProxyOpPut, d);
      if (piece) {
        d.laddr += maxPutBytes;
        d.raddr += maxPutBytes;
        bytes -= maxPutBytes;
      }
    }
    d.bytes = static_cast<uint32_t>(bytes);
    pushLast<ThreadMode, Coop, impl::ccoProxyPutSignalDesc>(on, worldPeer, ccoProxyOpPut,
                                                            ccoProxyOpPutSignal, d, remoteAction);
  }
  syncGroup(coop);
}

template <typename Queue>
__device__ inline void ccoProxy<Queue>::putMulticast(int peer, ccoWindow_t dstWin, size_t dstOffset,
                                                     ccoWindow_t srcWin, size_t srcOffset,
                                                     uint32_t bytes, ccoGda_WindowSignalSet signal,
                                                     bool active) {
  using Desc4 = impl::ccoProxyPutMulticastDesc<4>;
  using Desc8 = impl::ccoProxyPutMulticastDesc<8>;
  checkFullWave();
  if (__builtin_expect(bytes > maxPutBytes, 0)) {
    CCO_PROXY_TRAP(__lane_id() == 0, "ccoProxy: putMulticast of %u bytes exceeds maxPutBytes %lu\n",
                   bytes, static_cast<unsigned long>(maxPutBytes));
  }
  impl::ccoProxyPutDesc d{};
  impl::ccoProxySignalDesc s{};
  if (active) {
    const int worldPeer = impl::ResolveWorldPeer<CCO_TEAM_WORLD>(comm, comm.proxy.connType, peer);
    d = impl::proxyPutDesc(worldPeer, dstWin, dstOffset, srcWin, srcOffset);
    s = impl::proxyResolveSignal(comm, worldPeer, signal);
  }
  const int lane = static_cast<int>(__lane_id());
  // Lane w supplies descriptor word w: the header in words 0-3, then three words
  // per destination.
  const int dest = (lane - 4) / 3;
  const int field = (lane - 4) % 3;
  uint64_t left = __ballot(active);
  while (left) {
    const int n = __popcll(left) < 8 ? __popcll(left) : 8;
    const int first = __builtin_ctzll(left);
    uint64_t word = 0;
    const uint64_t laddr = __shfl(static_cast<unsigned long long>(d.laddr), first);
    const uint32_t lkey = __shfl(d.lkey, first);
    const uint64_t value = __shfl(static_cast<unsigned long long>(s.value), first);
    if (lane == 0) word = laddr;
    if (lane == 1) word = lkey | (static_cast<uint64_t>(bytes) << 32);
    if (lane == 2) word = value;
    if (lane == 3) word = static_cast<uint64_t>(n);
    for (int j = 0; j < n; ++j) {
      const int src = __builtin_ctzll(left);
      left &= left - 1;
      const uint64_t raddr = __shfl(static_cast<unsigned long long>(d.raddr), src);
      const uint64_t signalRaddr = __shfl(static_cast<unsigned long long>(s.raddr), src);
      const uint64_t keyPeer =
          __shfl(d.rkey, src) | (static_cast<uint64_t>(__shfl(d.peer, src)) << 32);
      if (lane >= 4 && dest == j) word = field == 0 ? raddr : field == 1 ? signalRaddr : keyPeer;
    }
    const bool four = n <= 4;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    pushRetried([&] {
      return handle.queue.push_lanes(
          word, static_cast<uint32_t>(four ? sizeof(Desc4) : sizeof(Desc8)),
          static_cast<uint32_t>(four ? ccoProxyOpPutMulticast4 : ccoProxyOpPutMulticast8));
    });
    noteCredit(handle.queue.consumer_index_cached);
  }
  unflushed = true;
}

template <typename Queue>
template <ccoTeamMode TeamMode, ccoGdaThreadMode ThreadMode, typename T, typename RemoteAction,
          typename Coop>
__device__ inline void ccoProxy<Queue>::putValue(int peer, ccoWindow_t dstWin, size_t dstOffset,
                                                 T value, RemoteAction remoteAction, Coop coop) {
  static_assert(sizeof(T) >= 1 && sizeof(T) <= 8 && std::is_trivially_copyable_v<T>,
                "putValue only supports trivially copyable types of 1..8 bytes");
  // Padding bytes would be sent, and fail the uniform-argument check.
  static_assert(std::is_arithmetic_v<T> || std::is_enum_v<T> || std::is_pointer_v<T> ||
                    std::has_unique_object_representations_v<T>,
                "putValue does not take types with padding bytes");
  checkOpCoop<Coop>();
  checkThreadMode<ThreadMode, Coop>();
  syncGroup(coop);
  const bool on = laneActive(coop);
  if (issuingWave<Coop>()) {
    int worldPeer = 0;
    impl::ccoProxyPutValueDesc d{};
    if (on) {  // an inactive lane's arguments are not read
      worldPeer = impl::ResolveWorldPeer<TeamMode>(comm, comm.proxy.connType, peer);
      d = impl::proxyPutValueDesc(worldPeer, dstWin, dstOffset, value);
    }
    pushLast<ThreadMode, Coop, impl::ccoProxyPutValueSignalDesc>(
        on, worldPeer, ccoProxyOpPutValue, ccoProxyOpPutValueSignal, d, remoteAction);
  }
  syncGroup(coop);
}

template <typename Queue>
template <ccoTeamMode TeamMode, typename RemoteAction, typename Coop>
__device__ inline void ccoProxy<Queue>::signal(int peer, RemoteAction remoteAction, Coop coop) {
  static_assert(!std::is_same_v<RemoteAction, ccoGda_NoSignal>, "signal() needs a remote action");
  checkOpCoop<Coop>();
  syncGroup(coop);
  const bool on = laneActive(coop);
  if (issuingWave<Coop>()) {
    impl::ccoProxySignalDesc s{};
    if (on) {
      s = impl::proxyResolveSignal(
          comm, impl::ResolveWorldPeer<TeamMode>(comm, comm.proxy.connType, peer), remoteAction);
    }
    pushOp<Coop>(on, ccoProxyOpSignal, s);
  }
  syncGroup(coop);
}

template <typename Queue>
__device__ inline uint64_t ccoProxy<Queue>::flushPush() {
  uint64_t target = 0;
  if (__lane_id() == 0) {
    if constexpr (kSpsc) {
      // Tickets follow FLUSH order in the ring: one producer at a time, and a
      // handoff's release/acquire orders the old owner's tickets first.
      target = __hip_atomic_fetch_add(flushTicket, uint64_t{1}, __ATOMIC_RELAXED,
                                      __HIP_MEMORY_SCOPE_AGENT) +
               1;
    } else {
      // Of the first t FLUSHes, one holds a ticket >= t, so it was claimed after
      // our puts and covers them: acq_rel (agent scope; all producers are on
      // this GPU) orders our put claims before any later caller's ticket and
      // FLUSH claim.
      target = __hip_atomic_fetch_add(flushTicket, uint64_t{1}, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_AGENT) +
               1;
    }
  }
  pushFlush();
  return target;
}

template <typename Queue>
template <bool kTimeout>
__device__ inline int ccoProxy<Queue>::flushIssue(uint64_t timeoutCycles) {
  const uint64_t target = flushPush();
  int result = 0;
  if (__lane_id() == 0) {
    impl::TimeoutClock clk;
    if constexpr (kTimeout) clk.start();
    // The failed bit is above any target, so it also ends the wait.
    uint64_t v;
    while ((v = __hip_atomic_load(flushDone, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) <
           target) {
      if constexpr (kTimeout) {
        if (clk.expired(timeoutCycles)) {
          result = 1;
          break;
        }
      }
      __builtin_amdgcn_s_sleep(1);
    }
    // Exact: a FLUSH satisfied before the failure still succeeds.
    if (result == 0 && (v & ~impl::ccoProxyFailedBit) < target) result = 2;
  }
  // Later stores (e.g. overwriting a source buffer) stay after the wait.
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  return __builtin_amdgcn_readfirstlane(result);
}

template <typename Queue>
template <typename Coop, std::enable_if_t<!std::is_integral_v<Coop>, int>>
__device__ inline void ccoProxy<Queue>::flush(Coop coop) {
  checkFlushCoop<Coop>();
  syncGroup(coop);
  if (__builtin_expect(flushWaves</*kTimeout=*/false, Coop>(0) != 0, 0)) {
    CCO_PROXY_TRAP(__lane_id() == 0,
                   "ccoProxy: flush: the DevComm failed; see the host's stderr or "
                   "ccoDevCommGetError\n");
  }
  syncGroup(coop);
}

template <typename Queue>
template <typename Coop, std::enable_if_t<!std::is_integral_v<Coop>, int>>
__device__ inline int ccoProxy<Queue>::flush(Coop coop, uint64_t timeoutCycles) {
  checkFlushCoop<Coop>();
  syncGroup(coop);
  const int result = flushWaves</*kTimeout=*/true, Coop>(timeoutCycles);
  syncGroup(coop);
  return groupResult<Coop>(result);
}

template <typename Queue>
template <bool kTimeout>
__device__ inline int ccoProxy<Queue>::waitSignalLeader(ccoGdaSignal_t signalId, uint64_t least,
                                                        uint64_t timeoutCycles) {
  volatile uint64_t* signalBuf = comm.ibgda.signalBuf;
  volatile uint64_t* signalShadows = comm.ibgda.signalShadows;
  const uint64_t shadow = signalShadows[signalId];
  impl::TimeoutClock clk;
  if constexpr (kTimeout) clk.start();
  int result = 0;
  for (uint32_t polls = 1;; polls++) {
    const uint64_t val =
        __hip_atomic_load(&signalBuf[signalId], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (val - shadow >= least) {
      signalShadows[signalId] = shadow + least;  // consume
      break;
    }
    if (polls % 256 == 0 && failed()) {
      result = 2;
      break;
    }
    if constexpr (kTimeout) {
      if (clk.expired(timeoutCycles)) {
        result = failed() ? 2 : 1;
        break;
      }
    }
    asm volatile("" ::: "memory");
  }
  // Data the signal covers is read after it (system scope: the NIC wrote it).
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  return result;
}

template <typename Queue>
template <typename Coop>
__device__ inline int ccoProxy<Queue>::waitSignal(ccoGdaSignal_t signalId, uint64_t least,
                                                  Coop coop, uint64_t timeoutCycles) {
  checkWaitCoop<Coop>();
  syncGroup(coop);
  int result = 0;
  if (groupLeader(coop))
    result = waitSignalLeader</*kTimeout=*/true>(signalId, least, timeoutCycles);
  syncGroup(coop);
  return groupResult<Coop>(result);
}

#undef CCO_PROXY_TRAP

#endif  // defined(__HIPCC__)

}  // namespace cco
}  // namespace mori
