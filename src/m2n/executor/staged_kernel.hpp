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

// The staged copy to same-node peers, one block per (pair, channel). Per chunk, the
// protocol #1153's substrate test validated:
//   sender    waits until credit[dst][ch][slot] reaches the slot's round, packs the
//             chunk from its source tiles and writes the header (tag = seq + 1,
//             length), drains its stores and releases at system scope;
//             LSA:  packs straight into the receiver's slot over xGMI and adds 1 to
//                   the receiver's ready counter;
//             SDMA: packs into its own send slot and posts the engine's copy into
//                   the receiver's slot, with a trailing signal on queue ch;
//             GDA (a peer on another node, or kTransportGda): packs into its own send
//                   slot, waits for that slot's previous put, then puts header and payload
//                   into the receiver's slot with a fused add on its ready counter;
//   receiver  waits until ready[src][ch][slot] reaches round + 1 (LSA, GDA) or the SDMA
//             signal of (src, ch) reaches seq + 1, acquires at system scope, checks
//             the header before touching its tiles, unpacks into the destination
//             tiles, then adds 1 to the sender's credit (on GDA with a signal through the
//             NIC; on SDMA the credit also proves the engine is done reading the send slot).
// Counters are monotonic since attach. Every wait is bounded and raises the rank's
// abort flag; the first failure lands in DeviceStatus.
#pragma once

#include <hip/hip_runtime.h>

#include "mori/cco/cco.hpp"
#include "mori/cco/cco_scale_out.hpp"
#include "src/m2n/executor/copy.hpp"
#include "src/m2n/executor/device_types.hpp"

namespace mori::m2n::executor {

inline constexpr int kBlockThreads = 512;

// A call's tables, when they are this small, travel in the kernel's arguments
// (StagedInlineKernel) instead of a device buffer that each call uploads to.
inline constexpr size_t kInlineTableBytes = 3072;
struct alignas(64) InlineTable {
  unsigned char bytes[kInlineTableBytes];
};

struct KernelArgs {
  mori::cco::ccoWindow_t win;
  char* local;  // this rank's window
  int rank;
  WindowLayout lay;
  const PairDesc* pairs;  // StagedKernel's tables; the inline kernel's are in its arguments
  const SegDesc* segs;
  uint32_t segOffset;               // where the SegDesc array starts in an InlineTable
  uint32_t gdaAtomicSignals;        // across the NIC: ready and credit as atomic adds (Send)
  const mori::cco::ccoDevComm* dc;  // SDMA: the device communicator, in device memory
  uint64_t timeoutTicks;            // wall_clock64 ticks
  int* abortFlag;
  DeviceStatus* status;
  uint64_t* seq;   // per (role, peer, channel): the chunks carried since attach (SeqIndex)
  uint64_t* done;  // blocks of this communicator's kernels that have finished, since attach
  // Debug (MORI_M2N_DEBUG=1): per block {role|peer|channel|reason, planned, done, value}.
  uint64_t* trace;
};

namespace detail {

// The fields of a PairDesc a block uses, as scalars, and its channel's first sequence
// number.
struct PairView {
  int32_t peer;
  int32_t peerLsa;
  int32_t role;
  uint32_t segBegin;
  uint32_t segEnd;
  uint64_t bytes;
  uint64_t chunkBytes;
  uint64_t chunks;
  uint64_t seq0;  // the sequence number of this channel's first chunk in the call
  uint32_t gda;   // through the NIC
};

// Waits until this wave's stores have completed, as CCO's waitStoresComplete
// does: gfx12 has no s_waitcnt and waits on its store counter instead.
__device__ inline void WaitStoresComplete() {
#if defined(__GFX12__)
  __asm__ volatile("s_wait_storecnt 0x0" ::: "memory");
#else
  __builtin_amdgcn_s_waitcnt(0);
#endif
}

__device__ inline void Fail(const KernelArgs& a, int32_t error, const PairView& p, int ch,
                            uint64_t seq, uint64_t got) {
  if (atomicCAS(&a.status->error, 0, error) == 0) {
    a.status->peer = p.peer;
    a.status->role = p.role;
    a.status->channel = ch;
    a.status->seq = seq;
    a.status->got = got;
  }
  __hip_atomic_store(a.abortFlag, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Why a block stopped, for the debug trace.
enum StopReason : uint64_t { kDone = 0, kAborted = 1, kTimedOut = 2, kBadHeader = 3 };

__device__ inline void Trace(const KernelArgs& a, const PairView& p, int ch, uint64_t reason,
                             uint64_t planned, uint64_t done, uint64_t value) {
  if (!a.trace || threadIdx.x != 0) return;
  uint64_t* t = a.trace + 4 * blockIdx.x;
  t[0] = (uint64_t(uint32_t(p.role)) << 56) | (uint64_t(uint32_t(p.peer) & 0xffffff) << 32) |
         (uint64_t(uint32_t(ch)) << 16) | reason;
  t[1] = planned;
  t[2] = done;
  t[3] = value;
}

// Polls a monotonic counter until it reaches `target`. kDone, or kAborted when
// another block raised the abort flag, or kTimedOut (recorded as the rank's
// failure). *last gets the counter, or the abort flag's value when aborted.
__device__ inline uint64_t WaitAtLeast(const uint64_t* counter, uint64_t target,
                                       const KernelArgs& a, const PairView& p, int ch, uint64_t seq,
                                       uint64_t* last) {
  const uint64_t t0 = wall_clock64();
  while (true) {
    const uint64_t v = __hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    *last = v;
    if (v >= target) return kDone;
    const int flag = __hip_atomic_load(a.abortFlag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (flag) {
      *last = static_cast<uint32_t>(flag);
      return kAborted;
    }
    if (wall_clock64() - t0 > a.timeoutTicks) {
      Fail(a, kDevTimeout, p, ch, seq, v);
      return kTimedOut;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}

// kChecksum (MORI_M2N_CHECKSUM=1): a per-chunk checksum in the header (word 2), which
// the receiver checks before the credit goes back. A kernel of its own, so the normal
// one carries none of its code or registers.
// kSdma: the chunk is packed into this rank's send slot for the peer, and an SDMA
// engine copies header and payload into the peer's slot with a trailing signal (the
// peer's ready); the copy follows the release below, and the signal follows the copy
// on the same queue. Queue ch carries channel ch.
// kGda: the call has peers through the NIC; a block whose pair has p.gda set packs into
// its send slot and puts it with the GDA QP of context `ch`. Thread 0 keeps, per slot, the
// request of the put that last read it, and waits on it before the slot is packed again.
// The peer's ready count for the slot follows the chunk as an RDMA WRITE of the count, on
// the same QP (its responder places the two in order), not as an atomic add: each counter
// has one writer and only grows. An ionic NIC sending at line rate refused the atomic adds
// aimed at it ("out of buffer" RNR NAKs, whatever the RNR timer) until the requester's
// retries ran out and the QP failed: every run at 8 channels, some at 4, none with writes.
// With relaxed ordering (a.gdaAtomicSignals) a write could land before the chunk, so the
// adds stay.
template <bool kChecksum, bool kSdma, bool kGda>
__device__ inline bool Send(const KernelArgs& a, const PairView& p, const SegDesc* segs, int ch) {
  __shared__ uint64_t sStop;
  __shared__ uint64_t sLast;
  __shared__ unsigned long long sSum;
  __shared__ mori::cco::ccoGdaRequest_t sPut[kGda ? 64 : 1];
  __shared__ uint8_t sPutLive[kGda ? 64 : 1];
  const WindowLayout& L = a.lay;
  const uint64_t n = ChannelChunks(p.chunks, L.channels, ch);
  const bool gda = kGda && p.gda;
  if (gda && threadIdx.x == 0) {
    for (int k = 0; k < L.slots; ++k) sPutLive[k] = 0;
  }
  for (uint64_t i = 0; i < n; ++i) {
    const uint64_t j = static_cast<uint64_t>(ch) + i * static_cast<uint64_t>(L.channels);
    const uint64_t seq = p.seq0 + i;
    const int slot = static_cast<int>(seq % static_cast<uint64_t>(L.slots));
    const uint64_t round = seq / static_cast<uint64_t>(L.slots);
    if (threadIdx.x == 0) {
      const uint64_t* credit =
          reinterpret_cast<const uint64_t*>(a.local + L.CreditOffset(p.peer, ch, slot));
      uint64_t last = 0;
      sStop = WaitAtLeast(credit, round, a, p, ch, seq, &last);
      sLast = last;
      if constexpr (kGda) {
        // The NIC may still be reading this send slot for its previous put.
        if (gda && sStop == kDone && sPutLive[slot]) {
          mori::cco::ccoGda<CCO_GDA_BUILD_PROVIDER> nic{*a.dc, ch};
          nic.wait(sPut[slot], mori::cco::ccoCoopThread{});
          sPutLive[slot] = 0;
        }
      }
    }
    __syncthreads();
    if (sStop != kDone) {
      Trace(a, p, ch, sStop, n, i, sLast);
      return false;
    }
    const uint64_t lo = j * p.chunkBytes;
    const uint64_t hi = lo + p.chunkBytes < p.bytes ? lo + p.chunkBytes : p.bytes;
    char* slotPtr = (kSdma || gda) ? a.local + L.SendSlotOffset(p.peer, ch, slot)
                                   : static_cast<char*>(mori::cco::ccoGetLsaPeerPtr(
                                         a.win, p.peerLsa, L.SlotOffset(a.rank, ch, slot)));
    if constexpr (kChecksum) {
      if (threadIdx.x == 0) sSum = 0;
      __syncthreads();
    }
    uint64_t sum = 0;
    CopyStreamRange<kChecksum>(segs, p.segBegin, p.segEnd, lo, hi, lo, slotPtr + kSlotHeaderBytes,
                               /*pack=*/true, threadIdx.x, blockDim.x, &sum);
    if constexpr (kChecksum) {
      atomicXor(&sSum, static_cast<unsigned long long>(sum));
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      uint64_t* header = reinterpret_cast<uint64_t*>(slotPtr);
      header[0] = seq + 1;
      header[1] = hi - lo;
      if constexpr (kChecksum) header[2] = sSum;
    }
    // Every wave's stores must have completed before the release below.
    WaitStoresComplete();
    __syncthreads();
    if (threadIdx.x == 0) {
      __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      if (gda) {
        if constexpr (kGda) {
          mori::cco::ccoGda<CCO_GDA_BUILD_PROVIDER> nic{*a.dc, ch};
          const size_t dst = L.SlotOffset(a.rank, ch, slot);
          const size_t src = L.SendSlotOffset(p.peer, ch, slot);
          const size_t ready = L.ReadyOffset(a.rank, ch, slot);
          if (a.gdaAtomicSignals) {
            nic.template put<mori::cco::CCO_TEAM_WORLD>(
                p.peer, a.win, dst, a.win, src, kSlotHeaderBytes + (hi - lo),
                mori::cco::ccoGda_WindowSignalAdd{a.win, ready, 1});
          } else {
            nic.template put<mori::cco::CCO_TEAM_WORLD>(p.peer, a.win, dst, a.win, src,
                                                        kSlotHeaderBytes + (hi - lo));
            nic.template putValue<mori::cco::CCO_TEAM_WORLD>(p.peer, a.win, ready, round + 1);
          }
          nic.template flushAsync<mori::cco::CCO_TEAM_WORLD>(p.peer, &sPut[slot],
                                                             mori::cco::ccoCoopThread{});
          sPutLive[slot] = 1;
        }
      } else if constexpr (kSdma) {
        void* dst = mori::cco::ccoGetLsaPeerPtr(a.win, p.peerLsa, L.SlotOffset(a.rank, ch, slot));
        mori::cco::ccoSdma{*a.dc}
            .putPtr<mori::cco::ccoCoopThread, /*localSignal=*/false,
                    /*remoteSignal=*/true>(p.peerLsa, dst, slotPtr, kSlotHeaderBytes + (hi - lo),
                                           ch);
      } else {
        uint64_t* ready = static_cast<uint64_t*>(
            mori::cco::ccoGetLsaPeerPtr(a.win, p.peerLsa, L.ReadyOffset(a.rank, ch, slot)));
        __hip_atomic_fetch_add(ready, uint64_t{1}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      }
    }
  }
  // Every put of the call has completed before the kernel ends (the drain has no timeout,
  // so only a block that did not stop takes it).
  if constexpr (kGda) {
    if (gda && threadIdx.x < warpSize) {
      mori::cco::ccoGda<CCO_GDA_BUILD_PROVIDER> nic{*a.dc, ch};
      nic.template flush<mori::cco::CCO_TEAM_WORLD>(p.peer, mori::cco::ccoCoopWarp{});
    }
  }
  Trace(a, p, ch, kDone, n, n, 0);
  return true;
}

// kSdma: the ready count is the engine's signal for (peer, queue ch), which counts the
// peer's chunks on that channel since attach: the signal pool belongs to this attach's
// device communicator and starts at zero.
// kGda: a block whose pair has p.gda set waits on the ready count the sender writes after
// the chunk, and returns the credit through the NIC the same way, as a write of its count
// (atomic adds under relaxed ordering; see Send).
template <bool kChecksum, bool kSdma, bool kGda>
__device__ inline bool Recv(const KernelArgs& a, const PairView& p, const SegDesc* segs, int ch) {
  __shared__ uint64_t sStop;
  __shared__ uint64_t sLast;
  __shared__ unsigned long long sSum;
  const WindowLayout& L = a.lay;
  const uint64_t n = ChannelChunks(p.chunks, L.channels, ch);
  for (uint64_t i = 0; i < n; ++i) {
    const uint64_t j = static_cast<uint64_t>(ch) + i * static_cast<uint64_t>(L.channels);
    const uint64_t seq = p.seq0 + i;
    const int slot = static_cast<int>(seq % static_cast<uint64_t>(L.slots));
    const uint64_t round = seq / static_cast<uint64_t>(L.slots);
    const uint64_t lo = j * p.chunkBytes;
    const uint64_t hi = lo + p.chunkBytes < p.bytes ? lo + p.chunkBytes : p.bytes;
    char* slotPtr = a.local + L.SlotOffset(p.peer, ch, slot);
    if (threadIdx.x == 0) {
      const bool sdmaSignal = kSdma && !(kGda && p.gda);
      const uint64_t* ready =
          sdmaSignal ? mori::cco::ccoSdma{*a.dc}.signalSlot(p.peerLsa, ch)
                     : reinterpret_cast<const uint64_t*>(a.local + L.ReadyOffset(p.peer, ch, slot));
      uint64_t last = 0;
      sStop = WaitAtLeast(ready, sdmaSignal ? seq + 1 : round + 1, a, p, ch, seq, &last);
      sLast = last;
      if (sStop == kDone) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        // The header gates the tiles: a stale or short chunk never reaches them.
        const uint64_t* header = reinterpret_cast<const uint64_t*>(slotPtr);
        const uint64_t tag = __hip_atomic_load(header, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t len =
            __hip_atomic_load(header + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (tag != seq + 1 || len != hi - lo) {
          sStop = kBadHeader;
          sLast = tag;
          Fail(a, kDevBadHeader, p, ch, seq, tag);
        }
      }
    }
    __syncthreads();
    if (sStop != kDone) {
      Trace(a, p, ch, sStop, n, i, sLast);
      return false;
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    if constexpr (kChecksum) {
      if (threadIdx.x == 0) sSum = 0;
      __syncthreads();
    }
    uint64_t sum = 0;
    CopyStreamRange<kChecksum>(segs, p.segBegin, p.segEnd, lo, hi, lo, slotPtr + kSlotHeaderBytes,
                               /*pack=*/false, threadIdx.x, blockDim.x, &sum);
    if constexpr (kChecksum) atomicXor(&sSum, static_cast<unsigned long long>(sum));
    // Every read of the slot is done once the block passes here (the stores need
    // the loaded values); then the sender may reuse the slot.
    __syncthreads();
    if (kChecksum && threadIdx.x == 0) {
      const uint64_t want = __hip_atomic_load(reinterpret_cast<const uint64_t*>(slotPtr) + 2,
                                              __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      if (want != sSum) {
        // Find the first 16-byte unit of the payload that reads as zero, for the trace.
        const uint64_t* w = reinterpret_cast<const uint64_t*>(slotPtr + kSlotHeaderBytes);
        uint64_t zero = ~0ull;
        for (uint64_t q = 0; q + 1 < (hi - lo) / 8 && zero == ~0ull; q += 2) {
          if (__hip_atomic_load(w + q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0 &&
              __hip_atomic_load(w + q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
            zero = 8 * q;
          }
        }
        Fail(a, kDevBadPayload, p, ch, seq, zero);
        sStop = kBadHeader;
        sLast = zero;
      }
    }
    if constexpr (kChecksum) {
      __syncthreads();
      if (sStop != kDone) {
        Trace(a, p, ch, sStop, n, i, sLast);
        return false;
      }
    }
    if (threadIdx.x == 0) {
      if (kGda && p.gda) {
        if constexpr (kGda) {
          mori::cco::ccoGda<CCO_GDA_BUILD_PROVIDER> nic{*a.dc, ch};
          const size_t credit = L.CreditOffset(a.rank, ch, slot);
          if (a.gdaAtomicSignals) {
            nic.template signal<mori::cco::CCO_TEAM_WORLD>(
                p.peer, mori::cco::ccoGda_WindowSignalAdd{a.win, credit, 1},
                mori::cco::ccoCoopThread{});
          } else {
            nic.template putValue<mori::cco::CCO_TEAM_WORLD>(p.peer, a.win, credit, round + 1);
          }
        }
      } else {
        uint64_t* credit = static_cast<uint64_t*>(
            mori::cco::ccoGetLsaPeerPtr(a.win, p.peerLsa, L.CreditOffset(a.rank, ch, slot)));
        __hip_atomic_fetch_add(credit, uint64_t{1}, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      }
    }
  }
  // Every credit signal of the call has completed before the kernel ends.
  if constexpr (kGda) {
    if (p.gda && threadIdx.x < warpSize) {
      mori::cco::ccoGda<CCO_GDA_BUILD_PROVIDER> nic{*a.dc, ch};
      nic.template flush<mori::cco::CCO_TEAM_WORLD>(p.peer, mori::cco::ccoCoopWarp{});
    }
  }
  Trace(a, p, ch, kDone, n, n, 0);
  return true;
}

template <bool kChecksum, bool kSdma, bool kGda>
__device__ inline void RunBlock(const KernelArgs& a, const PairDesc* pairs, const SegDesc* segs) {
  const int ch = static_cast<int>(blockIdx.x % static_cast<uint32_t>(a.lay.channels));
  const PairDesc& d = pairs[blockIdx.x / static_cast<uint32_t>(a.lay.channels)];
  // The counters are read and written at device scope: the previous call may have run on
  // another stream, its blocks on other XCDs.
  uint64_t* seq = a.seq + SeqIndex(d.role, d.peer, ch, a.lay.worldSize);
  const uint64_t seq0 = __hip_atomic_load(seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  const PairView p{d.peer,  d.peerLsa,    d.role,   d.segBegin, d.segEnd,
                   d.bytes, d.chunkBytes, d.chunks, seq0,       d.gda};
  const bool done = p.role == kRoleSend ? Send<kChecksum, kSdma, kGda>(a, p, segs, ch)
                                        : Recv<kChecksum, kSdma, kGda>(a, p, segs, ch);
  // The next call's block on this (role, peer, channel) starts where this one ended. Every
  // thread read the counter above, before the first chunk's barrier. A block that stopped
  // leaves it: a failure is fail-stop for the communicator.
  if (done && threadIdx.x == 0) {
    __hip_atomic_store(seq, p.seq0 + ChannelChunks(p.chunks, a.lay.channels, ch), __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
  }
  // Through with the call (its tables, counters and queues), stopped or not: counted, for a
  // later call on another stream to wait for (Communicator::OrderAfterPrevious). Every
  // wave's stores have completed, and the count releases them at device scope.
  WaitStoresComplete();
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(a.done, uint64_t{1}, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
}

}  // namespace detail

// One block per (pair, channel); every block must be resident, since blocks wait
// on peers' blocks.
template <bool kChecksum, bool kSdma, bool kGda>
__global__ void __launch_bounds__(kBlockThreads) StagedKernel(KernelArgs a) {
  detail::RunBlock<kChecksum, kSdma, kGda>(a, a.pairs, a.segs);
}

// The same, with the tables in the arguments: PairDesc[] at 0, SegDesc[] at segOffset.
template <bool kChecksum, bool kSdma, bool kGda>
__global__ void __launch_bounds__(kBlockThreads) StagedInlineKernel(KernelArgs a, InlineTable t) {
  detail::RunBlock<kChecksum, kSdma, kGda>(a, reinterpret_cast<const PairDesc*>(t.bytes),
                                           reinterpret_cast<const SegDesc*>(t.bytes + a.segOffset));
}

}  // namespace mori::m2n::executor
