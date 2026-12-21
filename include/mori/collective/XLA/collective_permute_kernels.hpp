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
// collective_permute_kernels.hpp
//
// SDMA-based "push" collective-permute for at most one destination. PE myPe copies
// sendBuf into peer dstPe's recvBuf (self-copy when dstPe == myPe; dstPe < 0 means
// no outgoing) and waits for srcPe's copy to land in our recvBuf (srcPe < 0 means
// no incoming). The push kernel moves a tuple of up to CopyTuple::Size such
// buffers in one launch.
//
// Compute-free: one block issues the SDMA tuple copy directly (SubmitPackedCopies
// from collectives_common.hpp). sendBuf and recvBuf must be symmetric-heap pointers
// so the address-based SDMA put can translate local->peer (offset from
// heapBaseAddr).
// ===========================================================================
#pragma once

#include <cstdint>
#include "mori/collective/XLA/collectives_common.hpp"

namespace mori {
namespace ccl {

// Single-block, compute-free collective-permute (one destination) of a tuple of
// up to CopyTuple::Size buffers.
//   tuple    : entry i sends tuple.p[i].bytes from tuple.p[i].send into the
//              destination's tuple.p[i].recv (raw symmetric-heap pointers)
//   dstPe    : peer that receives our sendBuf (may be myPe), or -1 if nobody does
//   srcPe    : peer that sends into our recvBuf, or -1 if nobody does
//
//   permuteCtr : symmetric-heap uint64[kPermuteFlagSlots][kCCLMaxPeers]
//              handshake flags, zeroed once, never reset. Slot [idx][p] of my
//              copy is written only by PE p (permSlot(idx, p)); the push
//              kernel uses the kReadyFlag and kArrivedFlag rows.
//   permuteNum      : local uint64[2*kCCLMaxPeers], zeroed once, thread 0 only.
//              permuteNum[p] counts my permutes sending to p, permuteNum[kCCLMaxPeers+p]
//              my permutes receiving from p.
//
// Phase 0: pairwise handshake, no global barrier -- only the PEs of a send/recv
// pair synchronize, so PEs that do not launch this kernel are never waited on.
// Each side counts the permutes it shares with its partner: whenever I send to
// dstPe, dstPe receives from me, so my k-th send pairs with its k-th receive.
// The receiver posts its count k into its source's kReadyFlag[myPe]; the
// sender's SDMA queue polls (POLL_REGMEM) until its destination's slot equals its
// own count k before copying, so the GPU never waits. The slot only grows, so
// nothing is consumed or cleared.
// Phase 1: SDMA pushes every tuple entry into dstPe's recv buffers (self
// included when dstPe == myPe) on one in-order queue; the last copy is trailed
// by an atomic swap storing my send count k into my kArrivedFlag slot of the
// receiver's permuteCtr (earlier copies carry no signal). The whole
// tuple counts as ONE permute in the handshake, so both sides must launch the
// same tuple.
// Phase 2: if srcPe >= 0, thread 0 waits until srcPe's slot reaches my receive
// count k, then an acquire fence makes the peer SDMA write visible. If I send to
// a peer, thread 0 then polls my slot in its copy until it reaches my send count,
// so sendBuf is reusable on return. The slots only grow, so nothing is reset.
//
// A self-permute (dstPe == srcPe == myPe) counts in permuteNum[myPe] and
// permuteNum[kCCLMaxPeers+myPe] too, so the self send and self receive stay paired;
// the pull kernel never counts self-permutes, so mixing push and pull keeps them
// in step.
//
// With dstPe == -1 no peer is active, so Phase 1 issues no packets.
//
// Flags = kSync runs every phase in one launch. Async splits them: a
// kAsyncStart launch runs Phases 0-1 and exits with the SDMA copy in flight; a
// later kAsyncDone launch with the same npes/dstPe/srcPe (tuple unused) reads
// back the counts the start took and runs Phase 2. In between no other permute
// may run between the same PE pairs: that keeps the equality poll on kReadyFlag
// valid. The send buffers must stay untouched and the recv buffers unread until
// the done launch completes.
//
// Launch <<<1, 64>>> with npes <= 8 (SDMA fast path).
template <int Flags>
__global__ void CollectivePermutePushKernel(int npes, int dstPe, int srcPe,
                                            CopyTuple tuple,
                                            cco::ccoDevComm devComm,
                                            cco::ccoWindow_t heapWin,
                                            uint64_t* __restrict__ permuteCtr,
                                            uint64_t* __restrict__ permuteNum) {
  const int myLsa = heapWin->lsaRank;
  const uint32_t stride4G = heapWin->stride4G;
  __shared__ uint64_t sendK, recvK;

  // Flat offset of flag `idx`'s slot for peer `peer` in the permuteCtr buffer.
  auto permSlot = [=](PermuteFlagIdx idx, int pe) -> uint64_t* { 
    return permuteCtr + idx * kCCLMaxPeers + pe; 
  };

  // dstPe reaching count k proves it has entered this launch, so by its stream
  // order its previous kernel (of any collective) is done with recvBuf. Without
  // it, my copy could overwrite recvBuf before dstPe consumed it. The GPU does
  // not wait for it: my queue to dstPe polls the slot (POLL_REGMEM) ahead of the
  // copy. A self-send needs no handshake: stream order covers it.
  //
  // No fences: the post only says "I have entered", and everything before it in
  // my stream is ordered by the kernel boundary. The equality poll cannot miss:
  // dstPe posts k+1 for me only after my k-th copy lands, which needs the poll
  // to pass first.
  if (threadIdx.x == 0) {
    if constexpr (Flags & kAsyncStart) {
      if (srcPe >= 0) {
        const uint64_t k = ++permuteNum[kCCLMaxPeers + srcPe];
        recvK = k;
        if (srcPe != myLsa) {
          auto *addr = PeerPtr(permSlot(kReadyFlag, myLsa), srcPe, myLsa, stride4G);
          AtomicStore<ESystemScope>(addr, k);
        }
      }
      if (dstPe >= 0) sendK = ++permuteNum[dstPe];
    } else {
      // kAsyncDone alone: the start already counted this permute, so just read it.
      if (srcPe >= 0) recvK = permuteNum[kCCLMaxPeers + srcPe];
      if (dstPe >= 0) sendK = permuteNum[dstPe];
    }
  }
  __syncthreads();

  // A recv buffer's byte offset within the heap window is identical on every
  // rank (symmetric layout), so my local pointer maps to peer p's copy by the
  // flat-VA rank delta (pe - lsaRank)*stride4G<<32 -- the same inline LSA
  // addressing the reduce-scatter/all-reduce push kernels use. winBase cancels
  // out, so this needs no ccoGetLocalPtr/ccoGetLsaPeerPtr round trip.
  if constexpr (Flags & kAsyncStart) {
    // Push the tuple to dstPe, executed by lanes 0..3 (lane 0 is the queue's only
    // producer). One SDMA reservation + doorbell covers [POLL gate] + every entry
    // of the tuple (entry i: tuple.p[i].bytes from tuple.p[i].send into dstPe's
    // copy of tuple.p[i].recv), packed two copies per slot; the queue is in-order,
    // so one atomic swap of sendK into dstPe's kArrivedFlag[myLsa] trailing the
    // last copy signals the whole tuple. The gate (kReadyFlag) holds the copies
    // back until dstPe has entered this launch; a self-send needs none.
    const int sub = static_cast<int>(threadIdx.x);
    if (dstPe >= 0 && sub < 4) {
      uint64_t* sig = PeerPtr(permSlot(kArrivedFlag, myLsa), dstPe, myLsa, stride4G);
      const uint32_t* gate =
          dstPe != myLsa ? reinterpret_cast<const uint32_t*>(permSlot(kReadyFlag, dstPe)) : nullptr;
      uint32_t nPkts = 0;
      for (int i = 0; i < tuple.n; i++) {
        nPkts += NumCopyPackets(tuple.p[i].bytes);
      }
      SubmitPackedCopies(devComm.sdma, dstPe, sub, nPkts, sig, sendK, gate,
                         static_cast<uint32_t>(sendK), [&](SdmaCopyPacker& packer) {
        for (int i = 0; i < tuple.n; i++) {
          const auto& entry = tuple.p[i];
          auto* dst = PeerPtr(static_cast<uint8_t*>(entry.recv), dstPe, myLsa, stride4G);
          packer.copy(sub, static_cast<const uint8_t*>(entry.send), dst, entry.bytes);
        }
      });
    }
  }
  if constexpr ((Flags & kAsyncDone) == 0) return;

  if (srcPe >= 0) {
    if (threadIdx.x == 0) {
      const uint64_t* addr = permSlot(kArrivedFlag, srcPe);
      while (AtomicLoad<ESystemScope>(addr) < recvK) {
        __builtin_amdgcn_s_sleep(1);
      }
    }
    __syncthreads();
    // System-scope ACQUIRE: recvBuf was written by srcPe's SDMA over XGMI.
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }

  // Sender-side completion, also when nothing is received: my swap into dstPe's
  // kArrivedFlag[myLsa] trails the copy, so seeing sendK there means the engine
  // is done reading sendBuf. A self-send is covered by the receive wait above.
  if (dstPe >= 0 && dstPe != myLsa && threadIdx.x == 0) {
    const uint64_t* addr = PeerPtr(permSlot(kArrivedFlag, myLsa), dstPe, myLsa, stride4G);
    while (AtomicLoad<ESystemScope>(addr) < sendK) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
}

// Grid-strided copy of nSeg segments of `bytes` each, segment j going from
// srcOf(j) to dstOf(j). Peer-outer / grid-strided-inner: each segment's base is
// hoisted and every address is base + idx*16 (shift-add, no per-element divide),
// so the NumVecs independent b128 loads issue back-to-back for maximum memory-level
// parallelism across the long XGMI read latency (mirrors PullReduceShard). Loads
// are system scope (sources are peers' buffers); stores use StoreScope.
template <int NumVecs, StreamScope StoreScope = ESystemScope>
__device__ __forceinline__ void PullCopySegments(
                  const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, size_t bytes) {
  using Vec = core::VecTypeT<VecBytes>;
  const size_t n = bytes / VecBytes;  // whole 16B units per segment
  const size_t gstride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    size_t u = gtid;
    for (; u + (NumVecs - 1) * gstride < n; u += NumVecs * gstride) {
      Vec v[NumVecs];
#pragma unroll
      for (int m = 0; m < NumVecs; m++) {
        v[m] = StreamLoad<ESystemScope>(src + (u + m * gstride) * VecBytes);
      }
#pragma unroll
      for (int m = 0; m < NumVecs; m++) {
        StreamStore<StoreScope>(dst + (u + m * gstride) * VecBytes, v[m]);
      }
    }
    for (; u < n; u += gstride) {
      StreamStore<StoreScope>(
          dst + u * VecBytes, StreamLoad<ESystemScope>(src + u * VecBytes));
    }
    // Byte tail for the final < 16B (only non-empty when bytes % 16 != 0).
    for (size_t i = n * VecBytes + gtid; i < bytes; i += gstride) {
      StreamStore<StoreScope, 1>(dst + i, StreamLoad<ESystemScope, 1>(src + i));
    }
}

// Multi-block, SDMA-free collective-permute (one destination): every PE reads
// srcPe's sendBuf straight over XGMI into its own recvBuf. Same arguments as
// CollectivePermutePushKernel, for a single buffer. It shares the same permuteCtr buffer and uses
// three of its rows (slot [idx][p] written only by PE p):
//   kReadyFlag     : posted into srcPe's row as the "receiver has entered" token.
//   kSendReadyFlag : the number of permutes in which p has entered to send to me.
//   kReadDoneFlag  : the number of permutes in which p has finished reading my
//                    sendBuf.
//   groupCtr : plain device buffer, [kArrivalIdx] elects the last block.
//
// Pull reverses the push dependencies: the receiver may read only once the
// sender has entered (its producers of sendBuf have retired), and the sender may
// complete only once the receiver is done reading sendBuf. Both sides number
// their shared permutes with the same permuteNum[] as the push kernel (k-th send to p
// pairs with p's k-th receive from me), so push and pull launches can be mixed:
//   * entry, block 0: post k into dstPe's kSendReadyFlag[me]; also post k into
//     srcPe's kReadyFlag[me], the push kernel's "receiver has entered" token.
//   * every block of a receiver waits for kSendReadyFlag[srcPe] >= k, then copies.
//   * exit, last block: post k into srcPe's kReadDoneFlag[me], then, if sending,
//     wait for kReadDoneFlag[dstPe] >= k; finally bump permuteNum.
// Every block reads permuteNum at entry and only the last block, after every block has
// counted in, writes it, so no block of this launch can see the new value. Every
// PE posts before it waits, so rings and 2-cycles cannot deadlock (the grid is
// co-resident). dstPe == srcPe == myPe is a plain local copy without handshake.
template <int NumVecs>
__global__ void __launch_bounds__(256, 1)
CollectivePermutePullKernel(int npes, int dstPe, int srcPe, cco::ccoWindow_t heapWin,
                            const void* __restrict__ sendBuf, void* __restrict__ recvBuf,
                            size_t numBytes, uint64_t* __restrict__ permuteCtr,
                            uint64_t* __restrict__ permuteNum, uint32_t* __restrict__ groupCtr) {
  const int me = heapWin->lsaRank;
  const uint32_t stride4G = heapWin->stride4G;
  const bool sends = dstPe >= 0 && dstPe != me;
  const bool recvs = srcPe >= 0 && srcPe != me;
  const uint64_t kSend = sends ? AtomicLoad<EAgentScope>(&permuteNum[dstPe]) + 1 : 0;
  const uint64_t kRecv = recvs ? AtomicLoad<EAgentScope>(&permuteNum[kCCLMaxPeers + srcPe]) + 1 : 0;

  // Flat offset of flag `idx`'s slot for peer `peer` in the permuteCtr buffer.
  auto permSlot = [=](PermuteFlagIdx idx, int pe) -> uint64_t* { 
    return permuteCtr + idx * kCCLMaxPeers + pe; 
  };

  if (threadIdx.x == 0) {
    if (blockIdx.x == 0) {
      // Orders the stores of sendBuf's producers ahead of the post.
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
      if (sends)
        AtomicStore<ESystemScope>(
            PeerPtr(permSlot(kSendReadyFlag, me), dstPe, me, stride4G), kSend);
      if (recvs)
        AtomicStore<ESystemScope>(
            PeerPtr(permSlot(kReadyFlag, me), srcPe, me, stride4G), kRecv);
    }
    if (recvs) {
      while (AtomicLoad<ESystemScope>(permSlot(kSendReadyFlag, srcPe)) < kRecv) {
        __builtin_amdgcn_s_sleep(1);
      }
    }
  }
  __syncthreads();
  if (recvs) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");

  if (srcPe >= 0) {
    const auto* src = PeerPtr(static_cast<const uint8_t*>(sendBuf), srcPe, me, stride4G);
    auto* dst = static_cast<uint8_t*>(recvBuf);
    if (src != dst) {
      PullCopySegments<NumVecs>(src, dst, numBytes);
    }
  }

  // A block counts in only once all its waves are done reading sendBuf.
  __syncthreads();
  if (threadIdx.x < warpSize && LastBlockOut(groupCtr) && threadIdx.x == 0) {
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "");
    if (recvs)
      AtomicStore<ESystemScope>(
          PeerPtr(permSlot(kReadDoneFlag, me), srcPe, me, stride4G), kRecv);
    if (sends) {
      while (AtomicLoad<ESystemScope>(permSlot(kReadDoneFlag, dstPe)) < kSend) {
        __builtin_amdgcn_s_sleep(1);
      }
      permuteNum[dstPe] = kSend;
    }
    if (recvs) permuteNum[kCCLMaxPeers + srcPe] = kRecv;
  }
}
} // namespace ccl
} // namespace mori
