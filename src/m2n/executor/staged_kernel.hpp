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

// The staged direct copy over LSA (same-node peers through xGMI), one block per
// (pair, channel). Per chunk, the protocol #1153's substrate test validated:
//   sender    waits until credit[dst][ch][slot] reaches the slot's round, packs
//             the chunk from its source tiles straight into the receiver's slot,
//             writes the header (tag = seq + 1, length), drains its stores,
//             releases at system scope and adds 1 to the receiver's ready counter;
//   receiver  waits until ready[src][ch][slot] reaches round + 1, acquires at
//             system scope, checks the header before touching its tiles, unpacks
//             into the destination tiles, then adds 1 to the sender's credit.
// Counters are monotonic since attach. Every wait is bounded and raises the
// rank's abort flag; the first failure lands in DeviceStatus.
#pragma once

#include <hip/hip_runtime.h>

#include "mori/cco/cco.hpp"
#include "src/m2n/executor/copy.hpp"
#include "src/m2n/executor/device_types.hpp"

namespace mori::m2n::executor {

inline constexpr int kBlockThreads = 512;

struct KernelArgs {
  mori::cco::ccoWindow_t win;
  char* local;  // this rank's window
  int rank;
  WindowLayout lay;
  const PairDesc* pairs;
  const SegDesc* segs;
  uint64_t timeoutTicks;  // wall_clock64 ticks
  int* abortFlag;
  DeviceStatus* status;
};

namespace detail {

// Waits until this wave's stores have completed, as CCO's waitStoresComplete
// does: gfx12 has no s_waitcnt and waits on its store counter instead.
__device__ inline void WaitStoresComplete() {
#if defined(__GFX12__)
  __asm__ volatile("s_wait_storecnt 0x0" ::: "memory");
#else
  __builtin_amdgcn_s_waitcnt(0);
#endif
}

__device__ inline void Fail(const KernelArgs& a, int32_t error, const PairDesc& p, int ch,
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

// Polls a monotonic counter until it reaches `target`. False when the wait
// expires (recorded as the rank's failure) or another block raised the abort flag.
__device__ inline bool WaitAtLeast(const uint64_t* counter, uint64_t target, const KernelArgs& a,
                                   const PairDesc& p, int ch, uint64_t seq) {
  const uint64_t t0 = wall_clock64();
  while (true) {
    const uint64_t v = __hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (v >= target) return true;
    if (__hip_atomic_load(a.abortFlag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return false;
    if (wall_clock64() - t0 > a.timeoutTicks) {
      Fail(a, kDevTimeout, p, ch, seq, v);
      return false;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}

__device__ inline void Send(const KernelArgs& a, const PairDesc& p, int ch) {
  __shared__ int sStop;
  const WindowLayout& L = a.lay;
  const uint64_t n = ChannelChunks(p.chunks, L.channels, ch);
  for (uint64_t i = 0; i < n; ++i) {
    const uint64_t j = static_cast<uint64_t>(ch) + i * static_cast<uint64_t>(L.channels);
    const uint64_t seq = p.seqBase[ch] + i;
    const int slot = static_cast<int>(seq % static_cast<uint64_t>(L.slots));
    const uint64_t round = seq / static_cast<uint64_t>(L.slots);
    if (threadIdx.x == 0) {
      const uint64_t* credit =
          reinterpret_cast<const uint64_t*>(a.local + L.CreditOffset(p.peer, ch, slot));
      sStop = !WaitAtLeast(credit, round, a, p, ch, seq);
    }
    __syncthreads();
    if (sStop) return;
    const uint64_t lo = j * L.chunkBytes;
    const uint64_t hi = lo + L.chunkBytes < p.bytes ? lo + L.chunkBytes : p.bytes;
    char* slotPtr = static_cast<char*>(
        mori::cco::ccoGetLsaPeerPtr(a.win, p.peerLsa, L.SlotOffset(a.rank, ch, slot)));
    CopyStreamRange(a.segs, p.segBegin, p.segEnd, lo, hi, lo, slotPtr + kSlotHeaderBytes,
                    /*pack=*/true, threadIdx.x, blockDim.x);
    if (threadIdx.x == 0) {
      uint64_t* header = reinterpret_cast<uint64_t*>(slotPtr);
      header[0] = seq + 1;
      header[1] = hi - lo;
    }
    // Every wave's stores must have completed before the release below.
    WaitStoresComplete();
    __syncthreads();
    if (threadIdx.x == 0) {
      __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      uint64_t* ready = static_cast<uint64_t*>(
          mori::cco::ccoGetLsaPeerPtr(a.win, p.peerLsa, L.ReadyOffset(a.rank, ch, slot)));
      __hip_atomic_fetch_add(ready, uint64_t{1}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
}

__device__ inline void Recv(const KernelArgs& a, const PairDesc& p, int ch) {
  __shared__ int sStop;
  __shared__ int sBad;
  const WindowLayout& L = a.lay;
  const uint64_t n = ChannelChunks(p.chunks, L.channels, ch);
  for (uint64_t i = 0; i < n; ++i) {
    const uint64_t j = static_cast<uint64_t>(ch) + i * static_cast<uint64_t>(L.channels);
    const uint64_t seq = p.seqBase[ch] + i;
    const int slot = static_cast<int>(seq % static_cast<uint64_t>(L.slots));
    const uint64_t round = seq / static_cast<uint64_t>(L.slots);
    const uint64_t lo = j * L.chunkBytes;
    const uint64_t hi = lo + L.chunkBytes < p.bytes ? lo + L.chunkBytes : p.bytes;
    char* slotPtr = a.local + L.SlotOffset(p.peer, ch, slot);
    if (threadIdx.x == 0) {
      const uint64_t* ready =
          reinterpret_cast<const uint64_t*>(a.local + L.ReadyOffset(p.peer, ch, slot));
      sStop = !WaitAtLeast(ready, round + 1, a, p, ch, seq);
      sBad = 0;
      if (!sStop) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        // The header gates the tiles: a stale or short chunk never reaches them.
        const uint64_t* header = reinterpret_cast<const uint64_t*>(slotPtr);
        const uint64_t tag = __hip_atomic_load(header, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t len =
            __hip_atomic_load(header + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (tag != seq + 1 || len != hi - lo) {
          sBad = 1;
          Fail(a, kDevBadHeader, p, ch, seq, tag);
        }
      }
    }
    __syncthreads();
    if (sStop || sBad) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    CopyStreamRange(a.segs, p.segBegin, p.segEnd, lo, hi, lo, slotPtr + kSlotHeaderBytes,
                    /*pack=*/false, threadIdx.x, blockDim.x);
    // Every read of the slot is done once the block passes here (the stores need
    // the loaded values); then the sender may reuse the slot.
    __syncthreads();
    if (threadIdx.x == 0) {
      uint64_t* credit = static_cast<uint64_t*>(
          mori::cco::ccoGetLsaPeerPtr(a.win, p.peerLsa, L.CreditOffset(a.rank, ch, slot)));
      __hip_atomic_fetch_add(credit, uint64_t{1}, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
}

}  // namespace detail

// One block per (pair, channel); every block must be resident, since blocks wait
// on peers' blocks.
__global__ void __launch_bounds__(kBlockThreads) StagedLsaKernel(KernelArgs a) {
  const int ch = static_cast<int>(blockIdx.x % static_cast<uint32_t>(a.lay.channels));
  const PairDesc p = a.pairs[blockIdx.x / static_cast<uint32_t>(a.lay.channels)];
  if (p.role == kRoleSend) {
    detail::Send(a, p, ch);
  } else {
    detail::Recv(a, p, ch);
  }
}

}  // namespace mori::m2n::executor
