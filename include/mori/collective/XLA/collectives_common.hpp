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

#include <cstdint>
#include <type_traits>

#if defined(__HIPCC__) || defined(__HIP__)
#include "mori/cco/cco.hpp"
#endif  // __HIPCC__ || __HIP__

#include "mori/core/transport/sdma/sdma_pkt_struct.h"

// ---------------------------------------------------------------------------
// Shared building blocks for collective kernels: cache-bypassing vector
// load/store (StreamLoad/StreamStore), a 128-bit SDMA ring-store helper, and the
// warp-cooperative fused copy+signal SDMA put used by the push collectives.
// ---------------------------------------------------------------------------
namespace mori {
namespace ccl {

// Push-kernel phase timing (debug, see push_timing.hpp). 
#define MORI_PUSH_TIMING 0
#if MORI_PUSH_TIMING
#define MORI_PT(...) __VA_ARGS__
#define MORI_PT_IF(...) if (threadIdx.x == 0) { __VA_ARGS__ }
#define MORI_PT_ARGS(...) , __VA_ARGS__
#else
#define MORI_PT(...)
#define MORI_PT_IF(...)
#define MORI_PT_ARGS(...)
#endif


// Ring slots: 64B for [NOP][COPY_LINEAR][ATOMIC SWAP64] and for two copies,
// 32B for a POLL_REGMEM or a lone ATOMIC SWAP64. Slots are only 32B-aligned
// in the ring, so a 64B slot may wrap between its two 32B halves.
static constexpr size_t kSDMACopySignalPkt = 64;
static constexpr size_t kSDMAPollPkt = 32;
static constexpr size_t kSDMASignalPkt = 32;
static constexpr size_t kSDMASlotAlign = 32;
static constexpr int kSDMAPollInterval = 4;
static_assert(sizeof(uint32_t) + sizeof(SDMA_PKT_COPY_LINEAR) + sizeof(SDMA_PKT_ATOMIC) ==
                      kSDMACopySignalPkt,
              "Packet size mismatch: copy+atomic must be 64B");
static_assert(sizeof(SDMA_PKT_ATOMIC) == kSDMASignalPkt, "ATOMIC must fill a 32B slot");
static_assert(sizeof(SDMA_PKT_POLL_REGMEM) + 2 * sizeof(uint32_t) == kSDMAPollPkt,
              "POLL_REGMEM plus two NOP dwords must fill a 32B slot");
// COPY_LINEAR count is 30 bits (bytes - 1), so one packet moves at most 1 GiB.
static constexpr size_t kSdmaMaxCopyBytes = size_t{1} << 30;
// Bounds a peer's packets ([POLL] + updates) well inside the 256KB ring.
static constexpr int kRaggedMaxUpdates = 1024;

#if defined(__HIPCC__) || defined(__HIP__)
static_assert(cco::CCO_SDMA_QUEUE_SIZE % kSDMASlotAlign == 0,
              "SDMA ring must be a multiple of the 32B slot alignment");
static_assert((kRaggedMaxUpdates + 1) * kSDMACopySignalPkt < cco::CCO_SDMA_QUEUE_SIZE,
              "Ragged all-to-all updates must fit into the SDMA ring");
#endif

static constexpr int kCCLMaxPeers = 16, 
                     kPushMaxSlices = 8;

// SDMA ATOMIC `operation` takes TC atomic opcodes (SDMA_ATOMIC_ADD64 = 47 is
// TC_OP_ATOMIC_ADD_RTN_64); this is TC_OP_ATOMIC_SWAP_RTN_64. A swap stores the
// generation like a FENCE would, but a FENCE costs the engine ~2-4us more.
// TC_OP_WRITE (0x20) is no substitute: it stores only the low dword.
static constexpr uint32_t kSdmaAtomicSwap64 = 0x27;

// Phases a push-collective launch runs: kAsyncStart issues the SDMA copies and
// returns, kAsyncDone waits for them and advances the generation; kSync is both.
enum PhaseFlags : int {
  kAsyncStart = 1,
  kAsyncDone = 2,
  kSync = kAsyncStart | kAsyncDone,
};

// Completion slots: a symmetric-heap uint64 arrived[kCCLMaxPeers][kArrivedStride]
// per communicator range (see kCommCtlWords; zeroed once, never reset). Row p of
// my copy is written only by PE p's SDMA: each
// copy is trailed by an atomic swap storing the sender's generation into its slot, and
// the receiver waits until the slot reaches the generation it expects. Slots only
// grow, so nothing is ever cleared. 64 bits because a slot a launch does not use
// (e.g. slice 3 under logS < 2) falls arbitrarily far behind the generation; a
// 32-bit wrap-safe compare would misread it as reached after 2^31 launches.
//   [0, kPushMaxSlices) : scatter slice s (all push collectives, launch gen)
//   kBcastArrived + b     : all-reduce broadcast b (launch gen)
enum ArrivedIdx {
  kBcastArrived = kPushMaxSlices,
  kArrivedStride = 16,
};
static_assert(kBcastArrived + 2 <= kArrivedStride, "arrived row too small");

// Per-communicator control slot: uint64 barrierCtr[kCCLMaxPeers] (gen-barrier
// flags, see GenBarrier) followed by arrived[kCCLMaxPeers][kArrivedStride]. Both
// count launches of one communicator, so communicators with different members
// must not share them. The facade carves one slot per contiguous PE range
// (peBase, nPes) at index peBase * kCCLMaxPeers + nPes - 1: a fixed layout, so
// every rank finds the same slot without a collective allocation. Communicators
// over the same range share a slot, so their members must issue them in the
// same order.
static constexpr size_t kCommCtlWords = kCCLMaxPeers + kCCLMaxPeers * kArrivedStride,
                        kCommCtlSlots = kCCLMaxPeers * kCCLMaxPeers,
                        kCommCtlBytes = kCommCtlSlots * kCommCtlWords * sizeof(uint64_t);

// groupCtr layout (local uint32 buffer, 8B-aligned base): [0, 2) all-reduce's
// two broadcast release counters, read together as one uint64; then the
// grid-wide last-block arrival counter (reduce-scatter's gen bump and the pull
// kernels' exit barrier elect the tail block through it); then all-reduce's
// per-launch b=1 release target (elects the tail owner).
enum GroupCtrIdx {
  kBcastFlagIdx = 0,
  kArrivalIdx = kBcastFlagIdx + 2,
  kBcastTargetIdx = kArrivalIdx + 1,
  kGroupCtrTotal = kBcastTargetIdx + 1,
};
static_assert(kBcastFlagIdx % 2 == 0, "broadcast flags are read as one uint64");

// Collective-permute pairwise handshake flags, consolidated into one
// symmetric-heap uint64[kPermuteFlagSlots][kCCLMaxPeers] buffer (permuteCtr;
// zeroed once, never reset). Slot [idx][p] of my copy is written only by PE p,
// addressed by the permSlot(idx, p) helper in the permute kernels. Every row
// counts the permutes shared by a PE pair (global PEs), which is the same on
// both sides whatever communicator issued them, so one buffer serves all
// communicators.
enum PermuteFlagIdx {
  kReadyFlag = 0, // receiver's "I have entered to receive from you" token. 
                  // Written into the sender's row, polled by the sender.
  kSendReadyFlag, // pull-only sender's "I have entered to send to you" token.
  kReadDoneFlag,  // pull-only receiver's "I am done reading your sendBuf" token.
  kArrivedFlag,   // push-only completion: the sender's SDMA swap stores its send
                  // count after the copy lands; polled by the receiver.
  kPermuteFlagSlots,
};

// Buffers of one tupled push launch, entry i copying bytes[i] from send[i] into
// recv[i] (collective-permute: the destination's recv[i]; all-gather: every
// peer's recv[i] + myPe*bytes[i]). Passed BY VALUE as a kernel argument, like
// AddressPairs.
struct CopyTuple {
  static constexpr int Size = 8;
  struct {
    const void* send;
    void* recv;
    size_t bytes;
  } p[Size];
  int n;
};

// Entries of one batched push reduce-scatter launch (see
// ReduceScatterBatchPushKernel). Entry e reduces input[npes*elems] into
// output[elems], elems in the kernel's compute-type units; its npes-1 staging
// slots start stagingOfs bytes into the staging buffer. Entry e signals scatter
// slot e of the arrived row, so a batch holds at most kPushMaxSlices entries.
// Passed BY VALUE as a kernel argument.
struct RsBatch {
  static constexpr int Size = 8;
  struct {
    const void* input;
    void* output;
    size_t elems;
    size_t stagingOfs;
  } p[Size];
  int n;
};
static_assert(RsBatch::Size <= kPushMaxSlices, "batch entry e signals scatter slot e");

// All endpoints of one all-to-all launch, passed BY VALUE as a kernel argument
// so every queued or graph-captured launch keeps its own pointers (a shared
// host table would be read at run/replay time, after later calls rewrote it).
struct AddressPairs {
  struct {
    const void* source;
    void* dest;
  } p[kCCLMaxPeers];
};

#if defined(__HIPCC__) || defined(__HIP__)

#define USE_NONTEMPORAL_LOAD 0

// Streaming (cache-bypassing) 16-byte load/store.
#if (defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1250__))
#if __has_builtin(__builtin_amdgcn_global_load_b128) && \
    __has_builtin(__builtin_amdgcn_global_store_b128)
#elif defined(__HIP_DEVICE_COMPILE__)
#error "Global b128 load/store not supported on this architecture"
#endif
#endif

constexpr uint32_t VecBytes = 16;

template <int TVecBytes>
using TVecType = std::conditional_t<
    TVecBytes == 1, uint8_t,
        std::conditional_t<TVecBytes == 2, uint16_t,
        std::conditional_t<TVecBytes == 4, uint32_t,
        std::conditional_t<TVecBytes == 8, uint64_t,
        std::conditional_t<TVecBytes == 16, cco::ccoUint4, void>>>>>;

enum StreamScope {
  ESystemScope = 0,
  EAgentScope = 1,
};

template <StreamScope Scope, class T>
__device__ __forceinline__ T AtomicLoad(const T* p) {
  return __hip_atomic_load(cco::impl::global(p), __ATOMIC_RELAXED,
              Scope == ESystemScope ? __HIP_MEMORY_SCOPE_SYSTEM
                                    : __HIP_MEMORY_SCOPE_AGENT);
}

template <StreamScope Scope, class T>
__device__ __forceinline__ void AtomicStore(T* p, T v) {
  __hip_atomic_store(cco::impl::global(p), v, __ATOMIC_RELAXED,
              Scope == ESystemScope ? __HIP_MEMORY_SCOPE_SYSTEM
                                    : __HIP_MEMORY_SCOPE_AGENT);
}

template <StreamScope Scope, class T>
__device__ __forceinline__ T AtomicAdd(T* p, T v) {
  return __hip_atomic_fetch_add(cco::impl::global(p), v, __ATOMIC_RELAXED,
              Scope == ESystemScope ? __HIP_MEMORY_SCOPE_SYSTEM
                                    : __HIP_MEMORY_SCOPE_AGENT);
}


template <StreamScope Scope, int Bytes = VecBytes>
__device__ __forceinline__ TVecType<Bytes> StreamLoad(const void* p) {
  static_assert(Bytes == 1 || Bytes == 2 || Bytes == 4 || Bytes == 8 || Bytes == 16,
                "StreamLoad supports 1/2/4/8/16 byte accesses");
  // Intrinsic takes a non-const pointer
  auto non_const = const_cast<void*>(p);
  auto ptr = cco::impl::global(static_cast<TVecType<Bytes>*>(non_const)); 
#if USE_NONTEMPORAL_LOAD
  return __builtin_nontemporal_load(ptr);
#else
  using V128 = CCO_GLOBAL_SPACE cco::ccoUint4*;
  if constexpr (Bytes == 16) {
    if constexpr (Scope == ESystemScope) {
      return __builtin_amdgcn_global_load_b128((V128)ptr, "");
    } else {
      return __builtin_amdgcn_global_load_b128((V128)ptr, "agent");
    }
  } else {
    return AtomicLoad<Scope>(ptr);
  }
#endif
}

template <StreamScope Scope, int Bytes = VecBytes>
__device__ __forceinline__ void StreamStore(void* p, TVecType<Bytes> v) {
  static_assert(Bytes == 1 || Bytes == 2 || Bytes == 4 || Bytes == 8 || Bytes == 16,
                "StreamStore supports 1/2/4/8/16 byte accesses");
  auto ptr = cco::impl::global(static_cast<TVecType<Bytes>*>(p));
#if USE_NONTEMPORAL_LOAD
  __builtin_nontemporal_store(v, ptr);
#else
  using V128 = CCO_GLOBAL_SPACE cco::ccoUint4*;
  if constexpr (Bytes == 16) {
    if constexpr (Scope == ESystemScope) {
      __builtin_amdgcn_global_store_b128((V128)ptr, v, "");
    } else {
      __builtin_amdgcn_global_store_b128((V128)ptr, v, "agent");
    }
  } else {
    AtomicStore<Scope>(ptr, v);
  }
#endif
}

#define FORCE_SGPR(x) __builtin_amdgcn_readfirstlane((x))

// Peer `peer`'s copy of a local symmetric-heap pointer: the flat-VA rank delta
// (peer - myPe)*stride4G<<32 used by every push and pull kernel.
template <class T>
__device__ __forceinline__ T* PeerPtr(T* p, int peer, int myPe, uint32_t stride4G) {
  const int32_t stride = (peer - myPe) * static_cast<int32_t>(stride4G);
  const uint64_t ofs = static_cast<uint64_t>(stride) << 32;
  return reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(p) + ofs);
}

template <class A, class B>
__device__ __forceinline__ std::pair<A*, B*> PeerPtrs(A* a, B* b, 
                                      int peer, int myPe, uint32_t stride4G) {
  const int32_t stride = (peer - myPe) * static_cast<int32_t>(stride4G);
  const uint64_t ofs = static_cast<uint64_t>(stride) << 32;
  return std::make_pair(reinterpret_cast<A*>(reinterpret_cast<uintptr_t>(a) + ofs),
                        reinterpret_cast<B*>(reinterpret_cast<uintptr_t>(b) + ofs));
}

// Stores lane's b128 of the slot at ring byte position `pos`. Each 16B chunk
// wraps on its own: slots are only 32B-aligned, so a 64B slot may span the
// ring end, but no 16B chunk (nor any single packet) does.
__device__ __forceinline__ void StoreSlotLane(uint32_t* queueBuf, uint64_t pos, int lane,
                                              const cco::ccoUint4& v) {
  const uint64_t at = (pos + lane * 16) % cco::CCO_SDMA_QUEUE_SIZE;
  StreamStore<EAgentScope, 16>(queueBuf + at / sizeof(uint32_t), v);
}

// Fused 64B packet: [NOP][COPY_LINEAR src->dst][ATOMIC SWAP64 *slot = value].
// The atomic is ordered after the copy's writes, so a receiver observing
// `value` may read the copied bytes (after an acquire). `slot` is 8B-aligned.
// Lane k writes dwords [4k, 4k+4): lane 0 NOP + copy header/count/param, lane 1
// the copy addresses, lane 2 atomic header/address/data lo, lane 3 data hi,
// then compare data and loop (0).
__device__ __forceinline__ void WriteFusedPacket(int lane, 
     const void* srcBuf, const void* dstBuf, size_t packetSize, const uint64_t* slot,
     uint64_t value, uint32_t* queueBuf, uint64_t pos) {
  
  uint32_t dw[4];
  // if (lane == 0) {
  //   decltype(SDMA_PKT_COPY_LINEAR::HEADER_UNION) hdr;
  //   hdr.DW_0_DATA = 0;
  //   hdr.op = SDMA_OP_COPY;
  //   hdr.sub_op = SDMA_SUBOP_COPY_LINEAR;
  //   dw[0] = 0;  // leading single-dword NOP (must be 0)
  //   dw[1] = hdr.DW_0_DATA;
  //   dw[2] = static_cast<uint32_t>(packetSize - 1);  // COUNT_UNION.count (reserved bits 0)
  //   dw[3] = 0;                                      // PARAMETER_UNION (unused)
  // } else if (lane == 2) {
  //   decltype(SDMA_PKT_ATOMIC::HEADER_UNION) hdr;
  //   hdr.DW_0_DATA = 0;
  //   hdr.op = SDMA_OP_ATOMIC;
  //   hdr.operation = SDMA_ATOMIC_ADD64;
  //   dw[0] = hdr.DW_0_DATA;
  //   dw[1] = (uint32_t)((uintptr_t)signal);
  //   dw[2] = (uint32_t)((uintptr_t)signal >> 32);
  //   dw[3] = (uint32_t)addValue;
  // } else if (lane == 3) {
  //   dw[0] = (uint32_t)(addValue >> 32);  // dw[1..3] = 0
  if (lane % 2 == 0) {
  // Header depends only on constants; a scalar-replaceable local keeps the
  // bitfield layout authoritative and constant-folds (no address taken).
    decltype(SDMA_PKT_COPY_LINEAR::HEADER_UNION) cp;
    cp.DW_0_DATA = 0;
    cp.op = SDMA_OP_COPY;
    cp.sub_op = SDMA_SUBOP_COPY_LINEAR;
    decltype(SDMA_PKT_ATOMIC::HEADER_UNION) swp;
    swp.DW_0_DATA = 0;
    swp.op = SDMA_OP_ATOMIC;
    swp.operation = kSdmaAtomicSwap64;

    uint32_t flag = lane >> 1;
    dw[0] = swp.DW_0_DATA & -flag;
    dw[1] = flag == 0 ? cp.DW_0_DATA : (uint32_t)((uintptr_t)slot);
    dw[2] = flag == 0 ? static_cast<uint32_t>(packetSize) - 1 : 
                        (uint32_t)((uintptr_t)slot >> 32);
    dw[3] = static_cast<uint32_t>(value) & -flag;
  } else {
    // lane 1 - copy addresses, lane 3 - data hi, zero compare / loop
    uint32_t mask = lane == 1 ? ~0u : 0;
    dw[0] = lane == 1 ? (uint32_t)(uintptr_t)srcBuf : static_cast<uint32_t>(value >> 32);
    dw[1] = (uint32_t)((uintptr_t)srcBuf >> 32) & mask;
    dw[2] = (uint32_t)(uintptr_t)dstBuf & mask;
    dw[3] = (uint32_t)((uintptr_t)dstBuf >> 32) & mask;
  }
  const cco::ccoUint4 v = {dw[0], dw[1], dw[2], dw[3]};
  StoreSlotLane(queueBuf, pos, lane, v);
} 

// The atomic half of WriteFusedPacket alone, as a 32B slot: ATOMIC SWAP64
// *slot = value, for a signal with no copy ahead of it (COPY_LINEAR cannot
// encode 0 bytes). Lane 0 writes header/address/data lo, lane 1 data hi then
// compare data and loop (0); lanes 2 and 3 store nothing.
__device__ __forceinline__ void WriteSignalPacket(int lane, const uint64_t* slot, uint64_t value,
                                                  uint32_t* queueBuf, uint64_t pos) {
  if (lane >= 2) return;
  uint32_t dw[4] = {0, 0, 0, 0};
  if (lane == 0) {
    decltype(SDMA_PKT_ATOMIC::HEADER_UNION) swp;
    swp.DW_0_DATA = 0;
    swp.op = SDMA_OP_ATOMIC;
    swp.operation = kSdmaAtomicSwap64;
    dw[0] = swp.DW_0_DATA;
    dw[1] = (uint32_t)((uintptr_t)slot);
    dw[2] = (uint32_t)((uintptr_t)slot >> 32);
    dw[3] = static_cast<uint32_t>(value);
  } else {
    dw[0] = static_cast<uint32_t>(value >> 32);
  }
  const cco::ccoUint4 v = {dw[0], dw[1], dw[2], dw[3]};
  StoreSlotLane(queueBuf, pos, lane, v);
}

// Two copies in one 64B slot: [NOP][COPY_LINEAR 0][NOP][COPY_LINEAR 1], no
// signal. Lanes 0/1 write copy 0 and lanes 2/3 copy 1, each pair in
// WriteFusedPacket's lane 0/1 layout. Both sizes must be in [1, kSdmaMaxCopyBytes].
__device__ __forceinline__ void WriteTwoCopyPackets(int lane, const void* srcBuf0,
                                                    const void* dstBuf0, size_t packetSize0,
                                                    const void* srcBuf1, const void* dstBuf1,
                                                    size_t packetSize1, uint32_t* queueBuf,
                                                    uint64_t pos) {
  const bool second = lane >= 2;
  const uintptr_t src = reinterpret_cast<uintptr_t>(second ? srcBuf1 : srcBuf0);
  const uintptr_t dst = reinterpret_cast<uintptr_t>(second ? dstBuf1 : dstBuf0);
  uint32_t dw[4];
  if ((lane & 1) == 0) {
    decltype(SDMA_PKT_COPY_LINEAR::HEADER_UNION) cp;
    cp.DW_0_DATA = 0;
    cp.op = SDMA_OP_COPY;
    cp.sub_op = SDMA_SUBOP_COPY_LINEAR;
    dw[0] = 0;  // single-dword NOP
    dw[1] = cp.DW_0_DATA;
    dw[2] = static_cast<uint32_t>(second ? packetSize1 : packetSize0) - 1;
    dw[3] = 0;  // PARAMETER_UNION (unused)
  } else {
    dw[0] = static_cast<uint32_t>(src);
    dw[1] = static_cast<uint32_t>(src >> 32);
    dw[2] = static_cast<uint32_t>(dst);
    dw[3] = static_cast<uint32_t>(dst >> 32);
  }
  const cco::ccoUint4 v = {dw[0], dw[1], dw[2], dw[3]};
  StoreSlotLane(queueBuf, pos, lane, v);
}

// SDMA re-reads the flag every `interval` clocks while parked on a POLL_REGMEM.
// One POLL_REGMEM (6 DW) padded with two single-DW NOPs (zero dwords) to a 32B
// slot. The engine stalls this queue until *flag == value; retry_count 0xfff =
// forever. Lanes 0 and 1 each write one b128; lanes 2 and 3 store nothing.
__device__ __forceinline__ void WritePollPacket(int lane, const uint32_t* flag, uint32_t value,
                                                uint32_t* queueBuf, uint64_t pos) {
  if (lane >= 2) return;
  uint32_t dw[4] = {0, 0, 0, 0};
  if (lane == 0) {
    decltype(SDMA_PKT_POLL_REGMEM::HEADER_UNION) hdr;
    hdr.DW_0_DATA = 0;
    hdr.op = SDMA_OP_POLL_REGMEM;
    hdr.mem_poll = 1;
    hdr.func = 3;  // equal
    dw[0] = hdr.DW_0_DATA;
    dw[1] = (uint32_t)((uintptr_t)flag);
    dw[2] = (uint32_t)((uintptr_t)flag >> 32);
    dw[3] = value;
  } else {
    decltype(SDMA_PKT_POLL_REGMEM::DW5_UNION) d5;
    d5.DW_5_DATA = 0;
    d5.interval = kSDMAPollInterval;
    d5.retry_count = 0xfff;
    dw[0] = 0xffffffffu;  // mask: compare the whole dword
    dw[1] = d5.DW_5_DATA;
  }
  const cco::ccoUint4 v = {dw[0], dw[1], dw[2], dw[3]};
  StoreSlotLane(queueBuf, pos, lane, v);
}

// Broadcast `v` from lane 4k to lanes 4k..4k+3 (DPP quad_perm [0,0,0,0]: a VALU
// modifier, no LDS round trip). Lane 4k must be active.
template <typename T>
__device__ __forceinline__ T BroadcastQuad(T v) {
  static_assert(sizeof(T) % sizeof(uint32_t) == 0, "T must be a multiple of uint32_t");
  union {
    T v;
    int dw[sizeof(T) / sizeof(int)];
  } S = {.v = v};
#pragma unroll
  for (int i = 0; i < sizeof(T) / sizeof(int); i++) {
    S.dw[i] = __builtin_amdgcn_update_dpp(0, S.dw[i], 
            /*quad_perm [0,0,0,0]*/ 0x00, 0xF, 0xF, false);
  }
  return S.v;
}

// Broadcast `v` from lane 0 to the whole wave. Lane 0 must be active.
// ds_bpermute, not v_readlane: the scalar result measured ~1us slower on the
// election paths (LastBlockOut, all-reduce tail).
template <typename T>
__device__ __forceinline__ T BroadcastLane0(T v) {
  static_assert(sizeof(T) % sizeof(uint32_t) == 0, "T must be a multiple of uint32_t");
  union {
    T v;
    int dw[sizeof(T) / sizeof(int)];
  } S = {.v = v};
#pragma unroll
  for (int i = 0; i < sizeof(T) / sizeof(int); i++) {
    S.dw[i] = __builtin_amdgcn_ds_bpermute(0, S.dw[i]);
  }
  return S.v;
}

// SDMA queue handle augmented with collective-specific ring writers. It adds no
// data members (same layout as the base), so a base handle can be used through it
// via a reinterpret_cast -- mirroring anvil::SdmaQueueSingleProducerDeviceHandle.
struct SdmaCollectiveHandle : cco::ccoSdmaQueueDeviceHandle {

  static __device__ __forceinline__ uint64_t WrapIntoRing(uint64_t index) {
    return index % cco::CCO_SDMA_QUEUE_SIZE;
  }

  __device__ __forceinline__ bool CanWriteUpto(uint64_t uptoIndex) {
    const uint64_t qSize = cco::CCO_SDMA_QUEUE_SIZE;
    if ((uptoIndex - cachedHwReadIndex) < qSize) {
      return true;
    }
    // Only read hardware register if the queue is full based on cached index
    cachedHwReadIndex = AtomicLoad<ESystemScope>(rptr);
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    return (uptoIndex - cachedHwReadIndex) < qSize;
  }

  // Sole-producer reservation: no CAS. Valid only when this queue has exactly
  // one producing thread for the lifetime of the reservation (e.g. one leader
  // lane per distinct queue). Claim-then-wait like cco ReserveSlot: fetch_add
  // first, then poll rptr if occupancy exceeds the ring.
  //
  // Reservations are multiples of kSDMASlotAlign and the ring is a multiple
  // of that, so a reservation (or a 64B slot) may span the wrap but no packet
  // straddles it: the writers wrap each 16B chunk separately (StoreSlotLane).
  //
  // cachedHwReadIndex is by-value. The caller snapshots the handle once and
  // reuses it across packets so a refreshed rptr stays in the local copy;
  // write the hint back to `shared` once at the end if it moved. The hint only
  // moves forward to a value rptr actually had, so a later writer is harmless.
  __device__ __forceinline__ uint64_t ReserveSingleProducer(const size_t bytes) {
    constexpr uint64_t qSize = cco::CCO_SDMA_QUEUE_SIZE;
    const uint64_t base = AtomicAdd<EAgentScope>(cachedWptr, bytes),
                   end = base + bytes;
    if (end - cachedHwReadIndex > qSize) {
      int64_t retries = 0;
      do {
        cachedHwReadIndex = AtomicLoad<ESystemScope>(rptr);
        if constexpr (cco::CCO_SDMA_BREAK_ON_RETRIES) {
          if (retries++ == cco::CCO_SDMA_MAX_RETRIES) __builtin_trap();
        }
      } while (end - cachedHwReadIndex > qSize);
    }
    return base;
  }
};

static_assert(sizeof(SdmaCollectiveHandle) == sizeof(cco::ccoSdmaQueueDeviceHandle));

inline __device__ SdmaCollectiveHandle *GetSharedHandle(cco::ccoSdmaQueueDeviceHandle **table) {
  return reinterpret_cast<SdmaCollectiveHandle *>(*cco::impl::global(table));
}

// ---------------------------------------------------------------------------
// Fused SDMA "push" scatter shared by the push collectives (reduce-scatter and
// all-gather). Four consecutive lanes write one fused 64B copy+signal via
// WriteFusedPacket (one b128 store each). nWork = npes*4; a peer never straddles
// a warp (warpSize % 4 == 0). sub==0 snapshots the queue handle once and
// reserves every packet of the peer at once ([POLL] 32B + S slices, 64B each),
// then rings two doorbells: the first covers [POLL] + slice 0 so the engine
// starts as early as possible, the second slices 1..S-1 (none at S==1). The
// reservation may span the ring end; each 16B chunk wraps on its own, so no
// packet straddles it. Same-lane sequential
// doorbells; distinct peers are distinct queues, so several sub==0 lanes in one
// warp do not share a commit chain. No LDS / syncthreads. Occupancy (rptr)
// stays; the local cachedHwReadIndex is written back once if it moved.
//
// Each shard is split into S = 1<<logS slices. Slice s is an SDMA copy from
// p.src + s*sliceBytes to p.dst + s*sliceBytes, followed by an atomic swap
// storing `value` into p.sigBase[s]. sigBase is the peer's copy of MY row of the
// symmetric arrived array (PeerPtr(&arrived[myPe*kArrivedStride + slotBase])),
// so the swap lands in a slot only I write on that peer. The receiver observes
// completion locally (WaitArrived); the sender learns its copy is done -- the
// engine has finished reading src -- by polling that same remote slot
// (WaitDelivered).
//
// A peer with a non-null `gate` gets a POLL_REGMEM (*gate == gateValue) ahead of
// slice 0, in the same reservation and first doorbell, so the engine -- not the GPU --
// holds the copies back until the peer has entered the launch. The compare is
// equality on one dword, so the gate value must not be overtaken while polled.
// With AlwaysGated every active peer has a gate, so it is not null-checked.
//
// The caller describes each peer's copy with peerOf(peer) -> ScatterPeer
// (warp-uniform at peer granularity). dst and sigBase are peer addresses,
// usually built with PeerPtr. 
struct ScatterPeer {
  bool active;         // issue this peer's copy
  size_t elems;        // destination shard length, in ElemBytes units
  const uint8_t* src;  // local source base (pre-slice)
  uint8_t* dst;        // peer's destination base (pre-slice)
  uint64_t* sigBase;   // peer's copy of my arrived row; slice s signals sigBase[s]
  const uint32_t* gate = nullptr;  // local flag the engine polls before slice 0
  uint32_t gateValue = 0;          // released when *gate == gateValue
};

template <uint64_t ElemBytes = 1, bool AlwaysGated = false, class PeerFn>
__device__ __forceinline__ void StartSdmaScatter(cco::ccoSdmaContext sdma, int npes, int logS,
                                                 uint64_t value, PeerFn peerOf) {

  static_assert(ElemBytes > 0 && VecBytes % ElemBytes == 0,
                "ElemBytes must divide VecBytes");
  constexpr size_t vecSize = VecBytes / ElemBytes;

  const int S = 1 << logS, tid = static_cast<int>(threadIdx.x),
            B = static_cast<int>(blockDim.x);

  const int nWork = npes << 2;
  for (int i = tid; i < nWork; i += B) {
    const int peer = i >> 2, sub = i & 3;
    const ScatterPeer p = peerOf(peer);
    const bool active = p.active;

    // Per-peer slice geometry derived from the destination shard's length.
    const size_t chunkElems = active ? p.elems : 0;
    const size_t sliceLen = ((chunkElems >> logS) / vecSize) * vecSize,
            sliceBytes = sliceLen * ElemBytes,
            lastBytes = (chunkElems - (sliceLen << logS) + sliceLen) * ElemBytes;

    // One reservation for [POLL][slice 0 .. S-1]; a gated peer's segment starts
    // with its 32B POLL, so slice s sits at pollBytes + s*64.
    const uint32_t pollBytes =
        (AlwaysGated || p.gate != nullptr) ? kSDMAPollPkt : 0;
    const uint64_t headBytes = pollBytes + kSDMACopySignalPkt,
                   totalBytes = pollBytes + S * kSDMACopySignalPkt;

    SdmaCollectiveHandle h, *shared = nullptr;
    uint32_t* queueBuf = nullptr;
    uint64_t hint0 = 0, pktBase = 0;
    if (active && sub == 0) {
      shared = GetSharedHandle(sdma.deviceHandles + peer/* *sdma.sdmaNumQueue*/);
      h = *cco::impl::global(shared);
      hint0 = h.cachedHwReadIndex;
      queueBuf = h.queueBuf;
      pktBase = h.ReserveSingleProducer(totalBytes);
    }
    queueBuf = BroadcastQuad(queueBuf);
    pktBase = BroadcastQuad(pktBase);

    // Doorbell 1: the POLL and slice 0 alone, so the engine fetches them (and
    // parks on the poll) while the remaining slices are still being written.
    if (active) {
      if (pollBytes) {
        WritePollPacket(sub, p.gate, p.gateValue, queueBuf, pktBase);
      }
      const uint64_t pos = pktBase + pollBytes;
      const size_t sz = S == 1 ? lastBytes : sliceBytes;
      WriteFusedPacket(sub, p.src, p.dst, sz, p.sigBase, value, queueBuf, pos);
    }
    cco::ccoSdmaPublishStores();
    __builtin_amdgcn_wave_barrier();
    if (active && sub == 0) {
      h.submitPacket(pktBase, pktBase + headBytes);
    }

    // Doorbell 2: slices 1..S-1. It starts where doorbell 1 ended and this lane
    // is the queue's only producer, so the commit chain is already ours.
    if (S > 1) {
      if (active) {
        const auto *psrc = p.src + sliceBytes;
        auto *pdst = p.dst + sliceBytes;
        for (int s = 1; s < S; s++, psrc += sliceBytes, pdst += sliceBytes) {
          const uint64_t pos = pktBase + pollBytes + s * kSDMACopySignalPkt;
          const size_t sz = (s == S - 1) ? lastBytes : sliceBytes;
          WriteFusedPacket(sub, psrc, pdst, sz, p.sigBase + s, value, queueBuf, pos);
        }
      }
      cco::ccoSdmaPublishStores();
      __builtin_amdgcn_wave_barrier();
      if (active && sub == 0) {
        h.submitPacket(pktBase + headBytes, pktBase + totalBytes);
      }
    }

    if (active && sub == 0 && h.cachedHwReadIndex != hint0) {
      AtomicStore<EAgentScope>(&shared->cachedHwReadIndex, h.cachedHwReadIndex);
    }
  }
}

__device__ __forceinline__ uint32_t NumCopyPackets(size_t bytes) {
  return static_cast<uint32_t>((bytes + kSdmaMaxCopyBytes - 1) / kSdmaMaxCopyBytes);
}

// Ring bytes a sequence of nPkts copies plus its trailing signal occupies when
// written by SdmaCopyPacker (nPkts == 0: the signal alone).
__device__ __forceinline__ uint64_t PackedCopyBytes(uint32_t nPkts) {
  return static_cast<uint64_t>(nPkts / 2) * kSDMACopySignalPkt +
         ((nPkts & 1) ? kSDMACopySignalPkt : kSDMASignalPkt);
}

// Writes one peer's copies into consecutive 64B ring slots, two per slot
// (WriteTwoCopyPackets), followed by one swap of `value` into `sig`. The queue
// is in-order, so that single swap signals every copy: the last copy is fused
// with it when the copy count is odd, else a 32B signal-only slot follows the
// last pair. Buffers are split into copies of at most kSdmaMaxCopyBytes; nPkts must
// be the total NumCopyPackets over every buffer passed to copy(), and the ring
// space reserved PackedCopyBytes(nPkts). Run by the peer's 4 lanes in lockstep.
struct SdmaCopyPacker {
  uint32_t* queueBuf;
  uint64_t pos;  // ring byte position of the next slot
  uint32_t nPkts;
  const uint64_t* sig;
  uint64_t value;
  uint32_t k = 0;  // copies written so far
  // A copy waiting for its partner in the next two-copy slot (heldBytes == 0: none).
  const uint8_t* heldSrc = nullptr;
  uint8_t* heldDst = nullptr;
  size_t heldBytes = 0;

  // Ring byte position of the next slot, which occupies `bytes`.
  __device__ __forceinline__ uint64_t take(uint64_t bytes) {
    const uint64_t at = pos;
    pos += bytes;
    return at;
  }

  __device__ __forceinline__ void copy(int sub, const uint8_t* src, uint8_t* dst, size_t bytes) {
    while (bytes > 0) {
      const size_t sz = bytes < kSdmaMaxCopyBytes ? bytes : kSdmaMaxCopyBytes;
      const bool last = ++k == nPkts;
      if (heldBytes != 0) {
        WriteTwoCopyPackets(sub, heldSrc, heldDst, heldBytes, src, dst, sz, queueBuf,
                            take(kSDMACopySignalPkt));
        heldBytes = 0;
        if (last) WriteSignalPacket(sub, sig, value, queueBuf, take(kSDMASignalPkt));
      } else if (last) {
        WriteFusedPacket(sub, src, dst, sz, sig, value, queueBuf, take(kSDMACopySignalPkt));
      } else {
        heldSrc = src;
        heldDst = dst;
        heldBytes = sz;
      }
      src += sz;
      dst += sz;
      bytes -= sz;
    }
  }

  // The signal alone, for a peer with no bytes to copy (nPkts == 0).
  __device__ __forceinline__ void signalOnly(int sub) {
    WriteSignalPacket(sub, sig, value, queueBuf, take(kSDMASignalPkt));
  }
};

// Writes and submits one peer's [POLL] + packed copies + trailing signal, run
// by that peer's 4 lanes in lockstep (sub == 0 is the queue's only producer).
// One reservation and one doorbell cover every slot. nPkts is the total
// NumCopyPackets over the segments copyAll(packer) passes to packer.copy(sub,
// ...); with nPkts == 0 the signal goes through a copy-free slot. `gate` /
// `gateValue` as in ScatterPeer.
template <class CopyFn>
__device__ __forceinline__ void SubmitPackedCopies(cco::ccoSdmaContext sdma, int peer, int sub,
                                                   uint32_t nPkts, const uint64_t* sig,
                                                   uint64_t value, const uint32_t* gate,
                                                   uint32_t gateValue, CopyFn copyAll) {
  const uint32_t pollBytes = gate != nullptr ? kSDMAPollPkt : 0;
  const uint64_t totalBytes = pollBytes + PackedCopyBytes(nPkts);

  SdmaCollectiveHandle h, *shared = nullptr;
  uint32_t* queueBuf = nullptr;
  uint64_t hint0 = 0, pktBase = 0;
  if (sub == 0) {
    shared = GetSharedHandle(sdma.deviceHandles + peer);
    h = *cco::impl::global(shared);
    hint0 = h.cachedHwReadIndex;
    queueBuf = h.queueBuf;
    pktBase = h.ReserveSingleProducer(totalBytes);
  }
  queueBuf = BroadcastQuad(queueBuf);
  pktBase = BroadcastQuad(pktBase);

  if (pollBytes) {
    WritePollPacket(sub, gate, gateValue, queueBuf, pktBase);
  }
  SdmaCopyPacker packer{queueBuf, pktBase + pollBytes, nPkts, sig, value};
  if (nPkts == 0) {
    packer.signalOnly(sub);
  } else {
    copyAll(packer);
  }
  cco::ccoSdmaPublishStores();
  __builtin_amdgcn_wave_barrier();
  if (sub == 0) {
    h.submitPacket(pktBase, pktBase + totalBytes);
    if (h.cachedHwReadIndex != hint0) {
      AtomicStore<EAgentScope>(&shared->cachedHwReadIndex, h.cachedHwReadIndex);
    }
  }
}

// Two gated copies per peer: piece 0 is bytes [0, mid) of p.src -> p.dst (only
// at S > 1), piece 1 bytes [mid, total). Piece b is held back by a POLL_REGMEM
// until gatePtr[b] == gateValues[b], split into packets of at most
// kSdmaMaxCopyBytes (SdmaCopyPacker), and trailed by one swap of `value` into
// p.sigBase[b]. One reservation and one doorbell per peer.
// Uses the same lane-to-peer mapping as StartSdmaScatter, so when called right
// after it by the same block, each queue keeps a single producing lane and these
// packets land behind that peer's scatter packets.
template <class PeerFn>
__device__ __forceinline__ void StartSdmaGatedCopies(cco::ccoSdmaContext sdma, int npes,
          uint64_t value, int S, size_t mid, size_t total, const uint32_t* gatePtr,
          const uint32_t* gateValues, PeerFn peerOf) {
  const int tid = static_cast<int>(threadIdx.x), B = static_cast<int>(blockDim.x);
  const int nWork = npes << 2;
  const uint32_t nPkts0 = S > 1 ? NumCopyPackets(mid) : 0,
                 nPkts1 = NumCopyPackets(total - mid);
  const uint64_t part0Bytes = S > 1 ? kSDMAPollPkt + PackedCopyBytes(nPkts0) : 0;
  // Exactly the parts written below: every reserved byte must be rewritten,
  // or the engine replays the previous lap's packets there.
  const uint64_t queuedBytes = part0Bytes + kSDMAPollPkt + PackedCopyBytes(nPkts1);

  for (int i = tid; i < nWork; i += B) {
    const int peer = i >> 2, sub = i & 3;
    const ScatterPeer p = peerOf(peer);

    SdmaCollectiveHandle h, *shared = nullptr;
    uint32_t* queueBuf = nullptr;
    uint64_t hint0 = 0, pktBase = 0;
    if (p.active && sub == 0) {
      shared = GetSharedHandle(sdma.deviceHandles + peer/* *sdma.sdmaNumQueue*/);
      h = *cco::impl::global(shared);
      hint0 = h.cachedHwReadIndex;
      queueBuf = h.queueBuf;
      pktBase = h.ReserveSingleProducer(queuedBytes);
    }
    queueBuf = BroadcastQuad(queueBuf);
    pktBase = BroadcastQuad(pktBase);

    if (p.active) {
      if (S > 1) {
        WritePollPacket(sub, gatePtr, gateValues[0], queueBuf, pktBase);
        SdmaCopyPacker packer{queueBuf, pktBase + kSDMAPollPkt, nPkts0, p.sigBase, value};
        packer.copy(sub, p.src, p.dst, mid);
      }
      const uint64_t pos = pktBase + part0Bytes;
      WritePollPacket(sub, gatePtr + 1, gateValues[1], queueBuf, pos);
      SdmaCopyPacker packer{queueBuf, pos + kSDMAPollPkt, nPkts1, p.sigBase + 1, value};
      packer.copy(sub, p.src + mid, p.dst + mid, total - mid);
    }

    cco::ccoSdmaPublishStores();
    __builtin_amdgcn_wave_barrier();

    if (p.active && sub == 0) {
      h.submitPacket(pktBase, pktBase + queuedBytes);
      if (h.cachedHwReadIndex != hint0) {
        AtomicStore<EAgentScope>(&shared->cachedHwReadIndex, h.cachedHwReadIndex);
      }
    }
  }
}

// One peer of a ragged push scatter (see StartSdmaRaggedScatter).
struct RaggedPeer {
  const uint8_t* src;   // local input base; update u reads src + inOffs[u]*rowBytes
  uint8_t* dst;         // peer's output base; update u lands at dst + outOffs[u]*rowBytes
  uint64_t* sig;        // peer's copy of my completion slot
  const uint32_t* gate = nullptr;  // as ScatterPeer::gate
  uint32_t gateValue = 0;
};

// Ragged variant of StartSdmaScatter: peer p gets U updates, update u copying
// sendSizes[p*U+u] rows from input row inOffs[p*U+u] to the peer's output row
// outOffs[p*U+u]. The metadata is read here, on the device. Same lane mapping
// (4 lanes per peer, sub==0 the queue's only producer); one reservation and
// one doorbell for [POLL] + every slot of the peer.
//
// The copies are packed two per slot by SdmaCopyPacker, and one swap of `value`
// into `sig` after the last copy signals them all (the queue is in-order).
// Empty updates are skipped, and a peer with no bytes at all still gets its
// signal through a copy-free slot, so the completion protocol is exactly
// StartSdmaScatter's at logS = 0.
template <class PeerFn>
__device__ __forceinline__ void StartSdmaRaggedScatter(cco::ccoSdmaContext sdma, int npes, int U,
                                                       const int64_t* inOffs,
                                                       const int64_t* sendSizes,
                                                       const int64_t* outOffs, size_t rowBytes,
                                                       uint64_t value, PeerFn peerOf) {
  const int tid = static_cast<int>(threadIdx.x), B = static_cast<int>(blockDim.x);
  const int nWork = npes << 2;
  for (int i = tid; i < nWork; i += B) {
    const int peer = i >> 2, sub = i & 3;
    const RaggedPeer p = peerOf(peer);
    const int64_t* sizes = sendSizes + peer * U, 
                 *ins = inOffs + peer * U, 
                 *outs = outOffs + peer * U;
    uint32_t nPkts = 0;
    for (int u = 0; u < U; u++) {
      nPkts += NumCopyPackets(sizes[u] * rowBytes);
    }
    SubmitPackedCopies(sdma, peer, sub, nPkts, p.sig, value, p.gate, p.gateValue,
                       [&](SdmaCopyPacker& packer) {
      for (int u = 0; u < U; u++) {
        packer.copy(sub, p.src + ins[u] * rowBytes, p.dst + outs[u] * rowBytes, 
                         sizes[u] * rowBytes);
      }
    });
  }
}

static_assert((CopyTuple::Size + 1) * kSDMACopySignalPkt < cco::CCO_SDMA_QUEUE_SIZE,
              "A tupled push must fit into the SDMA ring");

__device__ __forceinline__ uint32_t TupleCopyPackets(const CopyTuple& tuple) {
  uint32_t nPkts = 0;
  for (int i = 0; i < tuple.n; i++) {
    nPkts += NumCopyPackets(tuple.p[i].bytes);
  }
  return nPkts;
}

// One peer of a tupled push scatter (see StartSdmaTupleScatter).
struct TuplePeer {
  int dstPe;             // peer whose recv buffers entry i lands in (PeerPtr rank)
  size_t dstOffset;      // entry i lands at PeerPtr(p[i].recv) + dstOffset * p[i].bytes
  uint64_t* sig;         // peer's copy of my completion slot
  const uint32_t* gate = nullptr;  // as ScatterPeer::gate
  uint32_t gateValue = 0;
};

// Tupled push to every peer: the same per-peer tupled copy for all npes peers at
// once, with StartSdmaScatter's lane mapping (4 lanes per peer, sub==0 the queue's only
// producer). Peer p's queue gets [POLL] + every entry of the tuple, entry i
// copying tuple.p[i].bytes from tuple.p[i].send to peer p's
// tuple.p[i].recv + dstOffset*p[i].bytes, then one swap of `value` into p's `sig`
// that signals the whole tuple -- so the completion protocol is exactly
// StartSdmaScatter's at logS = 0.
template <class PeerFn>
__device__ __forceinline__ void StartSdmaTupleScatter(cco::ccoSdmaContext sdma, int npes,
                                                      int myPe, uint32_t stride4G,
                                                      const CopyTuple& tuple, uint64_t value,
                                                      PeerFn peerOf) {
  const int tid = static_cast<int>(threadIdx.x), B = static_cast<int>(blockDim.x);
  const int nWork = npes << 2;
  const uint32_t nPkts = TupleCopyPackets(tuple);
  for (int i = tid; i < nWork; i += B) {
    const int peer = i >> 2, sub = i & 3;
    const TuplePeer p = peerOf(peer);
    SubmitPackedCopies(sdma, peer, sub, nPkts, p.sig, value, p.gate, p.gateValue,
                       [&](SdmaCopyPacker& packer) {
      for (int e = 0; e < tuple.n; e++) {
        const auto& entry = tuple.p[e];
        auto* dst = static_cast<uint8_t*>(entry.recv) + p.dstOffset * entry.bytes;
        packer.copy(sub, static_cast<const uint8_t*>(entry.send),
                    PeerPtr(dst, p.dstPe, myPe, stride4G), entry.bytes);
      }
    });
  }
}

static_assert((RsBatch::Size + 1) * kSDMACopySignalPkt < cco::CCO_SDMA_QUEUE_SIZE,
              "A batched reduce-scatter push must fit into the SDMA ring");

// One peer of a batched reduce-scatter push (see StartSdmaBatchScatter).
struct BatchPeer {
  bool active;           // issue this peer's copies
  size_t slot;           // my slot in each entry's staging on the peer
  uint8_t* staging;      // peer's staging base
  uint64_t* sigBase;     // peer's copy of my arrived row; entry e signals sigBase[e]
  const uint32_t* gate;  // as ScatterPeer::gate
  uint32_t gateValue;
};

// Batched variant of StartSdmaScatter for reduce-scatter, same lane mapping
// (4 lanes per peer, sub==0 the queue's only producer). Peer p's queue gets
// [POLL] then, per entry e, its shard input_e + p*bytes_e copied into
// staging + stagingOfs_e + slot*bytes_e on p, packed by SdmaCopyPacker and
// trailed by a swap of `value` into sigBase[e]. Each entry thus completes on its
// own slot, the way a slice does in StartSdmaScatter, so the receiver reduces
// entry e while later entries are still in flight. One reservation; doorbell 1
// covers [POLL] + entry 0 so the engine starts early, doorbell 2 the rest.
template <class PeerFn>
__device__ __forceinline__ void StartSdmaBatchScatter(cco::ccoSdmaContext sdma, int npes,
                                                      const RsBatch& batch, size_t elemBytes,
                                                      uint64_t value, PeerFn peerOf) {
  const int tid = static_cast<int>(threadIdx.x), B = static_cast<int>(blockDim.x);
  const int nWork = npes << 2;
  const int n = batch.n;
  uint64_t entriesBytes = 0;
  for (int e = 0; e < n; e++) {
    entriesBytes += PackedCopyBytes(NumCopyPackets(batch.p[e].elems * elemBytes));
  }
  const uint64_t totalBytes = kSDMAPollPkt + entriesBytes;

  for (int i = tid; i < nWork; i += B) {
    const int peer = i >> 2, sub = i & 3;
    const BatchPeer p = peerOf(peer);
    // active is uniform across the peer's 4 lanes, so the quad stays together.
    if (!p.active) continue;

    SdmaCollectiveHandle h, *shared = nullptr;
    uint32_t* queueBuf = nullptr;
    uint64_t hint0 = 0, pktBase = 0;
    if (sub == 0) {
      shared = GetSharedHandle(sdma.deviceHandles + peer);
      h = *cco::impl::global(shared);
      hint0 = h.cachedHwReadIndex;
      queueBuf = h.queueBuf;
      pktBase = h.ReserveSingleProducer(totalBytes);
    }
    queueBuf = BroadcastQuad(queueBuf);
    pktBase = BroadcastQuad(pktBase);

    WritePollPacket(sub, p.gate, p.gateValue, queueBuf, pktBase);
    uint64_t pos = pktBase + kSDMAPollPkt, headEnd = 0;
    for (int e = 0; e < n; e++) {
      const auto& en = batch.p[e];
      const size_t bytes = en.elems * elemBytes;
      const uint32_t nPkts = NumCopyPackets(bytes);
      SdmaCopyPacker packer{queueBuf, pos, nPkts, p.sigBase + e, value};
      if (nPkts == 0) {
        packer.signalOnly(sub);
      } else {
        packer.copy(sub, static_cast<const uint8_t*>(en.input) + peer * bytes,
                    p.staging + en.stagingOfs + p.slot * bytes, bytes);
      }
      pos = packer.pos;
      if (e == 0) {
        headEnd = pos;
        cco::ccoSdmaPublishStores();
        __builtin_amdgcn_wave_barrier();
        if (sub == 0) h.submitPacket(pktBase, headEnd);
      }
    }
    if (n > 1) {
      cco::ccoSdmaPublishStores();
      __builtin_amdgcn_wave_barrier();
      if (sub == 0) h.submitPacket(headEnd, pktBase + totalBytes);
    }
    if (sub == 0 && h.cachedHwReadIndex != hint0) {
      AtomicStore<EAgentScope>(&shared->cachedHwReadIndex, h.cachedHwReadIndex);
    }
  }
}

// ---------------------------------------------------------------------------
// Generation barrier, shared by every push and pull collective of a communicator.
//
// `barrierCtr` is a symmetric-heap uint64[npes] (the communicator's control
// slot, see kCommCtlWords; zeroed once at facade creation, never reset). Slot p
// is written only by PE p, so my own slot doubles as the launch generation: it
// is even between launches, gen = slot & ~1. Every launch advances it by 2 --
// push kernels post gen+1 at entry (PostArrival: no GPU wait, peers' SDMA engines
// poll for it) and store gen+2 at the tail; pull kernels post gen+1 at entry and
// gen+2 at exit. So as long as every PE issues the same collective sequence, every
// PE posts the same value each round -- hence the array must not be shared across
// a different PE range.
//
// A peer that has arrived has entered this launch, so its previous kernel has
// retired and no longer reads the staging/recv slots we are about to overwrite.
// (Completion slots need no such ordering: they only grow, see kArrivedStride.)
// ---------------------------------------------------------------------------

// GenBarrier: one barrier round on `arrived` (a symmetric uint64[npes]). Posts
// `value` into slot myPe of every PE's copy (plain one-way stores, no remote
// RMW), then waits on local loads only until every slot of my copy has reached
// it -- lane p posts to and polls for PE p, so one load + wave vote checks every
// slot. `value` must be identical across PEs in a round and strictly increase
// across rounds; `>=` then tolerates a fast peer already in a later round.
//
// Called by the WHOLE block (no external warp guard). Higher wavefronts return
// immediately; warp 0 gates post/wait to `threadIdx.x < npes` (npes <= warpSize,
// 1D blocks => threadIdx.x == lane id) and runs the system-scope fences. There is
// no __syncthreads() here, so the early-returning threads cannot hang. With
// LeaderOnly, only block 0 posts and every calling block just waits, so a whole
// grid can gate on one arrival per PE.
template <bool LeaderOnly = false>
__device__ __forceinline__ void GenBarrier(uint64_t* arrived, uint64_t value, int myPe,
                                           int npes, int32_t stride4G) {
  if (threadIdx.x >= warpSize) return;
  const int peer = threadIdx.x;
  const bool active = peer < npes;
  if (!LeaderOnly || blockIdx.x == 0) {
    // One system release orders the caller's prior stores ahead of every arrival.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    if (active) {
      auto* dst = PeerPtr(&arrived[myPe], peer, myPe, stride4G);
      AtomicStore<ESystemScope>(dst, value);
    }
  }
  while (active) {
    const uint64_t v = AtomicLoad<ESystemScope>(&arrived[peer]);
    if (v >= value) break;
    __builtin_amdgcn_s_sleep(1);
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

// Post half of GenBarrier, for the push kernels: post `value` into slot myPe of
// every PE's copy and return without waiting. Each peer's SDMA engine waits for
// it instead, through the POLL_REGMEM gate ahead of its copies to me (see
// ScatterPeer::gate), so the GPU never blocks at entry. Called by the whole
// block; only warp 0 posts.
__device__ __forceinline__ void PostArrival(uint64_t* barrierCtr, uint64_t value, int myPe,
                                            int npes, uint32_t stride4G) {
  const int peer = threadIdx.x;
  if (peer >= warpSize) return;
  // Orders the caller's prior stores ahead of every arrival.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
  if (peer < npes) {
    AtomicStore<ESystemScope>(PeerPtr(&barrierCtr[myPe], peer, myPe, stride4G), value);
  }
}

// The low dword of my local copy of peer's gen-barrier slot, which only `peer`
// writes: the POLL_REGMEM gate for my copies to it. Equality never misses:
// the peer posts again only after this launch, which needs my gated copy.
__device__ __forceinline__ const uint32_t* BarrierGate(const uint64_t* barrierCtr, int peer) {
  return reinterpret_cast<const uint32_t*>(&barrierCtr[peer]);
}

// For timed variants: lane q also stores wall_clock64() into seen[q] in the poll 
// round that saw its slot land. The loops exit wave-uniformly so that store stays 
// in the loop body: on a per-lane exit edge the compiler sinks it past the 
// reconvergence point and every lane records the slowest lane's time. 
// Null arrays record nothing.
#if MORI_PUSH_TIMING
__device__ __forceinline__ void WaitPollTimed(const uint64_t* addr, bool active, uint64_t gen,
                                              uint64_t* seen) {
  const int lane = __lane_id();
  bool done = !active;
  while (true) {
    if (!done && AtomicLoad<ESystemScope>(addr) >= gen) {
      done = true;
      if (seen != nullptr) seen[lane] = wall_clock64();
    }
    if (__all(done)) break;
    __builtin_amdgcn_s_sleep(1);
  }
}
#endif  // MORI_PUSH_TIMING

// Waits until completion slot `slot` of every sender row in my local copy of
// `arrived` has reached `gen` (rows q >= npes, and row myPe with skipSelf, count
// as done). Executed by ONE full wave (npes <= warpSize): lane q polls row q,
// one load + wave vote per round. No fence: the caller syncs its block and
// issues the acquire before reading the copied bytes.
__device__ __forceinline__ void WaitArrived(const uint64_t* arrived, int slot, uint64_t gen,
           int myPe, int npes, bool skipSelf MORI_PT_ARGS(uint64_t* seen)) {
  const int lane = __lane_id();
  const bool active = lane < npes && !(skipSelf && lane == myPe);
  const uint64_t* addr = arrived + lane * kArrivedStride + slot;
#if MORI_PUSH_TIMING
  WaitPollTimed(addr, active, gen, seen);
#else
  while (active) {
    const uint64_t v = AtomicLoad<ESystemScope>(addr);
    if (v >= gen) break;
    __builtin_amdgcn_s_sleep(1);
  }
#endif  // MORI_PUSH_TIMING
}

// Sender-side completion: waits until completion slot `slot` of MY row in every
// active peer's copy of `arrived` has reached `gen` (remote loads over XGMI).
// The swap that writes it trails my copy on the same in-order queue, so this
// proves the copy landed and the engine is done reading my source. Polling a
// queue's last signal covers every earlier packet on it. Executed by ONE full
// wave: lane q polls peer q.
template <class ActiveFn>
__device__ __forceinline__ void WaitDelivered(const uint64_t* arrived, int slot, uint64_t gen,
                                   int myPe, int npes, uint32_t stride4G, ActiveFn active
                                   MORI_PT_ARGS(uint64_t* seen)) {
  const int lane = __lane_id();
  const bool on = lane < npes && active(lane);
  const auto* addr = PeerPtr(arrived + myPe * kArrivedStride + slot, lane, myPe, stride4G);
#if MORI_PUSH_TIMING
  WaitPollTimed(addr, on, gen, seen);
#else
  if (on) while (AtomicLoad<ESystemScope>(addr) < gen) {
    __builtin_amdgcn_s_sleep(1);
  }
#endif  // MORI_PUSH_TIMING
}

// WaitArrived (every row, self included) and WaitDelivered (every peer but
// self, whose arrival is the same signal) in one loop, for the kernels whose
// single block does both: lane q polls q's signal in my copy and mine in q's.
// Called by the WHOLE block; only warp 0 polls (higher wavefronts return at
// once, and the lane-q loads/seen stores run on that one wave). No
// __syncthreads() here, so the early-returning threads cannot hang.
__device__ __forceinline__ void WaitArrivedAndDelivered(const uint64_t* arrived, int slot,
                            uint64_t gen, int myPe, int npes, uint32_t stride4G
                            MORI_PT_ARGS(uint64_t* inSeen, uint64_t* outSeen)) {
  if (threadIdx.x >= warpSize) return;
  const int lane = threadIdx.x;
  bool in = lane < npes, out = in && lane != myPe;
  const auto* inAddr = arrived + lane * kArrivedStride + slot,
            *outAddr = PeerPtr(arrived + myPe * kArrivedStride + slot, lane, myPe, stride4G);
  while (in || out) {
#if MORI_PUSH_TIMING
    if (in && AtomicLoad<ESystemScope>(inAddr) >= gen) {
      in = false;
      if (inSeen != nullptr) inSeen[lane] = wall_clock64();
    }
    if (out && AtomicLoad<ESystemScope>(outAddr) >= gen) {
      out = false;
      if (outSeen != nullptr) outSeen[lane] = wall_clock64();
    }
    if (in || out) __builtin_amdgcn_s_sleep(1);
#else
    if (in) in = AtomicLoad<ESystemScope>(inAddr) < gen;
    if (out) out = AtomicLoad<ESystemScope>(outAddr) < gen;
    if (in || out) __builtin_amdgcn_s_sleep(1);
#endif  // MORI_PUSH_TIMING
  } // while
}

// Push-collective launch generation, derived from the gen-barrier flags like the
// pull kernels' gen: a push launch enters with gen+1 (odd, posted by block 0)
// and its tail stores gen+2 into my own slot once no block of
// the launch can still read it. My slot therefore holds gen or gen+1 while the
// launch runs, so every block reads the same value; the launch signals gen+2.
// Every PE runs the same collective sequence on this communicator, so every PE
// signals the same value.
__device__ __forceinline__ uint64_t LoadPushGen(const uint64_t* barrierCtr, int myPe) {
  return (AtomicLoad<EAgentScope>(&barrierCtr[myPe]) & ~1ULL) + 2;
}

// Elects the last block of the grid to arrive. Called by the whole first wave
// of every block, after the block's __syncthreads; true in every lane of that
// wave of the last block. groupCtr[kArrivalIdx] wraps back to 0 (atomicInc),
// so it needs no reset.
__device__ __forceinline__ bool LastBlockOut(uint32_t* groupCtr) {
  uint32_t last = 0;
  if (threadIdx.x == 0) {
    last = atomicInc(&groupCtr[kArrivalIdx], gridDim.x - 1) == gridDim.x - 1;
  }
  return BroadcastLane0(last) != 0;
}

#endif  // __HIPCC__ || __HIP__

}  // namespace ccl
}  // namespace mori
