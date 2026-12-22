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
// The compute-communication fusion hooks: each fused GEMM + collective op's
// protocol as device functions, which a GEMM in any kernel language links and
// calls (docs/fused-hooks.md).
//
// Not an ordinary header: it defines the extern "C" cco_fusion_* functions, so
// one bitcode compiles it once. cco_device_wrapper.cpp includes it in the SDMA
// build of libmori_cco_device.bc. A candidate build
// (mori.cco.device.fusion.compile_hooks) compiles a modified copy of it on its
// own, with every cco_fusion_* name prefixed, into a bitcode that a kernel links
// next to the main one.
//
// python/mori/cco/device/ops.py registers every hook's signature, parameter
// names included: the Python bindings take the arguments as keywords, the C++
// names in snake_case. A change to a signature, or to what an argument means,
// bumps CCO_FUSION_ABI_VERSION below and FUSION_ABI_VERSION there.
// tests/python/cco/test_fusion_hooks.py checks that the two files agree.
//
// A hook is named after the operator it serves, cco_fusion_<op>_<event>, with
// <op> one of gemm_ar, gemm_ag, gemm_a2a, ag_gemm and a2a_gemm. The rest are not
// tied to one operator: rowmajor_tile_m / _n (a plain row-major walk),
// credit_begin and sched_code (a host-built tile order).
#pragma once

#if !BUILD_CCO_SDMA
#error "the fusion hooks move data with ccoSdma: build with BUILD_CCO_SDMA=1"
#endif

#include "cco_device_common.hpp"

// The hooks' ABI version. A bitcode carries it in the name of the function
// below, and the bindings check that name before they call a hook in it.
#define CCO_FUSION_ABI_VERSION 2
#define CCO_FUSION_ABI_SYMBOL_(v) cco_fusion_abi_v##v
#define CCO_FUSION_ABI_SYMBOL(v) CCO_FUSION_ABI_SYMBOL_(v)
CCO_DEV int CCO_FUSION_ABI_SYMBOL(CCO_FUSION_ABI_VERSION)() { return CCO_FUSION_ABI_VERSION; }

// ── Compute-communication fusion hooks: GEMM + all-reduce scatter ──
// What kernels_fused*.py copy into every fused GEMM -- the tile order and the
// epilogue tail -- written once. A kernel in any language that links this
// bitcode (FlyDSL, Triton, Gluon, HIP) attaches by calling:
//
//   cco_fusion_gemm_ar_tile_m / _tile_n
//       The destination-rotated, chunk-major walk: linear block id ->
//       (block_m, block_n). Every link starts streaming in the first
//       1/(chunks * world) of the GEMM. Pure; any thread may call.
//   cco_fusion_gemm_ar_tile_done (below, after the payload segments)
//       Block-cooperative: every thread of the workgroup calls it, with the
//       same arguments, after issuing its stores of the tile's C into this
//       rank's input region. It retires the stores (s_waitcnt vmcnt(0) +
//       s_barrier); thread 0 counts the tile on its (dest, chunk) counter; the
//       block that completes a chunk puts it into dest's recv slot, behind the
//       per-destination submit lock when a destination has several chunks.
//       A closing barrier keeps the block together, as the FlyDSL tail does.
//
// Layout, counters and locks are kernels_fused_bf16.py's (ArConfig). The
// scalars come in as arguments, so a caller with compile-time values gets them
// folded after inlining. The block that completes a chunk puts its counter back
// to zero, so every call -- eager or a graph replay -- starts from zero, and a
// counter never holds more than one chunk's tiles.
CCO_DEV int cco_fusion_gemm_ar_tile_m(int linear, int nBlocks, int ws, int rank,
                                      int mTilesPerPeer) {
  const int rest = linear / nBlocks;
  const int tileI = rest / ws;
  const int destI = (rest % ws + rank) % ws;
  return destI * mTilesPerPeer + tileI;
}

CCO_DEV int cco_fusion_gemm_ar_tile_n(int linear, int nBlocks) { return linear % nBlocks; }

// ── Fusion hooks: the other fused ops ──
// The same contract as the all-reduce's, for the other four fused GEMM +
// collective ops. Each hook is the protocol body a kernel used to carry inline;
// the kernel keeps the call site.
//   block-cooperative  every thread of the workgroup calls it, same arguments
//   wave-level         the threads that call it each run it; no barrier inside
// Memory semantics follow the FlyDSL helpers they replace (signals.py):
// signal stores relaxed at system scope, signal loads relaxed at agent scope,
// rank-local slots volatile.
namespace {
// A window's base and the byte stride between peers. They do not change while
// the window exists. Every hook but the gates reads them once, at its entry, and
// computes its addresses from the registers. That puts the read before the
// tails' FusionRetire and system fence, whose acquire half would otherwise turn
// it into a miss on each block's critical path. The kernels these hooks replaced
// read them before their main loop (cco.CachedWindow). The loads go through
// AsWindowGlobal, so they are global loads (vmcnt only), not flat loads (vmcnt
// and lgkmcnt).
struct FusionWin {
  uint64_t base;
  uint64_t stride;
};
__device__ __attribute__((always_inline)) inline FusionWin FusionLoadWin(uint64_t win) {
  const ccoWindowGlobalPtr w = AsWindowGlobal(win);
  return {reinterpret_cast<uint64_t>(w->winBase), static_cast<uint64_t>(w->stride4G) << 32};
}
__device__ __attribute__((always_inline)) inline uint64_t FusionAddr(const FusionWin& w, int peer,
                                                                     uint64_t off) {
  return w.base + static_cast<uint64_t>(peer) * w.stride + off;
}
// The gates (ag_gemm_wait_tile, a2a_gemm_wait_band, a2a_gemm_wait_tile) read the window
// through a generic pointer (flat loads) where they use it. They run on the
// consumer GEMM's A-load path, and there FusionWin measured slower: with it,
// a2a_gemm at P=8, M=8192, 8 chunks, wait="segment" (a2a_gemm_wait_band) took about
// 0.8% longer than with this read, in two A/B runs on 8x MI355X. The cause was
// not established.
__device__ __attribute__((always_inline)) inline uint64_t FusionAddrGeneric(uint64_t win, int peer,
                                                                            uint64_t off) {
  ccoWindowDevice* w = AsWindow(win);
  return reinterpret_cast<uint64_t>(w->winBase) +
         static_cast<uint64_t>(peer) * (static_cast<uint64_t>(w->stride4G) << 32) + off;
}
__device__ __attribute__((always_inline)) inline uint32_t FusionLocalLoad(uint64_t addr) {
  return *reinterpret_cast<volatile uint32_t*>(addr);
}
__device__ __attribute__((always_inline)) inline uint32_t FusionSignalLoad(uint64_t addr) {
  return __hip_atomic_load(reinterpret_cast<uint32_t*>(addr), __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __attribute__((always_inline)) inline void FusionSignalStore(uint64_t addr, uint32_t v) {
  __hip_atomic_store(reinterpret_cast<uint32_t*>(addr), v, __ATOMIC_RELAXED,
                     __HIP_MEMORY_SCOPE_SYSTEM);
}
// Wait for a counter that runs on to reach target: gemm_ag / gemm_a2a credit,
// ag_gemm / a2a_gemm _spin_reach. (int32)(cur - target) < 0, so it holds across
// the wrap at 2^32, where an unsigned cur < target passes at once while target
// has wrapped and cur has not.
__device__ __attribute__((always_inline)) inline void FusionSpinReach(uint64_t addr,
                                                                      uint32_t target) {
  while (static_cast<int32_t>(FusionSignalLoad(addr) - target) < 0) {
  }
}
// Every thread's stores of the tile have completed, then the block meets. The
// bitcode is built for gfx1250 too, which has no s_waitcnt: there loads and
// stores have their own counters, and the barrier is a signal and a wait.
__device__ __attribute__((always_inline)) inline void FusionRetire() {
#if defined(CCO_GFX125X)
  asm volatile(
      "s_wait_loadcnt 0x0\n\ts_wait_storecnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::
          : "memory");
#else
  asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
#endif
}
// A tile counter's increment at the ordering the kernel asks for (gemm_ar's
// atomic_order, gemm_a2a's ctr_order): 0 relaxed, 1 acquire, 2 release,
// 3 acq_rel; agent scope. Returns the value before the add.
__device__ __attribute__((always_inline)) inline uint32_t FusionCount(uint32_t* ctr, int order) {
  switch (order) {
    case 0:
      return __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    case 1:
      return __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    case 2:
      return __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    default:
      return __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
  }
}
// A timeline stamp: the 100 MHz steady clock (s_memrealtime on gfx9; the builtin also
// compiles for gfx1250, which the bitcode is built for too), stored (volatile) at u64
// slot `slot` of the stamp region at `base` (gemm_a2a's timeline.stamp).
__device__ __attribute__((always_inline)) inline void FusionStamp(uint64_t base, int slot) {
  *reinterpret_cast<volatile uint64_t*>(base + static_cast<uint64_t>(slot) * 8) =
      __builtin_readsteadycounter();
}
}  // namespace

// ── Fusion payload segments ──
// What a fused op's put moves, as data the hooks do not interpret: up to two
// segments per transfer, the data and (optionally) its scales. A segment of
// chunk c to peer p moves `width` bytes x `height` rows, row pitch `pitch`,
// from src + p*srcPeer + c*chunk to dst + c*chunk (window offsets). One row
// (height <= 1) is a plain put; more rows a 2D put, for a payload strided in
// memory -- K-block-major blockscale / mxfp8 scales, where a row band's scales
// are one run per K block. width 0 means "no segment". So the same hook moves
// bf16 C, fp8 C plus its scales, ptpc rows plus their per-row scales, or a
// blockscale band, and a new format is a new description, not a new hook.
// Across the FFI each segment is seven uint64: src, srcPeer, dst, chunk,
// width, height, pitch.
#define CCO_FUSION_SEG_PARAMS(n)                                                        \
  uint64_t s##n##Src, uint64_t s##n##SrcPeer, uint64_t s##n##Dst, uint64_t s##n##Chunk, \
      uint64_t s##n##Width, uint64_t s##n##Height, uint64_t s##n##Pitch
#define CCO_FUSION_SEG(n)                                                                    \
  FusionSeg {                                                                                \
    s##n##Src, s##n##SrcPeer, s##n##Dst, s##n##Chunk, s##n##Width, s##n##Height, s##n##Pitch \
  }
namespace {
struct FusionSeg {
  uint64_t src, srcPeer, dst, chunk, width, height, pitch;
};
// Put segment `s` of chunk `c` to `peer` on queue `q`, thread scope, with a
// trailing remote signal when `remote` (template args: coop, local signal,
// remote signal, flags).
template <bool Remote>
__device__ __attribute__((always_inline)) inline void FusionPutSeg(Sdma& sdma, uint64_t win,
                                                                   int peer, const FusionSeg& s,
                                                                   int c, int q) {
  const uint64_t src =
      s.src + static_cast<uint64_t>(peer) * s.srcPeer + static_cast<uint64_t>(c) * s.chunk;
  const uint64_t dst = s.dst + static_cast<uint64_t>(c) * s.chunk;
  if (s.height <= 1) {
    sdma.put<ccoCoopThread, false, Remote, ccoSdmaOptFlagsDefault>(peer, AsWindow(win), dst,
                                                                   AsWindow(win), src, s.width, q);
  } else {
    const uint32_t pitch = static_cast<uint32_t>(s.pitch);
    sdma.put2d<ccoCoopThread, false, Remote, ccoSdmaOptFlagsDefault>(
        peer, AsWindow(win), dst, pitch, AsWindow(win), src, pitch, static_cast<uint32_t>(s.width),
        static_cast<uint32_t>(s.height), q);
  }
}
// Both segments of chunk c to peer; only the last one carries the remote signal,
// so the receiver counts one signal per chunk and seeing it means all landed.
template <bool Remote>
__device__ __attribute__((always_inline)) inline void FusionPutChunk(Sdma& sdma, uint64_t win,
                                                                     int peer, const FusionSeg& a,
                                                                     const FusionSeg& b, int c,
                                                                     int q) {
  if (b.width == 0) {
    FusionPutSeg<Remote>(sdma, win, peer, a, c, q);
  } else {
    if (a.width != 0) FusionPutSeg<false>(sdma, win, peer, a, c, q);
    FusionPutSeg<Remote>(sdma, win, peer, b, c, q);
  }
}
}  // namespace

namespace {
// Post chunk `chunk` of destination `dest` (`rows` of its chunkRows rows) for
// cco_fusion_gemm_ar_tile_done: the pipe's turn, the submit lock, the segments
// (moved down a slot in the compact layout, shrunk with a short chunk), the
// pipe group's signal and count. Thread 0 of the completing block.
__device__ __attribute__((always_inline)) inline void FusionArPost(
    uint64_t dc, uint64_t win, uint64_t mine, int rank, int dest, int chunk, int chunks, int rows,
    int chunkRows, uint64_t lockOff, int queues, int pipeGroupChunks, uint64_t postedOff,
    uint64_t compactSkip, FusionSeg a, FusionSeg b) {
  uint32_t* lock = reinterpret_cast<uint32_t*>(mine + lockOff) + dest;
  uint32_t* posted = reinterpret_cast<uint32_t*>(mine + postedOff) + dest;
  if (pipeGroupChunks > 0) {
    // This chunk's turn: relaxed polls, one acquire after. The block elected
    // for an earlier chunk is already running, since the walk dispatches chunk
    // c's tiles before c+1's, and the wait comes before the submit lock.
    uint32_t cur = __hip_atomic_fetch_add(posted, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    while (cur != static_cast<uint32_t>(chunk)) {
      __builtin_amdgcn_s_sleep(1);
      cur = __hip_atomic_fetch_add(posted, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __hip_atomic_fetch_add(posted, 0u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (chunks > 1) {
    // Test-and-set on the destination's submit lock: the elected blocks of one
    // destination's chunks must not reach its queue at once.
    while (__hip_atomic_exchange(lock, 1u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u)
      __builtin_amdgcn_s_sleep(1);
  }
  if (compactSkip != 0 && rank > dest) {
    a.dst -= compactSkip;
    b.dst -= compactSkip;
  }
  if (rows != chunkRows) {
    // Both segments are per-row payloads, so they shrink in proportion.
    a.width = a.width / static_cast<uint64_t>(chunkRows) * static_cast<uint64_t>(rows);
    b.width = b.width / static_cast<uint64_t>(chunkRows) * static_cast<uint64_t>(rows);
  }
  Sdma sdma{*AsDevComm(dc)};
  if (pipeGroupChunks > 0 && (chunk + 1) % pipeGroupChunks == 0) {
    FusionPutChunk<true>(sdma, win, dest, a, b, chunk, dest % queues);
  } else {
    FusionPutChunk<false>(sdma, win, dest, a, b, chunk, dest % queues);
  }
  if (pipeGroupChunks > 0) {
    // Count the post. d's last chunk puts the count back to zero instead, so
    // the next call's chunk 0 finds its turn at zero.
    const uint32_t step = chunk + 1 == chunks ? 1u - static_cast<uint32_t>(chunks) : 1u;
    __hip_atomic_fetch_add(posted, step, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (chunks > 1) __hip_atomic_store(lock, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
}  // namespace

// GEMM + all-reduce / reduce-scatter tail (gemm_ar, fp8 or bf16 C).
// Block-cooperative: every thread of the workgroup calls it, with the same
// arguments, after issuing its stores of row tile blockM's C into this rank's
// input region.
//
// Destination d owns rows [d * sliceRows, (d + 1) * sliceRows) of C, cut into
// chunks of chunkRows = mTilesPerChunk * blockRows rows, the last one possibly
// short (gemm_ar's chunk_bands). The tile counts on the (d, c) counter of
// every chunk its rows touch, and a chunk expects every row tile touching it,
// times the nBlocks column tiles. When a slice is whole row tiles
// (sliceRows % blockRows == 0, every layout but gemm_ar's relaxed_rows) a tile
// touches exactly one chunk, and with constant arguments both loops fold to it.
// The hook is keyed by the tile, so the walk is the caller's choice.
//
// The block whose arrival completes a chunk (the count reaches the chunk's
// tiles) puts the counter back to zero and puts the chunk into d's recv slot:
// segment 0 (C) and optionally segment 1 (the fp8 wire's scales), on queue
// d % queues, behind d's submit lock when d has several chunks. It resets the
// counter whether or not it puts (emitPut off, or d this rank), so every call
// starts from zero: a graph replay is a whole call in stream order, and the
// count cannot wrap. A modulo test on a count left to run on (this hook's
// before) elects the wrong tile once the count wraps, unless the chunk's tiles
// divide 2^32.
//
//   ctrOrder         the counter's ordering (FusionCount; gemm_ar's
//                    atomic_order, 3 = acq_rel by default, whose release half
//                    publishes the C stores to the copy engine).
//   pipeGroupChunks  > 0 is gemm_ar's pipe_groups: d's chunks are posted in
//                    chunk order (the elected block waits until d's posted
//                    count, at postedOff, is at its chunk), the last chunk of
//                    every group of pipeGroupChunks carries a remote signal,
//                    which the pipelined reduce waits on, and each post counts
//                    itself (release), d's last chunk back to zero, so every
//                    call starts from zero. The queue is FIFO, so the signal
//                    also means every earlier chunk of d has landed. It needs a
//                    chunk-major walk, so whole-tile slices.
//   compactSkip      the compact recv layout's slot stride: a peer keeps no
//                    slot for itself, so for d below this rank the segments
//                    land one slot lower.
CCO_DEV int cco_fusion_gemm_ar_tile_done(uint64_t dc, uint64_t win, int blockM, int rank, int m,
                                         int sliceRows, int blockRows, int nBlocks,
                                         int mTilesPerChunk, int chunks, uint64_t counterOff,
                                         uint64_t lockOff, int queues, int emitPut, int ctrOrder,
                                         int pipeGroupChunks, uint64_t postedOff,
                                         uint64_t compactSkip, CCO_FUSION_SEG_PARAMS(0),
                                         CCO_FUSION_SEG_PARAMS(1)) {
  const FusionWin fw = FusionLoadWin(win);
  // Retire this wave's stores, then agree block-wide that every wave has. The
  // memory clobber keeps a caller's compiler from sinking a C store past it.
  FusionRetire();
  if (threadIdx.x == 0) {
    const uint64_t mine = FusionAddr(fw, rank, 0);
    const bool whole = sliceRows % blockRows == 0;
    const int chunkRows = mTilesPerChunk * blockRows;
    const int rowLo = blockM * blockRows;
    const int rowEnd = rowLo + blockRows;
    const int rowHi = rowEnd < m ? rowEnd : m;
    const int destLo = rowLo / sliceRows;
    const int destHi = whole ? destLo : (rowHi - 1) / sliceRows;
    for (int dest = destLo; dest <= destHi; ++dest) {
      const int lo = rowLo - dest * sliceRows;
      const int hi = rowHi - dest * sliceRows;
      const int localLo = lo > 0 ? lo : 0;
      const int localHi = hi < sliceRows ? hi : sliceRows;
      const int chunkLo = localLo / chunkRows;
      const int chunkHi = whole ? chunkLo : (localHi - 1) / chunkRows;
      for (int chunk = chunkLo; chunk <= chunkHi; ++chunk) {
        // The chunk's rows of d's slice, and the row tiles of C touching them.
        const int segLo = chunk * chunkRows;
        const int segEnd = segLo + chunkRows;
        const int segHi = segEnd < sliceRows ? segEnd : sliceRows;
        const int tileLo = (dest * sliceRows + segLo) / blockRows;
        const int tileHi = (dest * sliceRows + segHi + blockRows - 1) / blockRows;
        const uint32_t expected = static_cast<uint32_t>((tileHi - tileLo) * nBlocks);
        uint32_t* ctr = reinterpret_cast<uint32_t*>(mine + counterOff) + (dest * chunks + chunk);
        const uint32_t seq = FusionCount(ctr, ctrOrder) + 1u;
        if (seq == expected) {
          // Every tile of the chunk has counted: back to zero for the next call.
          __hip_atomic_fetch_add(ctr, 0u - expected, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          if (emitPut && dest != rank) {
            FusionArPost(dc, win, mine, rank, dest, chunk, chunks, segHi - segLo, chunkRows,
                         lockOff, queues, pipeGroupChunks, postedOff, compactSkip,
                         CCO_FUSION_SEG(0), CCO_FUSION_SEG(1));
          }
        }
      }
    }
  }
  __syncthreads();
  return 0;
}

// Row-major tile walk (gemm_ag: a tile belongs to every peer, so the plain order
// is already chunk-major).
CCO_DEV int cco_fusion_rowmajor_tile_m(int linear, int nBlocks) { return linear / nBlocks; }
CCO_DEV int cco_fusion_rowmajor_tile_n(int linear, int nBlocks) { return linear % nBlocks; }

// Recv-reuse credit (gemm_ag, gemm_a2a _credit.py). Block-cooperative, at kernel
// entry: returns this call's epoch (finished-call count + 1); block 0's lanes
// 0..ws-1 but rank post it into every peer's credit slot for this rank.
CCO_DEV int cco_fusion_credit_begin(uint64_t win, int rank, int ws, uint64_t creditOff,
                                    uint64_t flagOff) {
  const FusionWin fw = FusionLoadWin(win);
  const uint32_t e = FusionLocalLoad(FusionAddr(fw, rank, flagOff)) + 1u;
  const int tid = threadIdx.x;
  if (blockIdx.x == 0 && tid < ws && tid != rank)
    FusionSignalStore(FusionAddr(fw, tid, creditOff + static_cast<uint64_t>(rank) * 4), e);
  return static_cast<int>(e);
}

// GEMM + all-gather tail (gemm_ag, post="lanes"). Block-cooperative, after the
// tile's C stores into this rank's own recv slot. The stores are published by
// the producer fence (fence: 0 none, 1 leader -- thread 0's system fence, one
// writeback for the block -- 2 all, every lane's, 3 release, thread 0's
// system-scope release). Then a broadcast: lane j of every block counts the
// tile for destination rank+1+j on counter (chunk, j); the lane whose arrival
// completes the chunk resets the counter, waits for the destination's credit,
// and pushes the chunk on queue chunk % queues (no submit lock: the lanes
// retire in lockstep). The tail is keyed by the tile, so the walk is the
// caller's.
//
// serial != 0 is post="serial": thread 0 alone counts on (chunk, 0) and the
// block completing the chunk waits for every peer's credit, takes the one
// submit lock at lockOff (chunks > 1) and pushes the chunk to the peers back to
// back, peer d on queue d % queues.
CCO_DEV int cco_fusion_gemm_ag_tile_done(uint64_t dc, uint64_t win, int blockM, int rank, int ws,
                                         int mTilesPerChunk, int tilesPerChunk, uint64_t chunkBytes,
                                         uint64_t recvOff, uint64_t counterOff, uint64_t creditOff,
                                         int queues, int epoch, int credit, int emitPut, int fence,
                                         int serial, int chunks, uint64_t lockOff) {
  const FusionWin fw = FusionLoadWin(win);
  FusionRetire();
  if (fence == 2) {
    __threadfence_system();
  } else if (threadIdx.x == 0) {
    if (fence == 1) __threadfence_system();
    if (fence == 3) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
  }
  const int chunk = blockM / mTilesPerChunk;
  const uint64_t off = static_cast<uint64_t>(chunk) * chunkBytes;
  const int j = threadIdx.x;
  if (serial) {
    if (j == 0) {
      uint32_t* ctr = reinterpret_cast<uint32_t*>(FusionAddr(fw, rank, counterOff)) + chunk * ws;
      const uint32_t seq =
          __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
      if (seq == static_cast<uint32_t>(tilesPerChunk)) {
        __hip_atomic_fetch_add(ctr, 0u - static_cast<uint32_t>(tilesPerChunk), __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        if (emitPut) {
          if (credit) {
            for (int jj = 0; jj < ws - 1; ++jj)
              FusionSpinReach(
                  FusionAddr(fw, rank, creditOff) + static_cast<uint64_t>((rank + 1 + jj) % ws) * 4,
                  static_cast<uint32_t>(epoch));
          }
          uint32_t* lock = reinterpret_cast<uint32_t*>(FusionAddr(fw, rank, lockOff));
          if (chunks > 1) {
            while (__hip_atomic_exchange(lock, 1u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) !=
                   0u)
              __builtin_amdgcn_s_sleep(1);
          }
          Sdma sdma{*AsDevComm(dc)};
          for (int jj = 0; jj < ws - 1; ++jj) {
            const int d = (rank + 1 + jj) % ws;
            sdma.put<ccoCoopThread, false, false, ccoSdmaOptFlagsDefault>(
                d, AsWindow(win), recvOff + off, AsWindow(win), recvOff + off, chunkBytes,
                d % queues);
          }
          if (chunks > 1) __hip_atomic_store(lock, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
      }
    }
  } else if (j < ws - 1) {
    uint32_t* ctr =
        reinterpret_cast<uint32_t*>(FusionAddr(fw, rank, counterOff)) + (chunk * ws + j);
    const uint32_t seq =
        __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (seq == static_cast<uint32_t>(tilesPerChunk)) {
      __hip_atomic_fetch_add(ctr, 0u - static_cast<uint32_t>(tilesPerChunk), __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
      if (emitPut) {
        const int d = (rank + 1 + j) % ws;
        if (credit)
          FusionSpinReach(FusionAddr(fw, rank, creditOff) + static_cast<uint64_t>(d) * 4,
                          static_cast<uint32_t>(epoch));
        Sdma sdma{*AsDevComm(dc)};
        sdma.put<ccoCoopThread, false, false, ccoSdmaOptFlagsDefault>(
            d, AsWindow(win), recvOff + off, AsWindow(win), recvOff + off, chunkBytes,
            chunk % queues);
      }
    }
  }
  __syncthreads();
  return 0;
}
// GEMM + all-to-all tile walk (gemm_a2a, rotated): stripe tiles of a
// destination's shard, then the destination (rotated by rank), then the rest of
// the shard, then the row tile. A stripe of at least the shard is the unstriped
// (m, dest, n-in-shard) walk.
CCO_DEV int cco_fusion_gemm_a2a_tile_m(int linear, int nbp, int ws, int rank, int stripe) {
  const int s = stripe < nbp ? stripe : nbp;
  return linear / s / ws / (nbp / s);
}
CCO_DEV int cco_fusion_gemm_a2a_tile_n(int linear, int nbp, int ws, int rank, int stripe) {
  const int s = stripe < nbp ? stripe : nbp;
  const int rest = linear / s;
  const int nGrp = (rest / ws) % (nbp / s);
  return ((rest % ws + rank) % ws) * nbp + nGrp * s + linear % s;
}

// A host-built tile order (gemm_a2a's layout.boundary_schedule): slot `linear`
// of the u32 table at schedOff in this rank's window, coded block_m * n_blocks +
// block_n. Made wave-uniform, so the caller's tile indices stay scalar. Any
// thread may call it; the table is written before the launch.
CCO_DEV int cco_fusion_sched_code(uint64_t win, int rank, uint64_t schedOff, int linear) {
  const FusionWin fw = FusionLoadWin(win);
  const uint32_t v =
      FusionLocalLoad(FusionAddr(fw, rank, schedOff) + static_cast<uint64_t>(linear) * 4);
  return __builtin_amdgcn_readfirstlane(static_cast<int>(v));
}

namespace {
// A chunk plan: up to 16 chunks, each a run of row tiles; chunk i's size is the
// u16 at bits 16*(i%4) of word i/4 (mori.cco.device.fusion.chunk_plan_args).
__device__ __attribute__((always_inline)) inline int FusionPlanSize(uint64_t p0, uint64_t p1,
                                                                    uint64_t p2, uint64_t p3,
                                                                    int i) {
  const uint64_t w = i < 4 ? p0 : i < 8 ? p1 : i < 12 ? p2 : p3;
  return static_cast<int>((w >> (16 * (i & 3))) & 0xFFFFu);
}
}  // namespace

// GEMM + all-to-all tail over a chunk plan (gemm_a2a: even or uneven chunks --
// the GEMM's waves, or the order's). Block-cooperative, after the tile's C
// stores into destination dest's staging slab: the stores retire, fence
// publishes them, and thread 0 counts the tile on (dest, chunk), relaxed or
// acq_rel (ctrAcqRel); the counting thread never reads the tiles. The block
// completing the chunk resets the counter, waits for dest's credit, and pushes
// the chunk's rows behind dest's submit lock. With constant arguments the plan
// lookup folds to a compare and select per boundary.
//
// fence is numbered as gemm_ag_tile_done's (PRODUCER_FENCES). 0, none: the stores
// were write-through (sc0|sc1), so FusionRetire's s_waitcnt vmcnt(0) has
// already waited for them to reach memory, which is where the copy engine reads
// them; gemm_a2a's default. 1, thread 0's system fence: the default here, for
// cached stores. On gfx950 it is buffer_wbl2 + buffer_inv of this XCD's L2,
// whose cost is the operation more than the lines it writes, once per tile.
// 2, every lane's. 3, thread 0's system-scope release (buffer_wbl2 alone).
CCO_DEV int cco_fusion_gemm_a2a_tile_done(
    uint64_t dc, uint64_t win, int blockM, int blockN, int rank, int nbp, int chunks,
    uint64_t plan0, uint64_t plan1, uint64_t plan2, uint64_t plan3, uint64_t rowTileBytes,
    uint64_t recvOff, uint64_t stagingOff, uint64_t capSlabBytes, uint64_t counterOff,
    uint64_t lockOff, uint64_t creditOff, uint64_t flagOff, int queues, int credit, int emitPut,
    int ctrAcqRel, uint64_t stampOff, int stampGrid, int stampChunk0, int fence) {
  const FusionWin fw = FusionLoadWin(win);
  FusionRetire();
  if (fence == 2) __threadfence_system();
  if (threadIdx.x == 0) {
    if (fence == 1) __threadfence_system();
    if (fence == 3) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    // The timeline (stampOff != 0, gemm_a2a's stamp_off): the tail's entry at
    // slot block + stampGrid, and a posting chunk's three moments -- before the
    // credit, holding the lock, put issued -- from slot stampChunk0 + 3 *
    // (dest * chunks + chunk).
    const uint64_t stamps = stampOff ? FusionAddr(fw, rank, stampOff) : 0;
    if (stampOff) FusionStamp(stamps, static_cast<int>(blockIdx.x) + stampGrid);
    const int dest = blockN / nbp;
    int chunk = 0, cRows = FusionPlanSize(plan0, plan1, plan2, plan3, 0), cStart = 0;
    int next = cRows;
#pragma unroll
    for (int i = 1; i < 16; ++i) {
      if (i >= chunks) break;
      const int size = FusionPlanSize(plan0, plan1, plan2, plan3, i);
      if (blockM >= next) {
        chunk = i;
        cRows = size;
        cStart = next;
      }
      next += size;
    }
    const uint32_t cTiles = static_cast<uint32_t>(cRows * nbp);
    uint32_t* ctr =
        reinterpret_cast<uint32_t*>(FusionAddr(fw, rank, counterOff)) + (dest * chunks + chunk);
    const uint32_t seq =
        (ctrAcqRel ? __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                   : __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) +
        1u;
    if (seq == cTiles) {
      __hip_atomic_fetch_add(ctr, 0u - cTiles, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (emitPut && dest != rank) {
        const uint64_t off = static_cast<uint64_t>(cStart) * rowTileBytes;
        const uint64_t bytes = static_cast<uint64_t>(cRows) * rowTileBytes;
        uint32_t* lock = reinterpret_cast<uint32_t*>(FusionAddr(fw, rank, lockOff)) + dest;
        const int ts = stampChunk0 + (dest * chunks + chunk) * 3;
        if (stampOff) FusionStamp(stamps, ts);
        if (credit) {
          const uint32_t e = FusionLocalLoad(FusionAddr(fw, rank, flagOff)) + 1u;
          FusionSpinReach(FusionAddr(fw, rank, creditOff) + static_cast<uint64_t>(dest) * 4, e);
        }
        if (chunks > 1) {
          while (__hip_atomic_exchange(lock, 1u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u)
            __builtin_amdgcn_s_sleep(1);
        }
        if (stampOff) FusionStamp(stamps, ts + 1);
        Sdma sdma{*AsDevComm(dc)};
        sdma.put<ccoCoopThread, false, false, ccoSdmaOptFlagsDefault>(
            dest, AsWindow(win), recvOff + off, AsWindow(win),
            stagingOff + static_cast<uint64_t>(dest) * capSlabBytes + off, bytes, dest % queues);
        if (stampOff) FusionStamp(stamps, ts + 2);
        if (chunks > 1) __hip_atomic_store(lock, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
  __syncthreads();
  return 0;
}

// All-gather + GEMM (ag_gemm), the consumer side.
// This call's epoch: the local counter + 1. Any thread.
CCO_DEV int cco_fusion_ag_gemm_epoch(uint64_t win, int rank, uint64_t epochOff) {
  const FusionWin fw = FusionLoadWin(win);
  return static_cast<int>(FusionLocalLoad(FusionAddr(fw, rank, epochOff)) + 1u);
}
// The poster. Block-cooperative (only block 0's lanes 0..ws-1 but rank act):
// lane p pushes this rank's payload to peer p band by band -- the band's
// segments (rows, then scales), quiet, fence, then the band's arrival flag
// into p, system scope.
CCO_DEV int cco_fusion_ag_gemm_post(uint64_t dc, uint64_t win, int rank, int ws, int epoch,
                                    int chunks, uint64_t flagOff, int maxChunks, int queues,
                                    CCO_FUSION_SEG_PARAMS(0), CCO_FUSION_SEG_PARAMS(1)) {
  const FusionWin fw = FusionLoadWin(win);
  const int tid = threadIdx.x;
  if (blockIdx.x == 0 && tid < ws && tid != rank) {
    __threadfence_system();  // the caller wrote the rows with an ordinary kernel
    Sdma sdma{*AsDevComm(dc)};
    const int q = tid % queues;
    const uint64_t flags = FusionAddr(fw, tid, flagOff);
    for (int c = 0; c < chunks; ++c) {
      FusionPutChunk<false>(sdma, win, tid, CCO_FUSION_SEG(0), CCO_FUSION_SEG(1), c, q);
      sdma.quietQueue(tid, q);
      __threadfence_system();
      FusionSignalStore(flags + static_cast<uint64_t>(rank * maxChunks + c) * 4,
                        static_cast<uint32_t>(epoch));
    }
  }
  return 0;
}
// Tile walk: this rank's own rows first (they never wait), then (chunk, source,
// row tile, column tile) with the source rotated by rank.
CCO_DEV int cco_fusion_ag_gemm_tile_m(int t, int localTiles, int nb, int mtpc, int ws, int rank,
                                      int mtLocal) {
  if (t < localTiles) return rank * mtLocal + t / nb;
  const int rest = (t - localTiles) / nb;
  const int k = rest / mtpc;
  const int src = (rank + 1 + k % (ws - 1)) % ws;
  return src * mtLocal + (k / (ws - 1)) * mtpc + rest % mtpc;
}
CCO_DEV int cco_fusion_ag_gemm_tile_n(int t, int localTiles, int nb) {
  return (t < localTiles ? t : t - localTiles) % nb;
}
// The gate. Block-cooperative, before the tile's first A load: row tile blockM
// belongs to source blockM / mtLocal; a tile of another rank has thread 0 spin
// until its band's flag reaches the epoch, then acquire; the block meets at a
// barrier either way. Keyed by the tile, so it serves any walk -- the hook's
// (own rows first) or a GEMM's own order.
CCO_DEV int cco_fusion_ag_gemm_wait_tile(uint64_t win, int rank, int epoch, int blockM, int mtLocal,
                                         int mtpc, uint64_t flagOff, int maxChunks) {
  const int src = blockM / mtLocal;
  if (src != rank && threadIdx.x == 0) {
    const int chunk = (blockM % mtLocal) / mtpc;
    FusionSpinReach(
        FusionAddrGeneric(win, rank, flagOff) + static_cast<uint64_t>(src * maxChunks + chunk) * 4,
        static_cast<uint32_t>(epoch));
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  __syncthreads();
  return 0;
}

// All-to-all + GEMM (a2a_gemm), the consumer side.
// The poster. Block-cooperative (block 0's lanes 0..ws-1 but rank): lane p
// pushes send[p] into p's recv[rank], one put per band, each with a trailing
// remote signal on the same queue (template args: coop, local signal,
// remote signal, flags); no quiet here (cco_fusion_a2a_gemm_drain).
CCO_DEV int cco_fusion_a2a_gemm_post(uint64_t dc, uint64_t win, int rank, int ws, int chunks,
                                     int queues, CCO_FUSION_SEG_PARAMS(0),
                                     CCO_FUSION_SEG_PARAMS(1)) {
  const int tid = threadIdx.x;
  if (blockIdx.x == 0 && tid < ws && tid != rank) {
    __threadfence_system();  // the caller wrote send with an ordinary kernel
    Sdma sdma{*AsDevComm(dc)};
    const int q = tid % queues;
    for (int c = 0; c < chunks; ++c)
      FusionPutChunk<true>(sdma, win, tid, CCO_FUSION_SEG(0), CCO_FUSION_SEG(1), c, q);
  }
  return 0;
}
// Tile walk: row-major, rotated by one so block 0 takes the last tile (which
// waits for the last band anyway, so posting costs it nothing).
CCO_DEV int cco_fusion_a2a_gemm_tile_m(int t, int tiles, int nb) {
  return ((t + tiles - 1) % tiles) / nb;
}
CCO_DEV int cco_fusion_a2a_gemm_tile_n(int t, int tiles, int nb) {
  return ((t + tiles - 1) % tiles) % nb;
}
// The gate. Wave-level: every wave calls it before its first A load of a remote
// source's K segment. Spins until src's signal counter on queue qid reaches the
// snapshot + chunk + 1, then (acquire != 0) acquires.
CCO_DEV int cco_fusion_a2a_gemm_wait_band(uint64_t dc, uint64_t win, int rank, int src, int chunk,
                                          int qid, uint64_t sigBaseOff, int acquire) {
  Sdma sdma{*AsDevComm(dc)};
  const uint32_t target =
      FusionLocalLoad(FusionAddrGeneric(win, rank, sigBaseOff + static_cast<uint64_t>(src) * 4)) +
      static_cast<uint32_t>(chunk) + 1u;
  FusionSpinReach(reinterpret_cast<uint64_t>(sdma.signalSlot(src, qid)), target);
  if (acquire) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  return 0;
}
// The gate per tile (a2a_gemm's wait="tile"). Block-cooperative, before the
// tile's first A load: thread 0 waits for the tile's band from every peer, in
// the order rank+1 .. rank+ws-1, then (acquire != 0) acquires once; the block
// meets at a barrier.
CCO_DEV int cco_fusion_a2a_gemm_wait_tile(uint64_t dc, uint64_t win, int rank, int ws, int chunk,
                                          int qid, uint64_t sigBaseOff, int acquire) {
  if (threadIdx.x == 0) {
    Sdma sdma{*AsDevComm(dc)};
    for (int j = 1; j < ws; ++j) {
      const int src = (rank + j) % ws;
      const uint32_t target = FusionLocalLoad(FusionAddrGeneric(
                                  win, rank, sigBaseOff + static_cast<uint64_t>(src) * 4)) +
                              static_cast<uint32_t>(chunk) + 1u;
      FusionSpinReach(reinterpret_cast<uint64_t>(sdma.signalSlot(src, qid)), target);
    }
    if (acquire) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  __syncthreads();
  return 0;
}
// The poster's deferred quiet, after block 0's own tile. Block-cooperative.
CCO_DEV int cco_fusion_a2a_gemm_drain(uint64_t dc, int rank, int ws, int queues) {
  const int tid = threadIdx.x;
  if (blockIdx.x == 0 && tid < ws && tid != rank) {
    Sdma sdma{*AsDevComm(dc)};
    sdma.quietQueue(tid, tid % queues);
  }
  return 0;
}
