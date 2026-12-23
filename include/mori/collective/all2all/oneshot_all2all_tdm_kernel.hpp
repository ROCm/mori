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

// One-shot all-to-all whose bytes move through the TDM engine; it never touches an SDMA queue.
// gfx125x only: like allreduce/twoshot_tdm_kernel.hpp, it is reached from inside the arch guard in
// ccl_kernels.hip.
//
// Chunk p of `input` (elementCount elements) goes to rank p, at offset myPe * elementCount of that
// rank's result. Where the result ends up is fixed per handle by python/mori/ccl/collective.py:
//   output set   in the caller's output. Every rank writes its chunks into half (call % 2) of each
//                peer's output transit buffer and its own chunk straight into output. A warp
//                raises a tile's word on the receiver as soon as the tile is out, and a warp whose
//                own tiles are out copies tiles whose word is up from the half into output, so
//                the copy overlaps the push (detail::CclTdmA2aCopyOverlapped). Consecutive calls
//                write different halves, so nobody waits for a peer before writing. Calls of at
//                least kCclTdmA2aCopyAfterPushMinBytes a rank push every tile first, raise one
//                word per (peer, block) and copy afterwards (detail::CclTdmA2aCopyAfterPush).
//                If every rank registered its output (outputMemObj), those calls land in the
//                peers' outputs directly, after the start handshake of the next entry, and
//                nothing is copied.
//   output null  at the start of the output transit buffer, which the caller reads after the
//                kernel. Block 0 exchanges a start token with every peer and then lets the other
//                blocks go, so a rank writes into a peer only once the peer has started the call,
//                which means the peer is done with the previous result.
// Calls for which collective.py sets llElems skip all of the below and move as LL128 lines
// (detail::CclTdmA2aLl128): every rank stores its chunks into the LL128 area of each peer's output
// transit buffer, and every rank polls its own area and writes what lands into the result, in
// either mode. Such a call raises no word and exchanges no token.
//
// Every rank deals the tiles to its blocks the same way, and a tile's destination does not depend
// on the sender, so the tiles that block b of rank s writes into rank r are the ones block b of
// rank r has to see land. Completion therefore never gathers a rank's blocks. With output null it
// goes block to block: a block that wrote anything fences its writes and raises its word on every
// peer, and a block with tiles landing here waits for the same block's word from every peer. With
// output set it goes tile by tile, and every rank waits for at least one tile from every peer,
// which is what lets call g + 1 write without waiting: a peer that has raised a word for call g
// has started call g, so it is done with call g - 1, the last call to read the half that call
// g + 1 writes.
//
// Every value below only grows, so nothing is cleared after a call and a slow rank cannot miss one.
//   words     u64 that collective.py reserves past the caller's room in each rank's output transit
//             buffer and zeroes. Output set: npes x tileStride of them, kCclTdmA2aWordGap apart,
//             where tileStride is the number of tiles in halfElems / npes elements; word
//             s * tileStride + t is the last call in which rank s finished writing tile t of its
//             chunk here. Output null: npes x gridDim.x; word s * gridDim.x + b is the last call in
//             which block b of rank s finished writing here.
//   flags[s]  in the host class's npes u64 flags, output null only: the last call rank s started.
//   sync      a per-handle array in ordinary device memory, allocated zeroed by collective.py: the
//             last call of each block, from which the block reads its call number, and a go word
//             that block 0 sets to g once every peer has started call g (output null).
// Exchanging a word with every peer costs a block a fence, so with output null only the blocks that
// have tiles to send or to receive take part.

#include <hip/amd_detail/amd_gfx1250_TDM.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "mori/collective/allreduce/twoshot_sdma_kernel.hpp"
#include "mori/collective/allreduce/twoshot_tdm_kernel.hpp"
#include "mori/collective/ccl_kernel_args.hpp"
#include "mori/shmem/shmem.hpp"

namespace mori {
namespace collective {

// Tile geometry, in 4-byte elements: 1 KiB rows like the AllReduce tiles, 16 rows, 16 KiB a warp.
// MUST AGREE WITH _TDM_A2A_TILE_BYTES in python/mori/ccl/collective.py, which reserves this much
// LDS per warp; reserving less is an LDS overrun.
#define MORI_CCL_TDM_A2A_TILE_W 256
#define MORI_CCL_TDM_A2A_TILE_H 16
#define MORI_CCL_TDM_A2A_TILE_ELEMS (MORI_CCL_TDM_A2A_TILE_W * MORI_CCL_TDM_A2A_TILE_H)
#define MORI_CCL_TDM_A2A_TILE_BYTES (MORI_CCL_TDM_A2A_TILE_ELEMS * 4)

// Layout of sync, in u64 words. MUST AGREE WITH _TDM_A2A_SYNC_WORDS and _TDM_A2A_MAX_BLOCKS in
// python/mori/ccl/collective.py: the grid may exceed neither the block slots nor the words that
// collective.py reserves.
#define MORI_CCL_TDM_A2A_MAX_BLOCKS 128
#define MORI_CCL_TDM_A2A_SYNC_GO MORI_CCL_TDM_A2A_MAX_BLOCKS
// Two masks block 0 leaves for the other blocks before the go word, registered outputs only.
#define MORI_CCL_TDM_A2A_SYNC_MASKS (MORI_CCL_TDM_A2A_MAX_BLOCKS + 1)
// The counter from which the warps of every block take the last items of a push, under the call
// number; block 0 resets it before the go word. Registered outputs only.
#define MORI_CCL_TDM_A2A_SYNC_CURSOR (MORI_CCL_TDM_A2A_MAX_BLOCKS + 3)
// The ranks whose registered scratch this rank writes, one bit a rank, under the call number
// like the two masks; block 0 leaves it for the other blocks before the go word.
#define MORI_CCL_TDM_A2A_SYNC_SCRATCH (MORI_CCL_TDM_A2A_MAX_BLOCKS + 4)
// How many tiles of each part of the last ones have gone out (CclTdmA2aCopyWhilePush), a word a
// part.
#define MORI_CCL_TDM_A2A_SYNC_TAIL (MORI_CCL_TDM_A2A_MAX_BLOCKS + 5)
#define MORI_CCL_TDM_A2A_TAIL_PARTS 8
#define MORI_CCL_TDM_A2A_SYNC_WORDS (MORI_CCL_TDM_A2A_SYNC_TAIL + MORI_CCL_TDM_A2A_TAIL_PARTS)

// The SDMA kernel's arguments plus what the host class does not own. MUST AGREE WITH _launch_tdm
// in python/mori/ccl/collective.py, which copies the 72 bytes prepare_sync fills and writes the
// rest after them.
struct CclTdmAll2allArgs {
  CclAll2allArgs<uint32_t> base;
  uint64_t* sync;
  // The caller's output, or nullptr to leave the result in the output transit buffer.
  void* output;
  // 4-byte elements from the start of one half of the output transit buffer to the next.
  uint64_t halfElems;
  // 4-byte elements from the start of the output transit buffer to the words, an even number.
  uint64_t wordsElems;
  // 4-byte elements from the start of the output transit buffer to the LL128 area, a multiple of
  // 128, or 0 to move the call through TDM.
  uint64_t llElems;
  // 4-byte elements from the start of one half of the LL128 area to the next, a multiple of 128.
  uint64_t llHalfElems;
  // The symmetric object of the registration `output` belongs to
  // (All2allSdma::register_output_buffer), through which this rank reaches the buffers the peers
  // registered in the same collective call; a null object when output is not registered.
  application::SymmMemObjPtr outputMemObj;
  // Bit 0: the peers reach this rank's output through their object (false when the runtime could
  // not export it). Bit 1: the handle has registered outputs, which every rank knows alike and
  // which turns the start handshake on for large calls. Bits 2 up: the number of the
  // registration output belongs to, 0 if none. Bit 56: only the start tokens are exchanged.
  // Bit 57: a reduce-scatter. Bit 59: the peers reach this rank's scratch.
  // Bits 60-61: an all-reduce of that kind (1 = 32-bit integers, 2 = float32). Bit 63: an
  // all-gather.
  uint64_t outputReg;
  // All-reduce only: the symmetric object of the scratch the handle registered, ordinary
  // device memory the peers push the chunks to be summed into; a null object otherwise.
  application::SymmMemObjPtr scratchMemObj;
};
static_assert(offsetof(CclTdmAll2allArgs, sync) == 72, "collective.py writes sync at byte 72");
static_assert(offsetof(CclTdmAll2allArgs, output) == 80, "collective.py writes output at byte 80");
static_assert(offsetof(CclTdmAll2allArgs, halfElems) == 88,
              "collective.py writes halfElems at byte 88");
static_assert(offsetof(CclTdmAll2allArgs, wordsElems) == 96,
              "collective.py writes wordsElems at byte 96");
static_assert(offsetof(CclTdmAll2allArgs, llElems) == 104,
              "collective.py writes llElems at byte 104");
static_assert(offsetof(CclTdmAll2allArgs, llHalfElems) == 112,
              "collective.py writes llHalfElems at byte 112");
static_assert(offsetof(CclTdmAll2allArgs, outputMemObj) == 120,
              "collective.py writes outputMemObj at byte 120");
static_assert(offsetof(CclTdmAll2allArgs, outputReg) == 136,
              "collective.py writes outputReg at byte 136");
static_assert(offsetof(CclTdmAll2allArgs, scratchMemObj) == 144,
              "collective.py writes scratchMemObj at byte 144");
static_assert(sizeof(CclTdmAll2allArgs) == 160, "collective.py packs 160 bytes");

namespace detail {

// Bytes a rank of a call of chunk4 four-byte elements a chunk, for comparing with a size from which
// calls go another way: with what the ranks do not divide, so that a call of 64 MiB on 3 ranks, a
// few bytes less, goes the way of 64 MiB. MUST AGREE WITH _tdm_reach in
// python/mori/ccl/collective.py.
__device__ __forceinline__ uint64_t CclTdmA2aReach(uint32_t chunk4, uint32_t np) {
  return (static_cast<uint64_t>(chunk4) + 1) * 4 * np - 1;
}

// Counts and offsets of 4-byte elements are 32-bit in the kernels below. The target has no
// 64-bit division: one is a few hundred instructions, a tenth of a microsecond, and a warp
// takes dozens to find its tiles. collective.py keeps every buffer a kernel indexes below 2^32
// elements.

// CclTdmIssueLoad at system scope (bits 3-4 of the builtin's last operand, as on the stores): the
// load sees what another GPU stored. Every load of this file is one, the landing memory being
// what most of them read; it costs nothing over the plain load.
__device__ __forceinline__ void CclTdmIssueLoadSys(uint32_t* ldsTile, const uint32_t* src,
                                                   const gfx1250_TDM_GROUP1& g1) {
  typedef int _v4i __attribute__((ext_vector_type(4)));
  typedef int _v8i __attribute__((ext_vector_type(8)));
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr(reinterpret_cast<uintptr_t>(ldsTile));
  g0.globalAddr(reinterpret_cast<uintptr_t>(src));
  _v4i z4{0, 0, 0, 0};
  _v8i z8{0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_load_to_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8, 0x18);
}

// Whether the lanes, and not the engine alone, read any of what the peers stored in a call of
// chunk4 elements a chunk into `out`, the regions of the landing memory `region` elements apart
// (0 where the chunks land one after the other). The lanes take what TDM does not: the rest of a
// chunk that is not whole pairs of rows, everything when an address is off 128 bytes, and the
// pieces of a reduce once there are more ranks than a tile has pairs of rows. Their loads need
// an acquire at system scope first, which is not cheap; the engine's loads carry the scope.
__device__ __forceinline__ bool CclTdmA2aLanesRead(uint32_t chunk4, const uint32_t* out,
                                                   uint32_t region, uint32_t np) {
  return chunk4 % (2 * MORI_CCL_TDM_A2A_TILE_W) != 0 ||
         (reinterpret_cast<uintptr_t>(out) & 127) != 0 || ((region * 4) & 127) != 0 ||
         np > MORI_CCL_TDM_A2A_TILE_H / 2;
}

// What TDM takes of a copy of n four-byte elements whose addresses are off 128 bytes, or off
// each other. The engine wants both of its addresses in memory on a 128 B boundary, but the tile
// in LDS may start anywhere: storeElems elements, rows of 128 bytes, go from where element
// storeAt is in the tile to dst + storeAt, a boundary of the destination, and loadElems of them
// from src + loadAt, the boundary of the source at or before that element, to the start of the
// tile; both a whole number of pairs of rows, which the engine moves as two long rows (many
// short ones are a third slower). storeElems is 0 when there would be less than two rows.
// The lanes copy the elements before storeAt and those after the rows stored; what of them is
// in the tile they take from there (CclTdmA2aShiftedElem).
//   The load takes two rows more than the store when the two are off each other. A caller that
// may read `before` elements ahead of src and `after` behind src + n, and whose tile in LDS is
// kCclTdmA2aTileSlack elements longer than n, has them loaded from there: a tile inside a chunk
// whose destination sits on a boundary then goes through the engine whole. Without that the
// load stays inside the n elements: storeAt is two rows on when the boundary of the source is
// ahead of src, and two rows fewer are stored when the load would end behind src + n. The lanes
// copy fewer than 96 elements before storeAt and fewer than 128 after the rows stored.
struct CclTdmA2aShifted {
  int32_t loadAt;
  uint32_t loadElems;
  uint32_t storeAt;
  uint32_t storeElems;
};
constexpr uint32_t kCclTdmRowElems = 32;
constexpr uint32_t kCclTdmA2aTileSlack = 3 * kCclTdmRowElems;
__device__ __forceinline__ CclTdmA2aShifted CclTdmA2aPlanShifted(const uint32_t* dst,
                                                                 const uint32_t* src, uint32_t n,
                                                                 uint32_t before = 0,
                                                                 uint32_t after = 0) {
  CclTdmA2aShifted p{0, 0, 0, 0};
  const uintptr_t d = reinterpret_cast<uintptr_t>(dst);
  const uintptr_t s = reinterpret_cast<uintptr_t>(src);
  if (((d | s) & 3) != 0) return p;
  constexpr uint32_t kRow = kCclTdmRowElems;
  constexpr uint32_t kPair = 2 * kRow;
  const uint32_t first = (kRow - (static_cast<uint32_t>(d >> 2) & (kRow - 1))) & (kRow - 1);
  // How far the element on the destination's first boundary is past a boundary of the source.
  const uint32_t back = (static_cast<uint32_t>(s >> 2) + first) & (kRow - 1);
  const uint32_t at = back > first + before ? first + kPair : first;
  if (n < at + kPair) return p;
  uint32_t stored = (n - at) & ~(kPair - 1);
  if (back != 0 && at + stored + kPair - back > n + after) {
    // The two rows more that the load takes would end behind what may be read: two rows less.
    if (stored < 2 * kPair) return p;
    stored -= kPair;
  }
  p.loadAt = static_cast<int32_t>(at) - static_cast<int32_t>(back);
  p.loadElems = back != 0 ? stored + kPair : stored;
  p.storeAt = at;
  p.storeElems = stored;
  return p;
}

// The shape of `elems` elements, whole rows of 128 bytes, for the engine: two long rows when
// that many are even, which the engine moves faster than many short ones.
__device__ __forceinline__ gfx1250_TDM_GROUP1 CclTdmA2aShapeShifted(uint32_t elems) {
  const uint32_t rows = elems / kCclTdmRowElems;
  return (rows & 1U) == 0
             ? CclTdmShape2D(static_cast<int>(elems / 2), 2)
             : CclTdmShape2D(static_cast<int>(kCclTdmRowElems), static_cast<int>(rows));
}

// Element e of the source of a copy planned as p, once its load is through.
__device__ __forceinline__ uint32_t CclTdmA2aShiftedElem(const CclTdmA2aShifted& p,
                                                         const uint32_t* src,
                                                         const uint32_t* ldsTile, uint32_t e) {
  const uint32_t q = e - static_cast<uint32_t>(p.loadAt);
  return q < p.loadElems ? ldsTile[q] : src[e];
}

// Where in its tile a warp loads what CclTdmA2aPlanShifted planned as p: such that the store,
// which starts p.storeAt - p.loadAt elements into the load, starts on a row of the LDS. A store
// whose LDS address is off the rows crosses the link about a fifth slower (3704 us against 3107
// for 1 GiB a rank on four ranks at 0.25 MiB/us a GPU); a load so placed costs under 1 %.
__device__ __forceinline__ uint32_t* CclTdmA2aShiftedLds(const CclTdmA2aShifted& p,
                                                         uint32_t* ldsTile) {
  const uint32_t back = p.storeAt - static_cast<uint32_t>(p.loadAt);
  return back != 0 ? ldsTile + (kCclTdmRowElems - back) : ldsTile;
}

// How many elements p is past a boundary of 128 bytes. A tile that is held this far into its
// place in the LDS has the rows of p on rows of the LDS, which is what a store to p across the
// link wants (see CclTdmA2aShiftedLds); the place has kCclTdmA2aTileSlack elements for it.
__device__ __forceinline__ uint32_t CclTdmRowPhase(const uint32_t* p) {
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) >> 2) & (kCclTdmRowElems - 1);
}

// Whether the lanes of CclTdmA2aWarpCopy read any of src in memory, the tile aside. If src is
// what another GPU stored, those reads need an acquire at system scope first.
__device__ __forceinline__ bool CclTdmA2aCopyLanesReadSrc(const uint32_t* dst, const uint32_t* src,
                                                          uint32_t n, bool shifted = true,
                                                          uint32_t before = 0, uint32_t after = 0) {
  const uintptr_t addrBits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
  if ((addrBits & 127) == 0 && n / MORI_CCL_TDM_A2A_TILE_W >= 2) {
    return n % MORI_CCL_TDM_A2A_TILE_W != 0;
  }
  const CclTdmA2aShifted p = CclTdmA2aPlanShifted(dst, src, n, before, after);
  if (!shifted || p.storeElems == 0) return true;
  // What the lanes copy that is not in the tile: ahead of what was loaded, or behind it.
  return p.loadAt > 0 ||
         (p.storeAt + p.storeElems < n && static_cast<uint32_t>(p.loadAt) + p.loadElems < n);
}

// One warp copies n <= MORI_CCL_TDM_A2A_TILE_ELEMS four-byte elements from src to dst through its
// LDS tile. TDM takes whole rows, at least two of them (the EP planner in
// src/ops/dispatch_combine_v2/tdm_align.hpp never issues a one-row shape either): rows of the
// tile's width when both addresses sit on a 128 B boundary, else what CclTdmA2aPlanShifted
// finds. The lanes copy the rest.
__device__ __forceinline__ void CclTdmA2aWarpCopy(uint32_t* dst, const uint32_t* src, uint32_t n,
                                                  uint32_t* ldsTile, int laneId, int waveSize,
                                                  bool shifted = true, uint32_t before = 0,
                                                  uint32_t after = 0) {
  uint32_t done = 0;
  const uintptr_t addrBits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
  const int rows = static_cast<int>(n / MORI_CCL_TDM_A2A_TILE_W);
  if ((addrBits & 127) == 0 && rows >= 2) {
    const gfx1250_TDM_GROUP1 g1 = CclTdmShape2D(MORI_CCL_TDM_A2A_TILE_W, rows);
    CclTdmIssueLoadSys(ldsTile, src, g1);
    __builtin_amdgcn_s_wait_tensorcnt(0);
    CclTdmIssueStore(dst, ldsTile, g1);
    __builtin_amdgcn_s_wait_tensorcnt(0);
    done = static_cast<uint32_t>(rows) * MORI_CCL_TDM_A2A_TILE_W;
  } else if (shifted) {
    const CclTdmA2aShifted p = CclTdmA2aPlanShifted(dst, src, n, before, after);
    if (p.storeElems != 0) {
      uint32_t* const lds = CclTdmA2aShiftedLds(p, ldsTile);
      CclTdmIssueLoadSys(lds, src + p.loadAt, CclTdmA2aShapeShifted(p.loadElems));
      __builtin_amdgcn_s_wait_tensorcnt(0);
      CclTdmIssueStore(dst + p.storeAt, lds + (p.storeAt - p.loadAt),
                       CclTdmA2aShapeShifted(p.storeElems));
      for (uint32_t e = laneId; e < p.storeAt; e += waveSize) {
        dst[e] = CclTdmA2aShiftedElem(p, src, lds, e);
      }
      for (uint32_t e = p.storeAt + p.storeElems + laneId; e < n; e += waveSize) {
        dst[e] = CclTdmA2aShiftedElem(p, src, lds, e);
      }
      __builtin_amdgcn_s_wait_tensorcnt(0);
      return;
    }
  }
  for (uint32_t i = done + laneId; i < n; i += waveSize) dst[i] = src[i];
}

// CclTdmA2aWarpCopy with system scope on every store; on the TDM store that is bits 3-4 of the
// builtin's last operand. Returns whether the lanes stored any of it.
__device__ __forceinline__ bool CclTdmA2aWarpCopySys(uint32_t* dst, const uint32_t* src, uint32_t n,
                                                     uint32_t* ldsTile, int laneId, int waveSize,
                                                     bool shifted = true, uint32_t before = 0,
                                                     uint32_t after = 0) {
  typedef int _v4i __attribute__((ext_vector_type(4)));
  typedef int _v8i __attribute__((ext_vector_type(8)));
  constexpr int kCpolScopeSys = 0x18;
  uint32_t done = 0;
  const uintptr_t addrBits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
  const int rows = static_cast<int>(n / MORI_CCL_TDM_A2A_TILE_W);
  if ((addrBits & 127) == 0 && rows >= 2) {
    const gfx1250_TDM_GROUP1 g1 = CclTdmShape2D(MORI_CCL_TDM_A2A_TILE_W, rows);
    CclTdmIssueLoadSys(ldsTile, src, g1);
    __builtin_amdgcn_s_wait_tensorcnt(0);
    gfx1250_TDM_GROUP0 g0;
    g0.ldsAddr(reinterpret_cast<uintptr_t>(ldsTile));
    g0.globalAddr(reinterpret_cast<uintptr_t>(dst));
    _v4i z4{0, 0, 0, 0};
    _v8i z8{0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_store_from_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8, kCpolScopeSys);
    __builtin_amdgcn_s_wait_tensorcnt(0);
    done = static_cast<uint32_t>(rows) * MORI_CCL_TDM_A2A_TILE_W;
  } else if (shifted) {
    const CclTdmA2aShifted p = CclTdmA2aPlanShifted(dst, src, n, before, after);
    if (p.storeElems != 0) {
      uint32_t* const lds = CclTdmA2aShiftedLds(p, ldsTile);
      CclTdmIssueLoadSys(lds, src + p.loadAt, CclTdmA2aShapeShifted(p.loadElems));
      __builtin_amdgcn_s_wait_tensorcnt(0);
      const gfx1250_TDM_GROUP1 g1 = CclTdmA2aShapeShifted(p.storeElems);
      gfx1250_TDM_GROUP0 g0;
      g0.ldsAddr(reinterpret_cast<uintptr_t>(lds + (p.storeAt - p.loadAt)));
      g0.globalAddr(reinterpret_cast<uintptr_t>(dst + p.storeAt));
      _v4i z4{0, 0, 0, 0};
      _v8i z8{0, 0, 0, 0, 0, 0, 0, 0};
      __builtin_amdgcn_tensor_store_from_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8,
                                             kCpolScopeSys);
      for (uint32_t e = laneId; e < p.storeAt; e += waveSize) {
        __scoped_atomic_store_n(dst + e, CclTdmA2aShiftedElem(p, src, lds, e), __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_SYSTEM);
      }
      for (uint32_t e = p.storeAt + p.storeElems + laneId; e < n; e += waveSize) {
        __scoped_atomic_store_n(dst + e, CclTdmA2aShiftedElem(p, src, lds, e), __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_SYSTEM);
      }
      __builtin_amdgcn_s_wait_tensorcnt(0);
      return p.storeElems < n;
    }
  }
  for (uint32_t i = done + laneId; i < n; i += waveSize) {
    __scoped_atomic_store_n(dst + i, src[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
  return done < n;
}

// A chunk goes in tiles of one size, whole pairs of rows, and where it lands may be off 128
// bytes. A tile then takes the elements from the first boundary of the destination in it up to
// the first one behind it, `lo` to `hi` counted from the tile's first element: it starts and
// ends where the engine does, and the lanes copy nothing between two tiles. The first tile has
// the elements before its boundary as well and the last ends with the chunk. `to` is where the
// tile lands, `off` the elements of the chunk before it and `after` those behind it.
//   The sender and the receiver that copies the tile on find the same span, the landing memory
// starting on a page for both: what a warp stores as tile t is what a warp copies as tile t.
__device__ __forceinline__ void CclTdmA2aTileSpan(const uint32_t* to, uint32_t n, uint32_t off,
                                                  uint32_t after, uint32_t* lo, uint32_t* hi) {
  const uint32_t first =
      (kCclTdmRowElems -
       (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(to) >> 2) & (kCclTdmRowElems - 1))) &
      (kCclTdmRowElems - 1);
  *lo = off == 0 ? 0 : (first < n ? first : n);
  *hi = n + (first < after ? first : after);
}

// Sends the tile of n elements at `off` of a chunk of chunk4 elements, src and dst being the
// chunk's first element on either side: the tile's span through CclTdmA2aWarpCopySys, whose
// load may start in the tile before and end in the one behind. Returns whether the lanes stored
// any of it.
__device__ __forceinline__ bool CclTdmA2aPushTile(uint32_t* dst, const uint32_t* src, uint32_t off,
                                                  uint32_t n, uint32_t chunk4, uint32_t* ldsTile,
                                                  int laneId, int waveSize) {
  uint32_t lo = 0;
  uint32_t hi = n;
  CclTdmA2aTileSpan(dst + off, n, off, chunk4 - off - n, &lo, &hi);
  if (hi == lo) return false;
  return CclTdmA2aWarpCopySys(dst + off + lo, src + off + lo, hi - lo, ldsTile, laneId, waveSize,
                              true, off + lo, chunk4 - off - hi);
}

// Copies the tile CclTdmA2aPushTile sent to `land` on into dst, both the chunk's first element.
// With `acquire`, the lanes' reads of what landed are preceded by the acquire they need.
__device__ __forceinline__ void CclTdmA2aTakeTile(uint32_t* dst, const uint32_t* land, uint32_t off,
                                                  uint32_t n, uint32_t chunk4, uint32_t* ldsTile,
                                                  int laneId, int waveSize, bool acquire) {
  uint32_t lo = 0;
  uint32_t hi = n;
  CclTdmA2aTileSpan(land + off, n, off, chunk4 - off - n, &lo, &hi);
  if (hi == lo) return;
  if (acquire && CclTdmA2aCopyLanesReadSrc(dst + off + lo, land + off + lo, hi - lo)) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
  CclTdmA2aWarpCopy(dst + off + lo, land + off + lo, hi - lo, ldsTile, laneId, waveSize);
}

__device__ __forceinline__ void CclTdmA2aWaitPeer(const uint64_t* flag, uint64_t token, int myPe,
                                                  int peer) {
  int spin = 0;
  bool warned = false;
  while (LoadControlFlag(flag) < token) {
    if (++spin > 100000000 && !warned) {
      printf("PE %d: TdmAll2all timeout waiting for peer %d (token %llu)\n", myPe, peer,
             static_cast<unsigned long long>(token));
      warned = true;
    }
  }
}

// Relaxed polls and one acquire after the last.
__device__ __forceinline__ void CclTdmA2aWaitLocal(const uint64_t* word, uint64_t value, int myPe,
                                                   const char* what) {
  int spin = 0;
  bool warned = false;
  while (__scoped_atomic_load_n(word, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < value) {
    if (++spin > 100000000 && !warned) {
      printf("PE %d: TdmAll2all timeout waiting for %s (call %llu)\n", myPe, what,
             static_cast<unsigned long long>(value));
      warned = true;
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// LL128: a 128-byte line holds 120 payload bytes and, in its last 8, the number of the call it
// belongs to. A receiver that reads its own call number in every line of a unit knows the unit's
// payload is this call's, so the path needs no fence and no word. One wave32 store of 16 bytes a
// lane fills a 512-byte unit of 4 lines and 480 payload bytes: lane l writes slot l % 8 of line
// l / 8, and slot 7 carries 8 payload bytes and the call number. This relies on a peer seeing a
// line that one store wrote either whole or not at all.
constexpr uint32_t kCclLlUnitBytes = 512;
constexpr uint32_t kCclLlLinePayload = 120;
constexpr uint32_t kCclLlUnitPayload = 480;
typedef int CclLlV4i __attribute__((ext_vector_type(4)));

// Eight bytes at byte h (a multiple of 8) of a chunk of `limit` bytes (a multiple of 4), zeros past
// its end. al8: the chunk starts on an 8-byte boundary.
__device__ __forceinline__ uint2 CclLlLoad8(const char* src, uint32_t h, uint32_t limit, bool al8) {
  if (h + 8 <= limit) {
    if (al8) return *reinterpret_cast<const uint2*>(src + h);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(src + h);
    return make_uint2(p[0], p[1]);
  }
  if (h < limit) return make_uint2(*reinterpret_cast<const uint32_t*>(src + h), 0u);
  return make_uint2(0u, 0u);
}

__device__ __forceinline__ void CclLlStore8(char* dst, uint32_t h, uint2 v, uint32_t limit,
                                            bool al8) {
  if (h + 8 <= limit) {
    if (al8) {
      *reinterpret_cast<uint2*>(dst + h) = v;
    } else {
      uint32_t* p = reinterpret_cast<uint32_t*>(dst + h);
      p[0] = v.x;
      p[1] = v.y;
    }
  } else if (h < limit) {
    *reinterpret_cast<uint32_t*>(dst + h) = v.x;
  }
}

// The whole call as LL128 lines, wave32 only. Rank s's lines for call c sit in half c & 1 of every
// receiver's LL128 area (llOffBytes is this call's half), unit u of its chunk at byte
// (s * units + u) * 512 of the half. A rank stores call c + 2 into a half only after finishing
// call c + 1, which needed every peer to have started call c + 1 and so to be done reading call c
// out of that half; a TDM call in between orders it the same way, as it too waits for every peer.
// The area holds nothing but lines and is zeroed before the first call, so a line left there by an
// earlier call always shows an older call number. Warp `warp` takes every totalWarps-th pair from
// itself on, sending and then receiving: pair (k, u) is unit u of the chunk for rank myPe + 1 + k
// and of the chunk from rank myPe - 1 - k.
__device__ __forceinline__ void CclTdmA2aLl128(
    int myPe, int npes, const void* input, void* result,
    const application::SymmMemObjPtr& outputTransitMemObj, uint32_t chunkBytes, uint64_t call,
    uint32_t llOffBytes, uint32_t warp, uint32_t totalWarps, int laneId, int waveSize,
    uint32_t srcStrideBytes) {
  const uint32_t units = (chunkBytes + kCclLlUnitPayload - 1) / kCclLlUnitPayload;
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  const uint32_t pairs = (np - 1) * units;
  const int lp = laneId & 7;
  const uint32_t laneOff =
      static_cast<uint32_t>(laneId >> 3) * kCclLlLinePayload + static_cast<uint32_t>(lp) * 16;
  const char* const in8 = static_cast<const char*>(input);
  char* const out8 = static_cast<char*>(result);
  const bool inAl8 = ((reinterpret_cast<uintptr_t>(input) | chunkBytes) & 7) == 0;
  const bool outAl8 = ((reinterpret_cast<uintptr_t>(result) | chunkBytes) & 7) == 0;

  for (uint32_t i = warp; i < pairs; i += totalWarps) {
    const uint32_t k = i / units;
    const uint32_t u = i - k * units;
    const uint32_t dest = (me + 1 + k) % np;
    const char* const src = in8 + dest * srcStrideBytes;
    const uint32_t h = u * kCclLlUnitPayload + laneOff;
    const uint2 a = CclLlLoad8(src, h, chunkBytes, inAl8);
    const uint2 b = lp == 7
                        ? make_uint2(static_cast<uint32_t>(call), static_cast<uint32_t>(call >> 32))
                        : CclLlLoad8(src, h + 8, chunkBytes, inAl8);
    char* const dst =
        reinterpret_cast<char*>(outputTransitMemObj->GetAs<uint8_t*>(static_cast<int>(dest))) +
        llOffBytes + (me * units + u) * kCclLlUnitBytes + static_cast<uint32_t>(laneId) * 16;
    *reinterpret_cast<uint4*>(dst) = make_uint4(a.x, a.y, b.x, b.y);
  }

  {
    const uint32_t chunk4 = chunkBytes / 4;
    const uint32_t* const s4 = reinterpret_cast<const uint32_t*>(in8 + me * srcStrideBytes);
    uint32_t* const d4 = reinterpret_cast<uint32_t*>(out8 + me * chunkBytes);
    const bool al16 =
        ((reinterpret_cast<uintptr_t>(s4) | reinterpret_cast<uintptr_t>(d4)) & 15) == 0;
    const uint32_t per = static_cast<uint32_t>(waveSize) * 4;
    for (uint32_t j = warp * per; j < chunk4; j += totalWarps * per) {
      const uint32_t e = j + static_cast<uint32_t>(laneId) * 4;
      if (al16 && e + 4 <= chunk4) {
        *reinterpret_cast<uint4*>(d4 + e) = *reinterpret_cast<const uint4*>(s4 + e);
      } else {
        for (uint32_t q = e; q < e + 4 && q < chunk4; ++q) d4[q] = s4[q];
      }
    }
  }

  const char* const land =
      reinterpret_cast<const char*>(outputTransitMemObj->localPtr) + llOffBytes;
  for (uint32_t i = warp; i < pairs; i += totalWarps) {
    const uint32_t k = i / units;
    const uint32_t u = i - k * units;
    const uint32_t srcPe = (me + np - 1 - k) % np;
    const CclLlV4i* const p = reinterpret_cast<const CclLlV4i*>(
        land + (srcPe * units + u) * kCclLlUnitBytes + static_cast<uint32_t>(laneId) * 16);
    CclLlV4i x;
    int spin = 0;
    bool warned = false;
    while (true) {
      asm volatile("" ::: "memory");
      x = __builtin_nontemporal_load(p);
      const uint64_t seen =
          (static_cast<uint64_t>(static_cast<uint32_t>(x.w)) << 32) | static_cast<uint32_t>(x.z);
      if (__ballot(lp == 7 && seen != call) == 0ull) break;
      if (++spin > 100000000 && !warned) {
        if (laneId == 0) {
          printf("PE %d: TdmAll2all timeout waiting for LL128 lines from peer %d (call %llu)\n",
                 myPe, static_cast<int>(srcPe), static_cast<unsigned long long>(call));
        }
        warned = true;
      }
    }
    char* const dst = out8 + srcPe * chunkBytes;
    const uint32_t h = u * kCclLlUnitPayload + laneOff;
    CclLlStore8(dst, h, make_uint2(static_cast<uint32_t>(x.x), static_cast<uint32_t>(x.y)),
                chunkBytes, outAl8);
    if (lp != 7) {
      CclLlStore8(dst, h + 8, make_uint2(static_cast<uint32_t>(x.z), static_cast<uint32_t>(x.w)),
                  chunkBytes, outAl8);
    }
  }
}

// With output set, consecutive words of a peer sit this many u64 apart, so no two share a 128-byte
// line. MUST AGREE WITH _TDM_A2A_WORD_GAP_BYTES in python/mori/ccl/collective.py, which reserves
// the words.
constexpr uint32_t kCclTdmA2aWordGap = 32;

// CclTdmIssueStore at system scope.
__device__ __forceinline__ void CclTdmIssueStoreSys(uint32_t* dst, uint32_t* ldsTile,
                                                    const gfx1250_TDM_GROUP1& g1) {
  typedef int _v4i __attribute__((ext_vector_type(4)));
  typedef int _v8i __attribute__((ext_vector_type(8)));
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr(reinterpret_cast<uintptr_t>(ldsTile));
  g0.globalAddr(reinterpret_cast<uintptr_t>(dst));
  _v4i z4{0, 0, 0, 0};
  _v8i z8{0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_store_from_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8, 0x18);
}

// Lines: a tile goes to a peer as 128-byte lines of 120 bytes of data and, in the last 8, the
// stamp of the call, as the LL128 lines do. A line is written whole, so a receiver that finds
// the stamp in every line of a tile has the tile, and nobody has to tell it: the sender neither
// waits for its store to be through before it says so nor says so, which is a round trip to the
// other GPU less, a third of a small call. The stamp is a 64-bit mix of the call number: what
// lies in the landing memory from other calls, lines or not, is not it.
//   The engine does the packing. Rows of 32 elements that start 30 apart in memory land one
// after the other in LDS, each with two elements of the next row behind its 30; the lanes put the
// stamp there. The receiver loads the lines, checks the stamps in LDS, puts the two elements of
// the next row back behind each row and stores the rows 30 apart again, so that where two rows
// overlap they write the same. The rows need not start on 128 bytes. What is left of a chunk
// behind its whole rows goes by the lanes.
// The engine takes a row at a time and a line is a row, eight times as many as a tile has
// otherwise: from this many bytes a rank on they cost more than the round trip they save.
constexpr uint32_t kCclTdmA2aLinesMaxBytes = 8ULL << 20;
constexpr uint32_t kCclLineData = 30;
constexpr uint32_t kCclLineElems = 32;
constexpr uint32_t kCclLineTile = MORI_CCL_TDM_A2A_TILE_ELEMS / kCclLineElems;
// The last line of a tile holds two elements only, the ones the stamp of the line before
// replaced: the engine then takes every row of a whole tile, on both sides.
constexpr uint32_t kCclLineTileData = (kCclLineTile - 1) * kCclLineData + 2;

__device__ __forceinline__ uint64_t CclTdmA2aStamp(uint64_t call) {
  return (call * 0x9E3779B97F4A7C15ULL) ^ 0xC3A5C85C97CB3127ULL;
}

// Rows of kCclLineElems elements that start kCclLineData apart in memory.
__device__ __forceinline__ gfx1250_TDM_GROUP1 CclTdmShapeLines(int rows) {
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(2);
  g1.tensorDim0(static_cast<int>(kCclLineElems));
  g1.tensorDim1(rows);
  g1.tensorDim0Stride(static_cast<uint32_t>(kCclLineData));
  g1.tensorDim1Stride(rows);
  g1.tileDim0(static_cast<int>(kCclLineElems));
  g1.tileDim1(rows);
  return g1;
}

// So many lines one after the other, in memory and in LDS: rows of a tile where they fill
// whole ones, which the engine moves faster than as many rows of a line.
__device__ __forceinline__ gfx1250_TDM_GROUP1 CclTdmShapeLanded(uint32_t lines) {
  const uint32_t perRow = MORI_CCL_TDM_A2A_TILE_W / kCclLineElems;
  if (lines % perRow == 0 && lines >= 2 * perRow) {
    return CclTdmShape2D(MORI_CCL_TDM_A2A_TILE_W, static_cast<int>(lines / perRow));
  }
  return CclTdmShape2D(static_cast<int>(kCclLineElems), static_cast<int>(lines));
}

// Packs n elements at src as lines into lds and returns how many lines they are.
__device__ __forceinline__ uint32_t CclTdmA2aPackLines(const uint32_t* src, uint32_t n,
                                                       uint64_t stamp, uint32_t* lds, int laneId,
                                                       int waveSize) {
  const uint32_t lines = (n + kCclLineData - 1) / kCclLineData;
  // A row the engine loads reads two elements past its own: not the last of the data.
  uint32_t rows = n >= 2 ? (n - 2) / kCclLineData : 0;
  if (rows < 2) rows = 0;
  if (rows != 0) CclTdmIssueLoadSys(lds, src, CclTdmShapeLines(static_cast<int>(rows)));
  // The two elements behind the last of those rows are the first of the next line; what is
  // left after them the lanes read.
  for (uint32_t e = rows * kCclLineData + (rows != 0 ? 2 : 0) + laneId; e < n; e += waveSize) {
    lds[e / kCclLineData * kCclLineElems + e % kCclLineData] = src[e];
  }
  if (rows != 0) __builtin_amdgcn_s_wait_tensorcnt(0);
  if (rows != 0 && laneId == 0) {
    *reinterpret_cast<uint64_t*>(lds + rows * kCclLineElems) =
        *reinterpret_cast<const uint64_t*>(lds + (rows - 1) * kCclLineElems + kCclLineData);
  }
  asm volatile("s_wait_dscnt 0x0" ::: "memory");
  for (uint32_t r = static_cast<uint32_t>(laneId); r < lines;
       r += static_cast<uint32_t>(waveSize)) {
    *reinterpret_cast<uint64_t*>(lds + r * kCclLineElems + kCclLineData) = stamp;
  }
  asm volatile("s_wait_dscnt 0x0" ::: "memory");
  return lines;
}

// Stores the lines in lds to dst, which sits on 128 bytes. The caller waits for the engine
// before it uses lds again.
__device__ __forceinline__ void CclTdmA2aStoreLines(uint32_t* dst, uint32_t* lds, uint32_t lines,
                                                    int laneId, int waveSize) {
  if (lines >= 2) {
    CclTdmIssueStoreSys(dst, lds, CclTdmShapeLanded(lines));
  } else {
    for (uint32_t i = static_cast<uint32_t>(laneId); i < kCclLineElems;
         i += static_cast<uint32_t>(waveSize)) {
      __scoped_atomic_store_n(dst + i, lds[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

// Sends n elements at src as lines to dst.
__device__ __forceinline__ void CclTdmA2aSendLines(uint32_t* dst, const uint32_t* src, uint32_t n,
                                                   uint64_t stamp, uint32_t* lds, int laneId,
                                                   int waveSize) {
  CclTdmA2aStoreLines(dst, lds, CclTdmA2aPackLines(src, n, stamp, lds, laneId, waveSize), laneId,
                      waveSize);
}

// Takes the n elements a peer sent as lines to `land` into dst, once every line has the stamp.
// `early`: the caller is here long before the lines, so the tile is not loaded before its
// last line shows the stamp.
__device__ __forceinline__ void CclTdmA2aTakeLines(uint32_t* dst, const uint32_t* land, uint32_t n,
                                                   uint64_t stamp, uint32_t* lds, int laneId,
                                                   int waveSize, int myPe, int peer, bool early) {
  const uint32_t lines = (n + kCclLineData - 1) / kCclLineData;
  if (early && laneId == 0) {
    const uint64_t* const last =
        reinterpret_cast<const uint64_t*>(land + (lines - 1) * kCclLineElems + kCclLineData);
    while (LoadControlFlag(last) != stamp) {
    }
  }
  for (;;) {
    if (lines >= 2) {
      CclTdmIssueLoadSys(lds, land, CclTdmShapeLanded(lines));
      __builtin_amdgcn_s_wait_tensorcnt(0);
    } else {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      for (uint32_t i = static_cast<uint32_t>(laneId); i < kCclLineElems;
           i += static_cast<uint32_t>(waveSize)) {
        lds[i] = land[i];
      }
      asm volatile("s_wait_dscnt 0x0" ::: "memory");
    }
    // The first of this lane's lines without the stamp, if any.
    unsigned missing = 0xFFFFFFFFU;
    for (uint32_t r = static_cast<uint32_t>(laneId); r < lines;
         r += static_cast<uint32_t>(waveSize)) {
      if (missing == 0xFFFFFFFFU &&
          *reinterpret_cast<const uint64_t*>(lds + r * kCclLineElems + kCclLineData) != stamp) {
        missing = static_cast<unsigned>(r);
      }
    }
    const uint64_t lanes = __ballot(missing != 0xFFFFFFFFU);
    if (lanes == 0ull) break;
    // Not all there yet. Loading the tile again and again would keep the engine from the
    // peers' stores, so a lane waits for one of the lines that are missing, with loads of its
    // own, before the tile is loaded again.
    const uint32_t wanted = __shfl(missing, __builtin_ctzll(lanes));
    if (laneId == 0) {
      const uint64_t* const last =
          reinterpret_cast<const uint64_t*>(land + wanted * kCclLineElems + kCclLineData);
      int spin = 0;
      bool warned = false;
      while (LoadControlFlag(last) != stamp) {
        if (++spin > 100000000 && !warned) {
          printf("PE %d: TdmAll2all timeout waiting for lines of peer %d%c", myPe, peer, 10);
          warned = true;
        }
      }
    }
  }
  // Behind each row the two elements the next one starts with, which the stamp had replaced.
  for (uint32_t r = static_cast<uint32_t>(laneId); r + 1 < lines;
       r += static_cast<uint32_t>(waveSize)) {
    *reinterpret_cast<uint64_t*>(lds + r * kCclLineElems + kCclLineData) =
        *reinterpret_cast<const uint64_t*>(lds + (r + 1) * kCclLineElems);
  }
  asm volatile("s_wait_dscnt 0x0" ::: "memory");
  // The rows whose two elements behind them are data too go through the engine, 30 apart:
  // all but the last, or but the last two if the last holds a single element. Fewer than
  // two such rows: the lanes.
  uint32_t done = 0;
  const uint32_t whole = n >= (lines - 1) * kCclLineData + 2 ? lines - 1 : lines - 2;
  if (lines >= 3 && whole >= 2) {
    CclTdmIssueStore(dst, lds, CclTdmShapeLines(static_cast<int>(whole)));
    done = whole * kCclLineData + 2;
  }
  for (uint32_t e = done + laneId; e < n; e += waveSize) {
    dst[e] = lds[e / kCclLineData * kCclLineElems + e % kCclLineData];
  }
  __builtin_amdgcn_s_wait_tensorcnt(0);
}

// CclTdmA2aCopyOverlapped with lines instead of tiles and their words. Rank s's lines for this
// rank land at s * lineRegion of the half, lineRegion being the lines of a chunk in whole tiles;
// the caller has checked that the half holds npes of them.
__device__ __forceinline__ void CclTdmA2aLinesOverlapped(
    int myPe, int npes, const uint32_t* src4, uint32_t* out4, uint32_t* localTransit,
    const application::SymmMemObjPtr& outputTransitMemObj, uint32_t chunk4, uint64_t call,
    uint32_t halfElems, uint32_t lineRegion, uint32_t grid, uint32_t blk, int warpId,
    uint32_t totalWarps, unsigned* next, uint32_t* ldsTile, int laneId, int waveSize,
    uint32_t srcStride) {
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  const uint32_t tiles = (chunk4 + kCclLineTileData - 1) / kCclLineTileData;
  const uint32_t items = tiles * np;
  const bool rotate = grid % np == 0;
  const uint32_t half = static_cast<uint32_t>(call & 1ULL) * halfElems;
  const uint64_t stamp = CclTdmA2aStamp(call);

  for (uint32_t i = static_cast<uint32_t>(warpId) * grid + blk; i < items; i += totalWarps) {
    const uint32_t tile = i / np;
    const uint32_t destPe = rotate ? (i + i / grid) % np : i % np;
    const uint32_t off = tile * kCclLineTileData;
    const uint32_t n = (off + kCclLineTileData <= chunk4) ? kCclLineTileData : chunk4 - off;
    const uint32_t* const src = src4 + destPe * srcStride + off;
    if (destPe == me) {
      // This rank's own chunk: the same rows, loaded and stored 30 apart.
      uint32_t* const own = out4 + me * chunk4 + off;
      uint32_t rows = n >= 2 ? (n - 2) / kCclLineData : 0;
      if (rows < 2) rows = 0;
      if (rows != 0) {
        CclTdmIssueLoadSys(ldsTile, src, CclTdmShapeLines(static_cast<int>(rows)));
        __builtin_amdgcn_s_wait_tensorcnt(0);
        CclTdmIssueStore(own, ldsTile, CclTdmShapeLines(static_cast<int>(rows)));
      }
      for (uint32_t e = rows * kCclLineData + (rows != 0 ? 2 : 0) + laneId; e < n; e += waveSize) {
        own[e] = src[e];
      }
      __builtin_amdgcn_s_wait_tensorcnt(0);
      continue;
    }
    uint32_t* const peer =
        reinterpret_cast<uint32_t*>(outputTransitMemObj->GetAs<uint8_t*>(static_cast<int>(destPe)));
    CclTdmA2aSendLines(peer + half + me * lineRegion + tile * MORI_CCL_TDM_A2A_TILE_ELEMS, src, n,
                       stamp, ldsTile, laneId, waveSize);
    __builtin_amdgcn_s_wait_tensorcnt(0);
  }

  // As in CclTdmA2aCopyOverlapped: the items of this block that are bound here.
  uint32_t j0 = np;
  for (uint32_t j = 0; j < np && j0 == np; ++j) {
    const uint32_t i = blk + grid * j;
    if ((rotate ? (i + i / grid) % np : i % np) == me) j0 = j;
  }
  if (j0 == np) return;
  uint32_t period = np;
  for (uint32_t j = j0 + 1; j < j0 + np && period == np; ++j) {
    const uint32_t i = blk + grid * j;
    if ((rotate ? (i + i / grid) % np : i % np) == me) period = j - j0;
  }
  const uint32_t first = blk + grid * j0;
  const uint32_t stride = grid * period;
  const uint32_t landing = first < items ? (items - 1 - first) / stride + 1 : 0;
  const uint32_t peers = np - 1;
  const uint32_t pairs = landing * peers;
  const uint32_t* const from = localTransit + half;
  while (true) {
    unsigned q32 = 0;
    if (laneId == 0) q32 = atomicAdd(next, 1u);
    const uint32_t q = __shfl(q32, 0);
    if (q >= pairs) break;
    const uint32_t tile = (first + stride * (q / peers)) / np;
    const uint32_t k = q % peers;
    const uint32_t srcPe = k < me ? k : k + 1;
    const uint32_t off = tile * kCclLineTileData;
    const uint32_t n = (off + kCclLineTileData <= chunk4) ? kCclLineTileData : chunk4 - off;
    CclTdmA2aTakeLines(out4 + srcPe * chunk4 + off,
                       from + srcPe * lineRegion + tile * MORI_CCL_TDM_A2A_TILE_ELEMS, n, stamp,
                       ldsTile, laneId, waveSize, myPe, static_cast<int>(srcPe), false);
  }
}

// The whole TDM call with output set. Items are dealt as in the zero-copy path of
// TdmAll2allKernel_body. After each tile for a peer, the warp raises that tile's word on the peer.
// tileStride comes from the half, not the call, so a peer that is already in the next call, with
// another count, never raises a word this call waits on. A warp whose own tiles are out takes
// (landing tile, source) pairs from the LDS counter `next`, in the order the peers push them,
// waits for the tile's word and copies the tile from the half into output: the tiles that landed
// first are copied while later ones are still being pushed.
__device__ __forceinline__ void CclTdmA2aCopyOverlapped(
    int myPe, int npes, const uint32_t* src4, uint32_t* out4, uint32_t* localTransit,
    const application::SymmMemObjPtr& outputTransitMemObj,
    const application::SymmMemObjPtr& landMemObj, uint32_t chunk4, uint64_t call,
    uint32_t halfElems, uint32_t wordsElems, uint32_t grid, uint32_t blk, int warpId,
    uint32_t totalWarps, unsigned* next, uint32_t* ldsTile, int laneId, int waveSize,
    uint32_t srcStride) {
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  const uint32_t items =
      (chunk4 + MORI_CCL_TDM_A2A_TILE_ELEMS - 1) / MORI_CCL_TDM_A2A_TILE_ELEMS * np;
  const bool rotate = grid % np == 0;
  const uint32_t half = static_cast<uint32_t>(call & 1ULL) * halfElems;
  const uint32_t tileStride =
      (halfElems / np + MORI_CCL_TDM_A2A_TILE_ELEMS - 1) / MORI_CCL_TDM_A2A_TILE_ELEMS;

  for (uint32_t i = static_cast<uint32_t>(warpId) * grid + blk; i < items; i += totalWarps) {
    const uint32_t tile = i / np;
    const uint32_t destPe = rotate ? (i + i / grid) % np : i % np;
    const uint32_t off = tile * MORI_CCL_TDM_A2A_TILE_ELEMS;
    const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                           ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                           : chunk4 - off;
    const uint32_t* const src = src4 + destPe * srcStride + off;
    if (destPe == me) {
      CclTdmA2aWarpCopy(out4 + me * chunk4 + off, src, n, ldsTile, laneId, waveSize);
      continue;
    }
    uint32_t* const peer =
        reinterpret_cast<uint32_t*>(outputTransitMemObj->GetAs<uint8_t*>(static_cast<int>(destPe)));
    uint32_t* const peerLand =
        reinterpret_cast<uint32_t*>(landMemObj->GetAs<uint8_t*>(static_cast<int>(destPe)));
    // With system scope on the TDM store the tile is not left in this GPU's cache, so the word
    // follows s_wait_tensorcnt(0) without the system fence of the zero-copy path, whose global_wb
    // writes this GPU's dirty lines back. Lanes' stores are not counted by tensorcnt, so a tile
    // that has any takes the fence.
    if (CclTdmA2aPushTile(peerLand + half + me * chunk4, src4 + destPe * srcStride, off, n, chunk4,
                          ldsTile, laneId, waveSize)) {
      __threadfence_system();
    }
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    if (laneId == 0) {
      uint64_t* const word = reinterpret_cast<uint64_t*>(peer + wordsElems) +
                             (me * tileStride + tile) * kCclTdmA2aWordGap;
      __scoped_atomic_store_n(word, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
  }

  // This block pushes items blk + grid * j on every rank, and the ones bound here, which are the
  // ones it receives, are those with j = j0, j0 + period, ...
  uint32_t j0 = np;
  for (uint32_t j = 0; j < np && j0 == np; ++j) {
    const uint32_t i = blk + grid * j;
    if ((rotate ? (i + i / grid) % np : i % np) == me) j0 = j;
  }
  if (j0 == np) return;
  uint32_t period = np;
  for (uint32_t j = j0 + 1; j < j0 + np && period == np; ++j) {
    const uint32_t i = blk + grid * j;
    if ((rotate ? (i + i / grid) % np : i % np) == me) period = j - j0;
  }
  const uint32_t first = blk + grid * j0;
  const uint32_t stride = grid * period;
  const uint32_t landing = first < items ? (items - 1 - first) / stride + 1 : 0;
  const uint32_t peers = np - 1;
  const uint32_t pairs = landing * peers;
  const uint32_t* const from = reinterpret_cast<const uint32_t*>(landMemObj->localPtr) + half;
  const uint64_t* const words = reinterpret_cast<const uint64_t*>(localTransit + wordsElems);
  while (true) {
    unsigned q32 = 0;
    if (laneId == 0) q32 = atomicAdd(next, 1u);
    const uint32_t q = __shfl(q32, 0);
    if (q >= pairs) break;
    const uint32_t tile = (first + stride * (q / peers)) / np;
    const uint32_t k = q % peers;
    const uint32_t srcPe = k < me ? k : k + 1;
    const uint32_t off = tile * MORI_CCL_TDM_A2A_TILE_ELEMS;
    const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                           ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                           : chunk4 - off;
    if (laneId == 0) {
      CclTdmA2aWaitPeer(words + (srcPe * tileStride + tile) * kCclTdmA2aWordGap, call, myPe,
                        static_cast<int>(srcPe));
    }
    if (CclTdmA2aLanesRead(chunk4, out4, 0, np)) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
    CclTdmA2aTakeTile(out4 + srcPe * chunk4, from + srcPe * chunk4, off, n, chunk4, ldsTile, laneId,
                      waveSize, false);
  }
}

// One word of an all-reduce: kind 1 adds 32-bit integers, kind 2 float32.
__device__ __forceinline__ uint32_t CclArAdd(uint32_t x, uint32_t y, int kind) {
  return kind == 2 ? __float_as_uint(__uint_as_float(x) + __uint_as_float(y)) : x + y;
}

// The all-reduce of a small buffer as LL128 lines, in one kernel and with no buffer in between:
// every rank sends its whole buffer to all the others, as an all-gather through CclTdmA2aLl128
// does, and each rank adds the lines of the others to its own input as it reads them and
// stores the sum in result. The lines, their halves and what orders one call after another are
// those of CclTdmA2aLl128; warp `warp` sends every totalWarps-th (rank, unit) pair and then
// sums every totalWarps-th unit.
__device__ __forceinline__ void CclTdmArLl128(int myPe, int npes, const void* input, void* result,
                                              const application::SymmMemObjPtr& outputTransitMemObj,
                                              uint32_t bytes, uint64_t call, uint32_t llOffBytes,
                                              uint32_t warp, uint32_t totalWarps, int laneId,
                                              int kind, uint32_t srcStrideBytes) {
  const uint32_t units = (bytes + kCclLlUnitPayload - 1) / kCclLlUnitPayload;
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  const uint32_t pairs = (np - 1) * units;
  const int lp = laneId & 7;
  const uint32_t laneOff =
      static_cast<uint32_t>(laneId >> 3) * kCclLlLinePayload + static_cast<uint32_t>(lp) * 16;
  const char* const in8 = static_cast<const char*>(input);
  char* const out8 = static_cast<char*>(result);
  const bool inAl8 = ((reinterpret_cast<uintptr_t>(input) | bytes | srcStrideBytes) & 7) == 0;
  const bool outAl8 = ((reinterpret_cast<uintptr_t>(result) | bytes) & 7) == 0;

  for (uint32_t i = warp; i < pairs; i += totalWarps) {
    const uint32_t k = i / units;
    const uint32_t u = i - k * units;
    const uint32_t dest = (me + 1 + k) % np;
    const uint32_t h = u * kCclLlUnitPayload + laneOff;
    const uint2 a = CclLlLoad8(in8 + dest * srcStrideBytes, h, bytes, inAl8);
    const uint2 b = lp == 7
                        ? make_uint2(static_cast<uint32_t>(call), static_cast<uint32_t>(call >> 32))
                        : CclLlLoad8(in8 + dest * srcStrideBytes, h + 8, bytes, inAl8);
    char* const dst =
        reinterpret_cast<char*>(outputTransitMemObj->GetAs<uint8_t*>(static_cast<int>(dest))) +
        llOffBytes + (me * units + u) * kCclLlUnitBytes + static_cast<uint32_t>(laneId) * 16;
    *reinterpret_cast<uint4*>(dst) = make_uint4(a.x, a.y, b.x, b.y);
  }

  const char* const land =
      reinterpret_cast<const char*>(outputTransitMemObj->localPtr) + llOffBytes;
  for (uint32_t u = warp; u < units; u += totalWarps) {
    const uint32_t h = u * kCclLlUnitPayload + laneOff;
    uint2 a = CclLlLoad8(in8 + me * srcStrideBytes, h, bytes, inAl8);
    uint2 b =
        lp == 7 ? make_uint2(0u, 0u) : CclLlLoad8(in8 + me * srcStrideBytes, h + 8, bytes, inAl8);
    for (uint32_t k = 0; k + 1 < np; ++k) {
      const uint32_t srcPe = (me + np - 1 - k) % np;
      const CclLlV4i* const p = reinterpret_cast<const CclLlV4i*>(
          land + (srcPe * units + u) * kCclLlUnitBytes + static_cast<uint32_t>(laneId) * 16);
      CclLlV4i x;
      int spin = 0;
      bool warned = false;
      while (true) {
        asm volatile("" ::: "memory");
        x = __builtin_nontemporal_load(p);
        const uint64_t seen =
            (static_cast<uint64_t>(static_cast<uint32_t>(x.w)) << 32) | static_cast<uint32_t>(x.z);
        if (__ballot(lp == 7 && seen != call) == 0ull) break;
        if (++spin > 100000000 && !warned) {
          if (laneId == 0) {
            printf("PE %d: TdmAll2all timeout waiting for LL128 lines from peer %d (call %llu)\n",
                   myPe, static_cast<int>(srcPe), static_cast<unsigned long long>(call));
          }
          warned = true;
        }
      }
      a.x = CclArAdd(a.x, static_cast<uint32_t>(x.x), kind);
      a.y = CclArAdd(a.y, static_cast<uint32_t>(x.y), kind);
      if (lp != 7) {
        b.x = CclArAdd(b.x, static_cast<uint32_t>(x.z), kind);
        b.y = CclArAdd(b.y, static_cast<uint32_t>(x.w), kind);
      }
    }
    CclLlStore8(out8, h, a, bytes, outAl8);
    if (lp != 7) CclLlStore8(out8, h + 8, b, bytes, outAl8);
  }
}

// Calls of at least this many bytes a rank (count * npes * 4) with output set go through
// CclTdmA2aCopyAfterPush instead of CclTdmA2aCopyOverlapped. MUST AGREE WITH
// _TDM_A2A_COPY_AFTER_PUSH_MIN_BYTES in python/mori/ccl/collective.py, which only documents and
// tests the boundary.
constexpr uint32_t kCclTdmA2aCopyAfterPushMinBytes = 64ULL << 20;

// The whole TDM call with output set, for large calls: every warp pushes its tiles, then the block
// raises one word on every peer, and then the same warps copy what landed into output. Inside a
// compute unit a copy does not overlap a push, wherever its warps sit, so the words
// CclTdmA2aCopyOverlapped pays for buy no overlap once the push is long, and one word a block does
// the same job. For small calls the exchange between all blocks costs more than it saves, which is
// where the bound above comes from.
//
// Item i = t * (npes - 1) + k is tile t of the chunk for rank (myPe + 1 + k) % npes, and warp
// g = warpId * grid + blk takes items g, g + totalWarps, ... The tile that lands here under index i
// comes from rank (myPe - 1 - k) mod npes and was pushed by warp g of that rank, so the words of
// block blk cover exactly the tiles block blk copies. The word of (rank s, block b) is u64
// (s * wordStride + b) * wordGap of the words: with output set the caller passes the per-tile
// words' stride and gap and guarantees that grid of them exist per rank; values only grow, so a
// call through either function never mistakes the other's word for its own.
// Every block raises and waits, so a rank ends call g only once every peer has pushed all of call
// g, which orders the halves as CclTdmA2aCopyOverlapped does. Needs npes >= 2.
//
// The tiles go to element peerOff of each peer's output transit buffer and the chunk this rank
// keeps to res4. With `from` set, what landed is then copied from `from` into res4; with nullptr
// the result stays where it landed (the zero-copy call, whose res4 is the transit buffer).
//
// Registered outputs: a tile for a rank whose bit is set in sendDirect goes straight into that
// rank's registered output, reached through outputMemObj, instead of its transit buffer, and a
// tile from a rank whose bit is set in recvDirect is already in res4 and is not copied. The words
// always live in the output transit buffer.
constexpr uint32_t kCclTdmA2aPushFirstMinBytes = 32ULL << 20;
__device__ __forceinline__ void CclTdmA2aCopyAfterPush(
    int myPe, int npes, const uint32_t* src4, uint32_t* res4, const uint32_t* from,
    uint32_t* localTransit, const application::SymmMemObjPtr& outputMemObj, uint64_t sendDirect,
    uint64_t recvDirect, const application::SymmMemObjPtr& outputTransitMemObj, uint32_t chunk4,
    uint64_t call, uint32_t peerOff, uint32_t wordsElems, uint32_t wordStride, uint32_t wordGap,
    uint32_t grid, uint32_t blk, int warpId, uint32_t totalWarps, uint32_t* ldsTile, int laneId,
    int waveSize, uint32_t copyBlocks, uint64_t* cursor, uint32_t srcStride, bool held) {
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  const uint32_t peers = np - 1;
  const uint32_t tiles = (chunk4 + MORI_CCL_TDM_A2A_TILE_ELEMS - 1) / MORI_CCL_TDM_A2A_TILE_ELEMS;
  const uint32_t items = tiles * peers;
  const uint32_t first = static_cast<uint32_t>(warpId) * grid + blk;
  // copyBlocks of the grid's blocks copy the chunk this rank keeps while the others push; 0
  // leaves every block doing both, one after the other. A block cannot do the two at once, and
  // the push is bound more by the links than by the number of blocks, so a few blocks taken
  // off it cost less than the copy they hide. Into the output transit buffer the same split is
  // slower instead, so the zero-copy call passes 0.
  // An all-gather out of this rank's own chunk of the output keeps that chunk where it is:
  // nothing to copy, and every block pushes.
  // `held`: a link with part of its lanes off is full with the other blocks, and more tiles on
  // their way can only slow it down, so the copy blocks push nothing at all.
  const bool keptInPlace = res4 + me * chunk4 == src4 + me * srcStride;
  const uint32_t cb = copyBlocks < grid && (held || !keptInPlace) ? copyBlocks : 0;
  const uint32_t pushBlocks = grid - cb;
  const uint32_t warps = totalWarps / grid;
  const uint32_t pushFirst = static_cast<uint32_t>(warpId) * pushBlocks + blk;
  const uint32_t pushStride = pushBlocks * warps;
  const uint32_t ownFirst =
      cb == 0 ? first : static_cast<uint32_t>(warpId) * cb + (blk - pushBlocks);
  const uint32_t ownStride = cb == 0 ? totalWarps : cb * warps;
  // The last eighth of the push is not dealt beforehand: a warp that is through with its own
  // share, of the push or of the copy, takes those items one at a time from the counter. The
  // push blocks then end together instead of waiting for the slowest of them, and the copy
  // blocks push for as long as they have left. Taking an item costs a store to a word every
  // warp writes, which is why only a share of the push is taken that way.
  const uint32_t tailItems = (copyBlocks != 0 && cursor != nullptr) ? items / 8 : 0;
  const uint32_t headItems = items - tailItems;
  if (blk >= pushBlocks && !keptInPlace) {
    for (uint32_t t = ownFirst; t < tiles; t += ownStride) {
      const uint32_t off = t * MORI_CCL_TDM_A2A_TILE_ELEMS;
      const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                             ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                             : chunk4 - off;
      const uint32_t at = me * chunk4 + off;
      CclTdmA2aWarpCopy(res4 + at, src4 + me * srcStride + off, n, ldsTile, laneId, waveSize);
    }
  }

  for (uint32_t i = blk < pushBlocks ? pushFirst : headItems; i < headItems; i += pushStride) {
    const uint32_t destPe = (me + 1 + i % peers) % np;
    const uint32_t off = i / peers * MORI_CCL_TDM_A2A_TILE_ELEMS;
    const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                           ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                           : chunk4 - off;
    uint32_t* peer;
    if (((sendDirect >> destPe) & 1ULL) != 0) {
      peer = reinterpret_cast<uint32_t*>(outputMemObj->GetAs<uint8_t*>(static_cast<int>(destPe)));
    } else {
      peer = reinterpret_cast<uint32_t*>(
                 outputTransitMemObj->GetAs<uint8_t*>(static_cast<int>(destPe))) +
             peerOff;
    }
    CclTdmA2aPushTile(peer + me * chunk4, src4 + destPe * srcStride, off, n, chunk4, ldsTile,
                      laneId, waveSize);
  }

  while (tailItems != 0 && (!held || blk < pushBlocks)) {
    unsigned q32 = 0;
    if (laneId == 0) {
      q32 = static_cast<unsigned>(
          __scoped_atomic_fetch_add(cursor, 1ULL, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    }
    const uint32_t i = headItems + __shfl(q32, 0);
    if (i >= items) break;
    const uint32_t destPe = (me + 1 + i % peers) % np;
    const uint32_t off = i / peers * MORI_CCL_TDM_A2A_TILE_ELEMS;
    const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                           ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                           : chunk4 - off;
    // Only with every peer delivering directly: copyBlocks is 0 otherwise.
    uint32_t* const peer =
        reinterpret_cast<uint32_t*>(outputMemObj->GetAs<uint8_t*>(static_cast<int>(destPe)));
    CclTdmA2aPushTile(peer + me * chunk4, src4 + destPe * srcStride, off, n, chunk4, ldsTile,
                      laneId, waveSize);
  }

  // One lane per peer, all in warp 0, as in the zero-copy path. s_wait_tensorcnt(0) retired the
  // engine and the tiles went out at system scope; the fence of warp 0 after the barrier covers
  // what the lanes of any warp stored of a tile's tail.
  const bool peerLane = warpId == 0 && laneId < npes && laneId != myPe;
  __syncthreads();
  if (warpId == 0) {
    __threadfence_system();
    if (peerLane) {
      uint64_t* const word =
          reinterpret_cast<uint64_t*>(
              reinterpret_cast<uint32_t*>(outputTransitMemObj->GetAs<uint8_t*>(laneId)) +
              wordsElems) +
          (me * wordStride + blk) * wordGap;
      __scoped_atomic_store_n(word, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
  }

  // The chunk this rank keeps, while the peers' words are on their way.
  for (uint32_t t = cb == 0 && !keptInPlace ? first : tiles; t < tiles; t += totalWarps) {
    const uint32_t off = t * MORI_CCL_TDM_A2A_TILE_ELEMS;
    const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                           ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                           : chunk4 - off;
    const uint32_t at = me * chunk4 + off;
    CclTdmA2aWarpCopy(res4 + at, src4 + me * srcStride + off, n, ldsTile, laneId, waveSize);
  }

  if (peerLane) {
    CclTdmA2aWaitPeer(reinterpret_cast<const uint64_t*>(localTransit + wordsElems) +
                          (static_cast<uint32_t>(laneId) * wordStride + blk) * wordGap,
                      call, myPe, laneId);
  }
  __syncthreads();
  if (CclTdmA2aLanesRead(chunk4, res4, 0, np)) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }

  if (from == nullptr) return;
  // Every peer wrote straight into the output: nothing landed in the transit half, and walking
  // the tiles only to skip each of them is not free (two 64-bit divisions a tile).
  const uint64_t allPeers = ((1ULL << np) - 1ULL) & ~(1ULL << me);
  if ((recvDirect & allPeers) == allPeers) return;
  for (uint32_t i = first; i < items; i += totalWarps) {
    const uint32_t srcPe = (me + np - 1 - i % peers) % np;
    if (((recvDirect >> srcPe) & 1ULL) != 0) continue;
    const uint32_t off = i / peers * MORI_CCL_TDM_A2A_TILE_ELEMS;
    const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                           ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                           : chunk4 - off;
    CclTdmA2aTakeTile(res4 + srcPe * chunk4, from + srcPe * chunk4, off, n, chunk4, ldsTile, laneId,
                      waveSize, false);
  }
}

// The most segments CclTdmA2aCopyWhilePush cuts a chunk into; a word holds the call and a
// segment count of 6 bits.
constexpr uint32_t kCclTdmA2aSegments = 32;
// (Segment, pushing warp) pairs a warp takes from the counter at a time.
constexpr uint64_t kCclTdmA2aClaim = 8;

// The copies of CclTdmA2aCopyWhilePush by the copy engine instead of by blocks (bit 54 of
// outputReg; the handle was built with the engine's queues, MORI_ENABLE_SDMA): one warp of the
// one block that does not push hands the engine the chunk this rank keeps, and then, segment by
// segment and peer by peer, what every pushing block of that peer has pushed, once all their
// words say so. A copy goes out as one packet a queue, a lane each, on the queues the handle
// holds for the rank the data came from, so no two lanes count on one signal. The warp ends
// when every queue has signalled all its packets. warp is -1 on every other warp.
__device__ __forceinline__ void CclTdmA2aCopyEngine(
    int myPe, int npes, const uint32_t* src4, uint32_t* res4,
    const application::SymmMemObjPtr& landMemObj, const application::SymmMemObjPtr& queues,
    uint32_t chunk4, uint64_t call, uint32_t half, uint32_t wordsElems, uint32_t wordStride,
    uint32_t wordGap, uint32_t pushBlocks, int warp, int laneId, uint32_t srcStride,
    uint32_t segTiles, uint32_t segs, uint32_t tiles, uint32_t share) {
  if (warp != 0) return;
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  if (queues->deviceHandles_d == nullptr) {
    if (laneId == 0) printf("PE %d: TdmAll2all has no queues of the copy engine\n", myPe);
    return;
  }
  // Lane l has queue l % nq of the queues the handle holds for rank l / nq, this rank's own
  // included: those sit on different engines, and a copy is cut over all of them.
  const uint32_t nq = queues->sdmaNumQueue;
  const uint32_t lane = static_cast<uint32_t>(laneId);
  const uint32_t slot = lane / nq;
  const uint32_t q = lane % nq;
  // A rank the handle holds no queue for (its own, on some builds) leaves its lanes out.
  const bool has = lane < np * nq && queues->deviceHandles_d[lane < np * nq ? lane : 0] != nullptr;
  const uint64_t lanes = __ballot(has);
  const uint32_t all = static_cast<uint32_t>(__builtin_popcountll(lanes));
  const uint32_t idx = static_cast<uint32_t>(__builtin_popcountll(lanes & ((1ULL << lane) - 1ULL)));
  auto put = [&](const uint32_t* from, uint32_t* to, uint64_t bytes) {
    if (!has) return;
    const uint64_t part = bytes / all / 4096 * 4096;
    const uint64_t mine = idx + 1 == all ? bytes - part * (all - 1) : part;
    if (mine == 0) return;
    core::SdmaPutThread(const_cast<char*>(reinterpret_cast<const char*>(from)) + part * idx,
                        reinterpret_cast<char*>(to) + part * idx, mine,
                        queues->deviceHandles_d + slot * nq, queues->signalPtrs + slot * nq,
                        queues->expectSignalsPtr + slot * nq, nq, q);
  };
  if (res4 + me * chunk4 != src4 + me * srcStride) {
    put(src4 + me * srcStride, res4 + me * chunk4, static_cast<uint64_t>(chunk4) * 4);
  }
  const uint32_t* const from = reinterpret_cast<const uint32_t*>(landMemObj->localPtr) + half;
  const uint64_t* const words = reinterpret_cast<const uint64_t*>(
      reinterpret_cast<const uint32_t*>(landMemObj->localPtr) + wordsElems);
  for (uint32_t s = 0; s < segs; ++s) {
    const uint32_t beg = s * segTiles * MORI_CCL_TDM_A2A_TILE_ELEMS;
    const uint32_t endTile = (s + 1) * segTiles < tiles ? (s + 1) * segTiles : tiles;
    const uint32_t end = endTile * MORI_CCL_TDM_A2A_TILE_ELEMS < chunk4
                             ? endTile * MORI_CCL_TDM_A2A_TILE_ELEMS
                             : chunk4;
    const uint64_t want = (call << 6) | (s + 1);
    if ((s & 7U) < share) {
      const uint32_t srcPe = (me + 1) % np;
      for (uint32_t b = lane; b < pushBlocks; b += 32) {
        CclTdmA2aWaitPeer(words + (srcPe * wordStride + b) * wordGap, want, myPe,
                          static_cast<int>(srcPe));
      }
      // The span of the segment.s tiles, as CclTdmA2aPushTile sent them.
      uint32_t lo = 0;
      uint32_t hi = end - beg;
      CclTdmA2aTileSpan(from + srcPe * chunk4 + beg, end - beg, beg, chunk4 - end, &lo, &hi);
      put(from + srcPe * chunk4 + beg + lo, res4 + srcPe * chunk4 + beg + lo,
          static_cast<uint64_t>(hi - lo) * 4);
    }
  }
  if (has) {
    {
      const HSAuint64* const signal = queues->signalPtrs + slot * nq + q;
      const uint64_t expected = queues->expectSignalsPtr[slot * nq + q];
      int spin = 0;
      bool warned = false;
      while (__hip_atomic_load(signal, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
        if (++spin > 100000000 && !warned) {
          printf("PE %d: TdmAll2all timeout waiting for the copy engine (queue %u of %u)\n", myPe,
                 lane, slot);
          warned = true;
          break;
        }
      }
    }
  }
}

// The whole TDM call with output set, for large calls of a handle without registered outputs
// whose scratch every rank reaches: copyBlocks of the grid's blocks only copy, the others only
// push, so what a peer pushed is copied into output while the peers still push. A compute unit
// cannot do the two at once (see CclTdmA2aCopyAfterPush), which is why the blocks are split.
//
// The tiles land in the peers' scratch, ordinary memory, at element `half`. Items are numbered
// as in CclTdmA2aCopyAfterPush and dealt to the warps of the push blocks: warp g = warpId *
// pushBlocks + blk takes items g, g + pushBlocks * warps, ... A chunk is cut into at most
// kCclTdmA2aSegments segments of whole tiles; when a block's warps are through with a segment
// the block raises its word on every peer, u64 (rank * wordStride + block) * wordGap of the
// words in the scratch, to (call << 6) | segments done. Values only grow. The words are in
// the scratch because the warps that wait read them again and again.
//
// A warp of a copy block first copies its share of the chunk this rank keeps, then takes
// (segment, pushing warp) pairs, earliest segment first: for each tile such a warp of a peer
// pushed here in that segment it waits for the word of the warp's block and copies the tile from
// the scratch into res4.
//
// Nothing waits for a peer to start. A rank ends call g only once it has copied all the peers
// pushed of call g, and a peer pushes call g only after its own call g - 1 has ended, so nobody
// pushes into a half a peer still copies from.
__device__ __forceinline__ void CclTdmA2aCopyWhilePush(
    int myPe, int npes, const uint32_t* src4, uint32_t* res4,
    const application::SymmMemObjPtr& landMemObj, uint32_t chunk4, uint64_t call, uint32_t half,
    uint32_t wordsElems, uint32_t wordStride, uint32_t wordGap, uint32_t grid, uint32_t blk,
    int warpId, uint32_t warps, uint32_t* ldsTile, int laneId, int waveSize, uint32_t copyBlocks,
    uint32_t srcStride, uint64_t* cursor, const application::SymmMemObjPtr& queues, bool engine,
    uint32_t share, unsigned* segDone, uint64_t* tailNext, uint64_t* tailDone) {
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  const uint32_t peers = np - 1;
  const uint32_t tiles = (chunk4 + MORI_CCL_TDM_A2A_TILE_ELEMS - 1) / MORI_CCL_TDM_A2A_TILE_ELEMS;
  const uint32_t pushBlocks = grid - copyBlocks;
  const uint32_t pushWarps = pushBlocks * warps;
  // The last eighth of the tiles is not dealt beforehand: a pushing warp that is through with
  // its own takes those one at a time from a counter of the GPU, so the pushing blocks end
  // together instead of waiting for the slowest of them. They count as up to eight parts, each with
  // a counter in tailDone and a word of its own, behind those of the pushing blocks, that says it
  // has landed: the copies then keep up with the push to its end.
  const uint32_t tailTiles = tiles / 8;
  const uint32_t headTiles = tiles - tailTiles;
  const uint32_t tailItems = tailTiles * peers;
  const uint32_t headItems = headTiles * peers;
  const uint32_t parts =
      copyBlocks < MORI_CCL_TDM_A2A_TAIL_PARTS ? copyBlocks : MORI_CCL_TDM_A2A_TAIL_PARTS;
  // Item idx of the last ones is of part idx * parts / tailItems; the first item of a part.
  auto partFirst = [&](uint32_t part) { return (part * tailItems + parts - 1) / parts; };
  // A segment holds at least two tiles for every pushing warp.
  uint32_t segTiles = (headTiles + kCclTdmA2aSegments - 1) / kCclTdmA2aSegments;
  const uint32_t least = (2 * pushWarps + peers - 1) / peers;
  if (segTiles < least) segTiles = least;
  const uint32_t segs = (headTiles + segTiles - 1) / segTiles;

  if (blk < pushBlocks) {
    // The warps of a block do not wait for each other at the end of a segment: each counts
    // itself in the block's LDS, and the one that makes the count whole raises the word.
    const bool peerLane = laneId < npes && laneId != myPe;
    uint64_t* peerWord = nullptr;
    if (peerLane) {
      uint32_t* const land = reinterpret_cast<uint32_t*>(landMemObj->GetAs<uint8_t*>(laneId));
      peerWord = reinterpret_cast<uint64_t*>(land + wordsElems) + (me * wordStride + blk) * wordGap;
    }
    if (threadIdx.x < kCclTdmA2aSegments) segDone[threadIdx.x] = 0;
    if (blk == 0 && threadIdx.x == 0) {
      for (uint32_t part = 0; part < parts; ++part) {
        __scoped_atomic_store_n(tailDone + part, call << 32, __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_DEVICE);
      }
      __scoped_atomic_store_n(tailNext, call << 32, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    uint32_t i = static_cast<uint32_t>(warpId) * pushBlocks + blk;
    for (uint32_t s = 0; s < segs; ++s) {
      const uint32_t endTile = (s + 1) * segTiles < headTiles ? (s + 1) * segTiles : headTiles;
      const uint32_t endItem = endTile * peers;
      for (; i < endItem; i += pushWarps) {
        const uint32_t destPe = (me + 1 + i % peers) % np;
        const uint32_t off = i / peers * MORI_CCL_TDM_A2A_TILE_ELEMS;
        const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                               ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                               : chunk4 - off;
        uint32_t* const peer =
            reinterpret_cast<uint32_t*>(landMemObj->GetAs<uint8_t*>(static_cast<int>(destPe))) +
            half;
        // s_wait_tensorcnt(0) retired the engine and the tile went out at system scope; what
        // the lanes stored of a tail takes the fence, before this warp counts itself.
        if (CclTdmA2aPushTile(peer + me * chunk4, src4 + destPe * srcStride, off, n, chunk4,
                              ldsTile, laneId, waveSize)) {
          __threadfence_system();
        }
      }
      unsigned done32 = 0;
      if (laneId == 0) done32 = atomicAdd(segDone + s, 1u) + 1u;
      if (__shfl(done32, 0) == warps && peerLane) {
        __scoped_atomic_store_n(peerWord, (call << 6) | (s + 1), __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_SYSTEM);
      }
    }
    if (laneId == 0)
      CclTdmA2aWaitLocal(tailNext, call << 32, myPe, "the counter of the last tiles");
    while (true) {
      unsigned t32 = 0;
      if (laneId == 0) {
        t32 = static_cast<unsigned>(
            __scoped_atomic_fetch_add(tailNext, 1ULL, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
      }
      const uint32_t idx = __shfl(t32, 0);
      if (idx >= tailItems) break;
      const uint32_t it = headItems + idx;
      const uint32_t destPe = (me + 1 + it % peers) % np;
      const uint32_t off = it / peers * MORI_CCL_TDM_A2A_TILE_ELEMS;
      const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                             ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                             : chunk4 - off;
      uint32_t* const peer =
          reinterpret_cast<uint32_t*>(landMemObj->GetAs<uint8_t*>(static_cast<int>(destPe))) + half;
      if (CclTdmA2aPushTile(peer + me * chunk4, src4 + destPe * srcStride, off, n, chunk4, ldsTile,
                            laneId, waveSize)) {
        __threadfence_system();
      }
      const uint32_t part = idx * parts / tailItems;
      unsigned d32 = 0;
      if (laneId == 0) {
        d32 = static_cast<unsigned>(__scoped_atomic_fetch_add(
                  tailDone + part, 1ULL, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)) +
              1u;
      }
      if (__shfl(d32, 0) == partFirst(part + 1) - partFirst(part) && peerLane) {
        __scoped_atomic_store_n(peerWord + (pushBlocks - blk + part) * wordGap, (call << 6) | 1ULL,
                                __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      }
    }
  } else {
    // The first copy block opens the counter of this call before anyone takes from it.
    if (blk == pushBlocks && threadIdx.x == 0) {
      __scoped_atomic_store_n(cursor, call << 32, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    // With the copy engine: one warp hands it the chunk this rank keeps and what the first
    // peer pushes; the blocks copy what the other peers push.
    if (engine && blk == pushBlocks && warpId == 0) {
      CclTdmA2aCopyEngine(myPe, npes, src4, res4, landMemObj, queues, chunk4, call, half,
                          wordsElems, wordStride, wordGap, pushBlocks,
                          blk == pushBlocks ? warpId : -1, laneId, srcStride, segTiles, segs,
                          headTiles, share);
      return;
    }
    const uint32_t copyWarps = copyBlocks * warps;
    const uint32_t g = static_cast<uint32_t>(warpId) * copyBlocks + (blk - pushBlocks);
    // An all-gather out of this rank's own chunk of the output keeps that chunk where it is.
    if (!engine && res4 + me * chunk4 != src4 + me * srcStride) {
      for (uint32_t t = g; t < tiles; t += copyWarps) {
        const uint32_t off = t * MORI_CCL_TDM_A2A_TILE_ELEMS;
        const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                               ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                               : chunk4 - off;
        CclTdmA2aWarpCopy(res4 + me * chunk4 + off, src4 + me * srcStride + off, n, ldsTile, laneId,
                          waveSize);
      }
    }
  }
  const uint32_t* const from = reinterpret_cast<const uint32_t*>(landMemObj->localPtr) + half;
  const uint64_t* const words = reinterpret_cast<const uint64_t*>(
      reinterpret_cast<const uint32_t*>(landMemObj->localPtr) + wordsElems);
  const uint32_t pairs = segs * pushWarps;
  if (laneId == 0) CclTdmA2aWaitLocal(cursor, call << 32, myPe, "the counter of the copies");
  while (true) {
    unsigned q32 = 0;
    if (laneId == 0) {
      q32 = static_cast<unsigned>(__scoped_atomic_fetch_add(
          cursor, kCclTdmA2aClaim, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    }
    const uint32_t q0 = __shfl(q32, 0);
    const uint32_t all = pairs + tailItems;
    if (q0 >= all) break;
    const uint32_t q1 = q0 + kCclTdmA2aClaim < all ? q0 + kCclTdmA2aClaim : all;
    for (uint32_t q = q0; q < q1; ++q) {
      if (q >= pairs) {
        // One of the last tiles: whoever pushed it, the word of its part says when it has landed.
        const uint32_t it = headItems + (q - pairs);
        const uint32_t srcPe = (me + np - 1 - it % peers) % np;
        const uint32_t off = it / peers * MORI_CCL_TDM_A2A_TILE_ELEMS;
        const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                               ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                               : chunk4 - off;
        if (laneId == 0) {
          const uint32_t part = (q - pairs) * parts / tailItems;
          CclTdmA2aWaitPeer(words + (srcPe * wordStride + pushBlocks + part) * wordGap,
                            (call << 6) | 1ULL, myPe, static_cast<int>(srcPe));
        }
        CclTdmA2aTakeTile(res4 + srcPe * chunk4, from + srcPe * chunk4, off, n, chunk4, ldsTile,
                          laneId, waveSize, true);
        continue;
      }
      const uint32_t s = q / pushWarps;
      const uint32_t gs = q - s * pushWarps;
      const uint32_t b = gs % pushBlocks;
      const uint32_t begItem = s * segTiles * peers;
      const uint32_t endTile = (s + 1) * segTiles < headTiles ? (s + 1) * segTiles : headTiles;
      const uint32_t endItem = endTile * peers;
      const uint32_t r = begItem % pushWarps;
      const uint64_t want = (call << 6) | (s + 1);
      for (uint32_t i = begItem + (gs >= r ? gs - r : gs + pushWarps - r); i < endItem;
           i += pushWarps) {
        const uint32_t srcPe = (me + np - 1 - i % peers) % np;
        // The engine has these eighths of what the first peer pushes.
        if (engine && srcPe == (me + 1) % np && (s & 7U) < share) continue;
        const uint32_t off = i / peers * MORI_CCL_TDM_A2A_TILE_ELEMS;
        const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                               ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                               : chunk4 - off;
        if (laneId == 0) {
          CclTdmA2aWaitPeer(words + (srcPe * wordStride + b) * wordGap, want, myPe,
                            static_cast<int>(srcPe));
        }
        CclTdmA2aTakeTile(res4 + srcPe * chunk4, from + srcPe * chunk4, off, n, chunk4, ldsTile,
                          laneId, waveSize, true);
      }
    }
  }
}

// The rows of a warp's tile of tileRows rows that a rank's piece of a reduce takes with np ranks,
// 0 with more ranks than the tile has pairs of rows. From four rows on it is whole batches of
// four: CclTdmArSumPiece and CclTdmArSumUnit add whole batches of eight rows of 16 bytes a lane,
// which is four rows of a tile, and go a row at a time for any other piece (three ranks would
// otherwise have five rows each of sixteen, and no piece in whole batches).
__device__ __forceinline__ uint32_t CclTdmArSlotRows(uint32_t tileRows, uint32_t np) {
  const uint32_t rows = np <= tileRows / 2 ? tileRows / np : 0;
  return rows >= 4 ? rows & ~3U : rows;
}

// Whether the lanes read what the peers stored when a reduce adds pieces of `slot` elements
// out of the landing memory (CclTdmArSumPiece, CclTdmArSumUnit): not when the engine loads
// every piece, which it does with the landing memory and its regions on 128 bytes and pieces of
// two rows of a tile or more. The lanes then read LDS and this rank.s own input only, and need
// no acquire.
__device__ __forceinline__ bool CclTdmArLanesRead(const uint32_t* land, uint32_t region,
                                                  uint32_t slot) {
  return ((reinterpret_cast<uintptr_t>(land) | (region * 4)) & 127) != 0 ||
         slot < 2 * MORI_CCL_TDM_A2A_TILE_W;
}

// Four words of an all-reduce at once.
__device__ __forceinline__ uint4 CclArAdd4(uint4 a, uint4 b, int kind) {
  return make_uint4(CclArAdd(a.x, b.x, kind), CclArAdd(a.y, b.y, kind), CclArAdd(a.z, b.z, kind),
                    CclArAdd(a.w, b.w, kind));
}

// Sends the n elements a warp holds in its LDS tile to dst: a TDM store that is issued and not
// waited for when dst sits on 128 bytes and there are two rows or more, the lanes for the rest.
// The caller waits for the engine once it has issued every store out of the tile.
__device__ __forceinline__ void CclTdmArStoreTile(uint32_t* dst, uint32_t* ldsTile, uint32_t n,
                                                  bool sys, int laneId, int waveSize) {
  typedef int _v4i __attribute__((ext_vector_type(4)));
  typedef int _v8i __attribute__((ext_vector_type(8)));
  // The engine stores the elements from `at` up to `done`.
  uint32_t at = 0;
  uint32_t done = 0;
  const int rows = static_cast<int>(n / MORI_CCL_TDM_A2A_TILE_W);
  const uintptr_t d = reinterpret_cast<uintptr_t>(dst);
  gfx1250_TDM_GROUP1 g1;
  if ((d & 127) == 0 && rows >= 2) {
    g1 = CclTdmShape2D(MORI_CCL_TDM_A2A_TILE_W, rows);
    done = static_cast<uint32_t>(rows) * MORI_CCL_TDM_A2A_TILE_W;
  } else if ((d & 3) == 0) {
    // Off 128 bytes: the rows from the first boundary of dst on, whole pairs of them, from
    // where they are in the tile.
    const uint32_t first =
        (kCclTdmRowElems - (static_cast<uint32_t>(d >> 2) & (kCclTdmRowElems - 1))) &
        (kCclTdmRowElems - 1);
    if ((d & 127) != 0 && n >= first + 2 * kCclTdmRowElems) {
      at = first;
      done = first + ((n - first) & ~(2 * kCclTdmRowElems - 1));
      g1 = CclTdmA2aShapeShifted(done - at);
    }
  }
  if (done != 0) {
    gfx1250_TDM_GROUP0 g0;
    g0.ldsAddr(reinterpret_cast<uintptr_t>(ldsTile + at));
    g0.globalAddr(reinterpret_cast<uintptr_t>(dst + at));
    _v4i z4{0, 0, 0, 0};
    _v8i z8{0, 0, 0, 0, 0, 0, 0, 0};
    if (sys) {
      __builtin_amdgcn_tensor_store_from_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8, 0x18);
    } else {
      __builtin_amdgcn_tensor_store_from_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8, 0);
    }
  }
  for (uint32_t i = laneId; i < at; i += waveSize) {
    if (sys) {
      __scoped_atomic_store_n(dst + i, ldsTile[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    } else {
      dst[i] = ldsTile[i];
    }
  }
  for (uint32_t i = done + laneId; i < n; i += waveSize) {
    if (sys) {
      __scoped_atomic_store_n(dst + i, ldsTile[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    } else {
      dst[i] = ldsTile[i];
    }
  }
}

// GROUP1 for rows of rowElems 4-byte elements that start pitchElems apart in memory and land
// one after the other in LDS (TdmShapeGather of src/ops/dispatch_combine/intranode_1250x.hpp).
__device__ __forceinline__ gfx1250_TDM_GROUP1 CclTdmShapeRows(int rowElems, int rows,
                                                              uint32_t pitchElems) {
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(2);
  g1.tensorDim0(rowElems);
  g1.tensorDim1(rows);
  g1.tensorDim0Stride(pitchElems);
  g1.tensorDim1Stride(rows);
  g1.tileDim0(rowElems);
  g1.tileDim1(rows);
  return g1;
}

// Four elements of own at e, of which the first m - e exist when fewer than four do.
__device__ __forceinline__ uint4 CclArLoad4(const uint32_t* own, uint32_t e, uint32_t m) {
  uint4 v = make_uint4(0, 0, 0, 0);
  if (e + 4 <= m) {
    __builtin_memcpy(&v, own + e, 16);
  } else if (e < m) {
    v.x = own[e];
    if (e + 1 < m) v.y = own[e + 1];
    if (e + 2 < m) v.z = own[e + 2];
  }
  return v;
}

// Adds m elements at `off` of this rank's input `own` and of the np - 1 copies the peers left at
// land + s * region, m at most `slot` = the warp's LDS tile split in np, and returns where in the
// tile the sum is. One TDM load takes the piece of every rank's region, the regions being the
// rows of a tile `region` apart, so the engine is waited for once whatever np is; this rank's own
// region holds nothing and its row takes the sum. The lanes read `own` meanwhile, which is
// ordinary memory. The load is rounded up to whole 1024-byte rows, at least two: what it reads
// past m is inside the regions and is not used.
__device__ __forceinline__ uint32_t* CclTdmArSumPiece(const uint32_t* own, const uint32_t* land,
                                                      uint32_t region, uint32_t me, uint32_t np,
                                                      uint32_t off, uint32_t m, uint32_t slot,
                                                      uint32_t* ldsTile, int kind, int laneId,
                                                      int waveSize, uint32_t* out = nullptr) {
  const uint32_t rowE = static_cast<uint32_t>(waveSize) * 4;
  uint32_t width =
      (m + MORI_CCL_TDM_A2A_TILE_W - 1) / MORI_CCL_TDM_A2A_TILE_W * MORI_CCL_TDM_A2A_TILE_W;
  if (width < 2 * MORI_CCL_TDM_A2A_TILE_W) width = 2 * MORI_CCL_TDM_A2A_TILE_W;
  const bool tdm = ((reinterpret_cast<uintptr_t>(land + off) | (region * 4)) & 127) == 0 &&
                   width <= slot && np >= 2;
  if (tdm) {
    CclTdmIssueLoadSys(ldsTile, land + off,
                       CclTdmShapeRows(static_cast<int>(width), static_cast<int>(np),
                                       static_cast<uint32_t>(region)));
  }
  uint32_t* const res = tdm ? ldsTile + me * width : ldsTile;
  // A piece of whole batches of kRows rows of 16 bytes a lane (8 rows with 4 ranks on wave32):
  // the loads of a batch of this rank's elements go out together, the first batch while the
  // engine works. Any other piece goes a row at a time.
  constexpr uint32_t kRows = 8;
  const bool whole = tdm && m == width && width % (kRows * rowE) == 0;
  uint32_t e = static_cast<uint32_t>(laneId) * 4;
  uint4 o[kRows];
  if (whole) {
    for (uint32_t u = 0; u < kRows; ++u) __builtin_memcpy(&o[u], own + off + e + u * rowE, 16);
  }
  if (tdm) {
    __builtin_amdgcn_s_wait_tensorcnt(0);
    while (whole) {
      // Rank by rank, so that the reads of a rank's rows go out together.
      for (uint32_t s = 0; s < np; ++s) {
        if (s == me) continue;
        uint4 t[kRows];
        for (uint32_t u = 0; u < kRows; ++u) {
          t[u] = *reinterpret_cast<const uint4*>(ldsTile + s * width + e + u * rowE);
        }
        for (uint32_t u = 0; u < kRows; ++u) o[u] = CclArAdd4(o[u], t[u], kind);
      }
      for (uint32_t u = 0; u < kRows; ++u) {
        if (out != nullptr) {
          __builtin_memcpy(out + e + u * rowE, &o[u], 16);
        } else {
          *reinterpret_cast<uint4*>(res + e + u * rowE) = o[u];
        }
      }
      e += kRows * rowE;
      if (e >= width) break;
      for (uint32_t u = 0; u < kRows; ++u) __builtin_memcpy(&o[u], own + off + e + u * rowE, 16);
    }
    for (; !whole && e < width; e += rowE) {
      uint4 v = CclArLoad4(own + off, e, m);
      for (uint32_t s = 0; s < np; ++s) {
        if (s == me) continue;
        v = CclArAdd4(v, *reinterpret_cast<const uint4*>(ldsTile + s * width + e), kind);
      }
      *reinterpret_cast<uint4*>(res + e) = v;
    }
  } else {
    for (uint32_t q = static_cast<uint32_t>(laneId); q < m; q += static_cast<uint32_t>(waveSize)) {
      uint32_t v = own[off + q];
      for (uint32_t s = 0; s < np; ++s) {
        if (s != me) v = CclArAdd(v, land[s * region + off + q], kind);
      }
      ldsTile[q] = v;
    }
  }
  if (out != nullptr && whole) return nullptr;
  // The lanes of the warp wrote the piece; the engine reads it from here on.
  asm volatile("s_wait_dscnt 0x0" ::: "memory");
  return res;
}

// Whether CclTdmArSumUnit takes a unit of n elements at `off`, pieces of `slot`: whole pieces of
// whole batches of rows of 16 bytes a lane, at least two rows of a tile each, the landing
// memory on 128 bytes. `out` may sit anywhere: CclTdmArStoreTile stores from its first boundary.
__device__ __forceinline__ bool CclTdmArSumUnitFits(const uint32_t* land, uint32_t region,
                                                    uint32_t off, uint32_t n, uint32_t slot,
                                                    const uint32_t* out, int waveSize) {
  static_cast<void>(out);
  return ((reinterpret_cast<uintptr_t>(land + off) | (region * 4)) & 127) == 0 && n != 0 &&
         n % slot == 0 && slot >= 2 * MORI_CCL_TDM_A2A_TILE_W &&
         slot % (8 * 4 * static_cast<uint32_t>(waveSize)) == 0;
}

// Adds the n elements at `off` of this rank's input `own` and of the np - 1 copies the peers left
// at land + s * region into `out`, a piece of `slot` elements at a time as CclTdmArSumPiece does,
// with the engine kept busy across the pieces: the loads skip this rank's own row of the tile,
// which holds the sum, so the store of a piece and the loads of the next are issued together and
// waited for once. Two loads a piece for a rank that is neither the first nor the last.
// With `tile`, a second tile of LDS, the sums are gathered there instead and nothing is stored:
// the caller sends them from it, and the first wait of the next unit is the wait for that.
__device__ __forceinline__ void CclTdmArSumUnit(const uint32_t* own, const uint32_t* land,
                                                uint32_t region, uint32_t me, uint32_t np,
                                                uint32_t off, uint32_t n, uint32_t slot,
                                                uint32_t* ldsTile, int kind, int laneId,
                                                int waveSize, uint32_t* out, uint32_t* tile) {
  constexpr uint32_t kRows = 8;
  const uint32_t rowE = static_cast<uint32_t>(waveSize) * 4;
  auto rows = [&](uint32_t first, uint32_t count, uint32_t at) {
    if (count == 0) return;
    CclTdmIssueLoadSys(
        ldsTile + first * slot, land + first * region + at,
        count == 1 ? CclTdmShape2D(MORI_CCL_TDM_A2A_TILE_W,
                                   static_cast<int>(slot / MORI_CCL_TDM_A2A_TILE_W))
                   : CclTdmShapeRows(static_cast<int>(slot), static_cast<int>(count), region));
  };
  rows(0, me, off);
  rows(me + 1, np - 1 - me, off);
  for (uint32_t p = 0; p < n; p += slot) {
    uint32_t* const res = tile != nullptr ? tile + p : ldsTile + me * slot;
    uint32_t e = static_cast<uint32_t>(laneId) * 4;
    uint4 o[kRows];
    for (uint32_t u = 0; u < kRows; ++u) __builtin_memcpy(&o[u], own + off + p + e + u * rowE, 16);
    __builtin_amdgcn_s_wait_tensorcnt(0);
    // The rows of a batch are read rank by rank, so that the reads of a rank go out together.
    for (;;) {
      for (uint32_t s = 0; s < np; ++s) {
        if (s == me) continue;
        uint4 t[kRows];
        for (uint32_t u = 0; u < kRows; ++u) {
          t[u] = *reinterpret_cast<const uint4*>(ldsTile + s * slot + e + u * rowE);
        }
        for (uint32_t u = 0; u < kRows; ++u) o[u] = CclArAdd4(o[u], t[u], kind);
      }
      for (uint32_t u = 0; u < kRows; ++u) {
        // `tile` may sit anywhere in the LDS; this rank's row of the warp's own tile is on 16
        // bytes.
        if (tile != nullptr) {
          __builtin_memcpy(res + e + u * rowE, &o[u], 16);
        } else {
          *reinterpret_cast<uint4*>(res + e + u * rowE) = o[u];
        }
      }
      e += kRows * rowE;
      if (e >= slot) break;
      for (uint32_t u = 0; u < kRows; ++u) {
        __builtin_memcpy(&o[u], own + off + p + e + u * rowE, 16);
      }
    }
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    if (tile == nullptr) CclTdmArStoreTile(out + p, res, slot, false, laneId, waveSize);
    if (p + slot < n) {
      rows(0, me, off + p + slot);
      rows(me + 1, np - 1 - me, off + p + slot);
    }
  }
  if (tile == nullptr) __builtin_amdgcn_s_wait_tensorcnt(0);
}

// Of the items block blk takes (blk mod grid, on every rank), those for rank r: item numbers
// first + stride * q, q < count.
__device__ __forceinline__ void CclTdmA2aBlockItems(uint32_t blk, uint32_t grid, uint32_t np,
                                                    bool rotate, uint32_t r, uint32_t items,
                                                    uint32_t* first, uint32_t* stride,
                                                    uint32_t* count) {
  uint32_t j0 = np;
  for (uint32_t j = 0; j < np && j0 == np; ++j) {
    const uint32_t i = blk + grid * j;
    if ((rotate ? (i + i / grid) % np : i % np) == r) j0 = j;
  }
  uint32_t period = np;
  for (uint32_t j = j0 + 1; j < j0 + np && period == np; ++j) {
    const uint32_t i = blk + grid * j;
    if ((rotate ? (i + i / grid) % np : i % np) == r) period = j - j0;
  }
  *first = blk + grid * j0;
  *stride = grid * period;
  *count = (j0 < np && *first < items) ? (items - 1 - *first) / *stride + 1 : 0;
}

// Calls of at least this many bytes a rank (count * npes * 4) raise a word a block.
constexpr uint32_t kCclTdmArBlockWordsMinBytes = 64ULL << 20;

// An all-reduce in one transfer (srcStride 0: every rank sends its chunk4 elements whole and
// keeps the sum of all of them) or a reduce-scatter (srcStride chunk4: every rank sends chunk j
// to rank j and keeps the sum of the chunks sent to it), the sums taken while the data arrives:
// CclTdmA2aCopyOverlapped with the copy of a landed tile replaced by the sum of the tile over
// every rank. Every rank pushes into the half of every peer's landing memory, rank s at
// s * region of the half, and raises the tile's word; a warp whose own tiles are out takes
// pieces of landing tiles from the LDS counter `next`, waits for the words of that tile from
// every peer, and adds the piece of this rank's input and the copies in the half into res4. No
// rank waits for a whole buffer, and there is no handshake: the halves and the words order the
// calls as they do for CclTdmA2aCopyOverlapped. src4 and res4 must not overlap, except that
// res4 may be this rank's own chunk of src4, which is not pushed: the sum of a tile may be
// stored before another block has pushed that tile.
//   The landing memory is the output transit buffer, or the scratch the handle registered
// (landMemObj); the words are always in the output transit buffer.
__device__ __forceinline__ void CclTdmArOneOverlapped(
    int myPe, int npes, const uint32_t* src4, uint32_t* res4, uint32_t* localTransit,
    const application::SymmMemObjPtr& landMemObj,
    const application::SymmMemObjPtr& outputTransitMemObj, uint32_t chunk4, uint64_t call,
    uint32_t halfElems, uint32_t wordsElems, uint32_t grid, uint32_t blk, int warpId,
    uint32_t totalWarps, unsigned* next, uint32_t* ldsTile, int laneId, int waveSize, int kind,
    uint32_t srcStride) {
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  const uint32_t tiles = (chunk4 + MORI_CCL_TDM_A2A_TILE_ELEMS - 1) / MORI_CCL_TDM_A2A_TILE_ELEMS;
  const uint32_t items = tiles * np;
  const bool rotate = grid % np == 0;
  const uint32_t half = static_cast<uint32_t>(call & 1ULL) * halfElems;
  const uint32_t region = halfElems / np;
  const uint32_t tileStride =
      (region + MORI_CCL_TDM_A2A_TILE_ELEMS - 1) / MORI_CCL_TDM_A2A_TILE_ELEMS;
  // Large calls raise one word a block once its tiles are out, the word after the tile word of
  // (rank, block), instead of one a tile.
  const bool blockWords =
      tileStride >= grid && CclTdmA2aReach(chunk4, np) >= kCclTdmArBlockWordsMinBytes;

  // The tiles the warps of this block sum: those the same block of every peer pushes here.
  // With a word a block the push deals a tile for every peer, item t * (np - 1) + k being tile t
  // for rank (myPe + 1 + k) % np, so that no warp has an item of its own rank to pass over, and
  // block b sums the tiles whose first item is one of its own: the peers pushed their copies of
  // such a tile from the blocks b to b + np - 2.
  const uint32_t peers = np - 1;
  uint32_t first, stride, landing;
  if (blockWords) {
    uint32_t gcd = grid, rest = peers % grid;
    while (rest != 0) {
      const uint32_t r = gcd % rest;
      gcd = rest;
      rest = r;
    }
    stride = grid / gcd;
    first = tiles;
    for (uint32_t t = 0; t < stride && first == tiles; ++t) {
      if (t * peers % grid == blk) first = t;
    }
    landing = first < tiles ? (tiles - 1 - first) / stride + 1 : 0;
  } else {
    CclTdmA2aBlockItems(blk, grid, np, rotate, me, items, &first, &stride, &landing);
  }
  const uint32_t* const own = src4 + me * srcStride;
  const uint32_t* const land = reinterpret_cast<const uint32_t*>(landMemObj->localPtr) + half;
  const uint64_t* const words = reinterpret_cast<const uint64_t*>(localTransit + wordsElems);
  // More ranks than the tile has pairs of rows: a row at a time, all of it by the lanes.
  const uint32_t slotRows = CclTdmArSlotRows(MORI_CCL_TDM_A2A_TILE_H, np);
  const uint32_t slot = slotRows != 0 ? slotRows * MORI_CCL_TDM_A2A_TILE_W
                                      : static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_W);
  const uint32_t pieces = (MORI_CCL_TDM_A2A_TILE_ELEMS + slot - 1) / slot;
  // With a word a block a warp takes a whole tile, its pieces one after the other.
  const uint32_t per = blockWords ? pieces : 1;
  const uint32_t total = landing * pieces / per;

  const uint32_t pushItems = blockWords ? tiles * peers : items;
  for (uint32_t i = static_cast<uint32_t>(warpId) * grid + blk; i < pushItems; i += totalWarps) {
    const uint32_t tile = blockWords ? i / peers : i / np;
    const uint32_t destPe = blockWords ? (me + 1 + i % peers) % np
                            : rotate   ? (i + i / grid) % np
                                       : i % np;
    if (destPe == me) continue;
    const uint32_t off = tile * MORI_CCL_TDM_A2A_TILE_ELEMS;
    const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                           ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                           : chunk4 - off;
    const uint32_t* const src = src4 + destPe * srcStride + off;
    uint32_t* const dst =
        reinterpret_cast<uint32_t*>(landMemObj->GetAs<uint8_t*>(static_cast<int>(destPe))) + half +
        me * region + off;
    if (CclTdmA2aWarpCopySys(dst, src, n, ldsTile, laneId, waveSize, true, off, chunk4 - off - n)) {
      __threadfence_system();
    }
    if (blockWords) continue;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    if (laneId == 0) {
      uint64_t* const word = reinterpret_cast<uint64_t*>(
                                 reinterpret_cast<uint32_t*>(outputTransitMemObj->GetAs<uint8_t*>(
                                     static_cast<int>(destPe))) +
                                 wordsElems) +
                             (me * tileStride + tile) * kCclTdmA2aWordGap;
      __scoped_atomic_store_n(word, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
  }

  if (blockWords) {
    // One lane per peer, all in warp 0, as in CclTdmA2aCopyAfterPush.
    const bool peerLane = warpId == 0 && laneId < npes && laneId != myPe;
    __syncthreads();
    if (peerLane) {
      uint64_t* const word =
          reinterpret_cast<uint64_t*>(
              reinterpret_cast<uint32_t*>(outputTransitMemObj->GetAs<uint8_t*>(laneId)) +
              wordsElems) +
          (me * tileStride + blk) * kCclTdmA2aWordGap + 1;
      __scoped_atomic_store_n(word, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      CclTdmA2aWaitPeer(words +
                            (static_cast<uint32_t>(laneId) * tileStride +
                             (blk + (me + np - 1 - static_cast<uint32_t>(laneId)) % np) % grid) *
                                kCclTdmA2aWordGap +
                            1,
                        call, myPe, laneId);
    }
    __syncthreads();
    if (CclTdmArLanesRead(land, region, slot)) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
  }

  while (true) {
    unsigned q32 = 0;
    if (laneId == 0) q32 = atomicAdd(next, 1u);
    const uint32_t q = __shfl(q32, 0);
    if (q >= total) break;
    const uint32_t at = first + stride * (q * per / pieces);
    const uint32_t tile = blockWords ? at : at / np;
    const uint32_t off = tile * MORI_CCL_TDM_A2A_TILE_ELEMS;
    const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                           ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                           : chunk4 - off;
    const uint32_t p = q * per % pieces * slot;
    if (p >= n) continue;
    if (!blockWords) {
      if (laneId < npes && laneId != myPe) {
        CclTdmA2aWaitPeer(
            words + (static_cast<uint32_t>(laneId) * tileStride + tile) * kCclTdmA2aWordGap, call,
            myPe, laneId);
      }
      if (CclTdmArLanesRead(land, region, slot)) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      }
    }
    if (per != 1 && CclTdmArSumUnitFits(land, region, off, n, slot, res4 + off, waveSize)) {
      CclTdmArSumUnit(own, land, region, me, np, off, n, slot, ldsTile, kind, laneId, waveSize,
                      res4 + off, nullptr);
      continue;
    }
    for (uint32_t r = p; r < n && r < p + per * slot; r += slot) {
      const uint32_t m = r + slot <= n ? slot : n - r;
      uint32_t* const sum = CclTdmArSumPiece(own, land, region, me, np, off + r, m, slot, ldsTile,
                                             kind, laneId, waveSize, res4 + off + r);
      if (sum != nullptr) CclTdmArStoreTile(res4 + off + r, sum, m, false, laneId, waveSize);
      __builtin_amdgcn_s_wait_tensorcnt(0);
    }
  }
}

// Issues the load of n elements at src into lds: whole rows through TDM, the rest by the lanes.
__device__ __forceinline__ void CclTdmWideLoad(uint32_t* lds, const uint32_t* src, uint32_t n,
                                               int laneId, int waveSize) {
  // The engine loads the elements from `at` up to `done`.
  uint32_t at = 0;
  uint32_t done = 0;
  const int rows = static_cast<int>(n / MORI_CCL_TDM_A2A_TILE_W);
  const uintptr_t s = reinterpret_cast<uintptr_t>(src);
  if ((s & 127) == 0 && rows >= 2) {
    CclTdmIssueLoadSys(lds, src, CclTdmShape2D(MORI_CCL_TDM_A2A_TILE_W, rows));
    done = static_cast<uint32_t>(rows) * MORI_CCL_TDM_A2A_TILE_W;
  } else if ((s & 3) == 0 && (s & 127) != 0) {
    // Off 128 bytes: the rows from the first boundary of src on, whole pairs of them, to where
    // they belong in lds.
    const uint32_t first =
        (kCclTdmRowElems - (static_cast<uint32_t>(s >> 2) & (kCclTdmRowElems - 1))) &
        (kCclTdmRowElems - 1);
    if (n >= first + 2 * kCclTdmRowElems) {
      at = first;
      done = first + ((n - first) & ~(2 * kCclTdmRowElems - 1));
      CclTdmIssueLoadSys(lds + at, src + at, CclTdmA2aShapeShifted(done - at));
    }
  }
  for (uint32_t i = laneId; i < at; i += waveSize) lds[i] = src[i];
  for (uint32_t i = done + laneId; i < n; i += waveSize) lds[i] = src[i];
}

// An all-gather as lines in the kernel with extra blocks. Every peer gets the same chunk, so a
// warp of a transfer block packs a tile once and stores the lines to each of them: a third of the
// rows the engine packs. The extra blocks take what landed, a tile a warp, so the rows of the
// unpacking are spread over all the blocks of the kernel instead of the 64 that transfer. That
// is what lets a call too large for lines in CclTdmA2aLinesOverlapped go as lines, without the
// round trip of a word. A tile has tileLines lines, as many as give every transfer warp a tile
// and every warp of the extra blocks at most one to take; the caller has checked that a half
// holds the lines of every rank, lineRegion elements each. ownDone as in CclTdmWide.
__device__ __forceinline__ void CclTdmWideGatherLines(
    int myPe, int npes, const uint32_t* src4, uint32_t* res4, uint32_t* localTransit,
    const application::SymmMemObjPtr& outputTransitMemObj, uint32_t chunk4, uint64_t call,
    uint32_t halfElems, uint32_t tileLines, uint32_t lineRegion, uint32_t grid, uint32_t sumGrid,
    uint32_t blk, bool sums, int warpId, uint32_t warpsPerBlock, uint32_t* ldsTile, int laneId,
    int waveSize, const uint64_t* ownDone) {
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  const uint32_t half = static_cast<uint32_t>(call & 1ULL) * halfElems;
  const uint64_t stamp = CclTdmA2aStamp(call);
  const uint32_t tileData = (tileLines - 1) * kCclLineData + 2;
  const uint32_t tileLand = tileLines * kCclLineElems;
  const uint32_t tiles = (chunk4 + tileData - 1) / tileData;

  if (!sums) {
    const uint32_t pushWarps = grid * warpsPerBlock;
    const uint32_t first = static_cast<uint32_t>(warpId) * grid + blk;
    for (uint32_t t = first; t < tiles; t += pushWarps) {
      const uint32_t off = t * tileData;
      const uint32_t n = (off + tileData <= chunk4) ? tileData : chunk4 - off;
      const uint32_t lines = CclTdmA2aPackLines(src4 + off, n, stamp, ldsTile, laneId, waveSize);
      for (uint32_t k = 1; k < np; ++k) {
        uint32_t* const peer = reinterpret_cast<uint32_t*>(
            outputTransitMemObj->GetAs<uint8_t*>(static_cast<int>((me + k) % np)));
        CclTdmA2aStoreLines(peer + half + me * lineRegion + t * tileLand, ldsTile, lines, laneId,
                            waveSize);
      }
      __builtin_amdgcn_s_wait_tensorcnt(0);
    }
    return;
  }

  if (ownDone != nullptr && laneId == 0) {
    for (uint32_t b = 0; b < grid; ++b) {
      CclTdmA2aWaitLocal(ownDone + b, call, myPe, "this rank's transfer blocks");
    }
  }
  const uint32_t stride = sumGrid * warpsPerBlock;
  const uint32_t mine = static_cast<uint32_t>(warpId) * sumGrid + (blk - grid);
  // This rank's own chunk first, unless the output holds it already: the lines are a while.
  uint32_t* const own = res4 + me * chunk4;
  if (own != src4) {
    const uint32_t ownTiles =
        (chunk4 + MORI_CCL_TDM_A2A_TILE_ELEMS - 1) / MORI_CCL_TDM_A2A_TILE_ELEMS;
    for (uint32_t t = mine; t < ownTiles; t += stride) {
      const uint32_t off = t * MORI_CCL_TDM_A2A_TILE_ELEMS;
      const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                             ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                             : chunk4 - off;
      CclTdmA2aWarpCopy(own + off, src4 + off, n, ldsTile, laneId, waveSize);
    }
  }
  const uint32_t peers = np - 1;
  const uint32_t units = tiles * peers;
  const uint32_t* const from = localTransit + half;
  for (uint32_t u = mine; u < units; u += stride) {
    const uint32_t tile = u / peers;
    const uint32_t k = u % peers;
    const uint32_t s = k < me ? k : k + 1;
    const uint32_t off = tile * tileData;
    const uint32_t n = (off + tileData <= chunk4) ? tileData : chunk4 - off;
    CclTdmA2aTakeLines(res4 + s * chunk4 + off, from + s * lineRegion + tile * tileLand, n, stamp,
                       ldsTile, laneId, waveSize, myPe, static_cast<int>(s), true);
  }
}

// A reduce with lines: the all-reduce in two transfers (`gather`), lines both ways, or its first
// transfer and the sums, into res4: a reduce-scatter, or with srcStride 0 the all-reduce in one
// transfer, in which every rank sends the same chunk4 elements to all the others. No rank waits for
// a store to be through before it says so, nor says so: two round trips to the other GPUs less than
// with words. A line holds 30 elements and the stamp; line g of a chunk holds its elements from 30
// * g, so that whoever reads lines needs not know the tiles they came in.
//   Transfer blocks: a warp packs a tile of whole lines of the chunk for a rank and stores it at
// myPe * lineRegion of the half of that rank's scratch the call number selects.
//   The other blocks: a warp takes a piece of this rank's chunk, as many lines as an area
// holds, the pieces of a block in order from the counter `next` in LDS. Its LDS is an area of
// lines a rank, and with `early` one more. It loads the piece of every peer as it landed, lines
// and all, and packs this rank's own into the same form; the lanes add area to area, stamp slots
// included, which costs nothing and keeps the loop the plain one. The sum is stamped and sent to
// every peer as it is, at the third half of their scratch. For this rank's chunk of res4 it has
// the two elements put back behind each row: with `early` a second copy of it, in the last area,
// while the first is on its way; else the same copy, once the peers' sums have landed. Those
// land in the three areas the peers' data was in, are checked and stored into res4 the same way.
//   With more pieces than warps that sum, a warp of a transfer block takes pieces as well once
// its tiles are out, unless ownDone is set: no warp is then idle while pieces wait.
//   In place is safe as in CclTdmWide: a piece of a chunk is written only once every rank has
// sent its lines of it. ownDone as there. The caller has checked that a half holds npes regions
// of lineRegion elements and that the areas hold a line more than a row.
__device__ __forceinline__ void CclTdmWideReduceLinesAs(
    int myPe, int npes, const uint32_t* src4, uint32_t* res4,
    const application::SymmMemObjPtr& landMemObj, uint32_t chunk4, uint64_t call,
    uint32_t halfElems, uint32_t lineRegion, uint32_t grid, uint32_t sumGrid, uint32_t blk,
    bool sums, int warpId, uint32_t warpsPerBlock, uint32_t* ldsTile, uint32_t ldsWarp, int laneId,
    int waveSize, int kind, const uint64_t* ownDone, bool gather, uint32_t srcStride,
    unsigned* next, bool early) {
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  const uint32_t peers = np - 1;
  const uint32_t half = static_cast<uint32_t>(call & 1ULL) * halfElems;
  const uint64_t stamp = CclTdmA2aStamp(call);
  const uint32_t perRow = MORI_CCL_TDM_A2A_TILE_W / kCclLineElems;
  const uint32_t chunkLines = (chunk4 + kCclLineData - 1) / kCclLineData;

  if (!sums) {
    // A tile is as many lines, in whole rows, as give every warp of these blocks one tile, or
    // two: a warp with a tile more than the others is what the peers wait for. With more tiles
    // a warp the links are the bound, and the fewer tiles the better.
    const uint32_t pushWarps = grid * warpsPerBlock;
    const uint32_t most = ldsWarp / kCclLineElems - perRow;
    const uint32_t all = chunkLines * peers;
    const uint32_t rounds = (all + pushWarps * most - 1) / (pushWarps * most);
    uint32_t tileLines =
        ((all + pushWarps * rounds - 1) / (pushWarps * rounds) + perRow - 1) / perRow * perRow;
    if (tileLines < 2 * perRow) tileLines = 2 * perRow;
    if (tileLines > most || rounds > 2) tileLines = most;
    const uint32_t tileData = tileLines * kCclLineData;
    const uint32_t tiles = (chunk4 + tileData - 1) / tileData;
    const uint32_t items = tiles * peers;
    for (uint32_t i = static_cast<uint32_t>(warpId) * grid + blk; i < items; i += pushWarps) {
      const uint32_t tile = i / peers;
      const uint32_t k = i % peers;
      const uint32_t dest = k < me ? k : k + 1;
      const uint32_t off = tile * tileData;
      const uint32_t* const src = src4 + dest * srcStride + off;
      uint32_t lines = tileLines;
      if (off + tileData + 2 <= chunk4) {
        // Whole lines, and the two elements the engine reads past the last are the chunk's.
        CclTdmIssueLoadSys(ldsTile, src, CclTdmShapeLines(static_cast<int>(tileLines)));
        __builtin_amdgcn_s_wait_tensorcnt(0);
        for (uint32_t r = static_cast<uint32_t>(laneId); r < tileLines;
             r += static_cast<uint32_t>(waveSize)) {
          *reinterpret_cast<uint64_t*>(ldsTile + r * kCclLineElems + kCclLineData) = stamp;
        }
        asm volatile("s_wait_dscnt 0x0" ::: "memory");
      } else {
        lines = CclTdmA2aPackLines(src, chunk4 - off, stamp, ldsTile, laneId, waveSize);
      }
      uint32_t* const dst =
          reinterpret_cast<uint32_t*>(landMemObj->GetAs<uint8_t*>(static_cast<int>(dest))) + half +
          me * lineRegion + tile * tileLines * kCclLineElems;
      CclTdmA2aStoreLines(dst, ldsTile, lines, laneId, waveSize);
      __builtin_amdgcn_s_wait_tensorcnt(0);
    }
    // Its tiles out, a warp that transfers takes pieces like the others (below), unless those
    // wait for this rank's transfer, which ends with this warp.
    if (ownDone != nullptr) return;
  }

  if (sums && ownDone != nullptr && laneId == 0) {
    for (uint32_t b = 0; b < grid; ++b) {
      CclTdmA2aWaitLocal(ownDone + b, call, myPe, "this rank's transfer blocks");
    }
  }
  // A piece is as many lines, in whole rows, as give every warp of these blocks one piece, which
  // measures fastest: small pieces, but no more of them than warps. No fewer than one row, two
  // for an all-reduce, whose pieces cross the link twice; no more than two rows, or what the
  // areas of an all-reduce hold: one a rank, and with `early` one for the copy of the sum it keeps.
  const uint32_t sumWarps = sumGrid * warpsPerBlock;
  const uint32_t minLines = gather ? 2 * perRow : perRow;
  const uint32_t maxLines =
      gather ? ldsWarp / kCclLineElems / (early ? np + 1 : np) / perRow * perRow : 2 * perRow;
  uint32_t areaLines = ((chunkLines + sumWarps - 1) / sumWarps + perRow - 1) / perRow * perRow;
  if (areaLines < minLines) areaLines = minLines;
  if (areaLines > maxLines) areaLines = maxLines;
  const uint32_t area = areaLines * kCclLineElems;
  const uint32_t step = areaLines;
  const uint32_t pieces = (chunkLines + step - 1) / step;
  // With a piece a warp at most, the warps that sum have one each and the others none.
  const bool one = pieces <= sumWarps;
  if (!sums && one) return;
  const uint32_t* const own = src4 + me * srcStride;
  uint32_t* const mine = gather ? res4 + me * chunk4 : res4;
  const uint32_t* const scratch = reinterpret_cast<const uint32_t*>(landMemObj->localPtr);
  const uint32_t* const land = scratch + half;
  const uint32_t* const got = scratch + 2 * halfElems;
  uint32_t* const sent = ldsTile + me * area;
  // Pieces small enough leave an area for a second copy of the sum, which goes into this rank's
  // chunk while the first is on its way to the peers; larger ones wait for the peers' areas.
  uint32_t* const kept = early ? ldsTile + np * area : sent;
  const bool peerLane = laneId < npes && laneId != myPe;
  const uint32_t rowE = static_cast<uint32_t>(waveSize) * 4;

  // Loads `lines` lines a peer left at base + s * lineRegion + line0 into area s for every peer,
  // again until every line of every peer has the stamp.
  auto landed = [&](const uint32_t* base, uint32_t line0, uint32_t lines) {
    if (peerLane) {
      const uint64_t* const last =
          reinterpret_cast<const uint64_t*>(base + static_cast<uint32_t>(laneId) * lineRegion +
                                            (line0 + lines - 1) * kCclLineElems + kCclLineData);
      while (LoadControlFlag(last) != stamp) {
      }
    }
    for (;;) {
      if (lines < 2) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      for (uint32_t s = 0; s < np; ++s) {
        if (s == me) continue;
        const uint32_t* const at = base + s * lineRegion + line0 * kCclLineElems;
        if (lines >= 2) {
          CclTdmIssueLoadSys(ldsTile + s * area, at, CclTdmShapeLanded(lines));
        } else {
          for (uint32_t i = static_cast<uint32_t>(laneId); i < kCclLineElems;
               i += static_cast<uint32_t>(waveSize)) {
            ldsTile[s * area + i] = at[i];
          }
        }
      }
      __builtin_amdgcn_s_wait_tensorcnt(0);
      asm volatile("s_wait_dscnt 0x0" ::: "memory");
      bool stale = false;
      for (uint32_t s = 0; s < np; ++s) {
        if (s == me) continue;
        for (uint32_t r = static_cast<uint32_t>(laneId); r < lines;
             r += static_cast<uint32_t>(waveSize)) {
          stale = stale || *reinterpret_cast<const uint64_t*>(
                               ldsTile + s * area + r * kCclLineElems + kCclLineData) != stamp;
        }
      }
      if (__ballot(stale) == 0ull) break;
    }
  };
  // Stores the n elements of the lines at lds to dst, the two elements behind each row put back.
  auto unpack = [&](uint32_t* dst, uint32_t* lds, uint32_t n) {
    const uint32_t lines = (n + kCclLineData - 1) / kCclLineData;
    for (uint32_t r = static_cast<uint32_t>(laneId); r + 1 < lines;
         r += static_cast<uint32_t>(waveSize)) {
      *reinterpret_cast<uint64_t*>(lds + r * kCclLineElems + kCclLineData) =
          *reinterpret_cast<const uint64_t*>(lds + (r + 1) * kCclLineElems);
    }
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    uint32_t done = 0;
    const uint32_t whole = n >= (lines - 1) * kCclLineData + 2 ? lines - 1 : lines - 2;
    if (lines >= 3 && whole >= 2) {
      CclTdmIssueStore(dst, lds, CclTdmShapeLines(static_cast<int>(whole)));
      done = whole * kCclLineData + 2;
    }
    for (uint32_t e = done + laneId; e < n; e += waveSize) {
      dst[e] = lds[e / kCclLineData * kCclLineElems + e % kCclLineData];
    }
  };

  // Else the pieces of a block are every sumGrid-th one, taken in order from a counter in LDS.
  for (uint32_t taken = 0;; ++taken) {
    uint32_t q = taken == 0 ? static_cast<uint32_t>(warpId) * sumGrid + (blk - grid) : pieces;
    if (!one) {
      unsigned j32 = 0;
      if (laneId == 0) j32 = atomicAdd(next, 1u);
      q = (sums ? blk - grid : blk) + sumGrid * __shfl(j32, 0);
    }
    if (q >= pieces) break;
    const uint32_t line0 = q * step;
    const uint32_t lines = chunkLines - line0 < areaLines ? chunkLines - line0 : areaLines;
    const uint32_t off = line0 * kCclLineData;
    const uint32_t n = chunk4 - off < lines * kCclLineData ? chunk4 - off : lines * kCclLineData;

    landed(land, line0, lines);
    // This rank's own lines. The two elements the engine reads past the last may be another
    // piece's sum already, in place: they end up in a stamp slot nothing reads.
    if (off + lines * kCclLineData + 2 <= chunk4) {
      CclTdmIssueLoadSys(sent, own + off, CclTdmShapeLines(static_cast<int>(lines)));
      __builtin_amdgcn_s_wait_tensorcnt(0);
    } else {
      CclTdmA2aPackLines(own + off, n, stamp, sent, laneId, waveSize);
    }
    // Two rows at a time, rank by rank, so that the reads of a rank go out together; the areas
    // are whole pairs of rows. A loop for each of `early`: a branch in it would hold up the reads.
    auto add = [&](bool both) {
      for (uint32_t e = static_cast<uint32_t>(laneId) * 4; e < lines * kCclLineElems;
           e += 2 * rowE) {
        uint4 v0 = *reinterpret_cast<const uint4*>(sent + e);
        uint4 v1 = *reinterpret_cast<const uint4*>(sent + e + rowE);
        for (uint32_t s = 0; s < np; ++s) {
          if (s == me) continue;
          const uint4 t0 = *reinterpret_cast<const uint4*>(ldsTile + s * area + e);
          const uint4 t1 = *reinterpret_cast<const uint4*>(ldsTile + s * area + e + rowE);
          v0 = CclArAdd4(v0, t0, kind);
          v1 = CclArAdd4(v1, t1, kind);
        }
        *reinterpret_cast<uint4*>(sent + e) = v0;
        *reinterpret_cast<uint4*>(sent + e + rowE) = v1;
        if (both) {
          *reinterpret_cast<uint4*>(kept + e) = v0;
          *reinterpret_cast<uint4*>(kept + e + rowE) = v1;
        }
      }
    };
    if (early) {
      add(true);
    } else {
      add(false);
    }
    if (!gather) {
      // A reduce-scatter: the sum of this rank's chunk is all there is.
      unpack(mine + off, sent, n);
      __builtin_amdgcn_s_wait_tensorcnt(0);
      continue;
    }
    for (uint32_t r = static_cast<uint32_t>(laneId); r < lines;
         r += static_cast<uint32_t>(waveSize)) {
      *reinterpret_cast<uint64_t*>(sent + r * kCclLineElems + kCclLineData) = stamp;
    }
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    for (uint32_t k = 1; k < np; ++k) {
      uint32_t* const out = reinterpret_cast<uint32_t*>(
                                landMemObj->GetAs<uint8_t*>(static_cast<int>((me + k) % np))) +
                            2 * halfElems + me * lineRegion + line0 * kCclLineElems;
      CclTdmA2aStoreLines(out, sent, lines, laneId, waveSize);
    }
    if (early) unpack(mine + off, kept, n);

    // The peers' sums land in the areas their data was in, which nothing reads any more.
    landed(got, line0, lines);
    if (!early) unpack(mine + off, sent, n);
    for (uint32_t s = 0; s < np; ++s) {
      if (s == me) continue;
      unpack(res4 + s * chunk4 + off, ldsTile + s * area, n);
    }
    // The next piece packs into the areas these stores read.
    __builtin_amdgcn_s_wait_tensorcnt(0);
  }
}

// CclTdmWideReduceLinesAs with the areas an all-reduce in two transfers has room for: five when
// the pieces that give every warp one fit them, else four. One copy of the code for each, so
// that neither has the other's branches in its loops.
__device__ __forceinline__ void CclTdmWideReduceLines(
    int myPe, int npes, const uint32_t* src4, uint32_t* res4,
    const application::SymmMemObjPtr& landMemObj, uint32_t chunk4, uint64_t call,
    uint32_t halfElems, uint32_t lineRegion, uint32_t grid, uint32_t sumGrid, uint32_t blk,
    bool sums, int warpId, uint32_t warpsPerBlock, uint32_t* ldsTile, uint32_t ldsWarp, int laneId,
    int waveSize, int kind, const uint64_t* ownDone, bool gather, uint32_t srcStride,
    unsigned* next) {
  const uint32_t perRow = MORI_CCL_TDM_A2A_TILE_W / kCclLineElems;
  const uint32_t chunkLines = (chunk4 + kCclLineData - 1) / kCclLineData;
  const uint32_t sumWarps = sumGrid * warpsPerBlock;
  const uint32_t each = ((chunkLines + sumWarps - 1) / sumWarps + perRow - 1) / perRow * perRow;
  const uint32_t five =
      ldsWarp / kCclLineElems / (static_cast<uint32_t>(npes) + 1) / perRow * perRow;
  if (gather && each <= five) {
    CclTdmWideReduceLinesAs(myPe, npes, src4, res4, landMemObj, chunk4, call, halfElems, lineRegion,
                            grid, sumGrid, blk, sums, warpId, warpsPerBlock, ldsTile, ldsWarp,
                            laneId, waveSize, kind, ownDone, gather, srcStride, next, true);
  } else {
    CclTdmWideReduceLinesAs(myPe, npes, src4, res4, landMemObj, chunk4, call, halfElems, lineRegion,
                            grid, sumGrid, blk, sums, warpId, warpsPerBlock, ldsTile, ldsWarp,
                            laneId, waveSize, kind, ownDone, gather, srcStride, next, false);
  }
}

// A call in which some blocks transfer and the others take what lands meanwhile, so that
// neither waits for the other. A warp owns a tile of tileElems elements in LDS.
//   Transfer blocks (the first `grid` blocks) push as the all-to-all does: item i is tile
// i / npes for rank d(i), and a tile for rank r lands at myPe * region of the half of r's
// landing memory the call number selects. The warps of a block take its items, blk + grid * j,
// in order from a counter in `done` (LDS) and leave there the item they work on. Warp 0 tells
// every peer how many items of the block are out, the least of those, in word 5 of slot (myPe,
// block) among the tile words of the peer's output transit buffer, under the call number. A
// word to three peers costs a warp about as long as a tile takes to be through, so it tells
// while its own tile is on its way, and when the block is through.
//   The other sumGrid blocks, by what the call is:
//   kind 0        an all-to-all (srcStride chunk4) or an all-gather (srcStride 0) into res4,
//                 npes chunks. They take the tiles of every rank's chunk in order, wait for
//                 that rank to have the tile out, and copy it out of the landing memory; this
//                 rank's own chunk comes from its input, unless it is in place already.
//   a kind        a reduce (CclArAdd): an all-reduce in one transfer (srcStride 0: every rank
//                 sends its chunk4 elements whole and keeps the sum of all of them) or a
//                 reduce-scatter (srcStride chunk4: every rank sends chunk j to rank j and keeps
//                 the sum of the chunks sent to it). They take units of this rank's chunk as
//                 under gatherOff below, sum them into res4, and send nothing: the warps
//                 that sum work while the tiles arrive, those that transfer take units once
//                 they are through.
//   gatherOff     with a kind and srcStride chunk4: the all-reduce in two transfers, res4 the
//                 whole result. A unit is a whole tile of this rank's chunk when there are
//                 tiles enough for every warp, else a single piece. The units of a block are
//                 every sumGrid-th one, on every rank, taken in order by its warps from a
//                 counter in `done`. A warp sums the pieces of a unit into that chunk of res4
//                 (CclTdmArSumUnit), loads the tile back and sends it to every peer; a single
//                 piece goes out of LDS.
//                   With `direct` every rank's res4 is registered and reached through
//                 outputMemObj: the sums go straight into the peers' results. A warp that
//                 transfers leaves its tile of LDS, once it is through, to the warp that sums
//                 on its channel, which from then on gathers the sums of a unit there and
//                 sends them from it while it loads the next unit: no store of a piece and no
//                 load back. The last warp of a block to end tells every peer in word 7 of
//                 slot (myPe, block), and the call ends on the same word of each.
//                   Otherwise the sums go to the peers' landing memory at gatherOff, the third
//                 half; the warps that transfer take units as well once they are through; and
//                 a warp raises a word for its unit on every peer (words 8 to 15 of the slots
//                 of this rank, two words a slot for tiles), waits for the same word from each
//                 and copies their sums of the unit into res4.
//                   In place is safe: a piece of a chunk is written only once every rank has
//                 sent its copy of it. A rank ends a call only after every peer has sent it all
//                 its sums, so after its own tiles of that call were read: the third half needs
//                 no pair.
//   res4 may otherwise overlap what this rank sends only with ownDone set, the words of sync in
// which this rank's transfer blocks leave the call number when they are through: the other
// blocks then start after them. That is this rank's business alone; its peers run as ever.
//   The landing memory is the output transit buffer, or the scratch the handle registered
// (landMemObj); the words are always in the output transit buffer.
// 128 MiB a rank sends every peer: 512 MiB a rank with four ranks.
constexpr uint32_t kCclTdmWideOnceMinElems = 32U << 20;
__device__ __forceinline__ void CclTdmWide(
    int myPe, int npes, const uint32_t* src4, uint32_t* res4, uint32_t* localTransit,
    const application::SymmMemObjPtr& landMemObj,
    const application::SymmMemObjPtr& outputTransitMemObj, uint32_t chunk4, uint64_t call,
    uint32_t halfElems, uint32_t wordsElems, uint32_t grid, uint32_t sumGrid, uint32_t blk,
    bool sums, int warpId, uint32_t warpsPerBlock, unsigned* done, uint32_t* ldsTile, int laneId,
    int waveSize, int kind, uint32_t srcStride, const uint64_t* ownDone, uint32_t tileElems,
    uint32_t gatherOff, const application::SymmMemObjPtr& outputMemObj, bool direct,
    uint64_t* syncWords, bool reduces) {
  const uint32_t np = static_cast<uint32_t>(npes);
  const uint32_t me = static_cast<uint32_t>(myPe);
  const uint32_t tiles = (chunk4 + tileElems - 1) / tileElems;
  const uint32_t items = tiles * np;
  // What the transfer blocks push: a tile for every peer. All but the last eighth is dealt to
  // the blocks, a whole number of items a block.
  const uint32_t peers = np - 1;
  const uint32_t pushItems = tiles * peers;
  // An all-gather sends every peer the same tile. From kCclTdmWideOnceMinElems elements a rank
  // sends on, what is dealt is a tile for all of them, which a warp loads once and stores to
  // each: a third of the loads. Below that the warps have too few such items each to end
  // together, and a tile a peer is faster.
  const uint32_t per = kind == 0 && srcStride == 0 && chunk4 >= kCclTdmWideOnceMinElems ? peers : 1;
  const uint32_t headItems = (pushItems - pushItems / 8) / (grid * per) * (grid * per);
  // The slots of the tile words a tile of this kernel covers.
  const uint32_t tileSlots = tileElems / MORI_CCL_TDM_A2A_TILE_ELEMS;
  const uint32_t half = static_cast<uint32_t>(call & 1ULL) * halfElems;
  const uint32_t region = halfElems / np;
  const uint32_t tileStride =
      (region + MORI_CCL_TDM_A2A_TILE_ELEMS - 1) / MORI_CCL_TDM_A2A_TILE_ELEMS;
  const bool peerLane = laneId < npes && laneId != myPe;

  if (!sums) {
    // Item i = t * (npes - 1) + k is tile t for rank (myPe + 1 + k) % npes.
    //   The first headItems items are dealt: this block has those with i % grid == blk, its
    // warps take them in order from a counter in `done` (LDS) and leave there the one they
    // work on, and warp 0 tells every peer how many of the block's are out, the least of
    // those, in word 5 of slot (myPe, block) among the tile words of the peer's output transit
    // buffer, under the call number. A word to three peers costs a warp about as long as a
    // tile takes to be through, so it tells while its own tile is on its way.
    //   The last eighth is not dealt: the warps of all the blocks take those items from one
    // counter of the GPU, the cursor word of sync, which block 0 sets to the call number. The
    // blocks are not equally fast, and with only shares of their own the slowest would be
    // through after the others, the links idle meanwhile. Such a tile has a word of its own
    // on the rank it went to, word 6 of the slot of the tile, raised to the call number by the
    // warp that sent it while its next tile is on its way, or once it has no next.
    const uint32_t mine = headItems / per / grid;
    uint64_t* const cursor = syncWords + MORI_CCL_TDM_A2A_SYNC_CURSOR;
    if (blk == 0 && warpId == 0 && laneId == 0) {
      __scoped_atomic_store_n(cursor, call << 32, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    unsigned told = 0;
    auto tell = [&]() {
      unsigned least = mine;
      for (uint32_t w = 0; w < warpsPerBlock; ++w) {
        const unsigned d = __atomic_load_n(done + w, __ATOMIC_RELAXED);
        if (d < least) least = d;
      }
      if (least == told) return;
      told = least;
      if (peerLane) {
        uint64_t* const word =
            reinterpret_cast<uint64_t*>(
                reinterpret_cast<uint32_t*>(outputTransitMemObj->GetAs<uint8_t*>(laneId)) +
                wordsElems) +
            (me * tileStride + blk) * kCclTdmA2aWordGap + 5;
        __scoped_atomic_store_n(word, (call << 32) | told, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      }
    };
    bool dealt = true;
    uint64_t* through = nullptr;
    for (;;) {
      unsigned q32 = 0;
      if (dealt) {
        if (laneId == 0) {
          q32 = atomicAdd(done + warpsPerBlock, 1u);
          if (q32 > mine) q32 = mine;
          __atomic_store_n(done + warpId, q32, __ATOMIC_RELAXED);
        }
        q32 = __shfl(q32, 0);
        if (q32 >= mine) {
          dealt = false;
          // Block 0 set the counter when the call began; a call with nothing dealt may be here
          // before that.
          if (laneId == 0) {
            while (__scoped_atomic_load_n(cursor, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) <
                   (call << 32)) {
            }
          }
          continue;
        }
        q32 = (blk + grid * q32) * per;
      } else {
        if (laneId == 0) {
          q32 = static_cast<unsigned>(
              __scoped_atomic_fetch_add(cursor, 1ULL, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
        }
        q32 = headItems + __shfl(q32, 0);
        if (q32 >= pushItems) break;
      }
      // The items i to i + fan - 1 are one tile: one load, a store a peer.
      const uint32_t i = q32;
      const uint32_t fan = dealt ? per : 1;
      const uint32_t tile = i / peers;
      const uint32_t destPe = (me + 1 + i % peers) % np;
      const uint32_t off = tile * tileElems;
      const uint32_t n = (off + tileElems <= chunk4) ? tileElems : chunk4 - off;
      const uint32_t at = half + me * region + off;
      auto to = [&](uint32_t k) {
        return reinterpret_cast<uint32_t*>(
                   landMemObj->GetAs<uint8_t*>(static_cast<int>((me + 1 + (i + k) % peers) % np))) +
               at;
      };
      const uint32_t* const src = src4 + destPe * srcStride + off;
      const int rows = static_cast<int>(n / MORI_CCL_TDM_A2A_TILE_W);
      uintptr_t addrBits = reinterpret_cast<uintptr_t>(src);
      uintptr_t toBits = 0;
      for (uint32_t k = 0; k < fan; ++k) {
        addrBits |= reinterpret_cast<uintptr_t>(to(k));
        toBits |= reinterpret_cast<uintptr_t>(to(k)) ^ reinterpret_cast<uintptr_t>(to(0));
      }
      // What TDM takes: rows of the tile's width when every address sits on 128 bytes; else,
      // the peers' addresses being off 128 bytes alike, what CclTdmA2aPlanShifted finds.
      CclTdmA2aShifted p{0, 0, 0, 0};
      if ((addrBits & 127) == 0 && rows >= 2) {
        const gfx1250_TDM_GROUP1 g1 = CclTdmShape2D(MORI_CCL_TDM_A2A_TILE_W, rows);
        CclTdmIssueLoadSys(ldsTile, src, g1);
        __builtin_amdgcn_s_wait_tensorcnt(0);
        for (uint32_t k = 0; k < fan; ++k) CclTdmIssueStoreSys(to(k), ldsTile, g1);
        p.loadElems = p.storeElems = static_cast<uint32_t>(rows) * MORI_CCL_TDM_A2A_TILE_W;
      } else if ((toBits & 127) == 0) {
        // The load may start in the tile before and end in the one behind, inside the chunk.
        p = CclTdmA2aPlanShifted(to(0), src, n, off, chunk4 - off - n);
        if (p.storeElems != 0) {
          CclTdmIssueLoadSys(CclTdmA2aShiftedLds(p, ldsTile), src + p.loadAt,
                             CclTdmA2aShapeShifted(p.loadElems));
          __builtin_amdgcn_s_wait_tensorcnt(0);
          const gfx1250_TDM_GROUP1 g1 = CclTdmA2aShapeShifted(p.storeElems);
          for (uint32_t k = 0; k < fan; ++k) {
            CclTdmIssueStoreSys(to(k) + p.storeAt,
                                CclTdmA2aShiftedLds(p, ldsTile) + (p.storeAt - p.loadAt), g1);
          }
        }
      }
      const uint32_t sent = p.storeElems;
      // The words go out while the tile does: the warp waits as long for either to be through.
      if (through != nullptr && laneId == 0) {
        __scoped_atomic_store_n(through, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      }
      through = nullptr;
      if (warpId == 0) tell();
      if (sent != 0) __builtin_amdgcn_s_wait_tensorcnt(0);
      if (sent < n) {
        const uint32_t* const lds = CclTdmA2aShiftedLds(p, ldsTile);
        for (uint32_t k = 0; k < fan; ++k) {
          uint32_t* const dst = to(k);
          for (uint32_t e = laneId; e < p.storeAt; e += waveSize) {
            __scoped_atomic_store_n(dst + e, CclTdmA2aShiftedElem(p, src, lds, e), __ATOMIC_RELAXED,
                                    __MEMORY_SCOPE_SYSTEM);
          }
          for (uint32_t e = p.storeAt + sent + laneId; e < n; e += waveSize) {
            __scoped_atomic_store_n(dst + e, CclTdmA2aShiftedElem(p, src, lds, e), __ATOMIC_RELAXED,
                                    __MEMORY_SCOPE_SYSTEM);
          }
        }
        __threadfence_system();
      }
      if (!dealt) {
        through = reinterpret_cast<uint64_t*>(
                      reinterpret_cast<uint32_t*>(
                          outputTransitMemObj->GetAs<uint8_t*>(static_cast<int>(destPe))) +
                      wordsElems) +
                  (me * tileStride + tile * tileSlots) * kCclTdmA2aWordGap + 6;
      }
    }
    if (through != nullptr && laneId == 0) {
      __scoped_atomic_store_n(through, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    if (warpId == 0) {
      while (told != mine) tell();
    }
    // Through with its tiles in the all-reduce in two transfers: with `direct` the warp leaves
    // its tile of LDS to the warp that sums on its channel, and says so in `done`; otherwise
    // it takes units like the warps that sum, unless those wait for this rank's transfer.
    if (kind == 0) return;
    if (direct && laneId == 0) {
      __atomic_store_n(done + warpsPerBlock + 3 + warpId, 1u, __ATOMIC_RELAXED);
    }
    if (direct || ownDone != nullptr) return;
  }

  if (sums && ownDone != nullptr && laneId == 0) {
    for (uint32_t b = 0; b < grid; ++b) {
      CclTdmA2aWaitLocal(ownDone + b, call, myPe, "this rank's transfer blocks");
    }
  }
  const uint32_t sumWarp = static_cast<uint32_t>(warpId) * sumGrid + (blk - grid);
  const uint32_t totalSumWarps = sumGrid * warpsPerBlock;
  const uint32_t* const own = src4 + me * srcStride;
  const uint32_t* const land = reinterpret_cast<const uint32_t*>(landMemObj->localPtr) + half;
  const uint64_t* const words = reinterpret_cast<const uint64_t*>(localTransit + wordsElems);
  // Waits until tile t of rank s for this rank is through: by the count of the block that had
  // the item, or by the tile's own word if it was one of the last.
  auto landed = [&](uint32_t s, uint32_t t) {
    const uint32_t i = t * peers + (me + np - s - 1) % np;
    if (i < headItems) {
      const uint32_t u = i / per;
      CclTdmA2aWaitPeer(words + (s * tileStride + u % grid) * kCclTdmA2aWordGap + 5,
                        (call << 32) | (u / grid + 1), myPe, static_cast<int>(s));
    } else {
      CclTdmA2aWaitPeer(words + (s * tileStride + t * tileSlots) * kCclTdmA2aWordGap + 6, call,
                        myPe, static_cast<int>(s));
    }
  };

  if (kind == 0) {
    for (uint32_t u = sumWarp; u < items; u += totalSumWarps) {
      const uint32_t tile = u / np;
      const uint32_t s = u % np;
      const uint32_t off = tile * tileElems;
      const uint32_t n = (off + tileElems <= chunk4) ? tileElems : chunk4 - off;
      if (s == me) {
        if (res4 + me * chunk4 != own) {
          CclTdmA2aWarpCopy(res4 + me * chunk4 + off, own + off, n, ldsTile, laneId, waveSize, true,
                            off, chunk4 - off - n);
        }
        continue;
      }
      if (laneId == 0) landed(s, tile);
      if (CclTdmA2aCopyLanesReadSrc(res4 + s * chunk4 + off, land + s * region + off, n)) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      }
      CclTdmA2aWarpCopy(res4 + s * chunk4 + off, land + s * region + off, n, ldsTile, laneId,
                        waveSize);
    }
    return;
  }
  // The kernel of the lines carries no reduce in tiles: its callers never ask it for one.
  if (!reduces) return;

  // More ranks than the tile has pairs of rows: a row at a time, all of it by the lanes.
  const uint32_t tileRows = tileElems / MORI_CCL_TDM_A2A_TILE_W;
  const uint32_t slotRows = CclTdmArSlotRows(tileRows, np);
  const uint32_t slot = slotRows != 0 ? slotRows * MORI_CCL_TDM_A2A_TILE_W
                                      : static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_W);
  const bool sends = gatherOff != 0;
  uint32_t* const mine = sends ? res4 + me * chunk4 : res4;
  const uint32_t* const got = reinterpret_cast<const uint32_t*>(landMemObj->localPtr) + gatherOff;
  const uint32_t pieces = (tileElems + slot - 1) / slot;
  const uint32_t span = 2 * tiles >= sumGrid * warpsPerBlock ? pieces : 1;
  const uint32_t units = tiles * pieces / span;
  // The units of a block are every sumGrid-th one, on every rank, and its warps take them in
  // order from a counter in `done`: the warps that sum from the start, those that transfer
  // once they are through, so that neither kind is out of work while the other has some.
  const uint32_t b = sums ? blk - grid : blk;
  const uint32_t workers = direct || ownDone != nullptr ? warpsPerBlock : 2 * warpsPerBlock;
  unsigned* const next = done + warpsPerBlock + 1;
  unsigned* const out = next + 1;
  // The elements of piece q of this rank's chunk, 0 past the end, and where they start.
  auto piece = [&](uint32_t q, uint32_t& at) {
    const uint32_t off = q / pieces * tileElems;
    const uint32_t p = q % pieces * slot;
    at = off + p;
    if (off >= chunk4) return static_cast<uint32_t>(0);
    const uint32_t n = (off + tileElems <= chunk4) ? tileElems : chunk4 - off;
    if (p >= n) return static_cast<uint32_t>(0);
    return p + slot <= n ? slot : n - p;
  };
  // The same of unit u, `span` pieces.
  auto unit = [&](uint32_t u, uint32_t& at) {
    uint32_t n = piece(u * span, at);
    for (uint32_t q = 1; q < span; ++q) {
      uint32_t next = 0;
      n += piece(u * span + q, next);
    }
    return n;
  };
  // Sends n elements of the sum in LDS to every peer; whether the lanes stored any.
  auto send = [&](uint32_t* lds, uint32_t at, uint32_t n) {
    bool lanes = false;
    for (uint32_t k = 1; k < np; ++k) {
      const int peer = static_cast<int>((me + k) % np);
      uint32_t* const out =
          direct
              ? reinterpret_cast<uint32_t*>(outputMemObj->GetAs<uint8_t*>(peer)) + me * chunk4 + at
              : reinterpret_cast<uint32_t*>(landMemObj->GetAs<uint8_t*>(peer)) + gatherOff +
                    me * region + at;
      CclTdmArStoreTile(out, lds, n, true, laneId, waveSize);
      lanes = lanes || n % MORI_CCL_TDM_A2A_TILE_W != 0 || n < 2 * MORI_CCL_TDM_A2A_TILE_W ||
              (reinterpret_cast<uintptr_t>(out) & 127) != 0;
    }
    return lanes;
  };
  // The tile of the warp that transfers on this warp's channel, this warp's once that one is
  // through (`wide`).
  uint32_t* const pair = ldsTile - warpsPerBlock * (tileElems + kCclTdmA2aTileSlack);
  bool wide = false;
  for (;;) {
    unsigned j32 = 0;
    if (laneId == 0) j32 = atomicAdd(next, 1u);
    const uint32_t u = b + sumGrid * __shfl(j32, 0);
    if (u >= units) break;
    uint32_t at0 = 0;
    const uint32_t n = unit(u, at0);
    if (n == 0) continue;
    if (direct && !wide) {
      unsigned idle32 = 0;
      if (laneId == 0) {
        idle32 = __atomic_load_n(done + warpsPerBlock + 3 + warpId, __ATOMIC_RELAXED);
      }
      wide = __shfl(idle32, 0) != 0;
    }
    if (peerLane) landed(static_cast<uint32_t>(laneId), u * span / pieces);
    if (CclTdmArLanesRead(land, region, slot)) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
    bool lanesStored = false;
    const bool whole =
        span != 1 && CclTdmArSumUnitFits(land, region, at0, n, slot, mine + at0, waveSize);
    // The sums that go out are held in the LDS as far past a row as where they land on a peer:
    // in its output, which is as far off 128 bytes as this rank's, or in its landing memory.
    const uint32_t phase = CclTdmRowPhase(direct ? mine + at0 : got + me * region + at0);
    if (whole && wide) {
      CclTdmArSumUnit(own, land, region, me, np, at0, n, slot, ldsTile, kind, laneId, waveSize,
                      mine + at0, pair + phase);
      CclTdmArStoreTile(mine + at0, pair + phase, n, false, laneId, waveSize);
      if (send(pair + phase, at0, n)) __threadfence_system();
      continue;
    }
    if (whole) {
      CclTdmArSumUnit(own, land, region, me, np, at0, n, slot, ldsTile, kind, laneId, waveSize,
                      mine + at0, nullptr);
    } else {
      for (uint32_t q = 0; q < span; ++q) {
        uint32_t at = 0;
        const uint32_t m = piece(u * span + q, at);
        if (m == 0) continue;
        uint32_t* const sum = CclTdmArSumPiece(own, land, region, me, np, at, m, slot, ldsTile,
                                               kind, laneId, waveSize);
        CclTdmArStoreTile(mine + at, sum, m, false, laneId, waveSize);
        if (span == 1 && sends) lanesStored = send(sum, at, m) || lanesStored;
        __builtin_amdgcn_s_wait_tensorcnt(0);
      }
    }
    if (span != 1 && sends) {
      // A whole tile goes out at once, read back; so are what stores of its sums the lanes made.
      if (!whole) __threadfence();
      CclTdmWideLoad(ldsTile + phase, mine + at0, n, laneId, waveSize);
      __builtin_amdgcn_s_wait_tensorcnt(0);
      asm volatile("s_wait_dscnt 0x0" ::: "memory");
      lanesStored = send(ldsTile + phase, at0, n) || lanesStored;
      __builtin_amdgcn_s_wait_tensorcnt(0);
    }
    if (lanesStored) __threadfence_system();
    if (direct || !sends) continue;
    // The peers' sums of the unit are copied after their word for it: words 8 to 15 of the
    // slots of a rank, or two words a slot, a 128-byte line each, for whole tiles.
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    if (peerLane) {
      const uint32_t slotWord = span != 1 ? u / 2 * kCclTdmA2aWordGap + 8 + u % 2 * 16
                                          : u / 8 * kCclTdmA2aWordGap + 8 + u % 8;
      uint64_t* const word =
          reinterpret_cast<uint64_t*>(
              reinterpret_cast<uint32_t*>(outputTransitMemObj->GetAs<uint8_t*>(laneId)) +
              wordsElems) +
          me * tileStride * kCclTdmA2aWordGap + slotWord;
      __scoped_atomic_store_n(word, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      CclTdmA2aWaitPeer(
          words + static_cast<uint32_t>(laneId) * tileStride * kCclTdmA2aWordGap + slotWord, call,
          myPe, laneId);
    }
    // The lanes read what the peers sent only where the engine does not take it: the end of a
    // chunk that is not whole rows, or all of it off 128 bytes.
    bool lanesRead =
        span == 1 && (((reinterpret_cast<uintptr_t>(got) | (region * 4)) & 127) != 0 ||
                      n % MORI_CCL_TDM_A2A_TILE_W != 0 || n < 2 * MORI_CCL_TDM_A2A_TILE_W);
    for (uint32_t k = 1; span != 1 && k < np; ++k) {
      const uint32_t s = (me + k) % np;
      lanesRead = lanesRead ||
                  CclTdmA2aCopyLanesReadSrc(res4 + s * chunk4 + at0, got + s * region + at0, n);
    }
    if (lanesRead) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
    if (span != 1) {
      for (uint32_t k = 1; k < np; ++k) {
        const uint32_t s = (me + k) % np;
        CclTdmA2aWarpCopy(res4 + s * chunk4 + at0, got + s * region + at0, n, ldsTile, laneId,
                          waveSize);
      }
      continue;
    }
    // The pieces of all the peers fit the tile, which holds a piece of every rank.
    for (uint32_t k = 1; k < np; ++k) {
      CclTdmWideLoad(ldsTile + (k - 1) * slot, got + (me + k) % np * region + at0, n, laneId,
                     waveSize);
    }
    __builtin_amdgcn_s_wait_tensorcnt(0);
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    for (uint32_t k = 1; k < np; ++k) {
      CclTdmArStoreTile(res4 + (me + k) % np * chunk4 + at0, ldsTile + (k - 1) * slot, n, false,
                        laneId, waveSize);
    }
    __builtin_amdgcn_s_wait_tensorcnt(0);
  }
  __builtin_amdgcn_s_wait_tensorcnt(0);
  if (!direct) return;
  // The peers wrote their sums straight into this rank's result: the last warp of a block to
  // be through tells every peer so in word 7 of slot (myPe, block), and the call ends on the
  // same word of each peer.
  unsigned last32 = 0;
  if (laneId == 0) last32 = atomicAdd(out, 1u) + 1u == workers ? 1u : 0u;
  if (__shfl(last32, 0) != 0 && peerLane) {
    uint64_t* const word =
        reinterpret_cast<uint64_t*>(
            reinterpret_cast<uint32_t*>(outputTransitMemObj->GetAs<uint8_t*>(laneId)) +
            wordsElems) +
        (me * tileStride + b) * kCclTdmA2aWordGap + 7;
    __scoped_atomic_store_n(word, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    CclTdmA2aWaitPeer(
        words + (static_cast<uint32_t>(laneId) * tileStride + b) * kCclTdmA2aWordGap + 7, call,
        myPe, laneId);
  }
}

// A rank writes into memory a peer's caller reads between calls (the start of the output transit
// buffer, or a registered output) only once that peer has started the call. Block 0 exchanges a
// start token with every peer, one lane per peer so that a lane still waiting never holds back
// another lane's publish, and then lets the other blocks go through the go word.
// The token is what this rank publishes and atLeast the least value that means a peer has started
// this call: the call number for both in the zero-copy call; with registered outputs the token
// also carries this rank's registration in its low 32 bits, under the call number.
//
// With masks set (registered outputs), the peer lanes of block 0 then compare the tokens they
// waited for with this rank's registration myReg and leave two masks, one bit a rank, in masks[0]
// and masks[1] before the go word, and every block ends with them in sameMask and reachMask: the
// ranks whose output of this call belongs to the same registration, and those of them whose
// buffer the peers reach. Only block 0 reads the tokens, to keep the other blocks off the peers'
// flags.
__device__ __forceinline__ void CclTdmA2aStart(
    int myPe, int npes, const application::SymmMemObjPtr& flagsMemObj, uint64_t* go, uint64_t call,
    uint64_t token, uint64_t atLeast, uint32_t blk, int warpId, int laneId,
    uint64_t* masks = nullptr, uint32_t myReg = 0, uint64_t* sameMask = nullptr,
    uint64_t* reachMask = nullptr, uint64_t* scratchWord = nullptr,
    uint64_t* scratchMask = nullptr) {
  if (blk == 0) {
    const bool peerLane = warpId == 0 && laneId < npes && laneId != myPe;
    const uint64_t* const flag = reinterpret_cast<const uint64_t*>(flagsMemObj->localPtr) + laneId;
    if (peerLane) {
      PublishControlFlag(flagsMemObj, myPe, token, laneId);
      CclTdmA2aWaitPeer(flag, atLeast, myPe, laneId);
    }
    if (masks != nullptr && warpId == 0) {
      uint32_t peerTok = 0;
      if (peerLane) peerTok = static_cast<uint32_t>(LoadControlFlag(flag));
      // Bit 31 of a token: the peers reach that rank's scratch (all-reduce).
      const bool same = peerLane && myReg != 0 && ((peerTok >> 1) & 0x3FFFFFFFU) == myReg;
      const uint64_t sameBits = __ballot(same);
      const uint64_t reachBits = __ballot(same && (peerTok & 1U) != 0);
      const uint64_t scratchBits = __ballot(peerLane && (peerTok >> 31) != 0);
      if (laneId == 0) {
        *sameMask = sameBits;
        *reachMask = reachBits;
        if (scratchWord != nullptr) {
          *scratchMask = scratchBits;
          __scoped_atomic_store_n(scratchWord, (call << 32) | scratchBits, __ATOMIC_RELAXED,
                                  __MEMORY_SCOPE_DEVICE);
        }
        // Each mask goes under the call number, so that a block that reads one knows it is this
        // call's and waits for it otherwise, whatever the order the stores become visible in.
        __scoped_atomic_store_n(masks, (call << 32) | sameBits, __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(masks + 1, (call << 32) | reachBits, __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(masks + 2, call << 32, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      __scoped_atomic_store_n(go, call, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
  } else {
    if (threadIdx.x == 0) {
      CclTdmA2aWaitLocal(go, call, myPe, "block 0 to see every peer");
      if (masks != nullptr) {
        CclTdmA2aWaitLocal(masks, call << 32, myPe, "the masks of block 0");
        CclTdmA2aWaitLocal(masks + 1, call << 32, myPe, "the masks of block 0");
        if (scratchWord != nullptr) {
          CclTdmA2aWaitLocal(scratchWord, call << 32, myPe, "the masks of block 0");
          *scratchMask =
              __scoped_atomic_load_n(scratchWord, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) &
              0xFFFFFFFFULL;
        }
        *sameMask =
            __scoped_atomic_load_n(masks, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) & 0xFFFFFFFFULL;
        *reachMask = __scoped_atomic_load_n(masks + 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) &
                     0xFFFFFFFFULL;
      }
    }
    __syncthreads();
  }
}

}  // namespace detail

namespace detail {
// The end of a call as LL128 lines. The calls of a handle are numbered across its kernels, in
// the block's word of sync, and such a call launches fewer blocks the smaller it is: block 0
// leaves the number in the words of the blocks that were not launched as well, so that a
// later kernel with more blocks finds the same number in all of them.
__device__ __forceinline__ void CclTdmA2aCallDone(uint64_t* sync, uint64_t call, uint32_t blk,
                                                  uint32_t grid) {
  if (threadIdx.x == 0) {
    __scoped_atomic_store_n(sync + blk, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
  if (blk == 0) {
    for (uint32_t b = grid + threadIdx.x; b < MORI_CCL_TDM_A2A_MAX_BLOCKS; b += blockDim.x) {
      __scoped_atomic_store_n(sync + b, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
  }
}
}  // namespace detail

template <typename T>
__device__ __forceinline__ void TdmAll2allKernel_body(
    int myPe, int npes, T* input, const application::SymmMemObjPtr inputTransitMemObj,
    const application::SymmMemObjPtr outputTransitMemObj,
    const application::SymmMemObjPtr flagsMemObj, uint32_t elementCount, uint64_t* sync, T* output,
    uint32_t halfElems, uint32_t wordsElems, uint32_t llElems, uint32_t llHalfElems,
    const application::SymmMemObjPtr outputMemObj, uint64_t outputReg,
    const application::SymmMemObjPtr scratchMemObj) {
  static_assert(sizeof(T) % 4 == 0, "TdmAll2allKernel moves 4-byte words");
  if (elementCount == 0 || npes <= 0) return;

  const uint32_t chunk4 = elementCount * (sizeof(T) / 4);
  const int waveSize = warpSize;
  const int warpId = static_cast<int>(threadIdx.x) / waveSize;
  const int laneId = static_cast<int>(threadIdx.x) % waveSize;
  const int warpsPerBlock = (static_cast<int>(blockDim.x) + waveSize - 1) / waveSize;

  extern __shared__ char _cclTdmSmem[];
  uint32_t* ldsTile =
      reinterpret_cast<uint32_t*>(_cclTdmSmem) +
      static_cast<uint32_t>(warpId) * (MORI_CCL_TDM_A2A_TILE_ELEMS + detail::kCclTdmA2aTileSlack);

  uint32_t* const out4 = reinterpret_cast<uint32_t*>(output);
  uint32_t* const localTransit = reinterpret_cast<uint32_t*>(outputTransitMemObj->localPtr);
  const uint64_t grid = gridDim.x;
  const uint32_t blk = blockIdx.x;
  const uint32_t totalWarps = grid * static_cast<uint32_t>(warpsPerBlock);

  __shared__ uint64_t s_call;
  __shared__ uint64_t s_sameMask;
  __shared__ uint64_t s_reachMask;
  __shared__ uint64_t s_scratchMask;
  __shared__ unsigned s_nextPair;
  __shared__ unsigned s_segDone[detail::kCclTdmA2aSegments];
  if (threadIdx.x == 0) {
    s_call = __scoped_atomic_load_n(sync + blk, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1ULL;
    s_nextPair = 0;
  }
  __syncthreads();
  const uint64_t call = s_call;
  // Bit 63 of outputReg: an all-gather. Every rank gets the same chunk4 elements, the first of
  // input, instead of the chunk input holds for it; everything else is the all-to-all.
  const uint32_t srcStride = (outputReg >> 63) != 0 ? 0 : chunk4;

  if (llElems != 0) {
    // Bit 51 of outputReg: the LL128 area is in the scratch, ordinary memory, instead of the
    // output transit buffer, which is uncached and slow for the lanes that read the lines.
    const application::SymmMemObjPtr& llIn =
        ((outputReg >> 51) & 1ULL) != 0 ? scratchMemObj : outputTransitMemObj;
    // Bits 60-61 of outputReg: an all-reduce of the kind they name (CclArAdd).
    const int reduceKind = static_cast<int>((outputReg >> 60) & 3ULL);
    if (reduceKind != 0) {
      detail::CclTdmArLl128(myPe, npes, input, out4, llIn, chunk4 * 4, call,
                            (llElems + static_cast<uint32_t>(call & 1ULL) * llHalfElems) * 4,
                            static_cast<uint32_t>(warpId) * grid + blk, totalWarps, laneId,
                            reduceKind, srcStride * 4);
      detail::CclTdmA2aCallDone(sync, call, blk, static_cast<uint32_t>(grid));
      return;
    }
    detail::CclTdmA2aLl128(
        myPe, npes, input, out4 != nullptr ? out4 : localTransit, llIn, chunk4 * 4, call,
        (llElems + static_cast<uint32_t>(call & 1ULL) * llHalfElems) * 4,
        static_cast<uint32_t>(warpId) * grid + blk, totalWarps, laneId, waveSize, srcStride * 4);
    detail::CclTdmA2aCallDone(sync, call, blk, static_cast<uint32_t>(grid));
    return;
  }

  if (out4 != nullptr) {
    // The same on every rank: it depends on the call's size and the handle's half only.
    const uint32_t tileStride =
        (halfElems / static_cast<uint32_t>(npes) + MORI_CCL_TDM_A2A_TILE_ELEMS - 1) /
        MORI_CCL_TDM_A2A_TILE_ELEMS;
    const bool afterPush = npes >= 2 &&
                           detail::CclTdmA2aReach(chunk4, static_cast<uint32_t>(npes)) >=
                               detail::kCclTdmA2aCopyAfterPushMinBytes &&
                           tileStride >= grid;
    // Bits 40-46 of outputReg: the blocks that only copy, on a handle without registered outputs
    // whose scratch every rank reaches (bit 59); collective.py then passes the words of the
    // scratch.
    const uint32_t whileBlocks = static_cast<uint32_t>((outputReg >> 40) & 0x7FULL);
    if (afterPush && whileBlocks != 0 && whileBlocks < grid && (outputReg & 2ULL) == 0 &&
        ((outputReg >> 59) & 1ULL) != 0) {
      detail::CclTdmA2aCopyWhilePush(
          myPe, npes, reinterpret_cast<const uint32_t*>(input), out4, scratchMemObj, chunk4, call,
          static_cast<uint32_t>(call & 1ULL) * halfElems, wordsElems, tileStride,
          detail::kCclTdmA2aWordGap, static_cast<uint32_t>(grid), blk, warpId,
          static_cast<uint32_t>(warpsPerBlock), ldsTile, laneId, waveSize, whileBlocks, srcStride,
          sync + MORI_CCL_TDM_A2A_SYNC_CURSOR, outputTransitMemObj, ((outputReg >> 54) & 1ULL) != 0,
          static_cast<uint32_t>((outputReg >> 48) & 15ULL), s_segDone,
          sync + MORI_CCL_TDM_A2A_SYNC_GO, sync + MORI_CCL_TDM_A2A_SYNC_TAIL);
    } else if (afterPush) {
      // Ranks whose registered output this rank writes straight into, and ranks that write
      // straight into this rank's, one bit a rank. Both stay 0 on a handle without registrations.
      uint64_t sendDirect = 0;
      uint64_t recvDirect = 0;
      const uint64_t allPeers = ((1ULL << npes) - 1ULL) & ~(1ULL << myPe);
      if ((outputReg & 2ULL) != 0) {
        // The handle has registered outputs: the ranks tell each other, in the start token, which
        // registration their output of this call belongs to and whether peers reach it. A tile
        // lands in the receiver's output when sender and receiver hold the same registration and
        // the receiver's buffer could be exported, and in its transit half otherwise; both sides
        // decide from the two tokens, so ranks need not agree beforehand.
        const uint64_t myId = (outputReg >> 2) & 0x3FFFFFFFULL;
        const uint64_t token = (call << 32) | ((myId << 1) & 0x7FFFFFFEULL) | (outputReg & 1ULL);
        detail::CclTdmA2aStart(myPe, npes, flagsMemObj, sync + MORI_CCL_TDM_A2A_SYNC_GO, call,
                               token, call << 32, blk, warpId, laneId,
                               sync + MORI_CCL_TDM_A2A_SYNC_MASKS, static_cast<uint32_t>(myId),
                               &s_sameMask, &s_reachMask);
        if (outputMemObj.gpu != nullptr) sendDirect = s_reachMask;
        if ((outputReg & 1ULL) != 0) recvDirect = s_sameMask;
      }
      // With every peer delivering directly in both directions, some blocks only copy the
      // kept chunk (see CclTdmA2aCopyAfterPush). The kept chunk is 1 / npes of the data and the
      // other blocks push npes - 1 times as much, so the two end together with a number of
      // copy blocks that falls as the peers grow: of 64 blocks, 14 for 2 ranks, 7 for 3, 5 for 4.
      const uint32_t peerRanks = npes > 1 ? static_cast<uint32_t>(npes) - 1 : 1;
      const bool allDirect = (sendDirect & recvDirect & allPeers) == allPeers;
      // Bit 47 of outputReg: bits 40-46 are the blocks that push nothing, of a call on a link with
      // part of its lanes off (_TDM_A2A_LANES_OFF_COPY_BLOCKS in collective.py).
      const bool held = allDirect && ((outputReg >> 47) & 1ULL) != 0 && whileBlocks < grid;
      const uint32_t copyBlocks =
          held ? whileBlocks : (allDirect ? (5 * grid + 24 * peerRanks - 1) / (24 * peerRanks) : 0);
      const uint32_t half = static_cast<uint32_t>(call & 1ULL) * halfElems;
      detail::CclTdmA2aCopyAfterPush(myPe, npes, reinterpret_cast<const uint32_t*>(input), out4,
                                     localTransit + half, localTransit, outputMemObj, sendDirect,
                                     recvDirect, outputTransitMemObj, chunk4, call, half,
                                     wordsElems, tileStride, detail::kCclTdmA2aWordGap, grid, blk,
                                     warpId, totalWarps, ldsTile, laneId, waveSize, copyBlocks,
                                     sync + MORI_CCL_TDM_A2A_SYNC_CURSOR, srcStride, held);
    } else {
      // Bit 59: the handle has a scratch every rank reaches, and what the peers send lands
      // there instead of in the output transit buffer, which is uncached memory.
      const application::SymmMemObjPtr& landsIn =
          ((outputReg >> 59) & 1ULL) != 0 ? scratchMemObj : outputTransitMemObj;
      // Lines for a small call, if a half holds every rank's: a chunk as lines is 32 / 30 of
      // its size.
      const uint32_t lineRegion = (chunk4 + detail::kCclLineTileData - 1) /
                                  detail::kCclLineTileData * MORI_CCL_TDM_A2A_TILE_ELEMS;
      if (detail::CclTdmA2aReach(chunk4, static_cast<uint32_t>(npes)) <
              detail::kCclTdmA2aLinesMaxBytes &&
          lineRegion * static_cast<uint32_t>(npes) <= halfElems) {
        detail::CclTdmA2aLinesOverlapped(myPe, npes, reinterpret_cast<const uint32_t*>(input), out4,
                                         reinterpret_cast<uint32_t*>(landsIn->localPtr), landsIn,
                                         chunk4, call, halfElems, lineRegion, grid, blk, warpId,
                                         totalWarps, &s_nextPair, ldsTile, laneId, waveSize,
                                         srcStride);
      } else {
        detail::CclTdmA2aCopyOverlapped(myPe, npes, reinterpret_cast<const uint32_t*>(input), out4,
                                        localTransit, outputTransitMemObj, landsIn, chunk4, call,
                                        halfElems, wordsElems, grid, blk, warpId, totalWarps,
                                        &s_nextPair, ldsTile, laneId, waveSize, srcStride);
      }
    }
    if (threadIdx.x == 0) {
      __scoped_atomic_store_n(sync + blk, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    return;
  }

  const uint32_t tilesPerChunk =
      (chunk4 + MORI_CCL_TDM_A2A_TILE_ELEMS - 1) / MORI_CCL_TDM_A2A_TILE_ELEMS;
  const uint32_t items = tilesPerChunk * static_cast<uint32_t>(npes);
  const bool rotate = (grid % static_cast<uint64_t>(npes)) == 0;
  // One lane per peer, all in warp 0. Lanes of one warp run the publish together and then spin
  // together, so a lane that is still waiting never holds back another lane's publish.
  const bool peerLane = warpId == 0 && laneId < npes && laneId != myPe;
  // This block's word on peer laneId, and the same block's word from peer laneId here.
  uint64_t* peerWord = nullptr;
  const uint64_t* myWord = nullptr;
  if (peerLane) {
    peerWord = reinterpret_cast<uint64_t*>(
                   reinterpret_cast<uint32_t*>(outputTransitMemObj->GetAs<uint8_t*>(laneId)) +
                   wordsElems) +
               static_cast<uint32_t>(myPe) * grid + blk;
    myWord = reinterpret_cast<const uint64_t*>(localTransit + wordsElems) +
             static_cast<uint32_t>(laneId) * grid + blk;
  }

  detail::CclTdmA2aStart(myPe, npes, flagsMemObj, sync + MORI_CCL_TDM_A2A_SYNC_GO, call, call, call,
                         blk, warpId, laneId);

  // Large calls: push, one word per (peer, block), and nothing to copy. The words are the same
  // ones the loop below raises, word (rank, block) at u64 rank * grid + block.
  if (npes >= 2 && detail::CclTdmA2aReach(chunk4, static_cast<uint32_t>(npes)) >=
                       detail::kCclTdmA2aPushFirstMinBytes) {
    detail::CclTdmA2aCopyAfterPush(
        myPe, npes, reinterpret_cast<const uint32_t*>(input), localTransit, nullptr, localTransit,
        outputTransitMemObj, 0, 0, outputTransitMemObj, chunk4, call, 0, wordsElems, grid, 1, grid,
        blk, warpId, totalWarps, ldsTile, laneId, waveSize, 0, nullptr, srcStride, false);
    if (threadIdx.x == 0) {
      __scoped_atomic_store_n(sync + blk, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    return;
  }

  // Item i is tile i / npes of one destination's chunk. Warp ids are warp-major (warp * grid +
  // block), so one trip of the loop is spread over every block. When grid is a multiple of npes the
  // destination is also rotated by i / grid, so a block's warps write to different peers rather
  // than all to the same one; (tile, destination) stays one-to-one because i / grid is constant
  // over the npes items of a tile.
  {
    const uint32_t* src4 = reinterpret_cast<const uint32_t*>(input);
    for (uint32_t i = static_cast<uint32_t>(warpId) * grid + blk; i < items; i += totalWarps) {
      const uint32_t tile = i / npes;
      const int destPe = static_cast<int>(rotate ? (i + i / grid) % npes : i % npes);
      const uint32_t off = tile * MORI_CCL_TDM_A2A_TILE_ELEMS;
      const uint32_t n = (off + MORI_CCL_TDM_A2A_TILE_ELEMS <= chunk4)
                             ? static_cast<uint32_t>(MORI_CCL_TDM_A2A_TILE_ELEMS)
                             : chunk4 - off;
      // localPtr for the self chunk, so this does not depend on p2pPeerPtrs[myPe] being populated.
      uint32_t* dstRoot =
          destPe == myPe
              ? localTransit
              : reinterpret_cast<uint32_t*>(outputTransitMemObj->GetAs<uint8_t*>(destPe));
      detail::CclTdmA2aWarpCopy(dstRoot + static_cast<uint32_t>(myPe) * chunk4 + off,
                                src4 + static_cast<uint32_t>(destPe) * srcStride + off, n, ldsTile,
                                laneId, waveSize);
    }
  }

  // This block owns items blk, blk + grid, ... on every rank; those bound for this rank are the
  // tiles it waits for.
  bool landsHere = false;
  for (uint32_t i = blk; i < items && !landsHere; i += grid) {
    landsHere = static_cast<int>(rotate ? (i + i / grid) % npes : i % npes) == myPe;
  }

  if (blk < items) {
    // s_wait_tensorcnt(0) retired the engine; it does not order memory. The system-scope fence
    // makes this block's stores, tiles and lane remainders alike, visible before its word goes up,
    // and __syncthreads() makes warp 0's fence cover every warp of the block.
    __syncthreads();
    if (warpId == 0) {
      __threadfence_system();
      if (peerLane) {
        __scoped_atomic_store_n(peerWord, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      }
    }
  }
  if (landsHere) {
    if (peerLane) detail::CclTdmA2aWaitPeer(myWord, call, myPe, laneId);
    __syncthreads();
    // Peers fenced their bytes before raising the word; match it before anything reads them. Other
    // GPUs wrote them, which an agent-scope acquire does not cover.
    if (threadIdx.x == 0) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    __scoped_atomic_store_n(sync + blk, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
}

// The start tokens of a reduce handle and nothing else (detail::CclTdmA2aStart): bit 31 of a
// rank's token is bit 59 of outputReg, whether the peers reach this rank's scratch. Block 0
// leaves the ranks whose scratch is reached in sync[MORI_CCL_TDM_A2A_SYNC_SCRATCH], under the
// call number; collective.py runs this once when it builds the handle and reads the word back.
__device__ __forceinline__ void TdmReduceTokensKernel_body(
    int myPe, int npes, const application::SymmMemObjPtr flagsMemObj, uint64_t* sync,
    uint64_t outputReg) {
  if (npes < 2) return;
  const int waveSize = warpSize;
  const int warpId = static_cast<int>(threadIdx.x) / waveSize;
  const int laneId = static_cast<int>(threadIdx.x) % waveSize;
  const uint32_t blk = blockIdx.x;

  __shared__ uint64_t s_call;
  __shared__ uint64_t s_sameMask;
  __shared__ uint64_t s_reachMask;
  __shared__ uint64_t s_scratchMask;
  if (threadIdx.x == 0) {
    s_call = __scoped_atomic_load_n(sync + blk, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1ULL;
  }
  __syncthreads();
  const uint64_t call = s_call;
  const uint64_t token = (call << 32) | (((outputReg >> 59) & 1ULL) << 31);
  detail::CclTdmA2aStart(myPe, npes, flagsMemObj, sync + MORI_CCL_TDM_A2A_SYNC_GO, call, token,
                         call << 32, blk, warpId, laneId, sync + MORI_CCL_TDM_A2A_SYNC_MASKS, 0,
                         &s_sameMask, &s_reachMask, sync + MORI_CCL_TDM_A2A_SYNC_SCRATCH,
                         &s_scratchMask);
  if (threadIdx.x == 0) {
    __scoped_atomic_store_n(sync + blk, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
}

// The all-reduce in one transfer and the reduce-scatter of calls too large for LL128 lines,
// every block pushing and then summing (detail::CclTdmArOneOverlapped), with the arguments of
// TdmAll2allKernel_body. A kernel of its own: a wave has 128 registers, and this path in the
// kernel of the all-to-all spills to the stack, which is device memory.
//   Bits 60-61 of outputReg name the element type (CclArAdd). Bit 63: every rank sends its whole
// buffer and keeps the sum of all of them (the all-reduce). Bit 57: every rank sends chunk j to
// rank j and keeps the sum of the chunks sent to it (the reduce-scatter). Bit 59: every rank's
// scratch is reached, and what the peers send lands in it, ordinary memory, instead of the
// output transit buffer, which is uncached.
template <typename T>
__device__ __forceinline__ void TdmReduceOneKernel_body(
    int myPe, int npes, const T* input, const application::SymmMemObjPtr outputTransitMemObj,
    uint32_t elementCount, uint64_t* sync, T* output, uint32_t halfElems, uint32_t wordsElems,
    uint64_t outputReg, const application::SymmMemObjPtr scratchMemObj) {
  static_assert(sizeof(T) % 4 == 0, "TdmReduceOneKernel moves 4-byte words");
  if (elementCount == 0 || npes < 2 || output == nullptr) return;

  const uint32_t chunk4 = elementCount * (sizeof(T) / 4);
  const int waveSize = warpSize;
  const int warpId = static_cast<int>(threadIdx.x) / waveSize;
  const int laneId = static_cast<int>(threadIdx.x) % waveSize;
  const int warpsPerBlock = (static_cast<int>(blockDim.x) + waveSize - 1) / waveSize;

  extern __shared__ char _cclTdmSmem[];
  uint32_t* ldsTile =
      reinterpret_cast<uint32_t*>(_cclTdmSmem) +
      static_cast<uint32_t>(warpId) * (MORI_CCL_TDM_A2A_TILE_ELEMS + detail::kCclTdmA2aTileSlack);
  const uint64_t grid = gridDim.x;
  const uint32_t blk = blockIdx.x;

  // The calls of a handle are numbered across its kernels, in the block's word of sync.
  __shared__ uint64_t s_call;
  __shared__ unsigned s_next;
  if (threadIdx.x == 0) {
    s_call = __scoped_atomic_load_n(sync + blk, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1ULL;
    s_next = 0;
  }
  __syncthreads();
  const uint64_t call = s_call;

  const bool inScratch = ((outputReg >> 59) & 1ULL) != 0;
  detail::CclTdmArOneOverlapped(
      myPe, npes, reinterpret_cast<const uint32_t*>(input), reinterpret_cast<uint32_t*>(output),
      reinterpret_cast<uint32_t*>(inScratch ? scratchMemObj->localPtr
                                            : outputTransitMemObj->localPtr),
      inScratch ? scratchMemObj : outputTransitMemObj,
      inScratch ? scratchMemObj : outputTransitMemObj, chunk4, call, halfElems, wordsElems, grid,
      blk, warpId, grid * static_cast<uint32_t>(warpsPerBlock), &s_next, ldsTile, laneId, waveSize,
      static_cast<int>((outputReg >> 60) & 3ULL), (outputReg >> 63) != 0 ? 0 : chunk4);
  if (threadIdx.x == 0) {
    __scoped_atomic_store_n(sync + blk, call, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
}

// Large calls in which half the warps of a block transfer and the other half sum or copy
// (detail::CclTdmWide): the reduce-scatter, the all-reduce in one transfer, and the all-to-all
// or all-gather into an output no rank writes directly. The arguments are those of
// TdmReduceOneKernel_body. Bits 32-37 of outputReg: the rows
// of a warp's tile. Bit 39: the output overlaps what this rank sends. Bit 58: the all-reduce
// in two transfers (gatherOff). Bit 38: its sums go straight into the registered outputs
// (outputMemObj). Bits 60-61: the element type of a reduce, 0 for an
// all-to-all. Bit 63: every rank sends one chunk to all the others.
//   A block has eight channels into the TDM engine and warp w uses channel w % 8: the first
// eight warps transfer and the other eight sum or copy, one of each on a channel. Two warps that
// transfer take turns on a channel, a warp that sums gets on between the stores of one that
// transfers. The functions of detail see the two halves as the blocks of two grids of the same
// size, the second after the first.
//   A block numbers the call from its word of sync like every kernel of the handle. The warps
// that transfer leave the number there as soon as they are through, which is what the others
// wait for when the output overlaps what this rank sends.
template <typename T, bool kReduce>
__device__ __forceinline__ void TdmWideKernel_body(
    int myPe, int npes, const T* input, const application::SymmMemObjPtr outputTransitMemObj,
    uint32_t elementCount, uint64_t* sync, T* output, uint32_t halfElems, uint32_t wordsElems,
    uint64_t outputReg, const application::SymmMemObjPtr scratchMemObj,
    const application::SymmMemObjPtr outputMemObj) {
  static_assert(sizeof(T) % 4 == 0, "TdmWideKernel moves 4-byte words");
  if (elementCount == 0 || npes < 2 || output == nullptr) return;

  const uint32_t chunk4 = elementCount * (sizeof(T) / 4);
  const int waveSize = warpSize;
  const int laneId = static_cast<int>(threadIdx.x) % waveSize;
  const int blockWarp = static_cast<int>(threadIdx.x) / waveSize;
  const int warpsPerBlock = (static_cast<int>(blockDim.x) + waveSize - 1) / waveSize / 2;
  const bool sums = blockWarp >= warpsPerBlock;
  const int warpId = sums ? blockWarp - warpsPerBlock : blockWarp;

  extern __shared__ char _cclTdmSmem[];
  const uint32_t tileElems = ((outputReg >> 32) & 63ULL) * MORI_CCL_TDM_A2A_TILE_W;
  uint32_t* ldsTile = reinterpret_cast<uint32_t*>(_cclTdmSmem) +
                      static_cast<uint32_t>(blockWarp) * (tileElems + detail::kCclTdmA2aTileSlack);

  const uint32_t grid = gridDim.x;
  const uint32_t blk = sums ? grid + blockIdx.x : blockIdx.x;
  uint64_t* const mine = sync + blockIdx.x;

  __shared__ uint64_t s_call;
  __shared__ unsigned s_done[32];
  __shared__ unsigned s_through;
  if (threadIdx.x < 32) s_done[threadIdx.x] = 0;
  if (threadIdx.x == 0) {
    s_through = 0;
    s_call = __scoped_atomic_load_n(mine, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1ULL;
  }
  __syncthreads();
  const uint64_t call = s_call;
  auto through = [&]() {
    if (!sums && laneId == 0 &&
        atomicAdd(&s_through, 1u) + 1u == static_cast<unsigned>(warpsPerBlock)) {
      __scoped_atomic_store_n(mine, call, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
  };

  // kReduce: the kernel of the reduces in tiles, which has nothing of the lines; the other has
  // the lines and no reduce in tiles, so that neither carries the registers of both.
  if (!kReduce) {
    // Bit 48: an all-gather as lines, if a half holds every rank's. A tile has as many lines,
    // in whole rows, as give every transfer warp one and every other warp one to take at most.
    if (((outputReg >> 48) & 1ULL) != 0) {
      const uint32_t sumGrid = grid;
      const uint32_t warps = static_cast<uint32_t>(warpsPerBlock);
      uint32_t most = grid * warps;
      if (sumGrid * warps / static_cast<uint32_t>(npes - 1) < most) {
        most = sumGrid * warps / static_cast<uint32_t>(npes - 1);
      }
      const uint32_t perRow = MORI_CCL_TDM_A2A_TILE_W / detail::kCclLineElems;
      const uint32_t all = (chunk4 + detail::kCclLineData - 1) / detail::kCclLineData;
      uint32_t tileLines = ((all + most - 1) / most + perRow - 1) / perRow * perRow;
      if (tileLines > tileElems / detail::kCclLineElems) {
        tileLines = tileElems / detail::kCclLineElems;
      }
      const uint32_t tileData = (tileLines - 1) * detail::kCclLineData + 2;
      const uint32_t lineRegion =
          (chunk4 + tileData - 1) / tileData * tileLines * detail::kCclLineElems;
      if (lineRegion * static_cast<uint32_t>(npes) <= halfElems) {
        // Bit 59: the lines land in the scratch, as the tiles below do.
        const application::SymmMemObjPtr& landsIn =
            ((outputReg >> 59) & 1ULL) != 0 ? scratchMemObj : outputTransitMemObj;
        detail::CclTdmWideGatherLines(myPe, npes, reinterpret_cast<const uint32_t*>(input),
                                      reinterpret_cast<uint32_t*>(output),
                                      reinterpret_cast<uint32_t*>(landsIn->localPtr), landsIn,
                                      chunk4, call, halfElems, tileLines, lineRegion, grid, sumGrid,
                                      blk, sums, warpId, warps, ldsTile, laneId, waveSize,
                                      ((outputReg >> 39) & 1ULL) != 0 ? sync : nullptr);
        through();
        return;
      }
    }
    // Bit 49, with bit 59: a reduce as lines, the all-reduce in two transfers with bit 58, without
    // it a reduce-scatter or, with bit 63, the all-reduce in one transfer, if the areas of a warp
    // hold two rows of lines and a half holds every rank's lines.
    if (((outputReg >> 49) & 1ULL) != 0 && ((outputReg >> 59) & 1ULL) != 0) {
      const uint32_t perRow = MORI_CCL_TDM_A2A_TILE_W / detail::kCclLineElems;
      const uint32_t areaLines =
          tileElems / detail::kCclLineElems / (static_cast<uint32_t>(npes) + 1) / perRow * perRow;
      const uint32_t lineRegion =
          ((chunk4 + detail::kCclLineData - 1) / detail::kCclLineData * detail::kCclLineElems +
           MORI_CCL_TDM_A2A_TILE_ELEMS - 1) /
          MORI_CCL_TDM_A2A_TILE_ELEMS * MORI_CCL_TDM_A2A_TILE_ELEMS;
      if (areaLines >= 2 * perRow && lineRegion * static_cast<uint32_t>(npes) <= halfElems) {
        detail::CclTdmWideReduceLines(
            myPe, npes, reinterpret_cast<const uint32_t*>(input),
            reinterpret_cast<uint32_t*>(output), scratchMemObj, chunk4, call, halfElems, lineRegion,
            grid, grid, blk, sums, warpId, static_cast<uint32_t>(warpsPerBlock), ldsTile, tileElems,
            laneId, waveSize, static_cast<int>((outputReg >> 60) & 3ULL),
            ((outputReg >> 39) & 1ULL) != 0 ? sync : nullptr, ((outputReg >> 58) & 1ULL) != 0,
            ((outputReg >> 63) & 1ULL) != 0 && ((outputReg >> 58) & 1ULL) == 0 ? 0 : chunk4,
            s_done);
        through();
        return;
      }
    }
  }
  // Bit 59: every rank's scratch is reached, and the data lands in it instead of the output
  // transit buffer, which is uncached memory.
  const bool inScratch = ((outputReg >> 59) & 1ULL) != 0;
  detail::CclTdmWide(
      myPe, npes, reinterpret_cast<const uint32_t*>(input), reinterpret_cast<uint32_t*>(output),
      reinterpret_cast<uint32_t*>(kReduce ? scratchMemObj->localPtr
                                          : outputTransitMemObj->localPtr),
      inScratch ? scratchMemObj : outputTransitMemObj,
      kReduce ? scratchMemObj : outputTransitMemObj, chunk4, call, halfElems, wordsElems, grid,
      grid, blk, sums, warpId, static_cast<uint32_t>(warpsPerBlock), s_done, ldsTile, laneId,
      waveSize, static_cast<int>((outputReg >> 60) & 3ULL), (outputReg >> 63) != 0 ? 0 : chunk4,
      ((outputReg >> 39) & 1ULL) != 0 ? sync : nullptr, tileElems,
      ((outputReg >> 58) & 1ULL) != 0 ? 2 * halfElems : 0, outputMemObj,
      ((outputReg >> 38) & 1ULL) != 0, sync, kReduce);
  through();
}

}  // namespace collective
}  // namespace mori
