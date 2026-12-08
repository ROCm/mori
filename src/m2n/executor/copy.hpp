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

// The chunk copy loop, for kernels and host tests alike: the host tests run this
// exact code with one lane, so the stream cutting, the copy widths and the
// segment search are checked without a GPU.
#pragma once

#include <cstddef>
#include <cstdint>

#include "src/m2n/executor/device_types.hpp"

namespace mori::m2n::executor {

// A 16-byte unit. A vector, not a struct: copying a struct is a memcpy, and the
// compiler kept some of those copies in LDS or scratch instead of registers.
typedef uint64_t Bytes16 __attribute__((vector_size(16)));

M2N_HD M2N_ALWAYS_INLINE uint64_t Rotl(uint64_t x, uint32_t r) {
  r &= 63;
  return r ? (x << r) | (x >> (64 - r)) : x;
}

// Folds a moved unit into a chunk checksum: XOR of its 8-byte words (or the
// whole unit), each rotated by its stream position, so a word in the wrong place
// or a missing word changes the result. Independent of which lane moved it.
template <typename T>
M2N_HD M2N_ALWAYS_INLINE uint64_t FoldUnit(const T& v, uint64_t p) {
  if constexpr (sizeof(T) == 16) {
    return Rotl(v[0] ^ p, uint32_t((p / 8) * 7)) ^ Rotl(v[1] ^ (p + 8), uint32_t((p / 8 + 1) * 7));
  } else if constexpr (sizeof(T) == 8) {
    return Rotl(static_cast<uint64_t>(v) ^ p, uint32_t((p / 8) * 7));
  } else {
    return Rotl(static_cast<uint64_t>(v) ^ p, uint32_t(p * 7));
  }
}

// How TileOffset maps a segment: one run, or runs whose divisions fit in 32 bits (a
// 64-bit division costs a GPU several times as much), or the general case.
enum class TileMap { kFlat, kNarrow, kWide };

M2N_HD M2N_ALWAYS_INLINE TileMap MapOf(const SegDesc& s) {
  if (s.count0 == 1 && s.count1 == 1) return TileMap::kFlat;
  return ((s.bytes | s.inner | s.count1) >> 32) == 0 ? TileMap::kNarrow : TileMap::kWide;
}

// Where stream byte `local` of segment `s` (counted from the segment's start) sits
// in its tile: the outer level first, then the inner level, then the byte in the run.
M2N_HD M2N_ALWAYS_INLINE uint64_t TileOffset(const SegDesc& s, uint64_t local, TileMap map) {
  if (map == TileMap::kFlat) return local;
  uint64_t run, outer;
  if (map == TileMap::kNarrow) {  // local < s.bytes < 2^32
    const uint32_t r = static_cast<uint32_t>(local) / static_cast<uint32_t>(s.inner);
    run = r;
    outer = r / static_cast<uint32_t>(s.count1);
  } else {
    run = local / s.inner;
    outer = run / s.count1;
  }
  return outer * s.stride0 + (run - outer * s.count1) * s.stride1 + (local - run * s.inner);
}

// Copies stream bytes [lo, hi) of segment `s` between its tile and a chunk payload
// that starts at stream byte chunkLo, in units of T. Lane `lane` of `lanes` takes
// units lane, lane + lanes, ...: four per pass, all loaded before any is stored, so a
// wave keeps four loads in flight instead of waiting out each one; the last units go
// one at a time. The four are separate variables, not arrays: an array the compiler
// cannot keep in registers goes to scratch memory. kChecksum folds every moved unit
// into *checksum (MORI_M2N_CHECKSUM), in a kernel of its own.
template <typename T, bool kChecksum = false>
M2N_HD M2N_ALWAYS_INLINE void CopyUnits(const SegDesc& s, uint64_t lo, uint64_t hi,
                                        uint64_t chunkLo, char* payload, bool pack, uint32_t lane,
                                        uint32_t lanes, uint64_t* checksum = nullptr) {
  const uint64_t n = (hi - lo) / sizeof(T);
  const TileMap map = MapOf(s);
  char* const tileBase = reinterpret_cast<char*>(s.addr);
  const uint64_t step = lanes;
  // Where unit u is read from and written to. Returned by value: nothing here takes
  // the address of a local, which would keep it in scratch memory.
  struct Ends {
    T* from;
    T* to;
  };
  const auto ends = [&](uint64_t u) -> Ends {
    const uint64_t p = lo + u * sizeof(T);
    T* slot = reinterpret_cast<T*>(payload + (p - chunkLo));
    T* tile = reinterpret_cast<T*>(tileBase + TileOffset(s, p - s.streamOffset, map));
    return pack ? Ends{tile, slot} : Ends{slot, tile};
  };
  uint64_t u = lane;
  for (; u + 3 * step < n; u += 4 * step) {
    const Ends e0 = ends(u);
    const Ends e1 = ends(u + step);
    const Ends e2 = ends(u + 2 * step);
    const Ends e3 = ends(u + 3 * step);
    const T v0 = *e0.from;
    const T v1 = *e1.from;
    const T v2 = *e2.from;
    const T v3 = *e3.from;
    *e0.to = v0;
    *e1.to = v1;
    *e2.to = v2;
    *e3.to = v3;
    if constexpr (kChecksum) {
      *checksum ^= FoldUnit(v0, lo + u * sizeof(T) - chunkLo) ^
                   FoldUnit(v1, lo + (u + step) * sizeof(T) - chunkLo) ^
                   FoldUnit(v2, lo + (u + 2 * step) * sizeof(T) - chunkLo) ^
                   FoldUnit(v3, lo + (u + 3 * step) * sizeof(T) - chunkLo);
    }
  }
  for (; u < n; u += step) {
    const Ends e = ends(u);
    const T v = *e.from;
    *e.to = v;
    if constexpr (kChecksum) *checksum ^= FoldUnit(v, lo + u * sizeof(T) - chunkLo);
  }
}

// Copies stream bytes [lo, hi) of one pair's stream, whose segments are
// segs[segBegin, segEnd) in stream order, between the tiles and a payload that
// starts at stream byte chunkLo. pack: tiles to payload; else payload to tiles.
template <bool kChecksum = false>
M2N_HD M2N_ALWAYS_INLINE void CopyStreamRange(const SegDesc* segs, uint32_t segBegin,
                                              uint32_t segEnd, uint64_t lo, uint64_t hi,
                                              uint64_t chunkLo, char* payload, bool pack,
                                              uint32_t lane, uint32_t lanes,
                                              uint64_t* checksum = nullptr) {
  if (segBegin >= segEnd || lo >= hi) return;
  // The last segment starting at or before lo; the first one starts at 0.
  uint32_t b = segBegin, e = segEnd;
  while (e - b > 1) {
    const uint32_t m = b + (e - b) / 2;
    if (segs[m].streamOffset <= lo) {
      b = m;
    } else {
      e = m;
    }
  }
  for (uint32_t k = b; k < segEnd; ++k) {
    const SegDesc s = segs[k];
    if (s.streamOffset >= hi) break;
    const uint64_t end = s.streamOffset + s.bytes;
    const uint64_t x = s.streamOffset > lo ? s.streamOffset : lo;
    const uint64_t y = end < hi ? end : hi;
    if (x >= y) continue;
    switch (s.unit) {
      case 16:
        CopyUnits<Bytes16, kChecksum>(s, x, y, chunkLo, payload, pack, lane, lanes, checksum);
        break;
      case 8:
        CopyUnits<uint64_t, kChecksum>(s, x, y, chunkLo, payload, pack, lane, lanes, checksum);
        break;
      case 4:
        CopyUnits<uint32_t, kChecksum>(s, x, y, chunkLo, payload, pack, lane, lanes, checksum);
        break;
      case 2:
        CopyUnits<uint16_t, kChecksum>(s, x, y, chunkLo, payload, pack, lane, lanes, checksum);
        break;
      default:
        CopyUnits<uint8_t, kChecksum>(s, x, y, chunkLo, payload, pack, lane, lanes, checksum);
        break;
    }
  }
}

}  // namespace mori::m2n::executor
