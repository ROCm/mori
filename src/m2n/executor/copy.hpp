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

#include <cstdint>

#include "src/m2n/executor/device_types.hpp"

namespace mori::m2n::executor {

struct alignas(16) Bytes16 {
  uint64_t lo;
  uint64_t hi;
};

// Copies stream bytes [lo, hi) of segment `s` between its tile and a chunk
// payload that starts at stream byte chunkLo, in units of T. Lane `lane` of
// `lanes` takes every lanes-th unit.
M2N_HD inline uint64_t Rotl(uint64_t x, uint32_t r) {
  r &= 63;
  return r ? (x << r) | (x >> (64 - r)) : x;
}

// Folds a moved unit into a chunk checksum: XOR of its 8-byte words (or the
// whole unit), each rotated by its stream position, so a word in the wrong place
// or a missing word changes the result. Independent of which lane moved it.
template <typename T>
M2N_HD inline uint64_t FoldUnit(const T& v, uint64_t p) {
  uint64_t h = 0;
  if constexpr (sizeof(T) >= 8) {
    const uint64_t* w = reinterpret_cast<const uint64_t*>(&v);
    for (size_t i = 0; i < sizeof(T) / 8; ++i) h ^= Rotl(w[i] ^ (p + 8 * i), uint32_t((p / 8 + i) * 7));
  } else {
    h = Rotl(static_cast<uint64_t>(v) ^ p, uint32_t(p * 7));
  }
  return h;
}

template <typename T>
M2N_HD inline void CopyUnits(const SegDesc& s, uint64_t lo, uint64_t hi, uint64_t chunkLo,
                             char* payload, bool pack, uint32_t lane, uint32_t lanes,
                             uint64_t* checksum = nullptr) {
  const uint64_t n = (hi - lo) / sizeof(T);
  const bool flat = s.count0 == 1 && s.count1 == 1;
  for (uint64_t u = lane; u < n; u += lanes) {
    const uint64_t p = lo + u * sizeof(T);
    const uint64_t local = p - s.streamOffset;
    uint64_t off = local;
    if (!flat) {
      const uint64_t run = local / s.inner;
      const uint64_t outer = run / s.count1;
      off = outer * s.stride0 + (run - outer * s.count1) * s.stride1 + (local - run * s.inner);
    }
    T* slot = reinterpret_cast<T*>(payload + (p - chunkLo));
    T* tile = reinterpret_cast<T*>(reinterpret_cast<char*>(s.addr) + off);
    const T v = pack ? *tile : *slot;
    if (pack) {
      *slot = v;
    } else {
      *tile = v;
    }
    if (checksum) *checksum ^= FoldUnit(v, p - chunkLo);
  }
}

// Copies stream bytes [lo, hi) of one pair's stream, whose segments are
// segs[segBegin, segEnd) in stream order, between the tiles and a payload that
// starts at stream byte chunkLo. pack: tiles to payload; else payload to tiles.
M2N_HD inline void CopyStreamRange(const SegDesc* segs, uint32_t segBegin, uint32_t segEnd,
                                   uint64_t lo, uint64_t hi, uint64_t chunkLo, char* payload,
                                   bool pack, uint32_t lane, uint32_t lanes,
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
        CopyUnits<Bytes16>(s, x, y, chunkLo, payload, pack, lane, lanes, checksum);
        break;
      case 8:
        CopyUnits<uint64_t>(s, x, y, chunkLo, payload, pack, lane, lanes, checksum);
        break;
      case 4:
        CopyUnits<uint32_t>(s, x, y, chunkLo, payload, pack, lane, lanes, checksum);
        break;
      case 2:
        CopyUnits<uint16_t>(s, x, y, chunkLo, payload, pack, lane, lanes, checksum);
        break;
      default:
        CopyUnits<uint8_t>(s, x, y, chunkLo, payload, pack, lane, lanes, checksum);
        break;
    }
  }
}

}  // namespace mori::m2n::executor
