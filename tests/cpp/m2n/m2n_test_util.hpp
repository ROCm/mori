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

// Helpers shared by the M2N tests: layouts, and the bytes a rank's tile must
// hold, computed from the descriptor itself rather than from the planner.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "src/m2n/planner/layout.hpp"

namespace m2n_test {

using mori::m2n::planner::TensorLayout;
inline constexpr int R = mori::m2n::planner::kReplicate;

inline TensorLayout Layout(std::vector<uint64_t> local, uint32_t elementBytes,
                           std::vector<int> mesh, int startRank, std::vector<int> placements) {
  TensorLayout t;
  t.localShape = std::move(local);
  t.elementBytes = elementBytes;
  t.mesh.dims = std::move(mesh);
  t.mesh.startRank = startRank;
  t.placements = std::move(placements);
  return t;
}

inline int MeshSize(const TensorLayout& t) {
  int size = 1;
  for (int x : t.mesh.dims) size *= x;
  return size;
}

inline bool InMesh(const TensorLayout& t, int rank) {
  return rank >= t.mesh.startRank && rank < t.mesh.startRank + MeshSize(t);
}

inline uint64_t TileBytes(const TensorLayout& t) {
  uint64_t n = t.elementBytes;
  for (uint64_t x : t.localShape) n *= x;
  return n;
}

inline std::string Describe(const TensorLayout& t) {
  std::string s = "local[";
  for (size_t i = 0; i < t.localShape.size(); ++i) {
    s += (i ? "," : "") + std::to_string(t.localShape[i]);
  }
  s += "] mesh[";
  for (size_t i = 0; i < t.mesh.dims.size(); ++i)
    s += (i ? "," : "") + std::to_string(t.mesh.dims[i]);
  s += "]@" + std::to_string(t.mesh.startRank) + " [";
  for (size_t i = 0; i < t.placements.size(); ++i) {
    s += (i ? "," : "") +
         (t.placements[i] == R ? std::string("R") : "S" + std::to_string(t.placements[i]));
  }
  return s + "] eb" + std::to_string(t.elementBytes);
}

inline uint64_t Mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// Rank `rank`'s tile of entry `entry`: every element derived from its global index
// and `seed`. Mesh coordinates are row-major, and several axes sharding one
// dimension multiply in axis order, the first axis outermost.
inline std::vector<uint8_t> RawTile(uint32_t entry, const TensorLayout& t, int rank,
                                    uint64_t seed = 0) {
  const size_t ndims = t.localShape.size();
  std::vector<uint64_t> tile(ndims, 0), tiles(ndims, 1);
  std::vector<int> coord(t.mesh.dims.size());
  for (int a = static_cast<int>(coord.size()) - 1, rest = rank - t.mesh.startRank; a >= 0; --a) {
    coord[a] = rest % t.mesh.dims[a];
    rest /= t.mesh.dims[a];
  }
  for (size_t a = 0; a < coord.size(); ++a) {
    if (t.placements[a] == R) continue;
    tile[t.placements[a]] = tile[t.placements[a]] * t.mesh.dims[a] + coord[a];
    tiles[t.placements[a]] *= t.mesh.dims[a];
  }
  uint64_t elems = 1;
  for (uint64_t x : t.localShape) elems *= x;
  std::vector<uint8_t> bytes(elems * t.elementBytes);
  std::vector<uint64_t> local(ndims);
  for (uint64_t i = 0; i < elems; ++i) {
    uint64_t rest = i;
    for (size_t d = ndims; d-- > 0;) {
      local[d] = rest % t.localShape[d];
      rest /= t.localShape[d];
    }
    uint64_t global = 0;
    for (size_t d = 0; d < ndims; ++d) {
      global = global * (t.localShape[d] * tiles[d]) + tile[d] * t.localShape[d] + local[d];
    }
    const uint64_t v = Mix(global ^ (uint64_t{entry} << 48) ^ (seed * 0xD1B54A32D192ED03ull));
    for (uint32_t b = 0; b < t.elementBytes; ++b)
      bytes[i * t.elementBytes + b] = uint8_t(v >> (8 * b));
  }
  return bytes;
}

}  // namespace m2n_test
