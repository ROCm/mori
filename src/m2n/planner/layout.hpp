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
#include <vector>

#include "src/m2n/planner/status.hpp"

namespace mori::m2n::planner {

inline constexpr int kMaxTensorDims = 3;
inline constexpr int kMaxMeshDims = 2;
// Placement of a mesh axis: kReplicate, or the tensor dimension the axis shards.
inline constexpr int kReplicate = -1;
// Upper bound on any tensor's byte count, so byte offsets also fit in int64_t.
inline constexpr uint64_t kMaxTensorBytes = static_cast<uint64_t>(INT64_MAX);

// The communicator ranks [startRank, startRank + product(dims)), row-major over dims.
struct Mesh {
  std::vector<int> dims;
  int startRank = 0;
};

// One side of a reshard: moriDistTensor_t without its data pointer. Each rank of
// the mesh holds one tightly packed, row-major tile of localShape.
struct TensorLayout {
  std::vector<uint64_t> localShape;
  uint32_t elementBytes = 0;
  Mesh mesh;
  std::vector<int> placements;  // one per mesh axis
};

// A validated TensorLayout and the geometry derived from it.
//
// Several axes sharding one tensor dimension multiply in axis order, the first
// axis outermost: with placements [Shard(0), Shard(0)] on a [2, 4] mesh, the
// rank at mesh coordinate (a, b) holds row tile a * 4 + b.
struct ResolvedLayout {
  int ndims = 0;
  int meshDims = 0;
  uint32_t elementBytes = 0;
  int startRank = 0;
  int meshSize = 0;
  int meshShape[kMaxMeshDims] = {};
  int meshStride[kMaxMeshDims] = {};  // rank distance between neighbours on each axis
  int placements[kMaxMeshDims] = {};
  uint64_t local[kMaxTensorDims] = {};
  uint64_t global[kMaxTensorDims] = {};
  uint64_t tiles[kMaxTensorDims] = {};       // tile count along each tensor dimension
  uint64_t byteStride[kMaxTensorDims] = {};  // within one local tile
  uint64_t localBytes = 0;
  uint64_t globalBytes = 0;
  uint64_t numTiles = 0;     // distinct tiles: product of tiles[]
  uint64_t numReplicas = 0;  // ranks holding each tile: meshSize / numTiles

  bool Contains(int rank) const { return rank >= startRank && rank - startRank < meshSize; }
  // Tile coordinates of a rank of this mesh.
  void TileOf(int rank, uint64_t (&tile)[kMaxTensorDims]) const;
  uint64_t TileLinear(const uint64_t (&tile)[kMaxTensorDims]) const;
  // The ranks holding tile `tileLinear`, ascending. Writes numReplicas ranks.
  void ReplicasOf(uint64_t tileLinear, int* ranks) const;
};

// Checks a layout against a communicator of commSize ranks: 1 to 3 tensor
// dimensions, 1 or 2 mesh axes, positive extents, element width 1, 2, 4 or 8,
// the mesh inside the communicator, and every count within kMaxTensorBytes.
Status Resolve(const TensorLayout& layout, int commSize, ResolvedLayout* out);

// Resolves both sides of one reshard. They must agree on tensor rank, element
// width and global shape. Overlapping meshes are colocated layouts, unsupported
// unless the communicator has a single rank.
Status ResolvePair(const TensorLayout& src, const TensorLayout& dst, int commSize,
                   ResolvedLayout* srcOut, ResolvedLayout* dstOut);

}  // namespace mori::m2n::planner
