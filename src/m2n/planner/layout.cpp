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
#include "src/m2n/planner/layout.hpp"

#include <climits>
#include <string>

namespace mori::m2n::planner {

namespace {

bool CheckedMul(uint64_t a, uint64_t b, uint64_t limit, uint64_t* out) {
  return !__builtin_mul_overflow(a, b, out) && *out <= limit;
}

std::string ShapeString(const uint64_t* shape, int ndims) {
  std::string s = "[";
  for (int d = 0; d < ndims; ++d) {
    if (d) s += ", ";
    s += std::to_string(shape[d]);
  }
  return s + "]";
}

}  // namespace

void ResolvedLayout::TileOf(int rank, uint64_t (&tile)[kMaxTensorDims]) const {
  const int linear = rank - startRank;
  for (int d = 0; d < kMaxTensorDims; ++d) tile[d] = 0;
  for (int a = 0; a < meshDims; ++a) {
    if (placements[a] == kReplicate) continue;
    const int coord = (linear / meshStride[a]) % meshShape[a];
    tile[placements[a]] = tile[placements[a]] * meshShape[a] + coord;
  }
}

uint64_t ResolvedLayout::TileLinear(const uint64_t (&tile)[kMaxTensorDims]) const {
  uint64_t linear = 0;
  for (int d = 0; d < ndims; ++d) linear = linear * tiles[d] + tile[d];
  return linear;
}

void ResolvedLayout::ReplicasOf(uint64_t tileLinear, int* ranks) const {
  uint64_t tile[kMaxTensorDims] = {};
  for (int d = ndims - 1; d >= 0; --d) {
    tile[d] = tileLinear % tiles[d];
    tileLinear /= tiles[d];
  }
  // Undo TileOf: the last axis sharding a dimension is its least significant digit.
  int coord[kMaxMeshDims] = {};
  for (int a = meshDims - 1; a >= 0; --a) {
    if (placements[a] == kReplicate) continue;
    coord[a] = static_cast<int>(tile[placements[a]] % meshShape[a]);
    tile[placements[a]] /= meshShape[a];
  }
  int base = startRank;
  for (int a = 0; a < meshDims; ++a) {
    if (placements[a] != kReplicate) base += coord[a] * meshStride[a];
  }
  // Enumerate the replicate axes row-major; axis 0 has the larger stride, so the
  // ranks come out ascending.
  for (uint64_t r = 0; r < numReplicas; ++r) {
    uint64_t rest = r;
    int rank = base;
    for (int a = meshDims - 1; a >= 0; --a) {
      if (placements[a] != kReplicate) continue;
      rank += static_cast<int>(rest % meshShape[a]) * meshStride[a];
      rest /= meshShape[a];
    }
    ranks[r] = rank;
  }
}

Status Resolve(const TensorLayout& layout, int commSize, ResolvedLayout* out) {
  ResolvedLayout r;
  const size_t ndims = layout.localShape.size();
  if (ndims < 1 || ndims > kMaxTensorDims) {
    return Status::Invalid("tensor rank " + std::to_string(ndims) + " is outside [1, 3]");
  }
  const size_t meshDims = layout.mesh.dims.size();
  if (meshDims < 1 || meshDims > kMaxMeshDims) {
    return Status::Invalid("mesh rank " + std::to_string(meshDims) + " is outside [1, 2]");
  }
  if (layout.placements.size() != meshDims) {
    return Status::Invalid("mesh has " + std::to_string(meshDims) + " axes but " +
                           std::to_string(layout.placements.size()) + " placements");
  }
  const uint32_t eb = layout.elementBytes;
  if (eb != 1 && eb != 2 && eb != 4 && eb != 8) {
    return Status::Invalid("element width " + std::to_string(eb) + " is not 1, 2, 4 or 8 bytes");
  }
  if (commSize < 1) return Status::Invalid("communicator size must be positive");
  if (layout.mesh.startRank < 0) return Status::Invalid("mesh start rank is negative");

  r.ndims = static_cast<int>(ndims);
  r.meshDims = static_cast<int>(meshDims);
  r.elementBytes = eb;
  r.startRank = layout.mesh.startRank;

  uint64_t meshSize = 1;
  for (size_t a = 0; a < meshDims; ++a) {
    const int dim = layout.mesh.dims[a];
    if (dim < 1)
      return Status::Invalid("mesh axis " + std::to_string(a) + " has size " + std::to_string(dim));
    if (!CheckedMul(meshSize, static_cast<uint64_t>(dim), INT_MAX, &meshSize)) {
      return Status::Invalid("mesh size overflows int");
    }
    r.meshShape[a] = dim;
  }
  if (static_cast<uint64_t>(r.startRank) + meshSize > static_cast<uint64_t>(commSize)) {
    return Status::Invalid("mesh ranks [" + std::to_string(r.startRank) + ", " +
                           std::to_string(r.startRank + meshSize) +
                           ") exceed the communicator size " + std::to_string(commSize));
  }
  r.meshSize = static_cast<int>(meshSize);
  r.meshStride[r.meshDims - 1] = 1;
  for (int a = r.meshDims - 2; a >= 0; --a) {
    r.meshStride[a] = r.meshStride[a + 1] * r.meshShape[a + 1];
  }

  for (int d = 0; d < r.ndims; ++d) r.tiles[d] = 1;
  uint64_t replicas = 1;
  for (int a = 0; a < r.meshDims; ++a) {
    const int p = layout.placements[a];
    r.placements[a] = p;
    if (p == kReplicate) {
      replicas *= r.meshShape[a];
    } else if (p < 0 || p >= r.ndims) {
      return Status::Invalid("mesh axis " + std::to_string(a) + " shards dimension " +
                             std::to_string(p) + " of a rank-" + std::to_string(r.ndims) +
                             " tensor");
    } else {
      r.tiles[p] *= r.meshShape[a];
    }
  }
  r.numReplicas = replicas;
  r.numTiles = meshSize / replicas;

  uint64_t localElems = 1;
  uint64_t globalElems = 1;
  for (int d = 0; d < r.ndims; ++d) {
    r.local[d] = layout.localShape[d];
    if (r.local[d] == 0) {
      return Status::Invalid("local extent of dimension " + std::to_string(d) + " is zero");
    }
    if (!CheckedMul(r.local[d], r.tiles[d], kMaxTensorBytes, &r.global[d]) ||
        !CheckedMul(localElems, r.local[d], kMaxTensorBytes, &localElems) ||
        !CheckedMul(globalElems, r.global[d], kMaxTensorBytes, &globalElems)) {
      return Status::Invalid("tensor size overflows: local shape " +
                             ShapeString(layout.localShape.data(), r.ndims));
    }
  }
  if (!CheckedMul(localElems, eb, kMaxTensorBytes, &r.localBytes) ||
      !CheckedMul(globalElems, eb, kMaxTensorBytes, &r.globalBytes)) {
    return Status::Invalid("tensor byte count overflows: global shape " +
                           ShapeString(r.global, r.ndims));
  }
  r.byteStride[r.ndims - 1] = eb;
  for (int d = r.ndims - 2; d >= 0; --d) r.byteStride[d] = r.byteStride[d + 1] * r.local[d + 1];

  *out = r;
  return Status::Ok();
}

Status ResolvePair(const TensorLayout& src, const TensorLayout& dst, int commSize,
                   ResolvedLayout* srcOut, ResolvedLayout* dstOut) {
  Status s = Resolve(src, commSize, srcOut);
  if (!s.ok()) return Status{s.code, "source: " + s.message};
  s = Resolve(dst, commSize, dstOut);
  if (!s.ok()) return Status{s.code, "destination: " + s.message};

  const ResolvedLayout& a = *srcOut;
  const ResolvedLayout& b = *dstOut;
  if (a.ndims != b.ndims) {
    return Status::Invalid("tensor rank differs: source " + std::to_string(a.ndims) +
                           ", destination " + std::to_string(b.ndims));
  }
  if (a.elementBytes != b.elementBytes) {
    return Status::Invalid("element width differs: source " + std::to_string(a.elementBytes) +
                           ", destination " + std::to_string(b.elementBytes));
  }
  for (int d = 0; d < a.ndims; ++d) {
    if (a.global[d] != b.global[d]) {
      return Status::Invalid("global shape differs: source " + ShapeString(a.global, a.ndims) +
                             ", destination " + ShapeString(b.global, b.ndims));
    }
  }
  const bool overlap =
      a.startRank < b.startRank + b.meshSize && b.startRank < a.startRank + a.meshSize;
  if (overlap && commSize > 1) {
    return Status::Unsupported("source ranks [" + std::to_string(a.startRank) + ", " +
                               std::to_string(a.startRank + a.meshSize) +
                               ") overlap destination ranks [" + std::to_string(b.startRank) +
                               ", " + std::to_string(b.startRank + b.meshSize) + ")");
  }
  return Status::Ok();
}

}  // namespace mori::m2n::planner
