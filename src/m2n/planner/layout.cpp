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

std::string ShapeString(const uint64_t* shape, size_t ndims) {
  std::string s = "[";
  for (size_t d = 0; d < ndims; ++d) {
    if (d) s += ", ";
    s += std::to_string(shape[d]);
  }
  return s + "]";
}

// What any descriptor must satisfy, before canonicalization. Writes the global shape.
Status ValidateRaw(const TensorLayout& t, int commSize, std::vector<uint64_t>* global) {
  const size_t ndims = t.localShape.size();
  if (ndims < 1) return Status::Invalid("the tensor has no dimensions");
  const size_t axes = t.mesh.dims.size();
  if (axes < 1) return Status::Invalid("the mesh has no axes");
  if (t.placements.size() != axes) {
    return Status::Invalid("mesh has " + std::to_string(axes) + " axes but " +
                           std::to_string(t.placements.size()) + " placements");
  }
  const uint32_t eb = t.elementBytes;
  if (eb != 1 && eb != 2 && eb != 4 && eb != 8) {
    return Status::Invalid("element width " + std::to_string(eb) + " is not 1, 2, 4 or 8 bytes");
  }
  if (commSize < 1) return Status::Invalid("communicator size must be positive");
  if (t.mesh.startRank < 0) return Status::Invalid("mesh start rank is negative");

  uint64_t meshSize = 1;
  std::vector<uint64_t> tiles(ndims, 1);
  for (size_t a = 0; a < axes; ++a) {
    const int dim = t.mesh.dims[a];
    if (dim < 1) {
      return Status::Invalid("mesh axis " + std::to_string(a) + " has size " + std::to_string(dim));
    }
    if (!CheckedMul(meshSize, static_cast<uint64_t>(dim), INT_MAX, &meshSize)) {
      return Status::Invalid("mesh size overflows int");
    }
    const int p = t.placements[a];
    if (p == kReplicate) continue;
    if (p < 0 || static_cast<size_t>(p) >= ndims) {
      return Status::Invalid("mesh axis " + std::to_string(a) + " shards dimension " +
                             std::to_string(p) + " of a rank-" + std::to_string(ndims) + " tensor");
    }
    tiles[p] *= static_cast<uint64_t>(dim);  // at most the mesh size
  }
  if (static_cast<uint64_t>(t.mesh.startRank) + meshSize > static_cast<uint64_t>(commSize)) {
    return Status::Invalid("mesh ranks [" + std::to_string(t.mesh.startRank) + ", " +
                           std::to_string(t.mesh.startRank + meshSize) +
                           ") exceed the communicator size " + std::to_string(commSize));
  }

  global->assign(ndims, 0);
  uint64_t localElems = 1, globalElems = 1, bytes = 0;
  for (size_t d = 0; d < ndims; ++d) {
    if (t.localShape[d] == 0) {
      return Status::Invalid("local extent of dimension " + std::to_string(d) + " is zero");
    }
    if (!CheckedMul(t.localShape[d], tiles[d], kMaxTensorBytes, &(*global)[d]) ||
        !CheckedMul(localElems, t.localShape[d], kMaxTensorBytes, &localElems) ||
        !CheckedMul(globalElems, (*global)[d], kMaxTensorBytes, &globalElems)) {
      return Status::Invalid("tensor size overflows: local shape " +
                             ShapeString(t.localShape.data(), ndims));
    }
  }
  if (!CheckedMul(globalElems, eb, kMaxTensorBytes, &bytes)) {
    return Status::Invalid("tensor byte count overflows: global shape " +
                           ShapeString(global->data(), ndims));
  }
  return Status::Ok();
}

// Drops size-1 axes and merges adjacent axes with the same placement. Every
// rank keeps its tile: a size-1 axis adds nothing to a rank's coordinates, and
// adjacent axes sharding one dimension multiply in axis order exactly as one
// axis of their combined size does.
TensorLayout CanonicalMesh(const TensorLayout& t) {
  TensorLayout c = t;
  c.mesh.dims.clear();
  c.placements.clear();
  for (size_t a = 0; a < t.mesh.dims.size(); ++a) {
    if (t.mesh.dims[a] == 1) continue;
    if (!c.placements.empty() && c.placements.back() == t.placements[a]) {
      c.mesh.dims.back() *= t.mesh.dims[a];
    } else {
      c.mesh.dims.push_back(t.mesh.dims[a]);
      c.placements.push_back(t.placements[a]);
    }
  }
  if (c.mesh.dims.empty()) {
    c.mesh.dims.push_back(1);
    c.placements.push_back(kReplicate);
  }
  return c;
}

// Folds every dimension that neither side shards into its outer neighbour, and
// drops the ones of extent 1, wherever they are: a leading [1, ...] has no
// outer neighbour, but holds no layout either. Tiles are row-major, so this
// changes no byte and no byte's position.
void FoldUnsharded(TensorLayout* a, TensorLayout* b) {
  const size_t ndims = a->localShape.size();
  std::vector<bool> sharded(ndims, false);
  for (const TensorLayout* t : {a, b}) {
    for (int p : t->placements) {
      if (p != kReplicate) sharded[p] = true;
    }
  }
  std::vector<int> folded(ndims, -1);  // -1: dropped
  int kept = -1;
  for (size_t d = 0; d < ndims; ++d) {
    // Unsharded, so both sides have the global extent here.
    if (!sharded[d] && a->localShape[d] == 1) continue;
    if (kept < 0 || sharded[d]) ++kept;
    folded[d] = kept;
  }
  if (kept < 0) {  // every dimension had extent 1: keep one
    kept = 0;
    folded[0] = 0;
  }
  for (TensorLayout* t : {a, b}) {
    std::vector<uint64_t> local(kept + 1, 1);
    for (size_t d = 0; d < ndims; ++d) {
      if (folded[d] >= 0) local[folded[d]] *= t->localShape[d];
    }
    t->localShape = std::move(local);
    for (int& p : t->placements) {
      if (p != kReplicate) p = folded[p];
    }
  }
}

// Resolves a layout that passed ValidateRaw and is in canonical form.
// Canonicalizing and folding keep every product ValidateRaw checked.
Status ResolveCanonical(const TensorLayout& t, ResolvedLayout* out) {
  ResolvedLayout r;
  if (t.mesh.dims.size() > static_cast<size_t>(kMaxMeshDims)) {
    return Status::Unsupported("the mesh has " + std::to_string(t.mesh.dims.size()) +
                               " axes after dropping size-1 axes and merging adjacent axes "
                               "with the same placement; the planner handles up to " +
                               std::to_string(kMaxMeshDims));
  }
  if (t.localShape.size() > static_cast<size_t>(kMaxTensorDims)) {
    return Status::Unsupported("the tensor has " + std::to_string(t.localShape.size()) +
                               " dimensions; one layout resolves up to " +
                               std::to_string(kMaxTensorDims) +
                               ", and only a pair folds unsharded dimensions");
  }
  r.ndims = static_cast<int>(t.localShape.size());
  r.meshDims = static_cast<int>(t.mesh.dims.size());
  r.elementBytes = t.elementBytes;
  r.startRank = t.mesh.startRank;
  r.meshSize = 1;
  for (int a = 0; a < r.meshDims; ++a) {
    r.meshShape[a] = t.mesh.dims[a];
    r.placements[a] = t.placements[a];
    r.meshSize *= r.meshShape[a];
  }
  r.meshStride[r.meshDims - 1] = 1;
  for (int a = r.meshDims - 2; a >= 0; --a) {
    r.meshStride[a] = r.meshStride[a + 1] * r.meshShape[a + 1];
  }
  for (int d = 0; d < r.ndims; ++d) r.tiles[d] = 1;
  r.numReplicas = 1;
  for (int a = 0; a < r.meshDims; ++a) {
    if (r.placements[a] == kReplicate) {
      r.numReplicas *= r.meshShape[a];
    } else {
      r.tiles[r.placements[a]] *= r.meshShape[a];
    }
  }
  r.numTiles = r.meshSize / r.numReplicas;
  r.localBytes = r.globalBytes = r.elementBytes;
  for (int d = 0; d < r.ndims; ++d) {
    r.local[d] = t.localShape[d];
    r.global[d] = r.local[d] * r.tiles[d];
    r.localBytes *= r.local[d];
    r.globalBytes *= r.global[d];
  }
  r.byteStride[r.ndims - 1] = r.elementBytes;
  for (int d = r.ndims - 2; d >= 0; --d) r.byteStride[d] = r.byteStride[d + 1] * r.local[d + 1];
  *out = r;
  return Status::Ok();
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
  std::vector<uint64_t> global;
  Status s = ValidateRaw(layout, commSize, &global);
  if (!s.ok()) return s;
  return ResolveCanonical(CanonicalMesh(layout), out);
}

Status ResolvePair(const TensorLayout& src, const TensorLayout& dst, int commSize,
                   ResolvedLayout* srcOut, ResolvedLayout* dstOut) {
  std::vector<uint64_t> srcGlobal, dstGlobal;
  Status s = ValidateRaw(src, commSize, &srcGlobal);
  if (!s.ok()) return Status{s.code, "source: " + s.message};
  s = ValidateRaw(dst, commSize, &dstGlobal);
  if (!s.ok()) return Status{s.code, "destination: " + s.message};

  // Compare the shapes as described: folding could make different shapes agree.
  if (srcGlobal.size() != dstGlobal.size()) {
    return Status::Invalid("tensor rank differs: source " + std::to_string(srcGlobal.size()) +
                           ", destination " + std::to_string(dstGlobal.size()));
  }
  if (src.elementBytes != dst.elementBytes) {
    return Status::Invalid("element width differs: source " + std::to_string(src.elementBytes) +
                           ", destination " + std::to_string(dst.elementBytes));
  }
  if (srcGlobal != dstGlobal) {
    return Status::Invalid("global shape differs: source " +
                           ShapeString(srcGlobal.data(), srcGlobal.size()) + ", destination " +
                           ShapeString(dstGlobal.data(), dstGlobal.size()));
  }

  TensorLayout a = CanonicalMesh(src);
  TensorLayout b = CanonicalMesh(dst);
  FoldUnsharded(&a, &b);
  if (a.localShape.size() > static_cast<size_t>(kMaxTensorDims)) {
    return Status::Unsupported(std::to_string(a.localShape.size()) +
                               " dimensions remain after folding the ones neither side shards; "
                               "the planner handles up to " +
                               std::to_string(kMaxTensorDims));
  }
  s = ResolveCanonical(a, srcOut);
  if (!s.ok()) return Status{s.code, "source: " + s.message};
  s = ResolveCanonical(b, dstOut);
  if (!s.ok()) return Status{s.code, "destination: " + s.message};

  const ResolvedLayout& x = *srcOut;
  const ResolvedLayout& y = *dstOut;
  const bool overlap =
      x.startRank < y.startRank + y.meshSize && y.startRank < x.startRank + x.meshSize;
  if (overlap && commSize > 1) {
    return Status::Unsupported("source ranks [" + std::to_string(x.startRank) + ", " +
                               std::to_string(x.startRank + x.meshSize) +
                               ") overlap destination ranks [" + std::to_string(y.startRank) +
                               ", " + std::to_string(y.startRank + y.meshSize) + ")");
  }
  return Status::Ok();
}

}  // namespace mori::m2n::planner
