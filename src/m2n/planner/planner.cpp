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
#include "src/m2n/planner/planner.hpp"

#include <algorithm>
#include <new>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>

#include "mori/opt/scheduler/coverage.hpp"

namespace mori::m2n::planner {

namespace {

// RankView indexes fragments with uint32_t.
constexpr uint64_t kMaxFragments = UINT32_MAX;
// Host memory one set's geometry may take: the fragment count alone is an
// indexing limit, and at 4 Gi fragments it would admit hundreds of GB.
constexpr uint64_t kMaxGeometryBytes = uint64_t{4} << 30;
// The fragment bound is loose for unaligned tiles; don't reserve past this.
constexpr uint64_t kMaxReserve = uint64_t{1} << 20;

// AppendFragments walks exactly three dimensions and Region holds two outer
// levels; raising kMaxTensorDims needs both made generic first.
static_assert(kMaxTensorDims == 3, "AppendFragments and Region assume 3 tensor dimensions");

// Also records in rankBegin where each destination rank's fragments start in `out`,
// then where the last rank's end.
void AppendFragments(uint32_t entry, const ResolvedLayout& src, const ResolvedLayout& dst,
                     std::vector<Fragment>* out, std::vector<uint64_t>* rankBegin) {
  const int n = src.ndims;
  rankBegin->clear();
  for (int dstRank = dst.startRank; dstRank < dst.startRank + dst.meshSize; ++dstRank) {
    rankBegin->push_back(out->size());
    uint64_t tile[kMaxTensorDims];
    dst.TileOf(dstRank, tile);
    // The source tiles overlapping this destination tile: [lo, hi] along each dimension.
    uint64_t dstOrigin[kMaxTensorDims] = {};
    uint64_t lo[kMaxTensorDims] = {};
    uint64_t hi[kMaxTensorDims] = {};
    for (int d = 0; d < n; ++d) {
      dstOrigin[d] = tile[d] * dst.local[d];
      lo[d] = dstOrigin[d] / src.local[d];
      hi[d] = (dstOrigin[d] + dst.local[d] - 1) / src.local[d];
    }
    uint64_t it[kMaxTensorDims];
    for (it[0] = lo[0]; it[0] <= hi[0]; ++it[0]) {
      for (it[1] = lo[1]; it[1] <= hi[1]; ++it[1]) {
        for (it[2] = lo[2]; it[2] <= hi[2]; ++it[2]) {
          Box box;
          uint64_t srcOrigin[kMaxTensorDims] = {};
          for (int d = 0; d < n; ++d) {
            srcOrigin[d] = it[d] * src.local[d];
            const uint64_t begin = std::max(dstOrigin[d], srcOrigin[d]);
            const uint64_t end = std::min(dstOrigin[d] + dst.local[d], srcOrigin[d] + src.local[d]);
            box.offset[d] = begin;
            box.extent[d] = end - begin;
          }
          Fragment f;
          f.entry = entry;
          f.dstRank = dstRank;
          f.srcTile = src.TileLinear(it);
          f.region = MakeRegion(box, src, srcOrigin, dst, dstOrigin);
          f.srcEntry = entry;
          out->push_back(f);
        }
      }
    }
  }
  rankBegin->push_back(out->size());
}

// One group per destination tile and source tile. Every rank holding a destination
// tile got the same fragments from AppendFragments, in the same order, so the k-th
// fragment of each of the tile's consumers carries the same bytes.
void AppendGroups(const ResolvedLayout& dst, const std::vector<uint64_t>& rankBegin,
                  SetGeometry* g) {
  std::vector<int> consumers(dst.numReplicas);
  for (uint64_t t = 0; t < dst.numTiles; ++t) {
    dst.ReplicasOf(t, consumers.data());
    const size_t first = static_cast<size_t>(consumers[0] - dst.startRank);
    const uint64_t perConsumer = rankBegin[first + 1] - rankBegin[first];
    for (uint64_t k = 0; k < perConsumer; ++k) {
      FragmentGroup group;
      group.dstTile = t;
      group.begin = static_cast<uint32_t>(g->groupFragments.size());
      for (int c : consumers) {
        g->groupFragments.push_back(
            static_cast<uint32_t>(rankBegin[static_cast<size_t>(c - dst.startRank)] + k));
      }
      group.end = static_cast<uint32_t>(g->groupFragments.size());
      g->groups.push_back(group);
    }
  }
}

void PutU64(std::string* key, uint64_t v) {
  key->append(reinterpret_cast<const char*>(&v), sizeof(v));
}

void PutLayout(std::string* key, const TensorLayout& t) {
  PutU64(key, t.localShape.size());
  for (uint64_t x : t.localShape) PutU64(key, x);
  PutU64(key, t.elementBytes);
  PutU64(key, t.mesh.dims.size());
  for (int x : t.mesh.dims) PutU64(key, static_cast<uint64_t>(static_cast<int64_t>(x)));
  PutU64(key, static_cast<uint64_t>(static_cast<int64_t>(t.mesh.startRank)));
  PutU64(key, t.placements.size());
  for (int x : t.placements) PutU64(key, static_cast<uint64_t>(static_cast<int64_t>(x)));
}

}  // namespace

Status BuildGeometry(const std::vector<ReshardEntry>& set, int commSize,
                     std::shared_ptr<const SetGeometry>* out) {
  if (commSize < 1) {
    return Status::Invalid("the communicator size must be positive, not " +
                           std::to_string(commSize));
  }
  if (set.size() > UINT32_MAX) return Status::Unsupported("too many tensors in one set");
  auto g = std::make_shared<SetGeometry>();
  g->commSize = commSize;
  const uint32_t numEntries = static_cast<uint32_t>(set.size());
  g->numEntries = numEntries;
  g->src.resize(numEntries);
  g->dst.resize(numEntries);
  g->replicaBase.resize(numEntries);

  uint64_t numFragments = 0, geometryBytes = 0;
  for (uint32_t e = 0; e < numEntries; ++e) {
    const std::string where = "entry " + std::to_string(e) + ": ";
    Status s = ResolvePair(set[e].src, set[e].dst, commSize, &g->src[e], &g->dst[e]);
    if (!s.ok()) return Status{s.code, where + s.message};
    // Bound the fragment count before allocating: per destination rank, the
    // product over dimensions of the source tiles its tile spans.
    const ResolvedLayout& src = g->src[e];
    const ResolvedLayout& dst = g->dst[e];
    uint64_t perRank = 1;
    for (int d = 0; d < src.ndims; ++d) {
      const uint64_t span = (dst.local[d] + src.local[d] - 1) / src.local[d] + 1;
      perRank *= std::min(span, src.tiles[d]);
      if (perRank > kMaxFragments) break;
    }
    if (perRank > kMaxFragments || perRank * dst.meshSize > kMaxFragments - numFragments) {
      return Status::Unsupported(where + "the plan exceeds " + std::to_string(kMaxFragments) +
                                 " fragments");
    }
    numFragments += perRank * dst.meshSize;
    // ...and the host memory they take: fragments with their groups (at most one per
    // fragment), plus the replica lists.
    geometryBytes +=
        perRank * dst.meshSize * (sizeof(Fragment) + sizeof(uint32_t) + sizeof(FragmentGroup)) +
        src.meshSize * sizeof(int) + src.numTiles * sizeof(uint64_t);
    if (geometryBytes > kMaxGeometryBytes) {
      return Status::Unsupported(where + "the set's plan would take more than " +
                                 std::to_string(kMaxGeometryBytes >> 30) +
                                 " GiB of host memory; split the set");
    }
    // Every destination tile is covered exactly once, so the entry moves its
    // destination mesh's bytes; check the total here, where the entry is known.
    uint64_t entryBytes = 0;
    if (__builtin_mul_overflow(static_cast<uint64_t>(dst.meshSize), dst.localBytes, &entryBytes) ||
        __builtin_add_overflow(g->totalBytes, entryBytes, &g->totalBytes)) {
      return Status::Invalid(where + "the set's total byte count overflows");
    }
  }

  try {
    g->fragments.reserve(std::min(numFragments, kMaxReserve));
    std::vector<uint64_t> rankBegin;
    for (uint32_t e = 0; e < numEntries; ++e) {
      const ResolvedLayout& src = g->src[e];
      g->replicaBase[e] = g->tileReplicas.size();
      const uint64_t base = g->replicas.size();
      g->replicas.resize(base + src.numTiles * src.numReplicas);
      for (uint64_t t = 0; t < src.numTiles; ++t) {
        g->tileReplicas.push_back(base + t * src.numReplicas);
        src.ReplicasOf(t, g->replicas.data() + base + t * src.numReplicas);
      }
      AppendFragments(e, src, g->dst[e], &g->fragments, &rankBegin);
      AppendGroups(g->dst[e], rankBegin, g.get());
    }
    g->tileReplicas.push_back(g->replicas.size());
  } catch (const std::bad_alloc&) {
    return Status::Unsupported("out of host memory building the plan for " +
                               std::to_string(numFragments) + " fragments");
  }
  *out = std::move(g);
  return Status::Ok();
}

uint64_t SetGeometry::SrcBytes(uint32_t entry, int rank) const {
  if (entry >= numEntries) return 0;
  if (!src.empty()) return src[entry].Contains(rank) ? src[entry].localBytes : 0;
  const uint64_t end = entry + 1 < numEntries ? replicaBase[entry + 1] : srcBuffers.size();
  for (uint64_t k = replicaBase[entry]; k < end; ++k) {
    const std::vector<int>& r = srcBuffers[k].ranks;
    if (std::binary_search(r.begin(), r.end(), rank)) return srcBuffers[k].bytes;
  }
  return 0;
}

uint64_t SetGeometry::DstBytes(uint32_t entry, int rank) const {
  if (entry >= numEntries) return 0;
  if (!dst.empty()) return dst[entry].Contains(rank) ? dst[entry].localBytes : 0;
  for (uint64_t k = dstBase[entry]; k < dstBase[entry + 1]; ++k) {
    const std::vector<int>& r = dstBuffers[k].ranks;
    if (std::binary_search(r.begin(), r.end(), rank)) return dstBuffers[k].bytes;
  }
  return 0;
}

namespace {

// A region map lists every destination run that doesn't continue the one before it.
constexpr uint64_t kMaxCoverRuns = uint64_t{1} << 22;

Status CheckBuffer(const MapBuffer& b, const std::string& who, uint32_t numEntries, int commSize) {
  if (b.entry >= numEntries) {
    return Status::Invalid(who + ": entry " + std::to_string(b.entry) + " outside the map's " +
                           std::to_string(numEntries) + " entries");
  }
  if (b.bytes == 0) return Status::Invalid(who + ": no bytes");
  if (b.bytes > kMaxTensorBytes) {
    return Status::Invalid(who + ": " + std::to_string(b.bytes) + " bytes, above " +
                           std::to_string(kMaxTensorBytes));
  }
  if (b.ranks.empty()) return Status::Invalid(who + ": no ranks");
  for (size_t k = 0; k < b.ranks.size(); ++k) {
    if (b.ranks[k] < 0 || b.ranks[k] >= commSize) {
      return Status::Invalid(who + ": rank " + std::to_string(b.ranks[k]) +
                             " outside the communicator of " + std::to_string(commSize));
    }
    if (k > 0 && b.ranks[k] <= b.ranks[k - 1]) {
      return Status::Invalid(who + ": ranks must be ascending and distinct");
    }
  }
  return Status::Ok();
}

// A rank binds one buffer per entry on each side.
Status CheckBindings(const std::vector<MapBuffer>& buffers, const char* side) {
  std::vector<std::tuple<uint32_t, int, size_t>> held;  // entry, rank, buffer
  for (size_t i = 0; i < buffers.size(); ++i) {
    for (int r : buffers[i].ranks) held.emplace_back(buffers[i].entry, r, i);
  }
  std::sort(held.begin(), held.end());
  for (size_t k = 1; k < held.size(); ++k) {
    const auto& [e, r, i] = held[k];
    if (std::get<0>(held[k - 1]) == e && std::get<1>(held[k - 1]) == r) {
      return Status::Invalid(std::string(side) + "s " + std::to_string(std::get<2>(held[k - 1])) +
                             " and " + std::to_string(i) + " are both bound by rank " +
                             std::to_string(r) + " at entry " + std::to_string(e) +
                             "; a rank binds one " + side + " per entry");
    }
  }
  return Status::Ok();
}

// One past the last byte that `count` x `stride` runs of `inner` bytes from `offset`
// touch, unless that overflows.
bool RegionEnd(uint64_t offset, uint64_t inner, const uint64_t* count, const uint64_t* stride,
               uint64_t* end) {
  uint64_t e = 0;
  if (__builtin_add_overflow(offset, inner, &e)) return false;
  for (int i = 0; i < kMaxOuterDims; ++i) {
    uint64_t step = 0;
    if (__builtin_mul_overflow(count[i] - 1, stride[i], &step) ||
        __builtin_add_overflow(e, step, &e)) {
      return false;
    }
  }
  *end = e;
  return true;
}

Status CheckRegion(const MapRegion& m, size_t i, const RegionMap& map) {
  const std::string who = "region " + std::to_string(i);
  if (m.src >= map.sources.size()) {
    return Status::Invalid(who + ": source " + std::to_string(m.src) + ", and the map has " +
                           std::to_string(map.sources.size()));
  }
  if (m.dst >= map.destinations.size()) {
    return Status::Invalid(who + ": destination " + std::to_string(m.dst) + ", and the map has " +
                           std::to_string(map.destinations.size()));
  }
  const Region& r = m.region;
  if (r.innerBytes == 0) return Status::Invalid(who + ": no bytes");
  if (r.outerDims < 0 || r.outerDims > kMaxOuterDims) {
    return Status::Invalid(who + ": " + std::to_string(r.outerDims) + " outer levels, at most " +
                           std::to_string(kMaxOuterDims));
  }
  for (int k = 0; k < kMaxOuterDims; ++k) {
    if (r.count[k] == 0) return Status::Invalid(who + ": a zero count");
    if (k >= r.outerDims && (r.count[k] != 1 || r.srcStride[k] != 0 || r.dstStride[k] != 0)) {
      return Status::Invalid(who + ": outer level " + std::to_string(k) +
                             " is unused, so its count must be 1 and its strides 0");
    }
  }
  uint64_t end = 0;
  const MapBuffer& s = map.sources[m.src];
  if (!RegionEnd(r.srcOffset, r.innerBytes, r.count, r.srcStride, &end) || end > s.bytes) {
    return Status::Invalid(who + ": reads past the end of source " + std::to_string(m.src) + " (" +
                           std::to_string(s.bytes) + " bytes)");
  }
  const MapBuffer& d = map.destinations[m.dst];
  if (!RegionEnd(r.dstOffset, r.innerBytes, r.count, r.dstStride, &end) || end > d.bytes) {
    return Status::Invalid(who + ": writes past the end of destination " + std::to_string(m.dst) +
                           " (" + std::to_string(d.bytes) + " bytes)");
  }
  return Status::Ok();
}

// How a region's destination bytes fall into runs: one run when both levels are
// contiguous there, one per outer iteration when only the inner level is, one per
// copy otherwise. Products here stay below the region's end, which CheckRegion bounds.
enum class RunShape { kOne, kPerOuter, kPerCopy };

RunShape DstShape(const Region& r) {
  if (r.count[1] != 1 && r.dstStride[1] != r.innerBytes) return RunShape::kPerCopy;
  if (r.count[0] != 1 && r.dstStride[0] != r.innerBytes * r.count[1]) return RunShape::kPerOuter;
  return RunShape::kOne;
}

uint64_t DstRuns(const Region& r) {
  switch (DstShape(r)) {
    case RunShape::kOne:
      return 1;
    case RunShape::kPerOuter:
      return r.count[0];
    case RunShape::kPerCopy:
      break;
  }
  return r.count[0] * r.count[1];
}

void AppendDstRuns(const Region& r, uint32_t buffer, uint64_t region,
                   std::vector<opt::ByteRun>* runs) {
  switch (DstShape(r)) {
    case RunShape::kOne:
      runs->push_back({buffer, r.dstOffset, r.dstOffset + r.Bytes(), region});
      return;
    case RunShape::kPerOuter:
      for (uint64_t i = 0; i < r.count[0]; ++i) {
        const uint64_t b = r.dstOffset + i * r.dstStride[0];
        runs->push_back({buffer, b, b + r.innerBytes * r.count[1], region});
      }
      return;
    case RunShape::kPerCopy:
      for (uint64_t i = 0; i < r.count[0]; ++i) {
        for (uint64_t j = 0; j < r.count[1]; ++j) {
          const uint64_t b = r.dstOffset + i * r.dstStride[0] + j * r.dstStride[1];
          runs->push_back({buffer, b, b + r.innerBytes, region});
        }
      }
      return;
  }
}

// One fragment of a region map before ordering: a region delivered to one consumer.
struct Delivery {
  uint32_t entry;
  int rank;
  uint32_t region;
  uint32_t consumer;  // the rank's place among the destination's ranks
};

// Buffers in entry order (stable), with each buffer's tile: its place among its entry's.
// `base` gets each entry's first tile, plus one past the last.
void OrderByEntry(const std::vector<MapBuffer>& buffers, uint32_t numEntries,
                  std::vector<uint32_t>* order, std::vector<uint64_t>* tile,
                  std::vector<uint64_t>* base) {
  order->resize(buffers.size());
  std::iota(order->begin(), order->end(), 0u);
  std::stable_sort(order->begin(), order->end(),
                   [&](uint32_t a, uint32_t b) { return buffers[a].entry < buffers[b].entry; });
  base->assign(numEntries + 1, 0);
  for (const MapBuffer& b : buffers) ++(*base)[b.entry + 1];
  for (uint32_t e = 0; e < numEntries; ++e) (*base)[e + 1] += (*base)[e];
  tile->resize(buffers.size());
  for (uint64_t k = 0; k < order->size(); ++k) {
    const uint32_t i = (*order)[k];
    (*tile)[i] = k - (*base)[buffers[i].entry];
  }
}

}  // namespace

Status BuildMapGeometry(const RegionMap& map, int commSize,
                        std::shared_ptr<const SetGeometry>* out) {
  if (commSize < 1) {
    return Status::Invalid("the communicator size must be positive, not " +
                           std::to_string(commSize));
  }
  if (map.numEntries == 0) return Status::Invalid("a region map needs at least one entry");
  if (map.regions.size() > UINT32_MAX) return Status::Unsupported("too many regions in one map");
  for (size_t i = 0; i < map.sources.size(); ++i) {
    Status s = CheckBuffer(map.sources[i], "source " + std::to_string(i), map.numEntries, commSize);
    if (!s.ok()) return s;
  }
  for (size_t i = 0; i < map.destinations.size(); ++i) {
    Status s = CheckBuffer(map.destinations[i], "destination " + std::to_string(i), map.numEntries,
                           commSize);
    if (!s.ok()) return s;
  }
  if (Status s = CheckBindings(map.sources, "source"); !s.ok()) return s;
  if (Status s = CheckBindings(map.destinations, "destination"); !s.ok()) return s;

  uint64_t numRuns = 0, numFragments = 0;
  for (size_t i = 0; i < map.regions.size(); ++i) {
    Status s = CheckRegion(map.regions[i], i, map);
    if (!s.ok()) return s;
    const Region& r = map.regions[i].region;
    uint64_t copies = 0;
    if (__builtin_mul_overflow(r.count[0], r.count[1], &copies) ||
        __builtin_add_overflow(numRuns, DstRuns(r), &numRuns) || numRuns > kMaxCoverRuns) {
      return Status::Unsupported("the map's destinations take more than " +
                                 std::to_string(kMaxCoverRuns) +
                                 " separate byte runs; describe them with fewer, larger regions");
    }
    numFragments += map.destinations[map.regions[i].dst].ranks.size();
    if (numFragments > kMaxFragments) {
      return Status::Unsupported("the plan exceeds " + std::to_string(kMaxFragments) +
                                 " fragments");
    }
  }
  // Validation's runs, then per fragment its delivery, its place and its group entry,
  // and per region its group and first delivery.
  uint64_t geometryBytes =
      numRuns * sizeof(opt::ByteRun) +
      numFragments * (sizeof(Fragment) + sizeof(Delivery) + 2 * sizeof(uint32_t)) +
      map.regions.size() * (sizeof(FragmentGroup) + sizeof(uint64_t));
  for (const auto* side : {&map.sources, &map.destinations}) {
    for (const MapBuffer& b : *side) {
      geometryBytes += sizeof(MapBuffer) + 2 * b.ranks.size() * sizeof(int);
    }
  }
  if (geometryBytes > kMaxGeometryBytes) {
    return Status::Unsupported("the map's plan would take more than " +
                               std::to_string(kMaxGeometryBytes >> 30) +
                               " GiB of host memory; split the map");
  }

  try {
    std::vector<opt::ByteRun> runs;
    runs.reserve(numRuns);
    for (size_t i = 0; i < map.regions.size(); ++i) {
      AppendDstRuns(map.regions[i].region, map.regions[i].dst, i, &runs);
    }
    std::vector<uint64_t> bufferBytes;
    bufferBytes.reserve(map.destinations.size());
    for (const MapBuffer& b : map.destinations) bufferBytes.push_back(b.bytes);
    opt::Status cover = opt::CheckExactCover(&runs, bufferBytes);
    if (!cover.ok()) return Status::Invalid(cover.message);
  } catch (const std::bad_alloc&) {
    return Status::Unsupported("out of host memory validating the map's " +
                               std::to_string(numRuns) + " destination runs");
  }

  auto g = std::make_shared<SetGeometry>();
  g->commSize = commSize;
  g->numEntries = map.numEntries;
  try {
    std::vector<uint32_t> srcOrder, dstOrder;
    std::vector<uint64_t> srcTile, dstTile, srcBase;
    OrderByEntry(map.sources, map.numEntries, &srcOrder, &srcTile, &srcBase);
    OrderByEntry(map.destinations, map.numEntries, &dstOrder, &dstTile, &g->dstBase);
    g->replicaBase.assign(srcBase.begin(), srcBase.end() - 1);
    for (uint32_t i : srcOrder) {
      const MapBuffer& b = map.sources[i];
      g->tileReplicas.push_back(g->replicas.size());
      g->replicas.insert(g->replicas.end(), b.ranks.begin(), b.ranks.end());
      g->srcBuffers.push_back(b);
    }
    g->tileReplicas.push_back(g->replicas.size());
    for (uint32_t i : dstOrder) g->dstBuffers.push_back(map.destinations[i]);

    // One fragment per region and consumer, ordered by entry, consumer, then region.
    std::vector<Delivery> deliveries;
    deliveries.reserve(numFragments);
    std::vector<uint64_t> first(map.regions.size() + 1, 0);  // a region's first delivery
    for (uint32_t i = 0; i < map.regions.size(); ++i) {
      const MapBuffer& d = map.destinations[map.regions[i].dst];
      first[i + 1] = first[i] + d.ranks.size();
      for (uint32_t c = 0; c < d.ranks.size(); ++c)
        deliveries.push_back({d.entry, d.ranks[c], i, c});
    }
    std::sort(deliveries.begin(), deliveries.end(), [](const Delivery& a, const Delivery& b) {
      return std::tie(a.entry, a.rank, a.region) < std::tie(b.entry, b.rank, b.region);
    });
    std::vector<uint32_t> fragmentOf(numFragments);  // by region delivery: its fragment
    g->fragments.resize(numFragments);
    for (uint32_t k = 0; k < numFragments; ++k) {
      const Delivery& dl = deliveries[k];
      const MapRegion& m = map.regions[dl.region];
      Fragment& f = g->fragments[k];
      f.entry = dl.entry;
      f.dstRank = dl.rank;
      f.srcTile = srcTile[m.src];
      f.region = m.region;
      f.srcEntry = map.sources[m.src].entry;
      fragmentOf[first[dl.region] + dl.consumer] = k;
      uint64_t bytes = f.region.Bytes();
      if (__builtin_add_overflow(g->totalBytes, bytes, &g->totalBytes)) {
        return Status::Invalid("the map's total byte count overflows");
      }
    }
    g->groups.reserve(map.regions.size());
    g->groupFragments.reserve(numFragments);
    for (uint32_t i = 0; i < map.regions.size(); ++i) {
      FragmentGroup group;
      group.dstTile = dstTile[map.regions[i].dst];
      group.begin = static_cast<uint32_t>(g->groupFragments.size());
      for (uint64_t k = first[i]; k < first[i + 1]; ++k) g->groupFragments.push_back(fragmentOf[k]);
      group.end = static_cast<uint32_t>(g->groupFragments.size());
      g->groups.push_back(group);
    }
  } catch (const std::bad_alloc&) {
    return Status::Unsupported("out of host memory building the plan for " +
                               std::to_string(numFragments) + " fragments");
  }
  *out = std::move(g);
  return Status::Ok();
}

Status AssignOwners(std::shared_ptr<const SetGeometry> geometry, const PlanOptions& options,
                    BalanceState* state, LogicalReshardPlan* out) {
  if (!geometry) return Status::Invalid("no geometry to assign owners on");
  const SetGeometry& g = *geometry;
  const int commSize = g.commSize;
  if (commSize < 1) {
    return Status::Invalid("the communicator size must be positive, not " +
                           std::to_string(commSize));
  }
  const int perNode = options.ranksPerNode;
  if (perNode < 0 || (perNode > 0 && commSize % perNode != 0)) {
    return Status::Invalid("ranks per node (" + std::to_string(perNode) +
                           ") must divide the communicator size " + std::to_string(commSize));
  }
  size_t numNics = static_cast<size_t>(commSize);
  if (!options.nicOfRank.empty()) {
    if (options.nicOfRank.size() != static_cast<size_t>(commSize)) {
      return Status::Invalid("the NIC map covers " + std::to_string(options.nicOfRank.size()) +
                             " ranks, not " + std::to_string(commSize));
    }
    numNics = 0;
    for (int nic : options.nicOfRank) {
      // Global ids: a communicator cannot have more NICs than ranks, and a sparse
      // or per-node id would size the NIC table by the id, not by the NICs.
      if (nic < 0 || nic >= commSize) {
        return Status::Invalid("NIC index " + std::to_string(nic) + " outside [0, " +
                               std::to_string(commSize) + "); NIC ids are global and dense");
      }
      numNics = std::max(numNics, static_cast<size_t>(nic) + 1);
    }
  }

  BalanceState scratch;
  BalanceState& st = state ? *state : scratch;
  if (st.rankBytes.empty() && st.nicBytes.empty()) {
    st.rankBytes.assign(commSize, 0);
    st.nicBytes.assign(numNics, 0);
    st.nicOfRank = options.nicOfRank;
  }
  if (st.rankBytes.size() != static_cast<size_t>(commSize)) {
    return Status::Invalid("the balance state belongs to a communicator of " +
                           std::to_string(st.rankBytes.size()) + " ranks, not " +
                           std::to_string(commSize));
  }
  if (st.nicOfRank != options.nicOfRank || st.nicBytes.size() != numNics) {
    return Status::Invalid(
        "the balance state was counted under a different NIC map; reset it when the map changes");
  }

  const size_t numFragments = g.fragments.size();
  std::vector<uint32_t> order(numFragments);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&g](uint32_t a, uint32_t b) {
    return g.fragments[a].region.Bytes() > g.fragments[b].region.Bytes();
  });

  const bool nodeAware = options.loadBalance == LoadBalance::kNodeAware && perNode > 0;
  auto nicOf = [&options](int rank) {
    return options.nicOfRank.empty() ? rank : options.nicOfRank[rank];
  };
  LogicalReshardPlan plan;
  plan.geometry = geometry;
  plan.owner.assign(numFragments, -1);
  for (uint32_t i : order) {
    const Fragment& f = g.fragments[i];
    const int* replicas = g.ReplicasOf(f);
    const uint64_t numReplicas = g.NumReplicas(f);
    auto cost = [&](int rank) {
      const bool offNode = nodeAware && rank / perNode != f.dstRank / perNode;
      const bool offRail = nodeAware && rank % perNode != f.dstRank % perNode;
      return std::make_tuple(offNode, st.nicBytes[nicOf(rank)], st.rankBytes[rank], offRail, rank);
    };
    int best = replicas[0];
    auto bestCost = cost(best);
    for (uint64_t k = 1; k < numReplicas; ++k) {
      auto c = cost(replicas[k]);
      if (c < bestCost) {
        best = replicas[k];
        bestCost = c;
      }
    }
    plan.owner[i] = best;
    st.rankBytes[best] += f.region.Bytes();
    // Under kNodeAware an owner on the destination's node sends over xGMI, not its
    // NIC; charging the NIC would steer later off-node fragments away from it.
    const bool onNode = nodeAware && best / perNode == f.dstRank / perNode;
    if (!onNode) st.nicBytes[nicOf(best)] += f.region.Bytes();
  }
  *out = std::move(plan);
  return Status::Ok();
}

Status PlanSet(const std::vector<ReshardEntry>& set, int commSize, const PlanOptions& options,
               BalanceState* state, LogicalReshardPlan* out) {
  std::shared_ptr<const SetGeometry> geometry;
  Status s = BuildGeometry(set, commSize, &geometry);
  if (!s.ok()) return s;
  return AssignOwners(std::move(geometry), options, state, out);
}

namespace {
// A plan from a failed PlanSet/AssignOwners is default-constructed.
bool Complete(const LogicalReshardPlan& plan) {
  return plan.geometry && plan.owner.size() == plan.geometry->fragments.size();
}
}  // namespace

RankView BuildRankView(const LogicalReshardPlan& plan, int rank) {
  RankView view;
  if (!Complete(plan)) return view;
  const auto& fragments = plan.geometry->fragments;
  for (uint32_t i = 0; i < fragments.size(); ++i) {
    if (plan.owner[i] == rank) view.sends.push_back(i);
    if (fragments[i].dstRank == rank) view.recvs.push_back(i);
  }
  return view;
}

std::vector<uint64_t> SendBytesPerRank(const LogicalReshardPlan& plan) {
  if (!Complete(plan)) return {};
  std::vector<uint64_t> bytes(plan.geometry->commSize, 0);
  const auto& fragments = plan.geometry->fragments;
  for (size_t i = 0; i < fragments.size(); ++i) bytes[plan.owner[i]] += fragments[i].region.Bytes();
  return bytes;
}

Status CheckOwners(const LogicalReshardPlan& plan) {
  if (!Complete(plan)) return Status::Invalid("the plan has no owner for some fragments");
  const SetGeometry& g = *plan.geometry;
  for (size_t i = 0; i < g.fragments.size(); ++i) {
    const Fragment& f = g.fragments[i];
    const int* holders = g.ReplicasOf(f);
    if (!std::binary_search(holders, holders + g.NumReplicas(f), plan.owner[i])) {
      return Status::Invalid("fragment " + std::to_string(i) + " (entry " +
                             std::to_string(f.entry) + ", to rank " + std::to_string(f.dstRank) +
                             "): rank " + std::to_string(plan.owner[i]) +
                             " does not hold its source tile");
    }
  }
  return Status::Ok();
}

std::string GeometryKey(const std::vector<ReshardEntry>& set, int commSize) {
  std::string key = "m2n-geometry-v1";
  PutU64(&key, static_cast<uint64_t>(commSize));
  PutU64(&key, set.size());
  for (const ReshardEntry& e : set) {
    PutLayout(&key, e.src);
    PutLayout(&key, e.dst);
  }
  return key;
}

std::string MapGeometryKey(const RegionMap& map, int commSize) {
  std::string key = "m2n-region-map-v1";
  PutU64(&key, static_cast<uint64_t>(commSize));
  PutU64(&key, map.numEntries);
  for (const auto* side : {&map.sources, &map.destinations}) {
    PutU64(&key, side->size());
    for (const MapBuffer& b : *side) {
      PutU64(&key, b.entry);
      PutU64(&key, b.bytes);
      PutU64(&key, b.ranks.size());
      for (int r : b.ranks) PutU64(&key, static_cast<uint64_t>(static_cast<int64_t>(r)));
    }
  }
  PutU64(&key, map.regions.size());
  for (const MapRegion& m : map.regions) {
    const Region& r = m.region;
    for (uint64_t v :
         {uint64_t{m.src}, uint64_t{m.dst}, r.srcOffset, r.dstOffset, r.innerBytes,
          static_cast<uint64_t>(static_cast<int64_t>(r.outerDims)), r.count[0], r.count[1],
          r.srcStride[0], r.srcStride[1], r.dstStride[0], r.dstStride[1]}) {
      PutU64(&key, v);
    }
  }
  return key;
}

std::string PlanKey(const std::vector<ReshardEntry>& set, int commSize, const PlanOptions& options,
                    uint64_t contextTag) {
  std::string key = GeometryKey(set, commSize);
  key += "|plan-v1";
  PutU64(&key, static_cast<uint64_t>(options.loadBalance));
  PutU64(&key, static_cast<uint64_t>(options.ranksPerNode));
  PutU64(&key, options.nicOfRank.size());
  for (int nic : options.nicOfRank) PutU64(&key, static_cast<uint64_t>(nic));
  PutU64(&key, contextTag);
  return key;
}

}  // namespace mori::m2n::planner
