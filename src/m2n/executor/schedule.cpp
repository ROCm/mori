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
#include "src/m2n/executor/schedule.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <utility>

namespace mori::m2n::executor {

uint32_t CopyUnit(const SegDesc& s) {
  uint64_t bits = s.addr | s.inner | s.streamOffset;
  if (s.count0 > 1) bits |= s.stride0;
  if (s.count1 > 1) bits |= s.stride1;
  uint32_t unit = 16;
  while (unit > 1 && (bits & (unit - 1)) != 0) unit >>= 1;
  return unit;
}

planner::Status BuildScheduleTemplate(const planner::LogicalReshardPlan& plan, int rank,
                                      ScheduleTemplate* out) {
  using planner::Status;
  if (!plan.geometry || plan.owner.size() != plan.geometry->fragments.size()) {
    return Status::Invalid("no complete plan to schedule");
  }
  const planner::SetGeometry& g = *plan.geometry;
  // Per pair, the segments and their entries; sends and receives keyed by peer.
  struct Building {
    PairSchedule pair;
    std::vector<uint32_t> entries;
  };
  std::map<int, Building> sends, recvs;
  std::vector<uint32_t> srcNeeded, dstNeeded;
  for (size_t i = 0; i < g.fragments.size(); ++i) {
    const planner::Fragment& f = g.fragments[i];
    const int owner = plan.owner[i];
    const bool send = owner == rank;
    const bool recv = f.dstRank == rank;
    if (!send && !recv) continue;
    if (send && recv) {
      return Status::Unsupported("entry " + std::to_string(f.entry) + ": rank " +
                                 std::to_string(rank) + " would send to itself");
    }
    const planner::Region& r = f.region;
    SegDesc s{};
    s.inner = r.innerBytes;
    s.count0 = r.count[0];
    s.count1 = r.count[1];
    Building* b = nullptr;
    if (send) {
      s.addr = r.srcOffset;
      s.stride0 = r.srcStride[0];
      s.stride1 = r.srcStride[1];
      b = &sends[f.dstRank];
      b->pair.peer = f.dstRank;
      b->pair.role = kRoleSend;
      srcNeeded.push_back(f.srcEntry);
    } else {
      s.addr = r.dstOffset;
      s.stride0 = r.dstStride[0];
      s.stride1 = r.dstStride[1];
      b = &recvs[owner];
      b->pair.peer = owner;
      b->pair.role = kRoleRecv;
      dstNeeded.push_back(f.entry);
    }
    s.streamOffset = b->pair.bytes;
    s.bytes = r.Bytes();
    b->pair.bytes += s.bytes;
    b->pair.segments.push_back(s);
    b->entries.push_back(send ? f.srcEntry : f.entry);
  }
  ScheduleTemplate t;
  t.rank = rank;
  t.pairs.reserve(sends.size() + recvs.size());
  for (auto* side : {&sends, &recvs}) {
    for (auto& kv : *side) {
      t.numSegments += kv.second.pair.segments.size();
      t.entries.insert(t.entries.end(), kv.second.entries.begin(), kv.second.entries.end());
      t.pairs.push_back(std::move(kv.second.pair));
    }
  }
  for (auto* v : {&srcNeeded, &dstNeeded}) {
    std::sort(v->begin(), v->end());
    v->erase(std::unique(v->begin(), v->end()), v->end());
  }
  t.srcNeeded = std::move(srcNeeded);
  t.dstNeeded = std::move(dstNeeded);
  *out = std::move(t);
  return Status::Ok();
}

planner::Status CheckTiles(const ScheduleTemplate& t, const LocalTiles& tiles) {
  using planner::Status;
  const auto missing = [&](uint32_t e, const char* what) {
    return Status::Invalid("entry " + std::to_string(e) + ": rank " + std::to_string(t.rank) + " " +
                           what);
  };
  for (uint32_t e : t.srcNeeded) {
    if (e >= tiles.src.size() || !tiles.src[e]) {
      return missing(e, "sends a fragment but has no source tile");
    }
  }
  for (uint32_t e : t.dstNeeded) {
    if (e >= tiles.dst.size() || !tiles.dst[e]) {
      return missing(e, "receives a fragment but has no destination tile");
    }
  }
  return Status::Ok();
}

planner::Status ChooseScheduleParams(const ScheduleTemplate& t, const ScheduleInputs& in,
                                     ScheduleParams* out) {
  using planner::Status;
  // Peers on other nodes go through the NIC (GDA), and so does every peer under
  // kTransportGda.
  const bool gdaAll = in.transport == kTransportGda;
  ScheduleParams p;
  p.channels = in.channels;
  p.pairs.reserve(t.pairs.size());
  for (const PairSchedule& ps : t.pairs) {
    PairParams pp;
    pp.peerLsa = ps.peer - in.nodeStart;
    const bool remote = pp.peerLsa < 0 || pp.peerLsa >= in.nodeSize;
    if ((remote || gdaAll) && !in.gdaReady) {
      return Status::Unsupported("rank " + std::to_string(t.rank) + " and rank " +
                                 std::to_string(ps.peer) +
                                 " are on different nodes, and this communicator has no GDA "
                                 "connection (no RDMA NIC?)");
    }
    if (remote) pp.peerLsa = -1;
    pp.transport = remote || gdaAll ? kTransportGda : in.transport;
    pp.chunkBytes = PairChunkBytes(ps.bytes, in.slotBytes, in.channels);
    pp.chunks = (ps.bytes + pp.chunkBytes - 1) / pp.chunkBytes;
    p.anyGda = p.anyGda || pp.transport == kTransportGda;
    p.pairs.push_back(pp);
  }
  const uint64_t n = static_cast<uint64_t>(t.pairs.size()) * static_cast<uint64_t>(in.channels);
  if (n > in.maxBlocks) {
    return Status::Unsupported(std::to_string(t.pairs.size()) + " pair streams x " +
                               std::to_string(in.channels) + " channels need " + std::to_string(n) +
                               " resident blocks, more than this GPU's " +
                               std::to_string(in.maxBlocks) + " CUs; attach with fewer channels");
  }
  p.blocks = static_cast<uint32_t>(n);
  *out = std::move(p);
  return Status::Ok();
}

planner::Status BuildSchedule(const planner::LogicalReshardPlan& plan, int rank,
                              const LocalTiles& tiles, std::vector<PairSchedule>* out) {
  using planner::Status;
  if (plan.geometry && (tiles.src.size() != plan.geometry->numEntries ||
                        tiles.dst.size() != plan.geometry->numEntries)) {
    return Status::Invalid("tiles for " + std::to_string(tiles.src.size()) +
                           " entries, the plan has " + std::to_string(plan.geometry->numEntries));
  }
  ScheduleTemplate t;
  Status s = BuildScheduleTemplate(plan, rank, &t);
  if (!s.ok()) return s;
  s = CheckTiles(t, tiles);
  if (!s.ok()) return s;
  out->clear();
  out->reserve(t.pairs.size());
  size_t k = 0;
  for (PairSchedule& p : t.pairs) {
    for (SegDesc& seg : p.segments) seg = PlaceSegment(t, tiles, p.role, k++, seg);
    out->push_back(std::move(p));
  }
  return Status::Ok();
}

}  // namespace mori::m2n::executor
