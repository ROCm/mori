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

planner::Status BuildSchedule(const planner::LogicalReshardPlan& plan, int rank,
                              const LocalTiles& tiles, std::vector<PairSchedule>* out) {
  using planner::Status;
  if (!plan.geometry || plan.owner.size() != plan.geometry->fragments.size()) {
    return Status::Invalid("no complete plan to schedule");
  }
  const planner::SetGeometry& g = *plan.geometry;
  if (tiles.src.size() != g.src.size() || tiles.dst.size() != g.dst.size()) {
    return Status::Invalid("tiles for " + std::to_string(tiles.src.size()) + " entries, the plan has " +
                           std::to_string(g.src.size()));
  }
  std::map<int, PairSchedule> sends, recvs;
  for (size_t i = 0; i < g.fragments.size(); ++i) {
    const planner::Fragment& f = g.fragments[i];
    const int owner = plan.owner[i];
    const bool send = owner == rank;
    const bool recv = f.dstRank == rank;
    if (!send && !recv) continue;
    const std::string where = "entry " + std::to_string(f.entry) + ": rank " + std::to_string(rank);
    if (send && recv) return Status::Unsupported(where + " would send to itself");
    const planner::Region& r = f.region;
    SegDesc s{};
    s.inner = r.innerBytes;
    s.count0 = r.count[0];
    s.count1 = r.count[1];
    PairSchedule* ps = nullptr;
    if (send) {
      const void* tile = tiles.src[f.entry];
      if (!tile) return Status::Invalid(where + " sends a fragment but has no source tile");
      s.addr = reinterpret_cast<uint64_t>(tile) + r.srcOffset;
      s.stride0 = r.srcStride[0];
      s.stride1 = r.srcStride[1];
      ps = &sends[f.dstRank];
      ps->peer = f.dstRank;
      ps->role = kRoleSend;
    } else {
      void* tile = tiles.dst[f.entry];
      if (!tile) return Status::Invalid(where + " receives a fragment but has no destination tile");
      s.addr = reinterpret_cast<uint64_t>(tile) + r.dstOffset;
      s.stride0 = r.dstStride[0];
      s.stride1 = r.dstStride[1];
      ps = &recvs[owner];
      ps->peer = owner;
      ps->role = kRoleRecv;
    }
    s.streamOffset = ps->bytes;
    s.bytes = r.Bytes();
    s.unit = CopyUnit(s);
    ps->bytes += s.bytes;
    ps->segments.push_back(s);
  }
  out->clear();
  out->reserve(sends.size() + recvs.size());
  for (auto& kv : sends) out->push_back(std::move(kv.second));
  for (auto& kv : recvs) out->push_back(std::move(kv.second));
  return Status::Ok();
}

}  // namespace mori::m2n::executor
