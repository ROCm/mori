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

// The executor's host side that needs no HIP: from a plan and this rank's tiles,
// the byte streams this rank sends to and receives from each peer.
#pragma once

#include <cstdint>
#include <vector>

#include "src/m2n/executor/device_types.hpp"
#include "src/m2n/planner/planner.hpp"
#include "src/m2n/planner/status.hpp"

namespace mori::m2n::executor {

// This rank's tile of each entry of the set, or nullptr where it holds none.
struct LocalTiles {
  std::vector<const void*> src;
  std::vector<void*> dst;
};

// One direction with one peer: every fragment between this rank and the peer, in
// fragment order, as one byte stream. A sender's stream to r and r's stream from
// that sender list the same fragments in the same order, so both ends cut it
// into the same chunks without exchanging anything.
struct PairSchedule {
  int peer = -1;
  Role role = kRoleSend;
  uint64_t bytes = 0;
  std::vector<SegDesc> segments;
};

// The copy width of a segment: the largest power of two up to 16 dividing its
// address, its run length, the strides of its repeating levels and its stream
// offset. Chunk payloads start 64-byte aligned at stream offsets that are
// multiples of the chunk size, so every unit lands aligned on both sides.
uint32_t CopyUnit(const SegDesc& s);

// The streams of `rank` under `plan`: sends, then receives, each ordered by peer.
// A rank in neither mesh gets none. Every fragment this rank sends needs its
// source tile, and every fragment it receives its destination tile.
planner::Status BuildSchedule(const planner::LogicalReshardPlan& plan, int rank,
                              const LocalTiles& tiles, std::vector<PairSchedule>* out);

// BuildSchedule without the tiles: the same streams, each segment's `addr` an offset
// into the tile of entry entries[k] (the source tile in a send, the destination tile
// in a receive) and its `unit` not yet set. It depends only on the plan and the rank,
// so a set planned once serves every later call on it, whatever its tiles.
struct ScheduleTemplate {
  int rank = -1;
  std::vector<PairSchedule> pairs;
  std::vector<uint32_t> entries;    // per segment, pairs in order
  std::vector<uint32_t> srcNeeded;  // entries whose source tile this rank reads, ascending
  std::vector<uint32_t> dstNeeded;  // entries whose destination tile it writes, ascending
  size_t numSegments = 0;
};

planner::Status BuildScheduleTemplate(const planner::LogicalReshardPlan& plan, int rank,
                                      ScheduleTemplate* out);

// Whether `tiles` holds every tile the template reads or writes.
planner::Status CheckTiles(const ScheduleTemplate& t, const LocalTiles& tiles);

// What decides how this rank's streams move: today the attach config and the
// communicator's node layout. The topology and the performance model feed the same
// function later, without its callers changing.
struct ScheduleInputs {
  uint64_t slotBytes = 0;               // a staging slot's payload (Config::chunkBytes)
  int channels = 1;                     // chunk streams per pair (Config::channels)
  Transport transport = kTransportLsa;  // how chunks cross to same-node peers
  int nodeStart = 0;                    // this node's LSA team: ranks
  int nodeSize = 1;                     // [nodeStart, nodeStart + nodeSize)
  bool gdaReady = false;                // the communicator has GDA connections
  uint64_t maxBlocks = 0;               // resident blocks this GPU can run: its CUs
};

// How one of this rank's streams moves.
struct PairParams {
  Transport transport = kTransportLsa;  // kTransportGda: through the NIC
  int peerLsa = -1;                     // the peer's index in this node's LSA team, -1 off node
  uint64_t chunkBytes = 0;              // at most the slots' (PairChunkBytes)
  uint64_t chunks = 0;
};

struct ScheduleParams {
  std::vector<PairParams> pairs;  // per pair of the template, in its order
  int channels = 0;
  uint32_t blocks = 0;  // pairs x channels, one block per (pair, channel)
  bool anyGda = false;  // a pair goes through the NIC
};

// The one place the executor decides how each stream moves. kUnsupported when a pair
// needs the NIC and the communicator has no GDA connection, or the launch needs more
// resident blocks than the GPU has.
planner::Status ChooseScheduleParams(const ScheduleTemplate& t, const ScheduleInputs& in,
                                     ScheduleParams* out);

// Segment `k` of the template on these tiles: its address and copy unit.
inline SegDesc PlaceSegment(const ScheduleTemplate& t, const LocalTiles& tiles, Role role, size_t k,
                            const SegDesc& seg) {
  SegDesc s = seg;
  const uint32_t e = t.entries[k];
  s.addr += role == kRoleSend ? reinterpret_cast<uint64_t>(tiles.src[e])
                              : reinterpret_cast<uint64_t>(tiles.dst[e]);
  s.unit = CopyUnit(s);
  return s;
}

}  // namespace mori::m2n::executor
