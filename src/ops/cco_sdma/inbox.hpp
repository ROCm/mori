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

#include <hip/hip_runtime.h>

#include "mori/cco/cco.hpp"

namespace mori::ops::cco_sdma {

using namespace mori::cco;
constexpr int kMaxRanks = 8;

// Two rank-indexed inbox slots follow the state; the self slice is unused.
struct State {
  uint64_t dev_epoch;                         // next post
  uint64_t consume_epoch;                     // next consume
  alignas(64) uint64_t credit[2][kMaxRanks];  // most recently consumed epoch, indexed by consumer
  alignas(64) uint32_t done_blocks;
};
static_assert(sizeof(State) == 256, "Keep layout.py STATE_BYTES in sync");

// Mirror layout.py: two rank-indexed slots follow the state.
__host__ __device__ constexpr size_t slot_bytes(int world_size, size_t capacity) {
  return world_size * capacity;
}

__host__ __device__ constexpr size_t window_bytes(int world_size, size_t capacity) {
  return sizeof(State) + 2 * slot_bytes(world_size, capacity);
}

__device__ inline void cco_sdma_init_kernel(ccoWindow_t win, const ccoDevComm* comm,
                                            int32_t* ok_flag) {
  *ok_flag = 0;
  const auto& sdma = comm->sdma;
  const int ranks = comm->lsaSize;
  if (ranks < 2 || ranks > kMaxRanks || comm->lsaRank < 0 || comm->lsaRank >= ranks ||
      !sdma.signalBuf || !sdma.peerSignalPtrs || !sdma.deviceHandles ||
      (sdma.sdmaNumQueue != 1 && sdma.sdmaNumQueue != 2 && sdma.sdmaNumQueue != 4)) {
    return;
  }
  // The host queue count alone cannot detect a disconnected pair.
  for (int peer = 0; peer < ranks; ++peer) {
    if (peer == comm->lsaRank) continue;
    if (!sdma.peerSignalPtrs[peer]) return;
    for (uint32_t q = 0; q < sdma.sdmaNumQueue; ++q) {
      if (!sdma.deviceHandles[peer * sdma.sdmaNumQueue + q]) return;
    }
  }
  auto* state = static_cast<State*>(ccoGetLocalPtr(win));
  *state = State{};
  state->dev_epoch = state->consume_epoch = 1;
  *ok_flag = 1;
}

}  // namespace mori::ops::cco_sdma
