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

#include "inbox.hpp"

namespace mori::ops::cco_sdma {

__device__ inline void ag_copy_and_release_kernel(ccoWindow_t win, const ccoDevComm* comm,
                                                  const char* input, char* output, size_t capacity,
                                                  size_t bytes) {
  auto* state = static_cast<State*>(ccoGetLocalPtr(win));
  const uint64_t epoch = state->consume_epoch;
  const int rank = comm->lsaRank;
  const int ranks = comm->lsaSize;
  const auto* local_inbox =
      static_cast<const char*>(ccoGetLocalPtr(win, inbox_offset(epoch, ranks, capacity)));
  const size_t packs = bytes / kPackBytes;
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < ranks * packs;
       idx += gridDim.x * blockDim.x) {
    const int p = idx / packs;
    const size_t j = idx - p * packs;
    const char* shard = p == rank ? input : local_inbox + p * capacity;
    reinterpret_cast<uint4*>(output)[idx] = reinterpret_cast<const uint4*>(shard)[j];
  }
  release_after_last_block(win, comm, state, epoch);
}

}  // namespace mori::ops::cco_sdma
