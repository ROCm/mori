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

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include "inbox.hpp"

namespace mori::ops::cco_sdma {

template <typename T>
struct alignas(kPackBytes) Values {
  T data[kPackBytes / sizeof(T)];
};

template <typename T>
__device__ inline void reduce_and_release_kernel(ccoWindow_t win, const ccoDevComm* comm,
                                                 const char* input, T* output, size_t capacity,
                                                 size_t packs) {
  using V = Values<T>;
  auto* state = static_cast<State*>(ccoGetLocalPtr(win));
  const uint64_t epoch = state->consume_epoch;
  const int rank = comm->lsaRank;
  const int ranks = comm->lsaSize;
  // The AQL boundary after the signal wait invalidates L2 across XCDs.
  const auto* base =
      static_cast<const char*>(ccoGetLocalPtr(win, inbox_offset(epoch, ranks, capacity)));
  const char* local = input + rank * packs * kPackBytes;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < packs; i += gridDim.x * blockDim.x) {
    float sum[kPackBytes / sizeof(T)]{};
    for (int peer = 0; peer < ranks; ++peer) {
      V v;
      const char* shard = peer == rank ? local : base + peer * capacity;
      __builtin_memcpy(&v, __builtin_assume_aligned(shard + i * sizeof(V), kPackBytes), sizeof(V));
#pragma unroll
      for (int j = 0; j < kPackBytes / sizeof(T); ++j) sum[j] += static_cast<float>(v.data[j]);
    }
    V result;
#pragma unroll
    for (int j = 0; j < kPackBytes / sizeof(T); ++j) result.data[j] = static_cast<T>(sum[j]);
    __builtin_memcpy(__builtin_assume_aligned(output + i * (kPackBytes / sizeof(T)), kPackBytes),
                     &result, sizeof(V));
  }
  release_after_last_block(win, comm, state, epoch);
}

}  // namespace mori::ops::cco_sdma
