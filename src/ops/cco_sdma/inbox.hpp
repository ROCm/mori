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

constexpr size_t kPackBytes = 16;

__device__ inline size_t inbox_offset(uint64_t epoch, int world_size, size_t capacity) {
  return sizeof(State) + (epoch & 1) * slot_bytes(world_size, capacity);
}

__device__ inline void post_and_wait(ccoWindow_t win, const ccoDevComm* comm, const uint8_t* input,
                                     size_t capacity, size_t bytes, size_t src_peer_stride) {
  auto* state = static_cast<State*>(ccoGetLocalPtr(win));
  const uint64_t epoch = state->dev_epoch;
  const int queues = comm->sdma.sdmaNumQueue;
  const int peer = threadIdx.x / queues;
  const int q = threadIdx.x % queues;
  const int rank = comm->lsaRank;
  const int ranks = comm->lsaSize;
  if (peer < ranks && epoch > 2) {
    auto* credit = impl::global(&state->credit[epoch & 1][peer]);
    while (__hip_atomic_load(credit, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch - 2) {
      __builtin_amdgcn_s_sleep(2);
    }
  }
  if (peer < ranks && peer != rank) {
    // Split in dwords so even a 16-byte shard advances every queue's signal.
    const size_t dwords = bytes / sizeof(uint32_t);
    const size_t begin = (dwords * q / queues) * sizeof(uint32_t);
    const size_t end = (dwords * (q + 1) / queues) * sizeof(uint32_t);
    const size_t dst = inbox_offset(epoch, ranks, capacity) + rank * capacity + begin;
    const uint8_t* src = input + peer * src_peer_stride + begin;
    ccoSdma{*comm}.putPtr<ccoCoopThread, false, true>(peer, ccoGetLsaPeerPtr(win, peer, dst),
                                                      const_cast<uint8_t*>(src), end - begin, q);
  }
  // Ring every outgoing doorbell before any lane drains or waits.
  __syncthreads();
  if (peer < ranks && peer != rank) {
    // Cover every outbound engine read with the post-stream dependency.
    ccoSdma{*comm}.quietQueue<ccoCoopThread>(peer, q);
    // Counters advance once per (sender, receiver, queue) per epoch; never clear them.
    ccoSdma{*comm}.waitSignal(peer, q, epoch);
    __threadfence_system();  // waitSignal uses a relaxed system load.
  }
  __syncthreads();
  if (threadIdx.x == 0) state->dev_epoch = epoch + 1;
}

__device__ inline void release_credit(ccoWindow_t win, const ccoDevComm* comm, State* state,
                                      uint64_t epoch) {
  const int ranks = comm->lsaSize;
  if (threadIdx.x < ranks) {
    auto* sender = static_cast<State*>(ccoGetLsaPeerPtr(win, threadIdx.x));
    __hip_atomic_store(impl::global(&sender->credit[epoch & 1][comm->lsaRank]), epoch,
                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  if (threadIdx.x == 0) {
    state->done_blocks = 0;
    state->consume_epoch = epoch + 1;
  }
}

__device__ inline void release_after_last_block(ccoWindow_t win, const ccoDevComm* comm,
                                                State* state, uint64_t epoch) {
  // No slot can be reused until every block has finished reading it.
  __syncthreads();
  __shared__ bool is_last;
  if (threadIdx.x == 0) {
    const uint32_t prev = __hip_atomic_fetch_add(impl::global(&state->done_blocks), 1u,
                                                 __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    is_last = (prev == gridDim.x - 1);
  }
  __syncthreads();
  if (is_last) release_credit(win, comm, state, epoch);
}

}  // namespace mori::ops::cco_sdma
