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

#include "ops/cco_sdma/inbox.hpp"

namespace mori::ops::cco_sdma {

// One-hop all-gather: peers write straight into two dense slots that the
// consumer borrows, so there is no copy-out. The control window is uncached;
// the data window is a separate, cached allocation of 2 * ranks * capacity
// bytes, where slot s holds rank r's shard at s * ranks * capacity + r * bytes.
struct OneHopState {
  alignas(128) uint64_t dev_epoch;             // next post
  alignas(128) uint64_t wait_epoch;            // next arrival wait
  alignas(128) uint64_t consume_epoch;         // next credit release
  alignas(128) uint64_t credit[2][kMaxRanks];  // most recently consumed epoch, by consumer
};
static_assert(sizeof(OneHopState) <= 4096, "Keep layout.py ONEHOP_CTRL_BYTES in sync");

__device__ inline void onehop_init_kernel(ccoWindow_t ctrl_win, const ccoDevComm* comm,
                                          int32_t* ok_flag) {
  *ok_flag = 0;
  if (!connected(comm)) return;
  auto* state = static_cast<OneHopState*>(ccoGetLocalPtr(ctrl_win));
  *state = OneHopState{};
  state->dev_epoch = state->wait_epoch = state->consume_epoch = 1;
  *ok_flag = 1;
}

__device__ inline void onehop_post_kernel(ccoWindow_t ctrl_win, ccoWindow_t data_win,
                                          const ccoDevComm* comm, const char* input,
                                          size_t capacity, size_t bytes) {
  auto* state = static_cast<OneHopState*>(ccoGetLocalPtr(ctrl_win));
  const uint64_t epoch = state->dev_epoch;
  const int slot = epoch & 1;
  const int queues = comm->sdma.sdmaNumQueue;
  const int peer = threadIdx.x / queues;
  const int q = threadIdx.x % queues;
  const int rank = comm->lsaRank;
  const int ranks = comm->lsaSize;
  // Include self: the self copy must not overwrite a slot this rank still reads.
  if (peer < ranks && epoch > 2) {
    auto* credit = impl::global(&state->credit[slot][peer]);
    while (__hip_atomic_load(credit, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch - 2) {
      __builtin_amdgcn_s_sleep(2);
    }
  }
  __syncthreads();
  if (peer < ranks && peer != rank) {
    // Split in dwords so even a 16-byte shard advances every queue's signal.
    const size_t dwords = bytes / sizeof(uint32_t);
    const size_t begin = (dwords * q / queues) * sizeof(uint32_t);
    const size_t end = (dwords * (q + 1) / queues) * sizeof(uint32_t);
    const size_t dst = slot * ranks * capacity + rank * bytes + begin;
    ccoSdma{*comm}.putPtr<ccoCoopThread, false, true>(peer, ccoGetLsaPeerPtr(data_win, peer, dst),
                                                      const_cast<char*>(input + begin), end - begin,
                                                      q);
  }
  __syncthreads();
  if (threadIdx.x == 0) state->dev_epoch = epoch + 1;
}

// Runs between the post and the wait of one gather, so wait_epoch names its slot.
__device__ inline void onehop_self_copy_kernel(ccoWindow_t ctrl_win, ccoWindow_t data_win, int rank,
                                               int ranks, const char* input, size_t capacity,
                                               size_t bytes) {
  const auto* state = static_cast<const OneHopState*>(ccoGetLocalPtr(ctrl_win));
  const size_t slot = state->wait_epoch & 1;
  auto* dst = static_cast<uint4*>(ccoGetLocalPtr(data_win, slot * ranks * capacity + rank * bytes));
  const auto* src = reinterpret_cast<const uint4*>(input);
  const size_t packs = bytes / kPackBytes;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < packs; i += gridDim.x * blockDim.x) {
    dst[i] = src[i];
  }
}

__device__ inline void onehop_wait_kernel(ccoWindow_t ctrl_win, const ccoDevComm* comm) {
  auto* state = static_cast<OneHopState*>(ccoGetLocalPtr(ctrl_win));
  const uint64_t epoch = state->wait_epoch;
  const int queues = comm->sdma.sdmaNumQueue;
  const int peer = threadIdx.x / queues;
  const int q = threadIdx.x % queues;
  if (peer < comm->lsaSize && peer != comm->lsaRank) {
    // Cover every outbound engine read with the stream dependency.
    ccoSdma{*comm}.quietQueue<ccoCoopThread>(peer, q);
    // Counters advance once per (sender, receiver, queue) per epoch; never clear them.
    ccoSdma{*comm}.waitSignal(peer, q, epoch);
    __threadfence_system();  // waitSignal uses a relaxed system load.
  }
  __syncthreads();
  if (threadIdx.x == 0) state->wait_epoch = epoch + 1;
}

__device__ inline void onehop_release_credit_kernel(ccoWindow_t ctrl_win, const ccoDevComm* comm) {
  auto* state = static_cast<OneHopState*>(ccoGetLocalPtr(ctrl_win));
  const uint64_t epoch = state->consume_epoch;
  if (threadIdx.x < comm->lsaSize) {
    auto* peer_state = static_cast<OneHopState*>(ccoGetLsaPeerPtr(ctrl_win, threadIdx.x));
    __hip_atomic_store(impl::global(&peer_state->credit[epoch & 1][comm->lsaRank]), epoch,
                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  // Every lane must read the epoch before lane 0 advances it.
  __syncthreads();
  if (threadIdx.x == 0) state->consume_epoch = epoch + 1;
}

}  // namespace mori::ops::cco_sdma
