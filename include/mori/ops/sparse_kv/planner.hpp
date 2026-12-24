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
// SPDX-License-Identifier: Apache-2.0
// Compact, 64-token pages, ordered 16-token Top-K and wave64 HIP.
// Define MORI_PLAN_ROWS, MORI_PLAN_REQUESTS and MORI_PLAN_FLAGS per library.
// Compile one specialization per translation unit.
#pragma once
#include <cstdint>

#include "set32.hpp"

static_assert(MORI_PLAN_ROWS > 0 && MORI_PLAN_ROWS <= 32767);
static_assert(MORI_PLAN_REQUESTS > 0 && MORI_PLAN_REQUESTS <= 255);
static_assert(MORI_PLAN_FLAGS >= 0 && MORI_PLAN_FLAGS <= 5);

namespace mori::sparse_kv::compact {
struct Plan {
  const int *ids, *table, *lens;
  int *physical, *scratch, *prev, *mapping, *count, *step, *tags, *directory, *versions, *error,
      *pairs, *stats, *valid, *masks;
  unsigned long long* tiles;
  const int* home;
  int* direct;
  int parts, primary, direct_base;
  int pages, resident, cols, capacity, q, rows, limit, pitch, stride, base, spill, age;
};

__global__ void clear_touched(Plan a) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (!tid) {
    a.count[0] = a.count[1] = 0;
    mori::sparse_kv::advance(a);
  }
  for (int i = tid; i < a.pages; i += blockDim.x * gridDim.x) {
    a.scratch[i] = INT_MAX;
    a.scratch[i + a.pages] = a.scratch[i + 2 * a.pages] = 0;
  }
  for (int i = tid; i < a.capacity; i += blockDim.x * gridDim.x) {
    int prev = a.prev[i];
    if (prev) atomicExch(a.mapping + prev - 1, 0);
    a.prev[i] = 0;
  }
}

__global__ void pick(Plan a) {
  for (int row = blockIdx.x; row < a.rows; row += gridDim.x) {
    int lane = threadIdx.x, t = a.ids[int64_t(row) * a.stride + lane], r = row / a.q;
    int seq = a.lens[r], col = t / 4, i = row * 128 + lane, p = 0;
    if (t >= 0 && int64_t(t) * 16 < seq) {
      if (col < a.limit) p = a.table[int64_t(r) * a.pitch + col];
      if (p <= 0 || p >= a.pages / a.parts || a.home[p] < 0 || a.home[p] > a.primary) {
        atomicOr(a.error, 1);
        p = 0;
      } else {
        p = p * a.parts + (t & 3) % a.parts;
        atomicMin(a.scratch + p, i);
        // bit 0 = mutable (any alias), bits 1..4 = requested K tiles.
        int mutable_page = int(int64_t(col + 1) * 64 > seq - a.q);
        if (a.parts == 4) {
          atomicOr(a.scratch + a.pages + p, 2);
          if (mutable_page)
            for (int k = 0; k < 4; k++) atomicOr(a.scratch + a.pages + (p & ~3) + k, 1);
        } else
          atomicOr(a.scratch + a.pages + p, mutable_page | (2 << (t & 3)));
      }
    }
    a.physical[i] = p;
  }
}

template <bool Track>
__global__ void commit(Plan a, int policy) {
  int j = threadIdx.x & 63;
  for (int row = blockIdx.x; row < a.rows; row += gridDim.x) {
    int i = row * 128 + threadIdx.x, p = a.physical[i], winner = a.scratch[p];
    bool unique = p && i == winner;
    int v = a.scratch[2 * a.pages + p];
    int selected = a.scratch[a.pages + p];
    bool is_tail = selected & 1;
    int need = is_tail ? (a.parts == 4 ? 1 : 15) : (selected >> 1);
    int home = p ? a.home[p / a.parts] : 0;
    int dst = v ? abs(v) : (p ? a.spill + 1 + winner : 0);
    if (home) dst = (a.direct_base + home - 1) * a.parts + p % a.parts;
    if (p) {
      int key = row / a.q * a.cols + a.ids[int64_t(row) * a.stride + threadIdx.x] / (4 / a.parts);
      atomicExch(a.mapping + key, dst);
      a.prev[i] = key + 1;
    }
    if (unique && v) {
      need = mori::sparse_kv::commit_tiles<Track>(a, p, dst, v, need, policy);
    }
    bool miss = unique && !home && need != 0;
    // Count unique physical pages, including a tile path with multiple winners.
    if constexpr (Track) {
      if (unique) {
        int leader = 1, missing = int(miss);
        if (a.parts == 4) {
          for (int k = 0; k < 4; k++) {
            int sub = (p & ~3) + k;
            if (a.scratch[sub] != INT_MAX) {
              if (sub < p) leader = 0;
              if (a.scratch[2 * a.pages + sub] >= 0) missing = 1;
            }
          }
        }
        if (leader) {
          if (is_tail)
            atomicAdd(a.direct + 1, 1);
          else {
            atomicAdd(a.direct + 2, 1);
            if (home)
              atomicAdd(a.direct + 3, 1);
            else if (missing)
              atomicAdd(a.direct + 4, 1);
            else
              atomicAdd(a.direct + 5, 1);
          }
        }
      }
    }

#pragma unroll
    for (int kind = 0; kind < 2; kind++) {
      bool use = miss && int(is_tail) == kind;
      unsigned long long mask = __ballot(use);
      if (mask) {
        int offset = 0;
        if (j == 0) offset = atomicAdd(a.count + kind, __popcll(mask));
        offset = __shfl(offset, 0, 64);
        if (use) {
          int idx = offset + __popcll(mask & ((1ull << j) - 1)) + kind * a.capacity;
          if (kind == 0) a.masks[idx] = need;
          a.pairs[2 * idx] = p;
          a.pairs[2 * idx + 1] = dst;
        }
      }
    }
    if constexpr (Track) {
      if (unique && home) atomicAdd(a.direct, 1);
      if (miss && !is_tail) atomicAdd(a.tiles, static_cast<unsigned long long>(__popc(need)));
      const unsigned counters[] = {__popcll(__ballot(unique && !home && !miss)),
                                   __popcll(__ballot(miss)),
                                   __popcll(__ballot(unique && !home && !v && !is_tail)),
                                   __popcll(__ballot(unique && !home && is_tail))};
      if (j == 0)
        for (int k = 0; k < 4; k++) atomicAdd(a.stats + k, static_cast<int>(counters[k]));
    }
  }
}
}  // namespace mori::sparse_kv::compact

__global__ void mori_sparse_boundary(int64_t* p) { *p = wall_clock64(); }
// A plan is metadata only. The reader must still depend on refill completion.
// The caller owns a wave64 HIP stream and a pinned workspace until release.
extern "C" int mori_set32_abi() { return 3; }
extern "C" int mori_plan_geometry() {
  return (MORI_PLAN_ROWS << 16) | (MORI_PLAN_REQUESTS << 8) | MORI_PLAN_FLAGS;
}
extern "C" int mori_sparse_plan(hipStream_t s, const int* ids, const int* table, const int* lens,
                                int* physical, int* scratch, int* prev, int* mapping, int* count,
                                int* step, int* tags, int* directory, int* versions, int* error,
                                int* pairs, int* stats, int* valid, int* masks,
                                unsigned long long* tiles, const int* home, int* direct, int parts,
                                int primary, int direct_base, int stage, int cap, int pages,
                                int resident, int cols, int capacity, int q, int rows, int limit,
                                int pitch, int stride, int base, int spill, int age, int track,
                                int opt, int64_t* timing) {
  using namespace mori::sparse_kv::compact;
  if (opt != MORI_PLAN_FLAGS || stage != 0 || !valid || !masks || !tiles) return -1;
  if ((parts != 1 && parts != 4) || capacity != MORI_PLAN_ROWS * 128 || rows < 1 ||
      rows > MORI_PLAN_ROWS || q < 1 || rows % q || rows / q > MORI_PLAN_REQUESTS || limit < 1 ||
      limit > cols / parts)
    return -2;
  if ((opt && parts != 1) || ((opt & 1) && (primary != 24384 || pages != 73728 ||
                                            resident != 4096 || cap != 0 || age != 128 || q != 8)))
    return -3;
  Plan a{ids,  table,     lens,     physical, scratch,     prev,  mapping,  count, step,
         tags, directory, versions, error,    pairs,       stats, valid,    masks, tiles,
         home, direct,    parts,    primary,  direct_base, pages, resident, cols,  capacity,
         q,    rows,      limit,    pitch,    stride,      base,  spill,    age};
  auto grid = [=](int n) { return cap && n > cap ? cap : n; };
  {
    clear_touched<<<grid(((pages > capacity ? pages : capacity) + 255) / 256), 256, 0, s>>>(a);
    if (timing) mori_sparse_boundary<<<1, 1, 0, s>>>(timing);
    pick<<<grid(rows), 128, 0, s>>>(a);
    if (timing) mori_sparse_boundary<<<1, 1, 0, s>>>(timing + 1);
    if (opt & 1)
      mori::sparse_kv::set_prefix_256<Plan><<<128, 256, 0, s>>>(a);
    else
      mori::sparse_kv::set32<Plan><<<grid(resident / 32), 64, 0, s>>>(a);
    if (timing) mori_sparse_boundary<<<1, 1, 0, s>>>(timing + 2);
  }
  if (track)
    commit<true><<<grid(rows), 128, 0, s>>>(a, opt >> 1);
  else
    commit<false><<<grid(rows), 128, 0, s>>>(a, opt >> 1);
  return hipGetLastError();
}
