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
// Extracted from the S20 reference planner. Requires AMD wave64.
#pragma once

#include <hip/hip_runtime.h>

#include <climits>

namespace mori::sparse_kv {
// Call once from the thread resetting the per-layer miss counters.
// Empty graphs do not advance the access window.
template <class Plan>
__device__ __forceinline__ void advance(const Plan& a) {
  bool active = false;
  for (int row = 0; row < a.rows; row += a.q) {
    if (a.lens[row / a.q] > 0) {
      active = true;
      break;
    }
  }
  if (active) ++*a.step;
}

// One wave per CTA. The caller deduplicates physical keys into scratch:
// first requesting lane or INT_MAX, requested tiles plus the mutable bit,
// and a zeroed destination. A negative result permits reuse; zero spills.
// Tags are stable until all requests for the layer have been assigned.
// Rank eligible victims in parallel. Lower recency, then lower way wins.
template <class Plan>
__global__ void set32(Plan a) {
  if (warpSize != 64 || blockDim.x != 64 || blockDim.y != 1 || blockDim.z != 1) {
    if (!(threadIdx.x | threadIdx.y | threadIdx.z)) atomicOr(a.error, 32);
    return;
  }
  __shared__ int victims[32];
  const int j = threadIdx.x, sets = a.resident / 32, now = *a.step;
  int *gen = a.tags + a.resident, *last = gen + a.resident, *tail = a.scratch + a.pages;
  for (int g = blockIdx.x; g < sets; g += gridDim.x) {
    int pos = g * 32 + (j & 31), tag = a.tags[pos];
    bool used = tag > 0 && a.scratch[tag] != INT_MAX;
    bool keep = used && !a.home[tag / a.parts] && !(tail[tag] & 1);
    int stamp = keep ? INT_MAX : last[pos];
    if (j < 32 && tag > 0 && (tail[tag] & 1)) gen[pos] = 0;
    int rank = 0;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
      int v = __shfl(stamp, h, 64);
      rank += (v < stamp || (v == stamp && h < j));
    }
    if (j < 32) victims[rank] = keep ? -1 : pos;
    __syncthreads();
    int offset = 0;
    for (int b = 0; b * sets < a.pages; b += 64) {
      int p = g + (b + j) * sets;
      bool live =
          p > 0 && p < a.pages && a.scratch[p] != INT_MAX && !(tail[p] & 1) && !a.home[p / a.parts];
      int old = live ? a.directory[p] - 1 : -1;
      bool found = old >= g * 32 && old < (g + 1) * 32 && a.tags[old] == p;
      unsigned long long mask = __ballot(live && !found);
      int i = offset + __popcll(mask & ((1ull << j) - 1));
      offset += __popcll(mask);
      if (!live) continue;
      int slot = found ? old : (i < 32 ? victims[i] : -1);
      if (slot < 0) continue;
      int dt = now - last[slot];
      bool hit = found && gen[slot] == a.versions[p / a.parts] && dt > 0 && dt <= a.age;
      if (!found) a.directory[p] = slot + 1;
      int dest = a.base + slot + 1;
      tail[a.pages + p] = hit ? -dest : dest;
    }
    __syncthreads();
  }
}

// Specialization for static HBM prefix, 4096 Set32 slots, original 16-KiB keys.
// Two pages per lane, stable page-number order. Same deterministic tie breaking.
template <class Plan>
__global__ void set_prefix_256(Plan a) {
  if (warpSize != 64 || blockDim.x != 256 || gridDim.x != 128 || a.parts != 1 ||
      a.primary != 24384 || a.pages != 73728 || a.resident != 4096) {
    if (!threadIdx.x) atomicOr(a.error, 32);
    return;
  }
  __shared__ int victims[32], sizes[8];
  int lane = threadIdx.x, j = lane & 63, w = lane / 64, now = *a.step;
  int *gen = a.tags + 4096, *last = gen + 4096, *tail = a.scratch + 73728;
  {
    int g = blockIdx.x;
    // A stale placement must never silently take the prefix-only path.
    for (int h = g + lane * 128; h < 73728; h += 256 * 128) {
      if (a.home[h] != (h <= 24384 ? h : 0)) atomicOr(a.error, 32);
    }
    int p[2], old[2], pref[2];
    // One CTA owns a whole set, in ascending page order.
    // All tag commits stay on the original stream, after the final assignment.
    bool live[2], found[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      p[k] = ((24385 - g + 127) / 128 + lane + k * 256) * 128 + g;
      int t = p[k];
      live[k] = t < 73728 && a.scratch[t] != INT_MAX && !(tail[t] & 1);
      old[k] = live[k] ? a.directory[t] - 1 : -1;
      found[k] = old[k] >= g * 32 && old[k] < (g + 1) * 32 && a.tags[old[k]] == t;
      unsigned long long bits = __ballot(live[k] && !found[k]);
      pref[k] = __popcll(bits & ((1ull << j) - 1));
      if (!j) sizes[4 * k + w] = __popcll(bits);
    }
    if (w == 0) {
      int pos = g * 32 + (j & 31), tag = a.tags[pos];
      bool keep = tag > 0 && a.scratch[tag] != INT_MAX && !(tail[tag] & 1);
      int stamp = keep ? INT_MAX : last[pos];
      if (j < 32 && tag > 0 && (tail[tag] & 1)) gen[pos] = 0;
      int rank = 0;
#pragma unroll
      for (int h = 0; h < 32; h++) {
        int v = __shfl(stamp, h, 64);
        rank += (v < stamp || (v == stamp && h < j));
      }
      if (j < 32) victims[rank] = keep ? -1 : pos;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; k++) {
      if (!live[k]) continue;
      int i = pref[k];
#pragma unroll
      for (int q = 0; q < 7; q++) i += (q < 4 * k + w) ? sizes[q] : 0;
      int slot = found[k] ? old[k] : (i < 32 ? victims[i] : -1);
      if (slot < 0) continue;
      int t = p[k], dt = now - last[slot];
      bool hit = found[k] && gen[slot] == a.versions[t] && dt > 0 && dt <= a.age;
      if (!found[k]) a.directory[t] = slot + 1;
      int dest = a.base + slot + 1;
      tail[a.pages + t] = hit ? -dest : dest;
    }
  }
}

// Only called on a sealed, cacheable page, after OR-reducing all aliases.
// Never expand a hit or re-read a tile that is already valid in this generation.
__host__ __device__ inline int refill_tiles(int requested, int valid, int policy) {
  if (!(requested & ~valid)) return 0;
  if (policy == 2) {
    requested |= ((requested & 5) << 1) | ((requested & 10) >> 1);
  } else if (policy == 1 && valid) {
    int remaining = 15 & ~(requested | valid);
    if (!(remaining & (remaining - 1))) requested = 15;
  }
  return requested & ~valid;
}

// Called by the unique winner for a cached key. Publish metadata on the
// ordered planner stream. The consumer must still wait for the refill.
template <bool Track, class Plan>
__device__ __forceinline__ int commit_tiles(const Plan& a, int p, int dst, int v, int need,
                                            int policy = 0) {
  int pos = dst - a.base - 1;
  int old = v < 0 ? a.valid[pos] : 0;
  if (v < 0 && (old <= 0 || old > 15)) atomicOr(a.error, 16);
  need = refill_tiles(need, old, policy);
  a.valid[pos] = old | need;
  if constexpr (Track) {
    if (v > 0) {
      if (a.tags[pos] == p) {
        if (a.tags[pos + a.resident] != a.versions[p / a.parts])
          atomicAdd(a.direct + 6, 1);
        else if (*a.step - a.tags[pos + 2 * a.resident] > a.age)
          atomicAdd(a.direct + 7, 1);
      } else if (a.tags[pos] != 0)
        atomicAdd(a.direct + 8, 1);
    } else if (need)
      atomicAdd(a.direct + 9, 1);
  }

  a.tags[pos] = p;
  a.tags[pos + a.resident] = a.versions[p / a.parts];
  a.tags[pos + 2 * a.resident] = *a.step;

  return need;
}
}  // namespace mori::sparse_kv
