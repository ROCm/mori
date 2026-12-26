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
// SPDX-License-Identifier: MIT
// One writer epoch, one rank and one KV group. Host compaction never touches
// the engine's table. Identical aggregate notices are duplicates, conflicting
// deltas require a full invalidation. The compacted prefix is ordered by page.
#pragma once
#include <algorithm>
#include <climits>
#include <cstdint>

namespace mori::sparse_kv {
struct VersionDelta {
  int32_t page;
  int32_t delta;
};
static_assert(sizeof(VersionDelta) == 8);
}  // namespace mori::sparse_kv

extern "C" int mori_compact_deltas(const int32_t* ids, int n, int pages,
                                   mori::sparse_kv::VersionDelta* out, int capacity) {
  if (n < 0 || pages <= 1 || n > capacity || n > INT_MAX / 2 || (!ids && n) || !out) return -1;
  for (int i = 0; i < n; ++i) {
    int p = ids[2 * i], d = ids[2 * i + 1];
    if (p <= 0 || p >= pages || d <= 0) return -1;
    out[i] = {p, d};
  }
  std::sort(out, out + n, [](const auto& a, const auto& b) { return a.page < b.page; });
  int size = 0;
  for (int i = 0; i < n; ++i) {
    auto record = out[i];
    if (size && out[size - 1].page == record.page) {
      if (out[size - 1].delta != record.delta) return -1;
    } else
      out[size++] = record;
  }
  return size;
}

#ifdef __HIPCC__
#include <hip/hip_runtime.h>

namespace mori::sparse_kv {
__global__ void bump_versions(const VersionDelta* batch, int n, int pages, int* versions,
                              int* epoch, int* error, int metadata) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) {
    if (*epoch == INT_MAX || versions[0] > INT_MAX - metadata)
      atomicOr(error, 32);
    else {
      ++*epoch;
      versions[0] += metadata;
    }
  }
  if (i >= n) return;
  const auto x = batch[i];
  if (x.page <= 0 || x.page >= pages || x.delta <= 0 || versions[x.page] > INT_MAX - x.delta) {
    atomicOr(error, 32);
    return;
  }
  versions[x.page] += x.delta;
}
}  // namespace mori::sparse_kv

extern "C" int mori_apply_deltas(hipStream_t stream, const mori::sparse_kv::VersionDelta* batch,
                                 int n, int pages, int* versions, int* epoch, int* error,
                                 int metadata) {
  if (!versions || !epoch || !error || !batch || n < 0 || n >= pages || pages < 2 || metadata < 0)
    return -1;
  mori::sparse_kv::bump_versions<<<n ? (n + 255) / 256 : 1, 256, 0, stream>>>(
      batch, n, pages, versions, epoch, error, metadata);
  return hipGetLastError();
}

// Invalidate prior cache generations before a model writes its token slots.
// One bump per written token is intentional. No CPU readback, sorting or
// assumptions about contiguous requests, rollback boundaries or aliases.
namespace mori::sparse_kv {
template <typename Slot>
__global__ void claim_slots(const Slot* slots, int count, int page_tokens, int pages, int* versions,
                            int* error) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t slot = slots[i];
  if (slot == -1) return;
  if (slot < 0 || slot >= int64_t(pages) * page_tokens) {
    atomicOr(error, 32);
    return;
  }
  // Page zero is the permanent sink for padding.
  const int page = int(slot / page_tokens);
  if (!page) return;
  const int old = atomicAdd(versions + page, 1);
  if (old <= 0 || old == INT_MAX) atomicOr(error, 32);
}
}  // namespace mori::sparse_kv

extern "C" int mori_claim_slots(hipStream_t stream, const void* slots, int width, int count,
                                int page_tokens, int pages, int* versions, int* error) {
  if (!slots || !versions || !error || count <= 0 || count > INT_MAX - 255 || page_tokens <= 0 ||
      pages < 2 || (width != 4 && width != 8))
    return -1;
  const int blocks = (count + 255) / 256;
  if (width == 4)
    mori::sparse_kv::claim_slots<<<blocks, 256, 0, stream>>>(
        static_cast<const int32_t*>(slots), count, page_tokens, pages, versions, error);
  else
    mori::sparse_kv::claim_slots<<<blocks, 256, 0, stream>>>(
        static_cast<const int64_t*>(slots), count, page_tokens, pages, versions, error);
  return hipGetLastError();
}
#endif
