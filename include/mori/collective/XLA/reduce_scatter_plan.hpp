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

#include <algorithm>
#include <cstdio>

#include "mori/collective/XLA/collectives_common.hpp"

namespace mori::ccl::detail {

inline int AutoRsLogS(size_t shardBytes, int maxLogS, size_t minSliceBytes) {
  int logS = 0;
  while (logS < maxLogS && (shardBytes >> (logS + 1)) >= minSliceBytes) logS++;
  return logS;
}

inline size_t PushSliceLen(size_t elems, int logS, size_t elemBytes) {
  const size_t vecSize = VecBytes / elemBytes;
  return ((elems >> logS) / vecSize) * vecSize;
}

// The last slice absorbs the remainder of the vector-aligned split.
inline size_t MaxPushSliceBytes(size_t elems, int logS, size_t elemBytes) {
  return (elems - ((size_t{1} << logS) - 1) * PushSliceLen(elems, logS, elemBytes)) * elemBytes;
}

// Each push slice is one COPY_LINEAR, including the larger final slice.
inline int FitPushLogS(int logS, size_t elems, size_t elemBytes) {
  constexpr int kMaxLogS = __builtin_ctz(kPushMaxSlices);
  while (logS < kMaxLogS && MaxPushSliceBytes(elems, logS, elemBytes) > kSdmaMaxCopyBytes) {
    logS++;
  }
  return MaxPushSliceBytes(elems, logS, elemBytes) > kSdmaMaxCopyBytes ? -1 : logS;
}

// Both RS paths clamp the requested count to avoid empty slices before fitting.
inline int FitRsLogS(int logS, size_t elems, size_t elemBytes) {
  const size_t maxSlices = std::max<size_t>(1, elems / (VecBytes / elemBytes));
  while (logS > 0 && (size_t{1} << logS) > maxSlices) logS--;
  return FitPushLogS(logS, elems, elemBytes);
}

// Called once at group flush. The caller has skipped empty entries and checked
// that every count is a whole number of compute packs.
template <class T, class ComputeT, size_t Align, class ResolveLogS>
bool PrepareRsBatch(RsBatch& batch, int npes, size_t capacity, ResolveLogS resolveLogS) {
  constexpr size_t kPack = sizeof(ComputeT) / sizeof(T);
  // Once FitRsLogS succeeds even the largest padded batch fits in size_t.
  static_assert(SIZE_MAX / RsBatch::Size / kCCLMaxPeers >=
                uint64_t{kSdmaMaxCopyBytes} * kPushMaxSlices + Align);
  size_t stagingEnd = 0;
  batch.totalSlices = 0;
  batch.maxElems = 0;
  for (int e = 0; e < batch.n; ++e) {
    auto& en = batch.p[e];
    if (en.elems > SIZE_MAX / sizeof(T)) {
      std::fprintf(stderr, "CollectivesFacade: ReduceScatter: entry %d: shard byte count "
                           "overflows size_t (%zu elements of %zu bytes)\n",
                   e, en.elems, sizeof(T));
      return false;
    }
    const size_t bytes = en.elems * sizeof(T);
    en.elems /= kPack;
    const int logS = FitRsLogS(resolveLogS(bytes), en.elems, sizeof(ComputeT));
    if (logS < 0) {
      std::fprintf(stderr, "CollectivesFacade: ReduceScatter: entry %d: shard of %zu bytes "
                           "exceeds %d SDMA copies of %zu bytes\n",
                   e, bytes, kPushMaxSlices, kSdmaMaxCopyBytes);
      return false;
    }
    en.sliceLen = PushSliceLen(en.elems, logS, sizeof(ComputeT));
    en.slices = 1u << logS;
    en.firstSlot = batch.totalSlices;
    batch.totalSlices += en.slices;
    batch.maxElems = std::max(batch.maxElems, en.elems);
    en.stagingOfs = (stagingEnd + Align - 1) & ~(Align - 1);
    stagingEnd = en.stagingOfs + (npes - 1) * bytes;
  }
  if (stagingEnd <= capacity) return true;
  std::fprintf(stderr, "CollectivesFacade: ReduceScatter: batch of %d needs %zu staging bytes "
                       "but only %zu are available; increase maxStagingBytes "
                       "(batches are never split)\n", batch.n, stagingEnd, capacity);
  for (int e = 0; e < batch.n; ++e) {
    const size_t bytes = batch.p[e].elems * sizeof(ComputeT);
    std::fprintf(stderr, "  entry %d: shard %zu bytes, staging %zu bytes at offset %zu\n",
                 e, bytes, (npes - 1) * bytes, batch.p[e].stagingOfs);
  }
  return false;
}

}  // namespace mori::ccl::detail
