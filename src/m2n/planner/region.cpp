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
#include "src/m2n/planner/region.hpp"

namespace mori::m2n::planner {

uint64_t Region::SrcEnd() const {
  uint64_t end = srcOffset + innerBytes;
  for (int i = 0; i < kMaxOuterDims; ++i) end += (count[i] - 1) * srcStride[i];
  return end;
}

uint64_t Region::DstEnd() const {
  uint64_t end = dstOffset + innerBytes;
  for (int i = 0; i < kMaxOuterDims; ++i) end += (count[i] - 1) * dstStride[i];
  return end;
}

// Every value below is bounded by a tile's byte count, which Resolve keeps under
// kMaxTensorBytes, so none of this arithmetic can overflow.
Region MakeRegion(const Box& box, const ResolvedLayout& src, const uint64_t* srcOrigin,
                  const ResolvedLayout& dst, const uint64_t* dstOrigin) {
  const int n = src.ndims;
  Region r;
  for (int d = 0; d < n; ++d) {
    r.srcOffset += (box.offset[d] - srcOrigin[d]) * src.byteStride[d];
    r.dstOffset += (box.offset[d] - dstOrigin[d]) * dst.byteStride[d];
  }

  // Grow the contiguous run outward while the next dimension continues it in
  // both tiles. Once a dimension's stride exceeds the run, every outer stride
  // does too, so the first miss ends the search.
  uint64_t inner = box.extent[n - 1] * src.elementBytes;
  int d = n - 2;
  while (d >= 0 && src.byteStride[d] == inner && dst.byteStride[d] == inner) {
    inner *= box.extent[d];
    --d;
  }
  r.innerBytes = inner;

  struct Level {
    uint64_t count, srcStride, dstStride;
  } levels[kMaxOuterDims];
  int numLevels = 0;
  for (int i = 0; i <= d; ++i) {
    if (box.extent[i] == 1) continue;
    levels[numLevels++] = {box.extent[i], src.byteStride[i], dst.byteStride[i]};
  }
  // Two levels fold into one when the outer stride is the inner level's span in
  // both tiles.
  if (numLevels == 2 && levels[0].srcStride == levels[1].srcStride * levels[1].count &&
      levels[0].dstStride == levels[1].dstStride * levels[1].count) {
    levels[0] = {levels[0].count * levels[1].count, levels[1].srcStride, levels[1].dstStride};
    numLevels = 1;
  }
  r.outerDims = numLevels;
  for (int i = 0; i < numLevels; ++i) {
    r.count[i] = levels[i].count;
    r.srcStride[i] = levels[i].srcStride;
    r.dstStride[i] = levels[i].dstStride;
  }
  return r;
}

}  // namespace mori::m2n::planner
