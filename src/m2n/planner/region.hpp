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

#include <cstdint>

#include "src/m2n/planner/layout.hpp"

namespace mori::m2n::planner {

inline constexpr int kMaxOuterDims = kMaxTensorDims - 1;

// The bytes one source tile contributes to one destination tile: count[0] x
// count[1] runs of innerBytes contiguous bytes, the outer level first. Offsets
// and strides are in bytes within each rank's local tile. Unused levels have
// count 1 and stride 0, so a copy can always loop over both.
struct Region {
  uint64_t srcOffset = 0;
  uint64_t dstOffset = 0;
  uint64_t innerBytes = 0;
  int outerDims = 0;
  uint64_t count[kMaxOuterDims] = {1, 1};
  uint64_t srcStride[kMaxOuterDims] = {0, 0};
  uint64_t dstStride[kMaxOuterDims] = {0, 0};

  uint64_t Runs() const { return count[0] * count[1]; }
  uint64_t Bytes() const { return innerBytes * Runs(); }
  // One past the last byte the region touches in each tile.
  uint64_t SrcEnd() const;
  uint64_t DstEnd() const;
};

// The part of a tensor at [offset, offset + extent) in global element coordinates.
struct Box {
  uint64_t offset[kMaxTensorDims] = {};
  uint64_t extent[kMaxTensorDims] = {};
};

// The region for `box`, which must lie inside both the source tile (origin
// srcOrigin, shape src.local) and the destination tile. Dimensions that are
// contiguous in both tiles fold into innerBytes, extent-1 dimensions vanish,
// and outer levels merge where both strides allow.
Region MakeRegion(const Box& box, const ResolvedLayout& src, const uint64_t* srcOrigin,
                  const ResolvedLayout& dst, const uint64_t* dstOrigin);

}  // namespace mori::m2n::planner
