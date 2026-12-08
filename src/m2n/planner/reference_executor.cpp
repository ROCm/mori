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
#include "src/m2n/planner/reference_executor.hpp"

#include <cstring>
#include <string>

namespace mori::m2n::planner {

void CopyRegion(const Region& region, const uint8_t* src, uint8_t* dst) {
  for (uint64_t i = 0; i < region.count[0]; ++i) {
    for (uint64_t j = 0; j < region.count[1]; ++j) {
      const uint64_t s = region.srcOffset + i * region.srcStride[0] + j * region.srcStride[1];
      const uint64_t d = region.dstOffset + i * region.dstStride[0] + j * region.dstStride[1];
      std::memcpy(dst + d, src + s, region.innerBytes);
    }
  }
}

Status ExecuteOnHost(const LogicalReshardPlan& plan, const SrcTileFn& src, const DstTileFn& dst) {
  if (!plan.geometry) return Status::Invalid("empty plan");
  const auto& fragments = plan.geometry->fragments;
  if (plan.owner.size() != fragments.size()) {
    return Status::Invalid("the plan has no owner for some fragments");
  }
  for (size_t i = 0; i < fragments.size(); ++i) {
    const Fragment& f = fragments[i];
    const uint8_t* s = src(f.srcEntry, plan.owner[i]);
    uint8_t* d = dst(f.entry, f.dstRank);
    if (!s || !d) {
      return Status::Invalid("entry " + std::to_string(s ? f.entry : f.srcEntry) +
                             ": no tile for rank " + std::to_string(s ? f.dstRank : plan.owner[i]));
    }
    CopyRegion(f.region, s, d);
  }
  return Status::Ok();
}

}  // namespace mori::m2n::planner
