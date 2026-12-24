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
#include "src/io/xgmi/sdma_plan.hpp"

#include <algorithm>

namespace mori::io::xgmi {

std::vector<CopySegment> SplitSegments(const std::vector<CopySegment>& segments,
                                       uint64_t maxBytes) {
  std::vector<CopySegment> pieces;
  pieces.reserve(segments.size());
  for (const CopySegment& segment : segments) {
    for (uint64_t at = 0; at < segment.size; at += maxBytes) {
      pieces.push_back({segment.src + at, segment.dst + at, std::min(maxBytes, segment.size - at)});
    }
  }
  return pieces;
}

std::vector<uint32_t> PickEngines(uint32_t recommended, uint32_t others, uint32_t engineCount,
                                  uint32_t peerIndex) {
  const uint32_t existing = engineCount >= 32 ? ~0u : (1u << engineCount) - 1;
  recommended &= existing;
  if (recommended == 0) return {};
  if ((recommended & (recommended - 1)) == 0) {
    const uint32_t next = recommended << 1;
    if ((next & existing) == 0 || (next & others) != 0) return {recommended};
    return {recommended, next};
  }
  std::vector<uint32_t> bits;
  for (uint32_t bit = 0; bit < 32; ++bit) {
    if (recommended & (1u << bit)) bits.push_back(1u << bit);
  }
  const size_t first = (size_t{peerIndex} * 2) % bits.size();
  return {bits[first], bits[(first + 1) % bits.size()]};
}

}  // namespace mori::io::xgmi
