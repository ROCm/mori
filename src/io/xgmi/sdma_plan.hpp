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
#include <vector>

namespace mori::io::xgmi {

struct CopySegment {
  uint64_t src;
  uint64_t dst;
  uint64_t size;
};

// The longest single copy given to an engine. Longer segments are cut, so that one large
// segment also runs on both engines of a pair.
inline constexpr uint64_t kSdmaMaxCopyBytes = 8ull << 20;

// `segments` in order, those longer than `maxBytes` cut into pieces. No address is dereferenced.
std::vector<CopySegment> SplitSegments(const std::vector<CopySegment>& segments, uint64_t maxBytes);

// The SDMA engines, one bit each, for the copies between a GPU and one peer; empty when ROCr
// recommends none.
//
// `recommended`: ROCr's mask for the pair. `others`: the masks for the GPU's other peers, or'ed.
// `engineCount`: the engines the GPU has. `peerIndex`: any number that differs between peers.
//
// One recommended engine (one per xGMI link): that engine and the next one, unless it is another
// peer's. With two, one runs while the other closes a copy. Several recommended: two of them,
// other peers get others.
std::vector<uint32_t> PickEngines(uint32_t recommended, uint32_t others, uint32_t engineCount,
                                  uint32_t peerIndex);

}  // namespace mori::io::xgmi
