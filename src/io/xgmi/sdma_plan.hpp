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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace mori::io::xgmi {

struct CopySegment {
  uint64_t src;
  uint64_t dst;
  uint64_t size;
};

// The SDMA engines, one bit each, for the copies between a GPU and one peer; empty when ROCr
// recommends none.
//
// `recommended`: ROCr's mask for the pair. `others`: the masks for the GPU's other peers, or'ed.
// `engineCount`: the engines the GPU has. `peerIndex`: any number that differs between peers.
//
// One recommended engine (one per xGMI link): that engine and the next one, unless it is another
// peer's. An engine takes several microseconds to close a copy; the other one runs meanwhile.
// Several recommended: two of them, other peers get others.
std::vector<uint32_t> PickEngines(uint32_t recommended, uint32_t others, uint32_t engineCount,
                                  uint32_t peerIndex);

// `bytes` of what goes to (or comes from) `peer` to move through GPU `relay` instead of the direct
// link. Both are indices into the `bytes` given to PlanRelays.
struct RelayShare {
  size_t peer;
  size_t relay;
  uint64_t bytes;
};

// No share, and so no piece cut off a segment, is smaller than this. A whole segment may be: it is
// one copy on either way.
inline constexpr uint64_t kMinRelayBytes = 1ull << 20;

// Evens out the links of one GPU for one batch call: takes bytes off the busiest link and moves
// them over two others, through a relay.
//
// `bytes[i]`: what the call moves over the link to GPU i, 0 for none. `usable(peer, relay)`:
// whether `relay` can copy for `peer`; asked only when the move would help, best relay first,
// since finding out can take a hardware queue. The link from the relay to the peer is another
// GPU's, whose load is not known here. It is taken to carry a little more than this GPU's average
// link, which holds when every GPU moves about as much, as in a migration.
std::vector<RelayShare> PlanRelays(const std::vector<uint64_t>& bytes,
                                   const std::function<bool(size_t, size_t)>& usable);

}  // namespace mori::io::xgmi
