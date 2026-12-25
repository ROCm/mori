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
#include <map>
#include <utility>

namespace mori::io::xgmi {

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

std::vector<RelayShare> PlanRelays(const std::vector<uint64_t>& bytes,
                                   const std::function<bool(size_t, size_t)>& usable) {
  constexpr double kOtherLinks = 1.1;  // of the average link here
  std::vector<uint64_t> load = bytes;
  const size_t n = load.size();
  if (n < 2) return {};
  uint64_t total = 0;
  for (uint64_t b : bytes) total += b;
  const uint64_t assumed = static_cast<uint64_t>(kOtherLinks * total / n);
  // Whole pages, so that segments are cut between them.
  const uint64_t step =
      std::max(kMinRelayBytes, *std::max_element(load.begin(), load.end()) / 64 & ~uint64_t{4095});

  std::map<std::pair<size_t, size_t>, uint64_t> shares;  // (peer, relay)
  for (;;) {
    const size_t peer = std::max_element(load.begin(), load.end()) - load.begin();
    // What the busier of the two links through `relay` carries.
    auto cost = [&](size_t relay) {
      const auto it = shares.find({peer, relay});
      return std::max(load[relay], assumed + (it == shares.end() ? 0 : it->second));
    };
    std::vector<size_t> relays;
    for (size_t relay = 0; relay < n; ++relay) {
      if (relay != peer && cost(relay) + 2 * step <= load[peer]) relays.push_back(relay);
    }
    std::stable_sort(relays.begin(), relays.end(),
                     [&](size_t a, size_t b) { return cost(a) < cost(b); });
    const auto best = std::find_if(relays.begin(), relays.end(),
                                   [&](size_t relay) { return usable(peer, relay); });
    if (best == relays.end()) break;
    load[peer] -= step;
    load[*best] += step;
    shares[{peer, *best}] += step;
  }
  std::vector<RelayShare> plan;
  for (const auto& [key, share] : shares) plan.push_back({key.first, key.second, share});
  return plan;
}

}  // namespace mori::io::xgmi
