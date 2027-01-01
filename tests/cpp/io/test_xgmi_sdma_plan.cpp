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
// Host only: which engines an XGMI SDMA transfer gets, and what goes through relays.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>

#include "src/io/xgmi/sdma_plan.hpp"

using namespace mori::io::xgmi;
#define CHECK(x)                            \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (false)

using Engines = std::vector<uint32_t>;

int main() {
  try {
    // One engine per link, on even bits: the odd neighbour is free.
    CHECK((PickEngines(0x10, 0x4544, 16, 0) == Engines{0x10, 0x20}));
    // The neighbour is another peer's.
    CHECK((PickEngines(0x10, 0x2c, 16, 0) == Engines{0x10}));
    // The neighbour does not exist.
    CHECK((PickEngines(0x80, 0, 8, 0) == Engines{0x80}));
    // Every engine is recommended: two each, different ones for different peers.
    CHECK((PickEngines(0xffff, 0xffff, 16, 0) == Engines{0x1, 0x2}));
    CHECK((PickEngines(0xffff, 0xffff, 16, 3) == Engines{0x40, 0x80}));
    CHECK((PickEngines(0xffff, 0xffff, 16, 8) == Engines{0x1, 0x2}));
    // None recommended, or none that exists.
    CHECK(PickEngines(0, 0x4, 16, 0).empty());
    CHECK(PickEngines(0x100, 0, 8, 0).empty());

    // Relays. The load of each link of the GPU after a plan, and the bytes of the plan.
    constexpr uint64_t kMiB = 1 << 20;
    auto after = [](std::vector<uint64_t> bytes, const std::vector<RelayShare>& plan) {
      std::vector<uint64_t> own = bytes;  // what goes to a peer can leave its link once
      for (const RelayShare& s : plan) {
        CHECK(s.peer != s.relay && s.bytes >= kMinRelayBytes && s.bytes % 4096 == 0);
        CHECK(own[s.peer] >= s.bytes);
        own[s.peer] -= s.bytes;
        bytes[s.peer] -= s.bytes;
        bytes[s.relay] += s.bytes;
      }
      return *std::max_element(bytes.begin(), bytes.end());
    };
    auto any = [](size_t, size_t) { return true; };
    CHECK(PlanRelays({}, any).empty());
    CHECK(PlanRelays({900 * kMiB}, any).empty());                                  // no third GPU
    CHECK(after({900 * kMiB, 0}, PlanRelays({900 * kMiB, 0}, any)) < 800 * kMiB);  // one relay
    // Nothing to gain, so no relay is asked for: a small batch and an even one.
    int asked = 0;
    auto count = [&](size_t, size_t) { return ++asked > 0; };
    CHECK(PlanRelays({64 << 10, 0, 0, 0, 0, 0, 0}, count).empty() && asked == 0);
    CHECK(PlanRelays(std::vector<uint64_t>(7, 90 * kMiB), count).empty() && asked == 0);
    CHECK(PlanRelays({2 * kMiB, kMiB, 0, 0, 0, 0, 0}, any).size() <= 1);  // hardly worth a copy
    const std::vector<uint64_t> skewed = {216 * kMiB, 54 * kMiB, 108 * kMiB, 90 * kMiB,
                                          108 * kMiB, 72 * kMiB, 108 * kMiB};
    CHECK(after(skewed, PlanRelays(skewed, any)) < 160 * kMiB);
    CHECK(PlanRelays(skewed, [](size_t, size_t) { return false; }).empty());
    for (const RelayShare& s :
         PlanRelays(skewed, [](size_t, size_t relay) { return relay == 3; })) {
      CHECK(s.peer == 0 && s.relay == 3);
    }
    // One peer only: every link takes a part. The relays' own links count as busy too, so the
    // direct one keeps more than a seventh.
    const std::vector<uint64_t> one = {700 * kMiB, 0, 0, 0, 0, 0, 0};
    CHECK(PlanRelays(one, any).size() == 6);
    CHECK(after(one, PlanRelays(one, any)) < 210 * kMiB);
    // Any loads, also with GPUs that cannot relay: a plan never makes the busiest link busier.
    std::minstd_rand random(1);
    for (int i = 0; i < 3000; ++i) {
      std::vector<uint64_t> bytes(2 + random() % 7);
      for (uint64_t& b : bytes) b = random() % 3 == 0 ? 0 : (random() % 700) * kMiB >> random() % 9;
      const uint32_t mask = random();
      const auto some = [&](size_t peer, size_t relay) {
        return (mask >> (peer + relay) & 1) != 0;
      };
      CHECK(after(bytes, PlanRelays(bytes, some)) <= *std::max_element(bytes.begin(), bytes.end()));
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return EXIT_FAILURE;
  }
  std::puts("xgmi sdma plan: ok");
  return EXIT_SUCCESS;
}
