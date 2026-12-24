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
// Host only: which engines an XGMI SDMA transfer gets.
#include <cstdio>
#include <cstdlib>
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
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return EXIT_FAILURE;
  }
  std::puts("xgmi sdma plan: ok");
  return EXIT_SUCCESS;
}
