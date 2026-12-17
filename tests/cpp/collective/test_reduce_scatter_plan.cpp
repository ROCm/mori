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
// CPU-only: c++ -std=c++17 -Iinclude tests/cpp/collective/test_reduce_scatter_plan.cpp
#include <initializer_list>
#include <stdexcept>

#include "mori/collective/XLA/reduce_scatter_plan.hpp"

using namespace mori::ccl;

#define CHECK(x)                            \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (false)

static RsBatch Calls(std::initializer_list<size_t> counts) {
  RsBatch batch{};
  for (size_t count : counts) batch.p[batch.n++].elems = count;
  return batch;
}

template <class T = float, class ComputeT = T>
static bool Plan(RsBatch& batch, int logS = -1, size_t capacity = SIZE_MAX) {
  return detail::PrepareRsBatch<T, ComputeT, 256>(batch, 8, capacity, [=](size_t bytes) {
    return logS < 0 ? detail::AutoRsLogS(bytes, 2, 8ull << 20) : logS;
  });
}

static void CheckSlices(const RsBatch& batch, std::initializer_list<uint32_t> expected,
                        size_t packBytes = 4) {
  CHECK(static_cast<size_t>(batch.n) == expected.size());
  uint32_t slot = 0;
  size_t end = 0;
  for (int i = 0; i < batch.n; ++i) {
    const auto& entry = batch.p[i];
    CHECK(entry.slices == expected.begin()[i]);
    CHECK(entry.firstSlot == slot);
    CHECK(entry.stagingOfs == ((end + 255) & ~size_t{255}));
    end = entry.stagingOfs + 7 * entry.elems * packBytes;
    size_t covered = 0;
    for (uint32_t s = 0; s < entry.slices; ++s) {
      CHECK(covered * packBytes % VecBytes == 0);
      const size_t len = s + 1 == entry.slices ? entry.elems - covered : entry.sliceLen;
      CHECK(len > 0 && len * packBytes <= kSdmaMaxCopyBytes);
      covered += len;
      CHECK(slot++ < kBcastArrived);
    }
    CHECK(covered == entry.elems);
  }
  CHECK(slot == batch.totalSlices);
}

int main() {
  constexpr size_t mib = size_t{1} << 20;
  constexpr size_t maxElems = (size_t{8} << 30) / sizeof(float);
  auto mixed = Calls({1, 4 * mib, 8 * mib + 1, maxElems});
  CHECK(Plan(mixed));
  CheckSlices(mixed, {1, 2, 4, 8});
  CHECK(mixed.maxElems == maxElems);
  CHECK(mixed.p[2].sliceLen == 2 * mib);
  CHECK(mixed.p[3].sliceLen * sizeof(float) == kSdmaMaxCopyBytes);

  auto full = Calls({32, 33, 34, 35, 36, 37, 38, 39});
  CHECK(Plan(full, 3));
  CheckSlices(full, {8, 8, 8, 8, 8, 8, 8, 8});
  CHECK(full.totalSlices == 64);

  // Packed 16-bit inputs and tiny shards clamp a forced S to whole vectors.
  auto packed = Calls({2, 16, 34, 66});
  CHECK((Plan<uint16_t, uint32_t>(packed, 3)));
  CheckSlices(packed, {1, 2, 4, 8});
  CHECK(packed.p[3].elems == 33);
  auto wide = Calls({3, kSdmaMaxCopyBytes / 8 + 1});
  CHECK(Plan<int64_t>(wide, 0));
  CheckSlices(wide, {1, 2}, 8);

  auto singleton = Calls({maxElems});
  CHECK(Plan(singleton, 0));
  CheckSlices(singleton, {8});
  auto tooLarge = Calls({1, maxElems + 1});
  CHECK(!Plan(tooLarge));
  auto overflow = Calls({SIZE_MAX, 1});
  CHECK(!Plan(overflow));

  // Two 28-byte staging regions need 284 bytes including inter-entry padding.
  auto exact = Calls({1, 1});
  CHECK(Plan(exact, 0, 284));
  auto shortByOne = Calls({1, 1});
  CHECK(!Plan(shortByOne, 0, 283));
}
