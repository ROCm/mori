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
// SPDX-License-Identifier: MIT
// Portable, no device, filesystem, liburing or HIP needed.
#include <atomic>
#include <cassert>
#include <iostream>
#include <memory>

#include "../../../examples/umbp/uring_pool.hpp"

using namespace mori::prefetch;

namespace {
constexpr int n = 8 * 157;
std::atomic<int> writes{0};
struct TestRing {
  std::array<char, kDepth * kBytes> bounce{};
  int slots[kDepth], submitted = 0, active = 0, maximum = 0, completed = 0;
  int short_at = -1, fail_at = -1, invalid_at = -1, expected_writes = 0;
  std::vector<int> batches;
  bool open(int) { return true; }
  char* buffer(int s) { return bounce.data() + s * kBytes; }
  bool prepare(int slot, int64_t offset, bool write) {
    assert(active < kDepth && offset % kBytes == 0);
    slots[active++] = slot;
    maximum = std::max(active, maximum);
    int block = int(offset / kBytes);
    if (write) {
      assert(*buffer(slot) == char(block % 97));
      ++writes;
    } else {
      assert(writes == expected_writes);
      std::memset(buffer(slot), block % 97, kBytes);
    }
    return true;
  }
  bool submit(int count) {
    batches.push_back(count);
    submitted += count;
    return true;
  }
  bool complete(uint64_t& slot, int& bytes) {
    assert(active > 0);
    slot = slots[--active];  // out-of-order completion
    ++completed;
    if (completed == invalid_at) slot = kDepth;
    bytes = completed == short_at ? kBytes - 1 : kBytes;
    return completed != fail_at;
  }
};
}  // namespace

int main() {
  std::vector<int> ids(n);
  std::vector<char> data(size_t(n) * kBytes);
  for (int i = 0; i < n; ++i) ids[i] = i;
  for (bool routed : {false, true}) {
    auto pool = std::make_unique<Pool<TestRing>>();
    if (routed) {
      for (int i = 0; i < 2 * n; ++i) pool->placement.push_back((i + 3) % 8);
    }
    assert(pool->init(0, n, 2, n));
    assert(pool->run(0, 0, 0, nullptr, nullptr, data.data()));
    for (int row : {1, 0}) {
      writes = 0;
      for (int i = 0; i < n; ++i) data[i * kBytes] = char((row * n + i) % 97);
      for (auto& lane : pool->lanes) lane.ring.expected_writes = n;
      assert(pool->run(row, n, n, ids.data(), ids.data(), data.data()));
      for (int i = 0; i < n; ++i) assert(data[(i + 1) * kBytes - 1] == char((i + row * n) % 97));
    }
    for (auto& lane : pool->lanes) {
      auto& ring = lane.ring;
      assert(ring.active == 0 && ring.maximum == 64 && ring.completed == 4 * 157);
      assert(ring.batches[0] == 64 && ring.batches[1] == 16);
    }
    const int one = 0;
    assert(pool->run(0, 1, 0, &one, nullptr, data.data()));
    assert(pool->lanes[routed ? 3 : 0].ring.completed == 4 * 157 + 1);
    const int bad = n;
    assert(!pool->run(0, 1, 0, &bad, nullptr, data.data()));
    assert(!pool->run(0, 0, 0, nullptr, nullptr, data.data()));
  }
  for (int failure : {0, 1, 2}) {
    auto pool = std::make_unique<Pool<TestRing>>();
    assert(pool->init(0, n, 2, n));
    auto& broken = pool->lanes[5].ring;
    if (!failure) broken.short_at = 18;
    if (failure == 1) broken.fail_at = 18;
    if (failure == 2) broken.invalid_at = 18;
    writes = 0;
    assert(!pool->run(0, n, 0, ids.data(), nullptr, data.data()));
    assert(pool->lanes[7].ring.completed == 157);  // drain siblings even on error
    if (!failure) assert(!broken.active);
    assert(!pool->run(0, 1, 0, ids.data(), nullptr, data.data()));
  }
  auto pool = std::make_unique<Pool<TestRing>>();
  assert(pool->init(0, n, 2, n));
  for (int i = 0; i < 4; ++i) data[i * kBytes] = char(i);
  pool->lanes[1].ring.short_at = 1;
  assert(!pool->run(0, n, 4, ids.data(), ids.data(), data.data()));
  assert(pool->lanes[0].ring.completed == 1);  // no read after short write
  std::cout << "rolling QD64 x8, two-phase publication, reverse CQEs and faults OK\n";
}
