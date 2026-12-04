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
//
// OffsetAllocator, shared by the file SSD tier's offset_allocator layout
// (exact-fit mode), SpdkSsdTier and the SPDK proxy (default mode).
#include <gtest/gtest.h>

#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "umbp/local/tiers/offset/offset_allocator.h"

namespace {

using ::umbp::offset_allocator::OffsetAllocationHandle;
using ::umbp::offset_allocator::OffsetAllocator;

constexpr uint64_t kUnit = 4096;

// A fixed random trace of allocations and frees through the default
// (size-class) mode, hashed over every offset it returns and the metrics.
uint64_t DefaultModeTraceHash(uint64_t seed, uint64_t capacity, uint32_t max_nodes, int ops,
                              uint64_t max_size) {
  using ::umbp::offset_allocator::OffsetAllocationHandle;
  using ::umbp::offset_allocator::OffsetAllocator;
  auto alloc = OffsetAllocator::createAligned(/*base=*/1ULL << 20, capacity, 4096,
                                              /*init_capacity=*/256, max_nodes);
  std::mt19937_64 rng(seed);
  std::vector<OffsetAllocationHandle> live;
  uint64_t h = 1469598103934665603ULL;  // FNV-1a over 64-bit words
  const auto mix = [&h](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
  for (int i = 0; i < ops; ++i) {
    const uint64_t r = rng();
    if (!live.empty() && r % 100 < 45) {
      const size_t victim = (r >> 8) % live.size();
      live[victim] = std::move(live.back());  // frees the victim's allocation
      live.pop_back();
      mix(victim);
    } else {
      const uint64_t v = r >> 16;
      size_t size = 0;
      switch ((r >> 8) % 4) {
        case 0:
          size = 1 + v % (64 * 1024);
          break;  // small, unaligned
        case 1:
          size = 4096 * (1 + v % 4096);
          break;  // aligned, up to 16 MiB
        case 2:
          size = 13631488 + 4096 * (v % 3);
          break;  // KV-block-like
        default:
          size = 1 + v % max_size;
          break;  // anything
      }
      if (size > max_size) size = 1 + v % max_size;
      auto handle = alloc->allocate(size);
      if (handle) {
        mix(handle->address());
        mix(handle->size());
        live.push_back(std::move(*handle));
      } else {
        mix(~0ULL);
      }
    }
    if (i % 512 == 0) {
      const auto m = alloc->get_metrics();
      mix(m.allocated_size_);
      mix(m.allocated_num_);
      mix(m.largest_free_region_);
      mix(m.total_free_space_);
    }
  }
  return h;
}

// The default mode must place exactly as it did before exact fit was added:
// these hashes come from the same traces run on 74ec17cb's allocator.
TEST(OffsetAllocator, DefaultModeMatchesTheOriginalAllocator) {
  // A drive's worth of mixed sizes, mostly full.  ~6k allocations refused.
  EXPECT_EQ(DefaultModeTraceHash(1, 1ULL << 30, 1 << 16, 2000000, 4ULL << 20),
            0x852e7a0a108478d6ULL);
  // Small sizes against a 4096-node limit, which most refusals hit.
  EXPECT_EQ(DefaultModeTraceHash(2, 64ULL << 20, 4096, 1000000, 16 * 1024), 0x731c8355bc605ea2ULL);
  // 32 TiB: a 16 KiB granularity.
  EXPECT_EQ(DefaultModeTraceHash(3, 32ULL << 40, 1 << 16, 1000000, 1ULL << 32),
            0x3c90bc8b309356bcULL);
}

TEST(OffsetAllocator, AllocationSizeRoundsToTheSizeClassUnlessExactFit) {
  const uint64_t record = 3329 * kUnit;  // a 13 MiB KV record, one unit over a bin
  auto rounded = OffsetAllocator::createAligned(0, 1ULL << 30, kUnit);
  auto exact = OffsetAllocator::createAligned(0, 1ULL << 30, kUnit, 1024, 1 << 16, true);
  EXPECT_EQ(rounded->allocationSize(record), 3584 * kUnit);
  EXPECT_EQ(exact->allocationSize(record), record);
  EXPECT_EQ(exact->allocationSize(record - 100), record);
  EXPECT_EQ(exact->allocationSize(0), 0u);
  // Past ~15 TiB the granularity doubles.
  auto big = OffsetAllocator::createAligned(0, 16ULL << 40, kUnit, 1024, 1 << 16, true);
  EXPECT_EQ(big->allocationSize(1), 2 * kUnit);
  EXPECT_EQ(big->allocationSize(record), record + kUnit);
}

// Same-size records pack with no padding.  The allocator finds a freed
// record's hole (in the bin below the request's round-up bin) and reuses it at
// once.
TEST(OffsetAllocator, ExactFitPacksSameSizeRecordsAndReusesTheirHoles) {
  const uint64_t record = 3329 * kUnit;
  const uint64_t capacity = 32 * record + record / 2;
  auto alloc = OffsetAllocator::createAligned(0, capacity, kUnit, 1024, 1 << 16, true);
  std::vector<OffsetAllocationHandle> live;
  while (auto h = alloc->allocate(record)) {
    EXPECT_EQ(h->address(), live.size() * record);
    live.push_back(std::move(*h));
  }
  ASSERT_EQ(live.size(), 32u);
  EXPECT_FALSE(alloc->canAllocate(record));
  EXPECT_EQ(alloc->get_metrics().allocated_size_, 32 * record);
  for (size_t i : {5u, 17u, 31u}) {
    const uint64_t addr = live[i].address();
    live[i] = OffsetAllocationHandle();  // frees it
    ASSERT_TRUE(alloc->canAllocate(record));
    auto h = alloc->allocate(record);
    ASSERT_TRUE(h.has_value());
    EXPECT_EQ(h->address(), addr);
    live[i] = std::move(*h);
  }
}

// Freed neighbours merge into one free range.
TEST(OffsetAllocator, FreedNeighboursCoalesce) {
  for (bool exact_fit : {false, true}) {
    SCOPED_TRACE(exact_fit ? "exact fit" : "default");
    const uint64_t quarter = 1ULL << 20;
    auto alloc = OffsetAllocator::createAligned(0, 4 * quarter, kUnit, 1024, 1 << 16, exact_fit);
    std::vector<OffsetAllocationHandle> q;
    for (int i = 0; i < 4; ++i) q.push_back(std::move(*alloc->allocate(quarter)));
    EXPECT_FALSE(alloc->canAllocate(kUnit));
    q[1] = OffsetAllocationHandle();
    EXPECT_FALSE(alloc->canAllocate(2 * quarter));
    q[2] = OffsetAllocationHandle();
    auto both = alloc->allocate(2 * quarter);
    ASSERT_TRUE(both.has_value());
    EXPECT_EQ(both->address(), quarter);
    both.reset();
    q.clear();
    EXPECT_EQ(alloc->storageReport().largestFreeRegion, 4 * quarter);
    EXPECT_TRUE(alloc->allocate(4 * quarter).has_value());
  }
}

// Random allocations and frees in both modes:
//   * allocations never overlap or leave the range.
//   * canAllocate() always predicts allocate().
//   * in exact-fit mode, an allocation fails only when no free range can hold it.
TEST(OffsetAllocator, RandomTraceNoOverlapAndCanAllocateAgrees) {
  for (bool exact_fit : {false, true}) {
    SCOPED_TRACE(exact_fit ? "exact fit" : "default");
    const uint64_t base = 1ULL << 40, capacity = 256ULL << 20;
    auto alloc = OffsetAllocator::createAligned(base, capacity, kUnit, 64, 1024, exact_fit);
    std::mt19937_64 rng(exact_fit ? 17 : 13);
    std::map<uint64_t, std::pair<uint64_t, OffsetAllocationHandle>> live;  // addr -> {end, handle}
    uint64_t refused = 0, node_limited = 0;
    for (int i = 0; i < 200000; ++i) {
      const uint64_t r = rng();
      if (!live.empty() && r % 100 < 45) {
        live.erase(std::next(live.begin(), static_cast<long>((r >> 8) % live.size())));
        continue;
      }
      const size_t size = (r >> 8) % 16 == 0 ? 1 + (r >> 16) % (8ULL << 20) : 1 + (r >> 16) % 65536;
      const bool predicted = alloc->canAllocate(size);
      auto h = alloc->allocate(size);
      ASSERT_EQ(predicted, h.has_value()) << "size " << size << " at op " << i;
      if (!h) {
        ++refused;
        if (alloc->nodeLimitReached()) {
          ++node_limited;
        } else if (exact_fit) {
          // No gap between live allocations can hold it.
          const uint64_t need = alloc->allocationSize(size);
          uint64_t at = base;
          for (const auto& [addr, entry] : live) {
            ASSERT_LT(addr - at, need) << "a free range fits a refused " << need << "B";
            at = entry.first;
          }
          ASSERT_LT(base + capacity - at, need);
        }
        continue;
      }
      const uint64_t addr = h->address(), end = addr + alloc->allocationSize(size);
      ASSERT_GE(addr, base);
      ASSERT_LE(end, base + capacity);
      auto next = live.lower_bound(addr);
      if (next != live.end()) ASSERT_LE(end, next->first);
      if (next != live.begin()) ASSERT_LE(std::prev(next)->second.first, addr);
      live.emplace(addr, std::make_pair(end, std::move(*h)));
    }
    EXPECT_GT(refused, 0u);
    EXPECT_GT(node_limited, 0u);
  }
}

// Every allocation and every free range takes a node: past the limit,
// allocation fails although bytes are free, and says why.
TEST(OffsetAllocator, NodeLimitRefusesWithBytesFree) {
  auto alloc = OffsetAllocator::createAligned(0, 1ULL << 20, kUnit, 16, 16, true);
  std::vector<OffsetAllocationHandle> live;
  while (auto h = alloc->allocate(kUnit)) live.push_back(std::move(*h));
  EXPECT_EQ(live.size(), 15u);  // 15 allocations and the free tail
  EXPECT_TRUE(alloc->nodeLimitReached());
  EXPECT_FALSE(alloc->canAllocate(kUnit));
  EXPECT_EQ(alloc->get_metrics().allocated_size_, 15 * kUnit);
  live.pop_back();  // merges into the free tail: a node is free again
  EXPECT_FALSE(alloc->nodeLimitReached());
  EXPECT_TRUE(alloc->allocate(kUnit).has_value());
}

}  // namespace
