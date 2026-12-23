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

// ForEachRangePageFragment is the only place the object-range -> page-range
// mapping lives, for both the local medium and a peer's pages.  An error here
// does not fail: it reads or writes the wrong bytes of a KV block and the
// caller sees a successful transfer.  Until this file existed the arithmetic
// was only reachable through a live two-node fixture, so the awkward shapes
// (short last page, range ending exactly on the object's last byte, one byte
// past the end) went untested.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "umbp/distributed/range_map.h"

namespace mori::umbp {
namespace {

struct Fragment {
  size_t page_index;
  uint64_t tier_offset;
  size_t bytes;
  size_t copied;

  bool operator==(const Fragment& other) const {
    return page_index == other.page_index && tier_offset == other.tier_offset &&
           bytes == other.bytes && copied == other.copied;
  }
};

// Pages laid out as a contiguous run starting at `first_page` of buffer 0,
// which is what the allocator produces for a single-slot object.
std::vector<PageLocation> PageRun(size_t count, uint32_t first_page = 0, uint32_t buffer = 0) {
  std::vector<PageLocation> pages;
  pages.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    PageLocation page;
    page.buffer_index = buffer;
    page.page_index = first_page + static_cast<uint32_t>(i);
    pages.push_back(page);
  }
  return pages;
}

std::vector<Fragment> Collect(const std::vector<PageLocation>& pages, uint64_t page_size,
                              uint64_t stored_size, size_t offset, size_t size, bool* ok) {
  std::vector<Fragment> out;
  *ok = ForEachRangePageFragment(
      pages, page_size, stored_size, offset, size,
      [&](size_t page_index, uint64_t tier_offset, size_t bytes, size_t copied) {
        out.push_back(Fragment{page_index, tier_offset, bytes, copied});
        return true;
      });
  return out;
}

constexpr uint64_t kPage = 4096;

TEST(RangeMapTest, RangeInsideOnePage) {
  bool ok = false;
  const auto frags = Collect(PageRun(4), kPage, 4 * kPage, 100, 500, &ok);
  EXPECT_TRUE(ok);
  ASSERT_EQ(frags.size(), 1u);
  EXPECT_EQ(frags[0], (Fragment{0, 100, 500, 0}));
}

TEST(RangeMapTest, RangeStartsMidPageAndSpansTwo) {
  bool ok = false;
  const auto frags = Collect(PageRun(4), kPage, 4 * kPage, kPage - 300, 800, &ok);
  EXPECT_TRUE(ok);
  ASSERT_EQ(frags.size(), 2u);
  EXPECT_EQ(frags[0], (Fragment{0, kPage - 300, 300, 0}));
  EXPECT_EQ(frags[1], (Fragment{1, kPage, 500, 300}));
}

TEST(RangeMapTest, RangeSpansEveryPage) {
  bool ok = false;
  const auto frags = Collect(PageRun(3), kPage, 3 * kPage, 0, 3 * kPage, &ok);
  EXPECT_TRUE(ok);
  ASSERT_EQ(frags.size(), 3u);
  for (size_t p = 0; p < 3; ++p) {
    EXPECT_EQ(frags[p], (Fragment{p, p * kPage, kPage, p * kPage})) << "page " << p;
  }
}

TEST(RangeMapTest, TierOffsetIsBufferRelative) {
  bool ok = false;
  const auto frags = Collect(PageRun(2, /*first_page=*/7), kPage, 2 * kPage, 64, 128, &ok);
  EXPECT_TRUE(ok);
  ASSERT_EQ(frags.size(), 1u);
  EXPECT_EQ(frags[0], (Fragment{0, 7 * kPage + 64, 128, 0}));
}

TEST(RangeMapTest, ShortLastPageIsClamped) {
  constexpr uint64_t kStored = kPage + 1000;
  bool ok = false;
  const auto frags = Collect(PageRun(2), kPage, kStored, kPage - 200, 1200, &ok);
  EXPECT_TRUE(ok);
  ASSERT_EQ(frags.size(), 2u);
  EXPECT_EQ(frags[0], (Fragment{0, kPage - 200, 200, 0}));
  EXPECT_EQ(frags[1], (Fragment{1, kPage, 1000, 200}));
}

TEST(RangeMapTest, RangeEndingOnTheObjectsLastByte) {
  constexpr uint64_t kStored = kPage + 1000;
  bool ok = false;
  const auto frags = Collect(PageRun(2), kPage, kStored, kStored - 400, 400, &ok);
  EXPECT_TRUE(ok);
  ASSERT_EQ(frags.size(), 1u);
  EXPECT_EQ(frags[0], (Fragment{1, kPage + 600, 400, 0}));
}

TEST(RangeMapTest, WholeObjectWithShortLastPage) {
  constexpr uint64_t kStored = 2 * kPage + 1;
  bool ok = false;
  const auto frags = Collect(PageRun(3), kPage, kStored, 0, kStored, &ok);
  EXPECT_TRUE(ok);
  ASSERT_EQ(frags.size(), 3u);
  EXPECT_EQ(frags[2], (Fragment{2, 2 * kPage, 1, 2 * kPage}));
}

TEST(RangeMapTest, OneBytePastTheEndIsRejected) {
  constexpr uint64_t kStored = kPage + 1000;
  bool ok = true;
  const auto frags = Collect(PageRun(2), kPage, kStored, kStored - 400, 401, &ok);
  EXPECT_FALSE(ok);
  EXPECT_TRUE(frags.empty()) << "a rejected range must not emit fragments";
}

TEST(RangeMapTest, OffsetPastTheEndIsRejected) {
  bool ok = true;
  Collect(PageRun(2), kPage, 2 * kPage, 2 * kPage, 1, &ok);
  EXPECT_FALSE(ok);
}

TEST(RangeMapTest, ZeroSizeIsRejected) {
  bool ok = true;
  Collect(PageRun(2), kPage, 2 * kPage, 0, 0, &ok);
  EXPECT_FALSE(ok);
}

// A page count that cannot hold the object, or that is one page more than the
// object needs, means the caller paired a size with the wrong slot.
TEST(RangeMapTest, MismatchedPageCountIsRejected) {
  bool ok = true;
  Collect(PageRun(1), kPage, 2 * kPage, 0, 100, &ok);
  EXPECT_FALSE(ok) << "too few pages for the object";

  ok = true;
  Collect(PageRun(3), kPage, 2 * kPage, 0, 100, &ok);
  EXPECT_FALSE(ok) << "one more page than the object needs";
}

TEST(RangeMapTest, EmptyPagesOrZeroPageSizeIsRejected) {
  bool ok = true;
  Collect({}, kPage, kPage, 0, 100, &ok);
  EXPECT_FALSE(ok);

  ok = true;
  Collect(PageRun(1), 0, kPage, 0, 100, &ok);
  EXPECT_FALSE(ok);
}

TEST(RangeMapTest, EmitRefusalAbortsTheWalk) {
  size_t calls = 0;
  const bool ok = ForEachRangePageFragment(PageRun(4), kPage, 4 * kPage, 0, 4 * kPage,
                                           [&](size_t, uint64_t, size_t, size_t) {
                                             ++calls;
                                             return calls < 2;
                                           });
  EXPECT_FALSE(ok);
  EXPECT_EQ(calls, 2u);
}

// A staged window (design-ssd-ranged-io.md D1): ranges inside it are rebased
// onto its start and walk its pages; any other range is refused, untouched.
TEST(RangeMapTest, RangeInsideTheWindowIsRebasedToTheWindowStart) {
  size_t offset = 12288 + 100;
  ASSERT_TRUE(
      RebaseRangeOntoWindow(/*window_offset=*/12288, /*window_size=*/2 * kPage, &offset, 500));
  EXPECT_EQ(offset, 100u);
  bool ok = false;
  const auto frags = Collect(PageRun(2, /*first_page=*/7), kPage, 2 * kPage, offset, 500, &ok);
  EXPECT_TRUE(ok);
  ASSERT_EQ(frags.size(), 1u);
  EXPECT_EQ(frags[0], (Fragment{0, 7 * kPage + 100, 500, 0}));

  size_t exact = 8192;  // a range filling the window exactly
  ASSERT_TRUE(RebaseRangeOntoWindow(8192, 3 * kPage, &exact, 3 * kPage));
  EXPECT_EQ(exact, 0u);
}

TEST(RangeMapTest, RangeOutsideTheWindowIsRejectedAndLeftUntouched) {
  const uint64_t lo = 4 * kPage;
  const uint64_t size = 2 * kPage;
  // Before, past the end, wholly after, and straddling the start.
  const std::vector<std::pair<size_t, size_t>> ranges = {
      {lo - 1, 10}, {lo + size - 9, 10}, {lo + size + kPage, 1}, {lo - 100, 200}};
  for (const auto& [offset, length] : ranges) {
    size_t moved = offset;
    EXPECT_FALSE(RebaseRangeOntoWindow(lo, size, &moved, length)) << offset;
    EXPECT_EQ(moved, offset) << "a refused range must not be half-rebased";
  }
}

// [0, 4p) + [12p, 16p) staged as 8 pages: ranges after the hole slide down by it.
TEST(RangeMapTest, StagedWindowSlidesRangesAfterTheHoleDown) {
  constexpr uint64_t kLo = 0, kSize = 16 * kPage, kHole = 4 * kPage, kHoleSize = 8 * kPage;
  size_t head = 100;
  ASSERT_TRUE(RebaseRangeOntoStagedWindow(kLo, kSize, kHole, kHoleSize, &head, 4 * kPage - 100));
  EXPECT_EQ(head, 100u) << "ends exactly where the hole begins";
  size_t tail = 12 * kPage;
  ASSERT_TRUE(RebaseRangeOntoStagedWindow(kLo, kSize, kHole, kHoleSize, &tail, 4 * kPage));
  EXPECT_EQ(tail, 4 * kPage) << "starts exactly where the hole ends";
  size_t last = 16 * kPage - 1;
  ASSERT_TRUE(RebaseRangeOntoStagedWindow(kLo, kSize, kHole, kHoleSize, &last, 1));
  EXPECT_EQ(last, 8 * kPage - 1);

  bool ok = false;
  const auto frags = Collect(PageRun(8, /*first_page=*/3), kPage, 8 * kPage, tail, kPage, &ok);
  ASSERT_TRUE(ok);
  ASSERT_EQ(frags.size(), 1u);
  EXPECT_EQ(frags[0], (Fragment{4, 7 * kPage, kPage, 0}));
}

// Both the window offset and the hole apply.
TEST(RangeMapTest, StagedWindowAtAnOffsetRebasesBothWays) {
  constexpr uint64_t kLo = 2 * kPage, kSize = 10 * kPage, kHole = 5 * kPage, kHoleSize = 4 * kPage;
  size_t before = 3 * kPage + 7;
  ASSERT_TRUE(RebaseRangeOntoStagedWindow(kLo, kSize, kHole, kHoleSize, &before, 10));
  EXPECT_EQ(before, kPage + 7);
  size_t after = 9 * kPage + 7;
  ASSERT_TRUE(RebaseRangeOntoStagedWindow(kLo, kSize, kHole, kHoleSize, &after, 10));
  EXPECT_EQ(after, 3 * kPage + 7);  // 9p+7 - 2p - 4p
}

// A range touching the hole by one byte, or spanning it, is refused unchanged.
TEST(RangeMapTest, StagedWindowRefusesAnyRangeTouchingTheHole) {
  constexpr uint64_t kLo = 0, kSize = 16 * kPage, kHole = 4 * kPage, kHoleSize = 8 * kPage;
  const std::vector<std::pair<size_t, size_t>> ranges = {
      {4 * kPage - 1, 2},   // last head byte + first hole byte
      {12 * kPage - 1, 2},  // last hole byte + first tail byte
      {6 * kPage, 100},     // wholly inside
      {kPage, 14 * kPage},  // spans it
      {16 * kPage - 1, 2},  // runs off the window
  };
  for (const auto& [offset, length] : ranges) {
    size_t moved = offset;
    EXPECT_FALSE(RebaseRangeOntoStagedWindow(kLo, kSize, kHole, kHoleSize, &moved, length))
        << offset << "+" << length;
    EXPECT_EQ(moved, offset);
  }
}

// ReadExtent: the covering extent plus its widest gap, whatever the range order.
TEST(RangeMapTest, ReadExtentReportsTheWidestGapAsTheHole) {
  // SGLang's packed group 0: the draft tail listed first, layer 0 at the front.
  ObjectExtent e = ReadExtent({5000, 3000, 1000}, {95000, 0, 3000});
  EXPECT_EQ(e.offset, 0u);
  EXPECT_EQ(e.length, 100000u);
  EXPECT_EQ(e.hole_offset, 4000u);
  EXPECT_EQ(e.hole_length, 91000u);
  EXPECT_EQ(e.ranged_bytes, 9000u);  // the ranges leave gaps: their bytes

  // Three gaps: the middle one is widest.  Overlap and zero-length ranges add none.
  e = ReadExtent({10, 10, 10, 10, 0, 5}, {0, 20, 100, 115, 60, 102});
  EXPECT_EQ(e.offset, 0u);
  EXPECT_EQ(e.length, 125u);
  EXPECT_EQ(e.hole_offset, 30u);
  EXPECT_EQ(e.hole_length, 70u);
  EXPECT_TRUE(HoleStrictlyInside(e.offset, e.length, e.hole_offset, e.hole_length));

  // Contiguous or overlapping ranges: no hole.
  e = ReadExtent({100, 100, 50}, {0, 100, 150});
  EXPECT_EQ(e.length, 200u);
  EXPECT_EQ(e.hole_length, 0u);
  EXPECT_EQ(e.ranged_bytes, 0u);  // no gaps: all of it
  EXPECT_FALSE(HoleStrictlyInside(e.offset, e.length, e.hole_offset, e.hole_length));

  // Nothing to read, or a range that overflows: an empty extent.
  EXPECT_EQ(ReadExtent({0, 0}, {10, 20}).length, 0u);
  EXPECT_EQ(ReadExtent({2}, {SIZE_MAX}).length, 0u);
}

// A hole at the window's edge or as large as it is malformed: refuse everything.
TEST(RangeMapTest, StagedWindowWithAMalformedHoleRefusesEverything) {
  size_t offset = 8 * kPage;
  EXPECT_FALSE(RebaseRangeOntoStagedWindow(0, 16 * kPage, 0, 4 * kPage, &offset, 10));
  EXPECT_FALSE(RebaseRangeOntoStagedWindow(0, 16 * kPage, 12 * kPage, 4 * kPage, &offset, 10));
  EXPECT_FALSE(RebaseRangeOntoStagedWindow(0, 16 * kPage, kPage, 16 * kPage, &offset, 10));
  EXPECT_EQ(offset, 8 * kPage);
  // hole_size 0 is the plain window.
  ASSERT_TRUE(RebaseRangeOntoStagedWindow(4 * kPage, 8 * kPage, 0, 0, &offset, 10));
  EXPECT_EQ(offset, 4 * kPage);
}

}  // namespace
}  // namespace mori::umbp
