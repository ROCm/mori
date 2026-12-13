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

// The object checksum (umbp/common/checksum.h).  The CRC-32C values themselves
// are pinned by test_segment_crc; this covers what the object checksum adds on
// top: the portable path on a host that never selects it, the combine, the
// paged builder, and that a single flipped bit is always caught.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "umbp/common/checksum.h"
#include "umbp/local/tiers/segment/segment_format.h"

namespace mori::umbp {
namespace {

std::vector<uint8_t> RandomBytes(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> out(n);
  for (auto& b : out) b = static_cast<uint8_t>(rng());
  return out;
}

uint32_t Finished(const std::vector<uint8_t>& v, size_t off, size_t len) {
  return ~Crc32cUpdate(v.data() + off, len);
}

TEST(Checksum, KnownValueOnBothPaths) {
  const std::string s = "123456789";
  EXPECT_EQ(~Crc32cUpdate(s.data(), s.size()), 0xE3069283u);
  EXPECT_EQ(~Crc32cUpdatePortable(s.data(), s.size()), 0xE3069283u);
  EXPECT_EQ(~Crc32cUpdate(nullptr, 0), 0u);
}

// On an SSE4.2 host Crc32cUpdate never runs the table path, so nothing else
// would notice it drifting; a record written by such a host must still verify
// on one without the instruction.
TEST(Checksum, PortableMatchesSelectedPath) {
  const auto buf = RandomBytes(4099 + 8, 0xC0FFEE);
  for (size_t align = 0; align < 8; ++align) {
    for (size_t n = 0; n <= 4099; n += (n < 64 ? 1 : 61)) {
      ASSERT_EQ(Crc32cUpdatePortable(buf.data() + align, n), Crc32cUpdate(buf.data() + align, n))
          << "align=" << align << " n=" << n;
    }
  }
}

// From 12 KiB up the hardware path runs three streams and merges them.  It must
// still equal one stream: on both sides of the split, at every alignment, for
// tails that are not a multiple of 8, and starting mid-object (after the key),
// which is how an object checksum always reaches it.
TEST(Checksum, ThreeStreamPathMatchesOneStream) {
  const auto buf = RandomBytes((2ULL << 20) + 64, 0xBEEF);
  const std::string key = "prefix/block/0001";
  const uint32_t after_key = Crc32cUpdatePortable(key.data(), key.size());
  for (size_t n : {size_t{12287}, size_t{12288}, size_t{12289}, size_t{12295}, size_t{24583},
                   size_t{65541}, size_t{(1 << 20) + 3}, size_t{2 << 20}, size_t{(2 << 20) + 13}}) {
    for (size_t align = 0; align < 8; ++align) {
      for (uint32_t start : {kCrc32cInit, after_key}) {
        ASSERT_EQ(Crc32cUpdate(buf.data() + align, n, start),
                  Crc32cUpdatePortable(buf.data() + align, n, start))
            << "n=" << n << " align=" << align << " start=" << start;
      }
    }
  }
}

// One checksum on every medium: an object's DRAM checksum is its SSD record CRC.
TEST(Checksum, MatchesSsdRecordCrc) {
  const auto value = RandomBytes(10007, 7);
  for (const std::string key : {"", "k", "prefix/block/0001"}) {
    EXPECT_EQ(ObjectChecksum(key, value.data(), value.size()),
              segment::ComputeRecordCrc32(key, value.data(), value.size()));
  }
}

// A DRAM value spans pages; feeding them in object order must equal one pass.
TEST(Checksum, PiecesEqualWhole) {
  const std::string key = "model/layer/17";
  const auto value = RandomBytes(3 * 4096 + 123, 11);
  const uint32_t whole = ObjectChecksum(key, value.data(), value.size());

  std::mt19937 rng(3);
  for (int trial = 0; trial < 50; ++trial) {
    ObjectChecksumBuilder builder(key);
    for (size_t off = 0; off < value.size();) {
      const size_t take = std::min<size_t>(1 + rng() % 5000, value.size() - off);
      builder.Update(value.data() + off, take);
      off += take;
    }
    ASSERT_EQ(builder.Finish(), whole);
  }
}

TEST(Checksum, CombineEqualsConcatenation) {
  const auto buf = RandomBytes(9000, 5);
  std::mt19937 rng(9);
  for (int trial = 0; trial < 200; ++trial) {
    const size_t len_a = rng() % buf.size();
    const size_t len_b = rng() % (buf.size() - len_a + 1);
    ASSERT_EQ(Crc32cCombine(Finished(buf, 0, len_a), Finished(buf, len_a, len_b), len_b),
              Finished(buf, 0, len_a + len_b))
        << "len_a=" << len_a << " len_b=" << len_b;
  }
  // An empty B leaves A unchanged.
  EXPECT_EQ(Crc32cCombine(0xDEADBEEFu, Finished(buf, 0, 0), 0), 0xDEADBEEFu);
}

// Per-page checksums merged in order give the whole object's checksum: the
// shape a parallel (or GPU) checksum of a paged value takes.
TEST(Checksum, CombinePagesWithKeyPrefix) {
  const std::string key = "kv/seq/42";
  const size_t page = 4096;
  const auto value = RandomBytes(5 * page + 77, 13);

  uint32_t merged = ~Crc32cUpdate(key.data(), key.size());
  for (size_t off = 0; off < value.size(); off += page) {
    const size_t len = std::min(page, value.size() - off);
    merged = Crc32cCombine(merged, Finished(value, off, len), len);
  }
  EXPECT_EQ(merged, ObjectChecksum(key, value.data(), value.size()));
}

// The combine length is 64-bit; one past 4 GiB must not wrap.  Streams
// A || Z through the CRC, Z being 4 GiB + 1 MiB of zeros fed from one 1 MiB
// buffer, and compares with combining A and Z's checksum built by doubling.
TEST(Checksum, CombineBeyondFourGiB) {
  const std::vector<uint8_t> zeros(1 << 20, 0);
  const uint64_t total = (uint64_t{1} << 32) + zeros.size();
  const auto a = RandomBytes(100, 17);

  uint32_t streamed = Crc32cUpdate(a.data(), a.size());
  for (uint64_t done = 0; done < total; done += zeros.size()) {
    streamed = Crc32cUpdate(zeros.data(), zeros.size(), streamed);
  }

  const uint32_t mib = Finished(zeros, 0, zeros.size());
  uint32_t z = mib;
  uint64_t z_len = zeros.size();
  while (z_len < (uint64_t{1} << 32)) {
    z = Crc32cCombine(z, z, z_len);
    z_len *= 2;
  }
  z = Crc32cCombine(z, mib, zeros.size());
  z_len += zeros.size();
  ASSERT_EQ(z_len, total);

  EXPECT_EQ(Crc32cCombine(Finished(a, 0, a.size()), z, z_len), ~streamed);
}

// The fault the integrity checks exist for: any single flipped bit is caught.
TEST(Checksum, EverySingleBitFlipIsDetected) {
  const std::string key = "victim";
  auto value = RandomBytes(4096, 23);
  const uint32_t good = ObjectChecksum(key, value.data(), value.size());
  for (size_t bit = 0; bit < value.size() * 8; ++bit) {
    value[bit / 8] ^= static_cast<uint8_t>(1u << (bit % 8));
    ASSERT_NE(ObjectChecksum(key, value.data(), value.size()), good) << "bit " << bit;
    value[bit / 8] ^= static_cast<uint8_t>(1u << (bit % 8));
  }
}

}  // namespace
}  // namespace mori::umbp
