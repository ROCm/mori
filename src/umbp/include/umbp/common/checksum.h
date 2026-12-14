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
#include <string>

namespace mori::umbp {

// The integrity checksum of a stored object: CRC-32C (Castagnoli) over the key
// bytes followed by the value bytes.  This is the SSD record CRC
// (segment::ComputeRecordCrc32), so an object has one checksum on every medium
// and a move between tiers compares numbers instead of re-deriving them.
// Covering the key as well catches the right bytes stored under the wrong key.
//
// One checksum covers the whole value; a partial read has nothing to check
// itself against.

// Streaming CRC-32C update; hardware-accelerated where SSE4.2 is available (three
// interleaved streams from 12 KiB up, ~39 GB/s per core) and bit-identical on
// the portable fallback.  Not complemented: start from kCrc32cInit and finish a
// digest by inverting the returned value.
inline constexpr uint32_t kCrc32cInit = 0xFFFFFFFFu;
uint32_t Crc32cUpdate(const void* data, size_t size, uint32_t crc = kCrc32cInit);

// The table-driven path alone, so a test can hold the hardware path to it on a
// host that would never select it.
uint32_t Crc32cUpdatePortable(const void* data, size_t size, uint32_t crc = kCrc32cInit);

// Finished CRC-32C of the concatenation A||B, from finished CRC-32C(A),
// CRC-32C(B) and B's length.  O(log len_b) and touches no data, so pieces of
// one value can be checksummed independently (threads, pages, a GPU) and merged.
uint32_t Crc32cCombine(uint32_t crc_a, uint32_t crc_b, uint64_t len_b);

// ObjectChecksum for a value held in pieces (pages): construct with the key,
// Update each piece in object order, Finish.
class ObjectChecksumBuilder {
 public:
  explicit ObjectChecksumBuilder(const std::string& key)
      : state_(Crc32cUpdate(key.data(), key.size())) {}
  void Update(const void* data, size_t size) { state_ = Crc32cUpdate(data, size, state_); }
  uint32_t Finish() const { return ~state_; }

 private:
  uint32_t state_;
};

// The checksum of (key, contiguous value).
inline uint32_t ObjectChecksum(const std::string& key, const void* value, size_t size) {
  ObjectChecksumBuilder builder(key);
  builder.Update(value, size);
  return builder.Finish();
}

}  // namespace mori::umbp
