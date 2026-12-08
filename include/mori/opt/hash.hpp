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

// 64-bit FNV-1a over bytes and integers. What participants compare (tags, digests,
// fingerprints) must come out the same on every host and build, so integers hash as
// their eight little-endian bytes, never as raw structs with padding.
#pragma once

#include <cstdint>
#include <string_view>

namespace mori::opt {

class Hasher {
 public:
  // `domain` names the encoding and its version, so two encodings never collide.
  explicit Hasher(std::string_view domain) { Add(domain); }

  Hasher& Add(std::string_view bytes) {
    for (unsigned char c : bytes) {
      h_ ^= c;
      h_ *= kPrime;
    }
    return *this;
  }
  Hasher& Add(uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h_ ^= (v >> (8 * i)) & 0xFF;
      h_ *= kPrime;
    }
    return *this;
  }

  uint64_t value() const { return h_; }

 private:
  static constexpr uint64_t kPrime = 0x100000001B3ull;
  uint64_t h_ = 0xCBF29CE484222325ull;
};

}  // namespace mori::opt
