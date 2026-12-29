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

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>

namespace mori::io::fabric::pd {

using Word = uint64_t;
enum class Path : Word { None, Kernel, Memcpy, Sdma };
enum class Result : Word { Pending, Success, Failed, Rejected, Partial, Unknown, Empty };

inline Word Now() noexcept {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

struct Entry {
  Word uid, src, dst, segments, bytes;
  std::atomic<Word> beginNs{0};
  Word submittedNs;
  std::atomic<Word> returnedNs{0};
  Word finishedNs;
  Path path;
  std::atomic<Word> result{0};
};

constexpr Word kPublishing = ~Word{0};
constexpr Word kFormat = 2;
constexpr Word kCapacity = 65536;
struct File {
  std::atomic<Word> version{0};
  Word capacity = kCapacity;
  std::array<char, 32> run{};
  std::atomic<Word> attempts{0}, skippedSessions{0}, invalid{0};
  Word before = Now();
  Word unixNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::system_clock::now().time_since_epoch())
                    .count();
  Word after = Now();
  Entry entries[kCapacity]{};
};

static_assert(std::atomic<Word>::is_always_lock_free);
static_assert(sizeof(Entry) == 11 * sizeof(Word));
static_assert(sizeof(File) == (12 + kCapacity * 11) * sizeof(Word));

inline bool ValidRun(const std::string& name) {
  return !name.empty() && name != "other" && name.size() <= 32 &&
         name.find_first_not_of(
             "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") ==
             std::string::npos;
}

}  // namespace mori::io::fabric::pd
