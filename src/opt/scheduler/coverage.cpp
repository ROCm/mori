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
#include "mori/opt/scheduler/coverage.hpp"

#include <algorithm>
#include <string>
#include <tuple>

namespace mori::opt {

namespace {

std::string Bytes(uint64_t begin, uint64_t end) {
  return "bytes [" + std::to_string(begin) + ", " + std::to_string(end) + ")";
}

}  // namespace

Status CheckExactCover(std::vector<ByteRun>* runs, const std::vector<uint64_t>& bufferBytes) {
  for (const ByteRun& r : *runs) {
    const std::string who = "region " + std::to_string(r.region);
    if (r.buffer >= bufferBytes.size()) {
      return Status::Invalid(who + " writes destination " + std::to_string(r.buffer) +
                             ", and there are " + std::to_string(bufferBytes.size()));
    }
    if (r.begin >= r.end) return Status::Invalid(who + " writes an empty byte range");
    if (r.end > bufferBytes[r.buffer]) {
      return Status::Invalid(who + " writes " + Bytes(r.begin, r.end) + " of destination " +
                             std::to_string(r.buffer) + ", which has " +
                             std::to_string(bufferBytes[r.buffer]) + " bytes");
    }
  }
  std::sort(runs->begin(), runs->end(), [](const ByteRun& a, const ByteRun& b) {
    return std::tie(a.buffer, a.begin, a.end, a.region) <
           std::tie(b.buffer, b.begin, b.end, b.region);
  });
  size_t i = 0;
  for (uint32_t b = 0; b < bufferBytes.size(); ++b) {
    const std::string where = "destination " + std::to_string(b) + ": ";
    uint64_t next = 0;
    uint64_t last = 0;  // the region that wrote byte next - 1
    for (; i < runs->size() && (*runs)[i].buffer == b; ++i) {
      const ByteRun& r = (*runs)[i];
      if (r.begin < next) {
        return Status::Invalid(where + Bytes(r.begin, std::min(next, r.end)) +
                               " are written twice, by regions " + std::to_string(last) + " and " +
                               std::to_string(r.region));
      }
      if (r.begin > next) {
        return Status::Invalid(where + Bytes(next, r.begin) + " are written by no region");
      }
      next = r.end;
      last = r.region;
    }
    if (next != bufferBytes[b]) {
      return Status::Invalid(where + Bytes(next, bufferBytes[b]) + " are written by no region");
    }
  }
  return Status::Ok();
}

}  // namespace mori::opt
