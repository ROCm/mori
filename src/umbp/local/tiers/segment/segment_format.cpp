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
#include "umbp/local/tiers/segment/segment_format.h"

#include <string>

#include "umbp/common/checksum.h"

namespace mori::umbp::segment {

// The record CRC is the object checksum every medium uses; these keep the
// segment code's names for it.
uint32_t CrcUpdate(const void* data, size_t size, uint32_t crc) {
  return Crc32cUpdate(data, size, crc);
}

uint32_t ComputeRecordCrc32(const std::string& key, const void* value, size_t value_size) {
  return ObjectChecksum(key, value, value_size);
}

std::string BuildFileName(uint64_t segment_id) {
  return "segment_" + std::to_string(segment_id) + ".log";
}

}  // namespace mori::umbp::segment
