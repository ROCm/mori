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

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mori::umbp {

// One contiguous piece of an object's value, in device memory.
struct DeviceChecksumPiece {
  const void* data = nullptr;
  uint64_t bytes = 0;
};

// ObjectChecksum (umbp/common/checksum.h) of objects whose values sit in GPU
// memory on `device`, each value given as its pieces in object order: the same
// number the host computes over the same bytes, so an HBM object's checksum is
// comparable with its DRAM or SSD copy's.
//
// Each value is copied to pinned host memory in 8 MiB pieces and checksummed
// on the CPU.  No kernel, so no compute units are taken from whatever else runs
// on the GPU.  The copies go through the DMA engines on a non-blocking stream
// of this module's own, ordered after what was already queued on the default
// stream (where UMBP's copies run, so the bytes they wrote have landed) and
// before nothing: later work on any stream does not wait for a checksum.
//
// Thread-safe, from any thread: each call takes a stream and an 8 MiB pinned
// buffer from a per-device pool, which grows to the most calls ever running at
// once.  False, with `out` untouched, if a copy fails: the caller then has no
// checksum for these objects.
bool DeviceObjectChecksums(int device, const std::vector<const std::string*>& keys,
                           const std::vector<std::vector<DeviceChecksumPiece>>& values,
                           std::vector<uint32_t>* out);

// The finished CRC-32C of `bytes` bytes of GPU memory on `device`, staged the
// same way: one piece of a caller's buffer, for Crc32cCombine.  Empty if a
// copy fails.
std::optional<uint32_t> DeviceCrc32c(int device, const void* data, uint64_t bytes);

}  // namespace mori::umbp
