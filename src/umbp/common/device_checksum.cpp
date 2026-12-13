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
#include "umbp/common/device_checksum.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <unordered_map>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/checksum.h"

namespace mori::umbp {
namespace {

constexpr size_t kStagingBytes = 8ULL << 20;

// Per thread and device, created on first use and never freed: releasing HIP
// resources from a static destructor races with runtime teardown (as in
// device_gather.hip), and the threads that call in are a bounded pool.
struct Scratch {
  hipStream_t stream = nullptr;
  uint8_t* staging = nullptr;  // pinned, kStagingBytes
};

Scratch* ScratchFor(int device) {
  thread_local auto* by_device = new std::unordered_map<int, Scratch>();
  Scratch& s = (*by_device)[device];
  if (s.stream == nullptr && hipStreamCreateWithFlags(&s.stream, hipStreamNonBlocking) != hipSuccess) {
    s.stream = nullptr;
    return nullptr;
  }
  if (s.staging == nullptr &&
      hipHostMalloc(reinterpret_cast<void**>(&s.staging), kStagingBytes, hipHostMallocDefault) !=
          hipSuccess) {
    s.staging = nullptr;
    return nullptr;
  }
  return &s;
}

class ScopedDevice {
 public:
  explicit ScopedDevice(int device) : device_(device) {
    ok_ = hipGetDevice(&previous_) == hipSuccess &&
          (previous_ == device || hipSetDevice(device) == hipSuccess);
  }
  ~ScopedDevice() {
    if (ok_ && previous_ != device_) (void)hipSetDevice(previous_);
  }
  bool ok() const { return ok_; }

 private:
  int device_;
  int previous_ = -1;
  bool ok_ = false;
};

}  // namespace

bool DeviceObjectChecksums(int device, const std::vector<const std::string*>& keys,
                           const std::vector<std::vector<DeviceChecksumPiece>>& values,
                           std::vector<uint32_t>* out) {
  if (out == nullptr || keys.size() != values.size()) return false;
  ScopedDevice scope(device);
  Scratch* s = scope.ok() ? ScratchFor(device) : nullptr;
  if (s == nullptr) {
    (void)hipGetLastError();
    MORI_UMBP_WARN("[DeviceChecksum] no staging on device {}: {} objects not checksummed", device,
                   values.size());
    return false;
  }
  std::vector<uint32_t> sums(values.size());
  for (size_t o = 0; o < values.size(); ++o) {
    ObjectChecksumBuilder builder(*keys[o]);
    for (const auto& piece : values[o]) {
      for (uint64_t off = 0; off < piece.bytes; off += kStagingBytes) {
        const size_t bytes =
            static_cast<size_t>(std::min<uint64_t>(kStagingBytes, piece.bytes - off));
        if (hipMemcpyAsync(s->staging, static_cast<const uint8_t*>(piece.data) + off, bytes,
                           hipMemcpyDeviceToHost, s->stream) != hipSuccess ||
            hipStreamSynchronize(s->stream) != hipSuccess) {
          (void)hipGetLastError();
          MORI_UMBP_WARN("[DeviceChecksum] copy from device {} failed: {} objects not checksummed",
                         device, values.size());
          return false;
        }
        builder.Update(s->staging, bytes);
      }
    }
    sums[o] = builder.Finish();
  }
  *out = std::move(sums);
  return true;
}

}  // namespace mori::umbp
