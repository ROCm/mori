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
#include <memory>
#include <mutex>
#include <unordered_map>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/checksum.h"

namespace mori::umbp {
namespace {

constexpr size_t kStagingBytes = 8ULL << 20;

// A stream, a pinned staging buffer and an ordering event on one device.
struct Scratch {
  hipStream_t stream = nullptr;
  uint8_t* staging = nullptr;  // pinned, kStagingBytes
  hipEvent_t after_default = nullptr;  // see WithScratch
};

// Per device, a free list shared by every thread: callers include short-lived
// worker threads (ParallelFor), which a per-thread buffer would leak one each.
// It grows to the most checksums ever run at once on a device and never
// shrinks, and is never freed: releasing HIP resources from a static
// destructor races with runtime teardown (as in device_gather.hip).
std::mutex& PoolMutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}
std::unordered_map<int, std::vector<Scratch*>>& FreeScratch() {
  static auto* free = new std::unordered_map<int, std::vector<Scratch*>>();
  return *free;
}

// Held for one checksum call; the device must be current.
class ScratchLease {
 public:
  explicit ScratchLease(int device) : device_(device) {
    {
      std::lock_guard<std::mutex> lock(PoolMutex());
      auto& free = FreeScratch()[device];
      if (!free.empty()) {
        scratch_ = free.back();
        free.pop_back();
        return;
      }
    }
    auto fresh = std::make_unique<Scratch>();
    if (hipStreamCreateWithFlags(&fresh->stream, hipStreamNonBlocking) != hipSuccess) return;
    if (hipHostMalloc(reinterpret_cast<void**>(&fresh->staging), kStagingBytes,
                      hipHostMallocDefault) != hipSuccess) {
      (void)hipStreamDestroy(fresh->stream);
      return;
    }
    if (hipEventCreateWithFlags(&fresh->after_default, hipEventDisableTiming) != hipSuccess) {
      (void)hipHostFree(fresh->staging);
      (void)hipStreamDestroy(fresh->stream);
      return;
    }
    scratch_ = fresh.release();
  }
  ~ScratchLease() {
    if (scratch_ == nullptr) return;
    std::lock_guard<std::mutex> lock(PoolMutex());
    FreeScratch()[device_].push_back(scratch_);
  }
  ScratchLease(const ScratchLease&) = delete;
  ScratchLease& operator=(const ScratchLease&) = delete;
  Scratch* get() const { return scratch_; }

 private:
  int device_;
  Scratch* scratch_ = nullptr;
};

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

// Feed `bytes` of device memory at `data` into the CRC register `*crc`, through
// the staging buffer.
bool StageCrc(Scratch& s, const void* data, uint64_t bytes, uint32_t* crc) {
  for (uint64_t off = 0; off < bytes; off += kStagingBytes) {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(kStagingBytes, bytes - off));
    if (hipMemcpyAsync(s.staging, static_cast<const uint8_t*>(data) + off, chunk,
                       hipMemcpyDeviceToHost, s.stream) != hipSuccess ||
        hipStreamSynchronize(s.stream) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    *crc = Crc32cUpdate(s.staging, chunk, *crc);
  }
  return true;
}

// Run `fn(scratch)` with `device` current and a staging lease held.  False,
// logged, if either cannot be had or `fn` fails.
template <class Fn>
bool WithScratch(int device, const char* what, Fn&& fn) {
  ScopedDevice scope(device);
  if (!scope.ok()) {
    (void)hipGetLastError();
    MORI_UMBP_WARN("[DeviceChecksum] cannot select device {}: {} not checksummed", device, what);
    return false;
  }
  ScratchLease lease(device);
  if (lease.get() == nullptr) {
    (void)hipGetLastError();
    MORI_UMBP_WARN("[DeviceChecksum] no staging on device {}: {} not checksummed", device, what);
    return false;
  }
  // Order the staging copies behind what is already queued on the default
  // stream, where UMBP's own copies run: a hipMemcpy that wrote these bytes
  // may have returned before landing (device to device, or from pageable host
  // memory).  A device-side wait on this stream only; later work on the
  // default stream does not wait for the checksum.
  Scratch& s = *lease.get();
  if (hipEventRecord(s.after_default, nullptr) != hipSuccess ||
      hipStreamWaitEvent(s.stream, s.after_default, 0) != hipSuccess) {
    (void)hipGetLastError();
    MORI_UMBP_WARN("[DeviceChecksum] cannot order after device {}'s default stream: {} not "
                   "checksummed",
                   device, what);
    return false;
  }
  if (!fn(s)) {
    MORI_UMBP_WARN("[DeviceChecksum] copy from device {} failed: {} not checksummed", device, what);
    return false;
  }
  return true;
}

}  // namespace

bool DeviceObjectChecksums(int device, const std::vector<const std::string*>& keys,
                           const std::vector<std::vector<DeviceChecksumPiece>>& values,
                           std::vector<uint32_t>* out) {
  if (out == nullptr || keys.size() != values.size()) return false;
  std::vector<uint32_t> sums(values.size());
  const bool ok = WithScratch(device, "objects", [&](Scratch& s) {
    for (size_t o = 0; o < values.size(); ++o) {
      uint32_t crc = Crc32cUpdate(keys[o]->data(), keys[o]->size());
      for (const auto& piece : values[o]) {
        if (!StageCrc(s, piece.data, piece.bytes, &crc)) return false;
      }
      sums[o] = ~crc;
    }
    return true;
  });
  if (ok) *out = std::move(sums);
  return ok;
}

std::optional<uint32_t> DeviceCrc32c(int device, const void* data, uint64_t bytes) {
  uint32_t crc = kCrc32cInit;
  if (!WithScratch(device, "a buffer",
                   [&](Scratch& s) { return StageCrc(s, data, bytes, &crc); })) {
    return std::nullopt;
  }
  return ~crc;
}

}  // namespace mori::umbp
