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
// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
#include "umbp/common/device_copy.h"

#include <atomic>
#include <cstdint>

#include "mori/utils/mori_log.hpp"

namespace mori::umbp {

namespace {

// ROCm 10.1's HIP can crash when several threads make their first HIP call at
// once, as the SSD tiers' per-drive workers do, so it is initialized on one.
void EnsureHipInitialized() {
  static const bool initialized = [] {
    (void)hipInit(0);
    (void)hipGetLastError();
    return true;
  }();
  (void)initialized;
}

// NoteHostRegion's table: a slot is live while its end is nonzero.  Readers
// only load; a region is noted before its memory is used and forgotten before
// it is freed, so a racing reader at worst asks HIP.
constexpr size_t kHostRegions = 64;
struct HostRegion {
  std::atomic<uintptr_t> base{0};
  std::atomic<uintptr_t> end{0};
};
HostRegion g_host_regions[kHostRegions];

bool InNotedHostRegion(const void* ptr) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
  for (const auto& region : g_host_regions) {
    const uintptr_t end = region.end.load(std::memory_order_acquire);
    if (end == 0) continue;
    if (address >= region.base.load(std::memory_order_relaxed) && address < end) return true;
  }
  return false;
}

}  // namespace

void NoteHostRegion(const void* base, size_t bytes) {
  if (base == nullptr || bytes == 0) return;
  const uintptr_t start = reinterpret_cast<uintptr_t>(base);
  for (auto& region : g_host_regions) {
    uintptr_t expected = 0;
    if (region.base.compare_exchange_strong(expected, start, std::memory_order_relaxed)) {
      region.end.store(start + bytes, std::memory_order_release);
      return;
    }
  }
}

void ForgetHostRegion(const void* base) {
  const uintptr_t start = reinterpret_cast<uintptr_t>(base);
  for (auto& region : g_host_regions) {
    if (region.base.load(std::memory_order_relaxed) != start ||
        region.end.load(std::memory_order_relaxed) == 0) {
      continue;
    }
    region.end.store(0, std::memory_order_release);
    region.base.store(0, std::memory_order_release);
    return;
  }
}

PointerLocation DetectPointerLocation(const void* ptr) {
  if (ptr == nullptr) return {};
  if (InNotedHostRegion(ptr)) return {};
  EnsureHipInitialized();

  hipPointerAttribute_t attributes{};
  const hipError_t status = hipPointerGetAttributes(&attributes, ptr);
  if (status == hipSuccess) {
    if (attributes.type == hipMemoryTypeDevice && attributes.device >= 0) {
      return {true, attributes.device};
    }
    return {};
  }

  // An attribute miss is normal for malloc/mmap memory. Clear HIP's
  // thread-local error so it cannot affect a later runtime call.
  (void)hipGetLastError();
  return {};
}

ScopedHipDevice::ScopedHipDevice(int device_id) {
  if (device_id < 0) return;
  EnsureHipInitialized();
  if (hipGetDevice(&previous_device_) != hipSuccess) {
    (void)hipGetLastError();
    return;
  }
  if (previous_device_ != device_id) {
    if (hipSetDevice(device_id) != hipSuccess) {
      (void)hipGetLastError();
      return;
    }
    changed_ = true;
  }
  valid_ = true;
}

ScopedHipDevice::~ScopedHipDevice() {
  if (!changed_) return;
  if (hipSetDevice(previous_device_) != hipSuccess) (void)hipGetLastError();
}

bool DeviceCopy(void* dst, const void* src, size_t size, hipMemcpyKind kind, int device_id) {
  EnsureHipInitialized();
  const hipError_t status = hipMemcpy(dst, src, size, kind);
  if (status != hipSuccess) {
    MORI_UMBP_ERROR("[UMBP] hipMemcpy failed on device {}: {}", device_id,
                    hipGetErrorString(status));
    return false;
  }
  return true;
}

}  // namespace mori::umbp
