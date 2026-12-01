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

#include <map>
#include <mutex>
#include <utility>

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

}  // namespace

PointerLocation DetectPointerLocation(const void* ptr) {
  if (ptr == nullptr) return {};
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

bool PeerAccessReady(int kernel_device, int other) {
  if (kernel_device < 0 || other < 0) return false;
  if (kernel_device == other) return true;
  static auto* mutex = new std::mutex();
  static auto* ready = new std::map<std::pair<int, int>, bool>();
  std::lock_guard<std::mutex> lock(*mutex);
  const auto key = std::make_pair(kernel_device, other);
  auto found = ready->find(key);
  if (found != ready->end()) return found->second;
  bool ok = false;
  ScopedHipDevice device(kernel_device);
  if (device.IsValid()) {
    int can = 0;
    if (hipDeviceCanAccessPeer(&can, kernel_device, other) == hipSuccess && can != 0) {
      const hipError_t status = hipDeviceEnablePeerAccess(other, 0);
      ok = status == hipSuccess || status == hipErrorPeerAccessAlreadyEnabled;
    }
  }
  (void)hipGetLastError();
  MORI_UMBP_INFO("[DeviceCopy] peer access {} -> {}: {}", kernel_device, other,
                 ok ? "enabled" : "unavailable");
  (*ready)[key] = ok;
  return ok;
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
