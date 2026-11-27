// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <hip/hip_runtime_api.h>

#include <chrono>
#include <thread>

#include "mori/utils/mori_log.hpp"

namespace mori {

// Error paths must not return a settled failure while a GPU may still use the
// caller's buffers. Keep the caller's stack, pins and handles alive until the
// stream positively confirms completion. There is deliberately no timeout or
// cancellation escape: neither proves that a submitted copy stopped.
inline void WaitForHipStreamDrain(hipStream_t stream, int device, const char* operation) {
  int previous = -1;
  (void)hipGetDevice(&previous);
  bool warned = false;
  for (;;) {
    const hipError_t selected = device < 0 ? hipSuccess : hipSetDevice(device);
    const hipError_t drained = selected == hipSuccess ? hipStreamSynchronize(stream) : selected;
    if (drained == hipSuccess) break;
    if (!warned) {
      MORI_IO_ERROR("{}: GPU completion unknown on device {} ({}); retaining buffers until drain",
                    operation, device, hipGetErrorString(drained));
      warned = true;
    }
    (void)hipGetLastError();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  if (previous >= 0 && previous != device) (void)hipSetDevice(previous);
}

}  // namespace mori
