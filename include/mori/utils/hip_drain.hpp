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
