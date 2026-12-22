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

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>

#include "mori/utils/mori_log.hpp"

namespace mori {

// Error paths must not return a settled failure while a GPU may still use the
// caller's buffers. Keep the caller's stack, pins and handles alive until the
// stream positively confirms completion. There is deliberately no timeout or
// cancellation escape: neither proves that a submitted copy stopped.
//
// The wait says that it is still waiting: the first failure is logged at once,
// then again after 10 s, 20 s, 40 s and every minute from there, each time
// with the operation, the device and how long it has waited, and once more
// when the stream drains. A thread that never comes back from here can then
// be told from the log.
inline void WaitForHipStreamDrain(hipStream_t stream, int device, const char* operation) {
  using Clock = std::chrono::steady_clock;
  int previous = -1;
  (void)hipGetDevice(&previous);
  const Clock::time_point started = Clock::now();
  Clock::time_point next_report = started;
  std::chrono::seconds report_every{10};
  uint64_t attempts = 0;
  for (;;) {
    const hipError_t selected = device < 0 ? hipSuccess : hipSetDevice(device);
    const hipError_t drained = selected == hipSuccess ? hipStreamSynchronize(stream) : selected;
    if (drained == hipSuccess) break;
    ++attempts;
    const Clock::time_point now = Clock::now();
    if (now >= next_report) {
      if (attempts == 1) {
        MORI_IO_ERROR("{}: GPU completion unknown on device {} ({}); retaining buffers until drain",
                      operation, device, hipGetErrorString(drained));
      } else {
        MORI_IO_ERROR(
            "{}: still waiting for device {} to drain after {} s and {} attempts ({}); buffers "
            "stay retained and this thread does not return until it does",
            operation, device,
            std::chrono::duration_cast<std::chrono::seconds>(now - started).count(), attempts,
            hipGetErrorString(drained));
      }
      next_report = now + report_every;
      report_every = std::min(report_every * 2, std::chrono::seconds(60));
    }
    (void)hipGetLastError();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  if (attempts != 0) {
    MORI_IO_WARN(
        "{}: device {} drained after {} ms and {} failed attempts", operation, device,
        std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count(),
        attempts);
  }
  if (previous >= 0 && previous != device) (void)hipSetDevice(previous);
}

}  // namespace mori
