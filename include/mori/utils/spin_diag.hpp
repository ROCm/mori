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

// Spin-wait diagnostics. -DMORI_SPIN_DIAG=1 makes a wait that has not finished after ~2 s print one
// line, and again after ~20 s, then keep waiting. JIT-compiled kernels take it from
// MORI_JIT_EXTRA_FLAGS; the cco bitcode and the prebuilt library need it in their own build flags.
// Device printf goes out over hostcall while the kernel still runs. Off by default: the macros
// compile to nothing.
#ifndef MORI_SPIN_DIAG
#define MORI_SPIN_DIAG 0
#endif

#if MORI_SPIN_DIAG && defined(__HIP_DEVICE_COMPILE__)
#include <hip/hip_runtime.h>
#include <stdint.h>

struct MoriSpinDiag {
  uint64_t t0 = 0;
  int shown = 0;
  // wall_clock64 runs at 100 MHz on gfx9 and gfx12.5.
  __device__ __forceinline__ bool Due() {
    const uint64_t now = wall_clock64();
    if (t0 == 0) {
      t0 = now;
      return false;
    }
    if (shown < 2 && now - t0 > (shown == 0 ? 200000000ull : 2000000000ull)) {
      ++shown;
      return true;
    }
    return false;
  }
};
#define MORI_SPIN_DIAG_DECL(d) MoriSpinDiag d
#define MORI_SPIN_DIAG_TICK(d, fmt, ...)                                               \
  do {                                                                                 \
    if (d.Due())                                                                       \
      printf("[mori-spin] " fmt " blk=%d thr=%d t=%d\n", __VA_ARGS__, (int)blockIdx.x, \
             (int)threadIdx.x, d.shown == 1 ? 2 : 20);                                 \
  } while (0)
#else
#define MORI_SPIN_DIAG_DECL(d) \
  do {                         \
  } while (0)
#define MORI_SPIN_DIAG_TICK(d, fmt, ...) \
  do {                                   \
  } while (0)
#endif
