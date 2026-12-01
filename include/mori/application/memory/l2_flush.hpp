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

#include <vector>

namespace mori {
namespace application {

// MORI_FLUSH_L2_ON_UNCACHED_FREE=1: write back and invalidate the owner GPU's L2 before
// uncached VMM memory is released.
//
// On gfx942/gfx950 an uncached allocation is EXT_COHERENT in KFD, which maps it MTYPE CC
// (L2-cached) on its own GPU. Neither the driver nor the runtime cleans the L2 when VRAM is
// freed, so a stale line can later be written back over whatever reuses the pages. Loading
// a code object makes ROCr write back and invalidate the whole L2, so that is what this does.
//
// Waits for the owner device first: every access to the memory must have finished. A
// handle that is not uncached, not on a gfx942/gfx950 device, or a disabled variable makes
// it a no-op. Returns true if it flushed.
bool FlushL2BeforeRelease(hipMemGenericAllocationHandle_t handle);

// Same for several handles; each owner device is flushed at most once.
bool FlushL2BeforeRelease(const std::vector<hipMemGenericAllocationHandle_t>& handles);

// For uncached memory that is not VMM (hipDeviceMallocUncached), which the caller knows is
// uncached and owned by `device`: flushes that device the same way.
bool FlushL2BeforeFree(int device);

}  // namespace application
}  // namespace mori
