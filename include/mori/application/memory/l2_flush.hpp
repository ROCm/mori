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
// uncached memory is released.
//
// On gfx942/gfx950 an uncached allocation is EXT_COHERENT in KFD, which maps it MTYPE CC
// (L2-cached) on its own GPU. Neither the driver nor the runtime cleans the L2 when VRAM is
// freed, so a stale line can later be written back over whatever reuses the pages. Loading
// a code object makes ROCr write back and invalidate the whole L2, so that is what this does:
// about 0.13 ms, and the code object (2 MB of VRAM) stays loaded; past 8 of them each call
// also unloads the oldest (about 1.5 ms).
//
// Not covered: partition modes where several GPUs share a memory partition, since a sibling
// partition that imports the memory caches it too, and its import reads back as pinned.

// Call between hipMemUnmap and hipMemRelease: the unmap has waited for every device with
// access, and the pages stay allocated until the release. A handle that is not uncached,
// not on a gfx942/gfx950 device, or a disabled variable makes it a no-op. Returns true if
// it flushed.
bool FlushL2BeforeRelease(hipMemGenericAllocationHandle_t handle);

// Same for several handles; each owner device is flushed at most once.
bool FlushL2BeforeRelease(const std::vector<hipMemGenericAllocationHandle_t>& handles);

// For uncached memory that is not VMM (hipDeviceMallocUncached) owned by `device`, before it
// is freed: waits for the device, then flushes it the same way.
bool FlushL2BeforeFree(int device);

// Unconditional: waits for `device`, then writes back and invalidates its whole L2 as above,
// whatever MORI_FLUSH_L2_ON_UNCACHED_FREE says. For callers that free uncached memory in their
// normal lifecycle (M2N's detach frees its cco window), where a stale line would otherwise
// be written over the next allocation. A no-op off gfx942/gfx950. Returns true if it flushed.
bool FlushL2Now(int device);

}  // namespace application
}  // namespace mori
