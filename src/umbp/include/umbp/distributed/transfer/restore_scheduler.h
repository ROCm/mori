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

#include <cstddef>
#include <functional>
#include <vector>

namespace mori::umbp {
struct TransferPlan;
struct DeviceGatherRange;

// Split a restore across peer GPUs, all writing to one destination GPU.
// Completes synchronously. On failure, all submitted chunks are drained before
// returning false, allowing the caller to safely overwrite via its direct path.
// A scheduler that cannot start (for example, two GPUs without peer access) is
// reported the same way, not thrown: this and every later call in the process
// return false.
bool TryStripedRestore(const std::vector<TransferPlan>& plans,
                       const std::function<void*(const void*, size_t, int)>& host_device_address,
                       size_t chunk_bytes);

// Same scheduler, but preserve logical ranges until the paged gather kernel.
bool TryStripedRestore(const std::vector<size_t>& object_page_offsets, size_t page_size,
                       const std::vector<const void*>& pages,
                       const std::vector<DeviceGatherRange>& ranges, int destination,
                       const std::function<void*(const void*, size_t, int)>& host_device_address,
                       size_t chunk_bytes);
}  // namespace mori::umbp
