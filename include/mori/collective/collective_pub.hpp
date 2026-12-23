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

#include <hip/hip_runtime.h>

#include "mori/application/utils/check.hpp"
#include "mori/shmem/shmem_api.hpp"

namespace mori {
namespace collective {

// Complete inline definition of ShmemDeleter in header
struct ShmemDeleter {
  // The session that allocated the memory; see ShmemSessionId().
  uint64_t session = mori::shmem::ShmemSessionId();
  bool Live() const { return mori::shmem::ShmemSessionLive(session); }
  void operator()(void* ptr) const {
    if (ptr && Live()) {
      mori::shmem::ShmemFree(ptr);
    }
  }
};

// Zeroes symmetric memory from the host; a VMM heap is not host-accessible.
inline void ZeroDevice(void* ptr, size_t bytes) {
  HIP_RUNTIME_CHECK(hipMemset(ptr, 0, bytes));
  HIP_RUNTIME_CHECK(hipDeviceSynchronize());
}

}  // namespace collective
}  // namespace mori
