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

#include <sys/uio.h>

#include <array>
#include <cstdint>
#include <memory>

#include "umbp/storage/io/storage_io_driver.h"

namespace mori::umbp {

// A write's buffers in file order: head, data, tail.  An absent one has length 0.
inline std::array<struct iovec, 3> WriteParts(const IoWriteOp& op) {
  return {{{const_cast<void*>(op.head), op.head_size},
           {const_cast<void*>(op.data), op.size},
           {const_cast<void*>(op.tail), op.tail_size}}};
}

std::unique_ptr<StorageIoDriver> CreatePosixStorageIoDriver();
std::unique_ptr<StorageIoDriver> CreateIoUringStorageIoDriver(uint32_t queue_depth);

}  // namespace mori::umbp
