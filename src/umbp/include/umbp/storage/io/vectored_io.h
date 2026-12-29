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

#include <cstddef>
#include <cstdint>

#include "umbp/storage/io/status.h"

namespace mori::umbp {

// Move every byte of iov[0, count) at `offset` with preadv / pwritev, retrying
// short and interrupted (EINTR) calls and cutting at IOV_MAX entries.  They
// advance `iov` as bytes move, so the array is changed on return.  Empty entries
// are skipped, so an array of only empty entries is Ok without a system call.
// A call that moves nothing gives ShortRead (end of file) or ShortWrite; an OS
// error gives IoError with its os_errno().
IoStatus PreadvFull(int fd, iovec* iov, size_t count, uint64_t offset);
IoStatus PwritevFull(int fd, iovec* iov, size_t count, uint64_t offset);

}  // namespace mori::umbp
