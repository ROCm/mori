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
#include "umbp/storage/io/vectored_io.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstring>
#include <string>

namespace mori::umbp {

namespace {

IoStatus VectoredFull(int fd, iovec* iov, size_t count, uint64_t offset, bool write) {
  size_t first = 0;
  while (true) {
    while (first < count && iov[first].iov_len == 0) ++first;
    if (first == count) return IoStatus::Ok();
    const int n_iov = static_cast<int>(std::min<size_t>(count - first, IOV_MAX));
    const ssize_t n = write ? ::pwritev(fd, iov + first, n_iov, static_cast<off_t>(offset))
                            : ::preadv(fd, iov + first, n_iov, static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) {
      const int err = errno;
      return IoStatus::IoError(
          std::string(write ? "pwritev" : "preadv") + " failed: " + strerror(err), err);
    }
    if (n == 0) {
      return write ? IoStatus::ShortWrite("pwritev returned 0")
                   : IoStatus::ShortRead("preadv returned EOF");
    }
    offset += static_cast<uint64_t>(n);
    for (size_t left = static_cast<size_t>(n); left > 0;) {
      const size_t used = std::min(left, iov[first].iov_len);
      iov[first].iov_base = static_cast<char*>(iov[first].iov_base) + used;
      iov[first].iov_len -= used;
      left -= used;
      if (iov[first].iov_len == 0) ++first;
    }
  }
}

}  // namespace

IoStatus PreadvFull(int fd, iovec* iov, size_t count, uint64_t offset) {
  return VectoredFull(fd, iov, count, offset, /*write=*/false);
}

IoStatus PwritevFull(int fd, iovec* iov, size_t count, uint64_t offset) {
  return VectoredFull(fd, iov, count, offset, /*write=*/true);
}

}  // namespace mori::umbp
