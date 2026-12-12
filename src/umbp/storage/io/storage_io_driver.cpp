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
#include "umbp/storage/io/storage_io_driver.h"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <memory>
#include <unordered_set>

#include "storage_io_driver_impl.h"

namespace mori::umbp {

IoStatus StorageIoDriver::WriteBatch(const std::vector<IoWriteOp>& ops) {
  for (const auto& op : ops) {
    IoStatus status = WriteAt(op.fd, op.data, op.size, op.offset);
    if (!status.ok()) return status;
  }
  return IoStatus::Ok();
}

IoStatus StorageIoDriver::ReadBatch(const std::vector<IoReadOp>& ops) {
  for (const auto& op : ops) {
    IoStatus status = ReadAt(op.fd, op.data, op.size, op.offset);
    if (!status.ok()) return status;
  }
  return IoStatus::Ok();
}

void StorageIoDriver::ReadvEach(const std::vector<IoReadvOp>& ops, size_t /*max_inflight*/,
                                std::vector<bool>* ok) {
  ok->assign(ops.size(), false);
  for (size_t i = 0; i < ops.size(); ++i) {
    std::vector<iovec> iov = ops[i].iov;
    uint64_t offset = ops[i].offset;
    size_t first = 0;
    bool good = !iov.empty();
    while (good && first < iov.size()) {
      const int count = static_cast<int>(std::min<size_t>(iov.size() - first, IOV_MAX));
      const ssize_t n = ::preadv(ops[i].fd, &iov[first], count, static_cast<off_t>(offset));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        good = false;
        break;
      }
      offset += static_cast<uint64_t>(n);
      for (size_t left = static_cast<size_t>(n); left > 0;) {
        if (left >= iov[first].iov_len) {
          left -= iov[first].iov_len;
          ++first;
        } else {
          iov[first].iov_base = static_cast<char*>(iov[first].iov_base) + left;
          iov[first].iov_len -= left;
          left = 0;
        }
      }
    }
    (*ok)[i] = good;
  }
}

IoStatus StorageIoDriver::SyncMany(const std::vector<int>& fds) {
  std::unordered_set<int> unique_fds(fds.begin(), fds.end());
  for (int fd : unique_fds) {
    IoStatus status = Sync(fd);
    if (!status.ok()) return status;
  }
  return IoStatus::Ok();
}

std::unique_ptr<StorageIoDriver> CreateStorageIoDriver(UMBPIoBackend backend,
                                                       uint32_t queue_depth) {
  if (backend == UMBPIoBackend::IoUring) {
    auto driver = CreateIoUringStorageIoDriver(queue_depth);
    if (driver && driver->Capabilities().native_async) return driver;
  }
  return CreatePosixStorageIoDriver();
}

}  // namespace mori::umbp
