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

#include <errno.h>
#include <string.h>
#include <sys/uio.h>

#include <algorithm>
#include <memory>
#include <string>
#include <unordered_set>

#include "storage_io_driver_impl.h"

namespace mori::umbp {

namespace {

// Fills op.data, then op.tail, with one preadv (more only if it comes back short).
IoStatus ReadWithTail(const IoReadOp& op) {
  struct iovec iov[2] = {{op.data, op.size}, {op.tail, op.tail_size}};
  const size_t total = op.size + op.tail_size;
  size_t done = 0;
  while (done < total) {
    ssize_t n = preadv(op.fd, iov, 2, static_cast<off_t>(op.offset + done));
    if (n < 0) {
      return IoStatus::IoError(std::string("preadv failed: ") + strerror(errno), errno);
    }
    if (n == 0) return IoStatus::ShortRead("preadv returned EOF");
    done += static_cast<size_t>(n);
    size_t left = static_cast<size_t>(n);
    for (auto& v : iov) {
      const size_t used = std::min(left, v.iov_len);
      v.iov_base = static_cast<char*>(v.iov_base) + used;
      v.iov_len -= used;
      left -= used;
    }
  }
  return IoStatus::Ok();
}

}  // namespace

IoStatus StorageIoDriver::WriteBatch(const std::vector<IoWriteOp>& ops) {
  for (const auto& op : ops) {
    IoStatus status = WriteAt(op.fd, op.data, op.size, op.offset);
    if (!status.ok()) return status;
  }
  return IoStatus::Ok();
}

IoStatus StorageIoDriver::ReadBatch(const std::vector<IoReadOp>& ops) {
  for (const auto& op : ops) {
    IoStatus status =
        op.tail_size > 0 ? ReadWithTail(op) : ReadAt(op.fd, op.data, op.size, op.offset);
    if (!status.ok()) return status;
  }
  return IoStatus::Ok();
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
