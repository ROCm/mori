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
#include <errno.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "storage_io_driver_impl.h"

namespace mori::umbp {

namespace {

IoStatus ErrnoIoStatus(const std::string& message) {
  return IoStatus::IoError(message + ": " + std::string(strerror(errno)), errno);
}

class PosixStorageIoDriver final : public StorageIoDriver {
 public:
  IoStatus WriteAt(int fd, const void* data, size_t size, uint64_t offset) override {
    size_t written = 0;
    const char* ptr = static_cast<const char*>(data);
    while (written < size) {
      ssize_t n = pwrite(fd, ptr + written, size - written, static_cast<off_t>(offset + written));
      if (n < 0) return ErrnoIoStatus("pwrite failed");
      if (n == 0) return IoStatus::ShortWrite("pwrite returned 0");
      written += static_cast<size_t>(n);
    }
    return IoStatus::Ok();
  }

  IoStatus ReadAt(int fd, void* data, size_t size, uint64_t offset) override {
    size_t total = 0;
    char* ptr = static_cast<char*>(data);
    while (total < size) {
      ssize_t n = pread(fd, ptr + total, size - total, static_cast<off_t>(offset + total));
      if (n < 0) return ErrnoIoStatus("pread failed");
      if (n == 0) return IoStatus::ShortRead("pread returned EOF");
      total += static_cast<size_t>(n);
    }
    return IoStatus::Ok();
  }

  // A value with a tail is one preadv, so it costs one system call like any other.
  IoStatus ReadBatch(const std::vector<IoReadOp>& ops) override {
    for (const auto& op : ops) {
      IoStatus status =
          op.tail_size > 0 ? ReadWithTail(op) : ReadAt(op.fd, op.data, op.size, op.offset);
      if (!status.ok()) return status;
    }
    return IoStatus::Ok();
  }

  IoStatus Sync(int fd) override {
    if (fdatasync(fd) != 0) return ErrnoIoStatus("fdatasync failed");
    return IoStatus::Ok();
  }

  IoCapabilities Capabilities() const override {
    IoCapabilities caps;
    caps.thread_safe = true;
    return caps;
  }

 private:
  // Fills op.data, then op.tail, with one preadv (more only if it comes back short).
  static IoStatus ReadWithTail(const IoReadOp& op) {
    struct iovec iov[2] = {{op.data, op.size}, {op.tail, op.tail_size}};
    const size_t total = op.size + op.tail_size;
    size_t done = 0;
    while (done < total) {
      ssize_t n = preadv(op.fd, iov, 2, static_cast<off_t>(op.offset + done));
      if (n < 0) return ErrnoIoStatus("preadv failed");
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
};

}  // namespace

std::unique_ptr<StorageIoDriver> CreatePosixStorageIoDriver() {
  return std::make_unique<PosixStorageIoDriver>();
}

}  // namespace mori::umbp
