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

#include <errno.h>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <system_error>

#include "umbp/storage/io/storage_io_driver.h"

namespace mori {

// The owning sparse file reader serializes Read calls on this context.
class LinuxAioPageReader {
 public:
  // The caller must retain the destination if the kernel cannot confirm
  // cancellation of accepted I/O. The context rejects subsequent requests.
  class PendingIo : public std::system_error {
   public:
    using std::system_error::system_error;
  };
  LinuxAioPageReader() {
    if (syscall(SYS_io_setup, kDepth, &context_) < 0)
      throw std::system_error(errno, std::generic_category(), "io_setup");
  }
  LinuxAioPageReader(const LinuxAioPageReader&) = delete;
  LinuxAioPageReader& operator=(const LinuxAioPageReader&) = delete;
  ~LinuxAioPageReader() { Close(); }

  void Read(const std::vector<umbp::IoReadOp>& ops) {
    if (!context_ || poisoned_) throw std::runtime_error("Linux AIO context is closed");
    size_t first = 0;
    while (first < ops.size()) {
      size_t count = std::min(kDepth, ops.size() - first);
      for (size_t i = 0; i < count; ++i) {
        const auto& op = ops[first + i];
        auto& cb = requests_[i];
        cb = {};
        cb.aio_data = i;
        cb.aio_lio_opcode = IOCB_CMD_PREAD;
        cb.aio_fildes = op.fd;
        cb.aio_buf = reinterpret_cast<uintptr_t>(op.data);
        cb.aio_nbytes = op.size;
        cb.aio_offset = op.offset;
        pointers_[i] = &cb;
      }
      long submitted;
      do {
        submitted = syscall(SYS_io_submit, context_, count, pointers_.data());
      } while (submitted < 0 && errno == EINTR);
      if (submitted <= 0)
        throw std::system_error(submitted < 0 ? errno : EAGAIN, std::generic_category(),
                                "io_submit");

      // Partial submission is legal. Drain every accepted request, including
      // completions after a short read, before releasing caller-owned buffers.
      long received = 0;
      while (received < submitted) {
        auto left = submitted - received;
        long n = syscall(SYS_io_getevents, context_, 1L, left, events_.data() + received, nullptr);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
          int error = n < 0 ? errno : EIO;
          poisoned_ = true;
          if (!Close())
            throw PendingIo(errno, std::generic_category(),
                            "io_destroy after io_getevents failure");
          throw std::system_error(error, std::generic_category(), "io_getevents");
        }
        received += n;
      }
      for (long i = 0; i < submitted; ++i) {
        const auto& event = events_[i];
        if (event.res < 0)
          throw std::system_error(-event.res, std::generic_category(), "Linux AIO read");
        if (event.data >= static_cast<size_t>(submitted) || event.res2 != 0 ||
            static_cast<size_t>(event.res) != ops[first + event.data].size)
          throw std::runtime_error("short or invalid Linux AIO read completion");
      }
      first += submitted;
    }
  }

 private:
  bool Close() noexcept {
    if (!context_) return true;
    // io_destroy waits for outstanding operations before returning.
    long rc;
    do {
      rc = syscall(SYS_io_destroy, context_);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) return false;
    context_ = 0;
    return true;
  }

  static constexpr size_t kDepth = 128;
  aio_context_t context_{};
  bool poisoned_ = false;
  std::array<iocb, kDepth> requests_{};
  std::array<iocb*, kDepth> pointers_{};
  std::array<io_event, kDepth> events_{};
};

}  // namespace mori
