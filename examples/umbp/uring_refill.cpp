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
// SPDX-License-Identifier: MIT
// One HIP host node on a serial stream. All pointers live until graph teardown.
#include <liburing.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <new>

namespace {
constexpr int kBlock = 4096;
constexpr int kDepth = 64;
constexpr int kFault = 16;

struct Context {
  io_uring ring{};
  int fd, span, layers, limit;
  int* meta;
  char* data;
  int* status;

  bool transfer(int first, const int* ids, int count, bool write) {
    for (int base = 0; base < count; base += kDepth) {
      int batch = std::min(kDepth, count - base);
      for (int j = base; j < base + batch; ++j) {
        auto* sqe = io_uring_get_sqe(&ring);
        if (!sqe) return false;
        char* buf = data + int64_t(j) * kBlock;
        const auto offset = (int64_t(first) + ids[j]) * kBlock;
        if (write) {
          io_uring_prep_write(sqe, fd, buf, kBlock, offset);
        } else {
          io_uring_prep_read(sqe, fd, buf, kBlock, offset);
        }
      }
      for (int sent = 0; sent < batch;) {
        const int rc = io_uring_submit(&ring);
        if (rc == -EINTR) continue;
        if (rc <= 0 || rc > batch - sent) return false;
        sent += rc;
      }
      bool valid = true;
      for (int j = 0; j < batch; ++j) {
        io_uring_cqe* cqe = nullptr;
        int rc;
        do {
          rc = io_uring_wait_cqe(&ring, &cqe);
        } while (rc == -EINTR);
        if (rc < 0) return false;
        valid &= cqe->res == kBlock;
        io_uring_cqe_seen(&ring, cqe);
      }
      if (!valid) return false;
    }
    return true;
  }

  bool run() {
    const int reads = meta[0], writes = meta[1], first = meta[3];
    if (meta[2] || reads < 0 || reads > limit || writes < 0 || writes > limit || first < 0 ||
        first % span || first / span >= layers)
      return false;
    const int* r = meta + 4;
    const int* w = r + limit;
    for (int i = 0; i < reads; ++i)
      if (r[i] < 0 || r[i] >= span) return false;
    for (int i = 0; i < writes; ++i)
      if (w[i] < 0 || w[i] >= span) return false;
    // A short write or failed CQE must never expose a partially published page.
    return transfer(first, w, writes, true) && transfer(first, r, reads, false);
  }
};
}  // namespace

extern "C" void* mori_uring_create(int fd, int span, int layers, int limit, int* meta, char* data,
                                   int* status) {
  if (fd < 0 || span < 1 || layers < 1 || limit < 1 || !meta || !data || !status ||
      reinterpret_cast<uintptr_t>(data) % kBlock)
    return nullptr;
  auto* ctx = new (std::nothrow) Context{{}, fd, span, layers, limit, meta, data, status};
  if (!ctx || io_uring_queue_init(kDepth, &ctx->ring, 0) < 0) {
    delete ctx;
    return nullptr;
  }
  return ctx;
}

extern "C" void mori_uring_step(void* ptr) {
  auto& ctx = *static_cast<Context*>(ptr);
  if (!*ctx.status && !ctx.run()) *ctx.status = kFault;
}

extern "C" void mori_uring_destroy(void* ptr) {
  auto* ctx = static_cast<Context*>(ptr);
  io_uring_queue_exit(&ctx->ring);
  delete ctx;
}
