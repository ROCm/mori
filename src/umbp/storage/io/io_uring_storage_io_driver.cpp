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
#include <linux/io_uring.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "storage_io_driver_impl.h"

namespace mori::umbp {

namespace {

// A read or write that completes with -EAGAIN did not run: the kernel could not
// issue it without blocking and, completing it outside the submitting task, did
// not reissue it itself.  It is submitted again this many times before the call
// fails with it.
constexpr uint8_t kMaxEagainRetries = 3;

class IoUringStorageIoDriver final : public StorageIoDriver {
 public:
  explicit IoUringStorageIoDriver(uint32_t queue_depth, uint32_t eagain_completions = 0,
                                  std::function<int(uint32_t&, uint32_t)> enter_hook = {})
      : eagain_completions_(eagain_completions), enter_hook_(std::move(enter_hook)) {
    if (queue_depth == 0) queue_depth = 128;
    struct io_uring_params p{};
    ring_fd_ = static_cast<int>(syscall(__NR_io_uring_setup, entriesOrDefault(queue_depth), &p));
    if (ring_fd_ < 0) {
      init_errno_ = errno;
      return;
    }

    single_mmap_ = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;

    sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (single_mmap_) {
      if (cq_ring_sz_ > sq_ring_sz_) sq_ring_sz_ = cq_ring_sz_;
      cq_ring_sz_ = sq_ring_sz_;
    }
    sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);

    sq_ring_ptr_ = mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        ring_fd_, IORING_OFF_SQ_RING);
    if (sq_ring_ptr_ == MAP_FAILED) {
      init_errno_ = errno;
      init_stage_ = "mmap io_uring SQ";
      sq_ring_ptr_ = nullptr;
      close(ring_fd_);
      ring_fd_ = -1;
      return;
    }

    if (single_mmap_) {
      cq_ring_ptr_ = sq_ring_ptr_;
    } else {
      cq_ring_ptr_ = mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                          ring_fd_, IORING_OFF_CQ_RING);
      if (cq_ring_ptr_ == MAP_FAILED) {
        init_errno_ = errno;
        init_stage_ = "mmap io_uring CQ";
        cq_ring_ptr_ = nullptr;
        munmap(sq_ring_ptr_, sq_ring_sz_);
        sq_ring_ptr_ = nullptr;
        close(ring_fd_);
        ring_fd_ = -1;
        return;
      }
    }

    sqes_ptr_ = mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_,
                     IORING_OFF_SQES);
    if (sqes_ptr_ == MAP_FAILED) {
      init_errno_ = errno;
      init_stage_ = "mmap io_uring SQEs";
      sqes_ptr_ = nullptr;
      if (!single_mmap_ && cq_ring_ptr_) munmap(cq_ring_ptr_, cq_ring_sz_);
      if (sq_ring_ptr_) munmap(sq_ring_ptr_, sq_ring_sz_);
      sq_ring_ptr_ = nullptr;
      cq_ring_ptr_ = nullptr;
      close(ring_fd_);
      ring_fd_ = -1;
      return;
    }

    sq_head_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ring_ptr_) + p.sq_off.head);
    sq_tail_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ring_ptr_) + p.sq_off.tail);
    sq_ring_mask_ =
        reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ring_ptr_) + p.sq_off.ring_mask);
    sq_ring_entries_ptr_ =
        reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ring_ptr_) + p.sq_off.ring_entries);
    sq_array_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ring_ptr_) + p.sq_off.array);

    cq_head_ = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_ring_ptr_) + p.cq_off.head);
    cq_tail_ = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_ring_ptr_) + p.cq_off.tail);
    cq_ring_mask_ =
        reinterpret_cast<uint32_t*>(static_cast<char*>(cq_ring_ptr_) + p.cq_off.ring_mask);

    sqes_ = reinterpret_cast<struct io_uring_sqe*>(sqes_ptr_);
    cqes_ =
        reinterpret_cast<struct io_uring_cqe*>(static_cast<char*>(cq_ring_ptr_) + p.cq_off.cqes);
    ready_ = true;
  }

  void RequireReady() const {
    if (!ready_) throw std::system_error(init_errno_, std::generic_category(), init_stage_);
  }

  ~IoUringStorageIoDriver() override {
    if (sqes_ptr_) munmap(sqes_ptr_, sqes_sz_);
    if (!single_mmap_ && cq_ring_ptr_) munmap(cq_ring_ptr_, cq_ring_sz_);
    if (sq_ring_ptr_) munmap(sq_ring_ptr_, sq_ring_sz_);
    if (ring_fd_ >= 0) close(ring_fd_);
  }

  IoStatus WriteAt(int fd, const void* data, size_t size, uint64_t offset) override {
    const IoWriteOp op{fd, data, size, offset};
    return Transfer(IORING_OP_WRITEV, &op, 1);
  }

  IoStatus ReadAt(int fd, void* data, size_t size, uint64_t offset) override {
    const IoReadOp op{fd, data, size, offset};
    return Transfer(IORING_OP_READV, &op, 1);
  }

  IoStatus Sync(int fd) override {
    int res = 0;
    IoStatus status = SubmitFsync(fd, 0xFFFFFFFFFFFFFFFFULL, &res);
    if (!status.ok()) return status;
    if (res < 0) return IoStatus::IoError("io_uring fsync failed", -res);
    return IoStatus::Ok();
  }

  IoStatus WriteBatch(const std::vector<IoWriteOp>& ops) override {
    return Transfer(IORING_OP_WRITEV, ops.data(), ops.size());
  }

  IoStatus ReadBatch(const std::vector<IoReadOp>& ops) override {
    return Transfer(IORING_OP_READV, ops.data(), ops.size());
  }

  IoCapabilities Capabilities() const override {
    IoCapabilities caps;
    caps.thread_safe = false;
    caps.batch_write = true;
    caps.batch_read = true;
    caps.native_async = ready_;
    return caps;
  }

 private:
  // The request to submit next: one waiting to be submitted again, else the next new one.
  static size_t NextRequest(std::vector<size_t>* resubmit, size_t* submit_idx) {
    if (resubmit->empty()) return (*submit_idx)++;
    const size_t op_idx = resubmit->back();
    resubmit->pop_back();
    return op_idx;
  }

  // The completion's result, or -EAGAIN while a test asks for EAGAIN completions.
  int CompletionResult(const struct io_uring_cqe* cqe) {
    if (eagain_completions_ > 0 && cqe->res >= 0) {
      --eagain_completions_;
      return -EAGAIN;
    }
    return cqe->res;
  }

  static uint32_t entriesOrDefault(uint32_t queue_depth) {
    return queue_depth == 0 ? 128 : queue_depth;
  }

  uint32_t SubmissionHead() const { return __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE); }

  uint32_t CompletionTail() const { return __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE); }

  void PublishSubmissions(uint32_t tail) { __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE); }

  void ConsumeCompletions(uint32_t head) { __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE); }

  int Enter(uint32_t to_submit, uint32_t min_complete) noexcept {
    if (enter_hook_) {
      const int error = enter_hook_(to_submit, min_complete);
      if (error != 0) return -error;
    }
    const uint32_t flags = min_complete > 0 ? IORING_ENTER_GETEVENTS : 0;
    const long result =
        syscall(__NR_io_uring_enter, ring_fd_, to_submit, min_complete, flags, nullptr, 0);
    return result < 0 ? -errno : static_cast<int>(result);
  }

  int SubmitPending() {
    while (const uint32_t pending = *sq_tail_ - SubmissionHead()) {
      const int result = Enter(pending, 0);
      // A positive short submission and an interruption both require reading
      // the latest SQ head before deciding what is still waiting to be sent.
      if (result == -EINTR) continue;
      if (result < 0) return -result;
      if (result == 0 && *sq_tail_ - SubmissionHead() == pending) return EIO;
    }
    return 0;
  }

  int WaitForCompletion() {
    int result;
    do {
      result = Enter(0, 1);
    } while (result == -EINTR || (result >= 0 && CompletionTail() == *cq_head_));
    return result < 0 ? -result : 0;
  }

  // All operations on this ring are serialized, and there is no SQPOLL thread.
  // After an enter returns, the SQ head separates accepted I/O from SQEs the
  // kernel has not taken. Discard the latter and wait for every accepted CQE
  // before returning to a caller that may release its buffers and iovecs.
  void DrainBatch(size_t outstanding) {
    const uint32_t submitted_head = SubmissionHead();
    const uint32_t unsubmitted = *sq_tail_ - submitted_head;
    if (unsubmitted > outstanding) std::abort();
    PublishSubmissions(submitted_head);
    outstanding -= unsubmitted;

    int wait_error = 0;
    while (outstanding > 0) {
      const uint32_t head = *cq_head_;
      const uint32_t completed = CompletionTail() - head;
      if (completed > outstanding) std::abort();
      ConsumeCompletions(head + completed);
      outstanding -= completed;
      if (outstanding == 0) return;
      if (wait_error != 0) {
        // Closing the ring is not a synchronous completion barrier. The
        // callers own the memory, so returning without a CQE would be unsafe.
        std::fprintf(stderr, "io_uring could not drain %zu outstanding I/Os: errno %d\n",
                     outstanding, wait_error);
        std::abort();
      }
      wait_error = WaitForCompletion();
    }
  }

  int SubmitAndWait(size_t outstanding) {
    int error = SubmitPending();
    if (error == 0) error = WaitForCompletion();
    if (error != 0) DrainBatch(outstanding);
    return error;
  }

  template <typename Op>
  IoStatus Transfer(uint8_t opcode, const Op* ops, size_t count) {
    if (count == 0) return IoStatus::Ok();
    if (!ready_) return IoStatus::Unavailable("io_uring unavailable");

    constexpr size_t kChunkBytes = 1 << 20;
    struct SqeDesc {
      int fd;
      uint64_t offset;
      struct iovec iov;
    };
    std::vector<SqeDesc> descs;
    descs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const auto& op = ops[i];
      for (size_t offset = 0; offset < op.size;) {
        const size_t size = std::min(kChunkBytes, op.size - offset);
        auto* data = const_cast<char*>(static_cast<const char*>(op.data) + offset);
        descs.push_back({op.fd, op.offset + offset, {data, size}});
        offset += size;
      }
    }

    const uint32_t ring_capacity = *sq_ring_entries_ptr_;
    const size_t max_inflight = ring_capacity > 1 ? ring_capacity - 1 : 1;
    size_t submit_idx = 0;
    size_t complete_count = 0;
    size_t outstanding = 0;
    std::vector<size_t> resubmit;
    // A retry comes from an outstanding operation. Reserving its slot before
    // submitting any I/O keeps completion processing free of allocations.
    resubmit.reserve(std::min(max_inflight, descs.size()));
    std::vector<uint8_t> eagain_retries(descs.size(), 0);

    while (complete_count < descs.size()) {
      uint32_t tail = *sq_tail_;
      const size_t remaining = descs.size() - submit_idx + resubmit.size();
      const size_t to_submit = std::min(max_inflight - outstanding, remaining);
      for (size_t i = 0; i < to_submit; ++i) {
        const size_t op_idx = NextRequest(&resubmit, &submit_idx);
        const uint32_t idx = tail & *sq_ring_mask_;
        auto& sqe = sqes_[idx];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = opcode;
        sqe.fd = descs[op_idx].fd;
        sqe.off = descs[op_idx].offset;
        sqe.addr = reinterpret_cast<uint64_t>(&descs[op_idx].iov);
        sqe.len = 1;
        sqe.user_data = op_idx + 1;
        sq_array_[idx] = idx;
        ++tail;
      }
      PublishSubmissions(tail);
      outstanding += to_submit;

      if (const int error = SubmitAndWait(outstanding)) {
        return IoStatus::IoError("io_uring_enter failed", error);
      }
      uint32_t head = *cq_head_;
      const uint32_t completion_tail = CompletionTail();
      if (completion_tail - head > outstanding) std::abort();
      while (head != completion_tail) {
        const auto* cqe = &cqes_[head & *cq_ring_mask_];
        ++head;
        --outstanding;
        if (cqe->user_data == 0 || cqe->user_data > descs.size()) {
          ConsumeCompletions(head);
          DrainBatch(outstanding);
          return IoStatus::Corruption("io_uring completion user_data out of range");
        }
        const size_t op_idx = static_cast<size_t>(cqe->user_data - 1);
        const int result = CompletionResult(cqe);
        if (result == -EAGAIN && eagain_retries[op_idx] < kMaxEagainRetries) {
          ++eagain_retries[op_idx];
          resubmit.push_back(op_idx);
          continue;
        }
        if (result < 0 || static_cast<size_t>(result) != descs[op_idx].iov.iov_len) {
          ConsumeCompletions(head);
          DrainBatch(outstanding);
          if (result < 0) return IoStatus::IoError("io_uring batch transfer failed", -result);
          return opcode == IORING_OP_READV
                     ? IoStatus::ShortRead("io_uring batch read completed partially")
                     : IoStatus::ShortWrite("io_uring batch write completed partially");
        }
        ++complete_count;
      }
      ConsumeCompletions(head);
    }
    return IoStatus::Ok();
  }

  IoStatus SubmitFsync(int fd, uint64_t user_data, int* out_res) {
    if (!ready_) return IoStatus::Unavailable("io_uring driver is not ready");
    const uint32_t tail = *sq_tail_;
    const uint32_t idx = tail & *sq_ring_mask_;
    auto& sqe = sqes_[idx];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = IORING_OP_FSYNC;
    sqe.fd = fd;
    sqe.user_data = user_data;
    sq_array_[idx] = idx;
    PublishSubmissions(tail + 1);

    if (const int error = SubmitAndWait(1)) {
      return IoStatus::IoError("io_uring_enter failed", error);
    }
    const uint32_t head = *cq_head_;
    const auto& cqe = cqes_[head & *cq_ring_mask_];
    const int result = cqe.res;
    const uint64_t completed_user_data = cqe.user_data;
    ConsumeCompletions(head + 1);
    if (completed_user_data != user_data)
      return IoStatus::Corruption("io_uring fsync completion mismatch");
    if (out_res) *out_res = result;
    return IoStatus::Ok();
  }

  int ring_fd_ = -1;
  int init_errno_ = 0;
  const char* init_stage_ = "io_uring_setup";
  bool ready_ = false;
  uint32_t eagain_completions_;
  const std::function<int(uint32_t&, uint32_t)> enter_hook_;
  bool single_mmap_ = false;

  size_t sq_ring_sz_ = 0;
  size_t cq_ring_sz_ = 0;
  size_t sqes_sz_ = 0;
  void* sq_ring_ptr_ = nullptr;
  void* cq_ring_ptr_ = nullptr;
  void* sqes_ptr_ = nullptr;

  uint32_t* sq_head_ = nullptr;
  uint32_t* sq_tail_ = nullptr;
  uint32_t* sq_ring_mask_ = nullptr;
  uint32_t* sq_ring_entries_ptr_ = nullptr;
  uint32_t* sq_array_ = nullptr;

  uint32_t* cq_head_ = nullptr;
  uint32_t* cq_tail_ = nullptr;
  uint32_t* cq_ring_mask_ = nullptr;

  struct io_uring_sqe* sqes_ = nullptr;
  struct io_uring_cqe* cqes_ = nullptr;
};

}  // namespace

std::unique_ptr<StorageIoDriver> CreateIoUringStorageIoDriverForTest(uint32_t queue_depth,
                                                                     uint32_t eagain_completions) {
  return std::make_unique<IoUringStorageIoDriver>(queue_depth, eagain_completions);
}

std::unique_ptr<StorageIoDriver> CreateIoUringStorageIoDriverForTest(
    uint32_t queue_depth, uint32_t eagain_completions,
    std::function<int(uint32_t&, uint32_t)> enter_hook) {
  return std::make_unique<IoUringStorageIoDriver>(queue_depth, eagain_completions,
                                                  std::move(enter_hook));
}

std::unique_ptr<StorageIoDriver> CreateIoUringStorageIoDriver(uint32_t queue_depth) {
  return std::make_unique<IoUringStorageIoDriver>(queue_depth);
}

std::unique_ptr<StorageIoDriver> CreateRequiredIoUringStorageIoDriver(uint32_t queue_depth) {
  auto driver = std::make_unique<IoUringStorageIoDriver>(queue_depth);
  driver->RequireReady();
  return driver;
}

}  // namespace mori::umbp
