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
#include "umbp/distributed/transfer/posix_engine.h"

#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <string>
#include <utility>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/aligned_buffer.h"
#include "umbp/common/env_time.h"
#include "umbp/common/parallel_for.h"
#include "umbp/distributed/transfer/plan_builder.h"
#include "umbp/storage/io/vectored_io.h"

namespace mori::umbp {
namespace {

constexpr uint64_t kAlign = segment::kRecordAlign;

bool IsHostCpu(const TransferRef& r) {
  return !r.IsFile() && r.HasHostPtr() && r.loc == mori::io::MemoryLocationType::CPU;
}

class SettledHandle final : public TransferHandle {
 public:
  explicit SettledHandle(std::vector<TransferFailure> failures) : failures_(std::move(failures)) {}

  void Wait(std::vector<TransferFailure>* failures) override {
    if (reported_) return;
    reported_ = true;
    if (failures != nullptr) {
      for (auto& f : failures_) failures->push_back(std::move(f));
    }
    failures_.clear();
  }

 private:
  std::vector<TransferFailure> failures_;
  bool reported_ = false;
};

struct Segment {
  uint64_t file_off;
  char* mem;
  size_t size;
};

// Moves every byte of `iov` at `offset`.  On failure errno is the OS error, or
// EIO when the file ended or a write moved nothing.
bool FullIo(int fd, std::vector<iovec> iov, uint64_t offset, bool write) {
  const IoStatus status = write ? PwritevFull(fd, iov.data(), iov.size(), offset)
                                : PreadvFull(fd, iov.data(), iov.size(), offset);
  if (status.ok()) return true;
  errno = status.code() == IoStatusCode::IoError ? status.os_errno() : EIO;
  return false;
}

bool Direct(const Segment& s) {
  return s.file_off % kAlign == 0 && IsDirectIoCompatible(s.mem, s.size);
}

// segs[from, to) through one aligned window.  A read may take bytes around it;
// a write must start aligned and zero-pads its tail, staying within `file_end`.
bool Bounce(int fd, const std::vector<Segment>& segs, size_t from, size_t to, uint64_t file_end,
            bool write) {
  const uint64_t begin = segs[from].file_off & ~(kAlign - 1);
  const uint64_t last = segs[to - 1].file_off + segs[to - 1].size;
  const uint64_t end = segment::AlignUp(last);
  if (write && (begin != segs[from].file_off || end > file_end)) {
    errno = EINVAL;
    return false;
  }
  AlignedBuffer buf(static_cast<size_t>(end - begin));
  if (write) {
    for (size_t i = from; i < to; ++i) {
      std::memcpy(buf.data() + (segs[i].file_off - begin), segs[i].mem, segs[i].size);
    }
    std::memset(buf.data() + (last - begin), 0, static_cast<size_t>(end - last));
    return FullIo(fd, {iovec{buf.data(), buf.size()}}, begin, true);
  }
  if (!FullIo(fd, {iovec{buf.data(), buf.size()}}, begin, false)) return false;
  for (size_t i = from; i < to; ++i) {
    std::memcpy(segs[i].mem, buf.data() + (segs[i].file_off - begin), segs[i].size);
  }
  return true;
}

std::vector<Segment> Segments(const TransferPlan& plan) {
  const bool write = plan.dst.IsFile();
  const TransferRef& file = write ? plan.dst : plan.src;
  char* mem = static_cast<char*>(write ? plan.src.host_ptr : plan.dst.host_ptr);
  const auto& file_offs = write ? plan.dst_offsets : plan.src_offsets;
  const auto& mem_offs = write ? plan.src_offsets : plan.dst_offsets;

  std::vector<Segment> segs;
  segs.reserve(plan.sizes.size());
  for (size_t i = 0; i < plan.sizes.size(); ++i) {
    segs.push_back({file.file_offset + file_offs[i], mem + mem_offs[i], plan.sizes[i]});
  }
  std::sort(segs.begin(), segs.end(),
            [](const Segment& a, const Segment& b) { return a.file_off < b.file_off; });

  return segs;
}

std::vector<iovec> MakeIov(const std::vector<Segment>& segs, size_t begin, size_t end) {
  std::vector<iovec> iov;
  iov.reserve(end - begin);
  for (size_t i = begin; i < end; ++i) iov.push_back(iovec{segs[i].mem, segs[i].size});
  return iov;
}

size_t DirectPrefix(const std::vector<Segment>& segs, size_t start, size_t end) {
  size_t split = start;
  while (split < end && Direct(segs[split])) ++split;
  return split;
}

size_t RunEnd(const std::vector<Segment>& segs, size_t start) {
  size_t end = start + 1;
  while (end < segs.size() && segs[end].file_off == segs[end - 1].file_off + segs[end - 1].size) {
    ++end;
  }
  return end;
}

bool RunPlan(const TransferPlan& plan, const std::vector<Segment>& segs, bool direct) {
  const bool write = plan.dst.IsFile();
  const TransferRef& file = write ? plan.dst : plan.src;
  const uint64_t file_end = file.file_offset + file.size;
  for (size_t start = 0; start < segs.size();) {
    const size_t end = RunEnd(segs, start);
    // One vectored call for the O_DIRECT-legal prefix, a bounce for the rest.
    const size_t split = direct ? DirectPrefix(segs, start, end) : end;
    if (split > start &&
        !FullIo(file.file_fd, MakeIov(segs, start, split), segs[start].file_off, write)) {
      return false;
    }
    if (split < end && !Bounce(file.file_fd, segs, split, end, file_end, write)) return false;
    // A buffered write still leaves whole blocks, as the direct bounce does.
    const uint64_t last = segs[end - 1].file_off + segs[end - 1].size;
    const uint64_t padded = segment::AlignUp(last);
    if (write && !direct && padded != last && padded <= file_end) {
      static char zeros[kAlign] = {};
      if (!FullIo(file.file_fd, {iovec{zeros, padded - last}}, last, true)) return false;
    }
    start = end;
  }
  return true;
}

}  // namespace

bool PosixEngine::CanHandle(const TransferRef& src, const TransferRef& dst) const {
  return (src.IsFile() && IsHostCpu(dst)) || (IsHostCpu(src) && dst.IsFile());
}

std::unique_ptr<TransferPlanBuilder> PosixEngine::CreatePlanBuilder(size_t expected_items) const {
  return MakeFilePlanBuilder(*this, expected_items);
}

std::unique_ptr<TransferHandle> PosixEngine::Submit(std::vector<TransferPlan> plans) {
  if (plans.empty()) return nullptr;
  static const uint32_t depth = GetEnvUint32("UMBP_PROMOTE_IO_DEPTH", 64);
  // Preserve ordering for writes and mixed batches. Independent reads can land
  // out of order, but failures still belong to the original plan's tags.
  const bool batch = plans.size() > 1 && std::all_of(plans.begin(), plans.end(),
                                                     [](const auto& p) { return p.src.IsFile(); });
  std::vector<IoReadvOp> reads;
  std::vector<size_t> owners;
  struct Pending {
    size_t index;
    std::vector<Segment> segments;
    bool direct;
  };
  std::vector<Pending> pending;
  std::vector<int> errors(plans.size());
  for (size_t i = 0; i < plans.size(); ++i) {
    const auto& plan = plans[i];
    const int fd = plan.dst.IsFile() ? plan.dst.file_fd : plan.src.file_fd;
    const int flags = ::fcntl(fd, F_GETFL);
    const bool direct = flags >= 0 && (flags & O_DIRECT) != 0;
    auto segs = Segments(plan);
    if (batch && depth && direct && !segs.empty() && RunEnd(segs, 0) == segs.size() &&
        DirectPrefix(segs, 0, segs.size()) == segs.size()) {
      reads.push_back({fd, segs.front().file_off, MakeIov(segs, 0, segs.size())});
      owners.push_back(i);
    } else {
      pending.push_back({i, std::move(segs), direct});
    }
  }

  if (!reads.empty()) {
    std::unique_ptr<StorageIoDriver> ring;
    {
      std::lock_guard<std::mutex> lock(rings_mutex_);
      if (!idle_rings_.empty()) {
        ring = std::move(idle_rings_.back());
        idle_rings_.pop_back();
      }
    }
    if (!ring) ring = CreateStorageIoDriver(UMBPIoBackend::IoUring, depth);
    if (ring->Capabilities().native_async) {
      std::vector<bool> ok;
      ring->ReadvEach(reads, depth, &ok);
      for (size_t i = 0; i < reads.size(); ++i) {
        if (!ok[i]) errors[owners[i]] = EIO;
      }
    } else {
      ParallelFor(reads.size(), 8, [&](size_t i) {
        auto& op = reads[i];
        if (!FullIo(op.fd, std::move(op.iov), op.offset, false)) errors[owners[i]] = errno;
      });
    }
    std::lock_guard<std::mutex> lock(rings_mutex_);
    idle_rings_.push_back(std::move(ring));
  }

  ParallelFor(pending.size(), batch ? 8 : 1, [&](size_t i) {
    const auto& p = pending[i];
    if (!RunPlan(plans[p.index], p.segments, p.direct)) errors[p.index] = errno;
  });
  std::vector<TransferFailure> failures;
  for (size_t i = 0; i < plans.size(); ++i) {
    const int err = errors[i];
    if (!err) continue;
    const auto& plan = plans[i];
    MORI_UMBP_ERROR("[PosixEngine] {} fd={} failed: errno={}", plan.dst.IsFile() ? "write" : "read",
                    plan.dst.IsFile() ? plan.dst.file_fd : plan.src.file_fd, err);
    failures.push_back(TransferFailure{plan.tags, static_cast<uint32_t>(err),
                                       "PosixEngine: errno=" + std::to_string(err), "posix"});
  }
  return std::make_unique<SettledHandle>(std::move(failures));
}

}  // namespace mori::umbp
