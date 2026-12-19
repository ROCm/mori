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
// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
#include "umbp/distributed/pool/tier_transition.h"

#include <fcntl.h>
#include <sys/uio.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <utility>

#include "umbp/common/parallel_for.h"
#include "umbp/local/tiers/segment/segment_format.h"
#include "umbp/storage/io/storage_io_driver.h"

namespace mori::umbp {

namespace {

// Where byte `offset` of a value lives on one side: a file range holds all of
// it, a page holds the rest of that page.
bool Locate(MediumBackend* backend, const std::vector<PageLocation>& pages, uint64_t page_size,
            const TransferRef& file, uint64_t offset, TransferRef* ref, uint64_t* at,
            uint64_t* run) {
  if (file.IsFile()) {
    *ref = file;
    *at = offset;
    *run = UINT64_MAX;
    return true;
  }
  if (page_size == 0 || offset / page_size >= pages.size()) return false;
  const PageLocation& page = pages[static_cast<size_t>(offset / page_size)];
  *ref = backend->BufferRef(page.buffer_index);
  *at = static_cast<uint64_t>(page.page_index) * page_size + offset % page_size;
  *run = page_size - offset % page_size;
  return ref->Valid();
}

}  // namespace

bool TierTransitionExecutor::BuildTransfers(MediumBackend* source, const ResolvedEntry& resolved,
                                            MediumBackend* target, const AllocateResult& allocation,
                                            std::vector<TransferItem>* items) {
  if (source == nullptr || target == nullptr || items == nullptr || resolved.size == 0 ||
      allocation.size != resolved.size) {
    return false;
  }

  items->clear();
  for (uint64_t copied = 0; copied < resolved.size;) {
    TransferItem item;
    uint64_t src_run = 0;
    uint64_t dst_run = 0;
    if (!Locate(source, resolved.pages, resolved.page_size, resolved.file_ref, copied, &item.src,
                &item.src_offset, &src_run) ||
        !Locate(target, allocation.pages, allocation.page_size, allocation.file_ref, copied,
                &item.dst, &item.dst_offset, &dst_run)) {
      return false;
    }
    item.tag = items->size();
    item.size = std::min({resolved.size - copied, src_run, dst_run});
    copied += item.size;
    items->push_back(std::move(item));
  }
  return true;
}

// An engine joins `backend`'s memory and a file both ways; CanHandle is pure,
// so a placeholder range answers.
bool TierTransitionExecutor::FileReachable(MediumBackend* backend) const {
  const TransferRef mem = backend->BufferRef(0);
  const TransferRef file = TransferRef::File(/*fd=*/0, 0, 1);
  return mem.Valid() && transfer_engine_->CanHandle(mem, file) &&
         transfer_engine_->CanHandle(file, mem);
}

TierTransitionResult TierTransitionExecutor::Execute(
    const std::string& key, uint32_t source_backend_id,
    const std::vector<uint32_t>& target_backend_ids, bool remove_source) const {
  TierTransitionResult result;
  if (backends_ == nullptr || transfer_engine_ == nullptr || target_backend_ids.empty()) {
    return result;
  }

  MediumBackend* source = backends_->Get(source_backend_id);
  if (source == nullptr) return result;
  // A file-backed side skips staging when an engine joins its file to the other
  // side's memory.
  bool targets_reach_files = true;
  for (uint32_t target_backend_id : target_backend_ids) {
    MediumBackend* target = backends_->Get(target_backend_id);
    if (target != nullptr && target != source) targets_reach_files &= FileReachable(target);
  }
  ResolvedEntry resolved;
  if (!source->AcquireMigrationRead(key, &resolved, targets_reach_files) || !resolved.found) {
    return result;
  }
  const bool source_reaches_files = FileReachable(source);

  for (uint32_t target_backend_id : target_backend_ids) {
    MediumBackend* target = backends_->Get(target_backend_id);
    if (target == nullptr || target == source) continue;

    auto allocations =
        target->BatchAllocate({AllocateRequest{key, resolved.size, -1, source_reaches_files}});
    if (allocations.empty()) continue;
    AllocateResult& allocation = allocations.front();

    if (allocation.outcome == AllocateOutcome::kSuccessAllocated) {
      std::vector<TransferItem> transfers;
      if (!BuildTransfers(source, resolved, target, allocation, &transfers) ||
          !transfer_engine_->Transfer(transfers, nullptr)) {
        target->BatchAbort({allocation.slot_id});
        result.retryable = true;
        continue;
      }
      result.bytes_read += resolved.size;
      auto committed = target->BatchCommit({CommitRequest{allocation.slot_id, key}});
      if (committed.empty() || !committed.front().success) {
        target->BatchAbort({allocation.slot_id});
        result.retryable = true;
        continue;
      }
      result.bytes_written.emplace_back(target->Tier(), committed.front().bytes_committed);
    } else if (allocation.outcome != AllocateOutcome::kSuccessAlreadyExists) {
      // No space is pressure (staging full of reads, eviction catching up);
      // a shape failure (kFailed) stays final.
      if (allocation.outcome == AllocateOutcome::kFailedNoSpace) result.retryable = true;
      continue;
    }

    // A pin, not a read-back: the bytes were just written.
    ResolvedEntry target_read;
    if (!target->AcquireMigrationRead(key, &target_read, /*allow_file_ref=*/true) ||
        target_read.size != resolved.size) {
      if (target_read.found) target->ReleaseMigrationRead(key);
      if (allocation.outcome == AllocateOutcome::kSuccessAllocated) target->Evict({key});
      result.retryable = true;
      continue;
    }

    result.success = true;
    result.retryable = false;
    result.target_backend_id = target_backend_id;
    result.bytes_moved = resolved.size;
    source->ReleaseMigrationRead(key);
    if (remove_source) {
      auto evicted = source->Evict({key});
      const uint64_t freed = evicted.empty() ? 0 : evicted.front().bytes_freed;
      result.source_draining = freed == 0 && source->Contains(key);
      result.bytes_freed = freed;
    }
    target->ReleaseMigrationRead(key);
    return result;
  }

  source->ReleaseMigrationRead(key);
  return result;
}

namespace {

// io_uring instances for promotion reads.  A ring is not thread-safe, so a
// batch takes one for its whole read and gives it back; the pool grows to the
// peak number of concurrent batches.
class PromoteRingPool {
 public:
  std::unique_ptr<StorageIoDriver> Take(uint32_t depth) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (!idle_.empty() && depth_ == depth) {
        auto ring = std::move(idle_.back());
        idle_.pop_back();
        return ring;
      }
    }
    auto ring = CreateStorageIoDriver(UMBPIoBackend::IoUring, depth);
    if (ring == nullptr || !ring->Capabilities().native_async) return nullptr;
    return ring;
  }

  void Give(std::unique_ptr<StorageIoDriver> ring, uint32_t depth) {
    std::lock_guard<std::mutex> lock(mu_);
    if (depth_ != depth) {
      idle_.clear();
      depth_ = depth;
    }
    idle_.push_back(std::move(ring));
  }

 private:
  std::mutex mu_;
  uint32_t depth_ = 0;
  std::vector<std::unique_ptr<StorageIoDriver>> idle_;
};

PromoteRingPool& PromoteRings() {
  static PromoteRingPool* pool = new PromoteRingPool();  // outlives every PeerPool
  return *pool;
}

bool HostCpu(const TransferRef& ref) {
  return !ref.IsFile() && ref.HasHostPtr() && ref.loc == mori::io::MemoryLocationType::CPU;
}

}  // namespace

std::vector<size_t> TierTransitionExecutor::QueuedReads(
    MediumBackend* source, MediumBackend* target, const std::vector<size_t>& reading,
    const std::vector<size_t>& held, const std::vector<ResolvedEntry>& resolved,
    const std::vector<AllocateResult>& allocations, uint32_t io_depth,
    std::vector<char>* read_ok) const {
  std::vector<size_t> left;  // positions in held the queue cannot take
  std::vector<IoReadvOp> ops;
  std::vector<size_t> op_of;  // ops[k] reads held position op_of[k]
  ops.reserve(reading.size());
  op_of.reserve(reading.size());
  std::unordered_map<int, bool> direct_fd;
  std::vector<TransferItem> items;
  for (size_t h : reading) {
    const ResolvedEntry& entry = resolved[held[h]];
    bool queueable = entry.file_ref.IsFile() &&
                     BuildTransfers(source, entry, target, allocations[h], &items) &&
                     !items.empty();
    IoReadvOp op;
    if (queueable) {
      const int fd = entry.file_ref.file_fd;
      auto known = direct_fd.find(fd);
      if (known == direct_fd.end()) {
        const int flags = ::fcntl(fd, F_GETFL);
        known = direct_fd.emplace(fd, flags >= 0 && (flags & O_DIRECT) != 0).first;
      }
      // A buffered read of cached bytes is a memcpy on the submitting thread,
      // so only O_DIRECT sources are queued.
      if (!known->second) {
        left.push_back(h);
        continue;
      }
      op.fd = fd;
      op.offset = entry.file_ref.file_offset + items.front().src_offset;
      op.iov.reserve(items.size());
      uint64_t expect = items.front().src_offset;
      for (const auto& item : items) {
        char* dst =
            HostCpu(item.dst) ? static_cast<char*>(item.dst.host_ptr) + item.dst_offset : nullptr;
        if (!item.src.IsFile() || item.src.file_fd != fd || item.src_offset != expect ||
            dst == nullptr || reinterpret_cast<uintptr_t>(dst) % segment::kRecordAlign != 0 ||
            item.size % segment::kRecordAlign != 0) {
          queueable = false;
          break;
        }
        op.iov.push_back(iovec{dst, static_cast<size_t>(item.size)});
        expect += item.size;
      }
      if (op.offset % segment::kRecordAlign != 0) queueable = false;
    }
    if (!queueable) {
      left.push_back(h);
      continue;
    }
    ops.push_back(std::move(op));
    op_of.push_back(h);
  }
  if (ops.empty()) return left;

  auto ring = PromoteRings().Take(io_depth);
  if (ring == nullptr) {
    left.insert(left.end(), op_of.begin(), op_of.end());
    return left;
  }
  std::vector<bool> ok;
  ring->ReadvEach(ops, io_depth, &ok);
  PromoteRings().Give(std::move(ring), io_depth);
  for (size_t k = 0; k < op_of.size(); ++k) (*read_ok)[op_of[k]] = ok[k] ? 1 : 0;
  return left;
}

std::vector<TierTransitionResult> TierTransitionExecutor::ExecuteBatch(
    const std::vector<std::string>& keys, uint32_t source_backend_id, uint32_t target_backend_id,
    bool remove_source, const MakeRoomFn& make_room, int threads, uint32_t io_depth) const {
  std::vector<TierTransitionResult> results(keys.size());
  if (keys.empty() || backends_ == nullptr || transfer_engine_ == nullptr) return results;
  threads = std::max(threads, 1);
  const std::vector<uint32_t> targets{target_backend_id};
  // Keys the shared path hands back; each runs the per-key sequence at the end.
  std::vector<size_t> per_key;
  const auto run_per_key = [&] {
    ParallelFor(per_key.size(), threads, [&](size_t j) {
      const size_t i = per_key[j];
      results[i] = Execute(keys[i], source_backend_id, targets, remove_source);
    });
  };

  MediumBackend* source = backends_->Get(source_backend_id);
  MediumBackend* target = backends_->Get(target_backend_id);
  if (source == nullptr || target == nullptr || source == target || !FileReachable(target)) {
    per_key.resize(keys.size());
    std::iota(per_key.begin(), per_key.end(), size_t{0});
    run_per_key();
    return results;
  }

  // 1. Pin every source record in place: metadata only, no device IO.
  std::vector<ResolvedEntry> resolved(keys.size());
  std::vector<size_t> held;
  held.reserve(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    if (!source->AcquireMigrationRead(keys[i], &resolved[i], /*allow_file_ref=*/true)) continue;
    if (!resolved[i].found) {
      source->ReleaseMigrationRead(keys[i]);
      continue;
    }
    if (!resolved[i].file_ref.IsFile() || resolved[i].size == 0) {
      // The medium staged it instead of handing out its file range.
      source->ReleaseMigrationRead(keys[i]);
      per_key.push_back(i);
      continue;
    }
    held.push_back(i);
  }

  // 2. One allocation for the batch; what found no room asks for it once.
  const bool source_reaches_files = FileReachable(source);
  const auto allocate = [&](const std::vector<size_t>& which) {
    std::vector<AllocateRequest> requests;
    requests.reserve(which.size());
    for (size_t i : which) {
      requests.push_back(AllocateRequest{keys[i], resolved[i].size, -1, source_reaches_files});
    }
    auto out = target->BatchAllocate(requests);
    out.resize(which.size());  // a short answer reads as kFailed
    return out;
  };
  std::vector<AllocateResult> allocations = allocate(held);
  if (make_room) {
    std::vector<size_t> no_room;  // positions in held
    uint64_t short_bytes = 0;
    for (size_t h = 0; h < held.size(); ++h) {
      if (allocations[h].outcome != AllocateOutcome::kFailedNoSpace) continue;
      no_room.push_back(h);
      short_bytes += resolved[held[h]].size;
    }
    if (!no_room.empty() && make_room(target_backend_id, short_bytes)) {
      std::vector<size_t> again;
      again.reserve(no_room.size());
      for (size_t h : no_room) again.push_back(held[h]);
      auto retried = allocate(again);
      for (size_t r = 0; r < no_room.size(); ++r) allocations[no_room[r]] = std::move(retried[r]);
    }
  }

  // Which keys read; the rest are done (no room, a shape failure) or already
  // there (a pin is all they need).
  enum class Step { kDone, kRead, kPin };
  std::vector<Step> step(held.size(), Step::kDone);
  std::vector<size_t> reading;  // positions in held
  for (size_t h = 0; h < held.size(); ++h) {
    const size_t i = held[h];
    const AllocateResult& allocation = allocations[h];
    if (allocation.outcome == AllocateOutcome::kSuccessAlreadyExists) {
      step[h] = Step::kPin;
      continue;
    }
    if (allocation.outcome != AllocateOutcome::kSuccessAllocated) {
      // As in Execute: no space can clear, a shape failure cannot.
      results[i].retryable = allocation.outcome == AllocateOutcome::kFailedNoSpace;
      source->ReleaseMigrationRead(keys[i]);
      continue;
    }
    step[h] = Step::kRead;
    reading.push_back(h);
  }

  // 3. The reads: one vectored read per key on an io_uring, io_depth in flight;
  // what the queue cannot take is one synchronous transfer per key, `threads`
  // at a time.
  std::vector<char> read_ok(held.size(), 0);
  const std::vector<size_t> threaded =
      io_depth > 0
          ? QueuedReads(source, target, reading, held, resolved, allocations, io_depth, &read_ok)
          : reading;
  ParallelFor(threaded.size(), threads, [&](size_t r) {
    const size_t h = threaded[r];
    std::vector<TransferItem> transfers;
    read_ok[h] = BuildTransfers(source, resolved[held[h]], target, allocations[h], &transfers) &&
                 transfer_engine_->Transfer(transfers, nullptr);
  });

  // 4. One commit for everything that landed.
  std::vector<CommitRequest> commits;
  std::vector<size_t> committing;  // positions in held
  for (size_t h : reading) {
    const size_t i = held[h];
    if (!read_ok[h]) {
      target->BatchAbort({allocations[h].slot_id});
      results[i].retryable = true;
      source->ReleaseMigrationRead(keys[i]);
      step[h] = Step::kDone;
      continue;
    }
    results[i].bytes_read += resolved[i].size;
    commits.push_back(CommitRequest{allocations[h].slot_id, keys[i]});
    committing.push_back(h);
  }
  if (!commits.empty()) {
    auto committed = target->BatchCommit(commits);
    for (size_t c = 0; c < committing.size(); ++c) {
      const size_t h = committing[c];
      const size_t i = held[h];
      if (c >= committed.size() || !committed[c].success) {
        target->BatchAbort({allocations[h].slot_id});
        results[i].retryable = true;
        source->ReleaseMigrationRead(keys[i]);
        step[h] = Step::kDone;
        continue;
      }
      results[i].bytes_written.emplace_back(target->Tier(), committed[c].bytes_committed);
      step[h] = Step::kPin;
    }
  }

  // 5. Execute's tail, per key: confirm the target copy, then finish.
  for (size_t h = 0; h < held.size(); ++h) {
    if (step[h] != Step::kPin) continue;
    const size_t i = held[h];
    const std::string& key = keys[i];
    TierTransitionResult& result = results[i];
    const bool allocated = allocations[h].outcome == AllocateOutcome::kSuccessAllocated;
    ResolvedEntry target_read;
    if (!target->AcquireMigrationRead(key, &target_read, /*allow_file_ref=*/true) ||
        target_read.size != resolved[i].size) {
      if (target_read.found) target->ReleaseMigrationRead(key);
      if (allocated) target->Evict({key});
      result.retryable = true;
      source->ReleaseMigrationRead(key);
      continue;
    }
    result.success = true;
    result.retryable = false;
    result.target_backend_id = target_backend_id;
    result.bytes_moved = resolved[i].size;
    source->ReleaseMigrationRead(key);
    if (remove_source) {
      auto evicted = source->Evict({key});
      const uint64_t freed = evicted.empty() ? 0 : evicted.front().bytes_freed;
      result.source_draining = freed == 0 && source->Contains(key);
      result.bytes_freed = freed;
    }
    target->ReleaseMigrationRead(key);
  }

  run_per_key();
  return results;
}

}  // namespace mori::umbp
