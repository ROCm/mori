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

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

#include "umbp/local/tiers/offset/offset_allocator.h"
#include "umbp/local/tiers/tier_backend.h"

namespace mori::umbp::offset {

// The record allocator of the offset_allocator layout.  It is built on
// OffsetAllocator, which gives out offset ranges.  This class gives each record
// one range of the data file and keeps the range until no reader can use it.
// It holds:
//   * The allocator, and one allocation for each record.
//   * The pins of the reads and writes that use an allocation outside the
//     tier's lock.
//   * Freed allocations that wait for the end of a zero-copy read lease.
//   * The need of the last record that no free range could hold.
// SSDTier keeps the index, the file and the I/O path, which both layouts
// share.
//
// Not thread-safe: SSDTier holds its mu_ for every call.
class RecordAllocator {
 public:
  // Tells if `key` still maps to the record at `value_offset`.
  using IsLive = std::function<bool(const std::string& key, uint64_t value_offset)>;

  // An allocation for a record before the index accepts the record.  It frees
  // itself if it is destroyed before Adopt().
  struct Allocation {
    ::umbp::offset_allocator::OffsetAllocationHandle handle;
    uint64_t padding = 0;  // allocated bytes past the record (granularity)
  };

  // A data file of `capacity` bytes in 4 KiB units.  `name` goes into logs.
  // `grace`: see SetGrace().
  RecordAllocator(std::string name, uint64_t capacity, std::chrono::milliseconds grace);

  RecordAllocator(const RecordAllocator&) = delete;
  RecordAllocator& operator=(const RecordAllocator&) = delete;

  // How long a freed allocation waits before it returns to the allocator.  A
  // zero-copy reader can still read it during that time (SSDTier::LocateRecord).
  // 0 frees it at once.
  void SetGrace(std::chrono::milliseconds grace) { grace_ = grace; }

  uint32_t max_nodes() const { return max_nodes_; }
  // The allocation unit: 4 KiB, coarser only past ~15 TiB.
  uint64_t granularity() const { return allocator_->allocationSize(1); }

  // An allocation for a record of `record_bytes`, or nullopt.  When no free
  // range can hold the record, the need of the record stays.  It stays until a
  // range of that size is free, a record of that size is placed, or an
  // eviction runs (ContiguousNeedBytes()).
  std::optional<Allocation> Allocate(uint64_t record_bytes);
  // The index accepted the record of `key` at `value_offset`.
  void Adopt(uint64_t value_offset, const std::string& key, Allocation allocation);

  // A read or a write uses the allocation outside the tier's lock.
  void Pin(uint64_t value_offset);
  // Ends one Pin(), then calls FreeIfDead().
  void Unpin(uint64_t value_offset, const IsLive& is_live);
  // Frees the allocation at `value_offset` if no key maps to it and no I/O pins
  // it.  With a grace, the allocation waits for the grace first (SetGrace()).
  void FreeIfDead(uint64_t value_offset, const IsLive& is_live);
  // An eviction ran.  The last refused record got its eviction pass.
  void NoteEviction() { starved_need_bytes_ = 0; }

  // Bytes that count against the watermark: allocated bytes, less the freed
  // allocations that wait for a grace.  These return without an eviction.
  uint64_t UsedBytes() const;
  // The size of the last refused record while no free range can hold it, or 0.
  uint64_t ContiguousNeedBytes() const;
  // The largest free range: the largest record that fits now.
  uint64_t LargestFreeRange() const;
  // Fills the allocated, largest-free, padding and node-limit fields.
  void FillSpaceStats(TierSpaceStats* out) const;

 private:
  // Gives back the freed allocations whose grace has ended.
  void SweepFreed() const;

  // An allocation that the index accepted.
  struct Live {
    ::umbp::offset_allocator::OffsetAllocationHandle handle;  // frees on destruction
    std::string key;                                          // live while it maps here
    uint32_t io_refs = 0;
    uint64_t padding = 0;
  };
  struct FreedAllocation {
    ::umbp::offset_allocator::OffsetAllocationHandle handle;
    std::chrono::steady_clock::time_point free_at;
  };

  std::string name_;
  uint64_t capacity_;
  std::chrono::milliseconds grace_;
  // One node per allocation and one per free range (see kSmallRecordBytes in
  // offset_record_allocator.cpp).
  uint32_t max_nodes_ = 0;
  std::shared_ptr<::umbp::offset_allocator::OffsetAllocator> allocator_;
  std::unordered_map<uint64_t, Live> allocations_;  // by the record's value_offset
  uint64_t padding_bytes_ = 0;                      // sum of allocations_' padding
  // Size of the last record refused for want of a free range (at most 1/8 of
  // the drive).  While no free range can hold it, ContiguousNeedBytes() reports
  // it, so watermark eviction makes a hole.  It is cleared when:
  //   * a range of that size is free.
  //   * a record of that size is placed.
  //   * a key is evicted.
  // So one refusal gets one eviction pass.  A write that is retried and refused
  // again asks again.
  mutable uint64_t starved_need_bytes_ = 0;
  uint64_t node_limit_refusals_ = 0;
  uint64_t fragmented_refusals_ = 0;
  mutable uint64_t freed_pending_bytes_ = 0;  // freed_' bytes, still allocated
  mutable std::deque<FreedAllocation> freed_;
};

}  // namespace mori::umbp::offset
