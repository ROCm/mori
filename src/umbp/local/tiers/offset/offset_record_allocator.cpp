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
#include "umbp/local/tiers/offset/offset_record_allocator.h"

#include <algorithm>
#include <utility>

#include "mori/utils/mori_log.hpp"
#include "umbp/local/tiers/segment/segment_format.h"

namespace mori::umbp::offset {

namespace {

// OffsetAllocator needs a node per allocation and one per free range, and
// refuses every allocation once all nodes are in use.  A drive full of records
// of this average size or more never uses all its nodes: up to 2 x capacity /
// this + 1.  Each node is 32 B (a 28 B Node and a 4 B free-list slot).  The
// allocator reserves the nodes in advance (443 MB for a 454 GB drive, 3.4 GB
// for a 3.5 TB one).  But it touches a node only when it uses it.  Capped at
// 2^28 nodes (8 GiB, drives past 8 TiB), and at least 1024 (small test drives).
constexpr uint64_t kSmallRecordBytes = 64 * 1024;
constexpr uint64_t kMinAllocatorNodes = 1024;
constexpr uint64_t kMaxAllocatorNodes = 1ULL << 28;

}  // namespace

RecordAllocator::RecordAllocator(std::string name, uint64_t capacity,
                                 std::chrono::milliseconds grace)
    : name_(std::move(name)), capacity_(capacity), grace_(grace) {
  // Never more than the drive's 4 KiB units + 1, all that can ever be in use.
  const uint64_t nodes = std::min({std::clamp<uint64_t>(2 * capacity_ / kSmallRecordBytes + 1,
                                                        kMinAllocatorNodes, kMaxAllocatorNodes),
                                   capacity_ / segment::kRecordAlign + 1});
  max_nodes_ = static_cast<uint32_t>(nodes);
  // Exact fit: a record holds its own 4 KiB units, not the allocator's size
  // class.  The size class is up to 12.5% more, 7.6% for a 13 MiB KV block.
  allocator_ = ::umbp::offset_allocator::OffsetAllocator::createAligned(
      0, capacity_, segment::kRecordAlign,
      /*init_capacity=*/std::min<uint32_t>(max_nodes_, 128 * 1024),
      /*max_capacity=*/max_nodes_, /*exact_fit=*/true);
  MORI_UMBP_INFO(
      "[RecordAllocator] {}: {}B in units of {}B, max_nodes={} (records of {}B+ on average "
      "fill it)",
      name_, capacity_, granularity(), max_nodes_, kSmallRecordBytes);
}

std::optional<RecordAllocator::Allocation> RecordAllocator::Allocate(uint64_t record_bytes) {
  SweepFreed();
  // Ask for what the allocation really holds, so allocated bytes and the
  // tier's Capacity() count it.  That is the record's bytes, rounded to the
  // granularity (coarser than 4 KiB only past ~15 TiB).
  const uint64_t rounded = allocator_->allocationSize(static_cast<size_t>(record_bytes));
  auto handle = rounded == 0 ? std::nullopt : allocator_->allocate(static_cast<size_t>(rounded));
  if (handle) return Allocation{std::move(*handle), rounded - record_bytes};

  // Report a need of this size until a range of this size is free
  // (ContiguousNeedBytes()).  The pool's watermark eviction then runs
  // whatever the allocated bytes say.  Skip this for a record over 1/8 of the
  // drive: to make such a hole, eviction in LRU order must empty most of the
  // drive.
  if (rounded != 0 && rounded <= capacity_ / 8) starved_need_bytes_ = rounded;
  // Full is ordinary admission: the caller evicts and tries again.  Out of
  // nodes, or free bytes that no single free range can hold, is worth a log.
  if (allocator_->nodeLimitReached()) {
    const uint64_t n = ++node_limit_refusals_;
    if (n <= 16 || n % 1000 == 0) {
      MORI_UMBP_WARN(
          "[RecordAllocator] {}: allocator node limit reached ({} nodes for {} records and the "
          "free ranges between them; sized for records of {}B or more on average), write of {}B "
          "refused [{} so far]",
          name_, max_nodes_, allocations_.size(), kSmallRecordBytes, rounded, n);
    }
  } else if (const auto m = allocator_->get_metrics(); m.total_free_space_ >= rounded) {
    const uint64_t n = ++fragmented_refusals_;
    if (n <= 16 || n % 1000 == 0) {
      MORI_UMBP_WARN(
          "[RecordAllocator] {}: no free range of {}B although {}B are free (largest free {}B): "
          "fragmented, write refused [{} so far]",
          name_, rounded, m.total_free_space_, m.largest_free_region_, n);
    }
  }
  return std::nullopt;
}

void RecordAllocator::Adopt(uint64_t value_offset, const std::string& key, Allocation allocation) {
  const uint64_t rounded = allocation.handle.size();
  padding_bytes_ += allocation.padding;
  allocations_.emplace(value_offset,
                       Live{std::move(allocation.handle), key, 0, allocation.padding});
  if (rounded >= starved_need_bytes_) starved_need_bytes_ = 0;
}

void RecordAllocator::Pin(uint64_t value_offset) {
  auto it = allocations_.find(value_offset);
  if (it != allocations_.end()) ++it->second.io_refs;
}

void RecordAllocator::Unpin(uint64_t value_offset, const IsLive& is_live) {
  auto it = allocations_.find(value_offset);
  if (it != allocations_.end() && it->second.io_refs > 0) --it->second.io_refs;
  FreeIfDead(value_offset, is_live);
}

void RecordAllocator::FreeIfDead(uint64_t value_offset, const IsLive& is_live) {
  auto it = allocations_.find(value_offset);
  if (it == allocations_.end() || it->second.io_refs > 0) return;
  if (is_live(it->second.key, value_offset)) return;  // still the key's record
  if (grace_.count() > 0) {
    freed_pending_bytes_ += it->second.handle.size();
    freed_.push_back({std::move(it->second.handle), std::chrono::steady_clock::now() + grace_});
  }
  padding_bytes_ -= it->second.padding;
  allocations_.erase(it);  // without a grace, the handle frees the allocation here
}

void RecordAllocator::SweepFreed() const {
  const auto now = std::chrono::steady_clock::now();
  while (!freed_.empty() && freed_.front().free_at <= now) {
    freed_pending_bytes_ -= freed_.front().handle.size();
    freed_.pop_front();
  }
}

uint64_t RecordAllocator::UsedBytes() const {
  SweepFreed();
  const uint64_t held = std::min<uint64_t>(allocator_->get_metrics().allocated_size_, capacity_);
  // Freed allocations held for the grace (GDS) return on their own, so they
  // count as free.  Otherwise every eviction pass of the grace would evict
  // again for the same bytes.  A record cannot use them until the grace ends:
  // LargestFreeRange() does not count them.
  return held - std::min(freed_pending_bytes_, held);
}

uint64_t RecordAllocator::ContiguousNeedBytes() const {
  if (starved_need_bytes_ == 0) return 0;
  // The need stays while the last refused record fits no free range.  Then the
  // pool's watermark eviction runs and makes a hole, also when few bytes are
  // allocated.  An eviction, a placed record of that size or larger, or a free
  // range of that size clears the need.  So one refusal starts one eviction
  // pass.  If pinned allocations separate the holes, the need stays until the
  // reads end, a key is evicted, or a record of that size is placed.
  SweepFreed();
  if (allocator_->canAllocate(starved_need_bytes_)) starved_need_bytes_ = 0;
  return starved_need_bytes_;
}

uint64_t RecordAllocator::LargestFreeRange() const {
  SweepFreed();
  return allocator_->largestFreeRange();
}

void RecordAllocator::FillSpaceStats(TierSpaceStats* out) const {
  SweepFreed();
  out->allocated_bytes = allocator_->get_metrics().allocated_size_;
  out->largest_free_bytes = allocator_->largestFreeRange();
  out->padding_bytes = padding_bytes_;
  out->node_limit_refusals = node_limit_refusals_;
}

}  // namespace mori::umbp::offset
