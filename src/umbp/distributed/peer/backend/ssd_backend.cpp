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
#include "umbp/distributed/peer/backend/ssd_backend.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <msgpack.hpp>
#include <stdexcept>
#include <utility>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/env_time.h"
#include "umbp/distributed/master/master_metrics.h"

namespace mori::umbp {

namespace {
constexpr uint32_t kStagingBufferIndex = 0;

// The staging lease that is still the copy stamped `generation`, or end().  A
// lease under the same key with another generation is a later copy.
template <typename Leases>
auto LeaseOfCopy(Leases& leases, const std::string& key, uint64_t generation) {
  auto it = leases.find(key);
  return it != leases.end() && it->second.generation == generation ? it : leases.end();
}

uint32_t SizeToPages(uint64_t size, uint64_t page_size) {
  if (size == 0 || page_size == 0) return 0;
  const uint64_t pages = 1 + (size - 1) / page_size;
  return pages > UINT32_MAX ? 0 : static_cast<uint32_t>(pages);
}
}  // namespace

SsdBackend::SsdBackend(Config cfg) : SsdBackend(std::move(cfg), nullptr, nullptr) {}

SsdBackend::SsdBackend(Config cfg, std::unique_ptr<PeerSsdManager> manager,
                       std::unique_ptr<PageMemorySource> staging_source)
    : cfg_(std::move(cfg)), ssd_(std::move(manager)), staging_source_(std::move(staging_source)) {
  if (cfg_.page_size == 0) {
    throw std::invalid_argument("SsdBackend: page_size must be > 0");
  }
  if (cfg_.staging_pages == 0) {
    throw std::invalid_argument("SsdBackend: staging_pages must be > 0");
  }
  if (cfg_.page_size > std::numeric_limits<uint64_t>::max() / cfg_.staging_pages ||
      cfg_.page_size > std::numeric_limits<size_t>::max() / cfg_.staging_pages) {
    throw std::invalid_argument("SsdBackend: staging arena size overflows");
  }
  if (!ssd_) ssd_ = std::make_unique<PeerSsdManager>(cfg_.ssd);
}

SsdBackend::~SsdBackend() {
  Shutdown();
  if (initialized_) {
    // A GPU may still hold the address. Do not let the source's destructor
    // free its backing memory after Shutdown refused to deregister it.
    (void)staging_source_.release();
  }
}

// ---------------------------------------------------------------------------
//  Ownership
// ---------------------------------------------------------------------------

bool SsdBackend::Init(MemoryRegistrar* registrar) {
  if (initialized_) return true;
  if (!cfg_.ssd.enabled) {
    MORI_UMBP_ERROR("[SsdBackend] Init: SSD tier is disabled in config");
    return false;
  }

  registrar_ = registrar;

  // Opt-in switch for the file->GPU (GDS) read path.  Off by default even when
  // the build has hipfile; set UMBP_ENABLE_GDS=1 to route O_DIRECT SSD reads
  // through the GdsEngine instead of the staging arena (no rebuild needed).
  if (const char* env = std::getenv("UMBP_ENABLE_GDS")) {
    const std::string v(env);
    gds_enabled_ = (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON");
  }

  // Extent staging (D1) wherever the tier reads ranges; UMBP_SSD_EXTENT_STAGING=0 disables it.
  extent_staging_ = ssd_->SupportsRangedRead();
  if (const char* env = std::getenv("UMBP_SSD_EXTENT_STAGING")) {
    const std::string v(env);
    if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF")
      extent_staging_ = false;
  }
  // Stage an extent as two windows when its hole is at least this many bytes
  // (rounded up to kExtentAlign); 0 disables.
  const uint64_t min_gap = GetEnvUint64("UMBP_SSD_EXTENT_SPLIT_MIN_GAP", kDefaultExtentSplitMinGap);
  extent_split_min_gap_ = min_gap == 0 ? 0 : std::max(min_gap, kExtentAlign);

  // ONE buffer covering every staging page, so each page is contiguous and a
  // single registration serves the arena.  Host memory deliberately: this is
  // what the backend publishes, and publishing ordinary registered DRAM is the
  // entire reason SSD needs no transfer-layer change (see the header).
  staging_size_ = static_cast<uint64_t>(cfg_.staging_pages) * cfg_.page_size;
  // Huge pages reduce overhead on staged transfers, with a fallback to 4 KiB pages.
  HostPageMemorySource::Options staging_opts;
  staging_opts.use_hugepages = cfg_.staging_use_hugepages;
  staging_opts.hugepage_size = cfg_.staging_hugepage_size;
  if (!staging_source_) staging_source_ = std::make_unique<HostPageMemorySource>(staging_opts);

  std::vector<PageMemorySource::Buffer> buffers;
  if (!staging_source_->Allocate({staging_size_}, &buffers) || buffers.empty()) {
    MORI_UMBP_ERROR("[SsdBackend] Init: staging arena allocation failed ({} bytes)", staging_size_);
    registrar_ = nullptr;
    return false;
  }
  staging_base_ = buffers[0].base;
  staging_size_ = buffers[0].size;

  if (registrar != nullptr) {
    buffer_ref_ = registrar->RegisterMemory(
        staging_base_, staging_size_, staging_source_->LocationType(), staging_source_->Device());
    if (buffer_ref_.HasMemoryDesc()) {
      msgpack::sbuffer sbuf;
      msgpack::pack(sbuf, buffer_ref_.mem);
      buffer_desc_.assign(sbuf.data(), sbuf.data() + sbuf.size());
    }
  } else {
    buffer_ref_ = TransferRef::HostBytes(
        staging_base_, staging_size_, staging_source_->LocationType(), staging_source_->Device());
  }

  // A bitmap lets a multi-page object reserve one contiguous run while keeping
  // the transfer-visible page size unchanged.
  const uint32_t usable_pages =
      static_cast<uint32_t>(std::min<uint64_t>(cfg_.staging_pages, staging_size_ / cfg_.page_size));
  staging_page_used_.assign(usable_pages, false);

  // Crash-restart leftover: metadata is gone but files may remain, so used
  // capacity would diverge from owned_.  Must run before any IO.
  ssd_->DiscardLeftoverOnStartup();

  // The file tier deletes a segment once nothing in it is live.  A GDS reader
  // holds a FileRef (fd + offset) with no lease, so keep a deleted segment's
  // fd open as long as a staged read may lag its resolve, and drop the cached
  // handle before the fd closes and its number can be reused.
  if (gds_enabled_) {
    ssd_->SetRetiredFileHook([this](int fd) { DropGdsHandle(fd); }, cfg_.read_lease_ttl);
  }

  initialized_ = true;
  StartReaper();
  MORI_UMBP_INFO(
      "[SsdBackend] Init staging_pages={} page_size={} arena_bytes={} hugepages={} "
      "single_flight={} extent_staging={} extent_split_min_gap={}",
      usable_pages, cfg_.page_size, staging_size_, cfg_.staging_use_hugepages,
      cfg_.ssd.ssd.single_flight_reads, extent_staging_, extent_split_min_gap_);
  return true;
}

void SsdBackend::Shutdown() {
  if (!initialized_) return;
  StopReaper();

  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (std::any_of(pending_.begin(), pending_.end(),
                    [](const auto& entry) { return entry.second.Held(); })) {
      MORI_UMBP_ERROR("[SsdBackend] retaining staging arena: GPU write completion is unconfirmed");
      return;
    }
  }

  if (registrar_ != nullptr && buffer_ref_.Valid()) registrar_->Deregister(buffer_ref_);
  buffer_ref_ = TransferRef{};
  buffer_desc_.clear();

  // Release the GDS file handles obtained lazily during resolves.  Unhook
  // first: the tier outlives this call and must not call back into it.
  if (ssd_) ssd_->SetRetiredFileHook(nullptr, std::chrono::milliseconds{0});
  {
    std::lock_guard<std::mutex> lock(gds_mutex_);
    if (registrar_ != nullptr) {
      for (auto& [fd, handle] : gds_handles_) {
        if (handle != nullptr) registrar_->Deregister(TransferRef::File(fd, 0, 0, handle));
      }
    }
    gds_handles_.clear();
  }

  // Deregister before release, same ordering rule as PageBackend::Shutdown.
  if (staging_source_ != nullptr) staging_source_->Release();
  staging_source_.reset();
  staging_base_ = nullptr;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.clear();
    migration_reads_.clear();
    read_leases_.clear();
    staging_page_used_.clear();
  }

  initialized_ = false;
  registrar_ = nullptr;
}

// ---------------------------------------------------------------------------
//  Staging arena
// ---------------------------------------------------------------------------

SsdBackend::StagingSpan SsdBackend::AcquireStagingSpanLocked(uint32_t page_count) {
  if (page_count == 0 || page_count > staging_page_used_.size()) return {};
  if (returned_->count.load(std::memory_order_relaxed) != 0) DrainReturnedSpansLocked();

  // Next-fit: searching from page 0 rescanned every busy page per key (~25k at c48).
  const auto fit_from = [&](uint32_t from) -> StagingSpan {
    uint32_t run_start = from;
    uint32_t run_length = 0;
    for (uint32_t i = from; i < staging_page_used_.size(); ++i) {
      if (staging_page_used_[i]) {
        run_length = 0;
        continue;
      }
      if (run_length == 0) run_start = i;
      if (++run_length != page_count) continue;
      for (uint32_t page = run_start; page < run_start + page_count; ++page) {
        staging_page_used_[page] = true;
      }
      // Mirrored for the metrics tick, which must not take mutex_. Correctness
      // still lives entirely in staging_page_used_.
      const uint64_t in_use =
          staging_pages_in_use_.fetch_add(page_count, std::memory_order_relaxed) + page_count;
      if (in_use > staging_pages_peak_.load(std::memory_order_relaxed)) {
        staging_pages_peak_.store(in_use, std::memory_order_relaxed);
      }
      staging_cursor_ = run_start + page_count;
      return StagingSpan{run_start, page_count};
    }
    return {};
  };
  StagingSpan span = fit_from(staging_cursor_);
  if (span.page_count == 0 && staging_cursor_ != 0) span = fit_from(0);
  // Finished local reads linger until the reaper; take their pages back now.
  if (span.page_count == 0 && ReclaimReadLeasesLocked(std::chrono::steady_clock::now()) > 0) {
    span = fit_from(0);
  }
  return span;
}

void SsdBackend::ReturnedSpans::Return(StagingSpan span) {
  std::lock_guard<std::mutex> lock(mu);
  spans.push_back(span);
  count.store(spans.size(), std::memory_order_relaxed);
}

size_t SsdBackend::DrainReturnedSpansLocked() {
  std::vector<StagingSpan> spans;
  {
    std::lock_guard<std::mutex> lock(returned_->mu);
    spans.swap(returned_->spans);
    returned_->count.store(0, std::memory_order_relaxed);
  }
  for (const StagingSpan span : spans) ReleaseStagingSpanLocked(span);
  return spans.size();
}

void SsdBackend::ReleaseStagingSpanLocked(StagingSpan span) {
  if (span.page_count == 0 || span.first_page >= staging_page_used_.size()) return;
  const uint32_t end = std::min<uint64_t>(staging_page_used_.size(),
                                          static_cast<uint64_t>(span.first_page) + span.page_count);
  for (uint32_t page = span.first_page; page < end; ++page) {
    staging_page_used_[page] = false;
  }
  staging_pages_in_use_.fetch_sub(end - span.first_page, std::memory_order_relaxed);
}

void* SsdBackend::StagingPagePtr(uint32_t page_index) const {
  if (staging_base_ == nullptr) return nullptr;
  return static_cast<char*>(staging_base_) + static_cast<uint64_t>(page_index) * cfg_.page_size;
}

// ---------------------------------------------------------------------------
//  Control plane
// ---------------------------------------------------------------------------

TierCapacity SsdBackend::Capacity() const {
  const auto [used, total] = ssd_->Capacity();
  TierCapacity cap;
  cap.total_bytes = static_cast<uint64_t>(total);
  cap.available_bytes = total > used ? static_cast<uint64_t>(total - used) : 0;
  const uint64_t staging_capacity =
      static_cast<uint64_t>(staging_page_used_.size()) * cfg_.page_size;
  cap.object_limit_bytes = std::min({cap.available_bytes, cap.total_bytes, staging_capacity});
  cap.max_allocatable_bytes = cap.object_limit_bytes;
  // The tier tells the largest record it can place now (for offset_allocator,
  // its largest free range).  Under GDS, a freed allocation waits for the end
  // of the read lease.  Meanwhile it counts as free in `available_bytes`, so
  // eviction does not evict again for it (SSDTier::Capacity()).  But the tier
  // cannot place a record on it yet, so the tier does not count it here.  0
  // means "not reported" to the router, so a tier with free bytes but no room
  // for a record reports 1.
  const uint64_t placeable = ssd_->LargestPlaceableBytes();
  if (placeable < cap.max_allocatable_bytes) {
    cap.max_allocatable_bytes = std::max<uint64_t>(1, placeable);
  }
  cap.contiguous_need_bytes = ssd_->ContiguousNeedBytes();
  return cap;
}

uint64_t SsdBackend::OwnedKeyCount() const {
  // Metrics poll this every second; a snapshot would copy every key under mutex_.
  return static_cast<uint64_t>(ssd_->OwnedKeyCount());
}

std::vector<KvEvent> SsdBackend::DrainPendingEvents() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    unshipped_events_ = 0;
  }
  return ssd_->DrainPendingEvents();
}

std::vector<KvEvent> SsdBackend::SnapshotOwnedKeys() const { return ssd_->SnapshotOwnedKeys(); }

std::vector<KvEvent> SsdBackend::SnapshotOwnedKeysForFullSync() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    unshipped_events_ = 0;
  }
  return ssd_->SnapshotOwnedKeysForFullSync();
}

void SsdBackend::ClearLocal() {
  std::vector<std::string> migration_keys;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    // Invalidate outstanding slots so a late Commit fails rather than
    // resurrecting a key the cluster believes is gone.
    for (auto it = pending_.begin(); it != pending_.end();) {
      if (it->second.Held()) {
        it->second.invalidated = true;
        ++it;
      } else {
        ReleaseStagingSpanLocked(it->second.span);
        it = pending_.erase(it);
      }
    }
    // A span a local reader still copies out of goes back with its last hold.
    for (auto& [key, lease] : read_leases_)
      extent_stages_.push_back(
          ExtentStage{lease.span, ObjectExtent{0, lease.size}, std::move(lease.hold)});
    read_leases_.clear();
    shared_stages_.clear();  // joiners keep theirs; spans return with their last hold
    std::vector<ExtentStage> held;
    for (auto& stage : extent_stages_) {
      if (stage.hold.use_count() > 1) {
        held.push_back(std::move(stage));
      } else {
        ReleaseStagingSpanLocked(stage.span);
      }
    }
    extent_stages_ = std::move(held);
    for (auto& [key, lease] : migration_reads_) {
      ReleaseStagingSpanLocked(lease.span);
      migration_keys.push_back(key);
    }
    migration_reads_.clear();
    unshipped_events_ = 0;
  }
  for (const auto& key : migration_keys) ssd_->UnpinForMigration(key);
  // The SSD wipe below can close and reopen segment fds, so drop the cached GDS
  // handles (they are re-registered lazily on the next resolve) rather than risk
  // a stale handle if an fd number is later reused.
  {
    std::lock_guard<std::mutex> lock(gds_mutex_);
    if (registrar_ != nullptr) {
      for (auto& [fd, handle] : gds_handles_) {
        if (handle != nullptr) registrar_->Deregister(TransferRef::File(fd, 0, 0, handle));
      }
    }
    gds_handles_.clear();
  }
  clear_full_sync_pending_.store(true, std::memory_order_release);
  ssd_->ClearLocal();
}

void SsdBackend::ClearFullSyncAcked() {
  clear_full_sync_pending_.store(false, std::memory_order_release);
}

void SsdBackend::SetEventPublishing(bool enabled) {
  if (ssd_) ssd_->SetEventPublishing(enabled);
}

void SsdBackend::SetAutoFlushHook(size_t threshold, std::function<void()> cb) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto_flush_threshold_ = threshold == 0 ? 1 : threshold;
  auto_flush_cb_ = std::move(cb);
}

// Counted here rather than read out of PeerSsdManager: its outbox is private
// and the hook only needs to know "enough has happened to be worth a flush".
void SsdBackend::NoteEventQueuedLocked() {
  ++unshipped_events_;
  if (auto_flush_cb_ && unshipped_events_ >= auto_flush_threshold_) {
    unshipped_events_ = 0;
    auto_flush_cb_();
  }
}

// ---------------------------------------------------------------------------
//  Slot lifecycle
// ---------------------------------------------------------------------------

std::vector<AllocateResult> SsdBackend::BatchAllocate(const std::vector<AllocateRequest>& entries) {
  std::vector<AllocateResult> results(entries.size());
  if (clear_full_sync_pending_.load(std::memory_order_acquire)) {
    // Gated until master has acked the empty full sync, same rule as
    // PageBackend: no new owned key may appear in that window.
    return results;
  }

  const uint64_t ssd_capacity = static_cast<uint64_t>(ssd_->Capacity().second);
  const uint64_t staging_capacity =
      static_cast<uint64_t>(staging_page_used_.size()) * cfg_.page_size;
  const auto fits = [&](uint64_t size) {
    const uint32_t pages = SizeToPages(size, cfg_.page_size);
    return pages != 0 && size <= ssd_capacity && pages <= staging_page_used_.size();
  };

  // A local file engine writes straight into a reserved file range, so it
  // needs no staging; the reservation's disk write runs outside mutex_.
  std::vector<std::optional<RecordReservation>> records(entries.size());
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& req = entries[i];
    if (req.allow_file_ref && !req.hold_until_commit && fits(req.size) && !ssd_->Exists(req.key)) {
      records[i] = ssd_->Reserve(req.key, req.size);
    }
  }

  std::vector<size_t> unused_records;
  const auto now = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(mutex_);
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& req = entries[i];
    AllocateResult& out = results[i];

    const uint32_t page_count = SizeToPages(req.size, cfg_.page_size);
    if (!fits(req.size)) {
      // The object can never fit this backend's staging arena. This is a shape
      // failure, not transient arena pressure, so another identical peer would
      // not do better.
      MORI_UMBP_WARN("[SsdBackend] key '{}' size {} exceeds permanent limit {}", req.key, req.size,
                     std::min(ssd_capacity, staging_capacity));
      out.outcome = AllocateOutcome::kFailed;
      continue;
    }
    if (ssd_->Exists(req.key)) {
      if (records[i]) unused_records.push_back(i);
      out.outcome = AllocateOutcome::kSuccessAlreadyExists;
      continue;
    }
    if (records[i]) {
      const RecordLocation& loc = records[i]->location;
      const uint64_t slot_id = next_slot_id_.fetch_add(1, std::memory_order_relaxed);
      PendingSlot slot{slot_id, req.key, StagingSpan{}, req.size, now + cfg_.pending_ttl};
      slot.record = records[i];
      pending_.emplace(slot_id, std::move(slot));
      out.outcome = AllocateOutcome::kSuccessAllocated;
      out.slot_id = slot_id;
      out.size = req.size;
      out.page_size = cfg_.page_size;
      out.pending_ttl_ms = static_cast<uint64_t>(cfg_.pending_ttl.count());
      out.file_ref = TransferRef::File(loc.fd, loc.value_offset, loc.readable_size);
      continue;
    }

    const StagingSpan span = AcquireStagingSpanLocked(page_count);
    if (span.page_count == 0) {
      // The arena is a real capacity limit, so this IS retry-elsewhere-worthy.
      // A full arena fails every put; log a sample, not each key.
      const uint64_t n = put_full_rejects_.fetch_add(1, std::memory_order_relaxed) + 1;
      if (n <= 16 || n % 10000 == 0) {
        MORI_UMBP_WARN(
            "[SsdBackend] Allocate key='{}' size={}: staging arena full ({} of {} pages in use) "
            "[{} failed so far]",
            req.key, req.size, staging_pages_in_use_.load(std::memory_order_relaxed),
            staging_page_used_.size(), n);
      }
      out.outcome = AllocateOutcome::kFailedNoSpace;
      continue;
    }

    const uint64_t slot_id = next_slot_id_.fetch_add(1, std::memory_order_relaxed);
    const auto deadline = out.SetPendingLease(req.hold_until_commit, cfg_.pending_ttl, now);
    pending_.emplace(slot_id, PendingSlot{slot_id, req.key, span, req.size, deadline});

    out.outcome = AllocateOutcome::kSuccessAllocated;
    out.slot_id = slot_id;
    out.pages.reserve(span.page_count);
    for (uint32_t page = span.first_page; page < span.first_page + span.page_count; ++page) {
      out.pages.push_back(PageLocation{kStagingBufferIndex, page});
    }
    out.size = req.size;
    out.page_size = cfg_.page_size;
    if (!buffer_desc_.empty()) {
      out.descs = {BufferMemoryDescBytes{kStagingBufferIndex, buffer_desc_}};
    }
  }
  lock.unlock();
  for (size_t i : unused_records) ssd_->AbortReserved(entries[i].key, *records[i]);
  return results;
}

std::vector<CommitResult> SsdBackend::BatchCommit(const std::vector<CommitRequest>& entries) {
  return CompleteSlots(entries, Completion::kCommit);
}

bool SsdBackend::BeginOwnerPull(uint64_t slot_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = pending_.find(slot_id);
  if (it == pending_.end()) return false;
  auto& slot = it->second;
  if (slot.record || slot.owner_pull || slot.invalidated ||
      slot.deadline <= std::chrono::steady_clock::now())
    return false;
  slot.deadline = std::chrono::steady_clock::time_point::max();
  slot.owner_pull = true;
  return true;
}

CommitResult SsdBackend::FinishOwnerPull(uint64_t slot_id, const std::string& key, bool copied) {
  return CompleteSlots({{slot_id, key}},
                       copied ? Completion::kPullSucceeded : Completion::kPullFailed)
      .front();
}

std::vector<CommitResult> SsdBackend::CompleteSlots(const std::vector<CommitRequest>& entries,
                                                    Completion completion) {
  std::vector<CommitResult> results(entries.size());
  if (entries.empty()) return results;

  // Phase 1 (ONE lock): take every slot out of pending_.  An entry whose slot is
  // gone — reaped, aborted, cleared, or never there — fails here and takes no
  // further part.
  std::vector<PendingSlot> slots(entries.size());
  std::vector<size_t> todo;
  todo.reserve(entries.size());
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < entries.size(); ++i) {
      auto it = pending_.find(entries[i].slot_id);
      if (it == pending_.end()) continue;  // results[i].success stays false
      // Only the copy owner can settle a claimed span. Take it out of the
      // table under the same lock so no abort can recycle it during disk I/O.
      const bool pull = completion != Completion::kCommit;
      if (it->second.owner_pull != pull || it->second.key != entries[i].key) continue;
      if (it->second.invalidated || completion == Completion::kPullFailed) {
        ReleaseStagingSpanLocked(it->second.span);
        pending_.erase(it);
        continue;
      }
      slots[i] = std::move(it->second);
      pending_.erase(it);
      todo.push_back(i);
    }
  }
  if (todo.empty()) return results;

  // Phase 2 (no lock): ONE batched SSD write.  A per-key Write loop would idle
  // every drive but one of a multi-drive tier, so keeping the batch intact all
  // the way down to the backend is the whole point of this path.  An entry whose
  // staging page cannot be resolved is dropped from the batch and fails.
  std::vector<std::string> keys;
  std::vector<const void*> srcs;
  std::vector<size_t> sizes;
  std::vector<size_t> batched;  // indices into `entries`, parallel to the above
  std::vector<size_t> written;  // reserved records, already on the drive
  keys.reserve(todo.size());
  srcs.reserve(todo.size());
  sizes.reserve(todo.size());
  batched.reserve(todo.size());
  for (size_t i : todo) {
    if (slots[i].record) {
      if (ssd_->CommitReserved(entries[i].key, *slots[i].record)) written.push_back(i);
      continue;
    }
    const void* src = StagingPagePtr(slots[i].span.first_page);
    if (src == nullptr) continue;
    keys.push_back(entries[i].key);
    srcs.push_back(src);
    sizes.push_back(slots[i].size);
    batched.push_back(i);
  }

  std::vector<bool> ok;
  if (!batched.empty()) {
    ok = ssd_->WriteBatch(keys, srcs, sizes);
    ok.resize(batched.size(), false);
  }

  // Phase 3 (ONE lock): return every borrowed staging page — on success AND on
  // failure, since the page was only ever borrowed for the write — and queue one
  // event per key that landed.
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i : todo) ReleaseStagingSpanLocked(slots[i].span);
    for (size_t j = 0; j < batched.size(); ++j) {
      if (ok[j]) NoteEventQueuedLocked();
    }
    for (size_t k = 0; k < written.size(); ++k) NoteEventQueuedLocked();
  }
  for (size_t i : written) {
    results[i].success = true;
    results[i].bytes_committed = slots[i].size;
  }

  for (size_t j = 0; j < batched.size(); ++j) {
    const size_t i = batched[j];
    if (!ok[j]) {
      MORI_UMBP_ERROR("[SsdBackend] Commit: SSD write failed for key '{}' ({} bytes)",
                      entries[i].key, slots[i].size);
      continue;
    }
    results[i].success = true;
    results[i].bytes_committed = slots[i].size;
  }
  return results;
}

std::vector<bool> SsdBackend::BatchAbort(const std::vector<uint64_t>& slot_ids) {
  std::vector<bool> results(slot_ids.size(), true);
  std::vector<PendingSlot> reserved;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      auto it = pending_.find(slot_ids[i]);
      if (it == pending_.end()) continue;  // idempotent: already reaped or unknown
      if (it->second.owner_pull) {
        results[i] = false;
        continue;
      }
      ReleaseStagingSpanLocked(it->second.span);
      if (it->second.record) reserved.push_back(std::move(it->second));
      pending_.erase(it);
    }
  }
  for (const auto& slot : reserved) ssd_->AbortReserved(slot.key, *slot.record);
  return results;
}

ObjectExtent SsdBackend::SplitWindowFor(const ObjectExtent& want, uint64_t size) const {
  if (want.length == 0 || want.offset >= size || want.length > size - want.offset) return {};
  constexpr uint64_t kMask = kExtentAlign - 1;
  // Align up, clamped to the object without overflowing.
  const auto up_within = [&](uint64_t v) {
    const uint64_t down = v & ~kMask;
    return down == v ? v : (size - down <= kExtentAlign ? size : down + kExtentAlign);
  };
  const uint64_t lo = want.offset & ~kMask;
  const uint64_t hi = up_within(want.offset + want.length);
  ObjectExtent window{lo, hi - lo};

  if (extent_split_min_gap_ == 0 ||
      !HoleStrictlyInside(want.offset, want.length, want.hole_offset, want.hole_length)) {
    return window;
  }
  // Inward, so no requested byte falls into the hole.
  const uint64_t hole_lo = up_within(want.hole_offset);
  const uint64_t hole_hi = (want.hole_offset + want.hole_length) & ~kMask;
  if (hole_hi <= hole_lo || hole_hi - hole_lo < extent_split_min_gap_) return window;
  // HoleStrictlyInside and the inward alignment leave both parts nonempty.
  assert(hole_lo > lo && hole_hi < hi);
  window.hole_offset = hole_lo;
  window.hole_length = hole_hi - hole_lo;
  return window;
}

bool SsdBackend::SharedStage::Finish(ResolveOutcome outcome, StagingSpan staged,
                                     uint64_t object_size, ObjectExtent staged_window,
                                     const std::shared_ptr<const void>& reader_hold) {
  done = true;
  span = staged;
  size = object_size;
  window = staged_window;
  for (ResolvedEntry* joiner : joiners_) {
    joiner->outcome = outcome;
    joiner->hold = reader_hold;
  }
  joiners_.clear();
  cv_.notify_all();
  // Whole objects go to read leases; only a held extent stays joinable.
  if (outcome != ResolveOutcome::kFound || window.length == 0) return false;
  hold = reader_hold;
  return true;
}

bool SsdBackend::SharedStage::Wait(std::unique_lock<std::mutex>& lock, ResolvedEntry* entry) {
  if (cv_.wait_for(lock, kJoinWait, [this] { return done; })) return true;
  joiners_.erase(std::remove(joiners_.begin(), joiners_.end(), entry), joiners_.end());
  entry->outcome = ResolveOutcome::kBusy;
  return false;
}

std::vector<ResolvedEntry> SsdBackend::BatchResolve(const std::vector<std::string>& keys,
                                                    bool include_descs, bool allow_file_refs,
                                                    ResolveReader reader,
                                                    const std::vector<ObjectExtent>* extents) {
  const bool local = reader == ResolveReader::kLocal;
  std::vector<ResolvedEntry> results(keys.size());
  if (keys.empty()) return results;
  const auto now = std::chrono::steady_clock::now();
  // Stage only the bytes an in-process reader names (design-ssd-ranged-io.md D1).
  // A remote reader's extent does not travel on the wire (D2), so it stages whole.
  const bool use_extents =
      extent_staging_ && extents != nullptr && extents->size() == keys.size() && local;

  // Every found result is filled here, so its paths cannot drift.  Caller holds mutex_.
  // `window` is the object bytes the span holds when it is not all of them.
  auto publish_span = [&](ResolvedEntry& out, StagingSpan span, uint64_t size,
                          const std::shared_ptr<const void>& hold, ObjectExtent window) {
    if (local) out.hold = hold;
    out.outcome = ResolveOutcome::kFound;
    out.found = true;
    out.pages.reserve(span.page_count);
    for (uint32_t page = span.first_page; page < span.first_page + span.page_count; ++page) {
      out.pages.push_back(PageLocation{kStagingBufferIndex, page});
    }
    out.size = size;
    out.page_size = cfg_.page_size;
    out.covered_offset = window.offset;
    out.covered_size = window.length;
    out.covered_hole_offset = window.hole_offset;
    out.covered_hole_size = window.hole_length;
    if (include_descs && !buffer_desc_.empty()) {
      out.descs = {BufferMemoryDescBytes{kStagingBufferIndex, buffer_desc_}};
    }
  };
  auto publish = [&](ResolvedEntry& out, const ReadLease& lease) {
    publish_span(out, lease.span, lease.size, lease.hold, ObjectExtent{});
    // Only a lease is stamped: it is what a remote reader is resolved against.
    // An extent or a joined stage is a local reader's, held by refcount.
    out.generation = lease.generation;
  };

  // One device read and the input indices it serves; the first is the one that scheduled it.
  struct Read {
    std::vector<size_t> results;
    std::string stage_key;  // key (+ window)
    ObjectExtent window;    // length 0 = whole object
    uint32_t page_count = 0;
    StagingSpan span;
    std::shared_ptr<SharedStage> stage;  // local readers only
  };
  std::vector<Read> reads;
  std::unordered_map<std::string, size_t> scheduled;                    // stage key -> its read
  std::vector<std::pair<size_t, std::shared_ptr<SharedStage>>> joined;  // input index -> stage
  reads.reserve(keys.size());
  // Before mutex_: one PeerSsdManager lock, not one per key under ours.  A key
  // evicted or rewritten meanwhile fails its read like any racing evict.
  const std::vector<uint64_t> sizes = ssd_->SizesOf(keys);
  // Keys served from a staging copy.  They do not read the drive, so they do
  // not refresh the SSD LRU there (PeerSsdManager::PrepareReadBatch).
  std::vector<std::string> staged_hits;

  // Phase 1 (ONE lock): serve every key that is already staged, size every
  // unique remaining key, then reserve the spans.  A remote reader retries a
  // partial resolve whole, so its leases would pin the subset while retries
  // compete for the rest: it gets every span or, on transient pressure, kBusy
  // with no new reservation kept.  A local reader copies its part first.
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < keys.size(); ++i) {
      auto it = read_leases_.find(keys[i]);
      if (it != read_leases_.end()) {  // a whole-object lease serves any extent too
        if (!local) {
          it->second.expires_at = now + cfg_.read_lease_ttl;
          ++it->second.remote_readers;
        }
        publish(results[i], it->second);
        staged_hits.push_back(keys[i]);
        continue;
      }

      // Zero-copy GDS (UMBP_ENABLE_GDS): when the caller can read a file ref,
      // the switch is on, a file engine is present, and the record is on an
      // O_DIRECT fd, publish a FileRef and skip the staging arena — the reader
      // (GdsEngine) DMAs the range into device memory.
      //
      // allow_file_refs is tested FIRST on purpose.  A caller that cannot use a
      // file ref — a peer serving the wire, or an existence check reading only
      // `found` — must fall through to the staging path and get real pages, and
      // testing it first also spares it LocateRecord and the hipFile
      // registration GdsHandleForFd performs as a side effect.
      std::optional<RecordLocation> loc;
      if (allow_file_refs && gds_enabled_ && (loc = ssd_->LocateRecord(keys[i])) &&
          loc->direct_io && loc->fd >= 0) {
        if (void* handle = GdsHandleForFd(loc->fd)) {
          results[i].outcome = ResolveOutcome::kFound;
          results[i].found = true;
          results[i].size = loc->value_size;
          results[i].page_size = cfg_.page_size;
          results[i].file_ref =
              TransferRef::File(loc->fd, loc->value_offset, loc->readable_size, handle);
          // The reader keeps the hold until its DMA returns, so the range
          // cannot go to another key meanwhile (SSDTier::LocateRecord).
          results[i].hold = loc->hold;
          // A GDS read is a use of the key: refresh the LRU as for a staged hit.
          staged_hits.push_back(keys[i]);
          continue;
        }
      }

      const uint64_t size = sizes[i];
      if (size == 0) continue;

      // The extent widened to the 4 KiB record alignment (so O_DIRECT lands in
      // the page-aligned span) and clamped to the object.  One outside the
      // object, or one that widens to all of it without a hole, is a whole read.
      ObjectExtent window;
      if (use_extents && (*extents)[i].length != 0) {
        const ObjectExtent want = SplitWindowFor((*extents)[i], size);
        if (want.length != 0 && (want.length < size || want.hole_length != 0)) window = want;
      }
      // Duplicates share a read only when they want the same bytes, hole included.
      std::string schedule_key = keys[i];
      if (window.length != 0) {
        schedule_key += '\0' + std::to_string(window.offset) + ':' + std::to_string(window.length);
        if (window.hole_length != 0) {
          schedule_key +=
              '-' + std::to_string(window.hole_offset) + ':' + std::to_string(window.hole_length);
        }
      }
      auto duplicate = scheduled.find(schedule_key);
      if (duplicate != scheduled.end()) {
        reads[duplicate->second].results.push_back(i);
        continue;
      }
      if (local) {
        auto shared = shared_stages_.find(schedule_key);
        if (shared != shared_stages_.end()) {
          SharedStage& stage = *shared->second;
          if (!stage.done) {
            stage.Join(&results[i]);
            joined.emplace_back(i, shared->second);
            continue;
          }
          if (auto hold = stage.hold.lock(); hold != nullptr && stage.size == size) {
            publish_span(results[i], stage.span, stage.size, hold, stage.window);
            continue;
          }
          shared_stages_.erase(shared);
        }
      }

      const uint64_t read_size = window.length != 0 ? window.length - window.hole_length : size;
      const uint32_t page_count = SizeToPages(read_size, cfg_.page_size);
      if (page_count == 0 || page_count > staging_page_used_.size()) {
        results[i].outcome = ResolveOutcome::kFailed;
        MORI_UMBP_ERROR("[SsdBackend] Resolve: key '{}' size {} cannot fit staging arena", keys[i],
                        read_size);
        continue;
      }
      scheduled.emplace(schedule_key, reads.size());
      reads.push_back(Read{{i}, std::move(schedule_key), window, page_count});
    }

    auto fail_from = [&](size_t from, ResolveOutcome outcome) {
      for (size_t j = from; j < reads.size(); ++j) {
        for (size_t index : reads[j].results) results[index].outcome = outcome;
      }
    };
    uint64_t requested_pages = 0;
    for (const Read& read : reads) requested_pages += read.page_count;
    if (local) {
      // Up to half the arena, leaving the rest to concurrent readers; the first
      // key goes past that so every call progresses.  The rest is kBusy.
      const uint64_t budget = std::max<size_t>(staging_page_used_.size() / 2, 1);
      uint64_t taken = 0;
      size_t staged = 0;
      for (; staged < reads.size(); ++staged) {
        Read& read = reads[staged];
        if (staged > 0 && taken + read.page_count > budget) break;
        read.span = AcquireStagingSpanLocked(read.page_count);
        if (read.span.page_count == 0) {
          slot_full_rejects_.fetch_add(1, std::memory_order_relaxed);
          break;
        }
        taken += read.page_count;
      }
      fail_from(staged, ResolveOutcome::kBusy);
      reads.resize(staged);
      for (Read& read : reads) {
        read.stage = std::make_shared<SharedStage>();
        shared_stages_[read.stage_key] = read.stage;
      }
    } else {
      if (requested_pages > staging_page_used_.size()) {
        fail_from(0, ResolveOutcome::kFailed);
        MORI_UMBP_ERROR(
            "[SsdBackend] Resolve: batch requires {} staging pages but arena has {}; not retryable",
            requested_pages, staging_page_used_.size());
        return results;
      }
      for (size_t j = 0; j < reads.size(); ++j) {
        reads[j].span = AcquireStagingSpanLocked(reads[j].page_count);
        if (reads[j].span.page_count == 0) {
          for (size_t k = 0; k < j; ++k) ReleaseStagingSpanLocked(reads[k].span);
          fail_from(0, ResolveOutcome::kBusy);
          slot_full_rejects_.fetch_add(1, std::memory_order_relaxed);
          MORI_UMBP_WARN(
              "[SsdBackend] Resolve: staging arena busy; rolled back {} reservations for {} keys",
              j, reads.size());
          return results;
        }
      }
    }
  }
  // A read from staging or through GDS is a use of the key like a read from
  // the drive.  Without this, a key that is read only that way gets old in the
  // LRU and eviction can take it.  After mutex_: Touch takes the PeerSsdManager lock.
  if (!staged_hits.empty()) ssd_->Touch(staged_hits);
  if (reads.empty() && joined.empty()) return results;

  // Phase 2 (no lock): ONE batched SSD read.  ShardedSsdTier turns this into
  // concurrent IO on every drive holding part of the batch.  Duplicate keys in
  // this call were collapsed above, and local resolves racing across calls
  // joined each other's stage; PeerSsdManager additionally coalesces the rest.
  // It marks each key in-flight for the window, so eviction already skips them.
  // A split window is two adjacent entries of the same key, staged back to back
  // in one span; single flight sees two separate contiguous windows.
  std::vector<SsdReadOutcome> outcomes;
  if (!reads.empty()) {
    std::vector<std::string> read_keys;
    std::vector<void*> dsts;
    std::vector<size_t> caps;
    std::vector<ObjectExtent> windows;
    std::vector<uint8_t> continues;   // 1: the second window of the entry before it
    std::vector<size_t> first_entry;  // per read, its first batch entry
    first_entry.reserve(reads.size());
    for (const Read& read : reads) {
      first_entry.push_back(read_keys.size());
      char* const base = static_cast<char*>(StagingPagePtr(read.span.first_page));
      const size_t cap = static_cast<size_t>(read.span.page_count) * cfg_.page_size;
      const std::string& key = keys[read.results.front()];
      if (read.window.hole_length == 0) {
        read_keys.push_back(key);
        dsts.push_back(base);
        caps.push_back(cap);
        windows.push_back(read.window);
        continues.push_back(0);
        continue;
      }
      const uint64_t head = read.window.hole_offset - read.window.offset;
      const uint64_t hole_end = read.window.hole_offset + read.window.hole_length;
      const uint64_t tail = read.window.offset + read.window.length - hole_end;
      read_keys.push_back(key);
      dsts.push_back(base);
      caps.push_back(static_cast<size_t>(head));
      windows.push_back(ObjectExtent{read.window.offset, head});
      continues.push_back(0);
      read_keys.push_back(key);
      dsts.push_back(base + head);
      caps.push_back(cap - static_cast<size_t>(head));
      windows.push_back(ObjectExtent{hole_end, tail});
      continues.push_back(1);
    }
    auto entries = ssd_->PrepareReadBatch(read_keys, dsts, caps, &windows, &continues);
    // A split lands only if both windows did; a miss on either is a miss.
    outcomes.resize(reads.size(), SsdReadOutcome{SsdReadStatus::kError, 0});
    for (size_t j = 0; j < reads.size(); ++j) {
      const size_t first = first_entry[j];
      const size_t count = reads[j].window.hole_length != 0 ? 2 : 1;
      if (first + count > entries.size()) continue;
      outcomes[j] = entries[first];
      if (count == 2 && outcomes[j].status == SsdReadStatus::kOk) {
        outcomes[j] = entries[first + 1];
      } else if (count == 2 && entries[first + 1].status == SsdReadStatus::kNotFound) {
        outcomes[j].status = SsdReadStatus::kNotFound;
      }
    }
  }

  // Phase 3 (ONE lock): install a lease per key that landed, hand back the pages
  // of the ones that did not.
  std::unique_lock<std::mutex> lock(mutex_);
  // A stage nobody can join any more leaves the map, unless a newer one replaced it.
  auto finish_stage = [&](const Read& read, ResolveOutcome outcome, StagingSpan span, uint64_t size,
                          const std::shared_ptr<const void>& hold) {
    if (read.stage == nullptr || read.stage->Finish(outcome, span, size, read.window, hold)) return;
    auto it = shared_stages_.find(read.stage_key);
    if (it != shared_stages_.end() && it->second == read.stage) shared_stages_.erase(it);
  };
  for (size_t j = 0; j < reads.size(); ++j) {
    const Read& read = reads[j];
    if (outcomes[j].status != SsdReadStatus::kOk) {
      ReleaseStagingSpanLocked(read.span);
      const ResolveOutcome outcome = outcomes[j].status == SsdReadStatus::kNotFound
                                         ? ResolveOutcome::kMissing
                                         : ResolveOutcome::kFailed;
      for (size_t index : read.results) results[index].outcome = outcome;
      finish_stage(read, outcome, StagingSpan{}, 0, nullptr);
      continue;
    }
    if (read.window.length != 0) {
      // Private to its readers and freed with their holds; never a read lease,
      // which promises the WHOLE object to the next resolve of the key.
      const auto hold = std::make_shared<ExtentHold>(returned_, read.span);
      for (size_t index : read.results) {
        publish_span(results[index], read.span, outcomes[j].size, hold, read.window);
      }
      extent_stages_total_.fetch_add(1, std::memory_order_relaxed);
      extent_stage_bytes_.fetch_add(read.window.length - read.window.hole_length,
                                    std::memory_order_relaxed);
      if (read.window.hole_length != 0) {
        extent_splits_total_.fetch_add(1, std::memory_order_relaxed);
        extent_hole_bytes_.fetch_add(read.window.hole_length, std::memory_order_relaxed);
      }
      finish_stage(read, ResolveOutcome::kFound, read.span, outcomes[j].size, hold);
      continue;
    }
    // A concurrent Resolve of the same key may have staged it while this read
    // was in flight; keep the winner and give this page back.  A local
    // reader's lease starts expired: only its hold keeps the page.
    const auto lease_deadline = local ? std::chrono::steady_clock::time_point{}
                                      : std::chrono::steady_clock::now() + cfg_.read_lease_ttl;
    auto [it, inserted] = read_leases_.emplace(
        keys[read.results.front()], ReadLease{read.span, outcomes[j].size, lease_deadline,
                                              std::make_shared<char>(), NextCopyGeneration()});
    if (!inserted) {
      ReleaseStagingSpanLocked(read.span);
      if (!local) it->second.expires_at = lease_deadline;
    }
    // One per answer: a key asked twice in a batch is finished twice.
    if (!local) it->second.remote_readers += static_cast<uint32_t>(read.results.size());
    for (size_t index : read.results) publish(results[index], it->second);
    finish_stage(read, ResolveOutcome::kFound, it->second.span, it->second.size, it->second.hold);
  }

  // Phase 4: wait for the stages joined in Phase 1.  Only after this call's own
  // stages are done, so two calls joining each other cannot deadlock.
  for (auto& [i, stage] : joined) {
    if (stage->Wait(lock, &results[i]) && results[i].outcome == ResolveOutcome::kFound) {
      publish_span(results[i], stage->span, stage->size, results[i].hold, stage->window);
    }
  }
  return results;
}

bool SsdBackend::AcquireMigrationRead(const std::string& key, ResolvedEntry* resolved,
                                      bool allow_file_ref) {
  if (resolved == nullptr) return false;
  if (!ssd_->PinForMigration(key)) return false;
  const uint64_t size = ssd_->SizeOf(key);

  // The caller reads the record in place: a pin, no staging.
  const auto loc = allow_file_ref ? ssd_->LocateRecord(key) : std::nullopt;
  if (loc) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!migration_reads_
               .emplace(key, ReadLease{StagingSpan{}, size,
                                       std::chrono::steady_clock::time_point::max()})
               .second) {
        ssd_->UnpinForMigration(key);
        return false;
      }
    }
    resolved->outcome = ResolveOutcome::kFound;
    resolved->found = true;
    resolved->size = loc->value_size;
    resolved->page_size = cfg_.page_size;
    resolved->file_ref = TransferRef::File(loc->fd, loc->value_offset, loc->readable_size);
    migrations_in_place_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  const uint32_t page_count = SizeToPages(size, cfg_.page_size);
  if (page_count == 0 || page_count > staging_page_used_.size()) {
    ssd_->UnpinForMigration(key);
    return false;
  }

  StagingSpan span;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (migration_reads_.count(key) != 0) {
      ssd_->UnpinForMigration(key);
      return false;
    }
    span = AcquireStagingSpanLocked(page_count);
    if (span.page_count == 0) {
      ssd_->UnpinForMigration(key);
      return false;
    }
    migration_reads_[key] = ReadLease{span, size, std::chrono::steady_clock::time_point::max()};
  }
  const SsdReadOutcome outcome = ssd_->PrepareRead(
      key, StagingPagePtr(span.first_page), static_cast<size_t>(span.page_count) * cfg_.page_size);
  if (outcome.status != SsdReadStatus::kOk) {
    ReleaseMigrationRead(key);
    return false;
  }
  resolved->outcome = ResolveOutcome::kFound;
  resolved->found = true;
  resolved->pages.reserve(span.page_count);
  for (uint32_t page = span.first_page; page < span.first_page + span.page_count; ++page) {
    resolved->pages.push_back(PageLocation{kStagingBufferIndex, page});
  }
  resolved->size = outcome.size;
  resolved->page_size = cfg_.page_size;
  migrations_staged_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void SsdBackend::ReleaseMigrationRead(const std::string& key) {
  bool released = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = migration_reads_.find(key);
    if (it == migration_reads_.end()) return;
    ReleaseStagingSpanLocked(it->second.span);
    migration_reads_.erase(it);
    released = true;
  }
  if (released) ssd_->UnpinForMigration(key);
}

bool SsdBackend::Contains(const std::string& key) const {
  return ssd_ != nullptr && ssd_->Exists(key);
}

// A remote reader copies out of a staging span, not the drive, so the copy is
// good only while the lease it resolved is still the one in the table.  Any
// reclaim drops the lease, and a re-stage of the same key draws a new
// generation, so an equal generation means the span was never handed out again.
std::vector<bool> SsdBackend::BatchStillHolds(const std::vector<std::string>& keys,
                                              const std::vector<uint64_t>& generations) const {
  std::vector<bool> out(keys.size(), false);
  std::lock_guard<std::mutex> lk(mutex_);
  for (size_t i = 0; i < keys.size(); ++i) {
    const uint64_t gen = i < generations.size() ? generations[i] : 0;
    out[i] = gen == 0 || LeaseOfCopy(read_leases_, keys[i], gen) != read_leases_.end();
  }
  return out;
}

// The timer exists because a one-sided read never says when it is done.  Here
// the reader says so.  The lease is expired, not freed: a resolve that arrives
// before the span is reclaimed still finds it staged, and a local reader's hold
// still keeps it, both exactly as for a lease whose timer ran out.
std::vector<bool> SsdBackend::BatchFinishReads(const std::vector<std::string>& keys,
                                               const std::vector<uint64_t>& generations) {
  std::vector<bool> out(keys.size(), false);
  const auto now = std::chrono::steady_clock::now();
  uint64_t released = 0;
  std::lock_guard<std::mutex> lk(mutex_);
  for (size_t i = 0; i < keys.size(); ++i) {
    const uint64_t gen = i < generations.size() ? generations[i] : 0;
    if (gen == 0) {
      out[i] = true;
      continue;
    }
    // The same check as BatchStillHolds; a later copy has readers of its own.
    auto it = LeaseOfCopy(read_leases_, keys[i], gen);
    if (it == read_leases_.end()) continue;
    out[i] = true;
    ReadLease& lease = it->second;
    if (lease.remote_readers == 0 || --lease.remote_readers != 0) continue;
    if (lease.expires_at > now) {
      lease.expires_at = now;
      ++released;
    }
  }
  staging_reader_releases_.fetch_add(released, std::memory_order_relaxed);
  return out;
}

std::vector<EvictResult> SsdBackend::Evict(const std::vector<std::string>& keys) {
  std::vector<EvictResult> results;
  results.reserve(keys.size());

  for (const std::string& key : keys) {
    EvictResult r;
    r.key = key;

    // A staged lease can outlast device I/O, so defer eviction until the lease clears.
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (read_leases_.count(key) != 0 || migration_reads_.count(key) != 0) {
        results.push_back(r);  // bytes_freed = 0 -> master retries next round
        continue;
      }
    }

    const uint64_t size = ssd_->SizeOf(key);
    if (size != 0 && ssd_->Evict(key)) {
      r.bytes_freed = size;
      std::lock_guard<std::mutex> lock(mutex_);
      NoteEventQueuedLocked();  // PeerSsdManager queued the REMOVE
    }
    results.push_back(r);
  }
  return results;
}

bool SsdBackend::OwnsEvictionOrder() const { return ssd_ != nullptr && ssd_->OrdersEviction(); }

size_t SsdBackend::Touch(const std::vector<std::string>& keys) {
  return ssd_ == nullptr ? 0 : ssd_->Touch(keys);
}

uint64_t SsdBackend::ChargedBytes(const std::string& key, uint64_t bytes) const {
  return ssd_ == nullptr ? bytes : ssd_->ChargedBytes(key, bytes);
}

MediumBackend::Holding SsdBackend::GetHolding(const std::string& key) const {
  Holding result = MediumBackend::GetHolding(key);
  if (result.held) {
    const uint64_t bytes = ssd_->SizeOf(key);
    if (bytes != 0) result.charged_bytes = ChargedBytes(key, bytes);
  }
  return result;
}

std::optional<std::chrono::milliseconds> SsdBackend::ColdestIdle() const {
  return ssd_ == nullptr ? std::nullopt : ssd_->ColdestIdle();
}

std::vector<EvictionOffer> SsdBackend::EvictionCandidates(size_t max_count) {
  if (ssd_ == nullptr || max_count == 0) return {};
  auto candidates = ssd_->EvictionCandidates(max_count);
  std::lock_guard<std::mutex> lock(mutex_);
  if (read_leases_.empty() && migration_reads_.empty()) return candidates;
  candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                  [&](const EvictionOffer& offer) {
                                    return read_leases_.count(offer.key) != 0 ||
                                           migration_reads_.count(offer.key) != 0;
                                  }),
                   candidates.end());
  return candidates;
}

// ---------------------------------------------------------------------------
//  Bootstrap
// ---------------------------------------------------------------------------

std::vector<BufferMemoryDescBytes> SsdBackend::AllBufferDescs() const {
  if (buffer_desc_.empty()) return {};
  return {BufferMemoryDescBytes{kStagingBufferIndex, buffer_desc_}};
}

TransferRef SsdBackend::BufferRef(uint32_t buffer_index) const {
  if (buffer_index != kStagingBufferIndex) return TransferRef{};
  return buffer_ref_;
}

void* SsdBackend::GdsHandleForFd(int fd) {
  std::lock_guard<std::mutex> lock(gds_mutex_);
  auto it = gds_handles_.find(fd);
  if (it != gds_handles_.end()) return it->second;  // cached, possibly nullptr
  // A zero-length RegisterFile just obtains (and ref-counts) the fd's handle;
  // the per-key ranges are built by BatchResolve.  An invalid ref means no file
  // engine is configured — cache nullptr so the fd is not probed again.
  void* handle = nullptr;
  if (registrar_ != nullptr) {
    TransferRef ref = registrar_->RegisterFile(fd, 0, 0);
    if (ref.IsFile()) handle = ref.gds_handle;
  }
  gds_handles_[fd] = handle;
  return handle;
}

void SsdBackend::DropGdsHandle(int fd) {
  std::lock_guard<std::mutex> lock(gds_mutex_);
  auto it = gds_handles_.find(fd);
  if (it == gds_handles_.end()) return;
  if (it->second != nullptr && registrar_ != nullptr) {
    registrar_->Deregister(TransferRef::File(fd, 0, 0, it->second));
  }
  gds_handles_.erase(it);
}

// ---------------------------------------------------------------------------
//  Reaper
// ---------------------------------------------------------------------------

void SsdBackend::StartReaper() {
  bool expected = false;
  if (!reaper_running_.compare_exchange_strong(expected, true)) return;
  reaper_thread_ = std::thread([this] { ReaperLoop(); });
}

void SsdBackend::StopReaper() {
  if (!reaper_running_.exchange(false)) return;
  reaper_cv_.notify_all();
  if (reaper_thread_.joinable()) reaper_thread_.join();
}

void SsdBackend::ReaperLoop() {
  while (reaper_running_.load(std::memory_order_acquire)) {
    {
      std::unique_lock<std::mutex> lock(reaper_cv_mutex_);
      reaper_cv_.wait_for(lock, cfg_.reaper_interval,
                          [this] { return !reaper_running_.load(std::memory_order_acquire); });
    }
    if (!reaper_running_.load(std::memory_order_acquire)) break;
    ReaperSweep();
  }
}

// Returns what a gone borrower held: a writer that died between Allocate and
// Commit (its staging span, or its reserved record), and a reader whose lease
// has elapsed and whose holds are gone.
void SsdBackend::ReaperSweep() {
  const auto now = std::chrono::steady_clock::now();
  std::vector<PendingSlot> expired_records;
  std::unique_lock<std::mutex> lock(mutex_);

  for (auto it = pending_.begin(); it != pending_.end();) {
    if (it->second.deadline <= now) {
      MORI_UMBP_WARN("[SsdBackend] reaping expired slot {} (key '{}')", it->second.slot_id,
                     it->second.key);
      ReleaseStagingSpanLocked(it->second.span);
      if (it->second.record) {
        expired_records.push_back(std::move(it->second));
      } else {
        staging_expired_reclaims_.fetch_add(1, std::memory_order_relaxed);
      }
      it = pending_.erase(it);
    } else {
      ++it;
    }
  }

  ReclaimReadLeasesLocked(now);
  lock.unlock();
  for (const auto& slot : expired_records) ssd_->AbortReserved(slot.key, *slot.record);
}

size_t SsdBackend::ReclaimReadLeasesLocked(std::chrono::steady_clock::time_point now) {
  // A done stage whose span every reader has dropped.
  for (auto it = shared_stages_.begin(); it != shared_stages_.end();) {
    if (it->second->done && it->second->hold.expired()) {
      it = shared_stages_.erase(it);
    } else {
      ++it;
    }
  }
  const size_t returned = DrainReturnedSpansLocked();
  size_t reclaimed = 0;
  for (auto it = read_leases_.begin(); it != read_leases_.end();) {
    // use_count is exact here: holds are only copied under mutex_.
    if (it->second.expires_at <= now && it->second.hold.use_count() <= 1) {
      ReleaseStagingSpanLocked(it->second.span);
      it = read_leases_.erase(it);
      ++reclaimed;
    } else {
      ++it;
    }
  }
  for (size_t k = 0; k < extent_stages_.size();) {
    if (extent_stages_[k].hold.use_count() <= 1) {
      ReleaseStagingSpanLocked(extent_stages_[k].span);
      extent_stages_[k] = std::move(extent_stages_.back());
      extent_stages_.pop_back();
      ++reclaimed;
    } else {
      ++k;
    }
  }
  staging_expired_reclaims_.fetch_add(reclaimed, std::memory_order_relaxed);
  return returned + reclaimed;
}

std::unique_ptr<MediumBackend> MakeSsdBackend(SsdBackend::Config cfg) {
  return std::make_unique<SsdBackend>(std::move(cfg));
}

std::vector<MetricSample> SsdBackend::SampleMetrics() const {
  // Report drive and arena metrics here, leaving logical operations to InstrumentedBackend.
  std::vector<MetricSample> out;
  if (ssd_ == nullptr) return out;

  auto event = [&out](const char* name, uint64_t v) {
    if (v == 0) return;
    out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL,
                               MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL_HELP,
                               {{"event", name}},
                               v});
  };
  auto bytes = [&out](const char* name, uint64_t v) {
    if (v == 0) return;
    out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_MEDIUM_BYTES_TOTAL,
                               MORI_UMBP_METRIC_BACKEND_MEDIUM_BYTES_TOTAL_HELP,
                               {{"event", name}},
                               v});
  };
  auto state = [&out](const char* name, uint64_t v) {
    out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_MEDIUM_STATE,
                               MORI_UMBP_METRIC_BACKEND_MEDIUM_STATE_HELP,
                               {{"state", name}},
                               v,
                               MetricKind::kGauge});
  };

  // Drive-level read outcomes.  These differ from the resolve counts the
  // decorator produces: a resolve that a single-flight merge served never
  // reached the drive, and a size_too_large never became a miss upstream.
  // They count PeerSsdManager batch entries, so a split read counts twice.
  event("device_read_ok", ssd_->ReadOk());
  event("device_read_not_found", ssd_->ReadNotFound());
  event("device_read_size_too_large", ssd_->ReadSizeTooLarge());
  event("device_read_error", ssd_->ReadError());

  // Single-flight: dup is the opportunity, merged is what was actually taken.
  // dup - merged flatlining at dup means coalescing is off or the merge window
  // is being missed, which is invisible from the read outcomes alone.
  event("single_flight_lead", ssd_->ReadLead());
  event("single_flight_dup", ssd_->ReadDup());
  event("single_flight_merged", ssd_->ReadMerged());

  // Evictions are counted by the decorator and the pool; only a delete the
  // drive refused is counted here.
  event("eviction_backend_failed", ssd_->EvictionBackendFailures());

  event("staging_slot_full_reject", slot_full_rejects_.load(std::memory_order_relaxed));
  // The put side of the same pressure: allocations refused for lack of a span.
  event("staging_put_full_reject", put_full_rejects_.load(std::memory_order_relaxed));
  event("staging_expired_reclaim", staging_expired_reclaims_.load(std::memory_order_relaxed));
  // Leases ended by their readers (ValidateReads with release) ahead of the timer.
  event("staging_reader_release", staging_reader_releases_.load(std::memory_order_relaxed));
  // Reads that staged only an extent (D1), and their bytes.
  event("extent_stage", extent_stages_total_.load(std::memory_order_relaxed));
  bytes("extent_stage", extent_stage_bytes_.load(std::memory_order_relaxed));
  event("extent_split", extent_splits_total_.load(std::memory_order_relaxed));
  bytes("extent_hole_skipped", extent_hole_bytes_.load(std::memory_order_relaxed));

  // Migrations: in place (file <-> DRAM through the file engine) or staged.
  event("migration_in_place", migrations_in_place_.load(std::memory_order_relaxed));
  event("migration_staged", migrations_staged_.load(std::memory_order_relaxed));
  event("write_in_place", ssd_->WritesInPlace());
  event("write_in_place_aborted", ssd_->WriteInPlaceAborts());

  // Bytes that actually crossed the device boundary, as opposed to the logical
  // bytes in mori_umbp_backend_bytes_total.  Reads exclude single-flight merges,
  // so this stays a true measure of device traffic.  device_read is loads only:
  // tier moves are in mori_umbp_client_tier_move_read_bytes_total, so the two add up.
  bytes("device_write", ssd_->CopyBytes());
  bytes("device_read", ssd_->ReadBytes());

  // Disk comes back a whole segment file at a time; capacity used counts dead
  // records too, so live_bytes says how much of it still holds keys.
  const TierSpaceStats space = ssd_->SpaceStats();
  event("segment_deleted", space.files_deleted);
  bytes("segment_deleted", space.bytes_deleted);
  event("segment_no_room", space.no_room);
  state("live_bytes", space.live_bytes);
  state("segment_files", space.files);
  // offset_allocator layout: per-key reclaim, so fragmentation is the thing to watch.
  state("offset_allocator_allocated_bytes", space.allocated_bytes);
  state("offset_allocator_largest_free_bytes", space.largest_free_bytes);
  state("offset_allocator_contiguous_need_bytes", ssd_->ContiguousNeedBytes());
  state("offset_allocator_padding_bytes", space.padding_bytes);
  event("offset_allocator_node_limit_refusals", space.node_limit_refusals);

  state("staging_pages_in_use", staging_pages_in_use_.load(std::memory_order_relaxed));
  state("staging_pages_peak", staging_pages_peak_.load(std::memory_order_relaxed));
  state("staging_pages_total", cfg_.staging_pages);
  return out;
}

}  // namespace mori::umbp
