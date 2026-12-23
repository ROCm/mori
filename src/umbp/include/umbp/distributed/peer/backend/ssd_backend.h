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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "umbp/distributed/config.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/peer/ssd/peer_ssd_manager.h"

namespace mori::umbp {

// SSD as a MediumBackend.  Bytes reach the drive one of two ways:
//   * in place, through a File TransferRef that a local file engine moves
//     (PosixEngine for tier migrations, GdsEngine for reads into the GPU);
//   * through the staging arena, registered host DRAM a remote peer can RDMA:
//     Allocate lends pages and Commit writes them out; Resolve fills pages under
//     a read lease (a remote reader) or a hold (a local one, see ResolveReader).
//     A remote batch is staged all or nothing: kBusy while the arena is full,
//     kFailed if it can never fit.  A local batch is staged up to half the
//     arena and the rest is kBusy.  A key's pages are one contiguous run of the
//     arena.  A staged page goes back once its lease has expired and no hold is
//     left: at the next reaper sweep, or at once when the arena is short.
class SsdBackend : public MediumBackend {
 public:
  struct Config {
    // All backends on this peer must agree on page size for mixed batches.
    uint64_t page_size = 2ULL * 1024 * 1024;

    uint32_t staging_pages = 64;

    // Use huge pages for the arena when available and fall back to 4 KiB pages.
    bool staging_use_hugepages = false;
    uint64_t staging_hugepage_size = 2ULL * 1024 * 1024;

    PeerSsdConfig ssd;

    std::chrono::milliseconds pending_ttl{30000};
    std::chrono::milliseconds read_lease_ttl{3000};
    std::chrono::milliseconds reaper_interval{200};
  };

  explicit SsdBackend(Config cfg);
  SsdBackend(Config cfg, std::unique_ptr<PeerSsdManager> manager,
             std::unique_ptr<PageMemorySource> staging_source);
  ~SsdBackend() override;

  SsdBackend(const SsdBackend&) = delete;
  SsdBackend& operator=(const SsdBackend&) = delete;

  // ==================== MediumBackend ====================

  TierType Tier() const override { return TierType::SSD; }
  const char* Name() const override { return "SsdBackend"; }

  // Allocates + registers the staging arena, discards crash leftovers, and
  // starts the reaper.  Fails if the SSD tier itself could not be opened.
  bool Init(MemoryRegistrar* registrar) override;
  void Shutdown() override;

  // From the SSD tier, NOT from the staging arena: capacity is a statement
  // about what this node can hold for the cluster, and the staging arena holds
  // nothing across a Commit.
  TierCapacity Capacity() const override;
  uint64_t OwnedKeyCount() const override;

  // Forwarded to PeerSsdManager, which already emits TierType::SSD events and
  // whose header anticipated exactly this adapter.
  std::vector<KvEvent> DrainPendingEvents() override;
  std::vector<KvEvent> SnapshotOwnedKeys() const override;
  std::vector<KvEvent> SnapshotOwnedKeysForFullSync() override;

  void ClearLocal() override;
  void ClearFullSyncAcked() override;
  bool IsClearFullSyncPending() const override {
    return clear_full_sync_pending_.load(std::memory_order_acquire);
  }

  std::vector<AllocateResult> BatchAllocate(const std::vector<AllocateRequest>& entries) override;
  std::vector<CommitResult> BatchCommit(const std::vector<CommitRequest>& entries) override;
  bool BeginOwnerPull(uint64_t slot_id) override;
  CommitResult FinishOwnerPull(uint64_t slot_id, const std::string& key, bool copied) override;
  std::vector<bool> BatchAbort(const std::vector<uint64_t>& slot_ids) override;
  std::vector<ResolvedEntry> BatchResolve(
      const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs = false,
      ResolveReader reader = ResolveReader::kRemote,
      const std::vector<ObjectExtent>* extents = nullptr) override;
  bool AcquireMigrationRead(const std::string& key, ResolvedEntry* resolved,
                            bool allow_file_ref) override;
  void ReleaseMigrationRead(const std::string& key) override;
  bool Contains(const std::string& key) const override;
  // Checks the staging lease a remote reader read from, not the record on disk:
  // the reader's pages point into staging.
  std::vector<bool> BatchStillHolds(const std::vector<std::string>& keys,
                                    const std::vector<uint64_t>& generations) const override;
  // Also counts the reader out of each staging lease it names.  When the last
  // remote reader of a lease is out, the lease is expired on the spot, so the
  // span returns to the arena at the next reap or the next span search that
  // finds no room, not a full read_lease_ttl later.
  std::vector<bool> BatchFinishReads(const std::vector<std::string>& keys,
                                     const std::vector<uint64_t>& generations) override;
  std::vector<EvictResult> Evict(const std::vector<std::string>& keys) override;
  // The manager's order (the file tier's segment order, or its LRU) minus keys
  // a staged or migration read holds.
  std::vector<EvictionOffer> EvictionCandidates(size_t max_count) override;
  std::optional<std::chrono::milliseconds> ColdestIdle() const override;
  bool OwnsEvictionOrder() const override;
  size_t Touch(const std::vector<std::string>& keys) override;

  void SetAutoFlushHook(size_t threshold, std::function<void()> cb) override;

  // MediumBackend contract; forwarded to the manager that owns the outbox.
  void SetEventPublishing(bool enabled) override;

  // PeerSsdManager's read/eviction counters plus this class's own staging-arena
  // counters, as monotonic values.  PoolClient ships the deltas.
  std::vector<MetricSample> SampleMetrics() const override;

  uint64_t PageSize() const override { return cfg_.page_size; }
  // PageSize() is the staging page, which is not what the SSD charges.  The tier under
  // this medium says what it does: a segment file a record (prefix and padded value), an
  // SPDK device the value in whole blocks.
  uint64_t ChargedBytes(const std::string& key, uint64_t bytes) const override;
  // As the default, and with what each held key takes: the charge of its stored size.
  Holding GetHolding(const std::string& key) const override;
  std::vector<BufferMemoryDescBytes> AllBufferDescs() const override;

  size_t BufferCount() const override { return buffer_ref_.Valid() ? 1 : 0; }
  TransferRef BufferRef(uint32_t buffer_index) const override;

  // Test seam: run one reaper sweep synchronously without the thread.
  void RunReaperOnceForTest() { ReaperSweep(); }

 private:
  struct StagingSpan {
    uint32_t first_page = 0;
    uint32_t page_count = 0;
  };

  // A write in flight: a staging span, or a reserved file range (`record`)
  // that a local file engine fills directly.
  struct PendingSlot {
    uint64_t slot_id = 0;
    std::string key;
    StagingSpan span;
    uint64_t size = 0;
    std::chrono::steady_clock::time_point deadline;
    std::optional<RecordReservation> record;
    bool owner_pull = false;
    bool invalidated = false;  // Clear prevents publication but cannot stop a GPU write.

    bool Held() const { return deadline == std::chrono::steady_clock::time_point::max(); }
  };

  enum class Completion { kCommit, kPullSucceeded, kPullFailed };
  std::vector<CommitResult> CompleteSlots(const std::vector<CommitRequest>& entries,
                                          Completion completion);

  struct ReadLease {
    StagingSpan span;
    uint64_t size = 0;
    std::chrono::steady_clock::time_point expires_at;
    std::shared_ptr<const void> hold;  // copied into each kLocal hit
    // ResolvedEntry::generation for this staging span.  The span goes back to
    // the arena only with the lease, so a lease that still carries it still
    // holds the bytes a remote reader was told about.
    uint64_t generation = 0;
    // Remote resolve answers that named this lease and have not been finished
    // (BatchFinishReads).  Reaching 0 expires the lease early.  A reader that
    // never finishes leaves it above 0, and the lease to expires_at.
    uint32_t remote_readers = 0;
  };

  // A lease ClearLocal took while a local reader still held it; freed once
  // those holds are gone.
  struct ExtentStage {
    StagingSpan span;
    ObjectExtent window;
    std::shared_ptr<const void> hold;
  };

  // Spans handed back by their last hold, on their own lock so a reader never
  // waits on mutex_ to return one.
  struct ReturnedSpans {
    std::mutex mu;
    std::vector<StagingSpan> spans;
    std::atomic<size_t> count{0};
    void Return(StagingSpan span);
  };

  // The hold on a span holding only object bytes `window` (D1): it goes back
  // when the last reader drops it.
  struct ExtentHold {
    ExtentHold(std::shared_ptr<ReturnedSpans> to, StagingSpan s) : sink(std::move(to)), span(s) {}
    ~ExtentHold() { sink->Return(span); }
    std::shared_ptr<ReturnedSpans> sink;
    StagingSpan span;
  };
  static constexpr uint64_t kExtentAlign = 4096;  // the SSD record alignment
  // Smallest aligned hole worth a second read.  The crossover depends on the
  // drive layout; re-measure before changing it.
  // 0: splitting is off unless UMBP_SSD_EXTENT_SPLIT_MIN_GAP turns it on (256 KiB
  // is the suggested value; see runtime-env-vars.md).
  static constexpr uint64_t kDefaultExtentSplitMinGap = 0;

  // One local staged read of a key (+ window) that other local resolves of the
  // same bytes join instead of staging their own copy: the TP ranks of a
  // replicated-KV model ask for identical extents at once.  Guarded by mutex_.
  class SharedStage {
   public:
    // `entry` must stay put until Wait returns.
    void Join(ResolvedEntry* entry) { joiners_.push_back(entry); }
    // Hands every joiner the outcome and a hold; true if later resolves may still attach.
    bool Finish(ResolveOutcome outcome, StagingSpan staged, uint64_t object_size,
                ObjectExtent staged_window, const std::shared_ptr<const void>& reader_hold);
    // False on timeout: `entry` gets kBusy and stops being a joiner.
    bool Wait(std::unique_lock<std::mutex>& lock, ResolvedEntry* entry);

    bool done = false;
    StagingSpan span;  // a done extent's, for late joiners
    uint64_t size = 0;
    ObjectExtent window;
    std::weak_ptr<const void> hold;  // joinable while any reader still holds it

   private:
    std::condition_variable cv_;
    std::vector<ResolvedEntry*> joiners_;  // in waiting calls' results
  };
  static constexpr std::chrono::seconds kJoinWait{30};

  // The window to stage for `want`: aligned outward and clamped to `size`, with
  // its hole aligned inward and kept only if at least extent_split_min_gap_.
  // length 0: `want` is not inside the object.
  ObjectExtent SplitWindowFor(const ObjectExtent& want, uint64_t size) const;

  // Caller MUST hold mutex_.  A zero-length result means no contiguous run of
  // the requested size is currently available, even after reclaiming leases.
  StagingSpan AcquireStagingSpanLocked(uint32_t page_count);
  void ReleaseStagingSpanLocked(StagingSpan span);
  // Caller MUST hold mutex_.  Frees every returned span, every read lease that
  // has expired and has no hold left, and every extent stage with no hold left;
  // returns how many.
  size_t ReclaimReadLeasesLocked(std::chrono::steady_clock::time_point now);
  // Caller MUST hold mutex_.  Frees the spans in returned_; returns how many.
  size_t DrainReturnedSpansLocked();

  // Local address of a staging page.  Valid after Init.
  void* StagingPagePtr(uint32_t page_index) const;

  // hipFile handle for a segment fd, obtained lazily from the registrar's file
  // engine (GdsEngine) and shared by every key on that segment.  Returns nullptr
  // when no file engine is configured; that result is cached so a fd is probed
  // at most once.  Deregistered in Shutdown, or when the tier deletes the
  // segment (DropGdsHandle), before the fd number can be reused.
  void* GdsHandleForFd(int fd);
  void DropGdsHandle(int fd);

  // Caller MUST hold mutex_.  Bumps the unshipped-event count and fires the
  // auto-flush hook once it crosses the threshold.
  void NoteEventQueuedLocked();

  void StartReaper();
  void StopReaper();
  void ReaperLoop();
  void ReaperSweep();

  Config cfg_;

  mutable std::mutex mutex_;

  std::unique_ptr<PeerSsdManager> ssd_;

  // The staging arena: ONE host buffer of staging_pages * page_size, so every
  // page is contiguous (PrepareRead's requirement) and one registration covers
  // the lot.  buffer_index is therefore always 0.
  std::unique_ptr<PageMemorySource> staging_source_;
  void* staging_base_ = nullptr;
  uint64_t staging_size_ = 0;
  TransferRef buffer_ref_;
  std::vector<uint8_t> buffer_desc_;
  std::vector<bool> staging_page_used_;
  uint32_t staging_cursor_ = 0;  // next-fit: where the last span search stopped
  std::shared_ptr<ReturnedSpans> returned_ = std::make_shared<ReturnedSpans>();

  std::unordered_map<uint64_t, PendingSlot> pending_;
  std::unordered_map<std::string, ReadLease> read_leases_;
  std::unordered_map<std::string, ReadLease> migration_reads_;
  std::vector<ExtentStage> extent_stages_;
  // Key (+ window) -> its local staged read: in flight, or an extent still held.
  std::unordered_map<std::string, std::shared_ptr<SharedStage>> shared_stages_;
  bool extent_staging_ = false;  // set at Init (UMBP_SSD_EXTENT_STAGING)
  // 0 disables splitting; otherwise at least kExtentAlign.  Set at Init
  // (UMBP_SSD_EXTENT_SPLIT_MIN_GAP).
  uint64_t extent_split_min_gap_ = kDefaultExtentSplitMinGap;

  // Opt-in switch (UMBP_ENABLE_GDS=1): route SSD reads of O_DIRECT records
  // through the file->GPU GdsEngine instead of the staging arena.  Off by
  // default even when the build has hipfile and a GdsEngine is registered;
  // correctness never depends on it (hipfile's own compat mode already covers
  // fastpath misses), so an unset switch keeps every read on the staging path.
  // A conservative default; read once at Init.
  bool gds_enabled_ = false;

  // GDS file handles by segment fd (see GdsHandleForFd).  On its own lock, off
  // mutex_, so a resolve holding mutex_ can register a handle without widening
  // what mutex_ guards.
  std::mutex gds_mutex_;
  std::unordered_map<int, void*> gds_handles_;

  size_t unshipped_events_ = 0;
  size_t auto_flush_threshold_ = SIZE_MAX;
  std::function<void()> auto_flush_cb_;

  std::atomic<uint64_t> next_slot_id_{1};
  std::atomic<bool> clear_full_sync_pending_{false};

  // Staging-arena observability.  Relaxed atomics, never correctness state.
  // slot_full_rejects_ is the one to watch: it counts resolve batches that
  // returned BUSY because the arena was temporarily full.
  std::atomic<uint64_t> slot_full_rejects_{0};
  // Puts refused because the arena had no span for them.  The master routes
  // the next put the same way, so without this a full arena fails puts silently.
  std::atomic<uint64_t> put_full_rejects_{0};
  std::atomic<uint64_t> staging_expired_reclaims_{0};
  // Leases their last remote reader ended before the timer did.
  std::atomic<uint64_t> staging_reader_releases_{0};
  std::atomic<uint64_t> extent_stages_total_{0};  // extent-scoped device reads
  std::atomic<uint64_t> extent_stage_bytes_{0};   // their staged bytes
  std::atomic<uint64_t> extent_splits_total_{0};  // extent stages read as two windows
  std::atomic<uint64_t> extent_hole_bytes_{0};    // bytes those splits did not read
  // Migration pins (a source read, or a target after commit): file range or staging.
  std::atomic<uint64_t> migrations_in_place_{0};
  std::atomic<uint64_t> migrations_staged_{0};
  // Live arena occupancy, mirrored out of staging_page_used_ so SampleMetrics
  // can read it without taking mutex_ (the metrics tick must never contend with
  // a read).
  std::atomic<uint64_t> staging_pages_in_use_{0};
  std::atomic<uint64_t> staging_pages_peak_{0};  // written under mutex_
  bool initialized_ = false;
  MemoryRegistrar* registrar_ = nullptr;

  std::thread reaper_thread_;
  std::atomic<bool> reaper_running_{false};
  std::mutex reaper_cv_mutex_;
  std::condition_variable reaper_cv_;
};

std::unique_ptr<MediumBackend> MakeSsdBackend(SsdBackend::Config cfg);

}  // namespace mori::umbp
