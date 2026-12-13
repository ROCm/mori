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
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "mori/io/engine.hpp"
#include "umbp/common/config.h"
#include "umbp/common/device_checksum.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/peer/backend/page_pool.h"
#include "umbp/distributed/peer/backend/peer_page_allocator.h"
#include "umbp/distributed/types.h"
#include "umbp/local/host_mem_allocator.h"

namespace mori::umbp {

// ---------------------------------------------------------------------------
//  PageMemorySource — the ONE medium-specific part of a paged backend
//
//  PageBackend's class comment has always claimed it serves "DRAM or HBM", and
//  everything below the ownership line genuinely was medium-agnostic: the
//  bitmap allocator, slot lifecycle, event outbox, reaper, read leases and copy
//  pins never look at the tier.  But Init/Shutdown/BuildBufferRefs hardcoded
//  HostMemAllocator, MemoryLocationType::CPU and device=-1, so the claim did not
//  survive contact with an actual second medium.
//
//  This interface is that hardcoding, lifted.  It holds exactly the three things
//  that differ per medium, and nothing else:
//    * how the pool is allocated and released
//    * the location type a descriptor cannot recover
//    * the device a descriptor cannot recover
//
//  This is the same rule the MediumBackend header states for the backend/
//  transfer split, applied one level down: registration is the conversion from
//  medium-specific to medium-agnostic, and belongs to whoever allocated.  A
//  PageMemorySource is "whoever allocated"; PageBackend is everything after.
//
//  Adding a paged medium is therefore implementing FIVE methods, not
//  reimplementing MediumBackend's twenty-three.
class PageMemorySource {
 public:
  virtual ~PageMemorySource() = default;

  PageMemorySource(const PageMemorySource&) = delete;
  PageMemorySource& operator=(const PageMemorySource&) = delete;

  struct Buffer {
    void* base = nullptr;
    // Usable size.  May EXCEED the requested size (host hugepage rounding) —
    // PageBackend publishes this, not the request, so the extra is allocatable.
    uint64_t size = 0;
    // Size of the pages backing the buffer (4 KiB, or the hugepage size).  NIC
    // registrations start on these pages.  0 = unknown: never split.
    uint64_t backing_page_size = 0;
  };

  // Allocate one buffer per entry of `sizes`, appending to `out`.  All or
  // nothing: on failure the implementation must release whatever it took in
  // this call and return false, leaving `out` untouched.  Zero-sized entries
  // are skipped, so `out` may be shorter than `sizes`.
  virtual bool Allocate(const std::vector<uint64_t>& sizes, std::vector<Buffer>* out) = 0;

  // Free everything Allocate handed out.  Idempotent; must tolerate being
  // called after a failed Allocate and without one.
  virtual void Release() = 0;

  // The facts a descriptor cannot recover, supplied to RegisterMemory and
  // mirrored into every TransferRef this backend publishes.
  virtual mori::io::MemoryLocationType LocationType() const = 0;
  virtual int Device() const = 0;

  // True iff the host may read the bytes at these buffers' bases, which is what
  // checksumming them at commit and on resolve takes.  Not implied by
  // LocationType: a simulated pool is CPU-typed address space with no bytes.
  virtual bool HostReadable() const = 0;

  // ObjectChecksum (umbp/common/checksum.h) of objects whose values sit in this
  // medium's buffers when the host cannot read them (HostReadable false),
  // computed where the bytes are; each value as its pieces in object order.
  // False when this medium cannot: those objects are then served unverified.
  virtual bool ObjectChecksums(const std::vector<const std::string*>& /*keys*/,
                               const std::vector<std::vector<DeviceChecksumPiece>>& /*values*/,
                               std::vector<uint32_t>* /*out*/) const {
    return false;
  }

  virtual const char* Name() const = 0;

 protected:
  PageMemorySource() = default;
};

// Host DRAM: anonymous or hugetlb pages via HostMemAllocator, optionally
// NUMA-bound and prefaulted.  loc=CPU, device=-1.  This is verbatim what
// PageBackend::Init used to do inline.
class HostPageMemorySource final : public PageMemorySource {
 public:
  struct Options {
    bool use_hugepages = false;
    uint64_t hugepage_size = 2ULL * 1024 * 1024;
    std::vector<int> numa_nodes;
    bool prefault = true;
    bool numa_strict = false;
    int prefault_threads = 0;
  };

  explicit HostPageMemorySource(Options opts) : opts_(opts) {}
  ~HostPageMemorySource() override { Release(); }

  bool Allocate(const std::vector<uint64_t>& sizes, std::vector<Buffer>* out) override;
  void Release() override;

  mori::io::MemoryLocationType LocationType() const override {
    return mori::io::MemoryLocationType::CPU;
  }
  int Device() const override { return -1; }
  bool HostReadable() const override { return true; }
  const char* Name() const override { return "HostPageMemorySource"; }

 private:
  Options opts_;
  std::vector<HostBufferHandle> handles_;
};

// One medium's (DRAM or HBM) peer-owned allocator + key map.  One instance ==
// one medium: the tier is the identity of the object (design doc §3), which is
// why no method below takes a TierType — PeerDramAllocator's internal
// map<TierType, ...> is gone, relocated to BackendRegistry (one PageBackend
// instance per registry entry).
//
// In the master-as-advisor design, this object is the canonical owner of
// every per-key page set on the local node — master's GlobalBlockIndex is a
// downstream projection of the events this object emits.
//
// Lifecycle of a Put on this peer:
//   1. Allocate(size) -> AllocateResult { slot_id, pages, ... }
//   2. (Writer RDMAs into the slot's pages.)
//   3. Commit(slot_id, key) -> moves pending -> owned, queues an ADD event.
//      OR Abort(slot_id) -> drops pending; no event.
// If the writer dies between (1) and (3), the reaper drops the pending
// slot at `pending_ttl` and no event is ever emitted.
//
// Lifecycle of an Evict (master-driven):
//   1. Master sends EvictKey(keys[]) — handled by the peer service.
//   2. Peer service calls Evict(keys) here.
//   3. For each key actually freed, a REMOVE event is queued.
//   4. Heartbeat ships the REMOVE events and master drops the index entry.
//
// MediumBackend is the only base: the Phase 2 transitional second base
// (OwnedLocationSource) is gone, along with the type itself — MasterClient now
// consumes BackendRegistry directly and MediumBackend carries the heartbeat
// event contract (design doc §3, "this interface absorbs the existing
// OwnedLocationSource").
class PageBackend : public MediumBackend {
 public:
  // Buffers already known (bases/descs supplied by the caller at
  // construction).  Used directly by tests that want to exercise the
  // allocator's bookkeeping without a real TransferEngine/IOEngine —
  // Init() on an instance built this way is a no-op success (already
  // configured).  Production backends use the OwnershipConfig constructor
  // below instead, so no buffer pointer ever crosses PoolClientConfig
  // (design doc §1 item 4 / Phase 2b).
  struct TierConfig {
    std::vector<uint64_t> buffer_sizes;
    std::vector<std::vector<uint8_t>> buffer_descs;  // packed mori::io::MemoryDesc bytes
    // Local host base pointer of each buffer (same order as buffer_sizes);
    // may be empty when the buffers are not addressable here.
    std::vector<void*> buffer_bases;
  };

  // Ownership config: sizes only.  Init(TransferEngine*) self-allocates one
  // HostMemAllocator buffer per entry and registers it with the engine —
  // PageBackend is the allocator now, not a bookkeeper over memory handed to
  // it from outside (design doc §1 item 4).
  struct OwnershipConfig {
    std::vector<uint64_t> buffer_sizes;
    bool use_hugepages = false;
    uint64_t hugepage_size = 2ULL * 1024 * 1024;
    std::vector<int> numa_nodes;
    bool prefault = true;
    bool numa_strict = false;
    int prefault_threads = 0;
    // Largest region of a buffer registered with the NIC as one memory region
    // (UMBP_DRAM_MAX_MR_BYTES); a bigger buffer is registered in several,
    // each its own allocator buffer on the same NUMA node.  0 = no limit.
    uint64_t max_mr_bytes = kDefaultDramMaxMrBytes;
  };

  // `pending_ttl` is the only TTL in the system.  After this elapses
  // without a matching Commit / Abort, the reaper frees the slot's
  // pages.  `read_lease_ttl` is how long a single Resolve protects its
  // key from concurrent Evict.  `reaper_interval` is the wakeup cadence
  // for sweeping expired pendings and read leases.
  PageBackend(TierType tier, uint64_t page_size, TierConfig cfg,
              std::chrono::milliseconds pending_ttl,
              std::chrono::milliseconds read_lease_ttl = std::chrono::milliseconds{500},
              std::chrono::milliseconds reaper_interval = std::chrono::milliseconds{200});

  // Production constructor: no memory yet.  Init(TransferEngine*) performs
  // the actual self-allocation + registration.  Sugar for the
  // PageMemorySource constructor below with a HostPageMemorySource — kept so
  // existing DRAM call sites and their tests read unchanged.
  PageBackend(TierType tier, uint64_t page_size, OwnershipConfig ownership,
              std::chrono::milliseconds pending_ttl,
              std::chrono::milliseconds read_lease_ttl = std::chrono::milliseconds{500},
              std::chrono::milliseconds reaper_interval = std::chrono::milliseconds{200});

  // General production constructor: any medium, supplied as a PageMemorySource.
  // This is the one Init() actually works against; the OwnershipConfig overload
  // funnels into it, so DRAM and HBM share a single allocation/registration
  // path rather than two that must be kept in step.
  // NUMA labels steer the allocator; the source owns physical binding.
  PageBackend(TierType tier, uint64_t page_size, std::unique_ptr<PageMemorySource> source,
              std::vector<uint64_t> buffer_sizes, std::chrono::milliseconds pending_ttl,
              std::chrono::milliseconds read_lease_ttl = std::chrono::milliseconds{500},
              std::chrono::milliseconds reaper_interval = std::chrono::milliseconds{200},
              uint64_t max_mr_bytes = kDefaultDramMaxMrBytes, std::vector<int> numa_nodes = {});

  ~PageBackend() override;

  PageBackend(const PageBackend&) = delete;
  PageBackend& operator=(const PageBackend&) = delete;

  // ==================== MediumBackend ====================

  TierType Tier() const override { return tier_; }
  const char* Name() const override { return "PageBackend"; }

  // No-op success if constructed with a pre-built TierConfig (already
  // configured; the caller drives the reaper itself via RunReaperOnceForTest).
  // Otherwise self-allocates OwnershipConfig::buffer_sizes via HostMemAllocator,
  // registers each buffer with `registrar`, and starts the reaper — a backend
  // is fully live when Init returns, so no caller has to know it has a reaper.
  bool Init(MemoryRegistrar* registrar) override;
  void Shutdown() override;

  TierCapacity Capacity() const override;
  uint64_t OwnedKeyCount() const override;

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
  CommitResult FinishOwnerPull(uint64_t slot_id, const std::string& key, bool copied,
                               std::optional<uint32_t> expected_checksum = {}) override;
  std::vector<bool> BatchAbort(const std::vector<uint64_t>& slot_ids) override;
  std::vector<ResolvedEntry> BatchResolve(
      const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs = false,
      ResolveReader reader = ResolveReader::kRemote,
      const std::vector<ObjectExtent>* extents = nullptr) override;
  bool AcquireMigrationRead(const std::string& key, ResolvedEntry* resolved,
                            bool allow_file_ref) override;
  void ReleaseMigrationRead(const std::string& key) override;
  bool Contains(const std::string& key) const override;
  std::vector<bool> BatchContains(const std::vector<std::string>& keys) const override;
  std::vector<bool> BatchStillHolds(const std::vector<std::string>& keys,
                                    const std::vector<uint64_t>& generations) const override;
  std::vector<CopyCheck> VerifyCopies(const std::vector<std::string>& keys,
                                      const std::vector<uint64_t>& generations) override;
  std::vector<EvictResult> Evict(const std::vector<std::string>& keys) override;

  uint64_t PageSize() const override { return page_size_; }

  // Checksum counts: objects committed with a checksum, commits that failed
  // it, and what VerifyCopies found.
  std::vector<MetricSample> SampleMetrics() const override;
  std::vector<BufferMemoryDescBytes> AllBufferDescs() const override;

  size_t BufferCount() const override { return buffer_refs_.size(); }
  TransferRef BufferRef(uint32_t buffer_index) const override;

  // ==================== Single-key convenience ====================
  // NOT part of MediumBackend (design doc §3: "single-key Allocate/Commit/
  // Abort/Resolve — the single-key RPCs are served by one-element batches").
  // Kept as dedicated (non-wrapping) methods for the hot single-key path in
  // PoolClient/PeerServiceServer — same shape as before, minus the tier
  // parameter.  `descs` is left empty on the AllocateResult/ResolvedEntry
  // returned here; callers that need descs call BufferDescsForPages
  // separately (mirrors pre-refactor behavior).

  AllocateResult Allocate(const std::string& key, uint64_t size);
  bool Commit(uint64_t slot_id, const std::string& key, uint64_t& bytes_committed);
  bool Abort(uint64_t slot_id);
  ResolvedEntry Resolve(const std::string& key);

  uint64_t PendingTtlMs() const { return static_cast<uint64_t>(pending_ttl_.count()); }

  // Returns the deduplicated, ascending-by-buffer_index list of descs
  // referenced by `pages`.
  std::vector<BufferMemoryDescBytes> BufferDescsForPages(
      const std::vector<PageLocation>& pages) const;

  // ==================== Heartbeat auto-flush ====================

  // MediumBackend contract.  The hook is invoked while the allocator lock is
  // held, so `cb` must not re-enter this object.  `threshold` should be >= 1.
  void SetAutoFlushHook(size_t threshold, std::function<void()> cb) override;

  // MediumBackend contract.  False stops queueing ADD/REMOVE and drops
  // whatever is already queued: with no master nothing drains the outbox, so
  // keeping one is a leak of one event per put.
  void SetEventPublishing(bool enabled) override;

  // ==================== Eviction ordering ====================
  // An LRU of owned keys (Commit inserts, Resolve and Touch renew), kept only after
  // TrackEvictionOrder().  Candidates skip what Evict() would refuse.
  void TrackEvictionOrder() override;
  std::vector<EvictionOffer> EvictionCandidates(size_t max_count) override;

  // Moves held keys to the recent end of the order, as a read would, without
  // the read's lease.  0 until TrackEvictionOrder().
  size_t Touch(const std::vector<std::string>& keys) override;
  std::vector<bool> Lease(const std::vector<std::string>& keys,
                          std::chrono::milliseconds ttl) override;

  // ==================== Reaper ====================

  // Test seam: run one reaper sweep synchronously without the thread.
  void RunReaperOnceForTest() { ReaperSweep(); }

 private:
  // Lifecycle is owned by Init/Shutdown, not by the caller.  Both are
  // idempotent.
  void StartReaper();
  void StopReaper();

  struct PendingSlot {
    uint64_t slot_id = 0;
    std::vector<PageLocation> pages;
    uint64_t size = 0;
    std::chrono::steady_clock::time_point deadline;
    // Snapshot of allocator_generation_ at Allocate().  Commit() rejects
    // slots whose generation no longer matches the current.
    uint64_t generation = 0;
    bool owner_pull = false;  // Held until copy completion is confirmed, never by TTL.
  };

  struct OwnedSlot {
    std::vector<PageLocation> pages;
    uint64_t size = 0;
    // Eviction fence, renewed by every Resolve.  Lives here rather than in a
    // map keyed by the same string, which cost a second hash of a ~128-byte
    // key per resolve.  Zero means no lease.
    //
    // Atomic, and stored as a steady_clock nanosecond count rather than a
    // time_point, because the resolve paths renew it under a SHARED lock:
    // many readers may renew the same key at once.  Renewal is a CAS-max
    // (RenewLeaseAtomic) so a slower thread can never shorten a lease another
    // thread already extended.
    std::atomic<int64_t> read_lease_ns{0};
    // Copied into every kLocal hit; a reader still has it while use_count() > 1.
    // Made at commit, so the shared-lock resolve path only copies it.
    std::shared_ptr<const void> hold;
    // ResolvedEntry::generation for these pages.  Stamped at commit; the pages
    // are freed only with the slot (Evict, ClearLocal), so a slot that still
    // carries it still holds the bytes a remote reader was told about.
    uint64_t generation = 0;
    // Position in lru_, valid only while in_lru is true (order tracked).
    // Held here for the same reason as the lease: the alternative is a second
    // map keyed by the same string.
    //
    // GUARDED BY lru_mutex_, not mutex_ -- the resolve paths touch the LRU
    // while holding only a shared lock on mutex_.
    std::list<std::string>::iterator lru_it{};
    bool in_lru = false;
    // ObjectChecksum(key, value), taken at commit.  Empty when verification was
    // off at commit or the pages cannot be read from the host: the copy is then
    // served unverified.
    std::optional<uint32_t> checksum;

    // std::atomic is neither copyable nor movable, but OwnedSlot is stored by
    // value in owned_ and moved into place on commit, so the moves are spelled
    // out.  Relaxed is enough: the map slot is exclusively owned at this point.
    OwnedSlot() = default;
    OwnedSlot(OwnedSlot&& other) noexcept
        : pages(std::move(other.pages)),
          size(other.size),
          read_lease_ns(other.read_lease_ns.load(std::memory_order_relaxed)),
          hold(std::move(other.hold)),
          generation(other.generation),
          lru_it(other.lru_it),
          in_lru(other.in_lru),
          checksum(other.checksum) {}
    OwnedSlot& operator=(OwnedSlot&& other) noexcept {
      if (this == &other) return *this;
      pages = std::move(other.pages);
      size = other.size;
      read_lease_ns.store(other.read_lease_ns.load(std::memory_order_relaxed),
                          std::memory_order_relaxed);
      hold = std::move(other.hold);
      generation = other.generation;
      lru_it = other.lru_it;
      in_lru = other.in_lru;
      checksum = other.checksum;
      return *this;
    }
    OwnedSlot(const OwnedSlot&) = delete;
    OwnedSlot& operator=(const OwnedSlot&) = delete;
  };

  // steady_clock <-> the atomic lease representation.
  static int64_t SteadyNs(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
  }
  // Extend `slot`'s lease to `deadline_ns` without ever shortening it.  Safe
  // under a shared lock; concurrent renewals settle on the latest deadline.
  static void RenewLeaseAtomic(OwnedSlot& slot, int64_t deadline_ns) {
    int64_t current = slot.read_lease_ns.load(std::memory_order_relaxed);
    while (current < deadline_ns &&
           !slot.read_lease_ns.compare_exchange_weak(
               current, deadline_ns, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
  }

  AllocateResult AllocateLocked(const std::string& key, uint64_t size,
                                int preferred_numa_node = -1);
  // `expected` is what the writer says the bytes are (CommitRequest), and
  // becomes the object's stored checksum; `checksum` what ChecksumPendingSlots
  // took over what landed.  A mismatch drops the slot and publishes nothing.
  bool CommitLocked(uint64_t slot_id, const std::string& key, uint64_t& bytes_committed,
                    std::optional<uint32_t> checksum = std::nullopt,
                    std::optional<uint32_t> expected = std::nullopt);

  // ---- integrity ----
  //
  // No switch here: the writer decides.  An object committed with an expected
  // checksum is checked against what landed and stored with it; one without is
  // stored without.  Reads are checked by their reader, or by VerifyCopies.

  // ObjectChecksum of each object: keys[i]'s value is the first sizes[i] bytes
  // of *pages[i], in object order.  Host-readable buffers are read here; any
  // others go to the medium (PageMemorySource::ObjectChecksums) as one batch.
  // Empty for an object that cannot be checksummed.  Reads the pages without
  // the lock: the caller must hold them still, as a pending slot, a hold, a
  // lease or a pin does.
  std::vector<std::optional<uint32_t>> ChecksumObjects(
      const std::vector<const std::string*>& keys,
      const std::vector<const std::vector<PageLocation>*>& pages,
      const std::vector<uint64_t>& sizes) const;
  std::optional<uint32_t> ChecksumPages(const std::string& key,
                                        const std::vector<PageLocation>& pages,
                                        uint64_t size) const;
  // This medium's bytes can be checksummed somewhere.
  bool CanChecksum() const;

  // The checksum of what landed in each slot of `slot_ids`, taken outside the
  // lock.  Parallel to `slot_ids`; empty for an unknown slot.
  std::vector<std::optional<uint32_t>> ChecksumPendingSlots(
      const std::vector<uint64_t>& slot_ids, const std::vector<std::string>& keys) const;

  // Caller MUST hold `mutex_` exclusively.  Withdraw the copy of `key` stamped
  // `generation`: it stops resolving at once and a REMOVE goes to the master,
  // but its pages are freed only once no lease, local reader or migration pin
  // still covers them.  Evict() would refuse exactly those, which is why a bad
  // copy is not evicted.  False if that copy is already gone.
  bool QuarantineLocked(const std::string& key, uint64_t generation);

  // Free `pages` now if nothing still reads them, else defer them to the reaper.
  // Caller MUST hold `mutex_` exclusively.
  void FreeOrDeferLocked(const std::string& key, std::vector<PageLocation> pages,
                         int64_t lease_ns, std::shared_ptr<const void> hold,
                         uint64_t pin_token);
  bool AbortLocked(uint64_t slot_id);

  // Single entry point for appending to the event outbox; when the outbox
  // reaches auto_flush_threshold_ it invokes auto_flush_cb_ (under the lock)
  // to wake the heartbeat.  Caller MUST hold `mutex_`.
  void QueueEventLocked(KvEvent event);

  // Build the full ADD list for every owned key.  Caller MUST hold `mutex_`.
  std::vector<KvEvent> SnapshotOwnedKeysLocked() const;

  // True iff `slot`'s read lease is still running or a local reader holds it.
  static bool HasActiveReadLeaseLocked(const OwnedSlot& slot,
                                       std::chrono::steady_clock::time_point now);

  // Caller MUST hold `mutex_`.  True iff `key` currently has an active copy
  // pin (protects its pages from eviction).
  bool HasActivePinLocked(const std::string& key) const;

  // Caller MUST hold `mutex_`.
  std::vector<BufferMemoryDescBytes> BuildBufferDescsLocked(
      const std::vector<PageLocation>& pages) const;

  // Build buffer_refs_ from the installed bases + descs.  Called once, from
  // InstallTierConfig.
  void BuildBufferRefs();

  // Install `cfg` as this backend's live buffers (used by both constructors:
  // directly for the TierConfig ctor, and from Init() after self-allocation
  // for the OwnershipConfig ctor).
  void InstallTierConfig(TierConfig cfg);

  // Region size for a buffer backed by `backing_page_size` pages: at most
  // max_mr_bytes_, in whole backing and allocator pages.  0 = do not split.
  uint64_t RegionBytes(uint64_t backing_page_size) const;

  void ReaperLoop();
  void ReaperSweep();

  // ---- eviction order (see TrackEvictionOrder) ----

  // Caller MUST hold `lru_mutex_`.  Move `key` to the MRU end, inserting it if
  // it is not yet tracked.  No-op until the order is tracked.
  void TouchLruLocked(const std::string& key, OwnedSlot& slot);

  // Caller MUST hold `lru_mutex_`.  Drop `key` from the LRU if tracked.
  void RemoveFromLruLocked(OwnedSlot& slot);

  // Self-locking wrappers for single-key callers.  Lock order is always
  // mutex_ -> lru_mutex_, never the reverse.
  void TouchLru(const std::string& key, OwnedSlot& slot);
  void RemoveFromLru(OwnedSlot& slot);

  // Owned pages held back at ClearLocal() by a read lease or a local reader.
  // Released by ReaperSweep() once release_at has passed and the hold is free.
  struct DeferredFree {
    std::string key;  // for debug log only.
    std::vector<PageLocation> pages;
    std::chrono::steady_clock::time_point release_at;
    std::shared_ptr<const void> hold;
    // Nonzero: a migration pinned these pages when they were withdrawn, and
    // they stay until pins_ no longer holds this token for the key.
    uint64_t pin_token = 0;
  };

  TierType tier_;
  std::vector<int> buffer_numa_nodes_;
  // Reader/writer, not exclusive: Resolve, BatchResolve and Contains are the
  // hot path of a 100%-hit restore and only read owned_/pending_, so they take
  // a shared lock and run concurrently.  Everything that mutates the index
  // (Allocate, Commit, Abort, Evict, pins, ClearLocal) takes it exclusively.
  // The two things the resolve paths still write -- the read lease and the LRU
  // position -- were moved off this lock: the lease is an atomic on the slot,
  // the LRU has lru_mutex_.
  mutable std::shared_mutex mutex_;
  uint64_t page_size_;
  std::chrono::milliseconds pending_ttl_;
  std::chrono::milliseconds read_lease_ttl_;
  std::chrono::milliseconds reaper_interval_;

  // Held as the interface, not the concrete bitmap: swapping the page-
  // allocation strategy is a one-line change at the two construction sites in
  // Init/InstallTierConfig, and nothing else in this class learns which pool
  // it got.  See page_pool.h.
  std::unique_ptr<PagePool> allocator_;
  std::vector<std::vector<uint8_t>> buffer_descs_;
  // Local host base pointer per buffer_index.
  std::vector<void*> buffer_bases_;
  // The same buffers as transfer endpoints, built once at InstallTierConfig so
  // BufferRef() costs an index rather than an msgpack unpack.  Immutable after
  // Init, hence readable without mutex_.
  std::vector<TransferRef> buffer_refs_;

  std::unordered_map<uint64_t, PendingSlot> pending_;
  std::unordered_map<std::string, OwnedSlot> owned_;
  std::vector<KvEvent> pending_events_;

  // Auto-flush state (see QueueEventLocked):
  size_t auto_flush_threshold_ = SIZE_MAX;  // events before a flush; default = never
  std::function<void()> auto_flush_cb_;     // set once at startup; wakes the heartbeat

  // Migration pins (AcquireMigrationRead): the pages stay until the
  // migration releases them.  The key stays an eviction candidate.
  struct PinState {
    uint64_t token = 0;
    std::chrono::steady_clock::time_point acquired_at;  // for long-running warning only
  };
  std::unordered_map<std::string, PinState> pins_;
  uint64_t next_pin_token_ = 1;

  std::vector<DeferredFree> deferred_frees_;

  // ---- eviction order (see TrackEvictionOrder) ----
  // Front = most recently committed, resolved or touched; back = eviction candidate.
  // Empty and unmaintained until track_eviction_order_.
  std::list<std::string> lru_;
  // Guards lru_ and the per-slot lru_it/in_lru fields.  Separate from mutex_
  // so a resolve can record an access while holding only a shared lock; the
  // critical section is a list splice, not a hash lookup plus a page-vector
  // copy.  Always taken after mutex_ when both are held.
  mutable std::mutex lru_mutex_;
  // Written under mutex_ held exclusively, read under it held shared or
  // exclusively -- every LRU touch already holds one or the other.
  bool track_eviction_order_ = false;

  // False stops QueueEventLocked from recording anything (no master to ship
  // to).  True is the cluster default.
  bool event_publishing_ = true;

  // Bumped by ClearLocal(); snapshotted into each PendingSlot.  Commit()
  // rejects pre-clear slots via mismatch.  Local-only.
  uint64_t allocator_generation_ = 0;
  uint64_t alloc_failures_ = 0;  // guarded by mutex_; samples the Allocate WARN

  std::atomic<uint64_t> next_slot_id_{1};

  // Set by ClearLocal(), cleared by ClearFullSyncAcked().  Gates Allocate()
  // so no new owned key appears between local clear and the first acked
  // full-sync empty heartbeat.
  std::atomic<bool> clear_full_sync_pending_{false};

  std::thread reaper_thread_;
  std::atomic<bool> reaper_running_{false};
  std::mutex reaper_cv_mutex_;
  std::condition_variable reaper_cv_;

  // ---- Ownership (only set by the self-allocating constructors) ----
  // Null for the pre-configured TierConfig constructor, which is handed buffers
  // it does not own.  Non-null for both production constructors, so Init() has
  // exactly one path regardless of medium.
  std::unique_ptr<PageMemorySource> source_;
  std::vector<uint64_t> source_buffer_sizes_;
  uint64_t max_mr_bytes_ = kDefaultDramMaxMrBytes;

  // Mirrored from source_ at construction (defaults suit the TierConfig ctor,
  // which is host memory by convention).  Read by BuildBufferRefs, which runs
  // for both constructors and so cannot reach through source_ unconditionally.
  mori::io::MemoryLocationType buffer_loc_ = mori::io::MemoryLocationType::CPU;
  int buffer_device_ = -1;

  // ---- integrity ----
  // PageMemorySource::HostReadable, mirrored like buffer_loc_.  The TierConfig
  // constructor's buffers are the caller's host memory.
  bool host_readable_ = true;
  std::atomic<uint64_t> checksum_put_{0};
  std::atomic<uint64_t> checksum_put_bytes_{0};
  std::atomic<uint64_t> checksum_commit_mismatch_{0};
  std::atomic<uint64_t> checksum_verify_ok_{0};
  std::atomic<uint64_t> checksum_verify_bytes_{0};
  std::atomic<uint64_t> checksum_verify_mismatch_{0};
  std::atomic<uint64_t> checksum_verify_unchecked_{0};
  std::atomic<uint64_t> checksum_move_source_mismatch_{0};

  bool owns_memory_ = false;  // true once Init() has self-allocated
  std::vector<TransferRef> owned_refs_;
  MemoryRegistrar* registrar_ = nullptr;  // non-owning; set at Init(), used at Shutdown()
};

// The one place a caller outside this file obtains a PageBackend.
//
// Phase 5 Rule A ("only one place may name a concrete backend") was blocked on
// PoolClient::Init needing LocalBufferViews() for the local memcpy path; Phase 6
// deleted that call, so construction can go through a factory returning the
// interface.  The class itself stays in this header because its unit tests
// drive the allocator bookkeeping directly through the TierConfig constructor —
// what matters for the acceptance test is that the PRODUCTION path names no
// concrete type, and it no longer does.
std::unique_ptr<MediumBackend> MakePageBackend(TierType tier, uint64_t page_size,
                                               PageBackend::OwnershipConfig ownership,
                                               std::chrono::milliseconds pending_ttl,
                                               std::chrono::milliseconds read_lease_ttl);

}  // namespace mori::umbp
