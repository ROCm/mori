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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "umbp/common/config.h"
#include "umbp/local/tiers/offset/offset_record_allocator.h"
#include "umbp/local/tiers/segment/segment_index.h"
#include "umbp/local/tiers/segment/segment_scanner.h"
#include "umbp/local/tiers/segment/segment_writer.h"
#include "umbp/local/tiers/tier_backend.h"
#include "umbp/storage/io/status.h"
#include "umbp/storage/io/storage_io_driver.h"

namespace mori::umbp {

// An append-only log of segment files.  A record is never rewritten in place;
// evicting a key only drops it from the index, so its bytes stay on disk until
// every record in its segment is gone and the segment file itself is deleted.
// Space therefore comes back a segment at a time, which is why:
//   * Capacity() and write admission count bytes on disk, dead records included;
//   * EvictionOrder() hands out whole segments' keys, emptiest and coldest
//     first (see segment::Index::EvictionOrder);
//   * a segment is deleted as soon as it is sealed, empty and has no read or
//     write in flight on its fd.
//
// One process at a time uses a directory: the tier holds a lock file in it for
// its whole life, and a second tier on the same directory fails to construct.
// A child that fork() makes closes the lock file, so it does not hold the lock.
// Thus a process that calls fork() without exec() and then ends the parent
// loses the lock.  Neither process holds it.
//
// ssd.layout_mode=OffsetAllocator swaps the log for one preallocated file per tier that
// is never sealed.  Each record sits at an OffsetAllocator allocation (the
// SpdkSsdTier scheme, #755).  The record format is the same.  What changes:
//   * evicting, overwriting or aborting a key frees its allocation once no read or
//     write holds it, so Capacity() counts allocated bytes.
//   * orders_eviction is false: any key frees its own bytes, so per-key LRU
//     (PeerSsdManager's) is the right order.
//   * the tier recovers nothing: every open starts empty.
class SSDTier : public TierBackend {
 public:
  // discard_existing unlinks the segments that a previous process left, without
  // scanning them.  Use it when the caller would discard them anyway.
  SSDTier(const std::string& dir, size_t capacity, const UMBPSsdConfig& ssd_config,
          bool discard_existing = false);
  ~SSDTier() override;

  SSDTier(const SSDTier&) = delete;
  SSDTier& operator=(const SSDTier&) = delete;

  bool Write(const std::string& key, const void* data, size_t size) override;
  bool WriteBatch(const std::vector<std::string>& keys, const std::vector<const void*>& data_ptrs,
                  const std::vector<size_t>& sizes) override;
  // Whole-value reads (BatchReadIntoPtr below calls ReadBatchIntoPtr).  A
  // destination must be host memory in any mode.  With direct I/O, an aligned
  // destination also receives every whole 4 KiB block of the value straight
  // from the disk, whatever the value's length (see DirectIoAlignedPrefix), so
  // it must be memory O_DIRECT can read into.  In any mode, a key that reads
  // false may have left part of its value, or bytes that failed the CRC check,
  // in its destination.
  bool ReadIntoPtr(const std::string& key, uintptr_t dst_ptr, size_t size) override;
  std::vector<bool> ReadBatchIntoPtr(const std::vector<std::string>& keys,
                                     const std::vector<uintptr_t>& dst_ptrs,
                                     const std::vector<size_t>& sizes) override;
  std::vector<bool> BatchWrite(const std::vector<std::string>& keys,
                               const std::vector<const void*>& data_ptrs,
                               const std::vector<size_t>& sizes) override;
  std::vector<bool> BatchReadIntoPtr(const std::vector<std::string>& keys,
                                     const std::vector<uintptr_t>& dst_ptrs,
                                     const std::vector<size_t>& sizes) override;
  // Scattered sub-object reads: each key supplies several disjoint
  // object-relative ranges, each with its own destination buffer.  The v3
  // layout makes this cheap -- a value is one contiguous, alignment-anchored
  // extent, so a range is just `value_offset + object_offset` handed to pread.
  //
  // CHECKSUMS ARE NOT VERIFIED HERE, whatever ssd.verify_crc says.  A record's
  // CRC covers the whole value, so a partial read has nothing to check itself
  // against; the alternative (per-block checksums) is a record-format change.
  // Whole-object reads keep verifying, so this narrows the guarantee only for
  // callers that opted into ranged I/O.
  std::vector<bool> ReadBatchRangesIntoPtr(
      const std::vector<std::string>& keys, const std::vector<std::vector<uintptr_t>>& dst_ptrs,
      const std::vector<std::vector<size_t>>& sizes,
      const std::vector<std::vector<size_t>>& src_offsets) override;
  bool Exists(const std::string& key) const override;
  bool Evict(const std::string& key) override;
  // {bytes on disk, capacity}: the segments' total size, not just live records.
  // offset_allocator layout: {bytes allocated, capacity}.
  std::pair<size_t, size_t> Capacity() const override;
  // offset_allocator layout: the size of the last refused record while no free
  // range can hold it (see offset::RecordAllocator::ContiguousNeedBytes()).  0 for the segment
  // layout.
  uint64_t ContiguousNeedBytes() const override;
  // offset_allocator layout: a record must fit in one free range, so this is
  // the largest free range.  A freed allocation that waits for the end of a
  // read lease is not free yet.  Segment layout: the free bytes.
  uint64_t LargestPlaceableBytes() const override;
  // A record: the prefix (header and key) and the padded value.
  uint64_t ChargedBytes(const std::string& key, size_t size) const override;
  void Clear() override;
  std::vector<char> Read(const std::string& key) override;
  TierCapabilities Capabilities() const override;
  std::string GetLRUKey() const override;
  std::vector<std::string> GetLRUCandidates(size_t max_candidates) const override;
  std::vector<EvictionHint> EvictionOrder(size_t max_keys) override;
  void Touch(const std::vector<std::string>& keys) override;
  void SetRetiredFileHook(std::function<void(int fd)> on_close,
                          std::chrono::milliseconds grace) override;

  TierSpaceStats SpaceStats() const override;
  // How long a new tier waits for the directory lock (default 10 s).  For tests.
  static void SetDirLockWaitForTest(std::chrono::milliseconds wait);
  // Runs each time a tier releases its directory lock, after the release.  For
  // tests: a fork() in the hook is a fork() by another thread at that time.
  static void SetDirLockReleaseHookForTest(void (*hook)());
  // Replaces flock() in the lock of the directory.  nullptr sets flock() again.
  // For tests: they make the lock fail as a filesystem without flock does.
  static void SetDirLockFlockForTest(int (*flock_fn)(int fd, int operation));
  // Segment size in effect: ssd.segment_size_bytes, capped for a small tier.
  uint64_t segment_size() const { return segment_size_; }
  std::optional<RecordLocation> LocateRecord(const std::string& key) override;

  // True when segment I/O is actually bypassing the page cache.  False if
  // direct I/O was never requested, or was requested and the probe failed.
  bool direct_io_active() const { return direct_io_; }
  bool native_async_io() const { return io_driver_->Capabilities().native_async; }

  // Calibration only: set before I/O with UMBP_SSD_TIMING=1. Reports batch
  // BatchWrite/ReadBatchIntoPtr payload work, including cleanup but excluding index/locks/planning.
  // Write batches must fit segment_size(), without the per-key fallback.
  void SetPayloadTimingObserver(std::function<void(uint64_t)> observer) {
    payload_timing_observer_ = std::move(observer);
  }

  // The uncommitted prefix goes down at reserve, so the log stays parseable and
  // the scanner skips the record until CommitRecord flips its flag.
  std::optional<RecordReservation> ReserveRecord(const std::string& key, size_t size) override;
  bool CommitRecord(const std::string& key, const RecordReservation& r) override;
  void AbortRecord(const std::string& key, const RecordReservation& r) override;

 private:
  bool offset_allocator_layout() const {
    return ssd_config_.layout_mode == UMBPSsdLayoutMode::OffsetAllocator;
  }
  bool ShouldSyncOnWrite() const {
    return ssd_config_.durability.mode == UMBPDurabilityMode::Strict;
  }
  int SegmentOpenFlags() const;
  // Empirical check that this directory's filesystem supports O_DIRECT at
  // kRecordAlign: opens a probe file, writes and reads back one aligned block.
  // Cheaper to trust than a reported capability, and it catches tmpfs/overlayfs
  // (which reject the open) as well as devices needing coarser alignment.
  bool ProbeDirectIo() const;

  // Makes sure the active segment can take `need_bytes`, rolling to a new one
  // if not.  A segment sealed by the roll that is already empty goes into
  // `doomed`.
  bool EnsureActiveSegment(size_t need_bytes, std::vector<segment::Meta>* doomed);
  bool RollActiveSegmentLocked();
  // A new segment is only opened while the filesystem still has a segment's
  // worth of free space, so a drive something else is filling fails writes
  // cleanly instead of with ENOSPC partway through a record.
  bool HasRoomForNewSegment() const;

  // If `segment_id` can be deleted, moves it from the index into `doomed`.  An
  // emptied active segment is rolled past first.
  void CollectReclaimableLocked(uint64_t segment_id, std::vector<segment::Meta>* doomed);
  // Drops the pins a read or write took, collecting segments that were waiting
  // only on them.
  void UnpinLocked(const std::vector<uint64_t>& pinned, std::vector<segment::Meta>* doomed);
  void ReleasePins(const std::vector<uint64_t>& pinned);
  // Unlinks the doomed segments and closes (or parks) their fds.  Runs without
  // mu_: deleting a multi-GiB file frees its extents, which takes milliseconds.
  void DisposeSegments(std::vector<segment::Meta>* doomed);
  // Closes a deleted segment's fd now, or after the retired-file grace.
  void RetireFd(int fd);
  // Closes parked fds whose grace has run out (all of them when `all`).
  void SweepGraveyard(bool all, bool run_hook = true) const;

  // Startup: take the directory lock, or throw if another tier holds it.
  void LockDir();
  // Startup: unlink every segment file in the directory, without a scan.
  void UnlinkSegmentFiles();
  // Reserves a record's space: the append cursor, or in the offset_allocator
  // layout an allocation from records_.
  bool ReserveLocked(const std::string& key, size_t size, segment::Meta* seg,
                     segment::PreparedRecord* pr);
  // Pins what a read or write of the record at `value_offset` in `segment_id`
  // uses outside mu_: its segment, or its allocation.  Notes it in `pinned`
  // for UnpinLocked.
  void PinLocked(uint64_t segment_id, uint64_t value_offset, std::vector<uint64_t>* pinned);
  // offset_allocator layout: opens (creating and fallocating) the tier's one file, as
  // segment 0, with an empty allocator.  Throws if the file cannot be opened or
  // preallocated: a tier without it could hold nothing.
  void OpenOffsetAllocatorFileLocked();
  // Makes `fd` (at `path`) segment 0 and gives it an empty records_.
  void InstallOffsetAllocatorFileLocked(int fd, const std::string& path);
  // Frees the allocation at `value_offset` if no key maps to it and no I/O holds
  // it.  Under a retired-file grace, it parks the allocation for the grace first,
  // since a zero-copy reader may still be reading it (see LocateRecord).
  void FreeAllocationIfDeadLocked(uint64_t value_offset);
  // Tells records_ if a key still maps to a record.  Caller holds mu_.
  offset::RecordAllocator::IsLive IsLiveLocked() const;

  // Startup: index every committed record already in the directory.
  bool ScanDiskLocked();
  // Startup repair: truncate each segment to the last record the scanner could
  // parse.  Removes records from an older kRecordVersion and torn tails, both of
  // which would otherwise make every subsequently appended record unreadable
  // after a restart.  No-op for a fully-parsed segment.
  void DropUnparsedTailsLocked();
  bool OpenOrCreateSegmentLocked(uint64_t segment_id);

  segment::Meta* GetSegmentLocked(uint64_t segment_id);
  const segment::Meta* GetSegmentLocked(uint64_t segment_id) const;
  bool ReadRecordLocked(const std::string& key, void* dst, size_t size, uint32_t expected_crc,
                        uint64_t value_offset, int read_fd, bool crc_valid) const;
  // Issue one value read, transparently bouncing through an aligned buffer when
  // direct I/O is on and `dst`/`size` do not meet the alignment rules.
  IoStatus ReadValueInto(int fd, void* dst, size_t size, uint64_t value_offset) const;
  IoStatus WritePrepared(int fd, const segment::PreparedRecord& pr, bool sync) const;
  // Runs a batch read on a free read ring (io_driver_ under io_mu_ without
  // read rings); adds the time spent waiting for one to *wait_ms.
  IoStatus BatchRead(const std::function<IoStatus(StorageIoDriver&)>& read, double* wait_ms) const;
  bool ShouldVerifyCrc(bool crc_valid) const { return ssd_config_.verify_crc && crc_valid; }
  int TierThreads() const;

  std::string dir_;
  // Closes the lock file last, after every member declared below it.  A member,
  // not a plain fd, so that a constructor that throws still releases the lock.
  struct DirLock {
    int fd = -1;
    DirLock() = default;
    DirLock(const DirLock&) = delete;
    DirLock& operator=(const DirLock&) = delete;
    ~DirLock();
  } dir_lock_;
  size_t capacity_;
  UMBPSsdConfig ssd_config_;
  bool direct_io_ = false;
  uint64_t segment_size_ = 0;
  std::function<void(uint64_t)> payload_timing_observer_;

  // Deleted segments whose fds wait out the retired-file grace.
  struct RetiredFd {
    int fd = -1;
    std::chrono::steady_clock::time_point close_at;
  };
  mutable std::mutex graveyard_mu_;
  mutable std::deque<RetiredFd> graveyard_;     // guarded by graveyard_mu_
  std::function<void(int fd)> retired_hook_;    // guarded by graveyard_mu_
  std::chrono::milliseconds retired_grace_{0};  // guarded by graveyard_mu_
  std::atomic<uint64_t> segments_reclaimed_{0};
  std::atomic<uint64_t> bytes_reclaimed_{0};
  mutable std::atomic<uint64_t> no_room_refusals_{0};

  mutable std::mutex mu_;
  mutable std::mutex io_mu_;
  std::unique_ptr<StorageIoDriver> io_driver_;
  struct ReadRing {
    std::mutex mu;
    std::unique_ptr<StorageIoDriver> driver;
  };
  std::vector<std::unique_ptr<ReadRing>> read_rings_;  // empty = reads use io_driver_
  mutable std::atomic<size_t> next_read_ring_{0};
  segment::Index index_;
  segment::Scanner scanner_;
  std::unique_ptr<segment::Writer> writer_;

  // Reserved records awaiting commit, by RecordReservation::token.  Guarded by mu_.
  struct PendingRecord {
    segment::PreparedRecord prefix;
    int fd = -1;
    // Its segment, and the replaced record's (see Write), kept until commit or
    // abort: the value is written through `fd` outside the lock.
    std::vector<uint64_t> pinned;
  };
  std::unordered_map<uint64_t, PendingRecord> pending_records_;

  // offset_allocator layout only: the allocations of the data file (segment
  // 0).  Guarded by mu_.
  std::unique_ptr<offset::RecordAllocator> records_;

  // offset_allocator layout only.  LocateRecord pins the allocation for the
  // zero-copy reader, and the release of its RecordLocation::hold puts the
  // value_offset here.  The release does not take mu_, because the reader can
  // release the hold while it holds its own locks.  The tier unpins these
  // offsets under mu_ (DrainHoldReleasesLocked).
  struct HoldReleases {
    std::mutex mu;
    std::vector<uint64_t> offsets;
    std::atomic<size_t> count{0};
  };
  std::shared_ptr<HoldReleases> hold_releases_ = std::make_shared<HoldReleases>();
  // Caller holds mu_.  Unpins the offsets of the released holds.
  void DrainHoldReleasesLocked() const;
};

}  // namespace mori::umbp
