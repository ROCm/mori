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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "umbp/local/tiers/tier_backend.h"

namespace mori::umbp {

// Each key stays whole on one mounted shard, which may itself be a RAID volume. Batches can use
// multiple drives in parallel.
// Placement is balanced, not hashed: each write goes to the shard with the most
// free space, degenerating to round-robin for uniform values on uniform drives.
// key_shard_ records the choice, so a re-put lands back on the same drive.
//
// Release the placement mutex before payload I/O. It protects the map and capacity refresh.
class ShardedSsdTier : public TierBackend {
 public:
  // @p shards must be non-empty; every element non-null.  @p io_threads caps
  // the worker threads used by the batch paths (<= shard count); 0 means "one
  // per shard", which is what saturates N drives.
  explicit ShardedSsdTier(std::vector<std::unique_ptr<TierBackend>> shards, int io_threads = 0);
  ~ShardedSsdTier() override;

  ShardedSsdTier(const ShardedSsdTier&) = delete;
  ShardedSsdTier& operator=(const ShardedSsdTier&) = delete;

  size_t ShardCount() const { return shards_.size(); }

  // Test/observability: which shard currently holds @p key, or -1 if unknown.
  int ShardOf(const std::string& key) const;

  // Test/observability: per-shard (used, total) — the balance check.
  std::vector<std::pair<size_t, size_t>> PerShardCapacity() const;

  bool Write(const std::string& key, const void* data, size_t size) override;
  bool ReadIntoPtr(const std::string& key, uintptr_t dst_ptr, size_t size) override;
  bool Exists(const std::string& key) const override;
  bool Evict(const std::string& key) override;
  std::pair<size_t, size_t> Capacity() const override;
  // What the shard that holds the key charges: a record (SSDTier).
  uint64_t ChargedBytes(const std::string& key, size_t size) const override;
  void Clear() override;
  std::vector<char> Read(const std::string& key) override;
  TierCapabilities Capabilities() const override;
  std::string GetLRUKey() const override;
  std::vector<std::string> GetLRUCandidates(size_t max_candidates) const override;
  // The fullest drive's order first, then the next fullest: the drive closest
  // to full is the one that has to give space back.
  std::vector<EvictionHint> EvictionOrder(size_t max_keys) override;
  void Touch(const std::vector<std::string>& keys) override;
  void SetRetiredFileHook(std::function<void(int fd)> on_close,
                          std::chrono::milliseconds grace) override;
  TierSpaceStats SpaceStats() const override;
  bool DropsCorruptKeys() const override { return drops_corrupt_keys_; }
  // The largest need of a shard, or 0 when a shard has a free range for it.
  // Placement then puts a new record of that size on that shard
  // (PickShardLocked), so no eviction is necessary.  An overwrite cannot move:
  // when a shard refused an overwrite, its need is reported in all cases.
  uint64_t ContiguousNeedBytes() const override;
  // A record goes to one shard: the largest answer of a shard.
  uint64_t LargestPlaceableBytes() const override;
  std::optional<RecordLocation> LocateRecord(const std::string& key) override;
  std::optional<RecordReservation> ReserveRecord(const std::string& key, size_t size) override;
  bool CommitRecord(const std::string& key, const RecordReservation& r) override;
  void AbortRecord(const std::string& key, const RecordReservation& r) override;
  bool Flush() override;

  // Group keys by shard and process busy shards up to the worker limit.
  std::vector<bool> BatchWrite(const std::vector<std::string>& keys,
                               const std::vector<const void*>& data_ptrs,
                               const std::vector<size_t>& sizes) override;
  std::vector<bool> BatchReadIntoPtr(const std::vector<std::string>& keys,
                                     const std::vector<uintptr_t>& dst_ptrs,
                                     const std::vector<size_t>& sizes) override;
  bool WriteBatch(const std::vector<std::string>& keys, const std::vector<const void*>& data_ptrs,
                  const std::vector<size_t>& sizes) override;
  std::vector<bool> ReadBatchIntoPtr(const std::vector<std::string>& keys,
                                     const std::vector<uintptr_t>& dst_ptrs,
                                     const std::vector<size_t>& sizes) override;
  // Like BatchReadIntoPtr: one call per shard, all shards at once.
  std::vector<bool> ReadBatchRangesIntoPtr(
      const std::vector<std::string>& keys, const std::vector<std::vector<uintptr_t>>& dst_ptrs,
      const std::vector<std::vector<size_t>>& sizes,
      const std::vector<std::vector<size_t>>& src_offsets) override;

 private:
  // Bucket a read batch by shard, run op(shard, key indices) on every busy
  // shard at once, and log the fan-out as `label`; key_bytes[i] is key i's.
  template <typename ShardOp>
  std::vector<bool> FanOutRead(const char* label, const std::vector<std::string>& keys,
                               const std::vector<size_t>& key_bytes, ShardOp&& op);

  // Shard for a new key of @p size: the one with the most projected free space
  // that can still fit it, or -1 when none can.  Caller holds map_mu_ exclusively
  // and passes the projected reservation through used_hint_ (see ReserveLocked).
  // @p key_len sizes the record for the offset_allocator fallback.
  int PickShardLocked(size_t size, size_t key_len) const;
  // A write of @p key, of @p record bytes on @p shard, starts or ends: updates
  // in_flight_ and unwritten_bytes_.  Caller holds map_mu_ exclusively.
  void StartWriteLocked(const std::string& key, int shard, uint64_t record);
  void EndWriteLocked(const std::string& key, int shard, uint64_t record);

  // Resolve an existing key's shard; -1 when the key is unknown here.  Caller
  // holds at least a shared lock on map_mu_.
  int LookupLocked(const std::string& key) const;

  // Record/undo a placement decision.  used_hint_ is a placement hint only:
  // Capacity() always reports the sub-backends' own numbers, so drift costs
  // balance, never correctness.
  void ReserveLocked(int shard, size_t size);
  void ReleaseLocked(int shard, size_t size);
  // Re-reads every shard's usage into used_hint_ before a placement.  A drive's
  // disk use only drops when a whole segment goes, so a hint kept up by adding
  // and subtracting value sizes drifts away from what the drive can take.
  void RefreshHintsLocked();
  // Drops the placement of a key its shard no longer holds (a failed write).
  void ForgetIfGone(const std::string& key, int shard);
  // ForgetIfGone with map_mu_ held exclusively.  It keeps the key while a write
  // of the key is in flight, or if the key is mapped to a different shard.
  void ForgetLocked(const std::string& key, int shard);
  // After a write or a reserve of |key| on |shard| succeeds: maps the key
  // again if an Evict unmapped it before the shard wrote it.
  void RemapLocked(const std::string& key, int shard, size_t size);
  // Records the need of @p shard after it refused an overwrite of a key it
  // holds (see overwrite_need_).  Caller holds map_mu_ exclusively.
  void NoteOverwriteNeedLocked(int shard);

  // Shard assignment + the byte count needed to release the placement hint on
  // evict, so eviction never has to re-read a key just to learn its size.
  struct KeyLoc {
    uint32_t shard = 0;
    uint64_t size = 0;
  };

  std::vector<std::unique_ptr<TierBackend>> shards_;
  std::vector<size_t> shard_total_;  // immutable per-shard capacity
  int io_threads_;

  mutable std::shared_mutex map_mu_;
  std::unordered_map<std::string, KeyLoc> key_shard_;
  std::vector<size_t> used_hint_;  // guarded by map_mu_
  // Writes and reservations in flight, per key.  A failed read does not unmap
  // such a key: a write on its way to the shard would land on a shard that the
  // map no longer names.  Guarded by map_mu_.
  std::unordered_map<std::string, int> in_flight_;
  bool drops_corrupt_keys_ = true;  // every shard drops corrupt keys
  // Per shard, the record bytes of the writes that have a shard but have not
  // ended.  The shard's largest free range does not show them yet.  Guarded by
  // map_mu_.
  std::vector<uint64_t> unwritten_bytes_;
  // Per shard, the need that the shard reported when it last refused an
  // overwrite.  While the shard reports the same need, ContiguousNeedBytes()
  // does not hide it.  Guarded by map_mu_.
  std::vector<uint64_t> overwrite_need_;
};

}  // namespace mori::umbp
