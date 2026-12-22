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
#include "umbp/local/tiers/sharded_ssd_tier.h"

#include <algorithm>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/parallel_for.h"
#include "umbp/common/scope_exit.h"
#include "umbp/common/ssd_perf.h"

namespace mori::umbp {

namespace {

// Run `op(shard, key indices)` on every busy shard in parallel across drives,
// and scatter the per-key results back; `op` gathers its own sub-batch (see
// Gather) and makes the backend call.  Buckets touch disjoint
// shards and disjoint result indices, so nothing here needs a lock -- PROVIDED
// the per-key slots are separate memory locations.  std::vector<bool> packs
// them into shared words, and two drives finishing together would each
// rewrite the word holding the other's results: a read or write that succeeded
// came back false (seen as rare "PrepareReadBatch read failed" under parallel
// SSD load).  So the workers fill a vector<char> and `results` is written once
// they have all joined.
template <typename Op>
void FanOutBatches(const std::vector<std::vector<size_t>>& buckets, const std::vector<int>& busy,
                   int io_threads, std::vector<bool>& results, std::vector<double>& shard_ms,
                   Op&& op) {
  std::vector<char> ok(results.size(), 0);
  ParallelFor(busy.size(), io_threads, [&](size_t bi) {
    const int s = busy[bi];
    const auto t_shard = ssdperf::Now();
    const auto& idxs = buckets[s];
    const auto shard_res = op(s, idxs);
    for (size_t j = 0; j < idxs.size(); ++j) {
      ok[idxs[j]] = (j < shard_res.size() && shard_res[j]) ? 1 : 0;
    }
    shard_ms[s] = ssdperf::MsSince(t_shard);  // disjoint shards: no race on shard_ms
  });
  for (int s : busy) {
    for (size_t i : buckets[s]) results[i] = ok[i] != 0;
  }
}

// The entries of `v` at `idxs`, in order: one shard's slice of a batch argument.
template <typename T>
std::vector<T> Gather(const std::vector<T>& v, const std::vector<size_t>& idxs) {
  std::vector<T> out;
  out.reserve(idxs.size());
  for (size_t i : idxs) out.push_back(v[i]);
  return out;
}

// Indices of the shards this batch actually touches.
std::vector<int> BusyShards(const std::vector<std::vector<size_t>>& buckets) {
  std::vector<int> busy;
  for (size_t s = 0; s < buckets.size(); ++s) {
    if (!buckets[s].empty()) busy.push_back(static_cast<int>(s));
  }
  return busy;
}

// "s0:keys=64/32MiB/12.4ms ...".  Imbalanced keys = placement is not spreading
// the batch; per-shard times well below wall time = the drives are not
// overlapping (too few io_threads, or one straggler).
std::string FormatShardFanout(const std::vector<int>& busy,
                              const std::vector<std::vector<size_t>>& buckets,
                              const std::vector<size_t>& sizes, const std::vector<double>& shard_ms,
                              size_t num_shards) {
  std::ostringstream oss;
  for (size_t s = 0; s < num_shards; ++s) {
    if (s) oss << ' ';
    uint64_t bytes = 0;
    for (size_t i : buckets[s]) bytes += sizes[i];
    oss << 's' << s << ":keys=" << buckets[s].size() << '/' << (bytes >> 20) << "MiB/";
    oss.setf(std::ios::fixed);
    oss.precision(2);
    oss << shard_ms[s] << "ms";
    oss.unsetf(std::ios::fixed);
  }
  if (busy.empty()) oss << " <no-busy-shards>";
  return oss.str();
}

}  // namespace

ShardedSsdTier::ShardedSsdTier(std::vector<std::unique_ptr<TierBackend>> shards, int io_threads)
    : TierBackend(StorageTier::LOCAL_SSD), shards_(std::move(shards)) {
  if (shards_.empty()) {
    throw std::runtime_error("[ShardedSsdTier] requires at least one shard");
  }
  for (const auto& s : shards_) {
    if (!s) throw std::runtime_error("[ShardedSsdTier] null shard backend");
  }
  shard_total_.reserve(shards_.size());
  used_hint_.assign(shards_.size(), 0);
  for (size_t i = 0; i < shards_.size(); ++i) {
    auto cap = shards_[i]->Capacity();
    used_hint_[i] = cap.first;
    shard_total_.push_back(cap.second);
    drops_corrupt_keys_ = drops_corrupt_keys_ && shards_[i]->DropsCorruptKeys();
  }
  io_threads_ = io_threads > 0 ? io_threads : static_cast<int>(shards_.size());
  MORI_UMBP_INFO("[ShardedSsdTier] {} shard(s), io_threads={}", shards_.size(), io_threads_);
}

ShardedSsdTier::~ShardedSsdTier() = default;

int ShardedSsdTier::LookupLocked(const std::string& key) const {
  auto it = key_shard_.find(key);
  return it == key_shard_.end() ? -1 : static_cast<int>(it->second.shard);
}

int ShardedSsdTier::PickShardLocked(size_t size) const {
  int best = -1;
  size_t best_free = 0;
  for (size_t i = 0; i < shards_.size(); ++i) {
    const size_t used = used_hint_[i];
    if (used >= shard_total_[i]) continue;
    const size_t free_bytes = shard_total_[i] - used;
    if (free_bytes < size) continue;
    if (best < 0 || free_bytes > best_free) {
      best = static_cast<int>(i);
      best_free = free_bytes;
    }
  }
  return best;
}

void ShardedSsdTier::ReserveLocked(int shard, size_t size) { used_hint_[shard] += size; }

void ShardedSsdTier::ReleaseLocked(int shard, size_t size) {
  used_hint_[shard] = used_hint_[shard] > size ? used_hint_[shard] - size : 0;
}

void ShardedSsdTier::RefreshHintsLocked() {
  for (size_t i = 0; i < shards_.size(); ++i) used_hint_[i] = shards_[i]->Capacity().first;
}

void ShardedSsdTier::RemapLocked(const std::string& key, int shard, size_t size) {
  // Map the key only if the shard still holds it.  An Evict that ran after the
  // write removed it from the shard and from the map, and it must stay gone.
  if (key_shard_.count(key) != 0 || !shards_[shard]->Exists(key)) return;
  key_shard_.emplace(key, KeyLoc{static_cast<uint32_t>(shard), size});
  ReserveLocked(shard, size);
}

int ShardedSsdTier::ShardOf(const std::string& key) const {
  std::shared_lock<std::shared_mutex> lock(map_mu_);
  return LookupLocked(key);
}

std::vector<std::pair<size_t, size_t>> ShardedSsdTier::PerShardCapacity() const {
  std::vector<std::pair<size_t, size_t>> out;
  out.reserve(shards_.size());
  for (const auto& s : shards_) out.push_back(s->Capacity());
  return out;
}

bool ShardedSsdTier::Write(const std::string& key, const void* data, size_t size) {
  int shard;
  {
    std::unique_lock<std::shared_mutex> lock(map_mu_);
    shard = LookupLocked(key);
    if (shard < 0) {
      RefreshHintsLocked();
      shard = PickShardLocked(size);
      if (shard < 0) {
        MORI_UMBP_WARN("[ShardedSsdTier] Write key={} size={}: no shard has room", key, size);
        return false;
      }
      // Reserve before dropping the lock so concurrent writers see the fill and
      // spread out instead of all piling onto the same "most free" shard.
      key_shard_[key] = KeyLoc{static_cast<uint32_t>(shard), size};
      ReserveLocked(shard, size);
    }
    BeginWriteLocked(key);
  }

  // Also when the shard throws, the write ends here.  Else the key stays in
  // flight, and ForgetLocked keeps it mapped after the shard drops it.
  bool ok = false;
  ScopeExit end_write([&] {
    std::unique_lock<std::shared_mutex> lock(map_mu_);
    EndWriteLocked(key);
    if (ok) {
      RemapLocked(key, shard, size);
    } else {
      ForgetLocked(key, shard);
    }
  });
  ok = shards_[shard]->Write(key, data, size);
  return ok;
}

bool ShardedSsdTier::ReadIntoPtr(const std::string& key, uintptr_t dst_ptr, size_t size) {
  const int shard = ShardOf(key);
  if (shard < 0) return false;
  if (shards_[shard]->ReadIntoPtr(key, dst_ptr, size)) return true;
  ForgetIfGone(key, shard);  // a shard drops a key whose CRC check failed
  return false;
}

bool ShardedSsdTier::Exists(const std::string& key) const { return ShardOf(key) >= 0; }

bool ShardedSsdTier::Evict(const std::string& key) {
  int shard;
  size_t freed = 0;
  {
    std::shared_lock<std::shared_mutex> lock(map_mu_);
    auto it = key_shard_.find(key);
    if (it == key_shard_.end()) return false;
    shard = static_cast<int>(it->second.shard);
    freed = it->second.size;
  }
  if (!shards_[shard]->Evict(key)) return false;
  std::unique_lock<std::shared_mutex> lock(map_mu_);
  key_shard_.erase(key);
  ReleaseLocked(shard, freed);
  return true;
}

std::pair<size_t, size_t> ShardedSsdTier::Capacity() const {
  size_t used = 0, total = 0;
  for (const auto& s : shards_) {
    auto cap = s->Capacity();
    used += cap.first;
    total += cap.second;
  }
  return {used, total};
}

void ShardedSsdTier::Clear() {
  for (auto& s : shards_) s->Clear();
  std::unique_lock<std::shared_mutex> lock(map_mu_);
  key_shard_.clear();
  std::fill(used_hint_.begin(), used_hint_.end(), 0);
}

std::vector<char> ShardedSsdTier::Read(const std::string& key) {
  const int shard = ShardOf(key);
  if (shard < 0) return {};
  auto out = shards_[shard]->Read(key);
  if (out.empty()) ForgetIfGone(key, shard);
  return out;
}

TierCapabilities ShardedSsdTier::Capabilities() const {
  // Batch capability is this class's own; zero-copy is only advertised when
  // every shard can do it.
  TierCapabilities caps;
  caps.batch_write = true;
  caps.batch_read = true;
  caps.zero_copy_read = true;
  caps.ranged_read = !shards_.empty();
  caps.orders_eviction = true;
  for (const auto& s : shards_) {
    const auto shard_caps = s->Capabilities();
    if (!shard_caps.zero_copy_read) caps.zero_copy_read = false;
    // Ranged only if every shard is: elsewhere a ranged read looks like a miss.
    if (!shard_caps.ranged_read) caps.ranged_read = false;
    if (!shard_caps.orders_eviction) caps.orders_eviction = false;
  }
  return caps;
}

std::string ShardedSsdTier::GetLRUKey() const {
  // No globally exact LRU: shards keep independent recency lists.  Take the
  // oldest key of the fullest shard — the one eviction must relieve anyway.
  // PeerSsdManager drives distributed eviction from its own global LRU.
  int fullest = -1;
  size_t most_used = 0;
  for (size_t i = 0; i < shards_.size(); ++i) {
    auto cap = shards_[i]->Capacity();
    if (fullest < 0 || cap.first > most_used) {
      fullest = static_cast<int>(i);
      most_used = cap.first;
    }
  }
  return fullest < 0 ? std::string() : shards_[fullest]->GetLRUKey();
}

std::vector<std::string> ShardedSsdTier::GetLRUCandidates(size_t max_candidates) const {
  // Round-robin merge of the per-shard tails, so victims are spread across
  // drives instead of emptying one.
  std::vector<std::vector<std::string>> per_shard;
  per_shard.reserve(shards_.size());
  for (const auto& s : shards_) per_shard.push_back(s->GetLRUCandidates(max_candidates));

  std::vector<std::string> out;
  out.reserve(max_candidates);
  for (size_t round = 0; out.size() < max_candidates; ++round) {
    bool progressed = false;
    for (auto& cands : per_shard) {
      if (round >= cands.size()) continue;
      out.push_back(cands[round]);
      progressed = true;
      if (out.size() >= max_candidates) break;
    }
    if (!progressed) break;
  }
  return out;
}

std::vector<EvictionHint> ShardedSsdTier::EvictionOrder(size_t max_keys) {
  std::vector<EvictionHint> out;
  if (max_keys == 0) return out;
  std::vector<std::pair<double, size_t>> fullness;  // (used / total, shard)
  fullness.reserve(shards_.size());
  for (size_t i = 0; i < shards_.size(); ++i) {
    const auto [used, total] = shards_[i]->Capacity();
    fullness.emplace_back(total > 0 ? static_cast<double>(used) / static_cast<double>(total) : 0.0,
                          i);
  }
  std::stable_sort(fullness.begin(), fullness.end(),
                   [](const auto& a, const auto& b) { return a.first > b.first; });
  for (const auto& [ratio, shard] : fullness) {
    if (out.size() >= max_keys) break;
    auto hints = shards_[shard]->EvictionOrder(max_keys - out.size());
    for (auto& hint : hints) out.push_back(std::move(hint));
  }
  return out;
}

void ShardedSsdTier::Touch(const std::vector<std::string>& keys) {
  std::vector<std::vector<std::string>> buckets(shards_.size());
  {
    std::shared_lock<std::shared_mutex> lock(map_mu_);
    for (const auto& key : keys) {
      const int shard = LookupLocked(key);
      if (shard >= 0) buckets[shard].push_back(key);
    }
  }
  for (size_t i = 0; i < shards_.size(); ++i) {
    if (!buckets[i].empty()) shards_[i]->Touch(buckets[i]);
  }
}

void ShardedSsdTier::SetRetiredFileHook(std::function<void(int fd)> on_close,
                                        std::chrono::milliseconds grace) {
  for (auto& s : shards_) s->SetRetiredFileHook(on_close, grace);
}

TierSpaceStats ShardedSsdTier::SpaceStats() const {
  TierSpaceStats sum;
  for (const auto& s : shards_) {
    const TierSpaceStats one = s->SpaceStats();
    sum.live_bytes += one.live_bytes;
    sum.files += one.files;
    sum.files_deleted += one.files_deleted;
    sum.bytes_deleted += one.bytes_deleted;
    sum.no_room += one.no_room;
    sum.crc_failures += one.crc_failures;
  }
  return sum;
}

std::optional<RecordLocation> ShardedSsdTier::LocateRecord(const std::string& key) {
  const int shard = ShardOf(key);
  if (shard < 0) return std::nullopt;
  return shards_[shard]->LocateRecord(key);
}

std::optional<RecordReservation> ShardedSsdTier::ReserveRecord(const std::string& key,
                                                               size_t size) {
  int shard;
  {
    std::unique_lock<std::shared_mutex> lock(map_mu_);
    shard = LookupLocked(key);
    if (shard < 0) {
      RefreshHintsLocked();
      shard = PickShardLocked(size);
      if (shard < 0) return std::nullopt;
      key_shard_[key] = KeyLoc{static_cast<uint32_t>(shard), size};
      ReserveLocked(shard, size);
    }
    BeginWriteLocked(key);
  }
  // As in Write: the reserve ends here also when the shard throws.
  bool reserved = false;
  ScopeExit end_write([&] {
    std::unique_lock<std::shared_mutex> lock(map_mu_);
    EndWriteLocked(key);
    if (reserved) {
      RemapLocked(key, shard, size);
    } else {
      ForgetLocked(key, shard);
    }
  });
  auto r = shards_[shard]->ReserveRecord(key, size);
  reserved = r.has_value();
  return r;
}

bool ShardedSsdTier::CommitRecord(const std::string& key, const RecordReservation& r) {
  const int shard = ShardOf(key);
  if (shard < 0) return false;
  if (shards_[shard]->CommitRecord(key, r)) return true;
  ForgetIfGone(key, shard);
  return false;
}

void ShardedSsdTier::AbortRecord(const std::string& key, const RecordReservation& r) {
  const int shard = ShardOf(key);
  if (shard < 0) return;
  shards_[shard]->AbortRecord(key, r);
  ForgetIfGone(key, shard);
}

void ShardedSsdTier::ForgetIfGone(const std::string& key, int shard) {
  // The check and the erase hold map_mu_ together, so a write cannot start or
  // end between them.
  std::unique_lock<std::shared_mutex> lock(map_mu_);
  ForgetLocked(key, shard);
}

void ShardedSsdTier::EndWriteLocked(const std::string& key) {
  auto it = in_flight_.find(key);
  if (it != in_flight_.end() && --it->second == 0) in_flight_.erase(it);
}

void ShardedSsdTier::ForgetLocked(const std::string& key, int shard) {
  // A write in flight keeps the key mapped.  When it ends, it maps the key or
  // forgets it.
  if (in_flight_.count(key) != 0) return;
  auto it = key_shard_.find(key);
  if (it == key_shard_.end() || static_cast<int>(it->second.shard) != shard) return;
  if (shards_[shard]->Exists(key)) return;
  ReleaseLocked(shard, it->second.size);
  key_shard_.erase(it);
}

bool ShardedSsdTier::Flush() {
  bool ok = true;
  for (auto& s : shards_) ok = s->Flush() && ok;
  return ok;
}

std::vector<bool> ShardedSsdTier::BatchWrite(const std::vector<std::string>& keys,
                                             const std::vector<const void*>& data_ptrs,
                                             const std::vector<size_t>& sizes) {
  std::vector<bool> results(keys.size(), false);
  if (keys.empty()) return results;
  if (data_ptrs.size() != keys.size() || sizes.size() != keys.size()) {
    MORI_UMBP_ERROR("[ShardedSsdTier] BatchWrite: mismatched input lengths ({} / {} / {})",
                    keys.size(), data_ptrs.size(), sizes.size());
    return results;
  }

  // Assign every key to a shard under one lock, applying the projected
  // reservation as we go so a batch of same-size values spreads evenly.
  std::vector<std::vector<size_t>> buckets(shards_.size());
  {
    std::unique_lock<std::shared_mutex> lock(map_mu_);
    RefreshHintsLocked();
    for (size_t i = 0; i < keys.size(); ++i) {
      int shard = LookupLocked(keys[i]);
      if (shard < 0) {
        shard = PickShardLocked(sizes[i]);
        if (shard < 0) continue;  // leaves results[i] == false
        key_shard_[keys[i]] = KeyLoc{static_cast<uint32_t>(shard), sizes[i]};
        ReserveLocked(shard, sizes[i]);
      }
      BeginWriteLocked(keys[i]);
      buckets[shard].push_back(i);
    }
  }

  {
    // Roll back the map/hint for keys whose write failed and that the shard
    // does not hold, so a retry is free to pick a different drive.  This also
    // runs when a shard throws, so that no key stays in flight.  It runs at the
    // end of this block, because the return below moves `results`.
    ScopeExit end_writes([&] {
      std::unique_lock<std::shared_mutex> lock(map_mu_);
      for (size_t s = 0; s < buckets.size(); ++s) {
        for (size_t i : buckets[s]) {
          EndWriteLocked(keys[i]);
          if (results[i]) {
            RemapLocked(keys[i], static_cast<int>(s), sizes[i]);
          } else {
            ForgetLocked(keys[i], static_cast<int>(s));
          }
        }
      }
    });

    const std::vector<int> busy = BusyShards(buckets);
    const auto t_fanout = ssdperf::Now();
    std::vector<double> shard_ms(shards_.size(), 0.0);

    FanOutBatches(buckets, busy, io_threads_, results, shard_ms,
                  [&](int s, const std::vector<size_t>& idx) {
                    return shards_[s]->BatchWrite(Gather(keys, idx), Gather(data_ptrs, idx),
                                                  Gather(sizes, idx));
                  });

    if (ssdperf::Enabled()) {
      const double total_ms = ssdperf::MsSince(t_fanout);
      uint64_t bytes = 0;
      for (size_t z : sizes) bytes += z;
      double slowest = 0.0;
      for (double m : shard_ms) slowest = std::max(slowest, m);
      MORI_UMBP_INFO(
          "[SsdPerf/shard] PUT drives={} io_threads={} busy={} keys={} bytes={} total_ms={:.3f} "
          "GB_s={:.2f} slowest_drive_ms={:.3f} overlap={:.2f}x | {}",
          shards_.size(), io_threads_, busy.size(), keys.size(), bytes, total_ms,
          ssdperf::GbPerSec(bytes, total_ms), slowest,
          total_ms > 0.0 ? std::accumulate(shard_ms.begin(), shard_ms.end(), 0.0) / total_ms : 0.0,
          FormatShardFanout(busy, buckets, sizes, shard_ms, shards_.size()));
    }
  }
  return results;
}

template <typename ShardOp>
std::vector<bool> ShardedSsdTier::FanOutRead(const char* label,
                                             const std::vector<std::string>& keys,
                                             const std::vector<size_t>& key_bytes, ShardOp&& op) {
  std::vector<bool> results(keys.size(), false);
  if (keys.empty()) return results;
  std::vector<std::vector<size_t>> buckets(shards_.size());
  {
    std::shared_lock<std::shared_mutex> lock(map_mu_);
    for (size_t i = 0; i < keys.size(); ++i) {
      int shard = LookupLocked(keys[i]);
      if (shard >= 0) buckets[shard].push_back(i);
    }
  }

  const std::vector<int> busy = BusyShards(buckets);
  const auto t_fanout = ssdperf::Now();
  std::vector<double> shard_ms(shards_.size(), 0.0);
  FanOutBatches(buckets, busy, io_threads_, results, shard_ms, op);
  for (size_t s = 0; s < buckets.size(); ++s) {
    for (size_t i : buckets[s]) {
      if (!results[i]) ForgetIfGone(keys[i], static_cast<int>(s));
    }
  }

  if (ssdperf::Enabled()) {
    const double total_ms = ssdperf::MsSince(t_fanout);
    uint64_t bytes = 0, missing = 0;
    for (size_t i = 0; i < keys.size(); ++i) bytes += key_bytes[i];
    for (const auto& b : buckets) missing += b.size();
    missing = keys.size() - missing;
    double slowest = 0.0;
    for (double m : shard_ms) slowest = std::max(slowest, m);
    // overlap = sum(per-drive time) / wall time.  ~1.0 means the drives ran one
    // after another (no parallelism); ~N means all N drives were busy at once.
    MORI_UMBP_INFO(
        "[SsdPerf/shard] {} drives={} io_threads={} busy={} keys={} unmapped={} bytes={} "
        "total_ms={:.3f} GB_s={:.2f} slowest_drive_ms={:.3f} overlap={:.2f}x | {}",
        label, shards_.size(), io_threads_, busy.size(), keys.size(), missing, bytes, total_ms,
        ssdperf::GbPerSec(bytes, total_ms), slowest,
        total_ms > 0.0 ? std::accumulate(shard_ms.begin(), shard_ms.end(), 0.0) / total_ms : 0.0,
        FormatShardFanout(busy, buckets, key_bytes, shard_ms, shards_.size()));
  }
  return results;
}

std::vector<bool> ShardedSsdTier::BatchReadIntoPtr(const std::vector<std::string>& keys,
                                                   const std::vector<uintptr_t>& dst_ptrs,
                                                   const std::vector<size_t>& sizes) {
  if (dst_ptrs.size() != keys.size() || sizes.size() != keys.size()) {
    MORI_UMBP_ERROR("[ShardedSsdTier] BatchReadIntoPtr: mismatched input lengths ({} / {} / {})",
                    keys.size(), dst_ptrs.size(), sizes.size());
    return std::vector<bool>(keys.size(), false);
  }
  return FanOutRead("GET", keys, sizes, [&](int s, const std::vector<size_t>& idx) {
    return shards_[s]->BatchReadIntoPtr(Gather(keys, idx), Gather(dst_ptrs, idx),
                                        Gather(sizes, idx));
  });
}

bool ShardedSsdTier::WriteBatch(const std::vector<std::string>& keys,
                                const std::vector<const void*>& data_ptrs,
                                const std::vector<size_t>& sizes) {
  auto res = BatchWrite(keys, data_ptrs, sizes);
  return std::all_of(res.begin(), res.end(), [](bool ok) { return ok; });
}

std::vector<bool> ShardedSsdTier::ReadBatchIntoPtr(const std::vector<std::string>& keys,
                                                   const std::vector<uintptr_t>& dst_ptrs,
                                                   const std::vector<size_t>& sizes) {
  return BatchReadIntoPtr(keys, dst_ptrs, sizes);
}

std::vector<bool> ShardedSsdTier::ReadBatchRangesIntoPtr(
    const std::vector<std::string>& keys, const std::vector<std::vector<uintptr_t>>& dst_ptrs,
    const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& src_offsets) {
  if (dst_ptrs.size() != keys.size() || sizes.size() != keys.size() ||
      src_offsets.size() != keys.size()) {
    MORI_UMBP_ERROR("[ShardedSsdTier] ReadBatchRangesIntoPtr: mismatched input lengths");
    return std::vector<bool>(keys.size(), false);
  }
  std::vector<size_t> key_bytes(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    key_bytes[i] = std::accumulate(sizes[i].begin(), sizes[i].end(), size_t{0});
  }
  return FanOutRead("GET_RANGES", keys, key_bytes, [&](int s, const std::vector<size_t>& idx) {
    return shards_[s]->ReadBatchRangesIntoPtr(Gather(keys, idx), Gather(dst_ptrs, idx),
                                              Gather(sizes, idx), Gather(src_offsets, idx));
  });
}

}  // namespace mori::umbp
