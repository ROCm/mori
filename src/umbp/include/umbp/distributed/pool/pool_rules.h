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

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "umbp/distributed/types.h"

namespace mori::umbp {

// Pool rules: a pool is a name the caller chose for a group of keys, and each
// key in it carries a tag, an opaque class label.  UMBP never interprets either.
// A key gets its class from the put that stores it (KeyClasses).
// Each pool has one table with a rule per tag, and the rule answers the four
// management decisions for the objects of that class:
//
//   put    admit              store the object, or decline it
//   evict  weight             the object with the largest idle time x weight leaves first
//   move   demote, retain_s   on leaving a tier: go down to the next one, or be dropped
//   get    promote            on a read from a lower tier: move up, or stay
//
// A table is plain data.  It can be loaded at start-up or replaced at any time
// while the pool runs (SetTable); stored bytes are untouched and the next
// decision uses the new table.  Keys stored without a class behave exactly as
// before.

enum class PoolRulePromote {
  kTier,    // follow the logical tier's promote_trigger (the behaviour without rules)
  kNever,   // stay where it is
  kOnRead,  // move up on the first read
};

struct PoolRule {
  bool admit = true;
  // > 1 ages faster than an unclassified key, < 1 slower.  Must be > 0.
  double weight = 1.0;
  bool demote = true;
  // Idle seconds after which the object is no longer worth a write to a lower
  // tier and is dropped instead.  0 means no limit.
  uint32_t retain_s = 0;
  PoolRulePromote promote = PoolRulePromote::kTier;
};

struct PoolRuleTable {
  std::string policy = "default";  // free text: who or what produced the table
  uint64_t version = 0;            // assigned by PoolRules::SetTable
  PoolRule fallback;               // tags without a rule of their own
  std::map<uint32_t, PoolRule> by_tag;

  const PoolRule& For(uint32_t tag) const {
    auto it = by_tag.find(tag);
    return it == by_tag.end() ? fallback : it->second;
  }
};

// JSON form of one table:
//   {"policy": "name",
//    "default": {"admit": true, "weight": 1, "demote": true, "retain_s": 0, "promote": "tier"},
//    "rules": {"3": {"weight": 8, "demote": false}, "7": {"admit": false}}}
// Every field is optional; a rule inherits what it omits from "default".
bool ParsePoolRuleTable(std::string_view json, PoolRuleTable* out, std::string* error);
std::string PoolRuleTableJson(const PoolRuleTable& table);

class PoolRules {
 public:
  // Idle-time buckets of the reuse histogram: < 1 s, 1-2 s, 2-4 s, ... >= 4096 s.
  static constexpr size_t kAgeBuckets = 14;
  // Dropped keys are remembered up to here, to count the ones that are put again.
  static constexpr size_t kMaxDropped = size_t{1} << 18;

  using Clock = std::function<int64_t()>;  // nanoseconds, monotonic

  // A pool and tag as PeerPool keeps them for a put between its allocation
  // and its commit.  Empty: the put carried no class.
  struct ClassId {
    static constexpr uint32_t kNoPool = std::numeric_limits<uint32_t>::max();
    uint32_t pool = kNoPool;
    uint32_t tag = 0;
    // The caller's 64-bit name for the object, given with its class (0 = none).
    uint64_t label = 0;
    explicit operator bool() const { return pool != kNoPool; }
  };
  // The put decision for one object.
  struct PutDecision {
    ClassId cls;
    bool admit = true;
    // The class is not written to a lower tier (`demote: false`): the put is
    // not placed on one either when its entry tier is full.
    bool entry_tier_only = false;
  };

  PoolRules();

  // ---- configuration (any thread, any time) ----

  // Replace `pool`'s table.  False, with *error set, when the table is malformed.
  bool SetTable(const std::string& pool, PoolRuleTable table, std::string* error = nullptr);
  bool SetTableJson(const std::string& pool, std::string_view json, std::string* error = nullptr);
  // {"pools": {"<pool>": <table>, ...}}
  bool LoadJson(std::string_view json, std::string* error = nullptr);
  bool LoadFile(const std::string& path, std::string* error = nullptr);

  // Change the class of keys that are stored with one; they keep their
  // recency.  A key that is not stored, or was stored without a class, is left
  // as it is: the class comes with the put.  `tags` is one per key, or a
  // single tag for all of them.  Returns the number of keys now in the class.
  // `labels`, one per key or none: a 64-bit name of the caller's for each
  // object, kept with the key and given back by ListObjects; UMBP never reads
  // it.  Without labels a key keeps the one it has.
  size_t Retag(const std::string& pool, const std::vector<std::string>& keys,
               const std::vector<uint32_t>& tags, const std::vector<uint64_t>& labels = {});

  // Tables and per-class counters as JSON (see doc/pool-rules.md), with the
  // pool's eviction watermarks so one read shows every setting in force.
  std::string StateJson(const std::vector<EvictionWatermarks>& eviction = {}) const;

  // One slice of a listing of the stored objects: from `cursor` (0 to begin) it
  // appends up to `max_objects` records to page->records and returns where to
  // go on.  The lock every put and get decision takes is held once, for about
  // `slice_ns` (kMinListSliceNs..kMaxListSliceNs) and kMaxListSliceObjects
  // objects at most, never for the whole table: the walk goes by the buckets
  // of the key table and stops between two of them.  Nothing is allocated
  // while the lock is held.  `epoch` is page->epoch of the call before (0 to begin); when the
  // table was rebuilt in between the walk starts over and page->restarted says
  // so.  What is listed is not one instant: an object stored or dropped while
  // the listing runs may or may not be in it; every record is true of the
  // moment its slice was taken (page->now_unix_s).
  static constexpr int64_t kMinListSliceNs = 1'000;
  static constexpr int64_t kMaxListSliceNs = 1'000'000;
  static constexpr size_t kMaxListSliceObjects = 1024;  // of one slice, whatever its time
  static constexpr size_t kListBucketRoom = 64;
  // PoolObjectRecord::pool of an object whose pool is past the 255th: no name in the page.
  static constexpr uint32_t kUnnamedListPool = 255;
  void ListObjects(uint64_t cursor, uint64_t epoch, size_t max_objects, int64_t slice_ns,
                   PoolObjectPage* page) const;

  // ---- decisions and events (called by PeerPool) ----

  // True once any pool was named, by a table or by a put; lets the hot path
  // skip the lock.
  bool Active() const { return active_.load(std::memory_order_relaxed); }
  // True while some rule in force has a weight other than 1.
  bool Weighted() const { return weighted_.load(std::memory_order_relaxed); }

  // A put of `bytes` arrives carrying this class (`pool` is not empty).
  PutDecision OnPut(const std::string& pool, uint32_t tag, uint64_t bytes);
  // The put was stored.  Without a class the key has no record: one left over
  // from an earlier object of that name is forgotten.
  void OnStored(const std::string& key, ClassId cls, uint32_t backend_id, TierType tier,
                uint64_t bytes);
  // `bytes`: what a read takes back (ResolvedReadBytes), value bytes not pages.
  // `served`: the medium this read was answered from; UNKNOWN = where the record says the key is.
  void OnAccess(const std::string& key, bool read, uint64_t bytes = 0,
                TierType served = TierType::UNKNOWN);
  // `for_read`: the promotion was made for a read in progress, which is then counted on
  // the tier the key was on; false for a copy made ahead of any read (a prefetch), whose
  // later reads count where they are served.
  void OnMoved(const std::string& key, uint32_t backend_id, TierType tier, bool promotion,
               uint64_t bytes, bool for_read = true);
  void OnDropped(const std::string& key);
  // An admitted put that no medium had room for.
  void OnRefused(ClassId cls, uint64_t bytes);
  bool ShouldDemote(const std::string& key);
  PoolRulePromote Promote(const std::string& key);
  double Weight(const std::string& key);

  // Reorders one medium's eviction offers (coldest first, each with idle_ms)
  // by idle time x weight, adding keys of fast-ageing classes that sit deeper
  // than the offered window.  `complete` says the offers are everything the
  // medium has.  Offers without idle times are returned unchanged.
  void ApplyWeights(uint32_t backend_id, bool complete, std::vector<EvictionOffer>* offers);

  // Forget every key (ClearLocal); tables and totals stay.
  void ClearKeys();

  // When the counters began: the started_unix_s of the state document.
  int64_t StartedUnixS() const { return started_unix_s_; }

  void SetClockForTest(Clock clock);
  // Every order of stored keys there is, as (pool, tag, backend id) -> its
  // keys, the least recently used first.
  std::map<std::tuple<std::string, uint32_t, uint32_t>, std::vector<std::string>> OrdersForTest()
      const;
  // The keys ApplyWeights has looked at so far in the classes' orders.
  uint64_t KeysWeighedForTest() const;

 private:
  struct ClassStats {
    uint64_t declared = 0;
    uint64_t admitted = 0, admitted_bytes = 0;
    uint64_t declined = 0, declined_bytes = 0;
    uint64_t refused = 0, refused_bytes = 0;
    uint64_t reads = 0, read_bytes = 0, touches = 0;
    // tier name -> (reads, bytes read back)
    std::map<std::string, std::pair<uint64_t, uint64_t>> reads_by_tier;
    std::array<uint64_t, kAgeBuckets> reuse_by_idle{};
    uint64_t demoted = 0, demoted_bytes = 0;
    uint64_t promoted = 0, promoted_bytes = 0;
    uint64_t dropped = 0, dropped_bytes = 0, dropped_unread = 0;
    // Puts of a key that was dropped before, by how long it had been idle.
    uint64_t lost = 0;
    std::array<uint64_t, kAgeBuckets> lost_by_idle{};
    double residency_s = 0.0;
    std::map<std::string, std::pair<uint64_t, uint64_t>> live;  // tier name -> (keys, bytes)
  };
  // Keys in the order of their last use, the least recently used first:
  // (use, key).  `use` is the number PoolRules gave the key's last store or
  // access (uses_).  A store and an access set the key's last_ns and take the
  // number together, so on a clock that does not go back (Clock) the order by
  // number is the order by last_ns, and keys used at one reading of the clock
  // are in the order they were used.  ApplyWeights relies on it: it stops at
  // the first key of an order that scores below its cut.
  using Order = std::map<uint64_t, std::string>;
  struct Class {
    ClassStats stats;
    // The class's stored keys: backend id -> the ones on that medium.  One
    // order a medium, because eviction asks for the class's coldest keys on
    // the medium it evicts from (ApplyWeights).  A key that changes medium
    // (OnMoved) or class (Retag) keeps its number, so it joins the other
    // order exactly where its last use puts it, in O(log n); a store or an
    // access gives it the highest number there is, which goes on the end in
    // amortized O(1).  No order is kept empty.
    std::map<uint32_t, Order> orders;
  };
  struct Pool {
    std::string name;
    PoolRuleTable table;
    std::map<uint32_t, Class> classes;
  };
  // One per stored key that has a class.
  struct Record {
    uint32_t pool = 0;
    uint32_t tag = 0;
    uint32_t backend_id = 0;
    TierType tier = TierType::UNKNOWN;
    uint64_t bytes = 0;
    int64_t last_ns = 0;
    int64_t born_ns = 0;
    uint32_t reads = 0;
    // The tier the key was promoted from since its last read, so that read
    // counts for the tier that held the key, not the one it was moved to.
    TierType read_tier = TierType::UNKNOWN;
    uint64_t label = 0;       // the caller's name for the object (given on the put, or by Retag)
    Order::iterator place{};  // while stored: the key's entry in its class's order on its medium
  };

  uint32_t PoolIndexLocked(const std::string& pool);
  Class& ClassOfLocked(const Record& record);
  // A stored key of `cls` leaves the class's order on the medium it is on.
  void UnlinkLocked(Class* cls, Record* record);
  // The same, and its entry joins `target` where its number puts it.  The
  // caller gives the record its new class or medium afterwards.
  void RelinkLocked(Class* cls, Record* record, Order* target);
  const PoolRule& RuleOfLocked(const Record& record) const;
  void UnstoreLocked(Record* record, Class* cls);
  void RefreshFlagsLocked();
  static size_t Bucket(double idle_s);

  mutable std::mutex mutex_;
  std::vector<Pool> pools_;
  std::unordered_map<std::string, uint32_t> pool_index_;
  std::unordered_map<std::string, Record> keys_;
  // Hash of each dropped key -> when it was last used; dropped_fifo_ bounds it.
  std::unordered_map<uint64_t, int64_t> dropped_;
  std::deque<std::pair<uint64_t, int64_t>> dropped_fifo_;
  const int64_t started_unix_s_;
  std::atomic<bool> active_{false};
  std::atomic<bool> weighted_{false};
  Clock clock_;
  // The number of the last store or access (Order).  64 bits: a billion uses
  // a second would take 584 years to wrap it.
  uint64_t uses_ = 0;
  uint64_t keys_weighed_ = 0;  // KeysWeighedForTest
};

}  // namespace mori::umbp
