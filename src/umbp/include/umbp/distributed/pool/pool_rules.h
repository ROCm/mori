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

// ---- The pool's key table ----
//
// A pool keeps one entry per stored key, in one table under one lock
// (PeerPool: placements_, operation_mutex_).  The entry says which medium
// holds the key and, for a key whose put named a class, which class record is
// the key's.  The pool makes and removes the entries and says where a key is;
// the rules give out the records and read and write them, and nothing else.
// There is no second table of keys and no second lock behind the rules.

struct PoolPlacement;
// One node of the table: a key with its entry.  A node stays where it is in
// memory for as long as the key is in the table, whatever is stored or dropped
// around it, so a class's order names its keys by their nodes.
using PoolPlacedKey = std::pair<const std::string, PoolPlacement>;
// Keys in the order of their last use, the least recently used first:
// (use, key).  `use` is the number PoolRules gave the key's last store or
// access.  A store and an access set the key's last_ns and take the number
// together, so on a clock that does not go back the order by number is the
// order by last_ns, and keys used at one reading of the clock are in the order
// they were used.  PoolRules::ApplyWeights relies on it: it stops at the first
// key of an order that scores below its cut.
using PoolKeyOrder = std::map<uint64_t, const PoolPlacedKey*>;

// The class record of a stored key: what the rules keep for it.  The records
// are the rules' (PoolRules::RecordOf), in blocks that never move; an entry
// names its record by number.
struct PoolRuleRecord {
  uint32_t pool = 0;  // index of the pool the put named
  uint32_t tag = 0;
  uint32_t reads = 0;
  TierType tier = TierType::UNKNOWN;  // of the medium the key is on
  // The tier the key was promoted from since its last read, so that read
  // counts for the tier that held the key, not the one it was moved to.
  TierType read_tier = TierType::UNKNOWN;
  // A demotion of the key is queued or under way (PoolRules::OnLeaving): the
  // key is on its way out of the medium it is on.
  bool leaving = false;
  uint64_t bytes = 0;
  int64_t last_ns = 0;
  int64_t born_ns = 0;
  uint64_t label = 0;  // the caller's name for the object (given on the put, or by Retag)
  // The key's entry in its class's order on the medium its placement names.
  PoolKeyOrder::iterator place{};
};

struct PoolPlacement {
  // The medium that holds the key.  The pool writes it in three places: when
  // a put is stored, when a transition finishes, and when it starts reading
  // the key from another copy (PeerPool::RepointLocked).  Each tells the
  // rules first, so a class record is always in the order of the medium
  // named here.
  uint32_t backend_id = kMaxBackendsPerPeer;
  // The number of the key's class record, 0 for a key stored without a class.
  // Four bytes beside the four of the medium: an entry is as large as it was
  // before there were rules, so such a key costs nothing more.
  uint32_t record = 0;
};
using PoolPlacements = std::unordered_map<std::string, PoolPlacement>;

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

  // The rules of one pool.  `lock` and `keys` are that pool's lock and key
  // table; both outlive the rules.  The calls under "any thread" take the lock
  // themselves; the ones under "called by the pool" are made with it held.
  PoolRules(std::mutex* lock, PoolPlacements* keys);

  // ---- configuration and reports (any thread, any time) ----

  // Replace `pool`'s table.  False, with *error set, when the table is malformed.
  bool SetTable(const std::string& pool, PoolRuleTable table, std::string* error = nullptr);
  bool SetTableJson(const std::string& pool, std::string_view json, std::string* error = nullptr);
  // {"pools": {"<pool>": <table>, ...}}: the tables a store is started with
  // (UMBP_POOL_RULES).  The state tells each as its pool's table_at_start; a
  // pool the file does not name started with the built-in table.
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
  // pool's eviction watermarks so one read shows every setting in force, and
  // beside each the one the store started with.
  std::string StateJson(const std::vector<EvictionWatermarks>& eviction = {}) const;

  // One slice of a listing of the stored objects: from `cursor` (0 to begin) it
  // appends up to `max_objects` records to page->records and returns where to
  // go on.  The pool's lock is held once, for about `slice_ns`
  // (kMinListSliceNs..kMaxListSliceNs) and kMaxListSliceObjects objects at
  // most, never for the whole table: the walk goes by the buckets of the pool's
  // key table and stops between two of them.  Keys stored without a class are
  // passed over.  Nothing is allocated while the lock is held.  `epoch` is
  // page->epoch of the call before (0 to begin); when the table was rebuilt in
  // between the walk starts over and page->restarted says so.  What is listed
  // is not one instant: an object stored or dropped while the listing runs may
  // or may not be in it; every record is true of the moment its slice was
  // taken (page->now_unix_s).
  static constexpr int64_t kMinListSliceNs = 1'000;
  static constexpr int64_t kMaxListSliceNs = 1'000'000;
  static constexpr size_t kMaxListSliceObjects = 1024;  // of one slice, whatever its time
  static constexpr size_t kListBucketRoom = 64;
  // PoolObjectRecord::pool of an object whose pool is past the 255th: no name in the page.
  static constexpr uint32_t kUnnamedListPool = 255;
  void ListObjects(uint64_t cursor, uint64_t epoch, size_t max_objects, int64_t slice_ns,
                   PoolObjectPage* page) const;

  // Where ApplyWeights left off in each class's order, for the calls of one pass: the keys
  // up to there were handed or passed over (leased) and are not looked at again by it.
  // The cursor moves past a key when it is handed, not when it is evicted: a pass that
  // gives one tries every key of a fetch before it fetches again (it may stop for good),
  // or the keys it left untried are behind the cursor and no class's order hands them to
  // it again (the medium's own window still can).
  using WeighCursor = std::map<std::pair<size_t, uint32_t>, uint64_t>;
  // Reorders one medium's eviction offers (coldest first, each with idle_ms)
  // by idle time x weight, adding keys of fast-ageing classes that sit deeper
  // than the offered window.  `complete` says the offers are everything the
  // medium has.  Offers without idle times are returned unchanged.  The keys
  // added are the fast-ageing classes' highest scores whatever class they are
  // of, as many in all as were offered (64 at the least) and on until they
  // hold `need_bytes`, what the pass still has to free: one fetch gives the
  // pass its budget, however many small keys that takes.  An offer that scores
  // below a fast-ageing key left for the next fetch is not returned, unless
  // the offers are complete.  A key that is leaving (OnLeaving) is neither
  // added nor returned: its bytes are counted already (LeavingBytes), and a
  // pass that met it again on every fetch would spend its time on the keys it
  // has already sent away.  The pass that asked uses all that comes back, in
  // this order.  The lock is held while the offers are scored and the classes'
  // orders are read, and released before they are sorted.
  // `medium_keys`: how many keys the medium holds, where its caller knows.  With every one
  // of them of a class (as many as the classes' orders hold there), no key the medium did
  // not offer ages faster than the heaviest slow-ageing class on it, and an offer is kept
  // against that: a table that slows every key down alike leaves the medium's order as it is
  // and its window as wide.  Not told, or with keys of no class there, a key outside the
  // window may age at 1.
  // `can_leave`: whether the medium would offer a key now.  Asked of every key taken from
  // a class's order (the medium did not offer those): one it holds a lease on is passed
  // over, and is not counted towards what the pass was handed.  Not given: none is asked.
  void ApplyWeights(uint32_t backend_id, bool complete, std::vector<EvictionOffer>* offers,
                    uint64_t need_bytes = 0, uint64_t medium_keys = UINT64_MAX,
                    const std::function<bool(const std::string&)>* can_leave = nullptr,
                    WeighCursor* resume = nullptr);
  // The bytes on `backend_id` of the keys that are leaving it.  Takes the lock.
  uint64_t LeavingBytes(uint32_t backend_id) const;
  // The keys that are leaving `backend_id`, each with the bytes the rules count for it now
  // (0: a key of no class sent with no size), for a pass to ask the medium what it still
  // holds of them: LeavingBytes is what was marked, not what is still there (a source is
  // removed before its mark is cleared, a lease keeps another after its copy is made).
  //   The marks of a medium are kept in the order they were made, each under the next
  // number of one counter, whatever the key's class, name or last use.  A walk is of the
  // marks up to the last one made when it began (`end`): a call adds at most `most` keys
  // to `keys` in its hold of the lock, from the mark after `after`; false once the walk
  // has passed `end`.  So a walk meets each mark that was there when it began once, and
  // ends, whatever is used, sent, put or given another class while it runs; a mark made
  // meanwhile is the next walk's.  Takes the lock; the room `keys` needs for a call is made
  // before it is taken.
  struct LeavingCursor {
    bool begun = false;  // `end` is set
    uint64_t after = 0;  // the number of the last mark returned
    uint64_t end = 0;    // the number of the last mark made when the walk began
  };
  bool LeavingKeys(uint32_t backend_id, size_t most, LeavingCursor* from,
                   std::vector<std::pair<std::string, uint64_t>>* keys);
  // For each of `keys`, in order: whether it is marked as leaving `backend_id` right now.
  // Takes the lock once: its caller gives no more keys than one hold should look at.
  std::vector<bool> StillLeaving(uint32_t backend_id, const std::vector<std::string>& keys);
  // Whether `key` is one of them (so its bytes are in LeavingBytes).  Takes the lock.
  bool IsLeaving(const std::string& key) const;
  // The same with the pool's lock held already.
  bool IsLeavingLocked(const std::string& key) const;
  // The same for a key of no class, which has no record to say it: its demotion off
  // `backend_id` was queued for `bytes` (OnPlainLeaving), or is over, whatever became of
  // it (OnPlainLeft).  Until then ApplyWeights passes the key over, LeavingBytes counts
  // it and IsLeaving answers for it, as for a key of a class.  With no size (`bytes` 0:
  // its sender gave none and the medium tells none) the key is marked all the same and
  // LeavingBytes counts nothing for it.  The pool's lock is held.
  void OnPlainLeaving(const std::string& key, uint32_t backend_id, uint64_t bytes);
  void OnPlainLeft(const std::string& key);

  // True once any pool was named, by a table or by a put; lets the hot path
  // skip work that only classes need.  No lock.
  bool Active() const { return active_.load(std::memory_order_relaxed); }
  // True while some rule in force has a weight other than 1.  No lock.
  bool Weighted() const { return weighted_.load(std::memory_order_relaxed); }
  // True while some stored key has a class record.  No lock: a hint that lets
  // the pool skip a lookup made only to tell the rules of a read or a touch.
  bool HasRecords() const { return records_.load(std::memory_order_relaxed) != 0; }

  // ---- decisions and events (called by the pool, with its lock held) ----
  //
  // `key` is the key's node in the pool's table.  A key stored without a class
  // (no record) is left as it is by every call here, and decided as the tier
  // decides.  A call that names a medium is made while the node still names
  // the one before; the pool points the node at the new medium afterwards.

  // A put of `bytes` arrives carrying this class (`pool` is not empty).
  PutDecision OnPut(const std::string& pool, uint32_t tag, uint64_t bytes);
  // The put was stored on `backend_id`.  A record left over from an earlier
  // object of that name is replaced; without a class it is only forgotten.
  void OnStored(PoolPlacedKey* key, ClassId cls, uint32_t backend_id, TierType tier,
                uint64_t bytes);
  // `bytes`: what a read takes back (ResolvedReadBytes), value bytes not pages.
  // `served`: the medium this read was answered from; UNKNOWN = where the record says the key is.
  void OnAccess(PoolPlacedKey* key, bool read, uint64_t bytes = 0,
                TierType served = TierType::UNKNOWN);
  // A transition moved the key to `backend_id`, from a medium of tier `from`.
  // `for_read`: the promotion was made for a read in progress, which is then counted on
  // the tier the key was on; false for a copy made ahead of any read (a prefetch), whose
  // later reads count where they are served.
  void OnMoved(PoolPlacedKey* key, uint32_t backend_id, TierType tier, TierType from,
               bool promotion, uint64_t bytes, bool for_read = true);
  // The pool now reads the key from another of its copies, on `backend_id`.
  // Not a move: nothing is counted but where the key is, and for how much: `bytes` is what
  // THAT medium charges for the copy it holds (0: it does not tell, and the record keeps
  // what it had).  A key counted on a medium is counted for that medium's bytes.
  void OnRepointed(PoolPlacedKey* key, uint32_t backend_id, TierType tier, uint64_t bytes = 0);
  // The key is stored no more: its record is counted as dropped and removed.
  // The pool takes the node out of its table afterwards.
  void OnDropped(PoolPlacedKey* key);
  // A demotion of the key off the medium it is on was queued (`leaving`), or
  // is over without having moved it (not `leaving`).  A move, a repoint and a
  // drop end it by themselves.  Until then ApplyWeights passes the key over
  // and LeavingBytes counts it.
  void OnLeaving(PoolPlacedKey* key, bool leaving);
  // An admitted put that no medium had room for.
  void OnRefused(ClassId cls, uint64_t bytes);
  // The key's class record, or null for a key stored without a class.
  const PoolRuleRecord* RecordOf(const PoolPlacedKey& key) const {
    return key.second.record == 0 ? nullptr : &RecordAt(key.second.record);
  }
  bool ShouldDemote(const PoolPlacedKey& key) const;
  PoolRulePromote Promote(const PoolPlacedKey& key) const;
  double Weight(const PoolPlacedKey& key) const;

  // The pool is emptying its key table (ClearLocal), and with it every class
  // record: the orders and the live counts go; tables and totals stay.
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
  // The offers of the medium's windows that ApplyWeights has looked up so far.
  uint64_t OffersWeighedForTest() const;
  // The most keys one hold of the lock looked up or collected in ApplyWeights.
  uint64_t MostWeighedInAHoldForTest() const;
  // Every record ApplyWeights has looked at so far: offers, pools, classes, keys.
  uint64_t VisitsForTest() const;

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
  struct Class {
    ClassStats stats;
    // The class's stored keys: backend id -> the ones on that medium.  One
    // order a medium, because eviction asks for the class's coldest keys on
    // the medium it evicts from (ApplyWeights).  A key that changes medium
    // (OnMoved) or class (Retag) keeps its number, so it joins the other
    // order exactly where its last use puts it, in O(log n); a store or an
    // access gives it the highest number there is, which goes on the end in
    // amortized O(1).  No order is kept empty.  An order holds no copy of a
    // key: it points at the key's node in the pool's table.
    std::map<uint32_t, PoolKeyOrder> orders;
    // The class's keys that are leaving a medium (OnLeaving), by the medium, under the
    // numbers they had in `orders`: taken out of it while their demotion is queued and
    // put back where they were if it ends without having moved them.  ApplyWeights reads
    // `orders` alone, so it never steps over the keys a pass has already sent away,
    // however many they are.
    std::map<uint32_t, PoolKeyOrder> leaving;
  };
  struct Pool {
    std::string name;
    PoolRuleTable table;
    PoolRuleTable at_start;  // what LoadJson gave it; the built-in table without
    std::map<uint32_t, Class> classes;
  };

  uint32_t PoolIndexLocked(const std::string& pool);
  Class& ClassOfLocked(const PoolRuleRecord& record);
  // A stored key of `cls` leaves the class's order on the medium it is on.
  void UnlinkLocked(Class* cls, PoolPlacedKey* key);
  // The same, and its entry joins `target` where its number puts it.  The
  // caller gives the record its new class, or the pool the node its new
  // medium, afterwards.
  void RelinkLocked(Class* cls, PoolPlacedKey* key, PoolKeyOrder* target);
  // The key's record follows it to `backend_id`: the order it is in and the
  // class's live counts.  `bytes` other than 0 replaces what the record has.
  void RelocateLocked(PoolPlacedKey* key, uint32_t backend_id, TierType tier, uint64_t bytes);
  const PoolRule& RuleOfLocked(const PoolRuleRecord& record) const;
  // Class records, by number.  They are kept in blocks so that a record stays
  // where it is while others come and go, and a dropped key's record is given
  // to the next put: no allocation for a put in the steady state.  shortcut:
  // the blocks are kept for the life of the pool; give back the ones a long
  // run of drops emptied if a pool is ever seen to shrink for good.
  static constexpr uint32_t kRecordsPerBlock = 4096;
  PoolRuleRecord& RecordAt(uint32_t number) {
    return record_blocks_[number / kRecordsPerBlock][number % kRecordsPerBlock];
  }
  const PoolRuleRecord& RecordAt(uint32_t number) const {
    return record_blocks_[number / kRecordsPerBlock][number % kRecordsPerBlock];
  }
  uint32_t NewRecordLocked();
  void FreeRecordLocked(uint32_t number);
  void UnstoreLocked(PoolPlacedKey* key, Class* cls);
  void RefreshFlagsLocked();
  static size_t Bucket(double idle_s);

  // The pool's: its lock guards everything below as it guards the key table.
  std::mutex* const lock_;
  PoolPlacements* const keys_;
  std::vector<Pool> pools_;
  std::unordered_map<std::string, uint32_t> pool_index_;
  std::vector<std::unique_ptr<PoolRuleRecord[]>> record_blocks_;
  std::vector<uint32_t> free_records_;  // numbers of records given back
  uint32_t next_record_ = 1;            // the first number never given out; 0 is "no record"
  // Hash of each dropped key -> when it was last used; dropped_fifo_ bounds it.
  std::unordered_map<uint64_t, int64_t> dropped_;
  std::deque<std::pair<uint64_t, int64_t>> dropped_fifo_;
  const int64_t started_unix_s_;
  std::atomic<bool> active_{false};
  std::atomic<bool> weighted_{false};
  std::atomic<uint32_t> records_{0};  // class records in use (HasRecords)
  Clock clock_;
  // The number of the last store or access (PoolKeyOrder).  64 bits: a billion uses
  // a second would take 584 years to wrap it.
  uint64_t uses_ = 0;
  uint64_t keys_weighed_ = 0;            // KeysWeighedForTest
  uint64_t offers_weighed_ = 0;          // OffersWeighedForTest
  uint64_t most_weighed_in_a_hold_ = 0;  // MostWeighedInAHoldForTest
  uint64_t visits_ = 0;                  // VisitsForTest
  // Backend id -> the bytes of its keys that are leaving it (OnLeaving).
  std::map<uint32_t, uint64_t> leaving_bytes_;
  // The keys of no class that are leaving: key -> (the medium, the bytes counted).
  std::unordered_map<std::string, std::pair<uint32_t, uint64_t>> plain_leaving_;
  // Every mark of a key as leaving a medium, of a class or not, in the order the marks
  // were made (LeavingKeys): medium -> (the mark's number -> the key and the number of its
  // class record, 0 without one).  A mark is here from when it is made (OnLeaving,
  // OnPlainLeaving) until it is cleared, whatever clears it.
  struct Mark {
    std::string key;
    uint32_t record = 0;
  };
  std::map<uint32_t, std::map<uint64_t, Mark>> marks_;
  // Key -> (the medium it is marked as leaving, its mark's number): to find the mark.
  std::unordered_map<std::string, std::pair<uint32_t, uint64_t>> mark_of_;
  uint64_t marks_made_ = 0;  // the number of the last mark made
  void MarkLocked(const std::string& key, uint32_t backend_id, uint32_t record);
  void UnmarkLocked(const std::string& key);
  // The record's key is leaving no more, whatever ended it.
  void LeftLocked(PoolRuleRecord* record, uint32_t backend_id);
};

}  // namespace mori::umbp
