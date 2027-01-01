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
#include <deque>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "umbp/distributed/pool/pool_policy.h"
#include "umbp/distributed/pool/pool_rules.h"
#include "umbp/distributed/pool/tier_transition.h"
#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {

struct PoolAllocateResult {
  uint32_t backend_id = BackendRegistry::kMaxBackends;
  AllocateResult allocation;
  // Failed because another writer is storing this key right now.
  bool in_flight = false;
  // The key's pool rule does not admit it (PoolRule::admit): nothing was
  // allocated, and a retry gets the same answer until the rule changes.
  bool declined = false;
  // No pages are handed out: the slot is in a host-resident tier the writer
  // cannot name, and the writer's source is exportable HBM, so this node's GPU
  // copies it straight into the tier when the write commits.
  bool owner_pull = false;
};

// A remote node's registered memory, as the ranges that lie in it name it. An
// L1 block is hundreds of ranges in a handful of registrations: the ranges
// share one descriptor instead of carrying a copy each.
class FabricDirectMemory {
 public:
  FabricDirectMemory() = default;
  FabricDirectMemory(TransferRef ref)  // NOLINT(google-explicit-constructor)
      : ref_(std::make_shared<const TransferRef>(std::move(ref))) {}
  // Null for a range that names no memory. Ranges of one registration that
  // came in one request return the same address.
  const TransferRef* Get() const { return ref_.get(); }

 private:
  std::shared_ptr<const TransferRef> ref_;
};

// One byte range of an object and where it lives in a remote node's
// exportable HBM: the source of an owner-pull write, or the destination of an
// owner-push read.
struct FabricDirectRange {
  uint64_t object_offset = 0;
  uint64_t size = 0;
  FabricDirectMemory remote;
  uint64_t remote_offset = 0;
};

// The node on the other end of an owner-pull or owner-push.
struct FabricDirectPeer {
  std::string node_id;
  std::string engine_desc;
};

struct PoolSlotRef {
  uint32_t backend_id = BackendRegistry::kMaxBackends;
  uint64_t local_slot_id = 0;
};

struct PoolCommitRequest {
  PoolSlotRef slot;
  std::string key;
  // Owner-pull slots only: ranges of the writer's HBM that tile the object.
  std::vector<FabricDirectRange> pull;
};

struct PoolCommitResult {
  uint32_t backend_id = BackendRegistry::kMaxBackends;
  CommitResult commit;
  // An owner pull may still be reading the writer's source memory.
  bool completion_unknown = false;
};

struct PoolResolvedEntry {
  uint32_t backend_id = BackendRegistry::kMaxBackends;
  TierType tier = TierType::UNKNOWN;
  ResolvedEntry resolved;
};

// What PeerPool::Evict did with one request.
enum class PoolEvictOutcome {
  kNone,            // nothing freed: no such copy, or a read lease / pin holds it
  kFreed,           // the copy was dropped
  kDemotionQueued,  // queued for the transition worker, which frees the source
  kInFlight,        // another transition owns the key and will move or free it
};

struct PoolEvictResult {
  std::string key;
  uint64_t bytes_freed = 0;  // by the time Evict returned; 0 for a queued demotion
  PoolEvictOutcome outcome = PoolEvictOutcome::kNone;
};

// Why a key is being removed. A tiered pool answers the two intents
// differently, so the caller has to say which one it means instead of leaving
// it to the tier configuration.
enum class PoolEvictMode {
  // Free the one copy the request names: demoted if its tier has an offload
  // target, else dropped.  Other copies are left alone.
  kReclaim,
  // Drop the key from every backend on the peer regardless of tier
  // configuration or scope, for when the value itself must stop existing.
  kDiscard,
};

// One key to evict, and which of its copies (a key can live on several media).
struct PoolEvictRequest {
  std::string key;
  TierType tier = TierType::UNKNOWN;                    // UNKNOWN: the medium holding the placement
  uint32_t backend_id = BackendRegistry::kMaxBackends;  // overrides tier when set
  // Capacity charge for queued demotions of unclassified keys.
  uint64_t bytes = 0;
  // Dropped also where the tier would move it to the next one.
  bool drop = false;
};

// The implicit peer-local default Pool. It owns logical key placement and
// delegates backend choice to PoolPolicy; BackendRegistry continues to own the
// physical storage instances. This keeps the first Pool layer behaviorally
// compatible while creating the seam for weighted and tiered policies.
class PeerPool {
 public:
  PeerPool(BackendRegistry* backends, std::unique_ptr<PoolPolicy> policy,
           TransferEngine* transfer_engine = nullptr);
  ~PeerPool();

  BackendRegistry* Backends() const { return backends_; }

  // ---- One-hop UALink paths for a host-resident tier ----
  //
  // Host memory cannot be exported to the fabric, so a GPU on another tray
  // cannot name this node's DRAM. This node's own GPU can address both its
  // DRAM and exportable HBM on the other tray, so it does the copy:
  //  * owner pull: a remote write commits by this node reading the writer's
  //    HBM straight into the tier (see PoolAllocateResult::owner_pull);
  //  * owner push: a remote read is served by this node writing the tier's
  //    bytes straight into the reader's HBM (PushToReader).
  // `peers` registers the other node's engine and must outlive the pool.
  void EnableFabricDirect(PeerDirectory* peers) { fabric_peers_ = peers; }
  bool FabricDirectEnabled() const {
    return fabric_peers_ != nullptr && transfer_engine_ != nullptr;
  }
  // Copies the requested ranges of each key into the reader's HBM. One entry
  // per key: false for a key that is missing, not directly addressable, or
  // whose copy failed. A key its medium reports busy (an SSD read waiting for
  // staging pages) is asked for again once the rest of the batch is copied,
  // and is false only if the rounds that moved nothing have taken
  // UMBP_RESOLVE_BUSY_TIMEOUT_MS in all, or `cancelled` (asked between
  // rounds: the reader gave up) says so. Returns only when every posted copy
  // has finished.
  std::vector<bool> PushToReader(const std::vector<std::string>& keys,
                                 const std::vector<std::vector<FabricDirectRange>>& ranges,
                                 const FabricDirectPeer& reader,
                                 const std::function<bool()>& cancelled = {});
  struct FabricDirectStats {
    uint64_t pulled_writes = 0;
    uint64_t pulled_bytes = 0;
    uint64_t pushed_reads = 0;
    uint64_t pushed_bytes = 0;
    uint64_t failures = 0;
  };
  FabricDirectStats GetFabricDirectStats() const {
    return {pulled_writes_.load(std::memory_order_relaxed),
            pulled_bytes_.load(std::memory_order_relaxed),
            pushed_reads_.load(std::memory_order_relaxed),
            pushed_bytes_.load(std::memory_order_relaxed),
            fabric_direct_failures_.load(std::memory_order_relaxed)};
  }

  // Per-pool management rules and the per-class counters behind them; see
  // pool_rules.h.  They work on this pool's key table under this pool's lock:
  // the calls a caller makes through here (tables, re-tag, state, listing) are
  // safe from any thread while the pool runs.
  PoolRules& Rules() { return rules_; }
  const PoolRules& Rules() const { return rules_; }

  std::vector<PoolAllocateResult> BatchAllocate(const std::vector<PoolPlacementRequest>& requests);
  // `writer` names the remote node when any request carries pull ranges.
  std::vector<PoolCommitResult> BatchCommit(const std::vector<PoolCommitRequest>& requests,
                                            const FabricDirectPeer* writer = nullptr);
  std::vector<bool> BatchAbort(const std::vector<PoolSlotRef>& slots);
  // `reader` and `extents` (parallel to `keys`, or null) are passed to every
  // backend asked (see MediumBackend::BatchResolve).
  // Optional reads_file_ref(i) runs outside operation_mutex_ while holding
  // lifecycle_mutex_ shared. It must never clear the pool. For a host fallback,
  // only the resolve that supplies the pages counts as a class read.
  std::vector<PoolResolvedEntry> BatchResolve(
      const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs = false,
      ResolveReader reader = ResolveReader::kRemote,
      const std::vector<ObjectExtent>* extents = nullptr,
      const std::function<bool(size_t)>* reads_file_ref = nullptr);
  // Existence only, in request order. Cheaper than BatchResolve, which
  // heap-copies the page vector of every key it finds -- work an existence
  // check discards. Changes nothing.
  std::vector<bool> BatchContains(const std::vector<std::string>& keys);
  // BatchContains for keys a client means to read next: leases what it finds
  // for UMBP_LOOKUP_LEASE_MS, since evicting a key between the lookup and the
  // read fails that read.  Recency stays put: a lookup asks about more than
  // the client reads (a hybrid model asks for its state at every boundary and
  // reads one), and renewing all of it would keep what is never read over
  // what is.  A medium that takes no lookup lease (SSD) renews instead.  With
  // UMBP_LOOKUP_LEASE_MS=0 this is BatchContains.
  std::vector<bool> Lookup(const std::vector<std::string>& keys);
  // Copies keys held on SSD into DRAM of the same tier, else of a tier above, so
  // the coming read is served from DRAM. The SSD copy stays, and the oldest
  // prefetched copies are dropped past `budget_bytes`. Returns the keys copied.
  size_t Prefetch(const std::vector<std::string>& keys, uint64_t budget_bytes);

  // Refresh recency on each copy, record class touches and return the number of copies touched.
  size_t BatchTouch(const std::vector<std::string>& keys);

  // After a remote reader's copy: is each (backend, key, generation) it was
  // resolved against still the copy here?  False when the backend is gone or
  // the copy was freed or replaced since, so the reader drops what it read.
  // The three vectors are parallel; one answer per key, in order.
  // `release`: the reader is also done with every copy named, so each backend
  // may stop holding it for that reader (MediumBackend::BatchFinishReads).
  std::vector<bool> ValidateResolved(const std::vector<uint32_t>& backend_ids,
                                     const std::vector<std::string>& keys,
                                     const std::vector<uint64_t>& generations,
                                     bool release = false);

  // The single eviction entry point (master EvictKey and local eviction).
  // Drops happen before it returns; demotions are only queued.  One result per
  // request, in order.
  std::vector<PoolEvictResult> Evict(const std::vector<PoolEvictRequest>& requests,
                                     PoolEvictMode mode);
  // Every key unscoped: freed from the medium that currently holds it.
  std::vector<PoolEvictResult> Evict(const std::vector<std::string>& keys, PoolEvictMode mode);
  void ClearLocal();
  std::vector<KvEvent> DrainPendingEvents();
  std::vector<KvEvent> SnapshotOwnedKeysForFullSync();
  std::map<std::string, LogicalTierCapacity> LogicalTierCapacities() const;
  std::string LogicalTierForBackend(uint32_t backend_id) const;

  std::optional<uint32_t> PlacementBackend(const std::string& key) const;
  size_t PlacementCount() const;
  TierTransitionMetrics TransitionMetrics() const;
  // Reads this peer served, by the logical tier that held the key. Says whether
  // a tier policy is actually keeping hot data where it was supposed to.
  std::map<std::string, uint64_t> TierReadHits() const;
  // The two above plus the live depth of the transition queue, in one pass:
  // what the metrics tick samples.  It is one pass rather than three because
  // the tick needs the pool lock for the totals and the read hits whatever it
  // does, so taking it once costs nothing extra -- and because three passes
  // would publish three different instants, which is how a scrape comes to show
  // an empty queue beside totals that just moved.  The queue's own lock is
  // taken inside the pool lock, the order every other path here uses.
  TierTransitionSnapshot TransitionSnapshot() const;

  // Background watermark eviction for one backend: at `high` usage, Evict()
  // its coldest keys down to `low`.  A backend with a contiguous need
  // (TierCapacity::contiguous_need_bytes) also gets a pass under `high`.
  // Puts only wake the worker.  False for an
  // unknown backend or watermarks outside 0 < low < high <= 1.
  bool EnableLocalEviction(uint32_t backend_id, double high_watermark, double low_watermark);
  // Replace, while the pool runs, the watermarks of the locally evicting backends the call
  // names: every one of medium `tier`, or with `backend_name` the one registered under that
  // name.  A logical tier those backends belong to offloads by the same pair, and both are
  // replaced in one commit.  The next eviction pass uses it.  False with *error set, and
  // nothing changed, unless 0 < low < high <= 1, some named backend evicts here, and every
  // member of a watermark-offload tier the call reaches is named (the tier has one pair).
  bool SetEvictionWatermarks(TierType tier, double high_watermark, double low_watermark,
                             std::string* error = nullptr, const std::string& backend_name = {});
  // The pair in force for each locally evicting backend.
  std::vector<EvictionWatermarks> EvictionWatermarksInForce() const;
  LocalEvictionMetrics LocalEvictionStats() const;
  // Test seam: the (high, low) pair logical tier `tier` offloads by.
  std::pair<double, double> TierWatermarksForTest(size_t tier) const {
    std::lock_guard<std::mutex> lock(operation_mutex_);
    return {tier_watermarks_.at(tier).high, tier_watermarks_.at(tier).low};
  }
  // Test seam: one synchronous pass.  Returns keys dropped or queued.
  size_t RunLocalEvictionOnceForTest() { return LocalEvictionPass(); }
  // Test seam includes stale jobs waiting for the worker to discard them.
  bool TransitionsIdleForTest() {
    std::lock_guard<std::mutex> lock(transition_mutex_);
    return queued_transition_keys_.empty() && transition_queue_.empty() && !transition_running_;
  }
  // Test seam: how many keys the watermark scans have looked at so far.
  uint64_t WatermarkScannedForTest() const {
    std::lock_guard<std::mutex> lock(operation_mutex_);
    return watermark_scanned_;
  }
  // Test seam: the work counted as queued for each tier (queued_by_tier_).
  std::vector<size_t> QueuedByTierForTest() {
    std::lock_guard<std::mutex> lock(transition_mutex_);
    return queued_by_tier_;
  }
  // UMBP_EVICT_DEMOTION_RETRY_MS override; set it before queueing work.
  void SetEvictDemotionRetryBudgetForTest(std::chrono::milliseconds budget) {
    evict_demotion_retry_budget_ = budget;
  }
  // Test seam: whether the gate of the fabric copy lock is held. An abort
  // holds it while it waits for the lock, a copy for an instant on its way
  // through.
  bool FabricWriteQueuedForTest() {
    if (!fabric_direct_gate_.try_lock()) return true;
    fabric_direct_gate_.unlock();
    return false;
  }

  // Victims for a backend over its watermark, coldest first, before the
  // medium's own order: (tier, logical tier, bytes) -> offers, or nullopt when
  // unavailable.  The master's GetEvictionCandidates in peer-driven mode.
  using EvictionCandidateSource = std::function<std::optional<std::vector<EvictionOffer>>(
      TierType tier, const std::string& logical_tier, uint64_t bytes)>;
  // `in_process`: the source answers from this process's own memory, in
  // bounded time (the L1 pools). It is then asked on the eviction thread and
  // its answer used at once, each time one runs out, so the medium's own order
  // only covers what the source has nothing for; an empty answer is not asked
  // for again for kRankedCandidatesMinInterval.
  // `held`: whoever answers has what it names in a cache of its own, and writes
  // it here again when it lets go of it. That is dropped, not moved to the next
  // tier, where it would take the place of keys only this pool has. It is asked
  // for only while that is worth the second write (`NamesPay`): when a key
  // would go for good that was used lately (fifteen minutes;
  // UMBP_L1_STORE_EVICT_HELD_WITHIN_MS), or a tier's moves to the next fall
  // behind.
  void SetEvictionCandidateSource(EvictionCandidateSource source, bool in_process = false,
                                  bool held = false);
  void SetNamedWhileUsedWithinForTest(std::chrono::milliseconds within);

  // Told what this pool drops of its own accord, with no pool lock held: the
  // drops of Evict() (before each batch, then what became of it), a demotion
  // that could not be carried out (after), and ClearLocal.  For an owner of a
  // faster cache above this pool that remembers which keys it has put here.
  // A key that is only demoted to a lower tier is not reported: it can still
  // be read.  gone[i]: no backend of this pool holds keys[i] any more.
  struct DropObserver {
    std::function<void(const std::vector<std::string>& keys)> will_drop;
    std::function<void(const std::vector<std::string>& keys, const std::vector<bool>& gone)>
        dropped;
    std::function<void()> cleared;
  };
  void SetDropObserver(DropObserver observer);

 private:
  // The tier pages of an owner-pull slot, withheld from the writer and filled
  // by this node when the write commits.
  struct PullSlot {
    std::vector<PageLocation> pages;
    uint64_t page_size = 0;
    uint64_t size = 0;
  };
  // BatchContains, or with `lease` Lookup.
  std::vector<bool> FindKeys(const std::vector<std::string>& keys, bool lease);
  // See the definition: the source GPU's HBM backend first, among equals.
  void PreferSourceDevice(int device, std::vector<uint32_t>* order) const;
  struct PendingPlacement {
    uint32_t backend_id = BackendRegistry::kMaxBackends;
    uint64_t local_slot_id = 0;
    std::chrono::steady_clock::time_point expires_at = std::chrono::steady_clock::time_point::max();
    std::shared_ptr<const PullSlot> pull;
    // The class the put carried, applied when the slot commits.
    PoolRules::ClassId cls;
  };
  class DirectPlan;
  // Adds to `plan`, under `tag`, the copies that read the writer's ranges
  // into `slot`'s tier pages. False, with nothing added, when the ranges do
  // not account for the whole object or do not fit the pages; nothing of the
  // object is then published.
  bool AppendPullItems(uint32_t backend_id, const PullSlot& slot,
                       const std::vector<FabricDirectRange>& ranges, size_t tag,
                       DirectPlan* plan) const;
  // Makes the other node's mori-io engine known to this one, under a name of
  // its own so it never collides with that node's entry as a storage peer.
  bool KnowsFabricPeer(const char* role, const FabricDirectPeer& peer) const;
  PeerDirectory* fabric_peers_ = nullptr;
  // The copies this node's GPU makes for other nodes share this lock, so the
  // batches of several readers and writers are copied side by side. A push (a
  // read of this node's tier) only reads pages its resolve holds in place; an
  // owner pull (a write into this node's tier) only writes the pages of slots
  // its commit has claimed. An abort takes the lock exclusively and waits for
  // every copy in flight: it would otherwise answer while this node's GPU is
  // still reading the writer's memory or writing pages the abort frees.
  // On glibc std::shared_mutex lets a new copy in while an abort is waiting,
  // so by itself it would keep the abort out for as long as copies overlap.
  // Hence the gate: an abort holds fabric_direct_gate_ while it waits for the
  // lock and lets it go once it has the lock, and a copy passes through the
  // gate before it takes the lock. The price: once an abort is waiting, a copy
  // that never returns holds back every later copy, not only the abort. And a
  // path that shares the lock must not wait for a copy that has yet to pass
  // the gate: a waiting abort holds that copy back, and the two would wait for
  // each other. (A repeated commit waits for its slot under the lock: the
  // commit filling that slot shares the lock already.)
  std::shared_mutex fabric_direct_mutex_;
  std::mutex fabric_direct_gate_;
  // The slots owner pulls are filling: added under operation_mutex_ when a
  // commit claims them, removed when that commit returns. A repeated commit of
  // one of them waits for that, so it answers only once the first one's copy
  // has finished. pulling_mutex_ is taken inside operation_mutex_ or alone.
  std::mutex pulling_mutex_;
  std::condition_variable pulling_done_;
  std::set<std::pair<uint32_t, uint64_t>> pulling_slots_;
  std::atomic<uint64_t> pulled_writes_{0};
  std::atomic<uint64_t> pulled_bytes_{0};
  std::atomic<uint64_t> pushed_reads_{0};
  std::atomic<uint64_t> pushed_bytes_{0};
  std::atomic<uint64_t> fabric_direct_failures_{0};

  struct TransitionJob {
    TierTransitionKind kind = TierTransitionKind::kOffload;
    std::string key;
    uint32_t source_backend_id = BackendRegistry::kMaxBackends;
    LogicalTierGraph::TierIndex source_tier = 0;
    uint8_t attempts = 0;
    // An eviction demotion's retries are bounded by time from its first attempt.
    std::chrono::steady_clock::time_point first_attempt{};
    bool evict = false;  // from Evict(): ignores watermarks; drops once retries run out
    // A promotion made for a read in progress (PromoteForRead), which pool rules count
    // where the key was; false for a copy made ahead of any read (Prefetch).
    bool for_read = false;
    // Retries keep this token. Inline promotions have token zero.
    uint64_t token = 0;
    // When this attempt went on transition_queue_. The queue's oldest-age gauge
    // subtracts it from the clock at the sample, so an idle queue's age keeps
    // climbing. Re-stamped on a retry: the backoff between attempts is not time
    // the job spent waiting for a worker, and re-stamping is what keeps the
    // deque ordered by it. Unset for a job that never queued.
    std::chrono::steady_clock::time_point queued_at{};
    // What the source medium charged for the key when the job was queued, for
    // the queued-bytes gauge. Zero when the medium does not say (Holding leaves
    // charged_bytes at 0) -- the gauge then undercounts rather than guessing.
    uint64_t bytes = 0;
  };

  // What the copy phase needs, resolved while the pool lock is still held.
  struct TransitionPlan {
    bool valid = false;
    bool remove_source = false;
    std::vector<uint32_t> targets;
  };

  // False if the key already has a job or the worker is stopping.
  bool EnqueueTransition(TransitionJob job);
  // What `backend_id` charges for `key`, 0 when it does not say. Requires
  // operation_mutex_, which is where a job's size is taken before it queues.
  uint64_t ChargedBytesLocked(const std::string& key, uint32_t backend_id) const;
  bool TransitionQueued(const std::string& key);  // queued or running
  // True for an inline promotion or a job still bound to its original placement.
  bool TransitionCurrent(const TransitionJob& job);
  // Invalidate pending work before removing a key. Requires operation_mutex_.
  void UnbindTransitionLocked(const std::string& key);
  void TransitionWorkerLoop();
  void StopTransitionWorker();
  void DropEvictedCopyLocked(const TransitionJob& job);

  struct LocalEvictionWatermarks {
    double high = 0.0;
    double low = 0.0;
  };
  // A locally evicting backend: its pair in force, the pair it was enabled
  // with, and how many times SetEvictionWatermarks has replaced it since.
  struct LocalEviction : LocalEvictionWatermarks {
    LocalEvictionWatermarks at_start;
    uint64_t version = 0;
  };
  void WakeLocalEviction();  // put path: one atomic exchange, no capacity read
  void LocalEvictionLoop();
  void StopLocalEviction();
  size_t LocalEvictionPass();  // lowest tier first; returns keys evicted
  size_t ReclaimBackend(uint32_t backend_id, const LocalEvictionWatermarks& watermarks);
  // Whether to drop what the caches above hold rather than the medium's own
  // coldest. The one costs a second write later. It pays where the other would
  // cost a key that was in use lately: the medium's coldest in the lowest tier,
  // and in a tier over one that is full, the coldest of that. In a tier that is
  // `all_but_full` although the next has room, it frees at once.
  bool NamesPay(uint32_t backend_id, bool all_but_full) const;
  // Whether local eviction alone makes room in the tier: a cache above names
  // what it holds, which an offload at the watermark would not ask for.
  bool LeftToLocalEviction(LogicalTierGraph::TierIndex tier) const;
  std::optional<std::vector<EvictionOffer>> RankedCandidates(uint32_t backend_id, TierType tier,
                                                             uint64_t bytes,
                                                             std::chrono::milliseconds wait);

  void TouchLocked(const std::string& key);
  void ForgetAccessLocked(const std::string& key);
  // Whether this read should promote the key out of `source_tier`, per that
  // tier's trigger. Counts the read for an kOnHits tier, so call it once per read.
  bool PromoteOnReadLocked(const std::string& key, LogicalTierGraph::TierIndex source_tier);
  // Promotes what this read should, before it runs, and repoints `preferred` at
  // each promoted copy so the read is served from there.
  void PromoteForRead(const std::vector<std::string>& keys,
                      std::vector<std::optional<uint32_t>>* preferred);
  // Backend that currently holds the key, or kMaxBackends. The placement index
  // is process-local and can be stale or empty (after a restart, or once
  // another path evicted the key), so the backends are the authority.
  uint32_t FindOwnerLocked(const std::string& key) const;
  // The backend holding the copy a request names, or kMaxBackends.
  uint32_t EvictSourceLocked(const PoolEvictRequest& request) const;
  // Re-points the placement at a surviving copy (or forgets the key); drops
  // run unlocked, so it re-checks the backends.
  void RepairAfterDropLocked(const std::string& key);
  // The one place a stored key's medium changes outside a store or a
  // transition: the key's class record, if it has one, follows it there.
  void RepointLocked(PoolPlacedKey* placed, uint32_t backend_id);
  // The key's entry, made if it has none, pointing at `backend_id`.  `at` is
  // where a lookup the caller already made found the key, or end().
  PoolPlacements::iterator PlaceLocked(PoolPlacements::iterator at, const std::string& key,
                                       uint32_t backend_id);
  PoolPlacements::iterator PlaceLocked(const std::string& key, uint32_t backend_id);
  // The key is stored no more: its class record is closed as dropped and its
  // entry leaves the table.
  void ForgetLocked(PoolPlacements::iterator placement);
  TierType TierOfLocked(uint32_t backend_id) const;
  // Queues at most `max_count` offload candidates for one tier, oldest first,
  // and reports how many it queued. Bounded on purpose: a peer can hold
  // millions of placements, so neither the scan nor the queue may be
  // proportional to that.
  size_t EnqueueWatermarkCandidatesLocked(LogicalTierGraph::TierIndex tier, size_t max_count);
  // The key's placement is on another tier now: last to come in that one's order.
  void MoveAccessLocked(const PoolPlacedKey& placed);
  void MaybeEnqueueWatermarkOffloadLocked();
  bool WatermarkDrivenLocked(const TransitionJob& job) const;
  TransitionPlan PlanTransitionLocked(const TransitionJob& job);
  void FinishTransitionLocked(const TransitionJob& job, const TierTransitionResult& result);
  // Plans under `lock`, releases it for the byte copy, then reacquires it to
  // publish the outcome. Holding it across the copy would stall every
  // allocate / commit / resolve on the peer for the duration of an SSD write.
  TierTransitionResult RunTransition(std::unique_lock<std::mutex>& lock, const TransitionJob& job);

  BackendRegistry* backends_;
  std::unique_ptr<PoolPolicy> policy_;
  TransferEngine* transfer_engine_;
  std::shared_ptr<const LogicalTierGraph> tier_graph_;
  TierTransitionExecutor transition_executor_;
  // UMBP_LOOKUP_LEASE_MS, read once per pool; zero turns lookup leases off.
  const std::chrono::milliseconds lookup_lease_ttl_;
  // Only watermark-driven offload consumes recency order. On-evict policies
  // name their victim explicitly, and non-tiered pools never read the LRU.
  bool track_access_order_ = false;

  // Resolve and commit dispatch deliberately drop operation_mutex_ while
  // thread-safe backends do their work. ClearLocal takes this exclusively so it
  // cannot invalidate an SSD staging result while a resolve is between its plan
  // and publish phases, or wipe a key a commit is still writing.
  mutable std::shared_mutex lifecycle_mutex_;
  // Protects policy decisions and placement updates.
  mutable std::mutex operation_mutex_;
  // The pool's key table: one entry per stored key, with the medium that holds
  // it and, for a key stored with a class, its pool-rules record (see
  // pool_rules.h).  Every use by the pool is a point lookup, insert or erase.
  // Keeping this unordered avoids string comparisons in BatchResolve's publish
  // critical section.
  PoolPlacements placements_;
  // Work on placements_ under operation_mutex_; they keep no key table and no
  // lock of their own.
  PoolRules rules_;
  // A migration may install its target while an independent read lease delays
  // source deletion. Eviction retries must drain only that source, never fan
  // out and delete the durable target.
  std::unordered_map<std::string, std::unordered_set<uint32_t>> draining_sources_;
  // Keys whose bytes are being copied right now, with the pool lock released.
  // Eviction defers to the copy instead of racing it, and ClearLocal waits for
  // the set to drain so a late target commit cannot resurrect a wiped key.
  std::unordered_set<std::string> migrating_keys_;
  std::condition_variable transition_idle_cv_;
  struct PrefetchedCopy {
    std::string key;
    uint32_t copy_id = BackendRegistry::kMaxBackends;    // DRAM copy
    uint32_t source_id = BackendRegistry::kMaxBackends;  // SSD original
    uint64_t bytes = 0;
  };
  // Oldest first. Approximate: a copy another path dropped still counts until popped.
  std::deque<PrefetchedCopy> prefetched_;
  uint64_t prefetched_bytes_ = 0;
  std::unordered_map<std::string, PendingPlacement> pending_keys_;
  std::map<std::pair<uint32_t, uint64_t>, std::string> pending_slots_;
  // Where a key stands in `access_order_`.
  struct Access {
    LogicalTierGraph::TierIndex tier = 0;
    std::list<std::string>::iterator at;
  };
  std::unordered_map<std::string, Access> last_access_;
  // Reads served for a key from a tier whose trigger is kOnHits. Separate from
  // last_access_, which is an LRU position and carries no count. Cleared when the
  // promotion is queued and whenever the key leaves the access index, so it
  // cannot outlive the key it counts for.
  std::unordered_map<std::string, uint32_t> promote_hit_counts_;
  // Hottest key is at the front, a list for each tier: what a tier moves down
  // it finds without going through the keys of the tiers below, which are the
  // older ones and can be many. A key that comes to a tier is its hottest, as
  // in the medium's own order. Stable list iterators let a touch splice an
  // existing key without allocating a tree node or copying the key.
  std::vector<std::list<std::string>> access_order_;
  // Keys the watermark scans have looked at, for a test.
  uint64_t watermark_scanned_ = 0;
  // Earliest next scan per tier, moved forward only when a scan found nothing
  // to queue. A pressured tier with no candidates must not make every commit
  // batch pay for another walk.
  std::vector<std::chrono::steady_clock::time_point> tier_scan_backoff_;
  // Each tier's watermarks for watermark offload: the policy's until
  // SetEvictionWatermarks replaces them.
  std::vector<LocalEvictionWatermarks> tier_watermarks_;
  TierTransitionMetrics transition_metrics_;
  std::map<std::string, uint64_t> tier_read_hits_;
  // Invalidates a resolve plan if a clear completed while it was dispatched.
  uint64_t clear_epoch_ = 0;

  mutable std::mutex transition_mutex_;
  std::condition_variable transition_cv_;
  std::deque<TransitionJob> transition_queue_;
  // A key can be reused while its previous transition is queued or running.
  // Only the job whose token matches the current binding may act on that placement.
  struct TransitionBinding {
    uint64_t token = 0;
    LogicalTierGraph::TierIndex tier = 0;
  };
  using TransitionBindings = std::unordered_map<std::string, TransitionBinding>;
  TransitionBindings queued_transition_keys_;
  uint64_t transition_tokens_ = 0;   // the last token given out; guarded by transition_mutex_
  bool transition_running_ = false;  // the worker has a job off the queue
  // Count live bindings per source tier to avoid redundant scans. A stale job
  // can remain queued after its binding and count have been removed.
  std::vector<size_t> queued_by_tier_;
  // The binding at `bound` ends; transition_mutex_ is held.
  void EndBindingLocked(TransitionBindings::iterator bound);
  bool stop_transition_worker_ = false;
  std::thread transition_worker_;
  std::chrono::milliseconds evict_demotion_retry_budget_{30000};  // transition worker only

  // Local watermark eviction.  local_evict_mutex_ guards local_evict_,
  // stop_local_evict_ and the worker's start.
  mutable std::mutex local_evict_mutex_;
  std::condition_variable local_evict_cv_;
  std::map<uint32_t, LocalEviction> local_evict_;
  bool stop_local_evict_ = false;
  std::atomic<bool> local_evict_wake_{false};  // lets a put skip the lock
  std::thread local_evict_worker_;
  std::mutex local_evict_pass_mutex_;  // one pass at a time (worker vs test seam)
  std::atomic<uint64_t> local_evict_rounds_{0};
  std::atomic<uint64_t> local_evict_keys_{0};
  std::atomic<uint64_t> local_evict_no_candidate_{0};
  std::atomic<uint64_t> local_evict_stalled_{0};
  std::atomic<uint64_t> local_evict_master_keys_{0};
  EvictionCandidateSource candidate_source_;  // guarded by local_evict_mutex_
  bool candidate_source_in_process_ = false;  // guarded by local_evict_mutex_
  bool candidate_source_held_ = false;        // guarded by local_evict_mutex_
  // `NamesPay`: what has not been used for longer is hardly asked for again,
  // and the second write is certain. Guarded by local_evict_mutex_.
  std::chrono::milliseconds named_while_used_within_;
  std::shared_ptr<const DropObserver> drop_observer_;  // guarded by local_evict_mutex_
  std::shared_ptr<const DropObserver> DropObserverNow() const;
  // At most one source query in flight per backend; pass thread only.  Last
  // member, so a pending query is joined before anything else goes away.
  struct RankedQuery {
    std::chrono::steady_clock::time_point started{};
    // In-process source: it had nothing to name; not asked again before this.
    std::chrono::steady_clock::time_point empty_until{};
    std::future<std::optional<std::vector<EvictionOffer>>> answer;
  };
  std::map<uint32_t, RankedQuery> ranked_queries_;
};

}  // namespace mori::umbp
