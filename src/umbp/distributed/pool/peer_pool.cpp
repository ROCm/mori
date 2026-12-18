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
// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
#include "umbp/distributed/pool/peer_pool.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "umbp/common/env_time.h"
#include "umbp/common/parallel_for.h"
#include "umbp/distributed/range_map.h"

namespace mori::umbp {

namespace {

// How long a retryable eviction demotion keeps retrying before its copy is
// dropped.  Time, not a count: the faults it rides out last a wall-clock
// interval, and a short queue would burn a count in milliseconds.
std::chrono::milliseconds EvictDemotionRetryBudget() {
  static const auto v = GetEnvMilliseconds("UMBP_EVICT_DEMOTION_RETRY_MS",
                                           std::chrono::milliseconds(30000), /*min_allowed=*/0);
  return v;
}
// Pause before a lone retry, so waiting out pressure does not spin the worker.
constexpr std::chrono::milliseconds kEvictRetryIdlePause{20};

// A lookup lease past this would only keep keys from eviction for nothing (and
// overflow the deadline arithmetic for absurd values).
constexpr std::chrono::milliseconds kMaxLookupLeaseTtl{std::chrono::minutes(10)};

// One tier over one backend that never offloads or promotes (pure SSD): no
// transition to plan, so a resolve can take the policy-free direct path.
// `bytes` of `key` as the medium charges them: whole pages, or a record on a
// file of records.  Pool rules count and budget in these units so they add up
// with the medium's own figures.
uint64_t CapacityBytes(const MediumBackend* backend, const std::string& key, uint64_t bytes) {
  return backend == nullptr ? bytes : backend->ChargedBytes(key, bytes);
}

bool TrivialTierGraph(const LogicalTierGraph& graph) {
  if (graph.TierCount() != 1) return false;
  const auto& node = graph.NodeAt(0);
  return node.members.size() == 1 && node.offload_to.empty() &&
         node.promote_trigger == PoolPromoteTrigger::kNever;
}

// One watermark scan queues at most this many keys; the worker tops the queue
// up after each completed offload, so a tier still drains all the way down to
// its low watermark without ever queueing its whole key set at once.
constexpr size_t kWatermarkCandidateBatch = 64;
// Floor between scans. Without it every commit batch arriving above the high
// watermark would re-walk the placements.
constexpr auto kWatermarkScanInterval = std::chrono::milliseconds(5);

// Keys per Evict() call, so one call never holds the pool lock for a whole drain.
constexpr size_t kLocalEvictBatch = 64;
// The least a weighted eviction round is started for while keys are on their
// way: one part in this many of the band between the watermarks.
constexpr double kWeightedRoundShare = 8.0;
// Wakes are the main signal; the poll catches growth no wake reported.
constexpr auto kLocalEvictPollInterval = std::chrono::milliseconds(100);
constexpr auto kLocalEvictMinGap = std::chrono::milliseconds(1);  // between passes
// Per backend, between candidate-source queries.
constexpr auto kRankedCandidatesMinInterval = std::chrono::milliseconds(200);
// How long a pass waits on its first query (a small index answers in time); a
// slower answer is taken when ready, unless older than the max age.
constexpr auto kRankedCandidatesWait = std::chrono::milliseconds(20);
constexpr auto kRankedCandidatesMaxAge = std::chrono::seconds(3);

// A ranking names keys with their value sizes; a pass sets offers against what the medium
// has in use.  Each offer becomes what the medium charges for that value (CapacityBytes:
// whole pages on a page medium, a record or whole blocks on an SSD), wherever the ranking
// was asked.  Not a rounding to the medium's page: an SSD's page is its staging page, and
// a key of 8 KiB counted as 64 KiB or 2 MiB ended the pass after one.  A key the ranking
// gives no size for counts as one page of the medium, as it did: it has to count.
void ChargeOffers(const MediumBackend* medium, std::vector<EvictionOffer>* offers) {
  if (medium == nullptr) return;
  const uint64_t page = medium->PageSize();
  for (auto& offer : *offers) {
    offer.bytes = offer.bytes == 0 ? page : CapacityBytes(medium, offer.key, offer.bytes);
  }
}

uint64_t UsedBytes(const TierCapacity& capacity) {
  return capacity.total_bytes > capacity.available_bytes
             ? capacity.total_bytes - capacity.available_bytes
             : 0;
}

// How many keys a weighted pass asks the rules, or a medium, about in one hold of a lock.
constexpr size_t kLeavingKeysPerHold = 4096;

// The least time between two readings of a medium that a pass makes only because the
// rules' count says the whole of what it has to free is on its way already.  The count
// cannot tell a mark that will not leave (a lease keeps the key, the source is gone and
// the mark not yet cleared), and nothing wakes the pass for those; a reading walks every
// key that is leaving, and the pass is woken for every key that lands.  The pace the
// ranking source is asked at when it has nothing to name: both are the pass asking for
// what no wake tells it.
constexpr auto kLeavingReadInterval = kRankedCandidatesMinInterval;

// One reading of a medium for an eviction pass: the bytes in use, and what the medium said
// of the keys the rules mark as leaving it.  A mark says a key is on its way out, and a
// marked key is taken to be unless the medium has said otherwise:
//   `going`: held, and nothing keeps it -> what it takes of the capacity (`going_bytes` in
// all).  These and the bytes in use are of one hold of the medium's lock.
//   `excluded`: confirmed NOT on its way out, with the bytes the rules count for it
// (PoolRules::LeavingBytes).  A lease keeps it here (its copy lands and the source stays),
// or it is not held any more while its mark is still there (a source is removed before its
// mark is cleared; a discard dropped it while its demotion was queued): its bytes are in
// the rules' count and will not come off the bytes in use.
//   A mark the reading did not ask about (made after the walk passed it) is in neither:
// not known, so on its way.
// `stayed`: the keys of `counted` that are still here and are not going.
struct LeavingReading {
  uint64_t used = 0;
  uint64_t going_bytes = 0;
  std::unordered_map<std::string, uint64_t> going;
  std::vector<std::pair<std::string, uint64_t>> excluded;
  std::unordered_set<std::string> stayed;
};

// The marks are read first, then the medium: a bounded number of keys to a hold of the
// pool's lock and of the medium's, and neither lock inside the other.  Up to
// kLeavingKeysPerHold keys the medium answers for all of them and for the bytes in use in
// one hold, so the two are of one moment.  Past that the bytes in use are read with the
// last of them: a source freed between two holds is then counted as going and is out of the
// bytes in use too, which leaves the pass short by it until the next round, not over.
LeavingReading ReadLeaving(PoolRules* rules, MediumBackend* backend, uint32_t backend_id,
                           const std::unordered_map<std::string, uint64_t>& counted) {
  std::vector<std::pair<std::string, uint64_t>> marked;
  PoolRules::LeavingCursor cursor;
  while (rules->LeavingKeys(backend_id, kLeavingKeysPerHold, &cursor, &marked)) {
  }
  // Each name once, before the medium is asked: whatever the walk returned, a source is
  // charged once.  `told`: the rules' bytes for the marked names, in the same order.
  std::vector<std::string> names;
  std::vector<uint64_t> told;
  names.reserve(marked.size() + counted.size());
  told.reserve(marked.size());
  std::unordered_set<std::string> seen;
  seen.reserve(marked.size() + counted.size());
  for (auto& [key, bytes] : marked) {
    if (!seen.insert(key).second) continue;
    names.push_back(std::move(key));
    told.push_back(bytes);
  }
  const size_t marks = names.size();
  for (const auto& [key, bytes] : counted) {
    if (seen.count(key) == 0) names.push_back(key);
  }
  LeavingReading now;
  for (size_t at = 0;; at += kLeavingKeysPerHold) {
    const size_t end = std::min(names.size(), at + kLeavingKeysPerHold);
    const bool last = end == names.size();
    std::vector<std::string> asked(std::make_move_iterator(names.begin() + at),
                                   std::make_move_iterator(names.begin() + end));
    const auto holdings = backend->Holdings(asked, last ? &now.used : nullptr);
    for (size_t i = 0; i < asked.size() && i < holdings.size(); ++i) {
      const bool is_mark = at + i < marks;
      if (is_mark && holdings[i].held && holdings[i].evictable) {
        // As the medium charges it; the rules' own figure where the medium tells none.
        const uint64_t bytes =
            holdings[i].charged_bytes != 0 ? holdings[i].charged_bytes : told[at + i];
        if (now.going.emplace(std::move(asked[i]), bytes).second) now.going_bytes += bytes;
        continue;
      }
      if (holdings[i].held && counted.count(asked[i]) != 0) now.stayed.insert(asked[i]);
      // Marked, and the medium says it is not on its way: leased, or not held any more.
      if (is_mark) now.excluded.emplace_back(std::move(asked[i]), told[at + i]);
    }
    if (last) break;
  }
  return now;
}

}  // namespace

PeerPool::PeerPool(BackendRegistry* backends, std::unique_ptr<PoolPolicy> policy,
                   TransferEngine* transfer_engine)
    : backends_(backends),
      policy_(std::move(policy)),
      transfer_engine_(transfer_engine),
      tier_graph_(policy_ == nullptr ? nullptr : policy_->TierGraph()),
      transition_executor_(backends, transfer_engine),
      // How long a lookup keeps the keys it finds from eviction, so the load
      // that follows it still finds them; 0 takes no lease.
      lookup_lease_ttl_(
          std::min(GetEnvMilliseconds("UMBP_LOOKUP_LEASE_MS", std::chrono::milliseconds(5000),
                                      /*min_allowed=*/0),
                   kMaxLookupLeaseTtl)),
      rules_(&operation_mutex_, &placements_) {
  if (backends_ != nullptr) {
    uint64_t keys = 0;
    for (uint32_t id = 0; id < BackendRegistry::kMaxBackends; ++id) {
      auto* backend = backends_->Get(id);
      if (backend == nullptr || backend->Tier() == TierType::SSD) continue;
      keys += KeyIndexReserve(backend->Capacity().total_bytes, backend->PageSize());
    }
    placements_.reserve(keys);
  }
  if (tier_graph_ != nullptr) {
    // A tier graph without an engine would accept offload and promotion rules
    // and then silently fail every one of them, leaving the topology looking
    // configured while nothing ever moves.
    if (transfer_engine == nullptr) {
      throw std::invalid_argument(
          "PeerPool: a tiered policy requires a TransferEngine to move bytes between "
          "backends");
    }
    tier_scan_backoff_.assign(tier_graph_->TierCount(), std::chrono::steady_clock::time_point{});
    queued_by_tier_.assign(tier_graph_->TierCount(), 0);
    for (size_t tier = 0; tier < tier_graph_->TierCount(); ++tier) {
      const auto& node = tier_graph_->NodeAt(tier);
      tier_watermarks_.push_back({node.high_watermark, node.low_watermark});
    }
    for (size_t tier = 0; tier < tier_graph_->TierCount(); ++tier) {
      const auto& node = tier_graph_->NodeAt(tier);
      if (node.trigger == PoolOffloadTrigger::kWatermark && !node.offload_to.empty()) {
        track_access_order_ = true;
        break;
      }
    }
    evict_demotion_retry_budget_ = EvictDemotionRetryBudget();
    transition_worker_ = std::thread(&PeerPool::TransitionWorkerLoop, this);
  }
}

PeerPool::~PeerPool() {
  StopLocalEviction();  // first: a pass may still be using the transition worker
  StopTransitionWorker();
}

bool PeerPool::EnqueueTransition(TransitionJob job) {
  std::lock_guard<std::mutex> lock(transition_mutex_);
  if (stop_transition_worker_) return false;
  if (!queued_transition_keys_
           .try_emplace(job.key, TransitionBinding{transition_tokens_ + 1, job.source_tier})
           .second) {
    return false;
  }
  job.token = ++transition_tokens_;
  if (job.source_tier < queued_by_tier_.size()) ++queued_by_tier_[job.source_tier];
  transition_queue_.push_back(std::move(job));
  transition_cv_.notify_one();
  return true;
}

bool PeerPool::TransitionQueued(const std::string& key) {
  std::lock_guard<std::mutex> lock(transition_mutex_);
  return queued_transition_keys_.count(key) != 0;
}

bool PeerPool::TransitionCurrent(const TransitionJob& job) {
  if (job.token == 0) return true;  // never queued: run in place, for the placement at hand
  std::lock_guard<std::mutex> lock(transition_mutex_);
  const auto bound = queued_transition_keys_.find(job.key);
  return bound != queued_transition_keys_.end() && bound->second.token == job.token;
}

void PeerPool::EndBindingLocked(TransitionBindings::iterator bound) {
  const size_t tier = bound->second.tier;
  if (tier < queued_by_tier_.size() && queued_by_tier_[tier] > 0) --queued_by_tier_[tier];
  queued_transition_keys_.erase(bound);
}

void PeerPool::UnbindTransitionLocked(const std::string& key) {
  std::lock_guard<std::mutex> lock(transition_mutex_);
  const auto bound = queued_transition_keys_.find(key);
  if (bound != queued_transition_keys_.end()) EndBindingLocked(bound);
}

void PeerPool::DropEvictedCopyLocked(const TransitionJob& job) {
  if (migrating_keys_.count(job.key) != 0) return;
  auto* source = backends_ == nullptr ? nullptr : backends_->Get(job.source_backend_id);
  if (source == nullptr) return;
  const auto evicted = source->Evict({job.key});
  if (!evicted.empty() && evicted.front().bytes_freed > 0) ++transition_metrics_.dropped;
  RepairAfterDropLocked(job.key);
}

void PeerPool::StopTransitionWorker() {
  {
    std::lock_guard<std::mutex> lock(transition_mutex_);
    stop_transition_worker_ = true;
    transition_queue_.clear();
    queued_transition_keys_.clear();
    std::fill(queued_by_tier_.begin(), queued_by_tier_.end(), 0);
  }
  transition_cv_.notify_all();
  if (transition_worker_.joinable()) transition_worker_.join();
}

void PeerPool::TouchLocked(const std::string& key) {
  if (!track_access_order_) return;
  auto access = last_access_.find(key);
  if (access != last_access_.end()) {
    access_order_.splice(access_order_.begin(), access_order_, access->second);
    return;
  }
  access_order_.push_front(key);
  last_access_.emplace(key, access_order_.begin());
}

void PeerPool::ForgetAccessLocked(const std::string& key) {
  promote_hit_counts_.erase(key);
  auto access = last_access_.find(key);
  if (access == last_access_.end()) return;
  access_order_.erase(access->second);
  last_access_.erase(access);
}

bool PeerPool::PromoteOnReadLocked(const std::string& key,
                                   LogicalTierGraph::TierIndex source_tier) {
  const auto& tier = tier_graph_->NodeAt(source_tier);
  if (rules_.HasRecords()) {
    // A pool rule, where the key has one, overrides the tier's trigger.
    const auto placement = placements_.find(key);
    switch (placement == placements_.end() ? PoolRulePromote::kTier : rules_.Promote(*placement)) {
      case PoolRulePromote::kNever:
        return false;
      case PoolRulePromote::kOnRead:
        return true;
      case PoolRulePromote::kTier:
        break;
    }
  }
  switch (tier.promote_trigger) {
    case PoolPromoteTrigger::kNever:
      return false;
    case PoolPromoteTrigger::kOnRead:
      return true;
    case PoolPromoteTrigger::kOnHits: {
      const uint32_t hits = ++promote_hit_counts_[key];
      if (hits < tier.promote_hits) return false;
      // The count has done its job; leaving it behind would promote again on
      // the next read if this promotion does not move the key.
      promote_hit_counts_.erase(key);
      return true;
    }
  }
  return false;
}

uint32_t PeerPool::FindOwnerLocked(const std::string& key) const {
  if (policy_ == nullptr || backends_ == nullptr) return BackendRegistry::kMaxBackends;
  for (uint32_t backend_id : policy_->ReadOrder(*backends_)) {
    auto* backend = backends_->Get(backend_id);
    if (backend != nullptr && backend->Contains(key)) return backend_id;
  }
  return BackendRegistry::kMaxBackends;
}

size_t PeerPool::EnqueueWatermarkCandidatesLocked(LogicalTierGraph::TierIndex tier_index,
                                                  size_t max_count) {
  if (tier_graph_ == nullptr || max_count == 0) return 0;
  const auto& tier = tier_graph_->NodeAt(tier_index);
  if (tier.trigger != PoolOffloadTrigger::kWatermark || tier.offload_to.empty()) return 0;

  std::vector<TransitionJob> candidates;
  const auto consider = [&](const PoolPlacedKey& placed) {
    const std::string& key = placed.first;
    const uint32_t backend_id = placed.second.backend_id;
    if (tier_graph_->TierIndexForBackendId(backend_id) != tier_index) return;
    // Draining a member that is not itself under pressure frees nothing that
    // was scarce, and in a mixed-medium tier it would move keys off the roomy
    // member while the full one stays full.
    if (!tier_graph_->MemberAtOrAbove(backend_id, tier_watermarks_[tier_index].low)) return;
    if (migrating_keys_.count(key) != 0) return;
    // A class that is dropped rather than demoted is not offloaded ahead of time either.
    if (!rules_.ShouldDemote(placed)) return;
    candidates.push_back({TierTransitionKind::kOffload, key, backend_id, tier_index});
  };

  // Coldest first: access_order_ keeps the hottest key at the front, so walking
  // it backwards reaches the keys least likely to be read again first.
  for (auto it = access_order_.rbegin(); it != access_order_.rend(); ++it) {
    const std::string& key = *it;
    auto placement = placements_.find(key);
    if (placement == placements_.end()) continue;
    consider(*placement);
    if (candidates.size() >= max_count) break;
  }
  for (auto& candidate : candidates) EnqueueTransition(std::move(candidate));
  return candidates.size();
}

void PeerPool::MaybeEnqueueWatermarkOffloadLocked() {
  if (tier_graph_ == nullptr) return;
  const auto now = std::chrono::steady_clock::now();
  for (size_t tier_index = 0; tier_index < tier_graph_->TierCount(); ++tier_index) {
    const auto& tier = tier_graph_->NodeAt(tier_index);
    if (tier.trigger != PoolOffloadTrigger::kWatermark || tier.offload_to.empty() ||
        now < tier_scan_backoff_[tier_index] ||
        !tier_graph_->AtOrAbove(tier_index, tier_watermarks_[tier_index].high)) {
      continue;
    }
    {
      // Work is already queued for this tier; the worker tops it up as it
      // drains, so there is nothing to decide here.
      std::lock_guard<std::mutex> lock(transition_mutex_);
      if (queued_by_tier_[tier_index] > 0) continue;
    }
    if (EnqueueWatermarkCandidatesLocked(tier_index, kWatermarkCandidateBatch) == 0) {
      tier_scan_backoff_[tier_index] = now + kWatermarkScanInterval;
    }
  }
}

bool PeerPool::WatermarkDrivenLocked(const TransitionJob& job) const {
  // An eviction's demotion runs whatever the tier's own watermark says.
  return !job.evict && job.kind == TierTransitionKind::kOffload && tier_graph_ != nullptr &&
         tier_graph_->NodeAt(job.source_tier).trigger == PoolOffloadTrigger::kWatermark;
}

PeerPool::TransitionPlan PeerPool::PlanTransitionLocked(const TransitionJob& job) {
  TransitionPlan plan;
  if (tier_graph_ == nullptr) return plan;
  auto placement = placements_.find(job.key);
  if (placement == placements_.end() || placement->second.backend_id != job.source_backend_id) {
    return plan;
  }
  if (!migrating_keys_.insert(job.key).second) return plan;

  const bool promotion = job.kind == TierTransitionKind::kPromotion;
  const auto& source_tier = tier_graph_->NodeAt(job.source_tier);
  plan.remove_source = !promotion || source_tier.promote_mode == PoolTransitionMode::kMove;
  plan.targets = promotion ? tier_graph_->PromoteTargetOrder(job.source_tier, job.key)
                           : tier_graph_->TransitionTargetOrder(job.source_tier, job.key);
  plan.valid = true;
  ++transition_metrics_.attempted;
  return plan;
}

void PeerPool::FinishTransitionLocked(const TransitionJob& job,
                                      const TierTransitionResult& result) {
  migrating_keys_.erase(job.key);
  if (migrating_keys_.empty()) transition_idle_cv_.notify_all();
  // Before the outcome: a failed move may still have read and written.
  auto* source = backends_ == nullptr ? nullptr : backends_->Get(job.source_backend_id);
  if (source != nullptr && result.bytes_read != 0) {
    transition_metrics_.read_bytes[TierTypeName(source->Tier())] += result.bytes_read;
  }
  for (const auto& [tier, bytes] : result.bytes_written) {
    transition_metrics_.write_bytes[TierTypeName(tier)] += bytes;
  }
  // The attempt is counted for what the executor reported, whoever the key belongs to now;
  // it was counted as attempted when it was planned.  `succeeded` says the executor
  // verified the key on the target, which includes finding a copy already there and
  // reusing it.  It does not say that bytes were written (write_bytes, above, counts
  // those) nor that a placement was moved or still stands: after a clear there is none,
  // and the clear wipes what the copy wrote.
  if (!result.success) {
    ++transition_metrics_.failed;
    if (job.kind == TierTransitionKind::kPromotion) ++transition_metrics_.promote_failed;
    return;
  }
  ++transition_metrics_.succeeded;
  if (job.kind == TierTransitionKind::kPromotion) {
    transition_metrics_.promoted_bytes += result.bytes_moved;
  } else {
    transition_metrics_.offloaded_bytes += result.bytes_moved;
  }
  // The placement the job was made for ended while its copy ran (the copy ran with the
  // pool lock released; in practice everything was cleared, which waits for this copy
  // and then wipes what it wrote).  Whatever is under the key's name now is not this
  // job's to move: no placement is touched and nobody is woken.
  if (!TransitionCurrent(job)) return;
  // The target medium just grew without passing through BatchCommit.
  WakeLocalEviction();
  // The copy ran with the pool lock released, so another operation may have
  // re-placed the key meanwhile. Only the placement this transition started
  // from may be advanced to the target.
  auto placement = placements_.find(job.key);
  // A read that found the key on the target before this point has already repaired the
  // placement to it; the rules still have to hear of the move.
  if (placement != placements_.end() &&
      (placement->second.backend_id == job.source_backend_id ||
       placement->second.backend_id == result.target_backend_id)) {
    if (placement->second.record != 0) {
      auto* target = backends_ == nullptr ? nullptr : backends_->Get(result.target_backend_id);
      rules_.OnMoved(&*placement, result.target_backend_id,
                     target == nullptr ? TierType::UNKNOWN : target->Tier(),
                     source == nullptr ? TierType::UNKNOWN : source->Tier(),
                     job.kind == TierTransitionKind::kPromotion,
                     CapacityBytes(target, job.key, result.bytes_moved), job.for_read);
    }
    placement->second.backend_id = result.target_backend_id;
  }
  if (result.source_draining) {
    draining_sources_[job.key].insert(job.source_backend_id);
  } else {
    auto draining = draining_sources_.find(job.key);
    if (draining != draining_sources_.end()) {
      draining->second.erase(job.source_backend_id);
      if (draining->second.empty()) draining_sources_.erase(draining);
    }
  }
  // A parked copy reused as the target (ALREADY_EXISTS) is durable again.
  auto draining = draining_sources_.find(job.key);
  if (draining != draining_sources_.end()) {
    draining->second.erase(result.target_backend_id);
    if (draining->second.empty()) draining_sources_.erase(draining);
  }
}

// The promoting read lands in the upper tier once and is served from there.  It
// does not wait for that tier to drop below its high watermark: the headroom
// above it is for this; a promotion that finds no room leaves the read where it is.
void PeerPool::PromoteForRead(const std::vector<std::string>& keys,
                              std::vector<std::optional<uint32_t>>* preferred) {
  std::vector<size_t> at;
  std::vector<TransitionJob> jobs;
  std::vector<TransitionPlan> plans;
  {
    std::lock_guard<std::mutex> lock(operation_mutex_);
    if (tier_graph_ == nullptr) return;
    for (size_t i = 0; i < keys.size(); ++i) {
      if (!(*preferred)[i].has_value()) continue;
      const auto source_tier = tier_graph_->TierIndexForBackendId(*(*preferred)[i]);
      if (!source_tier.has_value() || *source_tier == tier_graph_->EntryTierIndex() ||
          migrating_keys_.count(keys[i]) != 0 || !PromoteOnReadLocked(keys[i], *source_tier)) {
        continue;
      }
      TransitionJob job{TierTransitionKind::kPromotion, keys[i], *(*preferred)[i], *source_tier};
      job.for_read = true;
      TransitionPlan plan = PlanTransitionLocked(job);
      if (!plan.valid) continue;
      at.push_back(i);
      jobs.push_back(std::move(job));
      plans.push_back(std::move(plan));
    }
  }
  if (jobs.empty()) return;

  // Several at once, so a batch keeps more than one device read in flight.
  constexpr int kPromoteThreads = 8;
  std::vector<TierTransitionResult> results(jobs.size());
  ParallelFor(jobs.size(), kPromoteThreads, [&](size_t j) {
    results[j] = transition_executor_.Execute(jobs[j].key, jobs[j].source_backend_id,
                                              plans[j].targets, plans[j].remove_source);
  });

  std::lock_guard<std::mutex> lock(operation_mutex_);
  for (size_t j = 0; j < jobs.size(); ++j) {
    FinishTransitionLocked(jobs[j], results[j]);
    if (results[j].success) (*preferred)[at[j]] = results[j].target_backend_id;
  }
}

// A copy, not a promotion: it only has to outlive the read it was made for, so
// the budget can drop it without demoting anything.
size_t PeerPool::Prefetch(const std::vector<std::string>& keys, uint64_t budget_bytes) {
  if (budget_bytes == 0 || keys.empty()) return 0;
  size_t copied = 0;
  std::vector<PrefetchedCopy> victims;
  {
    std::shared_lock<std::shared_mutex> lifecycle_lock(lifecycle_mutex_);
    std::vector<TransitionJob> jobs;
    std::vector<std::vector<uint32_t>> targets;
    {
      std::lock_guard<std::mutex> lock(operation_mutex_);
      if (tier_graph_ == nullptr || backends_ == nullptr) return 0;
      for (const auto& key : keys) {
        const auto placement = placements_.find(key);
        if (placement == placements_.end()) continue;
        const uint32_t source_id = placement->second.backend_id;
        auto* source = backends_->Get(source_id);
        const auto tier = tier_graph_->TierIndexForBackendId(source_id);
        if (source == nullptr || source->Tier() != TierType::SSD || !tier.has_value()) continue;
        // DRAM in the key's own tier first (weighted), then in the tiers above it.
        auto order = tier_graph_->WeightedMemberOrder(*tier, key);
        const auto upper = tier_graph_->PromoteTargetOrder(*tier, key);
        order.insert(order.end(), upper.begin(), upper.end());
        std::vector<uint32_t> dram;
        for (uint32_t id : order) {
          auto* member = backends_->Get(id);
          if (member != nullptr && member->Tier() == TierType::DRAM) dram.push_back(id);
        }
        if (dram.empty() || !migrating_keys_.insert(key).second) continue;
        ++transition_metrics_.attempted;
        jobs.push_back(TransitionJob{TierTransitionKind::kPromotion, key, source_id, *tier});
        targets.push_back(std::move(dram));
      }
    }
    if (jobs.empty()) return 0;

    // Several at once, so one request's keys keep every drive busy.
    constexpr int kPrefetchThreads = 8;
    std::vector<TierTransitionResult> results(jobs.size());
    ParallelFor(jobs.size(), kPrefetchThreads, [&](size_t j) {
      results[j] = transition_executor_.Execute(jobs[j].key, jobs[j].source_backend_id, targets[j],
                                                /*remove_source=*/false);
    });

    std::lock_guard<std::mutex> lock(operation_mutex_);
    for (size_t j = 0; j < jobs.size(); ++j) {
      FinishTransitionLocked(jobs[j], results[j]);
      if (!results[j].success) continue;
      ++copied;
      prefetched_.push_back(PrefetchedCopy{jobs[j].key, results[j].target_backend_id,
                                           jobs[j].source_backend_id, results[j].bytes_moved});
      prefetched_bytes_ += results[j].bytes_moved;
    }
    while (prefetched_bytes_ > budget_bytes && !prefetched_.empty()) {
      PrefetchedCopy oldest = std::move(prefetched_.front());
      prefetched_.pop_front();
      prefetched_bytes_ -= std::min(prefetched_bytes_, oldest.bytes);
      // Never the key's last copy.
      auto* source = backends_->Get(oldest.source_id);
      if (source == nullptr || !source->Contains(oldest.key)) continue;
      // Back on the source, so a tier with offload_to drops the copy instead of demoting it.
      auto placement = placements_.find(oldest.key);
      if (placement != placements_.end() && placement->second.backend_id == oldest.copy_id) {
        RepointLocked(&*placement, oldest.source_id);
      }
      victims.push_back(std::move(oldest));
    }
  }
  if (victims.empty()) return copied;
  // Evict takes the lifecycle lock itself.
  std::vector<PoolEvictRequest> requests;
  requests.reserve(victims.size());
  for (const auto& victim : victims) {
    requests.push_back(PoolEvictRequest{victim.key, TierType::UNKNOWN, victim.copy_id});
  }
  const auto results = Evict(requests, PoolEvictMode::kReclaim);
  // A copy still being read frees nothing: keep counting it, oldest first.
  std::lock_guard<std::mutex> lock(operation_mutex_);
  for (size_t i = victims.size(); i-- > 0;) {
    if (i < results.size() && results[i].outcome == PoolEvictOutcome::kFreed) continue;
    auto* copy = backends_->Get(victims[i].copy_id);
    if (copy == nullptr || !copy->Contains(victims[i].key)) continue;
    auto placement = placements_.find(victims[i].key);
    if (placement != placements_.end() && placement->second.backend_id == victims[i].source_id) {
      RepointLocked(&*placement, victims[i].copy_id);
    }
    prefetched_bytes_ += victims[i].bytes;
    prefetched_.push_front(std::move(victims[i]));
  }
  return copied;
}

TierTransitionResult PeerPool::RunTransition(std::unique_lock<std::mutex>& lock,
                                             const TransitionJob& job) {
  TierTransitionResult result;
  const auto plan = PlanTransitionLocked(job);
  if (!plan.valid) return result;

  lock.unlock();
  result = transition_executor_.Execute(job.key, job.source_backend_id, plan.targets,
                                        plan.remove_source);
  lock.lock();
  FinishTransitionLocked(job, result);
  return result;
}

void PeerPool::TransitionWorkerLoop() {
  for (;;) {
    TransitionJob job;
    {
      std::unique_lock<std::mutex> lock(transition_mutex_);
      transition_cv_.wait(lock,
                          [&] { return stop_transition_worker_ || !transition_queue_.empty(); });
      if (stop_transition_worker_ && transition_queue_.empty()) return;
      job = std::move(transition_queue_.front());
      transition_queue_.pop_front();
      transition_running_ = true;
    }
    bool retry = false;
    bool evict_retry = false;
    bool dropped_key = false;  // a demotion that could not be carried out dropped the copy
    bool dropped_key_gone = false;
    {
      std::unique_lock<std::mutex> lock(operation_mutex_);
      // The job is the key's while the key is bound to its token.  Once it is not (the
      // key was discarded, dropped or forgotten, or its name was committed again), the
      // job does nothing: no copy, no drop of the source, no word to the rules or to the
      // drop observer.  What is under the name now, if anything, is another object, with
      // marks and a job of its own.  Asked when the job comes off the queue and again
      // after its copy, which runs with this lock released.
      bool current = TransitionCurrent(job);
      if (current && tier_graph_ != nullptr) {
        const double low_watermark = tier_watermarks_[job.source_tier].low;
        const bool watermark_driven = WatermarkDrivenLocked(job);
        if (!watermark_driven || tier_graph_->AtOrAbove(job.source_tier, low_watermark)) {
          if (job.evict && job.first_attempt == std::chrono::steady_clock::time_point{}) {
            job.first_attempt = std::chrono::steady_clock::now();
          }
          const auto result = RunTransition(lock, job);
          current = TransitionCurrent(job);
          // The evicted copy is the only one: retry what can clear, and drop it
          // only once the budget is spent or the target can never take it.
          evict_retry =
              current && job.evict && !result.success && result.retryable &&
              std::chrono::steady_clock::now() - job.first_attempt < evict_demotion_retry_budget_;
          if (evict_retry) ++transition_metrics_.retried;
          if (current && job.evict && !result.success && !evict_retry) {
            DropEvictedCopyLocked(job);
            dropped_key_gone = FindOwnerLocked(job.key) == BackendRegistry::kMaxBackends;
            dropped_key = true;
          }
          const bool still_pressured =
              watermark_driven && tier_graph_->AtOrAbove(job.source_tier, low_watermark);
          retry =
              current && ((still_pressured && !result.success && job.attempts < 3) || evict_retry);
          // Keep the drain going without waiting for the next commit batch to
          // notice the tier is still above its low watermark. The scan skips
          // whatever is still queued, so this tops the batch back up rather
          // than duplicating it.
          if (current && still_pressured && result.success) {
            tier_scan_backoff_[job.source_tier] = std::chrono::steady_clock::time_point{};
            EnqueueWatermarkCandidatesLocked(job.source_tier, kWatermarkCandidateBatch);
          }
        }
      }
      // An eviction's demotion that will not be tried again and left the key
      // where it was (not run, or failed for good without dropping it): the key
      // is a candidate again.  A move and a drop have said so themselves.
      if (current && job.evict && !retry) {
        rules_.OnPlainLeft(job.key);  // a key of no class: its demotion is over
        auto placement = placements_.find(job.key);
        if (placement != placements_.end() &&
            placement->second.backend_id == job.source_backend_id) {
          rules_.OnLeaving(&*placement, false);
        }
      }
    }
    if (dropped_key) {
      const auto observer = DropObserverNow();
      if (observer != nullptr && observer->dropped) {
        observer->dropped({job.key}, {dropped_key_gone});
      }
    }
    if (evict_retry) {
      bool idle = false;
      {
        std::lock_guard<std::mutex> lock(transition_mutex_);
        idle = transition_queue_.empty();
      }
      if (idle) std::this_thread::sleep_for(kEvictRetryIdlePause);
    } else if (retry) {
      std::this_thread::sleep_for(std::chrono::milliseconds(uint64_t{1} << job.attempts));
    }
    {
      std::lock_guard<std::mutex> lock(transition_mutex_);
      transition_running_ = false;
      // Asked again: the retry's pause ran with no lock held, and the key is in no copy
      // then.  A job that is still the key's is queued again under the same token; one that
      // is not leaves the key's binding alone, which may be another job's by now.
      const auto bound = queued_transition_keys_.find(job.key);
      const bool current =
          bound != queued_transition_keys_.end() && bound->second.token == job.token;
      if (current && retry && !stop_transition_worker_) {
        if (job.attempts < UINT8_MAX) ++job.attempts;
        transition_queue_.push_back(std::move(job));  // still bound, still counted
        transition_cv_.notify_one();
      } else if (current) {
        EndBindingLocked(bound);
      }
      // Not current: its binding ended elsewhere, and its tier's count went with it.
    }
  }
}

// Moves the HBM backend on the writer's GPU to the front of `order`, when the
// policy's choices up to it are HBM too: it only reorders equals, never lifts a
// lower tier over a higher one. The rest keep their order as the fallbacks.
void PeerPool::PreferSourceDevice(int device, std::vector<uint32_t>* order) const {
  if (device < 0 || order->size() < 2) return;
  for (size_t i = 0; i < order->size(); ++i) {
    auto* backend = backends_->Get((*order)[i]);
    if (backend == nullptr || backend->Tier() != TierType::HBM || backend->BufferCount() == 0)
      return;
    const TransferRef buffer = backend->BufferRef(0);
    if (buffer.loc != mori::io::MemoryLocationType::GPU || buffer.device != device) continue;
    std::rotate(order->begin(), order->begin() + static_cast<std::ptrdiff_t>(i),
                order->begin() + static_cast<std::ptrdiff_t>(i) + 1);
    return;
  }
}

std::vector<PoolAllocateResult> PeerPool::BatchAllocate(
    const std::vector<PoolPlacementRequest>& requests) {
  std::lock_guard<std::mutex> operation_lock(operation_mutex_);
  std::vector<PoolAllocateResult> out(requests.size());
  if (backends_ == nullptr || policy_ == nullptr) return out;

  std::vector<std::vector<uint32_t>> put_orders(requests.size());
  std::vector<PoolRules::ClassId> classes(requests.size());
  std::vector<size_t> next_candidate(requests.size(), 0);
  std::vector<size_t> active;
  active.reserve(requests.size());
  for (size_t i = 0; i < requests.size(); ++i) {
    auto existing = placements_.find(requests[i].key);
    if (existing != placements_.end()) {
      auto* existing_backend = backends_->Get(existing->second.backend_id);
      if (existing_backend != nullptr && existing_backend->Contains(requests[i].key)) {
        out[i].backend_id = existing->second.backend_id;
        out[i].allocation.outcome = AllocateOutcome::kSuccessAlreadyExists;
        continue;
      }
      // The medium the entry names holds the key no more.  A move that has
      // copied it and removed its source has not finished yet: the key is on
      // the target.  Repointed, as RepairAfterDropLocked does, it keeps its
      // record (its class and label); forgotten and placed again it had none.
      const uint32_t moved_to = FindOwnerLocked(requests[i].key);
      if (moved_to != BackendRegistry::kMaxBackends) {
        PlaceLocked(existing, requests[i].key, moved_to);
        out[i].backend_id = moved_to;
        out[i].allocation.outcome = AllocateOutcome::kSuccessAlreadyExists;
        continue;
      }
      ForgetLocked(existing);
    }
    auto pending = pending_keys_.find(requests[i].key);
    if (pending != pending_keys_.end()) {
      if (pending->second.expires_at <= std::chrono::steady_clock::now()) {
        auto* pending_backend = backends_->Get(pending->second.backend_id);
        if (pending_backend != nullptr && pending->second.local_slot_id != 0) {
          pending_backend->BatchAbort({pending->second.local_slot_id});
        }
        pending_slots_.erase({pending->second.backend_id, pending->second.local_slot_id});
        pending_keys_.erase(pending);
      } else {
        // A second writer must retry until the reservation commits, aborts, or
        // reaches the same TTL as the backend slot. ALREADY_EXISTS would expose
        // uncommitted bytes; in_flight lets a local put count it as stored.
        out[i].allocation.outcome = AllocateOutcome::kFailed;
        out[i].in_flight = true;
        continue;
      }
    }

    // Rebuild the index before making a new placement decision: a persistent
    // backend may still own the key even though this process has no record.
    const uint32_t owner = FindOwnerLocked(requests[i].key);
    if (owner != BackendRegistry::kMaxBackends) {
      PlaceLocked(requests[i].key, owner);
      out[i].backend_id = owner;
      out[i].allocation.outcome = AllocateOutcome::kSuccessAlreadyExists;
      continue;
    }

    // Put decision: the put names the object's class, and an object whose
    // pool rule does not admit that class is not stored.  A key that is
    // already stored was answered above and keeps the class it has.
    PoolRules::PutDecision decision;
    if (!requests[i].rule_pool.empty()) {
      decision = rules_.OnPut(requests[i].rule_pool, requests[i].rule_tag, requests[i].size);
      if (!decision.admit) {
        out[i].allocation.outcome = AllocateOutcome::kFailed;
        out[i].declined = true;
        continue;
      }
      classes[i] = decision.cls;
      classes[i].label = requests[i].rule_label;
    }

    put_orders[i] = policy_->PutOrder(*backends_, requests[i]);
    // A class that is not written to a lower tier is not placed on one when
    // its entry tier is full either: that put fails instead of overflowing.
    // "Its tier" is the logical tier of the policy's first candidate: two tiers
    // may be of one medium, and one tier may hold several media.  Without a
    // tier graph it is the candidate's medium.  Taken before the writer's GPU
    // is preferred: that moves a pool of a lower tier of the same medium to
    // the front, and the class would be held to the lower tier.
    if (decision.entry_tier_only && put_orders[i].size() > 1) {
      const uint32_t first = put_orders[i].front();
      const auto* entry = backends_->Get(first);
      std::optional<LogicalTierGraph::TierIndex> entry_tier;
      if (tier_graph_ != nullptr) entry_tier = tier_graph_->TierIndexForBackendId(first);
      if (entry != nullptr) {
        put_orders[i].erase(std::remove_if(put_orders[i].begin() + 1, put_orders[i].end(),
                                           [&](uint32_t id) {
                                             const auto* candidate = backends_->Get(id);
                                             if (candidate == nullptr) return true;
                                             if (entry_tier.has_value()) {
                                               return tier_graph_->TierIndexForBackendId(id) !=
                                                      entry_tier;
                                             }
                                             return candidate->Tier() != entry->Tier();
                                           }),
                            put_orders[i].end());
      }
    }
    PreferSourceDevice(requests[i].preferred_device, &put_orders[i]);
    if (!put_orders[i].empty()) {
      const uint32_t selected = put_orders[i].front();
      pending_keys_[requests[i].key] = PendingPlacement{
          selected, 0, std::chrono::steady_clock::time_point::max(), nullptr, classes[i]};
      active.push_back(i);
    }
  }

  // Each round batches the requests targeting the same candidate. Only
  // NO_SPACE advances to the next deterministic policy candidate; generic
  // failures preserve their meaning and do not hide backend errors.
  while (!active.empty()) {
    std::map<uint32_t, std::vector<size_t>> by_backend;
    for (size_t index : active) {
      by_backend[put_orders[index][next_candidate[index]]].push_back(index);
    }
    std::vector<size_t> retry;
    // Moves a request onto its next policy candidate, or drops the reservation
    // once the candidates run out.
    auto advance = [&](size_t index) {
      ++next_candidate[index];
      if (next_candidate[index] >= put_orders[index].size()) {
        pending_keys_.erase(requests[index].key);
        return;
      }
      pending_keys_[requests[index].key] =
          PendingPlacement{put_orders[index][next_candidate[index]], 0,
                           std::chrono::steady_clock::time_point::max(), nullptr, classes[index]};
      retry.push_back(index);
    };

    for (const auto& [backend_id, indices] : by_backend) {
      auto* backend = backends_->Get(backend_id);
      if (backend == nullptr) {
        for (size_t index : indices) advance(index);
        continue;
      }

      std::vector<AllocateRequest> backend_requests;
      backend_requests.reserve(indices.size());
      for (size_t index : indices) {
        backend_requests.push_back(AllocateRequest{requests[index].key, requests[index].size,
                                                   requests[index].preferred_numa_node});
      }

      auto results = backend->BatchAllocate(backend_requests);
      for (size_t i = 0; i < indices.size(); ++i) {
        const size_t index = indices[i];
        if (i >= results.size()) {
          pending_keys_.erase(requests[index].key);
          continue;
        }
        out[index].backend_id = backend_id;
        out[index].allocation = std::move(results[i]);
        switch (out[index].allocation.outcome) {
          case AllocateOutcome::kSuccessAllocated: {
            const uint64_t slot_id = out[index].allocation.slot_id;
            const auto ttl_ms = out[index].allocation.pending_ttl_ms;
            const auto expires_at =
                ttl_ms == 0 ? std::chrono::steady_clock::time_point::max()
                            : std::chrono::steady_clock::now() + std::chrono::milliseconds(ttl_ms);
            pending_keys_[requests[index].key] =
                PendingPlacement{backend_id, slot_id, expires_at,
                                 PlanOwnerPull(requests[index], &out[index]), classes[index]};
            pending_slots_[{backend_id, slot_id}] = requests[index].key;
            break;
          }
          case AllocateOutcome::kSuccessAlreadyExists:
            PlaceLocked(requests[index].key, backend_id);
            pending_keys_.erase(requests[index].key);
            break;
          case AllocateOutcome::kFailed:
            pending_keys_.erase(requests[index].key);
            break;
          case AllocateOutcome::kFailedNoSpace:
            WakeLocalEviction();  // don't wait for the poll; the put never evicts
            advance(index);
            break;
        }
      }
    }
    active = std::move(retry);
  }
  if (rules_.Active()) {
    for (size_t i = 0; i < requests.size(); ++i) {
      const AllocateOutcome outcome = out[i].allocation.outcome;
      const bool failed =
          outcome == AllocateOutcome::kFailed || outcome == AllocateOutcome::kFailedNoSpace;
      if (failed && !out[i].declined && !out[i].in_flight) {
        rules_.OnRefused(classes[i], requests[i].size);
      }
    }
  }
  return out;
}

std::shared_ptr<const PeerPool::PullSlot> PeerPool::PlanOwnerPull(
    const PoolPlacementRequest& request, PoolAllocateResult* result) const {
  auto& allocation = result->allocation;
  if (!request.remote_writer || !request.writer_offers_pull || !FabricDirectEnabled() ||
      allocation.pages.empty() || allocation.file_ref.IsFile())
    return nullptr;
  auto* backend = backends_->Get(result->backend_id);
  if (backend == nullptr) return nullptr;
  // Pages the writer can name need no help: HBM, or host memory another
  // transport registered -- unless the fabric is all the writer has.
  const TransferRef storage = backend->BufferRef(allocation.pages.front().buffer_index);
  if (storage.loc != mori::io::MemoryLocationType::CPU ||
      (storage.HasMemoryDesc() && !request.writer_requires_fabric))
    return nullptr;
  auto slot = std::make_shared<PullSlot>();
  slot->pages = std::move(allocation.pages);
  slot->page_size = allocation.page_size;
  slot->size = request.size;
  allocation.pages.clear();
  allocation.descs.clear();
  result->owner_pull = true;
  return slot;
}

namespace {

// A local buffer as a bare copy endpoint: the planner needs the address, not
// the registration a remote peer would use to reach it.
TransferRef LocalBytes(const TransferRef& buffer) {
  return TransferRef::HostBytes(buffer.host_ptr, buffer.size, buffer.loc, buffer.device);
}

// Plans, posts and waits. Tags that were rejected or failed are marked.
void RunDirectCopies(TransferEngine* engine, const std::vector<TransferItem>& items,
                     std::vector<char>* failed, bool* settled = nullptr) {
  if (items.empty()) return;
  auto planned = engine->Plan(items);
  for (size_t tag : planned.rejected_tags) (*failed)[tag] = 1;
  // A rejected object posts nothing: drop the plans that carry only it.
  planned.plans.erase(std::remove_if(planned.plans.begin(), planned.plans.end(),
                                     [&](const TransferPlan& plan) {
                                       return std::all_of(
                                           plan.tags.begin(), plan.tags.end(),
                                           [&](size_t tag) { return (*failed)[tag] != 0; });
                                     }),
                      planned.plans.end());
  if (planned.plans.empty()) return;
  auto handle = engine->Submit(std::move(planned.plans));
  if (handle == nullptr) {
    std::fill(failed->begin(), failed->end(), 1);
    return;
  }
  std::vector<TransferFailure> failures;
  handle->Wait(&failures);
  for (const auto& failure : failures) {
    // FABRIC reports both submission and synchronization failures with this
    // code. Conservatively retain owner-pull destinations when GPU completion
    // cannot be distinguished from a completed failure.
    if (settled != nullptr &&
        failure.code == static_cast<uint32_t>(mori::io::StatusCode::ERR_GPU_OP))
      *settled = false;
    for (size_t tag : failure.tags)
      if (tag < failed->size()) (*failed)[tag] = 1;
  }
}

}  // namespace

bool PeerPool::KnowsFabricPeer(const char* role, const FabricDirectPeer& peer) const {
  if (fabric_peers_ == nullptr || peer.node_id.empty()) return false;
  // Registered once: a repeat would only reset the engine's routing cache.
  const std::string name = role + peer.node_id;
  return fabric_peers_->HasRemoteEngine(name) ||
         fabric_peers_->EnsureRemoteEngine(name, peer.engine_desc);
}

bool PeerPool::PullIntoSlot(uint32_t backend_id, const PullSlot& slot,
                            const std::vector<FabricDirectRange>& wanted, bool* settled) {
  auto* backend = backends_ == nullptr ? nullptr : backends_->Get(backend_id);
  if (backend == nullptr) return false;
  // The ranges must account for every byte the commit will publish.
  auto ranges = wanted;
  std::sort(ranges.begin(), ranges.end(),
            [](const auto& a, const auto& b) { return a.object_offset < b.object_offset; });
  uint64_t covered = 0;
  for (const auto& range : ranges) {
    if (range.size == 0 || range.object_offset != covered || range.size > slot.size - covered)
      return false;
    covered += range.size;
  }
  if (covered != slot.size) return false;

  std::vector<TransferItem> items;
  for (const auto& range : ranges) {
    const bool walked = ForEachRangePageFragment(
        slot.pages, slot.page_size, slot.size, range.object_offset, range.size,
        [&](size_t page, uint64_t tier_offset, size_t fragment, size_t copied) {
          TransferItem item;
          item.tag = 0;
          item.src = range.remote;
          item.src_offset = range.remote_offset + copied;
          item.dst = LocalBytes(backend->BufferRef(slot.pages[page].buffer_index));
          item.dst_offset = tier_offset;
          item.size = fragment;
          if (!item.dst.HasHostPtr() || tier_offset > item.dst.size ||
              fragment > item.dst.size - tier_offset)
            return false;
          items.push_back(std::move(item));
          return true;
        });
    if (!walked) return false;
  }
  std::vector<char> failed(1, 0);
  RunDirectCopies(transfer_engine_, items, &failed, settled);
  return failed[0] == 0;
}

std::vector<bool> PeerPool::PushToReader(const std::vector<std::string>& keys,
                                         const std::vector<std::vector<FabricDirectRange>>& ranges,
                                         const FabricDirectPeer& reader) {
  std::vector<bool> out(keys.size(), false);
  if (!FabricDirectEnabled() || ranges.size() != keys.size() || !KnowsFabricPeer("push:", reader))
    return out;
  // A local resolve: every hit carries a hold that keeps its pages where they
  // are until this function drops it, which is after the copies finish.
  auto resolved =
      BatchResolve(keys, /*include_descs=*/false, /*allow_file_refs=*/false, ResolveReader::kLocal);
  std::lock_guard<std::mutex> direct_lock(fabric_direct_mutex_);
  std::vector<TransferItem> items;
  std::vector<char> failed(keys.size(), 1);
  std::vector<uint64_t> bytes(keys.size(), 0);
  for (size_t i = 0; i < keys.size() && i < resolved.size(); ++i) {
    const auto& entry = resolved[i];
    const auto& found = entry.resolved;
    auto* backend = backends_->Get(entry.backend_id);
    if (!found.found || backend == nullptr || found.pages.empty() || found.page_size == 0 ||
        found.file_ref.IsFile() || ranges[i].empty())
      continue;
    // A staged medium may publish only a window of the object.
    const uint64_t window_begin = found.covered_size == 0 ? 0 : found.covered_offset;
    const uint64_t window_bytes = found.covered_size == 0 ? found.size : found.covered_size;
    const size_t first_item = items.size();
    bool ok = true;
    for (const auto& range : ranges[i]) {
      if (range.size == 0 || range.object_offset < window_begin ||
          range.object_offset - window_begin > window_bytes ||
          range.size > window_bytes - (range.object_offset - window_begin) ||
          range.remote_offset > range.remote.size ||
          range.size > range.remote.size - range.remote_offset) {
        ok = false;
        break;
      }
      ok = ForEachRangePageFragment(
          found.pages, found.page_size, window_bytes, range.object_offset - window_begin,
          range.size, [&](size_t page, uint64_t tier_offset, size_t fragment, size_t copied) {
            TransferItem item;
            item.tag = i;
            item.src = LocalBytes(backend->BufferRef(found.pages[page].buffer_index));
            item.src_offset = tier_offset;
            item.dst = range.remote;
            item.dst_offset = range.remote_offset + copied;
            item.size = fragment;
            if (!item.src.HasHostPtr() || tier_offset > item.src.size ||
                fragment > item.src.size - tier_offset)
              return false;
            items.push_back(std::move(item));
            return true;
          });
      if (!ok) break;
      bytes[i] += range.size;
    }
    if (!ok) {
      items.resize(first_item);
      continue;
    }
    failed[i] = 0;
  }
  RunDirectCopies(transfer_engine_, items, &failed);
  for (size_t i = 0; i < keys.size(); ++i) {
    out[i] = failed[i] == 0;
    if (out[i]) {
      pushed_reads_.fetch_add(1, std::memory_order_relaxed);
      pushed_bytes_.fetch_add(bytes[i], std::memory_order_relaxed);
    } else if (i < resolved.size() && resolved[i].resolved.found) {
      fabric_direct_failures_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return out;
}

std::vector<PoolCommitResult> PeerPool::BatchCommit(const std::vector<PoolCommitRequest>& requests,
                                                    const FabricDirectPeer* writer) {
  // Backend commits run without operation_mutex_; this keeps ClearLocal out meanwhile.
  std::shared_lock<std::shared_mutex> lifecycle_lock(lifecycle_mutex_);
  // A commit that carries pull ranges has this node's GPU read the writer's
  // memory. Taken before the slot is claimed, so a repeated commit of the same
  // slot answers only once the first one's copy has finished.
  const bool pulling = std::any_of(requests.begin(), requests.end(),
                                   [](const auto& request) { return !request.pull.empty(); });
  std::unique_lock<std::mutex> direct_lock(fabric_direct_mutex_, std::defer_lock);
  if (pulling) direct_lock.lock();
  std::unique_lock<std::mutex> operation_lock(operation_mutex_);
  std::vector<PoolCommitResult> out(requests.size());
  if (backends_ == nullptr) return out;
  // Owner-pull slots claimed below: request index -> the pages to fill.
  std::map<size_t, std::shared_ptr<const PullSlot>> to_pull;

  const auto release_pending = [&](const PoolSlotRef& slot) {
    auto pending = pending_slots_.find({slot.backend_id, slot.local_slot_id});
    if (pending == pending_slots_.end()) return;
    pending_keys_.erase(pending->second);
    pending_slots_.erase(pending);
  };

  std::map<uint32_t, std::vector<size_t>> by_backend;
  std::set<std::pair<uint32_t, uint64_t>> accepted_slots;
  for (size_t i = 0; i < requests.size(); ++i) {
    const auto slot_key =
        std::make_pair(requests[i].slot.backend_id, requests[i].slot.local_slot_id);
    if (requests[i].slot.backend_id >= BackendRegistry::kMaxBackends ||
        accepted_slots.find(slot_key) != accepted_slots.end()) {
      continue;
    }
    auto slot = pending_slots_.find(slot_key);
    if (slot == pending_slots_.end() || slot->second != requests[i].key) continue;
    auto pending = pending_keys_.find(slot->second);
    if (pending == pending_keys_.end() ||
        pending->second.backend_id != requests[i].slot.backend_id ||
        pending->second.local_slot_id != requests[i].slot.local_slot_id) {
      continue;
    }
    if (pending->second.expires_at <= std::chrono::steady_clock::now()) {
      auto* backend = backends_->Get(requests[i].slot.backend_id);
      if (backend != nullptr) backend->BatchAbort({requests[i].slot.local_slot_id});
      release_pending(requests[i].slot);
      continue;
    }
    // Claimed: a second commit of this slot finds nothing, and the key stays
    // reserved so racing puts see it in flight. No expiry: a hung commit pins it.
    if (pending->second.pull != nullptr) {
      // Claim the actual allocation under the backend lock: the reaper can
      // run independently of this pool and no time budget bounds a GPU copy.
      auto* backend = backends_->Get(requests[i].slot.backend_id);
      if (backend == nullptr || !backend->BeginOwnerPull(requests[i].slot.local_slot_id)) {
        if (backend != nullptr) backend->BatchAbort({requests[i].slot.local_slot_id});
        release_pending(requests[i].slot);
        fabric_direct_failures_.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      to_pull.emplace(i, pending->second.pull);
    }
    accepted_slots.insert(slot_key);
    pending_slots_.erase(slot);
    pending->second.expires_at = std::chrono::steady_clock::time_point::max();
    by_backend[requests[i].slot.backend_id].push_back(i);
  }

  // Unlocked: an SSD commit is the device write, and every lookup and read
  // needs this lock.
  operation_lock.unlock();
  // Fill the owner-pull slots first: the backend commit below publishes the
  // key, and until this copy has finished its pages hold nothing. An exception
  // leaves the backend hold intact: completion has not been confirmed.
  std::set<size_t> unfilled;
  std::set<size_t> unconfirmed;
  if (!to_pull.empty()) {
    const bool writer_known = writer != nullptr && KnowsFabricPeer("pull:", *writer);
    for (const auto& [index, slot] : to_pull) {
      bool settled = true;
      const bool copied = writer_known && PullIntoSlot(requests[index].slot.backend_id, *slot,
                                                       requests[index].pull, &settled);
      if (!settled) unconfirmed.insert(index);
      if (copied && settled) {
        pulled_writes_.fetch_add(1, std::memory_order_relaxed);
        pulled_bytes_.fetch_add(slot->size, std::memory_order_relaxed);
        continue;
      }
      unfilled.insert(index);
      fabric_direct_failures_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  std::map<uint32_t, std::vector<CommitResult>> results;
  for (auto& [backend_id, indices] : by_backend) {
    auto* backend = backends_->Get(backend_id);
    if (backend == nullptr) continue;
    std::vector<CommitRequest> backend_requests;
    std::vector<CommitResult> backend_results(indices.size());
    std::vector<size_t> committed;
    backend_requests.reserve(indices.size());
    for (size_t i = 0; i < indices.size(); ++i) {
      const size_t index = indices[i];
      if (unconfirmed.count(index) != 0) continue;
      if (to_pull.count(index) != 0) {
        // Wait returned: finish and publish/abort atomically, without a gap in
        // which the expired pending slot could be reaped under this commit.
        backend_results[i] = backend->FinishOwnerPull(
            requests[index].slot.local_slot_id, requests[index].key, unfilled.count(index) == 0);
        continue;
      }
      committed.push_back(i);
      backend_requests.push_back(
          CommitRequest{requests[index].slot.local_slot_id, requests[index].key});
    }
    auto done = backend->BatchCommit(backend_requests);
    for (size_t k = 0; k < committed.size() && k < done.size(); ++k)
      backend_results[committed[k]] = done[k];
    results[backend_id] = std::move(backend_results);
  }
  operation_lock.lock();

  for (const auto& [backend_id, indices] : by_backend) {
    const auto& backend_results = results[backend_id];
    for (size_t i = 0; i < indices.size(); ++i) {
      const PoolCommitRequest& request = requests[indices[i]];
      // This commit's reservation; it carries the class the put named.
      auto pending = pending_keys_.find(request.key);
      const bool reserved = pending != pending_keys_.end() &&
                            pending->second.backend_id == backend_id &&
                            pending->second.local_slot_id == request.slot.local_slot_id;
      if (i < backend_results.size()) {
        out[indices[i]].backend_id = backend_id;
        out[indices[i]].commit = backend_results[i];
        if (backend_results[i].success) {
          const auto [entry, fresh] = placements_.try_emplace(request.key);
          PoolPlacedKey& placed = *entry;
          // A commit is a new object.  Over an entry an earlier object of the name left
          // behind, what was queued for that one is not this one's.
          if (!fresh) {
            UnbindTransitionLocked(request.key);
            if (placed.second.record == 0) rules_.OnPlainLeft(request.key);
          }
          TouchLocked(request.key);
          const PoolRules::ClassId cls = reserved ? pending->second.cls : PoolRules::ClassId{};
          // The class comes with this put; a record an earlier object of the
          // name left behind goes either way.
          if (cls || placed.second.record != 0) {
            auto* stored_on = backends_->Get(backend_id);
            rules_.OnStored(
                &placed, cls, backend_id,
                stored_on == nullptr ? TierType::UNKNOWN : stored_on->Tier(),
                CapacityBytes(stored_on, request.key, backend_results[i].bytes_committed));
          }
          placed.second.backend_id = backend_id;
        }
      }
      if (unconfirmed.count(indices[i]) == 0 && reserved) pending_keys_.erase(pending);
    }
  }
  MaybeEnqueueWatermarkOffloadLocked();
  WakeLocalEviction();
  return out;
}

std::vector<bool> PeerPool::BatchAbort(const std::vector<PoolSlotRef>& slots) {
  // An abort answers "these pages are free again". Wait out an owner-pull
  // copy first: it may be the one writing them, and the writer takes this
  // answer as leave to reuse the memory that copy is reading.
  std::unique_lock<std::mutex> direct_lock(fabric_direct_mutex_, std::defer_lock);
  if (FabricDirectEnabled()) direct_lock.lock();
  std::lock_guard<std::mutex> operation_lock(operation_mutex_);
  std::vector<bool> out(slots.size(), true);
  if (backends_ == nullptr) return out;

  const auto release_pending = [&](const PoolSlotRef& slot) {
    auto pending = pending_slots_.find({slot.backend_id, slot.local_slot_id});
    if (pending == pending_slots_.end()) return;
    pending_keys_.erase(pending->second);
    pending_slots_.erase(pending);
  };

  std::map<uint32_t, std::vector<size_t>> by_backend;
  for (size_t i = 0; i < slots.size(); ++i) {
    if (slots[i].backend_id < BackendRegistry::kMaxBackends) {
      by_backend[slots[i].backend_id].push_back(i);
    }
  }

  for (const auto& [backend_id, indices] : by_backend) {
    auto* backend = backends_->Get(backend_id);
    if (backend == nullptr) {
      for (size_t index : indices) release_pending(slots[index]);
      continue;
    }

    std::vector<uint64_t> local_slot_ids;
    local_slot_ids.reserve(indices.size());
    for (size_t index : indices) local_slot_ids.push_back(slots[index].local_slot_id);

    auto results = backend->BatchAbort(local_slot_ids);
    for (size_t i = 0; i < indices.size(); ++i) {
      if (i < results.size()) out[indices[i]] = results[i];
      release_pending(slots[indices[i]]);
    }
  }
  return out;
}

std::vector<PoolResolvedEntry> PeerPool::BatchResolve(const std::vector<std::string>& keys,
                                                      bool include_descs, bool allow_file_refs,
                                                      ResolveReader reader,
                                                      const std::vector<ObjectExtent>* extents) {
  if (extents != nullptr && extents->size() != keys.size()) extents = nullptr;
  // A remote reader discards a response holding any kBusy key; a local one
  // reads its hits and comes back for the busy keys.
  const bool busy_discards = reader == ResolveReader::kRemote;
  std::shared_lock<std::shared_mutex> lifecycle_lock(lifecycle_mutex_);
  std::vector<PoolResolvedEntry> out(keys.size());
  if (keys.empty()) return out;

  // A no-tier, single-backend pool needs placement metadata for allocate,
  // commit, and eviction, but a hit whose placement already names that sole
  // backend cannot repair or transition anything. Resolve it directly and
  // avoid building the preferred/attempted/group vectors plus taking the
  // metadata lock again after backend IO. This is the common no-master,
  // 100%-hit restore shape.
  uint32_t direct_backend_id = BackendRegistry::kMaxBackends;
  MediumBackend* direct_backend = nullptr;
  bool direct_classed = false;  // some key of the batch has a class: its read is counted
  {
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    if (backends_ != nullptr && policy_ != nullptr &&
        (tier_graph_ == nullptr || TrivialTierGraph(*tier_graph_)) && !track_access_order_ &&
        backends_->Size() == 1) {
      const std::vector<uint32_t> order = policy_->ReadOrder(*backends_);
      if (order.size() == 1 && order.front() < BackendRegistry::kMaxBackends) {
        const uint32_t backend_id = order.front();
        bool all_placed_here = true;
        for (const auto& key : keys) {
          const auto placement = placements_.find(key);
          if (placement == placements_.end() || placement->second.backend_id != backend_id) {
            all_placed_here = false;
            break;
          }
          direct_classed = direct_classed || placement->second.record != 0;
        }
        if (all_placed_here) {
          direct_backend_id = backend_id;
          direct_backend = backends_->Get(backend_id);
        }
      }
    }
  }
  if (direct_backend != nullptr) {
    auto resolved =
        direct_backend->BatchResolve(keys, include_descs, allow_file_refs, reader, extents);
    bool batch_busy = false;
    bool all_found = resolved.size() == keys.size();
    std::vector<bool> failed_but_owned(keys.size(), false);
    for (size_t i = 0; i < resolved.size() && i < out.size(); ++i) {
      const ResolveOutcome outcome = EffectiveResolveOutcome(resolved[i]);
      batch_busy |= outcome == ResolveOutcome::kBusy;
      all_found &= outcome == ResolveOutcome::kFound;
      if (outcome == ResolveOutcome::kFailed) {
        failed_but_owned[i] = direct_backend->Contains(keys[i]);
      }
      out[i].backend_id = direct_backend_id;
      out[i].tier = direct_backend->Tier();
      out[i].resolved = std::move(resolved[i]);
      out[i].resolved.outcome = outcome;
    }
    // A plain miss is authoritative, while kFailed needs one ownership probe:
    // a backend can still own a key whose descriptor shape it cannot return.
    // Finalize stale placements here instead of running the whole routing
    // pipeline and resolving the same backend a second time.
    // A remote reader throws away a response that holds a busy key and asks
    // again: nothing of it is a read, and no placement is repaired from it.
    const bool discarded = batch_busy && busy_discards;
    const bool finalize = !all_found && !discarded;
    // The reads are counted for the keys' classes: one more hold of the lock,
    // and only for a batch the lookup above found a classed key in.
    const bool counted = direct_classed && !discarded;
    if (!finalize && !counted) return out;
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    for (size_t i = 0; i < out.size() && i < keys.size(); ++i) {
      const bool found = out[i].resolved.found;
      if (found ? !counted
                : (!finalize || failed_but_owned[i] ||
                   EffectiveResolveOutcome(out[i].resolved) == ResolveOutcome::kBusy)) {
        continue;
      }
      const auto placement = placements_.find(keys[i]);
      if (placement == placements_.end()) continue;
      if (found) {
        if (placement->second.record == 0) continue;
        rules_.OnAccess(
            &*placement, /*read=*/true,
            ResolvedReadBytes(out[i].resolved, extents == nullptr ? nullptr : &(*extents)[i]),
            out[i].tier);
        continue;
      }
      if (placement->second.backend_id != direct_backend_id) continue;
      ForgetAccessLocked(keys[i]);
      ForgetLocked(placement);
    }
    return out;
  }

  uint64_t planned_clear_epoch = 0;
  std::vector<std::optional<uint32_t>> preferred(keys.size());
  std::vector<uint32_t> read_order;
  {
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    if (backends_ == nullptr || policy_ == nullptr) return out;
    planned_clear_epoch = clear_epoch_;
    for (size_t i = 0; i < keys.size(); ++i) {
      auto it = placements_.find(keys[i]);
      if (it != placements_.end()) preferred[i] = it->second.backend_id;
    }
    read_order = policy_->ReadOrder(*backends_);
  }
  PromoteForRead(keys, &preferred);

  // A flat mask avoids one heap allocation per key in the common 1023-key
  // ranged-get batch.
  static_assert(BackendRegistry::kMaxBackends <= 16, "attempted mask is 16 bits wide");
  std::vector<uint16_t> attempted(keys.size(), 0);

  const auto resolve = [&](uint32_t backend_id, const std::vector<size_t>& indices) {
    auto* backend = backends_->Get(backend_id);
    if (backend == nullptr || indices.empty()) return;
    bool identity = indices.size() == keys.size();
    for (size_t i = 0; identity && i < indices.size(); ++i) identity = indices[i] == i;
    std::vector<std::string> backend_keys;
    std::vector<ObjectExtent> backend_extents;
    if (!identity) backend_keys.reserve(indices.size());
    if (!identity && extents != nullptr) backend_extents.reserve(indices.size());
    for (size_t index : indices) {
      attempted[index] |= static_cast<uint16_t>(1u << backend_id);
      if (!identity) backend_keys.push_back(keys[index]);
      if (!identity && extents != nullptr) backend_extents.push_back((*extents)[index]);
    }
    const std::vector<ObjectExtent>* sub_extents =
        extents == nullptr ? nullptr : (identity ? extents : &backend_extents);
    auto results = backend->BatchResolve(identity ? keys : backend_keys, include_descs,
                                         allow_file_refs, reader, sub_extents);
    for (size_t i = 0; i < indices.size() && i < results.size(); ++i) {
      const size_t index = indices[i];
      const ResolveOutcome outcome = EffectiveResolveOutcome(results[i]);
      if (outcome == ResolveOutcome::kFound) {
        if (out[index].resolved.found) continue;
        out[index].backend_id = backend_id;
        out[index].tier = backend->Tier();
        out[index].resolved = std::move(results[i]);
        out[index].resolved.outcome = ResolveOutcome::kFound;
        continue;
      }
      if (out[index].resolved.found) continue;
      // Preserve a retryable owner over misses from fallback media.  A
      // permanent backend failure is useful only when no backend reported
      // BUSY; BUSY has priority because a later attempt can still succeed.
      const ResolveOutcome current = EffectiveResolveOutcome(out[index].resolved);
      if (outcome == ResolveOutcome::kBusy || current == ResolveOutcome::kMissing) {
        out[index].backend_id = backend_id;
        out[index].tier = backend->Tier();
        out[index].resolved.outcome = outcome;
      }
    }
  };

  std::map<uint32_t, std::vector<size_t>> preferred_groups;
  for (size_t i = 0; i < preferred.size(); ++i) {
    if (preferred[i].has_value() && *preferred[i] < BackendRegistry::kMaxBackends) {
      preferred_groups[*preferred[i]].push_back(i);
    }
  }
  for (const auto& [backend_id, indices] : preferred_groups) resolve(backend_id, indices);

  for (uint32_t backend_id : read_order) {
    if (backend_id >= BackendRegistry::kMaxBackends) continue;
    std::vector<size_t> unresolved;
    for (size_t i = 0; i < keys.size(); ++i) {
      if (!out[i].resolved.found && (attempted[i] & (1u << backend_id)) == 0) {
        unresolved.push_back(i);
      }
    }
    resolve(backend_id, unresolved);
  }

  // Classify once. A 100%-hit restore must not allocate a key-sized repair
  // vector merely to discover that there is nothing to repair.
  bool batch_busy = false;
  bool all_found = true;
  for (const auto& entry : out) {
    batch_busy |= EffectiveResolveOutcome(entry.resolved) == ResolveOutcome::kBusy;
    all_found &= entry.resolved.found;
  }
  // Do not count hits or repair placements for a response whose page
  // locations will never be consumed.
  if (batch_busy && busy_discards) return out;

  // Contains is backend work too; keep it off the pool metadata lock. A
  // placement snapshot check below prevents this repair from overwriting a
  // commit or migration that publishes while these probes are running.
  std::vector<std::optional<uint32_t>> repaired;
  if (!all_found) {
    repaired.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      if (out[i].resolved.found) continue;
      // kMissing is an authoritative negative result from every attempted
      // backend. Only kFailed is ambiguous: the selected backend may still own
      // the key but be unable to materialize its descriptor.
      if (EffectiveResolveOutcome(out[i].resolved) != ResolveOutcome::kFailed) continue;
      auto* backend = backends_->Get(out[i].backend_id);
      if (backend != nullptr && backend->Contains(keys[i])) {
        repaired[i] = out[i].backend_id;
      }
    }
  }

  std::lock_guard<std::mutex> operation_lock(operation_mutex_);
  // ClearLocal takes lifecycle_mutex_ exclusively, so this is defensive
  // against future lifecycle paths that may invalidate an in-flight plan.
  if (clear_epoch_ != planned_clear_epoch) return out;

  // `current`: where the key is in the table now, or end().
  const auto placement_unchanged = [&](size_t index, PoolPlacements::iterator current) {
    if (!preferred[index].has_value()) return current == placements_.end();
    return current != placements_.end() && current->second.backend_id == *preferred[index];
  };

  for (size_t i = 0; i < keys.size(); ++i) {
    auto current = placements_.find(keys[i]);
    if (out[i].resolved.found) {
      // A migration or commit may have published a newer owner while backend
      // IO ran. Repair only the placement snapshot this resolve actually used;
      // never move the logical owner backwards to a source that is draining.
      if (placement_unchanged(i, current)) {
        current = PlaceLocked(current, keys[i], out[i].backend_id);
      }
      // A concurrent discard may have removed the key entirely. Do not
      // resurrect only its LRU entry from a resolve that started earlier.
      if (current != placements_.end()) {
        TouchLocked(keys[i]);
        if (current->second.record != 0) {
          rules_.OnAccess(
              &*current, /*read=*/true,
              ResolvedReadBytes(out[i].resolved, extents == nullptr ? nullptr : &(*extents)[i]),
              out[i].tier);
        }
      }
      if (tier_graph_ != nullptr) {
        ++tier_read_hits_[tier_graph_->NameForBackend(out[i].backend_id)];
      }
    } else {
      // A concurrent commit or transition changed the placement after the
      // snapshot; its publication is newer than this miss and must win.
      if (!placement_unchanged(i, current)) continue;
      // Held, just not staged yet: the local reader comes back for it.
      if (EffectiveResolveOutcome(out[i].resolved) == ResolveOutcome::kBusy) continue;
      if (repaired[i].has_value()) {
        PlaceLocked(current, keys[i], *repaired[i]);
        continue;
      }
      // A key the backends no longer hold must leave the access index too, or
      // it accumulates there for the life of the process and skews LRU order.
      ForgetAccessLocked(keys[i]);
      if (current != placements_.end()) ForgetLocked(current);
    }
  }
  return out;
}

std::vector<bool> PeerPool::BatchContains(const std::vector<std::string>& keys) {
  return FindKeys(keys, /*lease=*/false);
}

std::vector<bool> PeerPool::Lookup(const std::vector<std::string>& keys) {
  return FindKeys(keys, /*lease=*/true);
}

std::vector<bool> PeerPool::FindKeys(const std::vector<std::string>& keys, bool lease) {
  std::shared_lock<std::shared_mutex> lifecycle_lock(lifecycle_mutex_);
  std::vector<bool> out(keys.size(), false);
  if (keys.empty()) return out;

  std::vector<uint32_t> read_order;
  {
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    if (backends_ == nullptr || policy_ == nullptr) return out;
    read_order = policy_->ReadOrder(*backends_);
  }

  // Carry only the still-unanswered indices from one backend to the next, so a
  // second medium is asked about exactly what the first one missed. Same shape
  // as the resolve paths, and for the same reason: one call per backend, not
  // one per key. The backend calls stay outside operation_mutex_.
  std::vector<size_t> pending(keys.size());
  std::iota(pending.begin(), pending.end(), 0);
  std::vector<std::string> batch;
  std::vector<size_t> still_missing;
  for (uint32_t backend_id : read_order) {
    if (pending.empty()) break;
    auto* backend = backends_->Get(backend_id);
    if (backend == nullptr) continue;
    batch.clear();
    batch.reserve(pending.size());
    for (size_t i : pending) batch.push_back(keys[i]);

    // With the lease off a lookup changes nothing, on any medium.
    const auto hits = lease && lookup_lease_ttl_.count() > 0
                          ? backend->Lease(batch, lookup_lease_ttl_)
                          : backend->BatchContains(batch);
    still_missing.clear();
    for (size_t j = 0; j < pending.size(); ++j) {
      if (j < hits.size() && hits[j]) {
        out[pending[j]] = true;
      } else {
        still_missing.push_back(pending[j]);
      }
    }
    pending.swap(still_missing);
  }
  return out;
}

std::vector<bool> PeerPool::ValidateResolved(const std::vector<uint32_t>& backend_ids,
                                             const std::vector<std::string>& keys,
                                             const std::vector<uint64_t>& generations,
                                             bool release) {
  std::shared_lock<std::shared_mutex> lifecycle_lock(lifecycle_mutex_);
  std::vector<bool> out(keys.size(), false);
  if (keys.empty() || backends_ == nullptr) return out;
  if (backend_ids.size() != keys.size() || generations.size() != keys.size()) return out;

  // One call per backend named, not one per key.
  std::unordered_map<uint32_t, std::vector<size_t>> by_backend;
  for (size_t i = 0; i < keys.size(); ++i) by_backend[backend_ids[i]].push_back(i);

  std::vector<std::string> batch_keys;
  std::vector<uint64_t> batch_generations;
  for (const auto& [backend_id, indices] : by_backend) {
    auto* backend = backends_->Get(backend_id);
    if (backend == nullptr) continue;  // nothing to have read from: stays false
    batch_keys.clear();
    batch_generations.clear();
    for (size_t i : indices) {
      batch_keys.push_back(keys[i]);
      batch_generations.push_back(generations[i]);
    }
    const auto holds = release ? backend->BatchFinishReads(batch_keys, batch_generations)
                               : backend->BatchStillHolds(batch_keys, batch_generations);
    for (size_t j = 0; j < indices.size(); ++j) {
      out[indices[j]] = j < holds.size() && holds[j];
    }
  }
  return out;
}

uint32_t PeerPool::EvictSourceLocked(const PoolEvictRequest& request) const {
  constexpr uint32_t kNone = BackendRegistry::kMaxBackends;
  const auto holds = [&](uint32_t backend_id) {
    if (backend_id >= kNone) return false;
    auto* backend = backends_->Get(backend_id);
    return backend != nullptr &&
           (request.tier == TierType::UNKNOWN || backend->Tier() == request.tier) &&
           backend->Contains(request.key);
  };
  if (request.backend_id < kNone) return holds(request.backend_id) ? request.backend_id : kNone;
  // Prefer the placement: the only copy a demotion can start from.
  auto placement = placements_.find(request.key);
  if (placement != placements_.end() && holds(placement->second.backend_id)) {
    return placement->second.backend_id;
  }
  if (request.tier == TierType::UNKNOWN) return FindOwnerLocked(request.key);
  for (auto* backend : backends_->All()) {
    const uint32_t backend_id = backends_->BackendId(backend);
    if (holds(backend_id)) return backend_id;
  }
  return kNone;
}

size_t PeerPool::BatchTouch(const std::vector<std::string>& keys) {
  std::shared_lock<std::shared_mutex> lifecycle_lock(lifecycle_mutex_);
  if (keys.empty() || backends_ == nullptr) return 0;
  // Every copy, not just the first in read order: a key held by two media is
  // just as recently used in both.  The backend calls stay outside
  // operation_mutex_, as in BatchContains.
  size_t touched = 0;
  for (auto* backend : backends_->All()) touched += backend->Touch(keys);
  if (rules_.HasRecords() || track_access_order_) {
    // Watermark offload picks from the access order, which a read moves too,
    // and a class counts the touch.  Only placed keys: the access index must
    // not keep ones that are not stored.
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    for (const auto& key : keys) {
      const auto placement = placements_.find(key);
      if (placement == placements_.end()) continue;
      rules_.OnAccess(&*placement, /*read=*/false);
      TouchLocked(key);
    }
  }
  return touched;
}

void PeerPool::RepairAfterDropLocked(const std::string& key) {
  auto draining = draining_sources_.find(key);
  if (draining != draining_sources_.end()) {
    for (auto it = draining->second.begin(); it != draining->second.end();) {
      auto* source = backends_->Get(*it);
      it = source == nullptr || !source->Contains(key) ? draining->second.erase(it) : std::next(it);
    }
    if (draining->second.empty()) draining_sources_.erase(draining);
  }
  auto placement = placements_.find(key);
  if (placement != placements_.end()) {
    auto* backend = backends_->Get(placement->second.backend_id);
    if (backend != nullptr && backend->Contains(key)) return;
  }
  const uint32_t owner = FindOwnerLocked(key);
  if (owner != BackendRegistry::kMaxBackends) {
    PlaceLocked(placement, key, owner);
    return;
  }
  ForgetAccessLocked(key);
  draining_sources_.erase(key);
  if (placement != placements_.end()) ForgetLocked(placement);
}

TierType PeerPool::TierOfLocked(uint32_t backend_id) const {
  auto* backend = backends_ == nullptr ? nullptr : backends_->Get(backend_id);
  return backend == nullptr ? TierType::UNKNOWN : backend->Tier();
}

void PeerPool::RepointLocked(PoolPlacedKey* placed, uint32_t backend_id) {
  if (placed->second.backend_id == backend_id) return;
  // Told before the entry changes: the record is still in the order of the
  // medium the entry names.
  if (placed->second.record != 0) {
    // The rules hear of a medium and of the key's bytes on it together.  The record has
    // the bytes of the medium the key was on (DRAM's pages, say), and the value's own
    // length is kept nowhere: the medium the key is read from now is asked what its copy
    // takes.  Whichever way the entry is turned: to the copy below when the upper one is
    // dropped, back to the upper one when it could not be, by a read that found the key
    // elsewhere.  A medium that does not tell leaves the record as it is.
    uint64_t bytes = 0;
    if (auto* backend = backends_ == nullptr ? nullptr : backends_->Get(backend_id)) {
      bytes = backend->Holdings({placed->first}).front().charged_bytes;
    }
    rules_.OnRepointed(placed, backend_id, TierOfLocked(backend_id), bytes);
  }
  placed->second.backend_id = backend_id;
}

PoolPlacements::iterator PeerPool::PlaceLocked(PoolPlacements::iterator at, const std::string& key,
                                               uint32_t backend_id) {
  if (at == placements_.end()) at = placements_.try_emplace(key).first;
  RepointLocked(&*at, backend_id);
  return at;
}

PoolPlacements::iterator PeerPool::PlaceLocked(const std::string& key, uint32_t backend_id) {
  return PlaceLocked(placements_.end(), key, backend_id);
}

void PeerPool::ForgetLocked(PoolPlacements::iterator placement) {
  // The key is gone, and with it what was queued for it: its job is not the job of a key
  // committed under the same name later, and a key of no class is leaving nothing any more
  // (a key of a class says so with its record, in OnDropped).
  UnbindTransitionLocked(placement->first);
  if (placement->second.record == 0) rules_.OnPlainLeft(placement->first);
  rules_.OnDropped(&*placement);
  placements_.erase(placement);
}

std::vector<PoolEvictResult> PeerPool::Evict(const std::vector<std::string>& keys,
                                             PoolEvictMode mode) {
  std::vector<PoolEvictRequest> requests(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) requests[i].key = keys[i];
  return Evict(requests, mode);
}

std::vector<PoolEvictResult> PeerPool::Evict(const std::vector<PoolEvictRequest>& requests,
                                             PoolEvictMode mode) {
  // Drops run without operation_mutex_; this keeps ClearLocal out meanwhile.
  std::shared_lock<std::shared_mutex> lifecycle_lock(lifecycle_mutex_);
  std::vector<PoolEvictResult> out;
  out.reserve(requests.size());
  for (const auto& request : requests) out.push_back(PoolEvictResult{request.key});
  if (backends_ == nullptr || requests.empty()) return out;

  // (request index, backend), decided under the pool lock.
  std::vector<std::pair<size_t, uint32_t>> drops;
  std::vector<std::pair<size_t, uint32_t>> demotions;

  std::unique_lock<std::mutex> operation_lock(operation_mutex_);
  for (size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    // A copy already owns this key. Freeing nothing makes the caller retry,
    // which is the same contract as a read lease delaying a source delete, and
    // it keeps a discard from racing a target commit that would resurrect it.
    if (migrating_keys_.count(request.key) != 0) {
      if (mode == PoolEvictMode::kReclaim) out[i].outcome = PoolEvictOutcome::kInFlight;
      continue;
    }
    // A discard drops every copy, ignoring scope.
    if (mode == PoolEvictMode::kDiscard) {
      for (auto* backend : backends_->All()) drops.emplace_back(i, backends_->BackendId(backend));
      continue;
    }

    // A source parked by a lease-blocked offload is only ever deleted; an
    // unscoped request means "finish the drain".
    auto draining = draining_sources_.find(request.key);
    const bool unscoped =
        request.tier == TierType::UNKNOWN && request.backend_id >= BackendRegistry::kMaxBackends;
    if (draining != draining_sources_.end() && unscoped) {
      for (uint32_t source_id : draining->second) drops.emplace_back(i, source_id);
      continue;
    }
    const uint32_t source_id = EvictSourceLocked(request);
    if (source_id == BackendRegistry::kMaxBackends) continue;
    if (draining != draining_sources_.end() && draining->second.count(source_id) != 0) {
      drops.emplace_back(i, source_id);
      continue;
    }

    // Demote the placement copy if its tier has an offload target, whatever
    // the trigger.
    bool demote = false;
    if (tier_graph_ != nullptr) {
      auto placement = placements_.find(request.key);
      const auto tier_index = tier_graph_->TierIndexForBackendId(source_id);
      demote = placement != placements_.end() && placement->second.backend_id == source_id &&
               tier_index.has_value() && !tier_graph_->NodeAt(*tier_index).offload_to.empty();
      // Move decision: the key's pool rule may say its class is dropped, not
      // written to the next tier (PoolRule::demote, retain_s).
      if (demote && !rules_.ShouldDemote(*placement)) demote = false;
    }
    if (demote) {
      demotions.emplace_back(i, source_id);
    } else {
      drops.emplace_back(i, source_id);
    }
  }

  // Queued, so EvictKey never waits on a copy.
  for (const auto& [index, source_id] : demotions) {
    const auto tier_index = tier_graph_->TierIndexForBackendId(source_id);
    if (!tier_index.has_value()) {
      drops.emplace_back(index, source_id);
      continue;
    }
    TransitionJob job{TierTransitionKind::kOffload, requests[index].key, source_id, *tier_index};
    job.evict = true;
    if (EnqueueTransition(std::move(job))) {
      out[index].outcome = PoolEvictOutcome::kDemotionQueued;
      // On its way out: a weighted pass counts its bytes once (ReadLeaving) and
      // is not handed the key again while the copy is made.
      auto placement = placements_.find(requests[index].key);
      if (placement != placements_.end() && placement->second.backend_id == source_id) {
        if (placement->second.record != 0) {
          rules_.OnLeaving(&*placement, true);
        } else {
          // A key of no class has no record to say it: told by its name, with
          // the size its sender gave.  Given none, the medium is asked, so that
          // the rules' count of what is leaving has it like any other key (a
          // batch is capped by that count).  The medium's lock inside the pool's,
          // as where a demotion that failed drops its copy.
          uint64_t bytes = requests[index].bytes;
          auto* held_on = bytes == 0 ? backends_->Get(source_id) : nullptr;
          if (held_on != nullptr) {
            bytes = held_on->Holdings({requests[index].key}).front().charged_bytes;
          }
          rules_.OnPlainLeaving(requests[index].key, source_id, bytes);
        }
      }
    } else if (TransitionQueued(requests[index].key)) {
      // Another job will move it; deleting the source could lose the key.
      out[index].outcome = PoolEvictOutcome::kInFlight;
    }
  }
  if (drops.empty()) return out;

  // Unlocked: an SSD delete is device IO.  One Evict call per backend.
  operation_lock.unlock();
  // An observer hears of the keys before any of them goes, and afterwards
  // what became of each: between the two it counts none of them as stored.
  const auto observer = DropObserverNow();
  std::vector<std::string> observed;
  if (observer != nullptr) {
    std::unordered_set<size_t> seen;
    for (const auto& drop : drops) {
      if (seen.insert(drop.first).second) observed.push_back(requests[drop.first].key);
    }
    if (observer->will_drop) observer->will_drop(observed);
  }
  std::map<uint32_t, std::vector<size_t>> by_backend;
  for (const auto& [index, backend_id] : drops) by_backend[backend_id].push_back(index);
  for (const auto& [backend_id, indices] : by_backend) {
    auto* backend = backends_->Get(backend_id);
    if (backend == nullptr) continue;
    std::vector<std::string> keys;
    keys.reserve(indices.size());
    for (size_t index : indices) keys.push_back(requests[index].key);
    auto results = backend->Evict(keys);
    for (size_t j = 0; j < indices.size() && j < results.size(); ++j) {
      out[indices[j]].bytes_freed += results[j].bytes_freed;
      if (results[j].bytes_freed > 0) out[indices[j]].outcome = PoolEvictOutcome::kFreed;
    }
  }
  operation_lock.lock();

  std::unordered_set<std::string> repaired;
  for (const auto& [index, backend_id] : drops) {
    if (repaired.insert(requests[index].key).second) RepairAfterDropLocked(requests[index].key);
  }
  if (observer != nullptr && observer->dropped) {
    std::vector<bool> gone(observed.size(), false);
    for (size_t i = 0; i < observed.size(); ++i) {
      gone[i] = FindOwnerLocked(observed[i]) == BackendRegistry::kMaxBackends;
    }
    operation_lock.unlock();
    observer->dropped(observed, gone);
  }
  return out;
}

// ---- Local watermark eviction: picks when and what, then calls Evict(). ----

bool PeerPool::EnableLocalEviction(uint32_t backend_id, double high_watermark,
                                   double low_watermark) {
  if (!(high_watermark > 0.0 && high_watermark <= 1.0 && low_watermark > 0.0 &&
        low_watermark < high_watermark)) {
    MORI_UMBP_WARN(
        "[PeerPool] ignoring local eviction watermarks high={} low={} for backend {} "
        "(require 0 < low < high <= 1)",
        high_watermark, low_watermark, backend_id);
    return false;
  }
  auto* backend = backends_ == nullptr ? nullptr : backends_->Get(backend_id);
  if (backend == nullptr) return false;
  // Before the worker can ask for candidates.
  backend->TrackEvictionOrder();

  std::lock_guard<std::mutex> lock(local_evict_mutex_);
  if (stop_local_evict_) return false;
  // The pair a backend is first enabled with is the one it started with: the
  // state tells it beside the one in force, so a tuned pair can be put back.
  const auto [evicting, first] = local_evict_.try_emplace(backend_id);
  evicting->second.high = high_watermark;
  evicting->second.low = low_watermark;
  if (first) {
    evicting->second.at_start = LocalEvictionWatermarks{high_watermark, low_watermark};
  } else {
    ++evicting->second.version;
  }
  if (!local_evict_worker_.joinable()) {
    local_evict_worker_ = std::thread(&PeerPool::LocalEvictionLoop, this);
  }
  const auto* entry = backends_->GetEntry(backend_id);
  MORI_UMBP_INFO("[PeerPool] local eviction ON backend={} tier={} high={} low={}",
                 entry == nullptr ? std::string(backend->Name()) : entry->name,
                 TierTypeName(backend->Tier()), high_watermark, low_watermark);
  return true;
}

bool PeerPool::SetEvictionWatermarks(TierType tier, double high_watermark, double low_watermark,
                                     std::string* error, const std::string& backend_name) {
  const auto fail = [error](std::string reason) {
    if (error != nullptr) *error = std::move(reason);
    return false;
  };
  if (!(high_watermark > 0.0 && high_watermark <= 1.0 && low_watermark > 0.0 &&
        low_watermark < high_watermark)) {
    return fail("watermarks must satisfy 0 < low < high <= 1");
  }
  const std::string target =
      backend_name.empty() ? std::string(TierTypeName(tier)) : "'" + backend_name + "'";
  size_t changed = 0;
  if (backends_ == nullptr) return fail("no " + target + " backend evicts locally on this node");
  {
    // Both pairs in one commit, so two callers cannot leave eviction on one pair and offload
    // on the other.  operation_mutex_ first: the order FinishTransitionLocked wakes eviction in.
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    std::lock_guard<std::mutex> lock(local_evict_mutex_);
    const MediumBackend* one = backend_name.empty() ? nullptr : backends_->Get(backend_name);
    const auto named = [&](const MediumBackend* backend) {
      if (backend == nullptr) return false;
      return backend_name.empty() ? backend->Tier() == tier : backend == one;
    };
    // A watermark tier offloads all its members by one pair; a call that names only some of
    // them would move the offload level of the others without being asked to.
    for (const auto& [backend_id, watermarks] : local_evict_) {
      if (tier_graph_ == nullptr || !named(backends_->Get(backend_id))) continue;
      const auto index = tier_graph_->TierIndexForBackendId(backend_id);
      if (!index.has_value()) continue;
      const auto& node = tier_graph_->NodeAt(*index);
      if (node.trigger != PoolOffloadTrigger::kWatermark || node.offload_to.empty()) continue;
      for (const auto& member : node.members) {
        const auto* other = backends_->Get(member.backend_name);
        if (other != nullptr && !named(other)) {
          return fail("tier '" + node.name + "' offloads all its members by one pair and holds '" +
                      member.backend_name + "' too: its pair cannot be set for " + target +
                      " alone");
        }
      }
    }
    for (auto& [backend_id, watermarks] : local_evict_) {
      if (!named(backends_->Get(backend_id))) continue;
      watermarks.high = high_watermark;
      watermarks.low = low_watermark;
      ++watermarks.version;
      ++changed;
      if (tier_graph_ == nullptr) continue;
      // The same pair for watermark offload, or a tier would go on offloading at
      // the policy file's level whatever its eviction was told.
      if (const auto index = tier_graph_->TierIndexForBackendId(backend_id)) {
        tier_watermarks_[*index] = LocalEvictionWatermarks{high_watermark, low_watermark};
      }
    }
  }
  if (changed == 0) {
    return fail("no " + target + " backend evicts locally on this node");
  }
  MORI_UMBP_INFO("[PeerPool] eviction watermarks of {} set to high={} low={} ({} backends)", target,
                 high_watermark, low_watermark, changed);
  // A lowered pair takes effect now, not at the next poll, on a watermark-offload tier
  // too: only backends that evict locally are changed here, and the pass this wakes
  // moves what is over the pair down (ReclaimBackend demotes where the tier offloads).
  WakeLocalEviction();
  return true;
}

std::vector<EvictionWatermarks> PeerPool::EvictionWatermarksInForce() const {
  std::vector<EvictionWatermarks> out;
  std::lock_guard<std::mutex> lock(local_evict_mutex_);
  for (const auto& [backend_id, watermarks] : local_evict_) {
    auto* backend = backends_->Get(backend_id);
    if (backend == nullptr) continue;
    const auto* entry = backends_->GetEntry(backend_id);
    out.push_back({entry == nullptr ? std::string(backend->Name()) : entry->name, backend->Tier(),
                   watermarks.high, watermarks.low, watermarks.at_start.high,
                   watermarks.at_start.low, watermarks.version});
  }
  return out;
}

LocalEvictionMetrics PeerPool::LocalEvictionStats() const {
  LocalEvictionMetrics metrics;
  metrics.rounds = local_evict_rounds_.load(std::memory_order_relaxed);
  metrics.keys = local_evict_keys_.load(std::memory_order_relaxed);
  metrics.no_candidate = local_evict_no_candidate_.load(std::memory_order_relaxed);
  metrics.stalled = local_evict_stalled_.load(std::memory_order_relaxed);
  metrics.master_keys = local_evict_master_keys_.load(std::memory_order_relaxed);
  return metrics;
}

void PeerPool::WakeLocalEviction() {
  // A pending wake covers this one (with eviction off, nothing clears it).
  if (local_evict_wake_.exchange(true, std::memory_order_acq_rel)) return;
  // Under the worker's lock, so the notify can't slip between check and wait.
  std::lock_guard<std::mutex> lock(local_evict_mutex_);
  local_evict_cv_.notify_one();
}

void PeerPool::StopLocalEviction() {
  {
    std::lock_guard<std::mutex> lock(local_evict_mutex_);
    stop_local_evict_ = true;
  }
  local_evict_cv_.notify_all();
  if (local_evict_worker_.joinable()) local_evict_worker_.join();
}

void PeerPool::LocalEvictionLoop() {
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(local_evict_mutex_);
      local_evict_cv_.wait_for(lock, kLocalEvictPollInterval, [&] {
        return stop_local_evict_ || local_evict_wake_.load(std::memory_order_acquire);
      });
      if (stop_local_evict_) return;
    }
    // Cleared first, so a commit during the pass schedules another.
    local_evict_wake_.store(false, std::memory_order_release);
    LocalEvictionPass();
    std::this_thread::sleep_for(kLocalEvictMinGap);
  }
}

size_t PeerPool::LocalEvictionPass() {
  std::lock_guard<std::mutex> pass(local_evict_pass_mutex_);
  std::vector<std::pair<uint32_t, LocalEvictionWatermarks>> targets;
  {
    std::lock_guard<std::mutex> lock(local_evict_mutex_);
    targets.assign(local_evict_.begin(), local_evict_.end());
  }
  if (targets.empty() || backends_ == nullptr) return 0;

  // Lowest tier first, so upper tiers' demotions find room below.
  const auto depth = [this](uint32_t backend_id) {
    auto* backend = backends_->Get(backend_id);
    return backend == nullptr ? 0 : static_cast<int>(backend->Tier());
  };
  std::stable_sort(targets.begin(), targets.end(),
                   [&](const auto& a, const auto& b) { return depth(a.first) > depth(b.first); });

  size_t freed = 0;
  for (const auto& [backend_id, watermarks] : targets) {
    freed += ReclaimBackend(backend_id, watermarks);
  }
  return freed;
}

size_t PeerPool::ReclaimBackend(uint32_t backend_id, const LocalEvictionWatermarks& watermarks) {
  auto* backend = backends_->Get(backend_id);
  if (backend == nullptr) return 0;
  const TierCapacity capacity = backend->Capacity();
  if (capacity.total_bytes == 0) return 0;
  const double total = static_cast<double>(capacity.total_bytes);
  const uint64_t used = UsedBytes(capacity);
  if (static_cast<double>(used) < watermarks.high * total) return 0;
  const auto low_bytes = static_cast<uint64_t>(watermarks.low * total);
  if (used <= low_bytes) return 0;

  // Stop once offers cover the starting overage (usage can lag deletes) or
  // usage reaches the low watermark.  Queued demotions count as covered.
  uint64_t budget = used - low_bytes;
  const TierType tier = backend->Tier();
  const bool own_order = backend->OwnsEvictionOrder();
  const bool weighted = !own_order && rules_.Weighted();
  uint64_t covered = 0;
  // With keys on their way, what is still missing is what was put since the
  // last round.  The medium offers the keys in flight first (they are its
  // coldest), so a round has to step past all of them, with the pool's lock
  // held, to reach a key it can send: a round for every few keys put did that
  // thousands of times for each key that left, and the worker, which needs the
  // same lock, landed half as many.  A round waits until a share of the band
  // between the watermarks is missing; the tier is then at most that far over
  // its low watermark when everything has landed.
  const auto round_bytes =
      static_cast<uint64_t>((watermarks.high - watermarks.low) * total / kWeightedRoundShare);
  // No round: all of it is on its way already, or less than a round's worth is missing.
  const auto no_round = [&](uint64_t going) {
    return going >= budget || (going > 0 && budget - going < round_bytes);
  };

  // What a weighted pass counts.  Under weighted rules the keys whose demotion is queued
  // are not offered again (PoolRules::ApplyWeights), so the pass does not count them as it
  // meets them: one that had to meet them on every fetch walked the whole of what was in
  // flight each round, with the pool's lock held, and the demotions it was waiting for
  // waited for that lock.  It asks instead (ReadLeaving): what is still to be sent is what
  // the medium has in use over its low watermark, less what it still holds of the keys on
  // their way out.
  //   `budget` is that at the first reading, and is not read again: what arrives later
  // is the next round's.
  //   `covered` goes up by what the pass frees and sends.  At a later reading (a ranking
  // was awaited: others may have sent, freed or discarded keys meanwhile) it is set
  // against the medium's own figures: up for what others did, never down for what
  // arrived, and down only for a key counted here that turned out to stay.
  //   `sent`: the keys counted in `covered` that were still here, on their way out, with
  // the bytes counted for each.  One that is here at the next reading and is not going (its
  // demotion failed or was given up, or a lease keeps the source after the copy was made)
  // is owed again; one that is gone is settled, however it went (landed, or discarded
  // while it was queued).  So a source's charge counts once, in whatever order its copy,
  // its removal and the clearing of its mark happen, and however often it is retried.
  std::unordered_map<std::string, uint64_t> sent;
  //   `excluded`: the marked keys the medium has CONFIRMED are not on their way out
  // (LeavingReading), with the rules' bytes for each.  Only those: a mark nobody asked
  // the medium about counts as going.  An exclusion is true when it is made and can stop
  // being true at any moment (the lease ends, the mark is cleared), so none is used on the
  // strength of an earlier answer: a batch that needs room from them asks about them
  // then, as many as it needs (`confirm`, in evict_some below).
  std::vector<std::pair<std::string, uint64_t>> excluded;
  // Asks about the exclusions from `*from` on: no more than a batch's worth, in one hold of
  // the rules' lock and one of the medium's.  One that holds no more (its mark is gone, or
  // the medium would let the key go now) is dropped for good.  The bytes of the ones that
  // hold are returned, and `*from` is moved past them.
  const auto confirm = [&](size_t* from) -> uint64_t {
    const size_t end = std::min(excluded.size(), *from + kLocalEvictBatch);
    std::vector<std::string> names;
    names.reserve(end - *from);
    for (size_t i = *from; i < end; ++i) names.push_back(excluded[i].first);
    const std::vector<bool> marked = rules_.StillLeaving(backend_id, names);
    const auto holdings = backend->Holdings(names);
    uint64_t bytes = 0;
    size_t kept = *from;
    for (size_t i = *from; i < end; ++i) {
      const size_t at = i - *from;
      if (!marked[at] || at >= holdings.size()) continue;
      if (holdings[at].held && holdings[at].evictable) continue;
      bytes += excluded[i].second;
      if (kept != i) excluded[kept] = std::move(excluded[i]);
      ++kept;
    }
    excluded.erase(excluded.begin() + kept, excluded.begin() + end);
    *from = kept;
    return bytes;
  };
  const auto settle = [&](LeavingReading now) {
    uint64_t owed = covered < budget ? budget - covered : 0;
    for (auto it = sent.begin(); it != sent.end();) {
      if (now.going.count(it->first) != 0) {
        ++it;  // still on its way
        continue;
      }
      if (now.stayed.count(it->first) != 0) owed += it->second;
      it = sent.erase(it);
    }
    owed = std::min(owed, budget);
    const uint64_t spoken_for = low_bytes + now.going_bytes;
    const uint64_t need = now.used > spoken_for ? now.used - spoken_for : 0;
    if (need < owed) {
      // Others covered the difference.  The keys they sent can still stay: they are
      // counted like the pass's own, for no more than was credited here.
      uint64_t credit = owed - need;
      owed = need;
      for (const auto& [key, bytes] : now.going) {
        if (credit == 0) break;
        const uint64_t counted = std::min(credit, bytes);
        if (sent.emplace(key, counted).second) credit -= counted;
      }
    }
    covered = budget - owed;
    excluded = std::move(now.excluded);
  };
  if (weighted) {
    // The rules' own count first: it costs nothing, and the worker wakes this pass with
    // every key it lands.  It is what was marked, which is not always what is going.
    if (no_round(rules_.LeavingBytes(backend_id))) {
      // By the count there is no round.  A mark that will not leave (a lease keeps the
      // key, the source is gone already) is in the count all the same, and only the
      // medium can tell: it is read, but for this reason no more than once an interval.
      auto& read_at = leaving_read_at_gate_[backend_id];
      const auto now = std::chrono::steady_clock::now();
      if (read_at != std::chrono::steady_clock::time_point{} &&
          now - read_at < kLeavingReadInterval) {
        return 0;
      }
      read_at = now;
    }
    LeavingReading first = ReadLeaving(&rules_, backend, backend_id, sent);
    if (static_cast<double>(first.used) < watermarks.high * total || first.used <= low_bytes) {
      return 0;
    }
    budget = first.used - low_bytes;
    settle(std::move(first));
    if (no_round(covered)) return 0;
  }
  local_evict_rounds_.fetch_add(1, std::memory_order_relaxed);
  size_t evicted_keys = 0;
  // The medium keeps offering settled keys until they leave; look past them.
  std::unordered_set<std::string> settled;
  const auto stopping = [this] {
    std::lock_guard<std::mutex> lock(local_evict_mutex_);
    return stop_local_evict_;
  };
  const auto drained = [&] { return UsedBytes(backend->Capacity()) <= low_bytes; };

  bool nothing_left = false;  // the medium has nothing more for this pass to take

  // Evicts the coldest of offers[*next...] the budget still needs, at most one
  // batch.  False if none of them freed or moved anything.
  // `named`: the keys come from a ranking (the master's, a pool's), not from this medium:
  // each is asked of the medium first.  A key it holds a lease on frees nothing when it is
  // evicted, and over a tier below it is copied down, stays here until its lease ends and
  // was credited all the same; a key the medium no longer holds is passed over as before.
  const auto evict_some = [&](const std::vector<EvictionOffer>& offers, size_t* next,
                              bool named = false) {
    std::vector<PoolEvictRequest> requests;
    std::vector<uint64_t> offered_bytes;
    uint64_t taken = 0;
    if (covered >= budget) return false;
    uint64_t owed = budget - covered;
    // What this batch may take: no more than the pass still owes, and no more than the
    // medium has over its low watermark right now that is not on its way out.  Another
    // caller may have freed or sent keys since the pass last counted (while it waited in a
    // fetch of the medium's order, say): those are not the pass's to free a second time.
    //   `room` starts from two counters, with every mark on its way: the bytes in use and
    // the rules' count of what is leaving (read first: a move that lands between the two
    // is then counted as on its way and out of use, which leaves the batch short by it,
    // not over).  That is often all a batch needs, and then nothing is asked.
    //   A batch that wants more gets it from the exclusions, asked about now and only as
    // far as it needs them: first what the marks have over the overage (`short_by`), then
    // room.  An exclusion that was not confirmed for this batch gives it nothing.
    const uint64_t marked = rules_.LeavingBytes(backend_id);
    const uint64_t in_use = UsedBytes(backend->Capacity());
    const uint64_t spoken_for = low_bytes + marked;
    uint64_t room = in_use > spoken_for ? in_use - spoken_for : 0;
    uint64_t short_by = spoken_for > in_use ? spoken_for - in_use : 0;
    size_t asked = 0;  // the exclusions confirmed for this batch: excluded[0, asked)
    const auto more_room = [&] {
      if (asked >= excluded.size()) return false;
      const uint64_t bytes = confirm(&asked);
      const uint64_t owing = std::min(short_by, bytes);
      short_by -= owing;
      room += bytes - owing;
      return true;
    };
    while (room == 0 && more_room()) {
    }
    if (room == 0) {
      // Nothing left by those figures while the pass still owes.  They are short for a
      // moment each time a move lands (the source is removed before its mark is cleared)
      // and for a mark the medium was never asked about that will not leave: the medium
      // is read once, and that reading decides.  Where the two disagree, which is at the
      // end of a pass or after another caller's work, not for every batch.
      LeavingReading now = ReadLeaving(&rules_, backend, backend_id, sent);
      if (weighted) {
        settle(std::move(now));
        owed = covered < budget ? budget - covered : 0;
        room = owed;
      } else {
        // Without weighted rules the pass counts what is on its way as it meets it (the
        // medium goes on offering it): only the room is read here.
        const uint64_t going = low_bytes + now.going_bytes;
        room = now.used > going ? now.used - going : 0;
        excluded = std::move(now.excluded);
      }
      asked = excluded.size();  // just read: the reading's room stands for this batch
      if (std::min(owed, room) == 0) {
        nothing_left = true;  // the pass is over
        return false;
      }
    }
    for (; *next < offers.size(); ++*next) {
      const auto& offer = offers[*next];
      if (requests.size() >= kLocalEvictBatch) break;
      while (taken >= room && room < owed && more_room()) {
      }
      if (taken >= std::min(owed, room)) break;
      if (settled.count(offer.key) != 0) continue;
      if (named && !backend->CanEvictNow(offer.key)) {
        settled.insert(offer.key);  // not asked again in this pass
        continue;
      }
      taken += offer.bytes;
      offered_bytes.push_back(offer.bytes);
      requests.push_back(PoolEvictRequest{offer.key, tier, backend_id, offer.bytes});
    }
    const auto results = Evict(requests, PoolEvictMode::kReclaim);
    bool progressed = false;
    for (size_t i = 0; i < results.size() && i < offered_bytes.size(); ++i) {
      settled.insert(results[i].key);
      switch (results[i].outcome) {
        case PoolEvictOutcome::kFreed:
          ++evicted_keys;
          covered += offered_bytes[i];  // capacity units, as offered
          progressed = true;
          break;
        case PoolEvictOutcome::kDemotionQueued:
          ++evicted_keys;
          [[fallthrough]];
        case PoolEvictOutcome::kInFlight:
          // On its way out, by this pass or by another.  Under weighted rules it is
          // counted once: not again if a reading counted it already, or if the pass
          // sent it before and its move was given up.
          if (!weighted || sent.emplace(results[i].key, offered_bytes[i]).second) {
            covered += offered_bytes[i];
          }
          progressed = true;
          break;
        case PoolEvictOutcome::kNone:
          break;
      }
    }
    return progressed;
  };

  // The master's ranking whenever an answer is at hand, asked again for what
  // the budget still needs as each one runs out; the medium's own order
  // covers the rest meanwhile.  A pass can span a whole band, far more keys
  // than one answer carries.  A medium whose own order is the only one that
  // frees space (the file SSD tier: a whole segment at a time) skips the
  // master: its per-key recency would leave every segment partly live.
  // Whenever the source ran or its answer was waited for, the medium is read again under
  // weighted rules: an explicit reclaim, a discard or a put may have come meanwhile.
  using Ranking = std::optional<std::vector<EvictionOffer>>;
  const auto ranked_for = [&](uint64_t bytes, std::chrono::milliseconds wait) -> Ranking {
    if (own_order) return std::nullopt;
    bool called_out = false;
    auto answer = RankedCandidates(backend_id, tier, bytes, wait, &called_out);
    if (weighted && called_out) settle(ReadLeaving(&rules_, backend, backend_id, sent));
    return answer;
  };
  auto ranked = ranked_for(budget, kRankedCandidatesWait);
  size_t ranked_next = 0;
  size_t master_keys = 0;
  size_t window = kLocalEvictBatch;
  // A whole answer that covered nothing (its keys gone, or all on their way
  // already): the ranking is not asked again in this pass, which would be
  // handed the same answer for as long as those keys are in flight.
  bool ranking_spent = false;
  uint64_t covered_at_answer = covered;
  // Where the rules left off in each class's order.  Every key of a fetch is tried before
  // the next fetch (below), which is what lets the cursor move as the keys are handed.
  PoolRules::WeighCursor resume;
  while (covered < budget && !nothing_left && !drained()) {
    if (stopping()) break;
    if (!ranking_spent && (!ranked.has_value() || ranked_next >= ranked->size())) {
      ranked = ranked_for(budget - covered, std::chrono::milliseconds(0));
      ranked_next = 0;
      covered_at_answer = covered;
      if (covered >= budget) break;  // covered while the answer was awaited: no batch
    }
    if (!ranking_spent && ranked.has_value() && ranked_next < ranked->size()) {
      const size_t before = evicted_keys;
      evict_some(*ranked, &ranked_next, /*named=*/true);  // stale entries just yield kNone
      master_keys += evicted_keys - before;
      if (ranked_next >= ranked->size() && covered == covered_at_answer) ranking_spent = true;
      continue;
    }
    auto offers = backend->EvictionCandidates(window);
    const bool exhausted = offers.size() < window;
    // Eviction decision: with weighted pool rules in force the order is idle
    // time x weight, not the medium's plain recency.  A medium that owns its
    // order (segments) keeps it.
    if (weighted) {
      // The keys the rules add from the classes' orders are ones the medium did not
      // offer, and it leaves out the keys a lookup has leased.  Those are asked of the
      // medium first: evicted they free nothing, and over a tier below they are copied
      // down and stay where they are until their lease ends, counted as covered all the
      // same.  (Whether the window is all the medium has or its coldest 64.)
      const std::function<bool(const std::string&)> can_leave = [backend](const std::string& key) {
        return backend->CanEvictNow(key);
      };
      rules_.ApplyWeights(backend_id, exhausted, &offers, covered < budget ? budget - covered : 0,
                          backend->OwnedKeyCount(), &can_leave, &resume);
    }
    offers.erase(std::remove_if(offers.begin(), offers.end(),
                                [&](const EvictionOffer& o) { return settled.count(o.key) != 0; }),
                 offers.end());
    if (offers.empty()) {
      if (!exhausted) {
        window *= 2;
        continue;
      }
      if (settled.empty()) {
        local_evict_no_candidate_.fetch_add(1, std::memory_order_relaxed);
        MORI_UMBP_DEBUG(
            "[PeerPool] local eviction: backend {} over its watermark but offers no "
            "candidate (all leased or pinned)",
            backend_id);
      }
      break;
    }
    // Use the whole fetch: queued demotions stay offered, so a refetch per batch rescans
    // them, and the rules' cursor has moved past every key of it (PoolRules::WeighCursor).
    size_t next = 0;
    bool progressed = false;
    while (next < offers.size() && covered < budget && !nothing_left && !stopping()) {
      progressed = evict_some(offers, &next) || progressed;
    }
    // Stopped with keys of the fetch untried: the pass is over (covered, nothing left
    // over the low watermark, or stopping), even if a put lifts the medium over it
    // again right now.  Going on would fetch again with those keys behind the cursor.
    if (next < offers.size()) break;
    if (!progressed) {
      // Nothing in this fetch could go: all got leased or pinned since they
      // were offered, or, under weighted rules, the window held only keys
      // that score below what the medium did not offer and the fast-ageing
      // keys added from the rules' lists are leased by a lookup.  The keys
      // tried are settled, so a wider window reaches the ones that can go.
      if (!exhausted) {
        window *= 2;
        continue;
      }
      // The whole medium was ranked; retry on the next wake.
      local_evict_stalled_.fetch_add(1, std::memory_order_relaxed);
      break;
    }
  }
  local_evict_master_keys_.fetch_add(master_keys, std::memory_order_relaxed);
  local_evict_keys_.fetch_add(evicted_keys, std::memory_order_relaxed);
  return evicted_keys;
}

std::optional<std::vector<EvictionOffer>> PeerPool::RankedCandidates(uint32_t backend_id,
                                                                     TierType tier, uint64_t bytes,
                                                                     std::chrono::milliseconds wait,
                                                                     bool* called_out) {
  if (called_out != nullptr) *called_out = false;
  EvictionCandidateSource source;
  bool in_process = false;
  {
    std::lock_guard<std::mutex> lock(local_evict_mutex_);
    source = candidate_source_;
    in_process = candidate_source_in_process_;
  }
  if (!source) return std::nullopt;
  if (in_process) {
    // Asked here and used at once: there is no round trip to keep the pass
    // from waiting on, and every key this names is one the medium's own order
    // need not take.
    auto& asked = ranked_queries_[backend_id];
    const auto now = std::chrono::steady_clock::now();
    if (now < asked.empty_until) return std::nullopt;
    const std::string logical =
        tier_graph_ == nullptr ? "" : tier_graph_->NameForBackend(backend_id);
    if (called_out != nullptr) *called_out = true;
    auto offers = source(tier, logical, bytes);
    if (!offers.has_value() || offers->empty()) {
      asked.empty_until = now + kRankedCandidatesMinInterval;
      return std::nullopt;
    }
    ChargeOffers(backends_->Get(backend_id), &*offers);
    return offers;
  }
  // Only the pass thread touches this (local_evict_pass_mutex_).  The master
  // answers in time proportional to its index, so the pass never waits long
  // (`wait` only on a query it just sent): it evicts by the medium's order
  // meanwhile.  The interval keeps the master from being asked continuously.
  auto& query = ranked_queries_[backend_id];
  if (!query.answer.valid()) {
    if (std::chrono::steady_clock::now() - query.started < kRankedCandidatesMinInterval) {
      return std::nullopt;
    }
    query.started = std::chrono::steady_clock::now();
    const std::string logical =
        tier_graph_ == nullptr ? "" : tier_graph_->NameForBackend(backend_id);
    query.answer = std::async(std::launch::async, [source = std::move(source), tier, logical,
                                                   bytes] { return source(tier, logical, bytes); });
  } else {
    wait = std::chrono::milliseconds(0);
  }
  if (called_out != nullptr && wait.count() > 0) *called_out = true;  // it waits below
  if (query.answer.wait_for(wait) != std::future_status::ready) return std::nullopt;
  if (called_out != nullptr) *called_out = true;  // asked a while ago, answered now
  auto offers = query.answer.get();
  if (std::chrono::steady_clock::now() - query.started > kRankedCandidatesMaxAge) {
    return std::nullopt;  // the index has moved on since
  }
  // The source reports value sizes; the budget counts what the medium charges.
  if (offers.has_value()) ChargeOffers(backends_->Get(backend_id), &*offers);
  return offers;
}

void PeerPool::SetEvictionCandidateSource(EvictionCandidateSource source, bool in_process) {
  std::lock_guard<std::mutex> lock(local_evict_mutex_);
  candidate_source_ = std::move(source);
  candidate_source_in_process_ = in_process;
}

void PeerPool::SetDropObserver(DropObserver observer) {
  auto shared = observer.will_drop || observer.dropped || observer.cleared
                    ? std::make_shared<const DropObserver>(std::move(observer))
                    : nullptr;
  std::lock_guard<std::mutex> lock(local_evict_mutex_);
  drop_observer_ = std::move(shared);
}

std::shared_ptr<const PeerPool::DropObserver> PeerPool::DropObserverNow() const {
  std::lock_guard<std::mutex> lock(local_evict_mutex_);
  return drop_observer_;
}

void PeerPool::ClearLocal() {
  std::unique_lock<std::shared_mutex> lifecycle_lock(lifecycle_mutex_);
  std::unique_lock<std::mutex> operation_lock(operation_mutex_);
  {
    std::lock_guard<std::mutex> lock(transition_mutex_);
    transition_queue_.clear();
    queued_transition_keys_.clear();
    // Every binding is gone, the one of a job the worker holds too (in its copy, or asleep
    // before a retry): none of them counts for its tier any more, and that job, finding
    // itself unbound, takes nothing off the count and queues nothing again.
    std::fill(queued_by_tier_.begin(), queued_by_tier_.end(), 0);
  }
  // Wiping state underneath an in-flight copy would let its target commit
  // resurrect a key the user asked to discard, so drain the copies first. The
  // queue is already empty, so no new key can enter the set.
  transition_idle_cv_.wait(operation_lock, [&] { return migrating_keys_.empty(); });

  if (backends_ != nullptr) {
    for (auto* backend : backends_->All()) backend->ClearLocal();
  }
  rules_.ClearKeys();  // before the table: the classes' orders name its entries
  placements_.clear();
  draining_sources_.clear();
  pending_keys_.clear();
  pending_slots_.clear();
  last_access_.clear();
  access_order_.clear();
  promote_hit_counts_.clear();
  prefetched_.clear();
  prefetched_bytes_ = 0;
  ++clear_epoch_;
  operation_lock.unlock();
  lifecycle_lock.unlock();
  const auto observer = DropObserverNow();
  if (observer != nullptr && observer->cleared) observer->cleared();
}

std::vector<KvEvent> PeerPool::DrainPendingEvents() {
  std::lock_guard<std::mutex> operation_lock(operation_mutex_);
  if (backends_ == nullptr) return {};
  struct EventState {
    std::optional<KvEvent> add;
    bool saw_remove = false;
  };
  std::map<std::tuple<std::string, TierType, std::string>, EventState> states;
  const auto all_backends = backends_->All();
  for (auto* backend : all_backends) {
    auto drained = backend->DrainPendingEvents();
    const std::string logical = tier_graph_ == nullptr
                                    ? std::string{}
                                    : tier_graph_->NameForBackend(backends_->BackendId(backend));
    for (auto& event : drained) {
      event.logical_tier = logical;
      auto& state = states[{logical, event.tier, event.key}];
      if (event.kind == KvEvent::Kind::ADD) {
        state.add = std::move(event);
      } else {
        state.saw_remove = true;
      }
    }
  }
  std::vector<KvEvent> events;
  events.reserve(states.size());
  for (auto& [identity, state] : states) {
    const auto& [logical, tier, key] = identity;
    const bool still_owned =
        std::any_of(all_backends.begin(), all_backends.end(), [&](MediumBackend* backend) {
          if (backend == nullptr || backend->Tier() != tier || !backend->Contains(key)) {
            return false;
          }
          return tier_graph_ == nullptr ||
                 tier_graph_->NameForBackend(backends_->BackendId(backend)) == logical;
        });
    if (state.add.has_value() && (still_owned || !state.saw_remove)) {
      events.push_back(std::move(*state.add));
    } else if (state.saw_remove && !still_owned) {
      events.push_back(KvEvent{KvEvent::Kind::REMOVE, key, tier, 0, logical});
    }
  }
  return events;
}

std::vector<KvEvent> PeerPool::SnapshotOwnedKeysForFullSync() {
  std::lock_guard<std::mutex> operation_lock(operation_mutex_);
  if (backends_ == nullptr) return {};
  std::map<std::tuple<std::string, TierType, std::string>, KvEvent> unique;
  for (auto* backend : backends_->All()) {
    auto snapshot = backend->SnapshotOwnedKeysForFullSync();
    const std::string logical = tier_graph_ == nullptr
                                    ? std::string{}
                                    : tier_graph_->NameForBackend(backends_->BackendId(backend));
    for (auto& event : snapshot) {
      event.logical_tier = logical;
      unique[{logical, event.tier, event.key}] = std::move(event);
    }
  }
  std::vector<KvEvent> events;
  events.reserve(unique.size());
  for (auto& item : unique) events.push_back(std::move(item.second));
  return events;
}

std::map<std::string, LogicalTierCapacity> PeerPool::LogicalTierCapacities() const {
  std::lock_guard<std::mutex> lock(operation_mutex_);
  return tier_graph_ == nullptr ? std::map<std::string, LogicalTierCapacity>{}
                                : tier_graph_->CapacitySnapshot();
}

std::string PeerPool::LogicalTierForBackend(uint32_t backend_id) const {
  std::lock_guard<std::mutex> lock(operation_mutex_);
  return tier_graph_ == nullptr ? std::string{} : tier_graph_->NameForBackend(backend_id);
}

std::optional<uint32_t> PeerPool::PlacementBackend(const std::string& key) const {
  std::lock_guard<std::mutex> lock(operation_mutex_);
  auto it = placements_.find(key);
  return it == placements_.end() ? std::nullopt : std::optional<uint32_t>{it->second.backend_id};
}

size_t PeerPool::PlacementCount() const {
  std::lock_guard<std::mutex> lock(operation_mutex_);
  return placements_.size();
}

TierTransitionMetrics PeerPool::TransitionMetrics() const {
  std::lock_guard<std::mutex> lock(operation_mutex_);
  return transition_metrics_;
}

std::map<std::string, uint64_t> PeerPool::TierReadHits() const {
  std::lock_guard<std::mutex> lock(operation_mutex_);
  return tier_read_hits_;
}

}  // namespace mori::umbp
