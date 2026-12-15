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
#include "umbp/sim/pool_replay.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "umbp/distributed/config.h"
#include "umbp/distributed/pool/policy_config.h"
#include "umbp/distributed/pool/pool_policy.h"
#include "umbp/sim/sim.h"
#include "umbp/sim/ssd.h"

namespace mori::umbp {
namespace {

// Every copy between two media, a file range included, is planned as no work
// and is done at once.
class NoPayloadEngine final : public TransferEngine {
 public:
  const char* Name() const override { return "NoPayloadEngine"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return TransferRef::HostBytes(base, size, loc, device);
  }
  void Deregister(const TransferRef&) override {}
  bool CanHandle(const TransferRef&, const TransferRef&) const override { return true; }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t) const override {
    return std::make_unique<Builder>();
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan>) override {
    return std::make_unique<Done>();
  }

 private:
  class Builder final : public TransferPlanBuilder {
   public:
    void Add(const TransferItem&) override {}
    TransferPlanSet Finish() override { return {}; }
  };
  class Done final : public TransferHandle {
   public:
    void Wait(std::vector<TransferFailure>*) override {}
  };
};

// Device I/O that takes no time.  No two readers are ever in one read, so
// there is no follower to copy for.
SimSsdPayload InstantSsdPayload() {
  return {[](bool, uint64_t, size_t, bool) { return true; },
          [](void*, const void*, size_t) { return true; }};
}

[[noreturn]] void Reject(const std::string& reason) {
  throw std::invalid_argument("PoolReplay: " + reason);
}

// values[i], or the one value given for every key.
template <typename T>
T OneOrEach(const std::vector<T>& values, size_t i) {
  return values[values.size() == 1 ? 0 : i];
}

}  // namespace

PoolReplay::PoolReplay(const Config& config) : engine_(std::make_unique<NoPayloadEngine>()) {
  if (config.page_size == 0) Reject("page_size must be positive");
  // The tiers as a backend policy, the form a UMBP_BACKEND_POLICY file is read
  // into, so that the code that checks and lowers such a file does it here too.
  BackendPolicyConfig policy;
  for (size_t i = 0; i < config.tiers.size(); ++i) {
    const Tier& tier = config.tiers[i];
    PolicyBackendSpec backend;
    backend.name = tier.name;
    backend.tier = tier.medium;
    backend.capacity_bytes = tier.bytes;
    backend.devices = {0};    // HBM: one device
    backend.path = "replay";  // SSD: a name only, nothing is opened
    policy.backends.push_back(std::move(backend));

    LogicalTierConfig logical;
    logical.name = tier.name;
    logical.entry = i == 0;
    logical.members = {{tier.name, 1}};
    if (i + 1 < config.tiers.size()) logical.offload_to = {config.tiers[i + 1].name};
    logical.high_watermark = tier.high_watermark;
    logical.low_watermark = tier.low_watermark;
    policy.logical_tiers.push_back(std::move(logical));
  }
  PoolClientConfig pool_config;
  pool_config.dram_page_size = config.page_size;
  if (config.ssd_segment_bytes != 0) {
    pool_config.ssd.ssd.segment_size_bytes = config.ssd_segment_bytes;
  }
  std::string error;
  if (!ApplyBackendPolicy(policy, &pool_config, &error)) Reject(error);

  const PoolRuntime runtime{&clock_, /*own_threads=*/false};
  for (const BackendInstanceConfig& instance : pool_config.backends) {
    auto backend =
        MakeSimBackend(instance, config.page_size, pool_config, InstantSsdPayload(), runtime);
    if (backend == nullptr) Reject("tier '" + instance.name + "': unsupported medium");
    backend->SetEventPublishing(false);  // no master drains the outbox
    if (!backend->Init(engine_.get())) Reject("tier '" + instance.name + "' could not be set up");
    if (backend->Tier() == TierType::SSD) {
      const uint64_t staging_pages = backend->BufferRef(0).size / config.page_size;
      put_batch_pages_ = std::min(put_batch_pages_, std::max<uint64_t>(staging_pages / 2, 1));
    }
    if (!registry_.Register(instance.name, std::move(backend))) {
      Reject("tier '" + instance.name + "' could not be registered");
    }
  }

  auto compiled = LogicalTierGraph::Compile(pool_config.logical_tiers, registry_);
  if (!compiled.ok()) Reject(compiled.error);
  pool_ = std::make_unique<PeerPool>(&registry_, MakeTieredPlacementPolicy(compiled.graph),
                                     engine_.get(), runtime);
  for (uint32_t tier = 0; tier < registry_.Size(); ++tier) {
    pool_->EnableLocalEviction(tier, config.tiers[tier].high_watermark,
                               config.tiers[tier].low_watermark);
  }
}

PoolReplay::~PoolReplay() = default;

void PoolReplay::SetTime(double seconds) {
  if (!(seconds > Now())) return;
  clock_.AdvanceTo(std::chrono::nanoseconds(std::llround(seconds * 1e9)));
  // The reapers run on a timer of a fraction of a second: they have run.
  for (MediumBackend* tier : registry_.All()) tier->Reap();
}

double PoolReplay::Now() const { return static_cast<double>(clock_.SinceStart().count()) / 1e9; }

std::vector<int> PoolReplay::Put(const std::vector<std::string>& keys,
                                 const std::vector<uint64_t>& sizes, const std::string& pool,
                                 const std::vector<uint32_t>& tags,
                                 const std::vector<uint64_t>& labels, const std::string& tier) {
  const auto one_or_each = [&keys](size_t n) { return n == 1 || n == keys.size(); };
  if (!one_or_each(sizes.size())) Reject("sizes: one value, or one per key");
  if (!one_or_each(tags.size())) Reject("tags: one value, or one per key");
  if (!labels.empty() && labels.size() != keys.size()) Reject("labels: none, or one per key");
  if (!tier.empty() && registry_.Get(tier) == nullptr) Reject("no tier '" + tier + "'");

  std::vector<int> out(keys.size(), kNotStored);
  const uint64_t page_size = registry_.PageSize();
  std::vector<PoolPlacementRequest> requests;
  std::vector<PoolCommitRequest> commits;
  std::vector<size_t> commit_of;  // commits[j] is keys[commit_of[j]]
  for (size_t begin = 0; begin < keys.size();) {
    requests.clear();
    uint64_t pages = 0;
    size_t end = begin;
    for (; end < keys.size(); ++end) {
      const uint64_t size = OneOrEach(sizes, end);
      const uint64_t key_pages = size / page_size + (size % page_size != 0);
      if (end > begin && key_pages > put_batch_pages_ - pages) break;
      pages += std::min(key_pages, put_batch_pages_ - pages);
      PoolPlacementRequest request;
      request.key = keys[end];
      request.size = size;
      request.logical_tier = tier;
      request.rule_pool = pool;
      request.rule_tag = OneOrEach(tags, end);
      if (!labels.empty()) request.rule_label = labels[end];
      requests.push_back(std::move(request));
    }

    const auto slots = pool_->BatchAllocate(requests);
    commits.clear();
    commit_of.clear();
    for (size_t i = 0; i < slots.size(); ++i) {
      const AllocateOutcome outcome = slots[i].allocation.outcome;
      if (outcome == AllocateOutcome::kSuccessAllocated) {
        commits.push_back({{slots[i].backend_id, slots[i].allocation.slot_id}, requests[i].key});
        commit_of.push_back(begin + i);
      } else if (outcome == AllocateOutcome::kSuccessAlreadyExists || slots[i].in_flight) {
        out[begin + i] = kAlreadyThere;  // in flight: the same key earlier in this batch
      } else if (slots[i].declined) {
        out[begin + i] = kDeclined;
      }
    }
    const auto committed = pool_->BatchCommit(commits);
    for (size_t j = 0; j < committed.size(); ++j) {
      if (committed[j].commit.success) {
        out[commit_of[j]] = kStored;
      } else {
        pool_->BatchAbort({commits[j].slot});
      }
    }
    begin = end;
  }
  return out;
}

std::vector<int> PoolReplay::Read(const std::vector<std::string>& keys) {
  std::vector<int> out(keys.size(), -1);
  const std::vector<std::string>* ask = &keys;
  std::vector<std::string> rest;
  std::vector<size_t> rest_of;  // rest[i] is keys[rest_of[i]]
  // An SSD tier stages a local batch a part at a time and answers kBusy for
  // the rest: the reader takes what it got, lets go of it and asks again, as
  // PoolClient does.
  for (;;) {
    std::vector<std::string> busy;
    std::vector<size_t> busy_of;
    {
      const auto found = pool_->BatchResolve(*ask, /*include_descs=*/false,
                                             /*allow_file_refs=*/false, ResolveReader::kLocal);
      for (size_t i = 0; i < found.size(); ++i) {
        const size_t key = rest_of.empty() ? i : rest_of[i];
        if (found[i].resolved.found) {
          out[key] = static_cast<int>(found[i].backend_id);
        } else if (EffectiveResolveOutcome(found[i].resolved) == ResolveOutcome::kBusy) {
          busy.push_back((*ask)[i]);
          busy_of.push_back(key);
        }
      }
    }  // the holds of what was read end here
    if (busy.empty() || busy.size() == ask->size()) return out;
    rest = std::move(busy);
    rest_of = std::move(busy_of);
    ask = &rest;
  }
}

std::vector<int> PoolReplay::Where(const std::vector<std::string>& keys) const {
  std::vector<int> out(keys.size(), -1);
  for (uint32_t tier = 0; tier < registry_.Size(); ++tier) {
    const auto held = registry_.Get(tier)->BatchContains(keys);
    for (size_t i = 0; i < keys.size(); ++i) {
      if (out[i] < 0 && held[i]) out[i] = static_cast<int>(tier);
    }
  }
  return out;
}

size_t PoolReplay::ExistsPrefix(const std::vector<std::string>& keys) const {
  const auto stored = pool_->BatchContains(keys);
  return static_cast<size_t>(std::find(stored.begin(), stored.end(), false) - stored.begin());
}

size_t PoolReplay::Retag(const std::string& pool, const std::vector<std::string>& keys,
                         const std::vector<uint32_t>& tags, const std::vector<uint64_t>& labels) {
  if (tags.size() != 1 && tags.size() != keys.size()) Reject("tags: one value, or one per key");
  if (!labels.empty() && labels.size() != keys.size()) Reject("labels: none, or one per key");
  return pool_->Rules().Retag(pool, keys, tags, labels);
}

size_t PoolReplay::Remove(const std::vector<std::string>& keys) {
  size_t removed = 0;
  for (const auto& result : pool_->Evict(keys, PoolEvictMode::kDiscard)) {
    removed += result.outcome == PoolEvictOutcome::kFreed;
  }
  return removed;
}

void PoolReplay::SetRules(const std::string& pool, const std::string& table_json) {
  std::string error;
  if (!pool_->Rules().SetTableJson(pool, table_json, &error)) throw std::invalid_argument(error);
}

void PoolReplay::SetWatermarks(const std::string& tier, double high_watermark,
                               double low_watermark) {
  std::string error;
  if (!pool_->SetEvictionWatermarks(TierType::UNKNOWN, high_watermark, low_watermark, &error,
                                    tier)) {
    throw std::invalid_argument(error);
  }
}

std::string PoolReplay::State() const {
  return pool_->Rules().StateJson(pool_->EvictionWatermarksInForce());
}

std::vector<PoolReplay::TierUsage> PoolReplay::Usage() const {
  std::vector<TierUsage> out;
  for (uint32_t tier = 0; tier < registry_.Size(); ++tier) {
    const BackendRegistry::Entry* entry = registry_.GetEntry(tier);
    const TierCapacity capacity = entry->backend->Capacity();
    const uint64_t free_bytes = std::min(capacity.available_bytes, capacity.total_bytes);
    out.push_back({entry->name, capacity.total_bytes, capacity.total_bytes - free_bytes});
  }
  return out;
}

size_t PoolReplay::Settle() { return pool_->RunBackgroundWork(); }

}  // namespace mori::umbp
