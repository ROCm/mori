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
#include "umbp/distributed/transfer/composite_transfer_engine.h"

#include <chrono>
#include <string>
#include <unordered_map>
#include <utility>

#include "mori/utils/mori_log.hpp"

namespace mori::umbp {

// Keep each engine with its handle so Wait can attribute failures and elapsed time.
class CompositeTransferEngine::FanOutHandle final : public TransferHandle {
 public:
  // One sub-handle plus what it costs.  `bytes` and `plans` are known at submit
  // time; how many plans failed is known only after Wait.
  struct Charge {
    size_t engine_index = 0;
    TransferDirection dir = TransferDirection::kLocal;
    uint64_t bytes = 0;
    uint64_t plans = 0;
  };

  explicit FanOutHandle(CompositeTransferEngine* owner) : owner_(owner) {}

  void Add(std::unique_ptr<TransferHandle> handle, std::vector<Charge> charges,
           std::chrono::steady_clock::time_point submitted_at) {
    if (handle == nullptr) {
      // Nothing posted: the caller fails these tags, and so do the metrics.
      for (auto& c : charges) {
        owner_->RecordSettled(c.engine_index, c.dir, /*bytes=*/0, /*nanos=*/0, c.plans);
      }
      return;
    }
    handles_.push_back({std::move(handle), std::move(charges), submitted_at});
  }
  void AddFailure(TransferFailure f) { failures_.push_back(std::move(f)); }
  bool Empty() const { return handles_.empty() && failures_.empty(); }

  void Wait(std::vector<TransferFailure>* failures) override {
    if (drained_) return;
    drained_ = true;
    if (failures != nullptr) {
      for (auto& f : failures_) failures->push_back(std::move(f));
    }
    failures_.clear();
    // Wait every sub-handle, never breaking early: an unwaited handle would
    // leave live statuses behind.
    for (auto& entry : handles_) {
      std::vector<TransferFailure> mine;
      entry.handle->Wait(&mine);
      const uint64_t nanos =
          static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - entry.submitted_at)
                                    .count());

      // One TransferFailure per failed plan (see TransferHandle::Wait), so the
      // count maps onto the plans this engine was charged.  A handle carries at
      // most one charge per direction, and a submit is usually uniform in
      // direction, so the fill order below is exact in practice; when one
      // engine posted both a push and a pull in the same submit, the failure
      // total is right and its split across the two directions can be off.
      // Wait reports failures without identifying the failed plan.
      uint64_t failed = static_cast<uint64_t>(mine.size());
      for (auto& c : entry.charges) {
        const uint64_t attributed = failed >= c.plans ? c.plans : failed;
        failed -= attributed;
        // Time is charged once per (engine, direction) group, not per plan: it
        // is wall time in flight, and the plans inside a group overlap.
        owner_->RecordSettled(c.engine_index, c.dir, c.bytes, nanos, attributed);
      }
      if (failures != nullptr) {
        for (auto& f : mine) failures->push_back(std::move(f));
      }
    }
  }

 private:
  struct Entry {
    std::unique_ptr<TransferHandle> handle;
    std::vector<Charge> charges;
    std::chrono::steady_clock::time_point submitted_at;
  };

  CompositeTransferEngine* owner_ = nullptr;
  std::vector<Entry> handles_;
  std::vector<TransferFailure> failures_;
  bool drained_ = false;
};

void CompositeTransferEngine::AddEngine(std::unique_ptr<TransferEngine> engine) {
  if (engine == nullptr) return;
  engines_.push_back(std::move(engine));
  counters_.push_back(std::make_unique<EngineCounters>());
}

void CompositeTransferEngine::RecordSettled(size_t engine_index, TransferDirection dir,
                                            uint64_t bytes, uint64_t nanos, uint64_t failed_plans) {
  if (engine_index >= counters_.size()) return;
  DirectionCounters& c = counters_[engine_index]->by_direction[DirectionIndex(dir)];
  if (bytes > 0) c.bytes.fetch_add(bytes, std::memory_order_relaxed);
  if (nanos > 0) c.nanos.fetch_add(nanos, std::memory_order_relaxed);
  if (failed_plans > 0) c.failed_plans.fetch_add(failed_plans, std::memory_order_relaxed);
}

TransferRef CompositeTransferEngine::RegisterFabricMemory(void* base, size_t size, int device,
                                                          const mori::io::MemoryDesc& exported) {
  for (auto& engine : engines_) {
    auto ref = engine->RegisterFabricMemory(base, size, device, exported);
    if (ref.HasMemoryDesc()) return ref;
  }
  return {};
}

TransferRef CompositeTransferEngine::RegisterMemory(void* base, size_t size,
                                                    mori::io::MemoryLocationType loc, int device) {
  TransferRef merged;
  for (auto& engine : engines_) {
    TransferRef part = engine->RegisterMemory(base, size, loc, device);
    if (part.HasHostPtr() && !merged.HasHostPtr()) {
      merged.host_ptr = part.host_ptr;
      merged.size = part.size;
      merged.loc = part.loc;
      merged.device = part.device;
    }
    if (part.HasMemoryDesc()) {
      if (!merged.HasMemoryDesc()) {
        merged.mem = part.mem;
      } else {
        // TransferRef holds one descriptor. Release any extra registration now because the caller
        // cannot release it later.
        MORI_UMBP_WARN(
            "[CompositeTransferEngine] '{}' also registered {} bytes but TransferRef holds only "
            "one descriptor. Releasing the extra registration",
            engine->Name(), size);
        engine->Deregister(part);
      }
    }
  }
  return merged;
}

TransferRef CompositeTransferEngine::RegisterFile(int fd, uint64_t offset, uint64_t size) {
  // The first successful engine owns the registration.
  for (auto& engine : engines_) {
    TransferRef part = engine->RegisterFile(fd, offset, size);
    if (part.IsFile()) return part;
  }
  return TransferRef{};
}

void CompositeTransferEngine::Deregister(const TransferRef& ref) {
  for (auto& engine : engines_) engine->Deregister(ref);
}

TransferEngine* CompositeTransferEngine::SelectEngine(const TransferRef& src,
                                                      const TransferRef& dst) const {
  for (const auto& engine : engines_) {
    if (engine->CanHandle(src, dst)) return engine.get();
  }
  return nullptr;
}

TransferEngine* CompositeTransferEngine::SelectEngine(const TransferRef& src,
                                                      const TransferRef& dst,
                                                      uint64_t item_bytes) const {
  for (const auto& engine : engines_) {
    if (engine->CanHandleSized(src, dst, item_bytes)) return engine.get();
  }
  return nullptr;
}

bool CompositeTransferEngine::CanHandle(const TransferRef& src, const TransferRef& dst) const {
  return SelectEngine(src, dst) != nullptr;
}

class CompositeTransferEngine::PlanBuilder final : public TransferPlanBuilder {
 public:
  PlanBuilder(const CompositeTransferEngine& owner, size_t expected_items)
      : owner_(owner), expected_items_(expected_items) {}
  void Add(const TransferItem& item) override {
    // An object is hundreds of small pieces between the same two registrations,
    // one after the other, and the engine that took the last piece takes this
    // one too. Asking the engines again for each of them would have every
    // thread that plans a copy queue for their locks hundreds of times an
    // object.
    if (last_builder_ == nullptr || item.size != last_size_ || !SameBytes(item.src, last_src_) ||
        !SameBytes(item.dst, last_dst_)) {
      last_builder_ = BuilderFor(item);
      last_src_ = item.src;
      last_dst_ = item.dst;
      last_size_ = item.size;
    }
    if (last_builder_ == nullptr) {
      rejected_.push_back(item.tag);
      owner_.rejected_items_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    last_builder_->Add(item);
  }
  TransferPlanSet Finish() override {
    TransferPlanSet out;
    out.rejected_tags = std::move(rejected_);
    for (TransferEngine* engine : order_) {
      TransferPlanSet sub = builders_.at(engine)->Finish();
      for (auto& plan : sub.plans) {
        plan.engine = engine;
        out.plans.push_back(std::move(plan));
      }
      out.rejected_tags.insert(out.rejected_tags.end(), sub.rejected_tags.begin(),
                               sub.rejected_tags.end());
    }
    return out;
  }

 private:
  // The same registration, or the same unregistered range.
  static bool SameBytes(const TransferRef& a, const TransferRef& b) {
    return a.kind == b.kind && a.host_ptr == b.host_ptr && a.size == b.size && a.loc == b.loc &&
           a.device == b.device && a.mem.id == b.mem.id && a.mem.size == b.mem.size &&
           a.file_fd == b.file_fd && a.file_offset == b.file_offset &&
           a.gds_handle == b.gds_handle && a.mem.engineKey == b.mem.engineKey;
  }

  // The builder of the engine that carries this item; null when none can.
  TransferPlanBuilder* BuilderFor(const TransferItem& item) {
    TransferEngine* engine = owner_.SelectEngine(item.src, item.dst, item.size);
    // A size-based decline means "someone behind me should take this", not "no
    // one can".  If no one did -- two engines configured with floors that do
    // not meet, say -- fall back to whoever can carry the pair at all, rather
    // than failing an item every engine is able to move.
    if (engine == nullptr) engine = owner_.SelectEngine(item.src, item.dst);
    if (engine == nullptr) return nullptr;
    auto it = builders_.find(engine);
    if (it == builders_.end()) {
      order_.push_back(engine);
      it = builders_.emplace(engine, engine->CreatePlanBuilder(expected_items_)).first;
    }
    return it->second.get();
  }

  const CompositeTransferEngine& owner_;
  const size_t expected_items_;
  std::unordered_map<TransferEngine*, std::unique_ptr<TransferPlanBuilder>> builders_;
  std::vector<TransferEngine*> order_;
  std::vector<size_t> rejected_;
  // Where the last item went, and between which endpoints it was.
  TransferPlanBuilder* last_builder_ = nullptr;
  TransferRef last_src_, last_dst_;
  uint64_t last_size_ = 0;
};

std::unique_ptr<TransferPlanBuilder> CompositeTransferEngine::CreatePlanBuilder(
    size_t expected_items) const {
  return std::make_unique<PlanBuilder>(*this, expected_items);
}

size_t CompositeTransferEngine::IndexOf(const TransferEngine* engine) const {
  for (size_t i = 0; i < engines_.size(); ++i) {
    if (engines_[i].get() == engine) return i;
  }
  return engines_.size();  // not ours; RecordSettled drops it
}

std::unique_ptr<TransferHandle> CompositeTransferEngine::Submit(std::vector<TransferPlan> plans) {
  if (plans.empty()) return nullptr;

  std::unordered_map<TransferEngine*, std::vector<TransferPlan>> by_engine;
  auto handle = std::make_unique<FanOutHandle>(this);
  for (auto& plan : plans) {
    TransferEngine* engine = plan.engine;
    if (engine == nullptr) {
      // A plan this composite did not produce.  Fail its keys rather than
      // guessing an engine: the endpoints alone cannot tell us which engine
      // built the offsets (a bounce plan's local offsets mean nothing outside
      // the engine that owns that pool).
      TransferFailure f;
      f.tags = plan.tags;
      f.message = "plan has no owning engine";
      handle->AddFailure(std::move(f));
      continue;
    }
    by_engine[engine].push_back(std::move(plan));
  }

  for (auto& [engine, engine_plans] : by_engine) {
    const size_t engine_index = IndexOf(engine);

    // Snapshot the tags BEFORE the move so a Submit that posts nothing can
    // still fail exactly the keys it dropped.  The metric charges are built in
    // the same pass, for the same reason.
    std::vector<size_t> tags;
    FanOutHandle::Charge charges[kDirectionCount];
    for (size_t d = 0; d < kDirectionCount; ++d) {
      charges[d].engine_index = engine_index;
      charges[d].dir = static_cast<TransferDirection>(d);
    }
    for (const auto& plan : engine_plans) {
      tags.insert(tags.end(), plan.tags.begin(), plan.tags.end());
      FanOutHandle::Charge& c = charges[DirectionIndex(plan.dir)];
      ++c.plans;
      for (size_t size : plan.sizes) c.bytes += size;
    }

    std::vector<FanOutHandle::Charge> live;
    for (auto& c : charges) {
      if (c.plans == 0) continue;
      // Posted count goes in now; how many of them failed is decided in Wait.
      if (engine_index < counters_.size()) {
        counters_[engine_index]->by_direction[DirectionIndex(c.dir)].plans.fetch_add(
            c.plans, std::memory_order_relaxed);
      }
      live.push_back(c);
    }

    // In-flight time starts here, not at Wait: HbmCopyEngine, LocalCopyEngine,
    // GdsEngine and PosixEngine move every byte inside Submit, so timing Wait
    // alone would charge them ~0 s and inflate the reported rate.
    const auto submitted_at = std::chrono::steady_clock::now();
    auto sub = engine->Submit(std::move(engine_plans));
    if (sub != nullptr) {
      handle->Add(std::move(sub), std::move(live), submitted_at);
      continue;
    }
    // Submit posted nothing: the caller will never get a completion for these.
    handle->Add(nullptr, std::move(live), submitted_at);
    TransferFailure f;
    f.message = std::string(engine->Name()) + " submitted nothing";
    f.tags = std::move(tags);
    handle->AddFailure(std::move(f));
  }

  if (handle->Empty()) return nullptr;
  return handle;
}

namespace {

const char* DirectionName(TransferDirection dir) {
  switch (dir) {
    case TransferDirection::kPush:
      return "push";
    case TransferDirection::kPull:
      return "pull";
    case TransferDirection::kLocal:
      return "local";
    default:
      return "unknown";
  }
}

constexpr double kNanosPerSecond = 1e9;

}  // namespace

std::vector<MetricSample> CompositeTransferEngine::SampleMetrics() const {
  std::vector<MetricSample> out;

  for (size_t i = 0; i < engines_.size() && i < counters_.size(); ++i) {
    const char* engine_name = engines_[i]->Name();

    // Every direction of every registered engine is published from the first
    // tick, at zero: Prometheus sees an increase only between two samples of
    // one series, so a series born holding its first transfer -- or its first
    // failure -- hides it from rate() and increase().  The cost is a few
    // flat-zero series for directions an engine never carries.
    for (size_t d = 0; d < kDirectionCount; ++d) {
      const DirectionCounters& c = counters_[i]->by_direction[d];
      const uint64_t plans = c.plans.load(std::memory_order_relaxed);
      const char* dir = DirectionName(static_cast<TransferDirection>(d));
      const uint64_t failed = c.failed_plans.load(std::memory_order_relaxed);

      out.push_back(MetricSample{MORI_UMBP_METRIC_TRANSFER_OPS_TOTAL,
                                 MORI_UMBP_METRIC_TRANSFER_OPS_TOTAL_HELP,
                                 {{"engine", engine_name}, {"direction", dir}, {"status", "ok"}},
                                 // Plans posted but not yet settled count as ok until Wait says
                                 // otherwise; the correction lands on the next tick.
                                 plans >= failed ? plans - failed : 0});
      out.push_back(
          MetricSample{MORI_UMBP_METRIC_TRANSFER_OPS_TOTAL,
                       MORI_UMBP_METRIC_TRANSFER_OPS_TOTAL_HELP,
                       {{"engine", engine_name}, {"direction", dir}, {"status", "failed"}},
                       failed});
      out.push_back(MetricSample{MORI_UMBP_METRIC_TRANSFER_BYTES_TOTAL,
                                 MORI_UMBP_METRIC_TRANSFER_BYTES_TOTAL_HELP,
                                 {{"engine", engine_name}, {"direction", dir}},
                                 c.bytes.load(std::memory_order_relaxed)});
      out.push_back(MetricSample{MORI_UMBP_METRIC_TRANSFER_SECONDS_TOTAL,
                                 MORI_UMBP_METRIC_TRANSFER_SECONDS_TOTAL_HELP,
                                 {{"engine", engine_name}, {"direction", dir}},
                                 c.nanos.load(std::memory_order_relaxed),
                                 MetricKind::kCounter,
                                 1.0 / kNanosPerSecond});
    }

    // Whatever the engine publishes about its own internals, stamped with the
    // engine that produced it so it shares the dashboard's engine= dimension.
    for (MetricSample& s : engines_[i]->SampleMetrics()) {
      s.labels.insert(s.labels.begin(), {"engine", engine_name});
      out.push_back(std::move(s));
    }
  }

  // Items no engine would take.  Not an engine failure — a routing one — so it
  // gets its own engine value rather than being blamed on whoever ran last.
  // Published at zero too: it is a routing bug, so its first occurrence is
  // the one that matters.
  out.push_back(MetricSample{MORI_UMBP_METRIC_TRANSFER_OPS_TOTAL,
                             MORI_UMBP_METRIC_TRANSFER_OPS_TOTAL_HELP,
                             {{"engine", "none"}, {"direction", "none"}, {"status", "rejected"}},
                             rejected_items_.load(std::memory_order_relaxed)});
  return out;
}

}  // namespace mori::umbp
