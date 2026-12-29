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
#include "umbp/distributed/peer/backend/instrumented_backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

#include "umbp/common/flow_capture.h"

namespace mori::umbp {
namespace {

constexpr double kNanosPerSecond = 1e9;

// Label text for the enum indices.  These strings ARE the dashboard's contract:
// a panel groups by op= and status=, so changing one renames a series.
const char* OpName(int op) {
  switch (op) {
    case 0:
      return "allocate";
    case 1:
      return "commit";
    case 2:
      return "abort";
    case 3:
      return "resolve";
    case 4:
      return "evict";
    default:
      return "unknown";
  }
}

const char* StatusName(int status) {
  switch (status) {
    case 0:
      return "ok";
    case 1:
      return "exists";
    case 2:
      return "no_space";
    case 3:
      return "miss";
    case 4:
      return "failed";
    default:
      return "unknown";
  }
}

// The (op, status) pairs each op can actually produce -- exactly the Add()
// calls below.  They are published from the first tick, at zero, so every
// series exists before its first event: Prometheus can only see an increase
// between two samples of one series, so a series born holding its first
// count would hide that count from rate() and increase().  Pairs an op never
// produces (an abort has no "no_space") stay unpublished.
constexpr bool kProduces[5][5] = {
    //  ok    exists no_space miss   failed
    {true, true, true, false, true},    // allocate
    {true, false, false, false, true},  // commit
    {true, false, false, false, true},  // abort
    {true, false, false, true, true},   // resolve
    {true, false, false, true, false},  // evict
};

// Ops that move bytes, so their bytes counter exists from the first tick.
constexpr bool kCarriesBytes[5] = {false, true, false, true, true};

// Ops whose duration histogram is published: the write and the read.
constexpr bool kPublishesLatency[5] = {false, true, false, true, false};

// Scoped timer that charges elapsed nanoseconds to an op on destruction, so an
// early return inside a forwarded call still gets measured.  `buckets` is the
// op's duration histogram (kLatencyBuckets wide): one more relaxed add.
class ScopedNanos {
 public:
  // `before`: time already spent on this op ahead of the call
  // (CommitRequest::in_place_write_nanos).
  ScopedNanos(std::atomic<uint64_t>& sink, std::atomic<uint64_t>* buckets, int bucket_count,
              uint64_t before = 0)
      : sink_(sink),
        buckets_(buckets),
        last_bucket_(bucket_count - 1),
        before_(before),
        start_(std::chrono::steady_clock::now()) {}
  ~ScopedNanos() {
    const auto elapsed = std::chrono::steady_clock::now() - start_;
    const auto nanos =
        before_ + static_cast<uint64_t>(
                      std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    sink_.fetch_add(nanos, std::memory_order_relaxed);
    const uint64_t micros = nanos / 1000;
    const int width = micros == 0 ? 0 : 64 - __builtin_clzll(micros);  // std::bit_width
    buckets_[std::min(width, last_bucket_)].fetch_add(1, std::memory_order_relaxed);
  }

 private:
  std::atomic<uint64_t>& sink_;
  std::atomic<uint64_t>* buckets_;
  int last_bucket_;
  uint64_t before_;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace

InstrumentedBackend::InstrumentedBackend(std::unique_ptr<MediumBackend> inner)
    : inner_(std::move(inner)) {
  for (auto& op : entries_) {
    for (auto& status : op) status.store(0, std::memory_order_relaxed);
  }
}

bool InstrumentedBackend::Init(MemoryRegistrar* registrar) { return inner_->Init(registrar); }

std::vector<AllocateResult> InstrumentedBackend::BatchAllocate(
    const std::vector<AllocateRequest>& reqs) {
  ops_[kAllocate].batches.fetch_add(1, std::memory_order_relaxed);
  std::vector<AllocateResult> out;
  {
    ScopedNanos timer(ops_[kAllocate].nanos, ops_[kAllocate].latency, kLatencyBuckets);
    out = inner_->BatchAllocate(reqs);
  }
  // Outcome mapping is the medium-agnostic half of AllocateOutcome: kFailedNoSpace
  // stays distinct because it is the one failure a writer retries elsewhere, and
  // "is this pool full" is the first question a capacity panel has to answer.
  for (const AllocateResult& r : out) {
    switch (r.outcome) {
      case AllocateOutcome::kSuccessAllocated:
        Add(kAllocate, kOk, 1);
        break;
      case AllocateOutcome::kSuccessAlreadyExists:
        Add(kAllocate, kExists, 1);
        break;
      case AllocateOutcome::kFailedNoSpace:
        Add(kAllocate, kNoSpace, 1);
        break;
      case AllocateOutcome::kFailed:
        Add(kAllocate, kFailed, 1);
        break;
    }
  }
  return out;
}

std::vector<CommitResult> InstrumentedBackend::BatchCommit(const std::vector<CommitRequest>& reqs) {
  ops_[kCommit].batches.fetch_add(1, std::memory_order_relaxed);
  std::vector<CommitResult> out;
  {
    uint64_t in_place = 0;
    for (const CommitRequest& req : reqs) in_place += req.in_place_write_nanos;
    ScopedNanos timer(ops_[kCommit].nanos, ops_[kCommit].latency, kLatencyBuckets, in_place);
    out = inner_->BatchCommit(reqs);
  }
  uint64_t bytes = 0;
  for (const CommitResult& r : out) {
    if (r.success) {
      Add(kCommit, kOk, 1);
      bytes += r.bytes_committed;
    } else {
      // A slot that was reaped, aborted, or never existed.  Not "medium broken"
      // but the writer's bytes are gone either way, so it counts as failed.
      Add(kCommit, kFailed, 1);
    }
  }
  if (flow::Enabled() && (Tier() == TierType::DRAM || Tier() == TierType::SSD)) {
    const size_t ok =
        std::count_if(out.begin(), out.end(), [](const auto& r) { return r.success; });
    flow::Record(Tier() == TierType::DRAM ? flow::Event::DramCommit : flow::Event::SsdCommit,
                 {ok, bytes, 0, out.size() - ok});
  }
  if (bytes > 0) ops_[kCommit].bytes.fetch_add(bytes, std::memory_order_relaxed);
  if (bytes > 0) {
    auto callback = std::atomic_load(&change_hook_);
    if (callback && *callback) {
      std::vector<std::string> keys;
      keys.reserve(reqs.size());
      for (const auto& req : reqs) keys.push_back(req.key);
      (*callback)(keys);
    }
  }
  return out;
}

CommitResult InstrumentedBackend::FinishOwnerPull(uint64_t slot_id, const std::string& key,
                                                  bool copied) {
  ops_[kCommit].batches.fetch_add(1, std::memory_order_relaxed);
  CommitResult result;
  {
    ScopedNanos timer(ops_[kCommit].nanos, ops_[kCommit].latency, kLatencyBuckets);
    result = inner_->FinishOwnerPull(slot_id, key, copied);
  }
  Add(kCommit, result.success ? kOk : kFailed, 1);
  if (flow::Enabled() && (Tier() == TierType::DRAM || Tier() == TierType::SSD)) {
    flow::Record(Tier() == TierType::DRAM ? flow::Event::DramCommit : flow::Event::SsdCommit,
                 {result.success ? 1u : 0u, result.success ? result.bytes_committed : 0, 0,
                  result.success ? 0u : 1u});
  }
  if (result.success) {
    ops_[kCommit].bytes.fetch_add(result.bytes_committed, std::memory_order_relaxed);
    NotifyChange({key});
  }
  return result;
}

std::vector<bool> InstrumentedBackend::BatchAbort(const std::vector<uint64_t>& slot_ids) {
  ops_[kAbort].batches.fetch_add(1, std::memory_order_relaxed);
  std::vector<bool> out;
  {
    ScopedNanos timer(ops_[kAbort].nanos, ops_[kAbort].latency, kLatencyBuckets);
    out = inner_->BatchAbort(slot_ids);
  }
  for (bool ok : out) Add(kAbort, ok ? kOk : kFailed, 1);
  return out;
}

std::vector<ResolvedEntry> InstrumentedBackend::BatchResolve(
    const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs,
    ResolveReader reader, const std::vector<ObjectExtent>* extents) {
  ops_[kResolve].batches.fetch_add(1, std::memory_order_relaxed);
  std::vector<ResolvedEntry> out;
  {
    ScopedNanos timer(ops_[kResolve].nanos, ops_[kResolve].latency, kLatencyBuckets);
    out = inner_->BatchResolve(keys, include_descs, allow_file_refs, reader, extents);
  }
  uint64_t bytes = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    const ResolvedEntry& r = out[i];
    switch (EffectiveResolveOutcome(r)) {
      case ResolveOutcome::kFound: {
        Add(kResolve, kOk, 1);
        // Count what the reader touches, so a DRAM slice is not charged the whole object.
        bytes += ResolvedReadBytes(
            r, extents != nullptr && i < extents->size() ? &(*extents)[i] : nullptr);
        break;
      }
      case ResolveOutcome::kMissing:
        Add(kResolve, kMiss, 1);
        break;
      case ResolveOutcome::kFailed:
        Add(kResolve, kFailed, 1);  // held but unreadable: a real load failure
        break;
      case ResolveOutcome::kBusy:
        break;  // not an answer yet: the retry is what gets counted
    }
  }
  if (flow::Enabled() && (Tier() == TierType::DRAM || Tier() == TierType::SSD)) {
    flow::Delta stats;
    stats.bytes = bytes;
    for (const auto& result : out) {
      switch (EffectiveResolveOutcome(result)) {
        case ResolveOutcome::kFound:
          ++stats.ok;
          break;
        case ResolveOutcome::kMissing:
          ++stats.miss;
          break;
        case ResolveOutcome::kFailed:
          ++stats.failed;
          break;
        case ResolveOutcome::kBusy:
          ++stats.busy;
          break;
      }
    }
    flow::Record(Tier() == TierType::DRAM ? flow::Event::DramResolve : flow::Event::SsdResolve,
                 stats);
  }
  if (bytes > 0) ops_[kResolve].bytes.fetch_add(bytes, std::memory_order_relaxed);
  return out;
}

std::vector<EvictResult> InstrumentedBackend::Evict(const std::vector<std::string>& keys) {
  ops_[kEvict].batches.fetch_add(1, std::memory_order_relaxed);
  std::vector<EvictResult> out;
  {
    ScopedNanos timer(ops_[kEvict].nanos, ops_[kEvict].latency, kLatencyBuckets);
    out = inner_->Evict(keys);
  }
  uint64_t bytes = 0;
  for (const EvictResult& r : out) {
    // bytes_freed == 0 means the key was unknown, already gone, or protected by
    // a live lease.  That is a miss, not a failure: master retries it later.
    if (r.bytes_freed > 0) {
      Add(kEvict, kOk, 1);
      bytes += r.bytes_freed;
    } else {
      Add(kEvict, kMiss, 1);
    }
  }
  if (flow::Enabled() && bytes > 0 && (Tier() == TierType::DRAM || Tier() == TierType::SSD)) {
    const size_t ok =
        std::count_if(out.begin(), out.end(), [](const auto& r) { return r.bytes_freed > 0; });
    flow::Record(Tier() == TierType::DRAM ? flow::Event::DramEvict : flow::Event::SsdEvict,
                 {ok, bytes});
  }
  if (bytes > 0) ops_[kEvict].bytes.fetch_add(bytes, std::memory_order_relaxed);
  if (bytes > 0) NotifyChange(keys);
  return out;
}

std::vector<MetricSample> InstrumentedBackend::SampleMetrics() const {
  std::vector<MetricSample> out;
  static_assert(kOpCount == 5 && kStatusCount == 5,
                "kProduces / kCarriesBytes must list every op and status");
  out.reserve(kOpCount * 4 + 2 * (kLatencyBuckets + 2) + 8);

  for (int op = 0; op < kOpCount; ++op) {
    const char* op_name = OpName(op);

    for (int status = 0; status < kStatusCount; ++status) {
      if (!kProduces[op][status]) continue;
      const uint64_t v = entries_[op][status].load(std::memory_order_relaxed);
      out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_OPS_TOTAL,
                                 MORI_UMBP_METRIC_BACKEND_OPS_TOTAL_HELP,
                                 {{"op", op_name}, {"status", StatusName(status)}},
                                 v});
    }

    const uint64_t batches = ops_[op].batches.load(std::memory_order_relaxed);
    out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_BATCHES_TOTAL,
                               MORI_UMBP_METRIC_BACKEND_BATCHES_TOTAL_HELP,
                               {{"op", op_name}},
                               batches});

    // Accumulated in nanoseconds because that is what an atomic add can carry;
    // MetricSample::scale converts once, in the publisher, so the metric keeps
    // the seconds its name promises.
    const uint64_t nanos = ops_[op].nanos.load(std::memory_order_relaxed);
    out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_OP_SECONDS_TOTAL,
                               MORI_UMBP_METRIC_BACKEND_OP_SECONDS_TOTAL_HELP,
                               {{"op", op_name}},
                               nanos,
                               MetricKind::kCounter,
                               1.0 / kNanosPerSecond});

    const uint64_t bytes = ops_[op].bytes.load(std::memory_order_relaxed);
    if (kCarriesBytes[op]) {
      out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_BYTES_TOTAL,
                                 MORI_UMBP_METRIC_BACKEND_BYTES_TOTAL_HELP,
                                 {{"op", op_name}},
                                 bytes});
    }

    if (!kPublishesLatency[op]) continue;
    uint64_t at_most = 0;  // cumulative, as Prometheus buckets are
    for (int bucket = 0; bucket < kLatencyBuckets; ++bucket) {
      at_most += ops_[op].latency[bucket].load(std::memory_order_relaxed);
      char le[24] = "+Inf";
      if (bucket + 1 < kLatencyBuckets) {
        std::snprintf(le, sizeof(le), "%.9g", static_cast<double>(uint64_t{1} << bucket) / 1e6);
      }
      out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_OP_SECONDS_BUCKET,
                                 MORI_UMBP_METRIC_BACKEND_OP_SECONDS_BUCKET_HELP,
                                 {{"op", op_name}, {"le", le}},
                                 at_most});
    }
    // What makes the buckets a histogram to whoever reads the page: the sum of
    // what they count, and their count (the +Inf bucket, so the two agree).
    out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_OP_SECONDS_SUM,
                               MORI_UMBP_METRIC_BACKEND_OP_SECONDS_SUM_HELP,
                               {{"op", op_name}},
                               nanos,
                               MetricKind::kCounter,
                               1.0 / kNanosPerSecond});
    out.push_back(MetricSample{MORI_UMBP_METRIC_BACKEND_OP_SECONDS_COUNT,
                               MORI_UMBP_METRIC_BACKEND_OP_SECONDS_COUNT_HELP,
                               {{"op", op_name}},
                               at_most});
  }

  for (MetricSample& s : inner_->SampleMetrics()) out.push_back(std::move(s));
  return out;
}

std::unique_ptr<MediumBackend> MakeInstrumentedBackend(std::unique_ptr<MediumBackend> inner) {
  if (inner == nullptr) return nullptr;
  return std::make_unique<InstrumentedBackend>(std::move(inner));
}

}  // namespace mori::umbp
