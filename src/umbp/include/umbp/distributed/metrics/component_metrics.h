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

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Decorators collect common metrics, while components use SampleMetrics for internal events and
// label them by medium under shared metric names.

namespace mori::umbp {

// Client lookup batches: op=<exists|contains>, phase=<total|local>.
#define MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL "mori_umbp_client_lookup_calls_total"
#define MORI_UMBP_METRIC_CLIENT_LOOKUP_CALLS_TOTAL_HELP                           \
  "Client lookup batch calls by op and phase. Total counts each initialized, "    \
  "nonempty logical query once, including misses and RPC failures; local counts " \
  "only executed PeerPool Lookup or BatchContains calls, regardless of key count"

#define MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL "mori_umbp_client_lookup_seconds_total"
#define MORI_UMBP_METRIC_CLIENT_LOOKUP_SECONDS_TOTAL_HELP                            \
  "Cumulative client lookup seconds by op and phase. Total includes local lookup, "  \
  "key classification, optional Master RPC and result merging; local measures only " \
  "the PeerPool call and is part of total, not an additive phase"

// --- Generic storage-backend metrics (emitted by InstrumentedBackend) -------
// Labels on all of them: tier=<HBM|DRAM|SSD|...>, backend=<MediumBackend::Name>

// op=<allocate|commit|abort|resolve|evict>, status=<ok|exists|no_space|miss|failed>
// Counted per ENTRY (one key), not per batch call — the batch shape is the
// wire's business, the key count is the workload.
#define MORI_UMBP_METRIC_BACKEND_OPS_TOTAL "mori_umbp_backend_ops_total"
#define MORI_UMBP_METRIC_BACKEND_OPS_TOTAL_HELP                                              \
  "Storage-backend slot-lifecycle operations by op and status, counted per key. Emitted by " \
  "the instrumentation decorator for every medium, so a new backend appears here with no "   \
  "code of its own"

// op=<allocate|commit|abort|resolve|evict>: one batch call, whatever its size.
// Pair with _ops_total for average batch depth, which is the knob that decides
// whether a medium is being driven efficiently.
#define MORI_UMBP_METRIC_BACKEND_BATCHES_TOTAL "mori_umbp_backend_batches_total"
#define MORI_UMBP_METRIC_BACKEND_BATCHES_TOTAL_HELP \
  "Storage-backend batch calls by op (one per call regardless of batch size)"

// op=<commit|resolve|evict>.  commit = bytes landed in the medium, resolve =
// bytes handed out to readers, evict = bytes freed.  rate() gives per-medium
// write / read / reclaim bandwidth in one panel.
#define MORI_UMBP_METRIC_BACKEND_BYTES_TOTAL "mori_umbp_backend_bytes_total"
#define MORI_UMBP_METRIC_BACKEND_BYTES_TOTAL_HELP \
  "Bytes committed to / resolved from / freed in a storage backend, by op"

// op=<allocate|commit|abort|resolve|evict>.  Seconds spent INSIDE the backend
// call.  rate(seconds_total)/rate(batches_total) is mean call latency; a
// histogram would need a second transport and this is the number that moves.
#define MORI_UMBP_METRIC_BACKEND_OP_SECONDS_TOTAL "mori_umbp_backend_op_seconds_total"
#define MORI_UMBP_METRIC_BACKEND_OP_SECONDS_TOTAL_HELP                       \
  "Cumulative seconds spent inside storage-backend calls, by op. Divide by " \
  "mori_umbp_backend_batches_total for mean call latency, or by "            \
  "mori_umbp_backend_ops_total for mean per-key latency"

// op=<commit|resolve>, le=<upper bound in seconds|+Inf>.  The distribution
// behind _op_seconds_total: one count per batch call, cumulative over `le` as
// in a Prometheus histogram.  Sent as counters, so it needs no second
// transport; histogram_quantile() reads it like any other bucket series.
// Its sum and count go out under the names a reader of a histogram looks for,
// _op_seconds_sum and _op_seconds_count (the op's _op_seconds_total and its
// +Inf bucket): a page whose buckets have no _sum is not a histogram to it.
// A commit's time includes the write of its bytes on both write paths: inside
// the call when the medium copies them from staging, and ahead of it when a
// tier move wrote them into the medium's file (CommitRequest::in_place_write_nanos).
#define MORI_UMBP_METRIC_BACKEND_OP_SECONDS_BUCKET "mori_umbp_backend_op_seconds_bucket"
#define MORI_UMBP_METRIC_BACKEND_OP_SECONDS_BUCKET_HELP                              \
  "Storage-backend batch calls that took at most `le` seconds, by op (cumulative). " \
  "Buckets double from 1 microsecond; the write (commit) and read (resolve) calls only"

#define MORI_UMBP_METRIC_BACKEND_OP_SECONDS_SUM "mori_umbp_backend_op_seconds_sum"
#define MORI_UMBP_METRIC_BACKEND_OP_SECONDS_SUM_HELP \
  "Seconds spent inside the calls counted in mori_umbp_backend_op_seconds_bucket, by op"

#define MORI_UMBP_METRIC_BACKEND_OP_SECONDS_COUNT "mori_umbp_backend_op_seconds_count"
#define MORI_UMBP_METRIC_BACKEND_OP_SECONDS_COUNT_HELP \
  "Calls counted in mori_umbp_backend_op_seconds_bucket, by op"

// --- Medium-specific detail, under generic names ---------------------------
// A medium reports what its interface cannot show from outside.  The medium
// names the EVENT, never the metric, so every medium lands in the same panel.
// Labels: tier, backend, event=<medium's own string>

#define MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL "mori_umbp_backend_medium_events_total"
#define MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL_HELP                                  \
  "Medium-internal events a backend chose to publish (drive read outcomes, single-flight " \
  "coalescing, eviction rounds, staging pressure), keyed by event"

#define MORI_UMBP_METRIC_BACKEND_MEDIUM_BYTES_TOTAL "mori_umbp_backend_medium_bytes_total"
#define MORI_UMBP_METRIC_BACKEND_MEDIUM_BYTES_TOTAL_HELP                                    \
  "Medium-internal byte counters (e.g. bytes that actually reached the device, as opposed " \
  "to the logical bytes in mori_umbp_backend_bytes_total), keyed by event"

// Gauge.  Labels: tier, backend, state=<medium's own string>
#define MORI_UMBP_METRIC_BACKEND_MEDIUM_STATE "mori_umbp_backend_medium_state"
#define MORI_UMBP_METRIC_BACKEND_MEDIUM_STATE_HELP \
  "Medium-internal live state a backend chose to publish (arena occupancy, queue depth)"

// --- Generic transfer-layer metrics (emitted by CompositeTransferEngine) ----
// Labels: engine=<TransferEngine::Name>, direction=<push|pull|local>

// status=<ok|failed>.  One count per PLAN — the unit an engine actually posts.
#define MORI_UMBP_METRIC_TRANSFER_OPS_TOTAL "mori_umbp_transfer_ops_total"
#define MORI_UMBP_METRIC_TRANSFER_OPS_TOTAL_HELP                                            \
  "Transfer plans posted by engine, direction and outcome. engine=\"none\" with "           \
  "status=\"rejected\" counts items no engine could carry, which is a routing bug and not " \
  "a transfer failure"

#define MORI_UMBP_METRIC_TRANSFER_BYTES_TOTAL "mori_umbp_transfer_bytes_total"
#define MORI_UMBP_METRIC_TRANSFER_BYTES_TOTAL_HELP \
  "Bytes posted through a transfer engine, by engine and direction"

// Wall time from Submit to the completion of Wait, charged to the engine that
// carried the plans.  This is an interval of the CALLER's wall clock, not the
// engine's service time: between Submit and the end of Wait the thread may also
// have carried work for other engines, or waited on another peer, and all of it
// lands here.  Handles whose intervals overlap each accumulate their own, so the
// sum can exceed the wall time that elapsed.  Both effects make
// bytes / accumulated seconds a LOWER bound on what the link moved; it is not a
// measure of physical link throughput.
#define MORI_UMBP_METRIC_TRANSFER_SECONDS_TOTAL "mori_umbp_transfer_seconds_total"
#define MORI_UMBP_METRIC_TRANSFER_SECONDS_TOTAL_HELP                                   \
  "Cumulative wall time in seconds from each engine's Submit() to its Wait() return, " \
  "by engine and direction. Includes intervening work for other engines or peers. "    \
  "Overlapping handles count separately. The bytes/time ratio does not measure link "  \
  "throughput"

// ---------------------------------------------------------------------------
//  Sample types
// ---------------------------------------------------------------------------

enum class MetricKind {
  // Value is MONOTONIC and the publisher ships `value - last`.  A decrease is
  // read as a rebuilt source and rebases rather than shipping a negative delta.
  kCounter,
  // Value is the current reading and is shipped as-is every tick.
  kGauge,
};

using MetricLabels = std::vector<std::pair<std::string, std::string>>;

// One sample from a component.  `name`/`help` are the Prometheus identity and
// MUST be string literals with static storage duration — the same metric
// reported under different label sets shares both.
struct MetricSample {
  const char* name = nullptr;
  const char* help = nullptr;
  MetricLabels labels;
  uint64_t value = 0;
  MetricKind kind = MetricKind::kCounter;
  // Applied by the publisher to the delta (counter) or the reading (gauge).
  // Lets a component accumulate in the integer unit it can add atomically —
  // nanoseconds, pages — while the metric keeps the unit its name promises.
  double scale = 1.0;
};

// Anything that can be sampled once per metrics tick.  Implemented by
// MediumBackend and TransferEngine so the publisher walks both through one
// pointer type and neither has to know how the samples leave the process.
//
// Defaulted to empty: a component with nothing of its own to say (and every
// test double) needs no code, and still gets the generic metrics its decorator
// emits.  Never called under a component lock — treat it as a plain read of
// relaxed atomics.
class MetricSource {
 public:
  virtual ~MetricSource() = default;
  virtual std::vector<MetricSample> SampleMetrics() const { return {}; }
};

// ---------------------------------------------------------------------------
//  MetricPublisher — turns snapshots into deltas and hands them to a sink
//
//  One instance holds the baselines for every source it publishes, keyed by
//  (source id, metric name, labels).  Two sources reporting the same metric
//  name must not share a baseline or one would cancel the other's progress
//  out, which is what `source_id` separates.
// ---------------------------------------------------------------------------
class MetricPublisher {
 public:
  struct Sink {
    // delta >= 0, already differenced.  Not called for a zero delta, except
    // once for a series seen for the first time, so the series exists at 0
    // before its first event (see Publish).
    std::function<void(const char* name, const char* help, const MetricLabels&, double delta)>
        counter;
    // Current reading, shipped every tick.
    std::function<void(const char* name, const char* help, const MetricLabels&, double value)>
        gauge;
  };

  // Sample `source`, prepend `source_labels` to every sample's own labels, and
  // emit through `sink`.  `source_id` identifies the source's baselines and
  // must be stable across ticks for the same object.
  void Publish(const std::string& source_id, const MetricLabels& source_labels,
               const MetricSource& source, const Sink& sink);

  // Same, for samples a caller already has in hand.
  void Publish(const std::string& source_id, const MetricLabels& source_labels,
               const std::vector<MetricSample>& samples, const Sink& sink);

  // Drop every baseline.  The next Publish treats each sample as a fresh
  // source, which is what a re-Init wants.
  void Reset() { last_.clear(); }

 private:
  std::unordered_map<std::string, uint64_t> last_;
};

}  // namespace mori::umbp
