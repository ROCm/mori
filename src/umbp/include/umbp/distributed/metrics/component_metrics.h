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

#include "mori/metrics/metrics.hpp"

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
// carried the plans.  rate(bytes)/rate(seconds) is achieved bandwidth.
#define MORI_UMBP_METRIC_TRANSFER_SECONDS_TOTAL "mori_umbp_transfer_seconds_total"
#define MORI_UMBP_METRIC_TRANSFER_SECONDS_TOTAL_HELP                                \
  "Cumulative seconds transfers were in flight (submit to settled), by engine and " \
  "direction. Divide mori_umbp_transfer_bytes_total by this for achieved bandwidth"

// ---------------------------------------------------------------------------
//  Sample types and the publisher
//
//  Now in mori/metrics/metrics.hpp; the names are kept for UMBP code and its tests.
// ---------------------------------------------------------------------------

using MetricKind = ::mori::metrics::MetricKind;
using MetricLabels = ::mori::metrics::MetricLabels;
using MetricSample = ::mori::metrics::MetricSample;
using MetricSource = ::mori::metrics::MetricSource;
using MetricPublisher = ::mori::metrics::MetricPublisher;

}  // namespace mori::umbp
