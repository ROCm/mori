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
#include "umbp/distributed/pool_client.h"

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <msgpack.hpp>
#include <numeric>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "mori/application/utils/cpu_affinity.hpp"
#include "mori/utils/mori_log.hpp"
#include "umbp/common/device_copy.h"
#include "umbp/common/device_gather.h"
#include "umbp/common/env_time.h"
#include "umbp/common/grpc_limits.h"
#include "umbp/common/hsa_batch_copy.h"
#include "umbp/common/parallel_for.h"
#include "umbp/common/range_utils.h"
#include "umbp/distributed/benchmark/workload_trace_recorder.h"
#include "umbp/distributed/indexer/kv_indexer_reporter.h"
#include "umbp/distributed/master/master_metrics.h"
#include "umbp/distributed/peer/backend/instrumented_backend.h"
#include "umbp/distributed/peer/batch_resolve_codec.h"
#include "umbp/distributed/peer/direct_ranges.h"
#include "umbp/distributed/peer/peer_service.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/range_map.h"
#include "umbp/distributed/transfer/local_copy_engine.h"
#include "umbp/distributed/transfer/plan_builder.h"
#include "umbp_peer.grpc.pb.h"

namespace mori::umbp {

std::unordered_map<int, int> GpuNumaNodes() {
  std::unordered_map<int, int> nodes;
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess) return nodes;
  for (int device = 0; device < count; ++device) {
    int node = -1;
    mori::application::detail::GpuLocalCpuList(device, node);
    if (node >= 0) nodes.emplace(device, node);
  }
  return nodes;
}

size_t RangedScratchShardsFromEnv() {
  static const size_t n = [] {
    size_t shards = 0;
    if (const char* value = std::getenv("UMBP_DISTRIBUTED_RANGED_SCRATCH_SHARDS")) {
      char* end = nullptr;
      const unsigned long long parsed = std::strtoull(value, &end, 10);
      if (end != value && *end == '\0' && parsed > 0) shards = static_cast<size_t>(parsed);
    }
    return std::min<size_t>(shards, 64);
  }();
  return n;
}

namespace {

// ---------------------------------------------------------------------------
//  Bandwidth metrics
// ---------------------------------------------------------------------------

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

const std::vector<double>& BatchBandwidthBucketsGiBps() {
  static const std::vector<double> buckets = {
      0.1,  0.2,  0.5,  1.0,   2.0,   3.0,   4.0,   6.0,   8.0,   12.0,  16.0,  24.0, 32.0,
      48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 320.0, 384.0, 448.0, 512.0, 640.0, 800.0};
  return buckets;
}

struct BatchBandwidthSplit {
  double local = 0.0;
  double remote = 0.0;
};

// Bandwidth predicate.  BatchGet uses `bool` (no dedup); BatchPut uses
// PutEntryOutcome (kAlreadyExists is success-to-caller but moves no
// bytes — excluded from bandwidth).
inline bool IsCountedForBandwidth(bool r) { return r; }
inline bool IsCountedForBandwidth(PoolClient::PutEntryOutcome r) {
  return r == PoolClient::PutEntryOutcome::kSucceeded;
}

template <typename Route, typename Result>
BatchBandwidthSplit ComputeBatchBandwidthBytes(const std::vector<Result>& results,
                                               const std::vector<size_t>& sizes,
                                               const std::vector<std::optional<Route>>& routes,
                                               std::string_view local_node_id) {
  const size_t limit = std::min({results.size(), sizes.size(), routes.size()});
  BatchBandwidthSplit acc;
  for (size_t i = 0; i < limit; ++i) {
    if (!IsCountedForBandwidth(results[i])) continue;
    const double bytes = static_cast<double>(sizes[i]);
    // No route means the key was served from local storage (fallback path).
    const bool is_local = !routes[i].has_value() || routes[i]->node_id == local_node_id;
    (is_local ? acc.local : acc.remote) += bytes;
  }
  return acc;
}

// `sink` is null on a node that publishes nowhere — no master and no local
// metrics server — in which case the histogram has nowhere to go and the
// caller should not have to know that.
void ObserveBatchBandwidth(MetricSink* sink, double bytes, double seconds, const char* metric_name,
                           const char* metric_help, std::string_view traffic) {
  if (sink == nullptr || bytes <= 0.0 || seconds <= 0.0) return;
  const double gibps = (bytes / seconds) / kGiB;
  if (gibps <= 0.0) return;
  MetricSink::Labels labels = {{"traffic", std::string(traffic)}};
  sink->Observe(metric_name, metric_help, std::move(labels), BatchBandwidthBucketsGiBps(), gibps);
}

// ---------------------------------------------------------------------------
//  Ranged-call sub-timers  (UMBP_RANGED_CALL_DEBUG=1)
//
//  ScopedBatchBandwidth already times the WHOLE ranged call, and HbmCopyEngine's
//  debug mode times the copies inside it.  Neither answers the question those
//  two together raise: where does the rest of the call go?  Subtracting one
//  aggregate from the other only bounds it, because a batch fans keys across
//  executor threads, so summed copy time is not the call's copy wall-clock.
//
//  These timers close that gap by splitting a ranged call into the phases that
//  can actually stall it:
//
//    resolve  per-key BatchResolve, scanning every backend in the registry
//    route    BatchRouteGet / BatchRoutePut RPC to the master
//    xfer     transfer_engine_->Transfer (the part HbmCopyEngine reports)
//    lock     wait for a scratch shard or exclusive use of the arena
//    remote   the arena loop: fetch/assemble + install
//  Off by default; knobs mirror UMBP_HBM_COPY_DEBUG:
//    UMBP_RANGED_CALL_DEBUG=1             enable
//    UMBP_RANGED_CALL_DEBUG_SAMPLE=N      per-call line every Nth call (1)
//    UMBP_RANGED_CALL_DEBUG_SUMMARY_SEC=N cumulative rollup cadence (10; 0=off)
// ---------------------------------------------------------------------------

bool RangedDebugEnvFlag(const char* name, bool fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr) return fallback;
  const std::string text(value);
  return text != "0" && text != "off" && text != "false";
}

size_t RangedDebugEnvSize(const char* name, size_t fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr) return fallback;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value) return fallback;
  return static_cast<size_t>(parsed);
}

bool RangedDebugEnabled() {
  static const bool enabled = RangedDebugEnvFlag("UMBP_RANGED_CALL_DEBUG", false);
  return enabled;
}

size_t RangedDebugSampleEvery() {
  static const size_t n =
      std::max<size_t>(RangedDebugEnvSize("UMBP_RANGED_CALL_DEBUG_SAMPLE", 1), 1);
  return n;
}

size_t RangedDebugSummarySeconds() {
  static const size_t n = RangedDebugEnvSize("UMBP_RANGED_CALL_DEBUG_SUMMARY_SEC", 10);
  return n;
}

bool RangedDebugSampleThisCall() {
  static std::atomic<uint64_t> counter{0};
  return (counter.fetch_add(1, std::memory_order_relaxed) % RangedDebugSampleEvery()) == 0;
}

inline double RangedSeconds(std::chrono::steady_clock::time_point start,
                            std::chrono::steady_clock::time_point end) {
  return std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
}

struct RangedPhases {
  double resolve = 0.0;
  // Classification scales with caller ranges, resolution with keys.
  double classify = 0.0;
  double build = 0.0;
  double validate = 0.0;  // put only: checking the ranges tile their object
  double commit = 0.0;    // put only: slot commit
  double route = 0.0;
  double xfer = 0.0;
  // xfer split three ways.  Planning scales with items, the move with bytes, so
  // a batch of many small ranges needs them apart to say which it is paying.
  double xfer_plan = 0.0;
  double xfer_submit = 0.0;
  double xfer_wait = 0.0;
  double lock = 0.0;
  double remote = 0.0;
  double rmt_resolve = 0.0;  // BatchResolveKeys round trip to the owning peer
  double rmt_build = 0.0;    // describing the transfer + planning it + posting it
  double rmt_bld_items = 0.0;
  double rmt_bld_plan = 0.0;
  double rmt_bld_post = 0.0;
  double rmt_wait = 0.0;  // the RDMA read itself
  // Peer bookkeeping before any RPC: two locks taken on every remote submit.
  double rmt_peer = 0.0;
  // Resolve reply -> per-key page vectors.  Scales with total pages, not keys.
  double rmt_decode = 0.0;
  double rmt_sub = 0.0;          // per-group sub_* vectors + PartitionBatchGetRangeTargets
  double rmt_items_build = 0.0;  // BuildContiguousToRangesItems for the scatter
  double rmt_final = 0.0;        // ApplyTransferFailures + FinalizeRemoteGetEntries
  double rmt_check = 0.0;        // ValidateReads round trip after the RDMA read
  double rmt_medium = 0.0;       // ServeWholeObjectUnitsFromMedium
  double rmt_install = 0.0;      // install-from-arena / background prefetch
  double rmt_scatter = 0.0;      // arena -> caller buffers
  // ...and the scatter the same three ways: the gather kernel's own timer says
  // the copy is an eighth of the phase.
  double scat_plan = 0.0;
  double scat_submit = 0.0;
  double scat_wait = 0.0;
  size_t keys = 0;
  // TransferItems handed to the engine.  Grows with ranges, not keys, and is
  // what makes the item-per-range cost visible next to the phase times.
  size_t items = 0;
  // Remote-leg shape.  The phase timers say WHERE the time goes; these say
  // whether it is one cost repeated too often.  A segment that failed to
  // coalesce shows up here long before it shows up as a percentage.
  size_t rmt_items = 0;  // TransferItems handed to the RDMA planner
  size_t rmt_plans = 0;  // plans it produced -- items/plans is the fan-in
  // Plans the engine staged through its bounce pool.  A staged plan runs inline
  // under a global mutex in Submit, turning a non-blocking post into a blocking
  // round trip everything else queues behind.
  size_t rmt_bounce = 0;
  size_t scat_items = 0;  // no plan count: getting one costs a second Plan()
                          // pass, inside the very phase being measured
  size_t local_keys = 0;
  size_t remote_keys = 0;
  double bytes = 0.0;
  // Rollups use a sample object's size and key as a cheap proxy for the connector's per-pool
  // batches.
  const std::string* key0 = nullptr;
  size_t object_size = 0;
};

// Adds its lifetime to a sink.  A null sink makes it inert, which is how the
// hot path pays nothing when debug is off.
class PhaseTimer {
 public:
  explicit PhaseTimer(double* sink)
      : sink_(sink),
        start_(sink ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
  ~PhaseTimer() { Stop(); }
  PhaseTimer(const PhaseTimer&) = delete;
  PhaseTimer& operator=(const PhaseTimer&) = delete;
  void Stop() {
    if (sink_ == nullptr) return;
    *sink_ += RangedSeconds(start_, std::chrono::steady_clock::now());
    sink_ = nullptr;
  }

 private:
  double* sink_;
  std::chrono::steady_clock::time_point start_;
};

// Sinks for the legs inside the remote phase.  Published here rather than
// threaded through five signatures no other caller wants; null when the ranged
// debug is off.
struct RemoteLegSinks {
  size_t* items = nullptr;
  size_t* plans = nullptr;
  size_t* bounce = nullptr;
  double* resolve = nullptr;
  double* build = nullptr;
  double* build_items = nullptr;
  double* build_plan = nullptr;
  double* build_post = nullptr;
  double* peer = nullptr;
  double* decode = nullptr;
  double* final_ = nullptr;
  double* check = nullptr;
  double* wait = nullptr;
};
thread_local RemoteLegSinks* t_remote_leg = nullptr;

class ScopedRemoteLeg {
 public:
  explicit ScopedRemoteLeg(RemoteLegSinks* sinks) : prev_(t_remote_leg) { t_remote_leg = sinks; }
  ~ScopedRemoteLeg() { t_remote_leg = prev_; }
  ScopedRemoteLeg(const ScopedRemoteLeg&) = delete;
  ScopedRemoteLeg& operator=(const ScopedRemoteLeg&) = delete;

 private:
  RemoteLegSinks* prev_;
};

class RangedStats {
 public:
  void Record(const char* op, const RangedPhases& p, double total) {
    const bool is_get = (op[0] == 'g');
    std::lock_guard<std::mutex> lock(mutex_);
    Totals& t = is_get ? get_ : put_;
    t.calls += 1;
    t.total += total;
    t.resolve += p.resolve;
    t.classify += p.classify;
    t.build += p.build;
    t.validate += p.validate;
    t.commit += p.commit;
    t.route += p.route;
    t.xfer += p.xfer;
    t.xfer_plan += p.xfer_plan;
    t.xfer_submit += p.xfer_submit;
    t.xfer_wait += p.xfer_wait;
    t.lock += p.lock;
    t.remote += p.remote;
    t.rmt_resolve += p.rmt_resolve;
    t.rmt_build += p.rmt_build;
    t.rmt_bld_items += p.rmt_bld_items;
    t.rmt_bld_plan += p.rmt_bld_plan;
    t.rmt_bld_post += p.rmt_bld_post;
    t.rmt_wait += p.rmt_wait;
    t.rmt_peer += p.rmt_peer;
    t.rmt_decode += p.rmt_decode;
    t.rmt_sub += p.rmt_sub;
    t.rmt_items_build += p.rmt_items_build;
    t.rmt_final += p.rmt_final;
    t.rmt_check += p.rmt_check;
    t.rmt_medium += p.rmt_medium;
    t.rmt_install += p.rmt_install;
    t.rmt_scatter += p.rmt_scatter;
    t.scat_plan += p.scat_plan;
    t.scat_submit += p.scat_submit;
    t.scat_wait += p.scat_wait;
    t.bytes += p.bytes;
    t.items += p.items;
    t.rmt_items += p.rmt_items;
    t.rmt_plans += p.rmt_plans;
    t.rmt_bounce += p.rmt_bounce;
    t.scat_items += p.scat_items;

    // Per-component totals, keyed by object size (one call = one pool).  The
    // sample key is stored once per (op, size) so the log proves the
    // size->component mapping instead of leaving it inferred.
    if (p.object_size != 0) {
      Component& c = components_[{is_get, p.object_size}];
      c.calls += 1;
      c.keys += p.keys;
      c.bytes += p.bytes;
      c.total += total;
      c.xfer += p.xfer;
      if (c.sample_key.empty() && p.key0 != nullptr) c.sample_key = *p.key0;
    }

    const size_t cadence = RangedDebugSummarySeconds();
    if (cadence == 0) return;
    const auto now = std::chrono::steady_clock::now();
    if (RangedSeconds(last_report_, now) < static_cast<double>(cadence)) return;
    last_report_ = now;
    Emit("GET", get_);
    Emit("PUT", put_);
    EmitComponentsLocked();
  }

  // The cadence emit only fires when a call lands more than one window after
  // the previous one, so a measured phase shorter than the cadence reports no
  // line at all -- indistinguishable from the instrumentation being off -- and
  // the final partial window of a long run is lost the same way.
  void FlushFinal() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (get_.calls == 0 && put_.calls == 0) return;
    Emit("GET", get_);
    Emit("PUT", put_);
    EmitComponentsLocked();
  }

 private:
  struct Totals {
    uint64_t calls = 0;
    uint64_t items = 0;
    uint64_t rmt_items = 0, rmt_plans = 0, rmt_bounce = 0, scat_items = 0;
    double total = 0, resolve = 0, classify = 0, build = 0, validate = 0, commit = 0, route = 0,
           xfer = 0, xfer_plan = 0, xfer_submit = 0, xfer_wait = 0, lock = 0, remote = 0,
           rmt_resolve = 0, rmt_build = 0, rmt_bld_items = 0, rmt_bld_plan = 0, rmt_bld_post = 0,
           rmt_peer = 0, rmt_decode = 0, rmt_sub = 0, rmt_items_build = 0, rmt_final = 0,
           rmt_check = 0, rmt_medium = 0, rmt_install = 0, rmt_wait = 0, rmt_scatter = 0,
           scat_plan = 0, scat_submit = 0, scat_wait = 0, bytes = 0;
  };
  struct Component {
    uint64_t calls = 0;
    uint64_t keys = 0;
    double bytes = 0, total = 0, xfer = 0;
    std::string sample_key;
  };
  static void Emit(const char* name, const Totals& t) {
    if (t.calls == 0) return;
    const double other = t.total - (t.resolve + t.classify + t.build + t.validate + t.commit +
                                    t.route + t.xfer + t.lock + t.remote);
    auto share = [&](double v) { return t.total > 0 ? 100.0 * v / t.total : 0.0; };
    MORI_UMBP_INFO(
        "[RangedCall][dbg] SUMMARY {} calls={} total={:.3f}s mean_call={:.1f}us bytes={:.2f}GiB "
        "items_per_call={:.0f} rmt_items={:.0f}/{:.0f}pl bounce={:.2f} scat_items={:.0f} | "
        "resolve={:.1f}% classify={:.1f}% build={:.1f}% validate={:.1f}% "
        "commit={:.1f}% route={:.1f}% xfer={:.1f}%(plan={:.1f}% submit={:.1f}% wait={:.1f}%) "
        "lock={:.1f}% remote={:.1f}%(rslv={:.1f}% bld={:.1f}%[it={:.1f}% pl={:.1f}% "
        "po={:.1f}%] peer={:.1f}% dec={:.1f}% sub={:.1f}% ib={:.1f}% fin={:.1f}% chk={:.1f}% "
        "med={:.1f}% inst={:.1f}% rdma={:.1f}% "
        "scat={:.1f}%[pl={:.1f}% sub={:.1f}% wt={:.1f}%]) "
        "other={:.1f}% | xfer_only={:.2f}GiB/s end2end={:.2f}GiB/s",
        name, t.calls, t.total, 1e6 * t.total / t.calls, t.bytes / (1024.0 * 1024 * 1024),
        static_cast<double>(t.items) / t.calls, static_cast<double>(t.rmt_items) / t.calls,
        static_cast<double>(t.rmt_plans) / t.calls, static_cast<double>(t.rmt_bounce) / t.calls,
        static_cast<double>(t.scat_items) / t.calls, share(t.resolve), share(t.classify),
        share(t.build), share(t.validate), share(t.commit), share(t.route), share(t.xfer),
        share(t.xfer_plan), share(t.xfer_submit), share(t.xfer_wait), share(t.lock),
        share(t.remote), share(t.rmt_resolve), share(t.rmt_build), share(t.rmt_bld_items),
        share(t.rmt_bld_plan), share(t.rmt_bld_post), share(t.rmt_peer), share(t.rmt_decode),
        share(t.rmt_sub), share(t.rmt_items_build), share(t.rmt_final), share(t.rmt_check),
        share(t.rmt_medium), share(t.rmt_install), share(t.rmt_wait), share(t.rmt_scatter),
        share(t.scat_plan), share(t.scat_submit), share(t.scat_wait), share(other),
        t.xfer > 0 ? (t.bytes / t.xfer) / (1024.0 * 1024 * 1024) : 0.0,
        t.total > 0 ? (t.bytes / t.total) / (1024.0 * 1024 * 1024) : 0.0);
  }
  void EmitComponentsLocked() const {
    for (const auto& [id, c] : components_) {
      if (c.calls == 0) continue;
      MORI_UMBP_INFO(
          "[RangedCall][dbg] COMPONENT {} obj={} key0='{}' calls={} keys={} bytes={:.3f}GiB "
          "total={:.3f}s mean_call={:.1f}us keys_per_call={:.1f} xfer_only={:.2f}GiB/s "
          "end2end={:.2f}GiB/s",
          id.first ? "GET" : "PUT", id.second, c.sample_key, c.calls, c.keys,
          c.bytes / (1024.0 * 1024 * 1024), c.total, 1e6 * c.total / c.calls,
          static_cast<double>(c.keys) / c.calls,
          c.xfer > 0 ? (c.bytes / c.xfer) / (1024.0 * 1024 * 1024) : 0.0,
          c.total > 0 ? (c.bytes / c.total) / (1024.0 * 1024 * 1024) : 0.0);
    }
  }

  std::mutex mutex_;
  Totals get_;
  Totals put_;
  // key = (is_get, object_size); ordered so the rollup prints deterministically.
  std::map<std::pair<bool, size_t>, Component> components_;
  std::chrono::steady_clock::time_point last_report_ = std::chrono::steady_clock::now();
};

RangedStats& RangedStatsInstance() {
  // Deliberately leaked: a destructor here would run at static-destruction
  // time, after singletons it logs through may be gone. atexit gives back the
  // final flush the leak would otherwise cost, and runs before those teardowns.
  static RangedStats* stats = [] {
    auto* created = new RangedStats();
    std::atexit([] { RangedStatsInstance().FlushFinal(); });
    return created;
  }();
  return *stats;
}

// Emits at scope exit so every early return in a ranged call is covered, the
// same reason ScopedBatchBandwidth is a destructor.
class ScopedRangedReport {
 public:
  ScopedRangedReport(const char* op, RangedPhases& phases, bool enabled, const double& local_bytes,
                     const double& remote_bytes)
      : op_(op),
        phases_(phases),
        enabled_(enabled),
        local_bytes_(local_bytes),
        remote_bytes_(remote_bytes),
        start_(std::chrono::steady_clock::now()) {}
  ~ScopedRangedReport() {
    if (!enabled_) return;
    // Read at exit: the remote phase keeps adding after any mid-call snapshot.
    phases_.bytes = local_bytes_ + remote_bytes_;
    const double total = RangedSeconds(start_, std::chrono::steady_clock::now());
    RangedStatsInstance().Record(op_, phases_, total);
    if (!RangedDebugSampleThisCall()) return;
    const double other =
        total - (phases_.resolve + phases_.classify + phases_.build + phases_.validate +
                 phases_.commit + phases_.route + phases_.xfer + phases_.lock + phases_.remote);
    MORI_UMBP_INFO(
        "[RangedCall][dbg] op={} obj={} key0='{}' keys={} items={} local={} remote={} bytes={} "
        "total={:.1f}us resolve={:.1f}us classify={:.1f}us build={:.1f}us validate={:.1f}us "
        "commit={:.1f}us route={:.1f}us xfer={:.1f}us(plan={:.1f} submit={:.1f} wait={:.1f}) "
        "lock={:.1f}us remote_phase={:.1f}us(rslv={:.1f} bld={:.1f} rdma={:.1f} scat={:.1f}) "
        "other={:.1f}us",
        op_, phases_.object_size, phases_.key0 != nullptr ? *phases_.key0 : std::string("?"),
        phases_.keys, phases_.items, phases_.local_keys, phases_.remote_keys, phases_.bytes,
        total * 1e6, phases_.resolve * 1e6, phases_.classify * 1e6, phases_.build * 1e6,
        phases_.validate * 1e6, phases_.commit * 1e6, phases_.route * 1e6, phases_.xfer * 1e6,
        phases_.xfer_plan * 1e6, phases_.xfer_submit * 1e6, phases_.xfer_wait * 1e6,
        phases_.lock * 1e6, phases_.remote * 1e6, phases_.rmt_resolve * 1e6,
        phases_.rmt_build * 1e6, phases_.rmt_wait * 1e6, phases_.rmt_scatter * 1e6, other * 1e6);
  }

 private:
  const char* op_;
  RangedPhases& phases_;
  bool enabled_;
  const double& local_bytes_;
  const double& remote_bytes_;
  std::chrono::steady_clock::time_point start_;
};

template <class Fn>
class ScopeExit {
 public:
  explicit ScopeExit(Fn fn) : fn_(std::move(fn)) {}
  ~ScopeExit() { fn_(); }
  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;

 private:
  Fn fn_;
};
template <class Fn>
ScopeExit(Fn) -> ScopeExit<Fn>;

// Ranged calls have several early returns that can still have moved bytes (a
// batch fully served from the local medium returns before the remote phase is
// even considered).  Emitting from a destructor keeps every exit covered,
// including ones added later, instead of relying on each `return` remembering
// to observe first.  The accumulators are held by reference and read at scope
// exit, so callers just add to them as keys succeed.
class ScopedBatchBandwidth {
 public:
  ScopedBatchBandwidth(MetricSink* sink, const char* metric_name, const char* metric_help,
                       const double& local_bytes, const double& remote_bytes)
      : sink_(sink),
        metric_name_(metric_name),
        metric_help_(metric_help),
        local_bytes_(local_bytes),
        remote_bytes_(remote_bytes),
        start_(std::chrono::steady_clock::now()) {}

  ScopedBatchBandwidth(const ScopedBatchBandwidth&) = delete;
  ScopedBatchBandwidth& operator=(const ScopedBatchBandwidth&) = delete;

  ~ScopedBatchBandwidth() {
    const double seconds = std::chrono::duration_cast<std::chrono::duration<double>>(
                               std::chrono::steady_clock::now() - start_)
                               .count();
    ObserveBatchBandwidth(sink_, local_bytes_, seconds, metric_name_, metric_help_, "local");
    ObserveBatchBandwidth(sink_, remote_bytes_, seconds, metric_name_, metric_help_, "remote");
  }

 private:
  MetricSink* sink_;
  const char* metric_name_;
  const char* metric_help_;
  const double& local_bytes_;
  const double& remote_bytes_;
  std::chrono::steady_clock::time_point start_;
};

// ---------------------------------------------------------------------------
//  Page / size math
// ---------------------------------------------------------------------------

// Check-after-read for remote readers (#749).  On by default;
// UMBP_REMOTE_READ_VALIDATE=0 turns it off for an A/B of its cost, which also
// reopens the window where a read returns another key's bytes as a hit.
inline bool RemoteReadValidateEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("UMBP_REMOTE_READ_VALIDATE");
    return value == nullptr || std::string_view(value) != "0";
  }();
  return enabled;
}

std::vector<PoolResolvedEntry> ResolveLocalBatchWithBusyRetry(
    PeerPool* pool, const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs,
    const std::vector<ObjectExtent>* extents = nullptr,
    const std::function<bool(size_t)>* reads_file_ref = nullptr) {
  if (pool == nullptr) return std::vector<PoolResolvedEntry>(keys.size());
  const auto deadline = std::chrono::steady_clock::now() + ResolveBusyRetryTimeout();
  std::chrono::milliseconds backoff{1};
  size_t attempts = 0;
  while (true) {
    auto resolved = pool->BatchResolve(keys, include_descs, allow_file_refs, ResolveReader::kLocal,
                                       extents, reads_file_ref);
    bool busy = false;
    bool served = false;
    for (const auto& entry : resolved) {
      const ResolveOutcome outcome = EffectiveResolveOutcome(entry.resolved);
      busy |= outcome == ResolveOutcome::kBusy;
      served |= outcome == ResolveOutcome::kFound;
    }
    // A served part is progress: the caller copies it, then asks for the rest.
    if (!busy || served) return resolved;
    ++attempts;
    const auto remaining = deadline - std::chrono::steady_clock::now();
    if (remaining <= std::chrono::steady_clock::duration::zero()) {
      MORI_UMBP_WARN("[PoolClient] local BatchResolve BUSY timeout after {} attempts", attempts);
      return resolved;
    }
    const auto sleep_for =
        std::min(backoff, std::chrono::duration_cast<std::chrono::milliseconds>(remaining));
    if (sleep_for.count() > 0) std::this_thread::sleep_for(sleep_for);
    backoff = std::min(backoff * 2, std::chrono::milliseconds{50});
  }
}

// Classify a caller's buffer so engine selection can see what it really is.
//
// An unregistered pointer used to be described unconditionally as host bytes,
// which is what CanHandle dispatches on: a device pointer would therefore be
// claimed by LocalCopyEngine and memcpy'd, or staged through MoriIoEngine's
// host bounce buffer.  Neither fails at the call site — they corrupt or fault
// somewhere else — so the classification has to happen before any engine sees
// the pair.  Registered buffers never come through here; their ref already
// carries loc/device from RegisterMemory.
TransferRef ClassifiedUserBytes(void* ptr, uint64_t size) {
  const PointerLocation location = DetectPointerLocation(ptr);
  if (!location.IsDevice()) return TransferRef::HostBytes(ptr, size);
  return TransferRef::HostBytes(ptr, size, mori::io::MemoryLocationType::GPU, location.device_id);
}

// Read-side range validity: inside the object and non-overlapping.  Weaker than
// RangesTileObject, which the write side needs — a read may take any subset of
// an object, but a write must account for every byte it commits.
bool RangesAreDisjointAndInBounds(size_t object_size, const std::vector<size_t>& sizes,
                                  const std::vector<size_t>& offsets) {
  if (object_size == 0 || sizes.empty() || sizes.size() != offsets.size()) return false;
  std::vector<size_t> order(sizes.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return offsets[a] < offsets[b]; });
  size_t previous_end = 0;
  bool first = true;
  for (size_t index : order) {
    if (sizes[index] == 0 || IsObjectRangeOverflow(offsets[index], sizes[index], object_size)) {
      return false;
    }
    if (!first && offsets[index] < previous_end) return false;
    previous_end = offsets[index] + sizes[index];
    first = false;
  }
  return true;
}

// Scratch-arena slice alignment.  Objects are packed back-to-back into the
// arena; 64 B keeps each slice on a cache line so two concurrently-filled
// slices never share one.
constexpr size_t kRangedScratchAlignment = 64;

// How many shards each ranged scratch arena is cut into.  1 is the historical
// single-arena behaviour; 8 is one shard per rank of a TP8 node, which is what
// the single arena mutex was serializing.
size_t RangedScratchShards() { return std::max<size_t>(RangedScratchShardsFromEnv(), 1); }

bool AlignUpChecked(size_t value, size_t alignment, size_t* out) {
  if (!out || alignment == 0) return false;
  const size_t remainder = value % alignment;
  if (remainder == 0) {
    *out = value;
    return true;
  }
  const size_t add = alignment - remainder;
  if (value > std::numeric_limits<size_t>::max() - add) return false;
  *out = value + add;
  return true;
}

// ---------------------------------------------------------------------------
//  Config / proto translation
// ---------------------------------------------------------------------------

// Translate a peer-side ::umbp::AllocateSlotResponse / ResolveKeyResponse
// into the C++ shapes our code consumes.
PoolClient::SlotPlan FromAllocateSlotResponse(const ::umbp::AllocateSlotResponse& resp) {
  PoolClient::SlotPlan p;
  p.slot_id = resp.slot_id();
  p.page_size = resp.page_size();
  p.backend_id = resp.backend_id();
  p.owner_pull = resp.owner_pull();
  p.pages.reserve(resp.pages_size());
  for (const auto& pp : resp.pages()) p.pages.push_back({pp.buffer_index(), pp.page_index()});
  p.descs.reserve(resp.descs_size());
  for (const auto& d : resp.descs()) {
    BufferMemoryDescBytes b;
    b.buffer_index = d.buffer_index();
    b.backend_id = d.backend_id();
    b.desc_bytes.assign(d.desc().begin(), d.desc().end());
    p.descs.push_back(std::move(b));
  }
  return p;
}

// ---------------------------------------------------------------------------
//  Engine outcome -> per-entry failure
//
//  A TransferItem's `tag` IS the index of the entry that produced it, so
//  mapping an engine failure back to keys is an index lookup.  A failed plan
//  fails EVERY key that contributed a segment to it (per-item AND) — the same
//  granularity the pre-refactor per-(localMR, remoteMR) group had, for the same
//  reason: the wire reports success per transfer, not per key.
// ---------------------------------------------------------------------------

template <typename Entry>
void ApplyTransferFailures(std::vector<Entry>& entries,
                           const std::vector<TransferFailure>& failures, const char* what) {
  for (const auto& f : failures) {
    for (size_t tag : f.tags) {
      if (tag >= entries.size()) continue;
      auto& entry = entries[tag];
      MORI_UMBP_ERROR("{} transfer failed: code={} msg='{}' peer_engine='{}' key='{}'", what,
                      f.code, f.message, f.endpoint,
                      (entry.item && entry.item->key) ? *entry.item->key : std::string{"<null>"});
      entry.failed = true;
    }
  }
}

// Items no engine could carry.  Distinct from a failed transfer: these never
// reached the wire, which usually means a peer descriptor was missing, the item
// was larger than the engine's bounce pool, or the caller's buffer is
// unregistered GPU memory going to a remote peer — staging that would mean a
// host memcpy from device memory, so MoriIoEngine rejects it instead.
template <typename Entry>
void ApplyRejectedTags(std::vector<Entry>& entries, const std::vector<size_t>& tags,
                       const char* what) {
  for (size_t tag : tags) {
    if (tag >= entries.size()) continue;
    auto& entry = entries[tag];
    MORI_UMBP_WARN("{} transfer unplannable (no engine claimed the endpoints), key='{}'", what,
                   (entry.item && entry.item->key) ? *entry.item->key : std::string{"<null>"});
    entry.failed = true;
  }
}

// A pending host push can expire, but a remote FABRIC write to HBM holds
// its slot until commit or abort. An owner pull takes its hold at commit.
void AbortRemoteSlots(::umbp::UMBPPeer::Stub* stub, const std::vector<uint64_t>& slots) {
  if (slots.empty()) return;
  ::umbp::BatchAbortSlotsRequest request;
  for (uint64_t slot : slots) request.add_slot_ids(slot);
  ::umbp::BatchAbortSlotsResponse response;
  grpc::ClientContext context;
  const auto status = stub->BatchAbortSlots(&context, request, &response);
  if (!status.ok()) {
    MORI_UMBP_WARN("[PoolClient] BatchAbortSlots({} slots) failed: {}", slots.size(),
                   status.error_message());
  }
}

std::vector<BackendInstanceConfig> EffectiveBackendConfigs(const PoolClientConfig& config) {
  if (!config.backends.empty()) return config.backends;

  BackendInstanceConfig legacy;
  legacy.name = DefaultBackendInstanceName(config.medium);
  legacy.tier = config.medium;
  legacy.dram = config.dram;
  legacy.hbm = config.hbm;
  legacy.ssd = config.ssd;
  legacy.ssd_staging_buffer_slots = config.ssd_staging_buffer_slots;
  return {std::move(legacy)};
}

std::unique_ptr<PoolPolicy> MakeConfiguredPoolPolicy(
    const PoolClientConfig& config, const BackendRegistry& registry,
    std::shared_ptr<const LogicalTierGraph>* tier_graph) {
  switch (config.placement_policy) {
    case PoolPlacementPolicy::SINGLE_BACKEND:
      return MakeSingleBackendPolicy();
    case PoolPlacementPolicy::TIERED:
      if (config.logical_tiers.empty()) {
        MORI_UMBP_ERROR("[PoolClient] tiered placement has no logical tiers");
        return nullptr;
      }
      if (tier_graph == nullptr) return nullptr;
      {
        auto compiled = LogicalTierGraph::Compile(config.logical_tiers, registry);
        if (!compiled.ok()) {
          MORI_UMBP_ERROR("[PoolClient] invalid logical tier graph: {}", compiled.error);
          return nullptr;
        }
        *tier_graph = std::move(compiled.graph);
        return MakeTieredPlacementPolicy(*tier_graph);
      }
  }
  return nullptr;
}

}  // namespace

// ---------------------------------------------------------------------------
//  Lifecycle
// ---------------------------------------------------------------------------

PoolClient::PoolClient(PoolClientConfig config, std::shared_ptr<PoolPlatform> platform)
    : config_(std::move(config)),
      platform_(platform ? std::move(platform) : MakePoolPlatform(config_.sim)) {}
PoolClient::~PoolClient() { Shutdown(); }

bool PoolClient::Init() {
  bool expected = false;
  if (!initialized_.compare_exchange_strong(expected, true)) return true;

  if (config_.workload_trace_path.empty()) {
    if (const char* path = std::getenv("UMBP_WORKLOAD_TRACE_PATH")) {
      config_.workload_trace_path = path;
    }
  }
  if (const char* value = std::getenv("UMBP_WORKLOAD_TRACE_CLIENT_ID")) {
    config_.workload_trace_client_id = static_cast<uint32_t>(std::strtoull(value, nullptr, 10));
  }
  if (const char* value = std::getenv("UMBP_WORKLOAD_TRACE_SEED")) {
    config_.workload_trace_seed = std::strtoull(value, nullptr, 10);
  }

  if (!config_.policy_config_path.empty()) {
    auto loaded = LoadBackendPolicyFile(config_.policy_config_path);
    std::string error;
    if (!loaded.ok() || !ApplyBackendPolicy(*loaded.config, &config_, &error)) {
      MORI_UMBP_ERROR("[PoolClient] failed to load backend policy '{}': {}",
                      config_.policy_config_path, loaded.ok() ? error : loaded.error);
      initialized_.store(false);
      return false;
    }
  }

  auto backend_configs = EffectiveBackendConfigs(config_);
  // No address, no master.  Everything below -- backends, transfer engine, peer
  // service -- is built either way; only routing, registration and the
  // heartbeat are skipped.  That is what lets one binary be a single node or a
  // cluster member depending on config alone.
  if (!config_.master_config.master_address.empty()) {
    master_client_ = std::make_unique<MasterClient>(config_.master_config);
  } else {
    MORI_UMBP_INFO("[PoolClient] no master configured; running single-node");
  }

  try {
    auto engines = platform_->CreateTransferEngine(config_, backend_configs);
    transfer_engine_ = std::move(engines.transfer);
    peer_directory_ = engines.peers;
  } catch (const std::exception& e) {
    MORI_UMBP_ERROR("[PoolClient] transfer platform init failed: {}", e.what());
  }
  if (!transfer_engine_) {
    Shutdown();
    return false;
  }

  // Peer-side backend instances.  The legacy single-medium selector is
  // synthesized into one entry here; topology-aware callers may
  // supply several named instances, including several of the same TierType.
  // The platform supplies storage; PoolPolicy owns placement among instances.
  const uint64_t page_size =
      config_.dram_page_size > 0 ? config_.dram_page_size : 2ULL * 1024 * 1024;

  if (backend_configs.empty()) {
    MORI_UMBP_ERROR("[PoolClient] no backend instances configured");
    Shutdown();
    return false;
  }
  medium_ = backend_configs.front().tier;  // legacy default for paths without a routed tier
  gpu_to_numa_.clear();
  const bool numa_placement =
      std::any_of(backend_configs.begin(), backend_configs.end(), [](const auto& backend) {
        return backend.tier == TierType::DRAM && backend.dram.numa_nodes.size() > 1;
      });
  // Arenas laid out by NUMA node are picked by the caller's GPU's node too.
  const auto placed = [](const auto& arenas) {
    return std::any_of(arenas.begin(), arenas.end(),
                       [](const auto& arena) { return arena.numa_node >= 0; });
  };
  const bool numa_scratch =
      placed(config_.ranged_get_scratch) || placed(config_.ranged_put_scratch);
  if (numa_placement || numa_scratch) {
    gpu_to_numa_ = GpuNumaNodes();
    if (gpu_to_numa_.empty()) {
      MORI_UMBP_WARN(
          "[PoolClient] NUMA placement configured but GPU affinity is unavailable; no steering");
    }
  }
  for (const auto& backend_config : backend_configs) {
    if (backend_config.name.empty() || registry_.Get(backend_config.name) != nullptr) {
      MORI_UMBP_ERROR("[PoolClient] backend instance name '{}' is empty or duplicated",
                      backend_config.name);
      Shutdown();
      return false;
    }
    auto backend = platform_->CreateBackend(backend_config, page_size, config_);
    if (backend == nullptr) {
      MORI_UMBP_ERROR("[PoolClient] backend '{}' has unknown medium {}", backend_config.name,
                      static_cast<int>(backend_config.tier));
      Shutdown();
      return false;
    }

    // Apply the generic operation/byte/latency instrumentation uniformly to
    // every named backend, including multiple instances of the same medium.
    backend = MakeInstrumentedBackend(std::move(backend));

    // With no master, nothing drains the heartbeat outbox.
    if (!master_client_) backend->SetEventPublishing(false);

    // Narrowed to MemoryRegistrar: a backend publishes endpoints, it does not
    // move bytes, and that is a compile-time fact (see MemoryRegistrar).
    if (!backend->Init(static_cast<MemoryRegistrar*>(transfer_engine_.get()))) {
      MORI_UMBP_ERROR("[PoolClient] backend '{}' ({}) Init failed", backend_config.name,
                      TierTypeName(backend_config.tier));
      backend->Shutdown();
      Shutdown();
      return false;
    }
    if (!registry_.Register(backend_config.name, std::move(backend))) {
      Shutdown();
      return false;
    }
  }

  std::shared_ptr<const LogicalTierGraph> tier_graph;
  auto placement_policy = MakeConfiguredPoolPolicy(config_, registry_, &tier_graph);
  if (placement_policy == nullptr) {
    MORI_UMBP_ERROR("[PoolClient] invalid placement policy configuration");
    Shutdown();
    return false;
  }
  default_pool_ =
      std::make_unique<PeerPool>(&registry_, std::move(placement_policy), transfer_engine_.get());
  // With the fabric enabled this node's GPU serves its host-resident tiers to
  // other trays in one hop: owner pull for writes, owner push for reads.
  if (config_.io_engine.mode != UMBPTransferMode::kRdma && peer_directory_ != nullptr &&
      !config_.sim.enabled) {
    default_pool_->EnableFabricDirect(peer_directory_);
  }
  if (!InitReadStage()) {
    Shutdown();
    return false;
  }

  // Pool rules given at start-up; they can be replaced later (SetPoolRules).
  // A file that was asked for and cannot be used stops the start: running
  // with other rules than the operator wrote would be silent misbehaviour.
  if (const char* rules_path = std::getenv("UMBP_POOL_RULES");
      rules_path != nullptr && rules_path[0] != '\0') {
    std::string reason;
    if (!default_pool_->Rules().LoadFile(rules_path, &reason)) {
      MORI_UMBP_ERROR("[PoolClient] UMBP_POOL_RULES={} rejected: {}", rules_path, reason);
      Shutdown();
      return false;
    }
    MORI_UMBP_INFO("[PoolClient] pool rules loaded from {}", rules_path);
  }

  // Local watermark eviction, for every medium unless a master's rounds own
  // DRAM/HBM (eviction_mode kMaster; SSD always evicts locally).  A node that
  // evicts for itself uses its tier's band from a tiered policy.  An SSD whose
  // tier sets no band uses its own pair, which follows its layout.  Paged
  // media outside a policy use the node pair.
  {
    static constexpr const char* kModes[] = {"local", "master_ranked", "master"};
    const std::string mode =
        GetEnvEnum("UMBP_EVICTION_MODE", kModes[static_cast<int>(config_.eviction_mode)],
                   {kModes[0], kModes[1], kModes[2]});
    config_.eviction_mode = mode == "master"          ? PeerEvictionMode::kMaster
                            : mode == "master_ranked" ? PeerEvictionMode::kMasterRanked
                                                      : PeerEvictionMode::kLocal;
  }
  const bool self_evicting = !master_client_ || config_.eviction_mode != PeerEvictionMode::kMaster;
  for (const auto& backend_config : backend_configs) {
    auto* backend = registry_.Get(backend_config.name);
    if (backend == nullptr) continue;
    const bool ssd = backend_config.tier == TierType::SSD;
    if (!ssd && !self_evicting) continue;
    const uint32_t backend_id = registry_.BackendId(backend);
    const auto [ssd_high, ssd_low] = backend_config.ssd.ssd.EffectiveWatermarks();
    double high = ssd ? ssd_high : config_.local_evict_high_watermark;
    double low = ssd ? ssd_low : config_.local_evict_low_watermark;
    if (self_evicting && tier_graph != nullptr) {
      if (const auto index = tier_graph->TierIndexForBackendId(backend_id)) {
        // A tier without a band in the policy leaves an SSD on its own band.
        const auto& node = tier_graph->NodeAt(*index);
        if (!ssd || node.watermarks_set) {
          high = node.high_watermark;
          low = node.low_watermark;
        }
      }
    }
    if (!default_pool_->EnableLocalEviction(backend_id, high, low) && ssd) {
      MORI_UMBP_ERROR("[PoolClient] backend '{}': invalid SSD watermarks high={} low={}",
                      backend_config.name, high, low);
      Shutdown();
      return false;
    }
  }

  const bool tiered_placement = config_.placement_policy == PoolPlacementPolicy::TIERED;
  if (master_client_) {
    master_client_->SetAggregateBackendCapacities(tiered_placement);
    master_client_->SetBackendRegistry(&registry_);
    master_client_->SetPeerPool(default_pool_.get());
  }

  // Declare every host region the gather kernel may dereference: every live
  // backend's buffers and the ranged scratch arenas. These are copied
  // fragment-wise against GPU callers, which is the shape the kernel exists
  // for.  Registration is best-effort and asynchronous for large pools, so
  // until it lands the engine just takes hipMemcpy — no ordering requirement
  // here beyond the buffers existing.
  for (auto* live : registry_.All()) {
    if (live == nullptr) continue;
    for (uint32_t i = 0; i < live->BufferCount(); ++i) {
      const TransferRef ref = live->BufferRef(i);
      // Only host buffers: a device-resident medium is already addressable
      // from a kernel, and hipHostRegister on it would fail.
      if (ref.HasHostPtr() && ref.loc == mori::io::MemoryLocationType::CPU) {
        platform_->AddHostGatherRegion(ref.host_ptr, ref.size);
      }
    }
  }
  for (const auto* arenas : {&config_.ranged_get_scratch, &config_.ranged_put_scratch}) {
    for (const auto& arena : *arenas) {
      if (arena.buffer != nullptr && arena.size > 0) {
        platform_->AddHostGatherRegion(arena.buffer, arena.size);
      }
    }
  }

  // Registration above covers the whole buffer; the shards below are slices of
  // it, so cutting them needs no further registration.
  const auto make_arenas = [](const std::vector<PoolClientConfig::RangedScratchArena>& configured,
                              const char* direction,
                              std::vector<std::unique_ptr<ScratchArena>>* out) {
    out->clear();
    for (const auto& c : configured) {
      if (c.buffer == nullptr || c.size == 0) continue;
      auto arena = std::make_unique<ScratchArena>();
      arena->Reset(c.buffer, c.size, c.shards > 0 ? c.shards : RangedScratchShards(), c.numa_node);
      MORI_UMBP_INFO("[PoolClient] ranged {} scratch{}: {}B in {}B shards", direction,
                     c.numa_node >= 0 ? " on NUMA node " + std::to_string(c.numa_node) : "", c.size,
                     arena->ShardBytes());
      out->push_back(std::move(arena));
    }
  };
  make_arenas(config_.ranged_get_scratch, "get", &ranged_get_scratch_);
  make_arenas(config_.ranged_put_scratch, "put", &ranged_put_scratch_);
  // Deployment scripts still check the legacy ranged_locality_prefetch and
  // ranged_whole_object_cache log fields.
  const CacheRemoteRangeFetches mode = CacheRemoteRangeFetchesMode();
  // Only ranged reads use single-flight, and under none they leave nothing for
  // a waiter to read, so there the switch does nothing.
  const bool single_flight_unused =
      config_.remote_single_flight && mode == CacheRemoteRangeFetches::kNone;
  MORI_UMBP_INFO(
      "[PoolClient] routing: local_first={} cache_remote_fetches={} ranged_locality_prefetch={} "
      "ranged_whole_object_cache={} cache_remote_range_fetches={} remote_single_flight={} {}",
      config_.local_first, config_.cache_remote_fetches,
      mode == CacheRemoteRangeFetches::kWholeAndPartial, mode != CacheRemoteRangeFetches::kNone,
      CacheRemoteRangeFetchesName(mode), config_.remote_single_flight,
      single_flight_unused
          ? std::string("(no effect under cache_remote_range_fetches=none)")
          : "(wait " + std::to_string(config_.remote_single_flight_wait_ms) + " ms)");
  if (!config_.ranged_locality_prefetch &&
      config_.cache_remote_range_fetches == CacheRemoteRangeFetches::kWholeAndPartial) {
    MORI_UMBP_WARN(
        "[PoolClient] ranged_locality_prefetch=false is deprecated; it lowers "
        "cache_remote_range_fetches from whole_and_partial to whole_only. Set "
        "cache_remote_range_fetches (UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES) instead.");
  }

  // Pick this node's metrics destination once, here, so that no emission site
  // below ever has to ask whether there is a master.  With a master the
  // MasterClient IS the sink; without one the owner of this client may have
  // supplied a local Prometheus sink (the standalone server does).  Deliberately
  // not both: the same series arriving at a master AND at a locally scraped
  // endpoint would be double-counted by any Prometheus that scrapes the pair.
  if (master_client_) {
    metric_sink_ = master_client_.get();
  } else {
    metric_sink_ = config_.metric_sink;
  }
  SeedEventCounters();

  if (master_client_) {
    master_client_->AddMetricsProvider([this] { PublishComponentMetrics(); });
  } else if (metric_sink_ != nullptr) {
    StartLocalMetricsReporting();
  }

  // Runs in EVERY deployment, master or not, sink or not: it is the readout
  // for the case where no metrics destination exists at all.
  StartActivitySummary();

  std::vector<uint8_t> engine_desc_bytes;
  if (peer_directory_ != nullptr) engine_desc_bytes = peer_directory_->PackedLocalEngineDesc();

  if (config_.peer_service_port > 0 || config_.auto_peer_service_port) {
    peer_service_ =
        std::make_unique<PeerServiceServer>(*default_pool_, engine_desc_bytes, metric_sink_);
    if (!peer_service_->Start(config_.peer_service_port)) {
      MORI_UMBP_ERROR("[PoolClient] PeerService failed to start on port {}",
                      config_.peer_service_port);
      peer_service_.reset();
      Shutdown();
      return false;
    }
    config_.peer_service_port = peer_service_->BoundPort();
  }

  std::string peer_address;
  if (peer_service_ != nullptr) {
    std::string host = config_.master_config.node_address;
    peer_address = host + ":" + std::to_string(config_.peer_service_port);
  }

  // Register conservatively with one instance per tier. Once the Master
  // confirms max_allocatable_bytes support, weighted heartbeats advertise the
  // full aggregate without making rolling upgrades over-admit large values.
  std::map<TierType, TierCapacity> tier_caps;
  for (auto* backend : registry_.All()) {
    if (registry_.Get(backend->Tier()) != backend) continue;
    auto cap = backend->Capacity();
    if (cap.total_bytes == 0) continue;
    tier_caps[backend->Tier()] = cap;
  }
  if (master_client_) {
    const auto logical_caps = default_pool_ == nullptr
                                  ? std::map<std::string, LogicalTierCapacity>{}
                                  : default_pool_->LogicalTierCapacities();
    // A self-evicting node asks the master to leave it out of its rounds.
    master_client_->RequestPeerDrivenEviction(self_evicting);
    // Unless it evicts by its own LRU, its victims follow the master's
    // recency, which must then hear about the reads served here.
    master_client_->EnableLocalReadReports(config_.eviction_mode != PeerEvictionMode::kLocal);
    auto status =
        master_client_->RegisterSelf(tier_caps, peer_address, engine_desc_bytes, logical_caps);
    if (!status.ok()) {
      MORI_UMBP_ERROR("[PoolClient] RegisterSelf failed: {}", status.error_message());
      Shutdown();
      return false;
    }
    if (self_evicting && !master_client_->PeerDrivenEviction()) {
      MORI_UMBP_WARN(
          "[PoolClient] master predates peer-driven eviction: it may also evict this node in its "
          "rounds, and master_ranked falls back to local LRU");
    } else if (config_.eviction_mode == PeerEvictionMode::kMasterRanked &&
               default_pool_ != nullptr) {
      default_pool_->SetEvictionCandidateSource(
          [client = master_client_.get()](TierType tier, const std::string& logical_tier,
                                          uint64_t bytes) {
            return client->GetEvictionCandidates(tier, logical_tier, bytes, /*max_keys=*/0);
          });
    }
    static constexpr const char* kModeNames[] = {"local", "master_ranked", "master"};
    MORI_UMBP_INFO("[PoolClient] eviction mode: {}",
                   kModeNames[static_cast<int>(config_.eviction_mode)]);
    if (config_.master_config.auto_heartbeat) master_client_->StartHeartbeat();
    if (tiered_placement && !master_client_->SupportsMaxAllocatableCapacity()) {
      MORI_UMBP_WARN(
          "[PoolClient] Master lacks max_allocatable_bytes support; tiered placement remains "
          "enabled but capacity advertisement is limited to the first instance per tier");
    }
  }

  // Start the async re-cache worker only when something can feed it and this
  // node has an exportable local medium to install into.  Three independent
  // producers share it: cache_remote_fetches (whole-object BatchGet),
  // cache_remote_range_fetches = whole_and_partial (partial remote ranged reads) and
  // BatchPrefetch.
  if ((config_.cache_remote_fetches ||
       CacheRemoteRangeFetchesMode() == CacheRemoteRangeFetches::kWholeAndPartial ||
       config_.prefetch_budget_bytes > 0) &&
      registry_.Get(medium_) != nullptr) {
    {
      std::lock_guard<std::mutex> lk(recache_mutex_);
      recache_stop_ = false;
    }
    recache_worker_ = std::thread([this] { ReCacheWorkerLoop(); });
  }

  if (!config_.workload_trace_path.empty()) {
    try {
      benchmark::WorkloadTraceRecorderOptions options;
      options.path = config_.workload_trace_path;
      options.client_id = config_.workload_trace_client_id;
      options.seed = config_.workload_trace_seed;
      options.node_id = config_.master_config.node_id;
      options.backend_policy = config_.policy_config_path;
      workload_recorder_ = std::make_unique<benchmark::WorkloadTraceRecorder>(std::move(options));
    } catch (const std::exception& exception) {
      MORI_UMBP_ERROR("[PoolClient] failed to open workload trace '{}': {}",
                      config_.workload_trace_path, exception.what());
      Shutdown();
      return false;
    }
  }

  MORI_UMBP_INFO("[PoolClient] Initialized node_id='{}'", config_.master_config.node_id);
  return true;
}

void PoolClient::Shutdown() {
  if (!initialized_) return;
  initialized_ = false;

  if (kv_indexer_) {
    for (auto* backend : registry_.All()) backend->SetChangeHook({});
    kv_indexer_->Stop();
    kv_indexer_.reset();
  }

  // Stop the async re-cache worker first: it calls ExecuteLocalPut (which uses
  // the registry + master_client_), so it must be joined before those are torn
  // down below.
  {
    std::lock_guard<std::mutex> lk(recache_mutex_);
    recache_stop_ = true;
    recache_queue_.clear();
    prefetch_inflight_.clear();
  }
  recache_cv_.notify_all();
  if (recache_worker_.joinable()) recache_worker_.join();
  if (workload_recorder_ != nullptr) {
    try {
      workload_recorder_->Close();
    } catch (const std::exception& exception) {
      MORI_UMBP_ERROR("[PoolClient] workload trace is incomplete: {}", exception.what());
    }
    workload_recorder_.reset();
  }

  if (master_client_) {
    master_client_->StopHeartbeat();
    // Idempotent with ~MasterClient.
    master_client_->StopMetricsReporting();
    auto status = master_client_->UnregisterSelf();
    if (!status.ok()) {
      MORI_UMBP_WARN("[PoolClient] UnregisterSelf failed: {}", status.error_message());
    }
    if (default_pool_) default_pool_->SetEvictionCandidateSource(nullptr);
  }
  // The masterless counterpart, joined at the same point in teardown and for
  // the same reason: its final tick samples the backends and transfer engine,
  // which the code below is about to destroy.
  StopLocalMetricsReporting();
  // Joined here for the same reason and at the same point: its final render
  // samples the backends and the pool, which the code below destroys.
  StopActivitySummary();

  {
    std::lock_guard<std::mutex> lock(peers_mutex_);
    peers_.clear();
  }

  peer_service_.reset();

  // hipHostUnregister the gather regions before their backing memory goes
  // away: the medium's buffers die with the registry below, and the scratch
  // arena is caller-owned and freed after Shutdown returns.
  platform_->ClearHostGatherRegions();

  // Every backend deregisters its memory through transfer_engine_ inside its
  // own destructor — this MUST run before transfer_engine_ is torn down below.
  // MasterClient borrows the registry, so unbind it first.
  if (master_client_) {
    master_client_->SetPeerPool(nullptr);
    master_client_->SetBackendRegistry(nullptr);
  }
  default_pool_.reset();
  registry_ = BackendRegistry{};
  ShutdownReadStage();

  if (transfer_engine_) {
    std::unique_lock<std::shared_mutex> lock(registered_mem_mutex_);
    for (auto& reg : registered_regions_) transfer_engine_->Deregister(reg.ref);
    registered_regions_.clear();
  }
  peer_directory_ = nullptr;
  transfer_engine_.reset();

  // Drop the borrowed sink before the MasterClient it may point at is destroyed.
  metric_sink_ = nullptr;
  master_client_.reset();
}

void PoolClient::ConfigureKvIndexer(const KvIndexerConfig& config) {
  if (!initialized_) throw std::logic_error("pool must be initialized before configuring Indexer");
  if (kv_indexer_) {
    if (kv_indexer_->MatchesPool(config)) return;
    throw std::logic_error("owner already has a different Indexer configuration");
  }
  if (registry_.Get(TierType::DRAM) == nullptr)
    throw std::invalid_argument("KV Indexer reporting requires a local DRAM backend");
  kv_indexer_ = std::make_shared<KvIndexerReporter>(
      config,
      [this](const std::string& key) {
        for (const auto* backend : registry_.All())
          if (backend->Tier() == TierType::DRAM && backend->Contains(key)) return true;
        return false;
      },
      [this](const std::string& key) {
        for (const auto* backend : registry_.All())
          if (backend->Contains(key)) return true;
        return false;
      });
  std::weak_ptr<KvIndexerReporter> weak = kv_indexer_;
  for (auto* backend : registry_.All()) {
    backend->SetChangeHook([weak](const auto& keys) {
      if (auto reporter = weak.lock()) reporter->Notify(keys);
    });
  }
  kv_indexer_->Notify();
}

KvMetadataPin PoolClient::RegisterKvBlock(const KvBlockMetadata& block) {
  if (!kv_indexer_) throw std::logic_error("configure KV Indexer before registering metadata");
  return kv_indexer_->Register(block);
}

bool PoolClient::FlushKvIndexer() { return !kv_indexer_ || kv_indexer_->Sync(); }

bool PoolClient::Clear() {
  // Vacuously done: nothing has been initialized so there is no state to
  // clear and no master to notify.  Treat as success so callers in
  // shutdown / teardown paths do not surface a spurious error.
  if (!initialized_.load()) return true;
  // Clear physical state and the default Pool's logical placement index before
  // the full-sync empty snapshot goes out.
  if (default_pool_ != nullptr) default_pool_->ClearLocal();

  bool ok = true;
  if (master_client_) {
    ok = master_client_->ClearFullSync();
    if (!ok) MORI_UMBP_WARN("[PoolClient] Clear full-sync heartbeat failed");
  } else {
    // No master holds stale placements, so local clear needs no remote ack.
    for (auto* backend : registry_.All()) backend->ClearFullSyncAcked();
  }
  return ok;
}

bool PoolClient::IsInitialized() const { return initialized_; }
MasterClient& PoolClient::Master() { return *master_client_; }

void PoolClient::RouteAllPutsLocally(size_t count,
                                     std::vector<std::optional<RoutePutResult>>* routes) const {
  RoutePutResult local;
  local.node_id = config_.master_config.node_id;
  local.tier = medium_;
  routes->assign(count, local);
}

void PoolClient::CountMetric(std::string name, std::string help, MetricSink::Labels labels,
                             double delta) {
  if (metric_sink_ == nullptr) return;
  metric_sink_->AddCounter(std::move(name), std::move(help), std::move(labels), delta);
}
BackendRegistry& PoolClient::Backends() { return registry_; }
std::map<std::string, uint64_t> PoolClient::TierReadHits() const {
  return default_pool_ == nullptr ? std::map<std::string, uint64_t>{}
                                  : default_pool_->TierReadHits();
}

std::string PoolClient::LogicalTierForBackend(uint32_t backend_id) const {
  return default_pool_ == nullptr ? std::string{}
                                  : default_pool_->LogicalTierForBackend(backend_id);
}

TierTransitionMetrics PoolClient::TransitionMetrics() const {
  return default_pool_ == nullptr ? TierTransitionMetrics{} : default_pool_->TransitionMetrics();
}

LocalEvictionMetrics PoolClient::LocalEvictionStats() const {
  return default_pool_ == nullptr ? LocalEvictionMetrics{} : default_pool_->LocalEvictionStats();
}

// ---------------------------------------------------------------------------
//  Memory registration
// ---------------------------------------------------------------------------

bool PoolClient::RegisterMemory(void* ptr, size_t size, mori::io::MemoryLocationType loc,
                                int device, MemoryRegistration mode,
                                const mori::io::MemoryDesc* fabric) {
  if (!transfer_engine_ && mode == MemoryRegistration::kPinned) {
    MORI_UMBP_ERROR("[PoolClient] RegisterMemory: transfer engine not available");
    return false;
  }
  if (ptr == nullptr || size == 0) {
    MORI_UMBP_ERROR("[PoolClient] RegisterMemory: invalid args ptr={}, size={}", ptr, size);
    return false;
  }
  std::unique_lock<std::shared_mutex> lock(registered_mem_mutex_);
  const auto at = std::lower_bound(
      registered_regions_.begin(), registered_regions_.end(), ptr,
      [](const RegisteredRegion& r, const void* p) { return std::less<const void*>{}(r.base, p); });
  if (at != registered_regions_.end() && at->base == ptr) {
    const RegisteredRegion& reg = *at;
    // Re-registering the same base with a larger size is not idempotent: the
    // existing registration covers fewer bytes, so FindRegisteredMemory would
    // start rejecting the tail and silently fall back to unregistered bytes.
    if (size > reg.size) {
      MORI_UMBP_ERROR(
          "[PoolClient] RegisterMemory: ptr={} already registered with smaller size {}<{}", ptr,
          reg.size, size);
      return false;
    }
    if (fabric && (reg.ref.mem.fabricHandle != fabric->fabricHandle ||
                   reg.ref.mem.fabricOffset != fabric->fabricOffset)) {
      MORI_UMBP_ERROR("[PoolClient] RegisterMemory: FABRIC token or offset mismatch for ptr={}",
                      ptr);
      return false;
    }
    return true;
  }

  if (mode == MemoryRegistration::kLocalCopyOnly) {
    // Nothing to pin and nothing that can throw: the ref carries exactly what
    // local engine selection reads off it, and every engine's Deregister
    // no-ops on a ref without a descriptor.
    TransferRef ref = TransferRef::HostBytes(ptr, size, loc, device);
    registered_regions_.insert(at, RegisteredRegion{ptr, size, std::move(ref)});
    return true;
  }

  // The engine may throw (mori-io pinning can fail on a region the NIC cannot
  // map).  A throw here would propagate out through the pybind boundary; the
  // documented contract is a bool.
  try {
    TransferRef ref = fabric ? transfer_engine_->RegisterFabricMemory(ptr, size, device, *fabric)
                             : transfer_engine_->RegisterMemory(ptr, size, loc, device);
    // Validate what came back rather than trusting it. A ref whose location or
    // device disagrees with what the caller allocated would send every later
    // transfer to the wrong engine, and one that covers fewer bytes than asked
    // would be used for the full range.
    if (!ref.Valid() || ref.host_ptr != ptr || ref.size < size || ref.loc != loc ||
        (loc == mori::io::MemoryLocationType::GPU && device >= 0 && ref.device != device)) {
      MORI_UMBP_ERROR(
          "[PoolClient] RegisterMemory: engine returned an inconsistent ref for ptr={}, size={}, "
          "loc={}, device={}",
          ptr, size, static_cast<uint32_t>(loc), device);
      transfer_engine_->Deregister(ref);
      return false;
    }
    // A host buffer is a fabric endpoint only through the address a GPU sees
    // it at. The scratch arenas were declared at Init; declaring one twice
    // would register the same pages twice.
    bool host_gather = false;
    if (loc == mori::io::MemoryLocationType::CPU && FabricHostEndpoints()) {
      bool declared = false;
      for (const auto* arenas : {&config_.ranged_get_scratch, &config_.ranged_put_scratch})
        for (const auto& arena : *arenas) declared = declared || arena.buffer == ptr;
      if (!declared) {
        platform_->AddHostGatherRegion(ptr, size);
        host_gather = true;
      }
    }
    // Inserted in place rather than appended: lookups binary-search this.
    registered_regions_.insert(at, RegisteredRegion{ptr, size, std::move(ref), host_gather});
  } catch (const std::exception& error) {
    MORI_UMBP_ERROR("[PoolClient] RegisterMemory failed for ptr={}, size={}: {}", ptr, size,
                    error.what());
    return false;
  } catch (...) {
    MORI_UMBP_ERROR("[PoolClient] RegisterMemory failed for ptr={}, size={}: unknown error", ptr,
                    size);
    return false;
  }
  return true;
}

void PoolClient::DeregisterMemory(void* ptr) {
  if (ptr == nullptr) return;
  std::unique_lock<std::shared_mutex> lock(registered_mem_mutex_);
  auto it = std::lower_bound(
      registered_regions_.begin(), registered_regions_.end(), ptr,
      [](const RegisteredRegion& r, const void* p) { return std::less<const void*>{}(r.base, p); });
  if (it != registered_regions_.end() && it->base == ptr) {
    if (it->host_gather) platform_->RemoveHostGatherRegion(it->base, it->size);
    if (transfer_engine_) transfer_engine_->Deregister(it->ref);
    registered_regions_.erase(it);
  }
}

bool PoolClient::FabricHostEndpoints() const {
  // The simulator models host memory by cost, not by GPU address.
  return config_.io_engine.mode != UMBPTransferMode::kRdma &&
         config_.io_engine.fabric_host_endpoints && !config_.sim.enabled;
}

bool PoolClient::FabricStrict() const {
  return config_.io_engine.mode == UMBPTransferMode::kFabricStrict && !config_.sim.enabled;
}

bool PoolClient::RangeGoesDirect(const void* ptr, size_t size) const {
  if (ptr == nullptr || size == 0) return false;
  std::shared_lock<std::shared_mutex> lock(registered_mem_mutex_);
  const RegisteredRegion* region = FindRegisteredRegionLocked(ptr, size);
  if (region == nullptr) return false;
  // A GPU range needs its own descriptor. A host range rides the address a
  // local GPU sees it at, which exists only once its pages are registered
  // with that GPU -- a large buffer gets there piece by piece.
  if (region->ref.loc == mori::io::MemoryLocationType::GPU) return region->ref.HasMemoryDesc();
  return region->ref.loc == mori::io::MemoryLocationType::CPU && FabricHostEndpoints() &&
         platform_->HostFabricAddressable(ptr, size);
}

bool PoolClient::RangeIsExportable(const void* ptr, size_t size) const {
  if (ptr == nullptr || size == 0) return false;
  std::shared_lock<std::shared_mutex> lock(registered_mem_mutex_);
  const RegisteredRegion* region = FindRegisteredRegionLocked(ptr, size);
  return region != nullptr && Exportable(*region);
}

bool PoolClient::Exportable(const RegisteredRegion& region) {
  const auto& handle = region.ref.mem.fabricHandle;
  return region.ref.loc == mori::io::MemoryLocationType::GPU && region.ref.HasMemoryDesc() &&
         !std::all_of(handle.begin(), handle.end(), [](char byte) { return byte == 0; });
}

// The ranges of a block lie in a handful of registrations and mostly follow
// each other in one. A range in the registration of the range before it takes
// no lookup, and to a peer that shares descriptors between ranges it goes
// without one: the descriptor is far larger than the range. Registrations are
// held in place while this lives.
class PoolClient::DirectRangeWriter {
 public:
  DirectRangeWriter(const PoolClient& client, bool share_desc)
      : client_(client), share_desc_(share_desc), lock_(client.registered_mem_mutex_) {}

  // Fills `out` with the range at `ptr`. False when the memory is not
  // registered, or not HBM a peer can reach; `out` then names no memory.
  bool Write(const void* ptr, size_t size, size_t object_offset, ::umbp::FabricDirectRange* out) {
    out->set_object_offset(object_offset);
    out->set_length(size);
    const bool empty = ptr == nullptr || size == 0;
    const bool same = !empty && region_ != nullptr && Holds(*region_, ptr, size);
    if (!same) {
      region_ = empty ? nullptr : client_.FindRegisteredRegionLocked(ptr, size);
      if (region_ != nullptr && !Exportable(*region_)) region_ = nullptr;
    }
    if (!same || !share_desc_) {
      const std::string& packed = Packed(region_);
      out->set_desc(packed.data(), packed.size());
    }
    if (region_ == nullptr) return false;
    out->set_offset(reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(region_->base));
    return true;
  }

 private:
  static bool Holds(const RegisteredRegion& region, const void* ptr, size_t size) {
    const auto at = reinterpret_cast<uintptr_t>(ptr);
    const auto base = reinterpret_cast<uintptr_t>(region.base);
    return at >= base && size <= region.size && at - base <= region.size - size;
  }
  // The descriptor of a registration, or of no memory at all for null.
  const std::string& Packed(const RegisteredRegion* region) {
    auto& packed = packed_[region];
    if (packed.empty()) {
      msgpack::sbuffer buffer;
      msgpack::pack(buffer, region == nullptr ? mori::io::MemoryDesc{} : region->ref.mem);
      packed.assign(buffer.data(), buffer.size());
    }
    return packed;
  }

  const PoolClient& client_;
  const bool share_desc_;
  std::shared_lock<std::shared_mutex> lock_;
  const RegisteredRegion* region_ = nullptr;  // the last range's
  std::unordered_map<const RegisteredRegion*, std::string> packed_;
};

bool PoolClient::SourceIsExportable(const BatchPutItem& item) const {
  if (item.ranges == nullptr) return RangeIsExportable(item.src, item.size);
  return !item.ranges->empty() &&
         std::all_of(item.ranges->begin(), item.ranges->end(), [this](const auto& range) {
           return RangeIsExportable(range.user, range.size);
         });
}

const PoolClient::RegisteredRegion* PoolClient::FindRegisteredRegionLocked(const void* ptr,
                                                                           size_t size) const {
  // Regions never overlap, so the only candidate is the last one whose base is
  // <= ptr.  upper_bound then step back finds it in O(log n).
  auto at = std::upper_bound(
      registered_regions_.begin(), registered_regions_.end(), ptr,
      [](const void* p, const RegisteredRegion& r) { return std::less<const void*>{}(p, r.base); });
  if (at == registered_regions_.begin()) return nullptr;
  --at;
  const auto addr = reinterpret_cast<uintptr_t>(ptr);
  const auto base = reinterpret_cast<uintptr_t>(at->base);
  if (size > at->size || (addr - base) > at->size - size) return nullptr;
  return &*at;
}

std::optional<std::pair<TransferRef, size_t>> PoolClient::FindRegisteredMemory(const void* ptr,
                                                                               size_t size) const {
  std::shared_lock<std::shared_mutex> lock(registered_mem_mutex_);
  const RegisteredRegion* reg = FindRegisteredRegionLocked(ptr, size);
  if (reg == nullptr) return std::nullopt;
  const auto offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(reg->base);
  return std::pair{reg->ref, static_cast<size_t>(offset)};
}

std::pair<TransferRef, uint64_t> PoolClient::UserBufferRef(void* ptr, size_t size) const {
  auto reg = FindRegisteredMemory(ptr, size);
  if (reg.has_value()) return {reg->first, reg->second};
  return {ClassifiedUserBytes(ptr, size), 0};
}

TransferRef PoolClient::LocalUserBytes(void* ptr, size_t size) const {
  const auto registered = FindRegisteredMemory(ptr, size);
  return platform_->LocalUserBytes(ptr, size, registered ? registered->first : TransferRef{});
}

int PoolClient::SourceNumaHint(const void* src, size_t size) const {
  const int gpu_node = PreferredNumaNodeFor(const_cast<void*>(src), size);
  if (gpu_node >= 0) return gpu_node;
  const auto reg = FindRegisteredMemory(src, size);
  if (reg && reg->first.loc == mori::io::MemoryLocationType::CPU) return reg->first.mem.numaNode;
  return -1;
}

PoolClient::ScratchArena* PoolClient::RangedArenaFor(bool get, const void* caller_buffer) {
  const auto& arenas = get ? ranged_get_scratch_ : ranged_put_scratch_;
  if (arenas.empty()) return nullptr;
  if (arenas.size() > 1 && caller_buffer != nullptr) {
    const int node = SourceNumaHint(caller_buffer, 1);
    for (const auto& arena : arenas) {
      if (arena->NumaNode() == node) return arena.get();
    }
  }
  return arenas.front().get();
}

// The GPU a registered device buffer lives on, or -1.
int PoolClient::SourceDeviceFor(const void* ptr, size_t size) const {
  if (ptr == nullptr || size == 0) return -1;
  std::shared_lock<std::shared_mutex> lock(registered_mem_mutex_);
  const RegisteredRegion* region = FindRegisteredRegionLocked(ptr, size);
  return region != nullptr && region->ref.loc == mori::io::MemoryLocationType::GPU
             ? region->ref.device
             : -1;
}

int PoolClient::PreferredNumaNodeFor(void* ptr, size_t size) const {
  if (gpu_to_numa_.empty()) return -1;
  const auto ref = UserBufferRef(ptr, size).first;
  if (ref.loc != mori::io::MemoryLocationType::GPU || ref.device < 0) return -1;
  const auto it = gpu_to_numa_.find(ref.device);
  return it == gpu_to_numa_.end() ? -1 : it->second;
}

// ---------------------------------------------------------------------------
//  Self-target paths
// ---------------------------------------------------------------------------

bool PoolClient::BuildLocalPageTransfers(MediumBackend* backend,
                                         const std::vector<PageLocation>& pages, uint64_t page_size,
                                         void* user, size_t size, bool to_backend,
                                         std::vector<TransferItem>* items) {
  if (pages.empty() || page_size == 0) return false;
  // Classified, not assumed host: this is the self-target path, where a device
  // user buffer paired with a host DRAM page must reach HbmCopyEngine rather
  // than LocalCopyEngine.  One classification per batch, not per page.
  // Keep a per-key view so whole-object copy parallelism stays unchanged.
  const auto user_ref = LocalUserBytes(user, size);
  items->reserve(pages.size());
  for (size_t i = 0; i < pages.size(); ++i) {
    TransferRef buf = backend->BufferRef(pages[i].buffer_index);
    if (!buf.HasHostPtr()) {
      MORI_UMBP_WARN("[PoolClient] local transfer: tier={} publishes no endpoint for buffer {}",
                     static_cast<int>(backend->Tier()), pages[i].buffer_index);
      return false;
    }
    TransferItem item;
    item.size = LogicalPageBytes(i, pages.size(), page_size, size);
    item.tag = i;
    if (to_backend) {
      item.src = user_ref;
      item.src_offset = i * page_size;
      item.dst = std::move(buf);
      item.dst_offset = PageOffset(pages[i], page_size);
    } else {
      item.src = std::move(buf);
      item.src_offset = PageOffset(pages[i], page_size);
      item.dst = user_ref;
      item.dst_offset = i * page_size;
    }
    items->push_back(std::move(item));
  }
  return true;
}

PoolClient::PutAttemptOutcome PoolClient::ExecuteLocalPut(const std::string& key, const void* src,
                                                          size_t size, TierType tier,
                                                          const std::string& logical_tier) {
  if (default_pool_ == nullptr || registry_.Empty()) {
    MORI_UMBP_ERROR("[PoolClient] Local Put requested but no default pool is initialized");
    return PutAttemptOutcome::kFatal;
  }
  PoolPlacementRequest request;
  request.key = key;
  request.size = size;
  request.tier = tier;
  request.logical_tier = logical_tier;
  request.preferred_numa_node = PreferredNumaNodeFor(const_cast<void*>(src), size);
  request.preferred_device = SourceDeviceFor(src, size);
  // No class: this stores a copy of a key that another node holds (a re-cache),
  // and a read does not bring the key's class with it.  So no pool rule can
  // decline it, and the copy is kept and counted as a key without a class.
  auto pool_alloc = default_pool_->BatchAllocate({request}).front();
  if (pool_alloc.in_flight) return PutAttemptOutcome::kSuccessAlreadyExists;
  auto* backend = registry_.Get(pool_alloc.backend_id);
  // A medium that publishes no buffer endpoints cannot be reached in-process at
  // all; route the key elsewhere rather than allocating a slot we cannot fill.
  if (backend == nullptr || backend->BufferCount() == 0) {
    if (pool_alloc.allocation.outcome == AllocateOutcome::kSuccessAllocated) {
      default_pool_->BatchAbort(
          {PoolSlotRef{pool_alloc.backend_id, pool_alloc.allocation.slot_id}});
    }
    MORI_UMBP_WARN("[PoolClient] Local Put: tier={} has no in-process-addressable backend",
                   static_cast<int>(tier));
    return PutAttemptOutcome::kRetry;
  }
  auto& alloc_res = pool_alloc.allocation;
  switch (alloc_res.outcome) {
    case AllocateOutcome::kSuccessAlreadyExists:
      return PutAttemptOutcome::kSuccessAlreadyExists;
    case AllocateOutcome::kFailed:
    case AllocateOutcome::kFailedNoSpace:
      // Backend already logged the specific reason.
      return PutAttemptOutcome::kRetry;
    case AllocateOutcome::kSuccessAllocated:
      break;
  }
  std::vector<TransferItem> items;
  if (!BuildLocalPageTransfers(backend, alloc_res.pages, alloc_res.page_size,
                               const_cast<void*>(src), size, /*to_backend=*/true, &items) ||
      !transfer_engine_->Transfer(items, /*failed_tags=*/nullptr)) {
    default_pool_->BatchAbort({PoolSlotRef{pool_alloc.backend_id, alloc_res.slot_id}});
    return PutAttemptOutcome::kFatal;
  }
  PoolCommitRequest commit;
  commit.slot = PoolSlotRef{pool_alloc.backend_id, alloc_res.slot_id};
  commit.key = key;
  if (!default_pool_->BatchCommit({commit}).front().commit.success) {
    default_pool_->BatchAbort({commit.slot});
    return PutAttemptOutcome::kFatal;
  }
  CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_PUT_BYTES_TOTAL,
              MORI_UMBP_METRIC_CLIENT_OUTBOUND_PUT_BYTES_TOTAL_HELP, {{"traffic", "local"}},
              static_cast<double>(size));
  CountMetric(MORI_UMBP_METRIC_CLIENT_INBOUND_PUT_BYTES_TOTAL,
              MORI_UMBP_METRIC_CLIENT_INBOUND_PUT_BYTES_TOTAL_HELP, {{"traffic", "local"}},
              static_cast<double>(size));
  return PutAttemptOutcome::kSuccess;
}

void PoolClient::ResolveLocalBatch(const std::vector<std::string>& keys,
                                   const std::vector<size_t>& candidates,
                                   std::vector<MediumBackend*>* holders,
                                   std::vector<ResolvedEntry>* resolutions,
                                   const std::function<bool(size_t)>& dst_is_device,
                                   std::vector<size_t>* busy,
                                   const std::vector<ObjectExtent>* extents) {
  holders->assign(keys.size(), nullptr);
  if (resolutions != nullptr) resolutions->assign(keys.size(), ResolvedEntry{});
  if (candidates.empty() || default_pool_ == nullptr || registry_.Empty()) return;

  // A whole batch -- every key a candidate, in order -- is what a restore asks
  // for, and there `keys` already IS the query.  Naming it directly saves
  // copying the entire key set, which for a layer-wise reader is a thousand-odd
  // ~128-byte strings rebuilt once per layer group for a query it just made.
  // A partial batch still has to be gathered.
  std::vector<std::string> gathered;
  const std::vector<std::string>* batch = &keys;
  std::vector<ObjectExtent> gathered_extents;
  const std::vector<ObjectExtent>* batch_extents = extents;
  if (candidates.size() != keys.size()) {
    gathered.reserve(candidates.size());
    for (size_t i : candidates) gathered.push_back(keys[i]);
    batch = &gathered;
    if (extents != nullptr) {
      gathered_extents.reserve(candidates.size());
      for (size_t i : candidates) gathered_extents.push_back((*extents)[i]);
      batch_extents = &gathered_extents;
    }
  }

  // Both readers fed from here — ServeLocalGets and BatchGetRanges — can
  // consume a file ref, and this resolve never leaves the process, so ask for
  // one whenever the caller can say where the bytes land.
  const bool want_file_refs = static_cast<bool>(dst_is_device);
  // Cache the destination check for both class accounting and the restage pass.
  std::vector<int8_t> to_device;
  const std::function<bool(size_t)> reads_file_ref = [&](size_t j) {
    if (to_device.empty()) to_device.assign(candidates.size(), -1);
    if (to_device[j] < 0) to_device[j] = dst_is_device(candidates[j]) ? 1 : 0;
    return to_device[j] == 1;
  };
  auto found = ResolveLocalBatchWithBusyRetry(default_pool_.get(), *batch,
                                              /*include_descs=*/false,
                                              /*allow_file_refs=*/want_file_refs, batch_extents,
                                              want_file_refs ? &reads_file_ref : nullptr);

  // A file ref is unreadable into HOST memory, and the medium cannot know the
  // destination at resolve time.  Re-resolve those keys with file refs off so
  // they come back on staged pages -- correct, just not zero-copy.
  //
  // Deliberately a second pass rather than classifying every destination up
  // front: with GDS off nothing publishes a file ref, this loop finds nothing,
  // and the ordinary local read pays no extra HIP call at all.
  if (want_file_refs) {
    std::vector<std::string> restage;
    std::vector<ObjectExtent> restage_extents;
    std::vector<size_t> restage_at;
    for (size_t j = 0; j < candidates.size() && j < found.size(); ++j) {
      if (!found[j].resolved.file_ref.IsFile()) continue;
      if (reads_file_ref(j)) continue;
      restage.push_back((*batch)[j]);
      if (batch_extents != nullptr) restage_extents.push_back((*batch_extents)[j]);
      restage_at.push_back(j);
    }
    if (!restage.empty()) {
      auto staged = ResolveLocalBatchWithBusyRetry(
          default_pool_.get(), restage,
          /*include_descs=*/false,
          /*allow_file_refs=*/false, batch_extents != nullptr ? &restage_extents : nullptr);
      for (size_t k = 0; k < restage_at.size() && k < staged.size(); ++k) {
        found[restage_at[k]] = std::move(staged[k]);
      }
    }
  }
  const bool report = master_client_ != nullptr && master_client_->ReportsLocalReads();
  std::vector<std::string> read_keys;
  std::vector<size_t> left;
  size_t served = 0;
  for (size_t j = 0; j < candidates.size() && j < found.size(); ++j) {
    if (!found[j].resolved.found) {
      if (EffectiveResolveOutcome(found[j].resolved) == ResolveOutcome::kBusy) {
        left.push_back(candidates[j]);
      }
      continue;
    }
    auto* backend = registry_.Get(found[j].backend_id);
    if (backend == nullptr) continue;
    ++served;
    (*holders)[candidates[j]] = backend;
    if (report) read_keys.push_back((*batch)[j]);
    if (resolutions != nullptr) {
      (*resolutions)[candidates[j]] = std::move(found[j].resolved);
    }
  }
  if (report) master_client_->NoteLocalReads(read_keys);
  if (busy != nullptr && served > 0) *busy = std::move(left);
}

// ---------------------------------------------------------------------------
//  Ranged I/O — object ranges onto tier pages
// ---------------------------------------------------------------------------

// The file-ref counterpart of BuildLocalRangeTransfers: the medium published a
// range of its own storage instead of staged pages, so each caller range is one
// read at (value start + range offset) -- GdsEngine adds src_offset to the
// ref's file_offset.  No page walk, because there are no pages to walk.
//
// The ranges a layer-wise reader asks for are not 4 KiB aligned in general,
// while the file ref's own start and length are.  That is not a correctness
// problem: hipFile serves an unaligned range through its compat path, which
// gives up the DMA fastpath for that read but returns the right bytes.
bool PoolClient::BuildLocalFileRangeTransfers(const TransferRef& file_ref,
                                              const std::vector<ObjectRange>& ranges, size_t tag,
                                              std::vector<TransferItem>* items) {
  if (!file_ref.IsFile() || ranges.empty()) return false;
  items->reserve(items->size() + ranges.size());
  for (const ObjectRange& r : ranges) {
    if (r.size == 0) continue;
    // Same reason BuildLocalRangeTransfers prefers the registration table: a
    // registered ref names the region BASE, so every range landing in one
    // caller buffer shares a (src, dst) pair and folds into a single plan.
    const auto [dst_ref, dst_base_offset] = UserBufferRef(r.user, r.size);
    TransferItem item;
    item.src = file_ref;
    item.src_offset = r.object_offset;
    item.dst = dst_ref;
    item.dst_offset = dst_base_offset;
    item.size = r.size;
    item.tag = tag;
    items->push_back(std::move(item));
  }
  return true;
}

bool PoolClient::BuildLocalRangeTransfers(MediumBackend* backend,
                                          const std::vector<PageLocation>& pages,
                                          uint64_t page_size, uint64_t stored_size,
                                          const std::vector<ObjectRange>& ranges, bool to_backend,
                                          size_t tag, std::vector<TransferItem>* items,
                                          double* classify_sink) {
  if (pages.empty() || page_size == 0) return false;

  // Classify each range once before splitting it into pages, using registered bases to avoid HIP
  // queries and coalesce transfer plans.
  std::vector<TransferRef> user_refs;
  std::vector<uint64_t> user_offsets;
  {
    PhaseTimer classify_timer(classify_sink);
    user_refs.reserve(ranges.size());
    user_offsets.reserve(ranges.size());
    // One shared lock for the whole batch, not one per range.
    std::shared_lock<std::shared_mutex> lock(registered_mem_mutex_);
    for (const auto& range : ranges) {
      if (range.user == nullptr) return false;
      if (const RegisteredRegion* reg = FindRegisteredRegionLocked(range.user, range.size)) {
        user_refs.push_back(reg->ref);
        user_offsets.push_back(reinterpret_cast<uintptr_t>(range.user) -
                               reinterpret_cast<uintptr_t>(reg->base));
      } else {
        user_refs.push_back(ClassifiedUserBytes(range.user, range.size));
        user_offsets.push_back(0);
      }
    }
  }

  for (size_t r = 0; r < ranges.size(); ++r) {
    const auto& range = ranges[r];
    const TransferRef& user_ref = user_refs[r];
    const uint64_t user_base = user_offsets[r];

    // The walk owns every bound: object overflow, page-list overrun, and the
    // short last page a range must not run off the end of.
    const bool walked = ForEachRangePageFragment(
        pages, page_size, stored_size, range.object_offset, range.size,
        [&](size_t page_index, uint64_t tier_offset, size_t fragment, size_t copied) {
          TransferRef buf = backend->BufferRef(pages[page_index].buffer_index);
          if (!buf.HasHostPtr()) {
            MORI_UMBP_WARN(
                "[PoolClient] ranged transfer: tier={} publishes no endpoint for buffer {}",
                static_cast<int>(backend->Tier()), pages[page_index].buffer_index);
            return false;
          }
          TransferItem item;
          item.size = fragment;
          item.tag = tag;
          // `copied` is relative to the range; the ref may describe the whole
          // registered region the range sits inside, so bias by where the range
          // starts in it.  user_base is 0 for an unregistered pointer, whose ref
          // describes exactly the range.
          const uint64_t user_offset = user_base + copied;
          if (to_backend) {
            item.src = user_ref;
            item.src_offset = user_offset;
            item.dst = std::move(buf);
            item.dst_offset = tier_offset;
          } else {
            item.src = std::move(buf);
            item.src_offset = tier_offset;
            item.dst = user_ref;
            item.dst_offset = user_offset;
          }
          items->push_back(std::move(item));
          return true;
        });
    if (!walked) return false;
  }
  return true;
}

bool PoolClient::CopyContiguousToRanges(const void* src, size_t object_size,
                                        const std::vector<ObjectRange>& ranges) {
  // The arena is plain host memory this client owns, so it is described
  // directly rather than resolved through a backend's published endpoints.
  return CopyContiguousToRanges(TransferRef::HostBytes(const_cast<void*>(src), object_size),
                                /*src_base=*/0, object_size, ranges);
}

bool PoolClient::BuildContiguousToRangesItems(const TransferRef& src, uint64_t src_base,
                                              size_t object_size,
                                              const std::vector<ObjectRange>& ranges, size_t tag,
                                              std::vector<TransferItem>* items) {
  const size_t before = items->size();
  // ONE shared lock for the whole list, as BuildLocalRangeTransfers says of
  // itself.  Going through UserBufferRef per range re-took
  // registered_mem_mutex_ ~7k times a call, on a path every rank walks at once.
  std::shared_lock<std::shared_mutex> reg_lock(registered_mem_mutex_);
  for (const auto& range : ranges) {
    // All-or-nothing per object: a partially appended object would be
    // transferred as a torn read, so roll back to the batch's prior end.
    if (range.size == 0 || range.user == nullptr ||
        IsObjectRangeOverflow(range.object_offset, range.size, object_size)) {
      items->resize(before);
      return false;
    }
    TransferItem item;
    item.size = range.size;
    item.tag = tag;
    item.src = src;
    item.src_offset = src_base + range.object_offset;
    if (const RegisteredRegion* reg = FindRegisteredRegionLocked(range.user, range.size)) {
      item.dst = reg->ref;
      item.dst_offset = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(range.user) -
                                              reinterpret_cast<uintptr_t>(reg->base));
    } else {
      item.dst = ClassifiedUserBytes(range.user, range.size);
      item.dst_offset = 0;
    }
    items->push_back(std::move(item));
  }
  return items->size() > before;
}

bool PoolClient::CopyContiguousToRanges(const TransferRef& src, uint64_t src_base,
                                        size_t object_size,
                                        const std::vector<ObjectRange>& ranges) {
  std::vector<TransferItem> items;
  items.reserve(ranges.size());
  if (!BuildContiguousToRangesItems(src, src_base, object_size, ranges, /*tag=*/0, &items)) {
    return false;
  }
  return transfer_engine_->Transfer(items, /*failed_tags=*/nullptr);
}

bool PoolClient::BuildRangesToContiguousItems(const std::vector<ObjectRange>& ranges,
                                              const TransferRef& dst, uint64_t dst_base,
                                              size_t object_size, size_t tag,
                                              std::vector<TransferItem>* items) {
  const size_t before = items->size();
  std::shared_lock<std::shared_mutex> reg_lock(registered_mem_mutex_);
  for (const auto& range : ranges) {
    if (range.size == 0 || range.user == nullptr ||
        IsObjectRangeOverflow(range.object_offset, range.size, object_size)) {
      items->resize(before);
      return false;
    }
    TransferItem item;
    item.size = range.size;
    item.tag = tag;
    // Region base + offset, for the reason spelled out in
    // BuildContiguousToRangesItems: this is the assemble side of the same shape.
    if (const RegisteredRegion* reg = FindRegisteredRegionLocked(range.user, range.size)) {
      item.src = reg->ref;
      item.src_offset = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(range.user) -
                                              reinterpret_cast<uintptr_t>(reg->base));
    } else {
      item.src = ClassifiedUserBytes(range.user, range.size);
      item.src_offset = 0;
    }
    item.dst = dst;
    item.dst_offset = dst_base + range.object_offset;
    items->push_back(std::move(item));
  }
  return items->size() > before;
}

void PoolClient::ExecuteLocalPutRangesBatch(const std::vector<LocalRangeWriteRequest>& requests,
                                            std::vector<bool>* results, double* committed_bytes,
                                            const RangedPhaseSinks* sinks_or_null) {
  static const RangedPhaseSinks kNoSinks;
  const RangedPhaseSinks& sinks = sinks_or_null != nullptr ? *sinks_or_null : kNoSinks;
  if (requests.empty()) return;
  if (default_pool_ == nullptr || registry_.Empty()) {
    MORI_UMBP_ERROR("[PoolClient] Local ranged Put requested but no pool is initialized");
    return;
  }

  // Keep the optimized one-batch allocation shape, but let PeerPool choose
  // each backend so weighted/logical-tier placement and pending state remain
  // authoritative.
  std::vector<PoolAllocateResult> allocations;
  std::vector<MediumBackend*> backend_of(requests.size(), nullptr);
  {
    PhaseTimer alloc_timer(sinks.resolve);
    std::vector<PoolPlacementRequest> asks;
    asks.reserve(requests.size());
    const auto& first_range = requests.front().ranges.front();
    const int preferred_node = PreferredNumaNodeFor(first_range.user, first_range.size);
    for (const auto& request : requests) {
      // Each key goes to the HBM pool on the GPU its own data is on.
      const int source_device =
          request.ranges.empty()
              ? -1
              : SourceDeviceFor(request.ranges.front().user, request.ranges.front().size);
      asks.push_back(PoolPlacementRequest{*request.key, request.object_size, request.tier,
                                          /*backend_name=*/{}, request.logical_tier, preferred_node,
                                          source_device});
      if (request.rule_pool != nullptr) {
        asks.back().rule_pool = *request.rule_pool;
        asks.back().rule_tag = request.rule_tag;
        asks.back().rule_label = request.rule_label;
      }
    }
    allocations = default_pool_->BatchAllocate(asks);
    allocations.resize(requests.size());
    for (size_t r = 0; r < requests.size(); ++r) {
      backend_of[r] = registry_.Get(allocations[r].backend_id);
    }
  }

  struct PendingWrite {
    size_t request_index = 0;
    PoolSlotRef slot;
  };
  std::vector<PoolSlotRef> to_abort;
  std::vector<PendingWrite> pending;
  std::vector<TransferItem> items;
  pending.reserve(requests.size());
  {
    size_t range_total = 0;
    for (const auto& request : requests) range_total += request.ranges.size();
    items.reserve(range_total);
  }

  for (size_t r = 0; r < requests.size(); ++r) {
    MediumBackend* const backend = backend_of[r];
    const auto& request = requests[r];
    const AllocateResult& alloc_res = allocations[r].allocation;
    if (alloc_res.outcome == AllocateOutcome::kSuccessAlreadyExists || allocations[r].in_flight) {
      (*results)[request.result_index] = true;
      continue;
    }
    if (alloc_res.outcome != AllocateOutcome::kSuccessAllocated) continue;
    const PoolSlotRef slot{allocations[r].backend_id, alloc_res.slot_id};
    if (backend == nullptr || backend->BufferCount() == 0) {
      MORI_UMBP_WARN("[PoolClient] Local ranged Put: selected backend has no local endpoint");
      to_abort.push_back(slot);
      continue;
    }

    // tag = index into `requests`, so the engine's failed tags map straight
    // back to the slot that has to be aborted.
    const size_t before = items.size();
    bool built = false;
    {
      PhaseTimer build_timer(sinks.build);
      built = BuildLocalRangeTransfers(backend, alloc_res.pages, alloc_res.page_size,
                                       request.object_size, request.ranges, /*to_backend=*/true,
                                       /*tag=*/r, &items, sinks.classify);
    }
    if (!built) {
      items.resize(before);
      to_abort.push_back(slot);
      continue;
    }
    pending.push_back({r, slot});
  }
  // Classification is timed inside the build window; subtract it so the phases
  // stay disjoint.
  if (sinks.build != nullptr && sinks.classify != nullptr) *sinks.build -= *sinks.classify;
  if (sinks.items != nullptr) *sinks.items += items.size();
  auto flush_aborts = [this, &to_abort] {
    if (to_abort.empty()) return;
    default_pool_->BatchAbort(to_abort);
    to_abort.clear();
  };

  if (pending.empty()) {
    flush_aborts();
    return;
  }

  std::vector<size_t> failed_tags;
  transfer_engine_->Transfer(items, &failed_tags, sinks.steps);
  const std::unordered_set<size_t> failed(failed_tags.begin(), failed_tags.end());

  // Commit is still strictly after the transfer, and a slot that fails either
  // step is still aborted -- only the number of calls changes.
  std::vector<PoolCommitRequest> commits;
  std::vector<size_t> commit_owner;
  commits.reserve(pending.size());
  commit_owner.reserve(pending.size());
  for (const auto& write : pending) {
    if (failed.count(write.request_index) != 0) {
      to_abort.push_back(write.slot);
      continue;
    }
    commits.push_back(PoolCommitRequest{write.slot, *requests[write.request_index].key});
    commit_owner.push_back(write.request_index);
  }

  double put_bytes = 0.0;
  {
    PhaseTimer commit_timer(sinks.commit);
    auto outcomes = default_pool_->BatchCommit(commits);
    for (size_t j = 0; j < commit_owner.size(); ++j) {
      const auto& request = requests[commit_owner[j]];
      if (j >= outcomes.size() || !outcomes[j].commit.success) {
        to_abort.push_back(commits[j].slot);
        continue;
      }
      (*results)[request.result_index] = true;
      put_bytes += static_cast<double>(request.object_size);
    }
  }
  flush_aborts();

  if (committed_bytes != nullptr) *committed_bytes += put_bytes;
  if (put_bytes > 0.0) {
    // One update for the batch rather than two per key; the totals are the
    // same.  AddCounter locks and materializes its help text every call, which
    // is not something to do once per object.
    CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_PUT_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_OUTBOUND_PUT_BYTES_TOTAL_HELP, {{"traffic", "local"}},
                put_bytes);
    CountMetric(MORI_UMBP_METRIC_CLIENT_INBOUND_PUT_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_INBOUND_PUT_BYTES_TOTAL_HELP, {{"traffic", "local"}},
                put_bytes);
  }
}

void PoolClient::MaybeReCacheAfterRemote(const std::string& key, const void* src, size_t size) {
  auto* local = registry_.Get(medium_);
  if (local == nullptr || local->BufferCount() == 0) return;  // no exportable local medium here
  // Admission gate (cache_remote_fetches / size==0 / NEVER / SIZE cap): shared
  // pure predicate, unit-tested in test_cache_remote_admission.cpp.
  if (!ShouldAdmitReCache(config_.cache_remote_fetches, config_.cache_remote_admission,
                          config_.admission_max_block_bytes, size)) {
    recache_stats_.rejected.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  // ALWAYS and SIZE both delegate capacity enforcement to the peer allocator:
  // Allocate returns kFailedNoSpace when the medium is full, which we treat as
  // a best-effort miss (the remote read result is unaffected).

  // Prepare the job outside the queue lock: the source buffer is valid for this
  // call, but copying a multi-MiB block while holding recache_mutex_ would
  // serialize unrelated Get finalizers behind this memcpy.
  ReCacheJob job;
  job.key = key;
  HostBufferOptions options;
  options.prefault = false;  // The copy immediately writes every byte.
  auto buffer = platform_->AllocateHost(size, options);
  job.bytes = decltype(job.bytes)(static_cast<char*>(buffer.ptr), {platform_, buffer});
  if (!job.bytes) {
    recache_stats_.alloc_failed.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  job.size = size;
  const auto ref = LocalUserBytes(const_cast<void*>(src), size);
  if (!transfer_engine_->Transfer(
          {{ref, 0, TransferRef::HostBytes(job.bytes.get(), size), 0, size, 0}}, nullptr)) {
    recache_stats_.install_failed.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  // Enqueue for asynchronous install. The actual DRAM Allocate + copy +
  // Commit→KvEvent::ADD publish is performed by ReCacheWorkerLoop OFF the Get
  // critical path, so it does not add latency to concurrent Gets (the tail-round
  // TTFT blowup observed with a synchronous on-path install). Bounded queue →
  // drop-on-full keeps best-effort semantics.
  {
    std::lock_guard<std::mutex> lk(recache_mutex_);
    if (recache_stop_) return;
    if (recache_queue_.size() >= recache_queue_max_) {
      recache_stats_.queue_full.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    recache_queue_.push_back(std::move(job));
  }
  recache_stats_.admitted.fetch_add(1, std::memory_order_relaxed);
  recache_cv_.notify_one();
}

// How many whole-object prefetches one worker pass may take at once.  Large
// enough that the per-batch resolve RPC is amortised over a realistic page
// batch, small enough that one batch's slot allocations and wire time stay
// bounded when objects are multi-MiB.
constexpr size_t kPrefetchBatchMax = 256;

CacheRemoteRangeFetches PoolClient::CacheRemoteRangeFetchesMode() const {
  return EffectiveCacheRemoteRangeFetches(config_.cache_remote_range_fetches,
                                          config_.ranged_locality_prefetch);
}

bool PoolClient::CanInstallLocally() const {
  auto* local = registry_.Get(medium_);
  return local != nullptr && local->BufferCount() != 0;
}

bool PoolClient::LocalityPrefetchAdmits(size_t object_size) const {
  if (CacheRemoteRangeFetchesMode() != CacheRemoteRangeFetches::kWholeAndPartial) return false;
  if (!CanInstallLocally()) return false;
  // Same admission policy as the non-ranged re-cache, minus its enable flag:
  // cache_remote_range_fetches is this path's switch and was checked above, so the
  // predicate is asked only about the policy and the block size.
  return ShouldAdmitReCache(/*cache_remote_fetches=*/true, config_.cache_remote_admission,
                            config_.admission_max_block_bytes, object_size);
}

bool PoolClient::MaybeInstallCompleteArenaObject(const std::string& key, const void* arena_slice,
                                                 size_t object_size) {
  if (CacheRemoteRangeFetchesMode() == CacheRemoteRangeFetches::kNone || !CanInstallLocally())
    return false;
  // Install synchronously before the next sub-batch reuses the slice to avoid a second network
  // read.
  const auto installed = ExecuteLocalPut(key, arena_slice, object_size, medium_);
  if (installed != PutAttemptOutcome::kSuccess &&
      installed != PutAttemptOutcome::kSuccessAlreadyExists) {
    NoteRangedInstallFailure();
  }
  return installed == PutAttemptOutcome::kSuccess;
}

bool PoolClient::MaybePrefetchWholeObject(const std::string& key, size_t object_size,
                                          const RouteGetResult& route) {
  return LocalityPrefetchAdmits(object_size) && QueueWholeObjectPull(key, object_size, route);
}

bool PoolClient::QueueWholeObjectPull(const std::string& key, size_t object_size,
                                      const RouteGetResult& route) {
  ReCacheJob job;
  job.key = key;
  job.size = object_size;
  job.route = route;  // bytes stays null: the worker pulls them itself

  {
    std::lock_guard<std::mutex> lk(recache_mutex_);
    if (recache_stop_) return false;
    if (recache_queue_.size() >= recache_queue_max_) {
      recache_stats_.queue_full.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (!prefetch_inflight_.insert(key).second) return false;  // already queued or running
    recache_queue_.push_back(std::move(job));
  }
  recache_stats_.admitted.fetch_add(1, std::memory_order_relaxed);
  recache_cv_.notify_one();
  return true;
}

void PoolClient::FetchWholeObjectsIntoMedium(std::vector<ReCacheJob>& jobs) {
  auto* backend = registry_.Get(medium_);
  if (backend == nullptr || backend->BufferCount() == 0 || jobs.empty()) return;

  // Drop anything that landed while it waited in the queue — a concurrent
  // request, or the offload path writing it back.  One batched resolve, before
  // any allocation: the alternative wastes a whole object of wire per key.
  std::vector<std::string> keys;
  keys.reserve(jobs.size());
  for (const auto& job : jobs) keys.push_back(job.key);
  const auto present = backend->BatchContains(keys);

  std::vector<size_t> wanted;
  std::vector<AllocateRequest> requests;
  wanted.reserve(jobs.size());
  requests.reserve(jobs.size());
  for (size_t i = 0; i < jobs.size(); ++i) {
    if (i < present.size() && present[i]) continue;
    if (!jobs[i].route.has_value()) continue;
    wanted.push_back(i);
    requests.push_back(AllocateRequest{jobs[i].key, jobs[i].size});
  }
  if (requests.empty()) return;

  auto allocs = backend->BatchAllocate(requests);

  // Peer pages and medium pages are both registered host memory, so the objects
  // move peer -> medium as plain RDMA: no arena, no bounce buffer, no memcpy,
  // and the reader's destination is never touched.
  //
  // The remote get path describes its destination as one contiguous span, so
  // the slot has to be one too.  The page allocator already prefers a
  // same-buffer continuous run for exactly this reason, and distributed mode
  // stores one key per page, so the common cases are covered; a scattered slot
  // is left uncached rather than served by a path that would misplace it.
  //
  // slot_refs is reserved up front and never grows: the plan holds pointers
  // into it.
  BatchGetPlan plan;
  std::vector<TransferRef> slot_refs;
  std::vector<size_t> planned;  // index into wanted/allocs
  slot_refs.reserve(wanted.size());
  planned.reserve(wanted.size());

  for (size_t w = 0; w < wanted.size(); ++w) {
    auto& alloc = allocs[w];
    if (alloc.outcome != AllocateOutcome::kSuccessAllocated) continue;
    const auto& job = jobs[wanted[w]];

    bool contiguous = !alloc.pages.empty();
    for (size_t p = 1; p < alloc.pages.size() && contiguous; ++p) {
      contiguous = alloc.pages[p].buffer_index == alloc.pages.front().buffer_index &&
                   alloc.pages[p].page_index == alloc.pages.front().page_index + p;
    }
    TransferRef slot_buffer =
        contiguous ? backend->BufferRef(alloc.pages.front().buffer_index) : TransferRef{};
    if (!contiguous || !slot_buffer.Valid()) {
      recache_stats_.fragmented.fetch_add(1, std::memory_order_relaxed);
      // Aborted here and never revisited: the commit/abort pass below walks
      // `planned`, which this key does not enter.
      backend->BatchAbort({alloc.slot_id});
      continue;
    }

    slot_refs.push_back(std::move(slot_buffer));
    // Named by the backend's own ref rather than a raw pointer: the medium pool
    // is RDMA-reachable but was never handed to RegisterMemory, so
    // UserBufferRef would not find it and the transfer would fall through to a
    // bounce the staging pool may be too small for.
    plan.remote_groups[job.route->node_id].push_back(
        BatchGetItem{.index = planned.size(),
                     .key = &job.key,
                     .dst = nullptr,
                     .size = job.size,
                     .dst_ref = &slot_refs.back(),
                     .dst_ref_offset = PageOffset(alloc.pages.front(), alloc.page_size),
                     .route = *job.route});
    planned.push_back(w);
  }
  if (planned.empty()) return;

  std::vector<bool> fetched(planned.size(), false);
  ExecuteRemoteBatchGetPlan(plan, &fetched, /*recache_remote=*/false);
  uint64_t pulled = 0;
  uint64_t pulled_bytes = 0;
  for (size_t i = 0; i < planned.size(); ++i) {
    if (!fetched[i]) continue;
    ++pulled;
    pulled_bytes += jobs[wanted[planned[i]]].size;
  }
  ranged_read_stats_.prefetch_pulled.fetch_add(pulled, std::memory_order_relaxed);
  ranged_read_stats_.prefetch_pulled_bytes.fetch_add(pulled_bytes, std::memory_order_relaxed);

  std::vector<CommitRequest> commits;
  std::vector<uint64_t> aborts;
  commits.reserve(planned.size());
  // Everything this pass wanted but could not plan -- no slot, or a slot that
  // is not one addressable run -- already failed to become local.
  size_t not_installed = wanted.size() - planned.size();
  for (size_t i = 0; i < planned.size(); ++i) {
    auto& alloc = allocs[planned[i]];
    if (!fetched[i]) {
      aborts.push_back(alloc.slot_id);
      ++not_installed;
      continue;
    }
    commits.push_back(CommitRequest{alloc.slot_id, jobs[wanted[planned[i]]].key});
  }
  if (!commits.empty()) {
    const auto results = backend->BatchCommit(commits);
    for (size_t c = 0; c < results.size(); ++c) {
      if (!results[c].success) {
        aborts.push_back(commits[c].slot_id);
        ++not_installed;
      }
    }
  }
  if (!aborts.empty()) backend->BatchAbort(aborts);
  // Reported in one go rather than per key: this is a background pass, and the
  // counter is there to say how much locality is being lost, not to trace it.
  NoteRangedInstallFailure(not_installed);
}

void PoolClient::ReCacheWorkerLoop() {
  // Nobody is blocked on this thread.  Its whole purpose is to make LATER calls
  // faster, so it must not borrow cores from the calls happening NOW -- doing
  // so cost 63% of TTFL on a remote layer-wise restore at 8 ranks.  Set once
  // here rather than around each copy: everything this loop does is background
  // by construction.
  MarkThreadBackgroundCopies();

  std::vector<ReCacheJob> prefetch_batch;
  for (;;) {
    ReCacheJob job;
    {
      std::unique_lock<std::mutex> lk(recache_mutex_);
      recache_cv_.wait(lk, [this] { return recache_stop_ || !recache_queue_.empty(); });
      if (recache_stop_ && recache_queue_.empty()) return;
      job = std::move(recache_queue_.front());
      recache_queue_.pop_front();
      // A prefetch is worth batching: its cost per key is a peer resolve RPC
      // plus an RDMA round trip, and this is the only thread paying it.  Take
      // every prefetch already waiting, up to a cap that keeps one batch's
      // allocation and wire time bounded.
      if (job.bytes == nullptr) {
        prefetch_batch.clear();
        prefetch_batch.push_back(std::move(job));
        for (auto it = recache_queue_.begin();
             it != recache_queue_.end() && prefetch_batch.size() < kPrefetchBatchMax;) {
          if (it->bytes != nullptr) {
            ++it;  // an install job; leave it in order
            continue;
          }
          prefetch_batch.push_back(std::move(*it));
          it = recache_queue_.erase(it);
        }
      }
    }
    if (!prefetch_batch.empty()) {
      // Whole-object locality prefetch.  The dedup slots are released
      // afterwards, so a later miss can try again for whatever did not land.
      FetchWholeObjectsIntoMedium(prefetch_batch);
      {
        std::lock_guard<std::mutex> lk(recache_mutex_);
        for (const auto& done : prefetch_batch) prefetch_inflight_.erase(done.key);
      }
      recache_stats_.prefetched.fetch_add(prefetch_batch.size(), std::memory_order_relaxed);
      prefetch_batch.clear();
      continue;
    }
    // Install into this node's medium. ExecuteLocalPut allocates a slot on that
    // backend, copies the bytes, and Commit queues a KvEvent::ADD that reaches
    // the master via heartbeat — mirroring the local Put publish path.
    // kSuccessAlreadyExists makes this idempotent for a repeat remote read of
    // the same key.
    switch (ExecuteLocalPut(job.key, job.bytes.get(), job.size, medium_)) {
      case PutAttemptOutcome::kSuccess:
        recache_stats_.installed.fetch_add(1, std::memory_order_relaxed);
        break;
      case PutAttemptOutcome::kSuccessAlreadyExists:
        recache_stats_.already_present.fetch_add(1, std::memory_order_relaxed);
        break;
      case PutAttemptOutcome::kRetry:
      case PutAttemptOutcome::kFatal:
        recache_stats_.install_failed.fetch_add(1, std::memory_order_relaxed);
        break;
    }
  }
}

// ---------------------------------------------------------------------------
//  BatchPut
// ---------------------------------------------------------------------------

namespace {

// The pool and tag of key `i` of a put, as the internal requests carry them.
const std::string* RulePoolOf(const KeyClasses* classes) {
  return classes != nullptr && classes->Any() ? &classes->pool : nullptr;
}
uint32_t RuleTagOf(const KeyClasses* classes, size_t i) {
  return classes != nullptr && classes->Any() ? classes->TagAt(i) : 0;
}
uint64_t RuleLabelOf(const KeyClasses* classes, size_t i, size_t keys) {
  return classes != nullptr && classes->Any() ? classes->LabelAt(i, keys) : 0;
}

}  // namespace

bool PoolClient::Put(const std::string& key, const void* src, size_t size) {
  std::vector<std::string> keys{key};
  std::vector<const void*> srcs{src};
  std::vector<size_t> sizes{size};
  auto results = BatchPut(keys, srcs, sizes);
  return !results.empty() && results[0];
}

std::vector<bool> PoolClient::BatchPut(const std::vector<std::string>& keys,
                                       const std::vector<const void*>& srcs,
                                       const std::vector<size_t>& sizes,
                                       const KeyClasses* classes) {
  const auto call_start = std::chrono::steady_clock::now();
  if (keys.size() != srcs.size() || keys.size() != sizes.size()) {
    MORI_UMBP_ERROR("[PoolClient] BatchPut: vector length mismatch");
    return std::vector<bool>(keys.size(), false);
  }
  if (classes != nullptr && !classes->Fits(keys.size())) {
    MORI_UMBP_ERROR("[PoolClient] BatchPut: {} tags for {} keys of pool '{}'", classes->tags.size(),
                    keys.size(), classes->pool);
    return std::vector<bool>(keys.size(), false);
  }
  if (!initialized_) {
    MORI_UMBP_ERROR("[PoolClient] BatchPut: client not initialized");
    return std::vector<bool>(keys.size(), false);
  }

  // Tri-state pipeline; projected to vector<bool> at return.
  std::vector<PutEntryOutcome> outcomes(keys.size(), PutEntryOutcome::kFailed);

  std::vector<uint64_t> block_sizes(keys.size());
  for (size_t i = 0; i < sizes.size(); ++i) block_sizes[i] = static_cast<uint64_t>(sizes[i]);
  std::vector<std::optional<RoutePutResult>> routes;
  std::unordered_set<std::string> excludes;
  if (!HasMaster()) {
    RouteAllPutsLocally(keys.size(), &routes);
  } else {
    auto status = master_client_->BatchRoutePut(keys, block_sizes, excludes, &routes);
    if (!status.ok()) {
      MORI_UMBP_ERROR("[PoolClient] BatchPut: BatchRoutePut failed: {}", status.error_message());
      return std::vector<bool>(keys.size(), false);
    }
    if (routes.size() < keys.size()) routes.resize(keys.size());
  }

  BatchPutPlan plan =
      PartitionBatchPutTargets(keys, srcs, sizes, routes, &outcomes, nullptr, classes);
  ExecuteBatchPutPlan(plan, &outcomes);

  const auto call_end = std::chrono::steady_clock::now();
  const double seconds =
      std::chrono::duration_cast<std::chrono::duration<double>>(call_end - call_start).count();
  if (seconds > 0.0) {
    auto split = ComputeBatchBandwidthBytes(outcomes, sizes, routes, config_.master_config.node_id);
    ObserveBatchBandwidth(metric_sink_, split.local, seconds,
                          MORI_UMBP_METRIC_CLIENT_BATCH_PUT_BANDWIDTH,
                          MORI_UMBP_METRIC_CLIENT_BATCH_PUT_BANDWIDTH_HELP, "local");
    ObserveBatchBandwidth(metric_sink_, split.remote, seconds,
                          MORI_UMBP_METRIC_CLIENT_BATCH_PUT_BANDWIDTH,
                          MORI_UMBP_METRIC_CLIENT_BATCH_PUT_BANDWIDTH_HELP, "remote");
  }

  std::vector<bool> results(outcomes.size());
  for (size_t i = 0; i < outcomes.size(); ++i) {
    results[i] = (outcomes[i] != PutEntryOutcome::kFailed);
  }
  if (workload_recorder_ != nullptr) {
    std::vector<benchmark::WorkloadTraceOutcome> recorded(outcomes.size());
    for (size_t i = 0; i < outcomes.size(); ++i) {
      recorded[i] = outcomes[i] != PutEntryOutcome::kFailed
                        ? benchmark::WorkloadTraceOutcome::kSuccess
                        : benchmark::WorkloadTraceOutcome::kFailure;
    }
    workload_recorder_->RecordBatchPut(keys, sizes, recorded);
  }
  return results;
}

PoolClient::BatchPutPlan PoolClient::PartitionBatchPutTargets(
    const std::vector<std::string>& keys, const std::vector<const void*>& srcs,
    const std::vector<size_t>& sizes, const std::vector<std::optional<RoutePutResult>>& routes,
    std::vector<PutEntryOutcome>* results, const std::vector<int>* numa_hints,
    const KeyClasses* classes) {
  BatchPutPlan plan;
  const size_t count = keys.size();
  const std::string* const rule_pool = RulePoolOf(classes);
  for (size_t i = 0; i < count; ++i) {
    // Zero-size puts are meaningless: leave the result kFailed, never execute.
    if (sizes[i] == 0) {
      MORI_UMBP_WARN("[PoolClient] BatchPut: skipping zero-size put for key='{}'", keys[i]);
      continue;
    }
    if (i >= routes.size() || !routes[i].has_value()) continue;
    const auto& route = routes[i].value();
    // Master-side dedup hit.
    if (route.outcome == RoutePutOutcome::kAlreadyExists) {
      (*results)[i] = PutEntryOutcome::kAlreadyExists;
      continue;
    }
    if (route.node_id == config_.master_config.node_id) {
      // Self-target: deferred (with its tier) so ExecuteBatchPutPlan can run the
      // local memcpy inside the remote-DRAM submit..wait window.
      plan.local_items.push_back(BatchPutItem{.index = i,
                                              .key = &keys[i],
                                              .src = srcs[i],
                                              .size = sizes[i],
                                              .route = route,
                                              .rule_pool = rule_pool,
                                              .rule_tag = RuleTagOf(classes, i),
                                              .rule_label = RuleLabelOf(classes, i, keys.size())});
      continue;
    }
    // SSD exposes registered staging pages, so the remote put path accepts every advertised
    // medium.
    plan.remote_groups[route.node_id].push_back(BatchPutItem{
        .index = i,
        .key = &keys[i],
        .src = srcs[i],
        .size = sizes[i],
        .route = route,
        .numa_hint = numa_hints != nullptr && i < numa_hints->size() ? (*numa_hints)[i] : -1,
        .rule_pool = rule_pool,
        .rule_tag = RuleTagOf(classes, i),
        .rule_label = RuleLabelOf(classes, i, keys.size())});
  }
  return plan;
}

void PoolClient::ExecuteBatchPutPlan(const BatchPutPlan& plan,
                                     std::vector<PutEntryOutcome>* results) {
  // Deferred local puts.  Allocate and commit are one pool call each for the
  // whole batch: PeerPool takes its operation lock, consults placement and
  // pending state and builds its per-round containers once per call, so
  // driving it a key at a time made that fixed cost -- not the copy -- the
  // dominant term of a local put.  Only the copy is inherently per-key, and
  // that is what stays parallel: distinct slots, distinct result indices, so
  // workers still write directly.  Same shape as ExecuteLocalPutRangesBatch,
  // which is why the ranged path never paid this.
  auto run_local_put = [&]() {
    const auto& local = plan.local_items;
    if (local.empty()) return;
    if (default_pool_ == nullptr || registry_.Empty()) {
      MORI_UMBP_ERROR("[PoolClient] Local Put requested but no default pool is initialized");
      return;
    }
    const int nthr = LocalCopyThreadLimit("UMBP_DRAM_WRITE_THREADS");
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<PoolPlacementRequest> asks;
    asks.reserve(local.size());
    for (const auto& item : local) {
      asks.push_back(PoolPlacementRequest{
          *item.key, item.size, item.route.tier, /*backend_name=*/{}, item.route.logical_tier,
          PreferredNumaNodeFor(const_cast<void*>(item.src), item.size)});
      if (item.rule_pool != nullptr) {
        asks.back().rule_pool = *item.rule_pool;
        asks.back().rule_tag = item.rule_tag;
        asks.back().rule_label = item.rule_label;
      }
    }
    auto allocations = default_pool_->BatchAllocate(asks);
    allocations.resize(local.size());

    // `staged` carries the keys that reached the copy phase; every slot that
    // does not survive placement, copy or commit lands in `to_abort`.
    std::vector<PoolSlotRef> to_abort;
    std::vector<size_t> staged;
    std::vector<MediumBackend*> backend_of(local.size(), nullptr);
    staged.reserve(local.size());
    for (size_t k = 0; k < local.size(); ++k) {
      const auto& alloc = allocations[k].allocation;
      if (alloc.outcome == AllocateOutcome::kSuccessAlreadyExists || allocations[k].in_flight) {
        (*results)[local[k].index] = PutEntryOutcome::kAlreadyExists;
        continue;
      }
      if (alloc.outcome != AllocateOutcome::kSuccessAllocated) continue;
      auto* backend = registry_.Get(allocations[k].backend_id);
      // A medium that publishes no buffer endpoints cannot be reached in-process
      // at all; drop the reservation rather than fill a slot we cannot write.
      if (backend == nullptr || backend->BufferCount() == 0) {
        MORI_UMBP_WARN("[PoolClient] Local Put: tier={} has no in-process-addressable backend",
                       static_cast<int>(local[k].route.tier));
        to_abort.push_back(PoolSlotRef{allocations[k].backend_id, alloc.slot_id});
        continue;
      }
      backend_of[k] = backend;
      staged.push_back(k);
    }

    // vector<char>, not vector<bool>: workers write distinct indices.
    std::vector<char> copied(local.size(), 0);
    ParallelFor(staged.size(), nthr, [&](size_t s) {
      const size_t k = staged[s];
      const auto& item = local[k];
      const auto& alloc = allocations[k].allocation;
      std::vector<TransferItem> items;
      if (BuildLocalPageTransfers(backend_of[k], alloc.pages, alloc.page_size,
                                  const_cast<void*>(item.src), item.size, /*to_backend=*/true,
                                  &items) &&
          transfer_engine_->Transfer(items, /*failed_tags=*/nullptr)) {
        copied[k] = 1;
      }
    });

    std::vector<PoolCommitRequest> commits;
    std::vector<size_t> commit_owner;
    commits.reserve(staged.size());
    commit_owner.reserve(staged.size());
    for (size_t k : staged) {
      const PoolSlotRef slot{allocations[k].backend_id, allocations[k].allocation.slot_id};
      if (copied[k] == 0) {
        to_abort.push_back(slot);
        continue;
      }
      commits.push_back(PoolCommitRequest{slot, *local[k].key});
      commit_owner.push_back(k);
    }

    double put_bytes = 0.0;
    auto outcomes = default_pool_->BatchCommit(commits);
    for (size_t j = 0; j < commit_owner.size(); ++j) {
      if (j >= outcomes.size() || !outcomes[j].commit.success) {
        to_abort.push_back(commits[j].slot);
        continue;
      }
      const size_t k = commit_owner[j];
      (*results)[local[k].index] = PutEntryOutcome::kSucceeded;
      put_bytes += static_cast<double>(local[k].size);
    }
    if (!to_abort.empty()) default_pool_->BatchAbort(to_abort);

    if (put_bytes > 0.0) {
      // One update for the batch rather than two per key; the totals are the
      // same, and AddCounter locks and materializes its help text every call.
      CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_PUT_BYTES_TOTAL,
                  MORI_UMBP_METRIC_CLIENT_OUTBOUND_PUT_BYTES_TOTAL_HELP, {{"traffic", "local"}},
                  put_bytes);
      CountMetric(MORI_UMBP_METRIC_CLIENT_INBOUND_PUT_BYTES_TOTAL,
                  MORI_UMBP_METRIC_CLIENT_INBOUND_PUT_BYTES_TOTAL_HELP, {{"traffic", "local"}},
                  put_bytes);
    }
    if (std::getenv("UMBP_LOCAL_COPY_TIMING")) {
      double sec = std::chrono::duration_cast<std::chrono::duration<double>>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
      size_t tot = 0;
      for (const auto& item : local) tot += item.size;
      MORI_UMBP_INFO("[LocalCopy] PUT keys={} bytes={} threads={} elapsed_ms={:.3f} GiB_s={:.2f}",
                     local.size(), tot, nthr, sec * 1000.0,
                     tot / (sec > 0 ? sec : 1e-12) / (1024.0 * 1024 * 1024));
    }
  };

  // Each peer allocates synchronously. Overlap the posted transfers with
  // one another and with local writes, then settle every peer's slots.
  std::vector<std::unique_ptr<RemotePutInFlight>> inflights;
  inflights.reserve(plan.remote_groups.size());
  for (const auto& [node_id, items] : plan.remote_groups) {
    if (auto f = SubmitRemoteBatchPut(items, results)) inflights.push_back(std::move(f));
  }
  run_local_put();
  // A lost commit reply leaves that peer's pull in doubt. Every other
  // peer still needs its own commit or abort before we notify the caller.
  std::exception_ptr unknown;
  for (auto& f : inflights) {
    try {
      WaitRemoteBatchPut(*f, results);
    } catch (const TransferCompletionUnknown&) {
      if (!unknown) unknown = std::current_exception();
    }
  }
  if (unknown) std::rethrow_exception(unknown);
}

std::unique_ptr<PoolClient::RemotePutInFlight> PoolClient::SubmitRemoteBatchPut(
    const std::vector<BatchPutItem>& items, std::vector<PutEntryOutcome>* results) {
  if (items.empty()) return nullptr;
  auto fail_all = [&] {
    for (const auto& item : items) (*results)[item.index] = PutEntryOutcome::kFailed;
  };
  if (peer_directory_ == nullptr) {
    MORI_UMBP_ERROR("[PoolClient] SubmitRemoteBatchPut: no RDMA engine configured (items={})",
                    items.size());
    fail_all();
    return nullptr;
  }

  const auto& first = items.front();
  PhaseTimer peer_timer(t_remote_leg ? t_remote_leg->peer : nullptr);
  auto& peer = GetOrConnectPeer(first.route.node_id, first.route.peer_address);
  const bool peer_ready = EnsurePeerServiceConnection(peer);
  peer_timer.Stop();
  if (!peer_ready) {
    MORI_UMBP_WARN(
        "[PoolClient] SubmitRemoteBatchPut: peer service connection unavailable, node='{}' "
        "addr='{}' items={}",
        first.route.node_id, first.route.peer_address, items.size());
    fail_all();
    return nullptr;
  }
  auto* stub = static_cast<::umbp::UMBPPeer::Stub*>(peer.peer_stub.get());

  auto inflight = std::make_unique<RemotePutInFlight>();
  inflight->peer = &peer;
  inflight->stub = stub;

  // Allocate RPC + per-key dedup/failure mapping; malformed slots go to
  // inflight->abort_slots. On total failure results are written and the
  // malformed list already aborted inside the callee — nothing left in flight.
  if (!AllocateRemotePutEntries(items, stub, &inflight->entries, &inflight->abort_slots, results)) {
    return nullptr;
  }

  // Abort everything allocated and fail every key: used on the paths that
  // return nullptr, where no WaitRemoteBatchPut/finalize will run.
  auto abort_everything = [&] {
    std::vector<uint64_t> all = std::move(inflight->abort_slots);
    for (auto& entry : inflight->entries) {
      all.push_back(entry.slot_id);
      (*results)[entry.result_index] = PutEntryOutcome::kFailed;
    }
    AbortRemoteSlots(stub, all);
  };

  std::vector<TransferItem> transfer_items;
  if (!BuildRemotePutTransfers(inflight->entries, first.route.node_id, &transfer_items)) {
    MORI_UMBP_WARN(
        "[PoolClient] SubmitRemoteBatchPut: BuildRemotePutTransfers failed, node='{}' entries={} "
        "-> aborting all slots",
        first.route.node_id, inflight->entries.size());
    abort_everything();
    return nullptr;
  }

  // Drop items whose entry failed during build.  Those failed entries ride in
  // inflight->entries and are aborted by FinalizeRemotePutEntries at wait time —
  // do NOT early-abort them here (they are not a whole-batch failure).
  std::vector<TransferItem> active;
  active.reserve(transfer_items.size());
  for (auto& item : transfer_items) {
    if (!inflight->entries[item.tag].failed) active.push_back(std::move(item));
  }
  // An owner-pull slot posts nothing here: its work is the commit, where the
  // owner's GPU reads the source. Such a batch stays in flight with no handle.
  const bool any_pull = std::any_of(inflight->entries.begin(), inflight->entries.end(),
                                    [](const auto& entry) { return entry.plan.owner_pull; });
  if (active.empty()) {
    if (any_pull) return inflight;
    abort_everything();
    return nullptr;
  }

  TransferPlanSet planned = transfer_engine_->Plan(active);
  ApplyRejectedTags(inflight->entries, planned.rejected_tags, "RemotePut");
  if (planned.plans.empty()) {
    if (any_pull) return inflight;  // the rejected entries are aborted at wait time
    abort_everything();
    return nullptr;
  }
  // POST; do NOT wait.  Everything the post references — including any bytes
  // staged through the engine's bounce pool — is owned by the returned handle.
  inflight->handle = transfer_engine_->Submit(std::move(planned.plans));
  if (inflight->handle == nullptr) {
    if (any_pull) {
      // Nothing was posted for the pushed entries; the pulled ones still commit.
      for (auto& entry : inflight->entries) entry.failed = entry.failed || !entry.plan.owner_pull;
      return inflight;
    }
    abort_everything();
    return nullptr;
  }
  return inflight;
}

void PoolClient::WaitRemoteBatchPut(RemotePutInFlight& f, std::vector<PutEntryOutcome>* results) {
  if (f.drained) return;
  f.drained = true;
  std::vector<TransferFailure> failures;
  if (f.handle != nullptr) f.handle->Wait(&failures);
  ApplyTransferFailures(f.entries, failures, "RemotePut");
  FinalizeRemotePutEntries(f.entries, f.abort_slots, results, *f.peer, f.stub);
}

bool PoolClient::AllocateRemotePutEntries(const std::vector<BatchPutItem>& items,
                                          ::umbp::UMBPPeer::Stub* stub,
                                          std::vector<RemotePutEntry>* entries,
                                          std::vector<uint64_t>* abort_slots,
                                          std::vector<PutEntryOutcome>* results) {
  entries->clear();
  ::umbp::BatchAllocateSlotsRequest alloc_req;
  for (const auto& item : items) {
    auto* entry = alloc_req.add_entries();
    entry->set_size(item.size);
    entry->set_tier(static_cast<::umbp::TierType>(item.route.tier));
    entry->set_key(*item.key);
    entry->set_logical_tier(item.route.logical_tier);
    const int numa = item.numa_hint >= 0 || item.src == nullptr
                         ? item.numa_hint
                         : SourceNumaHint(item.src, item.size);
    if (numa >= 0) entry->set_preferred_numa_node(numa);
    entry->set_require_fabric(FabricStrict());
    // Exportable HBM is something the owner's GPU can read itself: a
    // host-resident tier then takes it in one copy, with nothing staged.
    entry->set_offer_owner_pull(config_.io_engine.mode != UMBPTransferMode::kRdma &&
                                !config_.sim.enabled && SourceIsExportable(item));
    // The class travels with the write: the node that stores the object is
    // the one whose rules manage it.
    if (item.rule_pool != nullptr) {
      entry->set_rule_pool(*item.rule_pool);
      entry->set_rule_tag(item.rule_tag);
    }
  }

  ::umbp::BatchAllocateSlotsResponse alloc_resp;
  grpc::ClientContext alloc_ctx;
  auto alloc_status = stub->BatchAllocateSlots(&alloc_ctx, alloc_req, &alloc_resp);
  if (!alloc_status.ok() || alloc_resp.entries_size() != static_cast<int>(items.size())) {
    MORI_UMBP_WARN("[PoolClient] BatchAllocateSlots failed on {}: {}", items.front().route.node_id,
                   alloc_status.error_message());
    for (const auto& item : items) (*results)[item.index] = PutEntryOutcome::kFailed;
    return false;
  }

  entries->reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto& resp_entry = alloc_resp.entries(static_cast<int>(i));
    const auto outcome = resp_entry.outcome();

    switch (outcome) {
      case ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALREADY_EXISTS:
      case ::umbp::ALLOCATE_SLOT_OUTCOME_IN_FLIGHT:
        (*results)[item.index] = PutEntryOutcome::kAlreadyExists;
        continue;
      case ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED:
      case ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED_NO_SPACE:
        // Peer allocator already logged the specific reason.
        (*results)[item.index] = PutEntryOutcome::kFailed;
        continue;
      case ::umbp::ALLOCATE_SLOT_OUTCOME_UNSPECIFIED:
      default:
        // Unset / unknown — proto version skew or wire corruption.
        // Must NOT fall through into slot processing below.
        MORI_UMBP_ERROR(
            "[PoolClient] BatchAllocateSlots: bad outcome={} ({}) for key='{}' on node='{}'",
            static_cast<int>(outcome), OutcomeName(outcome),
            item.key ? *item.key : std::string{"<null>"}, items.front().route.node_id);
        (*results)[item.index] = PutEntryOutcome::kFailed;
        continue;
      case ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED:
        break;
    }

    PoolClient::SlotPlan plan = FromAllocateSlotResponse(resp_entry);
    // An owner-pull slot publishes no pages, and is valid only when offered.
    if (plan.owner_pull ? !alloc_req.entries(static_cast<int>(i)).offer_owner_pull()
                        : !SizeMatchesAllocation(item.size, plan.pages.size(), plan.page_size)) {
      MORI_UMBP_ERROR("[PoolClient] BatchPut: malformed slot for key='{}'", *item.key);
      abort_slots->push_back(plan.slot_id);
      (*results)[item.index] = PutEntryOutcome::kFailed;
      continue;
    }

    RemotePutEntry entry;
    entry.result_index = item.index;
    entry.item = &item;
    entry.slot_id = plan.slot_id;
    entry.plan = std::move(plan);
    entries->push_back(std::move(entry));
  }

  if (entries->empty()) {
    AbortRemoteSlots(stub, *abort_slots);
    return false;
  }
  return true;
}

bool PoolClient::BuildRemotePutTransfers(std::vector<RemotePutEntry>& entries,
                                         const std::string& node_id,
                                         std::vector<TransferItem>* items) {
  items->clear();

  // Hydrate every entry's descs first, then snapshot the peer's buffers once
  // PER BACKEND the batch touches: the loop below indexes a snapshot instead of
  // taking the engine's remote lock per page.  A batch may span media (each
  // item carries its own route.tier), and buffer_index is backend-local, so one
  // snapshot per peer would index the wrong medium's buffers.  A concurrent
  // hydrate can only add buffers, so a snapshot taken here is never stale for
  // the indices these entries reference.
  for (const auto& entry : entries) {
    if (!entry.plan.descs.empty()) peer_directory_->CacheRemoteBuffers(node_id, entry.plan.descs);
  }
  std::array<std::vector<TransferRef>, kMaxBackendsPerPeer> snapshots;
  std::array<bool, kMaxBackendsPerPeer> snapped{};
  auto buffers_for = [&](uint32_t backend_id) -> const std::vector<TransferRef>& {
    static const std::vector<TransferRef> kNone;
    if (backend_id >= kMaxBackendsPerPeer) return kNone;
    if (!snapped[backend_id]) {
      snapshots[backend_id] = peer_directory_->RemoteBufferSnapshot(node_id, backend_id);
      snapped[backend_id] = true;
    }
    return snapshots[backend_id];
  };

  for (size_t idx = 0; idx < entries.size(); ++idx) {
    auto& entry = entries[idx];
    // Nothing leaves this node for an owner-pull slot: the commit names the
    // source and the owner's GPU reads it.
    if (entry.plan.owner_pull) continue;
    const std::vector<TransferRef>& remote = buffers_for(entry.plan.backend_id);
    std::vector<TransferItem> entry_items;

    if (entry.item->ranges != nullptr) {
      // Each caller range goes straight to the pages it covers: one item per
      // (range x page); the engine's planner merges what runs on.
      for (const auto& range : *entry.item->ranges) {
        const auto [range_src, range_base] = UserBufferRef(range.user, range.size);
        const bool walked = ForEachRangePageFragment(
            entry.plan.pages, entry.plan.page_size, entry.item->size, range.object_offset,
            range.size,
            [&](size_t page_index, uint64_t tier_offset, size_t fragment, size_t copied) {
              const auto& page = entry.plan.pages[page_index];
              if (page.buffer_index >= remote.size() || !remote[page.buffer_index].HasMemoryDesc())
                return false;
              TransferItem item;
              item.tag = idx;
              item.src = range_src;
              item.src_offset = range_base + copied;
              item.dst = remote[page.buffer_index];
              item.dst_offset = tier_offset;
              item.size = fragment;
              entry_items.push_back(std::move(item));
              return true;
            });
        if (!walked) {
          MORI_UMBP_ERROR(
              "[PoolClient] BuildRemotePutTransfers: range [{},{}) has no published page, "
              "key='{}' backend={}",
              range.object_offset, range.object_offset + range.size,
              entry.item->key ? *entry.item->key : std::string{"<null>"}, entry.plan.backend_id);
          entry.failed = true;
          entry_items.clear();
          break;
        }
      }
      items->insert(items->end(), std::make_move_iterator(entry_items.begin()),
                    std::make_move_iterator(entry_items.end()));
      continue;
    }

    // Whether this goes zero-copy or through the engine's bounce pool is the
    // engine's decision; this only names the endpoint.
    const auto [src, src_base] =
        UserBufferRef(const_cast<void*>(entry.item->src), entry.item->size);
    entry_items.reserve(entry.plan.pages.size());
    for (size_t p = 0; p < entry.plan.pages.size(); ++p) {
      const auto& page = entry.plan.pages[p];
      if (page.buffer_index >= remote.size() || !remote[page.buffer_index].HasMemoryDesc()) {
        MORI_UMBP_ERROR(
            "[PoolClient] BuildRemotePutTransfers: peer published no buffer, "
            "key='{}' backend={} buffer_index={} peer_buffers={} page_index={}",
            (entry.item && entry.item->key) ? *entry.item->key : std::string{"<null>"},
            entry.plan.backend_id, page.buffer_index, remote.size(), page.page_index);
        entry.failed = true;
        entry_items.clear();
        break;
      }
      TransferItem item;
      item.tag = idx;
      item.src = src;
      item.src_offset = src_base + static_cast<uint64_t>(p) * entry.plan.page_size;
      item.dst = remote[page.buffer_index];
      item.dst_offset = static_cast<uint64_t>(page.page_index) * entry.plan.page_size;
      item.size =
          LogicalPageBytes(p, entry.plan.pages.size(), entry.plan.page_size, entry.item->size);
      entry_items.push_back(std::move(item));
    }

    if (!entry_items.empty()) {
      items->insert(items->end(), std::make_move_iterator(entry_items.begin()),
                    std::make_move_iterator(entry_items.end()));
    }
  }
  return true;
}

void PoolClient::FinalizeRemotePutEntries(std::vector<RemotePutEntry>& entries,
                                          std::vector<uint64_t>& abort_slots,
                                          std::vector<PutEntryOutcome>* results,
                                          PeerConnection& peer, ::umbp::UMBPPeer::Stub* stub) {
  ::umbp::BatchCommitSlotsRequest commit_req;
  std::vector<size_t> commit_indices;
  commit_indices.reserve(entries.size());
  bool any_pull = false;
  const bool share_desc = peer.ranges_share_desc;
  std::optional<DirectRangeWriter> source_ranges;

  for (size_t idx = 0; idx < entries.size(); ++idx) {
    auto& entry = entries[idx];
    if (entry.failed) {
      abort_slots.push_back(entry.slot_id);
      (*results)[entry.result_index] = PutEntryOutcome::kFailed;
      continue;
    }
    auto* commit = commit_req.add_entries();
    commit->set_slot_id(entry.slot_id);
    commit->set_key(*entry.item->key);
    commit_indices.push_back(idx);
    if (!entry.plan.owner_pull) continue;
    // Name the source: the owner's GPU reads it inside this commit, so it
    // stays untouched until the reply (the call below has no deadline).
    any_pull = true;
    if (!source_ranges) source_ranges.emplace(*this, share_desc);
    // A source this node has not registered names no memory, and the owner
    // refuses the commit.
    auto add_range = [&](const void* ptr, size_t size, size_t object_offset) {
      source_ranges->Write(ptr, size, object_offset, commit->add_pull());
    };
    if (entry.item->ranges != nullptr) {
      for (const auto& range : *entry.item->ranges)
        add_range(range.user, range.size, range.object_offset);
    } else {
      add_range(entry.item->src, entry.item->size, 0);
    }
  }
  source_ranges.reset();
  if (any_pull) {
    commit_req.set_writer_id(config_.master_config.node_id);
    const auto engine_desc = peer_directory_->PackedLocalEngineDesc();
    commit_req.set_engine_desc(engine_desc.data(), engine_desc.size());
  }

  if (!commit_indices.empty()) {
    ::umbp::BatchCommitSlotsResponse commit_resp;
    const auto commit_status = SendDirectRanges(
        &peer.ranges_share_desc, share_desc && any_pull, &commit_req, [&](const auto& request) {
          grpc::ClientContext context;
          return stub->BatchCommitSlots(&context, request, &commit_resp);
        });
    if (!commit_status.ok() ||
        commit_resp.success_size() != static_cast<int>(commit_indices.size())) {
      if (any_pull && commit_status.error_code() != grpc::StatusCode::UNIMPLEMENTED &&
          commit_status.error_code() != grpc::StatusCode::INVALID_ARGUMENT) {
        // Pushes are drained and abort is idempotent after commit. Leave
        // pulls alone: the owner may still be reading their sources.
        for (size_t idx : commit_indices) {
          if (!entries[idx].plan.owner_pull) abort_slots.push_back(entries[idx].slot_id);
        }
        AbortRemoteSlots(stub, abort_slots);
        throw TransferCompletionUnknown("owner pull completion unknown: " +
                                        commit_status.error_message());
      }
      const std::string& node_id = entries[commit_indices.front()].item->route.node_id;
      MORI_UMBP_WARN("[PoolClient] BatchCommitSlots failed on {}: {}", node_id,
                     commit_status.error_message());
      for (size_t idx : commit_indices) {
        abort_slots.push_back(entries[idx].slot_id);
        (*results)[entries[idx].result_index] = PutEntryOutcome::kFailed;
        entries[idx].failed = true;
      }
    } else {
      for (size_t i = 0; i < commit_indices.size(); ++i) {
        auto idx = commit_indices[i];
        auto& entry = entries[idx];
        if (commit_resp.success(static_cast<int>(i))) {
          CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_PUT_BYTES_TOTAL,
                      MORI_UMBP_METRIC_CLIENT_OUTBOUND_PUT_BYTES_TOTAL_HELP,
                      {{"traffic", "remote"}}, static_cast<double>(entry.item->size));
          (*results)[entry.result_index] = PutEntryOutcome::kSucceeded;
          if (entry.plan.owner_pull)
            owner_pull_bytes_.fetch_add(entry.item->size, std::memory_order_relaxed);
        } else {
          // Peer allocator already logged the reason (SLOT_GONE / PRE_CLEAR).
          abort_slots.push_back(entry.slot_id);
          (*results)[entry.result_index] = PutEntryOutcome::kFailed;
          entry.failed = true;
        }
      }
    }
  }

  AbortRemoteSlots(stub, abort_slots);
}

// ---------------------------------------------------------------------------
//  BatchGet
// ---------------------------------------------------------------------------

bool PoolClient::Get(const std::string& key, void* dst, size_t size) {
  std::vector<std::string> keys{key};
  std::vector<void*> dsts{dst};
  std::vector<size_t> sizes{size};
  auto results = BatchGet(keys, dsts, sizes);
  return !results.empty() && results[0];
}

// Batch each part to reduce lock contention. Transfer tags identify which keys failed.
void PoolClient::ServeLocalGets(const std::vector<std::string>& keys,
                                const std::vector<void*>& dsts, const std::vector<size_t>& sizes,
                                const std::vector<size_t>& indices, std::vector<bool>* results,
                                std::vector<size_t>* missed) {
  // A staged medium may publish a batch in parts; each part's holds go when
  // its copy returns, before the next part is resolved.
  for (std::vector<size_t> part = indices; !part.empty();) {
    part = ServeLocalGetPart(keys, dsts, sizes, part, results, missed);
  }
}

std::vector<size_t> PoolClient::ServeLocalGetPart(const std::vector<std::string>& keys,
                                                  const std::vector<void*>& dsts,
                                                  const std::vector<size_t>& sizes,
                                                  const std::vector<size_t>& indices,
                                                  std::vector<bool>* results,
                                                  std::vector<size_t>* missed) {
  const auto miss = [&](size_t i) {
    if (missed != nullptr) missed->push_back(i);
  };

  std::vector<MediumBackend*> holders;
  std::vector<ResolvedEntry> resolutions;
  std::vector<size_t> later;
  ResolveLocalBatch(
      keys, indices, &holders, &resolutions,
      [&](size_t i) {
        return LocalUserBytes(dsts[i], sizes[i]).loc == mori::io::MemoryLocationType::GPU;
      },
      &later);
  std::vector<char> is_later(later.empty() ? 0 : keys.size(), 0);
  for (size_t i : later) is_later[i] = 1;

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<TransferItem> items;
  std::vector<size_t> local_keys;
  local_keys.reserve(indices.size());
  for (size_t i : indices) {
    if (!later.empty() && is_later[i]) continue;
    MediumBackend* const holder = holders[i];
    if (holder == nullptr) {
      miss(i);
      continue;
    }
    const ResolvedEntry& resolved = resolutions[i];
    // A stored size that disagrees with the requested one is a different
    // object; copying sizes[i] out of a slot sized for something else would
    // read past it.  Look for it elsewhere rather than report a hit.
    if (resolved.size != sizes[i]) {
      MORI_UMBP_WARN("[PoolClient] local Get: size mismatch for key='{}' (wanted {}, got {})",
                     keys[i], sizes[i], resolved.size);
      miss(i);
      continue;
    }
    const size_t before = items.size();
    if (resolved.file_ref.IsFile()) {
      // Zero-copy GDS path: the backend published a file range rather than
      // staged pages, so read it straight into the caller's device buffer and
      // let the planner pick GdsEngine.
      TransferItem item;
      item.src = resolved.file_ref;
      item.dst = LocalUserBytes(dsts[i], sizes[i]);
      item.size = sizes[i];
      items.push_back(std::move(item));
    } else if (!BuildLocalPageTransfers(holder, resolved.pages, resolved.page_size, dsts[i],
                                        sizes[i], /*to_backend=*/false, &items)) {
      // This medium holds the key but publishes no in-process endpoint for its
      // buffers.  Drop what was appended for it -- a half-built key must not
      // ride along in the batch -- and route it instead.
      items.resize(before);
      miss(i);
      continue;
    }
    for (size_t k = before; k < items.size(); ++k) items[k].tag = i;
    local_keys.push_back(i);
  }
  if (items.empty()) return later;

  std::vector<size_t> failed_tags;
  transfer_engine_->Transfer(items, &failed_tags);
  const std::unordered_set<size_t> failed(failed_tags.begin(), failed_tags.end());

  double local_get_bytes = 0.0;
  for (size_t i : local_keys) {
    if (failed.count(i) != 0) {
      // Any failed fragment fails the whole key: the destination now holds a
      // partial object, and reporting a hit would hand the caller bytes it
      // cannot tell are incomplete.
      miss(i);
      continue;
    }
    (*results)[i] = true;
    local_get_bytes += static_cast<double>(sizes[i]);
  }
  if (local_get_bytes > 0.0) {
    CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL_HELP, {{"traffic", "local"}},
                local_get_bytes);
    CountMetric(MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL_HELP, {{"traffic", "local"}},
                local_get_bytes);
  }
  if (std::getenv("UMBP_LOCAL_COPY_TIMING")) {
    const double sec = std::chrono::duration_cast<std::chrono::duration<double>>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    MORI_UMBP_INFO("[LocalCopy] GET keys={} items={} bytes={} elapsed_ms={:.3f} GiB_s={:.2f}",
                   local_keys.size(), items.size(), local_get_bytes, sec * 1000.0,
                   local_get_bytes / (sec > 0 ? sec : 1e-12) / (1024.0 * 1024 * 1024));
  }
  return later;
}

std::vector<size_t> PoolClient::ServeLocalBatchGet(const std::vector<std::string>& keys,
                                                   const std::vector<void*>& dsts,
                                                   const std::vector<size_t>& sizes,
                                                   std::vector<bool>* results) {
  std::vector<size_t> candidates;
  candidates.reserve(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    // Silently skipped here; PartitionBatchGetTargets sees every key and owns
    // the warning, so routing it through both would log each one twice.
    if (sizes[i] == 0) continue;
    candidates.push_back(i);
  }
  std::vector<size_t> missed;
  missed.reserve(candidates.size());
  ServeLocalGets(keys, dsts, sizes, candidates, results, &missed);
  return missed;
}

bool PoolClient::RouteGetsInto(const std::vector<std::string>& keys,
                               const std::vector<size_t>& indices, bool exclude_self,
                               std::vector<std::optional<RouteGetResult>>* routes) {
  if (indices.empty()) return true;
  if (!HasMaster()) return true;

  std::vector<std::string> route_keys;
  route_keys.reserve(indices.size());
  for (size_t i : indices) route_keys.push_back(keys[i]);

  std::unordered_set<std::string> excludes;
  if (exclude_self) excludes.insert(config_.master_config.node_id);

  std::vector<std::optional<RouteGetResult>> answers;
  auto status = master_client_->BatchRouteGet(route_keys, excludes, &answers);
  if (!status.ok()) {
    MORI_UMBP_ERROR("[PoolClient] BatchGet: BatchRouteGet failed: {}", status.error_message());
    return false;
  }
  // A short reply is not an error; the unanswered keys stay nullopt, which the
  // partition reads as "nowhere".
  answers.resize(indices.size());
  for (size_t r = 0; r < indices.size(); ++r) (*routes)[indices[r]] = answers[r];
  return true;
}

void PoolClient::ObserveBatchGetBandwidth(const std::vector<bool>& results,
                                          const std::vector<size_t>& sizes,
                                          const std::vector<std::optional<RouteGetResult>>& routes,
                                          std::chrono::steady_clock::time_point call_start) {
  const double seconds = std::chrono::duration_cast<std::chrono::duration<double>>(
                             std::chrono::steady_clock::now() - call_start)
                             .count();
  if (seconds <= 0.0) return;
  auto split = ComputeBatchBandwidthBytes(results, sizes, routes, config_.master_config.node_id);
  ObserveBatchBandwidth(metric_sink_, split.local, seconds,
                        MORI_UMBP_METRIC_CLIENT_BATCH_GET_BANDWIDTH,
                        MORI_UMBP_METRIC_CLIENT_BATCH_GET_BANDWIDTH_HELP, "local");
  ObserveBatchBandwidth(metric_sink_, split.remote, seconds,
                        MORI_UMBP_METRIC_CLIENT_BATCH_GET_BANDWIDTH,
                        MORI_UMBP_METRIC_CLIENT_BATCH_GET_BANDWIDTH_HELP, "remote");
}

std::vector<bool> PoolClient::BatchGet(const std::vector<std::string>& keys,
                                       const std::vector<void*>& dsts,
                                       const std::vector<size_t>& sizes) {
  const auto call_start = std::chrono::steady_clock::now();
  std::vector<bool> results(keys.size(), false);
  if (keys.size() != dsts.size() || keys.size() != sizes.size()) {
    MORI_UMBP_ERROR("[PoolClient] BatchGet: vector length mismatch");
    return results;
  }
  if (!initialized_) {
    MORI_UMBP_ERROR("[PoolClient] BatchGet: client not initialized");
    return results;
  }

  // Both arms are route-then-partition; they differ only in WHICH keys reach
  // the master and whether an unroutable key may still fall back to a local
  // read.  Left nullopt for anything served locally, which is how
  // ComputeBatchBandwidthBytes already reads a missing route.
  std::vector<std::optional<RouteGetResult>> routes(keys.size());
  const bool local_first = config_.local_first && !registry_.Empty();

  std::vector<size_t> to_route;
  if (local_first) {
    to_route = ServeLocalBatchGet(keys, dsts, sizes, &results);
    if (to_route.empty()) {
      ObserveBatchGetBandwidth(results, sizes, routes, call_start);
      return results;
    }
  } else {
    to_route.resize(keys.size());
    std::iota(to_route.begin(), to_route.end(), 0);
  }

  // A routing failure is not fatal to what is already in hand: under local-first
  // the phase-1 hits stand, since they never depended on this RPC.
  if (RouteGetsInto(keys, to_route, /*exclude_self=*/local_first, &routes)) {
    const BatchGetPlan plan = PartitionBatchGetTargets(
        keys, dsts, sizes, routes, local_first ? LocalFallback::kSkip : LocalFallback::kAllow);
    ExecuteBatchGetPlan(plan, keys, dsts, sizes, &results);
  }

  ObserveBatchGetBandwidth(results, sizes, routes, call_start);
  return results;
}

// ---------------------------------------------------------------------------
//  Ranged batch entry points
// ---------------------------------------------------------------------------

namespace {

// Fills `out` rather than returning a fresh vector: the caller loops over keys
// and one allocation per key adds up on a call carrying thousands of ranges.
void FillReadRanges(const std::vector<void*>& dsts, const std::vector<size_t>& sizes,
                    const std::vector<size_t>& offsets, std::vector<PoolClient::ObjectRange>* out) {
  out->clear();
  out->reserve(dsts.size());
  for (size_t r = 0; r < dsts.size(); ++r) out->push_back({dsts[r], sizes[r], offsets[r]});
}

// Whether a key's ranges tile [0, object_size) in order -- the shape a
// whole-object reader asks for, and the one RangedReadActivity calls "whole".
bool RangesTileObjectInOrder(size_t object_size, const std::vector<size_t>& sizes,
                             const std::vector<size_t>& offsets) {
  size_t cursor = 0;
  for (size_t r = 0; r < sizes.size() && r < offsets.size(); ++r) {
    if (offsets[r] != cursor) return false;
    cursor += sizes[r];
  }
  return cursor == object_size;
}

// Moves a key's ranges onto the window its resolve staged, if it staged only
// part of the object.  False if any range falls outside that window.
bool RebaseRangesOntoCoveredWindow(const ResolvedEntry& resolved,
                                   std::vector<PoolClient::ObjectRange>* ranges) {
  if (resolved.covered_size == 0) return true;
  for (auto& range : *ranges) {
    if (!RebaseRangeOntoWindow(resolved.covered_offset, resolved.covered_size, &range.object_offset,
                               range.size)) {
      return false;
    }
  }
  return true;
}

std::vector<PoolClient::ObjectRange> MakeWriteRanges(const std::vector<const void*>& srcs,
                                                     const std::vector<size_t>& sizes,
                                                     const std::vector<size_t>& offsets) {
  std::vector<PoolClient::ObjectRange> out;
  out.reserve(srcs.size());
  for (size_t r = 0; r < srcs.size(); ++r) {
    out.push_back({const_cast<void*>(srcs[r]), sizes[r], offsets[r]});
  }
  return out;
}

}  // namespace

void PoolClient::ScratchArena::Reset(void* base, size_t bytes, size_t shards, int numa_node) {
  std::lock_guard<std::mutex> lock(mutex_);
  bases_.clear();
  busy_.clear();
  shard_bytes_ = 0;
  base_ = nullptr;
  bytes_ = 0;
  numa_node_ = numa_node;
  if (base == nullptr || bytes == 0 || shards == 0) return;
  base_ = static_cast<char*>(base);
  bytes_ = bytes;

  // Shards are cut on kRangedScratchAlignment so a slice never starts mid-cache
  // line, and a count that would leave a shard smaller than one alignment unit
  // collapses back to a single arena rather than producing unusable slivers.
  size_t shard = (bytes / shards) & ~(kRangedScratchAlignment - 1);
  if (shard == 0) {
    shard = bytes;
    shards = 1;
  }
  shard_bytes_ = shard;
  bases_.reserve(shards);
  busy_.assign(shards, 0);
  for (size_t i = 0; i < shards; ++i) bases_.push_back(static_cast<char*>(base) + i * shard);
}

PoolClient::ScratchArena::Lease PoolClient::ScratchArena::Acquire() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (bases_.empty()) return Lease{};
  // Uncontended: nothing is queued, so nobody can be jumped.
  if (waiters_.empty()) {
    for (size_t i = 0; i < busy_.size(); ++i) {
      if (busy_[i] == 0) {
        busy_[i] = 1;
        return Lease{this, i, 1, bases_[i]};
      }
    }
  }
  size_t index = bases_.size();
  const uint64_t ticket = next_ticket_++;
  waiters_.emplace_back(ticket, false);
  cv_.wait(lock, [&] {
    for (const auto& [t, exclusive] : waiters_) {
      if (t >= ticket) break;
      if (exclusive) return false;  // an exclusive waiter got here first
    }
    for (size_t i = 0; i < busy_.size(); ++i) {
      if (busy_[i] == 0) {
        index = i;
        return true;
      }
    }
    return false;
  });
  Forget(ticket);
  busy_[index] = 1;
  return Lease{this, index, 1, bases_[index]};
}

PoolClient::ScratchArena::Lease PoolClient::ScratchArena::AcquireAll() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (bases_.empty()) return Lease{};
  // Queue first, so later arrivals stop being admitted and the shards held by
  // earlier ones can drain.  Waiting to be the OLDEST waiter -- not merely the
  // oldest exclusive one -- is what stops a stream of exclusives from stepping
  // over a shard waiter that was already queued.
  const uint64_t ticket = next_ticket_++;
  waiters_.emplace_back(ticket, true);
  cv_.wait(lock, [&] {
    return waiters_.front().first == ticket &&
           std::all_of(busy_.begin(), busy_.end(), [](uint8_t b) { return b == 0; });
  });
  Forget(ticket);
  std::fill(busy_.begin(), busy_.end(), 1);
  return Lease{this, 0, busy_.size(), bases_[0]};
}

void PoolClient::ScratchArena::Forget(uint64_t ticket) {
  for (auto it = waiters_.begin(); it != waiters_.end(); ++it) {
    if (it->first == ticket) {
      waiters_.erase(it);
      return;
    }
  }
}

void PoolClient::ScratchArena::Release(size_t index, size_t count) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index >= busy_.size()) return;
    const size_t end = std::min(busy_.size(), index + count);
    for (size_t i = index; i < end; ++i) busy_[i] = 0;
  }
  // notify_all: waking one waiter may wake the wrong kind.
  cv_.notify_all();
}

// Route-first excludes this node, so local keys must still be served by the local phase.
bool PoolClient::RouteAllRangesUpFront(const std::vector<std::string>& keys, double* route_sink,
                                       std::vector<std::optional<RouteGetResult>>* preroutes) {
  if (!HasMaster()) {
    // Nothing to pre-route; phase 2 will find every miss unroutable, which on a
    // single node is the correct answer rather than a degraded one.
    preroutes->assign(keys.size(), std::nullopt);
    return true;
  }
  std::unordered_set<std::string> excludes{config_.master_config.node_id};
  PhaseTimer route_timer(route_sink);
  auto status = master_client_->BatchRouteGet(keys, excludes, preroutes);
  if (!status.ok()) {
    MORI_UMBP_ERROR("[PoolClient] BatchGetRanges: BatchRouteGet failed: {}",
                    status.error_message());
    return false;
  }
  preroutes->resize(keys.size());
  return true;
}

bool PoolClient::RouteMissedRanges(const std::vector<std::string>& route_keys,
                                   const std::vector<size_t>& missed,
                                   const std::vector<std::optional<RouteGetResult>>& preroutes,
                                   double* route_sink,
                                   std::vector<std::optional<RouteGetResult>>* routes) {
  if (!HasMaster()) {
    routes->assign(route_keys.size(), std::nullopt);
    return true;
  }
  if (!config_.local_first) {
    routes->reserve(missed.size());
    for (size_t index : missed) routes->push_back(preroutes[index]);
  } else {
    std::unordered_set<std::string> excludes{config_.master_config.node_id};
    PhaseTimer route_timer(route_sink);
    auto status = master_client_->BatchRouteGet(route_keys, excludes, routes);
    if (!status.ok()) {
      MORI_UMBP_ERROR("[PoolClient] BatchGetRanges: BatchRouteGet failed: {}",
                      status.error_message());
      return false;
    }
  }
  routes->resize(route_keys.size());
  return true;
}

std::optional<bool> PoolClient::TryPagedGather(std::vector<size_t>& candidates,
                                               const std::vector<MediumBackend*>& holders,
                                               const std::vector<ResolvedEntry>& resolved,
                                               const std::vector<std::vector<void*>>& dsts,
                                               const std::vector<std::vector<size_t>>& sizes,
                                               const std::vector<std::vector<size_t>>& offsets,
                                               double* copy_seconds) {
  auto* backend = holders[candidates.front()];
  if (!backend || backend->Tier() != TierType::DRAM) return std::nullopt;
  // ResolvedEntry::hold pins source pages. As on the normal transfer path,
  // callers keep destination buffers registered and alive until completion.
  // DRAM hits supply complete, pinned page lists at the backend's fixed page size.
  if (!std::all_of(candidates.begin(), candidates.end(), [&](size_t i) {
        return holders[i] == backend &&
               RangesAreDisjointAndInBounds(resolved[i].size, sizes[i], offsets[i]);
      }))
    return std::nullopt;

  int device = -1;
  for (size_t i : candidates) {
    for (size_t j = 0; j < sizes[i].size(); ++j) {
      if (sizes[i][j] == 0) continue;
      const int destination_device = SourceDeviceFor(dsts[i][j], sizes[i][j]);
      if (destination_device < 0) return std::nullopt;
      if (device < 0) device = destination_device;
      if (device != destination_device) return std::nullopt;
    }
  }
  return platform_->CopyPagedRanges(*backend, candidates, resolved, dsts, sizes, offsets, device,
                                    copy_seconds);
}

std::vector<bool> PoolClient::BatchGetRanges(const std::vector<std::string>& keys,
                                             const std::vector<std::vector<void*>>& dsts,
                                             const std::vector<std::vector<size_t>>& sizes,
                                             const std::vector<std::vector<size_t>>& src_offsets) {
  RangedFollowers followers;
  std::vector<bool> results = BatchGetRangesImpl(
      keys, dsts, sizes, src_offsets, config_.remote_single_flight ? &followers : nullptr);
  // After the call above has returned: its arena lease is released and its own
  // episodes are finished, so waiting here cannot hold up the call we wait on.
  if (!followers.indices.empty()) {
    ServeRangedFollowers(keys, dsts, sizes, src_offsets, followers, &results);
  }
  return results;
}

std::vector<bool> PoolClient::BatchGetRangesImpl(
    const std::vector<std::string>& keys, const std::vector<std::vector<void*>>& dsts,
    const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& src_offsets, RangedFollowers* followers) {
  const size_t n = keys.size();
  std::vector<bool> results(n, false);
  if (!initialized_ || n == 0 || !RangeBatchShapeValid(n, dsts, sizes, src_offsets)) {
    return results;
  }

  // Observed at scope exit for whichever phases ran; see ScopedBatchBandwidth.
  double local_bytes = 0.0;
  double remote_bytes = 0.0;
  ScopedBatchBandwidth bandwidth(metric_sink_, MORI_UMBP_METRIC_CLIENT_BATCH_GET_RANGES_BANDWIDTH,
                                 MORI_UMBP_METRIC_CLIENT_BATCH_GET_RANGES_BANDWIDTH_HELP,
                                 local_bytes, remote_bytes);

  // Sub-timers.  `dbg` is null when disabled, which makes every PhaseTimer inert.
  const bool ranged_debug = RangedDebugEnabled();
  RangedPhases phases;
  phases.keys = n;
  if (ranged_debug && n > 0) phases.key0 = &keys[0];
  RangedPhases* dbg = ranged_debug ? &phases : nullptr;
  ScopedRangedReport ranged_report("get", phases, ranged_debug, local_bytes, remote_bytes);

  // Aggregate counters per batch to avoid taking AddCounter's lock for every key.
  double local_get_bytes = 0.0;
  auto record_local_get = [&](size_t index) {
    local_get_bytes +=
        static_cast<double>(std::accumulate(sizes[index].begin(), sizes[index].end(), size_t{0}));
  };
  auto flush_local_get_bytes = [&] {
    if (local_get_bytes == 0.0) return;
    local_bytes += local_get_bytes;
    CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL_HELP, {{"traffic", "local"}},
                local_get_bytes);
    CountMetric(MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL_HELP, {{"traffic", "local"}},
                local_get_bytes);
    local_get_bytes = 0.0;
  };
  // Declared after ScopedBatchBandwidth and ScopedRangedReport, so it runs
  // BEFORE either of them reads local_bytes.
  ScopeExit flush_guard{flush_local_get_bytes};

  // ---- Phase 0: the route-first arm (local_first = false) ----
  std::vector<std::optional<RouteGetResult>> preroutes;
  if (!config_.local_first &&
      !RouteAllRangesUpFront(keys, dbg ? &dbg->route : nullptr, &preroutes)) {
    return results;
  }

  // Build complete keys before submitting each local part and tag by key so failed walks cannot
  // leak partial transfers.
  std::vector<TransferItem> key_items;
  std::vector<size_t> local_keys;
  std::vector<uint8_t> local_key_whole;  // parallel to local_keys
  std::vector<size_t> missed;
  missed.reserve(n);
  std::vector<ObjectRange> key_ranges;

  // A key that asked for no ranges is never resolved -- there is nothing to
  // serve it from, and it stays false either way.
  std::vector<size_t> candidates;
  candidates.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (!sizes[i].empty()) candidates.push_back(i);
  }
  // What each key will touch, so SSD stages one layer group, not the whole
  // object once per group (design-ssd-ranged-io.md D1).
  std::vector<ObjectExtent> extents(n);
  for (size_t i : candidates) extents[i] = ReadExtent(sizes[i], src_offsets[i]);
  // A staged medium may publish the batch in parts: each part is planned and
  // copied, and its holds dropped, before the next part is resolved.
  while (!candidates.empty()) {
    std::vector<MediumBackend*> holders;
    std::vector<ResolvedEntry> resolutions;
    std::vector<size_t> later;
    {
      PhaseTimer resolve_timer(dbg ? &dbg->resolve : nullptr);
      ResolveLocalBatch(
          keys, candidates, &holders, &resolutions,
          [&](size_t i) {
            // One key's ranges normally share a caller allocation, but nothing
            // guarantees it; a single host range makes the whole key unservable
            // from a file ref, so require all of them.
            const std::vector<void*>& key_dsts = dsts[i];
            for (size_t r = 0; r < key_dsts.size(); ++r) {
              if (LocalUserBytes(key_dsts[r], sizes[i][r]).loc != mori::io::MemoryLocationType::GPU)
                return false;
            }
            return !key_dsts.empty();
          },
          &later, &extents);
    }

    static const bool fused_paged_gather = RangedDebugEnvFlag("UMBP_FUSED_PAGED_GATHER", false);
    auto gathered = fused_paged_gather && later.empty() ? candidates : std::vector<size_t>{};
    std::optional<bool> copied;
    if (fused_paged_gather && later.empty()) {
      PhaseTimer build_timer(dbg ? &dbg->build : nullptr);
      double copy_seconds = 0.0;
      copied = TryPagedGather(gathered, holders, resolutions, dsts, sizes, src_offsets,
                              dbg ? &copy_seconds : nullptr);
      if (dbg != nullptr) {
        dbg->build -= copy_seconds;
        dbg->xfer += copy_seconds;
      }
    }
    // No value means fallback; an attempted copy settles only its gathered keys.
    if (copied.has_value()) {
      // A fused attempt requires all candidates to be resolved local hits.
      if (dbg != nullptr && dbg->object_size == 0)
        dbg->object_size = resolutions[candidates.front()].size;
      if (*copied) {
        for (size_t i : gathered) {
          results[i] = true;
          record_local_get(i);
        }
        if (dbg != nullptr) dbg->local_keys += gathered.size();
      }
      if (gathered.size() == candidates.size()) break;
    }
    std::vector<char> skip(later.empty() && !copied.has_value() ? 0 : n, 0);
    for (size_t i : later) skip[i] = 1;
    if (copied.has_value()) {
      for (size_t i : gathered) skip[i] = 1;
    }

    // The range count is a reservation hint for buffered engines; HBM builds
    // plans directly and ignores it.
    size_t range_total = 0;
    for (size_t i : candidates) range_total += sizes[i].size();
    auto plan_builder = transfer_engine_->CreatePlanBuilder(range_total);
    size_t local_item_count = 0;
    local_keys.clear();
    local_key_whole.clear();
    for (size_t i : candidates) {
      if (results[i]) continue;
      if (!skip.empty() && skip[i]) continue;

      MediumBackend* const holder = holders[i];
      const ResolvedEntry& resolved = resolutions[i];
      if (holder == nullptr) {
        missed.push_back(i);
        continue;
      }
      // The get API takes no object_sizes; the resolved entry is where the true
      // stored size becomes known.  First hit labels the call.
      if (dbg != nullptr && dbg->object_size == 0) {
        dbg->object_size = static_cast<size_t>(resolved.size);
      }
      if (!RangesAreDisjointAndInBounds(static_cast<size_t>(resolved.size), sizes[i],
                                        src_offsets[i])) {
        MORI_UMBP_ERROR("[PoolClient] BatchGetRanges: invalid local ranges for key='{}' size={}",
                        keys[i], resolved.size);
        continue;  // a caller bug, not a miss — do not go looking for a replica
      }
      key_items.clear();
      bool built = false;
      {
        PhaseTimer build_timer(dbg ? &dbg->build : nullptr);
        // Refilled per key rather than returned fresh: one allocation for the
        // call instead of one per key.
        FillReadRanges(dsts[i], sizes[i], src_offsets[i], &key_ranges);
        if (resolved.file_ref.IsFile()) {
          built =
              BuildLocalFileRangeTransfers(resolved.file_ref, key_ranges, /*tag=*/i, &key_items);
        } else if (!RebaseRangesOntoCoveredWindow(resolved, &key_ranges)) {
          MORI_UMBP_ERROR(
              "[PoolClient] BatchGetRanges: key='{}' staged [{}, +{}) does not cover its ranges",
              keys[i], resolved.covered_offset, resolved.covered_size);
          built = false;
        } else {
          // The pages tile the staged window (the whole object, or its extent).
          const uint64_t staged_size =
              resolved.covered_size != 0 ? resolved.covered_size : resolved.size;
          built = BuildLocalRangeTransfers(holder, resolved.pages, resolved.page_size, staged_size,
                                           key_ranges, /*to_backend=*/false,
                                           /*tag=*/i, &key_items, dbg ? &dbg->classify : nullptr);
        }
      }
      if (!built) {
        // Held but not readable in-process: look elsewhere, as the local get
        // path does on a size mismatch.
        missed.push_back(i);
        continue;
      }
      {
        PhaseTimer xfer_timer(dbg ? &dbg->xfer : nullptr);
        PhaseTimer plan_timer(dbg ? &dbg->xfer_plan : nullptr);
        for (const auto& item : key_items) plan_builder->Add(item);
      }
      local_item_count += key_items.size();
      local_keys.push_back(i);
      local_key_whole.push_back(
          RangesTileObjectInOrder(static_cast<size_t>(resolved.size), sizes[i], src_offsets[i])
              ? 1
              : 0);
    }
    if (dbg != nullptr) dbg->items += local_item_count;
    if (local_item_count != 0) {
      std::vector<size_t> failed_tags;
      {
        PhaseTimer xfer_timer(dbg ? &dbg->xfer : nullptr);
        TransferEngine::StepTiming steps;
        if (dbg != nullptr) steps = {&dbg->xfer_plan, &dbg->xfer_submit, &dbg->xfer_wait};
        TransferPlanSet planned;
        {
          PhaseTimer plan_timer(dbg ? &dbg->xfer_plan : nullptr);
          planned = plan_builder->Finish();
        }
        transfer_engine_->Transfer(std::move(planned), &failed_tags,
                                   dbg != nullptr ? &steps : nullptr);
      }
      const std::unordered_set<size_t> failed(failed_tags.begin(), failed_tags.end());
      uint64_t whole = 0;
      uint64_t partial = 0;
      for (size_t k = 0; k < local_keys.size(); ++k) {
        const size_t i = local_keys[k];
        if (failed.count(i) != 0) continue;
        results[i] = true;
        record_local_get(i);
        if (local_key_whole[k] != 0) {
          ++whole;
        } else {
          ++partial;
        }
        if (dbg != nullptr) dbg->local_keys += 1;
      }
      if (whole != 0) ranged_read_stats_.local_whole.fetch_add(whole, std::memory_order_relaxed);
      if (partial != 0) {
        ranged_read_stats_.local_partial.fetch_add(partial, std::memory_order_relaxed);
      }
    }
    candidates = std::move(later);
  }
  if (dbg != nullptr) {
    // Classification is timed inside the build window, so subtract it out to
    // keep the phases disjoint and `other` meaningful.
    dbg->build -= dbg->classify;
  }
  if (dbg != nullptr) dbg->remote_keys = missed.size();
  if (missed.empty()) return results;

  // No master, no remote phase: nothing can route these keys anywhere, so a
  // local miss is the final answer (the same disposition BatchGet takes).
  // Returning here rather than falling into the arena check matters because an
  // embedded deployment allocates no arena -- without this, every ordinary
  // cache miss would report itself as a scratch-arena error.
  if (!HasMaster()) return results;

  // ---- Phase 2a: straight into the caller's ranges ----
  //
  // Over the fabric a registered range is itself an endpoint: remote HBM is
  // read into it in one copy, and a host-resident tier is pushed into it by
  // its owner. Strict mode only, where the arena's remote leg has no other
  // transport to ride. What does not qualify keeps the arena path below.
  // Whole objects in many small pieces go through the read stage first, when
  // this node has one.
  if (FabricStrict()) {
    if (read_stage_ != nullptr) {
      missed = GetRangesStaged(keys, dsts, sizes, src_offsets, missed, preroutes, &results,
                               &remote_bytes);
      if (missed.empty()) return results;
    }
    missed =
        GetRangesDirect(keys, dsts, sizes, src_offsets, missed, preroutes, &results, &remote_bytes);
    if (missed.empty()) return results;
  }

  // ---- Phase 2: the rest, through the GET scratch arena ----
  //
  // Only the requested spans cross the wire, packed back-to-back into the
  // arena.  A layer-wise reader asks for one layer group out of many, so
  // fetching the whole object would move an order of magnitude more bytes than
  // it uses, and would do it on the first group -- the one the caller cannot
  // overlap with anything.  Packing spans instead also multiplies how many keys
  // fit in one arena round by the same factor.
  //
  // GET has its own arena, so it overlaps a concurrent remote PUT (which uses
  // the separate PUT arena).  Sizing below is against ONE SHARD, not the whole
  // buffer: a unit that fits the buffer but not a shard would never get a slice.
  const void* caller_buffer = nullptr;
  for (size_t index : missed) {
    if (!dsts[index].empty()) {
      caller_buffer = dsts[index].front();
      break;
    }
  }
  ScratchArena* const arena = RangedArenaFor(/*get=*/true, caller_buffer);
  char* const scratch_all = arena != nullptr ? arena->Base() : nullptr;
  if (scratch_all == nullptr || arena->ShardBytes() == 0 ||
      !FindRegisteredMemory(scratch_all, arena->Bytes()).has_value()) {
    MORI_UMBP_ERROR("[PoolClient] BatchGetRanges: ranged scratch is absent or not registered");
    return results;
  }
  // Sharding must not change WHAT a call can do, only how many calls overlap.
  // A shard-sized arena breaks two things, so either sends the call down the
  // exclusive whole-arena path:
  //   * a span wider than a shard is unservable, though it was servable before;
  //   * a key whose spans total more than a shard gets SPLIT across units, and a
  //     split unit is never holds_whole_object -- silently losing the
  //     whole-object medium bypass and the locality install.
  //
  // Asked PER KEY and OR'd, never as a batch-wide maximum.  A key too big for
  // even the full arena is no better off exclusive, so it must not answer for
  // the others: taking the max let one such key veto exclusivity for a
  // batch-mate that needed it and would have fitted.
  const size_t shard_bytes = arena->ShardBytes();
  const size_t full_bytes = arena->Bytes();
  bool exclusive_arena = false;
  for (size_t index : missed) {
    size_t key_total = 0;
    size_t widest_span = 0;
    for (size_t span_bytes : sizes[index]) {
      widest_span = std::max(widest_span, span_bytes);
      key_total += span_bytes;
    }
    const bool span_needs_full = widest_span > shard_bytes && widest_span <= full_bytes;
    const bool total_needs_full = key_total > shard_bytes && key_total <= full_bytes;
    if (span_needs_full || total_needs_full) {
      exclusive_arena = true;
      break;
    }
  }
  const size_t scratch_size = exclusive_arena ? full_bytes : shard_bytes;

  // Routing is a master RPC that never touches the arena, so it runs before a
  // shard is taken rather than holding every other arena user behind it.
  std::vector<std::string> route_keys;
  route_keys.reserve(missed.size());
  for (size_t index : missed) route_keys.push_back(keys[index]);
  std::vector<std::optional<RouteGetResult>> routes;
  if (!RouteMissedRanges(route_keys, missed, preroutes, dbg ? &dbg->route : nullptr, &routes)) {
    return results;
  }

  // Fetch registered pages including SSD staging pages, splitting keys between spans when a unit
  // fills.
  std::vector<RangeFetchUnit> units;
  units.reserve(missed.size());

  for (size_t r = 0; r < missed.size(); ++r) {
    const size_t original = missed[r];
    if (!routes[r].has_value()) continue;  // genuinely nowhere in the cluster
    const auto& route = *routes[r];
    const size_t object_size = static_cast<size_t>(route.size);
    if (route.node_id == config_.master_config.node_id || route.size == 0 ||
        route.size > std::numeric_limits<size_t>::max() ||
        !RangesAreDisjointAndInBounds(object_size, sizes[original], src_offsets[original])) {
      MORI_UMBP_ERROR("[PoolClient] BatchGetRanges: invalid route/ranges for key='{}' size={}",
                      keys[original], route.size);
      continue;
    }

    // Built aside and only spliced in once the WHOLE key has been laid out.  A
    // key can need several units, and a later range that cannot be served must
    // discard the earlier ones too -- committing them would fetch part of the
    // key and still report it whole, which the caller cannot detect.
    std::vector<RangeFetchUnit> key_units;
    RangeFetchUnit unit;
    unit.original = original;
    unit.object_size = object_size;
    unit.route = routes[r];
    // Ascending and gapless from byte 0 is what makes the arena slice equal the
    // object; a split breaks it because no single slice then holds everything.
    bool ascending_from_zero = true;
    bool split = false;
    bool servable = true;
    size_t cursor = 0;
    for (size_t j = 0; j < sizes[original].size(); ++j) {
      const size_t span_bytes = sizes[original][j];
      if (span_bytes > scratch_size) {
        MORI_UMBP_ERROR(
            "[PoolClient] BatchGetRanges: range exceeds ranged scratch key='{}' range={} "
            "scratch={}",
            keys[original], span_bytes, scratch_size);
        servable = false;
        break;
      }
      if (src_offsets[original][j] != cursor) ascending_from_zero = false;
      cursor += span_bytes;
      if (unit.bytes + span_bytes > scratch_size) {
        split = true;
        key_units.push_back(std::move(unit));
        unit = RangeFetchUnit{};
        unit.original = original;
        unit.object_size = object_size;
        unit.route = routes[r];
      }
      // The copy-out list stays one entry per caller range -- each has its own
      // buffer -- but the FETCH list does not have to.  Consecutive layers are
      // consecutive bytes of the object, and the arena packs them in the same
      // order, so a whole layer group is one contiguous read.
      //
      // The engine's planner would coalesce these too, but only after sorting
      // and bucketing every one of them: a 61-range whole-object read would
      // build 61 TransferItems per key just to merge them back into one.  That
      // CPU is invisible next to a multi-MiB object and very visible next to a
      // small one, so the merge happens here instead.
      unit.packed.push_back(
          ObjectRange{.user = dsts[original][j], .size = span_bytes, .object_offset = unit.bytes});
      if (!unit.spans.empty() &&
          unit.spans.back().object_offset + unit.spans.back().size == src_offsets[original][j]) {
        unit.spans.back().size += span_bytes;
      } else {
        unit.spans.push_back(
            ByteSpan{.object_offset = src_offsets[original][j], .size = span_bytes});
      }
      unit.bytes += span_bytes;
    }
    if (!servable) continue;  // key stays false; none of its units are queued
    if (!unit.spans.empty()) {
      unit.holds_whole_object = !split && ascending_from_zero && unit.bytes == object_size;
      key_units.push_back(std::move(unit));
    }
    units.insert(units.end(), std::make_move_iterator(key_units.begin()),
                 std::make_move_iterator(key_units.end()));
  }
  if (units.empty()) return results;

  // A key served by several units only succeeds if every one of them does.
  std::unordered_map<size_t, bool> unit_ok;
  for (const auto& unit : units) unit_ok.emplace(unit.original, true);

  // Single-flight: a whole-object unit another call is already pulling (or that
  // has landed locally since phase 1) is left to ServeRangedFollowers instead
  // of being pulled a second time.  Whatever this call leads is finished once
  // its slots are committed, and on every exit after this point.
  LedEpisodes led;
  ScopeExit finish_led{[this, &led] { FinishRemoteEpisodes(&led); }};
  if (followers != nullptr && CacheRemoteRangeFetchesMode() != CacheRemoteRangeFetches::kNone &&
      CanInstallLocally()) {
    ClaimRemoteFetches(keys, &units, &unit_ok, &led, followers);
  }

  // Whole-object units skip the arena entirely when a slot can be had; what
  // comes back is everything that still needs one.
  {
    PhaseTimer medium_timer(dbg ? &dbg->rmt_medium : nullptr);
    units = ServeWholeObjectUnitsFromMedium(keys, std::move(units), &unit_ok, &remote_bytes);
  }
  // Committed or given up: either way the joiners can stop waiting now, before
  // this call spends time on its arena units.
  FinishRemoteEpisodes(&led);
  if (units.empty()) {
    for (const auto& [original, ok] : unit_ok) results[original] = ok;
    return results;
  }

  // Only arena users wait, and only for a free SHARD; the local hits above were
  // fully concurrent, and so were the routing RPC and the slot-served units.
  ScratchArena::Lease scratch_lease;
  {
    PhaseTimer lock_timer(dbg ? &dbg->lock : nullptr);
    scratch_lease = exclusive_arena ? arena->AcquireAll() : arena->Acquire();
  }
  char* const scratch_base = scratch_lease.base();
  // The arena described ONCE, by its registered base.  Plans key on (src base,
  // dst base), so a per-unit slice ref made every unit x destination pair its
  // own single-segment plan (~8k of them for a layer-wise load).
  const auto [arena_ref, arena_base] = UserBufferRef(scratch_base, scratch_size);

  // Pack as many units into the arena as fit, fetch that group, then repeat.
  // Units are 64 B apart so two concurrently-filled slices never share a cache
  // line; spans WITHIN a unit are exactly packed, which is what lets a group of
  // adjacent layer ranges coalesce into a single wire segment.
  PhaseTimer remote_timer(dbg ? &dbg->remote : nullptr);
  RemoteLegSinks leg;
  if (dbg != nullptr) {
    // Designated, not positional: a short positional list leaves the tail null
    // and those timers silently read 0.0%, which looks like "phase is free".
    leg = {.items = &dbg->rmt_items,
           .plans = &dbg->rmt_plans,
           .bounce = &dbg->rmt_bounce,
           .resolve = &dbg->rmt_resolve,
           .build = &dbg->rmt_build,
           .build_items = &dbg->rmt_bld_items,
           .build_plan = &dbg->rmt_bld_plan,
           .build_post = &dbg->rmt_bld_post,
           .peer = &dbg->rmt_peer,
           .decode = &dbg->rmt_decode,
           .final_ = &dbg->rmt_final,
           .check = &dbg->rmt_check,
           .wait = &dbg->rmt_wait};
  }
  ScopedRemoteLeg leg_scope(dbg ? &leg : nullptr);
  uint64_t whole_fetches = 0;
  uint64_t whole_bytes = 0;
  uint64_t partial_fetches = 0;
  uint64_t partial_bytes = 0;
  uint64_t copied_from_arena = 0;
  uint64_t prefetch_queued = 0;
  size_t pos = 0;
  while (pos < units.size()) {
    std::vector<size_t> scratch_offsets;
    size_t cursor = 0;
    size_t end = pos;
    for (; end < units.size(); ++end) {
      size_t aligned = 0;
      if (!AlignUpChecked(cursor, kRangedScratchAlignment, &aligned) ||
          aligned > scratch_size - units[end].bytes) {
        break;
      }
      scratch_offsets.push_back(aligned);
      cursor = aligned + units[end].bytes;
    }
    // Unit sizing already caps every unit at scratch_size, so the first one
    // always fits and this loop always advances.
    const size_t count = end - pos;

    PhaseTimer sub_timer(dbg ? &dbg->rmt_sub : nullptr);
    std::vector<std::string> sub_keys;
    std::vector<void*> sub_dsts;
    std::vector<size_t> sub_object_sizes;
    std::vector<size_t> sub_bytes;
    std::vector<const std::vector<ByteSpan>*> sub_spans;
    std::vector<std::optional<RouteGetResult>> sub_routes;
    sub_keys.reserve(count);
    sub_dsts.reserve(count);
    sub_object_sizes.reserve(count);
    sub_bytes.reserve(count);
    sub_spans.reserve(count);
    sub_routes.reserve(count);
    for (size_t j = 0; j < count; ++j) {
      const auto& unit = units[pos + j];
      sub_keys.push_back(keys[unit.original]);
      sub_dsts.push_back(scratch_base + scratch_offsets[j]);
      sub_object_sizes.push_back(unit.object_size);
      sub_bytes.push_back(unit.bytes);
      sub_spans.push_back(&unit.spans);
      sub_routes.push_back(unit.route);
    }

    std::vector<bool> fetched(count, false);
    BatchGetPlan plan = PartitionBatchGetRangeTargets(sub_keys, sub_dsts, sub_object_sizes,
                                                      sub_bytes, sub_spans, sub_routes);
    sub_timer.Stop();
    // Disable generic re-caching because the ranged path handles whole and partial units
    // separately.
    ExecuteRemoteBatchGetPlan(plan, &fetched, /*recache_remote=*/false);

    // Scatter EVERY fetched unit out of the arena with ONE transfer, for the
    // same reason the put side assembles with one (see BatchPutRanges): a
    // per-unit CopyContiguousToRanges is a blocking Transfer each, and the
    // launch + synchronize dominates the copy at these object sizes.
    PhaseTimer items_build_timer(dbg ? &dbg->rmt_items_build : nullptr);
    std::vector<TransferItem> scatter_items;
    std::vector<size_t> scatter_tag_to_j;
    // By RANGES, not units: a unit carries every range it packed, so reserving
    // `count` left a ~7k-element vector to grow itself from ~500.
    size_t scatter_range_total = 0;
    for (size_t j = 0; j < count; ++j) scatter_range_total += units[pos + j].packed.size();
    scatter_items.reserve(scatter_range_total);
    scatter_tag_to_j.reserve(count);
    for (size_t j = 0; j < count; ++j) {
      if (!fetched[j]) continue;
      const auto& unit = units[pos + j];
      const size_t tag = scatter_tag_to_j.size();
      if (!BuildContiguousToRangesItems(arena_ref, arena_base + scratch_offsets[j], unit.bytes,
                                        unit.packed, tag, &scatter_items)) {
        continue;
      }
      scatter_tag_to_j.push_back(j);
    }
    items_build_timer.Stop();
    std::unordered_set<size_t> scatter_failed;
    if (!scatter_items.empty()) {
      PhaseTimer scatter_timer(dbg ? &dbg->rmt_scatter : nullptr);
      std::vector<size_t> failed_tags;
      TransferEngine::StepTiming steps;
      if (dbg != nullptr) {
        steps = {&dbg->scat_plan, &dbg->scat_submit, &dbg->scat_wait};
        dbg->scat_items += scatter_items.size();
      }
      transfer_engine_->Transfer(scatter_items, &failed_tags, dbg != nullptr ? &steps : nullptr);
      for (size_t tag : failed_tags) {
        if (tag < scatter_tag_to_j.size()) scatter_failed.insert(scatter_tag_to_j[tag]);
      }
    }
    std::unordered_set<size_t> scattered(scatter_tag_to_j.begin(), scatter_tag_to_j.end());

    for (size_t j = 0; j < count; ++j) {
      const auto& unit = units[pos + j];
      if (!fetched[j]) {
        unit_ok[unit.original] = false;
        continue;
      }
      if (unit.holds_whole_object) {
        ++whole_fetches;
        whole_bytes += unit.bytes;
      } else {
        ++partial_fetches;
        partial_bytes += unit.bytes;
      }
      if (scattered.count(j) == 0 || scatter_failed.count(j) != 0) {
        unit_ok[unit.original] = false;
        continue;
      }
      remote_bytes += static_cast<double>(unit.bytes);

      // Make the NEXT read of this key local.  Two ways, and exactly one of
      // them applies:
      //   * the arena slice already IS the whole object -> install it from
      //     there, which costs one local copy and nothing on the wire.  Only
      //     units the medium could not give a slot to reach this;
      //   * it is not -> ask the background worker to pull the object.
      // Installing from the arena has to happen now, before the next sub-batch
      // reuses this slice.
      PhaseTimer install_timer(dbg ? &dbg->rmt_install : nullptr);
      if (unit.holds_whole_object) {
        if (MaybeInstallCompleteArenaObject(sub_keys[j], sub_dsts[j], unit.object_size)) {
          ++copied_from_arena;
        }
      } else if (MaybePrefetchWholeObject(sub_keys[j], unit.object_size, *unit.route)) {
        ++prefetch_queued;
      }
    }
    pos = end;
  }

  auto& stats = ranged_read_stats_;
  stats.remote_whole.fetch_add(whole_fetches, std::memory_order_relaxed);
  stats.remote_whole_bytes.fetch_add(whole_bytes, std::memory_order_relaxed);
  stats.remote_partial.fetch_add(partial_fetches, std::memory_order_relaxed);
  stats.remote_partial_bytes.fetch_add(partial_bytes, std::memory_order_relaxed);
  stats.copied_from_arena.fetch_add(copied_from_arena, std::memory_order_relaxed);
  stats.prefetch_queued.fetch_add(prefetch_queued, std::memory_order_relaxed);

  for (const auto& [original, ok] : unit_ok) results[original] = ok;
  return results;
}

std::vector<bool> PoolClient::BatchPutRanges(const std::vector<std::string>& keys,
                                             const std::vector<size_t>& object_sizes,
                                             const std::vector<std::vector<const void*>>& srcs,
                                             const std::vector<std::vector<size_t>>& sizes,
                                             const std::vector<std::vector<size_t>>& dst_offsets,
                                             const KeyClasses* classes) {
  const size_t n = keys.size();
  std::vector<bool> results(n, false);
  if (!initialized_ || n == 0 || object_sizes.size() != n ||
      !RangeBatchShapeValid(n, srcs, sizes, dst_offsets)) {
    return results;
  }
  if (classes != nullptr && !classes->Fits(n)) {
    MORI_UMBP_ERROR("[PoolClient] BatchPutRanges: {} tags for {} keys of pool '{}'",
                    classes->tags.size(), n, classes->pool);
    return results;
  }
  const std::string* const rule_pool = RulePoolOf(classes);

  // Observed at scope exit for whichever phases ran; see ScopedBatchBandwidth.
  double local_bytes = 0.0;
  double remote_bytes = 0.0;
  ScopedBatchBandwidth bandwidth(metric_sink_, MORI_UMBP_METRIC_CLIENT_BATCH_PUT_RANGES_BANDWIDTH,
                                 MORI_UMBP_METRIC_CLIENT_BATCH_PUT_RANGES_BANDWIDTH_HELP,
                                 local_bytes, remote_bytes);

  const bool ranged_debug = RangedDebugEnabled();
  RangedPhases phases;
  phases.keys = n;
  if (ranged_debug && n > 0) {
    phases.key0 = &keys[0];
    phases.object_size = object_sizes[0];
  }
  RangedPhases* dbg = ranged_debug ? &phases : nullptr;
  ScopedRangedReport ranged_report("put", phases, ranged_debug, local_bytes, remote_bytes);

  // A put must account for every byte of the object it commits, so the ranges
  // have to tile it — being merely disjoint and in bounds would leave gaps of
  // whatever the slot happened to hold.
  std::vector<size_t> valid;
  std::vector<std::string> route_keys;
  std::vector<uint64_t> route_sizes;
  valid.reserve(n);
  route_keys.reserve(n);
  route_sizes.reserve(n);
  auto validate_timer = std::make_unique<PhaseTimer>(dbg ? &dbg->validate : nullptr);
  for (size_t i = 0; i < n; ++i) {
    if (!RangesTileObject(object_sizes[i], sizes[i], dst_offsets[i])) {
      MORI_UMBP_ERROR("[PoolClient] BatchPutRanges: ranges do not tile key='{}' size={}", keys[i],
                      object_sizes[i]);
      continue;
    }
    valid.push_back(i);
    route_keys.push_back(keys[i]);
    route_sizes.push_back(object_sizes[i]);
  }
  validate_timer.reset();
  if (valid.empty()) return results;

  std::vector<std::optional<RoutePutResult>> routes;
  std::unordered_set<std::string> excludes;
  grpc::Status route_status;
  {
    PhaseTimer route_timer(dbg ? &dbg->route : nullptr);
    if (!HasMaster()) {
      RouteAllPutsLocally(route_keys.size(), &routes);
    } else {
      route_status = master_client_->BatchRoutePut(route_keys, route_sizes, excludes, &routes);
    }
  }
  if (!route_status.ok()) {
    MORI_UMBP_ERROR("[PoolClient] BatchPutRanges: BatchRoutePut failed: {}",
                    route_status.error_message());
    return results;
  }
  routes.resize(valid.size());

  std::vector<size_t> remote;
  std::vector<LocalRangeWriteRequest> local_writes;
  remote.reserve(valid.size());
  local_writes.reserve(valid.size());
  for (size_t r = 0; r < valid.size(); ++r) {
    const size_t original = valid[r];
    if (!routes[r].has_value()) continue;
    const auto& route = *routes[r];
    if (route.outcome == RoutePutOutcome::kAlreadyExists) {
      results[original] = true;
      continue;
    }
    if (route.node_id != config_.master_config.node_id) {
      remote.push_back(r);
      continue;
    }
    // Routed here: write the ranges straight into the slot's pages.  No
    // assembly buffer — a TransferItem is a range, so the scattered sources
    // land where they belong.
    local_writes.push_back({original, &keys[original], object_sizes[original],
                            MakeWriteRanges(srcs[original], sizes[original], dst_offsets[original]),
                            route.tier, route.logical_tier, rule_pool, RuleTagOf(classes, original),
                            RuleLabelOf(classes, original, n)});
  }
  // One transfer for every locally-routed key in the batch, not one per key.
  if (dbg != nullptr) {
    dbg->local_keys = local_writes.size();
    dbg->remote_keys = remote.size();
  }
  {
    PhaseTimer xfer_timer(dbg ? &dbg->xfer : nullptr);
    TransferEngine::StepTiming steps;
    RangedPhaseSinks sinks;
    if (dbg != nullptr) {
      steps = {&dbg->xfer_plan, &dbg->xfer_submit, &dbg->xfer_wait};
      sinks = {&dbg->resolve, &dbg->classify, &dbg->build, &dbg->commit, &dbg->items, &steps};
    }
    ExecuteLocalPutRangesBatch(local_writes, &results, &local_bytes,
                               dbg != nullptr ? &sinks : nullptr);
  }
  if (dbg != nullptr) {
    // The sub-phases above are all timed inside the xfer window, so xfer alone
    // is left holding the engine's copy.  Subtract rather than re-time: nesting
    // is what makes each sub-phase attributable to the call it belongs to.
    dbg->xfer -= dbg->resolve + dbg->classify + dbg->build + dbg->commit;
  }
  if (remote.empty()) return results;

  // Over the fabric a range needs no assembly: registered memory, GPU or host,
  // is an endpoint the fabric copy reads, so each range goes to the owner's
  // pages in one copy -- or, for a host-resident tier, is named for the owner
  // to read. Strict mode only, where no other transport could have carried the
  // assembled object anyway. What does not qualify keeps the arena path below.
  if (FabricStrict()) {
    std::vector<std::vector<ObjectRange>> direct_ranges(remote.size());
    std::vector<size_t> staged;
    std::vector<PutEntryOutcome> outcomes(n, PutEntryOutcome::kFailed);
    BatchPutPlan plan;
    for (size_t k = 0; k < remote.size(); ++k) {
      const size_t original = valid[remote[k]];
      direct_ranges[k] = MakeWriteRanges(srcs[original], sizes[original], dst_offsets[original]);
      const bool direct =
          !direct_ranges[k].empty() &&
          std::all_of(direct_ranges[k].begin(), direct_ranges[k].end(), [this](const auto& range) {
            return RangeGoesDirect(range.user, range.size);
          });
      if (!direct) {
        staged.push_back(remote[k]);
        continue;
      }
      const auto& route = *routes[remote[k]];
      plan.remote_groups[route.node_id].push_back(
          BatchPutItem{.index = original,
                       .key = &keys[original],
                       .src = nullptr,
                       .size = object_sizes[original],
                       .route = route,
                       .numa_hint = SourceNumaHint(srcs[original].front(), sizes[original].front()),
                       .ranges = &direct_ranges[k],
                       .rule_pool = rule_pool,
                       .rule_tag = RuleTagOf(classes, original),
                       .rule_label = RuleLabelOf(classes, original, n)});
    }
    if (!plan.remote_groups.empty()) {
      PhaseTimer remote_timer(dbg ? &dbg->remote : nullptr);
      ExecuteBatchPutPlan(plan, &outcomes);
      for (const auto& [node, items] : plan.remote_groups) {
        for (const auto& item : items) {
          results[item.index] = outcomes[item.index] != PutEntryOutcome::kFailed;
          if (outcomes[item.index] == PutEntryOutcome::kSucceeded)
            remote_bytes += static_cast<double>(item.size);
        }
      }
    }
    remote = std::move(staged);
    if (remote.empty()) return results;
  }

  // Assemble only remaining remote puts, sized against one PUT shard.
  const void* caller_buffer = nullptr;
  for (size_t r : remote) {
    if (!srcs[valid[r]].empty()) {
      caller_buffer = srcs[valid[r]].front();
      break;
    }
  }
  ScratchArena* const arena = RangedArenaFor(/*get=*/false, caller_buffer);
  char* const scratch_all = arena != nullptr ? arena->Base() : nullptr;
  if (scratch_all == nullptr || arena->ShardBytes() == 0 ||
      !FindRegisteredMemory(scratch_all, arena->Bytes()).has_value()) {
    MORI_UMBP_ERROR("[PoolClient] BatchPutRanges: ranged scratch is absent or not registered");
    return results;
  }
  // A put stages the WHOLE object and never splits one, so object size is the
  // only thing a shard can make unservable.  Per key and OR'd, for the reason
  // the get path spells out: a batch-wide max lets an object too big for the
  // whole arena veto exclusivity for one that needed it, and that one then gets
  // rejected at shard size though it was servable before sharding existed.
  const size_t put_shard_bytes = arena->ShardBytes();
  const size_t put_full_bytes = arena->Bytes();
  bool exclusive_arena = false;
  for (size_t r : remote) {
    const size_t object_size = object_sizes[valid[r]];
    if (object_size > put_shard_bytes && object_size <= put_full_bytes) {
      exclusive_arena = true;
      break;
    }
  }
  const size_t scratch_size = exclusive_arena ? put_full_bytes : put_shard_bytes;
  ScratchArena::Lease scratch_lease;
  {
    PhaseTimer lock_timer(dbg ? &dbg->lock : nullptr);
    scratch_lease = exclusive_arena ? arena->AcquireAll() : arena->Acquire();
  }
  char* const scratch_base = scratch_lease.base();
  // The arena named once, by its registered base -- the read side's reason
  // (see BatchGetRanges) applies unchanged to the assemble side.
  const auto [arena_ref, arena_base] = UserBufferRef(scratch_base, scratch_size);

  PhaseTimer remote_timer(dbg ? &dbg->remote : nullptr);
  size_t pos = 0;
  while (pos < remote.size()) {
    std::vector<size_t> scratch_offsets;
    size_t cursor = 0;
    size_t end = pos;
    for (; end < remote.size(); ++end) {
      const size_t object_size = object_sizes[valid[remote[end]]];
      size_t aligned = 0;
      if (!AlignUpChecked(cursor, kRangedScratchAlignment, &aligned) ||
          object_size > scratch_size || aligned > scratch_size - object_size) {
        break;
      }
      scratch_offsets.push_back(aligned);
      cursor = aligned + object_size;
    }
    if (end == pos) {
      const size_t original = valid[remote[pos]];
      MORI_UMBP_ERROR(
          "[PoolClient] BatchPutRanges: object exceeds ranged scratch key='{}' size={} scratch={}",
          keys[original], object_sizes[original], scratch_size);
      ++pos;
      continue;
    }

    const size_t count = end - pos;
    std::vector<std::string> sub_keys;
    std::vector<const void*> sub_srcs;
    std::vector<size_t> sub_sizes;
    std::vector<std::optional<RoutePutResult>> sub_routes;
    std::vector<size_t> sub_originals;
    // The writer's GPU node per object: its bytes leave from the shared arena, whose
    // node says nothing about where the reader of the object will be.
    std::vector<int> sub_numa;
    // The staged objects' classes, parallel to sub_keys.
    KeyClasses sub_classes;
    if (rule_pool != nullptr) sub_classes.pool = *rule_pool;
    sub_keys.reserve(count);
    sub_srcs.reserve(count);
    sub_sizes.reserve(count);
    sub_routes.reserve(count);
    sub_originals.reserve(count);
    sub_numa.reserve(count);
    // Batch assembly to amortize kernel launches and map compact failure tags back to the original
    // object indices.
    std::vector<TransferItem> assembly_items;
    std::vector<size_t> assembly_tag_to_j;
    assembly_items.reserve(count);
    assembly_tag_to_j.reserve(count);
    for (size_t j = 0; j < count; ++j) {
      const size_t original = valid[remote[pos + j]];
      const size_t tag = assembly_tag_to_j.size();
      if (!BuildRangesToContiguousItems(
              MakeWriteRanges(srcs[original], sizes[original], dst_offsets[original]), arena_ref,
              arena_base + scratch_offsets[j], object_sizes[original], tag, &assembly_items)) {
        MORI_UMBP_ERROR("[PoolClient] BatchPutRanges: assembly plan failed for key='{}'",
                        keys[original]);
        continue;
      }
      assembly_tag_to_j.push_back(j);
    }
    std::unordered_set<size_t> assembly_failed;
    if (!assembly_items.empty()) {
      std::vector<size_t> failed_tags;
      transfer_engine_->Transfer(assembly_items, &failed_tags);
      for (size_t tag : failed_tags) {
        if (tag < assembly_tag_to_j.size()) assembly_failed.insert(assembly_tag_to_j[tag]);
      }
    }
    std::unordered_set<size_t> assembled(assembly_tag_to_j.begin(), assembly_tag_to_j.end());

    for (size_t j = 0; j < count; ++j) {
      const size_t route_index = remote[pos + j];
      const size_t original = valid[route_index];
      void* slice = scratch_base + scratch_offsets[j];
      if (assembled.count(j) == 0 || assembly_failed.count(j) != 0) {
        MORI_UMBP_ERROR("[PoolClient] BatchPutRanges: assembly failed for key='{}'",
                        keys[original]);
        continue;
      }
      sub_keys.push_back(keys[original]);
      sub_srcs.push_back(slice);
      sub_sizes.push_back(object_sizes[original]);
      sub_numa.push_back(srcs[original].empty()
                             ? -1
                             : SourceNumaHint(srcs[original].front(), sizes[original].front()));
      sub_routes.push_back(routes[route_index]);
      sub_originals.push_back(original);
      if (rule_pool != nullptr) {
        sub_classes.tags.push_back(RuleTagOf(classes, original));
        sub_classes.labels.push_back(RuleLabelOf(classes, original, n));
      }
    }

    if (!sub_keys.empty()) {
      std::vector<PutEntryOutcome> outcomes(sub_keys.size(), PutEntryOutcome::kFailed);
      BatchPutPlan plan = PartitionBatchPutTargets(sub_keys, sub_srcs, sub_sizes, sub_routes,
                                                   &outcomes, &sub_numa, &sub_classes);
      ExecuteBatchPutPlan(plan, &outcomes);
      for (size_t j = 0; j < outcomes.size(); ++j) {
        results[sub_originals[j]] = outcomes[j] != PutEntryOutcome::kFailed;
        // kAlreadyExists is success to the caller but moved nothing, matching
        // IsCountedForBandwidth's rule for the whole-object BatchPut family.
        if (outcomes[j] == PutEntryOutcome::kSucceeded) {
          remote_bytes += static_cast<double>(sub_sizes[j]);
        }
      }
    }
    pos = end;
  }
  if (workload_recorder_ != nullptr) {
    std::vector<benchmark::WorkloadTraceOutcome> recorded(results.size());
    for (size_t i = 0; i < results.size(); ++i) {
      recorded[i] = results[i] ? benchmark::WorkloadTraceOutcome::kSuccess
                               : benchmark::WorkloadTraceOutcome::kFailure;
    }
    workload_recorder_->RecordBatchPut(keys, object_sizes, recorded);
  }
  return results;
}

PoolClient::BatchGetPlan PoolClient::PartitionBatchGetTargets(
    const std::vector<std::string>& keys, const std::vector<void*>& dsts,
    const std::vector<size_t>& sizes, const std::vector<std::optional<RouteGetResult>>& routes,
    LocalFallback fallback) {
  const bool allow_local = fallback == LocalFallback::kAllow && !registry_.Empty();
  BatchGetPlan plan;
  for (size_t i = 0; i < keys.size(); ++i) {
    // Zero-size gets are rejected before local fallback or remote read: an
    // explicit skip is required here because a nullopt route below would
    // otherwise fall through to a local read (result stays false).
    if (sizes[i] == 0) {
      MORI_UMBP_WARN("[PoolClient] BatchGet: skipping zero-size get for key='{}'", keys[i]);
      continue;
    }
    // No route, or one pointing back at this node.  Under kAllow that is a
    // local read the caller has not attempted yet -- deferred as an index so
    // ExecuteBatchGetPlan can run it inside the remote in-flight window.  Under
    // kSkip the local media were already asked, and the key is either served
    // (routes[i] stayed nullopt) or genuinely absent; either way it is done.
    if (i >= routes.size() || !routes[i].has_value() ||
        routes[i]->node_id == config_.master_config.node_id) {
      if (allow_local) plan.local_indices.push_back(i);
      continue;
    }
    const auto& route = *routes[i];
    plan.remote_groups[route.node_id].push_back(BatchGetItem{
        .index = i, .key = &keys[i], .dst = dsts[i], .size = sizes[i], .route = route});
  }
  return plan;
}

void PoolClient::ClaimRemoteFetches(const std::vector<std::string>& keys,
                                    std::vector<RangeFetchUnit>* units,
                                    std::unordered_map<size_t, bool>* unit_ok, LedEpisodes* led,
                                    RangedFollowers* followers) {
  // Only whole-object units: they are the ones the slot path pulls AND commits,
  // so they are the ones a second reader can be served from afterwards.
  std::vector<size_t> candidates;
  for (size_t u = 0; u < units->size(); ++u) {
    if ((*units)[u].holds_whole_object) candidates.push_back(u);
  }
  if (candidates.empty()) return;
  auto* backend = registry_.Get(medium_);
  if (backend == nullptr) return;
  std::vector<std::string> candidate_keys;
  candidate_keys.reserve(candidates.size());
  for (size_t u : candidates) candidate_keys.push_back(keys[(*units)[u].original]);

  std::vector<char> follows(units->size(), 0);
  {
    // Under this lock a key being pulled always has its episode registered: the
    // leader commits before FinishRemoteEpisodes, which takes this lock to
    // retire the episode.  So "no episode and not committed" means nobody is
    // pulling it, and this call takes it.
    std::lock_guard<std::mutex> lock(remote_inflight_mutex_);
    const std::vector<bool> present = backend->BatchContains(candidate_keys);
    for (size_t c = 0; c < candidates.size(); ++c) {
      const size_t u = candidates[c];
      const std::string& key = candidate_keys[c];
      const auto it = remote_inflight_.find(key);
      if (it != remote_inflight_.end()) {
        followers->indices.push_back((*units)[u].original);
        followers->episodes.push_back(it->second);
        follows[u] = 1;
        single_flight_stats_.joined.fetch_add(1, std::memory_order_relaxed);
      } else if (c < present.size() && present[c]) {
        followers->indices.push_back((*units)[u].original);
        followers->episodes.push_back(nullptr);
        follows[u] = 1;
        single_flight_stats_.already_local.fetch_add(1, std::memory_order_relaxed);
      } else {
        auto episode = std::make_shared<RemoteFetchEpisode>();
        remote_inflight_.emplace(key, episode);
        led->emplace_back(key, std::move(episode));
        single_flight_stats_.lead.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }

  // A whole-object unit is its key's only unit, so its key leaves unit_ok too.
  std::vector<RangeFetchUnit> kept;
  kept.reserve(units->size());
  for (size_t u = 0; u < units->size(); ++u) {
    if (follows[u]) {
      unit_ok->erase((*units)[u].original);
    } else {
      kept.push_back(std::move((*units)[u]));
    }
  }
  *units = std::move(kept);
}

SingleFlightActivity PoolClient::RemoteSingleFlightStats() const {
  SingleFlightActivity out;
  out.lead = single_flight_stats_.lead.load(std::memory_order_relaxed);
  out.joined = single_flight_stats_.joined.load(std::memory_order_relaxed);
  out.already_local = single_flight_stats_.already_local.load(std::memory_order_relaxed);
  out.served_local = single_flight_stats_.served_local.load(std::memory_order_relaxed);
  out.refetched = single_flight_stats_.refetched.load(std::memory_order_relaxed);
  out.timed_out = single_flight_stats_.timed_out.load(std::memory_order_relaxed);
  return out;
}

RangedReadActivity PoolClient::RangedReadStats() const {
  const auto& s = ranged_read_stats_;
  RangedReadActivity out;
  out.local_whole = s.local_whole.load(std::memory_order_relaxed);
  out.local_partial = s.local_partial.load(std::memory_order_relaxed);
  out.remote_whole = s.remote_whole.load(std::memory_order_relaxed);
  out.remote_partial = s.remote_partial.load(std::memory_order_relaxed);
  out.remote_whole_bytes = s.remote_whole_bytes.load(std::memory_order_relaxed);
  out.remote_partial_bytes = s.remote_partial_bytes.load(std::memory_order_relaxed);
  out.copied_from_slot = s.copied_from_slot.load(std::memory_order_relaxed);
  out.copied_from_arena = s.copied_from_arena.load(std::memory_order_relaxed);
  out.prefetch_queued = s.prefetch_queued.load(std::memory_order_relaxed);
  out.prefetch_pulled = s.prefetch_pulled.load(std::memory_order_relaxed);
  out.prefetch_pulled_bytes = s.prefetch_pulled_bytes.load(std::memory_order_relaxed);
  return out;
}

void PoolClient::FinishRemoteEpisodes(LedEpisodes* led) {
  if (led->empty()) return;
  {
    std::lock_guard<std::mutex> lock(remote_inflight_mutex_);
    for (const auto& [key, episode] : *led) {
      const auto it = remote_inflight_.find(key);
      if (it != remote_inflight_.end() && it->second == episode) remote_inflight_.erase(it);
    }
  }
  for (const auto& [key, episode] : *led) {
    {
      std::lock_guard<std::mutex> lock(episode->mutex);
      episode->done = true;
    }
    episode->cv.notify_all();
  }
  led->clear();
}

void PoolClient::ServeRangedFollowers(const std::vector<std::string>& keys,
                                      const std::vector<std::vector<void*>>& dsts,
                                      const std::vector<std::vector<size_t>>& sizes,
                                      const std::vector<std::vector<size_t>>& src_offsets,
                                      const RangedFollowers& followers,
                                      std::vector<bool>* results) {
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(config_.remote_single_flight_wait_ms);
  uint64_t timed_out = 0;
  for (const auto& episode : followers.episodes) {
    if (episode == nullptr) continue;
    std::unique_lock<std::mutex> lock(episode->mutex);
    if (!episode->cv.wait_until(lock, deadline, [&episode] { return episode->done; })) {
      ++timed_out;
    }
  }

  const size_t m = followers.indices.size();
  std::vector<std::string> sub_keys;
  std::vector<std::vector<void*>> sub_dsts;
  std::vector<std::vector<size_t>> sub_sizes;
  std::vector<std::vector<size_t>> sub_offsets;
  sub_keys.reserve(m);
  sub_dsts.reserve(m);
  sub_sizes.reserve(m);
  sub_offsets.reserve(m);
  for (size_t index : followers.indices) {
    sub_keys.push_back(keys[index]);
    sub_dsts.push_back(dsts[index]);
    sub_sizes.push_back(sizes[index]);
    sub_offsets.push_back(src_offsets[index]);
  }
  // Counted before the re-read, so a key evicted in between counts as local
  // here and is still read correctly (remotely) below.
  if (auto* backend = registry_.Get(medium_); backend != nullptr) {
    const std::vector<bool> present = backend->BatchContains(sub_keys);
    uint64_t local = 0;
    for (bool hit : present) local += hit ? 1 : 0;
    single_flight_stats_.served_local.fetch_add(local, std::memory_order_relaxed);
    single_flight_stats_.refetched.fetch_add(m - local, std::memory_order_relaxed);
  }
  single_flight_stats_.timed_out.fetch_add(timed_out, std::memory_order_relaxed);

  // Single-flight off for the re-read: a key the leader did not leave local is
  // pulled by this call itself, exactly as it would have been without the wait.
  const std::vector<bool> again =
      BatchGetRangesImpl(sub_keys, sub_dsts, sub_sizes, sub_offsets, /*followers=*/nullptr);
  for (size_t j = 0; j < m; ++j) (*results)[followers.indices[j]] = again[j];
}

std::vector<PoolClient::RangeFetchUnit> PoolClient::ServeWholeObjectUnitsFromMedium(
    const std::vector<std::string>& keys, std::vector<RangeFetchUnit> units,
    std::unordered_map<size_t, bool>* unit_ok, double* remote_bytes) {
  auto* backend = registry_.Get(medium_);
  std::vector<RangeFetchUnit> leftover;
  leftover.reserve(units.size());

  // Only a unit that is the whole object can go straight into a slot.  No size
  // cap: the bytes are crossing the wire either way, so landing them in a slot
  // instead of the arena costs nothing extra on the wire -- only the capacity
  // that cache_remote_range_fetches = none declines to spend.
  const bool can_install =
      CacheRemoteRangeFetchesMode() != CacheRemoteRangeFetches::kNone && CanInstallLocally();
  std::vector<size_t> candidates;
  for (size_t i = 0; i < units.size(); ++i) {
    if (can_install && units[i].holds_whole_object) {
      candidates.push_back(i);
    } else {
      leftover.push_back(std::move(units[i]));
    }
  }
  if (candidates.empty()) return leftover;

  // Already here? Then phase 1 raced us to it; hand the unit back rather than
  // allocate a second slot for a key the medium already holds.
  std::vector<std::string> candidate_keys;
  candidate_keys.reserve(candidates.size());
  for (size_t i : candidates) candidate_keys.push_back(keys[units[i].original]);
  const auto present = backend->BatchContains(candidate_keys);

  std::vector<size_t> wanted;
  std::vector<AllocateRequest> requests;
  wanted.reserve(candidates.size());
  requests.reserve(candidates.size());
  for (size_t c = 0; c < candidates.size(); ++c) {
    if (c < present.size() && present[c]) {
      leftover.push_back(std::move(units[candidates[c]]));
      continue;
    }
    // On the caller's NUMA node, as RangedArenaFor picks the arena: the caller's
    // buffer is filled from the slot, and the slot's node is where the peer
    // writes it.
    const RangeFetchUnit& unit = units[candidates[c]];
    const int node = unit.packed.empty()
                         ? -1
                         : SourceNumaHint(unit.packed.front().user, unit.packed.front().size);
    wanted.push_back(candidates[c]);
    requests.push_back(AllocateRequest{candidate_keys[c], unit.object_size, node});
  }
  if (requests.empty()) return leftover;

  auto allocs = backend->BatchAllocate(requests);

  // slot_refs and slot_offsets are reserved up front and never grow: the plan
  // holds pointers into the first.
  BatchGetPlan plan;
  std::vector<TransferRef> slot_refs;
  std::vector<uint64_t> slot_offsets;
  std::vector<size_t> planned;  // index into wanted/allocs
  slot_refs.reserve(wanted.size());
  slot_offsets.reserve(wanted.size());
  planned.reserve(wanted.size());

  for (size_t w = 0; w < wanted.size(); ++w) {
    auto& alloc = allocs[w];
    RangeFetchUnit& unit = units[wanted[w]];
    if (alloc.outcome != AllocateOutcome::kSuccessAllocated) {
      leftover.push_back(std::move(unit));  // medium is full; the arena still works
      continue;
    }

    // The remote get path names its destination as one contiguous span, so the
    // slot has to be one.  The page allocator already prefers a same-buffer
    // continuous run, and distributed mode stores one key per page, so the
    // common cases are covered.
    bool contiguous = !alloc.pages.empty();
    for (size_t q = 1; q < alloc.pages.size() && contiguous; ++q) {
      contiguous = alloc.pages[q].buffer_index == alloc.pages.front().buffer_index &&
                   alloc.pages[q].page_index == alloc.pages.front().page_index + q;
    }
    TransferRef slot_buffer =
        contiguous ? backend->BufferRef(alloc.pages.front().buffer_index) : TransferRef{};
    if (!contiguous || !slot_buffer.Valid() || !slot_buffer.HasHostPtr()) {
      backend->BatchAbort({alloc.slot_id});
      NoteRangedInstallFailure();  // the arena will still serve it, but not cache it
      leftover.push_back(std::move(unit));
      continue;
    }

    const uint64_t slot_offset = PageOffset(alloc.pages.front(), alloc.page_size);
    slot_offsets.push_back(slot_offset);
    slot_refs.push_back(std::move(slot_buffer));
    // Named by the backend's own ref rather than a raw pointer: the medium pool
    // is RDMA-reachable but was never handed to RegisterMemory, so
    // UserBufferRef would not find it.
    plan.remote_groups[unit.route->node_id].push_back(BatchGetItem{.index = planned.size(),
                                                                   .key = &keys[unit.original],
                                                                   .dst = nullptr,
                                                                   .size = unit.object_size,
                                                                   .dst_bytes = unit.bytes,
                                                                   .spans = &unit.spans,
                                                                   .dst_ref = &slot_refs.back(),
                                                                   .dst_ref_offset = slot_offset,
                                                                   .route = *unit.route});
    planned.push_back(w);
  }
  if (planned.empty()) return leftover;

  std::vector<bool> fetched(planned.size(), false);
  ExecuteRemoteBatchGetPlan(plan, &fetched, /*recache_remote=*/false);

  std::vector<CommitRequest> commits;
  std::vector<uint64_t> aborts;
  commits.reserve(planned.size());
  uint64_t whole_fetches = 0;
  uint64_t whole_bytes = 0;
  for (size_t i = 0; i < planned.size(); ++i) {
    auto& alloc = allocs[planned[i]];
    RangeFetchUnit& unit = units[wanted[planned[i]]];
    if (!fetched[i]) {
      // The bytes never arrived, so there is nothing worth keeping.  Not a
      // fallback to the arena: see the note on the declaration.
      aborts.push_back(alloc.slot_id);
      (*unit_ok)[unit.original] = false;
      continue;
    }
    ++whole_fetches;
    whole_bytes += unit.object_size;
    *remote_bytes += static_cast<double>(unit.object_size);
    // Copy out BEFORE committing.  A pending slot cannot be reclaimed; a
    // committed one is an ordinary evictable object, and reading it after that
    // races the allocator.
    // The backend's own ref, not a bare pointer: an HBM pool hands back a
    // device pointer, and re-wrapping it as host bytes makes the engine copy
    // in the wrong direction (or memcpy device memory).
    if (!CopyContiguousToRanges(slot_refs[i], slot_offsets[i], unit.object_size, unit.packed)) {
      (*unit_ok)[unit.original] = false;
    }
    // Commit either way: the slot holds the object whether or not the caller's
    // copy-out worked, and caching it still helps the next reader.
    commits.push_back(CommitRequest{alloc.slot_id, keys[unit.original]});
  }
  uint64_t copied = 0;
  if (!commits.empty()) {
    const auto committed = backend->BatchCommit(commits);
    size_t refused = 0;
    for (size_t c = 0; c < committed.size(); ++c) {
      if (!committed[c].success) {
        aborts.push_back(commits[c].slot_id);
        ++refused;
      } else {
        ++copied;
      }
    }
    NoteRangedInstallFailure(refused);
  }
  if (!aborts.empty()) backend->BatchAbort(aborts);
  ranged_read_stats_.remote_whole.fetch_add(whole_fetches, std::memory_order_relaxed);
  ranged_read_stats_.remote_whole_bytes.fetch_add(whole_bytes, std::memory_order_relaxed);
  ranged_read_stats_.copied_from_slot.fetch_add(copied, std::memory_order_relaxed);
  return leftover;
}

PoolClient::BatchGetPlan PoolClient::PartitionBatchGetRangeTargets(
    const std::vector<std::string>& keys, const std::vector<void*>& arena_slices,
    const std::vector<size_t>& object_sizes, const std::vector<size_t>& packed_bytes,
    const std::vector<const std::vector<ByteSpan>*>& spans,
    const std::vector<std::optional<RouteGetResult>>& routes) {
  BatchGetPlan plan;
  for (size_t i = 0; i < keys.size(); ++i) {
    // Unroutable and self-routed keys were filtered by the caller, which is
    // what makes this plan remote-only.  Anything that slips through is a
    // caller bug, not a local read to fall back to.
    if (i >= routes.size() || !routes[i].has_value() || packed_bytes[i] == 0 ||
        spans[i] == nullptr || spans[i]->empty()) {
      continue;
    }
    plan.remote_groups[routes[i]->node_id].push_back(BatchGetItem{.index = i,
                                                                  .key = &keys[i],
                                                                  .dst = arena_slices[i],
                                                                  .size = object_sizes[i],
                                                                  .dst_bytes = packed_bytes[i],
                                                                  .spans = spans[i],
                                                                  .route = *routes[i]});
  }
  return plan;
}

void PoolClient::ExecuteBatchGetPlan(const BatchGetPlan& plan, const std::vector<std::string>& keys,
                                     const std::vector<void*>& dsts,
                                     const std::vector<size_t>& sizes, std::vector<bool>* results,
                                     bool recache_remote) {
  // Overlap remaining local reads with remote transfers and leave misses false.
  auto run_local = [&]() {
    ServeLocalGets(keys, dsts, sizes, plan.local_indices, results, /*missed=*/nullptr);
  };

  ExecuteRemoteBatchGetPlan(plan, results, recache_remote, run_local);
}

void PoolClient::ExecuteRemoteBatchGetPlan(const BatchGetPlan& plan, std::vector<bool>* results,
                                           bool recache_remote,
                                           const std::function<void()>& in_flight_window) {
  // Submit every peer (posted, not waited) to overlap wire time across peers,
  // run whatever the caller wants overlapped in that window, then wait all.  On
  // early/exceptional exit the engine handle's destructor drains in-flight
  // statuses (lifetime safety); the wait loop does failure mapping + backfill.
  //
  // As in Put, there is no all-zero-copy / all-staging fork any more: staging
  // lives in the engine's bounce pool and a plan that needs it settles inside
  // Submit, so submit-all is unconditionally safe.
  std::vector<std::unique_ptr<RemoteGetInFlight>> inflights;
  inflights.reserve(plan.remote_groups.size());
  try {
    for (const auto& [node_id, items] : plan.remote_groups) {
      if (auto f = SubmitRemoteBatchGet(items, results)) inflights.push_back(std::move(f));
    }
  } catch (const TransferCompletionUnknown&) {
    // A push may still be writing. Drain earlier reads and release their
    // peer leases without doing more work on the caller's buffers.
    for (auto& f : inflights) WaitRemoteBatchGet(*f, results, /*recache_remote=*/false);
    throw;
  }
  if (in_flight_window) in_flight_window();
  for (auto& f : inflights) WaitRemoteBatchGet(*f, results, recache_remote);
}

void PoolClient::NoteRangedInstallFailure(size_t count) {
  if (count == 0) return;
  CountMetric(MORI_UMBP_METRIC_RANGED_REMOTE_INSTALL_FAILURES_TOTAL,
              MORI_UMBP_METRIC_RANGED_REMOTE_INSTALL_FAILURES_TOTAL_HELP, {},
              static_cast<double>(count));
}

bool PoolClient::SendOwnerPush(::umbp::BatchPushKeysRequest* request, ::umbp::UMBPPeer::Stub* stub,
                               std::vector<char>* pushed) {
  request->set_reader_id(config_.master_config.node_id);
  const auto engine_desc = peer_directory_->PackedLocalEngineDesc();
  request->set_engine_desc(engine_desc.data(), engine_desc.size());

  // No deadline: the owner's GPU writes this node's memory until it replies.
  ::umbp::BatchPushKeysResponse response;
  grpc::ClientContext context;
  const auto status = stub->BatchPushKeys(&context, *request, &response);
  if (!status.ok() || response.success_size() != request->keys_size()) {
    // These rejections occur before submission. A broken connection, malformed
    // reply or other RPC error cannot prove that the owner stopped writing.
    if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED ||
        status.error_code() == grpc::StatusCode::INVALID_ARGUMENT)
      return false;
    throw TransferCompletionUnknown("owner push completion unknown: " + status.error_message());
  }
  pushed->assign(response.success().begin(), response.success().end());
  return true;
}

bool PoolClient::TryOwnerPush(const std::vector<BatchGetItem>& items, PeerConnection& peer,
                              std::vector<bool>* results) {
  if (config_.io_engine.mode == UMBPTransferMode::kRdma || config_.sim.enabled) return false;
  // One destination list per key: its own ranges, or the whole object at dst.
  // Owner push is for a batch made entirely of host-resident-tier keys bound
  // for exportable HBM; anything else resolves and pulls as before.
  ::umbp::BatchPushKeysRequest request;
  const bool share_desc = peer.ranges_share_desc;
  {
    DirectRangeWriter writer(*this, share_desc);
    for (const auto& item : items) {
      if (item.route.tier == TierType::HBM || item.dst_ref != nullptr) return false;
      auto* key = request.add_keys();
      key->set_key(*item.key);
      if (item.range_dsts != nullptr) {
        if (!item.Ranged() || item.range_dsts->size() != item.spans->size()) return false;
        key->mutable_ranges()->Reserve(static_cast<int>(item.spans->size()));
        for (size_t r = 0; r < item.spans->size(); ++r)
          if (!writer.Write((*item.range_dsts)[r], (*item.spans)[r].size,
                            (*item.spans)[r].object_offset, key->add_ranges()))
            return false;
      } else if (item.Ranged() || !writer.Write(item.dst, item.size, 0, key->add_ranges())) {
        // Spans packed into an arena slice are host memory: not a push target.
        return false;
      }
    }
  }
  request.set_reader_id(config_.master_config.node_id);
  const auto engine_desc = peer_directory_->PackedLocalEngineDesc();
  request.set_engine_desc(engine_desc.data(), engine_desc.size());

  // No deadline: the owner's GPU writes this node's memory until it replies.
  ::umbp::BatchPushKeysResponse response;
  auto* stub = static_cast<::umbp::UMBPPeer::Stub*>(peer.peer_stub.get());
  const auto status =
      SendDirectRanges(&peer.ranges_share_desc, share_desc, &request, [&](const auto& ranges) {
        grpc::ClientContext context;
        return stub->BatchPushKeys(&context, ranges, &response);
      });
  if (!status.ok() || response.success_size() != static_cast<int>(items.size())) {
    // These rejections occur before submission. A broken connection, malformed
    // reply or other RPC error cannot prove that the owner stopped writing.
    if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED ||
        status.error_code() == grpc::StatusCode::INVALID_ARGUMENT)
      return false;
    throw TransferCompletionUnknown("owner push completion unknown: " + status.error_message());
  }
  const std::vector<char> pushed(response.success().begin(), response.success().end());
  std::vector<BatchGetItem> unpushed;
  for (size_t i = 0; i < items.size(); ++i) {
    if (pushed[i] == 0) {
      unpushed.push_back(items[i]);
      continue;
    }
    const double moved = static_cast<double>(items[i].DstBytes());
    CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL_HELP, {{"traffic", "remote"}},
                moved);
    CountMetric(MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL_HELP, {{"traffic", "remote"}},
                moved);
    owner_push_bytes_.fetch_add(items[i].DstBytes(), std::memory_order_relaxed);
    (*results)[items[i].index] = true;
  }
  if (unpushed.empty()) return true;
  // A key the owner could not push is gone, busy, or not addressable by its
  // GPU yet. With another transport the whole batch takes the ordinary path
  // (re-reading what was pushed is harmless); with the fabric alone there is
  // no other path and those keys are misses.
  if (!FabricStrict()) return false;
  for (const auto& item : unpushed) (*results)[item.index] = false;
  return true;
}

// ---------------------------------------------------------------------------
//  Remote reads through the read stage (FabricReadStage)
// ---------------------------------------------------------------------------

namespace {

// An object in fewer pieces is pushed straight to them: that is one hop, and
// what the owner pays per piece does not show yet.
constexpr size_t kMinStagedPieces = 8;
// Objects start on a page inside a window.
constexpr uint64_t kStagedObjectAlignment = 4096;

}  // namespace

// The keys of one ranged call that go through the stage, and their pieces: the
// registered region and the offset in it that each caller range names.
struct PoolClient::StagedRead {
  struct Key {
    size_t original = 0;  // the caller's index
    uint64_t bytes = 0;   // the whole object: its ranges tile it
    int device = -1;
    size_t first_piece = 0;
    size_t pieces = 0;
  };
  struct Piece {
    uint64_t offset = 0;
    uint32_t region = 0;
  };
  const std::vector<std::string>* names = nullptr;
  const std::vector<std::vector<size_t>>* sizes = nullptr;
  const std::vector<std::vector<size_t>>* src_offsets = nullptr;
  std::vector<Key> keys;
  std::vector<Piece> pieces;
  std::vector<TransferRef> regions;
};

// What one window carries: entries of StagedRead::keys, and where in the
// window each object starts.
struct PoolClient::StagedChunk {
  std::vector<size_t> keys;
  std::vector<uint64_t> at;
};

bool PoolClient::InitReadStage() {
  const auto& io = config_.io_engine;
  if (io.fabric_read_stage_bytes == 0) return true;
  if (!FabricStrict() || peer_directory_ == nullptr) {
    MORI_UMBP_WARN("[PoolClient] UMBP_FABRIC_READ_STAGE_MB needs fabric_strict: no read stage");
    return true;
  }
  if (!DeviceGatherEnabled() && !(io.fabric_read_stage_sdma && HsaBatchCopyEnabled())) {
    MORI_UMBP_WARN(
        "[PoolClient] UMBP_FABRIC_READ_STAGE_MB: the gather kernel is off, a scatter would be one "
        "hipMemcpy for every piece: no read stage");
    return true;
  }
  const int gpus = platform_->GpuCount();
  FabricReadStage::Options options;
  options.bytes_per_device = io.fabric_read_stage_bytes;
  options.windows = io.fabric_read_stage_windows;
  options.pushers = io.fabric_read_stage_pushers;
  std::vector<FabricReadStage::DeviceBuffer> buffers;
  bool ready = gpus > 0;
  for (int device = 0; ready && device < gpus; ++device) {
    FabricReadStage::DeviceBuffer buffer;
    buffer.device = device;
    buffer.base = platform_->AllocateExportable(options.bytes_per_device, device);
    if (buffer.base != nullptr) {
      try {
        buffer.ref = transfer_engine_->RegisterMemory(buffer.base, options.bytes_per_device,
                                                      mori::io::MemoryLocationType::GPU, device);
      } catch (const std::exception& error) {
        MORI_UMBP_ERROR("[PoolClient] read stage registration on GPU {}: {}", device, error.what());
      }
      const auto& handle = buffer.ref.mem.fabricHandle;
      ready = buffer.ref.HasHostPtr() && buffer.ref.HasMemoryDesc() &&
              !std::all_of(handle.begin(), handle.end(), [](char byte) { return byte == 0; });
      buffers.push_back(std::move(buffer));
    } else {
      ready = false;
    }
  }
  if (!ready) {
    // The switch was set on purpose. Without the stage the same reads would
    // work and be several times slower, which is easy to miss.
    MORI_UMBP_ERROR(
        "[PoolClient] UMBP_FABRIC_READ_STAGE_MB={}: no exportable buffer of that size on every GPU "
        "({} of {} done)",
        options.bytes_per_device >> 20, buffers.size(), gpus);
    for (const auto& buffer : buffers) {
      if (buffer.ref.Valid()) transfer_engine_->Deregister(buffer.ref);
      platform_->FreeExportable(buffer.base);
    }
    return false;
  }
  read_stage_ = std::make_unique<FabricReadStage>(options, std::move(buffers), gpus);
  MORI_UMBP_INFO(
      "[PoolClient] read stage on: {} MiB on each of {} GPUs, {} windows of {} MiB, {} pushing "
      "GPU(s) of the owner for each, scatter by {}",
      options.bytes_per_device >> 20, gpus, options.windows, read_stage_->WindowBytes() >> 20,
      options.pushers,
      io.fabric_read_stage_sdma && HsaBatchCopyEnabled() ? "the SDMA batch copy"
                                                         : "the gather kernel");
  return true;
}

void PoolClient::ShutdownReadStage() {
  if (read_stage_ == nullptr) return;
  read_stage_->Close();
  for (const auto& buffer : read_stage_->TakeIdleBuffers()) {
    if (transfer_engine_) transfer_engine_->Deregister(buffer.ref);
    platform_->FreeExportable(buffer.base);
  }
  // A call that still holds a window comes back to this object.
  if (read_stage_->AnyOut()) {
    (void)read_stage_.release();
  } else {
    read_stage_.reset();
  }
}

std::vector<size_t> PoolClient::GetRangesStaged(
    const std::vector<std::string>& keys, const std::vector<std::vector<void*>>& dsts,
    const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& src_offsets, const std::vector<size_t>& missed,
    const std::vector<std::optional<RouteGetResult>>& preroutes, std::vector<bool>* results,
    double* remote_bytes) {
  StagedRead read;
  read.names = &keys;
  read.sizes = &sizes;
  read.src_offsets = &src_offsets;
  std::vector<size_t> left;
  {
    size_t pieces = 0;
    for (size_t index : missed) pieces += dsts[index].size();
    read.pieces.reserve(pieces);
    read.keys.reserve(missed.size());
    // One lock and, as a pool is one region, one lookup for nearly all pieces.
    std::shared_lock<std::shared_mutex> lock(registered_mem_mutex_);
    const RegisteredRegion* region = nullptr;
    uint32_t region_id = 0;
    std::vector<const RegisteredRegion*> known;
    for (size_t index : missed) {
      const auto& places = dsts[index];
      StagedRead::Key key;
      key.original = index;
      key.first_piece = read.pieces.size();
      key.pieces = places.size();
      bool taken = places.size() >= kMinStagedPieces;
      bool in_order = true;
      for (size_t r = 0; taken && r < places.size(); ++r) {
        const size_t size = sizes[index][r];
        const auto address = reinterpret_cast<uintptr_t>(places[r]);
        const auto covers = [&](const RegisteredRegion* at) {
          const auto base = reinterpret_cast<uintptr_t>(at->base);
          return address >= base && size <= at->size && address - base <= at->size - size;
        };
        if (places[r] == nullptr || size == 0) {
          taken = false;
          break;
        }
        if (region == nullptr || !covers(region)) {
          region = FindRegisteredRegionLocked(places[r], size);
          if (region == nullptr) {
            taken = false;
            break;
          }
          region_id =
              static_cast<uint32_t>(std::find(known.begin(), known.end(), region) - known.begin());
          if (region_id == known.size()) {
            known.push_back(region);
            read.regions.push_back(region->ref);
          }
        }
        if (r == 0) key.device = region->ref.device;
        taken = region->ref.loc == mori::io::MemoryLocationType::GPU &&
                region->ref.device == key.device && region->ref.HasHostPtr();
        in_order = in_order && src_offsets[index][r] == key.bytes;
        key.bytes += size;
        read.pieces.push_back({address - reinterpret_cast<uintptr_t>(region->base), region_id});
      }
      // The ranges must be the whole object, each byte once: disjoint and inside
      // [0, their sum), with the sum checked against the stored size below.
      taken =
          taken && read_stage_->Serves(key.device) &&
          GatherShapeEligible(places.size(), key.bytes) &&
          (in_order || RangesAreDisjointAndInBounds(key.bytes, sizes[index], src_offsets[index]));
      if (taken && key.bytes > read_stage_->WindowBytes()) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
          MORI_UMBP_WARN(
              "[PoolClient] objects of {} bytes do not fit a window of the read stage ({} bytes): "
              "the owner pushes them piece by piece",
              key.bytes, read_stage_->WindowBytes());
        taken = false;
      }
      if (!taken) {
        read.pieces.resize(key.first_piece);
        left.push_back(index);
        continue;
      }
      read.keys.push_back(key);
    }
  }
  if (read.keys.empty()) return missed;

  std::vector<std::string> route_keys;
  std::vector<size_t> originals;
  route_keys.reserve(read.keys.size());
  originals.reserve(read.keys.size());
  for (const auto& key : read.keys) {
    route_keys.push_back(keys[key.original]);
    originals.push_back(key.original);
  }
  std::vector<std::optional<RouteGetResult>> routes;
  if (!RouteMissedRanges(route_keys, originals, preroutes, nullptr, &routes)) return missed;

  // One group for each owner and GPU of this node.
  std::map<std::pair<std::string, int>, std::vector<size_t>> groups;
  for (size_t k = 0; k < read.keys.size(); ++k) {
    if (!routes[k].has_value()) continue;  // genuinely nowhere in the cluster
    // This node's GPU reads an HBM tier itself; a part of an object, and a
    // route that makes no sense, are GetRangesDirect's too.
    if (routes[k]->tier == TierType::HBM || routes[k]->size != read.keys[k].bytes ||
        routes[k]->node_id == config_.master_config.node_id) {
      left.push_back(read.keys[k].original);
      continue;
    }
    groups[{routes[k]->node_id, read.keys[k].device}].push_back(k);
  }
  for (const auto& [where, group] : groups) {
    const auto& route = *routes[group.front()];
    auto& peer = GetOrConnectPeer(route.node_id, route.peer_address);
    if (!EnsurePeerServiceConnection(peer)) {
      MORI_UMBP_WARN("[PoolClient] staged read: no connection to node='{}' addr='{}' keys={}",
                     route.node_id, route.peer_address, group.size());
      continue;  // misses
    }
    PushAndScatter(read, group, static_cast<::umbp::UMBPPeer::Stub*>(peer.peer_stub.get()), results,
                   &left, remote_bytes);
  }
  read_stage_->LogNowAndThen();
  return left;
}

void PoolClient::PushAndScatter(const StagedRead& read, const std::vector<size_t>& group,
                                ::umbp::UMBPPeer::Stub* stub, std::vector<bool>* results,
                                std::vector<size_t>* left, double* remote_bytes) {
  // Cut into windows. First how many it takes, then as many keys in each: a
  // last window with one object in it would cost a round trip for nothing.
  const auto cut = [&](size_t most_keys) {
    std::vector<StagedChunk> chunks(1);
    uint64_t used = 0;
    for (size_t k : group) {
      if (chunks.back().keys.size() == most_keys ||
          used + read.keys[k].bytes > read_stage_->WindowBytes()) {
        chunks.emplace_back();
        used = 0;
      }
      chunks.back().keys.push_back(k);
      chunks.back().at.push_back(used);
      const uint64_t end = used + read.keys[k].bytes;
      used = (end + kStagedObjectAlignment - 1) / kStagedObjectAlignment * kStagedObjectAlignment;
    }
    return chunks;
  };
  const size_t least = cut(group.size()).size();
  const std::vector<StagedChunk> chunks = cut((group.size() + least - 1) / least);

  // The scatter of one window runs beside the push into the next, on a thread
  // of its own; the last one runs here. Only that thread touches these until it
  // is joined, and it hands its window back itself, so this call never waits
  // for a window that waits for this call.
  FabricReadStage::Lease behind;
  const StagedChunk* behind_chunk = nullptr;
  std::vector<char> behind_ok;
  std::exception_ptr behind_error;
  std::thread behind_thread;
  ScopeExit join{[&] {
    if (behind_thread.joinable()) behind_thread.join();
  }};
  const auto scatter = [&] {
    try {
      ScatterChunk(read, *behind_chunk, &behind, &behind_ok);
    } catch (...) {
      behind_error = std::current_exception();
    }
    // Back to the others, or retired if the copy's end is unknown.
    behind = FabricReadStage::Lease();
  };
  const auto settle = [&] {
    if (behind_chunk == nullptr) return;
    if (behind_thread.joinable()) behind_thread.join();
    const StagedChunk& chunk = *std::exchange(behind_chunk, nullptr);
    if (behind_error != nullptr) std::rethrow_exception(behind_error);
    for (size_t i = 0; i < chunk.keys.size(); ++i) {
      if (behind_ok[i] == 0) continue;
      const auto& key = read.keys[chunk.keys[i]];
      (*results)[key.original] = true;
      *remote_bytes += static_cast<double>(key.bytes);
    }
  };

  for (size_t c = 0; c < chunks.size(); ++c) {
    const StagedChunk& chunk = chunks[c];
    FabricReadStage::Lease lease = read_stage_->Acquire(read.keys[chunk.keys.front()].device);
    if (!lease) {
      // Every window is retired: what is left goes piece by piece, as without
      // a stage.
      for (; c < chunks.size(); ++c)
        for (size_t k : chunks[c].keys) left->push_back(read.keys[k].original);
      break;
    }
    ::umbp::BatchPushKeysRequest request;
    for (size_t i = 0; i < chunk.keys.size(); ++i) {
      const auto& key = read.keys[chunk.keys[i]];
      auto* wanted = request.add_keys();
      wanted->set_key((*read.names)[key.original]);
      auto* range = wanted->add_ranges();
      range->set_object_offset(0);
      range->set_length(key.bytes);
      range->set_offset(lease.window().offset + chunk.at[i]);
      range->set_desc(*lease.window().wire_desc);
    }
    // If this throws, the owner may still be writing: the lease goes out of
    // scope with its copy open and the window is never handed out again.
    std::vector<char> pushed;
    const auto sent = std::chrono::steady_clock::now();
    lease.BeginCopy();
    const bool accepted = SendOwnerPush(&request, stub, &pushed);
    lease.EndCopy();
    read_stage_->NotePush(std::chrono::steady_clock::now() - sent);
    if (!accepted) {
      for (size_t k : chunk.keys) left->push_back(read.keys[k].original);
      continue;
    }
    uint64_t moved = 0;
    for (size_t i = 0; i < chunk.keys.size(); ++i)
      if (pushed[i] != 0) moved += read.keys[chunk.keys[i]].bytes;
    CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL_HELP, {{"traffic", "remote"}},
                static_cast<double>(moved));
    CountMetric(MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL_HELP, {{"traffic", "remote"}},
                static_cast<double>(moved));
    owner_push_bytes_.fetch_add(moved, std::memory_order_relaxed);

    settle();
    behind = std::move(lease);
    behind_ok = std::move(pushed);
    behind_chunk = &chunk;
    if (c + 1 == chunks.size()) {
      scatter();
      continue;
    }
    try {
      behind_thread = std::thread(scatter);
    } catch (const std::system_error&) {
      scatter();  // no thread to be had: one after the other
    }
  }
  settle();
}

void PoolClient::ScatterChunk(const StagedRead& read, const StagedChunk& chunk,
                              FabricReadStage::Lease* lease, std::vector<char>* ok) {
  const auto started = std::chrono::steady_clock::now();
  const int device = read.keys[chunk.keys.front()].device;
  const TransferRef& stage = read_stage_->Ref(device);

  // One plan for each region the pieces are in, built by hand from the engine's
  // own plan for the first piece: a TransferItem carries two descriptors, and
  // one for each of 100,000 pieces costs more than the copy.
  constexpr size_t kNone = std::numeric_limits<size_t>::max();
  std::vector<TransferPlan> plans;
  std::vector<size_t> plan_of(read.regions.size(), kNone);
  uint64_t objects = 0, pieces = 0, bytes = 0;
  for (size_t i = 0; i < chunk.keys.size(); ++i) {
    if ((*ok)[i] == 0) continue;  // the owner had it no more: a miss
    const auto& key = read.keys[chunk.keys[i]];
    const auto& sizes = (*read.sizes)[key.original];
    const auto& offsets = (*read.src_offsets)[key.original];
    const uint64_t object_at = lease->window().offset + chunk.at[i];
    for (size_t r = 0; r < key.pieces; ++r) {
      const auto& piece = read.pieces[key.first_piece + r];
      const size_t from = object_at + offsets[r];
      size_t& at = plan_of[piece.region];
      if (at == kNone) {
        auto builder = transfer_engine_->CreatePlanBuilder(1);
        builder->Add(TransferItem{stage, from, read.regions[piece.region], piece.offset, sizes[r],
                                  /*tag=*/i});
        auto planned = builder->Finish();
        if (planned.plans.size() != 1) {
          // Both ends are memory of one local GPU: some engine always takes it.
          MORI_UMBP_ERROR("[PoolClient] staged read: no engine copies inside GPU {}", device);
          ok->assign(ok->size(), 0);
          return;
        }
        at = plans.size();
        plans.push_back(std::move(planned.plans.front()));
        plans.back().src_offsets.clear();
        plans.back().dst_offsets.clear();
        plans.back().sizes.clear();
        plans.back().tags.clear();
        const size_t expected = (chunk.keys.size() - i) * key.pieces;
        plans.back().src_offsets.reserve(expected);
        plans.back().dst_offsets.reserve(expected);
        plans.back().sizes.reserve(expected);
      }
      AppendSegment(&plans[at], from, piece.offset, sizes[r], /*tag=*/i);
    }
    ++objects;
    pieces += key.pieces;
    bytes += key.bytes;
  }
  if (plans.empty()) return;

  bool copied = false;
  lease->BeginCopy();
  if (config_.io_engine.fabric_read_stage_sdma && HsaBatchCopyEnabled()) {
    std::vector<HsaCopyFragment> fragments;
    fragments.reserve(pieces);
    for (const TransferPlan& plan : plans)
      for (size_t s = 0; s < plan.sizes.size(); ++s)
        fragments.push_back({static_cast<const char*>(plan.src.host_ptr) + plan.src_offsets[s],
                             static_cast<char*>(plan.dst.host_ptr) + plan.dst_offsets[s],
                             plan.sizes[s]});
    std::string error;
    switch (HsaBatchCopy(device, device, fragments.data(), fragments.size(), &error)) {
      case HsaCopyStatus::kDone:
        copied = true;
        break;
      case HsaCopyStatus::kNotTaken: {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
          MORI_UMBP_WARN("[PoolClient] staged read: no SDMA scatter ({}), using the gather kernel",
                         error);
        break;
      }
      case HsaCopyStatus::kFailed:
        throw TransferCompletionUnknown("staged read: SDMA scatter completion unknown: " + error);
    }
  }
  if (!copied) {
    std::vector<TransferFailure> failures;
    auto handle = transfer_engine_->Submit(std::move(plans));
    if (handle != nullptr) {
      handle->Wait(&failures);
    } else {
      ok->assign(ok->size(), 0);
    }
    // Reported once nothing of the plan is in flight (TransferHandle::Wait).
    for (const auto& failure : failures) {
      MORI_UMBP_ERROR("[PoolClient] staged read: scatter failed: code={} msg='{}' {} keys",
                      failure.code, failure.message, failure.tags.size());
      for (size_t tag : failure.tags)
        if (tag < ok->size()) (*ok)[tag] = 0;
    }
  }
  lease->EndCopy();
  read_stage_->NoteScatter(objects, pieces, bytes, std::chrono::steady_clock::now() - started);
}

std::vector<size_t> PoolClient::GetRangesDirect(
    const std::vector<std::string>& keys, const std::vector<std::vector<void*>>& dsts,
    const std::vector<std::vector<size_t>>& sizes,
    const std::vector<std::vector<size_t>>& src_offsets, const std::vector<size_t>& missed,
    const std::vector<std::optional<RouteGetResult>>& preroutes, std::vector<bool>* results,
    double* remote_bytes) {
  std::vector<size_t> direct, staged;
  for (size_t index : missed) {
    bool all = !dsts[index].empty();
    for (size_t r = 0; all && r < dsts[index].size(); ++r)
      all = RangeGoesDirect(dsts[index][r], sizes[index][r]);
    (all ? direct : staged).push_back(index);
  }
  if (direct.empty()) return staged;

  std::vector<std::string> route_keys;
  route_keys.reserve(direct.size());
  for (size_t index : direct) route_keys.push_back(keys[index]);
  std::vector<std::optional<RouteGetResult>> routes;
  if (!RouteMissedRanges(route_keys, direct, preroutes, nullptr, &routes)) return staged;

  std::vector<std::vector<ByteSpan>> spans(direct.size());
  BatchGetPlan plan;
  for (size_t r = 0; r < direct.size(); ++r) {
    const size_t original = direct[r];
    if (!routes[r].has_value()) continue;  // genuinely nowhere in the cluster
    const auto& route = *routes[r];
    if (route.node_id == config_.master_config.node_id || route.size == 0 ||
        route.size > std::numeric_limits<size_t>::max() ||
        !RangesAreDisjointAndInBounds(static_cast<size_t>(route.size), sizes[original],
                                      src_offsets[original])) {
      MORI_UMBP_ERROR("[PoolClient] BatchGetRanges: invalid route/ranges for key='{}' size={}",
                      keys[original], route.size);
      continue;
    }
    size_t total = 0;
    for (size_t j = 0; j < sizes[original].size(); ++j) {
      spans[r].push_back({src_offsets[original][j], sizes[original][j]});
      total += sizes[original][j];
    }
    plan.remote_groups[route.node_id].push_back(
        BatchGetItem{.index = original,
                     .key = &keys[original],
                     .dst = nullptr,
                     .size = static_cast<size_t>(route.size),
                     .dst_bytes = total,
                     .spans = &spans[r],
                     .range_dsts = &dsts[original],
                     .route = route});
  }
  // No re-cache: the caller's ranges hold only the spans it asked for.
  ExecuteRemoteBatchGetPlan(plan, results, /*recache_remote=*/false, {});
  uint64_t whole = 0, whole_bytes = 0, partial = 0, partial_bytes = 0;
  for (const auto& [node, items] : plan.remote_groups) {
    for (const auto& item : items) {
      if (!(*results)[item.index]) continue;
      *remote_bytes += static_cast<double>(item.dst_bytes);
      if (RangesTileObjectInOrder(item.size, sizes[item.index], src_offsets[item.index])) {
        ++whole;
        whole_bytes += item.dst_bytes;
      } else {
        ++partial;
        partial_bytes += item.dst_bytes;
      }
    }
  }
  ranged_read_stats_.remote_whole.fetch_add(whole, std::memory_order_relaxed);
  ranged_read_stats_.remote_whole_bytes.fetch_add(whole_bytes, std::memory_order_relaxed);
  ranged_read_stats_.remote_partial.fetch_add(partial, std::memory_order_relaxed);
  ranged_read_stats_.remote_partial_bytes.fetch_add(partial_bytes, std::memory_order_relaxed);
  return staged;
}

std::unique_ptr<PoolClient::RemoteGetInFlight> PoolClient::SubmitRemoteBatchGet(
    const std::vector<BatchGetItem>& items, std::vector<bool>* results) {
  if (items.empty()) return nullptr;
  auto fail_all = [&] {
    for (const auto& item : items) (*results)[item.index] = false;
  };
  if (peer_directory_ == nullptr) {
    MORI_UMBP_ERROR("[PoolClient] SubmitRemoteBatchGet: no RDMA engine configured (items={})",
                    items.size());
    fail_all();
    return nullptr;
  }

  const auto& first = items.front();
  PhaseTimer peer_timer(t_remote_leg ? t_remote_leg->peer : nullptr);
  auto& peer = GetOrConnectPeer(first.route.node_id, first.route.peer_address);
  const bool peer_ready = EnsurePeerServiceConnection(peer);
  peer_timer.Stop();
  if (!peer_ready) {
    MORI_UMBP_WARN(
        "[PoolClient] SubmitRemoteBatchGet: peer service connection unavailable, node='{}' "
        "addr='{}' items={}",
        first.route.node_id, first.route.peer_address, items.size());
    fail_all();
    return nullptr;
  }
  auto* stub = static_cast<::umbp::UMBPPeer::Stub*>(peer.peer_stub.get());

  // A host-resident tier into exportable HBM: the owner's GPU writes it
  // straight here, and nothing is left in flight.
  if (TryOwnerPush(items, peer, results)) return nullptr;

  auto inflight = std::make_unique<RemoteGetInFlight>();
  inflight->peer = &peer;

  // resolve RPC + per-key validation; failed keys already written to *results.
  if (!PrepareRemoteGetEntries(items, peer, stub, &inflight->entries, results)) {
    return nullptr;
  }
  // A batch given up between here and the post never reaches
  // WaitRemoteBatchGet, where the peer is told its copies are no longer needed.
  // Tell it on the way out, so they do not wait for their read leases.
  auto abandon = [&] {
    for (auto& entry : inflight->entries) entry.failed = true;
    ValidateRemoteGetEntries(peer, inflight->entries);
  };

  // Everything between the resolve reply and the RDMA being in flight.
  PhaseTimer build_timer(t_remote_leg ? t_remote_leg->build : nullptr);
  PhaseTimer items_timer(t_remote_leg ? t_remote_leg->build_items : nullptr);
  std::vector<TransferItem> transfer_items;
  if (!BuildRemoteGetTransfers(inflight->entries, first.route.node_id, &transfer_items)) {
    MORI_UMBP_WARN(
        "[PoolClient] SubmitRemoteBatchGet: BuildRemoteGetTransfers failed, node='{}' entries={}",
        first.route.node_id, inflight->entries.size());
    for (auto& entry : inflight->entries) (*results)[entry.result_index] = false;
    abandon();
    return nullptr;
  }

  // Drop items whose entry failed during build (peer published no buffer etc.).
  std::vector<TransferItem> active;
  active.reserve(transfer_items.size());
  for (auto& item : transfer_items) {
    if (!inflight->entries[item.tag].failed) active.push_back(std::move(item));
  }
  if (active.empty()) {
    for (auto& entry : inflight->entries) {
      if (entry.failed) (*results)[entry.result_index] = false;
    }
    abandon();
    return nullptr;
  }

  items_timer.Stop();
  PhaseTimer plan_timer(t_remote_leg ? t_remote_leg->build_plan : nullptr);
  TransferPlanSet planned = transfer_engine_->Plan(active);
  if (t_remote_leg != nullptr) {
    if (t_remote_leg->items != nullptr) *t_remote_leg->items += active.size();
    if (t_remote_leg->plans != nullptr) *t_remote_leg->plans += planned.plans.size();
    if (t_remote_leg->bounce != nullptr) {
      for (const auto& p : planned.plans) {
        if (p.uses_bounce) *t_remote_leg->bounce += 1;
      }
    }
  }
  ApplyRejectedTags(inflight->entries, planned.rejected_tags, "RemoteGet");
  if (planned.plans.empty()) {
    for (auto& entry : inflight->entries) {
      if (entry.failed) (*results)[entry.result_index] = false;
    }
    abandon();
    return nullptr;
  }
  // POST; do NOT wait.  Everything the post references is owned by the returned
  // handle, including any bytes staged through the engine's bounce pool.
  plan_timer.Stop();
  PhaseTimer post_timer(t_remote_leg ? t_remote_leg->build_post : nullptr);
  inflight->handle = transfer_engine_->Submit(std::move(planned.plans));
  if (inflight->handle == nullptr) {
    for (auto& entry : inflight->entries) (*results)[entry.result_index] = false;
    abandon();
    return nullptr;
  }
  return inflight;
}

void PoolClient::WaitRemoteBatchGet(RemoteGetInFlight& f, std::vector<bool>* results,
                                    bool recache_remote) {
  if (f.drained) return;
  f.drained = true;
  std::vector<TransferFailure> failures;
  {
    PhaseTimer wait_timer(t_remote_leg ? t_remote_leg->wait : nullptr);
    if (f.handle != nullptr) f.handle->Wait(&failures);
  }
  {
    PhaseTimer final_timer(t_remote_leg ? t_remote_leg->final_ : nullptr);
    ApplyTransferFailures(f.entries, failures, "RemoteGet");
  }
  // Before anything is reported or re-cached: a read the peer cannot vouch for
  // must not become a hit, nor be installed locally under the key.  Timed on
  // its own, outside `final_`, because it is a network round trip.
  if (f.peer != nullptr) {
    PhaseTimer check_timer(t_remote_leg ? t_remote_leg->check : nullptr);
    ValidateRemoteGetEntries(*f.peer, f.entries);
  }
  // Nothing to copy out here even for a staged read: the engine owns its bounce
  // pool and lands the bytes in the user's dst before its Wait returns.
  PhaseTimer final_timer(t_remote_leg ? t_remote_leg->final_ : nullptr);
  FinalizeRemoteGetEntries(f.entries, results, recache_remote);
}

bool PoolClient::PrepareRemoteGetEntries(const std::vector<BatchGetItem>& items,
                                         PeerConnection& peer, ::umbp::UMBPPeer::Stub* stub,
                                         std::vector<RemoteGetEntry>* entries,
                                         std::vector<bool>* results) {
  entries->clear();

  // Ask the peer to omit the buffer descriptors once we have already hydrated
  // them (from the GetPeerInfo handshake, or a prior resolve).  A wrong guess
  // is safe: a missing descriptor is caught by the transfer-build guard and the
  // entry degrades to a miss, never a corrupt read.
  const bool have_descs =
      peer_directory_ != nullptr && peer_directory_->HasRemoteBuffers(peer.node_id);

  ::umbp::BatchResolveKeysRequest resolve_req;
  // A ranged read says what its ranges add up to: the owner counts that for
  // the key's class, not the object.
  const bool ranged =
      std::any_of(items.begin(), items.end(), [](const auto& item) { return item.Ranged(); });
  for (const auto& item : items) {
    resolve_req.add_keys(*item.key);
    if (ranged) resolve_req.add_ranged_bytes(item.Ranged() ? item.DstBytes() : 0);
  }
  resolve_req.set_omit_descs(have_descs);

  DecodedBatchResolve decoded;
  const auto retry_timeout = ResolveBusyRetryTimeout();
  const auto retry_deadline = std::chrono::steady_clock::now() + retry_timeout;
  std::chrono::milliseconds backoff{1};
  size_t busy_attempts = 0;
  while (true) {
    ::umbp::BatchResolveKeysResponse resolve_resp;
    grpc::ClientContext resolve_ctx;
    const auto remaining = retry_deadline - std::chrono::steady_clock::now();
    if (remaining <= std::chrono::steady_clock::duration::zero()) {
      MORI_UMBP_WARN("[PoolClient] BatchResolveKeys BUSY timeout on {} after {} attempts",
                     items.front().route.node_id, busy_attempts);
      for (const auto& item : items) (*results)[item.index] = false;
      return false;
    }
    resolve_ctx.set_deadline(std::chrono::system_clock::now() + remaining);
    grpc::Status resolve_status;
    {
      PhaseTimer resolve_timer(t_remote_leg ? t_remote_leg->resolve : nullptr);
      resolve_status = stub->BatchResolveKeys(&resolve_ctx, resolve_req, &resolve_resp);
    }
    if (!resolve_status.ok() ||
        BatchResolveKeyCount(resolve_resp) != static_cast<int>(items.size())) {
      MORI_UMBP_WARN("[PoolClient] BatchResolveKeys failed on {}: {}", items.front().route.node_id,
                     resolve_status.error_message());
      for (const auto& item : items) (*results)[item.index] = false;
      return false;
    }

    {
      PhaseTimer decode_timer(t_remote_leg ? t_remote_leg->decode : nullptr);
      decoded = DecodeBatchResolveResponse(resolve_resp);
    }
    if (decoded.keys.size() != items.size()) {
      // Malformed (mismatched parallel arrays); fail the whole batch rather
      // than partially reading it.
      MORI_UMBP_WARN("[PoolClient] BatchResolveKeys malformed response on {}: {} keys for {} items",
                     items.front().route.node_id, decoded.keys.size(), items.size());
      for (const auto& item : items) (*results)[item.index] = false;
      return false;
    }

    const bool busy = std::any_of(decoded.keys.begin(), decoded.keys.end(), [](const auto& key) {
      return key.outcome == ResolveOutcome::kBusy;
    });
    if (!busy) break;

    // Discard the ENTIRE response.  Keeping its successful SSD entries while
    // retrying only BUSY keys would pin their leases and can make forward
    // progress impossible; it can also leave stale page locations if a retry
    // outlives the lease.
    ++busy_attempts;
    const auto sleep_for =
        std::min(backoff, std::chrono::duration_cast<std::chrono::milliseconds>(
                              retry_deadline - std::chrono::steady_clock::now()));
    if (sleep_for.count() > 0) std::this_thread::sleep_for(sleep_for);
    backoff = std::min(backoff * 2, std::chrono::milliseconds{50});
  }
  // Hydrate the batch-level descriptors once (skipped when the peer honored
  // omit_descs and sent none).
  if (!decoded.descs.empty()) peer_directory_->CacheRemoteBuffers(peer.node_id, decoded.descs);

  entries->reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto& key = decoded.keys[i];
    if (!key.found) {
      if (key.outcome == ResolveOutcome::kFailed) {
        MORI_UMBP_ERROR("[PoolClient] BatchGet: peer reported permanent resolve failure key='{}'",
                        *item.key);
      }
      (*results)[item.index] = false;
      continue;
    }
    if (key.size != item.size) {
      MORI_UMBP_WARN("[PoolClient] BatchGet: size mismatch for key='{}' (wanted {}, got {})",
                     *item.key, item.size, key.size);
      (*results)[item.index] = false;
      continue;
    }
    if (!SizeMatchesAllocation(item.size, key.pages.size(), decoded.page_size)) {
      MORI_UMBP_ERROR("[PoolClient] BatchGet: malformed slot for key='{}'", *item.key);
      (*results)[item.index] = false;
      continue;
    }

    RemoteGetEntry entry;
    entry.result_index = item.index;
    entry.item = &item;
    entry.plan.page_size = decoded.page_size;
    // Per key, because a resolve batch may now be served from several media at
    // once; the pages below are indices into THIS backend's buffers.
    entry.plan.backend_id = key.backend_id;
    entry.plan.pages = std::move(decoded.keys[i].pages);
    entry.generation = key.generation;
    // Descriptors were hydrated batch-level above; the per-entry plan carries
    // none (BuildRemoteGetTransfers' EnsureBufferDescsCached call is a no-op on
    // an empty list and the read path resolves descriptors by buffer_index).
    entries->push_back(std::move(entry));
  }

  return !entries->empty();
}

bool PoolClient::BuildRemoteGetTransfers(std::vector<RemoteGetEntry>& entries,
                                         const std::string& node_id,
                                         std::vector<TransferItem>* items) {
  items->clear();

  // Batch-level descs were already hydrated by PrepareRemoteGetEntries; any
  // per-entry ones are folded in here before the snapshots (see
  // BuildRemotePutTransfers for why one snapshot per backend beats a lock per
  // page — and why one snapshot per PEER would index the wrong medium now that
  // a resolve batch can span media).
  for (const auto& entry : entries) {
    if (!entry.plan.descs.empty()) peer_directory_->CacheRemoteBuffers(node_id, entry.plan.descs);
  }
  std::array<std::vector<TransferRef>, kMaxBackendsPerPeer> snapshots;
  std::array<bool, kMaxBackendsPerPeer> snapped{};
  auto buffers_for = [&](uint32_t backend_id) -> const std::vector<TransferRef>& {
    static const std::vector<TransferRef> kNone;
    if (backend_id >= kMaxBackendsPerPeer) return kNone;
    if (!snapped[backend_id]) {
      snapshots[backend_id] = peer_directory_->RemoteBufferSnapshot(node_id, backend_id);
      snapped[backend_id] = true;
    }
    return snapshots[backend_id];
  };

  for (size_t idx = 0; idx < entries.size(); ++idx) {
    auto& entry = entries[idx];
    // DstBytes(), not size: a ranged entry's destination is an arena slice
    // holding only the spans.  Passing the object size would make
    // FindRegisteredMemory's containment check reject a slice that sits near
    // the end of the arena, silently downgrading a zero-copy read to a staged
    // one instead of failing.
    TransferRef dst;
    uint64_t dst_base = 0;
    if (entry.item->range_dsts != nullptr) {
      // Each span below resolves its own registered destination.
    } else if (entry.item->dst_ref != nullptr) {
      dst = *entry.item->dst_ref;
      dst_base = entry.item->dst_ref_offset;
    } else {
      std::tie(dst, dst_base) = UserBufferRef(entry.item->dst, entry.item->DstBytes());
    }
    const std::vector<TransferRef>& remote = buffers_for(entry.plan.backend_id);

    // Shared by both shapes: a page the peer never published means this key
    // cannot be read at all, so the entry fails whole rather than partially.
    auto peer_buffer = [&](const PageLocation& page) -> const TransferRef* {
      if (page.buffer_index >= remote.size() || !remote[page.buffer_index].HasMemoryDesc()) {
        MORI_UMBP_ERROR(
            "[PoolClient] BuildRemoteGetTransfers: peer published no buffer, "
            "key='{}' backend={} buffer_index={} peer_buffers={} page_index={}",
            (entry.item && entry.item->key) ? *entry.item->key : std::string{"<null>"},
            entry.plan.backend_id, page.buffer_index, remote.size(), page.page_index);
        return nullptr;
      }
      return &remote[page.buffer_index];
    };

    std::vector<TransferItem> entry_items;

    if (entry.item->Ranged()) {
      // Move only the requested spans, laid down back-to-back at the
      // destination in the caller's span order.  The spans are NOT assumed
      // ascending — a packed multi-component KV pool emits them interleaved —
      // so each is walked independently and any merging is left to the engine's
      // planner, which coalesces adjacent segments per MR pair anyway.
      //
      // One item per (span x page it touches), so the page count alone is not
      // the bound.
      entry_items.reserve(entry.item->spans->size() + entry.plan.pages.size());
      size_t packed_cursor = 0;
      for (size_t r = 0; r < entry.item->spans->size(); ++r) {
        const auto& span = (*entry.item->spans)[r];
        TransferRef span_dst = dst;
        uint64_t span_base = dst_base + packed_cursor;
        if (entry.item->range_dsts != nullptr) {
          // Straight into the caller's own range rather than packed at `dst`.
          if (r >= entry.item->range_dsts->size()) {
            entry.failed = true;
            entry_items.clear();
            break;
          }
          std::tie(span_dst, span_base) = UserBufferRef((*entry.item->range_dsts)[r], span.size);
        }
        const bool walked = ForEachRangePageFragment(
            entry.plan.pages, entry.plan.page_size, entry.item->size, span.object_offset, span.size,
            [&](size_t page_index, uint64_t tier_offset, size_t fragment, size_t copied) {
              const TransferRef* buf = peer_buffer(entry.plan.pages[page_index]);
              if (buf == nullptr) return false;
              TransferItem item;
              item.tag = idx;
              item.src = *buf;
              item.src_offset = tier_offset;
              item.dst = span_dst;
              item.dst_offset = span_base + copied;
              item.size = fragment;
              entry_items.push_back(std::move(item));
              return true;
            });
        if (!walked) {
          MORI_UMBP_ERROR(
              "[PoolClient] BuildRemoteGetTransfers: span [{},{}) outside object, key='{}' size={}",
              span.object_offset, span.object_offset + span.size,
              (entry.item && entry.item->key) ? *entry.item->key : std::string{"<null>"},
              entry.item->size);
          entry.failed = true;
          entry_items.clear();
          break;
        }
        packed_cursor += span.size;
      }
    } else {
      entry_items.reserve(entry.plan.pages.size());
      for (size_t p = 0; p < entry.plan.pages.size(); ++p) {
        const TransferRef* buf = peer_buffer(entry.plan.pages[p]);
        if (buf == nullptr) {
          entry.failed = true;
          entry_items.clear();
          break;
        }
        TransferItem item;
        item.tag = idx;
        item.src = *buf;
        item.src_offset =
            static_cast<uint64_t>(entry.plan.pages[p].page_index) * entry.plan.page_size;
        item.dst = dst;
        item.dst_offset = dst_base + static_cast<uint64_t>(p) * entry.plan.page_size;
        item.size =
            LogicalPageBytes(p, entry.plan.pages.size(), entry.plan.page_size, entry.item->size);
        entry_items.push_back(std::move(item));
      }
    }

    if (!entry_items.empty()) {
      items->insert(items->end(), std::make_move_iterator(entry_items.begin()),
                    std::make_move_iterator(entry_items.end()));
    }
  }
  return true;
}

void PoolClient::FinalizeRemoteGetEntries(std::vector<RemoteGetEntry>& entries,
                                          std::vector<bool>* results, bool recache_remote) {
  for (auto& entry : entries) {
    if (entry.failed) {
      (*results)[entry.result_index] = false;
      continue;
    }
    // Bytes that actually crossed the wire, which for a ranged entry is the
    // span total and not the object size.  Reporting the object size here would
    // overstate remote GET bandwidth by the whole read-amplification factor the
    // ranged path exists to remove.
    const double moved = static_cast<double>(entry.item->DstBytes());
    CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL_HELP, {{"traffic", "remote"}},
                moved);
    CountMetric(MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL_HELP, {{"traffic", "remote"}},
                moved);
    (*results)[entry.result_index] = true;

    // Only the ordinary whole-object path may re-cache the caller buffer here because ranges can
    // leave gaps.
    if (recache_remote && entry.item && !entry.item->Ranged()) {
      MaybeReCacheAfterRemote(*entry.item->key, entry.item->dst, entry.item->size);
    }
  }
}

void PoolClient::ValidateRemoteGetEntries(PeerConnection& peer,
                                          std::vector<RemoteGetEntry>& entries) {
  if (!RemoteReadValidateEnabled()) return;

  // Name every entry that carries a generation.  0 means the medium does not
  // stamp copies, or the peer predates the field and so has no ValidateReads to
  // call either.  The answer matters only for reads that landed (`asked`); a
  // read that already failed is listed so the peer can stop holding its copy
  // for us, which is what `release` asks for the whole list.
  ::umbp::ValidateReadsRequest req;
  req.set_release(true);
  std::vector<size_t> asked;    // entries whose answer is used
  std::vector<int> asked_slot;  // their position in the request
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& entry = entries[i];
    if (entry.generation == 0) continue;
    if (!entry.failed) {
      asked.push_back(i);
      asked_slot.push_back(req.keys_size());
    }
    req.add_keys(*entry.item->key);
    req.add_backend_id(entry.plan.backend_id);
    req.add_generation(entry.generation);
  }
  if (req.keys_size() == 0) return;

  auto drop = [&](const std::vector<size_t>& which, const char* reason) {
    for (size_t i : which) entries[i].failed = true;
    CountMetric(MORI_UMBP_METRIC_CLIENT_REMOTE_GET_DROPPED_TOTAL,
                MORI_UMBP_METRIC_CLIENT_REMOTE_GET_DROPPED_TOTAL_HELP, {{"reason", reason}},
                static_cast<double>(which.size()));
  };

  // Fail closed.  A peer that stamped a generation is new enough to answer, so
  // any error here (UNIMPLEMENTED included) means the bytes are unconfirmed,
  // and an unconfirmed read is exactly what this check exists to refuse.
  auto* stub = static_cast<::umbp::UMBPPeer::Stub*>(peer.peer_stub.get());
  ::umbp::ValidateReadsResponse resp;
  grpc::Status status(grpc::StatusCode::UNAVAILABLE, "no peer stub");
  if (stub != nullptr) {
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + ResolveBusyRetryTimeout());
    status = stub->ValidateReads(&ctx, req, &resp);
  }
  if (!status.ok() || resp.still_valid_size() != req.keys_size()) {
    // Nothing landed: the call was only a release, and the leases time out.
    if (asked.empty()) return;
    MORI_UMBP_WARN("[PoolClient] ValidateReads failed on {} ({} keys): {}", peer.node_id,
                   asked.size(), status.ok() ? "answer count mismatch" : status.error_message());
    drop(asked, "unverified");
    return;
  }

  std::vector<size_t> stale;
  for (size_t j = 0; j < asked.size(); ++j) {
    if (!resp.still_valid(asked_slot[j])) stale.push_back(asked[j]);
  }
  if (stale.empty()) return;
  MORI_UMBP_WARN(
      "[PoolClient] BatchGet: {} of {} remote reads from {} changed under the read, returned "
      "as misses (first key='{}')",
      stale.size(), asked.size(), peer.node_id, *entries[stale.front()].item->key);
  drop(stale, "stale");
}

// ---------------------------------------------------------------------------
//  Cluster-wide existence check
// ---------------------------------------------------------------------------

bool PoolClient::Exists(const std::string& key) {
  auto v = BatchExists({key});
  return !v.empty() && v.front();
}

size_t PoolClient::BatchPrefetch(const std::vector<std::string>& keys) {
  if (!initialized_ || default_pool_ == nullptr || config_.prefetch_budget_bytes == 0) return 0;
  // Keys about to be read: leased as a lookup's are.
  const auto here =
      LookupsLease() ? default_pool_->Lookup(keys) : default_pool_->BatchContains(keys);
  std::vector<std::string> local;
  std::vector<size_t> elsewhere;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (i < here.size() && here[i]) {
      local.push_back(keys[i]);
    } else {
      elsewhere.push_back(i);
    }
  }
  size_t started = default_pool_->Prefetch(local, config_.prefetch_budget_bytes);
  if (elsewhere.empty() || !CanInstallLocally()) return started;

  // Pulled from their owners into this node's medium, so the read is local.
  std::vector<std::optional<RouteGetResult>> routes(keys.size());
  if (!RouteGetsInto(keys, elsewhere, /*exclude_self=*/true, &routes)) return started;
  for (size_t i : elsewhere) {
    const auto& route = routes[i];
    if (route.has_value() &&
        ShouldAdmitReCache(/*cache_remote_fetches=*/true, config_.cache_remote_admission,
                           config_.admission_max_block_bytes, route->size) &&
        QueueWholeObjectPull(keys[i], route->size, *route)) {
      ++started;
    }
  }
  return started;
}

bool PoolClient::LookupsLease() const {
  // In the master mode the master picks DRAM's victims without knowing of
  // leases: a key a lookup keeps leasing would be picked, refused and picked
  // again, and eviction would stall.  There a lookup leases nothing, as
  // before leases.
  return !(master_client_ != nullptr && config_.eviction_mode == PeerEvictionMode::kMaster);
}

std::vector<bool> PoolClient::BatchExists(const std::vector<std::string>& keys) {
  return ExistsInPool(keys, /*lease=*/true);
}

std::vector<bool> PoolClient::BatchContains(const std::vector<std::string>& keys) {
  return ExistsInPool(keys, /*lease=*/false);
}

std::vector<bool> PoolClient::ExistsInPool(const std::vector<std::string>& keys, bool lease) {
  if (!initialized_ || keys.empty()) return std::vector<bool>(keys.size(), false);

  auto& counters = lookup_stats_[lease ? 0 : 1];
  // One logical batch, including classification, optional RPC and result merging.
  // Exists delegates here through BatchExists and must not add another timer.
  detail::ScopedLookupTimer total_timer(metric_sink_ ? &counters[0] : nullptr);

  // Local-first: this node's own backends answer conclusively for the keys they
  // hold, so a batch that is entirely local needs no master round trip at all.
  // The misses are NOT conclusive -- a peer may hold them -- so they still go to
  // the master, and only they do.
  std::vector<bool> out(keys.size(), false);
  std::vector<std::string> unknown;
  std::vector<size_t> unknown_indices;
  if (config_.local_first) {
    // Containment, not resolution: this only needs to know whether the key is
    // here. A resolve would heap-copy the page vector of every key it finds,
    // and every byte of that is discarded one line below.  A lookup leases
    // what it finds (PeerPool::Lookup); BatchContains changes nothing.
    if (default_pool_ != nullptr) {
      const auto local = [&] {
        // Only the pool call: do not charge result merging or RPC work to local.
        detail::ScopedLookupTimer local_timer(metric_sink_ ? &counters[1] : nullptr);
        return lease && LookupsLease() ? default_pool_->Lookup(keys)
                                       : default_pool_->BatchContains(keys);
      }();
      for (size_t i = 0; i < keys.size() && i < local.size(); ++i) out[i] = local[i];
    }
    for (size_t i = 0; i < keys.size(); ++i) {
      if (!out[i]) {
        unknown.push_back(keys[i]);
        unknown_indices.push_back(i);
      }
    }
    if (unknown.empty()) return out;
  } else {
    unknown = keys;
    unknown_indices.resize(keys.size());
    std::iota(unknown_indices.begin(), unknown_indices.end(), 0);
  }

  // With no master this node is the whole cluster, so what it does not hold
  // does not exist.  `out` already carries that answer.
  if (!HasMaster()) return out;

  std::vector<bool> remote;
  auto status = master_client_->BatchLookup(unknown, &remote);
  // A lookup failure must not downgrade a local hit to a miss: the local half of
  // the answer did not depend on the RPC.  Only the keys we could not answer
  // ourselves fall back to false.
  if (!status.ok() || remote.size() != unknown.size()) return out;
  for (size_t j = 0; j < unknown_indices.size(); ++j) {
    if (remote[j]) out[unknown_indices[j]] = true;
  }
  return out;
}

size_t PoolClient::BatchTouch(const std::vector<std::string>& keys) {
  if (!initialized_ || keys.empty() || default_pool_ == nullptr) return 0;
  // In the master eviction modes victims follow the master's recency, which
  // hears of uses only through these reports.
  if (master_client_ != nullptr) master_client_->NoteLocalReads(keys);
  return default_pool_->BatchTouch(keys);
}

size_t PoolClient::BatchRemove(const std::vector<std::string>& keys) {
  if (!initialized_ || keys.empty() || default_pool_ == nullptr || master_client_) return 0;
  size_t freed = 0;
  for (const auto& result : default_pool_->Evict(keys, PoolEvictMode::kDiscard)) {
    if (result.outcome == PoolEvictOutcome::kFreed) ++freed;
  }
  return freed;
}

std::vector<bool> PoolClient::BatchDiscard(const std::vector<std::string>& keys) {
  std::vector<bool> gone(keys.size(), false);
  if (!initialized_ || keys.empty() || default_pool_ == nullptr) return gone;
  // This node's copies.  The backend queues a REMOVE event for each, so a
  // master hears of it on the next heartbeat.
  std::vector<size_t> missed;
  const auto local = default_pool_->Evict(keys, PoolEvictMode::kDiscard);
  for (size_t i = 0; i < keys.size(); ++i) {
    if (i < local.size() && local[i].outcome == PoolEvictOutcome::kFreed) {
      gone[i] = true;
    } else {
      missed.push_back(i);
    }
  }
  if (master_client_ == nullptr || missed.empty()) return gone;

  // The rest may sit on another node: ask the master where, then that node.
  std::vector<std::string> route_keys;
  route_keys.reserve(missed.size());
  for (size_t index : missed) route_keys.push_back(keys[index]);
  std::unordered_set<std::string> excludes{config_.master_config.node_id};
  std::vector<std::optional<RouteGetResult>> routes;
  auto status = master_client_->BatchRouteGet(route_keys, excludes, &routes);
  if (!status.ok()) return gone;
  routes.resize(route_keys.size());
  struct Target {
    std::string peer_address;
    std::vector<size_t> indices;  // into `keys`
  };
  std::map<std::string, Target> by_node;
  for (size_t j = 0; j < missed.size(); ++j) {
    if (!routes[j].has_value() || routes[j]->node_id.empty()) continue;
    Target& target = by_node[routes[j]->node_id];
    target.peer_address = routes[j]->peer_address;
    target.indices.push_back(missed[j]);
  }
  for (auto& [node_id, target] : by_node) {
    PeerConnection& peer = GetOrConnectPeer(node_id, target.peer_address);
    if (!EnsurePeerServiceConnection(peer)) continue;
    auto* stub = static_cast<::umbp::UMBPPeer::Stub*>(peer.peer_stub.get());
    if (stub == nullptr) continue;
    ::umbp::EvictKeyRequest request;
    for (size_t index : target.indices) request.add_keys(keys[index]);
    ::umbp::EvictKeyResponse response;
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
    if (!stub->EvictKey(&ctx, request, &response).ok()) continue;
    for (int j = 0; j < response.evicted_size() && j < static_cast<int>(target.indices.size());
         ++j) {
      if (response.evicted(j).bytes_freed() > 0)
        gone[target.indices[static_cast<size_t>(j)]] = true;
    }
  }
  return gone;
}

bool PoolClient::SetLocalEvictionHooks(LocalEvictionHooks hooks) {
  if (!initialized_ || default_pool_ == nullptr) return false;
  PeerPool::DropObserver observer;
  observer.will_drop = std::move(hooks.will_drop);
  observer.dropped = std::move(hooks.dropped);
  observer.cleared = std::move(hooks.cleared);
  default_pool_->SetDropObserver(std::move(observer));
  const bool own_victims = !master_client_ || config_.eviction_mode == PeerEvictionMode::kLocal;
  if (own_victims) {
    PeerPool::EvictionCandidateSource source;
    const bool held = static_cast<bool>(hooks.candidates);
    if (held) {
      source = [candidates = std::move(hooks.candidates)](
                   TierType tier, const std::string&,
                   uint64_t bytes) -> std::optional<std::vector<EvictionOffer>> {
        auto offers = candidates(tier, bytes);
        // None: the pool goes by its own order at once, not after the wait
        // an empty answer would cost it.
        if (offers.empty()) return std::nullopt;
        return offers;
      };
    }
    default_pool_->SetEvictionCandidateSource(std::move(source), /*in_process=*/true, held);
  } else if (hooks.candidates) {
    MORI_UMBP_INFO(
        "[PoolClient] local eviction candidates ignored: this node's victims are ranked by the "
        "master");
  }
  return true;
}

size_t PoolClient::BatchSetKeyClass(const std::string& pool, const std::vector<std::string>& keys,
                                    const std::vector<uint32_t>& tags,
                                    const std::vector<uint64_t>& labels) {
  if (!initialized_ || default_pool_ == nullptr) return 0;
  return default_pool_->Rules().Retag(pool, keys, tags, labels);
}

bool PoolClient::ListPoolObjects(uint64_t cursor, uint64_t epoch, uint32_t max_objects,
                                 uint32_t slice_us, PoolObjectPage* page) {
  if (!initialized_ || default_pool_ == nullptr || page == nullptr) return false;
  default_pool_->Rules().ListObjects(cursor, epoch, max_objects, int64_t{slice_us} * 1000, page);
  return true;
}

bool PoolClient::SetPoolRules(const std::string& pool, const std::string& table_json,
                              std::string* error) {
  if (!initialized_ || default_pool_ == nullptr) {
    if (error != nullptr) *error = "the pool is not initialized";
    return false;
  }
  std::string reason;
  if (!default_pool_->Rules().SetTableJson(pool, table_json, &reason)) {
    MORI_UMBP_WARN("[PoolClient] pool rules for '{}' rejected: {}", pool, reason);
    if (error != nullptr) *error = reason;
    return false;
  }
  MORI_UMBP_INFO("[PoolClient] pool rules for '{}' replaced", pool);
  return true;
}

std::string PoolClient::GetPoolRulesState() {
  if (!initialized_ || default_pool_ == nullptr) return {};
  return default_pool_->Rules().StateJson(default_pool_->EvictionWatermarksInForce());
}

bool PoolClient::SetEvictionWatermarks(const std::string& tier, double high_watermark,
                                       double low_watermark, std::string* error) {
  if (!initialized_ || default_pool_ == nullptr) {
    if (error != nullptr) *error = "the pool is not initialized";
    return false;
  }
  for (TierType type : {TierType::HBM, TierType::DRAM, TierType::SSD}) {
    if (tier == TierTypeName(type)) {
      return default_pool_->SetEvictionWatermarks(type, high_watermark, low_watermark, error);
    }
  }
  // One backend, under the name the state's eviction_watermarks lists it by.
  static constexpr std::string_view kBackend = "backend:";
  if (tier.size() > kBackend.size() && tier.compare(0, kBackend.size(), kBackend) == 0) {
    return default_pool_->SetEvictionWatermarks(TierType::UNKNOWN, high_watermark, low_watermark,
                                                error, tier.substr(kBackend.size()));
  }
  if (error != nullptr) {
    *error = "unknown tier '" + tier + "' (HBM, DRAM, SSD or backend:<name>)";
  }
  return false;
}

// ---------------------------------------------------------------------------
//  External KV
// ---------------------------------------------------------------------------

bool PoolClient::ReportExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier) {
  if (!initialized_) return false;
  if (hashes.empty()) return true;
  // External KV placement lives only in the master's index; with no master
  // there is no such index and nothing to report to.
  if (!HasMaster()) return true;
  return master_client_->ReportExternalKvBlocks(config_.master_config.node_id, hashes, tier).ok();
}

bool PoolClient::RevokeExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier) {
  if (!initialized_) return false;
  if (hashes.empty()) return true;
  if (!HasMaster()) return true;
  return master_client_->RevokeExternalKvBlocks(config_.master_config.node_id, hashes, tier).ok();
}

bool PoolClient::RevokeAllExternalKvBlocksAtTier(TierType tier) {
  if (!initialized_) return false;
  if (!HasMaster()) return true;
  return master_client_->RevokeAllExternalKvBlocksAtTier(config_.master_config.node_id, tier).ok();
}

bool PoolClient::MatchExternalKv(const std::vector<std::string>& hashes,
                                 std::vector<MasterClient::ExternalKvNodeMatch>* out_matches,
                                 bool count_as_hit) {
  if (!initialized_) return false;
  if (!HasMaster()) return true;
  return master_client_->MatchExternalKv(hashes, out_matches, count_as_hit).ok();
}

bool PoolClient::GetExternalKvHitCounts(
    const std::vector<std::string>& hashes,
    std::vector<MasterClient::ExternalKvHitCountEntry>* out_entries) {
  if (!initialized_) return false;
  if (!HasMaster()) return true;
  return master_client_->GetExternalKvHitCounts(hashes, out_entries).ok();
}

// ---------------------------------------------------------------------------
//  Peer connection cache
// ---------------------------------------------------------------------------

PoolClient::PeerConnection& PoolClient::GetOrConnectPeer(const std::string& node_id,
                                                         const std::string& peer_address) {
  std::lock_guard<std::mutex> lock(peers_mutex_);
  auto it = peers_.find(node_id);
  if (it != peers_.end()) return *it->second;

  auto conn = std::make_unique<PeerConnection>();
  conn->node_id = node_id;
  conn->peer_address = peer_address;
  // The peer's engine desc and buffer descriptors are hydrated lazily in
  // EnsurePeerServiceConnection, into the transfer engine rather than here.
  auto& ref = *conn;
  peers_[node_id] = std::move(conn);
  return ref;
}

// ---------------------------------------------------------------------------
//  Peer connection setup
// ---------------------------------------------------------------------------

bool PoolClient::EnsurePeerServiceConnection(PeerConnection& peer) {
  std::lock_guard<std::mutex> lock(peer.conn_mutex);
  if (peer.peer_address.empty()) {
    return false;
  }

  // GetPeerInfo returns two different kinds of fact and they now go to two
  // different owners: the stub is a control-plane connection kept here, while
  // the peer's engine desc and buffer descriptors are transfer-layer facts and
  // go straight into the engine's remote cache.
  auto hydrate_from_peer = [&](::umbp::UMBPPeer::Stub* stub) -> bool {
    ::umbp::GetPeerInfoRequest req;
    ::umbp::GetPeerInfoResponse resp;
    grpc::ClientContext ctx;
    auto status = stub->GetPeerInfo(&ctx, req, &resp);
    if (!status.ok()) {
      MORI_UMBP_ERROR("[PoolClient] GetPeerInfo failed for '{}': {}", peer.peer_address,
                      status.error_message());
      return false;
    }
    peer.ranges_share_desc = resp.ranges_share_desc();

    if (peer_directory_ != nullptr) {
      if (!peer_directory_->EnsureRemoteEngine(peer.node_id, resp.engine_desc())) return false;

      // Every backend's buffers arrive in one list, each entry naming the
      // backend its buffer_index belongs to.  Before backend_id, this list held
      // one medium's buffers and the rest were unreachable — yet HasRemoteBuffers
      // still went true, so the next resolve asked the peer to omit descriptors
      // and the missing media's pages were read against the published one's
      // memory.
      std::vector<BufferMemoryDescBytes> descs;
      descs.reserve(resp.buffer_descs_size());
      for (const auto& d : resp.buffer_descs()) {
        if (d.desc().empty()) continue;
        BufferMemoryDescBytes b;
        b.buffer_index = d.buffer_index();
        b.backend_id = d.backend_id();
        b.desc_bytes.assign(d.desc().begin(), d.desc().end());
        descs.push_back(std::move(b));
      }
      peer_directory_->CacheRemoteBuffers(peer.node_id, descs);
    }
    return true;
  };

  const bool engine_known =
      peer_directory_ == nullptr || peer_directory_->HasRemoteEngine(peer.node_id);

  if (peer.peer_stub) {
    if (!engine_known) {
      auto* stub = static_cast<::umbp::UMBPPeer::Stub*>(peer.peer_stub.get());
      if (!hydrate_from_peer(stub)) {
        peer.peer_stub.reset();
        if (peer_directory_ != nullptr) peer_directory_->ForgetRemote(peer.node_id);
        return false;
      }
    }
    return true;
  }

  auto channel = grpc::CreateCustomChannel(peer.peer_address, grpc::InsecureChannelCredentials(),
                                           GrpcChannelArgs());
  auto stub = ::umbp::UMBPPeer::NewStub(channel);
  if (!hydrate_from_peer(stub.get())) {
    return false;
  }

  peer.peer_stub = std::unique_ptr<void, void (*)(void*)>(
      stub.release(), +[](void* p) { delete static_cast<::umbp::UMBPPeer::Stub*>(p); });
  return true;
}

void PoolClient::PublishComponentMetrics() {
  if (metric_sink_ == nullptr) return;

  MetricPublisher::Sink sink{
      [this](const char* name, const char* help, const MetricLabels& labels, double delta) {
        CountMetric(name, help, labels, delta);
      },
      [this](const char* name, const char* help, const MetricLabels& labels, double value) {
        metric_sink_->SetGauge(name, help, labels, value);
      }};

  metric_publisher_.Publish("lookup", {}, detail::SampleLookupMetrics(lookup_stats_), sink);

  // Storage backends.  tier= and backend= come from the component's own
  // identity, so this loop never names a medium and a fourth one needs no edit
  // here.  Both halves of a backend's metrics — the generic series
  // InstrumentedBackend measured and whatever the medium publishes about its
  // own internals — arrive through the one SampleMetrics() call.
  for (MediumBackend* backend : registry_.All()) {
    if (backend == nullptr) continue;
    const auto* entry = registry_.GetEntry(backend);
    const std::string backend_name = entry == nullptr ? std::string(backend->Name()) : entry->name;
    const MetricLabels labels = {{"tier", TierTypeName(backend->Tier())},
                                 {"backend", backend_name}};
    metric_publisher_.Publish(std::string("backend:") + backend_name, labels, *backend, sink);
  }

  // The transfer layer.  Its samples already carry engine=, stamped by the
  // composite that dispatched them, so there is nothing to add at this level.
  if (transfer_engine_ != nullptr) {
    metric_publisher_.Publish("transfer", {}, *transfer_engine_, sink);
  }

  // Logical-tier labels attribute reads independently of the physical backend.
  if (default_pool_ != nullptr) {
    std::vector<MetricSample> samples;
    const auto sample = [&samples](const char* name, const char* help, MetricLabels labels,
                                   uint64_t value) {
      samples.push_back(MetricSample{name, help, std::move(labels), value});
    };

    const TierTransitionMetrics tiers = default_pool_->TransitionMetrics();
    sample(MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS, MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS_HELP,
           {{"outcome", "attempted"}}, tiers.attempted);
    sample(MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS, MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS_HELP,
           {{"outcome", "succeeded"}}, tiers.succeeded);
    sample(MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS, MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS_HELP,
           {{"outcome", "failed"}}, tiers.failed);
    sample(MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS, MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS_HELP,
           {{"outcome", "dropped"}}, tiers.dropped);
    sample(MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS, MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS_HELP,
           {{"outcome", "retried"}}, tiers.retried);
    sample(MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS, MORI_UMBP_METRIC_CLIENT_TIER_TRANSITIONS_HELP,
           {{"outcome", "promote_failed"}}, tiers.promote_failed);
    sample(MORI_UMBP_METRIC_CLIENT_TIER_OFFLOADED_BYTES,
           MORI_UMBP_METRIC_CLIENT_TIER_OFFLOADED_BYTES_HELP, {}, tiers.offloaded_bytes);
    sample(MORI_UMBP_METRIC_CLIENT_TIER_PROMOTED_BYTES,
           MORI_UMBP_METRIC_CLIENT_TIER_PROMOTED_BYTES_HELP, {}, tiers.promoted_bytes);
    // Zero-seeded so rate() sees a medium's first move.
    std::map<std::string, uint64_t> move_reads = tiers.read_bytes;
    std::map<std::string, uint64_t> move_writes = tiers.write_bytes;
    for (MediumBackend* backend : registry_.All()) {
      if (backend == nullptr) continue;
      move_reads.emplace(TierTypeName(backend->Tier()), 0);
      move_writes.emplace(TierTypeName(backend->Tier()), 0);
    }
    for (const auto& [medium, bytes] : move_reads) {
      sample(MORI_UMBP_METRIC_CLIENT_TIER_MOVE_READ_BYTES,
             MORI_UMBP_METRIC_CLIENT_TIER_MOVE_READ_BYTES_HELP, {{"medium", medium}}, bytes);
    }
    for (const auto& [medium, bytes] : move_writes) {
      sample(MORI_UMBP_METRIC_CLIENT_TIER_MOVE_WRITE_BYTES,
             MORI_UMBP_METRIC_CLIENT_TIER_MOVE_WRITE_BYTES_HELP, {{"medium", medium}}, bytes);
    }

    for (const auto& [tier, hits] : default_pool_->TierReadHits()) {
      sample(MORI_UMBP_METRIC_CLIENT_TIER_READ_HITS, MORI_UMBP_METRIC_CLIENT_TIER_READ_HITS_HELP,
             {{"tier", tier}}, hits);
    }

    const LocalEvictionMetrics local = default_pool_->LocalEvictionStats();
    sample(MORI_UMBP_METRIC_CLIENT_LOCAL_EVICT, MORI_UMBP_METRIC_CLIENT_LOCAL_EVICT_HELP,
           {{"event", "round"}}, local.rounds);
    sample(MORI_UMBP_METRIC_CLIENT_LOCAL_EVICT, MORI_UMBP_METRIC_CLIENT_LOCAL_EVICT_HELP,
           {{"event", "key"}}, local.keys);
    sample(MORI_UMBP_METRIC_CLIENT_LOCAL_EVICT, MORI_UMBP_METRIC_CLIENT_LOCAL_EVICT_HELP,
           {{"event", "no_candidate"}}, local.no_candidate);
    sample(MORI_UMBP_METRIC_CLIENT_LOCAL_EVICT, MORI_UMBP_METRIC_CLIENT_LOCAL_EVICT_HELP,
           {{"event", "stalled"}}, local.stalled);
    sample(MORI_UMBP_METRIC_CLIENT_LOCAL_EVICT, MORI_UMBP_METRIC_CLIENT_LOCAL_EVICT_HELP,
           {{"event", "master_key"}}, local.master_keys);
    metric_publisher_.Publish("pool", {}, samples, sink);
  }

  if (!master_client_) PublishNodeStateGauges();
}

void PoolClient::PublishNodeStateGauges() {
  // Same derivation MasterClient::SnapshotAndCacheTierCapacities feeds the
  // master: every backend of a tier summed into one capacity.
  std::map<TierType, TierCapacity> caps;
  std::map<TierType, uint64_t> live_keys;
  for (MediumBackend* backend : registry_.All()) {
    if (backend == nullptr) continue;
    const TierCapacity c = backend->Capacity();
    TierCapacity& agg = caps[backend->Tier()];
    agg.total_bytes += c.total_bytes;
    agg.available_bytes += c.available_bytes;
    live_keys[backend->Tier()] += backend->OwnedKeyCount();
  }

  // A masterless node is the only client it can see.
  metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_COUNT, MORI_UMBP_METRIC_CLIENT_COUNT_HELP, {},
                         1.0);

  uint64_t total_keys = 0;
  for (const auto& [tier, cap] : caps) {
    const MetricSink::Labels labels = {{"tier", TierTypeName(tier)}};
    const uint64_t used =
        cap.total_bytes >= cap.available_bytes ? cap.total_bytes - cap.available_bytes : 0;
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_CAPACITY_TOTAL,
                           MORI_UMBP_METRIC_CLIENT_CAPACITY_TOTAL_HELP, labels,
                           static_cast<double>(cap.total_bytes));
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_CAPACITY_AVAIL,
                           MORI_UMBP_METRIC_CLIENT_CAPACITY_AVAIL_HELP, labels,
                           static_cast<double>(cap.available_bytes));
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_CAPACITY_USED,
                           MORI_UMBP_METRIC_CLIENT_CAPACITY_USED_HELP, labels,
                           static_cast<double>(used));
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_CAPACITY_UTILIZATION,
                           MORI_UMBP_METRIC_CLIENT_CAPACITY_UTILIZATION_HELP, labels,
                           cap.total_bytes > 0
                               ? static_cast<double>(used) / static_cast<double>(cap.total_bytes)
                               : 0.0);
    const uint64_t keys = live_keys[tier];
    total_keys += keys;
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_KV_LIVE_COUNT,
                           MORI_UMBP_METRIC_CLIENT_KV_LIVE_COUNT_HELP, labels,
                           static_cast<double>(keys));
  }
  metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_KV_LIVE_COUNT_TOTAL,
                         MORI_UMBP_METRIC_CLIENT_KV_LIVE_COUNT_TOTAL_HELP, {},
                         static_cast<double>(total_keys));

  if (default_pool_ == nullptr) return;
  metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_START_TIME,
                         MORI_UMBP_METRIC_CLIENT_START_TIME_HELP, {},
                         static_cast<double>(default_pool_->Rules().StartedUnixS()));
  metric_sink_->SetGauge(
      MORI_UMBP_METRIC_CLIENT_PUBLISH_TIME, MORI_UMBP_METRIC_CLIENT_PUBLISH_TIME_HELP, {},
      std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
  for (const auto& [name, logical] : default_pool_->LogicalTierCapacities()) {
    const auto& cap = logical.capacity;
    const MetricSink::Labels labels = {{"logical_tier", name},
                                       {"tier", TierTypeName(logical.representative_tier)}};
    const uint64_t used =
        cap.total_bytes >= cap.available_bytes ? cap.total_bytes - cap.available_bytes : 0;
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_TOTAL,
                           MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_TOTAL_HELP, labels,
                           static_cast<double>(cap.total_bytes));
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_AVAIL,
                           MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_AVAIL_HELP, labels,
                           static_cast<double>(cap.available_bytes));
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_USED,
                           MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_USED_HELP, labels,
                           static_cast<double>(used));
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_UTILIZATION,
                           MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_UTILIZATION_HELP, labels,
                           cap.total_bytes > 0
                               ? static_cast<double>(used) / static_cast<double>(cap.total_bytes)
                               : 0.0);
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_PUT_ELIGIBLE,
                           MORI_UMBP_METRIC_CLIENT_LOGICAL_PUT_ELIGIBLE_HELP, labels,
                           logical.put_eligible ? 1.0 : 0.0);
    metric_sink_->SetGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_PEAK_UTILIZATION,
                           MORI_UMBP_METRIC_CLIENT_LOGICAL_PEAK_UTILIZATION_HELP, labels,
                           logical.peak_member_utilization);
  }
}

void PoolClient::SeedEventCounters() {
  if (metric_sink_ == nullptr) return;
  // Seed every destination, including a newly created MasterClient on re-Init.
  // Keep cumulative lookup counters and their existing delta baselines together;
  // publishing their old values here would count the previous lifecycle twice.
  for (const auto& sample : detail::SampleLookupMetrics(lookup_stats_)) {
    CountMetric(sample.name, sample.help, sample.labels, 0.0);
  }
  for (const char* traffic : {"local", "remote"}) {
    const MetricSink::Labels labels = {{"traffic", traffic}};
    CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_PUT_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_OUTBOUND_PUT_BYTES_TOTAL_HELP, labels, 0.0);
    CountMetric(MORI_UMBP_METRIC_CLIENT_INBOUND_PUT_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_INBOUND_PUT_BYTES_TOTAL_HELP, labels, 0.0);
    CountMetric(MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_OUTBOUND_GET_BYTES_TOTAL_HELP, labels, 0.0);
    CountMetric(MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL,
                MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL_HELP, labels, 0.0);
  }
  CountMetric(MORI_UMBP_METRIC_RANGED_REMOTE_INSTALL_FAILURES_TOTAL,
              MORI_UMBP_METRIC_RANGED_REMOTE_INSTALL_FAILURES_TOTAL_HELP, {}, 0.0);
}

// ---------------------------------------------------------------------------
//  Masterless metrics tick
// ---------------------------------------------------------------------------

void PoolClient::StartLocalMetricsReporting() {
  if (local_metrics_running_.load()) return;
  local_metrics_interval_ms_ = static_cast<uint64_t>(
      GetEnvMilliseconds("UMBP_METRICS_REPORT_INTERVAL_MS", std::chrono::milliseconds(1000),
                         /*min_allowed=*/1)
          .count());
  local_metrics_running_ = true;
  try {
    local_metrics_thread_ = std::thread(&PoolClient::LocalMetricsLoop, this);
  } catch (const std::system_error& e) {
    local_metrics_running_ = false;
    MORI_UMBP_ERROR("[PoolClient] failed to start local metrics thread: {}", e.what());
    return;
  }
  MORI_UMBP_INFO("[PoolClient] local metrics reporting started (interval={}ms, no master)",
                 local_metrics_interval_ms_);
}

void PoolClient::StopLocalMetricsReporting() {
  if (!local_metrics_running_.load()) return;
  local_metrics_running_ = false;
  local_metrics_cv_.notify_one();
  if (local_metrics_thread_.joinable()) local_metrics_thread_.join();
  MORI_UMBP_INFO("[PoolClient] local metrics reporting stopped");
}

// ---------------------------------------------------------------------------
//  The periodic activity summary
// ---------------------------------------------------------------------------

ActivitySnapshot PoolClient::CollectActivitySnapshot() const {
  ActivitySnapshot snap;

  for (MediumBackend* backend : registry_.All()) {
    if (backend == nullptr) continue;
    TierActivity& tier = snap.tiers[TierTypeName(backend->Tier())];

    // Read the same cumulative samples the metrics tick reads, and pick out the
    // ops this summary speaks about.  Going through SampleMetrics() rather than
    // adding accessors keeps the rule the component layer is built on: a
    // backend is observed through one seam, and a new medium lands here with no
    // code of its own.  MetricPublisher is deliberately NOT involved -- it owns
    // the delta baselines for the Prometheus path, and sharing them would make
    // each consumer steal the other's window.
    for (const MetricSample& sample : backend->SampleMetrics()) {
      const auto label = [&sample](const char* key) -> std::string {
        for (const auto& kv : sample.labels) {
          if (kv.first == key) return kv.second;
        }
        return {};
      };

      if (std::strcmp(sample.name, MORI_UMBP_METRIC_BACKEND_OPS_TOTAL) == 0) {
        const std::string op = label("op");
        const std::string status = label("status");
        // Key counts are the successful ones: an allocate that found no space
        // is not an offloaded key, and counting it as one would make a tier
        // that is refusing everything look busy.
        if (op == "commit" && status == "ok") tier.offload_keys += sample.value;
        if (op == "resolve" && status == "ok") tier.load_keys += sample.value;
        if (op == "resolve" && status == "miss") tier.load_misses += sample.value;
        if (op == "evict" && status == "ok") tier.evict_keys += sample.value;
      } else if (std::strcmp(sample.name, MORI_UMBP_METRIC_BACKEND_BYTES_TOTAL) == 0) {
        const std::string op = label("op");
        if (op == "commit") tier.offload_bytes += sample.value;
        if (op == "resolve") tier.load_bytes += sample.value;
        if (op == "evict") tier.evict_bytes += sample.value;
      }
    }

    const TierCapacity capacity = backend->Capacity();
    tier.capacity_bytes += capacity.total_bytes;
    tier.used_bytes += capacity.total_bytes >= capacity.available_bytes
                           ? capacity.total_bytes - capacity.available_bytes
                           : 0;
    tier.resident_keys += backend->OwnedKeyCount();
  }

  if (default_pool_ != nullptr) snap.transitions = default_pool_->TransitionMetrics();

  snap.recache.admitted = recache_stats_.admitted.load(std::memory_order_relaxed);
  snap.recache.rejected = recache_stats_.rejected.load(std::memory_order_relaxed);
  snap.recache.queue_full = recache_stats_.queue_full.load(std::memory_order_relaxed);
  snap.recache.alloc_failed = recache_stats_.alloc_failed.load(std::memory_order_relaxed);
  snap.recache.installed = recache_stats_.installed.load(std::memory_order_relaxed);
  snap.recache.already_present = recache_stats_.already_present.load(std::memory_order_relaxed);
  snap.recache.install_failed = recache_stats_.install_failed.load(std::memory_order_relaxed);
  snap.recache.prefetched = recache_stats_.prefetched.load(std::memory_order_relaxed);
  snap.recache.fragmented = recache_stats_.fragmented.load(std::memory_order_relaxed);
  snap.single_flight = RemoteSingleFlightStats();
  snap.ranged = RangedReadStats();
  return snap;
}

void PoolClient::EmitActivitySummary(double window_seconds) {
  const auto lines = activity_summary_.Render(CollectActivitySnapshot(), window_seconds);
  for (const std::string& line : lines) MORI_UMBP_INFO("{}", line);
}

void PoolClient::StartActivitySummary() {
  if (summary_running_.load()) return;
  // 0 disables.  Unlike the metrics port, a value this cannot parse falls back
  // to the default rather than refusing to start: a wrong cadence announces
  // itself in the very next line the summary prints, where a silently disabled
  // metrics endpoint is discovered days later as a blank dashboard.
  summary_interval_ms_ = static_cast<uint64_t>(GetEnvMilliseconds("UMBP_SUMMARY_INTERVAL_MS",
                                                                  std::chrono::milliseconds(60000),
                                                                  /*min_allowed=*/0)
                                                   .count());
  if (summary_interval_ms_ == 0) {
    MORI_UMBP_INFO("[PoolClient] periodic activity summary disabled (UMBP_SUMMARY_INTERVAL_MS=0)");
    return;
  }
  summary_last_ = std::chrono::steady_clock::now();
  summary_running_ = true;
  try {
    summary_thread_ = std::thread(&PoolClient::ActivitySummaryLoop, this);
  } catch (const std::system_error& e) {
    summary_running_ = false;
    MORI_UMBP_ERROR("[PoolClient] failed to start activity summary thread: {}", e.what());
    return;
  }
  MORI_UMBP_INFO("[PoolClient] periodic activity summary every {}ms", summary_interval_ms_);
}

void PoolClient::StopActivitySummary() {
  if (!summary_running_.load()) return;
  summary_running_ = false;
  summary_cv_.notify_one();
  if (summary_thread_.joinable()) summary_thread_.join();
}

void PoolClient::ActivitySummaryLoop() {
  while (summary_running_.load()) {
    {
      std::unique_lock lock(summary_mu_);
      summary_cv_.wait_for(lock, std::chrono::milliseconds(summary_interval_ms_),
                           [this] { return !summary_running_.load(); });
    }
    if (!summary_running_.load()) break;
    const auto now = std::chrono::steady_clock::now();
    // The MEASURED window, not the configured one: a tick delayed behind a
    // stalled backend should read as a long window rather than as a rate
    // computed against a cadence that did not happen.
    const double elapsed =
        std::chrono::duration_cast<std::chrono::duration<double>>(now - summary_last_).count();
    summary_last_ = now;
    EmitActivitySummary(elapsed);
  }
  // A final line before the backends are torn down, for the same reason the
  // metrics tick has one: a run shorter than one window would otherwise report
  // nothing at all, and that run is usually the unit test someone is trying to
  // understand.
  const auto now = std::chrono::steady_clock::now();
  EmitActivitySummary(
      std::chrono::duration_cast<std::chrono::duration<double>>(now - summary_last_).count());
}

void PoolClient::LocalMetricsLoop() {
  while (local_metrics_running_.load()) {
    {
      std::unique_lock lock(local_metrics_mu_);
      local_metrics_cv_.wait_for(lock, std::chrono::milliseconds(local_metrics_interval_ms_),
                                 [this] { return !local_metrics_running_.load(); });
    }
    if (!local_metrics_running_.load()) break;
    PublishComponentMetrics();
  }
  // Final tick, mirroring MasterClient::MetricsLoop: without it the last
  // sub-interval of every component's deltas would be lost at shutdown, and a
  // short-lived server (a unit test, a one-shot benchmark) could publish
  // nothing at all.  Shutdown() calls this before tearing the components down,
  // so they are still alive here.
  PublishComponentMetrics();
}

}  // namespace mori::umbp
