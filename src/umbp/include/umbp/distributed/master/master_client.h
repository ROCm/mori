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

#include <grpcpp/channel.h>
#include <grpcpp/support/status.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "umbp/distributed/config.h"
#include "umbp/distributed/master/external_kv_reports.h"
#include "umbp/distributed/metrics/metric_sink.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/routing/route_put_strategy.h"
#include "umbp/distributed/types.h"

// Forward-declared to keep umbp.pb.h out of the public header.
namespace umbp {
class HeartbeatRequest;
class HeartbeatResponse;
}  // namespace umbp

namespace mori::umbp {

class PeerPool;
class ScopedRpcTimer;

inline constexpr std::size_t kMasterClientMaxPendingHistograms = 15000;

// Result of RouteGet — pure routing advisory.  The reader follows up
// with peer.ResolveKey to fetch pages/descs/page_size.  `size` is
// carried so the reader can preflight its destination buffer without
// a separate round trip.
struct RouteGetResult {
  std::string node_id;
  TierType tier = TierType::UNKNOWN;
  uint64_t size = 0;
  std::string peer_address;
  std::string logical_tier;
};

// Implements MetricSink: when a node has a master, that is where its metrics
// go.  A masterless node is given a PrometheusMetricSink instead, and neither
// PoolClient nor any component publishing through it knows which one it has.
class MasterClient : public MetricSink {
 public:
  using Labels = MetricSink::Labels;

  explicit MasterClient(const UMBPMasterClientConfig& config);
  ~MasterClient() override;

  MasterClient(const MasterClient&) = delete;
  MasterClient& operator=(const MasterClient&) = delete;

  // --- Client lifecycle ---

  grpc::Status RegisterSelf(
      const std::map<TierType, TierCapacity>& tier_capacities, const std::string& peer_address = "",
      const std::vector<uint8_t>& engine_desc_bytes = {},
      const std::map<std::string, LogicalTierCapacity>& logical_tier_capacities = {});
  grpc::Status UnregisterSelf();
  // After a RegisterSelf that found no master: the heartbeat thread registers
  // once one answers, and tells it every key this node has stored by then.
  void RegisterWhenReachable();
  // How long a call waits for a master that does not answer: one whose answer an engine
  // needs, and one that only tells the master something.  Later ones fail at once (Call).
  static int MasterRpcTimeoutMs();
  static int RpcShutdownTimeoutMs();
  // Whether a call failed because the master is down, cut off or stuck, rather
  // than because of what it answered.
  static bool NoAnswer(const grpc::Status& status) {
    return status.error_code() == grpc::StatusCode::UNAVAILABLE ||
           status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED;
  }

  // --- Router ---

  // Pick a target node for a Put.  `exclude_nodes` lets the writer
  // steer master past nodes that already returned ENOSPC at peer
  // level.
  grpc::Status RoutePut(const std::string& key, uint64_t block_size,
                        const std::unordered_set<std::string>& exclude_nodes,
                        std::optional<RoutePutResult>* out_result);

  // Pick a replica for a Get.  Same exclude semantics as RoutePut,
  // used to retry past peers that report `found=false` on Resolve.
  grpc::Status RouteGet(const std::string& key,
                        const std::unordered_set<std::string>& exclude_nodes,
                        std::optional<RouteGetResult>* out_result);

  // --- Batch RPCs ---
  grpc::Status BatchRoutePut(const std::vector<std::string>& keys,
                             const std::vector<uint64_t>& block_sizes,
                             const std::unordered_set<std::string>& exclude_nodes,
                             std::vector<std::optional<RoutePutResult>>* out);
  grpc::Status BatchRouteGet(const std::vector<std::string>& keys,
                             const std::unordered_set<std::string>& exclude_nodes,
                             std::vector<std::optional<RouteGetResult>>* out);

  // out[i] reports whether keys[i] is resident. This probe leaves leases,
  // eviction order and per-node RouteGet counters unchanged.
  grpc::Status BatchLookup(const std::vector<std::string>& keys, std::vector<bool>* out);

  // --- Peer-driven eviction ---
  // Ask the master to stop EvictKey rounds for this node; set before
  // RegisterSelf.  In effect only once the master confirms support.
  void RequestPeerDrivenEviction(bool enabled) { peer_driven_requested_ = enabled; }
  bool PeerDrivenEviction() const {
    return peer_driven_requested_ && supports_peer_driven_eviction_.load();
  }
  // This node's keys on `tier`, coldest first by the master's recency, until
  // their sizes cover `bytes`.  nullopt when the RPC fails.
  std::optional<std::vector<EvictionOffer>> GetEvictionCandidates(TierType tier,
                                                                  const std::string& logical_tier,
                                                                  uint64_t bytes,
                                                                  uint32_t max_keys);
  // Keys read locally, shipped (deduped, best effort) on the next heartbeat:
  // the master's recency otherwise sees only RouteGet.  For a node whose
  // eviction follows that recency; a no-op until enabled and supported.
  void EnableLocalReadReports(bool enabled) { local_read_reports_requested_ = enabled; }
  bool ReportsLocalReads() const {
    return local_read_reports_requested_ && supports_peer_driven_eviction_.load();
  }
  void NoteLocalReads(const std::vector<std::string>& keys);

  // --- Heartbeat (event-driven) ---
  // Bind the registry before StartHeartbeat to hook auto-flush and share one event sequence across
  // backends, or pass nullptr to unbind.
  void SetBackendRegistry(BackendRegistry* registry);
  void SetPeerPool(PeerPool* pool) { peer_pool_ = pool; }

  // A tiered policy makes every same-tier instance reachable through one
  // tier route, so capacity heartbeats may aggregate them. Must be configured
  // before StartHeartbeat().
  void SetAggregateBackendCapacities(bool enabled) {
    aggregate_backend_capacities_requested_ = enabled;
    aggregate_backend_capacities_ = enabled && supports_max_allocatable_capacity_;
  }
  bool SupportsMaxAllocatableCapacity() const { return supports_max_allocatable_capacity_; }

  void StartHeartbeat();
  void StopHeartbeat();
  // Wake the heartbeat thread immediately to drain pending KV events.
  void FlushHeartbeat();

  // Call ClearLocal on every bound backend first, including SSD. False when the master did not
  // confirm the empty full sync or the external KV revocation; the heartbeat then goes on telling
  // it. Writes are enabled again either way.
  bool ClearFullSync();

  // --- Client-side metrics ---
  void AddCounter(std::string name, std::string help, Labels labels, double delta) override;
  void SetGauge(std::string name, std::string help, Labels labels, double value) override;
  void Observe(std::string name, std::string help, Labels labels, const std::vector<double>& bounds,
               double value) override;

  // Register a callback run once per metrics flush tick in the existing metrics
  // thread (no new thread) so a component can publish counters/gauges from its
  // own atomics, keeping AddCounter off hot paths.  MUST be called before
  // RegisterSelf() (the list is read lock-free afterwards; late calls are
  // rejected).  Caller keeps the provider's data alive until StopMetricsReporting().
  void AddMetricsProvider(std::function<void()> provider);

  // Stop and join the metrics thread.  Idempotent.  PoolClient::Shutdown calls
  // it before tearing down the components its provider reads.
  void StopMetricsReporting();

  bool IsRegistered() const { return registered_; }

  // --- External KV block events ---
  // This node's own are remembered, and told again to a master that lacks them.
  grpc::Status ReportExternalKvBlocks(const std::string& node_id,
                                      const std::vector<std::string>& hashes, TierType tier);
  grpc::Status RevokeExternalKvBlocks(const std::string& node_id,
                                      const std::vector<std::string>& hashes, TierType tier);
  grpc::Status RevokeAllExternalKvBlocksAtTier(const std::string& node_id, TierType tier);
  grpc::Status RevokeAllExternalKvBlocksForNode(const std::string& node_id);

  struct ExternalKvNodeMatch {
    std::string node_id;
    std::string peer_address;
    // Matched hashes grouped by every tier they currently live on for this
    // node.  A single hash MAY appear in multiple tier buckets when the
    // node holds physical copies on more than one tier (e.g. write_through
    // created a CPU mirror while the GPU copy is still alive).  std::map
    // keys iterate in sorted TierType order, so the first non-empty bucket
    // is the fastest tier currently available on this node.
    std::map<TierType, std::vector<std::string>> hashes_by_tier;

    // Number of *distinct* matched hashes (size of the union across tiers).
    // A hash present on HBM+DRAM still counts once.
    size_t MatchedHashCount() const { return CountDistinctHashes(hashes_by_tier); }
  };
  using ExternalKvHitCountEntry = mori::umbp::ExternalKvHitCountEntry;
  grpc::Status MatchExternalKv(const std::vector<std::string>& hashes,
                               std::vector<ExternalKvNodeMatch>* out_matches,
                               bool count_as_hit = false);
  grpc::Status GetExternalKvHitCounts(const std::vector<std::string>& hashes,
                                      std::vector<ExternalKvHitCountEntry>* out_entries);

 private:
  UMBPMasterClientConfig config_;

  std::shared_ptr<grpc::Channel> channel_;
  std::unique_ptr<void, void (*)(void*)> stub_;

  std::thread heartbeat_thread_;
  std::atomic<bool> heartbeat_running_{false};
  std::atomic<bool> flush_requested_{false};
  // Is to be registered: also while no master has answered yet (RegisterWhenReachable).
  std::atomic<bool> registered_{false};
  uint64_t heartbeat_interval_ms_ = 5000;

  std::mutex hb_cv_mutex_;
  std::condition_variable hb_cv_;

  // Cached tier capacities — heartbeat reports the live per-backend snapshot
  // when a registry is bound, else falls back to whatever was last set here.
  // Under hb_send_mutex_.
  std::map<TierType, TierCapacity> current_capacities_;

  // Every storage medium on this peer: the heartbeat's event sources AND the
  // source of tier_capacities / tier_kv_counts / the distributed-clear write
  // gate.  Non-owning; lifetime is managed by PoolClient.  Bound before
  // StartHeartbeat(); read-only afterwards (no lock needed).
  BackendRegistry* registry_ = nullptr;
  PeerPool* peer_pool_ = nullptr;
  bool aggregate_backend_capacities_requested_ = false;
  bool aggregate_backend_capacities_ = false;
  bool supports_max_allocatable_capacity_ = false;
  bool supports_logical_tiers_ = false;
  bool peer_driven_requested_ = false;
  // Rewritten on re-registration (heartbeat thread), read by eviction.
  std::atomic<bool> supports_peer_driven_eviction_{false};
  std::atomic<bool> local_read_reports_requested_{false};
  std::mutex local_reads_mutex_;
  std::unordered_set<std::string> local_reads_;
  // Initial conservative registration payload, retained so an UNKNOWN response
  // can rebuild the full peer record after Master state loss.
  std::map<TierType, TierCapacity> registration_capacities_;
  std::string registered_peer_address_;
  std::vector<uint8_t> registered_engine_desc_bytes_;

  // Serializes registrations and heartbeats: at most one of them is on the
  // wire at a time. RegisterSelf() and ClearFullSync() take it too so they
  // cannot race with the heartbeat thread.
  std::mutex hb_send_mutex_;

  // All under hb_send_mutex_.  The next heartbeat first registers this node and
  // reports all its keys: the master has no record of it, or it chose to start
  // over.
  bool reregister_ = false;
  // The master knows this node, which chose to report everything from the start.
  bool start_over_ = false;
  // The last registration was not answered: the master may have taken it.
  bool register_unanswered_ = false;
  // The last heartbeat failed, so the next one asks before it sends (see
  // SendHeartbeatOnce).
  bool heartbeat_failed_ = false;

  std::deque<EventBundle> outbox_;
  uint64_t next_bundle_seq_ = 1;
  uint64_t hb_last_acked_seq_ = 0;
  uint64_t hb_last_sent_seq_ = 0;
  // Force the next tick to send a full-sync (reseed master's view).
  bool full_sync_pending_ = false;

  // Set while the master does not answer.  Calls made for the application then
  // fail at once: each would otherwise cost its caller, an engine's scheduler for
  // one, a whole deadline.  The heartbeat thread keeps asking and clears it.
  std::atomic<bool> master_silent_{false};
  void SetMasterSilent(const grpc::Status& status);
  // Such a call: grpc::Status rpc(grpc::ClientContext*).  One that is not made
  // leaves no trace in `timer`.
  template <typename Rpc>
  grpc::Status Call(ScopedRpcTimer& timer, int timeout_ms, Rpc&& rpc);

  void HeartbeatLoop();
  // Brings the master up to date with this node, registering it again first
  // when the master has no record of it.
  grpc::Status SendHeartbeatOnce();
  grpc::Status SendExternalKv(const std::string& node_id, const ExternalKvReports::Change& change);
  grpc::Status ChangeExternalKv(const std::string& node_id,
                                const ExternalKvReports::Change& change);
  ExternalKvReports external_kv_;
  // The "*Locked" suffix means: caller must hold hb_send_mutex_.
  // Registers with the last RegisterSelf's identity and, on OK, adopts what the
  // master says it supports.
  grpc::Status RegisterLocked(
      const std::map<TierType, TierCapacity>& tier_capacities,
      const std::map<std::string, LogicalTierCapacity>& logical_tier_capacities);
  grpc::Status ReregisterLocked();
  grpc::Status SendFullSyncHeartbeatLocked();
  // Without bundles it is a keepalive.
  grpc::Status SendDeltaHeartbeatLocked(bool with_bundles);
  // Everything a heartbeat carries besides bundles.
  void FillHeartbeatLocked(bool is_full_sync, ::umbp::HeartbeatRequest* req);
  // Also takes in the ack, and sets reregister_ on an UNKNOWN answer.
  grpc::Status SendHeartbeatRpcLocked(::umbp::HeartbeatRequest& req,
                                      ::umbp::HeartbeatResponse* resp);
  // While the master is away: what waits for it never grows beyond a report of
  // everything this node holds.
  void LimitBacklogLocked();
  void QueueBundlesLocked(std::vector<KvEvent> events);

  // Use live backend capacities where available and retain cached values for missing tiers. Caller
  // must hold hb_send_mutex_.
  std::map<TierType, TierCapacity> SnapshotAndCacheTierCapacities();

  // Owned-key count per tier, aggregated over every registered backend.
  std::map<TierType, uint64_t> OwnedKeyCountsByTier() const;

  // What changed since the last call.
  std::vector<KvEvent> DrainEvents();
  // Every key this node owns, as ADDs; drops the changes not drained yet.
  std::vector<KvEvent> SnapshotOwnedKeys();

  // Every live backend, or empty when no registry is bound.
  std::vector<MediumBackend*> Backends() const;

  // --- Metrics buffering ---
  struct PendingSample {
    std::string name;
    std::string help;
    Labels labels;
    double value = 0.0;
  };
  // Per-series histogram state.  bucket_counts is CUMULATIVE
  // (bucket_counts[i] = #observations with value <= bounds[i]) so the master
  // can merge by per-bucket addition without any encoding conversion.
  // warned_mismatch dedups the "first-write-wins" WARN per series, so a
  // single misconfigured caller does not silence every other series' WARN.
  struct HistogramAccumulator {
    std::string name;
    std::string help;
    Labels labels;
    std::vector<double> bounds;
    std::vector<uint64_t> bucket_counts;
    uint64_t count = 0;
    double sum = 0.0;
    bool warned_mismatch = false;
  };

  std::mutex metrics_mutex_;
  std::unordered_map<std::string, PendingSample> pending_counters_;
  std::unordered_map<std::string, PendingSample> pending_gauges_;
  std::unordered_map<std::string, HistogramAccumulator> pending_histogram_aggregates_;
  std::atomic<uint64_t> metrics_dropped_count_{0};

  // Non-const so a friend test can shrink the cap to exercise the cold drop
  // path without env vars or config plumbing.  Production reads the constant
  // default; tests that want to verify the cap install a small override.
  std::size_t pending_histogram_series_cap_ = kMasterClientMaxPendingHistograms;

  uint64_t metrics_interval_ms_ = 1000;

  std::thread metrics_thread_;
  std::atomic<bool> metrics_running_{false};
  std::mutex metrics_cv_mutex_;
  std::condition_variable metrics_cv_;

  void StartMetricsReporting();
  void MetricsLoop();
  // Run providers, swap the pending buffers, and ship one ReportMetrics.  Called
  // every tick and once more after the loop exits (final shutdown flush).
  void FlushMetricsOnce();

  // Callbacks run at the top of every MetricsLoop tick (see AddMetricsProvider).
  // Written only before StartMetricsReporting(); read-only afterwards.
  std::vector<std::function<void()>> metrics_providers_;

  // --- ScopedRpcTimer integration ---
  // Called by ScopedRpcTimer at the end of every monitored MasterClient RPC.
  // Both methods short-circuit when metrics_running_ is false to avoid
  // unbounded buffer growth on never-registered (Python read-only) clients
  // and during destructor windows.
  friend class ScopedRpcTimer;
  void RecordRpcLatency(std::string_view method, bool ok, double seconds);
  void RecordRpcError(std::string_view method, std::string_view code);

  // Test-only access: lets the cap-exercise test in
  // tests/cpp/umbp/distributed/test_master_client_rpc_latency.cpp shrink
  // pending_histogram_series_cap_ and inspect pending_histogram_aggregates_
  // / metrics_dropped_count_.  Production code never touches these fields
  // through this friend.
  friend class MasterClientRpcLatencyTest;
};

}  // namespace mori::umbp
