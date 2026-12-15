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
class PoolRulesFollower;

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

  // Register with master.  In the master-as-advisor design only
  // membership + capacity-snapshot metadata is shipped — DRAM/HBM
  // descriptors are peer-internal now.  `tier_capacities` is the single
  // source of per-tier capacity, including SSD (TierType::SSD).
  grpc::Status RegisterSelf(
      const std::map<TierType, TierCapacity>& tier_capacities, const std::string& peer_address = "",
      const std::vector<uint8_t>& engine_desc_bytes = {},
      const std::map<std::string, LogicalTierCapacity>& logical_tier_capacities = {});
  grpc::Status UnregisterSelf();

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

  // Read-only batched existence probe.  out[i] mirrors keys[i].  No
  // access-count / lease side effects on master, no per-node RouteGet
  // counters — use this instead of BatchRouteGet when the caller only
  // wants to know "is the key resident?" and is not about to RDMA-read.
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
  // Bind every storage medium live on this peer.  The heartbeat drains each
  // backend's outbox and concatenates them into ONE bundle under a single
  // monotonic seq, and derives tier_capacities / tier_kv_counts by aggregating
  // over the same set — so a backend added to the registry participates with
  // no change here (backend-agnostic refactor Phase 3).  Also installs the
  // auto-flush hook on each backend.  Pass nullptr to unbind.  Must be set
  // before StartHeartbeat() — the heartbeat thread reads the registry once per
  // tick.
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

  // --- Pool rules in a cluster (pool_rules_exchange.h) ---
  // This node's end of the exchange.  Bound before RegisterSelf(): its report
  // goes with the registration, with every heartbeat and with the two calls
  // below, and the master's answer is applied each time.  nullptr unbinds.
  void SetPoolRulesFollower(PoolRulesFollower* follower) { pool_rules_ = follower; }
  // Replace `pool`'s table for every node of the cluster.  OK with *error
  // empty: the master took it and this node runs it already.  OK with *error
  // set: the master refused the table.  UNIMPLEMENTED: a master without pool
  // rules.
  grpc::Status SetPoolRules(const std::string& pool, const std::string& table_json,
                            std::string* error);
  // The cluster's state document, with this node's counts as of the call.
  grpc::Status GetPoolRulesState(std::string* json);

  void StartHeartbeat();
  void StopHeartbeat();
  // Wake the heartbeat thread immediately to drain pending KV events.
  void FlushHeartbeat();

  // Synchronously clear this node's UMBP-owned and external HiCache
  // placement from master. When a registry is bound, caller MUST have already
  // invoked ClearLocal() on every backend (PoolClient::Clear() handles this);
  // SSD-only peers skip that step. Returns true only after both the full-sync
  // heartbeat and the external KV revoke RPC are acknowledged by master; on any
  // failure returns false and leaves each backend's clear-full-sync gate closed
  // for the caller to retry.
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
  std::atomic<bool> registered_{false};
  uint64_t heartbeat_interval_ms_ = 5000;

  std::mutex hb_cv_mutex_;
  std::condition_variable hb_cv_;

  // Cached tier capacities — heartbeat reports the live per-backend snapshot
  // when a registry is bound, else falls back to whatever was last set here.
  std::mutex caps_mutex_;
  std::map<TierType, TierCapacity> current_capacities_;

  // Every storage medium on this peer: the heartbeat's event sources AND the
  // source of tier_capacities / tier_kv_counts / the distributed-clear write
  // gate.  Non-owning; lifetime is managed by PoolClient.  Bound before
  // StartHeartbeat(); read-only afterwards (no lock needed).
  BackendRegistry* registry_ = nullptr;
  PeerPool* peer_pool_ = nullptr;
  // Non-owning, PoolClient's; bound before RegisterSelf() and unbound after
  // the heartbeat stopped.
  PoolRulesFollower* pool_rules_ = nullptr;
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

  // Serializes the actual Heartbeat RPC: at most one full-sync or
  // delta heartbeat is on the wire at a time. ClearFullSync() takes
  // it too so it cannot race with the heartbeat thread.
  std::mutex hb_send_mutex_;

  // Protects fields shared between the heartbeat thread, RegisterSelf,
  // and ClearFullSync: outbox_, next_bundle_seq_, hb_last_acked_seq_,
  // full_sync_pending_.
  std::mutex hb_state_mutex_;
  std::deque<EventBundle> outbox_;
  uint64_t next_bundle_seq_ = 1;
  uint64_t hb_last_acked_seq_ = 0;
  // Force the next tick to send a full-sync (reseed master's view).
  bool full_sync_pending_ = false;

  void HeartbeatLoop();
  bool SendHeartbeatOnce();
  // The "*Locked" suffix means: caller must hold hb_send_mutex_.
  bool SendFullSyncHeartbeatLocked(const std::map<TierType, TierCapacity>& caps,
                                   const std::map<TierType, uint64_t>& kv_counts);
  bool SendDeltaHeartbeatLocked(const std::map<TierType, TierCapacity>& caps,
                                const std::map<TierType, uint64_t>& kv_counts);
  grpc::Status SendHeartbeatRpcLocked(::umbp::HeartbeatRequest& req,
                                      ::umbp::HeartbeatResponse* resp);

  // Snapshot the freshest tier capacities and refresh the
  // current_capacities_ fallback cache. When a registry is bound, returns each
  // backend's live (bitmap-derived) capacity merged with cached entries for
  // tiers no backend manages (e.g. SSD). When it is null, returns the cached
  // snapshot unchanged. Acquires caps_mutex_ internally.
  std::map<TierType, TierCapacity> SnapshotAndCacheTierCapacities();

  // Owned-key count per tier, aggregated over every registered backend.
  std::map<TierType, uint64_t> OwnedKeyCountsByTier() const;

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
