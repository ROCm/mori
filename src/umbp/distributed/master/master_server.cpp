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
#include "umbp/distributed/master/master_server.h"

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mori/utils/mori_log.hpp"
#include "umbp.grpc.pb.h"
#include "umbp/common/env_time.h"
#include "umbp/common/grpc_limits.h"
#include "umbp/distributed/master/evict_strategy.h"
#include "umbp/distributed/master/in_memory_master_metadata_store.h"
#include "umbp/distributed/master/master_metadata_store.h"
#include "umbp/distributed/master/master_metrics.h"
#include "umbp/distributed/routing/router.h"
#include "umbp_peer.grpc.pb.h"

namespace mori::umbp {

namespace {

uint32_t HeartbeatIntervalDivisor() {
  static const uint32_t v = GetEnvUint32("UMBP_HEARTBEAT_INTERVAL_DIVISOR", 2, /*min_allowed=*/1);
  return v;
}

std::chrono::seconds GrpcShutdownDeadline() {
  static const auto v =
      GetEnvSeconds("UMBP_GRPC_SHUTDOWN_DEADLINE_SEC", std::chrono::seconds(3), /*min_allowed=*/1);
  return v;
}

std::chrono::seconds HitIndexTtl() {
  static const auto v =
      GetEnvSeconds("UMBP_HIT_INDEX_TTL_SEC", std::chrono::seconds(7200), /*min_allowed=*/1);
  return v;
}

std::chrono::seconds HitIndexGcInterval() {
  static const auto v =
      GetEnvSeconds("UMBP_HIT_INDEX_GC_INTERVAL_SEC", std::chrono::seconds(60), /*min_allowed=*/1);
  return v;
}

uint32_t HitQueryMaxBatch() {
  static const uint32_t v = GetEnvUint32("UMBP_HIT_QUERY_MAX_BATCH", 4096, /*min_allowed=*/1);
  return v;
}

KvEvent FromProtoEvent(const ::umbp::KvEvent& pe) {
  KvEvent ev;
  switch (pe.kind()) {
    case ::umbp::KvEvent::ADD:
      ev.kind = KvEvent::Kind::ADD;
      break;
    case ::umbp::KvEvent::REMOVE:
      ev.kind = KvEvent::Kind::REMOVE;
      break;
    default:
      ev.kind = KvEvent::Kind::ADD;
      break;
  }
  ev.key = pe.key();
  ev.tier = static_cast<TierType>(pe.tier());
  ev.size = pe.size();
  ev.logical_tier = pe.logical_tier();
  return ev;
}

std::map<std::string, LogicalTierCapacity> LogicalCapsFromProto(
    const ::google::protobuf::RepeatedPtrField<::umbp::LogicalTierCapacity>& source) {
  std::map<std::string, LogicalTierCapacity> out;
  for (const auto& value : source) {
    if (value.name().empty()) continue;
    LogicalTierCapacity cap;
    cap.representative_tier = static_cast<TierType>(value.representative_tier());
    cap.capacity.total_bytes = value.total_capacity_bytes();
    cap.capacity.available_bytes = value.available_capacity_bytes();
    cap.capacity.max_allocatable_bytes = value.max_allocatable_bytes();
    cap.capacity.object_limit_bytes = value.object_limit_bytes();
    cap.put_eligible = value.put_eligible();
    cap.peak_member_utilization = value.peak_member_utilization();
    cap.min_object_bytes = value.min_object_bytes();
    out[value.name()] = cap;
  }
  return out;
}

int EvictKeyDeadlineMs() {
  static const int v =
      static_cast<int>(GetEnvMilliseconds("UMBP_EVICTKEY_DEADLINE_MS",
                                          std::chrono::milliseconds(1000), /*min_allowed=*/1)
                           .count());
  return v;
}

// Master-owned outbound stub pool.  EvictionManager calls into this to
// ship EvictKey to peers; the pool keeps one stub per node_id and
// drops it when the peer's address changes or the RPC fails (so the
// next dispatch rebuilds against a fresh channel).
class MasterPeerStubPool : public EvictKeyDispatcher {
 public:
  void DispatchEvictKey(const std::string& node_id, const std::string& peer_address,
                        std::vector<EvictionVictim> victims) override {
    if (victims.empty() || peer_address.empty()) return;

    auto stub = GetOrCreateStub(node_id, peer_address);
    if (stub == nullptr) return;

    // keys and tiers are parallel, so a peer that predates `tiers` still reads
    // a complete key list.
    ::umbp::EvictKeyRequest req;
    req.mutable_keys()->Reserve(static_cast<int>(victims.size()));
    req.mutable_tiers()->Reserve(static_cast<int>(victims.size()));
    for (auto& victim : victims) {
      req.add_keys(std::move(victim.key));
      req.add_tiers(static_cast<::umbp::TierType>(victim.tier));
    }
    ::umbp::EvictKeyResponse resp;
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() +
                     std::chrono::milliseconds(EvictKeyDeadlineMs()));

    auto status = stub->EvictKey(&ctx, req, &resp);
    if (!status.ok()) {
      MORI_UMBP_WARN("[Master] EvictKey to {} failed: {} (will retry next round)", node_id,
                     status.error_message());
      // Drop the cached stub so the next dispatch picks up a fresh
      // channel (covers transient gRPC channel teardown / restart).
      DropStub(node_id);
      return;
    }
    MORI_UMBP_DEBUG("[Master] EvictKey to {}: {} entries acked", node_id, resp.evicted_size());
  }

  void DropStub(const std::string& node_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.erase(node_id);
  }

 private:
  struct Entry {
    std::string peer_address;
    std::shared_ptr<::umbp::UMBPPeer::Stub> stub;
  };

  std::shared_ptr<::umbp::UMBPPeer::Stub> GetOrCreateStub(const std::string& node_id,
                                                          const std::string& peer_address) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(node_id);
    if (it != entries_.end() && it->second.peer_address == peer_address) return it->second.stub;

    auto channel = grpc::CreateCustomChannel(peer_address, grpc::InsecureChannelCredentials(),
                                             GrpcChannelArgs());
    if (channel == nullptr) return nullptr;
    std::shared_ptr<::umbp::UMBPPeer::Stub> stub(::umbp::UMBPPeer::NewStub(channel).release());
    entries_[node_id] = Entry{peer_address, stub};
    return stub;
  }

  std::mutex mutex_;
  std::unordered_map<std::string, Entry> entries_;
};

}  // namespace

MasterServerConfig MasterServerConfig::FromEnvironment() {
  MasterServerConfig cfg;
  cfg.registry_config = ClientRegistryConfig::FromEnvironment();
  cfg.eviction_config = EvictionConfig::FromEnvironment();

  cfg.route_put_algo =
      GetEnvEnum("UMBP_ROUTE_PUT_SELECT_ALGO", "most_available", {"most_available", "random"});
  cfg.route_put_affinity =
      GetEnvEnum("UMBP_ROUTE_PUT_NODE_AFFINITY", "none", {"none", "same", "local"});

  using Algo = ConfigurableRoutePutStrategy::SelectAlgo;
  using Affinity = ConfigurableRoutePutStrategy::NodeAffinity;
  const Algo algo = cfg.route_put_algo == "random" ? Algo::kRandom : Algo::kMostAvailable;
  Affinity affinity = Affinity::kNone;
  if (cfg.route_put_affinity == "same") {
    affinity = Affinity::kSame;
  } else if (cfg.route_put_affinity == "local") {
    affinity = Affinity::kLocal;
  }
  cfg.put_strategy = std::make_unique<ConfigurableRoutePutStrategy>(algo, affinity);
  return cfg;
}

// Out-of-line special members (declared in config.h).  Defined here because
// this TU has the complete strategy types in scope.
MasterServerConfig::MasterServerConfig() = default;
MasterServerConfig::~MasterServerConfig() = default;
MasterServerConfig::MasterServerConfig(MasterServerConfig&&) noexcept = default;
MasterServerConfig& MasterServerConfig::operator=(MasterServerConfig&&) noexcept = default;

class MasterServer::UMBPMasterServiceImpl final : public ::umbp::UMBPMaster::Service {
 public:
  UMBPMasterServiceImpl(IMasterMetadataStore& store, Router& router, L1Directory& l1,
                        const ClientRegistryConfig& config, mori::metrics::MetricsServer* metrics)
      : store_(store), router_(router), l1_(l1), config_(config), metrics_(metrics) {}

  // -------- Client lifecycle --------

  grpc::Status RegisterClient(grpc::ServerContext* /*ctx*/,
                              const ::umbp::RegisterClientRequest* request,
                              ::umbp::RegisterClientResponse* response) override {
    std::map<TierType, TierCapacity> caps;
    for (const auto& tc : request->tier_capacities()) {
      TierCapacity c;
      c.total_bytes = tc.total_capacity_bytes();
      c.available_bytes = tc.available_capacity_bytes();
      c.max_allocatable_bytes = tc.max_allocatable_bytes();
      c.object_limit_bytes = tc.object_limit_bytes();
      caps[static_cast<TierType>(tc.tier())] = c;
    }

    const auto& engine_desc_str = request->engine_desc();

    ClientRegistration registration;
    registration.node_id = request->node_id();
    registration.node_address = request->node_address();
    registration.tier_capacities = caps;
    if (config_.advertise_logical_tiers) {
      registration.logical_tier_capacities =
          LogicalCapsFromProto(request->logical_tier_capacities());
    }
    registration.peer_address = request->peer_address();
    registration.engine_desc_bytes.assign(engine_desc_str.begin(), engine_desc_str.end());
    registration.tags.assign(request->tags().begin(), request->tags().end());

    // Use the reaper timeout so stale clients can register before the next sweep.
    const auto stale_after = config_.heartbeat_ttl * config_.max_missed_heartbeats;
    const bool registered =
        store_.RegisterClient(registration, std::chrono::system_clock::now(), stale_after);
    if (!registered) {
      return grpc::Status(grpc::StatusCode::ALREADY_EXISTS,
                          "node is already alive and cannot be re-registered");
    }

    NotePeerDriven(request->node_id(), request->peer_driven_eviction());
    // The store also takes a stale record the reaper has not expired yet, so
    // parts gathered from the node's previous process may still be here.
    ForgetFullSync(request->node_id());
    UpdateClientCountMetric();
    UpdateClientCapacityMetrics(request->node_id(), caps);
    UpdateClientLogicalTierMetrics(request->node_id(), registration.logical_tier_capacities);

    auto interval_ms =
        static_cast<uint64_t>(config_.heartbeat_ttl.count() * 1000) / HeartbeatIntervalDivisor();
    response->set_heartbeat_interval_ms(interval_ms);
    response->set_ack_seq(0);
    response->set_supports_max_allocatable_bytes(config_.advertise_max_allocatable_bytes);
    response->set_supports_logical_tiers(config_.advertise_logical_tiers);
    response->set_supports_peer_driven_eviction(config_.advertise_peer_driven_eviction);
    response->set_supports_full_sync_parts(config_.advertise_full_sync_parts);
    return grpc::Status::OK;
  }

  grpc::Status UnregisterClient(grpc::ServerContext* /*ctx*/,
                                const ::umbp::UnregisterClientRequest* request,
                                ::umbp::UnregisterClientResponse* /*response*/) override {
    store_.UnregisterClient(request->node_id());
    NotePeerDriven(request->node_id(), false);
    ForgetFullSync(request->node_id());
    UpdateClientCountMetric();
    return grpc::Status::OK;
  }

  // -------- Heartbeat (event-driven) --------

  grpc::Status Heartbeat(grpc::ServerContext* /*ctx*/, const ::umbp::HeartbeatRequest* request,
                         ::umbp::HeartbeatResponse* response) override {
    NotePeerDriven(request->node_id(), request->peer_driven_eviction());
    std::map<TierType, TierCapacity> caps;
    for (const auto& tc : request->tier_capacities()) {
      TierCapacity c;
      c.total_bytes = tc.total_capacity_bytes();
      c.available_bytes = tc.available_capacity_bytes();
      c.max_allocatable_bytes = tc.max_allocatable_bytes();
      c.object_limit_bytes = tc.object_limit_bytes();
      caps[static_cast<TierType>(tc.tier())] = c;
    }
    auto logical_caps = config_.advertise_logical_tiers
                            ? LogicalCapsFromProto(request->logical_tier_capacities())
                            : std::map<std::string, LogicalTierCapacity>{};

    std::vector<EventBundle> bundles;
    bundles.reserve(static_cast<size_t>(request->bundles_size()));
    for (const auto& pb : request->bundles()) {
      EventBundle bundle;
      bundle.seq = pb.seq();
      bundle.events.reserve(static_cast<size_t>(pb.events_size()));
      for (const auto& pe : pb.events()) {
        auto event = FromProtoEvent(pe);
        if (!config_.advertise_logical_tiers) event.logical_tier.clear();
        bundle.events.push_back(std::move(event));
      }
      bundles.push_back(std::move(bundle));
    }

    // §3e heartbeat adapter: the wire protocol ships EventBundle[] (each with
    // its own seq) but IMasterMetadataStore::ApplyHeartbeat takes one seq at a
    // time.  Translate here — the store sees one seq per call, which is exactly
    // what the seq-CAS (hazard #1) requires.
    const auto now = std::chrono::system_clock::now();
    uint64_t acked_seq = 0;
    bool request_full_sync = false;
    ClientStatus client_status = ClientStatus::ALIVE;

    if (request->is_full_sync()) {
      // Full sync replaces this node's locations wholesale and re-baselines
      // last_applied_seq to delta_seq_baseline.  Flatten every bundle's events
      // into one ApplyHeartbeat call (ReplaceNodeLocations keeps only ADDs).
      std::vector<KvEvent> events;
      for (const auto& bundle : bundles) {
        for (const auto& ev : bundle.events) events.push_back(ev);
      }
      const bool in_parts = config_.advertise_full_sync_parts && request->full_sync_epoch() != 0;
      // A sync in one message replaces whatever parts the node sent before.
      if (!in_parts) ForgetFullSync(request->node_id());
      auto result = in_parts
                        ? ApplyFullSyncPart(*request, now, caps, logical_caps, std::move(events),
                                            &request_full_sync)
                        : store_.ApplyHeartbeat(request->node_id(), request->delta_seq_baseline(),
                                                now, caps, events,
                                                /*is_full_sync=*/true, logical_caps);
      if (result.status == HeartbeatResult::UNKNOWN) {
        client_status = ClientStatus::UNKNOWN;
        ForgetFullSync(request->node_id());
      } else {
        acked_seq = result.acked_seq;
      }
    } else if (bundles.empty()) {
      // Keepalive heartbeat: no events, but liveness must still refresh so the
      // reaper doesn't expire an idle-but-alive node.  seq=0 deterministically
      // hits the SEQ_GAP branch, which bumps last_heartbeat + status←ALIVE
      // without advancing last_applied_seq; the gap is ignored (no full-sync
      // request) because there is nothing to recover.  An EXPIRED node gets
      // UNKNOWN instead and re-registers.
      auto result = store_.ApplyHeartbeat(request->node_id(), /*seq=*/0, now, caps,
                                          /*events=*/{}, /*is_full_sync=*/false, logical_caps);
      if (result.status == HeartbeatResult::UNKNOWN) {
        client_status = ClientStatus::UNKNOWN;
      } else {
        acked_seq = result.acked_seq;
      }
    } else {
      // Delta path: apply bundles in ascending-seq order.  A real forward gap
      // short-circuits the loop and requests a full sync, leaving earlier
      // bundles applied (Risk item 2 — application is per-bundle, not atomic
      // across the batch).
      for (const auto& bundle : bundles) {
        auto result = store_.ApplyHeartbeat(request->node_id(), bundle.seq, now, caps,
                                            bundle.events, /*is_full_sync=*/false, logical_caps);
        if (result.status == HeartbeatResult::UNKNOWN) {
          client_status = ClientStatus::UNKNOWN;
          break;
        }
        if (result.status == HeartbeatResult::SEQ_GAP) {
          acked_seq = result.acked_seq;
          request_full_sync = true;
          break;
        }
        acked_seq = result.acked_seq;
      }
    }

    // After the bundles, so a key added by this heartbeat is already there.
    if (client_status != ClientStatus::UNKNOWN && request->local_reads_size() > 0) {
      store_.RecordLocalReads({request->local_reads().begin(), request->local_reads().end()}, now);
    }

    response->set_status(static_cast<::umbp::ClientStatus>(client_status));
    response->set_acked_seq(acked_seq);
    response->set_request_full_sync(request_full_sync);

    UpdateClientCapacityMetrics(request->node_id(), caps);
    UpdateClientLogicalTierMetrics(request->node_id(), logical_caps);

    if (metrics_ != nullptr && request->tier_kv_counts_size() > 0) {
      mori::metrics::MetricsServer::Labels base = {{"node", request->node_id()}};
      for (const auto& tag : store_.GetClientTags(request->node_id())) {
        const auto sep = tag.find('=');
        if (sep != std::string::npos) {
          base.push_back({tag.substr(0, sep), tag.substr(sep + 1)});
        }
      }
      uint64_t total = 0;
      for (const auto& tkc : request->tier_kv_counts()) {
        total += tkc.count();
        auto labels = base;
        labels.push_back({"tier", TierTypeName(static_cast<TierType>(tkc.tier()))});
        metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_KV_LIVE_COUNT,
                           MORI_UMBP_METRIC_CLIENT_KV_LIVE_COUNT_HELP, labels,
                           static_cast<double>(tkc.count()));
      }
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_KV_LIVE_COUNT_TOTAL,
                         MORI_UMBP_METRIC_CLIENT_KV_LIVE_COUNT_TOTAL_HELP, base,
                         static_cast<double>(total));
    }

    if (request_full_sync && metrics_ != nullptr) {
      metrics_->addCounter(MORI_UMBP_METRIC_HEARTBEAT_SEQ_GAP_TOTAL,
                           MORI_UMBP_METRIC_HEARTBEAT_SEQ_GAP_TOTAL_HELP,
                           {{"node", request->node_id()}});
    }
    size_t event_count = 0;
    for (const auto& bundle : bundles) event_count += bundle.events.size();
    if (metrics_ != nullptr && event_count > 0) {
      metrics_->addCounter(MORI_UMBP_METRIC_HEARTBEAT_EVENTS_APPLIED_TOTAL,
                           MORI_UMBP_METRIC_HEARTBEAT_EVENTS_APPLIED_TOTAL_HELP,
                           {{"node", request->node_id()}}, static_cast<uint64_t>(event_count));
    }
    return grpc::Status::OK;
  }

  // Routing

  grpc::Status RoutePut(grpc::ServerContext* /*ctx*/, const ::umbp::RoutePutRequest* request,
                        ::umbp::RoutePutResponse* response) override {
    if (request->key().empty()) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "key cannot be empty");
    }
    std::unordered_set<std::string> excludes(request->exclude_nodes().begin(),
                                             request->exclude_nodes().end());
    auto result =
        router_.RoutePut(request->key(), request->node_id(), request->block_size(), excludes);
    if (!result.has_value()) {
      response->set_outcome(::umbp::ROUTE_PUT_OUTCOME_UNAVAILABLE);
      return grpc::Status::OK;
    }
    if (result->outcome == RoutePutOutcome::kAlreadyExists) {
      response->set_outcome(::umbp::ROUTE_PUT_OUTCOME_ALREADY_EXISTS);
      return grpc::Status::OK;
    }
    response->set_outcome(::umbp::ROUTE_PUT_OUTCOME_ROUTED);
    response->set_node_id(result->node_id);
    response->set_tier(static_cast<::umbp::TierType>(result->tier));
    response->set_peer_address(result->peer_address);
    response->set_logical_tier(result->logical_tier);

    if (metrics_) {
      metrics_->addCounter(MORI_UMBP_METRIC_CLIENT_ROUTE_PUT,
                           MORI_UMBP_METRIC_CLIENT_ROUTE_PUT_HELP, {{"node", result->node_id}});
    }
    return grpc::Status::OK;
  }

  grpc::Status RouteGet(grpc::ServerContext* /*ctx*/, const ::umbp::RouteGetRequest* request,
                        ::umbp::RouteGetResponse* response) override {
    if (request->key().empty()) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "key cannot be empty");
    }
    std::unordered_set<std::string> excludes(request->exclude_nodes().begin(),
                                             request->exclude_nodes().end());
    auto result = router_.RouteGet(request->key(), request->node_id(), excludes);
    if (!result.has_value()) {
      response->set_found(false);
      return grpc::Status::OK;
    }
    response->set_found(true);
    response->set_node_id(result->location.node_id);
    response->set_tier(static_cast<::umbp::TierType>(result->location.tier));
    response->set_size(result->location.size);
    response->set_peer_address(result->peer_address);
    response->set_logical_tier(result->location.logical_tier);

    if (metrics_) {
      metrics_->addCounter(MORI_UMBP_METRIC_CLIENT_ROUTE_GET,
                           MORI_UMBP_METRIC_CLIENT_ROUTE_GET_HELP,
                           {{"node", result->location.node_id}});
    }
    return grpc::Status::OK;
  }

  grpc::Status BatchRoutePut(grpc::ServerContext* /*ctx*/,
                             const ::umbp::BatchRoutePutRequest* request,
                             ::umbp::BatchRoutePutResponse* response) override {
    if (request->keys_size() != request->block_sizes_size()) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                          "keys and block_sizes must have the same length");
    }
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    std::vector<uint64_t> block_sizes(request->block_sizes().begin(), request->block_sizes().end());
    std::unordered_set<std::string> excludes(request->exclude_nodes().begin(),
                                             request->exclude_nodes().end());

    auto results = router_.BatchRoutePut(keys, request->node_id(), block_sizes, excludes);
    for (auto& opt : results) {
      auto* entry = response->add_entries();
      if (!opt.has_value()) continue;  // default UNAVAILABLE
      if (opt->outcome == RoutePutOutcome::kAlreadyExists) {
        entry->set_outcome(::umbp::ROUTE_PUT_OUTCOME_ALREADY_EXISTS);
        continue;
      }
      entry->set_outcome(::umbp::ROUTE_PUT_OUTCOME_ROUTED);
      entry->set_node_id(opt->node_id);
      entry->set_tier(static_cast<::umbp::TierType>(opt->tier));
      entry->set_peer_address(opt->peer_address);
      entry->set_logical_tier(opt->logical_tier);
      if (metrics_) {
        metrics_->addCounter(MORI_UMBP_METRIC_CLIENT_BATCH_ROUTE_PUT,
                             MORI_UMBP_METRIC_CLIENT_BATCH_ROUTE_PUT_HELP,
                             {{"node", opt->node_id}});
      }
    }
    return grpc::Status::OK;
  }

  grpc::Status BatchRouteGet(grpc::ServerContext* /*ctx*/,
                             const ::umbp::BatchRouteGetRequest* request,
                             ::umbp::BatchRouteGetResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    std::unordered_set<std::string> excludes(request->exclude_nodes().begin(),
                                             request->exclude_nodes().end());
    auto results = router_.BatchRouteGet(keys, request->node_id(), excludes);
    // Columnar response: distinct (node_id, peer_address) pairs are emitted
    // once into `nodes`; each key carries a 1-based node_ref index (0 = not
    // found). node_ref/tier/size are parallel arrays aligned with the request
    // keys, so the per-key fields default to 0 for unresolved keys.
    response->mutable_node_ref()->Reserve(static_cast<int>(results.size()));
    response->mutable_tier()->Reserve(static_cast<int>(results.size()));
    response->mutable_size()->Reserve(static_cast<int>(results.size()));
    response->mutable_logical_tier()->Reserve(static_cast<int>(results.size()));
    // Maps "node_id\0peer_address" -> 1-based index into response->nodes().
    std::unordered_map<std::string, uint32_t> node_index;
    for (auto& opt : results) {
      if (!opt.has_value()) {
        response->add_node_ref(0);
        response->add_tier(::umbp::TIER_UNKNOWN);
        response->add_size(0);
        response->add_logical_tier("");
        continue;
      }
      std::string node_key = opt->location.node_id;
      node_key.push_back('\0');
      node_key.append(opt->peer_address);
      auto [it, inserted] = node_index.try_emplace(node_key, 0);
      if (inserted) {
        auto* node = response->add_nodes();
        node->set_node_id(opt->location.node_id);
        node->set_peer_address(opt->peer_address);
        it->second = static_cast<uint32_t>(response->nodes_size());  // 1-based
      }
      response->add_node_ref(it->second);
      response->add_tier(static_cast<::umbp::TierType>(opt->location.tier));
      response->add_size(opt->location.size);
      response->add_logical_tier(opt->location.logical_tier);
      if (metrics_) {
        metrics_->addCounter(MORI_UMBP_METRIC_CLIENT_BATCH_ROUTE_GET,
                             MORI_UMBP_METRIC_CLIENT_BATCH_ROUTE_GET_HELP,
                             {{"node", opt->location.node_id}});
      }
    }
    return grpc::Status::OK;
  }

  grpc::Status BatchLookup(grpc::ServerContext* /*ctx*/, const ::umbp::BatchLookupRequest* request,
                           ::umbp::BatchLookupResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    auto found = store_.BatchExistsBlock(keys);
    for (bool b : found) response->add_found(b);
    return grpc::Status::OK;
  }

  grpc::Status GetEvictionCandidates(grpc::ServerContext* /*ctx*/,
                                     const ::umbp::GetEvictionCandidatesRequest* request,
                                     ::umbp::GetEvictionCandidatesResponse* response) override {
    if (!config_.advertise_peer_driven_eviction) {
      return grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "peer-driven eviction is disabled");
    }
    if (request->node_id().empty()) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "node_id must not be empty");
    }
    const auto rows = SelectPeerEvictionCandidates(
        store_, request->node_id(), static_cast<TierType>(request->tier()), request->logical_tier(),
        request->bytes(), request->max_keys(), std::chrono::system_clock::now());
    response->mutable_keys()->Reserve(static_cast<int>(rows.size()));
    response->mutable_sizes()->Reserve(static_cast<int>(rows.size()));
    for (const auto& row : rows) {
      response->add_keys(row.key);
      response->add_sizes(row.size);
    }
    return grpc::Status::OK;
  }

  // -------- External KV mutation/query --------

  grpc::Status ReportExternalKvBlocks(
      grpc::ServerContext* /*ctx*/, const ::umbp::ReportExternalKvBlocksRequest* request,
      ::umbp::ReportExternalKvBlocksResponse* /*response*/) override {
    if (request->node_id().empty()) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "node_id must not be empty");
    }
    if (request->hashes_size() == 0) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "hashes must not be empty");
    }

    const TierType tier = static_cast<TierType>(request->tier());
    std::vector<std::string> hashes(request->hashes().begin(), request->hashes().end());
    // Alive-check + write are fused into one atomic store call (closes the
    // TOCTOU gap between the old IsClientAlive check and Register — §2b.5).
    const bool applied = store_.RegisterExternalKvIfAlive(request->node_id(), hashes, tier);
    if (!applied) {
      MORI_UMBP_WARN("[Server] ReportExternalKvBlocks rejected: node not alive: {}",
                     request->node_id());
      if (metrics_) {
        metrics_->addCounter(MORI_UMBP_METRIC_EXT_KV_REPORT_TOTAL,
                             MORI_UMBP_METRIC_EXT_KV_REPORT_TOTAL_HELP,
                             {{"node", request->node_id()},
                              {"tier", TierTypeName(tier)},
                              {"result", "rejected_not_alive"}});
      }
      return grpc::Status::OK;
    }

    if (metrics_) {
      const mori::metrics::MetricsServer::Labels labels = {{"node", request->node_id()},
                                                           {"tier", TierTypeName(tier)}};
      metrics_->addCounter(MORI_UMBP_METRIC_EXT_KV_REPORT_BLOCKS_TOTAL,
                           MORI_UMBP_METRIC_EXT_KV_REPORT_BLOCKS_TOTAL_HELP, labels,
                           static_cast<uint64_t>(hashes.size()));
      metrics_->addCounter(
          MORI_UMBP_METRIC_EXT_KV_REPORT_TOTAL, MORI_UMBP_METRIC_EXT_KV_REPORT_TOTAL_HELP,
          {{"node", request->node_id()}, {"tier", TierTypeName(tier)}, {"result", "ok"}});
    }
    return grpc::Status::OK;
  }

  grpc::Status RevokeExternalKvBlocks(
      grpc::ServerContext* /*ctx*/, const ::umbp::RevokeExternalKvBlocksRequest* request,
      ::umbp::RevokeExternalKvBlocksResponse* /*response*/) override {
    if (request->node_id().empty()) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "node_id must not be empty");
    }
    if (request->hashes_size() == 0) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "hashes must not be empty");
    }

    const TierType tier = static_cast<TierType>(request->tier());
    std::vector<std::string> hashes(request->hashes().begin(), request->hashes().end());
    store_.UnregisterExternalKv(request->node_id(), hashes, tier);
    if (metrics_) {
      const mori::metrics::MetricsServer::Labels labels = {{"node", request->node_id()},
                                                           {"tier", TierTypeName(tier)}};
      metrics_->addCounter(MORI_UMBP_METRIC_EXT_KV_REVOKE_BLOCKS_TOTAL,
                           MORI_UMBP_METRIC_EXT_KV_REVOKE_BLOCKS_TOTAL_HELP, labels,
                           static_cast<uint64_t>(hashes.size()));
      metrics_->addCounter(
          MORI_UMBP_METRIC_EXT_KV_REVOKE_TOTAL, MORI_UMBP_METRIC_EXT_KV_REVOKE_TOTAL_HELP,
          {{"node", request->node_id()}, {"tier", TierTypeName(tier)}, {"result", "ok"}});
    }
    return grpc::Status::OK;
  }

  grpc::Status RevokeAllExternalKvBlocksAtTier(
      grpc::ServerContext* /*ctx*/, const ::umbp::RevokeAllExternalKvBlocksAtTierRequest* request,
      ::umbp::RevokeAllExternalKvBlocksAtTierResponse* /*response*/) override {
    if (request->node_id().empty()) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "node_id must not be empty");
    }

    const TierType tier = static_cast<TierType>(request->tier());
    // Whole-tier wipe. UnregisterExternalKvByTier returns void (the store
    // interface does not surface a mutated-block count), so the per-block
    // counter is no longer emitted for this admin path; the revoke_total
    // counter still records the operation.
    store_.UnregisterExternalKvByTier(request->node_id(), tier);
    if (metrics_) {
      metrics_->addCounter(
          MORI_UMBP_METRIC_EXT_KV_REVOKE_TOTAL, MORI_UMBP_METRIC_EXT_KV_REVOKE_TOTAL_HELP,
          {{"node", request->node_id()}, {"tier", TierTypeName(tier)}, {"result", "ok"}});
    }
    return grpc::Status::OK;
  }

  grpc::Status RevokeAllExternalKvBlocksForNode(
      grpc::ServerContext* /*ctx*/, const ::umbp::RevokeAllExternalKvBlocksForNodeRequest* request,
      ::umbp::RevokeAllExternalKvBlocksForNodeResponse* /*response*/) override {
    if (request->node_id().empty()) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "node_id must not be empty");
    }

    // All-tier wipe for one node (full-sync recovery path). Returns void, so
    // the per-block counter is dropped here as in the per-tier wipe above.
    store_.UnregisterExternalKvByNode(request->node_id());
    if (metrics_) {
      metrics_->addCounter(MORI_UMBP_METRIC_EXT_KV_REVOKE_TOTAL,
                           MORI_UMBP_METRIC_EXT_KV_REVOKE_TOTAL_HELP,
                           {{"node", request->node_id()}, {"tier", "ALL"}, {"result", "ok"}});
    }
    return grpc::Status::OK;
  }

  grpc::Status MatchExternalKv(grpc::ServerContext* /*ctx*/,
                               const ::umbp::MatchExternalKvRequest* request,
                               ::umbp::MatchExternalKvResponse* response) override {
    std::vector<std::string> hashes(request->hashes().begin(), request->hashes().end());
    // Counting a hit updates its count and last_seen in the same critical section as the match.
    auto matches =
        store_.MatchExternalKv(hashes, request->count_as_hit(), std::chrono::system_clock::now());

    auto peer_map = store_.GetAlivePeerView();
    for (auto& m : matches) {
      auto* proto_match = response->add_matches();
      proto_match->set_node_id(m.node_id);
      auto peer_it = peer_map.find(m.node_id);
      if (peer_it != peer_map.end()) proto_match->set_peer_address(peer_it->second);
      for (const auto& [tier, hashes] : m.hashes_by_tier) {
        auto* proto_bucket = proto_match->add_hashes_by_tier();
        proto_bucket->set_tier(static_cast<::umbp::TierType>(tier));
        for (const auto& hash : hashes) proto_bucket->add_hashes(hash);
      }
    }

    size_t total_matched = 0;
    for (const auto& m : matches) total_matched += m.MatchedHashCount();
    if (metrics_) {
      metrics_->addCounter(MORI_UMBP_METRIC_EXT_KV_MATCH_TOTAL,
                           MORI_UMBP_METRIC_EXT_KV_MATCH_TOTAL_HELP);
      metrics_->addCounter(MORI_UMBP_METRIC_EXT_KV_MATCH_QUERIED_BLOCKS_TOTAL,
                           MORI_UMBP_METRIC_EXT_KV_MATCH_QUERIED_BLOCKS_TOTAL_HELP,
                           static_cast<uint64_t>(hashes.size()));
      metrics_->addCounter(MORI_UMBP_METRIC_EXT_KV_MATCH_MATCHED_BLOCKS_TOTAL,
                           MORI_UMBP_METRIC_EXT_KV_MATCH_MATCHED_BLOCKS_TOTAL_HELP,
                           static_cast<uint64_t>(total_matched));
    }
    return grpc::Status::OK;
  }

  grpc::Status GetExternalKvHitCounts(grpc::ServerContext* /*ctx*/,
                                      const ::umbp::GetExternalKvHitCountsRequest* request,
                                      ::umbp::GetExternalKvHitCountsResponse* response) override {
    const size_t max_batch = static_cast<size_t>(HitQueryMaxBatch());
    if (static_cast<size_t>(request->hashes_size()) > max_batch) {
      return grpc::Status(
          grpc::StatusCode::INVALID_ARGUMENT,
          "hashes size exceeds UMBP_HIT_QUERY_MAX_BATCH=" + std::to_string(max_batch));
    }

    std::vector<std::string> hashes(request->hashes().begin(), request->hashes().end());
    auto entries = store_.GetExternalKvHitCounts(hashes);
    for (const auto& e : entries) {
      auto* entry = response->add_entries();
      entry->set_hash(e.hash);
      entry->set_hit_count_total(e.hit_count_total);
    }
    return grpc::Status::OK;
  }

  grpc::Status ReportMetrics(grpc::ServerContext* /*ctx*/,
                             const ::umbp::ReportMetricsRequest* request,
                             ::umbp::ReportMetricsResponse* /*response*/) override {
    if (!metrics_) return grpc::Status::OK;

    mori::metrics::MetricsServer::Labels base = {{"node", request->node_id()}};
    for (const auto& tag : store_.GetClientTags(request->node_id())) {
      const auto sep = tag.find('=');
      if (sep != std::string::npos) {
        base.push_back({tag.substr(0, sep), tag.substr(sep + 1)});
      }
    }
    for (const auto& s : request->metrics()) {
      mori::metrics::MetricsServer::Labels labels = base;
      for (const auto& l : s.labels()) labels.push_back({l.name(), l.value()});
      switch (s.value_case()) {
        case ::umbp::MetricSample::kCounterDelta:
          // No cast: the wire already carries a double, and flooring it here
          // is what silently zeroed every fractional counter a component
          // reported (a *_seconds_total never survives a uint64 truncation).
          metrics_->addCounter(s.name(), s.help(), labels, s.counter_delta());
          break;
        case ::umbp::MetricSample::kGaugeValue:
          metrics_->setGauge(s.name(), s.help(), labels, s.gauge_value());
          break;
        case ::umbp::MetricSample::kHistogramAggregate: {
          const auto& a = s.histogram_aggregate();
          std::vector<double> bounds(a.bounds().begin(), a.bounds().end());
          std::vector<uint64_t> counts(a.bucket_counts().begin(), a.bucket_counts().end());
          metrics_->observeAggregated(s.name(), s.help(), labels, bounds, counts, a.count(),
                                      a.sum());
          break;
        }
        default:
          break;
      }
    }
    return grpc::Status::OK;
  }

  // -------- L1 directory (doc/design-l1-master.md) --------

  grpc::Status L1Sync(grpc::ServerContext* /*ctx*/, const ::umbp::L1SyncRequest* request,
                      ::umbp::L1SyncResponse* response) override {
    L1Directory::SyncRequest sync;
    sync.node_id = request->node_id();
    sync.session = request->session();
    sync.seq = request->seq();
    sync.l1_address = request->l1_address();
    sync.peers.assign(request->peers().begin(), request->peers().end());
    sync.takes_keys = request->takes_keys();
    sync.complete = request->complete();
    sync.unnamed = request->unnamed();
    sync.skips_unshared = request->skips_unshared();
    sync.runs.reserve(static_cast<size_t>(request->runs_size()));
    for (const auto& run : request->runs()) {
      L1Directory::Run out;
      switch (run.kind()) {
        case ::umbp::L1KeyRun::HOLD:
          out.kind = L1Directory::RunKind::kHold;
          break;
        case ::umbp::L1KeyRun::DROP:
          out.kind = L1Directory::RunKind::kDrop;
          break;
        case ::umbp::L1KeyRun::ASK:
          out.kind = L1Directory::RunKind::kAsk;
          break;
        default:
          continue;  // not something a server says
      }
      out.space = run.space();
      out.keys.assign(run.keys().begin(), run.keys().end());
      sync.runs.push_back(std::move(out));
    }
    const L1Directory::SyncReply reply = l1_.Sync(sync);
    response->set_restart(reply.restart);
    response->mutable_granted()->Reserve(static_cast<int>(reply.granted.size()));
    for (const bool granted : reply.granted) response->add_granted(granted);
    response->set_unshared(reply.unshared);
    for (const L1Directory::Run& run : reply.runs) {
      auto* out = response->add_runs();
      out->set_kind(run.kind == L1Directory::RunKind::kTakenBack ? ::umbp::L1KeyRun::TAKEN_BACK
                    : run.kind == L1Directory::RunKind::kStoreDropping
                        ? ::umbp::L1KeyRun::STORE_DROPPING
                        : ::umbp::L1KeyRun::STORE_DROPPED);
      out->set_space(run.space);
      for (const std::string& key : run.keys) out->add_keys(key);
    }
    response->set_more(reply.more);
    return grpc::Status::OK;
  }

  grpc::Status L1Locate(grpc::ServerContext* /*ctx*/, const ::umbp::L1LocateRequest* request,
                        ::umbp::L1LocateResponse* response) override {
    const L1Directory::Located located = l1_.Locate(
        request->node_id(), request->space(), {request->keys().begin(), request->keys().end()});
    for (const std::string& address : located.servers) response->add_servers(address);
    response->mutable_holders()->Reserve(static_cast<int>(located.holders.size()));
    for (const uint32_t holders : located.holders) response->add_holders(holders);
    return grpc::Status::OK;
  }

  grpc::Status L1Duplicates(grpc::ServerContext* /*ctx*/,
                            const ::umbp::L1DuplicatesRequest* request,
                            ::umbp::L1DuplicatesResponse* response) override {
    const bool ssd = request->ssd_keys() != 0;
    for (L1Directory::Run& run :
         l1_.Duplicates(request->node_id(), ssd ? request->ssd_keys() : request->max_keys(),
                        std::chrono::milliseconds(request->min_age_ms()), ssd)) {
      auto* out = response->add_runs();
      out->set_space(std::move(run.space));
      for (std::string& key : run.keys) out->add_keys(std::move(key));
    }
    return grpc::Status::OK;
  }

  void SetMetrics(mori::metrics::MetricsServer* metrics) { metrics_ = metrics; }
  void SetEvictionManager(EvictionManager* eviction_manager) {
    eviction_manager_ = eviction_manager;
  }

  // Drops the parts gathered for a node, which then has to start its sync
  // over.  None of them is applied once this returns.
  void ForgetFullSync(const std::string& node_id) {
    std::shared_ptr<FullSyncParts> sync;
    {
      std::lock_guard<std::mutex> lock(full_syncs_mutex_);
      auto it = full_syncs_.find(node_id);
      if (it == full_syncs_.end()) return;
      sync = std::move(it->second);
      full_syncs_.erase(it);
    }
    DropFullSync(*sync);
  }

 private:
  // The parts of one node's full sync (HeartbeatRequest.full_sync_epoch).
  struct FullSyncParts {
    explicit FullSyncParts(uint64_t e) : epoch(e) {}
    const uint64_t epoch;
    std::mutex mutex;
    uint32_t next_part = 0;
    bool applied = false;
    bool dropped = false;
    std::vector<KvEvent> events;
  };

  // A heartbeat may still hold a sync that has left `full_syncs_`.  Taking the
  // sync's mutex waits for the one that is applying it, and `dropped` stops
  // the ones that come after.
  static void DropFullSync(FullSyncParts& sync) {
    std::lock_guard<std::mutex> lock(sync.mutex);
    sync.dropped = true;
    std::vector<KvEvent>().swap(sync.events);
  }

  // Gathers one part.  The last part applies them all as a single full sync,
  // so the store replaces the node's locations in one step as it does for a
  // sync in one message; every other part is a keepalive.  A part repeated
  // after a lost response is acked again.  A part of an epoch this master is
  // not gathering, or one past a missing part, sets *restart so the peer
  // starts the sync over.
  HeartbeatResult ApplyFullSyncPart(const ::umbp::HeartbeatRequest& request,
                                    std::chrono::system_clock::time_point now,
                                    const std::map<TierType, TierCapacity>& caps,
                                    const std::map<std::string, LogicalTierCapacity>& logical_caps,
                                    std::vector<KvEvent>&& events, bool* restart) {
    const std::string& node_id = request.node_id();
    const uint64_t epoch = request.full_sync_epoch();
    const uint32_t part = request.full_sync_part();
    std::shared_ptr<FullSyncParts> sync;
    std::shared_ptr<FullSyncParts> replaced;
    {
      std::lock_guard<std::mutex> lock(full_syncs_mutex_);
      auto it = full_syncs_.find(node_id);
      if (part == 0 && (it == full_syncs_.end() || it->second->epoch != epoch)) {
        if (it != full_syncs_.end()) replaced = std::move(it->second);
        it = full_syncs_.insert_or_assign(node_id, std::make_shared<FullSyncParts>(epoch)).first;
      }
      if (it != full_syncs_.end() && it->second->epoch == epoch) sync = it->second;
    }
    if (replaced != nullptr) DropFullSync(*replaced);
    *restart = sync == nullptr;
    if (sync != nullptr) {
      std::lock_guard<std::mutex> lock(sync->mutex);
      if (!sync->dropped && part == sync->next_part) {
        sync->events.insert(sync->events.end(), std::make_move_iterator(events.begin()),
                            std::make_move_iterator(events.end()));
        ++sync->next_part;
      }
      if (sync->dropped || part >= sync->next_part) {
        *restart = true;
      } else if (request.full_sync_last_part() && !sync->applied) {
        auto result = store_.ApplyHeartbeat(node_id, request.delta_seq_baseline(), now, caps,
                                            sync->events, /*is_full_sync=*/true, logical_caps);
        // The entry stays so that a resent last part is acked, not applied
        // again; its buffer is freed here.
        sync->applied = true;
        std::vector<KvEvent>().swap(sync->events);
        return result;
      }
    }
    return store_.ApplyHeartbeat(node_id, /*seq=*/0, now, caps, /*events=*/{},
                                 /*is_full_sync=*/false, logical_caps);
  }

  void NotePeerDriven(const std::string& node_id, bool peer_driven) {
    if (eviction_manager_ == nullptr || node_id.empty()) return;
    eviction_manager_->SetPeerDriven(node_id,
                                     peer_driven && config_.advertise_peer_driven_eviction);
  }

  void UpdateClientCountMetric() {
    if (!metrics_) return;
    metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_COUNT, MORI_UMBP_METRIC_CLIENT_COUNT_HELP,
                       static_cast<double>(store_.AliveClientCount()));
  }

  void UpdateClientCapacityMetrics(const std::string& node_id,
                                   const std::map<TierType, TierCapacity>& caps) {
    if (!metrics_) return;
    for (const auto& [tier, cap] : caps) {
      const char* tier_name = TierTypeName(tier);
      mori::metrics::MetricsServer::Labels labels = {{"node", node_id}, {"tier", tier_name}};
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_CAPACITY_TOTAL,
                         MORI_UMBP_METRIC_CLIENT_CAPACITY_TOTAL_HELP, labels,
                         static_cast<double>(cap.total_bytes));
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_CAPACITY_AVAIL,
                         MORI_UMBP_METRIC_CLIENT_CAPACITY_AVAIL_HELP, labels,
                         static_cast<double>(cap.available_bytes));
      const uint64_t used_bytes =
          cap.total_bytes >= cap.available_bytes ? cap.total_bytes - cap.available_bytes : 0;
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_CAPACITY_USED,
                         MORI_UMBP_METRIC_CLIENT_CAPACITY_USED_HELP, labels,
                         static_cast<double>(used_bytes));
      const double utilization = cap.total_bytes > 0 ? static_cast<double>(used_bytes) /
                                                           static_cast<double>(cap.total_bytes)
                                                     : 0.0;
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_CAPACITY_UTILIZATION,
                         MORI_UMBP_METRIC_CLIENT_CAPACITY_UTILIZATION_HELP, labels, utilization);
    }
  }

  void UpdateClientLogicalTierMetrics(
      const std::string& node_id, const std::map<std::string, LogicalTierCapacity>& logical_caps) {
    if (!metrics_) return;
    for (const auto& [name, logical] : logical_caps) {
      const auto& cap = logical.capacity;
      mori::metrics::MetricsServer::Labels labels = {
          {"node", node_id},
          {"logical_tier", name},
          {"tier", TierTypeName(logical.representative_tier)}};
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_TOTAL,
                         MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_TOTAL_HELP, labels,
                         static_cast<double>(cap.total_bytes));
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_AVAIL,
                         MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_AVAIL_HELP, labels,
                         static_cast<double>(cap.available_bytes));
      const uint64_t used_bytes =
          cap.total_bytes >= cap.available_bytes ? cap.total_bytes - cap.available_bytes : 0;
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_USED,
                         MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_USED_HELP, labels,
                         static_cast<double>(used_bytes));
      const double utilization = cap.total_bytes > 0 ? static_cast<double>(used_bytes) /
                                                           static_cast<double>(cap.total_bytes)
                                                     : 0.0;
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_UTILIZATION,
                         MORI_UMBP_METRIC_CLIENT_LOGICAL_CAPACITY_UTILIZATION_HELP, labels,
                         utilization);
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_PUT_ELIGIBLE,
                         MORI_UMBP_METRIC_CLIENT_LOGICAL_PUT_ELIGIBLE_HELP, labels,
                         logical.put_eligible ? 1.0 : 0.0);
      metrics_->setGauge(MORI_UMBP_METRIC_CLIENT_LOGICAL_PEAK_UTILIZATION,
                         MORI_UMBP_METRIC_CLIENT_LOGICAL_PEAK_UTILIZATION_HELP, labels,
                         logical.peak_member_utilization);
    }
  }

  IMasterMetadataStore& store_;
  Router& router_;
  L1Directory& l1_;
  ClientRegistryConfig config_;
  mori::metrics::MetricsServer* metrics_ = nullptr;
  EvictionManager* eviction_manager_ = nullptr;  // non-owning; set before Run()
  std::mutex full_syncs_mutex_;
  std::unordered_map<std::string, std::shared_ptr<FullSyncParts>> full_syncs_;
};

namespace {

// The directory asks the index where a block is stored: on which nodes, and
// whether in memory or on an SSD. A store that has to make room on the one
// gets nothing back for a copy on the other.
L1Directory::Options DirectoryOptions(const IMasterMetadataStore& store) {
  L1Directory::Options options;
  options.stored_on = [&store](const std::string& store_key) {
    std::vector<L1Directory::StoredAt> places;
    for (Location& at : store.LookupBlock(store_key)) {
      const bool ssd = at.tier == TierType::SSD;
      const bool known = std::any_of(places.begin(), places.end(), [&](const auto& place) {
        return place.ssd == ssd && place.node_id == at.node_id;
      });
      if (!known) places.push_back(L1Directory::StoredAt{std::move(at.node_id), ssd});
    }
    return places;
  };
  return options;
}

}  // namespace

MasterServer::MasterServer(MasterServerConfig config)
    : config_(std::move(config)),
      store_(std::make_unique<InMemoryMasterMetadataStore>()),
      router_(*store_, std::move(config_.get_strategy), std::move(config_.put_strategy)),
      l1_directory_(DirectoryOptions(*store_)),
      service_(std::make_unique<UMBPMasterServiceImpl>(*store_, router_, l1_directory_,
                                                       config_.registry_config, nullptr)),
      peer_stub_pool_(std::make_unique<MasterPeerStubPool>()),
      eviction_manager_(std::make_unique<EvictionManager>(*store_, config_.eviction_config,
                                                          peer_stub_pool_.get(),
                                                          std::move(config_.evict_strategy))) {
  router_.SetLeaseDuration(config_.eviction_config.lease_duration);
  // The L1 directory hears of every block the store loses for good (a REMOVE
  // on a heartbeat, a full sync, a node that left), after the index has lost
  // it: the servers that still hold the block in L1 are told, and a write
  // that follows is not answered "already there" from the location that went.
  // Only while some server has a session with the directory.
  store_->SetBlocksGoneObserver(
      [this](std::vector<std::string>&& keys) { l1_directory_.StoreDropped(keys); },
      [this] { return l1_directory_.Active(); });
  // And of every block a node's store has now: the directory names what a
  // pool holds as well to the store that has to evict.
  store_->SetBlocksStoredObserver(
      [this](const std::string& node_id, TierType tier, std::vector<std::string>&& keys) {
        l1_directory_.Stored(node_id, keys, tier == TierType::SSD);
      },
      [this] { return l1_directory_.Active(); });
  service_->SetEvictionManager(eviction_manager_.get());
}

MasterServer::~MasterServer() {
  Shutdown();
  server_.reset();
}

void MasterServer::Run() {
  if (config_.metrics_port > 0) {
    metrics_server_ = std::make_unique<mori::metrics::MetricsServer>(config_.metrics_port);
    service_->SetMetrics(metrics_server_.get());
    metrics_server_->setGauge(MORI_UMBP_METRIC_CLIENT_COUNT, MORI_UMBP_METRIC_CLIENT_COUNT_HELP,
                              0.0);
    MORI_UMBP_INFO("[Master] Metrics server listening on port {}", config_.metrics_port);
  }

  StartReaper();
  eviction_manager_->Start();
  StartHitIndexGc();

  grpc::ServerBuilder builder;
  ApplyGrpcLimits(&builder);
  // Size the sync-server poller/handler thread pool to the client fan-out.
  // The default sync server runs only a couple of poller threads, which also
  // execute the RPC handlers; under many concurrent clients a burst of large
  // Heartbeat handlers occupies those few threads and starves unrelated RPCs
  // (e.g. RoutePut), which then queue at the gRPC layer for tens of ms even
  // though each handler runs in well under 1ms.  Widening the pool removes
  // that head-of-line blocking.  Tunable via env for large deployments.
  {
    auto env_pollers = [](const char* name, int def) -> int {
      const char* v = std::getenv(name);
      if (v == nullptr) return def;
      char* end = nullptr;
      long n = std::strtol(v, &end, 10);
      return (end == v || n <= 0) ? def : static_cast<int>(n);
    };
    const int min_pollers = env_pollers("UMBP_MASTER_MIN_POLLERS", 8);
    int max_pollers = env_pollers("UMBP_MASTER_MAX_POLLERS", 64);
    if (max_pollers < min_pollers) max_pollers = min_pollers;
    builder.SetSyncServerOption(grpc::ServerBuilder::SyncServerOption::MIN_POLLERS, min_pollers);
    builder.SetSyncServerOption(grpc::ServerBuilder::SyncServerOption::MAX_POLLERS, max_pollers);
  }
  int selected_port = 0;
  builder.AddListeningPort(config_.listen_address, grpc::InsecureServerCredentials(),
                           &selected_port);
  builder.RegisterService(service_.get());
  server_ = builder.BuildAndStart();
  bound_port_.store(static_cast<uint16_t>(selected_port));

  MORI_UMBP_INFO("[Master] Listening on {}", config_.listen_address);
  server_->Wait();
}

void MasterServer::Shutdown() {
  if (eviction_manager_) eviction_manager_->Stop();
  if (server_) {
    const auto deadline = std::chrono::system_clock::now() + GrpcShutdownDeadline();
    MORI_UMBP_INFO("[Master] Shutting down");
    server_->Shutdown(deadline);
  }
  StopReaper();
  StopHitIndexGc();
}

void MasterServer::StartHitIndexGc() {
  bool expected = false;
  if (!hit_index_gc_running_.compare_exchange_strong(expected, true)) return;
  hit_index_gc_thread_ = std::thread(&MasterServer::HitIndexGcLoop, this);
  MORI_UMBP_INFO("[Master] External KV hit index GC started (ttl={}s, interval={}s)",
                 HitIndexTtl().count(), HitIndexGcInterval().count());
}

void MasterServer::StopHitIndexGc() {
  bool expected = true;
  if (!hit_index_gc_running_.compare_exchange_strong(expected, false)) return;
  hit_index_gc_cv_.notify_one();
  if (hit_index_gc_thread_.joinable()) hit_index_gc_thread_.join();
  MORI_UMBP_INFO("[Master] External KV hit index GC stopped");
}

void MasterServer::HitIndexGcLoop() {
  const auto ttl = HitIndexTtl();
  while (hit_index_gc_running_) {
    {
      std::unique_lock lock(hit_index_gc_cv_mutex_);
      hit_index_gc_cv_.wait_for(lock, HitIndexGcInterval(),
                                [this] { return !hit_index_gc_running_.load(); });
    }
    if (!hit_index_gc_running_) break;

    // cutoff is a system_clock time_point now (hazard #7) so it's comparable
    // to the last_seen the store stamps in MatchExternalKv(count_as_hit=true).
    const auto cutoff = std::chrono::system_clock::now() - ttl;
    const size_t dropped = store_->GarbageCollectHits(cutoff);
    if (dropped > 0) {
      MORI_UMBP_DEBUG("[Master] External KV hit index GC dropped {} entries", dropped);
    }
  }
}

void MasterServer::StartReaper() {
  bool expected = false;
  if (!reaper_running_.compare_exchange_strong(expected, true)) return;
  reaper_thread_ = std::thread(&MasterServer::ReaperLoop, this);
  const auto expiry =
      config_.registry_config.heartbeat_ttl * config_.registry_config.max_missed_heartbeats;
  MORI_UMBP_INFO("[Reaper] Started (interval={}s, expiry={}s)",
                 config_.registry_config.reaper_interval.count(), expiry.count());
}

void MasterServer::StopReaper() {
  bool expected = true;
  if (!reaper_running_.compare_exchange_strong(expected, false)) return;
  reaper_cv_.notify_one();
  if (reaper_thread_.joinable()) reaper_thread_.join();
  MORI_UMBP_INFO("[Reaper] Stopped");
}

void MasterServer::ReaperLoop() {
  const auto expiry =
      config_.registry_config.heartbeat_ttl * config_.registry_config.max_missed_heartbeats;
  while (reaper_running_) {
    {
      std::unique_lock lock(reaper_cv_mutex_);
      reaper_cv_.wait_for(lock, config_.registry_config.reaper_interval,
                          [this] { return !reaper_running_.load(); });
    }
    if (!reaper_running_) break;

    const auto cutoff = std::chrono::system_clock::now() - expiry;
    auto expired = store_->ExpireStaleClients(cutoff);
    for (const auto& node_id : expired) {
      MORI_UMBP_WARN("[Reaper] Expired client: {}", node_id);
      service_->ForgetFullSync(node_id);
    }
    // An L1 server that went silent is noticed on another one's call; this
    // is for when none calls any more.
    l1_directory_.ExpireStale();
  }
}

}  // namespace mori::umbp
