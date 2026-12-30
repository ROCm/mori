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
#include "umbp/distributed/master/master_client.h"

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <set>
#include <system_error>

#include "mori/utils/mori_log.hpp"
#include "umbp.grpc.pb.h"
#include "umbp/common/connection_watch.h"
#include "umbp/common/env_time.h"
#include "umbp/common/grpc_limits.h"
#include "umbp/distributed/master/master_metrics.h"
#include "umbp/distributed/master/rpc_latency_timer.h"
#include "umbp/distributed/pool/peer_pool.h"

namespace mori::umbp {

namespace {

constexpr std::array<double, 14> kMasterClientRpcLatencyBucketsArr = {
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 5.0};

int HeartbeatRpcTimeoutMs() {
  static const int timeout = [] {
    const char* raw = std::getenv("UMBP_HEARTBEAT_RPC_TIMEOUT_MS");
    if (!raw || raw[0] == '\0') return 3000;
    const int parsed = std::atoi(raw);
    return parsed > 0 ? parsed : 3000;
  }();
  return timeout;
}

constexpr std::chrono::milliseconds kHeartbeatRetry{500};  // after one that failed
constexpr std::chrono::seconds kHeartbeatWarningInterval{10};

void SetHeartbeatDeadline(grpc::ClientContext* ctx) {
  ctx->set_deadline(std::chrono::system_clock::now() +
                    std::chrono::milliseconds(HeartbeatRpcTimeoutMs()));
}

size_t HeartbeatEventsPerBundle() {
  static const size_t value = [] {
    const char* raw = std::getenv("UMBP_HEARTBEAT_EVENTS_PER_BUNDLE");
    if (!raw || raw[0] == '\0') return size_t{1024};
    const unsigned long long parsed = std::strtoull(raw, nullptr, 10);
    return parsed > 0 ? static_cast<size_t>(parsed) : size_t{1024};
  }();
  return value;
}

size_t HeartbeatMaxBundlesPerRpc() {
  static const size_t value = [] {
    const char* raw = std::getenv("UMBP_HEARTBEAT_MAX_BUNDLES_PER_RPC");
    if (!raw || raw[0] == '\0') return size_t{16};
    const unsigned long long parsed = std::strtoull(raw, nullptr, 10);
    return parsed > 0 ? static_cast<size_t>(parsed) : size_t{16};
  }();
  return value;
}

uint64_t MetricsReportIntervalMs() {
  static const uint64_t v =
      static_cast<uint64_t>(GetEnvMilliseconds("UMBP_METRICS_REPORT_INTERVAL_MS",
                                               std::chrono::milliseconds(1000), /*min_allowed=*/1)
                                .count());
  return v;
}

::umbp::UMBPMaster::Stub* GetStub(void* ptr) { return static_cast<::umbp::UMBPMaster::Stub*>(ptr); }

::umbp::TierType ToProtoTier(TierType t) { return static_cast<::umbp::TierType>(t); }
TierType FromProtoTier(::umbp::TierType t) { return static_cast<TierType>(t); }

uint64_t SaturatingAdd(uint64_t lhs, uint64_t rhs) {
  return rhs > std::numeric_limits<uint64_t>::max() - lhs ? std::numeric_limits<uint64_t>::max()
                                                          : lhs + rhs;
}

::umbp::KvEvent::Kind ToProtoEventKind(KvEvent::Kind kind) {
  switch (kind) {
    case KvEvent::Kind::ADD:
      return ::umbp::KvEvent::ADD;
    case KvEvent::Kind::REMOVE:
      return ::umbp::KvEvent::REMOVE;
  }
  return ::umbp::KvEvent::ADD;
}

void FillTierCapacities(::google::protobuf::RepeatedPtrField<::umbp::TierCapacity>* dst,
                        const std::map<TierType, TierCapacity>& src) {
  for (const auto& [tier, cap] : src) {
    auto* tc = dst->Add();
    tc->set_tier(ToProtoTier(tier));
    tc->set_total_capacity_bytes(cap.total_bytes);
    tc->set_available_capacity_bytes(cap.available_bytes);
    tc->set_max_allocatable_bytes(cap.max_allocatable_bytes);
    tc->set_object_limit_bytes(cap.object_limit_bytes);
  }
}

void FillLogicalTierCapacities(
    ::google::protobuf::RepeatedPtrField<::umbp::LogicalTierCapacity>* dst,
    const std::map<std::string, LogicalTierCapacity>& src) {
  for (const auto& [name, logical] : src) {
    auto* cap = dst->Add();
    cap->set_name(name);
    cap->set_representative_tier(ToProtoTier(logical.representative_tier));
    cap->set_total_capacity_bytes(logical.capacity.total_bytes);
    cap->set_available_capacity_bytes(logical.capacity.available_bytes);
    cap->set_max_allocatable_bytes(logical.capacity.max_allocatable_bytes);
    cap->set_object_limit_bytes(logical.capacity.object_limit_bytes);
    cap->set_put_eligible(logical.put_eligible);
    cap->set_peak_member_utilization(logical.peak_member_utilization);
    cap->set_min_object_bytes(logical.min_object_bytes);
  }
}

void FillExcludeNodes(::google::protobuf::RepeatedPtrField<std::string>* dst,
                      const std::unordered_set<std::string>& excludes) {
  for (const auto& n : excludes) dst->Add()->assign(n);
}

void FillTierKvCounts(::google::protobuf::RepeatedPtrField<::umbp::TierKvCount>* dst,
                      const std::map<TierType, uint64_t>& counts) {
  for (const auto& [tier, count] : counts) {
    auto* tkc = dst->Add();
    tkc->set_tier(ToProtoTier(tier));
    tkc->set_count(count);
  }
}

void FillBundle(::umbp::EventBundle* dst, const EventBundle& src, bool include_logical_tiers) {
  dst->set_seq(src.seq);
  for (const auto& ev : src.events) {
    auto* pe = dst->add_events();
    pe->set_kind(ToProtoEventKind(ev.kind));
    pe->set_key(ev.key);
    pe->set_tier(ToProtoTier(ev.tier));
    pe->set_size(ev.size);
    if (include_logical_tiers) pe->set_logical_tier(ev.logical_tier);
  }
}

}  // namespace

int MasterClient::RpcShutdownTimeoutMs() {
  static const int v =
      static_cast<int>(GetEnvMilliseconds("UMBP_RPC_SHUTDOWN_TIMEOUT_MS",
                                          std::chrono::milliseconds(3000), /*min_allowed=*/1)
                           .count());
  return v;
}

int MasterClient::MasterRpcTimeoutMs() {
  static const int v =
      static_cast<int>(GetEnvMilliseconds("UMBP_MASTER_RPC_TIMEOUT_MS",
                                          std::chrono::milliseconds(2000), /*min_allowed=*/1)
                           .count());
  return v;
}

MasterClient::MasterClient(const UMBPMasterClientConfig& config)
    : config_(config),
      stub_(nullptr, [](void* p) { delete static_cast<::umbp::UMBPMaster::Stub*>(p); }) {
  channel_ = grpc::CreateCustomChannel(config.master_address, grpc::InsecureChannelCredentials(),
                                       MasterChannelArgs());
  stub_.reset(::umbp::UMBPMaster::NewStub(channel_).release());
  metrics_interval_ms_ = MetricsReportIntervalMs();
  MORI_UMBP_INFO("[Client] Created, master={}", config.master_address);
}

MasterClient::~MasterClient() {
  // The heartbeat first: one that registers starts the metrics thread.
  StopHeartbeat();
  StopMetricsReporting();
  if (registered_) {
    UnregisterSelf();
  }
}

grpc::Status MasterClient::RegisterSelf(
    const std::map<TierType, TierCapacity>& tier_capacities, const std::string& peer_address,
    const std::vector<uint8_t>& engine_desc_bytes,
    const std::map<std::string, LogicalTierCapacity>& logical_tier_capacities) {
  if (registered_) {
    return grpc::Status(grpc::StatusCode::ALREADY_EXISTS, "node is already registered");
  }

  std::lock_guard send_lock(hb_send_mutex_);
  registration_capacities_ = tier_capacities;
  registered_peer_address_ = peer_address;
  registered_engine_desc_bytes_ = engine_desc_bytes;
  {
    std::lock_guard lock(caps_mutex_);
    current_capacities_ = tier_capacities;
  }
  const grpc::Status status = RegisterLocked(tier_capacities, logical_tier_capacities);
  if (!status.ok()) {
    MORI_UMBP_WARN("[Client] RegisterSelf failed: {}", status.error_message());
    return status;
  }
  {
    std::lock_guard lock(hb_state_mutex_);
    hb_last_acked_seq_ = hb_last_sent_seq_ = 0;
    next_bundle_seq_ = 1;
    outbox_.clear();
    full_sync_pending_ = supports_logical_tiers_ && peer_pool_ != nullptr;
  }
  registered_ = true;
  MORI_UMBP_INFO("[Client] Registered with master (heartbeat={}ms)", heartbeat_interval_ms_);
  StartMetricsReporting();
  return grpc::Status::OK;
}

void MasterClient::RegisterWhenReachable() {
  std::lock_guard send_lock(hb_send_mutex_);
  registered_ = true;
  reregister_ = true;
  master_silent_ = true;
}

grpc::Status MasterClient::RegisterLocked(
    const std::map<TierType, TierCapacity>& tier_capacities,
    const std::map<std::string, LogicalTierCapacity>& logical_tier_capacities) {
  ScopedRpcTimer _rpc_timer(this, "RegisterClient");
  ::umbp::RegisterClientRequest req;
  req.set_node_id(config_.node_id);
  req.set_node_address(config_.node_address);
  req.set_peer_address(registered_peer_address_);
  req.set_engine_desc(registered_engine_desc_bytes_.data(), registered_engine_desc_bytes_.size());
  FillTierCapacities(req.mutable_tier_capacities(), tier_capacities);
  FillLogicalTierCapacities(req.mutable_logical_tier_capacities(), logical_tier_capacities);
  for (const auto& tag : config_.tags) req.add_tags(tag);
  req.set_peer_driven_eviction(peer_driven_requested_);

  ::umbp::RegisterClientResponse resp;
  grpc::ClientContext ctx;
  SetHeartbeatDeadline(&ctx);
  auto status = GetStub(stub_.get())->RegisterClient(&ctx, req, &resp);
  _rpc_timer.SetStatus(status);
  if (!status.ok()) return status;

  if (resp.heartbeat_interval_ms() > 0) heartbeat_interval_ms_ = resp.heartbeat_interval_ms();
  supports_max_allocatable_capacity_ = resp.supports_max_allocatable_bytes();
  supports_logical_tiers_ = resp.supports_logical_tiers();
  supports_peer_driven_eviction_ = resp.supports_peer_driven_eviction();
  aggregate_backend_capacities_ =
      aggregate_backend_capacities_requested_ && supports_max_allocatable_capacity_;
  if (peer_driven_requested_ && !supports_peer_driven_eviction_) {
    MORI_UMBP_WARN(
        "[Client] master predates peer-driven eviction: it may also evict this node in its "
        "rounds, and master_ranked falls back to local LRU");
  }
  if (aggregate_backend_capacities_requested_ && !supports_max_allocatable_capacity_) {
    MORI_UMBP_WARN(
        "[Client] Master lacks max_allocatable_bytes support; tiered placement remains "
        "enabled but capacity advertisement is limited to the first instance per tier");
  }
  return status;
}

grpc::Status MasterClient::ReregisterLocked() {
  // Re-register conservatively until the replacement Master confirms support
  // for aggregate-tier single-allocation limits.
  const auto live_backends = Backends();
  std::map<TierType, TierCapacity> caps;
  if (live_backends.empty()) caps = registration_capacities_;
  for (auto* backend : live_backends) caps.try_emplace(backend->Tier(), backend->Capacity());
  const auto logical_caps = peer_pool_ == nullptr ? std::map<std::string, LogicalTierCapacity>{}
                                                  : peer_pool_->LogicalTierCapacities();

  grpc::Status status = RegisterLocked(caps, logical_caps);
  if (status.error_code() == grpc::StatusCode::ALREADY_EXISTS && start_over_) {
    // Only its keys are to go: an empty full sync has none.
    ::umbp::HeartbeatRequest req;
    FillHeartbeatLocked(/*is_full_sync=*/true, &req);
    ::umbp::HeartbeatResponse resp;
    grpc::ClientContext ctx;
    SetHeartbeatDeadline(&ctx);
    status = GetStub(stub_.get())->Heartbeat(&ctx, req, &resp);
    if (status.ok() && resp.status() == ::umbp::CLIENT_STATUS_UNKNOWN)
      status = grpc::Status(grpc::StatusCode::ABORTED, "the master forgot this node just now");
  } else if (status.error_code() == grpc::StatusCode::ALREADY_EXISTS) {
    // An earlier attempt got through, and its answer, which says what this master
    // supports, was lost.
    ::umbp::UnregisterClientRequest req;
    req.set_node_id(config_.node_id);
    ::umbp::UnregisterClientResponse resp;
    grpc::ClientContext ctx;
    SetHeartbeatDeadline(&ctx);
    status = GetStub(stub_.get())->UnregisterClient(&ctx, req, &resp);
    if (status.ok()) status = RegisterLocked(caps, logical_caps);
  }
  if (!status.ok()) return status;
  if (!start_over_) external_kv_cleared_ = false;  // it has none of this node
  reregister_ = start_over_ = false;

  // A master that just registered this node has none of its keys, so there is
  // nothing for a full sync to replace.  They go out as ADDs in bounded bundles
  // instead: a full sync is one message with one deadline, however many keys.
  auto owned = SnapshotOwnedKeys();
  const size_t keys = owned.size();
  {
    std::lock_guard lock(hb_state_mutex_);
    hb_last_acked_seq_ = hb_last_sent_seq_ = 0;
    next_bundle_seq_ = 1;
    outbox_.clear();
    full_sync_pending_ = false;
    QueueBundlesLocked(std::move(owned));
  }
  MORI_UMBP_WARN("[Client] Registered with the master as {}; reporting the {} keys held here",
                 config_.node_id, keys);
  StartMetricsReporting();
  return grpc::Status::OK;
}

grpc::Status MasterClient::UnregisterSelf() {
  if (!registered_) return grpc::Status::OK;
  if (master_silent_) {
    registered_ = false;  // the master will find that out by itself
    return grpc::Status::OK;
  }
  ScopedRpcTimer _rpc_timer(this, "UnregisterClient");
  ::umbp::UnregisterClientRequest req;
  req.set_node_id(config_.node_id);
  ::umbp::UnregisterClientResponse resp;
  grpc::ClientContext ctx;
  ctx.set_deadline(std::chrono::system_clock::now() +
                   std::chrono::milliseconds(RpcShutdownTimeoutMs()));
  auto status = GetStub(stub_.get())->UnregisterClient(&ctx, req, &resp);
  _rpc_timer.SetStatus(status);
  registered_ = false;
  return status;
}

void MasterClient::SetMasterSilent(const grpc::Status& status) {
  // The heartbeats are what finds out that it answers again.
  if (!heartbeat_running_ || master_silent_.exchange(true)) return;
  MORI_UMBP_ERROR(
      "[Client] The master at {} does not answer ({}): until it does, node {} serves only what it "
      "holds itself",
      config_.master_address, status.error_message(), config_.node_id);
  FlushHeartbeat();  // it may have been a hiccup
}

template <typename Rpc>
grpc::Status MasterClient::Call(ScopedRpcTimer& timer, int timeout_ms, Rpc&& rpc) {
  if (master_silent_ && heartbeat_running_) {
    return grpc::Status(grpc::StatusCode::UNAVAILABLE, "the master does not answer");
  }
  grpc::ClientContext ctx;
  ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
  const grpc::Status status = rpc(&ctx);
  timer.SetStatus(status);
  // The caller of one that is refused has not waited.
  if (status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED) SetMasterSilent(status);
  return status;
}

grpc::Status MasterClient::RoutePut(const std::string& key, uint64_t block_size,
                                    const std::unordered_set<std::string>& exclude_nodes,
                                    std::optional<RoutePutResult>* out_result) {
  ScopedRpcTimer _rpc_timer(this, "RoutePut");
  if (out_result == nullptr) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "out_result is null");
  }
  out_result->reset();

  ::umbp::RoutePutRequest req;
  req.set_key(key);
  req.set_node_id(config_.node_id);
  req.set_block_size(block_size);
  FillExcludeNodes(req.mutable_exclude_nodes(), exclude_nodes);

  ::umbp::RoutePutResponse resp;
  const auto status = Call(_rpc_timer, MasterRpcTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->RoutePut(ctx, req, &resp);
  });
  if (!status.ok()) return status;

  switch (resp.outcome()) {
    case ::umbp::ROUTE_PUT_OUTCOME_ROUTED:
      *out_result = RoutePutResult{
          .outcome = RoutePutOutcome::kRouted,
          .node_id = resp.node_id(),
          .peer_address = resp.peer_address(),
          .tier = FromProtoTier(resp.tier()),
          .logical_tier = resp.logical_tier(),
      };
      break;
    case ::umbp::ROUTE_PUT_OUTCOME_ALREADY_EXISTS:
      // Non-nullopt so caller distinguishes dedup from unavailable (= nullopt).
      *out_result = RoutePutResult{.outcome = RoutePutOutcome::kAlreadyExists};
      break;
    case ::umbp::ROUTE_PUT_OUTCOME_UNAVAILABLE:
    default:
      break;  // leave as nullopt
  }
  return grpc::Status::OK;
}

grpc::Status MasterClient::RouteGet(const std::string& key,
                                    const std::unordered_set<std::string>& exclude_nodes,
                                    std::optional<RouteGetResult>* out_result) {
  ScopedRpcTimer _rpc_timer(this, "RouteGet");
  if (out_result == nullptr) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "out_result is null");
  }
  out_result->reset();

  ::umbp::RouteGetRequest req;
  req.set_key(key);
  req.set_node_id(config_.node_id);
  FillExcludeNodes(req.mutable_exclude_nodes(), exclude_nodes);

  ::umbp::RouteGetResponse resp;
  const auto status = Call(_rpc_timer, MasterRpcTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->RouteGet(ctx, req, &resp);
  });
  if (!status.ok()) return status;
  if (!resp.found()) return grpc::Status::OK;

  RouteGetResult r;
  r.node_id = resp.node_id();
  r.tier = FromProtoTier(resp.tier());
  r.size = resp.size();
  r.peer_address = resp.peer_address();
  r.logical_tier = resp.logical_tier();
  *out_result = std::move(r);
  return grpc::Status::OK;
}

grpc::Status MasterClient::BatchRoutePut(const std::vector<std::string>& keys,
                                         const std::vector<uint64_t>& block_sizes,
                                         const std::unordered_set<std::string>& exclude_nodes,
                                         std::vector<std::optional<RoutePutResult>>* out) {
  ScopedRpcTimer _rpc_timer(this, "BatchRoutePut");
  if (out == nullptr) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "out is null");
  }
  out->clear();
  if (keys.size() != block_sizes.size()) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "keys and block_sizes length mismatch");
  }
  ::umbp::BatchRoutePutRequest req;
  req.set_node_id(config_.node_id);
  for (const auto& k : keys) req.add_keys(k);
  for (uint64_t s : block_sizes) req.add_block_sizes(s);
  FillExcludeNodes(req.mutable_exclude_nodes(), exclude_nodes);

  ::umbp::BatchRoutePutResponse resp;
  const auto status = Call(_rpc_timer, MasterRpcTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->BatchRoutePut(ctx, req, &resp);
  });
  if (!status.ok()) return status;

  out->resize(static_cast<size_t>(resp.entries_size()));
  for (int i = 0; i < resp.entries_size(); ++i) {
    const auto& e = resp.entries(i);
    switch (e.outcome()) {
      case ::umbp::ROUTE_PUT_OUTCOME_ROUTED:
        (*out)[i] = RoutePutResult{
            .outcome = RoutePutOutcome::kRouted,
            .node_id = e.node_id(),
            .peer_address = e.peer_address(),
            .tier = FromProtoTier(e.tier()),
            .logical_tier = e.logical_tier(),
        };
        break;
      case ::umbp::ROUTE_PUT_OUTCOME_ALREADY_EXISTS:
        // Non-nullopt so caller distinguishes dedup from unavailable (= nullopt).
        (*out)[i] = RoutePutResult{.outcome = RoutePutOutcome::kAlreadyExists};
        break;
      case ::umbp::ROUTE_PUT_OUTCOME_UNAVAILABLE:
      default:
        break;  // leave as nullopt
    }
  }
  return grpc::Status::OK;
}

grpc::Status MasterClient::BatchRouteGet(const std::vector<std::string>& keys,
                                         const std::unordered_set<std::string>& exclude_nodes,
                                         std::vector<std::optional<RouteGetResult>>* out) {
  ScopedRpcTimer _rpc_timer(this, "BatchRouteGet");
  if (out == nullptr) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "out is null");
  }
  out->clear();
  ::umbp::BatchRouteGetRequest req;
  req.set_node_id(config_.node_id);
  for (const auto& k : keys) req.add_keys(k);
  FillExcludeNodes(req.mutable_exclude_nodes(), exclude_nodes);

  ::umbp::BatchRouteGetResponse resp;
  const auto status = Call(_rpc_timer, MasterRpcTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->BatchRouteGet(ctx, req, &resp);
  });
  if (!status.ok()) return status;

  // Columnar response: node_ref[i] is a 1-based index into resp.nodes()
  // (0 = not found); tier[i] / size[i] are parallel per-key arrays.
  const int n = resp.node_ref_size();
  if (resp.tier_size() != n || resp.size_size() != n ||
      (resp.logical_tier_size() != 0 && resp.logical_tier_size() != n)) {
    return grpc::Status(grpc::StatusCode::INTERNAL,
                        "BatchRouteGet: malformed columnar response (array length mismatch)");
  }
  out->resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const uint32_t node_ref = resp.node_ref(i);
    if (node_ref == 0) continue;  // not found
    if (node_ref > static_cast<uint32_t>(resp.nodes_size())) {
      return grpc::Status(grpc::StatusCode::INTERNAL, "BatchRouteGet: node_ref index out of range");
    }
    const auto& node = resp.nodes(static_cast<int>(node_ref) - 1);
    RouteGetResult r;
    r.node_id = node.node_id();
    r.tier = FromProtoTier(resp.tier(i));
    r.size = resp.size(i);
    r.peer_address = node.peer_address();
    if (resp.logical_tier_size() == n) r.logical_tier = resp.logical_tier(i);
    (*out)[i] = std::move(r);
  }
  return grpc::Status::OK;
}

grpc::Status MasterClient::BatchLookup(const std::vector<std::string>& keys,
                                       std::vector<bool>* out) {
  ScopedRpcTimer _rpc_timer(this, "BatchLookup");
  if (out == nullptr) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "out is null");
  }
  out->clear();

  ::umbp::BatchLookupRequest req;
  req.set_node_id(config_.node_id);
  for (const auto& k : keys) req.add_keys(k);

  ::umbp::BatchLookupResponse resp;
  const auto status = Call(_rpc_timer, MasterRpcTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->BatchLookup(ctx, req, &resp);
  });
  if (!status.ok()) return status;

  out->reserve(static_cast<size_t>(resp.found_size()));
  for (int i = 0; i < resp.found_size(); ++i) out->push_back(resp.found(i));
  return grpc::Status::OK;
}

std::optional<std::vector<EvictionOffer>> MasterClient::GetEvictionCandidates(
    TierType tier, const std::string& logical_tier, uint64_t bytes, uint32_t max_keys) {
  ScopedRpcTimer _rpc_timer(this, "GetEvictionCandidates");
  ::umbp::GetEvictionCandidatesRequest req;
  req.set_node_id(config_.node_id);
  req.set_tier(ToProtoTier(tier));
  req.set_logical_tier(logical_tier);
  req.set_bytes(bytes);
  req.set_max_keys(max_keys);

  ::umbp::GetEvictionCandidatesResponse resp;
  grpc::ClientContext ctx;
  // Eviction does not wait on this (PeerPool::RankedCandidates); past the
  // age a peer still uses, an answer is wasted work.
  ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(3));
  auto status = GetStub(stub_.get())->GetEvictionCandidates(&ctx, req, &resp);
  _rpc_timer.SetStatus(status);
  if (!status.ok()) {
    static std::atomic<uint64_t> failures{0};
    const uint64_t n = failures.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || n % 1000 == 0) {
      MORI_UMBP_WARN("[Client] GetEvictionCandidates failed ({} so far): {}", n,
                     status.error_message());
    }
    return std::nullopt;
  }
  const int n = std::min(resp.keys_size(), resp.sizes_size());
  std::vector<EvictionOffer> out;
  out.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) out.push_back(EvictionOffer{resp.keys(i), resp.sizes(i)});
  return out;
}

void MasterClient::NoteLocalReads(const std::vector<std::string>& keys) {
  // Past kFlushAt distinct keys, ship them now rather than wait out the
  // interval; past kMax (master unreachable) the rest are dropped.
  constexpr size_t kFlushAt = 4096;
  constexpr size_t kMax = 65536;
  if (keys.empty() || !ReportsLocalReads()) return;
  bool flush = false;
  {
    std::lock_guard lock(local_reads_mutex_);
    for (const auto& key : keys) {
      if (local_reads_.size() >= kMax) break;
      local_reads_.insert(key);
    }
    flush = local_reads_.size() >= kFlushAt;
  }
  if (flush) FlushHeartbeat();
}

namespace {
// Auto-flush the heartbeat once this many KvEvents accumulate at the peer, so a
// completed batch of puts becomes visible at the master without the application
// calling FlushHeartbeat().  Defaults to one typical put batch (128 keys).  An
// unset / unparseable value falls back to the default.  An explicit `0`
// disables auto-flush entirely (ADDs then only ship on the heartbeat interval
// or an explicit Flush()); to keep auto-flush enabled but effectively never
// trigger on size, set it to a very large number instead.
size_t AutoFlushEventThreshold() {
  static const size_t v = [] {
    const char* e = std::getenv("UMBP_AUTO_FLUSH_EVENT_THRESHOLD");
    if (e == nullptr) return size_t{128};
    char* end = nullptr;
    unsigned long long n = std::strtoull(e, &end, 10);
    if (end == e) return size_t{128};  // unparseable -> default; 0 passes through as "disabled"
    return static_cast<size_t>(n);
  }();
  return v;
}
}  // namespace

void MasterClient::SetBackendRegistry(BackendRegistry* registry) {
  registry_ = registry;
  const size_t threshold = AutoFlushEventThreshold();
  for (auto* backend : Backends()) {
    backend->SetAutoFlushHook(threshold, [this] { FlushHeartbeat(); });
  }
}

std::vector<MediumBackend*> MasterClient::Backends() const {
  return registry_ == nullptr ? std::vector<MediumBackend*>{} : registry_->All();
}

std::map<TierType, uint64_t> MasterClient::OwnedKeyCountsByTier() const {
  std::map<TierType, uint64_t> counts;
  for (auto* backend : Backends()) counts[backend->Tier()] += backend->OwnedKeyCount();
  return counts;
}

bool MasterClient::ClearFullSync() {
  std::lock_guard send_lock(hb_send_mutex_);
  if (!registered_) return false;

  ::umbp::HeartbeatRequest req;
  FillHeartbeatLocked(/*is_full_sync=*/true, &req);
  {
    std::lock_guard state_lock(hb_state_mutex_);
    hb_last_sent_seq_ = next_bundle_seq_ - 1;
    req.set_delta_seq_baseline(hb_last_sent_seq_);
  }
  // No bundles: ReplaceNodeLocations({}) drops every prior placement for this node.

  ::umbp::HeartbeatResponse resp;
  // No other call goes on while this one waits, so not for a master that is known not to answer.
  const grpc::Status status =
      master_silent_ ? grpc::Status(grpc::StatusCode::UNAVAILABLE, "the master does not answer")
                     : SendHeartbeatRpcLocked(req, &resp);
  if (!status.ok()) {
    MORI_UMBP_WARN("[Client] Clear full-sync RPC failed: {}", status.error_message());
    // The first heartbeat to get through carries all this node holds, and so
    // tells the master of the clear as well.
    heartbeat_failed_ = external_kv_cleared_ = true;
    std::lock_guard state_lock(hb_state_mutex_);
    full_sync_pending_ = true;
  }
  // Either way no key stored from here on can go missing at the master, so
  // writes do not wait for one that may stay away.
  auto backends = Backends();
  for (auto* backend : backends) backend->ClearFullSyncAcked();
  if (!status.ok() || reregister_) FlushHeartbeat();
  if (!status.ok()) return false;
  if (reregister_ && !start_over_) return true;  // a master that lost this node lost all it held

  auto external_status = RevokeAllExternalKvBlocksForNode(config_.node_id);
  external_kv_cleared_ = !external_status.ok();
  if (external_kv_cleared_) {
    MORI_UMBP_WARN("[Client] Clear external KV revoke failed: {}", external_status.error_message());
    return false;
  }
  if (!backends.empty()) {
    MORI_UMBP_INFO("[Client] Clear full-sync acked by master; writes re-enabled on {} backend(s)",
                   backends.size());
  }
  return true;
}

void MasterClient::StartHeartbeat() {
  if (!registered_) {
    MORI_UMBP_WARN("[Client] StartHeartbeat ignored: not registered");
    return;
  }
  if (heartbeat_running_) return;
  heartbeat_running_ = true;
  try {
    heartbeat_thread_ = std::thread(&MasterClient::HeartbeatLoop, this);
  } catch (const std::system_error& e) {
    heartbeat_running_ = false;
    MORI_UMBP_ERROR("[Client] Failed to start heartbeat thread: {}", e.what());
    return;
  }
  MORI_UMBP_INFO("[Client] Heartbeat thread started (interval={}ms)", heartbeat_interval_ms_);
}

void MasterClient::StopHeartbeat() {
  if (!heartbeat_running_) return;
  {
    std::lock_guard lock(hb_cv_mutex_);
    heartbeat_running_ = false;
  }
  hb_cv_.notify_one();
  if (heartbeat_thread_.joinable()) heartbeat_thread_.join();
  {
    // What is left to tell the master is not worth another timeout then.
    std::lock_guard send_lock(hb_send_mutex_);
    if (heartbeat_failed_) master_silent_ = true;
  }
  MORI_UMBP_INFO("[Client] Heartbeat thread stopped");
}

void MasterClient::FlushHeartbeat() {
  if (!heartbeat_running_) return;
  {
    std::lock_guard lock(hb_cv_mutex_);
    flush_requested_ = true;
  }
  hb_cv_.notify_one();
}

void MasterClient::HeartbeatLoop() {
  using Clock = std::chrono::steady_clock;
  using std::chrono::milliseconds;
  auto due = Clock::now() + milliseconds(heartbeat_interval_ms_);
  milliseconds retry = kHeartbeatRetry;
  std::optional<Clock::time_point> failing_since;
  Clock::time_point next_warning;
  ConnectionWatch connection(*channel_);
  while (heartbeat_running_) {
    {
      std::unique_lock lock(hb_cv_mutex_);
      // Between failures the pauses below apply, however much there is to report.
      const auto flush = [&] { return flush_requested_ && !failing_since.has_value(); };
      hb_cv_.wait_for(lock, std::min<Clock::duration>(due - Clock::now(), ConnectionWatch::kPeriod),
                      [&] { return !heartbeat_running_ || flush(); });
      if (!heartbeat_running_) break;
      if (flush()) due = Clock::now();
    }
    // The connection breaks the moment the master's process ends.  A node that
    // asks from then on finds the next master once it is up, not an interval
    // later.  Looked at without the lock, which puts take to ask for a flush.
    if (!connection.Lost() && Clock::now() < due) continue;
    flush_requested_ = false;  // ahead of what it was asked for

    // Wait for the connection instead of looking at it again later: unless
    // something waits, gRPC may take seconds to notice that one was made.
    channel_->WaitForConnected(std::chrono::system_clock::now() + kHeartbeatRetry);
    const grpc::Status status = SendHeartbeatOnce();
    const auto now = Clock::now();
    const milliseconds interval(heartbeat_interval_ms_);
    if (status.ok()) {
      if (failing_since.has_value()) {
        MORI_UMBP_WARN("[Client] The master answers node {} again after {} ms", config_.node_id,
                       std::chrono::duration_cast<milliseconds>(now - *failing_since).count());
        failing_since.reset();
      }
      retry = kHeartbeatRetry;
      due = now + interval;
      continue;
    }
    if (!failing_since.has_value()) failing_since = next_warning = now;
    if (now >= next_warning) {
      MORI_UMBP_WARN("[Client] Heartbeat failed: node_id={}, error={}; trying again until it works",
                     config_.node_id, status.error_message());
      next_warning = now + kHeartbeatWarningInterval;
    }
    if (channel_->GetState(/*try_to_connect=*/false) != GRPC_CHANNEL_READY) {
      due = now;  // nobody there: the wait for a connection is the pause
      continue;
    }
    // The master is up but slow, or refuses the message: give it longer each time.
    due = now + std::min(retry, interval);
    retry = std::min(retry * 2, interval);
  }
}

std::map<TierType, TierCapacity> MasterClient::SnapshotAndCacheTierCapacities() {
  std::map<TierType, TierCapacity> caps;
  bool have_live = false;
  for (auto* backend : Backends()) {
    auto backend_cap = backend->Capacity();
    if (aggregate_backend_capacities_) {
      backend_cap.max_allocatable_bytes =
          backend_cap.max_allocatable_bytes == 0
              ? backend_cap.available_bytes
              : std::min(backend_cap.max_allocatable_bytes, backend_cap.available_bytes);
    }
    auto [it, inserted] = caps.try_emplace(backend->Tier(), backend_cap);
    if (!inserted && aggregate_backend_capacities_) {
      it->second.total_bytes = SaturatingAdd(it->second.total_bytes, backend_cap.total_bytes);
      it->second.available_bytes =
          SaturatingAdd(it->second.available_bytes, backend_cap.available_bytes);
      it->second.max_allocatable_bytes =
          std::max(it->second.max_allocatable_bytes, backend_cap.max_allocatable_bytes);
      it->second.object_limit_bytes =
          std::max(it->second.object_limit_bytes, backend_cap.object_limit_bytes);
    }
    have_live = true;
  }
  std::lock_guard lock(caps_mutex_);
  if (!have_live) return current_capacities_;
  // Fill tiers we have no live source for from the cached snapshot.
  for (auto& [t, c] : current_capacities_) {
    if (caps.find(t) == caps.end()) caps[t] = c;
  }
  current_capacities_ = caps;
  return caps;
}

grpc::Status MasterClient::SendHeartbeatOnce() {
  std::lock_guard send_lock(hb_send_mutex_);
  if (!registered_) {
    return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "node is not registered");
  }
  const auto send = [this]() -> grpc::Status {
    // Ask before sending after a failure.  A keepalive learns at little cost
    // whether the master is back, whether it still has this node, and which
    // bundles it had applied although their answer was lost: sending those
    // again would look like a gap.
    if (heartbeat_failed_) {
      const grpc::Status status = SendDeltaHeartbeatLocked(/*with_bundles=*/false);
      if (!status.ok()) {
        LimitBacklogLocked();
        return status;
      }
    }
    // The second pass is for a master that turns out to have lost this node:
    // it hears of the node and its keys now, not an interval later.
    for (int pass = 0; pass < 2; ++pass) {
      if (reregister_) {
        const grpc::Status status = ReregisterLocked();
        if (!status.ok()) return status;
      }
      bool full_sync;
      {
        std::lock_guard state_lock(hb_state_mutex_);
        full_sync = full_sync_pending_;
      }
      const grpc::Status status =
          full_sync ? SendFullSyncHeartbeatLocked() : SendDeltaHeartbeatLocked(true);
      if (!status.ok() || !reregister_ || !heartbeat_running_) return status;
    }
    return grpc::Status(grpc::StatusCode::ABORTED, "the master lost this node again");
  };
  const grpc::Status status = send();
  heartbeat_failed_ = !status.ok();
  if (status.ok() && external_kv_cleared_) {
    external_kv_cleared_ = !RevokeAllExternalKvBlocksForNode(config_.node_id).ok();
  }
  return status;
}

void MasterClient::FillHeartbeatLocked(bool is_full_sync, ::umbp::HeartbeatRequest* req) {
  req->set_node_id(config_.node_id);
  req->set_is_full_sync(is_full_sync);
  FillTierCapacities(req->mutable_tier_capacities(), SnapshotAndCacheTierCapacities());
  if (supports_logical_tiers_ && peer_pool_ != nullptr) {
    FillLogicalTierCapacities(req->mutable_logical_tier_capacities(),
                              peer_pool_->LogicalTierCapacities());
  }
  FillTierKvCounts(req->mutable_tier_kv_counts(), OwnedKeyCountsByTier());
}

std::vector<KvEvent> MasterClient::DrainEvents() {
  return supports_logical_tiers_ && peer_pool_ != nullptr ? peer_pool_->DrainPendingEvents()
                                                          : DrainAllBackends(Backends());
}

std::vector<KvEvent> MasterClient::SnapshotOwnedKeys() {
  return supports_logical_tiers_ && peer_pool_ != nullptr
             ? peer_pool_->SnapshotOwnedKeysForFullSync()
             : SnapshotAllBackendsForFullSync(Backends());
}

void MasterClient::QueueBundlesLocked(std::vector<KvEvent> events) {
  const size_t per_bundle = HeartbeatEventsPerBundle();
  for (size_t begin = 0; begin < events.size(); begin += per_bundle) {
    const size_t end = std::min(events.size(), begin + per_bundle);
    EventBundle bundle;
    bundle.seq = next_bundle_seq_++;
    bundle.events.reserve(end - begin);
    std::move(events.begin() + begin, events.begin() + end, std::back_inserter(bundle.events));
    outbox_.push_back(std::move(bundle));
  }
}

grpc::Status MasterClient::SendFullSyncHeartbeatLocked() {
  ::umbp::HeartbeatRequest req;
  FillHeartbeatLocked(/*is_full_sync=*/true, &req);

  EventBundle snapshot;
  {
    std::lock_guard state_lock(hb_state_mutex_);
    full_sync_pending_ = true;  // until the master has it
    snapshot.seq = hb_last_sent_seq_ = next_bundle_seq_ - 1;
    req.set_delta_seq_baseline(snapshot.seq);
  }
  snapshot.events = SnapshotOwnedKeys();
  FillBundle(req.add_bundles(), snapshot, supports_logical_tiers_);

  ::umbp::HeartbeatResponse resp;
  const grpc::Status status = SendHeartbeatRpcLocked(req, &resp);
  if (!status.ok()) {
    // It may never get through: it is one message with one deadline, however
    // many keys.  Starting over reports the same keys in bounded pieces.
    if (status.error_code() != grpc::StatusCode::UNAVAILABLE) reregister_ = start_over_ = true;
  } else if (!reregister_) {
    std::lock_guard state_lock(hb_state_mutex_);
    full_sync_pending_ = false;
  }
  return status;
}

void MasterClient::LimitBacklogLocked() {
  size_t owned = 0;
  for (const auto& [tier, count] : OwnedKeyCountsByTier()) owned += count;
  auto events = DrainEvents();
  if (reregister_) return;  // reports what is held by then, not how it came about
  std::lock_guard state_lock(hb_state_mutex_);
  QueueBundlesLocked(std::move(events));
  size_t queued = 0;
  for (const auto& bundle : outbox_) queued += bundle.events.size();
  if (queued <= owned + HeartbeatEventsPerBundle()) return;
  outbox_.clear();
  reregister_ = start_over_ = true;
}

grpc::Status MasterClient::SendDeltaHeartbeatLocked(bool with_bundles) {
  ::umbp::HeartbeatRequest req;
  FillHeartbeatLocked(/*is_full_sync=*/false, &req);
  if (with_bundles) {
    // Drain every owned-location source (DRAM allocator + SSD manager) and
    // concat under ONE monotonic seq — never one seq per source, which would
    // break ack / seq-gap full-sync recovery.
    auto new_events = DrainEvents();
    std::lock_guard state_lock(hb_state_mutex_);
    QueueBundlesLocked(std::move(new_events));
    size_t added = 0;
    for (const auto& bundle : outbox_) {
      if (bundle.seq <= hb_last_acked_seq_) continue;
      if (added >= HeartbeatMaxBundlesPerRpc()) break;
      FillBundle(req.add_bundles(), bundle, supports_logical_tiers_);
      hb_last_sent_seq_ = std::max(hb_last_sent_seq_, bundle.seq);
      ++added;
    }
  }

  ::umbp::HeartbeatResponse resp;
  const grpc::Status status = SendHeartbeatRpcLocked(req, &resp);
  // Recover from a master-reported seq gap within the same tick.
  if (status.ok() && !reregister_ && resp.request_full_sync()) return SendFullSyncHeartbeatLocked();
  return status;
}

grpc::Status MasterClient::SendHeartbeatRpcLocked(::umbp::HeartbeatRequest& req,
                                                  ::umbp::HeartbeatResponse* resp) {
  req.set_peer_driven_eviction(peer_driven_requested_);
  std::unordered_set<std::string> reads;
  {
    std::lock_guard lock(local_reads_mutex_);
    reads.swap(local_reads_);
  }
  req.mutable_local_reads()->Reserve(static_cast<int>(reads.size()));
  while (!reads.empty()) req.add_local_reads(std::move(reads.extract(reads.begin()).value()));
  grpc::ClientContext ctx;
  SetHeartbeatDeadline(&ctx);
  grpc::Status status;
  {
    ScopedRpcTimer _rpc_timer(this, "Heartbeat");
    status = GetStub(stub_.get())->Heartbeat(&ctx, req, resp);
    _rpc_timer.SetStatus(status);
  }
  if (!status.ok()) {
    // One full of keys may miss its deadline at a master that is merely busy.
    if (status.error_code() == grpc::StatusCode::UNAVAILABLE ||
        (NoAnswer(status) && req.bundles().empty())) {
      SetMasterSilent(status);
    }
    return status;
  }
  if (resp->status() == ::umbp::CLIENT_STATUS_UNKNOWN) {
    MORI_UMBP_WARN("[Client] The master has no record of node {}", config_.node_id);
    reregister_ = true;
    start_over_ = false;
    return status;
  }
  // Not before it knows this node again: until then it would place this node's
  // puts elsewhere, or nowhere.
  master_silent_ = false;
  bool more_pending = false;
  bool made_progress = false;
  {
    std::lock_guard state_lock(hb_state_mutex_);
    const uint64_t previous_ack = hb_last_acked_seq_;
    // Whatever it says, it has not what was not sent yet, and will find the gap.
    hb_last_acked_seq_ =
        std::max(hb_last_acked_seq_, std::min(resp->acked_seq(), hb_last_sent_seq_));
    made_progress = hb_last_acked_seq_ > previous_ack;
    while (!outbox_.empty() && outbox_.front().seq <= hb_last_acked_seq_) {
      outbox_.pop_front();
    }
    more_pending = !outbox_.empty();
  }
  // Drain a bounded backlog immediately in consecutive RPCs instead of paying
  // one heartbeat interval per chunk. Each RPC remains independently bounded.
  if (more_pending && made_progress && heartbeat_running_) {
    flush_requested_ = true;
    hb_cv_.notify_one();
  }
  return status;
}

// ---------------------------------------------------------------------------
//  Client-side metrics: buffering API
// ---------------------------------------------------------------------------

namespace {
// Build a stable per-series key as "name|k1=v1|k2=v2...".  Pre-reserve the
// final length so the per-Observe hot path does at most one allocation —
// repeated += without reserve costs ~2 reallocs + memcpy on a typical
// 65-char rpc-latency key, which adds up at 100k RPC/s.
std::string MetricKey(const std::string& name, const MasterClient::Labels& labels) {
  std::size_t needed = name.size();
  for (const auto& [k, v] : labels) {
    needed += 2 + k.size() + v.size();  // '|' + k + '=' + v
  }
  std::string key;
  key.reserve(needed);
  key.append(name);
  for (const auto& [k, v] : labels) {
    key.push_back('|');
    key.append(k);
    key.push_back('=');
    key.append(v);
  }
  return key;
}
}  // namespace

void MasterClient::AddCounter(std::string name, std::string help, Labels labels, double delta) {
  std::lock_guard lock(metrics_mutex_);
  auto key = MetricKey(name, labels);
  auto& s = pending_counters_[key];
  s.name = std::move(name);
  s.help = std::move(help);
  s.labels = std::move(labels);
  s.value += delta;
}

void MasterClient::SetGauge(std::string name, std::string help, Labels labels, double value) {
  std::lock_guard lock(metrics_mutex_);
  auto key = MetricKey(name, labels);
  auto& s = pending_gauges_[key];
  s.name = std::move(name);
  s.help = std::move(help);
  s.labels = std::move(labels);
  s.value = value;
}

void MasterClient::Observe(std::string name, std::string help, Labels labels,
                           const std::vector<double>& bounds, double value) {
  std::lock_guard lock(metrics_mutex_);
  auto key = MetricKey(name, labels);
  auto [it, inserted] = pending_histogram_aggregates_.try_emplace(std::move(key));
  auto& h = it->second;
  if (inserted) {
    // Series-cardinality cap.  Bounds the map by # distinct (name, labels)
    // series, not by QPS — hitting it indicates a label-cardinality leak.
    if (pending_histogram_aggregates_.size() > pending_histogram_series_cap_) {
      pending_histogram_aggregates_.erase(it);
      metrics_dropped_count_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    h.name = std::move(name);
    h.help = std::move(help);
    h.labels = std::move(labels);
    h.bounds = bounds;
    h.bucket_counts.assign(bounds.size(), 0);
  } else if (h.bounds.size() != bounds.size() && !h.warned_mismatch) {
    // Per-accumulator dedup: each series may warn once on its own bounds
    // mismatch.  A process-wide once_flag would silence every other series
    // after the first WARN, defeating the point of surfacing the bug.
    h.warned_mismatch = true;
    MORI_UMBP_WARN("[Client] Observe: bounds mismatch on '{}' — first write wins", h.name);
  }
  // Cumulative bucket increments — every bucket whose upper bound is >= value
  // gets +1.  Mirrors MetricsServer::observe() so master merge is a plain
  // per-bucket add (no encoding conversion).
  for (std::size_t i = 0; i < h.bounds.size(); ++i) {
    if (value <= h.bounds[i]) ++h.bucket_counts[i];
  }
  ++h.count;
  h.sum += value;
}

void MasterClient::RecordRpcLatency(std::string_view method, bool ok, double seconds) {
  // Short-circuit on Python read-only clients (never registered) and during
  // teardown after StopMetricsReporting().  Avoids unbounded buffer growth
  // and any UAF window after the flush thread joins.
  if (!metrics_running_.load(std::memory_order_relaxed)) return;
  // Built once per process: avoids constructing a 14-double vector on every
  // monitored RPC.  Observe takes bounds by const-ref so this is alloc-free.
  static const std::vector<double> kBounds(std::begin(kMasterClientRpcLatencyBucketsArr),
                                           std::end(kMasterClientRpcLatencyBucketsArr));
  Labels labels = {{"rpc", std::string(method)}, {"status", ok ? "ok" : "error"}};
  Observe(MORI_UMBP_METRIC_MASTER_CLIENT_RPC_LATENCY,
          MORI_UMBP_METRIC_MASTER_CLIENT_RPC_LATENCY_HELP, std::move(labels), kBounds, seconds);
}

void MasterClient::RecordRpcError(std::string_view method, std::string_view code) {
  if (!metrics_running_.load(std::memory_order_relaxed)) return;
  Labels labels = {{"rpc", std::string(method)}, {"code", std::string(code)}};
  AddCounter(MORI_UMBP_METRIC_MASTER_CLIENT_RPC_ERRORS_TOTAL,
             MORI_UMBP_METRIC_MASTER_CLIENT_RPC_ERRORS_TOTAL_HELP, std::move(labels), 1.0);
}

void MasterClient::AddMetricsProvider(std::function<void()> provider) {
  // Reject late registration: MetricsLoop reads metrics_providers_ lock-free, so
  // adding after the thread starts would race the reader (see header).
  if (metrics_running_.load(std::memory_order_relaxed)) {
    MORI_UMBP_ERROR(
        "[Client] AddMetricsProvider called after the metrics thread started; ignoring "
        "(providers must be registered before RegisterSelf)");
    return;
  }
  if (provider) metrics_providers_.push_back(std::move(provider));
}

void MasterClient::StartMetricsReporting() {
  if (!registered_) return;
  if (metrics_running_) return;
  metrics_running_ = true;
  try {
    metrics_thread_ = std::thread(&MasterClient::MetricsLoop, this);
  } catch (const std::system_error& e) {
    metrics_running_ = false;
    MORI_UMBP_ERROR("[Client] Failed to start metrics thread: {}", e.what());
    return;
  }
  MORI_UMBP_INFO("[Client] Metrics reporting thread started (interval={}ms)", metrics_interval_ms_);
}

void MasterClient::StopMetricsReporting() {
  if (!metrics_running_) return;
  metrics_running_ = false;
  metrics_cv_.notify_one();
  if (metrics_thread_.joinable()) metrics_thread_.join();
  MORI_UMBP_INFO("[Client] Metrics reporting thread stopped");
}

void MasterClient::MetricsLoop() {
  while (metrics_running_) {
    {
      std::unique_lock lock(metrics_cv_mutex_);
      metrics_cv_.wait_for(lock, std::chrono::milliseconds(metrics_interval_ms_),
                           [this] { return !metrics_running_.load(); });
    }
    if (!metrics_running_) break;
    FlushMetricsOnce();
  }
  // Final flush: ship the last sub-interval of provider deltas before the
  // thread exits.  PoolClient::Shutdown calls StopMetricsReporting() BEFORE
  // UnregisterSelf, so the master is still reachable here; without this final
  // flush the last (<metrics_interval_ms_) of every component's counter deltas
  // would be dropped at shutdown.
  FlushMetricsOnce();
}

void MasterClient::FlushMetricsOnce() {
  if (master_silent_) return;  // they add up until it answers; the report before was lost
  // Let registered providers publish their latest counters/gauges into the
  // pending buffers BEFORE we swap them out.  Runs in the metrics thread (no
  // extra thread); providers are set before the thread starts.
  for (const auto& provider : metrics_providers_) {
    if (provider) provider();
  }

  std::unordered_map<std::string, PendingSample> counters;
  std::unordered_map<std::string, PendingSample> gauges;
  std::unordered_map<std::string, HistogramAccumulator> histogram_aggregates;
  {
    std::lock_guard lock(metrics_mutex_);
    counters.swap(pending_counters_);
    gauges.swap(pending_gauges_);
    histogram_aggregates.swap(pending_histogram_aggregates_);
  }
  auto dropped_delta = metrics_dropped_count_.exchange(0, std::memory_order_relaxed);
  if (counters.empty() && gauges.empty() && histogram_aggregates.empty() && dropped_delta == 0)
    return;

  ::umbp::ReportMetricsRequest req;
  req.set_node_id(config_.node_id);

  for (const auto& [key, s] : counters) {
    auto* sample = req.add_metrics();
    sample->set_name(s.name);
    sample->set_help(s.help);
    for (const auto& [k, v] : s.labels) {
      auto* l = sample->add_labels();
      l->set_name(k);
      l->set_value(v);
    }
    sample->set_counter_delta(s.value);
  }
  for (const auto& [key, s] : gauges) {
    auto* sample = req.add_metrics();
    sample->set_name(s.name);
    sample->set_help(s.help);
    for (const auto& [k, v] : s.labels) {
      auto* l = sample->add_labels();
      l->set_name(k);
      l->set_value(v);
    }
    sample->set_gauge_value(s.value);
  }
  for (const auto& [key, h] : histogram_aggregates) {
    auto* sample = req.add_metrics();
    sample->set_name(h.name);
    sample->set_help(h.help);
    for (const auto& [k, v] : h.labels) {
      auto* l = sample->add_labels();
      l->set_name(k);
      l->set_value(v);
    }
    auto* agg = sample->mutable_histogram_aggregate();
    for (double b : h.bounds) agg->add_bounds(b);
    for (uint64_t c : h.bucket_counts) agg->add_bucket_counts(c);
    agg->set_count(h.count);
    agg->set_sum(h.sum);
  }
  if (dropped_delta > 0) {
    auto* sample = req.add_metrics();
    sample->set_name(MORI_UMBP_METRIC_MASTER_CLIENT_METRICS_DROPPED_TOTAL);
    sample->set_help(MORI_UMBP_METRIC_MASTER_CLIENT_METRICS_DROPPED_TOTAL_HELP);
    sample->set_counter_delta(static_cast<double>(dropped_delta));
  }

  ::umbp::ReportMetricsResponse resp;
  grpc::ClientContext ctx;
  ctx.set_deadline(std::chrono::system_clock::now() +
                   std::chrono::milliseconds(RpcShutdownTimeoutMs()));
  auto status = GetStub(stub_.get())->ReportMetrics(&ctx, req, &resp);
  if (!status.ok()) {
    MORI_UMBP_WARN("[Client] ReportMetrics RPC failed: node_id={}, error={}", config_.node_id,
                   status.error_message());
  }
}

grpc::Status MasterClient::ReportExternalKvBlocks(const std::string& node_id,
                                                  const std::vector<std::string>& hashes,
                                                  TierType tier) {
  if (external_kv_cleared_ && node_id == config_.node_id) {
    return grpc::Status(grpc::StatusCode::UNAVAILABLE, "the master still has what was cleared");
  }
  ScopedRpcTimer _rpc_timer(this, "ReportExternalKvBlocks");
  ::umbp::ReportExternalKvBlocksRequest req;
  req.set_node_id(node_id);
  req.set_tier(ToProtoTier(tier));
  for (const auto& hash : hashes) req.add_hashes(hash);

  ::umbp::ReportExternalKvBlocksResponse resp;
  const auto status = Call(_rpc_timer, RpcShutdownTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->ReportExternalKvBlocks(ctx, req, &resp);
  });
  return status;
}

grpc::Status MasterClient::RevokeExternalKvBlocks(const std::string& node_id,
                                                  const std::vector<std::string>& hashes,
                                                  TierType tier) {
  ScopedRpcTimer _rpc_timer(this, "RevokeExternalKvBlocks");
  ::umbp::RevokeExternalKvBlocksRequest req;
  req.set_node_id(node_id);
  req.set_tier(ToProtoTier(tier));
  for (const auto& hash : hashes) req.add_hashes(hash);

  ::umbp::RevokeExternalKvBlocksResponse resp;
  const auto status = Call(_rpc_timer, RpcShutdownTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->RevokeExternalKvBlocks(ctx, req, &resp);
  });
  return status;
}

grpc::Status MasterClient::RevokeAllExternalKvBlocksAtTier(const std::string& node_id,
                                                           TierType tier) {
  ScopedRpcTimer _rpc_timer(this, "RevokeAllExternalKvBlocksAtTier");
  ::umbp::RevokeAllExternalKvBlocksAtTierRequest req;
  req.set_node_id(node_id);
  req.set_tier(ToProtoTier(tier));

  ::umbp::RevokeAllExternalKvBlocksAtTierResponse resp;
  const auto status = Call(_rpc_timer, RpcShutdownTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->RevokeAllExternalKvBlocksAtTier(ctx, req, &resp);
  });
  return status;
}

grpc::Status MasterClient::RevokeAllExternalKvBlocksForNode(const std::string& node_id) {
  ScopedRpcTimer _rpc_timer(this, "RevokeAllExternalKvBlocksForNode");
  ::umbp::RevokeAllExternalKvBlocksForNodeRequest req;
  req.set_node_id(node_id);

  ::umbp::RevokeAllExternalKvBlocksForNodeResponse resp;
  const auto status = Call(_rpc_timer, RpcShutdownTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->RevokeAllExternalKvBlocksForNode(ctx, req, &resp);
  });
  return status;
}

grpc::Status MasterClient::MatchExternalKv(const std::vector<std::string>& hashes,
                                           std::vector<ExternalKvNodeMatch>* out_matches,
                                           bool count_as_hit) {
  ScopedRpcTimer _rpc_timer(this, "MatchExternalKv");
  ::umbp::MatchExternalKvRequest req;
  for (const auto& h : hashes) req.add_hashes(h);
  req.set_count_as_hit(count_as_hit);
  ::umbp::MatchExternalKvResponse resp;
  const auto status = Call(_rpc_timer, MasterRpcTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->MatchExternalKv(ctx, req, &resp);
  });
  if (!status.ok()) return status;
  if (out_matches != nullptr) {
    for (const auto& m : resp.matches()) {
      ExternalKvNodeMatch out;
      out.node_id = m.node_id();
      out.peer_address = m.peer_address();
      for (const auto& bucket : m.hashes_by_tier()) {
        auto& vec = out.hashes_by_tier[FromProtoTier(bucket.tier())];
        vec.assign(bucket.hashes().begin(), bucket.hashes().end());
      }
      out_matches->push_back(std::move(out));
    }
  }
  return grpc::Status::OK;
}

grpc::Status MasterClient::GetExternalKvHitCounts(
    const std::vector<std::string>& hashes, std::vector<ExternalKvHitCountEntry>* out_entries) {
  ScopedRpcTimer _rpc_timer(this, "GetExternalKvHitCounts");
  ::umbp::GetExternalKvHitCountsRequest req;
  for (const auto& h : hashes) req.add_hashes(h);
  ::umbp::GetExternalKvHitCountsResponse resp;
  const auto status = Call(_rpc_timer, MasterRpcTimeoutMs(), [&](grpc::ClientContext* ctx) {
    return GetStub(stub_.get())->GetExternalKvHitCounts(ctx, req, &resp);
  });
  if (!status.ok()) return status;
  if (out_entries != nullptr) {
    out_entries->clear();
    out_entries->reserve(static_cast<size_t>(resp.entries_size()));
    for (const auto& entry : resp.entries()) {
      ExternalKvHitCountEntry out;
      out.hash = entry.hash();
      out.hit_count_total = entry.hit_count_total();
      out_entries->push_back(std::move(out));
    }
  }
  return grpc::Status::OK;
}

}  // namespace mori::umbp
