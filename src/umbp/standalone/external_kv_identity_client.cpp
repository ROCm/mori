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
#include "umbp/standalone/external_kv_identity_client.h"

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <chrono>
#include <utility>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/connection_watch.h"
#include "umbp/common/grpc_limits.h"
#include "umbp/distributed/master/external_kv_rpc.h"
#include "umbp/distributed/master/master_client.h"
#include "umbp/distributed/tier_proto.h"

namespace mori::umbp::standalone {
namespace {

::umbp::UMBPMaster::Stub* Stub(void* ptr) { return static_cast<::umbp::UMBPMaster::Stub*>(ptr); }

void SetDeadline(grpc::ClientContext* ctx, int timeout_ms = MasterClient::RpcShutdownTimeoutMs()) {
  ctx->set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
}

}  // namespace

ExternalKvIdentityClient::ExternalKvIdentityClient(Config config)
    : config_(std::move(config)),
      stub_(nullptr, [](void* p) { delete static_cast<::umbp::UMBPMaster::Stub*>(p); }) {
  auto channel = grpc::CreateCustomChannel(config_.master_address,
                                           grpc::InsecureChannelCredentials(), MasterChannelArgs());
  channel_ = channel;
  stub_.reset(::umbp::UMBPMaster::NewStub(channel).release());
}

ExternalKvIdentityClient::~ExternalKvIdentityClient() { Stop(); }

bool ExternalKvIdentityClient::Start() {
  if (config_.master_address.empty() || config_.node_id.empty() || config_.node_address.empty()) {
    MORI_UMBP_WARN("[ExternalKvIdentity] invalid config: master/node identity is empty");
    return false;
  }

  {
    std::lock_guard lock(rpc_mu_);
    // What a server before this one had reported goes now, ahead of what others report.
    if (RegisterLocked()) reports_.Restore([this](const auto& change) { return Send(change); });
  }

  running_.store(true);
  heartbeat_thread_ = std::thread(&ExternalKvIdentityClient::HeartbeatLoop, this);
  return true;
}

void ExternalKvIdentityClient::Stop() {
  bool was_running = running_.exchange(false);
  if (was_running) {
    cv_.notify_one();
    if (heartbeat_thread_.joinable()) heartbeat_thread_.join();
  }

  std::lock_guard lock(rpc_mu_);
  UnregisterLocked();
}

bool ExternalKvIdentityClient::RegisterLocked() {
  ::umbp::RegisterClientRequest req;
  req.set_node_id(config_.node_id);
  req.set_node_address(config_.node_address);
  req.set_peer_address(config_.peer_address);
  req.set_engine_desc(config_.engine_desc_bytes.data(), config_.engine_desc_bytes.size());
  for (const auto& tag : config_.tags) req.add_tags(tag);

  ::umbp::RegisterClientResponse resp;
  grpc::ClientContext ctx;
  SetDeadline(&ctx);
  auto status = Stub(stub_.get())->RegisterClient(&ctx, req, &resp);
  const bool known = status.error_code() == grpc::StatusCode::ALREADY_EXISTS;
  if (!NoteAnswer(status) && !known) {
    registered_ = false;
    return false;
  }
  if (resp.heartbeat_interval_ms() > 0) heartbeat_interval_ms_ = resp.heartbeat_interval_ms();
  registered_ = true;
  // What is known can be of a server before this one, which has not revoked it.  A master that
  // knows nothing lacks what others have reported for the id, too, and will not tell them.
  reports_.Lost(/*others_left=*/known);
  if (!known && config_.dropped) config_.dropped();
  MORI_UMBP_INFO("[ExternalKvIdentity] registered node_id={} peer={}", config_.node_id,
                 config_.peer_address);
  return true;
}

void ExternalKvIdentityClient::UnregisterLocked() {
  // A master that does not answer expires this worker by itself.
  if (!Reachable()) return;
  ::umbp::UnregisterClientRequest req;
  req.set_node_id(config_.node_id);
  ::umbp::UnregisterClientResponse resp;
  grpc::ClientContext ctx;
  SetDeadline(&ctx);
  auto status = Stub(stub_.get())->UnregisterClient(&ctx, req, &resp);
  if (!status.ok()) {
    MORI_UMBP_WARN("[ExternalKvIdentity] UnregisterClient failed node_id={} error={}",
                   config_.node_id, status.error_message());
  }
  registered_ = false;
}

bool ExternalKvIdentityClient::SendHeartbeatOnceLocked() {
  if (!registered_) return RegisterLocked();

  ::umbp::HeartbeatRequest req;
  req.set_node_id(config_.node_id);
  req.set_is_full_sync(false);

  ::umbp::HeartbeatResponse resp;
  grpc::ClientContext ctx;
  SetDeadline(&ctx);
  if (!NoteAnswer(Stub(stub_.get())->Heartbeat(&ctx, req, &resp))) return false;
  if (resp.status() == ::umbp::CLIENT_STATUS_UNKNOWN) {
    MORI_UMBP_WARN("[ExternalKvIdentity] master forgot node_id={}, re-registering",
                   config_.node_id);
    registered_ = false;
    return RegisterLocked();
  }
  return true;
}

void ExternalKvIdentityClient::HeartbeatLoop() {
  using Clock = std::chrono::steady_clock;
  using std::chrono::milliseconds;
  constexpr milliseconds kRetry{500};  // after one that got no answer
  auto& channel = *static_cast<grpc::Channel*>(channel_.get());
  ConnectionWatch connection(channel);
  auto due = Clock::now() + milliseconds(heartbeat_interval_ms_);
  while (running_.load()) {
    {
      std::unique_lock lock(cv_mu_);
      cv_.wait_for(lock, std::min(ConnectionWatch::kPeriod, milliseconds(heartbeat_interval_ms_)),
                   [this] { return !running_.load(); });
    }
    if (!running_.load()) break;

    // Before the next one is due there is something to do only if the master went
    // away: a new one is to know this worker as soon as it is up. While there is
    // none, the wait for a connection is the pause between two tries.
    const bool more = answering_ && reports_.Stale();
    if (!connection.Lost() && !more && Clock::now() < due) continue;
    channel.WaitForConnected(std::chrono::system_clock::now() + kRetry);
    std::lock_guard rpc_lock(rpc_mu_);
    const bool arrived = SendHeartbeatOnceLocked();
    const milliseconds interval(heartbeat_interval_ms_);  // another master may want another
    if (arrived) {
      // The rest after another heartbeat, or the master would take the worker for dead.
      const auto until = Clock::now() + interval / 2;
      reports_.Restore(
          [&](const auto& change) { return running_ && Clock::now() < until && Send(change); });
    }
    due = Clock::now() + (answering_ ? interval : std::min(kRetry, interval));
  }
}

bool ExternalKvIdentityClient::NoteAnswer(const grpc::Status& status) {
  if (answering_.exchange(!MasterClient::NoAnswer(status)) && !status.ok() &&
      status.error_code() != grpc::StatusCode::ALREADY_EXISTS) {
    MORI_UMBP_WARN("[ExternalKvIdentity] call to the master failed node_id={} error={}",
                   config_.node_id, status.error_message());
  }
  return status.ok();
}

bool ExternalKvIdentityClient::Send(const ExternalKvReports::Change& change) {
  using Kind = ExternalKvReports::Change::Kind;
  if (!Reachable()) return false;
  const bool arrived = NoteAnswer(TellMaster(Stub(stub_.get()), config_.node_id, change,
                                             [](const char* /*name*/, const auto& rpc) {
                                               grpc::ClientContext ctx;
                                               SetDeadline(&ctx);
                                               return rpc(&ctx);
                                             }));
  if (arrived && config_.dropped &&
      (change.kind == Kind::kRevokeAll || change.kind == Kind::kRevokeTier))
    config_.dropped();
  return arrived;
}

bool ExternalKvIdentityClient::ReportExternalKvBlocks(const std::vector<std::string>& hashes,
                                                      TierType tier) {
  if (hashes.empty()) return true;
  return reports_.Apply({ExternalKvReports::Change::Kind::kReport, hashes, tier},
                        [this](const auto& change) { return Send(change); });
}

bool ExternalKvIdentityClient::RevokeExternalKvBlocks(const std::vector<std::string>& hashes,
                                                      TierType tier) {
  if (hashes.empty()) return true;
  return reports_.Apply({ExternalKvReports::Change::Kind::kRevoke, hashes, tier},
                        [this](const auto& change) { return Send(change); });
}

bool ExternalKvIdentityClient::RevokeAllExternalKvBlocksAtTier(TierType tier) {
  return reports_.Apply({ExternalKvReports::Change::Kind::kRevokeTier, {}, tier},
                        [this](const auto& change) { return Send(change); });
}

std::vector<IUMBPClient::ExternalKvMatch> ExternalKvIdentityClient::MatchExternalKv(
    const std::vector<std::string>& hashes, bool count_as_hit) {
  std::vector<IUMBPClient::ExternalKvMatch> out;
  if (hashes.empty()) return out;
  if (!Reachable()) return out;

  ::umbp::MatchExternalKvRequest req;
  for (const auto& hash : hashes) req.add_hashes(hash);
  req.set_count_as_hit(count_as_hit);
  ::umbp::MatchExternalKvResponse resp;
  grpc::ClientContext ctx;
  SetDeadline(&ctx, MasterClient::MasterRpcTimeoutMs());
  auto status = Stub(stub_.get())->MatchExternalKv(&ctx, req, &resp);
  if (!NoteAnswer(status)) return out;

  out.reserve(resp.matches_size());
  for (const auto& m : resp.matches()) {
    IUMBPClient::ExternalKvMatch match;
    match.node_id = m.node_id();
    match.peer_address = m.peer_address();
    for (const auto& bucket : m.hashes_by_tier()) {
      std::vector<std::string> values(bucket.hashes().begin(), bucket.hashes().end());
      match.hashes_by_tier[TierFromProto(bucket.tier())] = std::move(values);
    }
    out.push_back(std::move(match));
  }
  return out;
}

std::vector<IUMBPClient::ExternalKvHitCountEntry> ExternalKvIdentityClient::GetExternalKvHitCounts(
    const std::vector<std::string>& hashes) {
  std::vector<IUMBPClient::ExternalKvHitCountEntry> out;
  if (hashes.empty()) return out;
  if (!Reachable()) return out;

  ::umbp::GetExternalKvHitCountsRequest req;
  for (const auto& hash : hashes) req.add_hashes(hash);
  ::umbp::GetExternalKvHitCountsResponse resp;
  grpc::ClientContext ctx;
  SetDeadline(&ctx, MasterClient::MasterRpcTimeoutMs());
  auto status = Stub(stub_.get())->GetExternalKvHitCounts(&ctx, req, &resp);
  if (!NoteAnswer(status)) return out;

  out.reserve(resp.entries_size());
  for (const auto& e : resp.entries()) {
    IUMBPClient::ExternalKvHitCountEntry entry;
    entry.hash = e.hash();
    entry.hit_count_total = e.hit_count_total();
    out.push_back(std::move(entry));
  }
  return out;
}

}  // namespace mori::umbp::standalone
