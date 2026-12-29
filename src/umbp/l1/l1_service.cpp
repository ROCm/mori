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
#include "umbp/l1/l1_service.h"

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <chrono>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/grpc_limits.h"
#include "umbp_l1.grpc.pb.h"

namespace mori::umbp::l1 {

namespace {

namespace pb = ::umbp::l1;

// Everything but Attach is slot bookkeeping or a bounded copy.
constexpr std::chrono::seconds kCallDeadline{120};
constexpr std::chrono::seconds kReservationDeadline{90};
// Peer RPCs only probe or acquire/release metadata; they never copy payload.
// Each Fetch window may visit eight peers, then acquire/release one read.
// Bound each control call so one unavailable peer does not consume the caller's
// whole 120-second deadline. Total control time grows with the window count.
constexpr std::chrono::seconds kPeerCallDeadline{2};
// Regions of a read that does not ask for its answer `by_slot`: what a reader
// from before that names at most, and what its reply then has to spell out.
constexpr uint64_t kReadRegions = 8192;

template <typename Response>
void SetStatus(const Status& status, Response* response) {
  response->set_ok(status.ok);
  if (!status.ok) response->set_error(status.error);
}

class L1PoolService final : public pb::UMBPL1Pool::Service {
 public:
  explicit L1PoolService(std::shared_ptr<PoolManager> manager) : manager_(std::move(manager)) {}

  grpc::Status Attach(grpc::ServerContext*, const pb::AttachRequest* request,
                      pb::AttachResponse* response) override {
    ExternalMemory external{request->external_handle(), request->external_offset(),
                            request->external_kind()};
    // A caller that knows nothing of parts sends 0 of 0: the whole pool.
    const PartSpec part{request->part(), std::max<uint32_t>(request->num_parts(), 1)};
    AttachResult result = manager_->Attach(request->pool_id(), request->group(), request->device(),
                                           request->bytes(), external, part);
    SetStatus(result.status, response);
    response->set_handle_kind(result.memory.kind);
    response->set_handle(result.memory.handle);
    response->set_bytes(result.bytes);
    response->set_created(result.created);
    response->set_owner_incarnation(result.incarnation);
    return grpc::Status::OK;
  }

  grpc::Status KeepAttached(grpc::ServerContext* context, const pb::KeepAttachedRequest* request,
                            grpc::ServerWriter<pb::StatusResponse>* writer) override {
    const ExternalMemory external{request->external_handle(), request->external_offset(), {}};
    std::shared_ptr<void> owner = manager_->Own(request->pool_id(), request->part(), external);
    writer->SendInitialMetadata();
    // Looks now and then: a thread that waits inside gRPC slows down the other calls.
    while (!context->IsCancelled()) {
      if (!manager_->Wait(std::chrono::milliseconds(100))) return grpc::Status::OK;
    }
    owner.reset();
    DetachUnowned(request->pool_id(), request->part(), external);
    return grpc::Status::OK;
  }

  grpc::Status BindLayout(grpc::ServerContext*, const pb::BindLayoutRequest* request,
                          pb::StatusResponse* response) override {
    Layout layout;
    layout.num_slots = request->num_slots();
    layout.regions.reserve(request->regions_size());
    for (const pb::Region& region : request->regions()) {
      layout.regions.push_back(Region{region.offset(), region.unit_bytes(), region.identity()});
    }
    SetStatus(manager_->BindLayout(request->pool_id(), layout, request->part()), response);
    response->set_named_layout_version(1);
    return grpc::Status::OK;
  }

  grpc::Status Open(grpc::ServerContext*, const pb::OpenRequest* request,
                    pb::OpenResponse* response) override {
    OpenResult result = manager_->Open(request->pool_id());
    SetStatus(result.status, response);
    response->set_num_slots(result.num_slots);
    response->set_memory_kind(result.memory_kind);
    response->set_owner_incarnation(result.incarnation);
    return grpc::Status::OK;
  }

  grpc::Status Allocate(grpc::ServerContext*, const pb::AllocateRequest* request,
                        pb::AllocateResponse* response) override {
    AllocateResult result =
        manager_->Allocate(request->pool_id(), request->count(), request->min_count());
    SetStatus(result.status, response);
    for (uint32_t slot : result.slots) response->add_slots(slot);
    for (std::string& key : result.evicted_keys) response->add_evicted_keys(std::move(key));
    return grpc::Status::OK;
  }

  grpc::Status Reserve(grpc::ServerContext*, const pb::AllocateRequest* request,
                       pb::AllocateResponse* response) override {
    AllocateResult result =
        manager_->Reserve(request->pool_id(), request->count(), request->min_count());
    SetStatus(result.status, response);
    for (uint32_t slot : result.slots) response->add_slots(slot);
    for (std::string& key : result.evicted_keys) response->add_evicted_keys(std::move(key));
    response->set_reservation(result.reservation);
    for (uint32_t slot : result.pending_slots) response->add_pending_slots(slot);
    return grpc::Status::OK;
  }

  grpc::Status WaitWritable(grpc::ServerContext*, const pb::WaitWritableRequest* request,
                            pb::StatusResponse* response) override {
    std::vector<uint32_t> slots(request->slots().begin(), request->slots().end());
    SetStatus(manager_->WaitWritable(request->pool_id(), request->reservation(), slots,
                                     request->drop_queued()),
              response);
    return grpc::Status::OK;
  }

  grpc::Status Apply(grpc::ServerContext*, const pb::ApplyRequest* request,
                     pb::StatusResponse* response) override {
    if (request->kinds_size() != request->slots_size()) {
      SetStatus(Status::Error("apply: kinds and slots differ in length"), response);
      return grpc::Status::OK;
    }
    std::vector<Op> ops;
    ops.reserve(request->kinds_size());
    int next_key = 0;
    for (int i = 0; i < request->kinds_size(); ++i) {
      Op op;
      op.kind = static_cast<OpKind>(request->kinds(i));
      op.slot = request->slots(i);
      if (op.kind == OpKind::kPublish) {
        if (next_key >= request->keys_size()) {
          SetStatus(Status::Error("apply: a publish has no key"), response);
          return grpc::Status::OK;
        }
        op.key = request->keys(next_key++);
      }
      ops.push_back(std::move(op));
    }
    SetStatus(manager_->Apply(request->pool_id(), ops, request->stamp()), response);
    return grpc::Status::OK;
  }

  grpc::Status Commit(grpc::ServerContext*, const pb::CommitRequest* request,
                      pb::StatusResponse* response) override {
    SetStatus(manager_->Commit(request->pool_id(), request->committed(), request->part()),
              response);
    return grpc::Status::OK;
  }

  grpc::Status Fetch(grpc::ServerContext*, const pb::FetchRequest* request,
                     pb::FetchResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    FetchOptions options;
    options.dst_slots.assign(request->dst_slots().begin(), request->dst_slots().end());
    options.probe_only = request->probe_only();
    FetchResult result = manager_->Fetch(request->pool_id(), keys, options);
    SetStatus(result.status, response);
    response->set_available(result.available);
    for (uint32_t slot : result.slots) response->add_slots(slot);
    for (std::string& key : result.evicted_keys) response->add_evicted_keys(std::move(key));
    response->set_copied_slots(result.copied_slots);
    response->set_copied_bytes(result.copied_bytes);
    response->set_copy_micros(result.copy_micros);
    response->set_completion_unknown(result.completion_unknown);
    return grpc::Status::OK;
  }

  grpc::Status PeerProbe(grpc::ServerContext*, const pb::PeerProbeRequest* request,
                         pb::PeerProbeResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    std::vector<uint64_t> unit_bytes(request->unit_bytes().begin(), request->unit_bytes().end());
    PeerProbeResult result = manager_->Probe(request->group(), keys, unit_bytes, request->layout());
    SetStatus(result.status, response);
    response->set_incarnation(result.incarnation);
    response->set_available(result.available);
    response->set_read_epoch(result.read_epoch);
    response->set_layout(result.layout);
    response->set_max_keys(result.max_keys);
    return grpc::Status::OK;
  }

  grpc::Status PeerHolds(grpc::ServerContext*, const pb::PeerHoldsRequest* request,
                         pb::PeerHoldsResponse* response) override {
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    std::vector<uint64_t> unit_bytes(request->unit_bytes().begin(), request->unit_bytes().end());
    PeerHoldsResult result = manager_->Holds(request->group(), keys, unit_bytes, request->layout(),
                                             request->generation());
    SetStatus(result.status, response);
    for (bool held : result.held) response->add_held(held);
    return grpc::Status::OK;
  }

  grpc::Status AcquireRead(grpc::ServerContext*, const pb::AcquireReadRequest* request,
                           pb::AcquireReadResponse* response) override {
    if (!request->by_slot() &&
        uint64_t(request->keys_size()) * request->unit_bytes_size() > kReadRegions) {
      SetStatus(Status::Error("native L1 read names more regions than its reply may carry"),
                response);
      response->set_incarnation(manager_->Incarnation());
      return grpc::Status::OK;
    }
    PeerReadRequest read;
    read.operation_id = request->operation_id();
    read.expected_incarnation = request->expected_incarnation();
    read.group = request->group();
    read.layout = request->layout();
    read.keys.assign(request->keys().begin(), request->keys().end());
    read.unit_bytes.assign(request->unit_bytes().begin(), request->unit_bytes().end());
    PeerReadResult result = manager_->AcquireRead(read);
    SetStatus(result.status, response);
    response->set_incarnation(result.incarnation);
    response->set_available(result.available);
    response->set_layout(result.layout);
    for (const std::string& handle : result.handles) response->add_handles(handle);
    const auto put = [](const PeerReadRegion& region, uint32_t slot, pb::PeerReadRegion* out) {
      out->set_handle_index(region.handle_index + 1);
      out->set_offset(region.offset + slot * region.bytes);
      out->set_bytes(region.bytes);
    };
    if (!request->by_slot()) {
      response->mutable_regions()->Reserve(result.slots.size() * request->unit_bytes_size());
      for (const PeerReadSlot& key : result.slots)
        for (const PeerReadRegion& region : result.sources[key.source])
          put(region, key.slot, response->add_regions());
      return grpc::Status::OK;
    }
    for (const auto& regions : result.sources) {
      pb::PeerReadSource* source = response->add_sources();
      source->mutable_regions()->Reserve(regions.size());
      for (const PeerReadRegion& region : regions) put(region, 0, source->add_regions());
    }
    response->mutable_key_sources()->Reserve(result.slots.size());
    response->mutable_key_slots()->Reserve(result.slots.size());
    for (const PeerReadSlot& key : result.slots) {
      response->add_key_sources(key.source);
      response->add_key_slots(key.slot);
    }
    return grpc::Status::OK;
  }

  grpc::Status ReleaseRead(grpc::ServerContext*, const pb::ReleaseReadRequest* request,
                           pb::StatusResponse* response) override {
    SetStatus(manager_->ReleaseRead(request->operation_id(), request->expected_incarnation(),
                                    request->drained()),
              response);
    response->set_owner_incarnation(manager_->Incarnation());
    return grpc::Status::OK;
  }

  grpc::Status Clear(grpc::ServerContext*, const pb::PoolRequest* request,
                     pb::StatusResponse* response) override {
    SetStatus(manager_->Clear(request->pool_id()), response);
    return grpc::Status::OK;
  }

  grpc::Status Detach(grpc::ServerContext*, const pb::PoolRequest* request,
                      pb::StatusResponse* response) override {
    if (!request->expected_incarnation().empty() &&
        request->expected_incarnation() != manager_->Incarnation()) {
      SetStatus(Status::Error("detach: owner incarnation changed; old reads may still be active"),
                response);
      return grpc::Status::OK;
    }
    SetStatus(manager_->Detach(request->pool_id()), response);
    return grpc::Status::OK;
  }

  grpc::Status Stats(grpc::ServerContext*, const pb::StatsRequest*,
                     pb::StatsResponse* response) override {
    for (const PoolStats& stats : manager_->Stats()) {
      pb::PoolStats* out = response->add_pools();
      out->set_pool_id(stats.pool_id);
      out->set_group(stats.group);
      out->set_device(stats.device);
      out->set_bytes(stats.bytes);
      out->set_num_slots(stats.num_slots);
      out->set_held(stats.held);
      out->set_cached(stats.cached);
      out->set_vacant(stats.vacant);
      out->set_evicted(stats.evicted);
      out->set_fetched_in_slots(stats.fetched_in_slots);
      out->set_fetched_in_bytes(stats.fetched_in_bytes);
      out->set_served_out_slots(stats.served_out_slots);
      out->set_copy_micros(stats.copy_micros);
      out->set_parts(stats.parts);
      out->set_written_back_slots(stats.written_back_slots);
      out->set_written_ahead_slots(stats.written_ahead_slots);
      out->set_loaded_slots(stats.loaded_slots);
      out->set_lost_slots(stats.lost_slots);
      out->set_dropped_queued_slots(stats.dropped_queued_slots);
      out->set_tier_micros(stats.tier_micros);
      out->set_published_slots(stats.published_slots);
      out->set_offered_slots(stats.offered_slots);
      out->set_unstored_slots(stats.unstored_slots);
      out->set_store_released_slots(stats.store_released_slots);
      out->set_store_dropped_held_slots(stats.store_dropped_held_slots);
      out->set_store_dropped_keys(stats.store_dropped_keys);
      out->set_peer_held_ahead_slots(stats.peer_held_ahead_slots);
      out->set_peer_held_evictions(stats.peer_held_evictions);
      out->set_peer_holds_calls(stats.peer_holds_calls);
      out->set_peer_holds_keys(stats.peer_holds_keys);
      out->set_master_asked_keys(stats.master_asked_keys);
      out->set_left_to_peer_slots(stats.left_to_peer_slots);
      out->set_left_to_peer_evictions(stats.left_to_peer_evictions);
      out->set_taken_back_slots(stats.taken_back_slots);
    }
    return grpc::Status::OK;
  }

 private:
  // Of a process that has gone. Not before the reads of other nodes are through.
  void DetachUnowned(const std::string& pool_id, uint32_t part, const ExternalMemory& external) {
    using Clock = std::chrono::steady_clock;
    const auto since = Clock::now();
    auto told = since;
    while (true) {
      const Status status = manager_->DetachUnowned(pool_id, part, external);
      if (status.ok || !manager_->Wait(std::chrono::seconds(1))) return;
      const auto now = Clock::now();
      if (now - told < std::chrono::minutes(1)) continue;
      told = now;
      MORI_UMBP_WARN(
          "[L1Pool] pool={} is still in use {} s after its process ended, and so is its GPU "
          "memory, until that is over or this server restarts: {}",
          pool_id, std::chrono::duration_cast<std::chrono::seconds>(now - since).count(),
          status.error);
    }
  }

  std::shared_ptr<PoolManager> manager_;
};

Status FromGrpc(const grpc::Status& status) {
  if (status.ok()) return Status{};
  return Status::Error("UMBP L1 RPC failed: " + status.error_message());
}

template <typename Response>
Status FromResponse(const grpc::Status& rpc, const Response& response) {
  if (!rpc.ok()) return FromGrpc(rpc);
  if (!response.ok()) return Status::Error(response.error());
  return Status{};
}

// Each instance targets one statically configured peer. No retry ever uses a
// fresh operation id: a caller retry must preserve the acquired read's id so
// it cannot create a second set of source pins after a lost response.
class L1Peer final : public PeerApi {
 public:
  explicit L1Peer(const std::string& address)
      : stub_(pb::UMBPL1Pool::NewStub(grpc::CreateCustomChannel(
            address, grpc::InsecureChannelCredentials(), GrpcChannelArgs()))) {}

  PeerProbeResult Probe(const std::string& group, const std::vector<std::string>& keys,
                        const std::vector<uint64_t>& unit_bytes,
                        const std::string& layout) override {
    pb::PeerProbeRequest request;
    request.set_group(group);
    request.set_layout(layout);
    for (const std::string& key : keys) request.add_keys(key);
    for (uint64_t bytes : unit_bytes) request.add_unit_bytes(bytes);
    pb::PeerProbeResponse response;
    grpc::ClientContext context;
    Bound(&context);
    PeerProbeResult result;
    result.status = FromResponse(stub_->PeerProbe(&context, request, &response), response);
    result.incarnation = response.incarnation();
    result.available = response.available();
    result.read_epoch = response.read_epoch();
    result.layout = response.layout();
    result.max_keys = response.max_keys();
    if (result.status.ok && result.read_epoch == 0)
      result.status =
          Status::Error("native L1 peer does not support admission epochs; update both services");
    return result;
  }

  PeerReadResult AcquireRead(const PeerReadRequest& read) override {
    pb::AcquireReadRequest request;
    request.set_operation_id(read.operation_id);
    request.set_expected_incarnation(read.expected_incarnation);
    request.set_group(read.group);
    request.set_layout(read.layout);
    for (const std::string& key : read.keys) request.add_keys(key);
    for (uint64_t bytes : read.unit_bytes) request.add_unit_bytes(bytes);
    request.set_by_slot(true);
    pb::AcquireReadResponse response;
    grpc::ClientContext context;
    Bound(&context);
    PeerReadResult result;
    const auto rpc = stub_->AcquireRead(&context, request, &response);
    result.status = FromResponse(rpc, response);
    // Only a received owner reply can prove an incarnation mismatch rejected
    // the request before creating a grant; a failed RPC has unknown effects.
    if (!rpc.ok()) return result;
    result.layout = response.layout();
    result.incarnation = response.incarnation();
    result.available = response.available();
    if (!result.status.ok) return result;
    std::unordered_map<std::string, uint32_t> handles;
    auto intern = [&](const std::string& handle) {
      const auto [entry, added] = handles.try_emplace(handle, result.handles.size());
      if (added) result.handles.push_back(handle);
      return entry->second;
    };
    std::vector<uint32_t> indices;
    indices.reserve(response.handles_size());
    for (const std::string& handle : response.handles()) {
      if (handle.empty())
        return {Status::Error("native L1 read has an empty handle dictionary entry"),
                result.incarnation};
      indices.push_back(intern(handle));
    }
    bool stray = false;
    const auto get = [&](const pb::PeerReadRegion& region) {
      const uint32_t index = region.handle_index();
      const bool known = index != 0 && index <= indices.size();
      stray = stray || !known;
      return PeerReadRegion{known ? indices[index - 1] : 0, region.offset(), region.bytes()};
    };
    if (response.sources_size() == 0 && response.regions_size() != 0) {
      // An owner from before `by_slot`: every region of every key. Each key is
      // then a source of its own, read at slot 0.
      const int units = static_cast<int>(read.unit_bytes.size());
      if (units == 0 || response.regions_size() % units != 0)
        return {Status::Error("native L1 read is not a whole number of keys"), result.incarnation};
      for (int first = 0; first < response.regions_size(); first += units) {
        result.slots.push_back({static_cast<uint32_t>(result.sources.size()), 0});
        auto& regions = result.sources.emplace_back();
        regions.reserve(units);
        for (int r = 0; r < units; ++r) regions.push_back(get(response.regions(first + r)));
      }
    }
    for (const pb::PeerReadSource& source : response.sources()) {
      auto& regions = result.sources.emplace_back();
      regions.reserve(source.regions_size());
      for (const pb::PeerReadRegion& region : source.regions()) regions.push_back(get(region));
    }
    if (stray)
      return {Status::Error("native L1 read has an invalid handle reference"), result.incarnation};
    if (response.key_sources_size() != response.key_slots_size())
      return {Status::Error("native L1 read names a pool or a slot without the other"),
              result.incarnation};
    for (int k = 0; k < response.key_slots_size(); ++k)
      result.slots.push_back({response.key_sources(k), response.key_slots(k)});
    return result;
  }

  PeerReleaseResult ReleaseRead(const std::string& operation_id,
                                const std::string& expected_incarnation, bool drained) override {
    pb::ReleaseReadRequest request;
    request.set_operation_id(operation_id);
    request.set_expected_incarnation(expected_incarnation);
    request.set_drained(drained);
    pb::StatusResponse response;
    grpc::ClientContext context;
    Bound(&context);
    const auto rpc = stub_->ReleaseRead(&context, request, &response);
    return {FromResponse(rpc, response), rpc.ok() ? response.owner_incarnation() : std::string{}};
  }

  // An owner that predates the call fails it (UNIMPLEMENTED), as an
  // unreachable one does: either way the caller is told nothing is held.
  PeerHoldsResult Holds(const std::string& group, const std::vector<std::string>& keys,
                        const std::vector<uint64_t>& unit_bytes, const std::string& layout,
                        uint64_t generation) override {
    pb::PeerHoldsRequest request;
    request.set_group(group);
    request.set_layout(layout);
    request.set_generation(generation);
    for (const std::string& key : keys) request.add_keys(key);
    for (uint64_t bytes : unit_bytes) request.add_unit_bytes(bytes);
    pb::PeerHoldsResponse response;
    grpc::ClientContext context;
    Bound(&context);
    PeerHoldsResult result;
    result.status = FromResponse(stub_->PeerHolds(&context, request, &response), response);
    if (!result.status.ok) return result;
    if (response.held_size() != static_cast<int>(keys.size())) {
      result.status = Status::Error("native L1 peer answered Holds for another number of keys");
      return result;
    }
    result.held.assign(response.held().begin(), response.held().end());
    return result;
  }

 private:
  static void Bound(grpc::ClientContext* context) {
    context->set_deadline(std::chrono::system_clock::now() + kPeerCallDeadline);
  }

  std::unique_ptr<pb::UMBPL1Pool::Stub> stub_;
};

}  // namespace

std::unique_ptr<grpc::Service> MakeL1PoolService(std::shared_ptr<PoolManager> manager) {
  return std::make_unique<L1PoolService>(std::move(manager));
}

std::shared_ptr<PeerApi> MakeL1Peer(const std::string& address) {
  return std::make_shared<L1Peer>(address);
}

class L1Server::Impl {
 public:
  Impl(const std::string& address, std::shared_ptr<MemoryApi> api,
       const std::vector<std::string>& peers)
      : manager_(std::make_shared<PoolManager>(std::move(api))),
        service_(MakeL1PoolService(manager_)) {
    std::vector<std::shared_ptr<PeerApi>> connections;
    connections.reserve(peers.size());
    for (const std::string& peer : peers) connections.push_back(MakeL1Peer(peer));
    manager_->ConfigurePeers(std::move(connections));
    grpc::ServerBuilder builder;
    builder.AddListeningPort(address, grpc::InsecureServerCredentials());
    builder.RegisterService(service_.get());
    server_ = builder.BuildAndStart();
  }
  ~Impl() {
    manager_->StopWaits();
    if (server_) server_->Shutdown();
  }

  std::shared_ptr<PoolManager> manager_;
  std::unique_ptr<grpc::Service> service_;
  std::unique_ptr<grpc::Server> server_;
};

L1Server::L1Server(const std::string& address, std::shared_ptr<MemoryApi> api,
                   const std::vector<std::string>& peers)
    : impl_(std::make_unique<Impl>(address, std::move(api), peers)) {}
L1Server::~L1Server() = default;
bool L1Server::ok() const { return impl_->server_ != nullptr; }

class L1Client::Impl {
 public:
  explicit Impl(const std::string& address)
      : channel_(grpc::CreateCustomChannel(address, grpc::InsecureChannelCredentials(),
                                           GrpcChannelArgs())),
        stub_(pb::UMBPL1Pool::NewStub(channel_)) {}

  static void Bound(grpc::ClientContext* context) {
    context->set_deadline(std::chrono::system_clock::now() + kCallDeadline);
  }

  const std::shared_ptr<grpc::Channel> channel_;
  std::unique_ptr<pb::UMBPL1Pool::Stub> stub_;

  // A call for each part this client attached of its own memory. Nothing comes back on it:
  // the server detaches the pool when it breaks off, as it does when this process dies.
  struct Kept {
    ~Kept() {
      context.TryCancel();
      call->Finish();
    }
    grpc::ClientContext context;
    std::unique_ptr<grpc::ClientReader<pb::StatusResponse>> call;
  };
  // Made before the server takes the memory, since this process can end in the middle of that.
  std::unique_ptr<Kept> Keep(const std::string& pool_id, uint32_t part,
                             const ExternalMemory& external) {
    auto kept = std::make_unique<Kept>();
    pb::KeepAttachedRequest request;
    request.set_pool_id(pool_id);
    request.set_part(part);
    request.set_external_handle(external.handle);
    request.set_external_offset(external.offset);
    kept->call = stub_->KeepAttached(&kept->context, request);
    kept->call->WaitForInitialMetadata();  // an older server ends the call instead
    return kept;
  }
  std::mutex kept_mutex_;
  std::unordered_map<std::string, std::unordered_map<uint32_t, std::unique_ptr<Kept>>> kept_;

  struct Owner {
    std::string incarnation;
    bool requires_incarnation = false;
  };
  std::mutex owners_mutex_;
  std::unordered_map<std::string, Owner> owners_;
};

L1Client::L1Client(const std::string& address) : impl_(std::make_unique<Impl>(address)) {}
L1Client::~L1Client() = default;

AttachResult L1Client::Attach(const std::string& pool_id, const std::string& group, int device,
                              uint64_t bytes, const ExternalMemory& external,
                              const PartSpec& part) {
  if (external.kind == "hip_fabric") {
    // Remember this even if the RPC fails: the server may already have
    // adopted/exported the pool when its response gets lost.
    std::lock_guard<std::mutex> lock(impl_->owners_mutex_);
    impl_->owners_[pool_id].requires_incarnation = true;
  }
  pb::AttachRequest request;
  request.set_pool_id(pool_id);
  request.set_group(group);
  request.set_device(device);
  request.set_bytes(bytes);
  request.set_external_handle(external.handle);
  request.set_external_offset(external.offset);
  request.set_external_kind(external.kind);
  request.set_part(part.index);
  request.set_num_parts(part.count);
  pb::AttachResponse response;
  // A long deadline: the server allocates and zero-fills the whole pool.
  grpc::ClientContext context;
  context.set_wait_for_ready(true);
  context.set_deadline(std::chrono::system_clock::now() + std::chrono::minutes(10));
  std::unique_ptr<Impl::Kept> kept;
  if (!external.handle.empty() && impl_->channel_->WaitForConnected(context.deadline()))
    kept = impl_->Keep(pool_id, part.index, external);
  AttachResult result;
  result.status = FromResponse(impl_->stub_->Attach(&context, request, &response), response);
  if (!result.status.ok) return result;
  result.incarnation = response.owner_incarnation();
  if (external.kind == "hip_fabric" && result.incarnation.empty()) {
    result.status = Status::Error("attach: fabric owner did not provide an incarnation");
    return result;
  }
  {
    std::lock_guard<std::mutex> lock(impl_->owners_mutex_);
    impl_->owners_[pool_id] = {result.incarnation, external.kind == "hip_fabric"};
  }
  if (kept) {
    // The one before ends after this one has begun, or the pool would go with it.
    std::lock_guard<std::mutex> lock(impl_->kept_mutex_);
    impl_->kept_[pool_id][part.index].swap(kept);
  }
  result.memory.kind = response.handle_kind();
  result.memory.handle = response.handle();
  result.bytes = response.bytes();
  result.created = response.created();
  return result;
}

Status L1Client::BindLayout(const std::string& pool_id, const Layout& layout, uint32_t part) {
  pb::BindLayoutRequest request;
  request.set_pool_id(pool_id);
  request.set_part(part);
  request.set_num_slots(layout.num_slots);
  for (const Region& region : layout.regions) {
    pb::Region* out = request.add_regions();
    out->set_offset(region.offset);
    out->set_unit_bytes(region.unit_bytes);
    out->set_identity(region.identity);
  }
  pb::StatusResponse response;
  grpc::ClientContext context;
  Impl::Bound(&context);
  Status result = FromResponse(impl_->stub_->BindLayout(&context, request, &response), response);
  // A service from before named layouts leaves the field at 0: it ignored the
  // identities and bound the regions by position. Any other value says it
  // bound them by name; the value is not compared.
  if (result.ok && response.named_layout_version() == 0 &&
      std::any_of(layout.regions.begin(), layout.regions.end(),
                  [](const Region& r) { return !r.identity.empty(); }))
    return Status::Error("L1 service lacks named layout support; update both client and service");
  return result;
}

OpenResult L1Client::Open(const std::string& pool_id) {
  pb::OpenRequest request;
  request.set_pool_id(pool_id);
  pb::OpenResponse response;
  grpc::ClientContext context;
  context.set_wait_for_ready(true);
  Impl::Bound(&context);
  OpenResult result;
  result.status = FromResponse(impl_->stub_->Open(&context, request, &response), response);
  result.num_slots = response.num_slots();
  result.memory_kind = response.memory_kind();
  result.incarnation = response.owner_incarnation();
  if (result.status.ok && !result.incarnation.empty() &&
      (result.memory_kind == "hip_fabric" || result.memory_kind == "hip_ipc" ||
       result.memory_kind == "host")) {
    std::lock_guard<std::mutex> lock(impl_->owners_mutex_);
    // Open may discover a restarted server; it must not replace an Attach fence
    // protecting an allocation still owned by this client.
    auto& owner = impl_->owners_[pool_id];
    if (!owner.requires_incarnation)
      owner = {result.incarnation, result.memory_kind == "hip_fabric"};
  }
  return result;
}

AllocateResult L1Client::Allocate(const std::string& pool_id, uint32_t count, uint32_t min_count) {
  pb::AllocateRequest request;
  request.set_pool_id(pool_id);
  request.set_count(count);
  request.set_min_count(min_count);
  pb::AllocateResponse response;
  grpc::ClientContext context;
  Impl::Bound(&context);
  AllocateResult result;
  result.status = FromResponse(impl_->stub_->Allocate(&context, request, &response), response);
  result.slots.assign(response.slots().begin(), response.slots().end());
  result.evicted_keys.assign(response.evicted_keys().begin(), response.evicted_keys().end());
  return result;
}

AllocateResult L1Client::Reserve(const std::string& pool_id, uint32_t count, uint32_t min_count) {
  pb::AllocateRequest request;
  request.set_pool_id(pool_id);
  request.set_count(count);
  request.set_min_count(min_count);
  pb::AllocateResponse response;
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + kReservationDeadline);
  AllocateResult result;
  result.status = FromResponse(impl_->stub_->Reserve(&context, request, &response), response);
  if (!result.status.ok) return result;
  if (response.pending_slots_size() && !response.reservation()) {
    result.status = Status::Error("reserve: pending slots returned without a reservation");
    return result;
  }
  result.slots.assign(response.slots().begin(), response.slots().end());
  result.evicted_keys.assign(response.evicted_keys().begin(), response.evicted_keys().end());
  result.reservation = response.reservation();
  result.pending_slots.assign(response.pending_slots().begin(), response.pending_slots().end());
  return result;
}

Status L1Client::WaitWritable(const std::string& pool_id, uint64_t reservation,
                              const std::vector<uint32_t>& slots, bool drop_queued) {
  pb::WaitWritableRequest request;
  request.set_pool_id(pool_id);
  request.set_reservation(reservation);
  request.set_drop_queued(drop_queued);
  request.mutable_slots()->Reserve(static_cast<int>(slots.size()));
  for (uint32_t slot : slots) request.add_slots(slot);
  pb::StatusResponse response;
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + kReservationDeadline);
  return FromResponse(impl_->stub_->WaitWritable(&context, request, &response), response);
}

Status L1Client::Commit(const std::string& pool_id, uint64_t committed, uint32_t part,
                        uint32_t timeout_ms) {
  if (timeout_ms == 0) return Status::Error("commit timeout_ms must be positive");
  pb::CommitRequest request;
  request.set_pool_id(pool_id);
  request.set_part(part);
  request.set_committed(committed);
  pb::StatusResponse response;
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
  return FromResponse(impl_->stub_->Commit(&context, request, &response), response);
}

Status L1Client::Apply(const std::string& pool_id, const std::vector<Op>& ops, uint64_t stamp) {
  pb::ApplyRequest request;
  request.set_pool_id(pool_id);
  request.set_stamp(stamp);
  request.mutable_kinds()->Reserve(static_cast<int>(ops.size()));
  request.mutable_slots()->Reserve(static_cast<int>(ops.size()));
  for (const Op& op : ops) {
    request.add_kinds(static_cast<pb::OpKind>(op.kind));
    request.add_slots(op.slot);
    if (op.kind == OpKind::kPublish) request.add_keys(op.key);
  }
  pb::StatusResponse response;
  grpc::ClientContext context;
  Impl::Bound(&context);
  return FromResponse(impl_->stub_->Apply(&context, request, &response), response);
}

FetchResult L1Client::Fetch(const std::string& pool_id, const std::vector<std::string>& keys,
                            const FetchOptions& options) {
  pb::FetchRequest request;
  request.set_pool_id(pool_id);
  for (const std::string& key : keys) request.add_keys(key);
  for (uint32_t slot : options.dst_slots) request.add_dst_slots(slot);
  request.set_probe_only(options.probe_only);
  pb::FetchResponse response;
  grpc::ClientContext context;
  Impl::Bound(&context);
  FetchResult result;
  bool requires_completion_proof = true;
  {
    std::lock_guard<std::mutex> lock(impl_->owners_mutex_);
    auto owner = impl_->owners_.find(pool_id);
    if (owner != impl_->owners_.end())
      requires_completion_proof = owner->second.requires_incarnation;
  }
  const grpc::Status rpc = impl_->stub_->Fetch(&context, request, &response);
  result.status = FromResponse(rpc, response);
  // A deadline or connection loss does not cancel work already submitted by
  // the server. In particular the caller must not recycle supplied dst_slots
  // as if a failed RPC were an ordinary cache miss.
  result.completion_unknown =
      response.completion_unknown() ||
      (requires_completion_proof && !rpc.ok() && !options.probe_only && !keys.empty());
  result.slots.assign(response.slots().begin(), response.slots().end());
  result.evicted_keys.assign(response.evicted_keys().begin(), response.evicted_keys().end());
  result.copied_slots = response.copied_slots();
  result.copied_bytes = response.copied_bytes();
  result.copy_micros = response.copy_micros();
  result.available = response.available();
  return result;
}

Status L1Client::Clear(const std::string& pool_id) {
  pb::PoolRequest request;
  request.set_pool_id(pool_id);
  pb::StatusResponse response;
  grpc::ClientContext context;
  Impl::Bound(&context);
  return FromResponse(impl_->stub_->Clear(&context, request, &response), response);
}

Status L1Client::Detach(const std::string& pool_id) {
  pb::PoolRequest request;
  request.set_pool_id(pool_id);
  {
    std::lock_guard<std::mutex> lock(impl_->owners_mutex_);
    auto owner = impl_->owners_.find(pool_id);
    if (owner != impl_->owners_.end()) {
      if (owner->second.requires_incarnation && owner->second.incarnation.empty()) {
        return Status::Error("detach: fabric owner incarnation is unknown; retain allocation");
      }
      if (owner->second.requires_incarnation)
        request.set_expected_incarnation(owner->second.incarnation);
    }
  }
  pb::StatusResponse response;
  grpc::ClientContext context;
  Impl::Bound(&context);
  Status result = FromResponse(impl_->stub_->Detach(&context, request, &response), response);
  if (result.ok) {
    std::lock_guard<std::mutex> lock(impl_->owners_mutex_);
    auto owner = impl_->owners_.find(pool_id);
    if (owner != impl_->owners_.end() &&
        (!owner->second.requires_incarnation ||
         owner->second.incarnation == request.expected_incarnation())) {
      impl_->owners_.erase(owner);
    }
  }
  if (result.ok) {
    std::lock_guard<std::mutex> lock(impl_->kept_mutex_);
    impl_->kept_.erase(pool_id);
  }
  return result;
}

Status L1Client::Stats(std::vector<PoolStats>* out) {
  pb::StatsRequest request;
  pb::StatsResponse response;
  grpc::ClientContext context;
  Impl::Bound(&context);
  const grpc::Status rpc = impl_->stub_->Stats(&context, request, &response);
  if (!rpc.ok()) return FromGrpc(rpc);
  out->clear();
  for (const pb::PoolStats& in : response.pools()) {
    PoolStats stats;
    stats.pool_id = in.pool_id();
    stats.group = in.group();
    stats.device = in.device();
    stats.bytes = in.bytes();
    stats.num_slots = in.num_slots();
    stats.held = in.held();
    stats.cached = in.cached();
    stats.vacant = in.vacant();
    stats.evicted = in.evicted();
    stats.fetched_in_slots = in.fetched_in_slots();
    stats.fetched_in_bytes = in.fetched_in_bytes();
    stats.served_out_slots = in.served_out_slots();
    stats.copy_micros = in.copy_micros();
    stats.parts = std::max<uint32_t>(in.parts(), 1);
    stats.written_back_slots = in.written_back_slots();
    stats.written_ahead_slots = in.written_ahead_slots();
    stats.loaded_slots = in.loaded_slots();
    stats.lost_slots = in.lost_slots();
    stats.dropped_queued_slots = in.dropped_queued_slots();
    stats.tier_micros = in.tier_micros();
    stats.published_slots = in.published_slots();
    stats.offered_slots = in.offered_slots();
    stats.unstored_slots = in.unstored_slots();
    stats.store_released_slots = in.store_released_slots();
    stats.store_dropped_held_slots = in.store_dropped_held_slots();
    stats.store_dropped_keys = in.store_dropped_keys();
    stats.peer_held_ahead_slots = in.peer_held_ahead_slots();
    stats.peer_held_evictions = in.peer_held_evictions();
    stats.peer_holds_calls = in.peer_holds_calls();
    stats.peer_holds_keys = in.peer_holds_keys();
    stats.master_asked_keys = in.master_asked_keys();
    stats.left_to_peer_slots = in.left_to_peer_slots();
    stats.left_to_peer_evictions = in.left_to_peer_evictions();
    stats.taken_back_slots = in.taken_back_slots();
    out->push_back(std::move(stats));
  }
  return Status{};
}

}  // namespace mori::umbp::l1
