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
#include "umbp/distributed/peer/peer_service.h"

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <msgpack.hpp>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/env_time.h"
#include "umbp/common/grpc_limits.h"
#include "umbp/distributed/master/master_metrics.h"
#include "umbp/distributed/metrics/metric_sink.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/peer/batch_resolve_codec.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/tier_proto.h"
#include "umbp/distributed/types.h"
#include "umbp_peer.grpc.pb.h"

namespace mori::umbp {

namespace {
// Shared with master_server.cpp via UMBP_GRPC_SHUTDOWN_DEADLINE_SEC.
std::chrono::seconds GrpcShutdownDeadline() {
  static const auto v =
      GetEnvSeconds("UMBP_GRPC_SHUTDOWN_DEADLINE_SEC", std::chrono::seconds(3), /*min_allowed=*/1);
  return v;
}

// Backends number slots independently. RPCs carry the backend ID in bits 56-63 and the local
// slot ID in the low 56 bits so commit and abort reach the right backend. The local fast path
// uses untagged slot IDs.
constexpr int kSlotBackendShift = 56;
constexpr uint64_t kSlotLocalMask = (1ULL << kSlotBackendShift) - 1;

uint64_t TagSlotId(uint32_t backend_id, uint64_t local_id) {
  return (static_cast<uint64_t>(backend_id) << kSlotBackendShift) | (local_id & kSlotLocalMask);
}
uint32_t BackendIdFromSlotId(uint64_t tagged) {
  return static_cast<uint32_t>(tagged >> kSlotBackendShift);
}
uint64_t LocalSlotId(uint64_t tagged) { return tagged & kSlotLocalMask; }

// Drop a (pages, page_size, descs) tuple into a slot-shaped response
// that exposes those fields directly.  Templated so the same body
// covers AllocateSlotResponse and ResolveKeyResponse.
//
// `backend_id` is stamped here rather than inside the backend: a backend
// numbers its buffers from 0 and knows nothing of its siblings, so the owning
// backend is a fact only this boundary has.  See BufferMemoryDesc in
// umbp.proto.
template <typename Response>
void FillPagesAndDescs(Response* resp, const std::vector<PageLocation>& pages, uint64_t page_size,
                       const std::vector<BufferMemoryDescBytes>& descs, uint32_t backend_id) {
  for (const auto& p : pages) {
    auto* pl = resp->add_pages();
    pl->set_buffer_index(p.buffer_index);
    pl->set_page_index(p.page_index);
  }
  resp->set_page_size(page_size);
  resp->set_backend_id(backend_id);
  for (const auto& d : descs) {
    auto* desc = resp->add_descs();
    desc->set_buffer_index(d.buffer_index);
    desc->set_backend_id(backend_id);
    desc->set_desc(std::string(d.desc_bytes.begin(), d.desc_bytes.end()));
  }
}

// Unpacks the ranges of one owner-pull or owner-push request. This peer's GPU
// is about to read or write them, so each must be fabric-exportable HBM that
// belongs to the engine the requester named, and lie inside its registration.
class FabricRangeDecoder {
 public:
  explicit FabricRangeDecoder(const FabricDirectPeer& peer) {
    if (peer.node_id.empty() || peer.engine_desc.empty()) return;
    try {
      mori::io::EngineDesc engine;
      msgpack::unpack(peer.engine_desc.data(), peer.engine_desc.size()).get().convert(engine);
      engine_key_ = engine.key;
      known_peer_ = true;
    } catch (...) {
    }
  }

  // The ranges of the request's next key. A range without a descriptor lies in
  // the same registration as the range before it in the request.
  template <typename WireRanges>
  bool Decode(const WireRanges& wire, std::vector<FabricDirectRange>* out) {
    if (!known_peer_) return false;
    try {
      out->reserve(out->size() + static_cast<size_t>(wire.size()));
      for (const auto& entry : wire) {
        if (!entry.desc().empty()) last_ = Region(entry.desc());
        const TransferRef* const ref = last_ == nullptr ? nullptr : last_->Get();
        if (ref == nullptr) return false;
        const uint64_t offset = entry.offset(), size = entry.length();
        if (size == 0 || offset > ref->size || size > ref->size - offset) return false;
        out->push_back({entry.object_offset(), size, *last_, offset});
      }
    } catch (...) {
      return false;
    }
    return true;
  }

 private:
  // The registration a descriptor stands for; one that this peer's GPU cannot
  // use holds no memory. A request's ranges name a handful of them between
  // them (an L1 block is hundreds of ranges over a few pool parts): each is
  // unpacked and checked once.
  const FabricDirectMemory* Region(const std::string& packed) {
    const auto [at, fresh] = known_.try_emplace(std::string_view(packed));
    if (fresh) {
      TransferRef ref;
      msgpack::unpack(packed.data(), packed.size()).get().convert(ref.mem);
      ref.loc = ref.mem.loc;
      ref.size = ref.mem.size;
      ref.device = ref.mem.deviceId;
      const auto& handle = ref.mem.fabricHandle;
      if (ref.mem.engineKey == engine_key_ && ref.loc == mori::io::MemoryLocationType::GPU &&
          !std::all_of(handle.begin(), handle.end(), [](char byte) { return byte == 0; }))
        at->second = FabricDirectMemory(std::move(ref));
    }
    return &at->second;
  }

  std::string engine_key_;
  bool known_peer_ = false;
  // Keyed by the bytes in the request, which outlives this.
  std::unordered_map<std::string_view, FabricDirectMemory> known_;
  const FabricDirectMemory* last_ = nullptr;
};

}  // namespace

class PeerServiceServer::UMBPPeerServiceImpl final : public ::umbp::UMBPPeer::Service {
 public:
  UMBPPeerServiceImpl(PeerPool* pool, MetricSink* metric_sink,
                      const std::vector<uint8_t>& engine_desc_bytes)
      : pool_(pool),
        registry_(pool == nullptr ? nullptr : pool->Backends()),
        // All() allocates, and Resolve is the hot read path — so the medium
        // list is snapshotted once here rather than rebuilt per RPC.  This is
        // why the registry MUST be fully populated before the peer service is
        // constructed (PoolClient::Init registers every backend first, then
        // starts this server).
        media_(registry_ == nullptr ? std::vector<MediumBackend*>{} : registry_->All()),
        engine_desc_bytes_(engine_desc_bytes),
        metric_sink_(metric_sink) {}

  grpc::Status GetPeerInfo(grpc::ServerContext* /*context*/,
                           const ::umbp::GetPeerInfoRequest* /*request*/,
                           ::umbp::GetPeerInfoResponse* response) override {
    if (!engine_desc_bytes_.empty()) {
      response->set_engine_desc(std::string(engine_desc_bytes_.begin(), engine_desc_bytes_.end()));
    }
    // Publish all (backend_id, buffer_index) pairs so later reads can omit descriptors.
    for (auto* backend : Media()) {
      const uint32_t backend_id = registry_->BackendId(backend);
      for (const auto& d : backend->AllBufferDescs()) {
        auto* out = response->add_buffer_descs();
        out->set_backend_id(backend_id);
        out->set_buffer_index(d.buffer_index);
        out->set_desc(std::string(d.desc_bytes.begin(), d.desc_bytes.end()));
      }
    }
    // Uniform across backends; BackendRegistry::Register refuses a backend that
    // disagrees, so there is one page size to report.
    if (registry_ != nullptr) response->set_page_size(registry_->PageSize());
    response->set_ranges_share_desc(true);
    response->set_closes_port_last(true);
    return grpc::Status::OK;
  }

  // The single-key RPCs below are served by one-element batches
  // — there is no separate single-key path on MediumBackend to keep in sync.

  grpc::Status AllocateSlot(grpc::ServerContext* /*ctx*/,
                            const ::umbp::AllocateSlotRequest* request,
                            ::umbp::AllocateSlotResponse* response) override {
    if (pool_ == nullptr) {
      response->set_outcome(::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);
      return grpc::Status::OK;
    }
    PoolPlacementRequest entry;
    entry.key = request->key();
    entry.size = request->size();
    entry.tier = TierFromProto(request->tier());
    entry.backend_name = request->backend_name();
    entry.logical_tier = request->logical_tier();
    if (request->has_preferred_numa_node())
      entry.preferred_numa_node = request->preferred_numa_node();
    entry.remote_writer = true;
    entry.writer_requires_fabric = request->require_fabric();
    entry.writer_offers_pull = request->offer_owner_pull();
    entry.rule_pool = request->rule_pool();
    entry.rule_tag = request->rule_tag();
    auto pool_result = pool_->BatchAllocate({entry}).front();
    auto* backend = Backend(pool_result.backend_id);
    const auto& result = pool_result.allocation;
    switch (result.outcome) {
      case AllocateOutcome::kSuccessAlreadyExists:
        response->set_outcome(::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALREADY_EXISTS);
        return grpc::Status::OK;
      case AllocateOutcome::kFailed:
        response->set_outcome(pool_result.in_flight ? ::umbp::ALLOCATE_SLOT_OUTCOME_IN_FLIGHT
                                                    : ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);
        return grpc::Status::OK;
      case AllocateOutcome::kFailedNoSpace:
        response->set_outcome(::umbp::ALLOCATE_SLOT_OUTCOME_FAILED_NO_SPACE);
        return grpc::Status::OK;
      case AllocateOutcome::kSuccessAllocated:
        break;
    }
    if (backend == nullptr) {
      response->set_outcome(::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);
      return grpc::Status::OK;
    }
    response->set_outcome(::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
    response->set_slot_id(TagSlotId(pool_result.backend_id, result.slot_id));
    FillPagesAndDescs(response, result.pages, result.page_size, result.descs,
                      pool_result.backend_id);
    response->set_owner_pull(pool_result.owner_pull);
    response->set_pending_ttl_ms(result.pending_ttl_ms);
    return grpc::Status::OK;
  }

  grpc::Status CommitSlot(grpc::ServerContext* /*ctx*/, const ::umbp::CommitSlotRequest* request,
                          ::umbp::CommitSlotResponse* response) override {
    if (pool_ == nullptr) {
      response->set_success(false);
      return grpc::Status::OK;
    }
    PoolCommitRequest entry;
    entry.slot.backend_id = BackendIdFromSlotId(request->slot_id());
    entry.slot.local_slot_id = LocalSlotId(request->slot_id());
    entry.key = request->key();
    const auto result = pool_->BatchCommit({entry}).front().commit;
    response->set_success(result.success);
    if (result.success) {
      RecordInboundPut(result.bytes_committed, "remote");
    }
    return grpc::Status::OK;
  }

  grpc::Status AbortSlot(grpc::ServerContext* /*ctx*/, const ::umbp::AbortSlotRequest* request,
                         ::umbp::AbortSlotResponse* response) override {
    if (pool_ == nullptr) {
      response->set_success(true);  // idempotent: nothing to drop
      return grpc::Status::OK;
    }
    PoolSlotRef slot{BackendIdFromSlotId(request->slot_id()), LocalSlotId(request->slot_id())};
    auto results = pool_->BatchAbort({slot});
    response->set_success(results.front());
    return grpc::Status::OK;
  }

  grpc::Status ResolveKey(grpc::ServerContext* /*ctx*/, const ::umbp::ResolveKeyRequest* request,
                          ::umbp::ResolveKeyResponse* response) override {
    if (pool_ == nullptr) return grpc::Status::OK;
    auto result = pool_->BatchResolve({request->key()}, /*include_descs=*/true).front();
    if (!result.resolved.found) return grpc::Status::OK;
    response->set_found(true);
    FillPagesAndDescs(response, result.resolved.pages, result.resolved.page_size,
                      result.resolved.descs, result.backend_id);
    response->set_size(result.resolved.size);
    RecordInboundGet(result.resolved.size, "remote");
    return grpc::Status::OK;
  }

  grpc::Status EvictKey(grpc::ServerContext* /*ctx*/, const ::umbp::EvictKeyRequest* request,
                        ::umbp::EvictKeyResponse* response) override {
    // Free each key's copy on the tier the master named (an older master names
    // none: the medium holding it).  bytes_freed is informational; a queued
    // demotion reports 0.
    const int n = request->keys_size();
    if (n == 0) return grpc::Status::OK;
    const bool scoped = request->tiers_size() == n;
    std::vector<PoolEvictRequest> requests(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      requests[i].key = request->keys(i);
      if (scoped) requests[i].tier = static_cast<TierType>(request->tiers(i));
    }
    auto evicted = pool_ == nullptr ? std::vector<PoolEvictResult>{}
                                    : pool_->Evict(requests, PoolEvictMode::kReclaim);
    for (size_t i = 0; i < requests.size(); ++i) {
      auto* entry = response->add_evicted();
      entry->set_key(requests[i].key);
      entry->set_bytes_freed(i < evicted.size() ? evicted[i].bytes_freed : 0);
    }
    return grpc::Status::OK;
  }

  // -------- Batch variants --------

  grpc::Status BatchAllocateSlots(grpc::ServerContext* /*ctx*/,
                                  const ::umbp::BatchAllocateSlotsRequest* request,
                                  ::umbp::BatchAllocateSlotsResponse* response) override {
    const int n = request->entries_size();
    for (int i = 0; i < n; ++i) {
      response->add_entries()->set_outcome(::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);
    }
    if (pool_ == nullptr) return grpc::Status::OK;

    std::vector<PoolPlacementRequest> entries;
    entries.reserve(n);
    for (int i = 0; i < n; ++i) {
      PoolPlacementRequest entry;
      entry.key = request->entries(i).key();
      entry.size = request->entries(i).size();
      entry.tier = TierFromProto(request->entries(i).tier());
      entry.backend_name = request->entries(i).backend_name();
      entry.logical_tier = request->entries(i).logical_tier();
      if (request->entries(i).has_preferred_numa_node()) {
        entry.preferred_numa_node = request->entries(i).preferred_numa_node();
      }
      entry.remote_writer = true;
      entry.writer_requires_fabric = request->entries(i).require_fabric();
      entry.writer_offers_pull = request->entries(i).offer_owner_pull();
      entry.rule_pool = request->entries(i).rule_pool();
      entry.rule_tag = request->entries(i).rule_tag();
      entries.push_back(std::move(entry));
    }
    auto results = pool_->BatchAllocate(entries);
    for (size_t i = 0; i < results.size() && i < static_cast<size_t>(n); ++i) {
      const auto& result = results[i].allocation;
      auto* out = response->mutable_entries(static_cast<int>(i));
      switch (result.outcome) {
        case AllocateOutcome::kSuccessAlreadyExists:
          out->set_outcome(::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALREADY_EXISTS);
          continue;
        case AllocateOutcome::kFailed:
          out->set_outcome(results[i].in_flight ? ::umbp::ALLOCATE_SLOT_OUTCOME_IN_FLIGHT
                                                : ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);
          continue;
        case AllocateOutcome::kFailedNoSpace:
          out->set_outcome(::umbp::ALLOCATE_SLOT_OUTCOME_FAILED_NO_SPACE);
          continue;
        case AllocateOutcome::kSuccessAllocated:
          break;
      }
      out->set_outcome(::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
      out->set_slot_id(TagSlotId(results[i].backend_id, result.slot_id));
      FillPagesAndDescs(out, result.pages, result.page_size, result.descs, results[i].backend_id);
      out->set_owner_pull(results[i].owner_pull);
      out->set_pending_ttl_ms(result.pending_ttl_ms);
    }
    return grpc::Status::OK;
  }

  grpc::Status BatchCommitSlots(grpc::ServerContext* /*ctx*/,
                                const ::umbp::BatchCommitSlotsRequest* request,
                                ::umbp::BatchCommitSlotsResponse* response) override {
    const int n = request->entries_size();
    for (int i = 0; i < n; ++i) response->add_success(false);
    if (pool_ == nullptr) return grpc::Status::OK;

    std::vector<PoolCommitRequest> entries;
    entries.reserve(n);
    const FabricDirectPeer writer{request->writer_id(), request->engine_desc()};
    bool any_pull = false;
    FabricRangeDecoder decoder(writer);
    for (int i = 0; i < n; ++i) {
      PoolCommitRequest entry;
      entry.slot.backend_id = BackendIdFromSlotId(request->entries(i).slot_id());
      entry.slot.local_slot_id = LocalSlotId(request->entries(i).slot_id());
      entry.key = request->entries(i).key();
      if (request->entries(i).pull_size() > 0) {
        // This peer's GPU will read these ranges.
        if (!decoder.Decode(request->entries(i).pull(), &entry.pull))
          return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "invalid pull source");
        any_pull = true;
      }
      entries.push_back(std::move(entry));
    }

    uint64_t total_committed = 0;
    std::vector<PoolCommitResult> results;
    std::shared_lock<std::shared_mutex> copying(copying_, std::defer_lock);
    if (any_pull) {
      copying.lock();
      if (closing_) return grpc::Status::OK;
    }
    try {
      results = pool_->BatchCommit(entries, any_pull ? &writer : nullptr);
    } catch (...) {
      return grpc::Status(grpc::StatusCode::INTERNAL, "peer commit completion unknown");
    }
    // A normal negative reply lets the writer reuse its source. Keep it pinned
    // whenever the owner also retained its destination for an unsettled copy.
    for (size_t i = 0; i < results.size() && i < static_cast<size_t>(n); ++i) {
      if (results[i].completion_unknown)
        return grpc::Status(grpc::StatusCode::INTERNAL, "owner pull completion unknown");
      response->set_success(static_cast<int>(i), results[i].commit.success);
      if (results[i].commit.success) total_committed += results[i].commit.bytes_committed;
    }
    if (total_committed > 0) RecordInboundPut(total_committed, "remote");
    return grpc::Status::OK;
  }

  grpc::Status BatchAbortSlots(grpc::ServerContext* /*ctx*/,
                               const ::umbp::BatchAbortSlotsRequest* request,
                               ::umbp::BatchAbortSlotsResponse* response) override {
    if (request->pushes_up_to() > 0) {
      // Noted first: the abort below waits for the pushes that did not see it.
      std::lock_guard<std::mutex> lock(ended_pushes_mutex_);
      EndedPushes& of_reader = ended_pushes_[request->reader_id()];
      of_reader.up_to = std::max(of_reader.up_to, request->pushes_up_to());
    }
    const int n = request->slot_ids_size();
    // Abort is idempotent: an unknown slot (including one whose backend is no
    // longer live) reports true — there is nothing left to drop.
    for (int i = 0; i < n; ++i) response->add_success(true);
    if (pool_ == nullptr) return grpc::Status::OK;

    std::vector<PoolSlotRef> slots;
    slots.reserve(n);
    for (int i = 0; i < n; ++i) {
      slots.push_back(PoolSlotRef{BackendIdFromSlotId(request->slot_ids(i)),
                                  LocalSlotId(request->slot_ids(i))});
    }

    auto results = pool_->BatchAbort(slots);
    for (size_t i = 0; i < results.size() && i < static_cast<size_t>(n); ++i) {
      response->set_success(static_cast<int>(i), results[i]);
    }
    if (request->pushes_up_to() > 0) {
      std::lock_guard<std::mutex> lock(ended_pushes_mutex_);
      response->set_pushes_ended(ended_pushes_[request->reader_id()].threw <
                                 request->pushes_up_to());
    }
    return grpc::Status::OK;
  }

  grpc::Status BatchPushKeys(grpc::ServerContext* ctx, const ::umbp::BatchPushKeysRequest* request,
                             ::umbp::BatchPushKeysResponse* response) override {
    const int n = request->keys_size();
    for (int i = 0; i < n; ++i) response->add_success(false);
    if (pool_ == nullptr || n == 0 || closing_) return grpc::Status::OK;
    const FabricDirectPeer reader{request->reader_id(), request->engine_desc()};
    std::vector<std::string> keys;
    std::vector<std::vector<FabricDirectRange>> ranges(n);
    keys.reserve(n);
    FabricRangeDecoder decoder(reader);
    for (int i = 0; i < n; ++i) {
      keys.push_back(request->keys(i).key());
      // This peer's GPU will write these ranges.
      if (!decoder.Decode(request->keys(i).ranges(), &ranges[i]))
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "invalid push destination");
    }
    uint64_t total_bytes = 0;
    std::shared_lock<std::shared_mutex> copying(copying_);
    // Nothing is written to a reader that has gone, or has ended this push. An older one
    // numbers none, and ends none.
    // Asked before each round of copies. gRPC takes microseconds to say whether a call was
    // cancelled, so not before the first.
    bool one_round_done = false;
    const auto over = [&] {
      if (closing_ || (std::exchange(one_round_done, true) && ctx != nullptr && ctx->IsCancelled()))
        return true;
      if (request->number() == 0) return false;
      std::lock_guard<std::mutex> lock(ended_pushes_mutex_);
      const auto ended = ended_pushes_.find(request->reader_id());
      return ended != ended_pushes_.end() && request->number() <= ended->second.up_to;
    };
    std::vector<bool> pushed;
    try {
      pushed = pool_->PushToReader(keys, ranges, reader, over);
    } catch (...) {
      std::lock_guard<std::mutex> lock(ended_pushes_mutex_);
      uint64_t& threw = ended_pushes_[request->reader_id()].threw;
      threw = std::max(threw, request->number());
      throw;
    }
    for (int i = 0; i < n && static_cast<size_t>(i) < pushed.size(); ++i) {
      response->set_success(i, pushed[i]);
      if (!pushed[i]) continue;
      for (const auto& range : ranges[i]) total_bytes += range.size;
    }
    if (total_bytes > 0) RecordInboundGet(total_bytes, "remote");
    return grpc::Status::OK;
  }

  grpc::Status BatchResolveKeys(grpc::ServerContext* /*ctx*/,
                                const ::umbp::BatchResolveKeysRequest* request,
                                ::umbp::BatchResolveKeysResponse* response) override {
    // The client can suppress descs entirely via omit_descs when it already
    // hydrated them from GetPeerInfo — skip building them for the whole batch
    // in that case rather than computing and discarding them.
    const bool omit_descs = request->omit_descs();
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());

    std::vector<ResolvedKeyEntry> entries(keys.size());
    std::vector<BufferMemoryDescBytes> batch_descs;
    std::vector<std::vector<bool>> desc_seen(BackendRegistry::kMaxBackends);
    uint64_t total_bytes = 0;
    // What the reader says its ranges of each key add up to, for the key's
    // class counters.  The extents name no window: the whole object is
    // resolved, as for a reader that says nothing.
    std::vector<ObjectExtent> taken;
    if (static_cast<size_t>(request->ranged_bytes_size()) == keys.size()) {
      taken.resize(keys.size());
      for (size_t i = 0; i < keys.size(); ++i) {
        taken[i].ranged_bytes = request->ranged_bytes(static_cast<int>(i));
      }
    }
    auto resolved = pool_ == nullptr
                        ? std::vector<PoolResolvedEntry>{}
                        : pool_->BatchResolve(keys, /*include_descs=*/!omit_descs,
                                              /*allow_file_refs=*/false, ResolveReader::kRemote,
                                              taken.empty() ? nullptr : &taken);
    for (size_t i = 0; i < resolved.size() && i < entries.size(); ++i) {
      auto& result = resolved[i];
      auto& r = result.resolved;
      entries[i].outcome = EffectiveResolveOutcome(r);
      if (result.backend_id < BackendRegistry::kMaxBackends) {
        entries[i].tier = result.tier;
        entries[i].backend_id = result.backend_id;
      }
      if (!r.found || result.backend_id >= BackendRegistry::kMaxBackends) continue;
      entries[i].found = true;
      entries[i].outcome = ResolveOutcome::kFound;
      entries[i].tier = result.tier;
      entries[i].backend_id = result.backend_id;
      entries[i].size = r.size;
      entries[i].pages = std::move(r.pages);
      entries[i].generation = r.generation;
      total_bytes += r.size;

      if (omit_descs) continue;
      auto& seen = desc_seen[result.backend_id];
      for (auto& d : r.descs) {
        if (d.buffer_index >= seen.size()) seen.resize(d.buffer_index + 1, false);
        if (seen[d.buffer_index]) continue;
        seen[d.buffer_index] = true;
        d.backend_id = result.backend_id;
        batch_descs.push_back(std::move(d));
      }
    }

    // A reader discards the whole answer when any key is BUSY and asks again,
    // so it will never report back on what this answer handed out.  Count it
    // out of those copies now; otherwise they wait out their leases while the
    // retries compete for the very staging they hold.
    if (pool_ != nullptr &&
        std::any_of(entries.begin(), entries.end(),
                    [](const ResolvedKeyEntry& e) { return e.outcome == ResolveOutcome::kBusy; })) {
      std::vector<std::string> done_keys;
      std::vector<uint32_t> done_backends;
      std::vector<uint64_t> done_generations;
      for (size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].found || entries[i].generation == 0) continue;
        done_keys.push_back(keys[i]);
        done_backends.push_back(entries[i].backend_id);
        done_generations.push_back(entries[i].generation);
      }
      if (!done_keys.empty()) {
        pool_->ValidateResolved(done_backends, done_keys, done_generations, /*release=*/true);
      }
    }

    // Page size is uniform across backends (BackendRegistry::Register), so a
    // batch spanning media still has one to report.
    EncodeBatchResolveResponse(entries, registry_ == nullptr ? 0 : registry_->PageSize(),
                               batch_descs, response);
    RecordInboundGet(total_bytes, "remote");
    return grpc::Status::OK;
  }

  // A remote reader's read lease is only a timer: once it lapses, the pages it
  // resolved can be freed and refilled while its RDMA read still runs.  It asks
  // afterwards: is each copy it read still the one this peer resolved?
  // It neither takes nor extends a lease.  With `release` the reader also says
  // it is done, which is the fact the timer stood in for: the copies it names
  // stop being held for it (MediumBackend::BatchFinishReads).
  grpc::Status ValidateReads(grpc::ServerContext* /*ctx*/,
                             const ::umbp::ValidateReadsRequest* request,
                             ::umbp::ValidateReadsResponse* response) override {
    const int n = request->keys_size();
    if (request->backend_id_size() != n || request->generation_size() != n) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                          "ValidateReads: keys, backend_id and generation differ in length");
    }
    std::vector<std::string> keys(request->keys().begin(), request->keys().end());
    std::vector<uint32_t> backend_ids(request->backend_id().begin(), request->backend_id().end());
    std::vector<uint64_t> generations(request->generation().begin(), request->generation().end());
    auto valid = pool_ == nullptr
                     ? std::vector<bool>(keys.size(), false)
                     : pool_->ValidateResolved(backend_ids, keys, generations, request->release());
    response->mutable_still_valid()->Reserve(n);
    for (int i = 0; i < n; ++i) {
      response->add_still_valid(static_cast<size_t>(i) < valid.size() && valid[i]);
    }
    return grpc::Status::OK;
  }

  // Begins no copy for another node any more, and waits for those under way.
  void EndDirectCopies() {
    closing_ = true;
    std::unique_lock<std::shared_mutex> all_over(copying_);
  }

 private:
  MediumBackend* Backend(uint32_t backend_id) const {
    return registry_ == nullptr ? nullptr : registry_->Get(backend_id);
  }

  // Held while this node's GPU copies for another one, and by EndDirectCopies().
  std::shared_mutex copying_;
  std::atomic<bool> closing_{false};

  // By reader, for those that lost a push: up to which number they copy nothing
  // any more, and the last one that ended with an exception, its copies who knows how.
  // The reader heard of an earlier one when it lost that.
  struct EndedPushes {
    uint64_t up_to = 0;
    uint64_t threw = 0;
  };
  std::mutex ended_pushes_mutex_;
  std::unordered_map<std::string, EndedPushes> ended_pushes_;

  // Every backend on this peer, snapshotted at construction for bootstrap
  // descriptor publication. Placement/read order lives in PoolPolicy.
  const std::vector<MediumBackend*>& Media() const { return media_; }

  void RecordInboundPut(uint64_t bytes, const char* traffic) {
    if (metric_sink_ == nullptr || bytes == 0) return;
    MetricSink::Labels labels = {{"traffic", std::string(traffic)}};
    metric_sink_->AddCounter(MORI_UMBP_METRIC_CLIENT_INBOUND_PUT_BYTES_TOTAL,
                             MORI_UMBP_METRIC_CLIENT_INBOUND_PUT_BYTES_TOTAL_HELP, labels,
                             static_cast<double>(bytes));
  }

  void RecordInboundGet(uint64_t bytes, const char* traffic) {
    if (metric_sink_ == nullptr || bytes == 0) return;
    MetricSink::Labels labels = {{"traffic", std::string(traffic)}};
    metric_sink_->AddCounter(MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL,
                             MORI_UMBP_METRIC_CLIENT_INBOUND_GET_BYTES_TOTAL_HELP, labels,
                             static_cast<double>(bytes));
  }

  PeerPool* pool_;
  BackendRegistry* registry_;
  const std::vector<MediumBackend*> media_;
  const std::vector<uint8_t>& engine_desc_bytes_;
  MetricSink* metric_sink_;
};

PeerServiceServer::PeerServiceServer(PeerPool& pool, std::vector<uint8_t> engine_desc_bytes,
                                     MetricSink* metric_sink)
    : pool_(&pool), metric_sink_(metric_sink), engine_desc_bytes_(std::move(engine_desc_bytes)) {
  service_ = std::make_unique<UMBPPeerServiceImpl>(pool_, metric_sink_, engine_desc_bytes_);
}

PeerServiceServer::PeerServiceServer(BackendRegistry* registry,
                                     std::vector<uint8_t> engine_desc_bytes,
                                     MetricSink* metric_sink)
    : owned_pool_(registry == nullptr
                      ? nullptr
                      : std::make_unique<PeerPool>(registry, MakeSingleBackendPolicy())),
      pool_(owned_pool_.get()),
      metric_sink_(metric_sink),
      engine_desc_bytes_(std::move(engine_desc_bytes)) {
  service_ = std::make_unique<UMBPPeerServiceImpl>(pool_, metric_sink_, engine_desc_bytes_);
}

PeerServiceServer::~PeerServiceServer() { Stop(); }

bool PeerServiceServer::Start(uint16_t port) {
  std::string address = "0.0.0.0:" + std::to_string(port);

  grpc::ServerBuilder builder;
  ApplyGrpcLimits(&builder);
  // Disable gRPC port sharing so requests cannot reach another peer's backends on the same port.
  builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
  // The master pings a connection that carries no calls (PeerWatch), and other nodes go on
  // pinging while a call takes its time (PeerChannelArgs).
  builder.AddChannelArgument(GRPC_ARG_HTTP2_MAX_PING_STRIKES, 0);

  // gRPC's default sync poller pool is small, and every peer RPC that stages
  // SSD bytes occupies one of those threads for the whole device read.  On a
  // loopback read (reader and owner are the same node) the default pool is the
  // binding constraint rather than the drive — the same head-of-line blocking
  // the master server widens its pool for.  Tunable for large deployments.
  {
    auto env_pollers = [](const char* name, int def) -> int {
      const char* v = std::getenv(name);
      if (v == nullptr) return def;
      char* end = nullptr;
      long n = std::strtol(v, &end, 10);
      return (end == v || n <= 0) ? def : static_cast<int>(n);
    };
    const int min_pollers = env_pollers("UMBP_PEER_MIN_POLLERS", 8);
    int max_pollers = env_pollers("UMBP_PEER_MAX_POLLERS", 64);
    if (max_pollers < min_pollers) max_pollers = min_pollers;
    builder.SetSyncServerOption(grpc::ServerBuilder::SyncServerOption::MIN_POLLERS, min_pollers);
    builder.SetSyncServerOption(grpc::ServerBuilder::SyncServerOption::MAX_POLLERS, max_pollers);
  }

  int selected_port = 0;
  builder.AddListeningPort(address, grpc::InsecureServerCredentials(), &selected_port);
  builder.RegisterService(service_.get());
  server_ = builder.BuildAndStart();

  if (!server_) {
    MORI_UMBP_ERROR("[PeerService] Failed to start on {} (port may be in use)", address);
    return false;
  }
  if (selected_port <= 0 || selected_port > std::numeric_limits<uint16_t>::max()) {
    MORI_UMBP_ERROR("[PeerService] invalid selected port {} for {}", selected_port, address);
    server_->Shutdown();
    server_->Wait();
    server_.reset();
    return false;
  }
  bound_port_ = static_cast<uint16_t>(selected_port);
  MORI_UMBP_INFO("[PeerService] Listening on 0.0.0.0:{}", bound_port_);
  return true;
}

void PeerServiceServer::Stop() {
  if (server_) {
    MORI_UMBP_INFO("[PeerService] Shutting down");
    // A port that refuses connections tells other nodes that nothing here copies from or
    // to their memory any more (DirectCopiesEnded).
    service_->EndDirectCopies();
    const auto deadline = std::chrono::system_clock::now() + GrpcShutdownDeadline();
    server_->Shutdown(deadline);
    // Block until every in-flight handler has returned (Shutdown's deadline
    // force-cancels any that overrun).  This guarantees no RPC handler is still
    // touching borrowed state (pool_ and its backends) after Stop()
    // returns, so PoolClient can safely tear it down next.
    server_->Wait();
    server_.reset();
    bound_port_ = 0;
  }
}

}  // namespace mori::umbp
