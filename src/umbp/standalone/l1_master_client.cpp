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
#include "umbp/standalone/l1_master_client.h"

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <random>
#include <utility>

#include "mori/utils/mori_log.hpp"
#include "umbp.grpc.pb.h"
#include "umbp/common/grpc_limits.h"

namespace mori::umbp::standalone {
namespace {

using Stub = ::umbp::UMBPMaster::Stub;
using SteadyClock = std::chrono::steady_clock;

Stub* AsStub(const std::shared_ptr<void>& stub) { return static_cast<Stub*>(stub.get()); }

// Tells one session of a server from the next, also across its restarts.
uint64_t NewSession() {
  std::random_device random;
  uint64_t id = 0;
  while (id == 0) id = (uint64_t{random()} << 32) | random();
  return id;
}

// Keys one `Duplicates` answer carries at most: a store that wants more asks
// again.
constexpr size_t kDuplicateKeys = 16384;

int64_t NowNanos() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now().time_since_epoch())
      .count();
}

void SetDeadline(grpc::ClientContext* context, std::chrono::milliseconds within) {
  context->set_deadline(std::chrono::system_clock::now() + within);
}

::umbp::L1KeyRun::Kind ToProto(l1::MasterEvents::Kind kind) {
  switch (kind) {
    case l1::MasterEvents::Kind::kHold:
      return ::umbp::L1KeyRun::HOLD;
    case l1::MasterEvents::Kind::kDrop:
      return ::umbp::L1KeyRun::DROP;
    default:
      return ::umbp::L1KeyRun::ASK;
  }
}

}  // namespace

L1MasterClient::L1MasterClient(Config config, l1::PoolManager* pools)
    : config_(std::move(config)), pools_(pools) {
  grpc::ChannelArguments args;
  ApplyGrpcLimits(&args);
  auto channel =
      grpc::CreateCustomChannel(config_.master_address, grpc::InsecureChannelCredentials(), args);
  stub_ = std::shared_ptr<void>(::umbp::UMBPMaster::NewStub(channel).release(),
                                [](void* stub) { delete static_cast<Stub*>(stub); });
  for (size_t peer = 0; peer < config_.peer_addresses.size() && peer < 32; ++peer) {
    peer_bits_[config_.peer_addresses[peer]] |= uint32_t{1} << peer;
  }
}

L1MasterClient::~L1MasterClient() { Stop(); }

void L1MasterClient::Start() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (thread_.joinable() || stopping_) return;
  thread_ = std::thread(&L1MasterClient::Run, this);
}

void L1MasterClient::Stop() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) return;
    stopping_ = true;
  }
  wake_.notify_all();
  if (thread_.joinable()) thread_.join();
  // Nothing hands the pools' questions over any more, or tells them of a key
  // that was taken back: from here on they write their last copies.
  pools_->MasterLost();
  if (!connected_.exchange(false)) return;
  // A new session that holds nothing: the master drops what this server
  // stood for now, not when it has been silent for long enough.
  ::umbp::L1SyncRequest request;
  request.set_node_id(config_.node_id);
  request.set_session(NewSession());
  request.set_seq(1);
  request.set_l1_address(config_.l1_address);
  ::umbp::L1SyncResponse response;
  grpc::ClientContext context;
  SetDeadline(&context, config_.stop_deadline);
  (void)AsStub(stub_)->L1Sync(&context, request, &response);
}

bool L1MasterClient::Wait(std::chrono::milliseconds time) {
  std::unique_lock<std::mutex> lock(mutex_);
  wake_.wait_for(lock, time, [this] { return stopping_; });
  return !stopping_;
}

void L1MasterClient::Run() {
  Stub* const stub = AsStub(stub_);
  uint64_t session = 0;
  uint64_t seq = 0;
  l1::MasterEvents batch;
  bool pending = false;  // `batch` has not been answered
  bool up = false;       // the master answers
  bool said_unsupported = false;
  auto last_answer = SteadyClock::now();
  while (Wait(std::chrono::milliseconds(0))) {
    if (!up) {
      // Is the master there, and does it keep a directory? A call of no
      // session: it answers `restart` and changes nothing.
      ::umbp::L1SyncRequest probe;
      probe.set_node_id(config_.node_id);
      ::umbp::L1SyncResponse answer;
      grpc::ClientContext context;
      SetDeadline(&context, config_.call_deadline);
      const grpc::Status status = stub->L1Sync(&context, probe, &answer);
      if (!status.ok()) {
        const bool unsupported = status.error_code() == grpc::StatusCode::UNIMPLEMENTED;
        if (unsupported && !said_unsupported) {
          said_unsupported = true;
          MORI_UMBP_WARN(
              "[L1Master] the master at {} keeps no L1 directory (it predates the call): this "
              "server writes every last copy itself and probes every peer; asked again every "
              "{} s",
              config_.master_address,
              std::chrono::duration_cast<std::chrono::seconds>(config_.unsupported_interval)
                  .count());
        }
        if (!Wait(unsupported ? config_.unsupported_interval : config_.probe_interval)) return;
        continue;
      }
      up = true;
      pending = false;
      last_answer = SteadyClock::now();
    }
    if (!pending) {
      batch = pools_->TakeMasterEvents();
      if (batch.restart) {
        session = NewSession();
        seq = 0;
      }
      ++seq;
      pending = true;
    }
    ::umbp::L1SyncRequest request;
    request.set_node_id(config_.node_id);
    request.set_session(session);
    request.set_seq(seq);
    request.set_l1_address(config_.l1_address);
    for (const std::string& peer : config_.peer_addresses) request.add_peers(peer);
    request.set_takes_keys(batch.takes_keys);
    request.set_complete(batch.complete);
    request.set_unnamed(batch.unnamed);
    request.set_skips_unshared(config_.skips_unshared);
    for (const l1::MasterEvents::Run& run : batch.runs) {
      auto* out = request.add_runs();
      out->set_kind(ToProto(run.kind));
      out->set_space(run.space);
      for (const std::string& key : run.keys) out->add_keys(key);
    }
    ::umbp::L1SyncResponse response;
    grpc::ClientContext context;
    SetDeadline(&context, config_.call_deadline);
    const grpc::Status status = stub->L1Sync(&context, request, &response);
    if (status.ok() && !response.restart()) {
      l1::MasterReply reply;
      reply.granted.assign(response.granted().begin(), response.granted().end());
      reply.unshared = response.unshared();
      for (const auto& run : response.runs()) {
        l1::MasterReply::Keys keys{run.space(), {run.keys().begin(), run.keys().end()}};
        if (run.kind() == ::umbp::L1KeyRun::TAKEN_BACK) {
          reply.taken_back.push_back(std::move(keys));
        } else if (run.kind() == ::umbp::L1KeyRun::STORE_DROPPED) {
          reply.store_dropped.push_back(std::move(keys));
        } else if (run.kind() == ::umbp::L1KeyRun::STORE_DROPPING) {
          reply.store_dropping.push_back(std::move(keys));
        }
      }
      pools_->ApplyMasterReply(batch, reply);
      answered_.fetch_add(1, std::memory_order_relaxed);
      pending = false;
      last_answer = SteadyClock::now();
      if (!connected_.exchange(true)) {
        MORI_UMBP_INFO("[L1Master] session with the master at {} as {} (l1 address {})",
                       config_.master_address, config_.node_id,
                       config_.l1_address.empty() ? "none" : config_.l1_address);
      }
      // While either side has more, the next batch follows at once; while
      // things happen, soon; otherwise at the idle pace.
      if (batch.more || response.more()) continue;
      const bool busy = !batch.runs.empty() || response.runs_size() != 0;
      if (!Wait(busy ? config_.busy_interval : config_.interval)) return;
      continue;
    }
    if (status.ok()) {
      // The master does not know this session: it restarted, or dropped a
      // server it had not heard from. The next batch opens a new one.
      MORI_UMBP_WARN("[L1Master] the master does not know this server's session: a new one");
      pools_->MasterLost();
      connected_.store(false);
      pending = false;
      last_answer = SteadyClock::now();
      // A session it will not open is not asked for at every turn.
      if (!Wait(seq == 1 ? config_.unsupported_interval : config_.interval)) return;
      continue;
    }
    // No answer. Said again for a while: the master applies a batch once.
    if (status.error_code() != grpc::StatusCode::UNIMPLEMENTED &&
        SteadyClock::now() - last_answer < config_.lost_after) {
      if (!Wait(config_.interval)) return;
      continue;
    }
    MORI_UMBP_WARN(
        "[L1Master] no answer from the master at {} ({}): this server writes every last copy "
        "itself and probes every peer until it answers again",
        config_.master_address, status.error_message());
    pools_->MasterLost();
    connected_.store(false);
    pending = false;
    up = false;
  }
}

bool L1MasterClient::Locate(const std::string& space, const std::vector<std::string>& keys,
                            std::vector<uint32_t>* holders, uint32_t* unknown) {
  if (!connected_.load(std::memory_order_relaxed)) return false;
  const int64_t now = NowNanos();
  if (now < locate_not_before_ns_.load(std::memory_order_relaxed)) return false;
  ::umbp::L1LocateRequest request;
  request.set_node_id(config_.node_id);
  request.set_space(space);
  for (const std::string& key : keys) request.add_keys(key);
  ::umbp::L1LocateResponse response;
  grpc::ClientContext context;
  SetDeadline(&context, config_.locate_deadline);
  const grpc::Status status = AsStub(stub_)->L1Locate(&context, request, &response);
  if (!status.ok() || static_cast<size_t>(response.holders_size()) != keys.size()) {
    // A fetch does not wait for the master twice in a row.
    locate_not_before_ns_.store(
        now + std::chrono::duration_cast<std::chrono::nanoseconds>(config_.locate_retry).count(),
        std::memory_order_relaxed);
    return false;
  }
  // The master names servers by their L1 address; this server reads from the
  // ones it lists as peers, under the name it lists them by. A peer the
  // master does not answer for is one it may hold anything: probed as before.
  std::vector<uint32_t> bits(static_cast<size_t>(response.servers_size()), 0);
  uint32_t answered = 0;
  for (int i = 0; i < response.servers_size(); ++i) {
    const auto peer = peer_bits_.find(response.servers(i));
    if (peer == peer_bits_.end()) continue;  // not a server this one reads from
    bits[static_cast<size_t>(i)] = peer->second;
    answered |= peer->second;
  }
  *unknown = 0;
  for (const auto& peer : peer_bits_) *unknown |= peer.second & ~answered;
  holders->assign(keys.size(), 0);
  for (size_t k = 0; k < keys.size(); ++k) {
    uint32_t named = response.holders(static_cast<int>(k));
    for (size_t i = 0; named != 0 && i < bits.size(); ++i, named >>= 1) {
      if ((named & 1) != 0) (*holders)[k] |= bits[i];
    }
  }
  return true;
}

bool L1MasterClient::Duplicates(size_t max_keys, l1::StoreMedium medium,
                                std::vector<l1::MasterReply::Keys>* named) {
  if (!connected_.load(std::memory_order_relaxed)) return false;
  const int64_t now = NowNanos();
  if (now < duplicates_not_before_ns_.load(std::memory_order_relaxed)) return false;
  ::umbp::L1DuplicatesRequest request;
  request.set_node_id(config_.node_id);
  const auto wanted = static_cast<uint32_t>(std::min(max_keys, kDuplicateKeys));
  if (medium == l1::StoreMedium::kSsd) {
    request.set_ssd_keys(wanted);
  } else {
    request.set_max_keys(wanted);
  }
  request.set_min_age_ms(static_cast<uint32_t>(config_.duplicate_age.count()));
  ::umbp::L1DuplicatesResponse response;
  grpc::ClientContext context;
  SetDeadline(&context, config_.duplicates_deadline);
  const grpc::Status status = AsStub(stub_)->L1Duplicates(&context, request, &response);
  if (!status.ok()) {
    // The store goes by the pools of its own server and its own order
    // meanwhile. A master that predates the call is not asked soon again.
    const auto wait = status.error_code() == grpc::StatusCode::UNIMPLEMENTED
                          ? config_.unsupported_interval
                          : config_.duplicates_retry;
    duplicates_not_before_ns_.store(
        now + std::chrono::duration_cast<std::chrono::nanoseconds>(wait).count(),
        std::memory_order_relaxed);
    return false;
  }
  named->reserve(named->size() + static_cast<size_t>(response.runs_size()));
  for (const auto& run : response.runs()) {
    named->push_back(l1::MasterReply::Keys{run.space(), {run.keys().begin(), run.keys().end()}});
  }
  return true;
}

}  // namespace mori::umbp::standalone
