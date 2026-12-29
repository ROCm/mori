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
// SPDX-License-Identifier: MIT
// CPU-only peer RPC tests: real clients and PoolManager grants, with
// host memory standing in for an external allocation. No HIP call is issued.
#include <fcntl.h>
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <poll.h>
#include <spawn.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "umbp/l1/l1_service.h"
#include "umbp_l1.grpc.pb.h"

namespace mori::umbp::l1 {
namespace {
namespace pb = ::umbp::l1;
using namespace std::chrono_literals;

std::string RpcDescriptor(uint64_t bytes = 16) {
  std::string out = "L1FBR001";
  out.append(64, 'r');
  for (uint64_t field : {bytes, uint64_t{0}, bytes, uint64_t{2}, uint64_t{4}})
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>(field >> (8 * i)));
  return out + "test";
}

class RpcMemory final : public MemoryApi {
 public:
  bool SupportsFabric() const override { return true; }
  bool Allocate(int, uint64_t, void**, ExportedMemory*, std::string*) override { return false; }
  void Free(int, void*, uint64_t) override { ADD_FAILURE() << "external allocation freed"; }
  bool Import(int, const std::string&, uint64_t offset, void** base, void** mapped,
              std::string*) override {
    if (importing) importing();
    *mapped = bytes_;
    *base = bytes_ + offset;
    return true;
  }
  void Unimport(int, void*) override {
    if (releasing) releasing();
    ++released;
  }
  bool Copy(int, void*, int, const void*, uint64_t, std::string*) override {
    ADD_FAILURE() << "probe/read-grant tests must not copy payload";
    return false;
  }
  bool Synchronize(int, std::string*) override { return true; }

  std::function<void()> importing, releasing;
  std::atomic<int> released{0};

 private:
  char bytes_[32768]{};
};

// A controllable peer loses a reply or stalls before handling a release. Its
// wait also observes cancellation, so the passing tests do not leave handlers
// behind. Unblock lets the old long-deadline implementation fail in four
// seconds, rather than making the regression itself wait for 120 seconds.
class ControlledPeer : public pb::UMBPL1Pool::Service {
 public:
  enum class Block { kNone, kProbe, kAcquireReply, kReleaseRequest, kCommit };
  explicit ControlledPeer(PoolManager* owner = nullptr) : owner_(owner) {}
  std::atomic<Block> blocked{Block::kNone};
  std::function<void(pb::AcquireReadResponse*)> rewrite;
  std::atomic<int> releases{0};
  std::atomic<int64_t> commit_deadline_ms{0};

  void Unblock() { blocked = Block::kNone; }
  grpc::Status PeerProbe(grpc::ServerContext* context, const pb::PeerProbeRequest* request,
                         pb::PeerProbeResponse* response) override {
    if (!Wait(context, Block::kProbe)) return Cancelled();
    PeerProbeResult result;
    result.incarnation = "empty-peer";
    if (owner_) {
      result = owner_->Probe(request->group(), {request->keys().begin(), request->keys().end()},
                             {request->unit_bytes().begin(), request->unit_bytes().end()});
    }
    response->set_ok(result.status.ok);
    response->set_error(result.status.error);
    response->set_incarnation(result.incarnation);
    response->set_available(result.available);
    response->set_read_epoch(result.read_epoch);
    return grpc::Status::OK;
  }
  grpc::Status AcquireRead(grpc::ServerContext* context, const pb::AcquireReadRequest* request,
                           pb::AcquireReadResponse* response) override {
    PeerReadRequest read{request->operation_id(),
                         request->expected_incarnation(),
                         request->group(),
                         {request->keys().begin(), request->keys().end()},
                         {request->unit_bytes().begin(), request->unit_bytes().end()}};
    auto result = owner_->AcquireRead(read);
    response->set_ok(result.status.ok);
    response->set_error(result.status.error);
    response->set_incarnation(result.incarnation);
    response->set_available(result.available);
    for (const auto& handle : result.handles) response->add_handles(handle);
    // An owner from before `by_slot`: every region of every key.
    for (const auto& key : result.slots) {
      for (const auto& region : result.sources[key.source]) {
        auto* out = response->add_regions();
        out->set_handle_index(region.handle_index + 1);
        out->set_offset(region.offset + key.slot * region.bytes);
        out->set_bytes(region.bytes);
      }
    }
    if (rewrite) rewrite(response);
    if (!Wait(context, Block::kAcquireReply)) return Cancelled();
    return grpc::Status::OK;
  }
  grpc::Status ReleaseRead(grpc::ServerContext* context, const pb::ReleaseReadRequest* request,
                           pb::StatusResponse* response) override {
    if (!Wait(context, Block::kReleaseRequest)) return Cancelled();
    ++releases;
    auto result = owner_->ReleaseRead(request->operation_id(), request->expected_incarnation(),
                                      request->drained());
    response->set_ok(result.ok);
    response->set_error(result.error);
    response->set_owner_incarnation(owner_->Incarnation());
    return grpc::Status::OK;
  }
  grpc::Status Commit(grpc::ServerContext* context, const pb::CommitRequest*,
                      pb::StatusResponse* response) override {
    commit_deadline_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             context->deadline() - std::chrono::system_clock::now())
                             .count();
    if (!Wait(context, Block::kCommit)) return Cancelled();
    response->set_ok(true);
    return grpc::Status::OK;
  }

 private:
  bool Wait(grpc::ServerContext* context, Block point) {
    while (blocked == point && !context->IsCancelled()) std::this_thread::sleep_for(10ms);
    return !context->IsCancelled();
  }
  static grpc::Status Cancelled() {
    return {grpc::StatusCode::CANCELLED, "injected delayed peer control RPC"};
  }
  PoolManager* owner_;
};

class PeerServer {
 public:
  explicit PeerServer(ControlledPeer& service) : PeerServer(static_cast<grpc::Service&>(service)) {
    controlled_ = &service;
  }
  explicit PeerServer(grpc::Service& service) {
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    server_ = builder.BuildAndStart();
    if (!server_ || !port) throw std::runtime_error("could not start CPU test peer");
    address = "127.0.0.1:" + std::to_string(port);
    peer = MakeL1Peer(address);
  }
  ~PeerServer() {
    if (controlled_) controlled_->Unblock();
    server_->Shutdown();
  }
  std::shared_ptr<PeerApi> peer;
  std::string address;

 private:
  ControlledPeer* controlled_ = nullptr;
  std::unique_ptr<grpc::Server> server_;
};

class L1PeerRpcTest : public ::testing::Test {
 protected:
  void SetUp() override {
    owner = std::make_unique<PoolManager>(std::make_shared<RpcMemory>());
    Attach(*owner, "source");
    ASSERT_EQ(owner->Allocate("source", 1).slots, (std::vector<uint32_t>{0}));
    ASSERT_TRUE(owner->Apply("source", {{OpKind::kPublish, 0, "a"}}).ok);
  }
  void Attach(PoolManager& manager, const std::string& id) {
    ASSERT_TRUE(manager.Attach(id, "g", 0, 16, {RpcDescriptor(), 0, "hip_fabric"}).status.ok);
    ASSERT_TRUE(manager.BindLayout(id, Layout{1, {{0, 16}}}).ok);
  }
  void CheckReadTimeout(ControlledPeer::Block point) {
    ControlledPeer service(owner.get());
    PeerServer server(service);
    const PeerReadRequest request{"1:rpc-read", owner->Incarnation(), "g", {"a"}, {16}};
    auto release = [&] {
      return server.peer->ReleaseRead(request.operation_id, request.expected_incarnation, true);
    };
    const bool acquire = point == ControlledPeer::Block::kAcquireReply;
    SCOPED_TRACE(acquire ? "lost Acquire reply" : "lost Release request");
    if (!acquire) ASSERT_TRUE(server.peer->AcquireRead(request).status.ok);
    service.blocked = point;
    auto pending = std::async(std::launch::async, [&] {
      if (!acquire) return release().status;
      const auto read = server.peer->AcquireRead(request);
      EXPECT_TRUE(read.incarnation.empty());  // A lost reply cannot prove an owner restart.
      return read.status;
    });
    const bool bounded = pending.wait_for(4s) == std::future_status::ready;
    if (!bounded) service.Unblock();  // Bound failures of the old 120-second deadline too.
    EXPECT_FALSE(pending.get().ok);
    EXPECT_TRUE(bounded);
    EXPECT_FALSE(owner->Apply("source", {{OpKind::kPublish, 0, "replacement"}}).ok);
    service.Unblock();
    ASSERT_TRUE(release().status.ok);
    EXPECT_TRUE(release().status.ok);
    EXPECT_TRUE(owner->Apply("source", {{OpKind::kPublish, 0, "replacement"}}).ok);
    EXPECT_FALSE(server.peer->AcquireRead(request).status.ok);
  }
  std::unique_ptr<PoolManager> owner;
};

TEST_F(L1PeerRpcTest, SlowProbeLeavesTimeForAHealthyPeer) {
  ControlledPeer slow;
  slow.blocked = ControlledPeer::Block::kProbe;
  ControlledPeer healthy(owner.get());
  PeerServer slow_server(slow), healthy_server(healthy);
  PoolManager destination(std::make_shared<RpcMemory>());
  destination.ConfigurePeers({slow_server.peer, healthy_server.peer});
  Attach(destination, "destination");
  FetchOptions options;
  options.probe_only = true;
  auto pending = std::async(std::launch::async,
                            [&] { return destination.Fetch("destination", {"a"}, options); });
  const bool bounded = pending.wait_for(4s) == std::future_status::ready;
  slow.Unblock();
  const auto result = pending.get();
  EXPECT_TRUE(bounded) << "one slow peer consumed the local Fetch deadline";
  EXPECT_TRUE(result.status.ok) << result.status.error;
  EXPECT_EQ(result.available, 1u);
}

TEST_F(L1PeerRpcTest, LostAcquireReplyKeepsSourcePinnedUntilConfirmedRelease) {
  CheckReadTimeout(ControlledPeer::Block::kAcquireReply);
}

TEST_F(L1PeerRpcTest, ReleaseTimeoutDoesNotUnpinAndConfirmedRetryIsIdempotent) {
  CheckReadTimeout(ControlledPeer::Block::kReleaseRequest);
}

// A store that takes what it is given: the server over it writes its own
// last copies, which is what Holds asks.
class TakingStore final : public BackingStore {
 public:
  bool AddMemory(void*, uint64_t, int, std::string*, const ExternalMemory* = nullptr) override {
    return true;
  }
  void RemoveMemory(void*) override {}
  std::vector<bool> Write(const std::string&, const std::vector<Block>& blocks) override {
    return std::vector<bool>(blocks.size(), true);
  }
  std::vector<bool> Read(const std::string&, const std::vector<Block>& blocks) override {
    return std::vector<bool>(blocks.size(), false);
  }
  std::vector<bool> Contains(const std::string&, const std::vector<std::string>& keys) override {
    return std::vector<bool>(keys.size(), false);
  }
};

TEST_F(L1PeerRpcTest, HoldsAnswersPerKeyAndAnOwnerFromBeforeTheCallHoldsNothing) {
  auto writer = std::make_shared<PoolManager>(std::make_shared<RpcMemory>());
  writer->SetBackingStore(std::make_shared<TakingStore>(), BackingStoreOptions{});
  Attach(*writer, "source");
  ASSERT_EQ(writer->Allocate("source", 1).slots, (std::vector<uint32_t>{0}));
  ASSERT_TRUE(writer->Apply("source", {{OpKind::kPublish, 0, "a"}}).ok);
  auto service = MakeL1PoolService(writer);
  PeerServer current(*service);
  const auto answer = current.peer->Holds("g", {"missing", "a"}, {16});
  ASSERT_TRUE(answer.status.ok) << answer.status.error;
  EXPECT_EQ(answer.held, (std::vector<bool>{false, true}));
  EXPECT_FALSE(current.peer->Holds("g", {"a"}, {17}).status.ok);  // another shape, as PeerProbe
  // The asker's store generation travels with the question.
  EXPECT_EQ(current.peer->Holds("g", {"a"}, {16}, "", 7).held, (std::vector<bool>{false}));
  // A server with no store under its pools writes nothing: it holds nothing.
  auto bare = MakeL1PoolService(std::shared_ptr<PoolManager>(owner.get(), [](PoolManager*) {}));
  PeerServer unbacked(*bare);
  EXPECT_EQ(unbacked.peer->Holds("g", {"a"}, {16}).held, (std::vector<bool>{false}));
  // ControlledPeer implements the service as it was before PeerHolds: the
  // call comes back UNIMPLEMENTED, and nothing counts as held.
  ControlledPeer old(owner.get());
  PeerServer old_server(old);
  const auto none = old_server.peer->Holds("g", {"a"}, {16});
  EXPECT_FALSE(none.status.ok);
  EXPECT_TRUE(none.held.empty());
  EXPECT_TRUE(old_server.peer->Probe("g", {"a"}, {16}).status.ok);  // the peer itself is fine
}

// Where every region of every key granted lies, key by key.
std::vector<PeerReadRegion> Places(const PeerReadResult& read) {
  std::vector<PeerReadRegion> places;
  for (const auto& key : read.slots) {
    for (PeerReadRegion region : read.sources.at(key.source)) {
      region.offset += key.slot * region.bytes;
      places.push_back(region);
    }
  }
  return places;
}

class L1PeerWireTest : public ::testing::TestWithParam<std::tuple<uint32_t, uint32_t, uint32_t>> {};

// One grant, asked for again and again: by this reader of an owner that knows
// `by_slot` and of one from before it, and by a reader from before it.
TEST_P(L1PeerWireTest, RoundTripsPreserveRegionsAndOneReplayableGrant) {
  const auto [slots, regions, pools] = GetParam();
  auto owner = std::make_shared<PoolManager>(std::make_shared<RpcMemory>());
  Layout layout{slots, {}};
  uint64_t bytes = 0;
  PeerReadRequest read{"1:wire", owner->Incarnation(), "g", {}, {}};
  for (uint32_t r = 0; r < regions; ++r) {
    layout.regions.push_back({bytes, r + 1});
    read.unit_bytes.push_back(r + 1);
    bytes += slots * (r + 1);
  }
  std::vector<std::string> handles;
  for (uint32_t p = 0; p < pools; ++p) {
    // Same opaque token, different complete descriptor: do not dedup a prefix.
    handles.push_back(RpcDescriptor(bytes + p));
    const std::string id = std::to_string(p);
    ASSERT_TRUE(owner->Attach(id, "g", 0, bytes, {handles.back(), 0, "hip_fabric"}).status.ok);
    ASSERT_TRUE(owner->BindLayout(id, layout).ok);
    ASSERT_EQ(owner->Allocate(id, slots).slots.size(), slots);
  }
  for (uint32_t s = 0; s < slots; ++s) {
    read.keys.push_back(std::to_string(s));
    ASSERT_TRUE(
        owner->Apply(std::to_string(s % pools), {{OpKind::kPublish, s, read.keys.back()}}).ok);
  }
  auto service = MakeL1PoolService(owner);
  PeerServer server(*service);
  ControlledPeer before(owner.get());
  PeerServer server_before(before);
  const auto check = [&](const std::vector<PeerReadRegion>& places) {
    ASSERT_EQ(places.size(), slots * regions);
    for (uint32_t i = 0; i < slots * regions; ++i) {
      EXPECT_EQ(places[i].handle_index, (i / regions) % pools);
      EXPECT_EQ(places[i].offset,
                layout.regions[i % regions].offset + (i / regions) * read.unit_bytes[i % regions]);
      EXPECT_EQ(places[i].bytes, read.unit_bytes[i % regions]);
    }
  };
  for (PeerServer* from : {&server, &server, &server_before}) {
    const auto decoded = from->peer->AcquireRead(read);
    ASSERT_TRUE(decoded.status.ok);
    EXPECT_EQ(decoded.available, slots);
    EXPECT_EQ(decoded.handles, handles);
    EXPECT_EQ(decoded.sources.size(), from == &server ? pools : slots);
    check(Places(decoded));
  }
  const auto stub = pb::UMBPL1Pool::NewStub(
      grpc::CreateChannel(server.address, grpc::InsecureChannelCredentials()));
  pb::AcquireReadRequest request;
  request.set_operation_id(read.operation_id);
  request.set_expected_incarnation(read.expected_incarnation);
  request.set_group(read.group);
  for (const auto& key : read.keys) request.add_keys(key);
  for (const auto unit : read.unit_bytes) request.add_unit_bytes(unit);
  for (bool by_slot : {false, true}) {
    pb::AcquireReadResponse reply;
    grpc::ClientContext context;
    request.set_by_slot(by_slot);
    ASSERT_TRUE(stub->AcquireRead(&context, request, &reply).ok());
    ASSERT_TRUE(reply.ok()) << reply.error();
    std::vector<PeerReadRegion> spelled_out;
    for (const auto& region : reply.regions())
      spelled_out.push_back({region.handle_index() - 1, region.offset(), region.bytes()});
    if (by_slot) {
      EXPECT_TRUE(spelled_out.empty());
      EXPECT_EQ(static_cast<uint32_t>(reply.key_slots_size()), slots);
    } else {
      EXPECT_EQ(reply.sources_size() + reply.key_slots_size(), 0);
      check(spelled_out);
    }
  }
  EXPECT_FALSE(owner->Apply("0", {{OpKind::kPublish, 0, "replacement"}}).ok);
  EXPECT_TRUE(
      server.peer->ReleaseRead(read.operation_id, read.expected_incarnation, true).status.ok);
  EXPECT_TRUE(owner->Apply("0", {{OpKind::kPublish, 0, "replacement"}}).ok);
  EXPECT_FALSE(server.peer->AcquireRead(read).status.ok);
}

// The regions of every key fit in a reply only for so many keys.
TEST_F(L1PeerRpcTest, OnlyAReaderThatTakesSlotsMayNameManyKeys) {
  auto service = MakeL1PoolService(std::shared_ptr<PoolManager>(owner.get(), [](PoolManager*) {}));
  PeerServer server(*service);
  // How many a server takes is in its answer to a probe; one from before says nothing.
  EXPECT_GT(server.peer->Probe("g", {"a"}, {16}).max_keys, 1000u);
  ControlledPeer before(owner.get());
  EXPECT_EQ(PeerServer(before).peer->Probe("g", {"a"}, {16}).max_keys, 0u);
  const auto stub = pb::UMBPL1Pool::NewStub(
      grpc::CreateChannel(server.address, grpc::InsecureChannelCredentials()));
  for (bool by_slot : {false, true}) {
    pb::AcquireReadRequest request;
    request.set_operation_id(by_slot ? "1:slots" : "1:regions");
    request.set_expected_incarnation(owner->Incarnation());
    request.set_group("other");
    for (int i = 0; i < 1000; ++i) request.add_keys("missing");
    for (int i = 0; i < 9; ++i) request.add_unit_bytes(16);
    request.set_by_slot(by_slot);
    pb::AcquireReadResponse reply;
    grpc::ClientContext context;
    ASSERT_TRUE(stub->AcquireRead(&context, request, &reply).ok());
    EXPECT_EQ(reply.ok(), by_slot) << reply.error();
    EXPECT_EQ(reply.incarnation(), owner->Incarnation());
    EXPECT_EQ(reply.available(), 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(Shapes, L1PeerWireTest,
                         ::testing::Values(std::make_tuple(1u, 1u, 1u), std::make_tuple(4u, 3u, 2u),
                                           std::make_tuple(128u, 16u, 1u)));

class L1MalformedHandleTest : public L1PeerRpcTest, public ::testing::WithParamInterface<int> {};

TEST_P(L1MalformedHandleTest, RejectsBeforeCopyAndFetchReleasesTheGrant) {
  ControlledPeer service(owner.get());
  service.rewrite = [kind = GetParam()](pb::AcquireReadResponse* response) {
    if (response->regions_size() == 0) return;
    auto* region = response->mutable_regions(0);
    if (kind == 0) region->set_handle_index(0);
    if (kind == 1) region->set_handle_index(response->handles_size() + 1);
    if (kind == 2) response->set_handles(0, "");
    if (kind == 3) response->add_handles("");
  };
  PeerServer server(service);
  PoolManager destination(std::make_shared<RpcMemory>());
  destination.ConfigurePeers({server.peer});
  Attach(destination, "destination");
  FetchOptions options;
  options.dst_slots = destination.Allocate("destination", 1).slots;
  const auto result = destination.Fetch("destination", {"a"}, options);
  EXPECT_TRUE(result.status.ok);  // A rejected remote read permits normal recomputation.
  EXPECT_TRUE(result.slots.empty());
  EXPECT_EQ(result.copied_bytes, 0u);
  EXPECT_FALSE(result.completion_unknown);
  EXPECT_EQ(service.releases.load(), 1);
  EXPECT_TRUE(owner->Apply("source", {{OpKind::kPublish, 0, "replacement"}}).ok);
  EXPECT_TRUE(destination.Apply("destination", {{OpKind::kPublish, 0, "recomputed"}}).ok);
}

// Missing/out-of-range index; empty referenced/unreferenced dictionary entry.
INSTANTIATE_TEST_SUITE_P(References, L1MalformedHandleTest, ::testing::Range(0, 4));

class ClientPolicyService final : public ControlledPeer {
 public:
  std::atomic<bool> open_fabric{false};
  std::atomic<bool> open_metadata{true};
  grpc::Status Attach(grpc::ServerContext*, const pb::AttachRequest*,
                      pb::AttachResponse* out) override {
    out->set_ok(true);
    out->set_owner_incarnation("before-restart");
    return grpc::Status::OK;
  }
  grpc::Status Open(grpc::ServerContext*, const pb::OpenRequest*, pb::OpenResponse* out) override {
    out->set_ok(true);
    out->set_num_slots(1);
    if (open_metadata) {
      out->set_memory_kind(open_fabric ? "hip_fabric" : "hip_ipc");
      out->set_owner_incarnation("after-restart");
    }
    return grpc::Status::OK;
  }
  grpc::Status Fetch(grpc::ServerContext*, const pb::FetchRequest*, pb::FetchResponse*) override {
    return {grpc::StatusCode::UNAVAILABLE, "injected connection loss"};
  }
  grpc::Status Detach(grpc::ServerContext*, const pb::PoolRequest* in,
                      pb::StatusResponse* out) override {
    out->set_ok(in->expected_incarnation().empty() ||
                in->expected_incarnation() == "after-restart");
    if (!out->ok()) out->set_error("owner incarnation changed");
    return grpc::Status::OK;
  }
};

TEST(L1ClientPolicyTest, IPCPreservesRestartDetachAndFabricKeepsItsFence) {
  ClientPolicyService service;
  PeerServer server(service);
  EXPECT_FALSE(server.peer->Probe("g", {"a"}, {16}).status.ok);
  for (bool fabric : {false, true}) {
    service.open_fabric = fabric;
    L1Client client(server.address);
    const ExternalMemory external{"unused-test-handle", 0, fabric ? "hip_fabric" : "hip_ipc"};
    ASSERT_TRUE(client.Attach("pool", "g", 0, 16, external).status.ok);
    ASSERT_TRUE(client.Open("pool").status.ok);  // Must not replace the original Attach fence.
    FetchOptions options;
    options.dst_slots = {0};
    EXPECT_EQ(client.Fetch("pool", {"a"}, options).completion_unknown, fabric);
    EXPECT_EQ(client.Detach("pool").ok, !fabric);
    L1Client scheduler(server.address);
    ASSERT_TRUE(scheduler.Open("pool").status.ok);
    EXPECT_EQ(scheduler.Fetch("pool", {"a"}, options).completion_unknown, fabric);
    service.open_fabric = true;  // The same client must recognize an IPC-to-FABRIC replacement.
    ASSERT_TRUE(scheduler.Open("pool").status.ok);
    EXPECT_TRUE(scheduler.Fetch("pool", {"a"}, options).completion_unknown);
    EXPECT_TRUE(scheduler.Detach("pool").ok);
  }
  service.open_metadata = false;
  L1Client unknown(server.address);
  ASSERT_TRUE(unknown.Open("pool").status.ok);
  EXPECT_TRUE(unknown.Fetch("pool", {"a"}).completion_unknown);
}

// A service that answers BindLayout with a given named_layout_version: 0 is
// what one from before named layouts leaves there.
class LayoutReplyService final : public ControlledPeer {
 public:
  std::atomic<uint32_t> named_layout_version{0};
  grpc::Status BindLayout(grpc::ServerContext*, const pb::BindLayoutRequest*,
                          pb::StatusResponse* out) override {
    out->set_ok(true);
    out->set_named_layout_version(named_layout_version);
    return grpc::Status::OK;
  }
};

TEST(L1ClientPolicyTest, NamedLayoutNeedsAServiceThatSaysItBindsByName) {
  LayoutReplyService service;
  PeerServer server(service);
  L1Client client(server.address);
  const Layout named{1, {{0, 16, "target/K/0"}}};
  const Layout positional{1, {{0, 16}}};
  // An old service ignores the identities and binds by position: refused for
  // a named layout, fine for a positional one.
  EXPECT_FALSE(client.BindLayout("pool", named).ok);
  EXPECT_TRUE(client.BindLayout("pool", positional).ok);
  // The field is a flag: any value but 0 says the service bound by name.
  for (uint32_t version : {1u, 2u, 7u}) {
    service.named_layout_version = version;
    EXPECT_TRUE(client.BindLayout("pool", named).ok) << version;
  }
}

TEST(L1ClientPolicyTest, CommitOptionalDeadlineBoundsAnUnresponsiveControlRPC) {
  ClientPolicyService service;
  PeerServer server(service);
  L1Client client(server.address);
  ASSERT_TRUE(client.Commit("pool", 1).ok);
  EXPECT_GT(service.commit_deadline_ms, 110000);
  service.blocked = ControlledPeer::Block::kCommit;
  const auto started = std::chrono::steady_clock::now();
  EXPECT_FALSE(client.Commit("pool", 2, 0, 1000).ok);
  const auto elapsed = std::chrono::steady_clock::now() - started;
  EXPECT_GE(elapsed, 900ms);
  EXPECT_LT(elapsed, 3s);
  // gRPC rounds the wire timeout up to its encoding granularity.
  EXPECT_LE(service.commit_deadline_ms, 1100);
  service.Unblock();
}
TEST(L1NamedWire, RoundTripsSchemaAndMultipleHandles) {
  auto owner = std::make_shared<PoolManager>(std::make_shared<RpcMemory>());
  for (uint32_t p : {0u, 1u}) {
    ASSERT_TRUE(
        owner->Attach("pp", "named", p, 256, {RpcDescriptor(256 + p), 0, "hip_fabric"}, {p, 2})
            .status.ok);
    ASSERT_TRUE(owner->BindLayout("pp", {8, {{0, 16, p == 0 ? "K" : "V"}}}, p).ok);
  }
  ASSERT_EQ(owner->Allocate("pp", 1).slots.size(), 1u);
  ASSERT_TRUE(owner->Apply("pp", {{OpKind::kPublish, 0, "key"}}).ok);
  auto service = MakeL1PoolService(owner);
  PeerServer server(*service);
  const std::string schema = "named-v1:1:K:16;1:V:16;";
  auto probe = server.peer->Probe("named", {"key"}, {16, 16}, schema);
  ASSERT_TRUE(probe.status.ok) << probe.status.error;
  EXPECT_EQ(probe.layout, schema);
  EXPECT_EQ(probe.available, 1u);
  PeerReadRequest request{std::to_string(probe.read_epoch) + ":named",
                          owner->Incarnation(),
                          "named",
                          {"key"},
                          {16, 16},
                          schema};
  auto read = server.peer->AcquireRead(request);
  ASSERT_TRUE(read.status.ok) << read.status.error;
  EXPECT_EQ(read.layout, schema);
  ASSERT_EQ(read.handles.size(), 2u);
  const auto places = Places(read);
  ASSERT_EQ(places.size(), 2u);
  EXPECT_EQ(places[0].handle_index, 0u);
  EXPECT_EQ(places[1].handle_index, 1u);
  request.layout += "wrong";
  EXPECT_FALSE(server.peer->AcquireRead(request).status.ok);
  EXPECT_TRUE(server.peer->ReleaseRead(request.operation_id, owner->Incarnation(), true).status.ok);
  EXPECT_TRUE(owner->Detach("pp").ok);
}

// An engine attaches memory of its own, and what becomes of it when the engine ends.
class L1EngineExitTest : public ::testing::Test {
 protected:
  static ExternalMemory Memory(char fill = 'r') {
    std::string handle = RpcDescriptor();
    handle[8] = fill;
    return {handle, 0, "hip_fabric"};
  }
  std::unique_ptr<L1Client> Engine(const ExternalMemory& memory = Memory()) {
    auto engine = std::make_unique<L1Client>(address_);
    const auto attached = engine->Attach("pool", "g", 0, 16, memory);
    EXPECT_TRUE(attached.status.ok) << attached.status.error;
    return engine;
  }
  size_t Pools() {
    std::vector<PoolStats> stats;
    EXPECT_TRUE(L1Client(address_).Stats(&stats).ok);
    return stats.size();
  }
  bool Await(size_t pools, std::chrono::seconds time) {
    const auto until = std::chrono::steady_clock::now() + time;
    while (Pools() != pools) {
      if (std::chrono::steady_clock::now() >= until) return false;
      std::this_thread::sleep_for(20ms);
    }
    return true;
  }

  const std::string address_ = "unix:///tmp/umbp_l1_exit_" + std::to_string(getpid()) + ".sock";
  const std::shared_ptr<RpcMemory> memory_ = std::make_shared<RpcMemory>();
  std::unique_ptr<L1Server> server_ = std::make_unique<L1Server>(address_, memory_);
};

// The process of the two tests after it.
TEST(L1EngineProcess, DISABLED_AttachesAndWaits) {
  prctl(PR_SET_PDEATHSIG, SIGKILL);
  L1Client engine(std::getenv("UMBP_TEST_L1"));
  ASSERT_TRUE(engine.Attach("pool", "g", 0, 16, {RpcDescriptor(), 0, "hip_fabric"}).status.ok);
  ASSERT_EQ(write(std::atoi(std::getenv("UMBP_TEST_L1_ATTACHED")), "", 1), 1);
  for (;;) pause();
}

class EngineProcess {
 public:
  explicit EngineProcess(const std::string& address) {
    EXPECT_EQ(pipe(attached_), 0);
    setenv("UMBP_TEST_L1", address.c_str(), 1);
    setenv("UMBP_TEST_L1_ATTACHED", std::to_string(attached_[1]).c_str(), 1);
    std::string exe = "/proc/self/exe", disabled = "--gtest_also_run_disabled_tests",
                filter = "--gtest_filter=L1EngineProcess.DISABLED_AttachesAndWaits";
    char* argv[] = {exe.data(), filter.data(), disabled.data(), nullptr};
    posix_spawn_file_actions_t quiet;
    posix_spawn_file_actions_init(&quiet);
    posix_spawn_file_actions_addopen(&quiet, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    EXPECT_EQ(posix_spawn(&pid_, exe.c_str(), &quiet, nullptr, argv, environ), 0);
    posix_spawn_file_actions_destroy(&quiet);
  }
  ~EngineProcess() {
    close(attached_[0]);
    close(attached_[1]);
  }
  bool Attached() {
    pollfd ready{attached_[0], POLLIN, 0};
    return poll(&ready, 1, 60000) == 1;
  }
  void Kill() {
    kill(pid_, SIGKILL);
    waitpid(pid_, nullptr, 0);
  }

 private:
  int attached_[2];
  pid_t pid_ = -1;
};

TEST_F(L1EngineExitTest, APoolGoesWithTheProcessThatAttachedIt) {
  EngineProcess engine(address_);
  EXPECT_TRUE(engine.Attached());
  std::this_thread::sleep_for(300ms);
  EXPECT_EQ(Pools(), 1u);
  engine.Kill();
  EXPECT_TRUE(Await(0, 5s));
}

TEST_F(L1EngineExitTest, APoolGoesWithAProcessThatEndedWhileItWasAttached) {
  std::promise<void> importing, killed;
  memory_->importing = [&] {
    importing.set_value();
    killed.get_future().wait();
  };
  EngineProcess engine(address_);
  EXPECT_EQ(importing.get_future().wait_for(60s), std::future_status::ready);
  engine.Kill();
  std::this_thread::sleep_for(300ms);  // the server hears of it
  EXPECT_EQ(memory_->released, 0);
  killed.set_value();
  for (int i = 0; i < 500 && memory_->released == 0; ++i) std::this_thread::sleep_for(10ms);
  EXPECT_EQ(memory_->released, 1);
  EXPECT_TRUE(Await(0, 5s));
}

// It can be back before the server has let go of the memory it had.
TEST_F(L1EngineExitTest, TheNextEngineAttachesOnceTheOldPoolHasGone) {
  std::promise<void> releasing, released;
  memory_->releasing = [&] {
    if (memory_->released > 0) return;
    releasing.set_value();
    released.get_future().wait();
  };
  Engine().reset();
  EXPECT_EQ(releasing.get_future().wait_for(10s), std::future_status::ready);
  auto next = std::async(std::launch::async, [&] { return Engine(Memory('n')); });
  EXPECT_EQ(next.wait_for(300ms), std::future_status::timeout);
  released.set_value();
  const auto engine = next.get();
  EXPECT_EQ(Pools(), 1u);
}

TEST_F(L1EngineExitTest, APoolStaysWithAnotherOwnerAndWithOtherMemory) {
  auto one = Engine(), two = Engine();
  one.reset();
  std::this_thread::sleep_for(500ms);
  EXPECT_EQ(Pools(), 1u);
  // The engine started again before the server noticed that it had ended.
  auto next = Engine(Memory('n'));
  two.reset();
  std::this_thread::sleep_for(500ms);
  EXPECT_EQ(Pools(), 1u);
  next.reset();
  EXPECT_TRUE(Await(0, 5s));
}

TEST_F(L1EngineExitTest, APoolWaitsForTheReadsOfOtherNodes) {
  auto engine = Engine();
  ASSERT_TRUE(engine->BindLayout("pool", Layout{1, {{0, 16}}}).ok);
  ASSERT_TRUE(engine->Open("pool").status.ok);
  ASSERT_EQ(engine->Allocate("pool", 1, 1).slots, (std::vector<uint32_t>{0}));
  ASSERT_TRUE(engine->Apply("pool", {{OpKind::kPublish, 0, "a"}}).ok);
  auto reader = MakeL1Peer(address_);
  const auto probe = reader->Probe("g", {"a"}, {16}, "");
  ASSERT_EQ(probe.available, 1u) << probe.status.error;
  const std::string read = std::to_string(probe.read_epoch) + ":read";
  ASSERT_TRUE(reader->AcquireRead({read, probe.incarnation, "g", {"a"}, {16}}).status.ok);
  engine.reset();
  std::this_thread::sleep_for(3s);
  EXPECT_EQ(Pools(), 1u);
  EXPECT_EQ(reader->Probe("g", {"a"}, {16}, "").available, 0u);  // no more of them
  ASSERT_TRUE(reader->ReleaseRead(read, probe.incarnation, true).status.ok);
  EXPECT_TRUE(Await(0, 10s));
}

TEST_F(L1EngineExitTest, AServerThatStopsDoesNotWaitForItsEngines) {
  auto engine = Engine();
  auto stopped = std::async(std::launch::async, [&] { server_.reset(); });
  EXPECT_EQ(stopped.wait_for(2s), std::future_status::ready);
  engine.reset();
}

}  // namespace
}  // namespace mori::umbp::l1
