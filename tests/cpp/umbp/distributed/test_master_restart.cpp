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
//
// What a node does about a master that goes away and comes back empty, and what
// the master does about a node it had given up on.  No GPU, no RDMA: the nodes
// are MasterClients over MockBackends.
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "reserved_port.h"
#include "umbp.grpc.pb.h"
#include "umbp/distributed/master/in_memory_master_metadata_store.h"
#include "umbp/distributed/master/master_client.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/peer/backend/mock_backend.h"
#include "umbp/standalone/external_kv_identity_client.h"

namespace mori::umbp {
namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

// Read once a process, on the first call.
const bool kShortTimeouts = [] {
  setenv("UMBP_MASTER_RPC_TIMEOUT_MS", "500", 1);
  setenv("UMBP_RPC_SHUTDOWN_TIMEOUT_MS", "500", 1);
  setenv("UMBP_METRICS_REPORT_INTERVAL_MS", "50", 1);
  return true;
}();

bool WaitFor(const std::function<bool()>& done, std::chrono::milliseconds timeout) {
  for (const auto end = Clock::now() + timeout; !done(); std::this_thread::sleep_for(10ms)) {
    if (Clock::now() > end) return false;
  }
  return true;
}

std::vector<std::string> Keys(const std::string& prefix, size_t count) {
  std::vector<std::string> keys;
  for (size_t i = 0; i < count; ++i) keys.push_back(prefix + std::to_string(i));
  return keys;
}

// Refuses new keys between a clear and the master's word on it, as the real
// backends do.
class GatedBackend : public MockBackend {
 public:
  using MockBackend::MockBackend;
  void ClearLocal() override {
    MockBackend::ClearLocal();
    gated_ = true;
  }
  void ClearFullSyncAcked() override { gated_ = false; }
  bool IsClearFullSyncPending() const override { return gated_; }

 private:
  std::atomic<bool> gated_{false};
};

struct Node {
  Node(const std::string& master_address, const std::string& id) {
    auto owned = std::make_unique<GatedBackend>(TierType::DRAM);
    backend = owned.get();
    registry.Register(std::move(owned));
    UMBPMasterClientConfig config;
    config.node_id = id;
    config.node_address = "127.0.0.1";
    config.master_address = master_address;
    client = std::make_unique<MasterClient>(config);
    client->SetBackendRegistry(&registry);
  }
  ~Node() { client.reset(); }

  void Put(const std::vector<std::string>& keys) {
    std::vector<AllocateRequest> allocs;
    for (const auto& key : keys) allocs.push_back(AllocateRequest{key, /*size=*/16});
    const auto slots = backend->BatchAllocate(allocs);
    std::vector<CommitRequest> commits;
    for (size_t i = 0; i < keys.size(); ++i)
      commits.push_back(CommitRequest{slots[i].slot_id, keys[i]});
    backend->BatchCommit(commits);
  }

  BackendRegistry registry;
  GatedBackend* backend = nullptr;
  std::unique_ptr<MasterClient> client;
};

// ---------------------------------------------------------------------------
//  A real master, stopped and started again on its port
// ---------------------------------------------------------------------------
class MasterRestartTest : public ::testing::Test {
 protected:
  void TearDown() override { StopMaster(); }

  void StartMaster() {
    MasterServerConfig config;
    config.listen_address = Address();
    master_ = std::make_unique<MasterServer>(std::move(config));
    thread_ = std::thread([this] { master_->Run(); });
    ASSERT_TRUE(WaitFor([this] { return master_->GetBoundPort() != 0; }, 5s));
    grpc::ChannelArguments args;
    args.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1);
    stub_ = ::umbp::UMBPMaster::NewStub(
        grpc::CreateCustomChannel(Address(), grpc::InsecureChannelCredentials(), args));
  }
  void StopMaster() {
    if (master_ == nullptr) return;
    master_->Shutdown();
    thread_.join();
    master_.reset();
  }
  std::string Address() const { return port_.Address(); }

  // Whether the master knows every one of `keys`.
  bool Known(const std::vector<std::string>& keys) {
    ::umbp::BatchLookupRequest req;
    for (const auto& key : keys) req.add_keys(key);
    ::umbp::BatchLookupResponse resp;
    grpc::ClientContext ctx;
    ctx.set_wait_for_ready(true);
    ctx.set_deadline(std::chrono::system_clock::now() + 1s);
    if (!stub_->BatchLookup(&ctx, req, &resp).ok()) return false;
    return std::count(resp.found().begin(), resp.found().end(), true) ==
           static_cast<ptrdiff_t>(keys.size());
  }

  ReservedPort port_;
  std::unique_ptr<MasterServer> master_;
  std::thread thread_;
  std::unique_ptr<::umbp::UMBPMaster::Stub> stub_;
};

// The interval is the master's default of 5 s, and nothing calls the nodes: they
// notice on their own.
TEST_F(MasterRestartTest, NewMasterSoonKnowsEveryKeyAgain) {
  StartMaster();
  Node a(Address(), "a"), b(Address(), "b");
  const auto keys_a = Keys("a-", 20000), keys_b = Keys("b-", 10);
  for (auto* node : {&a, &b}) {
    ASSERT_TRUE(node->client->RegisterSelf({}).ok());
    node->Put(node == &a ? keys_a : keys_b);
    node->client->StartHeartbeat();
    node->client->FlushHeartbeat();
  }
  ASSERT_TRUE(WaitFor([&] { return Known(keys_a) && Known(keys_b); }, 5s));

  for (int round = 0; round < 3; ++round) {
    StopMaster();
    std::this_thread::sleep_for(round * 700ms);
    const auto written_meanwhile = Keys("a-round" + std::to_string(round) + "-", 100);
    a.Put(written_meanwhile);
    StartMaster();
    EXPECT_TRUE(
        WaitFor([&] { return Known(keys_a) && Known(keys_b) && Known(written_meanwhile); }, 4s))
        << "round " << round;
  }
}

// gRPC's own pause between two attempts to connect has grown to 6 s by then.
TEST_F(MasterRestartTest, LongOutageDoesNotDelayTheReconnect) {
  StartMaster();
  Node node(Address(), "node");
  ASSERT_TRUE(node.client->RegisterSelf({}).ok());
  node.client->StartHeartbeat();
  StopMaster();
  const auto keys = Keys("k-", 10);
  node.Put(keys);
  std::this_thread::sleep_for(10s);
  StartMaster();
  EXPECT_TRUE(WaitFor([&] { return Known(keys); }, 4s));
}

TEST_F(MasterRestartTest, NodeStartedBeforeItsMasterJoinsWhenItAnswers) {
  Node node(Address(), "early");
  ASSERT_EQ(node.client->RegisterSelf({}).error_code(), grpc::StatusCode::UNAVAILABLE);
  node.client->RegisterWhenReachable();
  node.client->StartHeartbeat();
  const auto keys = Keys("early-", 100);
  node.Put(keys);
  std::this_thread::sleep_for(1s);
  StartMaster();
  EXPECT_TRUE(WaitFor([&] { return Known(keys); }, 4s));
}

// What a worker has reported through its standalone server, and an engine that embeds
// UMBP by itself, is known to the next master without being reported again.
TEST_F(MasterRestartTest, NewMasterLearnsOfTheExternalKvAgain) {
  standalone::ExternalKvIdentityClient::Config config;
  config.master_address = Address();
  config.node_id = "worker";
  config.node_address = "127.0.0.1";
  standalone::ExternalKvIdentityClient worker(config);
  Node node(Address(), "node");
  ASSERT_TRUE(worker.Start());  // no master yet
  node.client->RegisterWhenReachable();
  node.client->StartHeartbeat();
  const auto change = [&](auto what, const std::vector<std::string>& hashes, TierType tier) {
    if (what == 'R') {
      worker.ReportExternalKvBlocks(hashes, tier);
      node.client->ReportExternalKvBlocks("node", hashes, tier);
    } else {
      worker.RevokeExternalKvBlocks(hashes, tier);
      node.client->RevokeExternalKvBlocks("node", hashes, tier);
    }
  };
  // Whether the master knows exactly `expected` of the two.
  const auto known = [&](std::map<TierType, std::vector<std::string>> expected) {
    std::vector<MasterClient::ExternalKvNodeMatch> matches;
    auto all = Keys("h", 40000);
    all.push_back("early");
    if (!node.client->MatchExternalKv(all, &matches).ok() || matches.size() != 2) return false;
    for (auto& [tier, hashes] : expected) std::sort(hashes.begin(), hashes.end());
    return std::all_of(matches.begin(), matches.end(), [&](auto& match) {
      std::map<TierType, std::vector<std::string>> found;
      for (auto& [tier, hashes] : match.hashes_by_tier) {
        found[tier].assign(hashes.begin(), hashes.end());
        std::sort(found[tier].begin(), found[tier].end());
      }
      return found == expected;
    });
  };
  change('R', {"early"}, TierType::HBM);
  StartMaster();
  EXPECT_TRUE(WaitFor([&] { return known({{TierType::HBM, {"early"}}}); }, 5s));
  auto held = Keys("h", 40000);  // more than one message takes
  change('R', held, TierType::HBM);
  change('R', {"h1", "h2"}, TierType::DRAM);
  change('X', {"early"}, TierType::HBM);
  EXPECT_TRUE(
      WaitFor([&] { return known({{TierType::HBM, held}, {TierType::DRAM, {"h1", "h2"}}}); }, 5s));
  StopMaster();
  change('X', {"h0"}, TierType::HBM);
  change('X', {"h1"}, TierType::DRAM);
  held.erase(held.begin());
  StartMaster();
  EXPECT_TRUE(
      WaitFor([&] { return known({{TierType::HBM, held}, {TierType::DRAM, {"h2"}}}); }, 5s));

  // A standalone server that crashed has not unregistered the worker, and the next one
  // does not know what the worker revoked meanwhile.
  standalone::ExternalKvIdentityClient successor(config);
  ASSERT_TRUE(successor.Start());
  EXPECT_TRUE(WaitFor(
      [&] {
        std::vector<MasterClient::ExternalKvNodeMatch> matches;
        return node.client->MatchExternalKv({"h2", "h3"}, &matches).ok() && matches.size() == 1 &&
               matches.front().node_id == "node";
      },
      5s));
}

// Engines that share a server can have the same worker id, and what one of them drops at the
// master is gone for all. Either can be the first to register.
TEST_F(MasterRestartTest, WorkersWithOneIdKeepWhatEachHasReported) {
  using Worker = standalone::ExternalKvIdentityClient;
  Worker::Config config;
  config.master_address = Address();
  config.node_id = "worker";
  config.node_address = "127.0.0.1";
  std::unique_ptr<Worker> one, two;
  config.dropped = [&] { two->ReportAgain(); };
  one = std::make_unique<Worker>(config);
  config.dropped = [&] { one->ReportAgain(); };
  two = std::make_unique<Worker>(config);
  ASSERT_TRUE(one->Start());  // no master yet
  ASSERT_TRUE(two->Start());
  one->ReportExternalKvBlocks({"a"}, TierType::HBM);
  two->ReportExternalKvBlocks({"b"}, TierType::HBM);
  const auto known = [&](size_t blocks) {
    auto found = one->MatchExternalKv({"a", "b"});
    return found.size() == 1 && found.front().hashes_by_tier[TierType::HBM].size() == blocks;
  };
  for (int round = 0; round < 3; ++round) {
    StartMaster();
    EXPECT_TRUE(WaitFor([&] { return known(2); }, 5s)) << "round " << round;
    std::this_thread::sleep_for(300ms);
    EXPECT_TRUE(known(2)) << "round " << round;
    StopMaster();
  }
  StartMaster();
  EXPECT_TRUE(WaitFor([&] { return known(2); }, 5s));
  EXPECT_TRUE(one->RevokeAllExternalKvBlocksAtTier(TierType::HBM));
  EXPECT_TRUE(WaitFor([&] { return known(1); }, 5s));
  std::this_thread::sleep_for(300ms);
  EXPECT_TRUE(known(1));
  one->Stop();  // both use the other
  two->Stop();
}

class ExternalKvReportsTest : public ::testing::Test {
 protected:
  using Change = ExternalKvReports::Change;
  using Kind = Change::Kind;
  static constexpr TierType kTier = TierType::HBM;

  // A master that hears of it, one that does not, and one that must not be asked now.
  const ExternalKvReports::Send arrives = [this](const Change& change) {
    sent.push_back(change);
    if (change.kind == Kind::kRevokeAll) known.clear();
    if (change.kind == Kind::kRevokeTier) known.erase(change.tier);
    for (const auto& hash : change.hashes) {
      if (change.kind == Kind::kReport) known[change.tier].insert(hash);
      if (change.kind == Kind::kRevoke) known[change.tier].erase(hash);
    }
    return true;
  };
  const ExternalKvReports::Send lost = [](const Change&) { return false; };
  const ExternalKvReports::Send unexpected = [](const Change&) {
    ADD_FAILURE() << "sent ahead of its turn";
    return true;
  };

  ExternalKvReports reports;
  std::map<TierType, std::set<std::string>> known;
  std::vector<Change> sent;
};

TEST_F(ExternalKvReportsTest, OnlyWhatWasMissedIsToldAgain) {
  EXPECT_TRUE(reports.Apply({Kind::kReport, {"a", "b"}, kTier}, arrives));
  EXPECT_FALSE(reports.Apply({Kind::kRevoke, {"a"}, kTier}, lost));
  EXPECT_FALSE(reports.Apply({Kind::kReport, {"d"}, kTier}, lost));
  EXPECT_FALSE(reports.Apply({Kind::kRevoke, {"d"}, kTier}, lost));
  EXPECT_TRUE(reports.Apply({Kind::kReport, {"c"}, kTier}, arrives));
  EXPECT_EQ(known[kTier], (std::set<std::string>{"a", "b", "c"}));
  EXPECT_TRUE(reports.Stale());
  EXPECT_FALSE(reports.Restore(lost));

  sent.clear();
  EXPECT_TRUE(reports.Restore(arrives));
  EXPECT_EQ(known[kTier], (std::set<std::string>{"b", "c"}));
  ASSERT_EQ(sent.size(), 1u);
  EXPECT_EQ(sent.front().hashes.size(), 2u);  // "a" and "d"
  EXPECT_FALSE(reports.Stale());

  // A tier's revocation names no block, so everything is told.
  EXPECT_TRUE(reports.Apply({Kind::kReport, {"e"}, TierType::DRAM}, arrives));
  EXPECT_FALSE(reports.Apply({Kind::kRevokeTier, {}, kTier}, lost));
  EXPECT_TRUE(reports.Restore(arrives));
  EXPECT_TRUE(known[kTier].empty());
  EXPECT_EQ(known[TierType::DRAM], (std::set<std::string>{"e"}));
}

TEST_F(ExternalKvReportsTest, ChangesMadeMeanwhileAreToldAfterwards) {
  EXPECT_FALSE(reports.Apply({Kind::kReport, {"a", "b"}, kTier}, lost));
  EXPECT_TRUE(reports.Restore([&](const Change& change) {
    if (sent.empty()) {
      EXPECT_FALSE(reports.Apply({Kind::kReport, {"c", "d"}, kTier}, unexpected));
      EXPECT_FALSE(reports.Apply({Kind::kRevoke, {"b", "c"}, kTier}, unexpected));
      EXPECT_FALSE(reports.Restore(unexpected));
    }
    return arrives(change);
  }));
  EXPECT_EQ(known[kTier], (std::set<std::string>{"a", "d"}));
  EXPECT_TRUE(reports.Apply({Kind::kRevoke, {"a"}, kTier}, arrives));
  EXPECT_EQ(known[kTier], (std::set<std::string>{"d"}));
}

TEST_F(ExternalKvReportsTest, ANewMasterIsToldEverythingInSmallMessages) {
  Change held{Kind::kReport, {}, kTier};
  for (int i = 0; i < 10000; ++i) held.hashes.push_back("held-" + std::to_string(i));
  EXPECT_TRUE(reports.Apply(held, arrives));
  known.clear();
  sent.clear();
  reports.Lost();
  // One that does not get through is repeated, and those before it are not.
  int messages = 0;
  EXPECT_FALSE(reports.Restore([&](const Change& c) { return ++messages < 2 && arrives(c); }));
  EXPECT_TRUE(reports.Restore(arrives));
  EXPECT_EQ(sent.size(), 3u);
  EXPECT_EQ(known[kTier].size(), held.hashes.size());

  // One that kept what an earlier process had reported forgets that first.
  known[TierType::DRAM] = {"old"};
  reports.Lost(/*others_left=*/true);
  EXPECT_TRUE(reports.Restore(arrives));
  EXPECT_EQ(known[TierType::DRAM].size(), 0u);
  EXPECT_EQ(known[kTier].size(), held.hashes.size());
}

// One that a node starts over with can be the one from before.
TEST_F(ExternalKvReportsTest, WhatWasRevokedMeanwhileIsToldToTheSameMasterToo) {
  EXPECT_TRUE(reports.Apply({Kind::kReport, {"a", "b"}, kTier}, arrives));
  EXPECT_FALSE(reports.Apply({Kind::kRevoke, {"a"}, kTier}, lost));
  reports.Lost();
  EXPECT_TRUE(reports.Restore(arrives));
  EXPECT_EQ(known[kTier], (std::set<std::string>{"b"}));
  EXPECT_FALSE(reports.Apply({Kind::kRevokeTier, {}, kTier}, lost));
  reports.Lost();
  EXPECT_TRUE(reports.Restore(arrives));
  EXPECT_TRUE(known[kTier].empty());
}

TEST_F(ExternalKvReportsTest, AMasterThatStaysAwayTakesNoMemory) {
  EXPECT_TRUE(reports.Apply({Kind::kReport, {"held"}, kTier}, arrives));
  for (int i = 0; i < 100; ++i) {
    Change change{Kind::kReport, {}, kTier};
    for (int k = 0; k < 1000; ++k) change.hashes.push_back(std::to_string(i * 1000 + k));
    EXPECT_FALSE(reports.Apply(change, lost));
    change.kind = Kind::kRevoke;
    EXPECT_FALSE(reports.Apply(change, lost));
  }
  sent.clear();
  EXPECT_TRUE(reports.Restore(arrives));
  EXPECT_LT(sent.size(), 20u);
  EXPECT_EQ(known[kTier], (std::set<std::string>{"held"}));
}

// ---------------------------------------------------------------------------
//  A master that keeps the heartbeat protocol and misbehaves on demand
// ---------------------------------------------------------------------------
class FakeMaster final : public ::umbp::UMBPMaster::Service {
 public:
  explicit FakeMaster(const std::string& address = "127.0.0.1:0") {
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort(address, grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(this);
    server_ = builder.BuildAndStart();
    address_ = "127.0.0.1:" + std::to_string(port);
  }
  ~FakeMaster() override {
    stuck = false;
    server_->Shutdown(std::chrono::system_clock::now() + 200ms);
  }

  grpc::Status RegisterClient(grpc::ServerContext* ctx, const ::umbp::RegisterClientRequest*,
                              ::umbp::RegisterClientResponse* resp) override {
    WhileStuck(ctx);
    std::lock_guard<std::mutex> lock(mu);
    if (away) return Away();
    if (known) {
      ++refused;
      return grpc::Status(grpc::StatusCode::ALREADY_EXISTS, "");
    }
    known = true;
    applied = 0;
    if (std::exchange(lose_registration, false)) return Away();
    resp->set_heartbeat_interval_ms(100);
    return grpc::Status::OK;
  }
  grpc::Status UnregisterClient(grpc::ServerContext*, const ::umbp::UnregisterClientRequest*,
                                ::umbp::UnregisterClientResponse*) override {
    std::lock_guard<std::mutex> lock(mu);
    if (away) return Away();
    ++unregistrations;
    known = false;
    keys.clear();
    return grpc::Status::OK;
  }
  grpc::Status Heartbeat(grpc::ServerContext* ctx, const ::umbp::HeartbeatRequest* req,
                         ::umbp::HeartbeatResponse* resp) override {
    WhileStuck(ctx);
    while (req->is_full_sync() && hold_full_syncs && !ctx->IsCancelled()) {
      holding = true;
      std::this_thread::sleep_for(5ms);
    }
    std::lock_guard<std::mutex> lock(mu);
    if (away) return Away();
    ++heartbeats;
    if (!known) {
      known = std::exchange(name_taken, false);
      resp->set_status(::umbp::CLIENT_STATUS_UNKNOWN);
      return grpc::Status::OK;
    }
    resp->set_status(::umbp::CLIENT_STATUS_ALIVE);
    if (req->is_full_sync()) {
      if (req->bundles_size() > 0) ++full_syncs;
      if (refuse_full_syncs && req->bundles_size() > 0)
        return grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "too big");
      keys.clear();
      applied = req->delta_seq_baseline();
    }
    for (const auto& bundle : req->bundles()) {
      if (!req->is_full_sync() && bundle.seq() != applied + 1) {
        resp->set_request_full_sync(true);
        break;
      }
      for (const auto& event : bundle.events()) {
        ++events;
        if (event.kind() == ::umbp::KvEvent::ADD) keys.insert(event.key());
        if (event.kind() == ::umbp::KvEvent::REMOVE) keys.erase(event.key());
      }
      applied = bundle.seq();
    }
    resp->set_acked_seq(applied + acks_ahead);
    if (req->bundles_size() > 0 && lost_answers > 0) {
      --lost_answers;
      return Away();
    }
    return grpc::Status::OK;
  }
  grpc::Status BatchLookup(grpc::ServerContext* ctx, const ::umbp::BatchLookupRequest* req,
                           ::umbp::BatchLookupResponse* resp) override {
    WhileStuck(ctx);
    for (int i = 0; i < req->keys_size(); ++i) resp->add_found(true);
    return grpc::Status::OK;
  }
  grpc::Status MatchExternalKv(grpc::ServerContext* ctx, const ::umbp::MatchExternalKvRequest*,
                               ::umbp::MatchExternalKvResponse* resp) override {
    WhileStuck(ctx);
    resp->add_matches()->set_node_id("someone");
    return grpc::Status::OK;
  }
  grpc::Status ReportMetrics(grpc::ServerContext*, const ::umbp::ReportMetricsRequest* req,
                             ::umbp::ReportMetricsResponse*) override {
    std::lock_guard<std::mutex> lock(mu);
    if (away) return Away();
    for (const auto& sample : req->metrics())
      if (sample.name() == "test_counter") counted += sample.counter_delta();
    return grpc::Status::OK;
  }
  grpc::Status RevokeAllExternalKvBlocksForNode(
      grpc::ServerContext*, const ::umbp::RevokeAllExternalKvBlocksForNodeRequest*,
      ::umbp::RevokeAllExternalKvBlocksForNodeResponse*) override {
    std::lock_guard<std::mutex> lock(mu);
    if (away) return Away();
    ++external_revocations;
    external.clear();
    return grpc::Status::OK;
  }
  grpc::Status ReportExternalKvBlocks(grpc::ServerContext*,
                                      const ::umbp::ReportExternalKvBlocksRequest* req,
                                      ::umbp::ReportExternalKvBlocksResponse*) override {
    std::lock_guard<std::mutex> lock(mu);
    if (away) return Away();
    external.insert(req->hashes().begin(), req->hashes().end());
    return grpc::Status::OK;
  }

  bool Has(const std::vector<std::string>& expected) {
    std::lock_guard<std::mutex> lock(mu);
    return keys == std::set<std::string>(expected.begin(), expected.end());
  }
  template <typename T>
  void Set(T* field, T value) {
    std::lock_guard<std::mutex> lock(mu);
    *field = value;
  }

  std::atomic<bool> stuck{false};  // takes calls, answers none
  std::atomic<bool> hold_full_syncs{false}, holding{false};
  std::mutex mu;
  bool known = false;
  bool away = false;  // answers nothing but UNAVAILABLE
  bool refuse_full_syncs = false;
  bool lose_registration = false;  // takes the next one, but answers it with an error
  bool name_taken = false;  // by another process, once the node has heard that it is unknown
  int lost_answers = 0;     // heartbeats applied, but answered with an error
  uint64_t applied = 0;
  uint64_t acks_ahead = 0;  // acknowledges that much more than it has
  int heartbeats = 0;
  int refused = 0;     // registrations
  int full_syncs = 0;  // that carried keys
  int unregistrations = 0;
  int external_revocations = 0;  // of all that a node registered
  double counted = 0;            // of "test_counter"
  size_t events = 0;
  std::set<std::string> keys, external;
  std::string address_;

 private:
  void WhileStuck(grpc::ServerContext* ctx) const {
    while (stuck && !ctx->IsCancelled()) std::this_thread::sleep_for(5ms);
  }
  static grpc::Status Away() { return grpc::Status(grpc::StatusCode::UNAVAILABLE, "away"); }
  std::unique_ptr<grpc::Server> server_;
};

// Whether somebody is connected to the port of `address`, 127.0.0.1:<port>.
bool Connected(const std::string& address) {
  const int port = std::stoi(address.substr(address.rfind(':') + 1));
  for (const char* table : {"/proc/net/tcp", "/proc/net/tcp6"}) {
    std::ifstream sockets(table);
    std::string number, local, remote, state, rest;
    std::getline(sockets, rest);
    while (sockets >> number >> local >> remote >> state && std::getline(sockets, rest)) {
      if (state == "01" && std::stoi(local.substr(local.rfind(':') + 1), nullptr, 16) == port)
        return true;
    }
  }
  return false;
}

// A node that crashes takes its peer service with it.  The master stops sending
// others there long before the heartbeats it misses say so.
class LostNodeTest : public MasterRestartTest {
 protected:
  void SetUp() override { StartMaster(); }
  // Registers a node that has the key "<id>-key".
  void Join(const std::string& id, const std::string& peer_address) {
    ::umbp::RegisterClientRequest req;
    req.set_node_id(id);
    req.set_node_address("127.0.0.1");
    req.set_peer_address(peer_address);
    req.add_tier_capacities()->set_tier(::umbp::TIER_DRAM);
    ::umbp::RegisterClientResponse resp;
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->RegisterClient(&ctx, req, &resp).ok());
    ::umbp::HeartbeatRequest heartbeat;
    heartbeat.set_node_id(id);
    auto* bundle = heartbeat.add_bundles();
    bundle->set_seq(1);
    auto* event = bundle->add_events();
    event->set_kind(::umbp::KvEvent::ADD);
    event->set_key(id + "-key");
    event->set_tier(::umbp::TIER_DRAM);
    event->set_size(16);
    ::umbp::HeartbeatResponse heartbeat_resp;
    grpc::ClientContext heartbeat_ctx;
    ASSERT_TRUE(stub_->Heartbeat(&heartbeat_ctx, heartbeat, &heartbeat_resp).ok());
  }
  std::unique_ptr<FakeMaster> peer_service_ = std::make_unique<FakeMaster>();  // any server will do
};

TEST_F(LostNodeTest, NodeWhosePeerServiceIsGoneIsExpiredAtOnce) {
  Join("crashes", peer_service_->address_);
  Join("unreachable", "127.0.0.1:1");  // from the master, that is: its heartbeats count
  ASSERT_TRUE(WaitFor([&] { return Connected(peer_service_->address_); }, 10s));
  std::this_thread::sleep_for(1s);
  ASSERT_TRUE(Known({"crashes-key", "unreachable-key"}));
  peer_service_.reset();
  EXPECT_TRUE(WaitFor([&] { return !Known({"crashes-key"}); }, 4s));
  EXPECT_TRUE(Known({"unreachable-key"}));
}

TEST_F(LostNodeTest, NodeWhoseAddressTheNextOneTookOverIsExpiredAtOnce) {
  const std::string address = peer_service_->address_;
  Join("crashes", address);
  Join("misconfigured", address);  // claims it too, but nothing broke
  ASSERT_TRUE(WaitFor([&] { return Connected(address); }, 10s));
  std::this_thread::sleep_for(1s);
  ASSERT_TRUE(Known({"crashes-key", "misconfigured-key"}));
  // The next process is up so soon that the address is never found closed.
  FakeMaster next(address);
  peer_service_.reset();
  std::this_thread::sleep_for(500ms);
  Join("successor", address);
  EXPECT_TRUE(
      WaitFor([&] { return !Known({"crashes-key"}) && !Known({"misconfigured-key"}); }, 4s));
  std::this_thread::sleep_for(500ms);
  EXPECT_TRUE(Known({"successor-key"}));
}

class HeartbeatRecoveryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(node_.client->RegisterSelf({}).ok());
    node_.client->StartHeartbeat();
  }
  void Put(const std::vector<std::string>& keys) {
    node_.Put(keys);
    node_.client->FlushHeartbeat();
  }
  FakeMaster master_;
  Node node_{master_.address_, "node"};
};

TEST_F(HeartbeatRecoveryTest, LostAnswerIsNotTakenForAGap) {
  master_.Set(&master_.lost_answers, 2);
  Put({"k1"});
  ASSERT_TRUE(WaitFor([&] { return master_.Has({"k1"}); }, 5s));
  Put({"k2"});
  ASSERT_TRUE(WaitFor([&] { return master_.Has({"k1", "k2"}); }, 5s));
  Put({"k3"});
  EXPECT_TRUE(WaitFor([&] { return master_.Has({"k1", "k2", "k3"}); }, 5s));
  EXPECT_EQ(master_.full_syncs, 0);
}

TEST_F(HeartbeatRecoveryTest, RegistrationWhoseAnswerIsLostIsMadeAgain) {
  Put({"k"});
  ASSERT_TRUE(WaitFor([&] { return master_.Has({"k"}); }, 5s));
  {
    std::lock_guard<std::mutex> lock(master_.mu);
    master_.known = false;
    master_.keys.clear();
    master_.lose_registration = true;
  }
  EXPECT_TRUE(WaitFor([&] { return master_.Has({"k"}); }, 5s));
  EXPECT_EQ(master_.unregistrations, 1);
}

// Two processes with one name, say one that drains and its successor: each would
// go on throwing the other out.  Nor does the one that is refused keep the record
// of the other alive, which nobody else may be using any more.
TEST_F(HeartbeatRecoveryTest, NameThatAnotherProcessTookIsLeftToIt) {
  const auto read = [&](const int& field) {
    std::lock_guard<std::mutex> lock(master_.mu);
    return field;
  };
  {
    std::lock_guard<std::mutex> lock(master_.mu);
    master_.known = false;
    master_.name_taken = true;
  }
  ASSERT_TRUE(WaitFor([&] { return read(master_.refused) > 0; }, 5s));
  const int heartbeats = read(master_.heartbeats), refused = read(master_.refused);
  EXPECT_TRUE(WaitFor([&] { return read(master_.refused) >= refused + 3; }, 5s));
  EXPECT_EQ(read(master_.heartbeats), heartbeats);
  EXPECT_EQ(read(master_.unregistrations), 0);
  master_.Set(&master_.known, false);  // the other one is gone
  Put({"k"});
  EXPECT_TRUE(WaitFor([&] { return master_.Has({"k"}); }, 5s));
}

TEST_F(HeartbeatRecoveryTest, FullSyncThatNeverGetsThroughGoesOutInPieces) {
  const auto keys = Keys("k", 10000);
  Put(keys);
  ASSERT_TRUE(WaitFor([&] { return master_.Has(keys); }, 5s));
  {
    std::lock_guard<std::mutex> lock(master_.mu);
    master_.refuse_full_syncs = true;
    master_.applied += 7;  // the next delta looks like a gap
    master_.keys.clear();
  }
  Put({"k-new"});
  auto all = keys;
  all.push_back("k-new");
  EXPECT_TRUE(WaitFor([&] { return master_.Has(all); }, 5s));
  EXPECT_EQ(master_.full_syncs, 1);
  EXPECT_EQ(master_.unregistrations, 0) << "which would cost it its external KV as well";
}

// An answer to what the registration before this one had sent, for example.
TEST_F(HeartbeatRecoveryTest, AckOfWhatWasNotSentYetLosesNoKey) {
  master_.Set(&master_.acks_ahead, uint64_t{1000});
  const auto keys = Keys("k", 100000);  // more than one heartbeat takes
  Put(keys);
  EXPECT_TRUE(WaitFor([&] { return master_.Has(keys); }, 10s));
}

TEST_F(HeartbeatRecoveryTest, CountersAddUpWhileTheMasterIsAway) {
  const auto counted = [&](double expected) {
    return WaitFor(
        [&] {
          std::lock_guard<std::mutex> lock(master_.mu);
          return master_.counted == expected;
        },
        5s);
  };
  node_.client->AddCounter("test_counter", "", {}, 1);
  EXPECT_TRUE(counted(1));
  master_.Set(&master_.away, true);
  std::vector<bool> found;
  ASSERT_TRUE(WaitFor([&] { return !node_.client->BatchLookup({"k"}, &found).ok(); }, 5s));
  for (int i = 0; i < 4; ++i) {
    node_.client->AddCounter("test_counter", "", {}, 1);
    std::this_thread::sleep_for(100ms);  // two reports would have been due
  }
  master_.Set(&master_.away, false);
  EXPECT_TRUE(counted(5));
}

// It is the heartbeats that find out that a master answers again.
TEST(ClientWithoutHeartbeatsTest, AsksAStuckMasterAgain) {
  FakeMaster master;
  Node node(master.address_, "node");
  ASSERT_TRUE(node.client->RegisterSelf({}).ok());
  std::vector<bool> found;
  master.stuck = true;
  EXPECT_FALSE(node.client->BatchLookup({"k"}, &found).ok());
  master.stuck = false;
  EXPECT_TRUE(node.client->BatchLookup({"k"}, &found).ok());
}

TEST_F(HeartbeatRecoveryTest, LongOutageLeavesNoMoreToReportThanWhatIsHeld) {
  Put({"kept"});
  ASSERT_TRUE(WaitFor([&] { return master_.Has({"kept"}); }, 5s));
  master_.Set(&master_.away, true);
  // 200 K keys come and go while nobody listens.
  for (int round = 0; round < 20; ++round) {
    const auto keys = Keys("gone-" + std::to_string(round) + "-", 10000);
    Put(keys);
    node_.backend->Evict(keys);
    std::this_thread::sleep_for(50ms);
  }
  {
    std::lock_guard<std::mutex> lock(master_.mu);
    master_.events = 0;
    master_.away = false;
  }
  Put({"last"});
  EXPECT_TRUE(WaitFor([&] { return master_.Has({"kept", "last"}); }, 5s));
  std::lock_guard<std::mutex> lock(master_.mu);
  EXPECT_LT(master_.events, 100000u);
}

TEST_F(HeartbeatRecoveryTest, ClearDuringAnOutageKeepsTheNodeUsable) {
  Put({"old1", "old2"});
  ASSERT_TRUE(WaitFor([&] { return master_.Has({"old1", "old2"}); }, 5s));
  master_.Set(&master_.away, true);
  node_.backend->ClearLocal();
  EXPECT_FALSE(node_.client->ClearFullSync());
  EXPECT_FALSE(node_.backend->IsClearFullSyncPending()) << "writes stay blocked";
  Put({"new"});
  master_.Set(&master_.away, false);
  EXPECT_TRUE(WaitFor([&] { return master_.Has({"new"}); }, 5s));
  const auto revoked = [&] {
    std::lock_guard<std::mutex> lock(master_.mu);
    return master_.external_revocations;
  };
  EXPECT_TRUE(WaitFor([&] { return revoked() == 1; }, 5s));
  std::this_thread::sleep_for(300ms);  // some heartbeats
  EXPECT_EQ(revoked(), 1);
}

// The clear ends with the revocation of all that was reported. What was reported after it
// had begun is told again.
TEST_F(HeartbeatRecoveryTest, WhatIsReportedWhileTheNodeClearsStays) {
  const auto report = [&](const std::string& hash) {
    return node_.client->ReportExternalKvBlocks("node", {hash}, TierType::HBM).ok();
  };
  EXPECT_TRUE(report("before"));
  master_.hold_full_syncs = true;
  auto cleared = std::async(std::launch::async, [&] { return node_.client->ClearFullSync(); });
  ASSERT_TRUE(WaitFor([&] { return master_.holding.load(); }, 5s));
  EXPECT_TRUE(report("meanwhile"));
  master_.hold_full_syncs = false;
  EXPECT_TRUE(cleared.get());
  std::lock_guard<std::mutex> lock(master_.mu);
  EXPECT_EQ(master_.external, std::set<std::string>{"meanwhile"});
}

// Runs `call` a number of times against a stuck master: what an engine that looks
// up one request after another goes through.
template <typename Call>
void ExpectOneTimeout(FakeMaster& master, Call&& call) {
  master.stuck = true;
  auto calls = std::async(std::launch::async, [&] {
    for (int i = 0; i < 20; ++i) EXPECT_FALSE(call());
  });
  EXPECT_EQ(calls.wait_for(1500ms), std::future_status::ready) << "calls wait for the master";
  master.stuck = false;
  calls.wait();
  EXPECT_TRUE(WaitFor(call, 2s));
}

TEST_F(HeartbeatRecoveryTest, StuckMasterCostsTheEngineOneTimeout) {
  ExpectOneTimeout(master_, [&] {
    std::vector<bool> found;
    return node_.client->BatchLookup({"k"}, &found).ok() && found == std::vector<bool>{true};
  });
}

// Nothing else goes on at the node while it clears. It waits for the heartbeat under way, which
// has 3 s, but not for an answer of its own as well.
TEST_F(HeartbeatRecoveryTest, ClearAsksNothingOfAMasterThatIsKnownToBeStuck) {
  master_.stuck = true;
  std::vector<bool> found;
  EXPECT_FALSE(node_.client->BatchLookup({"k"}, &found).ok());  // finds that out
  auto cleared = std::async(std::launch::async, [&] { return node_.client->ClearFullSync(); });
  EXPECT_EQ(cleared.wait_for(4500ms), std::future_status::ready);
  master_.stuck = false;
  EXPECT_FALSE(cleared.get());
}

TEST(WorkerIdentityTest, StuckMasterCostsTheEngineOneTimeout) {
  FakeMaster master;
  standalone::ExternalKvIdentityClient::Config config;
  config.master_address = master.address_;
  config.node_id = "worker";
  config.node_address = "127.0.0.1";
  standalone::ExternalKvIdentityClient identity(config);
  ASSERT_TRUE(identity.Start());
  ExpectOneTimeout(master, [&] { return identity.MatchExternalKv({"hash"}).size() == 1; });
}

// ---------------------------------------------------------------------------
//  The master's side of a node that was given up on
// ---------------------------------------------------------------------------
std::vector<KvEvent> Adds(const std::vector<std::string>& keys) {
  std::vector<KvEvent> events;
  for (const auto& key : keys)
    events.push_back(KvEvent{KvEvent::Kind::ADD, key, TierType::DRAM, 16});
  return events;
}

size_t CountFound(InMemoryMasterMetadataStore& store, const std::vector<std::string>& keys) {
  size_t found = 0;
  for (const auto& key : keys) found += !store.LookupBlock(key).empty();
  return found;
}

// The network comes back just after the reaper gave up on every node: each hears
// of it and reports its keys again while the reaper is still dropping the keys of
// one node after another.
TEST(ExpiredNodeTest, ReportDuringTheWipeIsKept) {
  InMemoryMasterMetadataStore store;
  const auto now = std::chrono::system_clock::now();
  std::vector<ClientRegistration> nodes(4);
  std::vector<std::vector<std::string>> keys;
  for (size_t n = 0; n < nodes.size(); ++n) {
    nodes[n].node_id = "node" + std::to_string(n);
    keys.push_back(Keys(nodes[n].node_id + "-", 100000));
    ASSERT_TRUE(store.RegisterClient(nodes[n], now, 30s));
    store.ApplyHeartbeat(nodes[n].node_id, 1, now, {}, Adds(keys[n]), /*is_full_sync=*/false);
    keys[n].resize(2000);  // what the first heartbeat carries
  }
  std::thread reaper([&] { store.ExpireStaleClients(now + 1s); });
  for (size_t n = 0; n < nodes.size(); ++n) {
    while (!store.RegisterClient(nodes[n], now, 30s)) std::this_thread::yield();
    store.ApplyHeartbeat(nodes[n].node_id, 1, now, {}, Adds(keys[n]), /*is_full_sync=*/false);
  }
  reaper.join();
  for (size_t n = 0; n < nodes.size(); ++n) EXPECT_EQ(CountFound(store, keys[n]), 2000u);
}

// A process can end while its last report is still being applied.
TEST(ExpiredNodeTest, ReportAppliedDuringTheWipeLeavesNoKeys) {
  const auto now = std::chrono::system_clock::now();
  const auto held = Keys("held-", 50000), more = Keys("more-", 5000);
  for (int round = 0; round < 20; ++round) {
    InMemoryMasterMetadataStore store;
    ClientRegistration node;
    node.node_id = "node";
    ASSERT_TRUE(store.RegisterClient(node, now, 30s));
    store.ApplyHeartbeat("node", 1, now, {}, Adds(held), /*is_full_sync=*/false);
    std::thread reports([&, events = Adds(more)] {
      for (uint64_t seq = 2; store.ApplyHeartbeat("node", seq, now, {}, events, false).status ==
                             HeartbeatResult::APPLIED;)
        ++seq;
    });
    while (CountFound(store, more) == 0) std::this_thread::yield();
    store.ExpireStaleClients(now - 1h, {"node"});
    reports.join();
    ASSERT_EQ(CountFound(store, held) + CountFound(store, more), 0u) << "round " << round;
  }
}

// One that comes back after the time to expire it and before the reaper's round.
TEST(ExpiredNodeTest, RegistrationStartsWithNoKeys) {
  InMemoryMasterMetadataStore store;
  ClientRegistration node;
  node.node_id = "node";
  const auto now = std::chrono::system_clock::now();
  ASSERT_TRUE(store.RegisterClient(node, now, 30s));
  store.ApplyHeartbeat("node", 1, now, {}, Adds({"old"}), /*is_full_sync=*/false);
  ASSERT_TRUE(store.RegisterExternalKvIfAlive("node", {"external"}, TierType::HBM));
  ASSERT_TRUE(store.RegisterClient(node, now + 31s, 30s));
  EXPECT_EQ(store.GetExternalKvCount("node"), 0u);
  store.ApplyHeartbeat("node", 1, now + 31s, {}, Adds({"new"}), /*is_full_sync=*/false);
  EXPECT_EQ(CountFound(store, {"old"}), 0u);
  EXPECT_EQ(CountFound(store, {"new"}), 1u);
}

}  // namespace
}  // namespace mori::umbp
