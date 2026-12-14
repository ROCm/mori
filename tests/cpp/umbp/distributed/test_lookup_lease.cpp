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

// A lookup's lease on keys another node holds, without RDMA: the
// LeaseForwarder, the peer's LeaseKeys and EvictKey feedback, and the
// master's BatchLookup with lease_ms against a real MasterServer and peer
// service.  Nodes are registered with raw gRPC calls, so no PoolClient (and
// no NIC) is needed; the PoolClient end is in test_peer_driven_eviction, the
// store's lease rules in test_in_memory_master_metadata_store, and the
// master applying EvictKey feedback in test_master_eviction_chain.

#include <grpcpp/grpcpp.h>
#include <grpcpp/server_builder.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "umbp.grpc.pb.h"
#include "umbp/distributed/master/in_memory_master_metadata_store.h"
#include "umbp/distributed/master/lease_forwarder.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp_peer.grpc.pb.h"

namespace mori::umbp {
namespace {

using namespace std::chrono_literals;

constexpr uint64_t kPage = 4096;

bool WaitFor(const std::function<bool()>& done, std::chrono::milliseconds budget = 5s) {
  const auto deadline = std::chrono::steady_clock::now() + budget;
  while (std::chrono::steady_clock::now() < deadline) {
    if (done()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return done();
}

// ---------------------------------------------------------------------------
// LeaseForwarder
// ---------------------------------------------------------------------------

struct LeaseCall {
  std::string node_id;
  std::string peer_address;
  std::vector<std::string> keys;
  std::chrono::milliseconds ttl;
};

// Records each dispatch; while held, a dispatch waits, as for a slow peer.
// A node can be made to fail or answer UNIMPLEMENTED.
class FakeDispatcher final : public LeaseKeysDispatcher {
 public:
  LeaseDispatchResult DispatchLeaseKeys(const std::string& node_id, const std::string& peer_address,
                                        std::vector<std::string> keys,
                                        std::chrono::milliseconds ttl) override {
    std::unique_lock<std::mutex> lock(mutex_);
    calls_.push_back({node_id, peer_address, std::move(keys), ttl});
    cv_.notify_all();
    cv_.wait(lock, [this] { return !held_; });
    auto it = results_.find(node_id);
    return it == results_.end() ? LeaseDispatchResult::kOk : it->second;
  }

  void SetResult(const std::string& node_id, LeaseDispatchResult result) {
    std::lock_guard<std::mutex> lock(mutex_);
    results_[node_id] = result;
  }
  void Hold(bool held) {
    std::lock_guard<std::mutex> lock(mutex_);
    held_ = held;
    cv_.notify_all();
  }
  size_t CallsTo(const std::string& node_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<size_t>(std::count_if(calls_.begin(), calls_.end(),
                                             [&](const auto& c) { return c.node_id == node_id; }));
  }
  std::vector<LeaseCall> Calls() {
    std::lock_guard<std::mutex> lock(mutex_);
    return calls_;
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool held_ = false;
  std::vector<LeaseCall> calls_;
  std::map<std::string, LeaseDispatchResult> results_;
};

// A forwarder over a fake dispatcher, with a fixed live view of nodes.
struct Forwarding {
  explicit Forwarding(size_t max_pending = LeaseForwarder::kDefaultMaxPendingKeys,
                      std::chrono::milliseconds backoff = LeaseForwarder::kDefaultFailureBackoff)
      : forwarder(
            &dispatcher,
            [this] {
              ++resolutions;
              return std::unordered_map<std::string, std::string>{
                  {"n1", "peer1"}, {"n2", "peer2"}, {"dead", "peer-dead"}, {"old", "peer-old"}};
            },
            max_pending, backoff) {
    forwarder.Start();
  }

  // Waits until everything queued before is through.  The forwarder sends
  // batch after batch on one thread: a first lease to n2 may share the batch
  // of what came before, a second one cannot, so once that one is sent,
  // every earlier batch is done and what its answers taught is recorded.
  void BatchThrough() {
    for (int round = 0; round < 2; ++round) {
      const size_t before = dispatcher.CallsTo("n2");
      ASSERT_TRUE(forwarder.Enqueue("n2", {"probe"}, 1000ms));
      ASSERT_TRUE(WaitFor([&] { return dispatcher.CallsTo("n2") > before; }));
    }
  }

  FakeDispatcher dispatcher;
  std::atomic<size_t> resolutions{0};
  LeaseForwarder forwarder;
};

// Lookups never wait for a peer; what queues for a node goes in one request,
// each key once, for the longest lease asked, at the address looked up once
// per batch; and what does not fit is dropped and counted.
TEST(LeaseForwarder, QueuesWithoutWaitingCoalescesAndDropsWhatDoesNotFit) {
  Forwarding f(/*max_pending=*/4);
  f.dispatcher.Hold(true);  // the first lease is held, as by a slow peer
  ASSERT_TRUE(f.forwarder.Enqueue("n1", {"a"}, 1000ms));
  ASSERT_TRUE(WaitFor([&] { return f.dispatcher.CallsTo("n1") == 1; }));

  const auto start = std::chrono::steady_clock::now();
  EXPECT_TRUE(f.forwarder.Enqueue("n1", {"b", "c"}, 1000ms));
  EXPECT_TRUE(f.forwarder.Enqueue("n1", {"c", "d"}, 3000ms));
  EXPECT_TRUE(f.forwarder.Enqueue("n2", {"x"}, 2000ms));
  EXPECT_FALSE(f.forwarder.Enqueue("n2", {"y"}, 2000ms));  // the fifth key
  EXPECT_LT(std::chrono::steady_clock::now() - start, 2s);
  EXPECT_EQ(f.forwarder.DroppedKeys(), 1u);
  f.dispatcher.Hold(false);

  ASSERT_TRUE(WaitFor([&] { return f.dispatcher.Calls().size() == 3; }));
  for (const auto& call : f.dispatcher.Calls()) {
    if (call.keys == std::vector<std::string>{"a"}) continue;
    if (call.node_id == "n1") {
      EXPECT_EQ(call.peer_address, "peer1");
      EXPECT_EQ(call.keys, (std::vector<std::string>{"b", "c", "d"}));
      EXPECT_EQ(call.ttl, 3000ms);
    } else {
      EXPECT_EQ(call.keys, (std::vector<std::string>{"x"}));
      EXPECT_EQ(call.ttl, 2000ms);
    }
  }
  EXPECT_EQ(f.resolutions.load(), 2u);
}

// A node whose LeaseKeys fails, or that is too old to know it, is backed
// off: its leases are dropped unsent and counted, others still go, and it
// is tried again when the backoff ends, or at once if it registers again.
TEST(LeaseForwarder, BacksOffAFailingNodeUntilItRegistersAgain) {
  Forwarding f(LeaseForwarder::kDefaultMaxPendingKeys, /*backoff=*/1500ms);
  f.dispatcher.SetResult("dead", LeaseDispatchResult::kFailed);
  f.dispatcher.SetResult("old", LeaseDispatchResult::kUnimplemented);
  const auto before_failure = std::chrono::steady_clock::now();
  f.forwarder.Enqueue("dead", {"a"}, 1000ms);
  f.forwarder.Enqueue("old", {"a"}, 1000ms);
  f.BatchThrough();
  f.forwarder.Enqueue("dead", {"b"}, 1000ms);
  f.forwarder.Enqueue("old", {"b"}, 1000ms);
  f.BatchThrough();
  // Checked only while the backoff surely runs, however slow this host is.
  if (std::chrono::steady_clock::now() - before_failure < 1s) {
    EXPECT_EQ(f.dispatcher.CallsTo("dead"), 1u);
    EXPECT_EQ(f.dispatcher.CallsTo("old"), 1u);
    EXPECT_EQ(f.forwarder.DroppedKeys(), 4u);
  }

  // Registered again (perhaps upgraded): tried at once.
  f.dispatcher.SetResult("old", LeaseDispatchResult::kOk);
  f.forwarder.Forget("old");
  f.forwarder.Enqueue("old", {"c"}, 1000ms);
  ASSERT_TRUE(WaitFor([&] {
    const auto calls = f.dispatcher.Calls();
    return calls.back().node_id == "old" && calls.back().keys == std::vector<std::string>{"c"};
  }));

  // The failing one, once its backoff ends.
  f.dispatcher.SetResult("dead", LeaseDispatchResult::kOk);
  ASSERT_TRUE(WaitFor(
      [&] {
        f.forwarder.Enqueue("dead", {"d"}, 1000ms);
        const auto calls = f.dispatcher.Calls();
        return calls.back().node_id == "dead" && calls.back().keys == std::vector<std::string>{"d"};
      },
      10s));
  EXPECT_GE(std::chrono::steady_clock::now() - before_failure, 1500ms);
}

// ---------------------------------------------------------------------------
// The master's BatchLookup with a lease, forwarded to owners.
// ---------------------------------------------------------------------------

// A stand-in peer service that records the LeaseKeys it is sent, or, while
// `implemented` is false, answers UNIMPLEMENTED as an older peer does.
class FakePeer final : public ::umbp::UMBPPeer::Service {
 public:
  FakePeer() {
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port_);
    builder.RegisterService(this);
    server_ = builder.BuildAndStart();
  }
  ~FakePeer() override {
    if (server_) server_->Shutdown(std::chrono::system_clock::now() + 1s);
  }

  grpc::Status LeaseKeys(grpc::ServerContext* /*ctx*/, const ::umbp::LeaseKeysRequest* request,
                         ::umbp::LeaseKeysResponse* /*response*/) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ++calls_;
    if (!implemented_) return grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "too old");
    ttls_.push_back(std::chrono::milliseconds(request->ttl_ms()));
    return grpc::Status::OK;
  }

  std::string Address() const { return "127.0.0.1:" + std::to_string(port_); }
  void SetImplemented(bool implemented) {
    std::lock_guard<std::mutex> lock(mutex_);
    implemented_ = implemented;
  }
  size_t Calls() {
    std::lock_guard<std::mutex> lock(mutex_);
    return calls_;
  }
  std::vector<std::chrono::milliseconds> Ttls() {
    std::lock_guard<std::mutex> lock(mutex_);
    return ttls_;
  }

 private:
  int port_ = 0;
  std::unique_ptr<grpc::Server> server_;
  std::mutex mutex_;
  bool implemented_ = true;
  size_t calls_ = 0;
  std::vector<std::chrono::milliseconds> ttls_;
};

class MasterLookupLeaseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    MasterServerConfig cfg;
    cfg.listen_address = "0.0.0.0:0";
    // For GetEvictionCandidates, which shows what the master holds leased.
    cfg.registry_config.advertise_peer_driven_eviction = true;
    master_ = std::make_unique<MasterServer>(std::move(cfg));
    master_thread_ = std::thread([this] { master_->Run(); });
    ASSERT_TRUE(WaitFor([&] { return master_->GetBoundPort() != 0; }));
    stub_ = ::umbp::UMBPMaster::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(master_->GetBoundPort()),
                            grpc::InsecureChannelCredentials()));

    owner_ = std::make_unique<FakePeer>();
    advertised_ = Register("owner", owner_->Address(), {"a", "b", "c"});
    probe_ = std::make_unique<FakePeer>();
    std::vector<std::string> probe_keys;
    for (int i = 0; i < 64; ++i) probe_keys.push_back("probe-" + std::to_string(i));
    Register("probe", probe_->Address(), probe_keys);
  }

  void TearDown() override {
    stub_.reset();
    if (master_) master_->Shutdown();
    if (master_thread_.joinable()) master_thread_.join();
    master_.reset();
    owner_.reset();
    probe_.reset();
  }

  // Registers `node_id` and reports `keys` on its DRAM, as a peer's
  // registration and full sync would; returns supports_lookup_lease.
  bool Register(const std::string& node_id, const std::string& peer_address,
                const std::vector<std::string>& keys) {
    ::umbp::RegisterClientRequest reg;
    reg.set_node_id(node_id);
    reg.set_node_address("127.0.0.1");
    reg.set_peer_address(peer_address);
    auto* cap = reg.add_tier_capacities();
    cap->set_tier(::umbp::TIER_DRAM);
    cap->set_total_capacity_bytes(16 * kPage);
    cap->set_available_capacity_bytes(16 * kPage);
    ::umbp::RegisterClientResponse reg_resp;
    grpc::ClientContext reg_ctx;
    // Again while still alive is refused, as a restarted node's is.
    const auto status = stub_->RegisterClient(&reg_ctx, reg, &reg_resp);
    EXPECT_TRUE(status.ok() || status.error_code() == grpc::StatusCode::ALREADY_EXISTS)
        << status.error_message();

    ::umbp::HeartbeatRequest beat;
    beat.set_node_id(node_id);
    beat.set_is_full_sync(true);
    *beat.add_tier_capacities() = *cap;
    auto* bundle = beat.add_bundles();
    for (const auto& key : keys) {
      auto* event = bundle->add_events();
      event->set_kind(::umbp::KvEvent::ADD);
      event->set_key(key);
      event->set_tier(::umbp::TIER_DRAM);
      event->set_size(kPage);
    }
    ::umbp::HeartbeatResponse beat_resp;
    grpc::ClientContext beat_ctx;
    EXPECT_TRUE(stub_->Heartbeat(&beat_ctx, beat, &beat_resp).ok());
    return reg_resp.supports_lookup_lease();
  }

  std::vector<bool> Lookup(const std::vector<std::string>& keys, uint32_t lease_ms) {
    ::umbp::BatchLookupRequest req;
    req.set_node_id("caller");
    for (const auto& key : keys) req.add_keys(key);
    req.set_lease_ms(lease_ms);
    ::umbp::BatchLookupResponse resp;
    grpc::ClientContext ctx;
    EXPECT_TRUE(stub_->BatchLookup(&ctx, req, &resp).ok());
    return std::vector<bool>(resp.found().begin(), resp.found().end());
  }

  // The owner's keys the master would offer as victims: leased ones are not.
  std::set<std::string> MasterCandidates() {
    ::umbp::GetEvictionCandidatesRequest req;
    req.set_node_id("owner");
    req.set_tier(::umbp::TIER_DRAM);
    req.set_bytes(16 * kPage);
    ::umbp::GetEvictionCandidatesResponse resp;
    grpc::ClientContext ctx;
    EXPECT_TRUE(stub_->GetEvictionCandidates(&ctx, req, &resp).ok());
    return {resp.keys().begin(), resp.keys().end()};
  }

  // Waits until every lease forwarded before is through: looks up a fresh
  // key of the probe peer, twice, and waits for its LeaseKeys (see
  // Forwarding::BatchThrough).
  void Barrier() {
    for (int round = 0; round < 2; ++round) {
      const size_t before = probe_->Calls();
      Lookup({"probe-" + std::to_string(next_probe_++)}, 5000);
      ASSERT_TRUE(WaitFor([&] { return probe_->Calls() > before; }));
    }
  }

  std::unique_ptr<MasterServer> master_;
  std::thread master_thread_;
  std::unique_ptr<::umbp::UMBPMaster::Stub> stub_;
  std::unique_ptr<FakePeer> owner_;
  std::unique_ptr<FakePeer> probe_;
  bool advertised_ = false;
  int next_probe_ = 0;
};

// A lookup leases what it finds at the master and passes the lease on to the
// owner; a key looked up again is passed on only once less than half its
// lease is left, the owner's lease from the last renewal covering it until
// then.  (The owner leasing its copy is in test_peer_pool and, end to end,
// test_peer_driven_eviction.)
TEST_F(MasterLookupLeaseTest, ALookupLeasesAtTheMasterAndOnTheOwnerOncePerHalfLease) {
  EXPECT_TRUE(advertised_);
  const auto start = std::chrono::steady_clock::now();
  EXPECT_EQ(Lookup({"a", "missing"}, 4000), (std::vector<bool>{true, false}));
  EXPECT_EQ(MasterCandidates(), (std::set<std::string>{"b", "c"}));
  Lookup({"a"}, 4000);
  Lookup({"a"}, 4000);
  const bool prompt = std::chrono::steady_clock::now() - start < 1500ms;
  Barrier();
  if (prompt) EXPECT_EQ(owner_->Ttls(), (std::vector<std::chrono::milliseconds>{4000ms}));

  std::this_thread::sleep_for(2100ms);  // under half of 4 s left now
  Lookup({"a"}, 4000);
  Barrier();
  EXPECT_EQ(owner_->Ttls().size(), 2u);
}

TEST_F(MasterLookupLeaseTest, ALookupWithoutALeaseLeasesNothing) {
  EXPECT_EQ(Lookup({"a", "missing"}, 0), (std::vector<bool>{true, false}));
  EXPECT_EQ(MasterCandidates(), (std::set<std::string>{"a", "b", "c"}));
  Barrier();
  EXPECT_EQ(owner_->Calls(), 0u);
}

// The master caps the lease it forwards at 10 minutes, as a node caps its
// own.  Seen at the wire: a real owner would clamp it again.
TEST_F(MasterLookupLeaseTest, TheMasterCapsTheLeaseItForwards) {
  Lookup({"a"}, 3600 * 1000);
  ASSERT_TRUE(WaitFor([&] { return !owner_->Ttls().empty(); }));
  EXPECT_EQ(owner_->Ttls()[0], std::chrono::milliseconds(std::chrono::minutes(10)));
}

// A peer too old for LeaseKeys is backed off, as any that fails; registering
// again (an upgrade keeps its host and port) ends that at once.
TEST_F(MasterLookupLeaseTest, ReRegistrationEndsTheBackoffOfAnOldPeer) {
  FakePeer peer;
  peer.SetImplemented(false);
  Register("legacy", peer.Address(), {"y1", "y2", "y3"});
  Lookup({"y1"}, 5000);
  ASSERT_TRUE(WaitFor([&] { return peer.Calls() == 1; }));

  // Upgraded in place, not yet registered again: still backed off.
  peer.SetImplemented(true);
  Barrier();
  Lookup({"y2"}, 5000);
  Barrier();
  EXPECT_EQ(peer.Calls(), 1u);

  Register("legacy", peer.Address(), {"y1", "y2", "y3"});
  Lookup({"y3"}, 5000);
  ASSERT_TRUE(WaitFor([&] { return peer.Ttls().size() == 1; }));
}

// A master takes lookup leases, and advertises them, only if configured to
// and on a store that keeps them: not on Redis, whose master-mode nodes
// would otherwise lease keys it picks every round.  The interface's defaults,
// which such a store keeps, answer existence and lease nothing.  (The client
// side of a master without them is in test_peer_driven_eviction.)
class StoreWithoutLookupLeases final : public InMemoryMasterMetadataStore {
 public:
  bool SupportsLookupLease() const override { return false; }
  std::vector<LookupLease> BatchLookupBlockAndLease(
      const std::vector<std::string>& keys, std::chrono::system_clock::time_point now,
      std::chrono::system_clock::duration lease) override {
    return IMasterMetadataStore::BatchLookupBlockAndLease(keys, now, lease);
  }
  void ExtendLeases(const std::vector<std::pair<std::string, std::chrono::milliseconds>>& leases,
                    std::chrono::system_clock::time_point now) override {
    IMasterMetadataStore::ExtendLeases(leases, now);
  }
};

TEST(MasterLookupLeaseGate, AStoreWithoutLookupLeasesTurnsThemOff) {
  ClientRegistryConfig config;
  InMemoryMasterMetadataStore in_memory;
  StoreWithoutLookupLeases other;
  EXPECT_TRUE(MasterTakesLookupLeases(config, in_memory));
  EXPECT_FALSE(MasterTakesLookupLeases(config, other));
  config.advertise_lookup_lease = false;
  EXPECT_FALSE(MasterTakesLookupLeases(config, in_memory));

  const auto now = std::chrono::system_clock::now();
  ClientRegistration reg;
  reg.node_id = "n1";
  reg.peer_address = "peer";
  ASSERT_TRUE(other.RegisterClient(reg, now, 30s));
  other.ApplyHeartbeat("n1", 1, now, {}, {{KvEvent::Kind::ADD, "k", TierType::DRAM, 1}}, true);
  const auto looked = other.BatchLookupBlockAndLease({"k", "missing"}, now, 10s);
  EXPECT_TRUE(looked[0].found);
  EXPECT_FALSE(looked[0].renewed);
  EXPECT_FALSE(looked[1].found);
  other.ExtendLeases({{"k", std::chrono::milliseconds(10000)}}, now);
  EXPECT_FALSE(other
                   .EnumerateEvictionCandidates({NodeTierKey{"n1", TierType::DRAM}},
                                                EvictionOrder::kLeastRecentlyAccessed, 0, now)
                   .empty())
      << "the store leased a key without lookup leases";
}

}  // namespace
}  // namespace mori::umbp
