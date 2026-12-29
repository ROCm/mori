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

// Read-only admin API (MasterAdmin): key and node answers against known
// placement, missing key / node, stale heartbeat, and that inspection leaves
// lease, recency and eviction order untouched. The last suite runs a real
// MasterServer and reads the routes over HTTP from its metrics port.

#include <arpa/inet.h>
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "umbp.grpc.pb.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/in_memory_master_metadata_store.h"
#include "umbp/distributed/master/master_admin.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {
namespace {

using Clock = std::chrono::system_clock;
using namespace std::chrono_literals;

constexpr uint64_t kGiB = 1ULL << 30;

ClientRegistration MakeRegistration(const std::string& node_id, bool with_caps = true) {
  ClientRegistration reg;
  reg.node_id = node_id;
  reg.node_address = "10.0.0.1:8080";
  // Distinct per node (node-a -> 50097, node-b -> 50098), so a location that
  // reports the wrong node's peer is caught.
  reg.peer_address = "10.0.0.1:" + std::to_string(50000 + node_id.back());
  reg.tags = {"sgl_role=prefill"};
  if (with_caps) {
    reg.tier_capacities[TierType::DRAM] = TierCapacity{4 * kGiB, 3 * kGiB, 1 * kGiB};
    reg.tier_capacities[TierType::SSD] = TierCapacity{100 * kGiB, 100 * kGiB, 0};
  }
  return reg;
}

KvEvent Add(const std::string& key, TierType tier, uint64_t size) {
  KvEvent ev;
  ev.kind = KvEvent::Kind::ADD;
  ev.key = key;
  ev.tier = tier;
  ev.size = size;
  return ev;
}

bool Contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

class MasterAdminTest : public ::testing::Test {
 protected:
  void SetUp() override {
    now_ = Clock::now();
    ASSERT_TRUE(store_.RegisterClient(MakeRegistration("node-a"), now_, 30s));
    ASSERT_TRUE(store_.RegisterClient(MakeRegistration("node-b"), now_, 30s));
    // node-a: k1 on DRAM and SSD; node-b: k1 on DRAM, k2 on DRAM.
    const auto caps_a = MakeRegistration("node-a").tier_capacities;
    const auto caps_b = MakeRegistration("node-b").tier_capacities;
    ASSERT_EQ(store_
                  .ApplyHeartbeat("node-a", 1, now_, caps_a,
                                  {Add("k1", TierType::DRAM, 4096), Add("k1", TierType::SSD, 4096)},
                                  false)
                  .status,
              HeartbeatResult::APPLIED);
    ASSERT_EQ(store_
                  .ApplyHeartbeat(
                      "node-b", 1, now_, caps_b,
                      {Add("k1", TierType::DRAM, 4096), Add("k2", TierType::DRAM, 8192)}, false)
                  .status,
              HeartbeatResult::APPLIED);
  }

  AdminResponse Get(const std::string& target, Clock::time_point at) {
    AdminResponse r;
    EXPECT_TRUE(admin_.Handle("GET", target, at, &r)) << target;
    return r;
  }
  AdminResponse Get(const std::string& target) { return Get(target, now_); }

  InMemoryMasterMetadataStore store_;
  // The defaults: heartbeat TTL 10 s, 3 missed heartbeats, interval TTL / 2.
  ClientRegistryConfig registry_;
  MasterAdmin admin_{store_, registry_};
  Clock::time_point now_;
};

TEST_F(MasterAdminTest, KeyReportsEveryLocationWithTierSizeAndNode) {
  const auto r = Get("/admin/v1/key?key=k1");
  EXPECT_EQ(r.status, 200);
  const std::string& b = r.body;
  EXPECT_TRUE(Contains(b, R"("key":"k1","found":true)")) << b;
  EXPECT_TRUE(Contains(b, R"("state":"RESIDENT")")) << b;
  EXPECT_TRUE(Contains(
      b,
      R"({"node_id":"node-a","peer_address":"10.0.0.1:50097","node_status":"ALIVE","tier":"DRAM","logical_tier":"","size_bytes":4096})"))
      << b;
  EXPECT_TRUE(Contains(
      b,
      R"({"node_id":"node-a","peer_address":"10.0.0.1:50097","node_status":"ALIVE","tier":"SSD","logical_tier":"","size_bytes":4096})"))
      << b;
  EXPECT_TRUE(Contains(
      b,
      R"("node_id":"node-b","peer_address":"10.0.0.1:50098","node_status":"ALIVE","tier":"DRAM")"))
      << b;
  EXPECT_TRUE(Contains(b, R"("routable":true)")) << b;
  EXPECT_TRUE(Contains(b, R"("lease":{"leased":false)")) << b;
  EXPECT_TRUE(Contains(b, R"("access_count":0)")) << b;
}

TEST_F(MasterAdminTest, MissingKeyIs404Absent) {
  const auto r = Get("/admin/v1/key?key=nope");
  EXPECT_EQ(r.status, 404);
  EXPECT_TRUE(Contains(r.body, R"("key":"nope","found":false)")) << r.body;
  EXPECT_TRUE(Contains(r.body, R"("state":"ABSENT","locations":[])")) << r.body;
}

TEST_F(MasterAdminTest, KeyIsPercentDecoded) {
  ASSERT_EQ(store_
                .ApplyHeartbeat("node-a", 2, now_, MakeRegistration("node-a").tier_capacities,
                                {Add("a/b c&d", TierType::DRAM, 1)}, false)
                .status,
            HeartbeatResult::APPLIED);
  const auto r = Get("/admin/v1/key?key=a%2Fb+c%26d");
  EXPECT_EQ(r.status, 200) << r.body;
  EXPECT_TRUE(Contains(r.body, R"("key":"a/b c&d")")) << r.body;
  EXPECT_EQ(MasterAdmin::UrlDecode("%41%zz%4"), "A%zz%4");
}

TEST_F(MasterAdminTest, KeyThatIsNotUtf8StillGivesValidJson) {
  // Keys are bytes: valid UTF-8 passes through, any other byte becomes U+FFFD,
  // so strict JSON parsers (jq, Go, serde) accept every answer.
  const auto r = Get("/admin/v1/key?key=ok%C3%A9bad%FF%10x%E2%82");
  EXPECT_EQ(r.status, 404);
  EXPECT_TRUE(Contains(r.body,
                       "\"key\":\"ok\xC3\xA9"
                       "bad\\ufffd\\u0010x\\ufffd\\ufffd\""))
      << r.body;
  EXPECT_EQ(r.body.find('\xFF'), std::string::npos) << r.body;
}

TEST_F(MasterAdminTest, RouteGetLeaseShowsAsLeasedThenExpires) {
  store_.LookupBlockForRouteGet("k2", {}, now_, 2s);
  auto r = Get("/admin/v1/key?key=k2", now_ + 500ms);
  EXPECT_TRUE(Contains(r.body, R"("state":"LEASED")")) << r.body;
  EXPECT_TRUE(Contains(r.body, R"("leased":true)")) << r.body;
  EXPECT_TRUE(Contains(r.body, R"("remaining_ms":1500)")) << r.body;
  EXPECT_TRUE(Contains(r.body, R"("access_count":1)")) << r.body;
  r = Get("/admin/v1/key?key=k2", now_ + 3s);
  EXPECT_TRUE(Contains(r.body, R"("state":"RESIDENT")")) << r.body;
  EXPECT_TRUE(Contains(r.body, R"("remaining_ms":0)")) << r.body;
}

TEST_F(MasterAdminTest, NodeReportsHealthCapacityAndHeartbeat) {
  const auto r = Get("/admin/v1/node?node_id=node-a", now_ + 1500ms);
  EXPECT_EQ(r.status, 200);
  const std::string& b = r.body;
  EXPECT_TRUE(Contains(b, R"("node_id":"node-a","status":"ALIVE","health":"HEALTHY")")) << b;
  EXPECT_TRUE(Contains(b, R"("peer_address":"10.0.0.1:50097","tags":["sgl_role=prefill"])")) << b;
  EXPECT_TRUE(Contains(
      b,
      R"("age_ms":1500,"interval_ms":5000,"ttl_ms":10000,"expires_after_ms":30000,"last_applied_seq":1)"))
      << b;
  // 4 GiB total, 3 GiB free -> 1 GiB used, 25%.
  EXPECT_TRUE(Contains(
      b,
      R"({"tier":"DRAM","total_bytes":4294967296,"available_bytes":3221225472,"used_bytes":1073741824,"utilization":0.25,"max_allocatable_bytes":1073741824})"))
      << b;
  EXPECT_TRUE(Contains(b, R"({"tier":"SSD","total_bytes":107374182400)")) << b;
  EXPECT_TRUE(Contains(b, R"("capacity_reported":true)")) << b;
}

TEST_F(MasterAdminTest, StaleHeartbeatThenExpired) {
  // Past the TTL but not yet reaped: still ALIVE, flagged STALE.
  auto r = Get("/admin/v1/node?node_id=node-a", now_ + 11s);
  EXPECT_TRUE(Contains(r.body, R"("status":"ALIVE","health":"STALE")")) << r.body;
  EXPECT_TRUE(Contains(r.body, R"("age_ms":11000)")) << r.body;

  // The reaper flips it to EXPIRED and drops its locations.
  const auto expired = store_.ExpireStaleClients(now_ + 1s);
  ASSERT_EQ(expired.size(), 2u);
  r = Get("/admin/v1/node?node_id=node-a", now_ + 31s);
  EXPECT_EQ(r.status, 200);
  EXPECT_TRUE(Contains(r.body, R"("status":"EXPIRED","health":"EXPIRED")")) << r.body;
  // The list shows ALIVE nodes only; the expired one is still queryable by id.
  r = Get("/admin/v1/nodes", now_ + 31s);
  EXPECT_TRUE(Contains(r.body, R"("count":0,"nodes":[])")) << r.body;
  r = Get("/admin/v1/key?key=k1", now_ + 31s);
  EXPECT_EQ(r.status, 404) << r.body;
}

TEST_F(MasterAdminTest, UnknownNodeIs404) {
  const auto r = Get("/admin/v1/node?node_id=ghost");
  EXPECT_EQ(r.status, 404);
  EXPECT_TRUE(Contains(r.body, R"("node_id":"ghost","found":false)")) << r.body;
}

TEST_F(MasterAdminTest, NodeWithoutCapacityReportSaysSo) {
  ASSERT_TRUE(store_.RegisterClient(MakeRegistration("bare", /*with_caps=*/false), now_, 30s));
  const auto r = Get("/admin/v1/node?node_id=bare");
  EXPECT_TRUE(Contains(r.body, R"("capacity_reported":false,"tiers":[])")) << r.body;
}

// max_allocatable_bytes 0 means "as much as is available" (TierCapacity), as
// a node registered from Python reports it: the node view shows what the tier
// can actually admit, never 0 B next to free space.
TEST_F(MasterAdminTest, LargestAdmissibleValueIsWhatTheTierCanAdmit) {
  ClientRegistration reg = MakeRegistration("legacy", /*with_caps=*/false);
  reg.tier_capacities[TierType::DRAM] = TierCapacity{4096, 1536, 0};    // unreported
  reg.tier_capacities[TierType::HBM] = TierCapacity{4096, 1024, 2048};  // above available
  ASSERT_TRUE(store_.RegisterClient(reg, now_, 30s));
  const auto r = Get("/admin/v1/node?node_id=legacy");
  EXPECT_TRUE(Contains(
      r.body,
      R"("tier":"DRAM","total_bytes":4096,"available_bytes":1536,"used_bytes":2560,"utilization":0.625,"max_allocatable_bytes":1536})"))
      << r.body;
  EXPECT_TRUE(Contains(
      r.body,
      R"("tier":"HBM","total_bytes":4096,"available_bytes":1024,"used_bytes":3072,"utilization":0.75,"max_allocatable_bytes":1024})"))
      << r.body;
}

TEST_F(MasterAdminTest, NodesListsAliveNodesSorted) {
  const auto r = Get("/admin/v1/nodes");
  EXPECT_EQ(r.status, 200);
  EXPECT_TRUE(Contains(r.body, R"("count":2,"nodes":[{"node_id":"node-a")")) << r.body;
  EXPECT_LT(r.body.find("node-a"), r.body.find("node-b"));
}

TEST_F(MasterAdminTest, RejectsWritesAndBadRequests) {
  AdminResponse r;
  for (const char* method : {"POST", "PUT", "DELETE", "PATCH"}) {
    ASSERT_TRUE(admin_.Handle(method, "/admin/v1/key?key=k1", now_, &r));
    EXPECT_EQ(r.status, 405) << method;
    EXPECT_EQ(r.allow, "GET") << method;  // RFC 9110: every 405 says what is allowed
  }
  EXPECT_EQ(Get("/admin/v1/key").status, 400);
  EXPECT_EQ(Get("/admin/v1/key?key=").status, 400);
  EXPECT_EQ(Get("/admin/v1/node").status, 400);
  EXPECT_EQ(Get("/admin/v1/bogus").status, 404);
  EXPECT_EQ(Get("/admin/v1").status, 200);
  EXPECT_EQ(Get("/admin/v1/nodes/").status, 200);
  // Not ours: left to the HTTP server's own 404.
  EXPECT_FALSE(admin_.Handle("GET", "/metrics", now_, &r));
  EXPECT_FALSE(admin_.Handle("GET", "/administrator", now_, &r));
}

// The acceptance criterion "no endpoint changes store state": hammer every
// route, then compare everything eviction reads before and after.
TEST_F(MasterAdminTest, InspectionLeavesLeaseRecencyAndEvictionOrderUnchanged) {
  // Give the keys distinct recency so the order means something.
  store_.LookupBlockForRouteGet("k2", {}, now_ - 10s, 1s);
  store_.LookupBlockForRouteGet("k1", {}, now_ - 5s, 1s);

  auto snapshot = [&] {
    std::vector<std::string> out;
    for (const char* key : {"k1", "k2"}) {
      const auto b = store_.InspectBlock(key);
      EXPECT_TRUE(b.has_value());
      out.push_back(
          std::string(key) + " acc=" + std::to_string(b->metrics.access_count) +
          " last=" + std::to_string(b->metrics.last_accessed_at.time_since_epoch().count()) +
          " lease=" + std::to_string(b->lease_expiry.time_since_epoch().count()));
    }
    const auto cands =
        store_.EnumerateEvictionCandidates({{"node-b", TierType::DRAM}, {"node-a", TierType::DRAM}},
                                           EvictionOrder::kLeastRecentlyAccessed, 0, now_);
    for (const auto& [bucket, rows] : cands) {
      std::string line = bucket.node_id + ":";
      for (const auto& row : rows) line += " " + row.key;
      out.push_back(line);
    }
    return out;
  };

  const auto before = snapshot();
  for (int i = 0; i < 50; ++i) {
    Get("/admin/v1/key?key=k1");
    Get("/admin/v1/key?key=k2");
    Get("/admin/v1/key?key=missing");
    Get("/admin/v1/node?node_id=node-a");
    Get("/admin/v1/nodes");
  }
  EXPECT_EQ(snapshot(), before);
  // And the order is the recency order, oldest first.
  EXPECT_EQ(before.back(), "node-b: k2 k1");
}

TEST_F(MasterAdminTest, NonFiniteUtilizationIsNullNotNan) {
  // peak_member_utilization comes from the peer unchecked; nan/inf are not JSON.
  ClientRegistration reg = MakeRegistration("node-n");
  LogicalTierCapacity fast;
  fast.representative_tier = TierType::DRAM;
  fast.capacity = TierCapacity{kGiB, kGiB, 0};
  fast.peak_member_utilization = std::nan("");
  LogicalTierCapacity slow = fast;
  slow.peak_member_utilization = std::numeric_limits<double>::infinity();
  reg.logical_tier_capacities["fast"] = fast;
  reg.logical_tier_capacities["slow"] = slow;
  ASSERT_TRUE(store_.RegisterClient(reg, now_, 30s));
  for (const char* target : {"/admin/v1/node?node_id=node-n", "/admin/v1/nodes"}) {
    const auto r = Get(target);
    EXPECT_EQ(r.status, 200);
    EXPECT_FALSE(Contains(r.body, "nan")) << r.body;
    EXPECT_FALSE(Contains(r.body, "inf")) << r.body;
    EXPECT_TRUE(Contains(r.body, R"("peak_member_utilization":null)")) << r.body;
  }
}

// A store that reports a status the admin API has no name for.
class UndecodedStatusStore : public InMemoryMasterMetadataStore {
 public:
  std::optional<ClientRecord> GetClient(const std::string& node_id) const override {
    auto record = InMemoryMasterMetadataStore::GetClient(node_id);
    if (record) record->status = ClientStatus::UNKNOWN;
    return record;
  }
};

TEST(MasterAdminStatus, UndecodedStatusIsUnknownNotExpired) {
  UndecodedStatusStore store;
  ASSERT_TRUE(store.RegisterClient(MakeRegistration("node-a"), Clock::now(), 30s));
  MasterAdmin admin(store, ClientRegistryConfig{});
  AdminResponse r;
  ASSERT_TRUE(admin.Handle("GET", "/admin/v1/node?node_id=node-a", Clock::now(), &r));
  EXPECT_TRUE(Contains(r.body, R"("status":"UNKNOWN","health":"UNKNOWN")")) << r.body;
}

// ---------------------------------------------------------------------------
//  Real MasterServer: register over gRPC, read over HTTP.
// ---------------------------------------------------------------------------

uint16_t AllocPort() {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) throw std::runtime_error("AllocPort socket() failed");
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    throw std::runtime_error("AllocPort bind() failed");
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
    ::close(fd);
    throw std::runtime_error("AllocPort getsockname() failed");
  }
  ::close(fd);
  return ntohs(addr.sin_port);
}

bool WaitFor(const std::function<bool()>& pred, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (pred()) return true;
    std::this_thread::sleep_for(20ms);
  }
  return pred();
}

struct HttpResult {
  int status = 0;
  std::string content_type;
  std::string head;  // status line and headers
  std::string body;
};

HttpResult HttpRequest(uint16_t port, const std::string& method, const std::string& target) {
  HttpResult out;
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return out;
  // A server that never answers fails the test instead of hanging it.
  timeval tv{10, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return out;
  }
  const std::string req = method + " " + target + " HTTP/1.0\r\nHost: localhost\r\n\r\n";
  ::send(fd, req.data(), req.size(), MSG_NOSIGNAL);
  std::string resp;
  char buf[4096];
  ssize_t n;
  while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, static_cast<size_t>(n));
  ::close(fd);
  if (resp.rfind("HTTP/1.1 ", 0) == 0) out.status = std::stoi(resp.substr(9, 3));
  const auto ct = resp.find("Content-Type: ");
  if (ct != std::string::npos) {
    out.content_type = resp.substr(ct + 14, resp.find("\r\n", ct) - ct - 14);
  }
  const auto sep = resp.find("\r\n\r\n");
  out.head = resp.substr(0, sep);
  out.body = sep == std::string::npos ? resp : resp.substr(sep + 4);
  return out;
}

class RealMasterAdminTest : public ::testing::Test {
 protected:
  // The admin routes are opt-in (UMBP_MASTER_ADMIN_API); these tests want them.
  virtual bool AdminApi() const { return true; }

  void SetUp() override {
    // MasterServerConfig takes the metrics port as a number and treats 0 as
    // "off", so reserve-and-release is unavoidable; retry on a lost race (the
    // same approach as test_umbp_tags.cpp).
    for (int attempt = 0; attempt < 8; ++attempt) {
      metrics_port_ = AllocPort();
      MasterServerConfig cfg = MasterServerConfig::FromEnvironment();
      // Not the default, so a figure computed apart from the master's shows.
      cfg.registry_config.heartbeat_interval_divisor = 4;
      cfg.admin_api = AdminApi();
      cfg.listen_address = "127.0.0.1:0";
      cfg.metrics_port = metrics_port_;
      server_ = std::make_unique<MasterServer>(std::move(cfg));
      run_failed_ = false;
      thread_ = std::thread([this] {
        try {
          server_->Run();
        } catch (const std::exception&) {
          run_failed_ = true;
        }
      });
      if (WaitFor([this] { return server_->GetBoundPort() != 0 || run_failed_.load(); }, 5s) &&
          !run_failed_) {
        break;
      }
      server_->Shutdown();
      if (thread_.joinable()) thread_.join();
      server_.reset();
    }
    ASSERT_NE(server_, nullptr);
    ASSERT_FALSE(run_failed_.load());
    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(server_->GetBoundPort()),
                                       grpc::InsecureChannelCredentials());
    stub_ = ::umbp::UMBPMaster::NewStub(channel);
  }

  void TearDown() override {
    if (server_) server_->Shutdown();
    if (thread_.joinable()) thread_.join();
  }

  // Returns the heartbeat interval the master told the node to use.
  uint64_t Register(const std::string& node_id, const std::string& peer) {
    ::umbp::RegisterClientRequest req;
    req.set_node_id(node_id);
    req.set_node_address("127.0.0.1:1");
    req.set_peer_address(peer);
    auto* cap = req.add_tier_capacities();
    cap->set_tier(::umbp::TIER_DRAM);
    cap->set_total_capacity_bytes(8 * kGiB);
    cap->set_available_capacity_bytes(6 * kGiB);
    ::umbp::RegisterClientResponse resp;
    grpc::ClientContext ctx;
    EXPECT_TRUE(stub_->RegisterClient(&ctx, req, &resp).ok());
    return resp.heartbeat_interval_ms();
  }

  void Put(const std::string& node_id, uint64_t seq, const std::string& key, uint64_t size) {
    ::umbp::HeartbeatRequest req;
    req.set_node_id(node_id);
    auto* cap = req.add_tier_capacities();
    cap->set_tier(::umbp::TIER_DRAM);
    cap->set_total_capacity_bytes(8 * kGiB);
    cap->set_available_capacity_bytes(6 * kGiB - size);
    auto* bundle = req.add_bundles();
    bundle->set_seq(seq);
    auto* ev = bundle->add_events();
    ev->set_kind(::umbp::KvEvent::ADD);
    ev->set_key(key);
    ev->set_tier(::umbp::TIER_DRAM);
    ev->set_size(size);
    ::umbp::HeartbeatResponse resp;
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->Heartbeat(&ctx, req, &resp).ok());
    ASSERT_EQ(resp.acked_seq(), seq);
  }

  uint16_t metrics_port_ = 0;
  std::unique_ptr<MasterServer> server_;
  std::thread thread_;
  std::atomic<bool> run_failed_{false};
  std::unique_ptr<::umbp::UMBPMaster::Stub> stub_;
};

TEST_F(RealMasterAdminTest, HttpRoutesMatchRegisteredPlacement) {
  Register("srv-0", "10.1.0.5:50070");
  Put("srv-0", 1, "block-0001", 65536);

  auto r = HttpRequest(metrics_port_, "GET", "/admin/v1/key?key=block-0001");
  EXPECT_EQ(r.status, 200) << r.body;
  EXPECT_EQ(r.content_type, "application/json");
  EXPECT_TRUE(Contains(
      r.body,
      R"({"node_id":"srv-0","peer_address":"10.1.0.5:50070","node_status":"ALIVE","tier":"DRAM","logical_tier":"","size_bytes":65536})"))
      << r.body;
  EXPECT_TRUE(Contains(r.body, R"("state":"RESIDENT")")) << r.body;

  r = HttpRequest(metrics_port_, "GET", "/admin/v1/node?node_id=srv-0");
  EXPECT_EQ(r.status, 200) << r.body;
  EXPECT_TRUE(Contains(r.body, R"("health":"HEALTHY")")) << r.body;
  // The heartbeat's capacity, not the registration's.
  EXPECT_TRUE(Contains(r.body, R"("available_bytes":6442385408)")) << r.body;
  EXPECT_TRUE(Contains(r.body, R"("last_applied_seq":1)")) << r.body;

  r = HttpRequest(metrics_port_, "GET", "/admin/v1/nodes");
  EXPECT_TRUE(Contains(r.body, R"("count":1)")) << r.body;

  EXPECT_EQ(HttpRequest(metrics_port_, "GET", "/admin/v1/key?key=absent").status, 404);
  EXPECT_EQ(HttpRequest(metrics_port_, "GET", "/admin/v1/node?node_id=absent").status, 404);
  r = HttpRequest(metrics_port_, "POST", "/admin/v1/key?key=block-0001");
  EXPECT_EQ(r.status, 405);
  EXPECT_TRUE(Contains(r.head, "\r\nAllow: GET")) << r.head;

  // Inspection leaves the key unleased; a real RouteGet leases it.
  for (int i = 0; i < 5; ++i) HttpRequest(metrics_port_, "GET", "/admin/v1/key?key=block-0001");
  r = HttpRequest(metrics_port_, "GET", "/admin/v1/key?key=block-0001");
  EXPECT_TRUE(Contains(r.body, R"("access_count":0)")) << r.body;
  ::umbp::RouteGetRequest get;
  get.set_key("block-0001");
  ::umbp::RouteGetResponse got;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->RouteGet(&ctx, get, &got).ok());
  ASSERT_TRUE(got.found());
  r = HttpRequest(metrics_port_, "GET", "/admin/v1/key?key=block-0001");
  EXPECT_TRUE(Contains(r.body, R"("state":"LEASED")")) << r.body;
  EXPECT_TRUE(Contains(r.body, R"("access_count":1)")) << r.body;

  // Prometheus scraping is unaffected.
  r = HttpRequest(metrics_port_, "GET", "/metrics");
  EXPECT_EQ(r.status, 200);
  EXPECT_TRUE(Contains(r.content_type, "text/plain")) << r.content_type;
}

// The node view's liveness figures are the master's own: the interval it tells
// nodes to heartbeat at, and the silence after which its reaper expires them.
TEST_F(RealMasterAdminTest, NodeLivenessFiguresAreTheMastersOwn) {
  const uint64_t told_interval_ms = Register("srv-0", "10.1.0.5:50070");
  const auto config = MasterServerConfig::FromEnvironment().registry_config;
  const int64_t ttl_ms = config.heartbeat_ttl.count() * 1000;
  ASSERT_EQ(told_interval_ms, static_cast<uint64_t>(ttl_ms / 4));
  const auto r = HttpRequest(metrics_port_, "GET", "/admin/v1/node?node_id=srv-0");
  EXPECT_TRUE(Contains(r.body, "\"interval_ms\":" + std::to_string(told_interval_ms) + ","))
      << r.body;
  EXPECT_TRUE(Contains(r.body, "\"expires_after_ms\":" +
                                   std::to_string(ttl_ms * config.max_missed_heartbeats) + ","))
      << r.body;
}

// A master as umbp_master starts it without UMBP_MASTER_ADMIN_API: the admin
// routes are off (the port also serves Prometheus, on every interface, with no
// authentication), and /metrics is unaffected.
class RealMasterAdminOffTest : public RealMasterAdminTest {
 protected:
  bool AdminApi() const override { return MasterServerConfig::FromEnvironment().admin_api; }
};

TEST_F(RealMasterAdminOffTest, AdminRoutesAreOffByDefault) {
  Register("srv-0", "10.1.0.5:50070");
  for (const char* target : {"/admin/v1", "/admin/v1/nodes", "/admin/v1/node?node_id=srv-0"}) {
    const auto r = HttpRequest(metrics_port_, "GET", target);
    EXPECT_EQ(r.status, 404) << target;
    EXPECT_FALSE(Contains(r.body, "srv-0")) << target << ": " << r.body;
  }
  EXPECT_EQ(HttpRequest(metrics_port_, "GET", "/metrics").status, 200);
}

// Request framing (split lines, 414, idle and reset clients) is covered by
// test_prometheus_metrics_server.cpp; end to end, a key longer than one read
// is still found.
TEST_F(RealMasterAdminTest, LongKeyIsFound) {
  Register("srv-0", "10.1.0.5:50070");
  const std::string key(5000, 'k');
  Put("srv-0", 1, key, 4096);
  auto r = HttpRequest(metrics_port_, "GET", "/admin/v1/key?key=" + key);
  EXPECT_EQ(r.status, 200) << r.body.substr(0, 200);
  EXPECT_TRUE(Contains(r.body, R"("found":true)")) << r.body.substr(0, 200);
}

}  // namespace
}  // namespace mori::umbp
