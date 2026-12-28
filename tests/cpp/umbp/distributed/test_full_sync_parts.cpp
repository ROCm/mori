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

// A full sync sent as several heartbeats: the master's side of the protocol,
// driven with hand-built requests.

#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "umbp.grpc.pb.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_server.h"

namespace mori::umbp {
namespace {

constexpr size_t kPage = 4096;
constexpr uint64_t kBaseline = 1000000;

bool WaitFor(const std::function<bool()>& done, std::chrono::milliseconds budget) {
  const auto deadline = std::chrono::steady_clock::now() + budget;
  while (std::chrono::steady_clock::now() < deadline) {
    if (done()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return done();
}

class FullSyncPartsTest : public ::testing::Test {
 protected:
  void TearDown() override {
    if (master_) master_->Shutdown();
    if (server_thread_.joinable()) server_thread_.join();
    master_.reset();
  }

  // With `expire_after_a_second` a node is stale one second after its last
  // heartbeat, and the reaper expires it at its next sweep.
  void StartMaster(bool supports_parts = true, bool expire_after_a_second = false,
                   std::chrono::seconds reaper_interval = std::chrono::seconds(1)) {
    MasterServerConfig cfg;
    cfg.listen_address = "0.0.0.0:0";
    cfg.registry_config.advertise_full_sync_parts = supports_parts_ = supports_parts;
    if (expire_after_a_second) {
      cfg.registry_config.heartbeat_ttl = std::chrono::seconds(1);
      cfg.registry_config.reaper_interval = reaper_interval;
      cfg.registry_config.max_missed_heartbeats = 1;
    }
    master_ = std::make_unique<MasterServer>(std::move(cfg));
    server_thread_ = std::thread([this] { master_->Run(); });
    ASSERT_TRUE(WaitFor([&] { return master_->GetBoundPort() != 0; }, std::chrono::seconds(5)));
    address_ = "localhost:" + std::to_string(master_->GetBoundPort());
    stub_ = ::umbp::UMBPMaster::NewStub(
        grpc::CreateChannel(address_, grpc::InsecureChannelCredentials()));
  }

  // Registers `node` by hand, for the tests that play the peer themselves.
  void Register(const std::string& node) {
    ::umbp::RegisterClientRequest req;
    req.set_node_id(node);
    req.set_node_address("127.0.0.1");
    ::umbp::RegisterClientResponse resp;
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->RegisterClient(&ctx, req, &resp).ok());
    ASSERT_EQ(resp.supports_full_sync_parts(), supports_parts_);
  }

  void Unregister(const std::string& node) {
    ::umbp::UnregisterClientRequest req;
    req.set_node_id(node);
    ::umbp::UnregisterClientResponse resp;
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->UnregisterClient(&ctx, req, &resp).ok());
  }

  // One full-sync heartbeat from `node`; epoch 0 is a sync in one message.
  ::umbp::HeartbeatResponse FullSync(const std::string& node, const std::vector<std::string>& keys,
                                     uint64_t epoch = 0, uint32_t part = 0, bool last = false) {
    ::umbp::HeartbeatRequest req;
    req.set_node_id(node);
    req.set_is_full_sync(true);
    req.set_delta_seq_baseline(kBaseline);
    req.set_full_sync_epoch(epoch);
    req.set_full_sync_part(part);
    req.set_full_sync_last_part(last);
    auto* bundle = req.add_bundles();
    bundle->set_seq(kBaseline);
    for (const auto& key : keys) {
      auto* event = bundle->add_events();
      event->set_kind(::umbp::KvEvent::ADD);
      event->set_key(key);
      event->set_tier(::umbp::TIER_DRAM);
      event->set_size(kPage);
    }
    ::umbp::HeartbeatResponse resp;
    grpc::ClientContext ctx;
    EXPECT_TRUE(stub_->Heartbeat(&ctx, req, &resp).ok());
    return resp;
  }

  // How many of `keys` the master has a location for, asked 1000 at a time to
  // stay under the message limit.
  int Known(const std::vector<std::string>& keys) {
    int known = 0;
    for (size_t begin = 0; begin < keys.size(); begin += 1000) {
      ::umbp::BatchLookupRequest req;
      for (size_t i = begin; i < std::min(keys.size(), begin + 1000); ++i) req.add_keys(keys[i]);
      ::umbp::BatchLookupResponse resp;
      grpc::ClientContext ctx;
      if (!stub_->BatchLookup(&ctx, req, &resp).ok()) return -1;
      known += static_cast<int>(std::count(resp.found().begin(), resp.found().end(), true));
    }
    return known;
  }

  std::unique_ptr<MasterServer> master_;
  std::thread server_thread_;
  bool supports_parts_ = true;
  std::string address_;
  std::unique_ptr<::umbp::UMBPMaster::Stub> stub_;
};

TEST_F(FullSyncPartsTest, LastPartReplacesTheNodesLocations) {
  StartMaster();
  Register("peer");
  FullSync("peer", {"old"});
  ASSERT_EQ(Known({"old"}), 1);

  auto first = FullSync("peer", {"a", "b"}, /*epoch=*/7, /*part=*/0);
  EXPECT_FALSE(first.request_full_sync());
  EXPECT_EQ(first.status(), ::umbp::CLIENT_STATUS_ALIVE);
  EXPECT_EQ(Known({"old"}), 1);
  EXPECT_EQ(Known({"a", "b"}), 0);

  auto last = FullSync("peer", {"c"}, 7, 1, /*last=*/true);
  EXPECT_FALSE(last.request_full_sync());
  EXPECT_EQ(last.acked_seq(), kBaseline);
  EXPECT_EQ(Known({"a", "b", "c"}), 3);
  EXPECT_EQ(Known({"old"}), 0);
}

// A part whose response was lost comes again, the last one included.  The
// master has emptied its buffer by then, so applying it again would leave the
// node with no locations.
TEST_F(FullSyncPartsTest, ResentPartIsAckedAndNotAppliedTwice) {
  StartMaster();
  Register("peer");

  FullSync("peer", {"a"}, 7, 0);
  EXPECT_FALSE(FullSync("peer", {"a"}, 7, 0).request_full_sync());
  FullSync("peer", {"b"}, 7, 1, true);
  ASSERT_EQ(Known({"a", "b"}), 2);

  auto resent = FullSync("peer", {"b"}, 7, 1, true);
  EXPECT_FALSE(resent.request_full_sync());
  EXPECT_EQ(resent.status(), ::umbp::CLIENT_STATUS_ALIVE);
  EXPECT_EQ(Known({"a", "b"}), 2);
}

TEST_F(FullSyncPartsTest, PartTheMasterCannotPlaceAsksForARestart) {
  StartMaster();
  Register("peer");
  FullSync("peer", {"old"});

  // No part 0 seen, as after a master restart.
  EXPECT_TRUE(FullSync("peer", {"b"}, 7, 1, true).request_full_sync());
  // A part missing in between.
  FullSync("peer", {"a"}, 8, 0);
  EXPECT_TRUE(FullSync("peer", {"c"}, 8, 2, true).request_full_sync());
  // A part of a sync that a newer one replaced.
  FullSync("peer", {"x"}, 9, 0);
  EXPECT_TRUE(FullSync("peer", {"b"}, 8, 1, true).request_full_sync());

  EXPECT_EQ(Known({"old"}), 1);
  EXPECT_EQ(Known({"a", "b", "c", "x"}), 0);

  // The restarted sync goes through.
  FullSync("peer", {"a"}, 10, 0);
  EXPECT_FALSE(FullSync("peer", {"b"}, 10, 1, true).request_full_sync());
  EXPECT_EQ(Known({"a", "b"}), 2);
  EXPECT_EQ(Known({"old"}), 0);
}

// What `advertise_full_sync_parts = false` stands for: a master from before
// parts, to which every full-sync heartbeat is a whole sync.
TEST_F(FullSyncPartsTest, MasterWithoutPartsTakesEachHeartbeatForAWholeSync) {
  StartMaster(/*supports_parts=*/false);
  Register("peer");
  FullSync("peer", {"a"}, 7, 0);
  EXPECT_EQ(Known({"a"}), 1);
  FullSync("peer", {"b"}, 7, 1, true);
  EXPECT_EQ(Known({"b"}), 1);
  EXPECT_EQ(Known({"a"}), 0);
}

// The master keeps the parts of an unfinished sync only while the node may
// still finish it.  In each case below part 0 arrives, the node goes another
// way, and part 1 of the same sync is then refused instead of completing it.
// The first three send part 1 before the node registers again, because the
// registration drops the parts by itself.

TEST_F(FullSyncPartsTest, PartsAreDroppedWhenTheNodeIsNotRegistered) {
  StartMaster();
  EXPECT_EQ(FullSync("peer", {"a"}, 7, 0).status(), ::umbp::CLIENT_STATUS_UNKNOWN);
  EXPECT_TRUE(FullSync("peer", {"b"}, 7, 1, true).request_full_sync());
  EXPECT_EQ(Known({"a", "b"}), 0);
}

TEST_F(FullSyncPartsTest, PartsAreDroppedWhenTheNodeUnregisters) {
  StartMaster();
  Register("peer");
  FullSync("peer", {"a"}, 7, 0);
  Unregister("peer");
  EXPECT_TRUE(FullSync("peer", {"b"}, 7, 1, true).request_full_sync());
  EXPECT_EQ(Known({"a", "b"}), 0);
}

TEST_F(FullSyncPartsTest, PartsAreDroppedWhenTheNodeExpires) {
  StartMaster(/*supports_parts=*/true, /*expire_after_a_second=*/true);
  Register("peer");
  FullSync("peer", {"old"});
  FullSync("peer", {"a"}, 7, 0);
  // Its locations go when the reaper expires it, and the reaper drops the
  // parts right after.
  ASSERT_TRUE(WaitFor([&] { return Known({"old"}) == 0; }, std::chrono::seconds(10)));
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_TRUE(FullSync("peer", {"b"}, 7, 1, true).request_full_sync());
  EXPECT_EQ(Known({"a", "b"}), 0);
}

// The reaper sweeps once an hour here, so the record of the first process is
// stale but still ALIVE when the restarted one registers, and the store takes
// the registration.  The restarted process numbers its syncs from the same
// epoch, and its part 0 must not be taken for a resend of the old one.
TEST_F(FullSyncPartsTest, PartsAreDroppedWhenAStaleNodeRegistersAgain) {
  StartMaster(/*supports_parts=*/true, /*expire_after_a_second=*/true,
              /*reaper_interval=*/std::chrono::seconds(3600));
  Register("peer");
  FullSync("peer", {"a"}, 7, 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  Register("peer");

  EXPECT_FALSE(FullSync("peer", {"x"}, 7, 0).request_full_sync());
  EXPECT_FALSE(FullSync("peer", {"y"}, 7, 1, true).request_full_sync());
  EXPECT_EQ(Known({"x", "y"}), 2);
  EXPECT_EQ(Known({"a"}), 0);
}

// A node that is still alive cannot register again, and the refused attempt
// leaves the sync it is sending untouched.
TEST_F(FullSyncPartsTest, PartsAreKeptWhenRegistrationIsRefused) {
  StartMaster();
  Register("peer");
  FullSync("peer", {"a"}, 7, 0);

  ::umbp::RegisterClientRequest req;
  req.set_node_id("peer");
  req.set_node_address("127.0.0.1");
  ::umbp::RegisterClientResponse resp;
  grpc::ClientContext ctx;
  EXPECT_EQ(stub_->RegisterClient(&ctx, req, &resp).error_code(), grpc::StatusCode::ALREADY_EXISTS);

  EXPECT_FALSE(FullSync("peer", {"b"}, 7, 1, true).request_full_sync());
  EXPECT_EQ(Known({"a", "b"}), 2);
}

TEST_F(FullSyncPartsTest, PartsAreDroppedWhenTheNodeSyncsInOneMessage) {
  StartMaster();
  Register("peer");
  FullSync("peer", {"a"}, 7, 0);
  FullSync("peer", {"newer"});
  EXPECT_TRUE(FullSync("peer", {"b"}, 7, 1, true).request_full_sync());
  EXPECT_EQ(Known({"newer"}), 1);
  EXPECT_EQ(Known({"a", "b"}), 0);
}

}  // namespace
}  // namespace mori::umbp
