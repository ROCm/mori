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

// Eviction modes end to end: a real master and a DRAM PoolClient over gRPC.
// The master's own rounds run every 5 s, so anything evicted well inside that
// window was evicted by the node itself.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/pool_client.h"

namespace mori::umbp {
namespace {

constexpr size_t kPage = 4096;
constexpr size_t kPages = 16;

std::string Key(int i) { return "pde-" + std::to_string(i); }

bool WaitFor(const std::function<bool()>& done, std::chrono::milliseconds budget) {
  const auto deadline = std::chrono::steady_clock::now() + budget;
  while (std::chrono::steady_clock::now() < deadline) {
    if (done()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return done();
}

class PeerDrivenEvictionTest : public ::testing::Test {
 protected:
  void TearDown() override {
    Stop();
    unsetenv("UMBP_LOOKUP_LEASE_MS");
  }

  // Lookup leases long enough to outlast a slow host's eviction rounds, so a
  // test that relies on one does not race its end.  Read by each node's pool
  // as it starts.
  static void LongLookupLeases() { setenv("UMBP_LOOKUP_LEASE_MS", "30000", 1); }

  void Stop() {
    if (caller_) caller_->Shutdown();
    caller_.reset();
    if (client_) client_->Shutdown();
    client_.reset();
    if (master_) master_->Shutdown();
    if (server_thread_.joinable()) server_thread_.join();
    master_.reset();
  }

  // A master (advertising peer-driven eviction or not, with eviction rounds
  // every `master_rounds`) and one 16-page DRAM node with 0.9 / 0.5
  // watermarks.
  PoolClient* Start(bool master_supports, PeerEvictionMode mode,
                    std::chrono::seconds master_rounds = std::chrono::seconds(5)) {
    MasterServerConfig master_cfg;
    master_cfg.listen_address = "0.0.0.0:0";
    master_cfg.registry_config.advertise_peer_driven_eviction = master_supports;
    master_cfg.eviction_config.check_interval = master_rounds;
    master_cfg.registry_config.advertise_lookup_lease = master_leases_;
    // Puts land on the writer, so a second node never takes the first's keys.
    master_cfg.put_strategy = std::make_unique<ConfigurableRoutePutStrategy>(
        ConfigurableRoutePutStrategy::SelectAlgo::kMostAvailable,
        ConfigurableRoutePutStrategy::NodeAffinity::kLocal);
    master_ = std::make_unique<MasterServer>(std::move(master_cfg));
    server_thread_ = std::thread([this] { master_->Run(); });
    if (!WaitFor([&] { return master_->GetBoundPort() != 0; }, std::chrono::seconds(5))) {
      return nullptr;
    }
    client_ = MakeNode("peer-driven", mode);
    return client_.get();
  }

  // A second node, in the default mode, that looks up the first one's keys.
  PoolClient* StartCaller() {
    caller_ = MakeNode("caller", PeerEvictionMode::kLocal);
    return caller_.get();
  }

  std::unique_ptr<PoolClient> MakeNode(const std::string& node_id, PeerEvictionMode mode) {
    PoolClientConfig cfg;
    cfg.master_config.node_id = node_id;
    cfg.master_config.node_address = "127.0.0.1";
    cfg.master_config.master_address = "localhost:" + std::to_string(master_->GetBoundPort());
    cfg.io_engine.host = "0.0.0.0";
    cfg.io_engine.port = 0;
    cfg.auto_peer_service_port = true;
    cfg.dram_page_size = kPage;
    cfg.medium = TierType::DRAM;
    cfg.dram.buffer_sizes = {kPages * kPage};
    cfg.cache_remote_fetches = false;
    cfg.local_evict_high_watermark = 0.9;
    cfg.local_evict_low_watermark = 0.5;
    cfg.eviction_mode = mode;
    auto node = std::make_unique<PoolClient>(std::move(cfg));
    if (!node->Init()) node.reset();
    return node;
  }

  void PutKeys(int first, int count) {
    const std::vector<char> value(kPage, 'x');
    for (int i = first; i < first + count; ++i) {
      ASSERT_TRUE(client_->Put(Key(i), value.data(), value.size())) << i;
    }
  }

  // Puts keys 0..count-1 and waits until the master knows every one.
  bool PutKeysTheMasterKnows(int count) {
    PutKeys(0, count);
    std::vector<std::string> keys;
    for (int i = 0; i < count; ++i) keys.push_back(Key(i));
    client_->Master().FlushHeartbeat();
    return WaitFor(
        [&] {
          std::vector<bool> found;
          return client_->Master().BatchLookup(keys, &found).ok() &&
                 std::all_of(found.begin(), found.end(), [](bool f) { return f; });
        },
        std::chrono::seconds(5));
  }

  // Whether the master comes to rank `used` the hottest of the `count` keys it
  // knows; it hears of uses served here only through the heartbeat.
  bool MasterRanksLast(std::vector<std::string> used, size_t count) {
    std::sort(used.begin(), used.end());
    return WaitFor(
        [&] {
          client_->Master().FlushHeartbeat();
          auto ranked =
              client_->Master().GetEvictionCandidates(TierType::DRAM, "", count * kPage, 0);
          if (!ranked.has_value() || ranked->size() != count) return false;
          std::vector<std::string> last;
          for (size_t i = count - used.size(); i < count; ++i) last.push_back((*ranked)[i].key);
          std::sort(last.begin(), last.end());
          return last == used;
        },
        std::chrono::seconds(5));
  }

  MediumBackend* Dram() { return client_->Backends().Get(TierType::DRAM); }

  std::unique_ptr<MasterServer> master_;
  std::thread server_thread_;
  std::unique_ptr<PoolClient> client_;
  std::unique_ptr<PoolClient> caller_;
  // False emulates a master that predates lookup leases.
  bool master_leases_ = true;
};

std::vector<std::string> Keys(int first, int count) {
  std::vector<std::string> keys;
  for (int i = first; i < first + count; ++i) keys.push_back(Key(i));
  return keys;
}

// A key only another node holds: a lookup leases it there (the master passes
// the lease on), so that node's own eviction skips it; a check does not.
TEST_F(PeerDrivenEvictionTest, ALookupLeasesAKeyHeldOnlyByAnotherNode) {
  LongLookupLeases();
  for (const bool lookup : {true, false}) {
    SCOPED_TRACE(lookup ? "BatchExists" : "BatchContains");
    auto* owner = Start(/*master_supports=*/true, PeerEvictionMode::kLocal);
    ASSERT_NE(owner, nullptr);
    auto* caller = StartCaller();
    ASSERT_NE(caller, nullptr);
    ASSERT_TRUE(PutKeysTheMasterKnows(14));  // just under the watermark

    const auto asked = Keys(0, 3);  // the oldest, the first to go
    const auto found = lookup ? caller->BatchExists(asked) : caller->BatchContains(asked);
    EXPECT_EQ(found, std::vector<bool>(asked.size(), true));
    if (lookup) {
      // The lease reaches the owner in the background, after the answer.
      ASSERT_TRUE(WaitFor([&] { return owner->KeysLeasedForPeers() >= asked.size(); },
                          std::chrono::seconds(10)))
          << "the owner never leased the keys another node looked up";
    } else {
      // Time for a wrong lease to arrive; there should be none.
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
      EXPECT_EQ(owner->KeysLeasedForPeers(), 0u);
    }

    PutKeys(14, 1);  // 15 of 16 pages: evicts down to 8, oldest first
    ASSERT_TRUE(
        WaitFor([&] { return Dram()->OwnedKeyCount() <= kPages / 2; }, std::chrono::seconds(8)));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    // Seven go: keys 3..9 past the leased ones, else keys 0..6.
    for (const auto& key : asked) EXPECT_EQ(Dram()->Contains(key), lookup) << key;
    EXPECT_EQ(Dram()->Contains(Key(7)), !lookup);
    Stop();
  }
}

// The master mode: the master picks the victims, and does not take the keys a
// lookup leased, whether another node looked them up (leased at the master
// at once) or the owner itself (leased there alone: the master picks them,
// is refused with the time left, leases them as long, and picks the next
// ones).  Every key but the newest is leased, so the newest is the one
// victim the master may take, within a few rounds (one a second here); were
// the master unaware of either lease it would evict the older keys, or stall
// on the owner's refusals and take nothing.
TEST_F(PeerDrivenEvictionTest, InTheMasterModeTheMasterSkipsWhatALookupLeased) {
  LongLookupLeases();
  auto* owner = Start(/*master_supports=*/true, PeerEvictionMode::kMaster,
                      /*master_rounds=*/std::chrono::seconds(1));
  ASSERT_NE(owner, nullptr);
  auto* caller = StartCaller();
  ASSERT_NE(caller, nullptr);
  ASSERT_TRUE(PutKeysTheMasterKnows(14));

  EXPECT_EQ(caller->BatchExists(Keys(0, 7)), std::vector<bool>(7, true));
  EXPECT_EQ(owner->BatchExists(Keys(7, 7)), std::vector<bool>(7, true));

  PutKeys(14, 1);  // 15 of 16 pages: over the master's 0.9
  owner->Master().FlushHeartbeat();
  ASSERT_TRUE(WaitFor([&] { return !Dram()->Contains(Key(14)); }, std::chrono::seconds(8)))
      << "the master did not take the one key no lookup leased";
  for (const auto& key : Keys(0, 14)) EXPECT_TRUE(Dram()->Contains(key)) << key;
}

// Under a master that predates lookup leases, a master-mode lookup leases
// nothing on its own node, as before them: that master would pick the keys
// leased here, be refused, and pick them again.  So the master takes the
// oldest keys as usual.
TEST_F(PeerDrivenEvictionTest, InTheMasterModeAnOlderMasterMeansNoLocalLease) {
  LongLookupLeases();  // so a lease taken by mistake outlasts the wait below
  master_leases_ = false;
  auto* owner = Start(/*master_supports=*/true, PeerEvictionMode::kMaster,
                      /*master_rounds=*/std::chrono::seconds(1));
  ASSERT_NE(owner, nullptr);
  ASSERT_FALSE(owner->Master().SupportsLookupLease());
  ASSERT_TRUE(PutKeysTheMasterKnows(14));

  EXPECT_EQ(owner->BatchExists(Keys(0, 14)), std::vector<bool>(14, true));

  PutKeys(14, 1);
  owner->Master().FlushHeartbeat();
  // Down to the master's low watermark of 0.7: 11 of 16 pages.  Leased here,
  // the oldest would be refused and nothing would go.
  ASSERT_TRUE(WaitFor([&] { return Dram()->OwnedKeyCount() <= 11; }, std::chrono::seconds(8)))
      << "a master-mode lookup leased keys a master without lookup leases picks";
  EXPECT_TRUE(Dram()->Contains(Key(14)));
}

TEST_F(PeerDrivenEvictionTest, MasterRankedNodeEvictsTheMastersVictims) {
  auto* node = Start(/*master_supports=*/true, PeerEvictionMode::kMasterRanked);
  ASSERT_NE(node, nullptr);
  ASSERT_TRUE(node->Master().PeerDrivenEviction());

  // Just under the watermark, and known to the master.
  ASSERT_TRUE(PutKeysTheMasterKnows(14));

  // Local reads, which the master sees only through the heartbeat, must move
  // these keys behind every other in its ranking.
  const std::vector<std::string> read = {Key(0), Key(1), Key(2)};
  std::vector<char> buf(kPage);
  for (const auto& key : read) ASSERT_TRUE(node->Get(key, buf.data(), buf.size())) << key;
  ASSERT_TRUE(MasterRanksLast(read, 14)) << "local reads did not reach the master's ranking";

  PutKeys(14, 1);  // 15 of 16 pages
  ASSERT_TRUE(
      WaitFor([&] { return Dram()->OwnedKeyCount() <= kPages / 2; }, std::chrono::seconds(3)))
      << "the node did not evict for itself";
  EXPECT_EQ(Dram()->OwnedKeyCount(), kPages / 2);
  EXPECT_EQ(node->LocalEvictionStats().master_keys, 7u) << "victims did not come from the master";
  for (const auto& key : read) EXPECT_TRUE(Dram()->Contains(key)) << key;
}

TEST_F(PeerDrivenEvictionTest, TouchedKeysReachTheMastersRanking) {
  // Used from the caller's own cache, so never read here: only the touch can
  // move them behind every other key in the master's ranking.
  const std::vector<std::string> touched = {Key(0), Key(1), Key(2)};
  for (const auto mode : {PeerEvictionMode::kMasterRanked, PeerEvictionMode::kMaster}) {
    SCOPED_TRACE(::testing::Message() << "mode=" << static_cast<int>(mode));
    auto* node = Start(/*master_supports=*/true, mode);
    ASSERT_NE(node, nullptr);
    ASSERT_TRUE(node->Master().ReportsLocalReads());
    ASSERT_TRUE(PutKeysTheMasterKnows(14));

    // master mode leaves DRAM to the master's rounds and keeps no order of its
    // own there, so nothing moves on the node.
    const bool self_evicting = mode == PeerEvictionMode::kMasterRanked;
    EXPECT_EQ(node->BatchTouch(touched), self_evicting ? touched.size() : 0u);
    ASSERT_TRUE(MasterRanksLast(touched, 14)) << "touched keys did not reach the master's ranking";

    if (self_evicting) {
      ASSERT_TRUE(node->Master().PeerDrivenEviction());
      PutKeys(14, 1);  // 15 of 16 pages
      ASSERT_TRUE(
          WaitFor([&] { return Dram()->OwnedKeyCount() <= kPages / 2; }, std::chrono::seconds(3)))
          << "the node did not evict for itself";
      EXPECT_EQ(Dram()->OwnedKeyCount(), kPages / 2);
      EXPECT_EQ(node->LocalEvictionStats().master_keys, 7u)
          << "victims did not come from the master";
      for (const auto& key : touched) EXPECT_TRUE(Dram()->Contains(key)) << key;
    }
    Stop();
  }
}

TEST_F(PeerDrivenEvictionTest, EvictsLocallyUnlessTheModeIsMaster) {
  struct Case {
    bool master_supports;
    PeerEvictionMode mode;
    bool self_evicts;
  };
  // The default; master_ranked against an older master (falls back to local
  // LRU); and master mode, which leaves DRAM to the master's rounds.
  const std::vector<Case> cases = {{true, PeerEvictionMode::kLocal, true},
                                   {false, PeerEvictionMode::kMasterRanked, true},
                                   {true, PeerEvictionMode::kMaster, false}};
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "master_supports=" << c.master_supports
                                      << " mode=" << static_cast<int>(c.mode));
    auto* node = Start(c.master_supports, c.mode);
    ASSERT_NE(node, nullptr);
    PutKeys(0, 15);  // 15 of 16 pages
    if (c.self_evicts) {
      EXPECT_TRUE(
          WaitFor([&] { return Dram()->OwnedKeyCount() <= kPages / 2; }, std::chrono::seconds(3)));
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(1500));
      EXPECT_EQ(Dram()->OwnedKeyCount(), 15u);
    }
    EXPECT_EQ(node->LocalEvictionStats().master_keys, 0u) << "asked the master";
    Stop();
  }
}

TEST_F(PeerDrivenEvictionTest, BatchRemoveKeepsTheCopiesAMasterIndexes) {
  // The master's index would still name dropped copies, so with a master the
  // node keeps them, whichever mode evicts its DRAM.
  for (const auto mode :
       {PeerEvictionMode::kLocal, PeerEvictionMode::kMasterRanked, PeerEvictionMode::kMaster}) {
    SCOPED_TRACE(::testing::Message() << "mode=" << static_cast<int>(mode));
    auto* node = Start(/*master_supports=*/true, mode);
    ASSERT_NE(node, nullptr);
    ASSERT_TRUE(PutKeysTheMasterKnows(2));
    EXPECT_EQ(node->BatchRemove({Key(0), Key(1)}), 0u);
    EXPECT_TRUE(Dram()->Contains(Key(0)));
    EXPECT_TRUE(Dram()->Contains(Key(1)));
    Stop();
  }
}

}  // namespace
}  // namespace mori::umbp
