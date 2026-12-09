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

// Residency event stream: the event log, its wire form, what the in-memory
// store publishes for every kind of change, that a snapshot plus replay
// converges on the store's state under concurrent writes, and WatchResidency
// on a real master (resume after a disconnect, lost place, restarted master,
// shutdown); and that umbp_residency_watch tells a whole snapshot from part of
// one.

#include <arpa/inet.h>
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "umbp.grpc.pb.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/in_memory_master_metadata_store.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/master/residency_events.h"
#include "umbp/distributed/master/residency_proto.h"
#include "umbp/distributed/master/residency_view.h"
#include "umbp/distributed/types.h"

namespace mori::umbp {
namespace {

using Clock = std::chrono::system_clock;
using namespace std::chrono_literals;
using Kind = ResidencyEvent::Kind;
using Reason = ResidencyEvent::Reason;

// ---------------------------------------------------------------------------
//  ResidencyEventLog
// ---------------------------------------------------------------------------

ResidencyEvent Ev(const std::string& key) {
  ResidencyEvent ev;
  ev.kind = Kind::PUT;
  ev.key = key;
  return ev;
}

TEST(ResidencyEventLogTest, NumbersKeepsAndTruncates) {
  ResidencyEventLog log(3);
  EXPECT_EQ(log.LastSeq(), 0u);
  EXPECT_EQ(log.FirstSeq(), 1u);
  for (const char* k : {"a", "b", "c", "d", "e"}) log.Append(Ev(k));
  EXPECT_EQ(log.LastSeq(), 5u);
  EXPECT_EQ(log.FirstSeq(), 3u);

  std::vector<ResidencyEventPtr> out;
  EXPECT_EQ(log.ReadAfter(1, 10, &out), ResidencyEventLog::ReadStatus::TRUNCATED);
  EXPECT_TRUE(out.empty());
  EXPECT_EQ(log.ReadAfter(2, 10, &out), ResidencyEventLog::ReadStatus::OK);
  ASSERT_EQ(out.size(), 3u);
  EXPECT_EQ(out[0]->seq, 3u);
  EXPECT_EQ(out[0]->key, "c");
  EXPECT_EQ(out[2]->key, "e");
  out.clear();
  EXPECT_EQ(log.ReadAfter(3, 1, &out), ResidencyEventLog::ReadStatus::OK);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0]->key, "d");
  out.clear();
  EXPECT_EQ(log.ReadAfter(5, 10, &out), ResidencyEventLog::ReadStatus::OK);
  EXPECT_TRUE(out.empty());
  EXPECT_EQ(log.ReadAfter(6, 10, &out), ResidencyEventLog::ReadStatus::AHEAD);

  // A read shares the log's events instead of copying them: the lock is held
  // only for the pointers, however many consumers read at once.
  std::vector<ResidencyEventPtr> again;
  out.clear();
  ASSERT_EQ(log.ReadAfter(2, 10, &out), ResidencyEventLog::ReadStatus::OK);
  ASSERT_EQ(log.ReadAfter(2, 10, &again), ResidencyEventLog::ReadStatus::OK);
  ASSERT_EQ(out.size(), again.size());
  for (size_t i = 0; i < out.size(); ++i) EXPECT_EQ(out[i].get(), again[i].get());
}

TEST(ResidencyEventLogTest, WaitWakesOnAppendAndClose) {
  ResidencyEventLog log(8);
  EXPECT_FALSE(log.WaitAfter(0, 20ms));
  std::thread writer([&] {
    std::this_thread::sleep_for(50ms);
    log.Append(Ev("k"));
  });
  EXPECT_TRUE(log.WaitAfter(0, 5s));
  writer.join();
  std::thread closer([&] {
    std::this_thread::sleep_for(50ms);
    log.Close();
  });
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_FALSE(log.WaitAfter(1, 5s));
  EXPECT_LT(std::chrono::steady_clock::now() - t0, 4s);
  closer.join();
  EXPECT_TRUE(log.Closed());
  EXPECT_NE(log.Epoch(), 0u);
}

// ---------------------------------------------------------------------------
//  Wire form
// ---------------------------------------------------------------------------

TEST(ResidencyProtoTest, EveryKindAndReasonMapsToTheSameNamedProtoValue) {
  for (Kind kind : {Kind::PUT, Kind::EVICT, Kind::NODE_UP, Kind::NODE_DOWN, Kind::SNAPSHOT_END}) {
    EXPECT_EQ(::umbp::ResidencyEvent::Kind_Name(ResidencyKindToProto(kind)),
              ResidencyEventKindName(kind));
  }
  EXPECT_EQ(ResidencyKindToProto(Kind::UNKNOWN), ::umbp::ResidencyEvent::KIND_UNSPECIFIED);
  for (Reason reason : {Reason::HEARTBEAT, Reason::FULL_SYNC, Reason::NODE_UNREGISTERED,
                        Reason::NODE_EXPIRED, Reason::SNAPSHOT, Reason::REGISTERED}) {
    EXPECT_EQ(::umbp::ResidencyEvent::Reason_Name(ResidencyReasonToProto(reason)),
              std::string("REASON_") + ResidencyEventReasonName(reason));
  }
  EXPECT_EQ(ResidencyReasonToProto(Reason::UNKNOWN), ::umbp::ResidencyEvent::REASON_UNSPECIFIED);
}

// ---------------------------------------------------------------------------
//  What the in-memory store publishes
// ---------------------------------------------------------------------------

KvEvent Add(const std::string& key, TierType tier, uint64_t size, const std::string& logical = "") {
  return KvEvent{KvEvent::Kind::ADD, key, tier, size, logical};
}
KvEvent Remove(const std::string& key, TierType tier, const std::string& logical = "") {
  return KvEvent{KvEvent::Kind::REMOVE, key, tier, 0, logical};
}

std::string Describe(const ResidencyEvent& ev) {
  std::string s = ResidencyEventKindName(ev.kind);
  if (ev.kind == Kind::PUT || ev.kind == Kind::EVICT) {
    s += " " + ev.key + " " + ev.node_id + " " + TierTypeName(ev.tier);
    if (!ev.logical_tier.empty()) s += "/" + ev.logical_tier;
    s += " " + std::to_string(ev.size);
  } else {
    s += " " + ev.node_id;
    if (!ev.peer_address.empty()) s += " " + ev.peer_address;
  }
  return s + " " + ResidencyEventReasonName(ev.reason);
}

// The store's locations and nodes as a snapshot reports them.
std::map<std::string, ResidencyView::Copies> StoreLocations(const IMasterMetadataStore& store) {
  ResidencyView view;
  store.ForEachLocation(
      [&](const std::string& key, const Location& loc) { view.Apply(SnapshotPut(key, loc, 0)); });
  return view.Locations();
}

std::map<std::string, std::string> StoreNodes(const IMasterMetadataStore& store) {
  std::map<std::string, std::string> nodes;
  for (const auto& r : store.ListAliveClients()) nodes[r.node_id] = r.peer_address;
  return nodes;
}

class StoreEventsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(store_.SetResidencyEventLog(&log_));
    now_ = Clock::now();
  }

  void Register(const std::string& node) {
    ClientRegistration reg;
    reg.node_id = node;
    reg.node_address = node + ":1";
    reg.peer_address = node + ":2";
    ASSERT_TRUE(store_.RegisterClient(reg, now_, 30s));
  }

  HeartbeatResult::Status Beat(const std::string& node, const std::vector<KvEvent>& events,
                               bool full_sync = false) {
    const uint64_t seq = full_sync ? 0 : ++seqs_[node];
    return store_.ApplyHeartbeat(node, seq, now_, {}, events, full_sync).status;
  }

  // Events published since the last call, described.
  std::vector<std::string> Take() {
    std::vector<ResidencyEventPtr> out;
    EXPECT_EQ(log_.ReadAfter(cursor_, 100000, &out), ResidencyEventLog::ReadStatus::OK);
    std::vector<std::string> described;
    for (const auto& ev : out) {
      EXPECT_EQ(ev->seq, cursor_ + 1) << "sequence numbers must be gapless";
      cursor_ = ev->seq;
      described.push_back(Describe(*ev));
    }
    return described;
  }

  ResidencyEventLog log_{100000};
  InMemoryMasterMetadataStore store_;
  Clock::time_point now_;
  std::map<std::string, uint64_t> seqs_;
  uint64_t cursor_ = 0;
};

using Strings = std::vector<std::string>;

TEST_F(StoreEventsTest, RegistrationIsNodeUp) {
  Register("n1");
  EXPECT_EQ(Take(), (Strings{"NODE_UP n1 n1:2 REGISTERED"}));
}

TEST_F(StoreEventsTest, PutAndEvictOnEveryTier) {
  Register("n1");
  Take();
  ASSERT_EQ(Beat("n1", {Add("k", TierType::HBM, 1), Add("k", TierType::DRAM, 2),
                        Add("k", TierType::SSD, 3)}),
            HeartbeatResult::APPLIED);
  EXPECT_EQ(Take(), (Strings{"PUT k n1 HBM 1 HEARTBEAT", "PUT k n1 DRAM 2 HEARTBEAT",
                             "PUT k n1 SSD 3 HEARTBEAT"}));
  ASSERT_EQ(Beat("n1", {Remove("k", TierType::HBM), Remove("k", TierType::DRAM),
                        Remove("k", TierType::SSD)}),
            HeartbeatResult::APPLIED);
  // EVICT carries the size the location had.
  EXPECT_EQ(Take(), (Strings{"EVICT k n1 HBM 1 HEARTBEAT", "EVICT k n1 DRAM 2 HEARTBEAT",
                             "EVICT k n1 SSD 3 HEARTBEAT"}));
}

TEST_F(StoreEventsTest, NoOpsPublishNothing) {
  Register("n1");
  Take();
  Beat("n1", {Add("k", TierType::DRAM, 8)});
  Take();
  // Re-sent ADD, REMOVE of something never there, REMOVE on the wrong tier.
  Beat("n1",
       {Add("k", TierType::DRAM, 8), Remove("ghost", TierType::DRAM), Remove("k", TierType::SSD)});
  EXPECT_TRUE(Take().empty());
  // A heartbeat the master rejects (seq gap) applies nothing and claims nothing.
  EXPECT_EQ(store_.ApplyHeartbeat("n1", 99, now_, {}, {Add("x", TierType::DRAM, 1)}, false).status,
            HeartbeatResult::SEQ_GAP);
  // From an unknown node: likewise.
  EXPECT_EQ(
      store_.ApplyHeartbeat("ghost", 1, now_, {}, {Add("x", TierType::DRAM, 1)}, false).status,
      HeartbeatResult::UNKNOWN);
  EXPECT_TRUE(Take().empty());
}

TEST_F(StoreEventsTest, CopiesOnOtherNodesAndLogicalTiersAreSeparateLocations) {
  Register("n1");
  Register("n2");
  Take();
  // Two independently evictable DRAM copies on n1 (two logical tiers) and one on n2.
  Beat("n1", {Add("k", TierType::DRAM, 4, "fast"), Add("k", TierType::DRAM, 4, "big")});
  Beat("n2", {Add("k", TierType::DRAM, 4)});
  EXPECT_EQ(Take(), (Strings{"PUT k n1 DRAM/fast 4 HEARTBEAT", "PUT k n1 DRAM/big 4 HEARTBEAT",
                             "PUT k n2 DRAM 4 HEARTBEAT"}));
  Beat("n1", {Remove("k", TierType::DRAM, "fast")});
  EXPECT_EQ(Take(), (Strings{"EVICT k n1 DRAM/fast 4 HEARTBEAT"}));
  // Both other copies are still resident, and the master agrees.
  EXPECT_EQ(store_.LookupBlock("k").size(), 2u);
}

TEST_F(StoreEventsTest, TierMoveInEitherOrderEndsOnTheNewTier) {
  Register("n1");
  Beat("n1", {Add("a", TierType::DRAM, 4), Add("b", TierType::DRAM, 4)});
  Take();
  // A demotion queued in commit order: new copy first.
  Beat("n1", {Add("a", TierType::SSD, 4), Remove("a", TierType::DRAM)});
  // The same move as one drain merges it (ordered by tier: DRAM before SSD).
  Beat("n1", {Remove("b", TierType::DRAM), Add("b", TierType::SSD, 4)});
  EXPECT_EQ(Take(), (Strings{"PUT a n1 SSD 4 HEARTBEAT", "EVICT a n1 DRAM 4 HEARTBEAT",
                             "EVICT b n1 DRAM 4 HEARTBEAT", "PUT b n1 SSD 4 HEARTBEAT"}));
}

TEST_F(StoreEventsTest, FullSyncPublishesOnlyTheDifference) {
  Register("n1");
  Beat("n1",
       {Add("a", TierType::DRAM, 4), Add("b", TierType::DRAM, 4), Add("c", TierType::DRAM, 4)});
  Take();
  ASSERT_EQ(
      Beat("n1",
           {Add("b", TierType::DRAM, 4), Add("c", TierType::DRAM, 9), Add("d", TierType::SSD, 4)},
           /*full_sync=*/true),
      HeartbeatResult::APPLIED);
  auto got = Take();
  std::sort(got.begin(), got.end());
  EXPECT_EQ(got, (Strings{"EVICT a n1 DRAM 4 FULL_SYNC", "PUT c n1 DRAM 9 FULL_SYNC",
                          "PUT d n1 SSD 4 FULL_SYNC"}));
}

TEST_F(StoreEventsTest, ExpiryAndUnregisterAnnounceTheNodeThenEvict) {
  Register("n1");
  Register("n2");
  Beat("n1", {Add("a", TierType::DRAM, 1), Add("b", TierType::SSD, 2)});
  Beat("n2", {Add("a", TierType::DRAM, 1)});
  Take();
  EXPECT_EQ(store_.ExpireStaleClients(now_ + 1s).size(), 2u);
  auto got = Take();
  ASSERT_EQ(got.size(), 5u);
  // Each node's NODE_DOWN precedes that node's EVICTs.
  std::map<std::string, size_t> down_at;
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i].rfind("NODE_DOWN", 0) == 0) down_at[got[i].substr(10, 2)] = i;
  }
  ASSERT_EQ(down_at.size(), 2u);
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i].rfind("EVICT", 0) != 0) continue;
    EXPECT_NE(got[i].find("NODE_EXPIRED"), std::string::npos) << got[i];
    const std::string node = got[i].substr(got[i].find(" n") + 1, 2);
    EXPECT_GT(i, down_at[node]) << got[i];
  }

  Register("n3");
  Beat("n3", {Add("z", TierType::HBM, 5)});
  Take();
  store_.UnregisterClient("n3");
  EXPECT_EQ(Take(),
            (Strings{"NODE_DOWN n3 n3:2 NODE_UNREGISTERED", "EVICT z n3 HBM 5 NODE_UNREGISTERED"}));
}

TEST_F(StoreEventsTest, FullSyncRevivingAnExpiredNodeAnnouncesIt) {
  Register("n1");
  Beat("n1", {Add("a", TierType::DRAM, 4)});
  ASSERT_EQ(store_.ExpireStaleClients(now_ + 1s).size(), 1u);
  // A delta from the expired node is refused; the full sync it answers with revives it.
  EXPECT_EQ(Beat("n1", {Add("b", TierType::DRAM, 4)}), HeartbeatResult::UNKNOWN);
  ASSERT_EQ(Beat("n1", {Add("a", TierType::DRAM, 4)}, /*full_sync=*/true),
            HeartbeatResult::APPLIED);
  EXPECT_EQ(Take(), (Strings{"NODE_UP n1 n1:2 REGISTERED", "PUT a n1 DRAM 4 HEARTBEAT",
                             "NODE_DOWN n1 n1:2 NODE_EXPIRED", "EVICT a n1 DRAM 4 NODE_EXPIRED",
                             "NODE_UP n1 n1:2 FULL_SYNC", "PUT a n1 DRAM 4 FULL_SYNC"}));

  // A consumer that followed every event agrees with a fresh snapshot.
  std::vector<ResidencyEventPtr> all;
  ASSERT_EQ(log_.ReadAfter(0, SIZE_MAX, &all), ResidencyEventLog::ReadStatus::OK);
  ResidencyView view;
  for (const auto& ev : all) view.Apply(ResidencyEventToProto(*ev, 0));
  EXPECT_EQ(view.Nodes(), StoreNodes(store_));
  EXPECT_EQ(view.Locations(), StoreLocations(store_));
}

TEST_F(StoreEventsTest, UnregisteringAnExpiredNodeIsNotASecondNodeDown) {
  Register("n1");
  Beat("n1", {Add("a", TierType::DRAM, 4)});
  ASSERT_EQ(store_.ExpireStaleClients(now_ + 1s).size(), 1u);
  Take();
  store_.UnregisterClient("n1");
  // Its NODE_DOWN and EVICTs were already published when it expired.
  EXPECT_EQ(Take(), Strings{});
}

TEST(StoreEventsOffTest, NothingWithoutALog) {
  InMemoryMasterMetadataStore store;
  ClientRegistration reg;
  reg.node_id = "n";
  ASSERT_TRUE(store.RegisterClient(reg, Clock::now(), 30s));
  EXPECT_EQ(
      store.ApplyHeartbeat("n", 1, Clock::now(), {}, {Add("k", TierType::DRAM, 1)}, false).status,
      HeartbeatResult::APPLIED);
  ResidencyEventLog log(16);
  ASSERT_TRUE(store.SetResidencyEventLog(&log));
  EXPECT_EQ(log.LastSeq(), 0u);  // nothing retroactive
  ASSERT_TRUE(store.SetResidencyEventLog(nullptr));
  store.UnregisterClient("n");
  EXPECT_EQ(log.LastSeq(), 0u);
}

// ---------------------------------------------------------------------------
//  Snapshot + replay converges on the store while it is being written
// ---------------------------------------------------------------------------

TEST(ResidencyConvergenceTest, SnapshotDuringWritesPlusReplayMatchesStore) {
  ResidencyEventLog log(1 << 22);
  InMemoryMasterMetadataStore store;
  ASSERT_TRUE(store.SetResidencyEventLog(&log));
  const auto now = Clock::now();
  const std::vector<std::string> nodes = {"n0", "n1", "n2", "n3"};
  for (const auto& n : nodes) {
    ClientRegistration reg;
    reg.node_id = n;
    reg.peer_address = n + ":2";
    ASSERT_TRUE(store.RegisterClient(reg, now, 1h));
  }

  std::atomic<bool> stop{false};
  std::vector<std::thread> writers;
  for (size_t w = 0; w < nodes.size(); ++w) {
    writers.emplace_back([&, w] {
      std::mt19937 rng(static_cast<uint32_t>(w + 1));
      uint64_t seq = 0;
      const TierType tiers[] = {TierType::HBM, TierType::DRAM, TierType::SSD};
      for (int i = 0; !stop && i < 200000; ++i) {
        std::vector<KvEvent> events;
        for (int j = 0; j < 8; ++j) {
          const std::string key = "k" + std::to_string(rng() % 200);
          const TierType tier = tiers[rng() % 3];
          if (rng() % 2) {
            events.push_back(Add(key, tier, 64 + rng() % 4));
          } else {
            events.push_back(Remove(key, tier));
          }
        }
        if (i % 500 == 499) {
          store.ApplyHeartbeat(nodes[w], 0, now, {}, events, /*full_sync=*/true);
          seq = 0;
        } else {
          store.ApplyHeartbeat(nodes[w], ++seq, now, {}, events, false);
        }
      }
    });
  }

  std::this_thread::sleep_for(50ms);
  // The consumer: seq first, then the state, then replay from that seq.
  ResidencyView view;
  const uint64_t start = log.LastSeq();
  // EXPECT, not ASSERT: the writers must still be stopped and joined below.
  EXPECT_EQ(WriteResidencySnapshot(store, log.Epoch(),
                                   [&](const ::umbp::ResidencyEvent& ev) {
                                     view.Apply(ev);
                                     return true;
                                   }),
            SnapshotResult::COMPLETE);
  std::this_thread::sleep_for(50ms);
  stop = true;
  for (auto& t : writers) t.join();

  std::vector<ResidencyEventPtr> replay;
  ASSERT_EQ(log.ReadAfter(start, SIZE_MAX, &replay), ResidencyEventLog::ReadStatus::OK);
  ASSERT_GT(replay.size(), 0u);
  for (const auto& ev : replay) view.Apply(ResidencyEventToProto(*ev, 0));
  const auto expected = StoreLocations(store);
  ASSERT_GT(expected.size(), 0u);
  EXPECT_TRUE(view.Locations() == expected)
      << "view has " << view.Locations().size() << " keys, store " << expected.size();
  EXPECT_EQ(view.Nodes(), StoreNodes(store));
}

// A backend that registers a log but cannot list its locations.
class NoEnumerationStore : public InMemoryMasterMetadataStore {
 public:
  bool ForEachLocation(
      const std::function<void(const std::string&, const Location&)>&) const override {
    return false;
  }
};

TEST(ResidencySnapshotTest, AStoreThatCannotEnumerateIsNotAnEmptySnapshot) {
  NoEnumerationStore store;
  ClientRegistration reg;
  reg.node_id = "n1";
  ASSERT_TRUE(store.RegisterClient(reg, Clock::now(), 30s));
  size_t written = 0;
  EXPECT_EQ(WriteResidencySnapshot(store, 1,
                                   [&](const ::umbp::ResidencyEvent&) {
                                     ++written;
                                     return true;
                                   }),
            SnapshotResult::UNSUPPORTED);
  EXPECT_EQ(written, 1u);  // the NODE_UP; what follows is an error, not SNAPSHOT_END
}

TEST(ResidencySnapshotTest, StopsWhenTheConsumerGoes) {
  InMemoryMasterMetadataStore store;
  ClientRegistration reg;
  reg.node_id = "n1";
  ASSERT_TRUE(store.RegisterClient(reg, Clock::now(), 30s));
  ASSERT_EQ(store
                .ApplyHeartbeat("n1", 1, Clock::now(), {},
                                {Add("a", TierType::DRAM, 1), Add("b", TierType::DRAM, 1)}, false)
                .status,
            HeartbeatResult::APPLIED);
  size_t written = 0;
  EXPECT_EQ(WriteResidencySnapshot(store, 1,
                                   [&](const ::umbp::ResidencyEvent&) { return ++written < 2; }),
            SnapshotResult::CONSUMER_GONE);
  EXPECT_EQ(written, 2u);  // nothing after the write that failed
}

// ---------------------------------------------------------------------------
//  umbp_residency_watch against a scripted master
// ---------------------------------------------------------------------------

// Sends one node and one location as a snapshot, then SNAPSHOT_END only if
// asked, and holds the stream open until the watcher goes.
class ScriptedResidencyMaster final : public ::umbp::UMBPMaster::Service {
 public:
  explicit ScriptedResidencyMaster(bool end_snapshot) : end_snapshot_(end_snapshot) {}

  grpc::Status WatchResidency(grpc::ServerContext* ctx, const ::umbp::WatchResidencyRequest*,
                              grpc::ServerWriter<::umbp::ResidencyEvent>* writer) override {
    ::umbp::ResidencyEvent ev;
    ev.set_epoch(7);
    ev.set_reason(::umbp::ResidencyEvent::REASON_SNAPSHOT);
    ev.set_kind(::umbp::ResidencyEvent::NODE_UP);
    ev.set_node_id("n1");
    ev.set_peer_address("n1:2");
    writer->Write(ev);
    ev.set_kind(::umbp::ResidencyEvent::PUT);
    ev.set_key("a");
    ev.set_tier(::umbp::TierType::TIER_DRAM);
    ev.set_size(4);
    writer->Write(ev);
    if (end_snapshot_) {
      ::umbp::ResidencyEvent end;
      end.set_epoch(7);
      end.set_seq(1);
      end.set_kind(::umbp::ResidencyEvent::SNAPSHOT_END);
      writer->Write(end);
    }
    while (!ctx->IsCancelled()) std::this_thread::sleep_for(10ms);
    return grpc::Status::CANCELLED;
  }

 private:
  const bool end_snapshot_;
};

struct WatchRun {
  int exit_code = -1;
  std::string view;  // the last line printed: the location set it holds
  std::chrono::steady_clock::duration took{};
};

// Runs UMBP_RESIDENCY_WATCH_BIN against `address` with --duration `seconds`.
WatchRun RunWatcherAt(const std::string& address, int seconds) {
  WatchRun run;
  const std::string cmd = std::string(std::getenv("UMBP_RESIDENCY_WATCH_BIN")) + " " + address +
                          " --duration " + std::to_string(seconds) + " --quiet";
  const auto start = std::chrono::steady_clock::now();
  FILE* out = ::popen(cmd.c_str(), "r");
  if (out != nullptr) {
    char line[4096];
    while (std::fgets(line, sizeof(line), out) != nullptr) run.view = line;
    const int status = ::pclose(out);
    if (WIFEXITED(status)) run.exit_code = WEXITSTATUS(status);
  }
  run.took = std::chrono::steady_clock::now() - start;
  return run;
}

// Runs UMBP_RESIDENCY_WATCH_BIN against `service` with --duration `seconds`.
WatchRun RunWatcherAgainst(grpc::Service* service, int seconds) {
  int port = 0;
  grpc::ServerBuilder builder;
  builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
  builder.RegisterService(service);
  std::unique_ptr<grpc::Server> server = builder.BuildAndStart();
  if (!server || port == 0) return WatchRun{};
  WatchRun run = RunWatcherAt("127.0.0.1:" + std::to_string(port), seconds);
  server->Shutdown(std::chrono::system_clock::now() + 1s);
  return run;
}

// Against a scripted master for one second.
WatchRun RunWatcher(bool end_snapshot) {
  ScriptedResidencyMaster service(end_snapshot);
  return RunWatcherAgainst(&service, 1);
}

TEST(ResidencyWatchToolTest, ReportsAFinishedSnapshotAsComplete) {
  if (std::getenv("UMBP_RESIDENCY_WATCH_BIN") == nullptr) {
    GTEST_SKIP() << "set UMBP_RESIDENCY_WATCH_BIN to umbp_residency_watch";
  }
  const WatchRun run = RunWatcher(/*end_snapshot=*/true);
  EXPECT_EQ(run.exit_code, 0);
  EXPECT_NE(run.view.find("\"complete\":true"), std::string::npos) << run.view;
  EXPECT_NE(run.view.find("\"a\":[[\"n1\",\"DRAM\""), std::string::npos) << run.view;
}

TEST(ResidencyWatchToolTest, AnUnfinishedSnapshotIsNotReportedAsTheState) {
  if (std::getenv("UMBP_RESIDENCY_WATCH_BIN") == nullptr) {
    GTEST_SKIP() << "set UMBP_RESIDENCY_WATCH_BIN to umbp_residency_watch";
  }
  // Stopped before SNAPSHOT_END: what it holds is part of the state, which a
  // caller must be able to tell from a whole one.
  const WatchRun run = RunWatcher(/*end_snapshot=*/false);
  EXPECT_EQ(run.exit_code, 3);
  EXPECT_NE(run.view.find("\"complete\":false"), std::string::npos) << run.view;
}

// Nothing ever came back (no master there, or it never answered): exit 4, not
// 3, which says a snapshot was under way.
TEST(ResidencyWatchToolTest, NeverHearingFromTheMasterIsItsOwnExit) {
  if (std::getenv("UMBP_RESIDENCY_WATCH_BIN") == nullptr) {
    GTEST_SKIP() << "set UMBP_RESIDENCY_WATCH_BIN to umbp_residency_watch";
  }
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t len = sizeof(addr);
  ASSERT_EQ(::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len), 0);
  ::close(fd);  // a port nothing listens on
  const WatchRun run = RunWatcherAt("127.0.0.1:" + std::to_string(ntohs(addr.sin_port)), 2);
  EXPECT_EQ(run.exit_code, 4);
}

TEST(ResidencyWatchToolTest, AMasterWithoutTheStreamIsARefusal) {
  if (std::getenv("UMBP_RESIDENCY_WATCH_BIN") == nullptr) {
    GTEST_SKIP() << "set UMBP_RESIDENCY_WATCH_BIN to umbp_residency_watch";
  }
  // A master built before WatchResidency answers UNIMPLEMENTED, which no retry
  // changes: the watcher must exit 1 at once, not reconnect until --duration.
  ::umbp::UMBPMaster::Service older_master;
  const WatchRun run = RunWatcherAgainst(&older_master, 10);
  EXPECT_EQ(run.exit_code, 1);
  EXPECT_LT(run.took, 5s) << std::chrono::duration_cast<std::chrono::milliseconds>(run.took).count()
                          << " ms";
}

// ---------------------------------------------------------------------------
//  WatchResidency on a real master
// ---------------------------------------------------------------------------

// RAII for an env var, so a failing assertion cannot leak it into the next test.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    const char* prev = std::getenv(name);
    had_prev_ = prev != nullptr;
    if (had_prev_) prev_ = prev;
    ::setenv(name, value, 1);
  }
  ~ScopedEnv() {
    if (had_prev_) {
      ::setenv(name_, prev_.c_str(), 1);
    } else {
      ::unsetenv(name_);
    }
  }

 private:
  const char* name_;
  bool had_prev_ = false;
  std::string prev_;
};

bool WaitFor(const std::function<bool()>& pred, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (pred()) return true;
    std::this_thread::sleep_for(10ms);
  }
  return pred();
}

class WatchResidencyTest : public ::testing::Test {
 protected:
  // `max_watchers` 0 keeps the default. The reaper (which also ends stuck
  // streams) runs every second.
  void Start(size_t buffer, size_t max_watchers = 0) {
    MasterServerConfig cfg = MasterServerConfig::FromEnvironment();
    cfg.listen_address = "127.0.0.1:0";
    cfg.residency_event_buffer = buffer;
    if (max_watchers > 0) cfg.residency_max_watchers = max_watchers;
    cfg.registry_config.reaper_interval = std::chrono::seconds(1);
    server_ = std::make_unique<MasterServer>(std::move(cfg));
    thread_ = std::thread([this] { server_->Run(); });
    ASSERT_TRUE(WaitFor([this] { return server_->GetBoundPort() != 0; }, 5s));
    stub_ = ::umbp::UMBPMaster::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(server_->GetBoundPort()),
                            grpc::InsecureChannelCredentials()));
  }

  void TearDown() override {
    if (server_) server_->Shutdown();
    if (thread_.joinable()) thread_.join();
  }

  void Register(const std::string& node) {
    ::umbp::RegisterClientRequest req;
    req.set_node_id(node);
    req.set_node_address(node + ":1");
    req.set_peer_address(node + ":2");
    ::umbp::RegisterClientResponse resp;
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->RegisterClient(&ctx, req, &resp).ok());
  }

  void Beat(const std::string& node, const std::vector<KvEvent>& events) {
    ::umbp::HeartbeatRequest req;
    req.set_node_id(node);
    auto* bundle = req.add_bundles();
    bundle->set_seq(++seqs_[node]);
    for (const auto& e : events) {
      auto* pe = bundle->add_events();
      pe->set_kind(e.kind == KvEvent::Kind::ADD ? ::umbp::KvEvent::ADD : ::umbp::KvEvent::REMOVE);
      pe->set_key(e.key);
      pe->set_tier(static_cast<::umbp::TierType>(e.tier));
      pe->set_size(e.size);
    }
    ::umbp::HeartbeatResponse resp;
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->Heartbeat(&ctx, req, &resp).ok());
    ASSERT_EQ(resp.acked_seq(), seqs_[node]);
  }

  // Reads until `n` events arrived or the deadline passes; returns them and
  // leaves the call open in *reader / *ctx for more.
  std::vector<::umbp::ResidencyEvent> Read(grpc::ClientReader<::umbp::ResidencyEvent>* reader,
                                           size_t n) {
    std::vector<::umbp::ResidencyEvent> out;
    ::umbp::ResidencyEvent ev;
    while (out.size() < n && reader->Read(&ev)) out.push_back(ev);
    return out;
  }

  static std::string Line(const ::umbp::ResidencyEvent& ev) {
    std::string s = ::umbp::ResidencyEvent::Kind_Name(ev.kind());
    if (!ev.key().empty()) s += " " + ev.key();
    if (!ev.node_id().empty()) s += " " + ev.node_id();
    if (ev.kind() == ::umbp::ResidencyEvent::PUT || ev.kind() == ::umbp::ResidencyEvent::EVICT) {
      s += " " + std::string(::umbp::TierType_Name(ev.tier()));
    }
    return s + " " + ::umbp::ResidencyEvent::Reason_Name(ev.reason());
  }

  std::unique_ptr<MasterServer> server_;
  std::thread thread_;
  std::unique_ptr<::umbp::UMBPMaster::Stub> stub_;
  std::map<std::string, uint64_t> seqs_;
};

using Lines = std::vector<std::string>;

TEST_F(WatchResidencyTest, OffByDefault) {
  Start(0);
  grpc::ClientContext ctx;
  ctx.set_deadline(Clock::now() + 30s);  // a regression fails, not hangs
  auto reader = stub_->WatchResidency(&ctx, ::umbp::WatchResidencyRequest{});
  ::umbp::ResidencyEvent ev;
  EXPECT_FALSE(reader->Read(&ev));
  const auto status = reader->Finish();
  EXPECT_EQ(status.error_code(), grpc::StatusCode::FAILED_PRECONDITION);
  EXPECT_NE(status.error_message().find("UMBP_RESIDENCY_EVENT_BUFFER"), std::string::npos);
}

TEST_F(WatchResidencyTest, SnapshotThenLiveThenResumeAfterDisconnect) {
  Start(1024);
  Register("n1");
  Beat("n1", {Add("old", TierType::DRAM, 4)});

  ::umbp::WatchResidencyRequest req;
  req.set_snapshot(true);
  auto ctx = std::make_unique<grpc::ClientContext>();
  ctx->set_deadline(Clock::now() + 30s);  // a regression fails, not hangs
  auto reader = stub_->WatchResidency(ctx.get(), req);
  auto got = Read(reader.get(), 3);
  ASSERT_EQ(got.size(), 3u);
  std::vector<std::string> lines;
  for (const auto& ev : got) lines.push_back(Line(ev));
  EXPECT_EQ(lines, (Lines{"NODE_UP n1 REASON_SNAPSHOT", "PUT old n1 TIER_DRAM REASON_SNAPSHOT",
                          "SNAPSHOT_END REASON_SNAPSHOT"}));
  const uint64_t epoch = got.back().epoch();
  EXPECT_EQ(got.back().seq(), server_->GetResidencyEventLog()->LastSeq());

  // Live: a put on every tier, and an evict.
  Beat("n1",
       {Add("h", TierType::HBM, 1), Add("s", TierType::SSD, 3), Remove("old", TierType::DRAM)});
  got = Read(reader.get(), 3);
  ASSERT_EQ(got.size(), 3u);
  lines.clear();
  for (const auto& ev : got) {
    lines.push_back(Line(ev));
    if (ev.kind() == ::umbp::ResidencyEvent::EVICT) EXPECT_EQ(ev.size(), 4u);
  }
  // One heartbeat's events for different keys come in shard order.
  std::sort(lines.begin(), lines.end());
  EXPECT_EQ(lines,
            (Lines{"EVICT old n1 TIER_DRAM REASON_HEARTBEAT", "PUT h n1 TIER_HBM REASON_HEARTBEAT",
                   "PUT s n1 TIER_SSD REASON_HEARTBEAT"}));
  EXPECT_EQ(got[1].seq(), got[0].seq() + 1);
  const uint64_t seen = got.back().seq();

  // Disconnect, miss two changes, resume after the last seq seen.
  ctx->TryCancel();
  reader->Finish();
  Beat("n1", {Add("missed", TierType::DRAM, 7)});
  Register("n2");
  req.Clear();
  req.set_after_seq(seen);
  req.set_epoch(epoch);
  grpc::ClientContext ctx2;
  ctx2.set_deadline(Clock::now() + 30s);  // a regression fails, not hangs
  auto reader2 = stub_->WatchResidency(&ctx2, req);
  got = Read(reader2.get(), 2);
  ASSERT_EQ(got.size(), 2u);
  EXPECT_EQ(got[0].seq(), seen + 1);
  EXPECT_EQ(Line(got[0]), "PUT missed n1 TIER_DRAM REASON_HEARTBEAT");
  EXPECT_EQ(Line(got[1]), "NODE_UP n2 REASON_REGISTERED");
  EXPECT_EQ(got[1].peer_address(), "n2:2");
  ctx2.TryCancel();
  reader2->Finish();
}

TEST_F(WatchResidencyTest, LostPlaceAndOtherEpochAreOutOfRange) {
  Start(4);
  Register("n1");
  for (int i = 0; i < 10; ++i) Beat("n1", {Add("k" + std::to_string(i), TierType::DRAM, 1)});
  const uint64_t epoch = server_->GetResidencyEventLog()->Epoch();

  for (auto [after, ep] : {std::pair<uint64_t, uint64_t>{2, epoch}, {0, epoch}, {9, epoch ^ 1}}) {
    ::umbp::WatchResidencyRequest req;
    req.set_after_seq(after);
    req.set_epoch(ep);
    grpc::ClientContext ctx;
    ctx.set_deadline(Clock::now() + 5s);
    auto reader = stub_->WatchResidency(&ctx, req);
    ::umbp::ResidencyEvent ev;
    EXPECT_FALSE(reader->Read(&ev)) << after;
    const auto status = reader->Finish();
    EXPECT_EQ(status.error_code(), grpc::StatusCode::OUT_OF_RANGE) << after;
    EXPECT_NE(status.error_message().find("resubscribe with snapshot"), std::string::npos);
  }

  // A seq this log never reached, under its own epoch, is the consumer's
  // mistake, not a lost place: a snapshot would not help.
  {
    ::umbp::WatchResidencyRequest req;
    req.set_after_seq(500);
    req.set_epoch(epoch);
    grpc::ClientContext ctx;
    ctx.set_deadline(Clock::now() + 5s);
    auto reader = stub_->WatchResidency(&ctx, req);
    ::umbp::ResidencyEvent ev;
    EXPECT_FALSE(reader->Read(&ev));
    const auto status = reader->Finish();
    EXPECT_EQ(status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.error_message().find("past the end of this log"), std::string::npos)
        << status.error_message();
  }

  // The remedy: a snapshot holds everything the buffer no longer does.
  ::umbp::WatchResidencyRequest req;
  req.set_snapshot(true);
  grpc::ClientContext ctx;
  ctx.set_deadline(Clock::now() + 30s);  // a regression fails, not hangs
  auto reader = stub_->WatchResidency(&ctx, req);
  ResidencyView view;
  ::umbp::ResidencyEvent ev;
  while (reader->Read(&ev)) {
    if (ev.kind() == ::umbp::ResidencyEvent::SNAPSHOT_END) break;
    view.Apply(ev);
  }
  EXPECT_EQ(view.Locations().size(), 10u);
  EXPECT_EQ(view.Nodes().at("n1"), "n1:2");
  ctx.TryCancel();
  reader->Finish();
}

TEST_F(WatchResidencyTest, ShutdownEndsOpenStreams) {
  Start(64);
  grpc::ClientContext ctx;
  ctx.set_deadline(Clock::now() + 30s);  // a regression fails, not hangs
  auto reader = stub_->WatchResidency(&ctx, ::umbp::WatchResidencyRequest{});
  std::atomic<bool> ended{false};
  std::thread consumer([&] {
    ::umbp::ResidencyEvent ev;
    while (reader->Read(&ev)) {
    }
    reader->Finish();
    ended = true;
  });
  std::this_thread::sleep_for(200ms);
  const auto t0 = std::chrono::steady_clock::now();
  server_->Shutdown();
  thread_.join();
  EXPECT_TRUE(WaitFor([&] { return ended.load(); }, 5s));
  EXPECT_LT(std::chrono::steady_clock::now() - t0, 5s);
  consumer.join();
  server_.reset();
}

TEST_F(WatchResidencyTest, ResumeAfterAnEmptySnapshotReplaysFromTheStart) {
  Start(1024);
  // A snapshot of an empty master ends with SNAPSHOT_END seq 0.
  ::umbp::WatchResidencyRequest req;
  req.set_snapshot(true);
  uint64_t epoch = 0;
  {
    grpc::ClientContext ctx;
    ctx.set_deadline(Clock::now() + 5s);
    auto reader = stub_->WatchResidency(&ctx, req);
    auto got = Read(reader.get(), 1);
    ASSERT_EQ(got.size(), 1u);
    ASSERT_EQ(got[0].kind(), ::umbp::ResidencyEvent::SNAPSHOT_END);
    ASSERT_EQ(got[0].seq(), 0u);
    epoch = got[0].epoch();
    ctx.TryCancel();
    reader->Finish();
  }
  // Disconnected; the master changes; the consumer resumes after seq 0.
  Register("n1");
  Beat("n1", {Add("k", TierType::DRAM, 4)});
  req.Clear();
  req.set_after_seq(0);
  req.set_epoch(epoch);
  grpc::ClientContext ctx;
  ctx.set_deadline(Clock::now() + 3s);
  auto reader = stub_->WatchResidency(&ctx, req);
  auto got = Read(reader.get(), 2);
  ASSERT_EQ(got.size(), 2u) << "events since the snapshot were skipped";
  EXPECT_EQ(Line(got[0]), "NODE_UP n1 REASON_REGISTERED");
  EXPECT_EQ(Line(got[1]), "PUT k n1 TIER_DRAM REASON_HEARTBEAT");
  ctx.TryCancel();
  reader->Finish();

  // Seq 0 of another log is a restart, not "from now on".
  req.set_epoch(epoch ^ 1);
  grpc::ClientContext ctx2;
  ctx2.set_deadline(Clock::now() + 3s);
  auto reader2 = stub_->WatchResidency(&ctx2, req);
  ::umbp::ResidencyEvent ev;
  EXPECT_FALSE(reader2->Read(&ev));
  EXPECT_EQ(reader2->Finish().error_code(), grpc::StatusCode::OUT_OF_RANGE);
}

TEST_F(WatchResidencyTest, ResumeWithoutAnEpochIsRejected) {
  Start(64);
  Register("n1");
  ::umbp::WatchResidencyRequest req;
  req.set_after_seq(1);
  grpc::ClientContext ctx;
  ctx.set_deadline(Clock::now() + 3s);
  auto reader = stub_->WatchResidency(&ctx, req);
  ::umbp::ResidencyEvent ev;
  EXPECT_FALSE(reader->Read(&ev));
  // Without an epoch a restarted master that already passed seq 1 looks the same.
  EXPECT_EQ(reader->Finish().error_code(), grpc::StatusCode::INVALID_ARGUMENT);
}

TEST_F(WatchResidencyTest, OpenStreamsAreNotCappedByMaxPollers) {
  // MAX_POLLERS caps idle polling threads; a stream holds a handler thread of
  // its own, so more streams than pollers all stay live.
  {
    ScopedEnv min_pollers("UMBP_MASTER_MIN_POLLERS", "2");
    ScopedEnv max_pollers("UMBP_MASTER_MAX_POLLERS", "2");
    Start(64);
  }
  constexpr int kStreams = 6;
  std::vector<std::unique_ptr<grpc::ClientContext>> ctxs;
  std::vector<std::unique_ptr<grpc::ClientReader<::umbp::ResidencyEvent>>> readers;
  for (int i = 0; i < kStreams; ++i) {
    ::umbp::WatchResidencyRequest req;
    req.set_after_seq(0);
    req.set_epoch(server_->GetResidencyEventLog()->Epoch());
    ctxs.push_back(std::make_unique<grpc::ClientContext>());
    ctxs.back()->set_deadline(Clock::now() + 10s);
    readers.push_back(stub_->WatchResidency(ctxs.back().get(), req));
  }
  Register("n1");
  for (int i = 0; i < kStreams; ++i) {
    auto got = Read(readers[i].get(), 1);
    ASSERT_EQ(got.size(), 1u) << "stream " << i;
    EXPECT_EQ(Line(got[0]), "NODE_UP n1 REASON_REGISTERED");
  }
  for (int i = 0; i < kStreams; ++i) {
    ctxs[i]->TryCancel();
    readers[i]->Finish();
  }
}

// Opens a live stream (resuming after the newest event) with a deadline.
static std::unique_ptr<grpc::ClientReader<::umbp::ResidencyEvent>> OpenLive(
    ::umbp::UMBPMaster::Stub* stub, const ResidencyEventLog* log, grpc::ClientContext* ctx,
    std::chrono::milliseconds deadline) {
  ::umbp::WatchResidencyRequest req;
  req.set_after_seq(log->LastSeq());
  req.set_epoch(log->Epoch());
  ctx->set_deadline(Clock::now() + deadline);
  return stub->WatchResidency(ctx, req);
}

// Each stream holds a handler thread, so their number is capped: one more is
// refused at once, and a slot frees when a stream ends.
TEST_F(WatchResidencyTest, StreamsBeyondTheCapAreRefused) {
  Start(64, /*max_watchers=*/2);
  const ResidencyEventLog* log = server_->GetResidencyEventLog();
  grpc::ClientContext c1, c2;
  auto r1 = OpenLive(stub_.get(), log, &c1, 30s);
  auto r2 = OpenLive(stub_.get(), log, &c2, 30s);
  Register("n1");  // both admitted streams see it
  ASSERT_EQ(Read(r1.get(), 1).size(), 1u);
  ASSERT_EQ(Read(r2.get(), 1).size(), 1u);

  grpc::ClientContext c3;
  auto r3 = OpenLive(stub_.get(), log, &c3, 10s);
  ::umbp::ResidencyEvent ev;
  EXPECT_FALSE(r3->Read(&ev));
  const auto refused = r3->Finish();
  EXPECT_EQ(refused.error_code(), grpc::StatusCode::RESOURCE_EXHAUSTED) << refused.error_message();
  EXPECT_NE(refused.error_message().find("UMBP_RESIDENCY_MAX_WATCHERS"), std::string::npos);

  c1.TryCancel();
  r1->Finish();
  bool admitted = false;
  for (int i = 0; i < 50 && !admitted; ++i) {
    grpc::ClientContext c4;
    auto r4 = OpenLive(stub_.get(), log, &c4, 300ms);
    admitted = !r4->Read(&ev) && r4->Finish().error_code() == grpc::StatusCode::DEADLINE_EXCEEDED;
    // An idle stream notices its cancellation at its next 500 ms poll.
    if (!admitted) std::this_thread::sleep_for(100ms);
  }
  EXPECT_TRUE(admitted) << "the ended stream's slot never came back";
  c2.TryCancel();
  r2->Finish();
}

// A consumer that stops reading blocks its stream in Write once gRPC's flow
// control fills, holding the handler thread and its slot for good. Once the
// stream has fallen out of the log and writes nothing more, the master ends
// it, and the slot comes back.
TEST_F(WatchResidencyTest, StuckStreamIsEndedAndItsSlotFreed) {
  constexpr size_t kKept = 6000;
  Start(kKept, /*max_watchers=*/1);
  const ResidencyEventLog* log = server_->GetResidencyEventLog();
  grpc::ClientContext stuck_ctx;
  auto stuck = OpenLive(stub_.get(), log, &stuck_ctx, 120s);  // never read
  Register("n1");
  const std::string pad(4096, 'k');
  int next = 0;
  const auto put = [&](int count) {
    for (int done = 0; done < count; done += 200) {
      std::vector<KvEvent> events;
      for (int i = 0; i < 200; ++i)
        events.push_back(Add(pad + std::to_string(next++), TierType::DRAM, 1));
      Beat("n1", events);
    }
  };
  // ~16 MiB the log still holds, far past what flow control lets through
  // unread: the stream blocks in Write, not behind the log, so it cannot end
  // itself with OUT_OF_RANGE. Then the log moves past where it stopped.
  put(4000);
  std::this_thread::sleep_for(2s);
  put(8000);
  ASSERT_GT(log->FirstSeq(), 4001u);

  bool admitted = false;
  const auto give_up = Clock::now() + 20s;
  while (!admitted && Clock::now() < give_up) {
    grpc::ClientContext probe_ctx;
    auto probe = OpenLive(stub_.get(), log, &probe_ctx, 300ms);
    ::umbp::ResidencyEvent ev;
    admitted =
        !probe->Read(&ev) && probe->Finish().error_code() == grpc::StatusCode::DEADLINE_EXCEEDED;
    if (!admitted) std::this_thread::sleep_for(200ms);
  }
  EXPECT_TRUE(admitted) << "the stuck stream still holds the only slot";
  stuck_ctx.TryCancel();
  stuck->Finish();
}

TEST_F(WatchResidencyTest, BufferOverrunDuringASnapshotSaysSo) {
  // A buffer smaller than the changes made while a snapshot streams loses the
  // consumer's place every time it retries; the error must say why.
  Start(4);
  Register("n1");
  // A snapshot (~20 MiB) far past what gRPC's flow control lets through while
  // we do not read, so it is still streaming when the late changes land.
  constexpr int kKeys = 10000;
  const std::string pad(2048, 'k');
  for (int b = 0; b < kKeys / 1000; ++b) {
    std::vector<KvEvent> events;
    for (int i = 0; i < 1000; ++i) {
      events.push_back(Add(pad + std::to_string(b * 1000 + i), TierType::DRAM, 1));
    }
    Beat("n1", events);
  }
  ::umbp::WatchResidencyRequest req;
  req.set_snapshot(true);
  grpc::ClientContext ctx;
  ctx.set_deadline(Clock::now() + 30s);
  auto reader = stub_->WatchResidency(&ctx, req);
  ::umbp::ResidencyEvent ev;
  ASSERT_TRUE(reader->Read(&ev));  // the snapshot is under way and we are not reading
  std::this_thread::sleep_for(200ms);
  for (int i = 0; i < 10; ++i) Beat("n1", {Add("late" + std::to_string(i), TierType::SSD, 1)});
  size_t snapshot = 1;
  bool ended = false;
  while (reader->Read(&ev)) {
    if (ev.kind() == ::umbp::ResidencyEvent::SNAPSHOT_END) ended = true;
    if (!ended) ++snapshot;
  }
  EXPECT_TRUE(ended);
  // NODE_UP + one PUT per key, plus late keys that landed in shards not yet copied.
  EXPECT_GE(snapshot, kKeys + 1u);
  const auto status = reader->Finish();
  EXPECT_EQ(status.error_code(), grpc::StatusCode::OUT_OF_RANGE);
  EXPECT_NE(status.error_message().find("UMBP_RESIDENCY_EVENT_BUFFER"), std::string::npos)
      << status.error_message();
}

}  // namespace
}  // namespace mori::umbp
