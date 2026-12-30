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

// Commit and abort carry only a slot ID. Its backend tag must distinguish overlapping slot numbers
// across media.

#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <msgpack.hpp>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/peer/backend/mock_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/peer/direct_ranges.h"
#include "umbp/distributed/peer/peer_service.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/transfer/plan_builder.h"
#include "umbp_peer.grpc.pb.h"

namespace mori::umbp {
namespace {

// Resolve follows backend registration order regardless of medium speed.
constexpr TierType kFirstByTier = TierType::HBM;
constexpr TierType kSecondByTier = TierType::DRAM;

class PeerServiceDispatchTest : public ::testing::Test {
 protected:
  // What SetUp registers for each tier; a fixture can swap in a mock subclass.
  virtual std::unique_ptr<MockBackend> MakeMedium(TierType tier) {
    return std::make_unique<MockBackend>(tier);
  }

  void SetUp() override {
    registry_.Register(MakeMedium(kFirstByTier));
    registry_.Register(MakeMedium(kSecondByTier));
    pool_ = std::make_unique<PeerPool>(&registry_, MakeSingleBackendPolicy());

    // OS-assigned ports are not reachable through PeerServiceServer::Start
    // (it does not report the bound port back), so probe a random high range
    // rather than hardcoding one port that another process may already hold.
    std::mt19937 rng{std::random_device{}()};
    std::uniform_int_distribution<int> pick(20000, 60000);
    for (int attempt = 0; attempt < 50 && !started_; ++attempt) {
      const uint16_t port = static_cast<uint16_t>(pick(rng));
      server_ = std::make_unique<PeerServiceServer>(*pool_);
      if (server_->Start(port)) {
        started_ = true;
        auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                           grpc::InsecureChannelCredentials());
        stub_ = ::umbp::UMBPPeer::NewStub(channel);
      } else {
        server_.reset();
      }
    }
    ASSERT_TRUE(started_) << "could not bind a peer service port";
  }

  void TearDown() override {
    stub_.reset();
    if (server_) server_->Stop();
    server_.reset();
  }

  MediumBackend* Backend(TierType tier) { return registry_.Get(tier); }

  // The registry hands out MediumBackend; PublishBuffers is test scaffolding
  // that only the mock has.  Safe because SetUp registers nothing else.
  MockBackend* Mock(TierType tier) { return static_cast<MockBackend*>(registry_.Get(tier)); }

  static ::umbp::TierType Proto(TierType t) { return static_cast<::umbp::TierType>(t); }

  // Allocate one slot and return the opaque, backend-tagged slot_id.
  ::umbp::AllocateSlotResponse Allocate(const std::string& key, uint64_t size, TierType tier) {
    ::umbp::AllocateSlotRequest req;
    req.set_key(key);
    req.set_size(size);
    req.set_tier(Proto(tier));
    ::umbp::AllocateSlotResponse resp;
    grpc::ClientContext ctx;
    EXPECT_TRUE(stub_->AllocateSlot(&ctx, req, &resp).ok());
    return resp;
  }

  bool Commit(uint64_t slot_id, const std::string& key) {
    ::umbp::CommitSlotRequest req;
    req.set_slot_id(slot_id);
    req.set_key(key);
    ::umbp::CommitSlotResponse resp;
    grpc::ClientContext ctx;
    EXPECT_TRUE(stub_->CommitSlot(&ctx, req, &resp).ok());
    return resp.success();
  }

  // Put `key` straight into one backend, bypassing the RPC surface, so a test
  // can set up peer-side state without asserting on the path it is testing.
  void SeedKey(TierType tier, const std::string& key, uint64_t size) {
    auto* backend = Backend(tier);
    ASSERT_NE(backend, nullptr);
    auto allocated = backend->BatchAllocate({{key, size}});
    ASSERT_EQ(allocated[0].outcome, AllocateOutcome::kSuccessAllocated);
    ASSERT_TRUE(backend->BatchCommit({{allocated[0].slot_id, key}})[0].success);
  }

  BackendRegistry registry_;
  std::unique_ptr<PeerPool> pool_;
  std::unique_ptr<PeerServiceServer> server_;
  std::unique_ptr<::umbp::UMBPPeer::Stub> stub_;
  bool started_ = false;
};

// ---- Allocate ---------------------------------------------------------------

TEST_F(PeerServiceDispatchTest, AllocateRoutesToTheBackendForItsTier) {
  auto resp = Allocate("k", 128, kFirstByTier);
  ASSERT_EQ(resp.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
  ASSERT_TRUE(Commit(resp.slot_id(), "k"));

  EXPECT_EQ(Backend(kFirstByTier)->OwnedKeyCount(), 1u);
  EXPECT_EQ(Backend(kSecondByTier)->OwnedKeyCount(), 0u);
}

// A second writer of a key whose slot is still pending must hear that the key
// is in flight, not a plain FAILED: a local put counts it as stored, and a
// remote writer has to be able to do the same.
TEST_F(PeerServiceDispatchTest, AllocateOfAKeyAnotherWriterHoldsReportsInFlight) {
  auto held = Allocate("held", 16, kFirstByTier);
  ASSERT_EQ(held.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);

  EXPECT_EQ(Allocate("held", 16, kFirstByTier).outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_IN_FLIGHT);

  ASSERT_TRUE(Commit(held.slot_id(), "held"));
  EXPECT_EQ(Allocate("held", 16, kFirstByTier).outcome(),
            ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALREADY_EXISTS);
}

TEST_F(PeerServiceDispatchTest, BatchAllocateReportsInFlightPerEntry) {
  auto held = Allocate("held", 16, kFirstByTier);
  ASSERT_EQ(held.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);

  ::umbp::BatchAllocateSlotsRequest req;
  for (const char* key : {"held", "fresh"}) {
    auto* entry = req.add_entries();
    entry->set_key(key);
    entry->set_size(16);
    entry->set_tier(Proto(kFirstByTier));
  }
  ::umbp::BatchAllocateSlotsResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->BatchAllocateSlots(&ctx, req, &resp).ok());
  ASSERT_EQ(resp.entries_size(), 2);
  EXPECT_EQ(resp.entries(0).outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_IN_FLIGHT);
  EXPECT_EQ(resp.entries(1).outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
}

TEST_F(PeerServiceDispatchTest, AllocatePassesTheWritersNumaHintToTheBackend) {
  ::umbp::AllocateSlotRequest one;
  one.set_key("one");
  one.set_size(64);
  one.set_tier(Proto(kSecondByTier));
  one.set_preferred_numa_node(1);
  ::umbp::AllocateSlotResponse one_resp;
  grpc::ClientContext one_ctx;
  ASSERT_TRUE(stub_->AllocateSlot(&one_ctx, one, &one_resp).ok());

  ::umbp::BatchAllocateSlotsRequest batch;
  for (const char* key : {"hinted", "unhinted"}) {
    auto* e = batch.add_entries();
    e->set_key(key);
    e->set_size(64);
    e->set_tier(Proto(kSecondByTier));
  }
  batch.mutable_entries(0)->set_preferred_numa_node(0);
  ::umbp::BatchAllocateSlotsResponse batch_resp;
  grpc::ClientContext batch_ctx;
  ASSERT_TRUE(stub_->BatchAllocateSlots(&batch_ctx, batch, &batch_resp).ok());

  // Absent on the wire is "no preference", not node 0.
  EXPECT_EQ(Mock(kSecondByTier)->AllocateNumaHints(), (std::vector<int>{1, 0, -1}));
}

// A put the master routed here names its class in the allocate request: this
// node's rule for the pool and tag applies, and the object joins that class.
TEST_F(PeerServiceDispatchTest, AllocateCarriesTheWritersClassToThisNodesRules) {
  ASSERT_TRUE(pool_->Rules().SetTableJson("state", R"({"rules": {"7": {"admit": false}}})"));

  ::umbp::AllocateSlotRequest one;
  one.set_key("declined");
  one.set_size(16);
  one.set_tier(Proto(kFirstByTier));
  one.set_rule_pool("state");
  one.set_rule_tag(7);
  ::umbp::AllocateSlotResponse one_resp;
  grpc::ClientContext one_ctx;
  ASSERT_TRUE(stub_->AllocateSlot(&one_ctx, one, &one_resp).ok());
  EXPECT_EQ(one_resp.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);

  ::umbp::BatchAllocateSlotsRequest batch;
  for (const char* key : {"kept", "also-declined", "plain"}) {
    auto* entry = batch.add_entries();
    entry->set_key(key);
    entry->set_size(16);
    entry->set_tier(Proto(kFirstByTier));
  }
  batch.mutable_entries(0)->set_rule_pool("state");
  batch.mutable_entries(0)->set_rule_tag(1);
  batch.mutable_entries(1)->set_rule_pool("state");
  batch.mutable_entries(1)->set_rule_tag(7);
  ::umbp::BatchAllocateSlotsResponse batch_resp;
  grpc::ClientContext batch_ctx;
  ASSERT_TRUE(stub_->BatchAllocateSlots(&batch_ctx, batch, &batch_resp).ok());
  ASSERT_EQ(batch_resp.entries_size(), 3);
  EXPECT_EQ(batch_resp.entries(0).outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
  EXPECT_EQ(batch_resp.entries(1).outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);
  EXPECT_EQ(batch_resp.entries(2).outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
  ASSERT_TRUE(Commit(batch_resp.entries(0).slot_id(), "kept"));
  ASSERT_TRUE(Commit(batch_resp.entries(2).slot_id(), "plain"));

  EXPECT_FALSE(Backend(kFirstByTier)->Contains("declined"));
  EXPECT_FALSE(Backend(kFirstByTier)->Contains("also-declined"));
  const std::string state = pool_->Rules().StateJson();
  EXPECT_NE(state.find("\"declined\":2"), std::string::npos) << state;
  // "kept" is the one stored object with a class; "plain" has none.
  EXPECT_EQ(pool_->Rules().Retag("state", {"kept", "plain"}, {2}), 1u) << state;
}

TEST_F(PeerServiceDispatchTest, AllocateForATierWithNoBackendFailsCleanly) {
  // SSD is a valid wire tier with no backend registered here — a normal
  // deployment shape, so it must be a FAILED outcome and not fall through to
  // whichever backend happens to exist.
  auto resp = Allocate("k", 128, TierType::SSD);
  EXPECT_EQ(resp.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);
  EXPECT_EQ(Backend(kFirstByTier)->OwnedKeyCount(), 0u);
  EXPECT_EQ(Backend(kSecondByTier)->OwnedKeyCount(), 0u);
}

// ---- The slot_id carries the backend id -------------------------------------

TEST_F(PeerServiceDispatchTest, ConcurrentSlotsOnTwoBackendsStayDistinct) {
  // Each backend numbers its own slots from 1, so without the backend tag these
  // two allocations would come back with the SAME opaque id and Commit could
  // not tell them apart.
  auto first = Allocate("a", 8, kFirstByTier);
  auto second = Allocate("b", 8, kSecondByTier);
  ASSERT_EQ(first.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
  ASSERT_EQ(second.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
  EXPECT_NE(first.slot_id(), second.slot_id());

  EXPECT_TRUE(Commit(first.slot_id(), "a"));
  EXPECT_TRUE(Commit(second.slot_id(), "b"));
  EXPECT_EQ(Backend(kFirstByTier)->OwnedKeyCount(), 1u);
  EXPECT_EQ(Backend(kSecondByTier)->OwnedKeyCount(), 1u);
}

TEST_F(PeerServiceDispatchTest, CommitOfAnUnknownSlotFails) {
  // Slot 0 decodes to tier UNKNOWN, which has no backend: "slot unknown".
  EXPECT_FALSE(Commit(0, "nope"));
}

// Indices start at zero on each backend, so descriptors must distinguish buffers by both backend
// ID and buffer index.

TEST_F(PeerServiceDispatchTest, GetPeerInfoPublishesEveryBackendsBuffers) {
  // Distinct first descriptor byte per backend so we can tell whose is whose.
  constexpr uint8_t kFirstTag = 0xA1;
  constexpr uint8_t kSecondTag = 0xB2;
  Mock(kFirstByTier)->PublishBuffers(1, kFirstTag);
  Mock(kSecondByTier)->PublishBuffers(1, kSecondTag);

  ::umbp::GetPeerInfoRequest req;
  ::umbp::GetPeerInfoResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->GetPeerInfo(&ctx, req, &resp).ok());

  // Readers can omit cached descriptors, so confusing the two buffers can silently return the
  // wrong bytes.
  ASSERT_EQ(resp.buffer_descs_size(), 2);

  std::map<uint8_t, uint32_t> backend_id_by_tag;
  for (const auto& d : resp.buffer_descs()) {
    ASSERT_FALSE(d.desc().empty());
    // Every backend numbers from 0, so the indices collide by design; only the
    // backend_id separates them.
    EXPECT_EQ(d.buffer_index(), 0u);
    backend_id_by_tag[static_cast<uint8_t>(d.desc()[0])] = d.backend_id();
  }
  ASSERT_EQ(backend_id_by_tag.count(kFirstTag), 1u) << "first medium was not advertised";
  ASSERT_EQ(backend_id_by_tag.count(kSecondTag), 1u) << "second medium was not advertised";
  EXPECT_NE(backend_id_by_tag[kFirstTag], backend_id_by_tag[kSecondTag])
      << "two media sharing a backend_id collapses back into one address space";

  // Uniform across backends, so one field still describes the whole peer.
  EXPECT_EQ(resp.page_size(), Backend(kFirstByTier)->PageSize());
}

TEST_F(PeerServiceDispatchTest, BatchResolveAnswersKeysHeldByDifferentMedia) {
  Mock(kFirstByTier)->PublishBuffers(1, 0xA1);
  Mock(kSecondByTier)->PublishBuffers(1, 0xB2);
  SeedKey(kFirstByTier, "in-first", 8);
  SeedKey(kSecondByTier, "in-second", 8);

  ::umbp::BatchResolveKeysRequest req;
  req.add_keys("in-first");
  req.add_keys("in-second");
  ::umbp::BatchResolveKeysResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->BatchResolveKeys(&ctx, req, &resp).ok());

  // One response used to be served entirely by the FIRST medium with any hit,
  // so "in-second" came back found=false purely because another key in the same
  // batch hit earlier — a silent hit-rate loss on every mixed-media node.
  ASSERT_EQ(resp.found_size(), 2);
  ASSERT_EQ(resp.backend_id_size(), 2);
  EXPECT_TRUE(resp.found(0)) << "key held by the first medium";
  EXPECT_TRUE(resp.found(1)) << "key held by the second medium was reported missing";

  // Each key names the medium that served it, so its backend-local pages can be
  // resolved against the right buffers.
  EXPECT_NE(resp.backend_id(0), resp.backend_id(1));
  EXPECT_EQ(resp.tier(0), Proto(kFirstByTier));
  EXPECT_EQ(resp.tier(1), Proto(kSecondByTier));
}

// A remote reader resolves keys and reads its ranges itself.  It says what the ranges of
// each key add up to, and the key's class counts that; a reader that says nothing, or 0
// for a key, is counted the object.
TEST_F(PeerServiceDispatchTest, BatchResolveCountsTheRangesARemoteReaderNamesForTheKeysClass) {
  Mock(kFirstByTier)->PublishBuffers(1, 0xA1);
  for (const char* key : {"ranged", "whole"}) {
    ::umbp::AllocateSlotRequest put;
    put.set_key(key);
    put.set_size(16);
    put.set_tier(Proto(kFirstByTier));
    put.set_rule_pool("state");
    put.set_rule_tag(1);
    ::umbp::AllocateSlotResponse slot;
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->AllocateSlot(&ctx, put, &slot).ok());
    ASSERT_EQ(slot.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
    ASSERT_TRUE(Commit(slot.slot_id(), key));
  }
  const auto read_bytes = [&] {
    const std::string state = pool_->Rules().StateJson();
    const std::string field = "\"read_bytes\":";
    const size_t at = state.find(field);
    return at == std::string::npos ? -1.0 : std::stod(state.substr(at + field.size()));
  };
  const auto resolve = [&](const ::umbp::BatchResolveKeysRequest& req) {
    ::umbp::BatchResolveKeysResponse resp;
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->BatchResolveKeys(&ctx, req, &resp).ok());
    ASSERT_EQ(resp.found_size(), req.keys_size());
    for (int i = 0; i < resp.found_size(); ++i) ASSERT_TRUE(resp.found(i)) << req.keys(i);
  };

  ::umbp::BatchResolveKeysRequest ranges;  // 6 of the 16 bytes of one key, all of the other
  ranges.add_keys("ranged");
  ranges.add_keys("whole");
  ranges.add_ranged_bytes(6);
  ranges.add_ranged_bytes(0);
  ASSERT_NO_FATAL_FAILURE(resolve(ranges));
  EXPECT_EQ(read_bytes(), 6 + 16);

  ::umbp::BatchResolveKeysRequest silent;  // a reader that says nothing of its ranges
  silent.add_keys("ranged");
  ASSERT_NO_FATAL_FAILURE(resolve(silent));
  EXPECT_EQ(read_bytes(), 6 + 16 + 16);
}

TEST_F(PeerServiceDispatchTest, AllocateNamesTheBackendItsPagesBelongTo) {
  Mock(kFirstByTier)->PublishBuffers(1, 0xA1);
  Mock(kSecondByTier)->PublishBuffers(1, 0xB2);

  auto first = Allocate("a", 8, kFirstByTier);
  auto second = Allocate("b", 8, kSecondByTier);
  ASSERT_EQ(first.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
  ASSERT_EQ(second.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);

  // Same reason Commit needs the backend tagged into slot_id: the writer has to
  // know which buffers its pages index into before it can RDMA into them.
  EXPECT_NE(first.backend_id(), second.backend_id());
  for (const auto& d : first.descs()) EXPECT_EQ(d.backend_id(), first.backend_id());
  for (const auto& d : second.descs()) EXPECT_EQ(d.backend_id(), second.backend_id());
}

TEST_F(PeerServiceDispatchTest, AbortOfAnUnknownSlotIsIdempotentlyTrue) {
  ::umbp::AbortSlotRequest req;
  req.set_slot_id(0);
  ::umbp::AbortSlotResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->AbortSlot(&ctx, req, &resp).ok());
  EXPECT_TRUE(resp.success());
}

TEST_F(PeerServiceDispatchTest, AbortReachesTheBackendThatOwnsTheSlot) {
  auto allocated = Allocate("a", 8, kFirstByTier);
  ASSERT_EQ(allocated.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);

  ::umbp::AbortSlotRequest req;
  req.set_slot_id(allocated.slot_id());
  ::umbp::AbortSlotResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->AbortSlot(&ctx, req, &resp).ok());
  EXPECT_TRUE(resp.success());

  // The slot is gone, so the commit that would have followed now fails.
  EXPECT_FALSE(Commit(allocated.slot_id(), "a"));
  EXPECT_EQ(Backend(kFirstByTier)->OwnedKeyCount(), 0u);
}

// ---- Mixed-tier batches -----------------------------------------------------

TEST_F(PeerServiceDispatchTest, BatchAllocateGroupsByTierButAnswersInRequestOrder) {
  ::umbp::BatchAllocateSlotsRequest req;
  const std::vector<std::pair<std::string, TierType>> wanted = {
      {"e0", kFirstByTier},
      {"e1", TierType::SSD},  // no backend -> FAILED, but keeps its slot in the answer
      {"e2", kSecondByTier},
      {"e3", kFirstByTier},
  };
  for (const auto& [key, tier] : wanted) {
    auto* entry = req.add_entries();
    entry->set_key(key);
    entry->set_size(16);
    entry->set_tier(Proto(tier));
  }

  ::umbp::BatchAllocateSlotsResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->BatchAllocateSlots(&ctx, req, &resp).ok());
  ASSERT_EQ(resp.entries_size(), 4);
  EXPECT_EQ(resp.entries(0).outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
  EXPECT_EQ(resp.entries(1).outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);
  EXPECT_EQ(resp.entries(2).outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
  EXPECT_EQ(resp.entries(3).outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);

  // Commit them back through the batch RPC — also mixed-tier, also positional.
  ::umbp::BatchCommitSlotsRequest commit_req;
  for (int i : {0, 2, 3}) {
    auto* entry = commit_req.add_entries();
    entry->set_slot_id(resp.entries(i).slot_id());
    entry->set_key(wanted[i].first);
  }
  ::umbp::BatchCommitSlotsResponse commit_resp;
  grpc::ClientContext commit_ctx;
  ASSERT_TRUE(stub_->BatchCommitSlots(&commit_ctx, commit_req, &commit_resp).ok());
  ASSERT_EQ(commit_resp.success_size(), 3);
  for (int i = 0; i < 3; ++i) EXPECT_TRUE(commit_resp.success(i)) << "entry " << i;

  // e0 and e3 landed on the first backend, e2 on the second.
  EXPECT_EQ(Backend(kFirstByTier)->OwnedKeyCount(), 2u);
  EXPECT_EQ(Backend(kSecondByTier)->OwnedKeyCount(), 1u);
}

TEST_F(PeerServiceDispatchTest, BatchCommitOfAnUnroutableSlotReportsFalseInPlace) {
  auto allocated = Allocate("a", 8, kSecondByTier);
  ::umbp::BatchCommitSlotsRequest req;
  auto* bad = req.add_entries();
  bad->set_slot_id(0);  // backend 0, local slot 0: unknown
  bad->set_key("bad");
  auto* good = req.add_entries();
  good->set_slot_id(allocated.slot_id());
  good->set_key("a");

  ::umbp::BatchCommitSlotsResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->BatchCommitSlots(&ctx, req, &resp).ok());
  ASSERT_EQ(resp.success_size(), 2);
  EXPECT_FALSE(resp.success(0));
  EXPECT_TRUE(resp.success(1));
}

// ---- Resolve / Evict carry no tier ------------------------------------------

TEST_F(PeerServiceDispatchTest, ResolveTakesTheFirstHitInMediaOrder) {
  // Same key mirrored across both media with different sizes, so the response
  // says which one served it.
  SeedKey(kFirstByTier, "mirrored", 111);
  SeedKey(kSecondByTier, "mirrored", 222);

  ::umbp::ResolveKeyRequest req;
  req.set_key("mirrored");
  ::umbp::ResolveKeyResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->ResolveKey(&ctx, req, &resp).ok());
  ASSERT_TRUE(resp.found());
  EXPECT_EQ(resp.size(), 111u);
}

TEST_F(PeerServiceDispatchTest, ResolveFindsAKeyHeldOnlyByALowerRankedMedium) {
  SeedKey(kSecondByTier, "only-second", 77);

  ::umbp::ResolveKeyRequest req;
  req.set_key("only-second");
  ::umbp::ResolveKeyResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->ResolveKey(&ctx, req, &resp).ok());
  ASSERT_TRUE(resp.found());
  EXPECT_EQ(resp.size(), 77u);
}

TEST_F(PeerServiceDispatchTest, ResolveMissIsNotAnError) {
  ::umbp::ResolveKeyRequest req;
  req.set_key("absent");
  ::umbp::ResolveKeyResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->ResolveKey(&ctx, req, &resp).ok());
  EXPECT_FALSE(resp.found());
}

TEST_F(PeerServiceDispatchTest, BatchResolveReportsTheServingTier) {
  SeedKey(kSecondByTier, "b-only", 55);

  ::umbp::BatchResolveKeysRequest req;
  req.add_keys("absent");
  req.add_keys("b-only");
  ::umbp::BatchResolveKeysResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->BatchResolveKeys(&ctx, req, &resp).ok());
  ASSERT_EQ(resp.found_size(), 2);
  ASSERT_EQ(resp.resolve_status_size(), 2);
  EXPECT_FALSE(resp.found(0));
  EXPECT_TRUE(resp.found(1));
  EXPECT_EQ(resp.resolve_status(0), ::umbp::RESOLVE_STATUS_MISSING);
  EXPECT_EQ(resp.resolve_status(1), ::umbp::RESOLVE_STATUS_FOUND);
  ASSERT_EQ(resp.tier_size(), 2);
  EXPECT_EQ(resp.tier(1), Proto(kSecondByTier));
  EXPECT_EQ(resp.size(1), 55u);
}

TEST_F(PeerServiceDispatchTest, EvictWithATierFreesOnlyThatMedium) {
  // A mirrored key charged to the second medium loses only that copy.
  SeedKey(kFirstByTier, "mirrored", 111);
  SeedKey(kSecondByTier, "mirrored", 222);

  ::umbp::EvictKeyRequest req;
  req.add_keys("mirrored");
  req.add_tiers(Proto(kSecondByTier));
  ::umbp::EvictKeyResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->EvictKey(&ctx, req, &resp).ok());
  ASSERT_EQ(resp.evicted_size(), 1);
  EXPECT_EQ(resp.evicted(0).key(), "mirrored");
  EXPECT_EQ(resp.evicted(0).bytes_freed(), 222u);
  EXPECT_TRUE(Backend(kFirstByTier)->Contains("mirrored"));
  EXPECT_FALSE(Backend(kSecondByTier)->Contains("mirrored"));
}

TEST_F(PeerServiceDispatchTest, EvictWithoutUsableTiersFreesTheCopyThatHoldsTheKey) {
  // No tiers (an older master), or a count that does not match `keys`: each
  // key is freed from the one medium that holds it, never from every medium.
  SeedKey(kFirstByTier, "mirrored", 111);
  SeedKey(kSecondByTier, "mirrored", 222);
  SeedKey(kSecondByTier, "b", 20);

  ::umbp::EvictKeyRequest req;
  req.add_keys("mirrored");
  ::umbp::EvictKeyResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->EvictKey(&ctx, req, &resp).ok());
  ASSERT_EQ(resp.evicted_size(), 1);
  EXPECT_EQ(resp.evicted(0).bytes_freed(), 111u);  // first owner in read order
  EXPECT_FALSE(Backend(kFirstByTier)->Contains("mirrored"));
  EXPECT_TRUE(Backend(kSecondByTier)->Contains("mirrored"));

  ::umbp::EvictKeyRequest mismatched;
  mismatched.add_keys("mirrored");
  mismatched.add_keys("b");
  mismatched.add_tiers(Proto(kFirstByTier));
  ::umbp::EvictKeyResponse resp2;
  grpc::ClientContext ctx2;
  ASSERT_TRUE(stub_->EvictKey(&ctx2, mismatched, &resp2).ok());
  ASSERT_EQ(resp2.evicted_size(), 2);
  EXPECT_EQ(resp2.evicted(0).bytes_freed(), 222u);  // the tier was not misapplied
  EXPECT_EQ(resp2.evicted(1).bytes_freed(), 20u);
}

TEST_F(PeerServiceDispatchTest, EvictOfAnAbsentKeyReportsZeroBytes) {
  ::umbp::EvictKeyRequest req;
  req.add_keys("absent");
  ::umbp::EvictKeyResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->EvictKey(&ctx, req, &resp).ok());
  ASSERT_EQ(resp.evicted_size(), 1);
  EXPECT_EQ(resp.evicted(0).bytes_freed(), 0u);
}

TEST(PeerServiceSameTierDispatch, NamedInstancesAllocateAndCommitIndependently) {
  BackendRegistry registry;
  ASSERT_TRUE(registry.Register("dram_a", std::make_unique<MockBackend>(TierType::DRAM)));
  ASSERT_TRUE(registry.Register("dram_b", std::make_unique<MockBackend>(TierType::DRAM)));

  PeerPool pool(&registry, MakeSingleBackendPolicy());
  PeerServiceServer server(pool);
  std::mt19937 rng{std::random_device{}()};
  std::uniform_int_distribution<int> pick(20000, 60000);
  uint16_t bound = 0;
  for (int attempt = 0; attempt < 50 && bound == 0; ++attempt) {
    const uint16_t candidate = static_cast<uint16_t>(pick(rng));
    if (server.Start(candidate)) bound = candidate;
  }
  ASSERT_NE(bound, 0);

  auto channel =
      grpc::CreateChannel("127.0.0.1:" + std::to_string(bound), grpc::InsecureChannelCredentials());
  auto stub = ::umbp::UMBPPeer::NewStub(channel);
  const auto allocate = [&](const std::string& key, const std::string& backend_name) {
    ::umbp::AllocateSlotRequest request;
    request.set_key(key);
    request.set_size(8);
    request.set_tier(::umbp::TIER_DRAM);
    request.set_backend_name(backend_name);
    ::umbp::AllocateSlotResponse response;
    grpc::ClientContext context;
    EXPECT_TRUE(stub->AllocateSlot(&context, request, &response).ok());
    return response;
  };
  const auto commit = [&](uint64_t slot_id, const std::string& key) {
    ::umbp::CommitSlotRequest request;
    request.set_slot_id(slot_id);
    request.set_key(key);
    ::umbp::CommitSlotResponse response;
    grpc::ClientContext context;
    EXPECT_TRUE(stub->CommitSlot(&context, request, &response).ok());
    return response.success();
  };

  auto first = allocate("a", "dram_a");
  auto second = allocate("b", "dram_b");
  ASSERT_EQ(first.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
  ASSERT_EQ(second.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_SUCCESS_ALLOCATED);
  EXPECT_NE(first.backend_id(), second.backend_id());
  EXPECT_NE(first.slot_id(), second.slot_id());
  EXPECT_TRUE(commit(first.slot_id(), "a"));
  EXPECT_TRUE(commit(second.slot_id(), "b"));
  EXPECT_EQ(registry.Get("dram_a")->OwnedKeyCount(), 1u);
  EXPECT_EQ(registry.Get("dram_b")->OwnedKeyCount(), 1u);

  auto missing_backend = allocate("c", "missing");
  EXPECT_EQ(missing_backend.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);
  server.Stop();
}

// ---- A registry-less peer still answers -------------------------------------

TEST(PeerServiceNoRegistry, AnswersWithoutCrashing) {
  PeerServiceServer server(nullptr);
  std::mt19937 rng{std::random_device{}()};
  std::uniform_int_distribution<int> pick(20000, 60000);
  uint16_t bound = 0;
  for (int attempt = 0; attempt < 50 && bound == 0; ++attempt) {
    const uint16_t port = static_cast<uint16_t>(pick(rng));
    if (server.Start(port)) bound = port;
  }
  ASSERT_NE(bound, 0);

  auto channel =
      grpc::CreateChannel("127.0.0.1:" + std::to_string(bound), grpc::InsecureChannelCredentials());
  auto stub = ::umbp::UMBPPeer::NewStub(channel);

  ::umbp::AllocateSlotRequest alloc_req;
  alloc_req.set_key("k");
  alloc_req.set_size(8);
  alloc_req.set_tier(::umbp::TIER_DRAM);
  ::umbp::AllocateSlotResponse alloc_resp;
  grpc::ClientContext alloc_ctx;
  ASSERT_TRUE(stub->AllocateSlot(&alloc_ctx, alloc_req, &alloc_resp).ok());
  EXPECT_EQ(alloc_resp.outcome(), ::umbp::ALLOCATE_SLOT_OUTCOME_FAILED);

  ::umbp::ResolveKeyRequest resolve_req;
  resolve_req.set_key("k");
  ::umbp::ResolveKeyResponse resolve_resp;
  grpc::ClientContext resolve_ctx;
  ASSERT_TRUE(stub->ResolveKey(&resolve_ctx, resolve_req, &resolve_resp).ok());
  EXPECT_FALSE(resolve_resp.found());

  server.Stop();
}

// ---- Direct ranges that share a descriptor -----------------------------------

// Reaches a requester's memory through the address its descriptor names, as
// this node's GPU would through the fabric.
class AddressEngine final : public TransferEngine {
 public:
  const char* Name() const override { return "address"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return TransferRef::HostBytes(base, size, loc, device);
  }
  void Deregister(const TransferRef&) override {}
  bool CanHandle(const TransferRef&, const TransferRef&) const override { return true; }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t) const override {
    class Copies final : public TransferPlanBuilder {
     public:
      void Add(const TransferItem& item) override {
        out_.plans.push_back(PlanBetween(item, TransferDirection::kLocal));
        AppendSegment(&out_.plans.back(), item.src_offset, item.dst_offset, item.size, item.tag);
      }
      TransferPlanSet Finish() override { return std::move(out_); }

     private:
      TransferPlanSet out_;
    };
    return std::make_unique<Copies>();
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    struct Done final : TransferHandle {
      void Wait(std::vector<TransferFailure>*) override {}
    };
    const auto at = [](const TransferRef& ref) {
      return ref.HasHostPtr() ? static_cast<char*>(ref.host_ptr)
                              : reinterpret_cast<char*>(ref.mem.data);
    };
    if (before_copy) before_copy();
    for (const auto& plan : plans)
      std::memcpy(at(plan.dst) + plan.dst_offsets[0], at(plan.src) + plan.src_offsets[0],
                  plan.sizes[0]);
    return std::make_unique<Done>();
  }
  std::function<void()> before_copy;
};

class ReachablePeers final : public PeerDirectory {
 public:
  std::vector<uint8_t> PackedLocalEngineDesc() const override { return {}; }
  bool EnsureRemoteEngine(const std::string&, const std::string&) override { return true; }
  bool HasRemoteEngine(const std::string&) const override { return true; }
  void ForgetRemote(const std::string&) override {}
  void CacheRemoteBuffers(const std::string&, const std::vector<BufferMemoryDescBytes>&) override {}
  bool HasRemoteBuffers(const std::string&) const override { return true; }
  std::vector<TransferRef> RemoteBufferSnapshot(const std::string&, uint32_t) const override {
    return {};
  }
};

class PeerServiceDirectRanges : public ::testing::Test {
 protected:
  // Offsets and sizes below are in units of 8 bytes.
  static constexpr size_t kUnit = 8, kPage = 2048, kBlock = 400 * kUnit;

  void SetUp() override {
    PageBackend::OwnershipConfig ownership;
    // Buffers of one block each, so that two blocks lie in different ones.
    ownership.buffer_sizes.assign(4, 2 * kPage);
    auto backend = MakePageBackend(TierType::DRAM, kPage, ownership, std::chrono::seconds(30),
                                   std::chrono::seconds(30));
    ASSERT_TRUE(backend->Init(&engine_));
    ASSERT_TRUE(registry_.Register("dram", std::move(backend)));
    pool_ = std::make_unique<PeerPool>(&registry_, MakeSingleBackendPolicy(), &engine_);
    pool_->EnableFabricDirect(&peers_);
    server_ = std::make_unique<PeerServiceServer>(*pool_);
    std::mt19937 rng{std::random_device{}()};
    std::uniform_int_distribution<int> pick(20000, 60000);
    uint16_t port = 0;
    for (int attempt = 0; attempt < 50 && port == 0; ++attempt) {
      const uint16_t candidate = static_cast<uint16_t>(pick(rng));
      if (server_->Start(candidate)) port = candidate;
    }
    ASSERT_NE(port, 0);
    address_ = "127.0.0.1:" + std::to_string(port);
    stub_ = ::umbp::UMBPPeer::NewStub(
        grpc::CreateChannel(address_, grpc::InsecureChannelCredentials()));
    for (size_t i = 0; i < first_.size(); ++i) first_[i] = static_cast<char>(i % 113);
    for (size_t i = 0; i < second_.size(); ++i) second_[i] = static_cast<char>(100 + i % 97);
  }
  void TearDown() override { server_->Stop(); }

  template <typename T>
  static std::string Packed(const T& value) {
    msgpack::sbuffer buffer;
    msgpack::pack(buffer, value);
    return {buffer.data(), buffer.size()};
  }
  static std::string Engine(const std::string& key = "requester") {
    mori::io::EngineDesc engine;
    engine.key = key;
    return Packed(engine);
  }
  // `memory` as the requester's exportable HBM.
  static std::string Hbm(std::vector<char>& memory, const std::string& engine = "requester") {
    mori::io::MemoryDesc desc;
    desc.engineKey = engine;
    desc.id = reinterpret_cast<uintptr_t>(memory.data());
    desc.deviceId = 0;
    desc.data = reinterpret_cast<uintptr_t>(memory.data());
    desc.size = memory.size();
    desc.loc = mori::io::MemoryLocationType::GPU;
    desc.fabricHandle[0] = 1;
    return Packed(desc);
  }
  template <typename Ranges>
  static void Add(Ranges* ranges, size_t object_offset, size_t size, size_t offset,
                  const std::string& desc = {}) {
    auto* range = ranges->Add();
    range->set_object_offset(object_offset * kUnit);
    range->set_length(size * kUnit);
    range->set_offset(offset * kUnit);
    if (!desc.empty()) range->set_desc(desc);
  }
  // Stores a block of 400 units: 100 from first_ at 0, 200 from second_ at 50,
  // 100 from second_ at 300.
  grpc::Status Store(const std::string& key, bool* stored, const std::string& head,
                     const std::string& tail) {
    ::umbp::BatchAllocateSlotsRequest allocate;
    auto* entry = allocate.add_entries();
    entry->set_key(key);
    entry->set_size(kBlock);
    entry->set_tier(::umbp::TIER_DRAM);
    entry->set_require_fabric(true);
    entry->set_offer_owner_pull(true);
    ::umbp::BatchAllocateSlotsResponse allocated;
    grpc::ClientContext allocate_context;
    EXPECT_TRUE(stub_->BatchAllocateSlots(&allocate_context, allocate, &allocated).ok());
    EXPECT_TRUE(allocated.entries(0).owner_pull());
    ::umbp::BatchCommitSlotsRequest commit;
    commit.set_writer_id("requester");
    commit.set_engine_desc(Engine());
    auto* slot = commit.add_entries();
    slot->set_slot_id(allocated.entries(0).slot_id());
    slot->set_key(key);
    Add(slot->mutable_pull(), 0, 100, 0, head);
    Add(slot->mutable_pull(), 100, 200, 50, tail);
    Add(slot->mutable_pull(), 300, 100, 300);
    ::umbp::BatchCommitSlotsResponse committed;
    grpc::ClientContext context;
    const auto status = stub_->BatchCommitSlots(&context, commit, &committed);
    *stored = status.ok() && committed.success(0);
    return status;
  }
  // Copies `size` units of a block stored from `head` and `tail`, from unit
  // `from` on, to `to` in `out`.
  static void Expect(std::vector<char>* out, size_t to, size_t from, size_t size,
                     const std::vector<char>& head, const std::vector<char>& tail) {
    for (size_t i = from * kUnit; i < (from + size) * kUnit; ++i) {
      const bool in_head = i < 100 * kUnit, middle = i < 300 * kUnit;
      (*out)[to * kUnit + i - from * kUnit] = in_head ? head[i] : tail[middle ? i - 50 * kUnit : i];
    }
  }

  AddressEngine engine_;
  ReachablePeers peers_;
  BackendRegistry registry_;
  std::unique_ptr<PeerPool> pool_;
  std::unique_ptr<PeerServiceServer> server_;
  std::string address_;
  std::atomic<int64_t> closed_since_{0};
  std::unique_ptr<::umbp::UMBPPeer::Stub> stub_;
  static constexpr size_t kMemory = 1024 * kUnit;
  std::vector<char> first_ = std::vector<char>(kMemory), second_ = std::vector<char>(kMemory);
};

TEST_F(PeerServiceDirectRanges, ARangeWithoutADescriptorLiesInTheMemoryOfTheOneBefore) {
  ::umbp::GetPeerInfoRequest ask;
  ::umbp::GetPeerInfoResponse info;
  grpc::ClientContext info_context;
  ASSERT_TRUE(stub_->GetPeerInfo(&info_context, ask, &info).ok());
  EXPECT_TRUE(info.ranges_share_desc());

  // A write: the third range has no descriptor and follows one in second_.
  bool stored = false;
  ASSERT_TRUE(Store("a", &stored, Hbm(first_), Hbm(second_)).ok());
  ASSERT_TRUE(stored);
  ASSERT_TRUE(Store("b", &stored, Hbm(second_), Hbm(first_)).ok());
  ASSERT_TRUE(stored);

  std::set<uint32_t> buffers;
  for (const auto& block :
       registry_.Get("dram")->BatchResolve({"a", "b"}, false, false, ResolveReader::kLocal)) {
    ASSERT_TRUE(block.found);
    for (const auto& page : block.pages) buffers.insert(page.buffer_index);
  }
  ASSERT_EQ(buffers.size(), 2u) << "the blocks should lie in different buffers";

  // A read of both blocks into two memories. The second key starts without a
  // descriptor: it goes on in the memory the first one ended in.
  std::vector<char> x(kMemory, 7), y(kMemory, 7);
  ::umbp::BatchPushKeysRequest push;
  push.set_reader_id("requester");
  push.set_engine_desc(Engine());
  auto* key = push.add_keys();
  key->set_key("a");
  Add(key->mutable_ranges(), 0, 40, 500, Hbm(x));
  Add(key->mutable_ranges(), 40, 260, 0);
  Add(key->mutable_ranges(), 300, 100, 600, Hbm(y));
  key = push.add_keys();
  key->set_key("b");
  Add(key->mutable_ranges(), 0, 300, 0);
  Add(key->mutable_ranges(), 300, 100, 800, Hbm(x));
  ::umbp::BatchPushKeysResponse pushed;
  grpc::ClientContext context;
  ASSERT_TRUE(stub_->BatchPushKeys(&context, push, &pushed).ok());
  ASSERT_EQ(pushed.success_size(), 2);
  EXPECT_TRUE(pushed.success(0));
  EXPECT_TRUE(pushed.success(1));
  std::vector<char> want_x(kMemory, 7), want_y(kMemory, 7);
  Expect(&want_x, 500, 0, 40, first_, second_);
  Expect(&want_x, 0, 40, 260, first_, second_);
  Expect(&want_y, 600, 300, 100, first_, second_);
  Expect(&want_y, 0, 0, 300, second_, first_);
  Expect(&want_x, 800, 300, 100, second_, first_);
  EXPECT_EQ(x, want_x);
  EXPECT_EQ(y, want_y);
}

TEST_F(PeerServiceDirectRanges, ARangeThatNamesNoMemoryIsRefused) {
  bool stored = false;
  // The first range of a request has none before it.
  EXPECT_EQ(Store("a", &stored, "", Hbm(second_)).error_code(), grpc::StatusCode::INVALID_ARGUMENT);
  // Memory of another engine than the requester's is not taken, and the range
  // after it does not fall back to memory named earlier.
  EXPECT_EQ(Store("b", &stored, Hbm(first_), Hbm(second_, "someone-else")).error_code(),
            grpc::StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE(Store("c", &stored, Hbm(first_), Hbm(second_)).ok());
  ASSERT_TRUE(stored);

  std::vector<char> x(kMemory, 7);
  const auto push = [&](const std::string& desc, size_t offset) {
    ::umbp::BatchPushKeysRequest request;
    request.set_reader_id("requester");
    request.set_engine_desc(Engine());
    auto* key = request.add_keys();
    key->set_key("c");
    Add(key->mutable_ranges(), 0, 100, 0, desc);
    Add(key->mutable_ranges(), 100, 300, offset);
    ::umbp::BatchPushKeysResponse response;
    grpc::ClientContext context;
    return stub_->BatchPushKeys(&context, request, &response).error_code();
  };
  EXPECT_EQ(push("", 100), grpc::StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(push("not a descriptor", 100), grpc::StatusCode::INVALID_ARGUMENT);
  // A shared descriptor's bounds hold for every range that shares it.
  EXPECT_EQ(push(Hbm(x), 1024 - 299), grpc::StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(x, std::vector<char>(kMemory, 7)) << "a refused request writes nothing";
  EXPECT_EQ(push(Hbm(x), 1024 - 300), grpc::StatusCode::OK);
}

// A peer that has been replaced by an older build since it said it takes ranges
// without a descriptor: it refuses the request, and gets the ranges spelled out.
TEST_F(PeerServiceDirectRanges, AnOlderPeerInTheSamePlaceGetsTheDescriptorsSpelledOut) {
  bool stored = false;
  ASSERT_TRUE(Store("a", &stored, Hbm(first_), Hbm(second_)).ok());
  ASSERT_TRUE(Store("b", &stored, Hbm(second_), Hbm(first_)).ok());
  ASSERT_TRUE(stored);
  std::vector<char> x(kMemory, 7), y(kMemory, 7), again_x(kMemory, 7), again_y(kMemory, 7);
  const auto request = [&](std::vector<char>& in_x, std::vector<char>& in_y) {
    ::umbp::BatchPushKeysRequest push;
    push.set_reader_id("requester");
    push.set_engine_desc(Engine());
    auto* key = push.add_keys();
    key->set_key("a");
    Add(key->mutable_ranges(), 0, 40, 500, Hbm(in_x));
    Add(key->mutable_ranges(), 40, 260, 0);
    Add(key->mutable_ranges(), 300, 100, 600, Hbm(in_y));
    key = push.add_keys();
    key->set_key("b");
    Add(key->mutable_ranges(), 0, 300, 0);
    return push;
  };
  ::umbp::BatchPushKeysResponse pushed;
  size_t calls = 0;
  const auto to_this_peer = [&](const ::umbp::BatchPushKeysRequest& push) {
    ++calls;
    grpc::ClientContext context;
    return stub_->BatchPushKeys(&context, push, &pushed);
  };
  const auto to_an_older_one = [&](const ::umbp::BatchPushKeysRequest& push) {
    for (const auto& key : push.keys())
      for (const auto& range : key.ranges())
        if (range.desc().empty()) {
          ++calls;
          return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "invalid push destination");
        }
    return to_this_peer(push);
  };

  std::atomic<bool> shares{true};
  auto push = request(x, y);
  ASSERT_TRUE(SendDirectRanges(&shares, true, &push, to_this_peer).ok());
  EXPECT_EQ(calls, 1u);
  EXPECT_TRUE(shares);

  calls = 0;
  push = request(again_x, again_y);
  ASSERT_TRUE(SendDirectRanges(&shares, true, &push, to_an_older_one).ok());
  EXPECT_EQ(calls, 2u);
  EXPECT_FALSE(shares) << "the next requests are spelled out from the start";
  ASSERT_EQ(pushed.success_size(), 2);
  EXPECT_TRUE(pushed.success(0) && pushed.success(1));
  EXPECT_EQ(again_x, x) << "spelled out, the ranges name the same memory";
  EXPECT_EQ(again_y, y);

  // The writes' request has the same rule.
  ::umbp::BatchCommitSlotsRequest commit;
  Add(commit.add_entries()->mutable_pull(), 0, 100, 0, "first");
  auto* pull = commit.add_entries()->mutable_pull();
  Add(pull, 0, 100, 0);
  Add(pull, 100, 100, 0, "second");
  Add(pull, 200, 100, 0);
  SpellOutDescriptors(&commit);
  EXPECT_EQ(commit.entries(1).pull(0).desc(), "first");
  EXPECT_EQ(commit.entries(1).pull(1).desc(), "second");
  EXPECT_EQ(commit.entries(1).pull(2).desc(), "second");
}

// A refusal that has another reason stays one, and says nothing about the peer.
TEST_F(PeerServiceDirectRanges, ARefusalForAnotherReasonLeavesThePeerAsItWas) {
  ::umbp::BatchPushKeysRequest push;
  Add(push.add_keys()->mutable_ranges(), 0, 100, 0, "a descriptor");
  size_t calls = 0;
  std::atomic<bool> shares{true};
  const auto refuse = [&](grpc::StatusCode code) {
    return [&calls, code](const auto&) {
      ++calls;
      return grpc::Status(code, "no");
    };
  };
  EXPECT_EQ(SendDirectRanges(&shares, true, &push, refuse(grpc::StatusCode::INVALID_ARGUMENT))
                .error_code(),
            grpc::StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(calls, 2u);
  EXPECT_TRUE(shares);
  // Nothing is sent twice when the peer may have started, or had every
  // descriptor already.
  calls = 0;
  EXPECT_EQ(
      SendDirectRanges(&shares, true, &push, refuse(grpc::StatusCode::UNAVAILABLE)).error_code(),
      grpc::StatusCode::UNAVAILABLE);
  EXPECT_EQ(calls, 1u);
  EXPECT_EQ(SendDirectRanges(&shares, false, &push, refuse(grpc::StatusCode::INVALID_ARGUMENT))
                .error_code(),
            grpc::StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(calls, 2u);
}

// A reader whose connection broke wants its memory back. A push that this peer gets to only
// after it has said so writes nothing, and the answer waits for the one under way.
TEST_F(PeerServiceDirectRanges, AReaderThatEndsItsPushesIsWrittenToNoMore) {
  bool stored = false;
  ASSERT_TRUE(Store("a", &stored, Hbm(first_), Hbm(second_)).ok());
  ASSERT_TRUE(stored);
  std::vector<char> memory(kMemory, 7);
  const auto push = [&](const std::string& reader, uint64_t number) {
    std::fill(memory.begin(), memory.end(), 7);
    ::umbp::BatchPushKeysRequest request;
    request.set_reader_id(reader);
    request.set_engine_desc(Engine());
    request.set_number(number);
    auto* key = request.add_keys();
    key->set_key("a");
    Add(key->mutable_ranges(), 0, 400, 0, Hbm(memory));
    ::umbp::BatchPushKeysResponse response;
    grpc::ClientContext context;
    EXPECT_TRUE(stub_->BatchPushKeys(&context, request, &response).ok());
    EXPECT_EQ(response.success(0), memory != std::vector<char>(kMemory, 7));
    return response.success(0);
  };
  EXPECT_TRUE(push("reader", 1));

  std::promise<void> entered, release;
  auto released = release.get_future().share();
  std::atomic<bool> hold{true};
  engine_.before_copy = [&] {
    if (!hold.exchange(false)) return;
    entered.set_value();
    released.wait();
  };
  auto pushing = std::async(std::launch::async, [&] { return push("reader", 2); });
  entered.get_future().wait();
  ::umbp::BatchAbortSlotsRequest end;
  end.set_reader_id("reader");
  end.set_pushes_up_to(4);
  auto ending = std::async(std::launch::async,
                           [&] { return DirectCopiesEnded(stub_.get(), "", end, &closed_since_); });
  EXPECT_EQ(ending.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
  release.set_value();
  EXPECT_TRUE(pushing.get());
  EXPECT_TRUE(ending.get());

  EXPECT_FALSE(push("reader", 3));
  EXPECT_FALSE(push("reader", 4));
  EXPECT_TRUE(push("reader", 5));
  EXPECT_TRUE(push("another reader", 3));
}

// What an exception leaves behind on the GPU nobody knows.
TEST_F(PeerServiceDirectRanges, APushThatThrewHasNoKnownEnd) {
  bool stored = false;
  ASSERT_TRUE(Store("a", &stored, Hbm(first_), Hbm(second_)).ok());
  std::vector<char> memory(kMemory, 7);
  engine_.before_copy = [] { throw std::runtime_error("lost"); };
  ::umbp::BatchPushKeysRequest request;
  request.set_reader_id("reader");
  request.set_engine_desc(Engine());
  request.set_number(1);
  auto* key = request.add_keys();
  key->set_key("a");
  Add(key->mutable_ranges(), 0, 400, 0, Hbm(memory));
  ::umbp::BatchPushKeysResponse response;
  grpc::ClientContext context;
  EXPECT_FALSE(stub_->BatchPushKeys(&context, request, &response).ok());
  ::umbp::BatchAbortSlotsRequest end;
  end.set_pushes_up_to(1);
  end.set_reader_id("another reader");
  EXPECT_TRUE(DirectCopiesEnded(stub_.get(), "", end, &closed_since_));
  end.set_reader_id("reader");
  EXPECT_FALSE(DirectCopiesEnded(stub_.get(), "", end, &closed_since_));
  end.set_pushes_up_to(2);  // the next one it loses has an end
  EXPECT_TRUE(DirectCopiesEnded(stub_.get(), "", end, &closed_since_));

  // An older reader numbers nothing, so that nothing of it is ended.
  request.set_reader_id("older reader");
  request.clear_number();
  grpc::ClientContext first, second;
  EXPECT_FALSE(stub_->BatchPushKeys(&first, request, &response).ok());
  engine_.before_copy = nullptr;
  EXPECT_TRUE(stub_->BatchPushKeys(&second, request, &response).ok());
  EXPECT_TRUE(response.success(0));
}

// Others take a port that refuses them for a process that is gone, so a server that stops
// closes it last.
TEST_F(PeerServiceDirectRanges, TheServerListensUntilItsCopiesAreOver) {
  std::promise<void> entered, release;
  auto released = release.get_future().share();
  std::atomic<bool> hold{true};
  engine_.before_copy = [&] {
    if (!hold.exchange(false)) return;
    entered.set_value();
    released.wait();
  };
  bool stored = false;
  auto storing =
      std::async(std::launch::async, [&] { (void)Store("a", &stored, Hbm(first_), Hbm(second_)); });
  entered.get_future().wait();
  auto stopping = std::async(std::launch::async, [&] { server_->Stop(); });
  EXPECT_EQ(stopping.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
  // It still answers, and soon begins nothing.
  bool more = true;
  for (int i = 0; more && i < 200; ++i)
    EXPECT_TRUE(Store("b" + std::to_string(i), &more, Hbm(first_), Hbm(second_)).ok());
  EXPECT_FALSE(more);
  release.set_value();
  storing.get();
  stopping.get();
  EXPECT_TRUE(stored);
  ::umbp::BatchAbortSlotsRequest end;
  end.add_slot_ids(1);
  EXPECT_TRUE(DirectCopiesEnded(stub_.get(), address_, end, &closed_since_));
}

// What a node learns about the copies of a peer that stopped answering it.
class PeerThatStopped : public ::testing::Test {
 protected:
  struct Service final : ::umbp::UMBPPeer::Service {
    grpc::Status BatchAbortSlots(grpc::ServerContext*, const ::umbp::BatchAbortSlotsRequest*,
                                 ::umbp::BatchAbortSlotsResponse* response) override {
      if (answers_after-- > 0) return grpc::Status(grpc::StatusCode::UNAVAILABLE, "not now");
      if (!knows_aborts) return grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "");
      if (slot) response->add_success(*slot);
      response->set_pushes_ended(knows_pushes);
      return grpc::Status::OK;
    }
    std::atomic<int> answers_after{0};
    std::optional<bool> slot;
    bool knows_aborts = true, knows_pushes = true;
  };
  void SetUp() override {
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service_);
    server_ = builder.BuildAndStart();
    address_ = "127.0.0.1:" + std::to_string(port);
    stub_ = ::umbp::UMBPPeer::NewStub(
        grpc::CreateChannel(address_, grpc::InsecureChannelCredentials()));
    end_.set_reader_id("reader");
    end_.set_pushes_up_to(1);
  }
  bool Ended() { return DirectCopiesEnded(stub_.get(), address_, end_, &closed_since_); }

  Service service_;
  std::unique_ptr<grpc::Server> server_;
  std::string address_;
  std::atomic<int64_t> closed_since_{0};
  std::unique_ptr<::umbp::UMBPPeer::Stub> stub_;
  ::umbp::BatchAbortSlotsRequest end_;
};

TEST_F(PeerThatStopped, IsAskedAgainUntilItAnswers) {
  service_.answers_after = 3;
  EXPECT_TRUE(Ended());
}

TEST_F(PeerThatStopped, MayBeCopyingIfItSaysSoOrIsTooOldToKnow) {
  service_.slot = false;
  EXPECT_FALSE(Ended());
  service_.slot = true;
  EXPECT_TRUE(Ended());
  service_.knows_pushes = false;
  EXPECT_FALSE(Ended());
  end_.clear_pushes_up_to();  // slots end with the abort on an older one as well
  EXPECT_TRUE(Ended());
  service_.knows_aborts = false;
  EXPECT_FALSE(Ended());
}

TEST_F(PeerThatStopped, CopiesNothingOnceItsProcessIsGone) {
  server_->Shutdown();
  server_.reset();
  const auto start = std::chrono::steady_clock::now();
  EXPECT_TRUE(Ended());
  EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));
  // The next calls have reached nobody.
  for (int i = 0; i < 20; ++i) EXPECT_TRUE(Ended());
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(4));
}

// An older one closes its port first when it stops, and copies on.
TEST_F(PeerThatStopped, MayBeCopyingIfItDoesNotCloseItsPortLast) {
  server_->Shutdown();
  server_.reset();
  EXPECT_FALSE(DirectCopiesEnded(stub_.get(), address_, end_, /*closed_since=*/nullptr));
}

// Disable SO_REUSEPORT so two peer services cannot silently split requests on a single address.
TEST(PeerServicePortExclusivity, SecondServerCannotBindTheSamePort) {
  BackendRegistry registry_a;
  BackendRegistry registry_b;
  PeerPool pool_a(&registry_a, MakeSingleBackendPolicy());
  PeerPool pool_b(&registry_b, MakeSingleBackendPolicy());
  PeerServiceServer first(pool_a);
  PeerServiceServer second(pool_b);

  std::mt19937 rng{std::random_device{}()};
  std::uniform_int_distribution<int> pick(20000, 60000);
  uint16_t port = 0;
  for (int attempt = 0; attempt < 50 && port == 0; ++attempt) {
    const uint16_t candidate = static_cast<uint16_t>(pick(rng));
    if (first.Start(candidate)) port = candidate;
  }
  ASSERT_NE(port, 0) << "could not bind any port for the first server";

  EXPECT_FALSE(second.Start(port))
      << "a second peer service bound port " << port
      << " — SO_REUSEPORT is on, so clients would be split between two servers";

  second.Stop();
  first.Stop();
}

// ---- ValidateReads (check-after-read, #749) ---------------------------------

// A MockBackend that stamps copies the way the real media do: a fresh
// generation at every commit, gone once the copy is evicted.
class StampingMockBackend final : public MockBackend {
 public:
  using MockBackend::MockBackend;

  std::vector<CommitResult> BatchCommit(const std::vector<CommitRequest>& entries) override {
    auto out = MockBackend::BatchCommit(entries);
    std::lock_guard<std::mutex> lock(gen_mutex_);
    for (size_t i = 0; i < entries.size() && i < out.size(); ++i) {
      if (out[i].success) generations_[entries[i].key] = NextCopyGeneration();
    }
    return out;
  }

  std::vector<ResolvedEntry> BatchResolve(
      const std::vector<std::string>& keys, bool include_descs, bool allow_file_refs = false,
      ResolveReader reader = ResolveReader::kRemote,
      const std::vector<ObjectExtent>* extents = nullptr) override {
    auto out = MockBackend::BatchResolve(keys, include_descs, allow_file_refs, reader, extents);
    std::lock_guard<std::mutex> lock(gen_mutex_);
    for (size_t i = 0; i < keys.size() && i < out.size(); ++i) {
      if (busy_.count(keys[i]) != 0) {  // held here, no staging to read it through
        out[i] = ResolvedEntry{};
        out[i].outcome = ResolveOutcome::kBusy;
        continue;
      }
      auto it = generations_.find(keys[i]);
      if (out[i].found && it != generations_.end()) out[i].generation = it->second;
    }
    return out;
  }

  std::vector<bool> BatchFinishReads(const std::vector<std::string>& keys,
                                     const std::vector<uint64_t>& generations) override {
    {
      std::lock_guard<std::mutex> lock(gen_mutex_);
      finished_.insert(finished_.end(), keys.begin(), keys.end());
    }
    return BatchStillHolds(keys, generations);
  }

  void AnswerBusyFor(const std::string& key) {
    std::lock_guard<std::mutex> lock(gen_mutex_);
    busy_.insert(key);
  }
  std::vector<std::string> Finished() const {
    std::lock_guard<std::mutex> lock(gen_mutex_);
    return finished_;
  }

  std::vector<EvictResult> Evict(const std::vector<std::string>& keys) override {
    auto out = MockBackend::Evict(keys);
    std::lock_guard<std::mutex> lock(gen_mutex_);
    for (const auto& r : out) {
      if (r.bytes_freed > 0) generations_.erase(r.key);
    }
    return out;
  }

  std::vector<bool> BatchStillHolds(const std::vector<std::string>& keys,
                                    const std::vector<uint64_t>& generations) const override {
    std::vector<bool> out(keys.size(), false);
    std::lock_guard<std::mutex> lock(gen_mutex_);
    for (size_t i = 0; i < keys.size() && i < generations.size(); ++i) {
      auto it = generations_.find(keys[i]);
      out[i] = generations[i] == 0 || (it != generations_.end() && it->second == generations[i]);
    }
    return out;
  }

 private:
  mutable std::mutex gen_mutex_;
  std::map<std::string, uint64_t> generations_;
  std::set<std::string> busy_;
  std::vector<std::string> finished_;
};

class PeerServiceValidateReadsTest : public PeerServiceDispatchTest {
 protected:
  std::unique_ptr<MockBackend> MakeMedium(TierType tier) override {
    return std::make_unique<StampingMockBackend>(tier);
  }

  StampingMockBackend* Stamping(TierType tier) {
    return static_cast<StampingMockBackend*>(Mock(tier));
  }

  std::vector<bool> Validate(const ::umbp::BatchResolveKeysResponse& resolved,
                             const std::vector<std::string>& keys, bool release = false) {
    ::umbp::ValidateReadsRequest req;
    req.set_release(release);
    for (size_t i = 0; i < keys.size(); ++i) {
      req.add_keys(keys[i]);
      req.add_backend_id(resolved.backend_id(static_cast<int>(i)));
      req.add_generation(resolved.generation(static_cast<int>(i)));
    }
    ::umbp::ValidateReadsResponse resp;
    grpc::ClientContext ctx;
    EXPECT_TRUE(stub_->ValidateReads(&ctx, req, &resp).ok());
    return std::vector<bool>(resp.still_valid().begin(), resp.still_valid().end());
  }
};

// The whole #749 window over the wire: a reader resolves, the copy is freed and
// the key refilled while it reads, and the check afterwards says so — for the
// copy that changed only, on whichever medium served it.
TEST_F(PeerServiceValidateReadsTest, AReadIsVouchedForUntilItsCopyIsReplaced) {
  Mock(kFirstByTier)->PublishBuffers(1, 0xA1);
  Mock(kSecondByTier)->PublishBuffers(1, 0xB2);
  SeedKey(kFirstByTier, "a", 8);
  SeedKey(kSecondByTier, "b", 8);

  ::umbp::BatchResolveKeysRequest req;
  req.add_keys("a");
  req.add_keys("b");
  ::umbp::BatchResolveKeysResponse resolved;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->BatchResolveKeys(&ctx, req, &resolved).ok());
  ASSERT_EQ(resolved.generation_size(), 2);
  EXPECT_NE(resolved.generation(0), 0u);
  EXPECT_NE(resolved.generation(1), 0u);

  EXPECT_EQ(Validate(resolved, {"a", "b"}), (std::vector<bool>{true, true}));

  ASSERT_EQ(Backend(kFirstByTier)->Evict({"a"})[0].bytes_freed, 8u);
  SeedKey(kFirstByTier, "a", 8);  // same key, new copy: a key check alone says "fine"
  EXPECT_EQ(Validate(resolved, {"a", "b"}), (std::vector<bool>{false, true}));
}

// The reader's report is also when it is done.  Only a request that says so
// reaches the media as a finished read; an older reader's check stays a check.
TEST_F(PeerServiceValidateReadsTest, ReleaseTellsEachMediumItsReaderIsDone) {
  Mock(kFirstByTier)->PublishBuffers(1, 0xA1);
  Mock(kSecondByTier)->PublishBuffers(1, 0xB2);
  SeedKey(kFirstByTier, "a", 8);
  SeedKey(kSecondByTier, "b", 8);

  ::umbp::BatchResolveKeysRequest req;
  req.add_keys("a");
  req.add_keys("b");
  ::umbp::BatchResolveKeysResponse resolved;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->BatchResolveKeys(&ctx, req, &resolved).ok());

  EXPECT_EQ(Validate(resolved, {"a", "b"}), (std::vector<bool>{true, true}));
  EXPECT_TRUE(Stamping(kFirstByTier)->Finished().empty());
  EXPECT_TRUE(Stamping(kSecondByTier)->Finished().empty());

  EXPECT_EQ(Validate(resolved, {"a", "b"}, /*release=*/true), (std::vector<bool>{true, true}));
  EXPECT_EQ(Stamping(kFirstByTier)->Finished(), std::vector<std::string>{"a"});
  EXPECT_EQ(Stamping(kSecondByTier)->Finished(), std::vector<std::string>{"b"});
}

// A reader discards an answer with any BUSY key and resolves again, so it never
// reports on what that answer leased.  The peer counts it out itself; a clean
// answer is left for the reader to finish.
TEST_F(PeerServiceValidateReadsTest, ABusyAnswerIsFinishedByThePeer) {
  Mock(kFirstByTier)->PublishBuffers(1, 0xA1);
  Mock(kSecondByTier)->PublishBuffers(1, 0xB2);
  SeedKey(kFirstByTier, "a", 8);
  SeedKey(kSecondByTier, "b", 8);

  ::umbp::BatchResolveKeysRequest req;
  req.add_keys("a");
  req.add_keys("b");
  {
    ::umbp::BatchResolveKeysResponse resolved;
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->BatchResolveKeys(&ctx, req, &resolved).ok());
    EXPECT_TRUE(Stamping(kFirstByTier)->Finished().empty());
  }

  Stamping(kSecondByTier)->AnswerBusyFor("b");
  ::umbp::BatchResolveKeysResponse resolved;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->BatchResolveKeys(&ctx, req, &resolved).ok());
  ASSERT_EQ(resolved.resolve_status_size(), 2);
  EXPECT_EQ(Stamping(kFirstByTier)->Finished(), std::vector<std::string>{"a"});
  EXPECT_TRUE(Stamping(kSecondByTier)->Finished().empty()) << "b was never handed out";
}

TEST_F(PeerServiceValidateReadsTest, RejectsArraysOfDifferentLengths) {
  ::umbp::ValidateReadsRequest req;
  req.add_keys("a");
  req.add_keys("b");
  req.add_backend_id(0);
  req.add_generation(1);
  req.add_generation(2);
  ::umbp::ValidateReadsResponse resp;
  grpc::ClientContext ctx;
  EXPECT_EQ(stub_->ValidateReads(&ctx, req, &resp).error_code(),
            grpc::StatusCode::INVALID_ARGUMENT);
}

}  // namespace
}  // namespace mori::umbp
