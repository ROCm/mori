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

// PeerServiceServer tier dispatch (backend-agnostic refactor Phase 3).
//
// The peer service used to hold one typed PageBackend* and serve every RPC from
// it.  It now holds a PeerPool*, which owns logical placement and dispatches to
// the backend the policy picked.  These tests drive the real gRPC surface with
// two MockBackends registered, so they assert the wire-visible contract rather
// than the handlers' internals:
//
//   * a request routes to the backend registered for its tier, and a tier with
//     no backend fails cleanly instead of hitting whichever one happens to be
//     there
//   * Commit / Abort carry NO backend selector on the wire, yet still reach the
//     backend that handed the slot out — the peer tags backend_id into the opaque
//     slot_id (this is what makes two backends numbering their slots from 1
//     unambiguous)
//   * a mixed-tier batch is grouped per backend but answered in request order
//   * Resolve / Evict, which carry no tier either, walk the peer-local
//     read-rank order and fan out respectively

#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/peer/backend/mock_backend.h"
#include "umbp/distributed/peer/batch_resolve_codec.h"
#include "umbp/distributed/peer/peer_service.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp_peer.grpc.pb.h"

namespace mori::umbp {
namespace {

// Every medium is equivalent (Phase 4), so the registry walks them in dense
// backend-id order, i.e. the order SetUp registers them — HBM before DRAM here.
// The Resolve test depends only on that order being deterministic, not on it
// meaning "faster".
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

// ---- Two live media share one buffer_index space ----------------------------
//
// buffer_index is BACKEND-local: every backend numbers its buffers from 0, and
// every real backend publishes exactly one buffer, so on a peer with two live
// media both claim index 0.  These tests pin the two wire surfaces where that
// used to lose data.  Both fail without BufferMemoryDesc.backend_id.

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

  // Both media must be advertised.  The bootstrap wire used to carry one, and
  // dropping the other was not merely incomplete: the reader caches by index
  // and then asks the peer to omit descriptors it believes it holds, so the
  // unadvertised medium's pages were read against the advertised medium's
  // memory — a hit, with the wrong bytes.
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

// ---- One peer service owns a port -------------------------------------------
//
// gRPC enables SO_REUSEPORT by default for TCP servers on Linux, so before
// PeerServiceServer::Start passed GRPC_ARG_ALLOW_REUSEPORT=0 a SECOND server
// bound the same port successfully and the kernel split incoming connections
// between the two.  A client dialing that address was then answered, some
// fraction of the time, by a peer service with entirely different backends
// registered — a wrong answer, not a connection error.
//
// That is a production hazard (two UMBP processes sharing a peer port silently
// mis-serve each other's traffic) and it was also the cause of the umbp suite's
// random cross-test flakiness: PeerServiceDispatchTest::SetUp picks a random
// port in [20000,60000) and relies on Start() failing to detect a collision, so
// with reuseport on it never retried and instead talked to the wrong server.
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
      if (!out[i].success) continue;
      generations_[entries[i].key] = NextCopyGeneration();
      if (entries[i].expected_checksum) checksums_[entries[i].key] = *entries[i].expected_checksum;
    }
    return out;
  }

  // A copy marked corrupt fails its check and is withdrawn; any other copy
  // with a checksum passes.
  std::vector<CopyCheck> VerifyCopies(const std::vector<std::string>& keys,
                                      const std::vector<uint64_t>& generations) override {
    const auto held = BatchStillHolds(keys, generations);
    std::vector<CopyCheck> out(keys.size(), CopyCheck::kGone);
    std::vector<std::string> withdraw;
    {
      std::lock_guard<std::mutex> lock(gen_mutex_);
      for (size_t i = 0; i < keys.size(); ++i) {
        verified_.push_back(keys[i]);
        if (!held[i] || generations_.count(keys[i]) == 0) continue;
        if (checksums_.count(keys[i]) == 0) {
          out[i] = CopyCheck::kUnchecked;
        } else if (corrupt_.count(keys[i]) != 0) {
          out[i] = CopyCheck::kWithdrawn;
          withdraw.push_back(keys[i]);
        } else {
          out[i] = CopyCheck::kIntact;
        }
      }
    }
    if (!withdraw.empty()) Evict(withdraw);
    return out;
  }

  void Corrupt(const std::string& key) {
    std::lock_guard<std::mutex> lock(gen_mutex_);
    corrupt_.insert(key);
  }
  std::vector<std::string> Verified() const {
    std::lock_guard<std::mutex> lock(gen_mutex_);
    return verified_;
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
      auto sum = checksums_.find(keys[i]);
      if (out[i].found && sum != checksums_.end()) out[i].checksum = sum->second;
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
      if (r.bytes_freed == 0) continue;
      generations_.erase(r.key);
      checksums_.erase(r.key);
      corrupt_.erase(r.key);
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
  std::map<std::string, uint32_t> checksums_;
  std::set<std::string> busy_;
  std::set<std::string> corrupt_;
  std::vector<std::string> finished_;
  std::vector<std::string> verified_;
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

// ---- Checksums (P2-5) -------------------------------------------------------

// The writer's checksum rides the commit and comes back with every resolve.
TEST_F(PeerServiceValidateReadsTest, TheWritersChecksumReachesItsReaders) {
  Mock(kFirstByTier)->PublishBuffers(1, 0xA1);
  const auto slot = Allocate("a", 8, kFirstByTier);
  ::umbp::CommitSlotRequest commit;
  commit.set_slot_id(slot.slot_id());
  commit.set_key("a");
  commit.set_checksum(0xC0FFEEu);
  ::umbp::CommitSlotResponse committed;
  {
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->CommitSlot(&ctx, commit, &committed).ok());
  }
  ASSERT_TRUE(committed.success());
  SeedKey(kSecondByTier, "plain", 8);

  ::umbp::BatchResolveKeysRequest req;
  req.add_keys("a");
  req.add_keys("plain");
  ::umbp::BatchResolveKeysResponse resolved;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->BatchResolveKeys(&ctx, req, &resolved).ok());
  ASSERT_EQ(resolved.checksum_size(), 2);
  EXPECT_EQ(resolved.checksum(0), (uint64_t{1} << 32) | 0xC0FFEEu);
  EXPECT_EQ(resolved.checksum(1), 0u);  // stored without one
}

// A reader that will read only part of an object asks the peer to check it.
// Only the keys it flags are read; a bad one comes back as a miss.
TEST_F(PeerServiceValidateReadsTest, OwnerVerifyTurnsABadCopyIntoAMiss) {
  Mock(kFirstByTier)->PublishBuffers(1, 0xA1);
  for (const std::string key : {"a", "b", "c"}) {
    auto* backend = Backend(kFirstByTier);
    auto slot = backend->BatchAllocate({{key, 8}})[0];
    ASSERT_TRUE(backend->BatchCommit({{slot.slot_id, key, 7u}})[0].success);
  }
  Stamping(kFirstByTier)->Corrupt("a");
  Stamping(kFirstByTier)->Corrupt("c");

  ::umbp::BatchResolveKeysRequest req;
  for (const char* key : {"a", "b", "c"}) req.add_keys(key);
  req.add_owner_verify(true);
  req.add_owner_verify(true);
  req.add_owner_verify(false);  // a whole-object read: the reader checks
  ::umbp::BatchResolveKeysResponse resolved;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->BatchResolveKeys(&ctx, req, &resolved).ok());
  const auto decoded = DecodeBatchResolveResponse(resolved);
  ASSERT_EQ(decoded.keys.size(), 3u);
  EXPECT_FALSE(decoded.keys[0].found);
  EXPECT_TRUE(decoded.keys[1].found);
  EXPECT_TRUE(decoded.keys[2].found);
  EXPECT_EQ(Stamping(kFirstByTier)->Verified(), (std::vector<std::string>{"a", "b"}));
  EXPECT_FALSE(Backend(kFirstByTier)->Contains("a"));
}

// A reader whose bytes did not match tells the peer, which checks that copy
// and withdraws it if it is the copy that is bad.  Keys not reported are left.
TEST_F(PeerServiceValidateReadsTest, AReportedMismatchIsCheckedByThePeer) {
  Mock(kFirstByTier)->PublishBuffers(1, 0xA1);
  for (const std::string key : {"a", "b"}) {
    auto* backend = Backend(kFirstByTier);
    auto slot = backend->BatchAllocate({{key, 8}})[0];
    ASSERT_TRUE(backend->BatchCommit({{slot.slot_id, key, 9u}})[0].success);
  }
  Stamping(kFirstByTier)->Corrupt("a");

  ::umbp::BatchResolveKeysRequest resolve;
  resolve.add_keys("a");
  resolve.add_keys("b");
  ::umbp::BatchResolveKeysResponse resolved;
  {
    grpc::ClientContext ctx;
    ASSERT_TRUE(stub_->BatchResolveKeys(&ctx, resolve, &resolved).ok());
  }
  ::umbp::ValidateReadsRequest req;
  req.set_release(true);
  for (int i = 0; i < 2; ++i) {
    req.add_keys(resolve.keys(i));
    req.add_backend_id(resolved.backend_id(i));
    req.add_generation(resolved.generation(i));
    req.add_checksum_mismatch(i == 0);
  }
  ::umbp::ValidateReadsResponse resp;
  grpc::ClientContext ctx;
  ASSERT_TRUE(stub_->ValidateReads(&ctx, req, &resp).ok());
  EXPECT_EQ(Stamping(kFirstByTier)->Verified(), std::vector<std::string>{"a"});
  EXPECT_FALSE(Backend(kFirstByTier)->Contains("a"));
  EXPECT_TRUE(Backend(kFirstByTier)->Contains("b"));
  ASSERT_EQ(resp.still_valid_size(), 2);
  EXPECT_FALSE(resp.still_valid(0));  // withdrawn before the answer
  EXPECT_TRUE(resp.still_valid(1));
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
