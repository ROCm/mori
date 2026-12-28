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
// CPU-only tests of the production peer state machine. The injected backend
// uses host bytes; descriptor parsing, slot ownership and peer grants are real.
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "umbp/l1/l1_pool.h"

namespace mori::umbp::l1 {
namespace {
constexpr uint32_t kSlots = 8;
constexpr uint64_t kBytes = 160;
const Layout kLayout{8, {{0, 16}, {128, 4}}};
using Directory = std::map<std::string, std::vector<unsigned char>>;

// L1FBR001 wire descriptor with a nonzero opaque token, a bounded view and a
// test fabric domain. No HIP handle is ever opened by this test backend.
std::string Descriptor(unsigned char token, uint64_t bytes) {
  std::string out = "L1FBR001";
  out.append(64, static_cast<char>(token));
  for (uint64_t field : {bytes, uint64_t{0}, bytes, uint64_t{2}, uint64_t{4}})
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>(field >> (8 * i)));
  out += "test";
  return out;
}

class TestMemory final : public MemoryApi {
 public:
  explicit TestMemory(std::shared_ptr<Directory> directory) : directory_(directory) {}
  bool SupportsFabric() const override { return true; }
  bool Allocate(int, uint64_t, void**, ExportedMemory*, std::string*) override { return false; }
  void Free(int, void*, uint64_t) override { ADD_FAILURE() << "externally owned allocation freed"; }
  bool Import(int, const std::string& handle, uint64_t offset, void** base, void** mapped,
              std::string* error) override {
    if (on_import) on_import();
    if (fail_import || directory_->count(handle) == 0) {
      *error = "injected import failure";
      return false;
    }
    ++imports;
    *mapped = directory_->at(handle).data();
    *base = static_cast<unsigned char*>(*mapped) + offset;
    return true;
  }
  void Unimport(int device, void* mapped) override {
    ++unimports;
    if (on_unimport) on_unimport(device, mapped);
  }
  bool Copy(int, void* dst, int, const void* src, uint64_t bytes, std::string*) override {
    std::memcpy(dst, src, bytes);
    return true;
  }
  bool Synchronize(int, std::string*) override { return true; }
  CopyOutcome CopyBatchTracked(int, const std::vector<Fragment>& fragments) override {
    ++copies;
    last_fragments = fragments;
    if (on_copy) on_copy();
    if (!outcome.ok) return outcome;
    for (const auto& fragment : fragments) std::memcpy(fragment.dst, fragment.src, fragment.bytes);
    return outcome;
  }
  std::atomic<int> imports{0}, unimports{0}, copies{0};
  bool fail_import = false;
  CopyOutcome outcome{true, true, {}};
  std::vector<Fragment> last_fragments;
  std::function<void()> on_copy;
  std::function<void()> on_import;
  std::function<void(int, void*)> on_unimport;

 private:
  std::shared_ptr<Directory> directory_;
};

class LoopPeer final : public PeerApi {
 public:
  explicit LoopPeer(PoolManager* owner) : owner(owner) {}
  PeerProbeResult Probe(const std::string& group, const std::vector<std::string>& keys,
                        const std::vector<uint64_t>& units,
                        const std::string& layout = "") override {
    ++probes;
    if (on_probe) on_probe();
    auto result = owner->Probe(group, keys, units, layout);
    if (on_probe_result) on_probe_result(result);
    return result;
  }
  PeerReadResult AcquireRead(const PeerReadRequest& request) override {
    ++acquires;
    last = request;
    auto result = owner->AcquireRead(request);
    if (on_acquire) on_acquire(result);
    return result;
  }
  PeerReleaseResult ReleaseRead(const std::string& op, const std::string& incarnation,
                                bool drained) override {
    ++releases;
    if (throw_release.exchange(false)) throw std::runtime_error("injected Release exception");
    if (lose_release) return {Status::Error("injected lost Release request"), {}};
    if (restarted) return {Status::Error("owner incarnation changed"), "replacement"};
    return {owner->ReleaseRead(op, incarnation, drained), owner->Incarnation()};
  }
  PeerHoldsResult Holds(const std::string& group, const std::vector<std::string>& keys,
                        const std::vector<uint64_t>& units, const std::string& layout = "",
                        uint64_t generation = 0) override {
    ++holds;
    // The question is answered when it is asked; a test may hold the reply.
    auto result = owner->Holds(group, keys, units, layout, generation);
    while (block_holds) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ++holds_answered;
    return result;
  }
  PeerClaimResult ClaimPrefix(const PeerClaimRequest& request) override {
    return on_claim ? on_claim(request) : owner->ClaimPrefix(request);
  }
  std::function<PeerClaimResult(const PeerClaimRequest&)> on_claim;
  PoolManager* owner;
  std::atomic<int> probes{0}, acquires{0}, releases{0}, holds{0}, holds_answered{0};
  std::atomic<bool> block_holds{false};
  std::atomic<bool> lose_release{false};
  std::atomic<bool> restarted{false};
  std::atomic<bool> throw_release{false};
  PeerReadRequest last;
  std::function<void()> on_probe;
  std::function<void(PeerProbeResult&)> on_probe_result;
  std::function<void(PeerReadResult&)> on_acquire;
};

class L1PeerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // PoolManager now starts a watchdog. Re-exec death tests instead of
    // inheriting its condition variables from a multithreaded parent.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    directory = std::make_shared<Directory>();
    source_api = std::make_shared<TestMemory>(directory);
    dest_api = std::make_shared<TestMemory>(directory);
    source = std::make_unique<PoolManager>(source_api, [this] { return now; });
    dest = std::make_unique<PoolManager>(dest_api);
    peer = std::make_shared<LoopPeer>(source.get());
    dest->ConfigurePeers({peer});
    Attach(*source, "src", 1);
    Attach(*dest, "dst", 2);
  }
  void Attach(PoolManager& manager, const std::string& id, unsigned char token,
              const std::string& group = "g") {
    handles[id] = Descriptor(token, arena_bytes);
    (*directory)[handles[id]] = std::vector<unsigned char>(arena_bytes, 0xDA);
    ASSERT_TRUE(
        manager.Attach(id, group, token, arena_bytes, {handles[id], 0, "hip_fabric"}).status.ok);
    ASSERT_TRUE(manager.BindLayout(id, layout).ok);
    ASSERT_EQ(manager.Open(id).num_slots, layout.num_slots);
  }
  void Fill(const std::string& id, uint32_t slot, unsigned char value) {
    auto& bytes = directory->at(handles[id]);
    for (const auto& region : layout.regions)
      std::memset(bytes.data() + region.offset + slot * region.unit_bytes, value,
                  region.unit_bytes);
  }
  bool Equals(const std::string& id, uint32_t slot, unsigned char value) {
    const auto& bytes = directory->at(handles[id]);
    for (const auto& region : layout.regions)
      for (uint64_t i = 0; i < region.unit_bytes; ++i)
        if (bytes[region.offset + slot * region.unit_bytes + i] != value) return false;
    return true;
  }
  std::vector<uint32_t> Publish(PoolManager& manager, const std::string& id,
                                const std::vector<std::string>& keys, uint64_t stamp = 0) {
    auto slots = manager.Allocate(id, keys.size()).slots;
    EXPECT_EQ(slots.size(), keys.size());
    for (size_t i = 0; i < slots.size(); ++i) {
      Fill(id, slots[i], static_cast<unsigned char>(11 + i));
      EXPECT_TRUE(manager.Apply(id, {{OpKind::kPublish, slots[i], keys[i]}}, stamp).ok);
    }
    return slots;
  }
  FetchOptions Destinations(size_t count) {
    FetchOptions options;
    options.dst_slots = dest->Allocate("dst", count).slots;
    EXPECT_EQ(options.dst_slots.size(), count);
    return options;
  }
  FetchResult Probe(const std::vector<std::string>& keys) {
    FetchOptions options;
    options.probe_only = true;
    return dest->Fetch("dst", keys, options);
  }
  PeerReadRequest Read(const std::string& operation = "op") {
    const auto epoch = source->Probe("g", {}, {16, 4}).read_epoch;
    return {std::to_string(epoch) + ":" + operation, source->Incarnation(), "g", {"a"}, {16, 4}};
  }
  AttachResult AttachPart(uint32_t part, unsigned char token, uint32_t count = 2) {
    const auto handle = Descriptor(token, kBytes);
    directory->emplace(handle, std::vector<unsigned char>(kBytes));
    return dest->Attach("pp", "pp", part, kBytes, {handle, 0, "hip_fabric"}, PartSpec{part, count});
  }
  void CheckConcurrentMultipartDetach(bool fail_unmap);
  std::shared_ptr<Directory> directory;
  PoolManager::Clock::time_point now{};
  Layout layout = kLayout;
  uint64_t arena_bytes = kBytes;
  std::map<std::string, std::string> handles;
  std::shared_ptr<TestMemory> source_api, dest_api;
  std::unique_ptr<PoolManager> source, dest;
  std::shared_ptr<LoopPeer> peer;
};

class AlwaysHitStore final : public BackingStore {
 public:
  bool AddMemory(void*, uint64_t, int, std::string*, const ExternalMemory* = nullptr) override {
    return !refuse_memory;
  }
  void RemoveMemory(void*) override {}
  std::vector<bool> Write(const std::string&, const std::vector<Block>& blocks) override {
    return std::vector<bool>(blocks.size(), true);
  }
  std::vector<bool> Read(const std::string&, const std::vector<Block>& blocks) override {
    ++reads;
    for (const auto& block : blocks)
      for (const auto& fragment : block.fragments)
        std::memset(fragment.address, 91, fragment.bytes);
    return std::vector<bool>(blocks.size(), true);
  }
  std::vector<bool> Contains(const std::string&, const std::vector<std::string>& keys) override {
    return std::vector<bool>(keys.size(), true);
  }
  int reads = 0;
  bool refuse_memory = false;
};

// A PP2 prefill and a single-part decode have the same two named regions.
// Block one CLAIM at a time on the peer side, outside both manager locks.
class L1ClaimFenceTest : public L1PeerTest {
 protected:
  enum class Gate { kBeforeGrant, kAfterGrant, kLostReply, kReject };

  void SetUp() override {
    L1PeerTest::SetUp();
    ASSERT_TRUE(source->Detach("src").ok);
    ASSERT_TRUE(dest->Detach("dst").ok);
    source->ConfigurePeers({std::make_shared<LoopPeer>(dest.get())});
    BackingStoreOptions opts;
    opts.ownership_role = OwnershipRole::kPrefill;
    source->SetBackingStore(std::make_shared<AlwaysHitStore>(), opts);
    opts.ownership_role = OwnershipRole::kDecode;
    opts.ahead = 0.01;  // Less than a slot. Observe the final write directly.
    dest->SetBackingStore(std::make_shared<AlwaysHitStore>(), opts);
    for (uint32_t i = 0; i < 2; i++) {
      const auto handle = Descriptor(3 + i, kBytes);
      (*directory)[handle].assign(kBytes, 0xDA);
      ASSERT_TRUE(
          source->Attach("src", "claims", i, kBytes, {handle, 0, "hip_fabric"}, {i, 2}).status.ok);
      ASSERT_TRUE(source->BindLayout("src", {kSlots, {{0, i ? 4u : 16u, i ? "b" : "a"}}}, i).ok);
    }
    ASSERT_EQ(source->Open("src").num_slots, kSlots);
    layout = {kSlots, {{0, 16, "a"}, {128, 4, "b"}}};
    Attach(*dest, "dst", 2, "claims");
  }

  void TearDown() override {
    Resume();
    dest.reset();
    source.reset();
  }

  void Resume() {
    if (!resumed) proceed.set_value();
    resumed = true;
  }

  void Begin(Gate gate) {
    peer->on_claim = [this, gate](const PeerClaimRequest& r) {
      PeerClaimResult result;
      if (gate == Gate::kAfterGrant || gate == Gate::kLostReply) result = source->ClaimPrefix(r);
      entered.set_value();
      if (proceed.get_future().wait_for(std::chrono::seconds(3)) != std::future_status::ready)
        return PeerClaimResult{Status::Error("test synchronization failed")};
      if (gate == Gate::kBeforeGrant) return source->ClaimPrefix(r);
      if (gate == Gate::kLostReply) throw std::runtime_error("injected lost acknowledgement");
      return result;
    };
    ASSERT_EQ(source->Allocate("src", 1).slots, std::vector<uint32_t>{0});
    ASSERT_TRUE(source
                    ->Apply("src", {{OpKind::kPublish, 0, "a"}, {OpKind::kRelease, 0, ""}}, 1,
                            {{false, "txn", {"a"}}})
                    .ok);
    ASSERT_TRUE(source->Commit("src", 1, 0).ok);
    ASSERT_TRUE(source->Commit("src", 1, 1).ok);
    ASSERT_EQ(dest->Allocate("dst", 3).slots.size(), 3u);
    ASSERT_TRUE(dest->Apply("dst", {{OpKind::kPublish, 0, "a"}}, 1, {{true, "txn", {"a"}}}).ok);
    ASSERT_TRUE(dest->Commit("dst", 1).ok);
    ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(1)), std::future_status::ready);
    // The claimed publication may become cached while the RPC is outstanding.
    ASSERT_TRUE(dest->Apply("dst", {{OpKind::kRelease, 0, ""}}, 1).ok);
  }

  void CheckRemap(Gate gate) {
    ASSERT_NO_FATAL_FAILURE(Begin(gate));
    EXPECT_TRUE(dest->Apply("dst", {{OpKind::kPublish, 2, "x"}, {OpKind::kRelease, 2, ""}}, 1).ok);
    std::promise<void> started;
    auto remap = std::async(std::launch::async, [&] {
      started.set_value();
      return dest->Apply("dst", {{OpKind::kPublish, 1, "a"}, {OpKind::kRelease, 1, ""}}, 2);
    });
    started.get_future().wait();
    EXPECT_EQ(remap.wait_for(std::chrono::milliseconds(15)), std::future_status::timeout);
    // An uncommitted replacement cannot hide the committed original.
    EXPECT_EQ(dest->Probe("claims", {"a"}, {16, 4}, "named-v1:1:a:16;1:b:4;").available, 1u);
    EXPECT_EQ(dest->Stats().front().published_slots, 2u);
    Resume();
    ASSERT_TRUE(remap.get().ok);
    ASSERT_TRUE(dest->Commit("dst", 2).ok);
    const auto state = dest->Stats().front();
    EXPECT_EQ(state.ownership_granted, gate == Gate::kAfterGrant || gate == Gate::kBeforeGrant);
    EXPECT_EQ(state.ownership_uncertain, gate == Gate::kLostReply);
    EXPECT_EQ(state.ownership_denied, gate == Gate::kReject);
    EXPECT_EQ(state.ownership_debt, gate != Gate::kReject);
    // Every slot can be reclaimed. Only one side owes a last-copy write.
    ASSERT_EQ(dest->Allocate("dst", kSlots).slots.size(), kSlots);
    ASSERT_EQ(source->Allocate("src", kSlots).slots.size(), kSlots);
    EXPECT_EQ(dest->Stats().front().written_back_slots, gate != Gate::kReject);
    EXPECT_EQ(source->Stats().front().written_back_slots, gate == Gate::kReject);
    EXPECT_EQ(dest->Stats().front().lost_slots, 0u);
    EXPECT_TRUE(dest->Detach("dst").ok);
  }

  std::promise<void> entered, proceed;
  bool resumed = false;
};

TEST_F(L1ClaimFenceTest, HoldsIndexWhilePValidates) { CheckRemap(Gate::kBeforeGrant); }
TEST_F(L1ClaimFenceTest, HoldsIndexUntilAcceptedReply) { CheckRemap(Gate::kAfterGrant); }
TEST_F(L1ClaimFenceTest, LostReplyStillTransfersTheWriteAndDrainsPins) {
  CheckRemap(Gate::kLostReply);
}
TEST_F(L1ClaimFenceTest, RejectedReplyLeavesPResponsibleAndDrainsPins) {
  CheckRemap(Gate::kReject);
}

TEST_F(L1ClaimFenceTest, CannotEvictAReplacementBeforeTheReply) {
  ASSERT_NO_FATAL_FAILURE(Begin(Gate::kAfterGrant));
  ASSERT_EQ(source->Stats().front().ownership_granted, 1u);
  // Hold no other slot than the one about to be published.
  ASSERT_TRUE(dest->Apply("dst", {{OpKind::kRelease, 2, ""}}, 1).ok);
  std::promise<void> started;
  auto remap = std::async(std::launch::async, [&] {
    started.set_value();
    return dest->Apply("dst", {{OpKind::kPublish, 1, "a"}, {OpKind::kRelease, 1, ""}}, 1);
  });
  started.get_future().wait();
  // Take everything the worker and publisher do not hold, including
  // a cached replacement if it was made visible prematurely.
  const auto status = remap.wait_for(std::chrono::milliseconds(15));
  const size_t free = kSlots - 1 - (status == std::future_status::timeout ? 1 : 0);
  EXPECT_EQ(dest->Allocate("dst", free).slots.size(), free);
  EXPECT_EQ(dest->Probe("claims", {"a"}, {16, 4}, "named-v1:1:a:16;1:b:4;").available, 1u);
  Resume();
  ASSERT_TRUE(remap.get().ok);
  // Before the fix the remap could finish even before Resume. Wait for
  // the worker independently so a missing debt cannot be a timing artifact.
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  while (!dest->Stats().front().ownership_granted && std::chrono::steady_clock::now() < until)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  EXPECT_EQ(dest->Stats().front().ownership_granted, 1u);
  EXPECT_EQ(dest->Stats().front().ownership_debt, 1u);
  EXPECT_EQ(dest->Allocate("dst", kSlots - free).slots.size(), kSlots - free);
  EXPECT_EQ(dest->Stats().front().written_back_slots, 1u);
  EXPECT_TRUE(dest->Detach("dst").ok);
}

TEST_F(L1ClaimFenceTest, SiblingCanPublishTheKeyButMustWaitToResetTheGroup) {
  Attach(*dest, "sibling", 5, "claims");
  ASSERT_NO_FATAL_FAILURE(Begin(Gate::kAfterGrant));
  ASSERT_EQ(dest->Allocate("sibling", 1).slots.size(), 1u);
  EXPECT_TRUE(dest->Apply("sibling", {{OpKind::kPublish, 0, "a"}}, 1).ok);
  std::promise<void> started;
  auto clearing = std::async(std::launch::async, [&] {
    started.set_value();
    return dest->Clear("sibling");
  });
  started.get_future().wait();
  EXPECT_EQ(clearing.wait_for(std::chrono::milliseconds(15)), std::future_status::timeout);
  Resume();
  EXPECT_TRUE(clearing.get().ok);
  uint64_t granted = 0;
  for (const auto& stats : dest->Stats()) granted += stats.ownership_granted;
  EXPECT_EQ(granted, 1u);
  EXPECT_TRUE(dest->Detach("dst").ok);
  EXPECT_TRUE(dest->Detach("sibling").ok);
}

TEST_F(L1ClaimFenceTest, ExpiredRpcCannotSurrenderAnOtherwiseValidPrefill) {
  ASSERT_EQ(source->Allocate("src", 1).slots.size(), 1u);
  ASSERT_TRUE(source
                  ->Apply("src", {{OpKind::kPublish, 0, "a"}, {OpKind::kRelease, 0, ""}}, 1,
                          {{false, "txn", {"a"}}})
                  .ok);
  ASSERT_TRUE(source->Commit("src", 1, 0).ok);
  ASSERT_TRUE(source->Commit("src", 1, 1).ok);
  PeerClaimRequest r{"txn", {"a"}, "claims", "named-v1:1:a:16;1:b:4;", 0, dest->Incarnation()};
  bool checked = false;
  EXPECT_FALSE(source->ClaimPrefix(r, [&] { return checked = true; }).accepted);
  EXPECT_TRUE(checked);
  EXPECT_EQ(source->Stats().front().ownership_granted, 0u);
  EXPECT_EQ(source->Allocate("src", kSlots).slots.size(), kSlots);
  EXPECT_EQ(source->Stats().front().written_back_slots, 1u);
}

TEST_F(L1PeerTest, MultipartFabricDramOnlyReadsEveryPartWhenPeersDisabled) {
  ASSERT_TRUE(dest->Detach("dst").ok);
  auto store = std::make_shared<AlwaysHitStore>();
  dest->SetBackingStore(store);
  const auto attach = [&](uint32_t part) {
    const std::string handle = Descriptor(3 + part, kBytes);
    (*directory)[handle] = std::vector<unsigned char>(kBytes, 0xDA);
    return dest->Attach("pp", "pp-group", part, kBytes, {handle, 0, "hip_fabric"},
                        PartSpec{part, 2});
  };
  dest->SetPeerSource(false);
  ASSERT_TRUE(attach(1).status.ok);  // Owners can arrive out of order.
  ASSERT_TRUE(dest->BindLayout("pp", {kSlots, {{8, 7}}}, 1).ok);
  EXPECT_FALSE(dest->Open("pp").status.ok);
  ASSERT_TRUE(attach(0).status.ok);
  ASSERT_TRUE(dest->BindLayout("pp", kLayout, 0).ok);
  ASSERT_EQ(dest->Open("pp").num_slots, kSlots);
  EXPECT_NO_THROW(dest->SetPeerSource(true));
  dest->SetPeerSource(false);
  FetchOptions options;
  options.dst_slots = dest->Allocate("pp", 1).slots;
  const auto fetched = dest->Fetch("pp", {"key"}, options);
  ASSERT_TRUE(fetched.status.ok) << fetched.status.error;
  ASSERT_EQ(fetched.slots, options.dst_slots);
  const auto slot = fetched.slots[0];
  for (uint32_t part : {0u, 1u}) {
    const auto& bytes = directory->at(Descriptor(3 + part, kBytes));
    const Layout layout = part == 0 ? kLayout : Layout{kSlots, {{8, 7}}};
    for (const auto& region : layout.regions)
      for (uint64_t i = 0; i < region.unit_bytes; ++i)
        EXPECT_EQ(bytes[region.offset + slot * region.unit_bytes + i], 91);
  }
  EXPECT_EQ(peer->probes, 0);
  EXPECT_EQ(store->reads, 1);
  const auto unmapped = dest_api->unimports.load();
  ASSERT_TRUE(dest->Detach("pp").ok);
  EXPECT_EQ(dest_api->unimports, unmapped + 2);
  EXPECT_NO_THROW(dest->SetPeerSource(true));
}

TEST_F(L1PeerTest, FailedPartCleanupRetainsOtherOwnersMappings) {
  dest->SetPeerSource(false);
  auto store = std::make_shared<AlwaysHitStore>();
  dest->SetBackingStore(store);
  for (uint32_t part : {0u, 1u}) {
    const auto handle = Descriptor(3 + part, kBytes);
    (*directory)[handle] = std::vector<unsigned char>(kBytes);
    if (part == 1) {
      store->refuse_memory = true;
      dest_api->on_unimport = [](int, void*) { throw std::runtime_error("unmap failed"); };
    }
    const auto attached =
        dest->Attach("pp", "pp", part, kBytes, {handle, 0, "hip_fabric"}, PartSpec{part, 2});
    EXPECT_EQ(attached.status.ok, part == 0);
    if (part == 1) EXPECT_NE(attached.status.error.find("fabric_strict"), std::string::npos);
  }
  const auto stats = dest->Stats();
  const auto pp =
      std::find_if(stats.begin(), stats.end(), [](const auto& row) { return row.pool_id == "pp"; });
  ASSERT_NE(pp, stats.end());
  EXPECT_EQ(pp->parts, 2u);
  EXPECT_EQ(pp->bytes, 2 * kBytes);
  EXPECT_TRUE(dest->HasPendingCopies());
  EXPECT_FALSE(dest->Detach("pp").ok);
  dest_api->on_unimport = nullptr;
}

TEST_F(L1PeerTest, RemoteHbmPrecedesStoreAndStoreFillsTheRemainingPrefix) {
  ASSERT_TRUE(dest->Detach("dst").ok);
  auto store = std::make_shared<AlwaysHitStore>();
  dest->SetBackingStore(store);
  Attach(*dest, "dst", 2);
  Publish(*source, "src", {"a"});
  auto options = Destinations(2);
  auto result = dest->Fetch("dst", {"a", "store"}, options);
  ASSERT_TRUE(result.status.ok) << result.status.error;
  ASSERT_EQ(result.slots, options.dst_slots);
  EXPECT_TRUE(Equals("dst", result.slots[0], 11));
  EXPECT_TRUE(Equals("dst", result.slots[1], 91));
  EXPECT_EQ(peer->acquires, 1);
  EXPECT_EQ(store->reads, 1);
}

class L1PeerRunTest : public L1PeerTest, public ::testing::WithParamInterface<std::string> {};

TEST_F(L1PeerTest, DisabledPeerSourcesDoNotDiscoverOrGrantRemoteReads) {
  Publish(*source, "src", {"a"});
  dest->SetPeerSource(false);
  EXPECT_EQ(Probe({"a"}).available, 0u);
  EXPECT_EQ(dest->Fetch("dst", {"a"}, Destinations(1)).copied_slots, 0u);
  EXPECT_EQ(peer->probes, 0);
  EXPECT_EQ(peer->acquires, 0);
  source->SetPeerSource(false);
  EXPECT_EQ(source->Probe("g", {"a"}, {16, 4}).available, 0u);
  const auto request = Read();
  EXPECT_EQ(source->AcquireRead(request).available, 0u);
  EXPECT_TRUE(source->ReleaseRead(request.operation_id, source->Incarnation(), true).ok);
}

TEST_F(L1PeerTest, DetachCannotAcknowledgeWhileAnInitialPartIsImporting) {
  std::promise<void> entered, resume;
  auto proceed = resume.get_future().share();
  source_api->on_import = [&] {
    entered.set_value();
    proceed.wait();
  };
  auto attaching = std::async(std::launch::async, [&] {
    return source->Attach("pending", "g", 1, arena_bytes, {handles["src"], 0, "hip_fabric"});
  });
  entered.get_future().wait();
  EXPECT_FALSE(source->Detach("pending").ok);
  resume.set_value();
  ASSERT_TRUE(attaching.get().status.ok);
  source_api->on_import = {};
  EXPECT_TRUE(source->Detach("pending").ok);
}

TEST_F(L1PeerTest, ReplacementAndDetachRejectPendingSiblingThroughCleanup) {
  // Part 1 is importing when part 0 arrives with a different part count.
  bool entered = false;
  dest_api->on_import = [&] {
    if (entered) return;
    entered = true;
    EXPECT_TRUE(AttachPart(0, 3).status.ok);
    EXPECT_FALSE(AttachPart(0, 5).status.ok);
  };
  dest_api->on_unimport = [&](int device, void*) {
    if (device == 1) EXPECT_FALSE(dest->Detach("pp").ok);
  };
  EXPECT_FALSE(AttachPart(1, 4, 3).status.ok);
  dest_api->on_import = {};
  dest_api->on_unimport = {};
  EXPECT_EQ(dest_api->unimports, 1);
  EXPECT_TRUE(AttachPart(0, 5).status.ok);
  EXPECT_EQ(dest_api->unimports, 2);
}

TEST_F(L1PeerTest, FailedConflictingUnmapLeavesTheLivePoolIntact) {
  // The one-part owner finishes binding while a conflicting part is importing.
  bool entered = false;
  dest_api->on_import = [&] {
    if (entered) return;
    entered = true;
    ASSERT_TRUE(AttachPart(0, 3, 1).status.ok);
    ASSERT_TRUE(dest->BindLayout("pp", kLayout).ok);
  };
  dest_api->on_unimport = [](int device, void*) {
    if (device == 1) throw std::runtime_error("unmap failed");
  };
  const auto rejected = AttachPart(1, 4);
  dest_api->on_import = {};
  dest_api->on_unimport = {};
  EXPECT_FALSE(rejected.status.ok);
  EXPECT_NE(rejected.status.error.find("retain allocation"), std::string::npos);
  const auto stats = dest->Stats();
  const auto pp =
      std::find_if(stats.begin(), stats.end(), [](const auto& row) { return row.pool_id == "pp"; });
  ASSERT_NE(pp, stats.end());
  EXPECT_EQ(pp->parts, 1u);
  EXPECT_EQ(pp->bytes, kBytes);
  EXPECT_TRUE(dest->Open("pp").status.ok);
  EXPECT_TRUE(dest->Allocate("pp", 1).status.ok);
  EXPECT_TRUE(dest->Detach("pp").ok);
  EXPECT_TRUE(dest->HasPendingCopies());
}

TEST_F(L1PeerTest, IdleGroupIsACleanPeerMiss) {
  ASSERT_TRUE(source->Detach("src").ok);
  const auto probe = source->Probe("g", {"a"}, {8});
  EXPECT_TRUE(probe.status.ok);
  EXPECT_EQ(probe.available, 0u);
  auto request = Read();
  request.unit_bytes = {8};
  const auto read = source->AcquireRead(request);
  EXPECT_TRUE(read.status.ok);
  EXPECT_EQ(read.available, 0u);
}

TEST_P(L1PeerRunTest, CoalescesOnlyValidatedContiguousRangesInOneDescriptor) {
  const auto& mode = GetParam();
  if (mode == "Unaligned") {
    layout = {kSlots, {{1, 13}, {112, 3}}};
    ASSERT_TRUE(source->BindLayout("src", layout).ok);
    ASSERT_TRUE(dest->BindLayout("dst", layout).ok);
  }
  std::vector<std::string> keys{"a", "b", "c", "d"}, owners(4, "src");
  std::vector<uint32_t> src_slots;
  if (mode == "DifferentHandle") {
    Attach(*source, "src2", 3);
    ASSERT_EQ(source->Allocate("src2", 2).slots.size(), 2u);
    src_slots = Publish(*source, "src", {"a", "b"});
    const auto more = Publish(*source, "src2", {"c", "d"});
    src_slots.insert(src_slots.end(), more.begin(), more.end());
    owners[2] = owners[3] = "src2";
  } else {
    src_slots = Publish(*source, "src", keys);
  }
  auto options = Destinations(kSlots);
  options.dst_slots.resize(keys.size());
  if (mode == "ReversedDestination")
    std::reverse(options.dst_slots.begin(), options.dst_slots.end());
  if (mode == "GappedDestination") options.dst_slots = {0, 2, 4, 6};
  if (mode == "ReversedSource") {
    std::reverse(keys.begin(), keys.end());
    std::reverse(src_slots.begin(), src_slots.end());
  }
  if (mode == "RepeatedSource") {
    std::fill(keys.begin(), keys.end(), keys.front());
    std::fill(src_slots.begin(), src_slots.end(), src_slots.front());
  }
  auto expected = *directory;
  uint64_t bytes = 0;
  for (size_t k = 0; k < keys.size(); ++k) {
    for (const auto& region : layout.regions) {
      std::memcpy(expected[handles["dst"]].data() + region.offset +
                      options.dst_slots[k] * region.unit_bytes,
                  directory->at(handles[owners[k]]).data() + region.offset +
                      src_slots[k] * region.unit_bytes,
                  region.unit_bytes);
      bytes += region.unit_bytes;
    }
  }
  const auto result = dest->Fetch("dst", keys, options);
  EXPECT_TRUE(result.status.ok);
  EXPECT_EQ(result.copied_slots, keys.size());
  EXPECT_EQ(result.copied_bytes, bytes);
  size_t runs = keys.size();
  if (mode == "Contiguous" || mode == "Unaligned") runs = 1;
  if (mode == "DifferentHandle") runs = 2;
  EXPECT_EQ(dest_api->last_fragments.size(), runs * layout.regions.size());
  EXPECT_EQ(*directory, expected);  // Full destination, guards and source bytes.
  EXPECT_EQ(peer->releases, 1);
  EXPECT_EQ(dest_api->imports.load() - dest_api->unimports.load(), 1);  // Own arena remains mapped.
  for (size_t k = 0; k < keys.size(); ++k) {
    EXPECT_TRUE(
        source->Apply(owners[k], {{OpKind::kPublish, src_slots[k], keys[k] + "-changed"}}).ok);
    EXPECT_TRUE(dest->Apply("dst", {{OpKind::kRelease, options.dst_slots[k], ""}}).ok);
  }
}
INSTANTIATE_TEST_SUITE_P(Layouts, L1PeerRunTest,
                         ::testing::Values("Contiguous", "Unaligned", "ReversedDestination",
                                           "GappedDestination", "ReversedSource", "DifferentHandle",
                                           "RepeatedSource"),
                         [](const auto& info) { return info.param; });

TEST_F(L1PeerTest, SourceRequiresCommitAndMatchingGroupAndLayout) {
  Publish(*source, "src", {"a"}, 7);
  EXPECT_EQ(source->Probe("g", {"a"}, {16, 4}).available, 0u);
  EXPECT_EQ(source->AcquireRead(Read()).available, 0u);
  ASSERT_TRUE(source->ReleaseRead(Read("op").operation_id, source->Incarnation(), true).ok);
  EXPECT_TRUE(source->Commit("src", 7).ok);
  EXPECT_EQ(source->Probe("g", {"a"}, {16, 4}).available, 1u);
  EXPECT_EQ(source->Probe("other", {"a"}, {16, 4}).available, 0u);
  EXPECT_FALSE(source->Probe("g", {"a"}, {8, 4}).status.ok);
}

TEST_F(L1PeerTest, ReadGrantsAreIdempotentAndRejectStaleOwnersOrOperationReuse) {
  auto slots = Publish(*source, "src", {"a"});
  const auto request = Read();
  auto invalid = request;
  invalid.expected_incarnation = "stale";
  EXPECT_FALSE(source->AcquireRead(invalid).status.ok);
  EXPECT_FALSE(source->ReleaseRead(request.operation_id, "stale", true).ok);
  auto first = source->AcquireRead(request);
  ASSERT_EQ(first.available, 1u);
  auto replay = source->AcquireRead(request);
  EXPECT_EQ(replay.regions.size(), first.regions.size());
  EXPECT_EQ(replay.handles, first.handles);
  invalid = request;
  invalid.keys = {"b"};
  EXPECT_FALSE(source->AcquireRead(invalid).status.ok);
  EXPECT_FALSE(source->Apply("src", {{OpKind::kPublish, slots[0], "changed"}}).ok);
  EXPECT_FALSE(source->ReleaseRead(request.operation_id, source->Incarnation(), false).ok);
  EXPECT_FALSE(source->Apply("src", {{OpKind::kPublish, slots[0], "changed"}}).ok);
  EXPECT_TRUE(source->ReleaseRead(request.operation_id, source->Incarnation(), true).ok);
  EXPECT_TRUE(source->ReleaseRead(request.operation_id, source->Incarnation(), true).ok);
  EXPECT_TRUE(source->Apply("src", {{OpKind::kPublish, slots[0], "changed"}}).ok);
  EXPECT_FALSE(source->AcquireRead(request).status.ok);
  ASSERT_TRUE(source->Detach("src").ok);
  // Both snapshots own their descriptors after the grant and source pool are gone.
  EXPECT_EQ(first.handles, (std::vector<std::string>{handles["src"]}));
  EXPECT_EQ(replay.handles, first.handles);
  for (const auto& region : replay.regions) EXPECT_EQ(region.handle_index, 0u);
}

TEST_F(L1PeerTest, PeerReadPinsProtectTheUpstreamKeptEvictionList) {
  source->SetEvictionPolicy(1);
  const auto slots = Publish(*source, "src", {"a", "b", "c", "d", "e", "f", "g", "h"});
  for (uint32_t slot : slots) ASSERT_TRUE(source->Apply("src", {{OpKind::kRelease, slot, ""}}).ok);
  // With no spare copies, eviction moves the cached slots to `kept` first.
  ASSERT_EQ(source->Allocate("src", 1).slots, (std::vector<uint32_t>{slots[0]}));
  auto request = Read("kept");
  request.keys = {"b"};
  ASSERT_EQ(source->AcquireRead(request).available, 1u);
  const auto granted = source->Allocate("src", kSlots - 1).slots;
  EXPECT_EQ(granted,
            (std::vector<uint32_t>{slots[2], slots[3], slots[4], slots[5], slots[6], slots[7]}));
  EXPECT_TRUE(Equals("src", slots[1], 12));
  ASSERT_TRUE(source->ReleaseRead(Read("kept").operation_id, source->Incarnation(), true).ok);
  EXPECT_EQ(source->Allocate("src", 1).slots, (std::vector<uint32_t>{slots[1]}));
}

TEST_F(L1PeerTest, DetachWaitsForPeerReadToDrain) {
  Publish(*source, "src", {"a"});
  ASSERT_EQ(source->AcquireRead(Read()).available, 1u);
  auto detach = std::async(std::launch::async, [&] { return source->Detach("src"); });
  EXPECT_EQ(detach.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
  EXPECT_TRUE(source->ReleaseRead(Read("op").operation_id, source->Incarnation(), true).ok);
  EXPECT_TRUE(detach.get().ok);
  EXPECT_EQ(source_api->unimports, 1);
}

TEST_F(L1PeerTest, RetiringMappingDoesNotBlockOtherPoolsOrAcknowledgeItsOwnDetach) {
  Attach(*source, "other", 3);
  Publish(*source, "other", {"a"});
  std::promise<void> unmapping, resume;
  auto resumed = resume.get_future().share();
  std::atomic<bool> first{true};
  source_api->on_unimport = [&](int device, void*) {
    if (device == 1 && first.exchange(false)) {
      unmapping.set_value();
      resumed.wait();
    }
  };
  auto detach = std::async(std::launch::async, [&] { return source->Detach("src"); });
  unmapping.get_future().wait();
  const PeerReadRequest read{"1:while-retiring", source->Incarnation(), "g", {"a"}, {16, 4}};
  auto controls = std::async(std::launch::async, [&] {
    const bool readable = source->Probe("g", {"a"}, {16, 4}).available == 1 &&
                          source->AcquireRead(read).available == 1;
    const bool rejected =
        !source->Attach("src", "g", 1, kBytes, {handles["src"], 0, "hip_fabric"}).status.ok &&
        !source->Detach("src").ok;
    return readable && rejected;
  });
  const bool responsive =
      controls.wait_for(std::chrono::milliseconds(500)) == std::future_status::ready;
  resume.set_value();
  EXPECT_TRUE(detach.get().ok);
  EXPECT_TRUE(controls.get());
  EXPECT_TRUE(responsive);
  source_api->on_unimport = {};
  EXPECT_TRUE(source->ReleaseRead(read.operation_id, read.expected_incarnation, true).ok);
  EXPECT_TRUE(source->Detach("src").ok);
}

void L1PeerTest::CheckConcurrentMultipartDetach(bool fail_unmap) {
  using namespace std::chrono_literals;
  for (uint32_t part : {0u, 1u}) {
    ASSERT_TRUE(AttachPart(part, 3 + part).status.ok);
    ASSERT_TRUE(dest->BindLayout("pp", kLayout, part).ok);
  }
  ASSERT_TRUE(dest->Open("pp").status.ok);

  // Hold the last unmap open while another PP runner detaches the same pool.
  std::promise<void> unmapping, joining, resume;
  dest_api->on_unimport = [&](int device, void*) {
    if (device != 1) return;
    unmapping.set_value();
    EXPECT_EQ(resume.get_future().wait_for(1s), std::future_status::ready);
    if (fail_unmap) throw std::runtime_error("second part unmap failed");
  };
  auto detach = std::async(std::launch::async, [&] { return dest->Detach("pp"); });
  EXPECT_EQ(unmapping.get_future().wait_for(2s), std::future_status::ready);
  auto duplicate = std::async(std::launch::async, [&] {
    joining.set_value();
    return dest->Detach("pp");
  });
  joining.get_future().wait();
  EXPECT_EQ(duplicate.wait_for(50ms), std::future_status::timeout);
  EXPECT_TRUE(dest->Open("dst").status.ok);
  EXPECT_FALSE(dest->Open("pp").status.ok);
  EXPECT_FALSE(AttachPart(0, 3).status.ok);

  resume.set_value();
  EXPECT_EQ(detach.get().ok, !fail_unmap);
  EXPECT_EQ(duplicate.wait_for(500ms), std::future_status::ready);
  EXPECT_EQ(duplicate.get().ok, !fail_unmap);
  dest_api->on_unimport = {};
  EXPECT_EQ(dest->Detach("pp").ok, !fail_unmap);
  EXPECT_EQ(dest_api->unimports, 2);
  EXPECT_EQ(dest->HasPendingCopies(), fail_unmap);
  if (fail_unmap) EXPECT_FALSE(AttachPart(0, 3).status.ok);
}

TEST_F(L1PeerTest, ConcurrentMultipartDetachWaitsForEveryUnmap) {
  CheckConcurrentMultipartDetach(false);
}

TEST_F(L1PeerTest, ConcurrentMultipartDetachRetainsQuarantineOnUnmapFailure) {
  // A failed unmap deliberately retains the mapping until process exit.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(([&] {
                CheckConcurrentMultipartDetach(true);
                _exit(::testing::Test::HasFailure() ? 1 : 0);
              }()),
              ::testing::ExitedWithCode(0), "");
}

TEST_F(L1PeerTest, UnimportExceptionCannotAcknowledgeDetachOrPermitReuse) {
  // PoolManager owns a watchdog thread; reconstruct it after exec, never fork it.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(
      ([&] {
        Attach(*source, "idle", 3);  // Its destructor must also contain an Unimport exception.
        source_api->on_unimport = [](int, void*) { throw std::runtime_error(""); };
        const bool rejected =
            !source->Detach("src").ok && !source->Open("src").status.ok &&
            !source->Detach("src").ok &&
            !source->Attach("src", "g", 1, kBytes, {handles["src"], 0, "hip_fabric"}).status.ok;
        source.reset();
        _exit(rejected && source_api->unimports == 2 ? 0 : 1);
      }()),
      ::testing::ExitedWithCode(0), "");
}

TEST_F(L1PeerTest, AdmissionEpochReclaimsReceiptsAndRefreshesHintsButNeverActivePins) {
  Publish(*source, "src", {"a"});
  const auto active = Read("active"), late = Read("late"), delayed = Read("delayed");
  ASSERT_EQ(source->AcquireRead(active).available, 1u);
  ASSERT_TRUE(source->ReleaseRead(late.operation_id, source->Incarnation(), true).ok);
  EXPECT_FALSE(source->AcquireRead(late).status.ok);
  for (size_t i = 2; i < 65536; ++i)
    ASSERT_TRUE(source->ReleaseRead("1:" + std::to_string(i), source->Incarnation(), true).ok);
  EXPECT_FALSE(source->AcquireRead(delayed).status.ok);
  ASSERT_EQ(Probe({"a"}).available, 1u);

  now += std::chrono::seconds(61);
  EXPECT_FALSE(source->AcquireRead(active).status.ok);
  EXPECT_FALSE(source->AcquireRead(late).status.ok);
  EXPECT_FALSE(source->AcquireRead(delayed).status.ok);
  EXPECT_TRUE(source->ReleaseRead(late.operation_id, source->Incarnation(), true).ok);
  EXPECT_EQ(dest->Fetch("dst", {"a"}, Destinations(1)).copied_slots, 1u);
  EXPECT_EQ(peer->probes, 2);
  EXPECT_EQ(peer->acquires, 2);
  EXPECT_EQ(peer->last.operation_id.substr(0, 2), "2:");
  // New reads work after reclamation, but the old active grant still owns its pin.
  EXPECT_FALSE(source->Apply("src", {{OpKind::kPublish, 0, "changed"}}).ok);
  EXPECT_TRUE(source->ReleaseRead(active.operation_id, source->Incarnation(), true).ok);
  EXPECT_TRUE(source->Apply("src", {{OpKind::kPublish, 0, "changed"}}).ok);
}

TEST_F(L1PeerTest, RejectsDuplicateDestinationBeforeAcquire) {
  Publish(*source, "src", {"a", "b"});
  auto options = Destinations(1);
  options.dst_slots.push_back(options.dst_slots[0]);
  EXPECT_FALSE(dest->Fetch("dst", {"a", "b"}, options).status.ok);
  EXPECT_EQ(peer->acquires, 0);
  EXPECT_EQ(dest_api->copies, 0);
}

TEST_F(L1PeerTest, DestinationCannotBeReusedWhileCopyIsRunning) {
  Publish(*source, "src", {"a"});
  auto options = Destinations(1);
  std::promise<void> started, finish;
  auto gate = finish.get_future().share();
  dest_api->on_copy = [&] {
    started.set_value();
    gate.wait();
  };
  auto result = std::async(std::launch::async, [&] { return dest->Fetch("dst", {"a"}, options); });
  started.get_future().wait();
  EXPECT_FALSE(dest->Apply("dst", {{OpKind::kRelease, options.dst_slots[0], ""}}).ok);
  EXPECT_FALSE(dest->Apply("dst", {{OpKind::kPublish, options.dst_slots[0], "other"}}).ok);
  EXPECT_EQ(dest->Fetch("dst", {"a"}, options).copied_slots, 0u);
  finish.set_value();
  EXPECT_EQ(result.get().copied_slots, 1u);
  EXPECT_TRUE(dest->Apply("dst", {{OpKind::kRelease, options.dst_slots[0], ""}}).ok);
}

TEST_F(L1PeerTest, IndexedDestinationCannotBeOverwrittenLocallyOrDuringRemoteProbe) {
  Publish(*source, "src", {"a"});
  Attach(*source, "local", 3);
  FetchOptions local;
  local.dst_slots = Publish(*source, "local", {"old"});
  EXPECT_FALSE(source->Fetch("local", {"a"}, local).status.ok);
  EXPECT_EQ(source_api->copies, 0);  // FABRIC guard also applies without outgoing peers.
  auto options = Destinations(1);
  peer->on_probe = [&] {
    Fill("dst", options.dst_slots[0], 77);
    EXPECT_TRUE(dest->Apply("dst", {{OpKind::kPublish, options.dst_slots[0], "old"}}).ok);
  };
  EXPECT_EQ(dest->Fetch("dst", {"a"}, options).copied_slots, 0u);
  EXPECT_TRUE(Equals("dst", options.dst_slots[0], 77));
  EXPECT_EQ(peer->acquires, 0);
}

TEST_F(L1PeerTest, StopsAfterFirstValidFullPeerButContinuesShortOrFailedProbes) {
  auto second = std::make_shared<LoopPeer>(source.get());
  auto tail = std::make_shared<LoopPeer>(source.get());
  ASSERT_TRUE(dest->Detach("dst").ok);
  dest->ConfigurePeers({peer, second, tail});
  Attach(*dest, "dst", 2);
  Publish(*source, "src", {"a", "b"});
  const auto options = Destinations(2);
  for (int mode : {0, 1, 2}) {  // Full hit, partial prefix, failed reply claiming a full hit.
    SCOPED_TRACE(mode);
    peer->on_probe_result = [mode](PeerProbeResult& result) {
      if (mode == 1) result.available = 1;
      if (mode == 2) result.status = Status::Error("injected Probe failure");
    };
    for (bool with_hint : {false, true}) {
      SCOPED_TRACE(with_hint);
      const int first_probes = peer->probes, second_probes = second->probes;
      const int first_acquires = peer->acquires, second_acquires = second->acquires;
      const int first_releases = peer->releases, second_releases = second->releases;
      if (with_hint) {
        ASSERT_EQ(Probe({"a", "b"}).available, 2u);
      }
      const auto fetched = dest->Fetch("dst", {"a", "b"}, options);
      EXPECT_TRUE(fetched.status.ok);
      EXPECT_FALSE(fetched.completion_unknown);
      EXPECT_EQ(fetched.copied_slots, 2u);
      EXPECT_EQ(peer->probes - first_probes, 1);
      EXPECT_EQ(second->probes - second_probes, mode == 0 ? 0 : 1);
      EXPECT_EQ(tail->probes, 0);
      EXPECT_EQ(peer->acquires - first_acquires, mode == 0 ? 1 : 0);
      EXPECT_EQ(second->acquires - second_acquires, mode == 0 ? 0 : 1);
      EXPECT_EQ(peer->releases - first_releases, mode == 0 ? 1 : 0);
      EXPECT_EQ(second->releases - second_releases, mode == 0 ? 0 : 1);
      EXPECT_TRUE(Equals("dst", options.dst_slots[0], 11));
      EXPECT_TRUE(Equals("dst", options.dst_slots[1], 12));
    }
  }
  EXPECT_TRUE(source->Detach("src").ok);
  EXPECT_TRUE(dest->Detach("dst").ok);
}

TEST_F(L1PeerTest, PartialPeerProbeIgnoresDestinationSlots) {
  Publish(*source, "src", {"a", "b"});
  const std::vector<std::string> keys{"a", "b", "missing"};
  auto options = Destinations(1);
  EXPECT_FALSE(dest->Fetch("dst", keys, options).status.ok);
  options.probe_only = true;
  const auto hit = dest->Fetch("dst", keys, options);
  ASSERT_TRUE(hit.status.ok) << hit.status.error;
  EXPECT_EQ(hit.available, 2u);
  EXPECT_TRUE(hit.slots.empty());
  EXPECT_EQ(peer->acquires, 0);
}

TEST_F(L1PeerTest, ProbeHintCoversOnlyItsProvedPrefix) {
  Publish(*source, "src", {"a", "b"});
  const auto options = Destinations(2);
  EXPECT_EQ(Probe({"a", "b", "missing"}).available, 2u);
  EXPECT_EQ(dest->Fetch("dst", {"a"}, options).copied_slots, 1u);
  EXPECT_EQ(peer->probes, 1);  // A caller may shorten the proved prefix.
  EXPECT_EQ(Probe({"a", "missing", "b"}).available, 1u);
  EXPECT_EQ(dest->Fetch("dst", {"a", "b"}, options).copied_slots, 2u);
  EXPECT_EQ(peer->probes, 3);  // Neither truncate nor cache past the first hole.
  EXPECT_TRUE(Equals("dst", options.dst_slots[0], 11));
  EXPECT_TRUE(Equals("dst", options.dst_slots[1], 12));
}

TEST_F(L1PeerTest, ProbeHintRediscoversRestartedOwner) {
  Publish(*source, "src", {"a"});
  ASSERT_EQ(Probe({"a"}).available, 1u);
  ASSERT_TRUE(source->Detach("src").ok);
  source = std::make_unique<PoolManager>(source_api);
  peer->owner = source.get();
  Attach(*source, "src", 1);
  Publish(*source, "src", {"a"});
  const auto options = Destinations(1);
  EXPECT_EQ(dest->Fetch("dst", {"a"}, options).copied_slots, 1u);
  EXPECT_EQ(peer->probes, 2);
  EXPECT_EQ(peer->acquires, 2);
  EXPECT_EQ(peer->releases, 1);  // The rejected old incarnation created no grant.
  EXPECT_TRUE(Equals("dst", options.dst_slots[0], 11));
  EXPECT_TRUE(source->Detach("src").ok);
}

class L1PeerHintTest : public L1PeerTest,
                       public ::testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(L1PeerHintTest, StaleOwnerRetriesOnlyAfterConfirmedRelease) {
  const auto [rebind, lose_release] = GetParam();
  PoolManager other(source_api);
  auto other_peer = std::make_shared<LoopPeer>(&other);
  ASSERT_TRUE(dest->Detach("dst").ok);
  dest->ConfigurePeers({peer, other_peer});
  Attach(*dest, "dst", 2);
  Attach(other, "other", 3);
  Publish(*source, "src", {"a", "b"});
  Publish(other, "other", {"a", "b"});
  ASSERT_EQ(Probe({"a", "b"}).available, 2u);
  if (rebind) {
    const auto incarnation = source->Incarnation();
    ASSERT_TRUE(source->BindLayout("src", Layout{8, {{0, 8}, {64, 12}}}).ok);
    EXPECT_EQ(source->Incarnation(), incarnation);
  } else {
    ASSERT_TRUE(source->Apply("src", {{OpKind::kPublish, 1, "gone"}}).ok);
  }
  peer->lose_release = lose_release;
  const auto options = Destinations(2);
  EXPECT_EQ(dest->Fetch("dst", {"a", "b"}, options).copied_slots, lose_release ? 0u : 2u);
  EXPECT_EQ(peer->probes, lose_release ? 1 : 2);
  EXPECT_EQ(peer->acquires, 1);
  EXPECT_GE(peer->releases, 1);
  EXPECT_EQ(other_peer->acquires, lose_release ? 0 : 1);
  EXPECT_EQ(dest_api->copies, lose_release ? 0 : 1);
  EXPECT_TRUE(Equals("dst", options.dst_slots[0], lose_release ? 0xDA : 11));
  EXPECT_TRUE(Equals("dst", options.dst_slots[1], lose_release ? 0xDA : 12));
  if (!rebind)
    EXPECT_EQ(source->Apply("src", {{OpKind::kPublish, 0, "changed"}}).ok, !lose_release);
  EXPECT_TRUE(source->ReleaseRead(peer->last.operation_id, source->Incarnation(), true).ok);
  peer->lose_release = false;
  EXPECT_TRUE(source->Detach("src").ok);
  EXPECT_TRUE(other.Detach("other").ok);
  EXPECT_TRUE(dest->Detach("dst").ok);
}
INSTANTIATE_TEST_SUITE_P(Release, L1PeerHintTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()));

class L1PeerFetchTest : public L1PeerTest {
 protected:
  void SetUp() override {
    layout = {300, {{0, 16}, {300 * 16 + 16, 4}}};
    arena_bytes = 300 * 20 + 32;
    L1PeerTest::SetUp();
    for (uint32_t i = 0; i < layout.num_slots; ++i) keys.push_back(std::to_string(i));
    Publish(*source, "src", keys);
    options = Destinations(keys.size());
  }
  void ExpectPrefix(const FetchResult& result, size_t count) {
    EXPECT_TRUE(result.status.ok);
    EXPECT_FALSE(result.completion_unknown);
    EXPECT_EQ(result.slots, (std::vector<uint32_t>(options.dst_slots.begin(),
                                                   options.dst_slots.begin() + count)));
    EXPECT_EQ(result.copied_slots, count);
    EXPECT_EQ(result.copied_bytes, count * 20);
    std::vector<unsigned char> expected(arena_bytes, 0xDA);
    for (const auto& region : layout.regions)
      std::memcpy(expected.data() + region.offset,
                  directory->at(handles["src"]).data() + region.offset, count * region.unit_bytes);
    EXPECT_EQ(directory->at(handles["dst"]),
              expected);  // Full payload, untouched suffix and guards.
  }
  std::vector<std::string> keys;
  FetchOptions options;
};

class L1PeerPrefixTest : public L1PeerFetchTest,
                         public ::testing::WithParamInterface<std::tuple<size_t, size_t>> {};

TEST_P(L1PeerPrefixTest, FetchAndProbeContinueUntilTheFirstMissingKey) {
  const auto [count, local] = GetParam();
  if (local) {
    Attach(*dest, "local", 3);
    Publish(*dest, "local", {keys.begin(), keys.begin() + local});
  }
  if (count < keys.size())
    ASSERT_TRUE(source->Apply("src", {{OpKind::kPublish, uint32_t(count), "hole"}}).ok);
  EXPECT_EQ(Probe(keys).available, count);
  EXPECT_EQ(peer->acquires, 0);
  peer->on_acquire = [&](PeerReadResult&) {
    EXPECT_LE(peer->last.keys.size(), 128u);
    EXPECT_EQ(peer->releases, peer->acquires - 1);
  };
  ExpectPrefix(dest->Fetch("dst", keys, options), count);
  EXPECT_EQ(peer->acquires, (count - local + 127) / 128);
  EXPECT_EQ(peer->probes, 2 * peer->acquires - 1);
  EXPECT_EQ(peer->releases, peer->acquires);
  EXPECT_EQ(dest_api->imports.load() - dest_api->unimports.load(), local ? 2 : 1);
  EXPECT_EQ(dest->Probe("g", {keys[local]}, {16, 4}).available, 0u);  // Caller still owns Publish.
  EXPECT_TRUE(source->Detach("src").ok);
  EXPECT_TRUE(dest->Detach("dst").ok);
}
INSTANTIATE_TEST_SUITE_P(Prefixes, L1PeerPrefixTest,
                         ::testing::Values(std::make_tuple(300u, 0u), std::make_tuple(200u, 0u),
                                           std::make_tuple(300u, 17u)));

class L1PeerFailureTest : public L1PeerFetchTest,
                          public ::testing::WithParamInterface<std::string> {};

TEST_P(L1PeerFailureTest, LaterWindowFailureReleasesPinsAndWritersForRetry) {
  const auto& fault = GetParam();
  peer->on_acquire = [&](PeerReadResult& read) {
    if (peer->acquires != 2) return;
    if (fault == "AcquireReply") read.status = Status::Error("injected lost Acquire reply");
    if (fault == "Import") dest_api->fail_import = true;
    if (fault == "DrainedCopy") dest_api->outcome = {false, true, "injected drained failure"};
    if (fault == "WrongUnit") ++read.regions.back().bytes;
    if (fault == "OutOfRange") read.regions.back().offset = UINT64_MAX;
    if (fault == "HandleIndex") read.regions.back().handle_index = read.handles.size();
    if (fault == "Descriptor") read.handles.back()[0] = '!';
  };
  ExpectPrefix(dest->Fetch("dst", keys, options), 128);
  EXPECT_EQ(peer->acquires, 2);
  EXPECT_EQ(peer->releases, 2);
  EXPECT_EQ(dest_api->imports.load() - dest_api->unimports.load(), 1);
  EXPECT_TRUE(source->Apply("src", {{OpKind::kPublish, 128, "changed"}}).ok);
  ASSERT_TRUE(source->Apply("src", {{OpKind::kPublish, 128, keys[128]}}).ok);
  peer->on_acquire = {};
  dest_api->fail_import = false;
  dest_api->outcome = {true, true, {}};
  ExpectPrefix(dest->Fetch("dst", keys, options), keys.size());
  EXPECT_TRUE(source->Detach("src").ok);
  EXPECT_TRUE(dest->Detach("dst").ok);
}
INSTANTIATE_TEST_SUITE_P(Failures, L1PeerFailureTest,
                         ::testing::Values("Import", "AcquireReply", "DrainedCopy", "WrongUnit",
                                           "OutOfRange", "HandleIndex", "Descriptor"),
                         [](const auto& info) { return info.param; });

TEST_F(L1PeerFetchTest, LostReleaseRetriesAfterReturningCompletedPrefix) {
  ASSERT_EQ(Probe(keys).available, keys.size());
  peer->lose_release = true;
  peer->throw_release =
      true;  // The initial attempt deterministically exercises exception handling.
  ExpectPrefix(dest->Fetch("dst", keys, options), 128);
  EXPECT_EQ(peer->acquires, 1);
  EXPECT_GE(peer->releases, 1);
  EXPECT_FALSE(source->Apply("src", {{OpKind::kPublish, 0, "changed"}}).ok);
  EXPECT_TRUE(source->Apply("src", {{OpKind::kPublish, 128, "unread"}}).ok);
  EXPECT_TRUE(dest->Apply("dst", {{OpKind::kPublish, options.dst_slots[0], keys[0]}}).ok);
  peer->lose_release = false;
  EXPECT_TRUE(source->Detach("src").ok);  // Only the background retry can drain the pin.
  EXPECT_GE(peer->releases, 2);
}

TEST_F(L1PeerTest, FullReleaseQueueDoesNotAcquireAnUntrackedRead) {
  Publish(*source, "src", {"a"});
  const auto options = Destinations(1);
  peer->lose_release = true;
  for (size_t i = 0; i < 1024; ++i) ASSERT_EQ(dest->Fetch("dst", {"a"}, options).copied_slots, 1u);
  EXPECT_EQ(dest->Fetch("dst", {"a"}, options).copied_slots, 0u);
  EXPECT_EQ(peer->acquires, 1024);
  peer->lose_release = false;
  EXPECT_TRUE(source->Detach("src").ok);
}

TEST_F(L1PeerTest, ConfirmedOwnerRestartStopsReleaseRetries) {
  Publish(*source, "src", {"a"});
  peer->lose_release = true;
  ASSERT_EQ(dest->Fetch("dst", {"a"}, Destinations(1)).copied_slots, 1u);
  peer->restarted = true;
  peer->lose_release = false;
  const auto started = std::chrono::steady_clock::now();
  dest.reset();  // The acknowledged new incarnation drains the pending queue.
  EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(1));
  EXPECT_GE(peer->releases, 2);
  // The mock keeps the old manager alive; explicitly drain that old incarnation.
  EXPECT_TRUE(source->ReleaseRead(peer->last.operation_id, source->Incarnation(), true).ok);
}

TEST_F(L1PeerFetchTest, UnknownLaterCompletionRetainsCurrentGrantAndQuarantines) {
  // Intentional retention needs child-process teardown; no GPU is involved.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  for (bool unimport_failure : {false, true}) {
    SCOPED_TRACE(unimport_failure);
    EXPECT_EXIT(([&] {
                  dest_api->on_copy = [&] {
                    if (!unimport_failure && dest_api->copies == 2)
                      dest_api->outcome = {false, false, "injected unknown completion"};
                  };
                  dest_api->on_unimport = [&](int, void* mapped) {
                    if (unimport_failure && dest_api->copies == 2 &&
                        mapped == directory->at(handles["src"]).data())
                      throw std::runtime_error("injected remote unimport failure");
                  };
                  const auto result = dest->Fetch("dst", keys, options);
                  const bool ok =
                      !result.status.ok && result.completion_unknown && result.slots.empty() &&
                      peer->acquires == 2 && peer->releases == 1 &&
                      dest_api->unimports == (unimport_failure ? 2 : 1) && dest_api->imports == 3 &&
                      !dest->Detach("dst").ok && !dest->Allocate("dst", 1).status.ok &&
                      !dest->Apply("dst", {{OpKind::kRelease, options.dst_slots[128], ""}}).ok &&
                      source->Apply("src", {{OpKind::kPublish, 0, "released"}}).ok &&
                      !source->Apply("src", {{OpKind::kPublish, 128, "pinned"}}).ok;
                  _exit(ok ? 0 : 1);
                }()),
                ::testing::ExitedWithCode(0), "");
  }
}

TEST(L1MultipartPeer, CanonicalM3ShapeCopiesAcrossPartitionsAndBoundedWindows) {
  for (uint32_t src_parts : {1u, 4u}) {
    for (uint32_t dst_parts : {1u, 4u}) {
      auto directory = std::make_shared<Directory>();
      auto src_api = std::make_shared<TestMemory>(directory);
      auto dst_api = std::make_shared<TestMemory>(directory);
      PoolManager source(src_api), dest(dst_api);
      auto peer = std::make_shared<LoopPeer>(&source);
      dest.ConfigurePeers({peer});
      constexpr uint32_t slots = 40, count = 36;
      std::vector<Layout> src(src_parts), dst(dst_parts);
      std::vector<std::string> src_handles(src_parts), dst_handles(dst_parts);
      const auto bring = [&](PoolManager& manager, const std::string& id,
                             std::vector<Layout>& layouts, std::vector<std::string>& handles,
                             int token, bool reverse) {
        for (uint32_t i = 0; i < 380; ++i) {
          const uint32_t logical = reverse ? 379 - i : i;
          const uint32_t part = layouts.size() == 1 ? 0 : std::min(i / 102, 3u);
          auto& layout = layouts[part];
          layout.num_slots = slots;
          const auto offset =
              layout.regions.empty()
                  ? 8
                  : layout.regions.back().offset + slots * layout.regions.back().unit_bytes + 8;
          layout.regions.push_back(
              {offset, 4 * (1 + logical % 3), "field-" + std::to_string(logical)});
        }
        for (uint32_t part = layouts.size(); part-- > 0;) {
          const auto& last = layouts[part].regions.back();
          const auto bytes = last.offset + slots * last.unit_bytes + 8;
          handles[part] = Descriptor(token + part, bytes);
          (*directory)[handles[part]] = std::vector<unsigned char>(bytes, 0xDA);
          ASSERT_TRUE(manager
                          .Attach(id, "m3", part, bytes, {handles[part], 0, "hip_fabric"},
                                  {part, static_cast<uint32_t>(layouts.size())})
                          .status.ok);
          auto bound = manager.BindLayout(id, layouts[part], part);
          ASSERT_TRUE(bound.ok) << bound.error;
        }
        ASSERT_EQ(manager.Open(id).num_slots, slots);
      };
      bring(source, "src", src, src_handles, 1, false);
      bring(dest, "dst", dst, dst_handles, 10, true);
      const auto held = source.Allocate("src", count).slots;
      std::vector<std::string> keys;
      for (uint32_t k = 0; k < count; ++k) {
        keys.push_back("prefix-" + std::to_string(k));
        for (uint32_t p = 0; p < src.size(); ++p)
          for (const auto& r : src[p].regions)
            std::memset(directory->at(src_handles[p]).data() + r.offset + held[k] * r.unit_bytes,
                        (std::stoi(r.identity.substr(6)) + k * 17) % 251, r.unit_bytes);
        ASSERT_TRUE(source.Apply("src", {{OpKind::kPublish, held[k], keys.back()}}, 100).ok);
      }
      for (uint32_t p = 0; p + 1 < src.size(); ++p) ASSERT_TRUE(source.Commit("src", 100, p).ok);
      FetchOptions probe;
      probe.probe_only = true;
      EXPECT_EQ(dest.Fetch("dst", keys, probe).available, 0u);
      ASSERT_TRUE(source.Commit("src", 100, src.size() - 1).ok);
      EXPECT_EQ(dest.Fetch("dst", keys, probe).available, count);
      FetchOptions options;
      options.dst_slots = dest.Allocate("dst", count).slots;
      peer->on_acquire = [&](PeerReadResult& read) {
        EXPECT_LE(read.regions.size(), 8192u);
        EXPECT_FALSE(read.layout.empty());
        EXPECT_EQ(read.handles.size(), src_parts);
      };
      auto got = dest.Fetch("dst", keys, options);
      ASSERT_TRUE(got.status.ok) << got.status.error;
      ASSERT_EQ(got.slots, options.dst_slots);
      EXPECT_EQ(peer->acquires, 2);  // 380 regions: at most 21 keys per grant.
      EXPECT_EQ(peer->releases, 2);
      uint64_t payload = 0;
      for (uint32_t p = 0; p < dst.size(); ++p) {
        auto expected = std::vector<unsigned char>(directory->at(dst_handles[p]).size(), 0xDA);
        for (const auto& r : dst[p].regions) {
          for (uint32_t k = 0; k < count; ++k)
            std::memset(expected.data() + r.offset + got.slots[k] * r.unit_bytes,
                        (std::stoi(r.identity.substr(6)) + k * 17) % 251, r.unit_bytes);
          payload += count * r.unit_bytes;
        }
        EXPECT_EQ(directory->at(dst_handles[p]), expected);
      }
      EXPECT_EQ(got.copied_bytes, payload);
      EXPECT_EQ(dst_api->imports - dst_api->unimports, dst_parts);
      EXPECT_TRUE(source.Detach("src").ok);
      EXPECT_TRUE(dest.Detach("dst").ok);
    }
  }
}

TEST_F(L1PeerTest, NamedShapeMustBeEchoedAndCannotAliasLegacyEqualSizedFields) {
  ASSERT_TRUE(source->Detach("src").ok);
  ASSERT_TRUE(dest->Detach("dst").ok);
  layout = {8, {{0, 16, "K"}, {128, 4, "V"}}};
  Attach(*source, "src", 1, "named");
  Attach(*dest, "dst", 2, "named");
  Publish(*source, "src", {"a"});
  EXPECT_FALSE(source->Probe("named", {"a"}, {16, 4}).status.ok);
  peer->on_probe_result = [](PeerProbeResult& result) { result.layout.clear(); };
  EXPECT_EQ(Probe({"a"}).available, 0u);  // An older endpoint cannot silently accept this schema.
  EXPECT_EQ(peer->acquires, 0);
  peer->on_probe_result = {};
  peer->on_acquire = [](PeerReadResult& result) { result.layout.clear(); };
  auto got = dest->Fetch("dst", {"a"}, Destinations(1));
  EXPECT_TRUE(got.slots.empty());
  EXPECT_EQ(dest_api->copies, 0);
  EXPECT_EQ(peer->releases, 1);
  EXPECT_TRUE(source->Detach("src").ok);
}

TEST_F(L1PeerTest, MultipartFailureNeverPublishesPartiallyCopiedSlots) {
  ASSERT_TRUE(source->Detach("src").ok);
  layout = {8, {{0, 16, "K"}, {128, 4, "V"}}};
  Attach(*source, "src", 1, "named");
  ASSERT_TRUE(dest->Detach("dst").ok);
  for (uint32_t p = 0; p < 2; ++p) {
    auto handle = Descriptor(4 + p, kBytes);
    (*directory)[handle] = std::vector<unsigned char>(kBytes, 0xDA);
    ASSERT_TRUE(
        dest->Attach("dst", "named", p, kBytes, {handle, 0, "hip_fabric"}, {p, 2}).status.ok);
    ASSERT_TRUE(dest->BindLayout("dst", {8, {{0, p == 0 ? 16u : 4u, p == 0 ? "K" : "V"}}}, p).ok);
  }
  ASSERT_TRUE(dest->Open("dst").status.ok);
  Publish(*source, "src", {"a"});
  const auto options = Destinations(1);
  // A failure on the second GPU retains the first GPU's mapping too until
  // all submitted writes are known complete. Child teardown is host-only.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(([&] {
                dest_api->on_copy = [&] {
                  if (dest_api->copies == 2)
                    dest_api->outcome = {false, false, "second GPU unknown"};
                };
                const auto got = dest->Fetch("dst", {"a"}, options);
                const bool retained = got.completion_unknown && got.slots.empty() &&
                                      !got.status.ok && peer->releases == 0 &&
                                      dest_api->unimports == 1 && !dest->Detach("dst").ok &&
                                      !source->Apply("src", {{OpKind::kPublish, 0, "changed"}}).ok;
                _exit(retained ? 0 : 1);
              }()),
              ::testing::ExitedWithCode(0), "");
  dest_api->on_copy = [&] {
    if (dest_api->copies == 2) dest_api->outcome = {false, true, "second device failed, drained"};
  };
  const auto failed = dest->Fetch("dst", {"a"}, options);
  EXPECT_TRUE(failed.slots.empty());
  EXPECT_FALSE(failed.completion_unknown);
  EXPECT_EQ(peer->releases, 1);
  dest_api->outcome = {true, true, {}};
  dest_api->on_copy = {};
  EXPECT_EQ(dest->Fetch("dst", {"a"}, options).slots, options.dst_slots);
  EXPECT_TRUE(source->Detach("src").ok);
  EXPECT_TRUE(dest->Detach("dst").ok);
}
void RunOnce(std::function<void()>& hook) {
  auto action = std::move(hook);
  hook = {};
  if (action) std::async(std::launch::async, std::move(action)).get();
}

class CallbackStore final : public BackingStore {
 public:
  bool AddMemory(void*, uint64_t, int, std::string*, const ExternalMemory* = nullptr) override {
    return true;
  }
  void RemoveMemory(void*) override {}
  std::vector<bool> Write(const std::string&, const std::vector<Block>& blocks) override {
    for (const auto& block : blocks)
      for (const auto& fragment : block.fragments) {
        const auto* bytes = static_cast<const unsigned char*>(fragment.address);
        written.insert(written.end(), bytes, bytes + fragment.bytes);
      }
    RunOnce(on_write);
    return std::vector<bool>(blocks.size(), true);
  }
  std::vector<bool> Read(const std::string&, const std::vector<Block>& blocks) override {
    return std::vector<bool>(blocks.size(), false);
  }
  std::vector<bool> Contains(const std::string&, const std::vector<std::string>& keys) override {
    RunOnce(on_lookup);
    return std::vector<bool>(keys.size(), false);
  }
  std::function<void()> on_lookup, on_write;
  std::vector<unsigned char> written;
};

class L1QuarantineWindowTest : public L1PeerTest,
                               public ::testing::WithParamInterface<std::string> {};

TEST_P(L1QuarantineWindowTest, RejectsWorkWhenAnotherFetchQuarantinesThePool) {
  const auto mode = GetParam();
  // Unknown completion intentionally retains allocations and grants until process exit.
  EXPECT_EXIT(([&] {
                const bool lookup = mode == "StoreProbe" || mode == "StoreFetch";
                const bool writeback = mode == "WriteBack";
                const bool probe = mode == "StoreProbe" || mode == "PeerProbe";
                auto store = std::make_shared<CallbackStore>();
                if (lookup || writeback) {
                  ASSERT_TRUE(dest->Detach("dst").ok);
                  dest->SetBackingStore(store);
                  Attach(*dest, "dst", 2);
                }
                Publish(*source, "src", {"remote"});
                const auto other = Destinations(1);
                auto options = writeback ? FetchOptions{} : Destinations(2);
                options.probe_only = probe;
                if (lookup) {
                  Attach(*dest, "local", 3);
                  Publish(*dest, probe ? "dst" : "local", {"local"});
                }
                if (writeback) {
                  std::vector<std::string> keys;
                  for (uint32_t i = 0; i < kSlots - 1; ++i) keys.push_back(std::to_string(i));
                  for (auto slot : Publish(*dest, "dst", keys))
                    ASSERT_TRUE(dest->Apply("dst", {{OpKind::kRelease, slot, ""}}).ok);
                }
                int copies_before_quarantine = 0;
                std::function<void()> quarantine = [&] {
                  copies_before_quarantine = dest_api->copies;
                  dest_api->outcome = {false, false, "injected unknown completion"};
                  EXPECT_TRUE(dest->Fetch("dst", {"remote"}, other).completion_unknown);
                  EXPECT_FALSE(dest->Allocate("dst", 1).status.ok);
                  dest_api->outcome = {true, true, {}};
                };
                if (lookup)
                  store->on_lookup = std::move(quarantine);
                else if (writeback)
                  store->on_write = std::move(quarantine);
                else
                  peer->on_probe = [&] { RunOnce(quarantine); };
                if (writeback) {
                  const auto result = dest->Allocate("dst", 1);
                  EXPECT_FALSE(result.status.ok);
                  EXPECT_EQ(result.evicted_keys, (std::vector<std::string>{"0"}));
                  EXPECT_EQ(store->written, (std::vector<unsigned char>(20, 11)));
                } else {
                  const auto result =
                      dest->Fetch("dst",
                                  lookup ? std::vector<std::string>{"local", "missing"}
                                         : std::vector<std::string>{"remote"},
                                  options);
                  EXPECT_FALSE(result.status.ok);
                  EXPECT_TRUE(result.slots.empty());
                  EXPECT_EQ(result.available, 0u);
                }
                // HBM prefixes may be copied before the later DRAM lookup.
                // No call may copy after that lookup quarantines the pool.
                EXPECT_EQ(dest_api->copies, copies_before_quarantine + 1);
                EXPECT_EQ(peer->acquires, 1);
                EXPECT_EQ(peer->releases, 0);  // Its unconfirmed grant must stay pinned.
                EXPECT_FALSE(dest->Detach("dst").ok);
                _exit(::testing::Test::HasFailure() ? 1 : 0);
              }()),
              ::testing::ExitedWithCode(0), "");
}
INSTANTIATE_TEST_SUITE_P(UnlockedCalls, L1QuarantineWindowTest,
                         ::testing::Values("StoreProbe", "StoreFetch", "PeerProbe", "PeerFetch",
                                           "WriteBack"),
                         [](const auto& info) { return info.param; });

// ---- Peer last copy (UMBP_L1_PEER_LAST_COPY): "dst" writes to a store, "src"
// is the peer whose pools it asks about before it does.

class RecordingStore final : public BackingStore {
 public:
  bool AddMemory(void*, uint64_t, int, std::string*, const ExternalMemory* = nullptr) override {
    return true;
  }
  void RemoveMemory(void*) override {}
  std::vector<bool> Write(const std::string&, const std::vector<Block>& blocks) override {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& block : blocks) keys_.insert(block.key);
    return std::vector<bool>(blocks.size(), true);
  }
  std::vector<bool> Read(const std::string&, const std::vector<Block>& blocks) override {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<bool> out;
    for (const auto& block : blocks) {
      out.push_back(keys_.count(block.key) != 0);
      if (!out.back()) continue;
      for (const auto& fragment : block.fragments)
        std::memset(fragment.address, 91, fragment.bytes);
    }
    return out;
  }
  std::vector<bool> Contains(const std::string&, const std::vector<std::string>& keys) override {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<bool> out;
    for (const auto& key : keys) out.push_back(keys_.count(key) != 0);
    return out;
  }
  // Load and remove: gives a key up unless the test has it kept, as a store
  // does for a key a reader still leases.
  std::vector<bool> Remove(const std::string&, const std::vector<std::string>& keys) override {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<bool> out;
    for (const auto& key : keys) {
      out.push_back(!keep && keys_.erase(key) != 0);
      if (out.back()) ++removed;
    }
    return out;
  }
  bool Has(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    return keys_.count(key) != 0;
  }
  void Seed(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    keys_.insert(key);
  }
  std::atomic<bool> keep{false};
  std::atomic<int> removed{0};

 private:
  std::mutex mutex_;
  std::set<std::string> keys_;
};

// A peer from before Holds: it serves reads, and inherits the call's default.
class PeerWithoutHolds final : public PeerApi {
 public:
  explicit PeerWithoutHolds(std::shared_ptr<PeerApi> real) : real_(std::move(real)) {}
  PeerProbeResult Probe(const std::string& group, const std::vector<std::string>& keys,
                        const std::vector<uint64_t>& units,
                        const std::string& layout = "") override {
    return real_->Probe(group, keys, units, layout);
  }
  PeerReadResult AcquireRead(const PeerReadRequest& request) override {
    return real_->AcquireRead(request);
  }
  PeerReleaseResult ReleaseRead(const std::string& op, const std::string& incarnation,
                                bool drained) override {
    return real_->ReleaseRead(op, incarnation, drained);
  }

 private:
  std::shared_ptr<PeerApi> real_;
};

class L1PeerLastCopyTest : public L1PeerTest {
 protected:
  static constexpr uint32_t kTtlMs = 10000;
  void TearDown() override {
    // A failed assertion may leave the writer inside the peer's held reply.
    peer->block_holds = false;
    dest.reset();  // its writer reads this fixture's clock
  }
  // Replace "src" by one whose server writes its own last copies at their
  // eviction, which is what makes it answer that it holds a key.
  void BringSource(const BackingStoreOptions& options = {}) {
    source = std::make_unique<PoolManager>(source_api, [this] { return now; });
    peer->owner = source.get();
    source_store = std::make_shared<RecordingStore>();
    source->SetBackingStore(source_store, options);
    Attach(*source, "src", 1);
  }
  // Replace "dst" by one with a store under it, a writer ahead that reaches
  // every slot, and a clock the test moves.
  void Bring(bool peer_last_copy, std::shared_ptr<PeerApi> asked = nullptr,
             bool remove_on_load = false, uint32_t remove_delay_ms = 0) {
    BringWith({asked ? asked : std::static_pointer_cast<PeerApi>(peer)},
              [&](BackingStoreOptions& options) {
                options.peer_last_copy = peer_last_copy;
                options.remove_on_load = remove_on_load;
                options.remove_delay_ms = remove_delay_ms;
              });
  }
  void BringWith(const std::vector<std::shared_ptr<PeerApi>>& asked,
                 const std::function<void(BackingStoreOptions&)>& tune) {
    ASSERT_TRUE(dest->Detach("dst").ok);
    dest = std::make_unique<PoolManager>(dest_api, [this] {
      return PoolManager::Clock::time_point(std::chrono::milliseconds(clock_ms.load()));
    });
    BringSource();
    dest->ConfigurePeers(asked);
    store = std::make_shared<RecordingStore>();
    BackingStoreOptions options;
    options.ahead = 1.0;
    options.peer_last_copy_ttl_ms = kTtlMs;
    tune(options);
    dest->SetBackingStore(store, options);
    Attach(*dest, "dst", 2);
  }
  // The peer's own copy of `slots` goes: released and evicted, which is where
  // it writes them to its store.
  void SourceEvicts(const std::vector<uint32_t>& slots) {
    for (uint32_t slot : slots)
      ASSERT_TRUE(source->Apply("src", {{OpKind::kRelease, slot, ""}}).ok);
    ASSERT_EQ(source->Allocate("src", kSlots).slots.size(), kSlots);
  }
  // As an engine loads: `key` from the store into a slot it holds (no peer
  // has the key yet), which it publishes itself and lets go afterwards.
  uint32_t LoadHeld(const std::string& key) {
    store->Seed(key);
    FetchOptions into;
    into.dst_slots = dest->Allocate("dst", 1).slots;
    EXPECT_EQ(into.dst_slots.size(), 1u);
    EXPECT_EQ(dest->Fetch("dst", {key}, into).slots.size(), 1u);
    return into.dst_slots[0];
  }
  void PublishLoaded(uint32_t slot, const std::string& key) {
    ASSERT_TRUE(dest->Apply("dst", {{OpKind::kPublish, slot, key}}).ok);
    Release({slot});
  }
  // Publish `keys` in "dst" and release them: cached, the writer ahead's to look at.
  std::vector<uint32_t> Cache(const std::vector<std::string>& keys) {
    auto slots = Publish(*dest, "dst", keys);
    for (uint32_t slot : slots) EXPECT_TRUE(dest->Apply("dst", {{OpKind::kRelease, slot, ""}}).ok);
    return slots;
  }
  void Release(const std::vector<uint32_t>& slots) {
    for (uint32_t slot : slots) EXPECT_TRUE(dest->Apply("dst", {{OpKind::kRelease, slot, ""}}).ok);
  }
  // Take every slot of "dst", which evicts what it caches, and give them back.
  void EvictAll() {
    auto got = dest->Allocate("dst", kSlots);
    EXPECT_EQ(got.slots.size(), kSlots);
    Release(got.slots);
  }
  PoolStats Dst() {
    for (const auto& row : dest->Stats())
      if (row.pool_id == "dst") return row;
    ADD_FAILURE() << "no dst pool";
    return {};
  }
  static bool Eventually(const std::function<bool()>& done) {
    for (int i = 0; i < 1000; ++i) {
      if (done()) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return done();
  }
  std::atomic<int64_t> clock_ms{1000000};
  std::shared_ptr<RecordingStore> store, source_store;
};

TEST_F(L1PeerLastCopyTest, HoldsAnswersEachKeyOnItsOwnAndPinsNothing) {
  BringSource();
  auto slots = Publish(*source, "src", {"a", "b"});
  auto late = source->Allocate("src", 1).slots;
  ASSERT_TRUE(source->Apply("src", {{OpKind::kPublish, late[0], "late"}}, /*stamp=*/900).ok);
  auto answer = source->Holds("g", {"a", "missing", "b", "late"}, {16, 4});
  ASSERT_TRUE(answer.status.ok) << answer.status.error;
  EXPECT_EQ(answer.held, (std::vector<bool>{true, false, true, false}));  // no prefix rule
  ASSERT_TRUE(source->Commit("src", 900).ok);  // the copy has landed: readable, so held
  EXPECT_EQ(source->Holds("g", {"late"}, {16, 4}).held, (std::vector<bool>{true}));
  // No read reference: the owner may change the content at once.
  EXPECT_TRUE(source->Apply("src", {{OpKind::kPublish, slots[0], "replacement"}}).ok);
  EXPECT_EQ(source->Holds("g", {"a", "replacement"}, {16, 4}).held,
            (std::vector<bool>{false, true}));
  // As Probe: another shape is refused, an unknown group holds nothing, and
  // a server that is no fetch source holds nothing.
  EXPECT_FALSE(source->Holds("g", {"b"}, {16, 5}).status.ok);
  EXPECT_EQ(source->Holds("other", {"b"}, {16, 4}).held, (std::vector<bool>{false}));
  source->SetPeerSource(false);
  EXPECT_EQ(source->Holds("g", {"b"}, {16, 4}).held, (std::vector<bool>{false}));
}

TEST_F(L1PeerLastCopyTest, SwitchedOffNoPeerIsAskedAndEveryLastCopyIsWritten) {
  Bring(/*peer_last_copy=*/false);
  Publish(*source, "src", {"a"});
  Cache({"a", "b"});
  ASSERT_TRUE(Eventually([&] { return Dst().written_ahead_slots == 2; }));
  EvictAll();
  EXPECT_EQ(peer->holds, 0);
  EXPECT_TRUE(store->Has("a"));
  EXPECT_TRUE(store->Has("b"));
  const PoolStats stats = Dst();
  EXPECT_EQ(stats.offered_slots, 2u);
  EXPECT_EQ(stats.written_back_slots, 0u);
  EXPECT_EQ(stats.lost_slots, 0u);
  EXPECT_EQ(stats.peer_held_ahead_slots, 0u);
  EXPECT_EQ(stats.peer_held_evictions, 0u);
  EXPECT_EQ(stats.peer_holds_calls, 0u);
  EXPECT_EQ(stats.peer_holds_keys, 0u);
}

TEST_F(L1PeerLastCopyTest, AKeyThePeerHoldsIsNotWrittenAheadNorAtItsEviction) {
  Bring(/*peer_last_copy=*/true);
  Publish(*source, "src", {"a"});
  Cache({"a", "b"});
  ASSERT_TRUE(Eventually([&] {
    const PoolStats stats = Dst();
    return stats.peer_held_ahead_slots == 1 && stats.written_ahead_slots == 1;
  }));
  EXPECT_TRUE(store->Has("b"));  // the peer does not hold it: written as ever
  EXPECT_FALSE(store->Has("a"));
  // The answer is fresh: the writer does not ask about "a" again.
  const int asked = peer->holds;
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(peer->holds, asked);
  EvictAll();  // asks nobody
  EXPECT_EQ(peer->holds, asked);
  EXPECT_FALSE(store->Has("a"));
  const PoolStats stats = Dst();
  EXPECT_EQ(stats.peer_held_evictions, 1u);
  EXPECT_EQ(stats.peer_held_ahead_slots, 1u);
  EXPECT_EQ(stats.lost_slots, 0u);  // not counted lost
  EXPECT_EQ(stats.written_back_slots, 0u);
  EXPECT_EQ(stats.offered_slots, 1u);
  EXPECT_EQ(stats.peer_holds_calls, static_cast<uint64_t>(asked));
  EXPECT_GE(stats.peer_holds_keys, 2u);
  // The peer still has it, which is where a fetch finds it.
  EXPECT_EQ(Probe({"a"}).available, 1u);
}

TEST_F(L1PeerLastCopyTest, AnAnswerHalfItsAgeLimitOldIsAskedForAgainAndStillBelieved) {
  Bring(/*peer_last_copy=*/true);
  Publish(*source, "src", {"a"});
  Cache({"a"});
  ASSERT_TRUE(Eventually([&] { return Dst().peer_held_ahead_slots == 1; }));
  const int asked = peer->holds;
  clock_ms += kTtlMs / 2 + 1;
  ASSERT_TRUE(Eventually([&] { return peer->holds_answered > asked; }));
  ASSERT_TRUE(Eventually([&] { return Dst().peer_holds_calls > static_cast<uint64_t>(asked); }));
  EXPECT_EQ(Dst().peer_held_ahead_slots, 1u);  // the same slot, counted once
  EvictAll();
  EXPECT_EQ(Dst().peer_held_evictions, 1u);
  EXPECT_FALSE(store->Has("a"));
}

TEST_F(L1PeerLastCopyTest, AnAnswerOlderThanItsAgeLimitIsIgnoredAtEviction) {
  Bring(/*peer_last_copy=*/true);
  Publish(*source, "src", {"a"});
  Cache({"a"});
  ASSERT_TRUE(Eventually([&] { return Dst().peer_held_ahead_slots == 1; }));
  // The writer asks again, and the reply does not come: the eviction has
  // only the old answer.
  const int asked = peer->holds;
  peer->block_holds = true;
  clock_ms += kTtlMs + 1;
  ASSERT_TRUE(Eventually([&] { return peer->holds > asked; }));
  EvictAll();
  const uint64_t counted = Dst().peer_holds_calls;
  peer->block_holds = false;
  EXPECT_TRUE(store->Has("a"));  // written as without the switch
  PoolStats stats = Dst();
  EXPECT_EQ(stats.written_back_slots, 1u);
  EXPECT_EQ(stats.peer_held_evictions, 0u);
  EXPECT_EQ(stats.lost_slots, 0u);
  // The late reply finds the slot without the key: nothing is stamped. The
  // call is counted in the step that would have stamped it.
  ASSERT_TRUE(Eventually([&] { return Dst().peer_holds_calls > counted; }));
  EXPECT_EQ(Dst().peer_held_ahead_slots, 1u);
}

TEST_F(L1PeerLastCopyTest, APeerThatDoesNotAnswerHoldsCountsAsHoldingNothing) {
  Bring(/*peer_last_copy=*/true, std::make_shared<PeerWithoutHolds>(peer));
  Publish(*source, "src", {"a"});
  Cache({"a", "b"});
  ASSERT_TRUE(Eventually([&] { return Dst().written_ahead_slots == 2; }));
  EXPECT_TRUE(store->Has("a"));
  EXPECT_TRUE(store->Has("b"));
  EvictAll();
  PoolStats stats = Dst();
  EXPECT_EQ(stats.peer_held_ahead_slots, 0u);
  EXPECT_EQ(stats.peer_held_evictions, 0u);
  EXPECT_EQ(stats.written_back_slots, 0u);
  EXPECT_EQ(stats.lost_slots, 0u);
  EXPECT_EQ(stats.peer_holds_calls, 1u);  // asked once, then left alone for a while
  Cache({"c"});
  ASSERT_TRUE(Eventually([&] { return Dst().written_ahead_slots == 3; }));
  EXPECT_EQ(Dst().peer_holds_calls, 1u);
  clock_ms += 31000;  // and asked again after that
  Cache({"d"});
  ASSERT_TRUE(Eventually([&] { return Dst().written_ahead_slots == 4; }));
  EXPECT_EQ(Dst().peer_holds_calls, 2u);
}

TEST_F(L1PeerLastCopyTest, AnAnswerForAKeyItsSlotNoLongerHoldsIsDropped) {
  Bring(/*peer_last_copy=*/true);
  Publish(*source, "src", {"a"});
  peer->block_holds = true;
  const auto slots = Cache({"a"});
  ASSERT_TRUE(Eventually([&] { return peer->holds == 1; }));  // asked about "a", no reply yet
  // Meanwhile the slot is evicted and published again under another key.
  auto got = dest->Allocate("dst", kSlots);
  ASSERT_EQ(got.slots.size(), kSlots);
  EXPECT_TRUE(store->Has("a"));  // no answer yet: its eviction wrote it
  Fill("dst", slots[0], 77);
  ASSERT_TRUE(dest->Apply("dst", {{OpKind::kPublish, slots[0], "b"}}).ok);
  Release(got.slots);
  peer->block_holds = false;  // "the peer holds a" arrives for a slot that holds "b"
  ASSERT_TRUE(Eventually([&] { return store->Has("b"); }));  // asked about on its own: not held
  PoolStats stats = Dst();
  EXPECT_EQ(stats.peer_held_ahead_slots, 0u);
  EXPECT_EQ(stats.written_back_slots, 1u);
  ASSERT_TRUE(Eventually([&] { return Dst().written_ahead_slots == 1; }));
  EvictAll();
  stats = Dst();
  EXPECT_EQ(stats.peer_held_evictions, 0u);
  EXPECT_EQ(stats.lost_slots, 0u);
}

// The asker leaves a held key to the server that answers: only one that will
// write the key itself when its copy goes may say it holds it.
TEST_F(L1PeerLastCopyTest, HoldsCountsOnlyWhatTheServerWillWriteItself) {
  const auto held = [&] { return source->Holds("g", {"a"}, {16, 4}).held; };
  Publish(*source, "src", {"a"});  // the fixture's server: no store under its pools
  EXPECT_EQ(held(), (std::vector<bool>{false}));
  BackingStoreOptions never;
  never.write_at_eviction = false;  // its evictions do not write
  BringSource(never);
  Publish(*source, "src", {"a"});
  EXPECT_EQ(held(), (std::vector<bool>{false}));
  BackingStoreOptions leaves;
  leaves.peer_last_copy = true;  // it leaves its last copies to its peers in turn
  BringSource(leaves);
  Publish(*source, "src", {"a"});
  EXPECT_EQ(held(), (std::vector<bool>{false}));
  BackingStoreOptions ahead;
  ahead.ahead = 1.0;
  BringSource(ahead);
  auto slots = Publish(*source, "src", {"a"});
  EXPECT_EQ(held(), (std::vector<bool>{true}));
  // In another key space of the store than the asker's: not where it looks.
  EXPECT_EQ(source->Holds("g", {"a"}, {16, 4}, "", /*generation=*/7).held,
            (std::vector<bool>{false}));
  // Written ahead: the store has it, and this server writes it no more.
  ASSERT_TRUE(source->Apply("src", {{OpKind::kRelease, slots[0], ""}}).ok);
  ASSERT_TRUE(Eventually([&] { return source_store->Has("a"); }));
  ASSERT_TRUE(Eventually([&] { return held() == std::vector<bool>{false}; }));
}

// Load and remove on the asking side. The peer's eviction write of a key can
// be answered with the store's copy that the asker's pending removal then
// frees: the answer the asker was given before does not stand.
TEST_F(L1PeerLastCopyTest, ARemovalTheStoreConfirmsWithdrawsThePeersAnswer) {
  Bring(/*peer_last_copy=*/true, nullptr, /*remove_on_load=*/true);
  store->keep = true;  // the removal is tried again later
  const uint32_t loaded = LoadHeld("a");
  auto theirs = Publish(*source, "src", {"a"});  // the peer has it by the time it is cached here
  PublishLoaded(loaded, "a");
  ASSERT_TRUE(Eventually([&] { return Dst().peer_held_ahead_slots == 1; }));
  // The peer's copy goes; its write is the store's business, not this pool's.
  SourceEvicts(theirs);
  store->keep = false;
  ASSERT_TRUE(Eventually([&] { return store->removed == 1; }));
  // Asked about again, at once and although the answer was fresh: not held
  // any more, so written here.
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EvictAll();
  const PoolStats stats = Dst();
  EXPECT_EQ(stats.peer_held_evictions, 0u);
  EXPECT_EQ(stats.lost_slots, 0u);
  EXPECT_TRUE(store->Has("a"));
}

TEST_F(L1PeerLastCopyTest, AnAnswerAskedBeforeARemovalIsNotBelieved) {
  Bring(/*peer_last_copy=*/true, nullptr, /*remove_on_load=*/true);
  store->keep = true;  // the removal is tried again later, once the question is out
  peer->block_holds = true;
  const uint32_t loaded = LoadHeld("a");
  Publish(*source, "src", {"a"});  // the peer has it by the time it is cached here
  PublishLoaded(loaded, "a");
  ASSERT_TRUE(Eventually([&] { return peer->holds >= 1; }));  // asked, no reply yet
  clock_ms += 5;  // the removal is confirmed later than the question was asked
  store->keep = false;
  ASSERT_TRUE(Eventually([&] { return store->removed == 1; }));
  peer->block_holds = false;  // "the peer holds a", asked before the store gave it up
  ASSERT_TRUE(Eventually([&] { return peer->holds_answered >= 2; }));
  EXPECT_EQ(Dst().peer_held_ahead_slots, 0u);
  EXPECT_FALSE(store->Has("a"));  // nor written on that answer: asked about again
  // A question from after the removal is answered as ever.
  clock_ms += 1;
  ASSERT_TRUE(Eventually([&] { return Dst().peer_held_ahead_slots == 1; }));
  EvictAll();
  EXPECT_EQ(Dst().peer_held_evictions, 1u);
}

// A Clear moves a group to another key space of the store: what a peer still
// in the old one holds is written where this server no longer looks.
TEST_F(L1PeerLastCopyTest, AnAnswerFromBeforeAClearOfTheGroupIsDropped) {
  Bring(/*peer_last_copy=*/true);
  Attach(*dest, "other", 3);  // a second pool of the group, which is cleared
  Publish(*source, "src", {"a"});
  peer->block_holds = true;
  Cache({"a"});
  ASSERT_TRUE(Eventually([&] { return peer->holds >= 1; }));
  ASSERT_TRUE(dest->Clear("other").ok);
  peer->block_holds = false;
  // The peer answers for the key space it writes in, which is not this one's
  // any more: nothing is left to it, and "a" is written here.
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EXPECT_EQ(Dst().peer_held_ahead_slots, 0u);
}

// The answers the group's other pools remember were given for the key space
// a Clear leaves behind.
TEST_F(L1PeerLastCopyTest, ARememberedAnswerDoesNotOutliveAClearOfTheGroup) {
  Bring(/*peer_last_copy=*/true);
  Attach(*dest, "other", 3);  // a second pool of the group, which is cleared
  Publish(*source, "src", {"a"});
  Cache({"a"});
  ASSERT_TRUE(Eventually([&] { return Dst().peer_held_ahead_slots == 1; }));
  const int asked = peer->holds;
  ASSERT_TRUE(dest->Clear("other").ok);
  // Looked at again at once, although the answer was fresh: the peer is in
  // the old key space, so "a" is written here, in the new one.
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EvictAll();
  const PoolStats stats = Dst();
  EXPECT_EQ(stats.peer_held_evictions, 0u);
  EXPECT_EQ(stats.lost_slots, 0u);
  // No peer can share the new key space: none is asked about it.
  Cache({"b"});
  ASSERT_TRUE(Eventually([&] { return store->Has("b"); }));
  EXPECT_EQ(peer->holds, asked);
}

// The store's own eviction, as the removal above: the peer's write of the key
// may have been answered with the copy the store then drops.
TEST_F(L1PeerLastCopyTest, AKeyTheStoreDropsLosesThePeersAnswer) {
  Bring(/*peer_last_copy=*/true);
  auto theirs = Publish(*source, "src", {"a"});
  Cache({"a"});
  ASSERT_TRUE(Eventually([&] { return Dst().peer_held_ahead_slots == 1; }));
  SourceEvicts(theirs);
  const std::vector<std::string> spaces = dest->StoreSpaces();
  ASSERT_EQ(spaces.size(), 1u);
  dest->StoreWillDrop(spaces[0], {"a"});
  dest->StoreDropped(spaces[0], {"a"}, {true});
  // Asked about again at once: not held any more, so written here.
  ASSERT_TRUE(Eventually([&] { return store->Has("a"); }));
  EvictAll();
  const PoolStats stats = Dst();
  EXPECT_EQ(stats.peer_held_evictions, 0u);
  EXPECT_EQ(stats.lost_slots, 0u);
}

// A store that is one node's own (no master) is not where a peer writes or
// reads: nothing is left to a peer, and nothing is taken over from one.
TEST_F(L1PeerLastCopyTest, AStoreOfItsOwnLeavesNothingToAPeerAndTakesNothingOver) {
  BringWith({peer}, [](BackingStoreOptions& options) {
    options.peer_last_copy = true;
    options.store_shared = false;
  });
  Publish(*source, "src", {"a"});
  Cache({"a", "b"});
  ASSERT_TRUE(Eventually([&] { return Dst().written_ahead_slots == 2; }));
  EXPECT_EQ(peer->holds, 0);  // switched off: nobody is asked
  EXPECT_TRUE(store->Has("a"));
  // The answering side: a server on a store of its own holds nothing for a peer.
  BackingStoreOptions own;
  own.store_shared = false;
  BringSource(own);
  Publish(*source, "src", {"a"});
  EXPECT_EQ(source->Holds("g", {"a"}, {16, 4}).held, (std::vector<bool>{false}));
}

// More regions than one call's window covers, and two peers that hold
// different keys: every slot keeps the answer for its own key.
TEST_F(L1PeerLastCopyTest, SeveralWindowsAndTwoPeersStampTheSlotsOfTheKeysTheyHold) {
  // 2,048 regions of one byte: 8,192 / 2,048 = 4 keys per Holds call.
  layout.regions.clear();
  for (uint64_t r = 0; r < 2048; ++r) layout.regions.push_back(Region{r * kSlots, 1, ""});
  arena_bytes = 2048 * kSlots;
  auto source2 = std::make_unique<PoolManager>(source_api, [this] { return now; });
  source2->SetBackingStore(std::make_shared<RecordingStore>(), BackingStoreOptions{});
  Attach(*source2, "src2", 6);
  auto peer2 = std::make_shared<LoopPeer>(source2.get());
  struct StopWriter {
    std::unique_ptr<PoolManager>* dest;
    ~StopWriter() { dest->reset(); }  // before the second peer's server goes
  } stop{&dest};
  BringWith({peer, peer2}, [](BackingStoreOptions& options) { options.peer_last_copy = true; });

  Publish(*source, "src", {"b", "e", "g"});
  Publish(*source2, "src2", {"a", "h"});
  const std::vector<std::string> keys{"a", "b", "c", "d", "e", "f", "g", "h"};
  const auto slots = Publish(*dest, "dst", keys);
  std::vector<Op> release;
  for (uint32_t slot : slots) release.push_back({OpKind::kRelease, slot, ""});
  ASSERT_TRUE(dest->Apply("dst", release).ok);  // all cached in one step
  ASSERT_TRUE(Eventually([&] {
    const PoolStats stats = Dst();
    return stats.peer_held_ahead_slots + stats.written_ahead_slots == keys.size();
  }));
  std::string in_store;
  for (const auto& key : keys)
    if (store->Has(key)) in_store += key;
  EXPECT_EQ(in_store, "cdf");
  PoolStats stats = Dst();
  EXPECT_EQ(stats.peer_held_ahead_slots, 5u);
  EXPECT_EQ(stats.written_ahead_slots, 3u);
  // Two windows for each peer; the second is asked only what the first lacks.
  EXPECT_EQ(stats.peer_holds_calls, 4u);
  EXPECT_EQ(stats.peer_holds_keys, 13u);
  EvictAll();
  stats = Dst();
  EXPECT_EQ(stats.peer_held_evictions, 5u);
  EXPECT_EQ(stats.written_back_slots, 0u);
  EXPECT_EQ(stats.lost_slots, 0u);
  EXPECT_EQ(in_store.size(), 3u);
  for (const char* key : {"a", "b", "e", "g", "h"}) EXPECT_FALSE(store->Has(key)) << key;
}

// Record complete logical blocks. A stalled write releases this test mutex,
// allowing an independent read or another writer to demonstrate concurrency.
class GuardStore final : public BackingStore {
 public:
  bool AddMemory(void*, uint64_t, int, std::string*, const ExternalMemory* = nullptr) override {
    return true;
  }
  void RemoveMemory(void*) override {}
  std::vector<bool> Contains(const std::string&, const std::vector<std::string>& keys) override {
    return std::vector<bool>(keys.size(), true);
  }
  std::vector<bool> Read(const std::string&, const std::vector<Block>& blocks) override {
    ++reads;
    for (const auto& block : blocks)
      for (const auto& f : block.fragments) std::memset(f.address, 23, f.bytes);
    return std::vector<bool>(blocks.size(), true);
  }
  std::vector<bool> Write(const std::string&, const std::vector<Block>& blocks) override {
    std::unique_lock<std::mutex> lock(mutex);
    peak = std::max(peak, ++active);
    const size_t index = sizes.size();
    sizes.push_back(blocks.size());
    for (const auto& block : blocks) {
      keys.push_back(block.key);
      EXPECT_EQ(block.fragments.size(), 2u);
    }
    if (index == 0 && block_first) {
      entered = true;
      wake.notify_all();
      if (!wake.wait_for(lock, std::chrono::seconds(5), [&] { return resumed; }))
        ADD_FAILURE() << "stalled test writer was not released";
    }
    --active;
    if (decide) return decide(index, blocks);
    if (unknown) throw BackingStoreCompletionUnknown("injected uncertain completion");
    std::vector<bool> result(blocks.size(), !refuse);
    if (partial) result.back() = false;
    return result;
  }
  size_t duplicate_reply = 0, accounted = 0;
  bool malformed = false;
  std::vector<bool> WriteAccounted(const std::string& space, const std::vector<Block>& blocks,
                                   size_t* duplicates) override {
    auto done = Write(space, blocks);
    ++accounted;
    *duplicates = duplicate_reply;
    if (malformed) done.push_back(true);
    return done;
  }
  bool WaitFirst() {
    std::unique_lock<std::mutex> lock(mutex);
    return wake.wait_for(lock, std::chrono::seconds(2), [&] { return entered; });
  }
  void Resume() {
    std::lock_guard<std::mutex> lock(mutex);
    resumed = true;
    wake.notify_all();
  }
  std::mutex mutex;
  std::condition_variable wake;
  std::atomic<int> reads{0};
  int active = 0, peak = 0;
  bool entered = false, resumed = false, block_first = false;
  bool refuse = false, partial = false, unknown = false;
  std::function<std::vector<bool>(size_t, const std::vector<Block>&)> decide;
  std::vector<size_t> sizes;
  std::vector<std::string> keys;
};

class L1GuardTest : public L1PeerTest {
 protected:
  void SetUp() override {
    L1PeerTest::SetUp();
    ASSERT_TRUE(dest->Detach("dst").ok);
    // Test the write path independently of the P rendezvous. The local D
    // manager must still bind, publish, commit, pin and admit every key.
    peer->on_claim = [](const PeerClaimRequest&) { return PeerClaimResult{{}, true}; };
    options.ownership_role = OwnershipRole::kDecode;
    options.owner_max_pct = 100;
    options.ahead = 0.00001;  // fewer than one slot unless explicitly enabled
    options.guard.mbps = 8000;
    options.guard.slots = 2;
  }
  void TearDown() override {
    store->Resume();
    dest.reset();
    source.reset();
  }
  void Start(unsigned ranks = 1, uint32_t capacity = kSlots, uint64_t bytes = 20) {
    dest->SetBackingStore(store, options);
    layout = {capacity, {{0, bytes - 4, "a"}, {capacity * (bytes - 4), 4, "b"}}};
    arena_bytes = capacity * bytes;
    for (unsigned i = 0; i < ranks; ++i) Attach(*dest, std::to_string(i), i + 3, "guard");
  }
  template <class F>
  bool Wait(F ready) {
    for (unsigned n = 0; n < 2000; ++n) {
      if (ready()) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }
  PoolStats State(const std::string& rank) {
    for (const auto& s : dest->Stats())
      if (s.pool_id == rank) return s;
    ADD_FAILURE() << "missing pool " << rank;
    return {};
  }
  void Claim(const std::string& rank, size_t count = kSlots) {
    auto ids = dest->Allocate(rank, count).slots;
    ASSERT_EQ(ids.size(), count);
    std::vector<Op> ops;
    std::vector<std::string> keys;
    for (const auto id : ids) {
      keys.push_back(rank + "/" + std::to_string(id));
      ops.push_back({OpKind::kPublish, id, keys.back()});
      ops.push_back({OpKind::kRelease, id, ""});
    }
    ASSERT_TRUE(dest->Apply(rank, ops, 1, {{true, "transfer-" + rank, keys}}).ok);
    ASSERT_TRUE(dest->Commit(rank, 1).ok);
    if (options.ownership_role == OwnershipRole::kDecode)
      ASSERT_TRUE(Wait([&] { return State(rank).ownership_granted == count; }));
  }
  std::future<AllocateResult> Evict(const std::string& rank) {
    return std::async(std::launch::async, [this, rank] { return dest->Allocate(rank, kSlots); });
  }
  std::shared_ptr<GuardStore> store = std::make_shared<GuardStore>();
  BackingStoreOptions options;
};

TEST_F(L1GuardTest, SwitchAdmissionOnlyOnConfirmedLocalDropAndRearmOnClear) {
  // Small opening window leaves the test primaries dirty and cached.
  options.owner_initial_low_pct = 10;
  options.owner_initial_high_pct = 15;
  options.owner_pressure_slots = 2;
  options.owner_steady_pressure_slots = 4;
  Start(3);
  const auto space = dest->StoreSpaces().at(0);
  ASSERT_NO_FATAL_FAILURE(Claim("0", 2));
  ASSERT_EQ(State("0").ownership_idle_dirty, 2u);
  auto slot = dest->Allocate("1", 1).slots.at(0);
  ASSERT_TRUE(dest->Apply("1", {{OpKind::kPublish, slot, "key"}, {OpKind::kRelease, slot, ""}}, 1,
                          {{true, "declined", {"key"}}})
                  .ok);
  ASSERT_TRUE(dest->Commit("1", 1).ok);
  ASSERT_TRUE(Wait([&] { return State("1").ownership_pressure_denied == 1; }));
  dest->StoreDropped("other-space", {"victim"}, {true});
  dest->StoreDropped(space, {"victim"}, {false});
  dest->StoreDropped(space, {"victim"}, {});
  EXPECT_EQ(State("0").ownership_pressure_limit, 2u);
  dest->StoreDropped(space, {"victim"}, {true});
  EXPECT_EQ(State("0").ownership_pressure_limit, 4u);
  ASSERT_TRUE(dest->Apply("1", {}, 2, {{true, "accepted", {"key"}}}).ok);
  ASSERT_TRUE(dest->Commit("1", 2).ok);
  ASSERT_TRUE(Wait([&] { return State("1").ownership_granted == 1; }));
  EXPECT_EQ(State("1").ownership_debt, 3u);
  dest->StoreCleared();
  EXPECT_EQ(State("0").ownership_pressure_limit, 2u);
  EXPECT_EQ(State("0").ownership_debt, 3u);
  auto other = dest->Allocate("2", 1).slots.at(0);
  ASSERT_TRUE(dest->Apply("2", {{OpKind::kPublish, other, "last"}, {OpKind::kRelease, other, ""}},
                          1, {{true, "after-clear", {"last"}}})
                  .ok);
  ASSERT_TRUE(dest->Commit("2", 1).ok);
  ASSERT_TRUE(Wait([&] { return State("2").ownership_pressure_denied == 1; }));
}

TEST_F(L1GuardTest, SteadyAdmissionCannotOverrideMalformedInitialWindow) {
  options.owner_pressure_slots = 2;
  options.owner_steady_pressure_slots = 100;
  options.owner_initial_low_pct = 95;
  options.owner_initial_high_pct = 85;
  Start();
  const auto space = dest->StoreSpaces().at(0);
  dest->StoreDropped(space, {"victim"}, {true});
  EXPECT_EQ(State("0").ownership_pressure_limit, 2u);
  dest->StoreCleared();
  EXPECT_EQ(State("0").ownership_pressure_limit, 2u);
}

TEST_F(L1GuardTest, SteadyAdmissionStillRejectsDuringOutstandingForegroundWrite) {
  options.owner_pressure_slots = 2;
  options.owner_steady_pressure_slots = 32768;
  options.owner_initial_low_pct = 10;
  options.owner_initial_high_pct = 15;
  store->block_first = true;
  Start(2);
  dest->StoreDropped(dest->StoreSpaces().at(0), {"victim"}, {true});
  ASSERT_EQ(State("0").ownership_pressure_limit, 32768u);
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  auto r = dest->Reserve("0", kSlots, kSlots);
  ASSERT_TRUE(r.status.ok);
  ASSERT_TRUE(store->WaitFirst());
  ASSERT_EQ(State("1").ownership_idle_dirty, 0u);
  ASSERT_EQ(State("1").ownership_foreground, kSlots);
  auto slot = dest->Allocate("1", 1).slots.at(0);
  ASSERT_TRUE(dest->Apply("1", {{OpKind::kPublish, slot, "new"}, {OpKind::kRelease, slot, ""}}, 1,
                          {{true, "blocked", {"new"}}})
                  .ok);
  ASSERT_TRUE(dest->Commit("1", 1).ok);
  ASSERT_TRUE(Wait([&] { return State("1").ownership_pressure_denied == 1; }));
  store->Resume();
  ASSERT_TRUE(dest->WaitWritable("0", r.reservation, r.pending_slots).ok);
  EXPECT_EQ(State("1").ownership_foreground, 0u);
}

TEST_F(L1GuardTest, SwitchOnlyAfterReportedEvictionInThisSpaceAndRearmOnClear) {
  options.owner_initial_low_pct = 85;
  options.owner_initial_high_pct = 95;
  options.owner_low_pct = 25;
  options.ahead = 0.5;
  Start(1);
  const auto space = dest->StoreSpaces().at(0);
  ASSERT_TRUE(State("0").ownership_initial);
  ASSERT_NO_FATAL_FAILURE(Claim("0", 3));
  ASSERT_TRUE(Wait([&] { return State("0").written_ahead_slots == 3; }));
  dest->StoreWillDrop(space, {"other"});
  dest->StoreDropped(space, {"other"}, {false});
  dest->StoreDropped("wrong-space", {"other"}, {true});
  dest->StoreDropped(space, {"other"}, {});
  EXPECT_TRUE(State("0").ownership_initial);
  dest->StoreDropped(space, {"other"}, {true});
  EXPECT_FALSE(State("0").ownership_initial);
  dest->StoreDropped(space, {"0/0", "0/1", "0/2"}, {true, true, true});
  EXPECT_EQ(State("0").ownership_idle_dirty, 3u);
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_EQ(State("0").written_ahead_slots, 3u);
  dest->StoreCleared();
  EXPECT_TRUE(State("0").ownership_initial);
  ASSERT_TRUE(Wait([&] { return State("0").written_ahead_slots == 6; }));
  EXPECT_EQ(State("0").ownership_idle_dirty, 0u);
}

TEST_F(L1GuardTest, MalformedInitialWindowStaysOffAfterClear) {
  options.owner_initial_low_pct = 95;
  options.owner_initial_high_pct = 85;
  Start();
  EXPECT_FALSE(State("0").ownership_initial);
  dest->StoreCleared();
  EXPECT_FALSE(State("0").ownership_initial);
}

TEST_F(L1GuardTest, ColdPressureExcludesHeldAndReplicatedKeysAndRecovers) {
  options.owner_pressure_slots = 2;
  Start(3);
  ASSERT_NO_FATAL_FAILURE(Claim("0", 2));
  ASSERT_EQ(State("0").ownership_idle_dirty, 2u);
  auto slot = dest->Allocate("1", 1).slots.at(0);
  ASSERT_TRUE(dest->Apply("1", {{OpKind::kPublish, slot, "1/a"}, {OpKind::kRelease, slot, ""}}, 1,
                          {{true, "denied", {"1/a"}}})
                  .ok);
  ASSERT_TRUE(dest->Commit("1", 1).ok);
  ASSERT_TRUE(Wait([&] { return State("1").ownership_pressure_denied == 1; }));
  EXPECT_EQ(State("1").ownership_granted, 0u);
  ASSERT_TRUE(dest->Apply("0", {{OpKind::kHold, 0, ""}}).ok);
  EXPECT_EQ(State("0").ownership_idle_dirty, 1u);
  ASSERT_TRUE(dest->Apply("1", {}, 2, {{true, "now-accepted", {"1/a"}}}).ok);
  ASSERT_TRUE(dest->Commit("1", 2).ok);
  ASSERT_TRUE(Wait([&] { return State("1").ownership_granted == 1; }));
  EXPECT_EQ(State("0").ownership_idle_dirty, 2u);
  ASSERT_TRUE(dest->Apply("0", {{OpKind::kRelease, 0, ""}}).ok);
  EXPECT_EQ(State("2").ownership_idle_dirty, 3u);
  auto id = dest->Allocate("2", 1).slots.at(0);
  ASSERT_TRUE(dest->Apply("2", {{OpKind::kPublish, id, "1/a"}, {OpKind::kRelease, id, ""}}, 1).ok);
  ASSERT_TRUE(dest->Commit("2", 1).ok);
  EXPECT_EQ(State("0").ownership_idle_dirty, 2u);
  ASSERT_TRUE(dest->Detach("2").ok);
  EXPECT_EQ(State("0").ownership_idle_dirty, 3u);
  ASSERT_EQ(dest->Allocate("0", kSlots).slots.size(), kSlots);
  ASSERT_EQ(dest->Allocate("1", kSlots).slots.size(), kSlots);
  EXPECT_EQ(State("1").ownership_idle_dirty, 0u);
  EXPECT_EQ(State("1").ownership_foreground, 0u);
}

TEST_F(L1GuardTest, QuotaRemainsGuardedThroughUnindexedReservations) {
  options.owner_pressure_slots = 100;
  store->block_first = true;
  Start(3);
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  auto r = dest->Reserve("0", kSlots, kSlots);
  ASSERT_TRUE(r.status.ok);
  ASSERT_TRUE(store->WaitFirst());
  EXPECT_EQ(State("0").ownership_debt, 0u);
  EXPECT_EQ(State("0").ownership_idle_dirty, 0u);
  EXPECT_EQ(State("1").ownership_foreground, kSlots);
  auto id = dest->Allocate("1", 1).slots.at(0);
  ASSERT_TRUE(dest->Apply("1", {{OpKind::kPublish, id, "new"}, {OpKind::kRelease, id, ""}}, 1,
                          {{true, "declined", {"new"}}})
                  .ok);
  ASSERT_TRUE(dest->Commit("1", 1).ok);
  ASSERT_TRUE(Wait([&] { return State("1").ownership_pressure_denied == 1; }));
  store->Resume();
  ASSERT_TRUE(dest->WaitWritable("0", r.reservation, r.pending_slots).ok);
  EXPECT_EQ(State("1").ownership_foreground, 0u);
  ASSERT_NO_FATAL_FAILURE(Claim("2", 1));
}

TEST_F(L1GuardTest, CancelledReservationRemovesOnlyUnsubmittedPendingKeys) {
  options.owner_pressure_slots = 100;
  store->block_first = true;
  Start(2);
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  ASSERT_NO_FATAL_FAILURE(Claim("1"));
  auto r = dest->Reserve("0", kSlots, kSlots);
  ASSERT_TRUE(r.status.ok);
  ASSERT_TRUE(store->WaitFirst());
  auto b = dest->Reserve("1", kSlots, kSlots);
  ASSERT_TRUE(b.status.ok);
  EXPECT_EQ(State("0").ownership_foreground, 2 * kSlots);
  ASSERT_TRUE(dest->WaitWritable("1", b.reservation, b.pending_slots, true).ok);
  EXPECT_EQ(State("1").ownership_foreground, kSlots);
  EXPECT_EQ(State("1").dropped_queued_slots, kSlots);
  store->Resume();
  ASSERT_TRUE(dest->WaitWritable("0", r.reservation, r.pending_slots).ok);
  EXPECT_EQ(State("0").ownership_foreground, 0u);
}

TEST_F(L1GuardTest, ConfirmedDuplicateRetainsMetadataChargeForEveryChunk) {
  options.guard.route_floor_us = 25;
  options.guard.mbps = 1;
  store->duplicate_reply = 2;
  Start(1, 6, 1000);
  ASSERT_NO_FATAL_FAILURE(Claim("0", 6));
  ASSERT_EQ(dest->Allocate("0", 6).slots.size(), 6u);
  const auto g = dest->GuardStats();
  EXPECT_EQ(store->accounted, 3u);
  EXPECT_EQ(g.bytes, 6000u);
  EXPECT_EQ(g.duplicate_slots, 6u);
  EXPECT_EQ(g.duplicate_bytes, 6000u);
  EXPECT_EQ(g.credited_us, 3u * (2000 - 25));
  EXPECT_EQ(g.accepted_slots, 6u);
}

TEST_F(L1GuardTest, DuplicateNeverCreditsRefusedPeerOrUnverifiedPayload) {
  options.guard.route_floor_us = 25;
  options.guard.mbps = 1;
  options.guard.slots = 3;
  store->duplicate_reply = 1;
  store->partial = true;
  Start(1, 6, 1000);
  ASSERT_NO_FATAL_FAILURE(Claim("0", 6));
  ASSERT_EQ(dest->Allocate("0", 6).slots.size(), 6u);
  const auto g = dest->GuardStats();
  EXPECT_EQ(g.bytes, 6000u);
  EXPECT_EQ(g.duplicate_slots, 2u);
  EXPECT_EQ(g.duplicate_bytes, 2000u);
  EXPECT_EQ(g.credited_us, 2000u);
  EXPECT_EQ(g.accepted_slots, 4u);
  EXPECT_EQ(g.refused_slots, 2u);
}

TEST_F(L1GuardTest, RejectsImpossibleDuplicateCountAndMismatchedReplySize) {
  options.guard.route_floor_us = 25;
  options.guard.mbps = 1;
  store->duplicate_reply = 2;
  store->partial = true;
  Start(2, 4, 1000);
  ASSERT_NO_FATAL_FAILURE(Claim("0", 4));
  ASSERT_EQ(dest->Allocate("0", 4).slots.size(), 4u);
  EXPECT_EQ(dest->GuardStats().duplicate_bytes, 0u);
  store->duplicate_reply = 1;
  store->malformed = true;
  ASSERT_NO_FATAL_FAILURE(Claim("1", 4));
  ASSERT_EQ(dest->Allocate("1", 4).slots.size(), 4u);
  EXPECT_EQ(dest->GuardStats().credited_us, 0u);
  EXPECT_EQ(dest->GuardStats().duplicate_slots, 0u);
}

TEST_F(L1GuardTest, DefaultBillsLogicalRequestsWithoutCollectingOutcomes) {
  store->duplicate_reply = 2;
  Start(1, 4, 1000);
  ASSERT_NO_FATAL_FAILURE(Claim("0", 4));
  ASSERT_EQ(dest->Allocate("0", 4).slots.size(), 4u);
  EXPECT_EQ(store->accounted, 0u);
  EXPECT_EQ(dest->GuardStats().duplicate_slots, 0u);
}

TEST_F(L1GuardTest, LargeRequestKeepsOrderAndAttemptsEveryBlock) {
  constexpr size_t count = 2054;
  options.guard.slots = 8;
  store->partial = true;
  Start(1, count);
  ASSERT_NO_FATAL_FAILURE(Claim("0", count));
  ASSERT_EQ(dest->Allocate("0", count).slots.size(), count);
  const auto g = dest->GuardStats();
  EXPECT_EQ(g.calls, 257u);
  EXPECT_EQ(g.foreground_slots, count);
  EXPECT_EQ(g.refused_slots, 257u);
  EXPECT_EQ(g.shed_slots, 0u);
  EXPECT_EQ(g.accepted_slots + g.refused_slots, count);
  EXPECT_EQ(g.peak_slots, 8u);
  EXPECT_EQ(g.bytes, count * 20);
  EXPECT_EQ(State("0").lost_slots, 257u);
  EXPECT_EQ(State("0").written_back_slots, count - 257);
  ASSERT_EQ(store->keys.size(), count);
  for (size_t i = 0; i < count; ++i) EXPECT_EQ(store->keys[i], "0/" + std::to_string(i));
  EXPECT_EQ(store->sizes.back(), 6u);
}

TEST_F(L1GuardTest, BytesBoundChunksEvenWhenMoreSlotsFit) {
  options.guard.slots = 32;
  options.guard.bytes = 65;
  Start();
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  EXPECT_EQ(dest->Allocate("0", kSlots).slots.size(), kSlots);
  EXPECT_EQ(store->sizes, (std::vector<size_t>{3, 3, 2}));
  EXPECT_EQ(dest->GuardStats().peak_bytes, 60u);
}

TEST_F(L1GuardTest, FifoAcrossFourRanksLeavesManagerAndStoreReadsAvailable) {
  store->block_first = true;
  Start(5);
  for (const auto& rank : {"0", "1", "2", "3"}) ASSERT_NO_FATAL_FAILURE(Claim(rank));
  std::vector<std::future<AllocateResult>> jobs;
  jobs.push_back(Evict("0"));
  ASSERT_TRUE(store->WaitFirst());
  for (unsigned i = 1; i < 4; ++i) {
    jobs.push_back(Evict(std::to_string(i)));
    ASSERT_TRUE(Wait([&] { return dest->GuardStats().waiting == i; }));
  }
  EXPECT_EQ(dest->GuardStats().active_slots, 2u);
  // Neither the active nor the queued victim may be published yet.
  EXPECT_FALSE(dest->Apply("0", {{OpKind::kPublish, 0, "other"}}).ok);
  EXPECT_FALSE(dest->Apply("3", {{OpKind::kPublish, 7, "other"}}).ok);
  FetchOptions fetch;
  fetch.dst_slots = dest->Allocate("4", 1).slots;
  auto read = dest->Fetch("4", {"independent"}, fetch);
  EXPECT_EQ(read.slots, fetch.dst_slots);
  EXPECT_EQ(store->reads, 1);
  EXPECT_EQ(dest->GuardStats().active_slots, 2u);
  store->Resume();
  for (auto& job : jobs) EXPECT_EQ(job.get().slots.size(), kSlots);
  EXPECT_EQ(store->peak, 1);
  ASSERT_EQ(store->keys.size(), 4 * kSlots);
  for (unsigned i = 0; i < 4; ++i) EXPECT_EQ(store->keys[i * 2], std::to_string(i) + "/0");
  EXPECT_EQ(dest->GuardStats().accepted_slots, 4 * kSlots);
  EXPECT_EQ(dest->GuardStats().waiting, 0u);
  EXPECT_EQ(dest->GuardStats().active_slots, 0u);
}

TEST_F(L1GuardTest, WriteAheadAndReservationShareOnePermitAndRetainPins) {
  options.ahead = 0.5;
  options.owner_low_pct = 25;
  store->block_first = true;
  Start(2);
  ASSERT_NO_FATAL_FAILURE(Claim("0", 1));
  ASSERT_NO_FATAL_FAILURE(Claim("1", 1));
  ASSERT_EQ(dest->Allocate("0", kSlots - 1).slots.size(), kSlots - 1);
  ASSERT_TRUE(store->WaitFirst());
  auto grant = dest->Reserve("1", kSlots);
  ASSERT_EQ(grant.pending_slots.size(), 1u);
  ASSERT_TRUE(Wait([&] { return dest->GuardStats().waiting == 1; }));
  auto fence = std::async(std::launch::async, [&] {
    return dest->WaitWritable("1", grant.reservation, grant.pending_slots);
  });
  EXPECT_EQ(fence.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  EXPECT_FALSE(dest->Apply("1", {{OpKind::kPublish, 0, "changed"}}).ok);
  store->Resume();
  ASSERT_TRUE(fence.get().ok);
  EXPECT_TRUE(dest->Apply("1", {{OpKind::kPublish, 0, "changed"}}).ok);
  EXPECT_EQ(store->peak, 1);
  EXPECT_EQ(dest->GuardStats().ahead_slots, 1u);
  EXPECT_EQ(dest->GuardStats().foreground_slots, 1u);
}

TEST_F(L1GuardTest, OptionalDeadlineShedsOnlyUnissuedTail) {
  options.guard.wait_ms = 30;
  store->block_first = true;
  Start();
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  auto job = Evict("0");
  ASSERT_TRUE(store->WaitFirst());
  EXPECT_EQ(job.wait_for(std::chrono::milliseconds(60)), std::future_status::timeout);
  EXPECT_FALSE(dest->Apply("0", {{OpKind::kPublish, 0, "changed"}}).ok);
  store->Resume();
  EXPECT_EQ(job.get().slots.size(), kSlots);
  const auto g = dest->GuardStats();
  EXPECT_EQ(g.calls, 1u);
  EXPECT_EQ(g.shed_slots, 6u);
  EXPECT_EQ(g.accepted_slots, 2u);
  EXPECT_EQ(State("0").lost_slots, 6u);
  EXPECT_EQ(State("0").offered_slots, 2u);
}

TEST_F(L1GuardTest, UnknownCompletionRetainsSourceAndNeverReissuesPermit) {
  store->unknown = true;
  store->block_first = true;
  Start(2);
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  ASSERT_NO_FATAL_FAILURE(Claim("1"));
  auto first = Evict("0");
  ASSERT_TRUE(store->WaitFirst());
  auto other = Evict("1");
  ASSERT_TRUE(Wait([&] { return dest->GuardStats().waiting == 1; }));
  store->Resume();
  EXPECT_FALSE(first.get().status.ok);
  EXPECT_FALSE(dest->Detach("0").ok);
  EXPECT_FALSE(dest->Apply("0", {{OpKind::kPublish, 0, "changed"}}).ok);
  EXPECT_EQ(other.get().slots.size(), kSlots);
  EXPECT_EQ(store->keys.size(), 2u);
  EXPECT_EQ(dest->GuardStats().unknown_slots, 2u);
  EXPECT_EQ(dest->GuardStats().quarantined_tail, 6u);
  EXPECT_EQ(dest->GuardStats().active_slots, 2u);
  EXPECT_EQ(dest->GuardStats().stopped_slots, kSlots);
  EXPECT_EQ(State("1").lost_slots, kSlots);
}

TEST_F(L1GuardTest, RejectedAttemptsAreStillPacedAndBackOff) {
  options.guard.mbps = 100;
  options.guard.refuse_ms = 1;
  store->refuse = true;
  Start(1, kSlots, 1ULL << 20);
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  const auto start = PoolManager::Clock::now();
  EXPECT_EQ(dest->Allocate("0", kSlots).slots.size(), kSlots);
  const auto elapsed = PoolManager::Clock::now() - start;
  // Four 2 MiB calls. At 100 decimal MB/s each gap is at least 20 ms.
  EXPECT_GE(elapsed, std::chrono::milliseconds(60));
  const auto g = dest->GuardStats();
  EXPECT_EQ(g.calls, 4u);
  EXPECT_EQ(g.refused_slots, kSlots);
  EXPECT_EQ(g.backoffs, 4u);
  EXPECT_EQ(g.shed_slots, 0u);
}

TEST_F(L1GuardTest, OffLeavesOriginalWritePathUntouched) {
  options.guard.mbps = 0;
  Start();
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  EXPECT_EQ(dest->Allocate("0", kSlots).slots.size(), kSlots);
  EXPECT_EQ(store->sizes, std::vector<size_t>{kSlots});
  EXPECT_EQ(dest->GuardStats().calls, 0u);
}

TEST_F(L1GuardTest, PrefillNeverUsesTheDecodePermit) {
  options.ownership_role = OwnershipRole::kPrefill;
  Start();
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  EXPECT_EQ(dest->Allocate("0", kSlots).slots.size(), kSlots);
  EXPECT_EQ(store->sizes, std::vector<size_t>{kSlots});
  EXPECT_EQ(dest->GuardStats().calls, 0u);
}

TEST_F(L1GuardTest, OversizeSingleKeyIsNotSplitIntoPartialWrites) {
  options.guard.bytes = 19;
  Start();
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  EXPECT_EQ(dest->Allocate("0", kSlots).slots.size(), kSlots);
  EXPECT_EQ(dest->GuardStats().peak_bytes, 20u);
  EXPECT_EQ(dest->GuardStats().peak_slots, 1u);
  EXPECT_EQ(dest->GuardStats().accepted_slots, kSlots);
}

TEST_F(L1GuardTest, InvalidOwnershipConfigurationKeepsRequestedSafetyGuard) {
  options.ahead = 0;  // invalid for D ownership, normal writeback applies
  Start();
  options.ownership_role = OwnershipRole::kOff;  // no claim accepted in this fixture
  ASSERT_NO_FATAL_FAILURE(Claim("0"));
  ASSERT_EQ(dest->Allocate("0", kSlots).slots.size(), kSlots);
  EXPECT_EQ(dest->GuardStats().calls, 4u);
  EXPECT_EQ(dest->GuardStats().accepted_slots, kSlots);
}

// Four concurrent foreground bursts with uneven demand, partial tail chunks
// and deterministic per-rank success counts for 20-byte payloads.
class L1BurstTest : public L1GuardTest {
 protected:
  static constexpr uint32_t offered[] = {2054, 768, 1282, 1280};
  static constexpr uint32_t taken[] = {1024, 384, 512, 640};

  void Prefill(uint32_t total, bool capped) {
    ASSERT_TRUE(source->Detach("src").ok);
    source->ConfigurePeers({std::make_shared<LoopPeer>(dest.get())});
    BackingStoreOptions p;
    p.ownership_role = OwnershipRole::kPrefill;
    source->SetBackingStore(std::make_shared<AlwaysHitStore>(), p);
    peer->on_claim = {};  // Use real P-side validation and relinquishment.
    for (uint32_t i = 0; i < 2; ++i) {
      const uint64_t unit = i ? 4 : 16, bytes = total * unit;
      const auto handle = Descriptor(10 + i, bytes);
      (*directory)[handle].assign(bytes, 0xDA);
      ASSERT_TRUE(
          source->Attach("p", "guard", i, bytes, {handle, 0, "hip_fabric"}, {i, 2}).status.ok);
      ASSERT_TRUE(source->BindLayout("p", {total, {{0, unit, i ? "b" : "a"}}}, i).ok);
    }
    ASSERT_EQ(source->Open("p").num_slots, total);
    const auto slots = source->Allocate("p", total).slots;
    ASSERT_EQ(slots.size(), total);
    std::vector<Op> ops;
    std::vector<OwnershipNotice> notices;
    size_t next = 0;
    for (unsigned r = 0; r < 4; ++r) {
      const auto id = std::to_string(r);
      notices.push_back({false, "transfer-" + id, {}});
      for (uint32_t i = 0; i < (capped ? 8 : offered[r]); ++i) {
        const auto key = id + "/" + std::to_string(i);
        notices.back().keys.push_back(key);
        ops.push_back({OpKind::kPublish, slots[next], key});
        ops.push_back({OpKind::kRelease, slots[next++], ""});
      }
    }
    ASSERT_TRUE(source->Apply("p", ops, 1, notices).ok);
    for (uint32_t i = 0; i < 2; ++i) ASSERT_TRUE(source->Commit("p", 1, i).ok);
  }

  void NextClaim(const std::string& id) {
    const std::vector<Op> ops{{OpKind::kPublish, 0, "next"}, {OpKind::kRelease, 0, ""}};
    ASSERT_TRUE(source->Apply("p", ops, 2, {{false, "retry", {"next"}}}).ok);
    for (uint32_t i = 0; i < 2; ++i) ASSERT_TRUE(source->Commit("p", 2, i).ok);
    ASSERT_TRUE(dest->Apply(id, ops, 2, {{true, "retry", {"next"}}}).ok);
    ASSERT_TRUE(dest->Commit(id, 2).ok);
  }

  void Burst(bool uncertain, bool capped = false) {
    const uint32_t total = capped ? 32 : 5384, capacity = capped ? 200 : offered[0];
    options.guard.slots = 8;
    options.owner_max_pct = capped ? 1 : 90;
    options.owner_low_pct = 50;
    // With a 1% cap, vacant slots cover the low mark until Allocate.
    // Force the uncapped wave through foreground irrespective of timing.
    if (capped) options.ahead = 0.70;
    store->block_first = true;
    store->decide = [uncertain, capped](size_t index, const auto& blocks) {
      if (uncertain && index == 4)
        throw BackingStoreCompletionUnknown("no completion proof after four busy chunks");
      std::vector<bool> ok(blocks.size(), capped);
      if (capped || index < 4) return ok;
      // Spread exactly the configured successes over each remaining suffix.
      for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& key = blocks[i].key;
        const unsigned r = key.at(0) - '0';
        if (r >= 4) throw std::logic_error("invalid test rank");
        const auto j = std::stoul(key.substr(2)) - 8;
        const uint32_t span = offered[r] - 8;
        ok[i] = (j + 1) * taken[r] / span > j * taken[r] / span;
      }
      return ok;
    };
    ASSERT_NO_FATAL_FAILURE(Start(4, capacity));
    ASSERT_NO_FATAL_FAILURE(Prefill(total, capped));
    if (!capped) {
      for (unsigned r = 0; r < 4; ++r)
        ASSERT_NO_FATAL_FAILURE(Claim(std::to_string(r), offered[r]));
      EXPECT_EQ(State("0").ownership_debt, total);
    }
    std::vector<std::future<AllocateResult>> jobs(4);
    unsigned queued = 0;
    for (unsigned r : {1, 3, 0, 2}) {
      const auto id = std::to_string(r);
      if (capped) {
        ASSERT_NO_FATAL_FAILURE(Claim(id, 8));
        EXPECT_EQ(State(id).ownership_debt, 8u);  // 1% of four 200-slot pools.
      }
      jobs[r] = std::async(std::launch::async,
                           [this, id, capacity] { return dest->Allocate(id, capacity); });
      if (!queued) {
        ASSERT_TRUE(store->WaitFirst());
      } else {
        ASSERT_TRUE(Wait([&] { return dest->GuardStats().waiting == queued; }));
      }
      ++queued;
      // Unindexing releases indexed ownership debt before write admission.
      if (capped) EXPECT_EQ(State(id).ownership_debt, 0u);
    }
    ASSERT_EQ(source->Allocate("p", total).slots.size(), total);
    EXPECT_EQ(source->Stats().front().ownership_skipped, total);
    EXPECT_EQ(source->Stats().front().offered_slots, 0u);
    EXPECT_EQ(dest->GuardStats().active_slots, 8u);
    EXPECT_EQ(dest->GuardStats().calls, 1u);
    EXPECT_EQ(State("0").ownership_debt, 0u);
    EXPECT_EQ(dest->GuardStats().waiting, 3u);
    for (unsigned r = 0; r < 4; ++r) {
      const auto id = std::to_string(r);
      EXPECT_EQ(jobs[r].wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
      EXPECT_EQ(State(id).held, capacity);
      for (uint32_t i = 0; i < (capped ? 8 : offered[r]); ++i)
        ASSERT_FALSE(dest->Apply(id, {{OpKind::kPublish, i, "premature"}}).ok);
    }
    store->Resume();
    unsigned quarantined = 4;
    for (unsigned r = 0; r < 4; ++r) {
      const auto result = jobs[r].get();
      const auto id = std::to_string(r);
      if (!result.status.ok) {
        ASSERT_TRUE(uncertain);
        ASSERT_EQ(quarantined, 4u);
        quarantined = r;
        EXPECT_TRUE(result.slots.empty());
        EXPECT_FALSE(dest->Detach(id).ok);
        EXPECT_FALSE(dest->Allocate(id, 1).status.ok);
        continue;
      }
      ASSERT_EQ(result.slots.size(), capacity);
      EXPECT_EQ(State(id).offered_slots, capped || uncertain ? 8u : offered[r]);
      EXPECT_EQ(State(id).lost_slots, capped ? 0u : offered[r] - (uncertain ? 0 : taken[r]));
      std::vector<Op> release;
      for (const auto slot : result.slots) release.push_back({OpKind::kRelease, slot, ""});
      ASSERT_TRUE(dest->Apply(id, release).ok);
      ASSERT_EQ(dest->Allocate(id, capacity).slots.size(), capacity);
    }
    const auto g = dest->GuardStats();
    EXPECT_EQ(store->peak, 1);
    EXPECT_EQ(g.peak_slots, 8u);
    EXPECT_EQ(g.peak_bytes, 8 * 20u);
    EXPECT_EQ(g.waiting + g.shed_slots + g.ahead_slots, 0u);
    EXPECT_EQ(g.bytes, g.foreground_slots * 20);
    EXPECT_EQ(g.backoffs, capped ? 0u : 4u);
    EXPECT_EQ(g.foreground_slots, g.accepted_slots + g.refused_slots + g.active_slots);
    EXPECT_EQ(g.unissued_foreground, g.stopped_slots);
    EXPECT_EQ(store->keys.size(), g.foreground_slots);
    uint32_t seen[4] = {};
    for (const auto& key : store->keys) {
      const unsigned r = key.at(0) - '0';
      ASSERT_LT(r, 4u);
      ASSERT_EQ(key, std::to_string(r) + "/" + std::to_string(seen[r]++));
    }
    if (uncertain) {
      ASSERT_LT(quarantined, 4u);
      ASSERT_EQ(g.calls, 5u);
      EXPECT_EQ(g.active_slots, 8u);
      EXPECT_EQ(g.unknown_slots, 8u);
      EXPECT_EQ(g.quarantined_tail, offered[quarantined] - 16);
      EXPECT_EQ(g.stopped_slots, total - offered[quarantined] - 24);
      EXPECT_EQ(g.foreground_slots + g.stopped_slots + g.quarantined_tail, total);

      // The D-wide stop survives the loss of a single source pool. No
      // unaffected sibling can safely ask P to surrender a fresh key.
      const auto id = std::to_string((quarantined + 1) % 4);
      const auto before = State(id);
      ASSERT_NO_FATAL_FAILURE(NextClaim(id));
      ASSERT_TRUE(Wait([&] {
        const auto s = State(id);
        return s.ownership_denied != before.ownership_denied ||
               s.ownership_granted != before.ownership_granted;
      }));
      EXPECT_EQ(State(id).ownership_denied, before.ownership_denied + 1);
      ASSERT_EQ(source->Allocate("p", 1).slots.size(), 1u);
      EXPECT_EQ(source->Stats().front().written_back_slots, 1u);
      ASSERT_EQ(dest->Allocate(id, 1).slots.size(), 1u);
      EXPECT_EQ(State(id).lost_slots, before.lost_slots);
      EXPECT_EQ(dest->GuardStats().stopped_slots, g.stopped_slots);
      EXPECT_EQ(dest->GuardStats().calls, g.calls);
      return;
    }
    EXPECT_EQ(g.calls, capped ? 4u : 674u);
    EXPECT_EQ(g.foreground_slots, total);
    EXPECT_EQ(g.accepted_slots, capped ? total : 2560u);
    EXPECT_EQ(g.active_slots + g.stopped_slots + g.unknown_slots, 0u);
    // A later healthy transfer must still drain and release its source.
    store->decide = {};
    const auto granted = State("0").ownership_granted;
    ASSERT_NO_FATAL_FAILURE(NextClaim("0"));
    ASSERT_TRUE(Wait([&] { return State("0").ownership_granted == granted + 1; }));
    ASSERT_EQ(dest->Allocate("0", 1).slots.size(), 1u);
    EXPECT_EQ(dest->GuardStats().accepted_slots, g.accepted_slots + 1);
  }
};

TEST_F(L1BurstTest, FourRanksBusyPartialAndHealthyAgain) { Burst(false); }
TEST_F(L1BurstTest, UnknownAfterBusyKeepsPermitAndQuarantinesOnlyItsSource) { Burst(true); }
TEST_F(L1BurstTest, IndexedOnePercentAndPendingPinsAreSeparate) { Burst(false, true); }

}  // namespace
}  // namespace mori::umbp::l1
