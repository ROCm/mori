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
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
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
  CopyOutcome CopyBatchTracked(int device, const std::vector<Fragment>& fragments) override {
    ++copies;
    {
      std::lock_guard<std::mutex> lock(mutex_);  // one call a part, side by side
      last_fragments = fragments;
      if (!std::is_sorted(fragments.begin(), fragments.end(),
                          [](const auto& a, const auto& b) { return a.dst < b.dst; }))
        unsorted.insert(device);
    }
    if (on_copy) on_copy();
    const CopyOutcome& result = device == failing_device ? failure : outcome;
    if (!result.ok) return result;
    for (const auto& fragment : fragments) std::memcpy(fragment.dst, fragment.src, fragment.bytes);
    return result;
  }
  std::atomic<int> imports{0}, unimports{0}, copies{0};
  bool fail_import = false;
  CopyOutcome outcome{true, true, {}};
  int failing_device = -1;  // whose copies come out as `failure`
  CopyOutcome failure;
  std::vector<Fragment> last_fragments;
  std::set<int> unsorted;  // devices given a batch not in the order of its destinations
  std::function<void()> on_copy;
  std::function<void()> on_import;
  std::function<void(int, void*)> on_unimport;

 private:
  std::shared_ptr<Directory> directory_;
  std::mutex mutex_;
};

class LoopPeer final : public PeerApi {
 public:
  explicit LoopPeer(PoolManager* owner) : owner(owner) {}
  PeerProbeResult Probe(const std::string& group, const std::vector<std::string>& keys,
                        const std::vector<uint64_t>& units,
                        const std::string& layout = "") override {
    ++probes;
    if (on_probe) on_probe();
    if (before_max_keys && keys.size() > 128) {
      return {Status::Error("oversized request"), owner->Incarnation()};
    }
    auto result = owner->Probe(group, keys, units, layout);
    if (before_max_keys) result.max_keys = 0;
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
  PoolManager* owner;
  std::atomic<int> probes{0}, acquires{0}, releases{0}, holds{0}, holds_answered{0};
  std::atomic<bool> block_holds{false};
  std::atomic<bool> lose_release{false};
  std::atomic<bool> restarted{false};
  std::atomic<bool> throw_release{false};
  // A server from before it said how many keys it takes: it takes 128.
  std::atomic<bool> before_max_keys{false};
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

// One group can hold pools of several shapes. A key only a pool of another shape
// has is not there for the reader, whatever pool the key before it was in.
TEST_F(L1PeerTest, AKeyInAPoolOfAnotherShapeEndsTheRead) {
  for (uint32_t part : {0u, 1u}) {
    const std::string handle = Descriptor(3 + part, kBytes);
    (*directory)[handle] = std::vector<unsigned char>(kBytes);
    if (part == 0) handles["wide"] = handle;
    ASSERT_TRUE(
        source->Attach("wide", "g", part, kBytes, {handle, 0, "hip_fabric"}, PartSpec{part, 2})
            .status.ok);
    const auto bound =
        source->BindLayout("wide", part == 0 ? kLayout : Layout{kSlots, {{8, 7}}}, part);
    ASSERT_TRUE(bound.ok) << bound.error;
  }
  Publish(*source, "src", {"a", "c"});
  Publish(*source, "wide", {"b"});
  auto read = Read("narrow");
  read.keys = {"a", "c", "b"};
  EXPECT_EQ(source->Probe("g", read.keys, read.unit_bytes).available, 2u);
  auto got = source->AcquireRead(read);
  EXPECT_EQ(got.available, 2u);
  EXPECT_EQ(got.sources.size(), 1u);
  read = Read("wide");
  read.keys = {"b", "a"};
  read.unit_bytes = {16, 4, 7};
  read.layout = "parts-v1:[16,4,][7,]";
  EXPECT_EQ(source->Probe("g", read.keys, read.unit_bytes, read.layout).available, 1u);
  got = source->AcquireRead(read);
  EXPECT_EQ(got.available, 1u);
  ASSERT_EQ(got.sources.size(), 1u);
  EXPECT_EQ(got.sources[0].size(), 3u);
  for (const char* operation : {"narrow", "wide"}) {
    EXPECT_TRUE(source->ReleaseRead(Read(operation).operation_id, source->Incarnation(), true).ok);
  }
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
  EXPECT_EQ(replay.sources.size(), first.sources.size());
  EXPECT_EQ(replay.slots.size(), first.slots.size());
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
  ASSERT_EQ(replay.sources.size(), 1u);
  for (const auto& region : replay.sources[0]) EXPECT_EQ(region.handle_index, 0u);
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

// Reads of a peer that takes 128 keys a call, unless a test says otherwise.
class L1PeerFetchTest : public L1PeerTest {
 protected:
  void SetUp() override { SetUp(300); }
  void SetUp(uint32_t slots) {
    layout = {slots, {{0, 16}, {slots * uint64_t{16} + 16, 4}}};
    arena_bytes = slots * uint64_t{20} + 32;
    L1PeerTest::SetUp();
    peer->before_max_keys = true;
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
    if (fault == "WrongUnit") ++read.sources.back().back().bytes;
    if (fault == "OutOfRange") read.sources.back().back().offset = UINT64_MAX;
    if (fault == "HandleIndex") read.sources.back().back().handle_index = read.handles.size();
    if (fault == "Descriptor") read.handles.back()[0] = '!';
    if (fault == "MissingRegion") read.sources.back().pop_back();
    if (fault == "SourceIndex") read.slots.back().source = read.sources.size();
    if (fault == "SlotPastTheEnd") read.slots.back().slot = 400;
    if (fault == "LastSlotNumber") read.slots.front().slot = UINT32_MAX;
    if (fault == "MissingSlot") read.slots.pop_back();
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
                                           "OutOfRange", "HandleIndex", "Descriptor",
                                           "MissingRegion", "SourceIndex", "SlotPastTheEnd",
                                           "LastSlotNumber", "MissingSlot"),
                         [](const auto& info) { return info.param; });

// A peer that says how many keys it takes is asked for that many at once.
class L1PeerLongReadTest : public L1PeerFetchTest {
 protected:
  void SetUp() override {
    L1PeerFetchTest::SetUp(2500);
    peer->before_max_keys = false;
    limit = source->Probe("g", {}, {16, 4}).max_keys;
    ASSERT_GT(limit, 128u);
    ASSERT_LT(limit, keys.size());
    peer->on_acquire = [&](PeerReadResult&) { asked.push_back(peer->last.keys.size()); };
  }
  std::vector<size_t> Windows(size_t first) const {
    std::vector<size_t> windows{first};
    for (size_t left = keys.size() - first; left > 0; left -= windows.back())
      windows.push_back(std::min<size_t>(left, limit));
    return windows;
  }
  void Forget() {
    asked.clear();
    std::fill(directory->at(handles["dst"]).begin(), directory->at(handles["dst"]).end(), 0xDA);
  }
  uint32_t limit = 0;
  std::vector<size_t> asked;
};

TEST_F(L1PeerLongReadTest, AsksForAsManyKeysAsThePeerSaidItTakes) {
  // Nothing is known of the peer before its first answer.
  ExpectPrefix(dest->Fetch("dst", keys, options), keys.size());
  EXPECT_EQ(asked, Windows(128));
  Forget();
  ExpectPrefix(dest->Fetch("dst", keys, options), keys.size());
  EXPECT_EQ(asked, Windows(limit));
  EXPECT_EQ(peer->releases, peer->acquires);
  EXPECT_EQ(dest_api->imports - dest_api->unimports, 1);
  // One more than it takes, it refuses.
  std::vector<std::string> many(limit + 1, "0");
  EXPECT_FALSE(source->Probe("g", many, {16, 4}).status.ok);
  auto read = Read("many");
  read.keys = many;
  EXPECT_FALSE(source->AcquireRead(read).status.ok);
  many.pop_back();
  EXPECT_EQ(source->Probe("g", many, {16, 4}).available, limit);
}

TEST_F(L1PeerLongReadTest, AProbeIsTheHintForOneReadOfAllItFound) {
  ExpectPrefix(dest->Fetch("dst", keys, options), keys.size());
  Forget();
  const std::vector<std::string> run(keys.begin(), keys.begin() + 700);
  EXPECT_EQ(Probe(run).available, run.size());
  const int probes = peer->probes;
  ExpectPrefix(dest->Fetch("dst", run, options), run.size());
  EXPECT_EQ(peer->probes, probes);
  EXPECT_EQ(asked, (std::vector<size_t>{run.size()}));
}

TEST_F(L1PeerLongReadTest, AnOlderServerInThePeersPlaceIsAskedForLess) {
  ExpectPrefix(dest->Fetch("dst", keys, options), keys.size());
  Forget();
  peer->before_max_keys = true;
  int probes = peer->probes;
  // It refuses the first question, and is asked again at once.
  ExpectPrefix(dest->Fetch("dst", keys, options), keys.size());
  EXPECT_EQ(asked.size(), (keys.size() + 127) / 128);
  EXPECT_EQ(*std::max_element(asked.begin(), asked.end()), 128u);
  EXPECT_EQ(peer->probes - probes, static_cast<int>(asked.size()) + 1);
  // One that does not answer at all is asked once.
  peer->before_max_keys = false;
  ExpectPrefix(dest->Fetch("dst", keys, options), keys.size());
  peer->on_probe_result = [](PeerProbeResult& probe) { probe = {Status::Error("unreachable")}; };
  probes = peer->probes;
  EXPECT_TRUE(dest->Fetch("dst", keys, options).slots.empty());
  EXPECT_EQ(peer->probes - probes, 1);
}

TEST_F(L1PeerLongReadTest, OneReadStopsAtTheFirstMissingKeyAndPinsNothingAfterIt) {
  ExpectPrefix(dest->Fetch("dst", keys, options), keys.size());
  Forget();
  ASSERT_TRUE(source->Apply("src", {{OpKind::kPublish, 500, "hole"}}).ok);
  bool pinned = false, past = false;
  peer->on_acquire = [&](PeerReadResult& read) {
    EXPECT_EQ(read.available, 500u);
    pinned = !source->Apply("src", {{OpKind::kPublish, 499, "changed"}}).ok;
    past = source->Apply("src", {{OpKind::kPublish, 501, keys[501]}}).ok;
  };
  ExpectPrefix(dest->Fetch("dst", keys, options), 500);
  EXPECT_TRUE(pinned);
  EXPECT_TRUE(past);
  EXPECT_TRUE(source->Detach("src").ok);
  EXPECT_TRUE(dest->Detach("dst").ok);
}

// The backend checks and plans hundreds of thousands of fragments in one pass
// when they come in the order of their destinations, whatever order the keys'
// slots are in.
TEST_F(L1PeerLongReadTest, BatchesComeInTheOrderOfTheirDestinations) {
  std::reverse(options.dst_slots.begin(), options.dst_slots.end());
  for (size_t i = 0; i + 7 < options.dst_slots.size(); i += 5)
    std::swap(options.dst_slots[i], options.dst_slots[i + 7]);
  const auto result = dest->Fetch("dst", keys, options);
  ASSERT_EQ(result.slots, options.dst_slots);
  EXPECT_TRUE(dest_api->unsorted.empty());
  for (size_t k = 0; k < keys.size(); ++k)
    ASSERT_TRUE(Equals("dst", options.dst_slots[k], static_cast<unsigned char>(11 + k))) << k;
}

// What a read comes to is bounded as well as how many keys it names: 1,024
// regions of 512 keys, and 8 keys for a peer that does not say what it takes.
TEST_F(L1PeerTest, AReadOfManyRegionsNamesFewerKeys) {
  layout = {700, {}};
  for (uint64_t r = 0; r < 1024; ++r) layout.regions.push_back({r * layout.num_slots, 1});
  arena_bytes = layout.regions.size() * layout.num_slots;
  Attach(*source, "many", 3, "m");
  Attach(*dest, "into", 4, "m");
  std::vector<std::string> keys;
  for (uint32_t i = 0; i < layout.num_slots; ++i) keys.push_back(std::to_string(i));
  Publish(*source, "many", keys);
  FetchOptions options;
  options.dst_slots = dest->Allocate("into", keys.size()).slots;
  std::vector<size_t> asked;
  peer->on_acquire = [&](PeerReadResult&) { asked.push_back(peer->last.keys.size()); };
  EXPECT_EQ(dest->Fetch("into", keys, options).slots, options.dst_slots);
  EXPECT_EQ(asked, (std::vector<size_t>{8, 512, 180}));
  for (size_t k = 0; k < keys.size(); ++k)
    ASSERT_TRUE(Equals("into", options.dst_slots[k], static_cast<unsigned char>(11 + k))) << k;
}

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

class L1MultipartPeer : public ::testing::TestWithParam<bool> {};
INSTANTIATE_TEST_SUITE_P(Peers, L1MultipartPeer, ::testing::Bool(),
                         [](const auto& info) { return info.param ? "Older" : "Current"; });

TEST_P(L1MultipartPeer, CanonicalM3ShapeCopiesAcrossPartitions) {
  for (uint32_t src_parts : {1u, 4u}) {
    for (uint32_t dst_parts : {1u, 4u}) {
      auto directory = std::make_shared<Directory>();
      auto src_api = std::make_shared<TestMemory>(directory);
      auto dst_api = std::make_shared<TestMemory>(directory);
      PoolManager source(src_api), dest(dst_api);
      auto peer = std::make_shared<LoopPeer>(&source);
      peer->before_max_keys = GetParam();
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
        ASSERT_EQ(read.sources.size(), 1u);
        EXPECT_EQ(read.sources[0].size(), 380u);
        EXPECT_FALSE(read.layout.empty());
        EXPECT_EQ(read.handles.size(), src_parts);
      };
      auto got = dest.Fetch("dst", keys, options);
      ASSERT_TRUE(got.status.ok) << got.status.error;
      ASSERT_EQ(got.slots, options.dst_slots);
      // 380 regions: at most 21 keys a grant for an older peer.
      EXPECT_EQ(peer->acquires, GetParam() ? 2 : 1);
      EXPECT_EQ(peer->releases, peer->acquires);
      EXPECT_TRUE(dst_api->unsorted.empty());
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
                dest_api->failing_device = 1;
                dest_api->failure = {false, false, "second GPU unknown"};
                const auto got = dest->Fetch("dst", {"a"}, options);
                const bool retained = got.completion_unknown && got.slots.empty() &&
                                      !got.status.ok && peer->releases == 0 &&
                                      dest_api->unimports == 1 && !dest->Detach("dst").ok &&
                                      !source->Apply("src", {{OpKind::kPublish, 0, "changed"}}).ok;
                _exit(retained ? 0 : 1);
              }()),
              ::testing::ExitedWithCode(0), "");
  dest_api->failing_device = 1;
  dest_api->failure = {false, true, "second device failed, drained"};
  const auto failed = dest->Fetch("dst", {"a"}, options);
  EXPECT_TRUE(failed.slots.empty());
  EXPECT_FALSE(failed.completion_unknown);
  EXPECT_EQ(peer->releases, 1);
  dest_api->failing_device = -1;
  // Neither GPU's copy waits for the other's.
  std::promise<void> both;
  auto arrived = both.get_future().share();
  std::atomic<int> under_way{0};
  dest_api->on_copy = [&] {
    if (++under_way == 2) both.set_value();
    EXPECT_EQ(arrived.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  };
  EXPECT_EQ(dest->Fetch("dst", {"a"}, options).slots, options.dst_slots);
  dest_api->on_copy = {};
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

}  // namespace
}  // namespace mori::umbp::l1
