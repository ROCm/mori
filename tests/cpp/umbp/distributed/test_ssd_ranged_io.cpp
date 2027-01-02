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

// Check advertised ranged I/O and returned bytes together. Device read sizes are covered in
// test_ssd_backend.cpp.

#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "scoped_env.h"
#include "umbp/common/config.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/pool_client.h"
#include "umbp/local/host_mem_allocator.h"
#include "umbp/standalone/standalone_server.h"
#include "umbp/umbp_client.h"

namespace mori::umbp {
namespace {

using test::ScopedEnv;

namespace fs = std::filesystem;

constexpr size_t kPageSize = 4096;
constexpr size_t kObjectSize = kPageSize;
constexpr size_t kScratchSize = 8 * kObjectSize;
// A single page of DRAM ~= no capacity, so a put from this node must route out.
constexpr size_t kNoCapacity = kPageSize;

std::vector<char> Pattern(size_t size, unsigned seed) {
  std::vector<char> out(size);
  for (size_t i = 0; i < size; ++i) {
    out[i] = static_cast<char>(((i * 31) + seed * 7 + 11) & 0xff);
  }
  return out;
}

bool WaitForExists(IUMBPClient* client, const std::string& key) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    const auto found = client->BatchExists({key});
    if (found.size() == 1 && found[0]) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  const auto found = client->BatchExists({key});
  return found.size() == 1 && found[0];
}

uintptr_t Addr(void* p) { return reinterpret_cast<uintptr_t>(p); }
uintptr_t Addr(const void* p) { return reinterpret_cast<uintptr_t>(p); }

class SsdRangedIoTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static std::atomic<uint64_t> counter{0};
    ssd_dir_ = fs::temp_directory_path() / ("umbp_ssd_ranged_" + std::to_string(::getpid()) + "_" +
                                            std::to_string(counter.fetch_add(1)));
    fs::remove_all(ssd_dir_);

    MasterServerConfig master_cfg;
    master_cfg.listen_address = "0.0.0.0:0";
    // The registry derives a 2 s client heartbeat from this TTL.  Left at the
    // default, every WaitForExists below sits out a full publication interval.
    master_cfg.registry_config.heartbeat_ttl = std::chrono::seconds(4);
    master_ = std::make_unique<MasterServer>(std::move(master_cfg));
    server_thread_ = std::thread([this] { master_->Run(); });
    for (int i = 0; i < 50 && master_->GetBoundPort() == 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_NE(master_->GetBoundPort(), 0) << "Master failed to start";
    master_addr_ = "localhost:" + std::to_string(master_->GetBoundPort());
  }

  void TearDown() override {
    for (auto& c : clients_) {
      if (c) c->Close();
    }
    clients_.clear();
    if (master_) master_->Shutdown();
    if (server_thread_.joinable()) server_thread_.join();
    std::error_code ec;
    fs::remove_all(ssd_dir_, ec);
  }

  UMBPConfig BaseConfig(const std::string& node_id, size_t ranged_scratch_size) {
    UMBPConfig config;
    config.dram.use_hugepages = false;
    // The SSD tier's own knobs live on UMBPConfig, not on the distributed
    // block: DistributedClient lowers config.ssd into PeerSsdConfig::ssd, and
    // only the *enabled* flag comes from the medium selector.
    config.ssd.storage_dir = ssd_dir_.string();
    config.ssd.capacity_bytes = 64ULL * 1024 * 1024;
    config.ssd.io.backend = UMBPIoBackend::Posix;  // avoid io_uring container flakiness

    UMBPDistributedConfig distributed;
    distributed.master_config.node_id = node_id;
    distributed.master_config.node_address = "127.0.0.1";
    distributed.master_config.master_address = master_addr_;
    distributed.io_engine.host = "0.0.0.0";
    distributed.io_engine.port = 0;
    // Let gRPC bind the peer port directly to avoid a race between probing and binding on shared
    // CI hosts.
    distributed.auto_peer_service_port = true;
    distributed.dram_page_size = kPageSize;
    // Smaller than one object, so a remote ranged transfer can only pass
    // through the registered arena and never the legacy staging path.
    distributed.staging_buffer_size = 1024;
    distributed.ranged_scratch_size = ranged_scratch_size;
    // Off, so a remote read stays remote and the assertions describe the SSD
    // peer rather than a re-cached copy on the reader.
    distributed.cache_remote_fetches = false;
    distributed.ssd_staging_buffer_slots = 8;
    config.distributed = std::move(distributed);
    return config;
  }

  UMBPConfig SsdConfig(const std::string& node_id, size_t ranged_scratch_size = kScratchSize) {
    auto config = BaseConfig(node_id, ranged_scratch_size);
    // The selector IS the opt-in: this is what sets PeerSsdConfig::enabled.
    config.distributed->medium = UMBPMedium::SSD;
    // Present and to be ignored -- an SSD node gets no host pool whatever this
    // says (see test_medium_selection.cpp).
    config.dram.capacity_bytes = 8 << 20;
    return config;
  }

  UMBPConfig DramConfig(const std::string& node_id, size_t capacity,
                        size_t ranged_scratch_size = kScratchSize) {
    auto config = BaseConfig(node_id, ranged_scratch_size);
    config.distributed->medium = UMBPMedium::DRAM;
    config.dram.capacity_bytes = capacity;
    return config;
  }

  IUMBPClient* Start(UMBPConfig config) {
    std::string validation_error;
    EXPECT_TRUE(config.Validate(&validation_error)) << validation_error;
    auto client = CreateUMBPClient(config);
    if (client == nullptr) return nullptr;
    clients_.push_back(std::move(client));
    return clients_.back().get();
  }

  fs::path ssd_dir_;
  std::string master_addr_;
  std::unique_ptr<MasterServer> master_;
  std::thread server_thread_;
  std::vector<std::unique_ptr<IUMBPClient>> clients_;
};

TEST_F(SsdRangedIoTest, SsdMediumSupportsRangedIoOnceTheArenaExists) {
  auto* without = Start(SsdConfig("ssd-no-scratch", /*ranged_scratch_size=*/0));
  ASSERT_NE(without, nullptr);
  EXPECT_EQ(without->GetDeploymentMode(), UMBPDeploymentMode::Distributed);
  EXPECT_FALSE(without->SupportsRangedIO()) << "the arena is still the opt-in on SSD";

  auto* with = Start(SsdConfig("ssd-with-scratch"));
  ASSERT_NE(with, nullptr);
  EXPECT_TRUE(with->SupportsRangedIO()) << "medium must no longer be a condition";
}

// Check SupportsRangedIO separately because the entry points can forward calls even when the
// client advertises no support.

// Use a whole-object read so equal mapping errors on both ranged paths cannot cancel out.
TEST_F(SsdRangedIoTest, LocalRangedPutAssemblesTheObjectOnSsd) {
  auto* node = Start(SsdConfig("ssd-local-put"));
  ASSERT_NE(node, nullptr);
  ASSERT_TRUE(node->SupportsRangedIO());

  const std::string key = "ssd-ranged-local-put";
  const auto object = Pattern(kObjectSize, 1);
  const size_t quarter = kObjectSize / 4;

  // Deliberately out of order: the ranges tile the object, but the caller
  // supplies them middle-first.
  const std::vector<uintptr_t> srcs = {Addr(object.data() + quarter), Addr(object.data()),
                                       Addr(object.data() + 2 * quarter)};
  const std::vector<size_t> sizes = {quarter, quarter, kObjectSize - 2 * quarter};
  const std::vector<size_t> offsets = {quarter, 0, 2 * quarter};

  auto put = node->BatchPutRanges({key}, {kObjectSize}, {srcs}, {sizes}, {offsets});
  ASSERT_EQ(put, std::vector<bool>({true}));
  ASSERT_TRUE(WaitForExists(node, key));

  std::vector<char> whole(kObjectSize, 0);
  auto got = node->BatchGet({key}, {Addr(whole.data())}, {whole.size()});
  ASSERT_EQ(got, std::vector<bool>({true}));
  EXPECT_EQ(whole, object) << "ranges landed at the wrong offsets on the device";
}

// The read direction, against an object written the ordinary way -- so a
// failure here is the ranged read, not a ranged write that happened to agree.
TEST_F(SsdRangedIoTest, LocalRangedGetReadsASubsetFromSsd) {
  auto* node = Start(SsdConfig("ssd-local-get"));
  ASSERT_NE(node, nullptr);
  ASSERT_TRUE(node->SupportsRangedIO());

  const std::string key = "ssd-ranged-local-get";
  const auto object = Pattern(kObjectSize, 2);
  ASSERT_EQ(node->BatchPut({key}, {Addr(object.data())}, {object.size()}),
            std::vector<bool>({true}));
  ASSERT_TRUE(WaitForExists(node, key));

  // Two disjoint windows that do NOT tile the object -- the read side is a
  // subset, which is what separates it from a whole-object read.
  std::vector<char> head(64, 0);
  std::vector<char> middle(128, 0);
  const std::vector<uintptr_t> dsts = {Addr(head.data()), Addr(middle.data())};
  const std::vector<size_t> sizes = {head.size(), middle.size()};
  const std::vector<size_t> offsets = {0, kObjectSize / 2};

  auto got = node->BatchGetRanges({key}, {dsts}, {sizes}, {offsets});
  ASSERT_EQ(got, std::vector<bool>({true}));
  EXPECT_EQ(std::memcmp(head.data(), object.data(), head.size()), 0);
  EXPECT_EQ(std::memcmp(middle.data(), object.data() + kObjectSize / 2, middle.size()), 0);
}

TEST_F(SsdRangedIoTest, LocalBatchLargerThanTheStagingArenaIsServedInFull) {
  auto* node = Start(SsdConfig("ssd-local-oversized"));
  ASSERT_NE(node, nullptr);
  ASSERT_TRUE(node->SupportsRangedIO());

  constexpr size_t kKeys = 20;  // 20 one-page objects against an 8-page arena
  std::vector<std::string> keys;
  std::vector<std::vector<char>> objects;
  for (size_t k = 0; k < kKeys; ++k) {
    keys.push_back("ssd-oversized-" + std::to_string(k));
    objects.push_back(Pattern(kObjectSize, static_cast<unsigned>(10 + k)));
    ASSERT_EQ(node->BatchPut({keys.back()}, {Addr(objects.back().data())}, {kObjectSize}),
              std::vector<bool>({true}));
  }
  for (const auto& key : keys) ASSERT_TRUE(WaitForExists(node, key));

  // Back to back: each call's staging must be back before the next needs it.
  for (int pass = 0; pass < 3; ++pass) {
    std::vector<std::vector<char>> got(kKeys, std::vector<char>(128, 0));
    std::vector<std::vector<uintptr_t>> dsts(kKeys);
    std::vector<std::vector<size_t>> sizes(kKeys, {128});
    std::vector<std::vector<size_t>> offsets(kKeys, {kObjectSize / 4});
    for (size_t k = 0; k < kKeys; ++k) dsts[k] = {Addr(got[k].data())};
    auto ranged = node->BatchGetRanges(keys, dsts, sizes, offsets);
    ASSERT_EQ(ranged, std::vector<bool>(kKeys, true)) << "pass " << pass;
    for (size_t k = 0; k < kKeys; ++k) {
      EXPECT_EQ(std::memcmp(got[k].data(), objects[k].data() + kObjectSize / 4, 128), 0)
          << "key " << k << " pass " << pass;
    }

    std::vector<std::vector<char>> whole(kKeys, std::vector<char>(kObjectSize, 0));
    std::vector<uintptr_t> whole_dsts;
    for (auto& w : whole) whole_dsts.push_back(Addr(w.data()));
    auto plain = node->BatchGet(keys, whole_dsts, std::vector<size_t>(kKeys, kObjectSize));
    ASSERT_EQ(plain, std::vector<bool>(kKeys, true)) << "pass " << pass;
    for (size_t k = 0; k < kKeys; ++k) EXPECT_EQ(whole[k], objects[k]) << "key " << k;
  }
}

// A ranged get must touch the requested bytes and nothing else.  Guard bytes
// on either side of the destination catch an implementation that quietly
// copies the whole staged object out -- which, on SSD, is precisely the shape
// the staging arena makes easy to do by accident.
TEST_F(SsdRangedIoTest, LocalRangedGetWritesOnlyTheRequestedBytes) {
  auto* node = Start(SsdConfig("ssd-local-subset"));
  ASSERT_NE(node, nullptr);
  ASSERT_TRUE(node->SupportsRangedIO());

  const std::string key = "ssd-ranged-subset";
  const auto object = Pattern(kObjectSize, 3);
  ASSERT_EQ(node->BatchPut({key}, {Addr(object.data())}, {object.size()}),
            std::vector<bool>({true}));
  ASSERT_TRUE(WaitForExists(node, key));

  constexpr size_t kGuard = 32;
  constexpr size_t kWanted = 96;
  std::vector<char> buffer(kGuard + kWanted + kGuard, 0x7E);
  const std::vector<uintptr_t> dsts = {Addr(buffer.data() + kGuard)};
  const std::vector<size_t> sizes = {kWanted};
  const std::vector<size_t> offsets = {kObjectSize - kWanted};  // the object's tail

  auto got = node->BatchGetRanges({key}, {dsts}, {sizes}, {offsets});
  ASSERT_EQ(got, std::vector<bool>({true}));
  EXPECT_EQ(std::memcmp(buffer.data() + kGuard, object.data() + kObjectSize - kWanted, kWanted), 0);
  for (size_t i = 0; i < kGuard; ++i) {
    EXPECT_EQ(buffer[i], 0x7E) << "leading guard clobbered at " << i;
    EXPECT_EQ(buffer[kGuard + kWanted + i], 0x7E) << "trailing guard clobbered at " << i;
  }
}

// Unlike Pattern (period 256), a window rebased by a wrong 4 KiB multiple cannot match.
std::vector<char> Aperiodic(size_t size, unsigned seed) {
  std::vector<char> out(size);
  for (size_t i = 0; i < size; ++i) {
    out[i] = static_cast<char>(((i * 131) ^ (i / 4093) ^ (i >> 8) ^ (seed * 29)) & 0xff);
  }
  return out;
}

// Each pass reads two unaligned ranges per object, exercising rebasing across multi-page objects.
TEST_F(SsdRangedIoTest, LocalRangedGetOfLargeObjectsFollowsTheirExtents) {
  auto config = SsdConfig("ssd-local-extent");
  config.distributed->ssd_staging_buffer_slots = 32;  // 32 x 4 KiB pages
  auto* node = Start(std::move(config));
  ASSERT_NE(node, nullptr);
  ASSERT_TRUE(node->SupportsRangedIO());

  constexpr size_t kLarge = 16 * kPageSize;  // half the arena: stages whole only alone
  constexpr size_t kKeys = 6;
  std::vector<std::string> keys;
  std::vector<std::vector<char>> objects;
  for (size_t k = 0; k < kKeys; ++k) {
    keys.push_back("ssd-extent-" + std::to_string(k));
    objects.push_back(Aperiodic(kLarge, static_cast<unsigned>(k + 1)));
    ASSERT_EQ(node->BatchPut({keys.back()}, {Addr(objects.back().data())}, {kLarge}),
              std::vector<bool>({true}));
  }
  for (const auto& key : keys) ASSERT_TRUE(WaitForExists(node, key));

  // Each group: two disjoint ranges spanning a few pages, off page boundaries.
  const std::vector<std::vector<size_t>> group_offsets = {{20000, 30000}, {41000, 47000}};
  const std::vector<std::vector<size_t>> group_sizes = {{3000, 2000}, {5000, 1234}};
  for (size_t g = 0; g < group_offsets.size(); ++g) {
    constexpr size_t kGuard = 16;
    std::vector<std::vector<char>> bufs;
    std::vector<std::vector<uintptr_t>> dsts(kKeys);
    std::vector<std::vector<size_t>> sizes(kKeys, group_sizes[g]);
    std::vector<std::vector<size_t>> offsets(kKeys, group_offsets[g]);
    for (size_t k = 0; k < kKeys; ++k) {
      for (size_t r = 0; r < 2; ++r) {
        bufs.emplace_back(kGuard + group_sizes[g][r] + kGuard, 0x5A);
        dsts[k].push_back(Addr(bufs.back().data() + kGuard));
      }
    }
    auto got = node->BatchGetRanges(keys, dsts, sizes, offsets);
    ASSERT_EQ(got, std::vector<bool>(kKeys, true)) << "group " << g;
    for (size_t k = 0; k < kKeys; ++k) {
      for (size_t r = 0; r < 2; ++r) {
        const auto& buf = bufs[k * 2 + r];
        const size_t n = group_sizes[g][r];
        EXPECT_EQ(std::memcmp(buf.data() + kGuard, objects[k].data() + group_offsets[g][r], n), 0)
            << "group " << g << " key " << k << " range " << r;
        for (size_t i = 0; i < kGuard; ++i) {
          ASSERT_EQ(buf[i], 0x5A) << "leading guard, group " << g << " key " << k;
          ASSERT_EQ(buf[kGuard + n + i], 0x5A) << "trailing guard, group " << g << " key " << k;
        }
      }
    }
  }

  // A whole read afterwards still gets the whole object, not a leftover extent.
  std::vector<char> whole(kLarge, 0);
  ASSERT_EQ(node->BatchGet({keys[0]}, {Addr(whole.data())}, {kLarge}), std::vector<bool>({true}));
  EXPECT_EQ(whole, objects[0]);
}

// ---------------------------------------------------------------------------
//  4c. Local: head + tail ranges (SGLang's packed draft layout)
// ---------------------------------------------------------------------------
//
// These assert only what the caller sees, so they also pass on the one-window path.

// One range of a key: object offset, length (in caller order, not offset order).
struct Slice {
  size_t offset;
  size_t size;
};

class PackedRangesTest : public SsdRangedIoTest {
 protected:
  static constexpr size_t kObject = 24 * kPageSize;  // fits the arena whole, so both paths can run
  static constexpr size_t kGuard = 16;
  static constexpr char kSentinel = 0x5A;

  void SetUp() override {
    SsdRangedIoTest::SetUp();
    // Small objects need a 4 KiB floor to split (read at backend Init).
    min_gap_.emplace("UMBP_SSD_EXTENT_SPLIT_MIN_GAP", "4096");
  }
  void TearDown() override {
    min_gap_.reset();
    SsdRangedIoTest::TearDown();
  }
  std::optional<ScopedEnv> min_gap_;

  IUMBPClient* StartNode(const std::string& id, int staging_slots) {
    auto config = SsdConfig(id);
    config.distributed->ssd_staging_buffer_slots = staging_slots;
    return Start(std::move(config));
  }

  std::vector<std::vector<char>> PutObjects(IUMBPClient* node, const std::string& prefix,
                                            size_t count, std::vector<std::string>* keys) {
    std::vector<std::vector<char>> objects;
    for (size_t k = 0; k < count; ++k) {
      keys->push_back(prefix + std::to_string(k));
      objects.push_back(Aperiodic(kObject, static_cast<unsigned>(100 + k)));
      EXPECT_EQ(node->BatchPut({keys->back()}, {Addr(objects.back().data())}, {kObject}),
                std::vector<bool>({true}));
    }
    for (const auto& key : *keys) EXPECT_TRUE(WaitForExists(node, key));
    return objects;
  }

  // Reads `slices` of every key into guarded buffers; checks bytes and guards.
  void ReadAndCheck(IUMBPClient* node, const std::vector<std::string>& keys,
                    const std::vector<std::vector<char>>& objects, const std::vector<Slice>& slices,
                    const std::string& what) {
    std::vector<std::vector<char>> bufs;
    std::vector<std::vector<uintptr_t>> dsts(keys.size());
    std::vector<std::vector<size_t>> sizes(keys.size());
    std::vector<std::vector<size_t>> offsets(keys.size());
    bufs.reserve(keys.size() * slices.size());
    for (size_t k = 0; k < keys.size(); ++k) {
      for (const auto& s : slices) {
        bufs.emplace_back(kGuard + s.size + kGuard, kSentinel);
        dsts[k].push_back(Addr(bufs.back().data() + kGuard));
        sizes[k].push_back(s.size);
        offsets[k].push_back(s.offset);
      }
    }
    const auto got = node->BatchGetRanges(keys, dsts, sizes, offsets);
    ASSERT_EQ(got, std::vector<bool>(keys.size(), true)) << what;
    for (size_t k = 0; k < keys.size(); ++k) {
      for (size_t r = 0; r < slices.size(); ++r) {
        const auto& buf = bufs[k * slices.size() + r];
        const auto& s = slices[r];
        EXPECT_EQ(std::memcmp(buf.data() + kGuard, objects[k].data() + s.offset, s.size), 0)
            << what << " key " << k << " range " << r;
        for (size_t i = 0; i < kGuard; ++i) {
          ASSERT_EQ(buf[i], kSentinel) << what << " leading guard, key " << k << " range " << r;
          ASSERT_EQ(buf[kGuard + s.size + i], kSentinel)
              << what << " trailing guard, key " << k << " range " << r;
        }
      }
    }
  }
};

// Group 0 with its draft, a contiguous group, a no-draft control, odd slices.
TEST_F(PackedRangesTest, HeadAndTailGroupsReturnExactlyTheirBytes) {
  auto* node = StartNode("ssd-packed", /*staging_slots=*/64);
  ASSERT_NE(node, nullptr);
  ASSERT_TRUE(node->SupportsRangedIO());
  std::vector<std::string> keys;
  const auto objects = PutObjects(node, "packed-", 6, &keys);

  const std::vector<Slice> group0 = {
      {kObject - 5000, 5000},  // draft tail, listed first
      {0, 3000},               // layer 0
      {3000, 1000},            // adjacent to it
      {7001, 1234},            // unaligned, still in the head
      {kObject - 9000, 2000},  // a second tail slice
  };
  ReadAndCheck(node, keys, objects, group0, "group0");
  ReadAndCheck(node, keys, objects, {{40000, 5000}, {45000, 7000}, {52000, 3000}}, "contiguous");
  ReadAndCheck(node, keys, objects, {{0, 3000}, {7001, 1234}}, "no-draft");
  ReadAndCheck(node, keys, objects, {{kObject - 1, 1}, {0, 1}}, "one byte at each end");
  // A gap just over the 4 KiB floor once aligned, and one just under it.
  ReadAndCheck(node, keys, objects, {{0, 4096}, {12288, 100}}, "aligned gap of two records");
  ReadAndCheck(node, keys, objects, {{0, 4097}, {12287, 100}}, "gap under one record");

  // The whole object afterwards is the whole object, not a leftover stage.
  std::vector<char> whole(kObject, 0);
  ASSERT_EQ(node->BatchGet({keys[0]}, {Addr(whole.data())}, {kObject}), std::vector<bool>({true}));
  EXPECT_EQ(whole, objects[0]);
}

// More split keys than the staging arena holds at once are served in parts.
TEST_F(PackedRangesTest, HeadAndTailBatchLargerThanTheArenaIsServedInFull) {
  auto* node = StartNode("ssd-packed-small-arena", /*staging_slots=*/32);
  ASSERT_NE(node, nullptr);
  std::vector<std::string> keys;
  const auto objects = PutObjects(node, "packed-small-", 20, &keys);
  for (int pass = 0; pass < 3; ++pass) {
    ReadAndCheck(node, keys, objects, {{kObject - 3000, 3000}, {0, 2000}},
                 "pass " + std::to_string(pass));
  }
}

// Identical, head-only and gap-only readers at once.
TEST_F(PackedRangesTest, ConcurrentIdenticalSubsetAndGapReadersEachGetTheirBytes) {
  auto* node = StartNode("ssd-packed-concurrent", /*staging_slots=*/64);
  ASSERT_NE(node, nullptr);
  std::vector<std::string> keys;
  const auto objects = PutObjects(node, "packed-conc-", 4, &keys);

  const std::vector<std::vector<Slice>> shapes = {
      {{kObject - 8192, 8192}, {0, 8192}},  // identical x4
      {{kObject - 8192, 8192}, {0, 8192}},
      {{kObject - 8192, 8192}, {0, 8192}},
      {{kObject - 8192, 8192}, {0, 8192}},
      {{0, 8192}},                // head only
      {{8192, kObject - 16384}},  // exactly the gap
      {{20000, 100}},             // inside the gap
  };
  for (int round = 0; round < 5; ++round) {
    std::vector<std::thread> readers;
    for (size_t t = 0; t < shapes.size(); ++t) {
      readers.emplace_back([&, t] {
        ReadAndCheck(node, keys, objects, shapes[t],
                     "round " + std::to_string(round) + " reader " + std::to_string(t));
      });
    }
    for (auto& reader : readers) reader.join();
  }
}

// Overlapping, duplicate and zero-length ranges are still refused, writing nothing.
TEST_F(PackedRangesTest, RefusedShapesStayRefusedAndWriteNothing) {
  auto* node = StartNode("ssd-packed-refused", /*staging_slots=*/64);
  ASSERT_NE(node, nullptr);
  std::vector<std::string> keys;
  const auto objects = PutObjects(node, "packed-refused-", 1, &keys);

  const std::vector<std::vector<Slice>> refused = {
      {{0, 4096}, {2048, 4096}, {kObject - 100, 100}},  // overlapping head
      {{0, 4096}, {kObject - 100, 100}, {0, 4096}},     // duplicate
      {{0, 4096}, {50000, 0}, {kObject - 100, 100}},    // zero-length in the gap
      {{0, 4096}, {kObject - 100, 101}},                // runs off the end
  };
  for (size_t c = 0; c < refused.size(); ++c) {
    std::vector<std::vector<char>> bufs;
    std::vector<uintptr_t> dsts;
    std::vector<size_t> sizes, offsets;
    for (const auto& s : refused[c]) {
      bufs.emplace_back(s.size + 1, kSentinel);
      dsts.push_back(Addr(bufs.back().data()));
      sizes.push_back(s.size);
      offsets.push_back(s.offset);
    }
    EXPECT_EQ(node->BatchGetRanges(keys, {dsts}, {sizes}, {offsets}), std::vector<bool>({false}))
        << "case " << c;
    for (const auto& buf : bufs) {
      for (char ch : buf) ASSERT_EQ(ch, kSentinel) << "case " << c << " wrote a refused range";
    }
  }
  // And a good request on the same key still works afterwards.
  ReadAndCheck(node, keys, objects, {{kObject - 100, 100}, {0, 4096}}, "after refusals");
}

// The caller has a page of DRAM and therefore no capacity, so master routes
// both operations to the SSD peer and they travel through the scratch arena.
// This is the pair the medium gate cost most: a caller honouring the flag
// declined before ever consulting master, on a deployment where EVERY node is
// SSD (pure-ssd-mode.md) and so every key is remote.
TEST_F(SsdRangedIoTest, RemoteRangedRoundTripThroughAnSsdPeer) {
  auto* caller = Start(DramConfig("ssd-remote-caller", kNoCapacity));
  ASSERT_NE(caller, nullptr);
  ASSERT_TRUE(caller->SupportsRangedIO());
  auto* target = Start(SsdConfig("ssd-remote-target"));
  ASSERT_NE(target, nullptr);
  ASSERT_TRUE(target->SupportsRangedIO());

  const std::string key = "ssd-ranged-remote";
  const auto object = Pattern(kObjectSize, 4);
  const size_t half = kObjectSize / 2;

  const std::vector<uintptr_t> srcs = {Addr(object.data()), Addr(object.data() + half)};
  const std::vector<size_t> put_sizes = {half, kObjectSize - half};
  const std::vector<size_t> put_offsets = {0, half};

  auto put = caller->BatchPutRanges({key}, {kObjectSize}, {srcs}, {put_sizes}, {put_offsets});
  ASSERT_EQ(put, std::vector<bool>({true})) << "ranged put did not reach the SSD peer";
  // Polled on the CALLER, not the holder: what the ranged get below needs is
  // not "the target has the bytes" but "the master can route the caller to
  // them", and only the caller's lookup waits for that.  Under local_first the
  // holder answers Exists out of its own backend, which is true as soon as the
  // put commits -- a publication interval before the master knows -- so polling
  // `target` here would stop waiting for the very thing this test needs.
  ASSERT_TRUE(WaitForExists(caller, key)) << "the object never landed on the SSD node";

  std::vector<char> front(200, 0);
  std::vector<char> tail(100, 0);
  const std::vector<uintptr_t> dsts = {Addr(front.data()), Addr(tail.data())};
  const std::vector<size_t> get_sizes = {front.size(), tail.size()};
  const std::vector<size_t> get_offsets = {0, kObjectSize - tail.size()};

  auto got = caller->BatchGetRanges({key}, {dsts}, {get_sizes}, {get_offsets});
  ASSERT_EQ(got, std::vector<bool>({true})) << "ranged get did not reach the SSD peer";
  EXPECT_EQ(std::memcmp(front.data(), object.data(), front.size()), 0);
  EXPECT_EQ(std::memcmp(tail.data(), object.data() + kObjectSize - tail.size(), tail.size()), 0);
}

// The worker caches the server's ranged I/O capability from Ping, so verify it before transferring
// bytes.
TEST_F(SsdRangedIoTest, StandaloneServerOverAnSsdBackendAdvertisesAndServesRangedIo) {
  const std::string address =
      "unix:///tmp/umbp_ssd_ranged_srv_" + std::to_string(::getpid()) + ".sock";

  auto server_cfg = SsdConfig("ssd-standalone-backend");
  standalone::StandaloneServer server(server_cfg, address);
  ASSERT_TRUE(server.Start());
  std::thread server_thread([&server]() { server.Run(); });

  {
    UMBPConfig worker_cfg;
    UMBPStandaloneProcessConfig sp_cfg;
    sp_cfg.address = address;
    sp_cfg.startup_timeout_ms = 5000;
    worker_cfg.standalone_process = sp_cfg;

    auto worker = CreateUMBPClient(worker_cfg);
    ASSERT_NE(worker, nullptr);
    EXPECT_EQ(worker->GetDeploymentMode(), UMBPDeploymentMode::StandaloneProcess);
    EXPECT_EQ(worker->GetBackendMode(), UMBPDeploymentMode::Distributed)
        << "the server must be reporting its DistributedClient, not a local one";
    ASSERT_TRUE(worker->SupportsRangedIO())
        << "the SSD backend's capability did not survive the Ping hop";

    // Use shared memory because the server resolves registered region offsets instead of receiving
    // the payload over gRPC.
    HostMemAllocator allocator;
    HostBufferOptions opts;
    opts.backing = HostBufferBacking::kAnonymousShm;
    opts.prefault = false;
    HostBufferHandle region = allocator.Alloc(4 * kObjectSize, opts);
    ASSERT_TRUE(region.valid());
    ASSERT_TRUE(
        worker->RegisterMemory(reinterpret_cast<uintptr_t>(region.ptr), region.mapped_size));

    auto* base = static_cast<char*>(region.ptr);
    char* src_region = base;                    // [0, kObjectSize)
    char* dst_region = base + 2 * kObjectSize;  // read destinations

    const std::string key = "ssd-ranged-standalone";
    const auto object = Pattern(kObjectSize, 5);
    std::memcpy(src_region, object.data(), kObjectSize);
    const size_t half = kObjectSize / 2;

    const std::vector<uintptr_t> srcs = {Addr(src_region), Addr(src_region + half)};
    const std::vector<size_t> put_sizes = {half, kObjectSize - half};
    const std::vector<size_t> put_offsets = {0, half};
    auto put = worker->BatchPutRanges({key}, {kObjectSize}, {srcs}, {put_sizes}, {put_offsets});
    ASSERT_EQ(put, std::vector<bool>({true}));
    ASSERT_TRUE(WaitForExists(worker.get(), key));

    constexpr size_t kHead = 96;
    constexpr size_t kTail = 64;
    char* head = dst_region;
    char* tail = dst_region + kObjectSize;  // a second, non-adjacent destination
    std::memset(head, 0, kHead);
    std::memset(tail, 0, kTail);
    const std::vector<uintptr_t> dsts = {Addr(head), Addr(tail)};
    const std::vector<size_t> get_sizes = {kHead, kTail};
    const std::vector<size_t> get_offsets = {0, kObjectSize - kTail};
    auto got = worker->BatchGetRanges({key}, {dsts}, {get_sizes}, {get_offsets});
    ASSERT_EQ(got, std::vector<bool>({true}));
    EXPECT_EQ(std::memcmp(head, object.data(), kHead), 0);
    EXPECT_EQ(std::memcmp(tail, object.data() + kObjectSize - kTail, kTail), 0);

    worker->DeregisterMemory(reinterpret_cast<uintptr_t>(region.ptr));
    allocator.Free(region);

    worker->Close();
  }

  server.Shutdown();
  if (server_thread.joinable()) server_thread.join();
}

}  // namespace
}  // namespace mori::umbp
