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

// End-to-end checksums through PoolClient (UMBP_VERIFY_CRC), on one node: the
// writer checksums its source, the owner checks what landed, the reader checks
// what it got.  Three faults, injected where each one happens:
//   * in transfer on the way in  -- the put's source changed after its checksum
//     was taken (PoolClient::SetPutTamperForTest): the put fails;
//   * in transfer on the way out -- the get's destination changed after the
//     bytes landed (SetGetTamperForTest): that read misses, the copy stays;
//   * in the stored copy         -- a bit flipped in the medium's pages: the
//     read misses and the copy is withdrawn, for whole and ranged reads alike.
// The same over the wire between two nodes is ~/ep_runs/umbp_integrity's
// two-node program; this cluster's NICs do no loopback.  DRAM always, HBM with
// GPU buffers when a GPU is visible.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "umbp/common/checksum.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_metrics.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/pool_client.h"
#include "umbp/distributed/range_map.h"

namespace mori::umbp {
namespace {

constexpr uint64_t kPage = 4096;
// Two pages and a short tail: the last page is not all the object's.
constexpr size_t kObject = 2 * kPage + 300;

bool HaveGpu() {
  int count = 0;
  return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

std::vector<char> Pattern(int seed) {
  std::vector<char> out(kObject);
  for (size_t i = 0; i < kObject; ++i) out[i] = static_cast<char>((i * 31 + seed) & 0xFF);
  return out;
}

uint64_t Event(MediumBackend* backend, const std::string& name) {
  for (const auto& sample : backend->SampleMetrics()) {
    if (std::string(sample.name) != MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL) continue;
    for (const auto& [label, value] : sample.labels) {
      if (label == "event" && value == name) return sample.value;
    }
  }
  return 0;
}

// One node, no master: every put lands here and every read is local.
class EndToEndIntegrity : public ::testing::TestWithParam<TierType> {
 protected:
  void SetUp() override {
    if (GetParam() == TierType::HBM && !HaveGpu()) GTEST_SKIP() << "no GPU visible";
  }
  void TearDown() override {
    if (client_) client_->Shutdown();
    for (void* p : device_) (void)hipFree(p);
  }

  void Start(bool verify) {
    PoolClientConfig cfg;
    cfg.master_config.node_id = "e2e-integrity";
    cfg.master_config.node_address = "127.0.0.1";
    cfg.io_engine.host = "0.0.0.0";
    cfg.io_engine.port = 0;
    cfg.auto_peer_service_port = true;
    cfg.dram_page_size = kPage;
    cfg.cache_remote_fetches = false;
    cfg.medium = GetParam();
    if (GetParam() == TierType::HBM) {
      cfg.hbm.device = 0;
      cfg.hbm.buffer_sizes = {512 * kPage};
    } else {
      cfg.dram.buffer_sizes = {512 * kPage};
    }
    cfg.verify_crc = verify;
    client_ = std::make_unique<PoolClient>(std::move(cfg));
    ASSERT_TRUE(client_->Init());
  }

  bool Gpu() const { return GetParam() == TierType::HBM; }
  MediumBackend* Medium() { return client_->Backends().Get(GetParam()); }

  // A caller buffer holding `bytes`: host memory for DRAM, registered GPU
  // memory on the HBM pool's device for HBM, where a KV cache would be.
  void* Buffer(const std::vector<char>& bytes) {
    if (!Gpu()) {
      host_.push_back(bytes);
      return host_.back().data();
    }
    void* p = nullptr;
    EXPECT_EQ(hipMalloc(&p, bytes.size()), hipSuccess);
    EXPECT_EQ(hipMemcpy(p, bytes.data(), bytes.size(), hipMemcpyHostToDevice), hipSuccess);
    device_.push_back(p);
    EXPECT_TRUE(client_->RegisterMemory(p, bytes.size(), mori::io::MemoryLocationType::GPU, 0,
                                        MemoryRegistration::kLocalCopyOnly));
    return p;
  }
  std::vector<char> Read(const void* p, size_t size) {
    std::vector<char> out(size);
    if (Gpu()) {
      EXPECT_EQ(hipMemcpy(out.data(), p, size, hipMemcpyDeviceToHost), hipSuccess);
    } else {
      std::memcpy(out.data(), p, size);
    }
    return out;
  }
  // Flip one bit of `p[offset]`, host or GPU memory alike.
  void Flip(void* p, size_t offset) {
    char* at = static_cast<char*>(p) + offset;
    if (!Gpu()) {
      *at ^= 0x04;
      return;
    }
    char c = 0;
    ASSERT_EQ(hipMemcpy(&c, at, 1, hipMemcpyDeviceToHost), hipSuccess);
    c ^= 0x04;
    ASSERT_EQ(hipMemcpy(at, &c, 1, hipMemcpyHostToDevice), hipSuccess);
  }

  // Put keys[i] = Pattern(i) from fresh caller buffers.
  std::vector<bool> PutAll(const std::vector<std::string>& keys) {
    std::vector<const void*> srcs;
    for (size_t i = 0; i < keys.size(); ++i) srcs.push_back(Buffer(Pattern(static_cast<int>(i))));
    return client_->BatchPut(keys, srcs, std::vector<size_t>(keys.size(), kObject));
  }
  // Get every key into fresh buffers; `got` receives the bytes.
  std::vector<bool> GetAll(const std::vector<std::string>& keys,
                           std::vector<std::vector<char>>* got = nullptr) {
    std::vector<void*> dsts;
    for (size_t i = 0; i < keys.size(); ++i) dsts.push_back(Buffer(std::vector<char>(kObject, 0)));
    auto results = client_->BatchGet(keys, dsts, std::vector<size_t>(keys.size(), kObject));
    if (got != nullptr) {
      got->clear();
      for (void* d : dsts) got->push_back(Read(d, kObject));
    }
    return results;
  }

  // The stored copy's checksum and the address of byte `offset` of its value.
  std::optional<uint32_t> Stored(const std::string& key, void** byte = nullptr,
                                 size_t offset = 0) {
    ResolvedEntry entry;
    if (!Medium()->AcquireMigrationRead(key, &entry, false)) return std::nullopt;
    Medium()->ReleaseMigrationRead(key);
    if (byte != nullptr) {
      const auto& page = entry.pages[offset / kPage];
      *byte = static_cast<char*>(Medium()->BufferRef(page.buffer_index).host_ptr) +
              PageOffset(page, kPage) + offset % kPage;
    }
    return entry.checksum;
  }

  std::unique_ptr<PoolClient> client_;
  std::vector<std::vector<char>> host_;
  std::vector<void*> device_;
};

// The object is stored with its writer's checksum and reads back intact.
TEST_P(EndToEndIntegrity, RoundTripCarriesTheWritersChecksum) {
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/true));
  const std::vector<std::string> keys = {"a", "b"};
  ASSERT_EQ(PutAll(keys), std::vector<bool>(2, true));
  for (size_t i = 0; i < keys.size(); ++i) {
    const auto value = Pattern(static_cast<int>(i));
    EXPECT_EQ(Stored(keys[i]), ObjectChecksum(keys[i], value.data(), value.size()));
  }
  std::vector<std::vector<char>> got;
  ASSERT_EQ(GetAll(keys, &got), std::vector<bool>(2, true));
  for (size_t i = 0; i < keys.size(); ++i) EXPECT_EQ(got[i], Pattern(static_cast<int>(i)));
  EXPECT_EQ(Event(Medium(), "checksum_put"), 2u);
  EXPECT_EQ(Event(Medium(), "checksum_commit_mismatch"), 0u);
}

// Bytes that change between the writer's checksum and the owner's pages are
// caught at commit: that put fails and stores nothing; the others land.
TEST_P(EndToEndIntegrity, CorruptionOnTheWayInFailsThePut) {
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/true));
  client_->SetPutTamperForTest([this](const std::string& key, void* bytes, size_t) {
    if (key == "b") Flip(bytes, kPage + 7);
  });
  EXPECT_EQ(PutAll({"a", "b", "c"}), (std::vector<bool>{true, false, true}));
  EXPECT_FALSE(Medium()->Contains("b"));
  EXPECT_EQ(Event(Medium(), "checksum_commit_mismatch"), 1u);

  // An honest retry stores it.
  client_->SetPutTamperForTest({});
  EXPECT_EQ(PutAll({"b"}), std::vector<bool>{true});
}

// Bytes that change between the owner's pages and the reader's check: that
// read misses, the owner finds its copy intact and keeps it, and the next read
// is served.
TEST_P(EndToEndIntegrity, CorruptionOnTheWayOutIsAMissAndTheCopyStays) {
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/true));
  ASSERT_EQ(PutAll({"a", "b"}), std::vector<bool>(2, true));
  client_->SetGetTamperForTest([this](const std::string& key, void* bytes, size_t) {
    if (key == "b") Flip(bytes, 5);
  });
  EXPECT_EQ(GetAll({"a", "b"}), (std::vector<bool>{true, false}));
  EXPECT_TRUE(Medium()->Contains("b"));
  EXPECT_EQ(Event(Medium(), "checksum_verify_ok"), 1u);
  EXPECT_EQ(Event(Medium(), "checksum_verify_mismatch"), 0u);

  client_->SetGetTamperForTest({});
  std::vector<std::vector<char>> got;
  EXPECT_EQ(GetAll({"b"}, &got), std::vector<bool>{true});
  EXPECT_EQ(got[0], Pattern(1));
}

// A bit flipped in the stored copy: the reader's check catches it, and the
// owner withdraws the copy so no later reader gets it either.
TEST_P(EndToEndIntegrity, ABadStoredCopyIsWithdrawn) {
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/true));
  ASSERT_EQ(PutAll({"a", "b", "c"}), std::vector<bool>(3, true));
  void* byte = nullptr;
  ASSERT_TRUE(Stored("b", &byte, 2 * kPage + 11));  // in the short tail page
  ASSERT_NO_FATAL_FAILURE(Flip(byte, 0));

  EXPECT_EQ(GetAll({"a", "b", "c"}), (std::vector<bool>{true, false, true}));
  EXPECT_FALSE(Medium()->Contains("b"));
  EXPECT_EQ(Event(Medium(), "checksum_verify_mismatch"), 1u);
  EXPECT_EQ(GetAll({"b"}), std::vector<bool>{false});
}

// A ranged read takes part of the object, so the reader cannot check it: the
// owner checks the copy first.  A bad one misses and is withdrawn; a good one
// is served.
TEST_P(EndToEndIntegrity, ARangedReadHasTheOwnerCheckTheCopy) {
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/true));
  ASSERT_EQ(PutAll({"a", "b"}), std::vector<bool>(2, true));
  void* byte = nullptr;
  ASSERT_TRUE(Stored("b", &byte, 3));
  ASSERT_NO_FATAL_FAILURE(Flip(byte, 0));

  constexpr size_t kOffset = kPage + 100;
  constexpr size_t kSize = 1000;  // nowhere near the flipped byte
  void* dst_a = Buffer(std::vector<char>(kSize, 0));
  void* dst_b = Buffer(std::vector<char>(kSize, 0));
  EXPECT_EQ(client_->BatchGetRanges({"a", "b"}, {{dst_a}, {dst_b}}, {{kSize}, {kSize}},
                                    {{kOffset}, {kOffset}}),
            (std::vector<bool>{true, false}));
  const auto a = Pattern(0);
  EXPECT_EQ(Read(dst_a, kSize), std::vector<char>(a.begin() + kOffset, a.begin() + kOffset + kSize));
  EXPECT_FALSE(Medium()->Contains("b"));
  EXPECT_EQ(Event(Medium(), "checksum_verify_ok"), 1u);
  EXPECT_EQ(Event(Medium(), "checksum_verify_mismatch"), 1u);
}

// A ranged put checksums the caller's ranges in object order, however they are
// given, so the stored checksum is the whole object's.
TEST_P(EndToEndIntegrity, ARangedPutCarriesTheWholeObjectsChecksum) {
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/true));
  const auto value = Pattern(9);
  const size_t split = kPage + 17;
  const void* head = Buffer(std::vector<char>(value.begin(), value.begin() + split));
  const void* tail = Buffer(std::vector<char>(value.begin() + split, value.end()));
  // Tail first: the checksum must not follow the order the ranges come in.
  ASSERT_EQ(client_->BatchPutRanges({"r"}, {kObject}, {{tail, head}},
                                    {{kObject - split, split}}, {{split, 0}}),
            std::vector<bool>{true});
  EXPECT_EQ(Stored("r"), ObjectChecksum("r", value.data(), value.size()));
  std::vector<std::vector<char>> got;
  ASSERT_EQ(GetAll({"r"}, &got), std::vector<bool>{true});
  EXPECT_EQ(got[0], value);
}

// One object per put, large, committed straight after its copy: what the owner
// checks must be the bytes the copy left, not what the page held before it.  On
// HBM with a GPU source that copy is device-to-device, which hipMemcpy returns
// from before it lands unless the engine waits for it.
TEST_P(EndToEndIntegrity, SinglePutsCommitWhatTheCopyLanded) {
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/true));
  constexpr size_t kLarge = 8 * kPage + 123;
  std::vector<char> value(kLarge);
  for (size_t i = 0; i < kLarge; ++i) value[i] = static_cast<char>((i * 7 + 3) & 0xFF);
  const void* src = Buffer(value);
  for (int i = 0; i < 20; ++i) {
    const std::string key = "single/" + std::to_string(i);
    ASSERT_TRUE(client_->Put(key, src, kLarge)) << key;
    EXPECT_EQ(Stored(key), ObjectChecksum(key, value.data(), value.size())) << key;
  }
  EXPECT_EQ(Event(Medium(), "checksum_commit_mismatch"), 0u);
}

// With checksums off nothing is computed and nothing is caught: objects carry
// none, and a flipped bit is served as before.
TEST_P(EndToEndIntegrity, OffServesAsBefore) {
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/false));
  ASSERT_EQ(PutAll({"a"}), std::vector<bool>{true});
  void* byte = nullptr;
  EXPECT_FALSE(Stored("a", &byte, 1));
  ASSERT_NO_FATAL_FAILURE(Flip(byte, 0));
  std::vector<std::vector<char>> got;
  ASSERT_EQ(GetAll({"a"}, &got), std::vector<bool>{true});
  EXPECT_NE(got[0], Pattern(0));
  EXPECT_EQ(Event(Medium(), "checksum_put"), 0u);
}

INSTANTIATE_TEST_SUITE_P(Media, EndToEndIntegrity,
                         ::testing::Values(TierType::DRAM, TierType::HBM),
                         [](const ::testing::TestParamInfo<TierType>& info) {
                           return info.param == TierType::HBM ? std::string("HBM")
                                                              : std::string("DRAM");
                         });

}  // namespace
}  // namespace mori::umbp
