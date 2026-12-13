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

// HBM integrity: objects in GPU memory are copied through pinned host memory
// and checksummed on the CPU (device_checksum.h), giving the number the host
// computes over the same bytes, so an HBM copy is checked exactly like a DRAM
// one.  Skips without a GPU.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "umbp/common/checksum.h"
#include "umbp/common/config.h"
#include "umbp/common/device_checksum.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/peer/backend/hbm_backend.h"
#include "umbp/distributed/peer/backend/page_backend.h"

namespace mori::umbp {
namespace {

bool HaveGpu() {
  int count = 0;
  return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

std::vector<uint8_t> RandomBytes(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> out(n);
  for (auto& b : out) b = static_cast<uint8_t>(rng());
  return out;
}

// The pool's endpoints are just host refs to the device pointers.
class LocalOnlyRegistrar final : public MemoryRegistrar {
 public:
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return TransferRef::HostBytes(base, size, loc, device);
  }
  void Deregister(const TransferRef&) override {}
};

uint64_t Event(const MediumBackend& backend, const std::string& name) {
  for (const auto& sample : backend.SampleMetrics()) {
    if (std::string(sample.name) != MORI_UMBP_METRIC_BACKEND_MEDIUM_EVENTS_TOTAL) continue;
    for (const auto& [label, value] : sample.labels) {
      if (label == "event" && value == name) return sample.value;
    }
  }
  return 0;
}

bool Found(const ResolvedEntry& entry) {
  return EffectiveResolveOutcome(entry) == ResolveOutcome::kFound;
}

// Staged and host checksums agree on every shape a value can take: empty, one
// byte, unaligned pieces, many pieces, a piece longer than the 8 MiB staging.
TEST(HbmIntegrity, StagedChecksumEqualsHostChecksum) {
  if (!HaveGpu()) GTEST_SKIP() << "no GPU visible";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  const size_t total = 20 << 20;
  const auto host = RandomBytes(total, 7);
  uint8_t* device = nullptr;
  ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&device), total), hipSuccess);
  ASSERT_EQ(hipMemcpy(device, host.data(), total, hipMemcpyHostToDevice), hipSuccess);

  struct Shape {
    std::string key;
    std::vector<std::pair<size_t, size_t>> pieces;  // (offset, bytes)
  };
  const std::vector<Shape> shapes = {
      {"empty", {}},
      {"tiny", {{0, 1}}},
      {"odd", {{3, 1000}}},
      {"one-chunk", {{4096, 1024}}},
      {"page", {{0, 2 << 20}}},
      {"page-plus-tail", {{0, (2 << 20) + 77}}},
      {"scattered", {{(4 << 20) + 5, 4099}, {17, 65536}, {(2 << 20) + 1, 300000}}},
      {"", {{100, 12345}}},
      {"beyond-staging", {{3, (17 << 20) + 5}}},
  };
  std::vector<const std::string*> keys;
  std::vector<std::vector<DeviceChecksumPiece>> values;
  std::vector<uint32_t> expected;
  for (const auto& shape : shapes) {
    keys.push_back(&shape.key);
    std::vector<DeviceChecksumPiece> pieces;
    ObjectChecksumBuilder builder(shape.key);
    for (const auto& [offset, bytes] : shape.pieces) {
      pieces.push_back(DeviceChecksumPiece{device + offset, bytes});
      builder.Update(host.data() + offset, bytes);
    }
    values.push_back(std::move(pieces));
    expected.push_back(builder.Finish());
  }
  std::vector<uint32_t> got;
  ASSERT_TRUE(DeviceObjectChecksums(0, keys, values, &got));
  ASSERT_EQ(got.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(got[i], expected[i]) << "shape '" << shapes[i].key << "'";
  }
  (void)hipFree(device);
}

// Checksumming GPU-resident objects on the same 64 x 2 MiB, staged through
// pinned host memory, with the CPU checksum of the same bytes already in host
// memory as a reference.  Printed, not asserted: numbers for the overhead
// report.
TEST(HbmIntegrity, ChecksumPathCost) {
  if (!HaveGpu()) GTEST_SKIP() << "no GPU visible";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  constexpr size_t kObject = 2ULL << 20;
  constexpr int kObjects = 64;
  const auto host = RandomBytes(kObjects * kObject, 5);
  uint8_t* device = nullptr;
  ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&device), host.size()), hipSuccess);
  ASSERT_EQ(hipMemcpy(device, host.data(), host.size(), hipMemcpyHostToDevice), hipSuccess);
  std::vector<std::string> names;
  for (int i = 0; i < kObjects; ++i) names.push_back("k" + std::to_string(i));
  std::vector<const std::string*> keys;
  std::vector<std::vector<DeviceChecksumPiece>> values;
  for (int i = 0; i < kObjects; ++i) {
    keys.push_back(&names[i]);
    values.push_back({DeviceChecksumPiece{device + i * kObject, kObject}});
  }

  const auto median_ms = [](auto&& fn) {
    std::vector<double> t;
    for (int it = 0; it < 25; ++it) {
      const auto t0 = std::chrono::steady_clock::now();
      fn();
      if (it >= 5) t.push_back(std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
  };
  std::vector<uint32_t> out;
  const std::vector<const std::string*> one_key = {keys[0]};
  const std::vector<std::vector<DeviceChecksumPiece>> one_value = {values[0]};
  const double staged_batch =
      median_ms([&] { ASSERT_TRUE(DeviceObjectChecksums(0, keys, values, &out)); });
  const double staged_one =
      median_ms([&] { ASSERT_TRUE(DeviceObjectChecksums(0, one_key, one_value, &out)); });
  volatile uint32_t sink = 0;
  const double cpu_batch = median_ms([&] {
    for (int i = 0; i < kObjects; ++i) sink ^= ObjectChecksum(names[i], host.data() + i * kObject, kObject);
  });
  std::printf(
      "HBM_PATH_COST 64x2MiB batch: staged %.3f ms, cpu on host bytes %.3f ms;  "
      "one 2MiB object: staged %.1f us\n",
      staged_batch, cpu_batch, staged_one * 1e3);
  (void)hipFree(device);
}

class HbmBackendIntegrity : public ::testing::Test {
 protected:
  static constexpr uint64_t kPage = 2ULL << 20;
  static constexpr int kObjects = 64;

  void Start(bool verify) {
    backend_ = MakeHbmBackend(kPage, /*device=*/0, {2 * kObjects * kPage},
                              std::chrono::seconds{30}, std::chrono::milliseconds{500},
                              HbmPageMemorySource::Allocation::kHip, verify);
    ASSERT_TRUE(backend_->Init(&registrar_));
  }
  void TearDown() override {
    if (backend_) backend_->Shutdown();
  }

  uint8_t* PageAddress(const PageLocation& page) {
    return static_cast<uint8_t*>(backend_->BufferRef(page.buffer_index).host_ptr) +
           static_cast<uint64_t>(page.page_index) * kPage;
  }

  // Put `value` the way a writer's copy would land it in HBM, then commit.
  void Put(const std::string& key, const std::vector<uint8_t>& value,
           std::vector<PageLocation>* pages = nullptr) {
    auto alloc = backend_->BatchAllocate({AllocateRequest{key, value.size()}}).front();
    ASSERT_EQ(alloc.outcome, AllocateOutcome::kSuccessAllocated);
    for (size_t i = 0; i < alloc.pages.size(); ++i) {
      const size_t bytes = std::min<size_t>(kPage, value.size() - i * kPage);
      ASSERT_EQ(hipMemcpy(PageAddress(alloc.pages[i]), value.data() + i * kPage, bytes,
                          hipMemcpyHostToDevice),
                hipSuccess);
    }
    ASSERT_TRUE(backend_->BatchCommit({CommitRequest{alloc.slot_id, key}}).front().success);
    if (pages) *pages = alloc.pages;
  }

  void FlipBit(const PageLocation& page, size_t byte) {
    uint8_t b = 0;
    ASSERT_EQ(hipMemcpy(&b, PageAddress(page) + byte, 1, hipMemcpyDeviceToHost), hipSuccess);
    b ^= 0x08;
    ASSERT_EQ(hipMemcpy(PageAddress(page) + byte, &b, 1, hipMemcpyHostToDevice), hipSuccess);
  }

  LocalOnlyRegistrar registrar_;
  std::unique_ptr<MediumBackend> backend_;
};

TEST_F(HbmBackendIntegrity, OffByDefault) {
  if (!HaveGpu()) GTEST_SKIP() << "no GPU visible";
  EXPECT_FALSE(HbmOwnershipConfig{}.verify_crc);
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/false));
  ASSERT_NO_FATAL_FAILURE(Put("a", RandomBytes(kPage, 1)));
  EXPECT_TRUE(Found(backend_->BatchResolve({"a"}, false, false, ResolveReader::kLocal)[0]));
  EXPECT_EQ(Event(*backend_, "checksum_put"), 0u);
  EXPECT_EQ(Event(*backend_, "checksum_get_ok"), 0u);
}

// The DRAM acceptance case on HBM: one flipped bit in one object of a batch.
TEST_F(HbmBackendIntegrity, FlippedBitMissesAndStaysWithdrawn) {
  if (!HaveGpu()) GTEST_SKIP() << "no GPU visible";
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/true));
  std::vector<PageLocation> pb;
  ASSERT_NO_FATAL_FAILURE(Put("a", RandomBytes(kPage + 4096, 1)));
  ASSERT_NO_FATAL_FAILURE(Put("b", RandomBytes(kPage + 4096, 2), &pb));
  ASSERT_NO_FATAL_FAILURE(Put("c", RandomBytes(100, 3)));
  EXPECT_EQ(Event(*backend_, "checksum_put"), 3u);
  // The staged checksum is the host's: the committed value is ObjectChecksum.
  ResolvedEntry moved;
  ASSERT_TRUE(backend_->AcquireMigrationRead("c", &moved, false));
  const auto c = RandomBytes(100, 3);
  EXPECT_EQ(moved.checksum, ObjectChecksum("c", c.data(), c.size()));
  backend_->ReleaseMigrationRead("c");

  ASSERT_NO_FATAL_FAILURE(FlipBit(pb[1], 17));  // in the second, partial page
  auto got = backend_->BatchResolve({"a", "b", "c"}, false, false, ResolveReader::kLocal);
  EXPECT_TRUE(Found(got[0]));
  EXPECT_FALSE(Found(got[1]));
  EXPECT_TRUE(Found(got[2]));
  EXPECT_EQ(Event(*backend_, "checksum_get_mismatch"), 1u);
  EXPECT_FALSE(backend_->Contains("b"));
  EXPECT_FALSE(Found(backend_->BatchResolve({"b"}, false, false, ResolveReader::kLocal)[0]));
}

// A tier move into HBM checks what landed against the source's checksum.
TEST_F(HbmBackendIntegrity, CommitChecksTheExpectedChecksum) {
  if (!HaveGpu()) GTEST_SKIP() << "no GPU visible";
  ASSERT_NO_FATAL_FAILURE(Start(/*verify=*/true));
  const auto value = RandomBytes(kPage, 9);
  const uint32_t good = ObjectChecksum("m", value.data(), value.size());
  for (bool match : {false, true}) {
    auto alloc = backend_->BatchAllocate({AllocateRequest{"m", value.size()}}).front();
    ASSERT_EQ(alloc.outcome, AllocateOutcome::kSuccessAllocated);
    ASSERT_EQ(hipMemcpy(PageAddress(alloc.pages[0]), value.data(), value.size(),
                        hipMemcpyHostToDevice),
              hipSuccess);
    EXPECT_EQ(backend_->BatchCommit({CommitRequest{alloc.slot_id, "m", match ? good : good ^ 1u}})
                  .front()
                  .success,
              match);
  }
  EXPECT_EQ(Event(*backend_, "checksum_commit_mismatch"), 1u);
}

// What verifying costs on HBM: a 64 x 2 MiB batch resolve, verification on vs
// off.  Printed, not asserted: a number for the overhead report.
TEST_F(HbmBackendIntegrity, BatchVerifyCost) {
  if (!HaveGpu()) GTEST_SKIP() << "no GPU visible";
  std::map<bool, std::pair<double, double>> ms;  // verify -> (batch resolve, one-object resolve)
  for (bool verify : {false, true}) {
    if (backend_) backend_->Shutdown();
    ASSERT_NO_FATAL_FAILURE(Start(verify));
    std::vector<std::string> keys;
    for (int i = 0; i < kObjects; ++i) {
      keys.push_back("k" + std::to_string(i));
      ASSERT_NO_FATAL_FAILURE(Put(keys.back(), RandomBytes(kPage, 100 + i)));
    }
    std::vector<double> batch, single;
    for (int it = 0; it < 25; ++it) {
      auto t0 = std::chrono::steady_clock::now();
      auto got = backend_->BatchResolve(keys, false, false, ResolveReader::kLocal);
      const auto t1 = std::chrono::steady_clock::now();
      for (const auto& e : got) ASSERT_TRUE(Found(e));
      got = backend_->BatchResolve({keys[it % kObjects]}, false, false, ResolveReader::kLocal);
      const auto t2 = std::chrono::steady_clock::now();
      if (it < 5) continue;
      batch.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      single.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
    std::sort(batch.begin(), batch.end());
    std::sort(single.begin(), single.end());
    ms[verify] = {batch[batch.size() / 2], single[single.size() / 2]};
  }
  std::printf(
      "HBM_VERIFY_COST 64x2MiB batch resolve p50: off %.3f ms, on %.3f ms; "
      "one 2MiB object: off %.1f us, on %.1f us\n",
      ms[false].first, ms[true].first, ms[false].second * 1e3, ms[true].second * 1e3);
}

}  // namespace
}  // namespace mori::umbp
