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

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "umbp/common/hsa_batch_copy.h"
#include "umbp/l1/l1_pool.h"

namespace {
std::atomic<size_t> nocu_calls{0};
std::atomic<size_t> other_copy_calls{0};
}  // namespace

extern "C" {
hipError_t __real_hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind,
                                 hipStream_t stream);
hipError_t __wrap_hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind,
                                 hipStream_t stream) {
  if (kind == hipMemcpyDeviceToDeviceNoCU) {
    ++nocu_calls;
  } else {
    ++other_copy_calls;
  }
  return __real_hipMemcpyAsync(dst, src, bytes, kind, stream);
}
}

namespace mori::umbp::l1 {
namespace {

struct DeviceBuffer {
  int device;
  void* ptr = nullptr;
  ~DeviceBuffer() {
    if (ptr != nullptr) {
      (void)hipSetDevice(device);
      (void)hipFree(ptr);
    }
  }
};

class L1HsaCopyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ::setenv("UMBP_L1_HSA_BATCH", "1", 1);
    ::setenv("UMBP_HBM_COPY_HSA", "0", 1);
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 2) GTEST_SKIP() << "needs two GPUs";
    for (const auto& pair : {std::pair{0, 1}, std::pair{1, 0}}) {
      int capable = 0;
      if (hipDeviceCanAccessPeer(&capable, pair.first, pair.second) != hipSuccess || !capable) {
        GTEST_SKIP() << "needs bidirectional peer access";
      }
    }
    if (!HsaBatchCopyAvailable()) GTEST_SKIP() << "needs ROCr SDMA batch copies";
    api = MakeHipMemoryApi();
  }

  void TearDown() override { ::setenv("UMBP_L1_HSA_BATCH", "1", 1); }

  // Source bytes vary by offset. Reversed destination slots simulate eviction
  // reuse, with sentinel-filled gaps verified in full after the copy returns.
  void CheckCopy(int src_device, int dst_device, size_t count, size_t bytes, bool batch) {
    const size_t stride = bytes + 64;
    const size_t span = count * stride;
    std::vector<unsigned char> source(span), expected(span, 0xA5), actual(span);
    for (size_t i = 0; i < span; ++i) source[i] = (i * 131 + (i >> 7)) % 251;
    DeviceBuffer src{src_device}, dst{dst_device};
    ASSERT_EQ(hipSetDevice(src_device), hipSuccess);
    ASSERT_EQ(hipMalloc(&src.ptr, span), hipSuccess);
    ASSERT_EQ(hipMemcpy(src.ptr, source.data(), span, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_EQ(hipSetDevice(dst_device), hipSuccess);
    ASSERT_EQ(hipMalloc(&dst.ptr, span), hipSuccess);
    ASSERT_EQ(hipMemcpy(dst.ptr, expected.data(), span, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    std::vector<MemoryApi::Fragment> fragments;
    for (size_t i = 0; i < count; ++i) {
      const size_t dest = (count - 1 - i) * stride;
      fragments.push_back({static_cast<char*>(dst.ptr) + dest,
                           static_cast<char*>(src.ptr) + i * stride, bytes, src_device});
      std::memcpy(expected.data() + dest, source.data() + i * stride, bytes);
    }
    const auto before = HsaBatchCopyCount();
    nocu_calls.store(0);
    other_copy_calls.store(0);
    const CopyOutcome result = api->CopyBatchTracked(dst_device, fragments);
    // A failed assertion must not free memory that an unknown copy still owns.
    if (!result.drained) src.ptr = dst.ptr = nullptr;
    ASSERT_TRUE(result.drained) << result.error;
    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(HsaBatchCopyCount() - before, batch ? 1u : 0u);
    EXPECT_EQ(nocu_calls.load(), batch ? 0u : count);
    EXPECT_EQ(other_copy_calls.load(), 0u);
    ASSERT_EQ(hipSetDevice(dst_device), hipSuccess);
    ASSERT_EQ(hipMemcpy(actual.data(), dst.ptr, span, hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
  }

  std::shared_ptr<MemoryApi> api;
};

TEST_F(L1HsaCopyTest, PermutedSlotsAcrossMultipleOpsWithHbmBatchingDisabled) {
  EXPECT_FALSE(HsaBatchCopyRequested());
  EXPECT_FALSE(HsaBatchCopyEnabled());
  ASSERT_TRUE(L1HsaBatchCopyRequested());
  CheckCopy(0, 1, HsaBatchCopyEntriesPerOp() + 904, 8448, true);
}

TEST_F(L1HsaCopyTest, DisabledL1BatchingUsesNoCu) {
  ::setenv("UMBP_L1_HSA_BATCH", "0", 1);
  CheckCopy(0, 1, 2051, 8448, false);
}

TEST_F(L1HsaCopyTest, SingleFragmentUsesNoCu) { CheckCopy(0, 1, 1, 32768, false); }

TEST_F(L1HsaCopyTest, SmallFragmentsUseNoCu) { CheckCopy(0, 1, 2051, 4096, false); }

TEST_F(L1HsaCopyTest, SameDeviceUsesNoCu) { CheckCopy(0, 0, 2051, 8448, false); }

// UMBP_L1_HSA_RELAY (the test_l1_hsa_copy_relay and _pull runs set it): a fetch of at least
// UMBP_L1_HSA_RELAY_MIN_BYTES (default 1 MiB) between two GPUs is shared out over the
// source's engine and the relays' engines, and still lands byte for byte with the gaps
// untouched.  Slots of 191,232 B, about one DeepSeek-V4.1-Flash block of 16 tokens.
TEST_F(L1HsaCopyTest, FetchOverTheRelayMinimumGoesOverRelays) {
  if (L1HsaBatchRelayCandidates(0, 1, 1ULL << 30).empty()) {
    GTEST_SKIP() << "no relay for GPU 0 -> 1 (UMBP_L1_HSA_RELAY)";
  }
  const auto before = HsaBatchRelayCount();
  CheckCopy(0, 1, 300, 191232, true);
  EXPECT_EQ(HsaBatchRelayCount() - before, 1u);
}

TEST_F(L1HsaCopyTest, FetchUnderTheRelayMinimumStaysOnTheSource) {
  if (L1HsaBatchRelayCandidates(0, 1, 1ULL << 30).empty()) {
    GTEST_SKIP() << "no relay for GPU 0 -> 1 (UMBP_L1_HSA_RELAY)";
  }
  ASSERT_TRUE(L1HsaBatchRelayCandidates(0, 1, 100 * 8448).empty());
  const auto before = HsaBatchRelayCount();
  CheckCopy(0, 1, 100, 8448, true);
  EXPECT_EQ(HsaBatchRelayCount() - before, 0u);
}

// The L1 relays are their own switch: they do not turn on HbmCopyEngine's.
TEST_F(L1HsaCopyTest, L1RelaysLeaveHbmCopyEngineRelaysOff) {
  EXPECT_TRUE(HsaBatchRelayCandidates(0, 1, 1ULL << 30).empty());
}

TEST_F(L1HsaCopyTest, DifferentSourcesAreBatchedSeparately) {
  int devices = 0;
  ASSERT_EQ(hipGetDeviceCount(&devices), hipSuccess);
  if (devices < 3) GTEST_SKIP() << "needs three GPUs";
  for (int source : {0, 1}) {
    for (const auto& pair : {std::pair{source, 2}, std::pair{2, source}}) {
      int capable = 0;
      if (hipDeviceCanAccessPeer(&capable, pair.first, pair.second) != hipSuccess || !capable) {
        GTEST_SKIP() << "needs peer access to GPU 2";
      }
    }
  }
  constexpr size_t bytes = 8448, count = 1200, span = bytes * count;
  DeviceBuffer src0{0}, src1{1}, dst{2};
  for (DeviceBuffer* source : {&src0, &src1}) {
    ASSERT_EQ(hipSetDevice(source->device), hipSuccess);
    ASSERT_EQ(hipMalloc(&source->ptr, span), hipSuccess);
    ASSERT_EQ(hipMemset(source->ptr, source->device + 17, span), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
  }
  ASSERT_EQ(hipSetDevice(2), hipSuccess);
  ASSERT_EQ(hipMalloc(&dst.ptr, 2 * span), hipSuccess);
  ASSERT_EQ(hipMemset(dst.ptr, 0, 2 * span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
  std::vector<MemoryApi::Fragment> fragments;
  for (size_t i = 0; i < count; ++i) {
    for (DeviceBuffer* source : {&src0, &src1}) {
      fragments.push_back({static_cast<char*>(dst.ptr) + (2 * i + source->device) * bytes,
                           static_cast<char*>(source->ptr) + i * bytes, bytes, source->device});
    }
  }
  const auto before = HsaBatchCopyCount();
  nocu_calls.store(0);
  other_copy_calls.store(0);
  const CopyOutcome result = api->CopyBatchTracked(2, fragments);
  if (!result.drained) src0.ptr = src1.ptr = dst.ptr = nullptr;
  ASSERT_TRUE(result.drained) << result.error;
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_EQ(HsaBatchCopyCount() - before, 2u);
  EXPECT_EQ(nocu_calls.load(), 0u);
  EXPECT_EQ(other_copy_calls.load(), 0u);
  std::vector<unsigned char> actual(2 * span), expected(2 * span);
  for (size_t i = 0; i < 2 * span; ++i) expected[i] = 17 + (i / bytes) % 2;
  ASSERT_EQ(hipMemcpy(actual.data(), dst.ptr, 2 * span, hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(actual, expected);
}

}  // namespace
}  // namespace mori::umbp::l1

int main(int argc, char** argv) {
  ::setenv("HSA_SDMA_LINEAR_B2B", "1", 1);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
