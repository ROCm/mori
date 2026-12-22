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

#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "umbp/common/hsa_batch_copy.h"
#include "umbp/l1/l1_pool.h"

namespace {
hipError_t stream_result = hipSuccess;
hipError_t device_result = hipSuccess;
int copies = 0, fail_copy = 0, device_drains = 0;
thread_local int current_device = 0;
bool hsa_requested = false;
mori::umbp::HsaCopyStatus hsa_result = mori::umbp::HsaCopyStatus::kDone;
int hsa_calls = 0, peer_queries = 0, fail_query = 0, fail_enable = 0, cleared_errors = 0;
}  // namespace

// Replace only the HSA transport helper in this binary. No ROCr operation is
// submitted; the L1 planner still decides eligibility and preserves completion.
namespace mori::umbp {
bool L1HsaBatchCopyRequested() { return hsa_requested; }
bool HsaBatchCopyAvailable() { return true; }
HsaCopyStatus HsaBatchCopy(int, int, const HsaCopyFragment*, size_t, std::string* error) {
  ++hsa_calls;
  if (hsa_result != HsaCopyStatus::kDone) *error = "injected HSA failure";
  return hsa_result;
}
}  // namespace mori::umbp

// Only the HIP boundary is replaced. The tracked-copy implementation, its
// locks, error propagation and legacy bool adapter are production code.
extern "C" {
hipError_t __wrap_hipDeviceCanAccessPeer(int* capable, int, int) {
  ++peer_queries;
  if (fail_query > 0) {
    --fail_query;
    return hipErrorUnknown;
  }
  *capable = 1;
  return hipSuccess;
}
hipError_t __wrap_hipDeviceEnablePeerAccess(int, unsigned int) {
  if (fail_enable > 0) {
    --fail_enable;
    return hipErrorUnknown;
  }
  return hipSuccess;
}
hipError_t __wrap_hipGetLastError() {
  ++cleared_errors;
  return hipSuccess;
}
hipError_t __wrap_hipGetDevice(int* device) {
  *device = current_device;
  return hipSuccess;
}
hipError_t __wrap_hipSetDevice(int device) {
  current_device = device;
  return hipSuccess;
}
hipError_t __wrap_hipStreamCreateWithFlags(hipStream_t* stream, unsigned int) {
  *stream = reinterpret_cast<hipStream_t>(1);
  return hipSuccess;
}
hipError_t __wrap_hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind,
                                 hipStream_t) {
  if (++copies == fail_copy) return hipErrorOutOfMemory;
  std::memcpy(dst, src, bytes);
  return hipSuccess;
}
hipError_t __wrap_hipStreamSynchronize(hipStream_t) { return stream_result; }
hipError_t __wrap_hipDeviceSynchronize() {
  ++device_drains;
  return device_result;
}
}

namespace mori::umbp::l1 {
namespace {
class L1HipCopyCpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (const char* raw = std::getenv("UMBP_L1_HSA_BATCH")) saved = raw;
    ::setenv("UMBP_L1_HSA_BATCH", "0", 1);
    stream_result = hipSuccess;
    device_result = hipSuccess;
    copies = fail_copy = device_drains = 0;
    hsa_requested = false;
    hsa_result = HsaCopyStatus::kDone;
    hsa_calls = peer_queries = fail_query = fail_enable = cleared_errors = 0;
    api = MakeHipMemoryApi();
  }
  void TearDown() override {
    if (saved)
      ::setenv("UMBP_L1_HSA_BATCH", saved->c_str(), 1);
    else
      ::unsetenv("UMBP_L1_HSA_BATCH");
  }
  std::vector<MemoryApi::Fragment> Fragments() { return {{dst, src, sizeof(src), 0}}; }
  std::vector<MemoryApi::Fragment> PeerFragments() {
    hsa_requested = true;
    return {{large_dst.data(), large_src.data(), 8192, 0},
            {large_dst.data() + 8192, large_src.data() + 8192, 8192, 0}};
  }
  std::vector<char> large_src = std::vector<char>(16384, 42);
  std::vector<char> large_dst = std::vector<char>(16384, 0);
  std::optional<std::string> saved;
  std::shared_ptr<MemoryApi> api;
  char src[4] = {1, 2, 3, 4}, dst[4] = {};
};

TEST_F(L1HipCopyCpuTest, AStreamErrorCanStillHaveADrainedDevice) {
  stream_result = hipErrorUnknown;
  const auto result = api->CopyBatchTracked(1, Fragments());
  EXPECT_FALSE(result.ok);
  EXPECT_TRUE(result.drained);
  EXPECT_EQ(device_drains, 1);
  EXPECT_EQ(std::memcmp(src, dst, sizeof(src)), 0);
  std::string error;
  EXPECT_FALSE(api->CopyBatch(1, Fragments(), &error));
}

TEST_F(L1HipCopyCpuTest, FailedDeviceDrainPreservesUnknownCompletion) {
  stream_result = device_result = hipErrorUnknown;
  const auto result = api->CopyBatchTracked(1, Fragments());
  EXPECT_FALSE(result.ok);
  EXPECT_FALSE(result.drained);
  EXPECT_EQ(device_drains, 1);
  std::string error;
  EXPECT_THROW(api->CopyBatch(1, Fragments(), &error), std::runtime_error);
}

TEST_F(L1HipCopyCpuTest, SubmissionFailureAlsoTriesTheDeviceAfterAStreamError) {
  stream_result = hipErrorUnknown;
  fail_copy = 2;
  auto fragments = Fragments();
  fragments.push_back(fragments.front());
  const auto result = api->CopyBatchTracked(1, fragments);
  EXPECT_FALSE(result.ok);
  EXPECT_TRUE(result.drained);
  EXPECT_EQ(device_drains, 1);
  EXPECT_NE(result.error.find("hipMemcpyAsync"), std::string::npos);
}

TEST_F(L1HipCopyCpuTest, ATransientPeerQueryFailureIsRetried) {
  auto fragments = PeerFragments();
  fail_query = 1;
  EXPECT_TRUE(api->CopyBatchTracked(1, fragments).ok);
  EXPECT_EQ(hsa_calls, 0);
  EXPECT_EQ(copies, 2);
  EXPECT_EQ(cleared_errors, 1);
  EXPECT_TRUE(api->CopyBatchTracked(1, fragments).ok);
  EXPECT_EQ(hsa_calls, 1);
  EXPECT_EQ(peer_queries, 3);
}

TEST_F(L1HipCopyCpuTest, ATransientPeerEnableFailureIsRetried) {
  auto fragments = PeerFragments();
  fail_enable = 1;
  EXPECT_TRUE(api->CopyBatchTracked(1, fragments).ok);
  EXPECT_EQ(hsa_calls, 0);
  EXPECT_EQ(cleared_errors, 1);
  EXPECT_TRUE(api->CopyBatchTracked(1, fragments).ok);
  EXPECT_EQ(hsa_calls, 1);
}

TEST_F(L1HipCopyCpuTest, UnknownHsaCompletionNeverUsesAHipDrainOrFallback) {
  auto fragments = PeerFragments();
  hsa_result = HsaCopyStatus::kFailed;
  const auto result = api->CopyBatchTracked(1, fragments);
  EXPECT_FALSE(result.ok);
  EXPECT_FALSE(result.drained);
  EXPECT_EQ(hsa_calls, 1);
  EXPECT_EQ(copies, 0);
  EXPECT_EQ(device_drains, 0);
}

TEST_F(L1HipCopyCpuTest, AHealthyStreamNeedsNoDeviceWideDrain) {
  const auto result = api->CopyBatchTracked(1, Fragments());
  EXPECT_TRUE(result.ok);
  EXPECT_TRUE(result.drained);
  EXPECT_EQ(device_drains, 0);
}
}  // namespace
}  // namespace mori::umbp::l1
