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
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "umbp/common/hsa_batch_copy.h"
#include "umbp/l1/l1_pool.h"

namespace {
hipError_t stream_result = hipSuccess;
hipError_t device_result = hipSuccess;
std::atomic<int> copies{0}, fail_copy{0}, device_drains{0};
thread_local int current_device = 0;
bool hsa_requested = false;
mori::umbp::HsaCopyStatus hsa_result = mori::umbp::HsaCopyStatus::kDone;
std::atomic<int> hsa_calls{0}, peer_queries{0}, fail_query{0}, fail_enable{0}, cleared_errors{0};
std::atomic<int> many_calls{0}, batch_count{0}, available_checks{0}, nocu_calls{0};
std::atomic<bool> hsa_available{true};
std::function<void()> hsa_hook;
std::mutex checks_mutex;
std::condition_variable checks_changed;
}  // namespace

// Replace only the HSA transport helper in this binary. No ROCr operation is
// submitted; the L1 planner still decides eligibility and preserves completion.
namespace mori::umbp {
bool L1HsaBatchCopyRequested() { return hsa_requested; }
bool HsaBatchCopyAvailable() {
  ++available_checks;
  checks_changed.notify_all();
  return hsa_available;
}
HsaCopyStatus HsaBatchCopy(int, int, const HsaCopyFragment* fragments, size_t count,
                           std::string* error) {
  ++hsa_calls;
  if (hsa_hook) hsa_hook();
  if (hsa_result != HsaCopyStatus::kDone)
    *error = "injected HSA failure";
  else
    for (size_t i = 0; i < count; ++i)
      std::memcpy(fragments[i].dst, fragments[i].src, fragments[i].bytes);
  return hsa_result;
}
void HsaBatchCopyMany(HsaCopyBatch* batches, size_t count) {
  ++many_calls;
  batch_count = static_cast<int>(count);
  for (size_t i = 0; i < count; ++i) {
    auto& batch = batches[i];
    batch.status = HsaBatchCopy(batch.src_device, batch.dst_device, batch.fragments, batch.count,
                                &batch.error);
  }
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
hipError_t __wrap_hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind,
                                 hipStream_t) {
  if (kind == hipMemcpyDeviceToDeviceNoCU) ++nocu_calls;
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
    copies = 0;
    fail_copy = 0;
    device_drains = 0;
    hsa_requested = false;
    hsa_result = HsaCopyStatus::kDone;
    hsa_calls = 0;
    peer_queries = 0;
    fail_query = 0;
    fail_enable = 0;
    cleared_errors = 0;
    many_calls = 0;
    batch_count = 0;
    available_checks = 0;
    nocu_calls = 0;
    hsa_available = true;
    hsa_hook = {};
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

TEST_F(L1HipCopyCpuTest, DisabledBatchingPreservesHipD2DForBothDevicePairs) {
  EXPECT_TRUE(api->CopyBatchTracked(1, Fragments()).ok);
  EXPECT_TRUE(api->CopyBatchTracked(0, Fragments()).ok);
  EXPECT_EQ(copies, 2);
  EXPECT_EQ(nocu_calls, 0);
  EXPECT_EQ(many_calls, 0);
}

TEST_F(L1HipCopyCpuTest, SmallPeerFragmentsBatchWithoutTheGatherFloor) {
  auto fragments = PeerFragments();
  for (auto& fragment : fragments) fragment.bytes = 512;
  EXPECT_TRUE(api->CopyBatchTracked(1, fragments).ok);
  EXPECT_EQ(hsa_calls, 1);
  EXPECT_EQ(copies, 0);
  EXPECT_EQ(batch_count, 1);
}

TEST_F(L1HipCopyCpuTest, SameDeviceAndUnavailableHsaUseOrdinaryHipD2D) {
  const auto fragments = PeerFragments();
  EXPECT_TRUE(api->CopyBatchTracked(0, fragments).ok);
  hsa_available = false;
  EXPECT_TRUE(api->CopyBatchTracked(1, fragments).ok);
  EXPECT_EQ(hsa_calls, 0);
  EXPECT_EQ(copies, 4);
  EXPECT_EQ(nocu_calls, 0);
}

TEST_F(L1HipCopyCpuTest, SourceGroupsAreSubmittedTogether) {
  auto fragments = PeerFragments();
  fragments.push_back({dst, src, 2, 2});
  fragments.push_back({dst + 2, src + 2, 2, 2});
  EXPECT_TRUE(api->CopyBatchTracked(1, fragments).ok);
  EXPECT_EQ(many_calls, 1);
  EXPECT_EQ(batch_count, 2);
  EXPECT_EQ(hsa_calls, 2);
  EXPECT_EQ(copies, 0);
  EXPECT_EQ(std::memcmp(src, dst, sizeof(src)), 0);
}

TEST_F(L1HipCopyCpuTest, QueuedCopiesRecheckTheLatchAfterTheDeviceLock) {
  using namespace std::chrono_literals;
  const auto fragments = PeerFragments();
  // Warm peer access before the blocked batch, so the queued calls only need
  // the shared runtime lock and can reach the destination lock.
  ASSERT_TRUE(api->CopyBatchTracked(1, fragments).ok);
  hsa_calls = 0;
  many_calls = 0;
  available_checks = 0;
  hsa_result = HsaCopyStatus::kFailed;
  std::promise<void> entered, release;
  const auto resume = release.get_future().share();
  hsa_hook = [&] {
    entered.set_value();
    resume.wait();
    hsa_available = false;
  };
  auto first = std::async(std::launch::async, [&] { return api->CopyBatchTracked(1, fragments); });
  EXPECT_EQ(entered.get_future().wait_for(2s), std::future_status::ready);
  std::vector<std::future<CopyOutcome>> queued;
  std::vector<std::vector<char>> destinations(3, std::vector<char>(16384));
  for (int i = 0; i < 3; ++i)
    queued.push_back(std::async(std::launch::async, [&, i] {
      auto own = fragments;
      own[0].dst = destinations[i].data();
      own[1].dst = destinations[i].data() + 8192;
      return api->CopyBatchTracked(1, own);
    }));
  {
    std::unique_lock<std::mutex> lock(checks_mutex);
    EXPECT_TRUE(checks_changed.wait_for(lock, 2s, [&] { return available_checks >= 5; }));
  }
  release.set_value();
  EXPECT_FALSE(first.get().drained);
  for (auto& pending : queued) {
    const auto result = pending.get();
    EXPECT_TRUE(result.ok);
    EXPECT_TRUE(result.drained);
  }
  EXPECT_EQ(hsa_calls, 1);
  EXPECT_EQ(many_calls, 1);
  EXPECT_EQ(copies, 6);
  EXPECT_EQ(nocu_calls, 0);
}
}  // namespace
}  // namespace mori::umbp::l1
