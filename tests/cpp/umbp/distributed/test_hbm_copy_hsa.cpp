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
//
// The SDMA batch copy (UMBP_HBM_COPY_HSA): the copy unit itself, then
// HbmCopyEngine::Submit taking plans through it.  ROCr reads
// HSA_SDMA_LINEAR_B2B once, when it initialises, so main() sets both variables
// before anything touches HIP.  Needs a GPU and ROCr's batch copy; skips without.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>

#include <cstdlib>
#include <cstring>
#include <vector>

#include "umbp/common/hsa_batch_copy.h"
#include "umbp/distributed/transfer/hbm_copy_engine.h"

namespace mori::umbp {
namespace {

constexpr size_t kFragment = 8448;         // an indexer row of the KV pool
constexpr size_t kStride = 2 * kFragment;  // gaps keep neighbouring fragments apart
constexpr int kFragments = 3000;           // three ops: 1024 + 1024 + 952

// Why these tests cannot run here, or null.
const char* Unavailable(int devices_needed = 1) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < devices_needed) {
    return devices_needed > 1 ? "needs two GPUs" : "needs a GPU";
  }
  if (!HsaBatchCopyEnabled()) return "HSA batch copy unavailable here";
  return nullptr;
}

#define SKIP_UNLESS_READY(...)                          \
  if (const char* why_not = Unavailable(__VA_ARGS__)) { \
    GTEST_SKIP() << why_not;                            \
  }

// Page-aligned host memory, so that it can be registered.
class HostBuffer {
 public:
  explicit HostBuffer(size_t bytes) : bytes_(bytes) {
    ptr_ = static_cast<char*>(
        mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (ptr_ == MAP_FAILED) ptr_ = nullptr;
    if (ptr_ != nullptr) std::memset(ptr_, 0, bytes);
  }
  ~HostBuffer() {
    if (registered_) (void)hipHostUnregister(ptr_);
    if (ptr_ != nullptr) munmap(ptr_, bytes_);
  }
  bool Register() {
    registered_ = hipHostRegister(ptr_, bytes_, hipHostRegisterMapped | hipHostRegisterPortable) ==
                  hipSuccess;
    return registered_;
  }
  char* data() { return ptr_; }
  size_t size() const { return bytes_; }

 private:
  char* ptr_ = nullptr;
  size_t bytes_;
  bool registered_ = false;
};

void FillPattern(char* p, size_t bytes, unsigned seed) {
  for (size_t i = 0; i < bytes; ++i) p[i] = static_cast<char>(i * 131 + seed * 7919 + (i >> 7));
}

// Every fragment equals `expected`; every byte between fragments equals `gap`.
void ExpectFragments(const char* actual, const char* expected, char gap, const char* what) {
  for (int i = 0; i < kFragments; ++i) {
    const size_t at = i * kStride;
    ASSERT_EQ(std::memcmp(actual + at, expected + at, kFragment), 0) << what << " fragment " << i;
    for (size_t j = kFragment; j < kStride; j += 997) {
      ASSERT_EQ(actual[at + j], gap) << what << " gap after fragment " << i;
    }
  }
}

std::vector<HsaCopyFragment> Fragments(const char* src, char* dst) {
  std::vector<HsaCopyFragment> fragments;
  for (int i = 0; i < kFragments; ++i) {
    fragments.push_back({src + i * kStride, dst + i * kStride, kFragment});
  }
  return fragments;
}

TEST(HsaBatchCopy, HostToGpuAndBackAcrossSeveralOps) {
  SKIP_UNLESS_READY()
  const size_t span = kStride * kFragments;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  ASSERT_TRUE(host.Register());
  FillPattern(host.data(), span, 1);
  const std::vector<char> original(host.data(), host.data() + span);

  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);

  std::string error;
  auto fragments = Fragments(host.data(), static_cast<char*>(device));
  ASSERT_EQ(HsaBatchCopy(-1, 0, fragments.data(), fragments.size(), &error), HsaCopyStatus::kDone)
      << error;
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device");

  // And back, into a host region that was zeroed.
  std::memset(host.data(), 0, span);
  auto back = Fragments(static_cast<char*>(device), host.data());
  ASSERT_EQ(HsaBatchCopy(0, -1, back.data(), back.size(), &error), HsaCopyStatus::kDone) << error;
  ExpectFragments(host.data(), original.data(), 0, "from the device");
  (void)hipFree(device);
}

TEST(HsaBatchCopy, BetweenTwoGpus) {
  SKIP_UNLESS_READY(2)
  const size_t span = kStride * kFragments;
  std::vector<char> pattern(span);
  FillPattern(pattern.data(), span, 2);

  void *from = nullptr, *to = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&from, span), hipSuccess);
  ASSERT_EQ(hipMemcpy(from, pattern.data(), span, hipMemcpyHostToDevice), hipSuccess);
  (void)hipDeviceEnablePeerAccess(1, 0);
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&to, span), hipSuccess);
  ASSERT_EQ(hipMemset(to, 0, span), hipSuccess);
  (void)hipDeviceEnablePeerAccess(0, 0);
  (void)hipGetLastError();

  std::string error;
  auto fragments = Fragments(static_cast<char*>(from), static_cast<char*>(to));
  ASSERT_EQ(HsaBatchCopy(0, 1, fragments.data(), fragments.size(), &error), HsaCopyStatus::kDone)
      << error;
  std::vector<char> landed(span);
  ASSERT_EQ(hipMemcpy(landed.data(), to, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(landed.data(), pattern.data(), 0, "gpu to gpu");
  (void)hipFree(from);
  (void)hipFree(to);
}

TEST(HsaBatchCopy, UnknownDeviceIsNotTaken) {
  SKIP_UNLESS_READY()
  char byte = 0;
  HsaCopyFragment fragment{&byte, &byte, 1};
  std::string error;
  EXPECT_EQ(HsaBatchCopy(-1, 9999, &fragment, 1, &error), HsaCopyStatus::kNotTaken);
  EXPECT_FALSE(error.empty());
}

TransferItem Item(const TransferRef& src, const TransferRef& dst, uint64_t offset, size_t tag) {
  TransferItem item;
  item.src = src;
  item.src_offset = offset;
  item.dst = dst;
  item.dst_offset = offset;
  item.size = kFragment;
  item.tag = tag;
  return item;
}

std::vector<TransferPlan> PlanFragments(HbmCopyEngine& engine, const TransferRef& src,
                                        const TransferRef& dst, int fragments) {
  std::vector<TransferItem> items;
  for (int i = 0; i < fragments; ++i) items.push_back(Item(src, dst, i * kStride, i));
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  return std::move(planned.plans);
}

void SubmitAll(HbmCopyEngine& engine, std::vector<TransferPlan> plans) {
  std::vector<TransferFailure> failures;
  if (auto handle = engine.Submit(std::move(plans))) handle->Wait(&failures);
  EXPECT_TRUE(failures.empty());
}

TEST(HbmCopyEngineHsa, SubmitTakesRegisteredPlansThroughTheBatchCopy) {
  SKIP_UNLESS_READY()
  const size_t span = kStride * kFragments;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 3);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 0);

  uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, PlanFragments(engine, host_ref, gpu_ref, kFragments));
  if (HsaBatchCopyCount() == before) {
    (void)hipFree(device);
    GTEST_SKIP() << "host region not registered on this device";
  }
  EXPECT_EQ(HsaBatchCopyCount(), before + 1);
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device");

  std::memset(host.data(), 0, span);
  before = HsaBatchCopyCount();
  SubmitAll(engine, PlanFragments(engine, gpu_ref, host_ref, kFragments));
  EXPECT_EQ(HsaBatchCopyCount(), before + 1);
  ExpectFragments(host.data(), original.data(), 0, "from the device");
  (void)hipFree(device);
}

TEST(HbmCopyEngineHsa, UnregisteredHostAndSingleFragmentStayOnHipMemcpy) {
  SKIP_UNLESS_READY()
  const size_t span = kStride * 8;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 4);

  HbmCopyEngine engine;  // no region declared: the host side is plain memory
  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 0);

  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, PlanFragments(engine, host_ref, gpu_ref, 8));
  engine.AddHostGatherRegion(host.data(), span);
  SubmitAll(engine, PlanFragments(engine, host_ref, gpu_ref, 1));
  EXPECT_EQ(HsaBatchCopyCount(), before) << "neither plan should have gone through the batch copy";

  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(std::memcmp(on_device.data() + i * kStride, host.data() + i * kStride, kFragment), 0)
        << "fragment " << i;
  }
  (void)hipFree(device);
}

}  // namespace
}  // namespace mori::umbp

int main(int argc, char** argv) {
  ::setenv("UMBP_HBM_COPY_HSA", "1", 1);
  ::setenv("HSA_SDMA_LINEAR_B2B", "1", 1);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
