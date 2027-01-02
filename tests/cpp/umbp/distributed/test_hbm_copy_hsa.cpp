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

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sys/mman.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "src/io/fabric/hsa_agents.hpp"
#include "umbp/common/hsa_batch_copy.h"
#include "umbp/distributed/transfer/hbm_copy_engine.h"

namespace mori::umbp {
namespace {

constexpr size_t kFragment = 8448;         // an indexer row of the KV pool
constexpr size_t kStride = 2 * kFragment;  // gaps keep neighbouring fragments apart
// Two ops: 4096 + 904.
constexpr int kFragments = 5000;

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
  // The address the GPU uses for this memory once it is registered.  It is the
  // host address when ROCr registers host memory as SVM, and another one when it
  // does not (HSA_USE_SVM=0, or a driver without SVM).
  char* GpuAddress() const {
    void* address = nullptr;
    return hipHostGetDevicePointer(&address, ptr_, 0) == hipSuccess ? static_cast<char*>(address)
                                                                    : nullptr;
  }

 private:
  char* ptr_ = nullptr;
  size_t bytes_;
  bool registered_ = false;
};

void FillPattern(char* p, size_t bytes, unsigned seed) {
  for (size_t i = 0; i < bytes; ++i) p[i] = static_cast<char>(i * 131 + seed * 7919 + (i >> 7));
}

// Every fragment equals `expected`; every byte between fragments equals `gap`.
void ExpectFragments(const char* actual, const char* expected, char gap, const char* what,
                     int count = kFragments, size_t fragment = kFragment, size_t stride = kStride) {
  for (int i = 0; i < count; ++i) {
    const size_t at = i * stride;
    ASSERT_EQ(std::memcmp(actual + at, expected + at, fragment), 0) << what << " fragment " << i;
    for (size_t j = fragment; j < stride; j += 997) {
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
  char* const host_gpu = host.GpuAddress();
  ASSERT_NE(host_gpu, nullptr);
  FillPattern(host.data(), span, 1);
  const std::vector<char> original(host.data(), host.data() + span);

  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream

  std::string error;
  auto fragments = Fragments(host_gpu, static_cast<char*>(device));
  ASSERT_EQ(HsaBatchCopy(-1, 0, fragments.data(), fragments.size(), &error), HsaCopyStatus::kDone)
      << error;
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device");

  // And back, into a host region that was zeroed.
  std::memset(host.data(), 0, span);
  auto back = Fragments(static_cast<char*>(device), host_gpu);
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

// One fragment far over an op's usual entries, at an odd offset: host -> GPU 0
// -> GPU 1 -> GPU 0 -> host.  What UMBP_HBM_COPY_HSA_FORCE and the size rule's
// missing upper bound both send here (a pool-to-pool copy of a run of blocks is
// a few MiB a fragment).
TEST(HsaBatchCopy, OneLargeFragmentAcrossHostAndTwoGpus) {
  SKIP_UNLESS_READY(2)
  const size_t big = (24ULL << 20) + 12345;
  const size_t lead = 4096 + 96;
  const size_t span = lead + big + 8192;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  ASSERT_TRUE(host.Register());
  char* const host_gpu = host.GpuAddress();
  ASSERT_NE(host_gpu, nullptr);
  FillPattern(host.data(), span, 5);
  const std::vector<char> original(host.data(), host.data() + span);

  void *a = nullptr, *back = nullptr, *b = nullptr;
  ASSERT_EQ(hipSetDevice(1), hipSuccess);
  ASSERT_EQ(hipMalloc(&b, span), hipSuccess);
  ASSERT_EQ(hipMemset(b, 0, span), hipSuccess);
  (void)hipDeviceEnablePeerAccess(0, 0);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&a, span), hipSuccess);
  ASSERT_EQ(hipMalloc(&back, span), hipSuccess);
  ASSERT_EQ(hipMemset(a, 0, span), hipSuccess);
  ASSERT_EQ(hipMemset(back, 0, span), hipSuccess);
  (void)hipDeviceEnablePeerAccess(1, 0);
  (void)hipGetLastError();
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  std::string error;
  auto one = [&](const char* src, void* dst) {
    return HsaCopyFragment{src + lead, static_cast<char*>(dst) + lead, big};
  };
  HsaCopyFragment step = one(host_gpu, a);
  ASSERT_EQ(HsaBatchCopy(-1, 0, &step, 1, &error), HsaCopyStatus::kDone) << error;
  step = one(static_cast<char*>(a), b);
  ASSERT_EQ(HsaBatchCopy(0, 1, &step, 1, &error), HsaCopyStatus::kDone) << error;
  step = one(static_cast<char*>(b), back);
  ASSERT_EQ(HsaBatchCopy(1, 0, &step, 1, &error), HsaCopyStatus::kDone) << error;
  std::memset(host.data(), 0, span);
  step = one(static_cast<char*>(back), host_gpu);
  ASSERT_EQ(HsaBatchCopy(0, -1, &step, 1, &error), HsaCopyStatus::kDone) << error;

  EXPECT_EQ(std::memcmp(host.data() + lead, original.data() + lead, big), 0);
  for (size_t i = 0; i < lead; ++i) ASSERT_EQ(host.data()[i], 0) << "before the fragment, " << i;
  for (size_t i = lead + big; i < span; ++i) ASSERT_EQ(host.data()[i], 0) << "after the fragment";
  (void)hipFree(a);
  (void)hipFree(back);
  (void)hipFree(b);
}

// The ROCr mode follows the GPU: back-to-back on gfx9, fan-out on gfx1250.  Ops are 4096
// entries on both.
TEST(HsaBatchCopy, B2bModeFollowsTheGpu) {
  SKIP_UNLESS_READY()
  hipDeviceProp_t properties{};
  ASSERT_EQ(hipGetDeviceProperties(&properties, 0), hipSuccess);
  const bool gfx125 = std::string(properties.gcnArchName).find("gfx125") != std::string::npos;
  EXPECT_STREQ(HsaSdmaLinearB2bValue(), gfx125 ? "0" : "1") << properties.gcnArchName;
  EXPECT_EQ(HsaBatchCopyEntriesPerOp(), size_t{4096});
}

TEST(HsaBatchCopy, UnknownDeviceIsNotTaken) {
  SKIP_UNLESS_READY()
  char byte = 0;
  HsaCopyFragment fragment{&byte, &byte, 1};
  std::string error;
  EXPECT_EQ(HsaBatchCopy(-1, 9999, &fragment, 1, &error), HsaCopyStatus::kNotTaken);
  EXPECT_FALSE(error.empty());
}

// Several batches in one call: host to every GPU (up to four), with a batch to
// an unknown device among them.  Each batch gets its own answer, and the bad one
// does not stop the others.
TEST(HsaBatchCopy, ManyBatchesToSeveralGpusEachLandOrAnswer) {
  SKIP_UNLESS_READY(2)
  int devices = 0;
  ASSERT_EQ(hipGetDeviceCount(&devices), hipSuccess);
  const int gpus = std::min(devices, 4);
  const size_t span = kStride * kFragments;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  ASSERT_TRUE(host.Register());
  char* const host_gpu = host.GpuAddress();
  ASSERT_NE(host_gpu, nullptr);
  FillPattern(host.data(), span, 8);
  const std::vector<char> original(host.data(), host.data() + span);

  std::vector<void*> device(gpus, nullptr);
  std::vector<std::vector<HsaCopyFragment>> fragments(gpus);
  for (int g = 0; g < gpus; ++g) {
    ASSERT_EQ(hipSetDevice(g), hipSuccess);
    ASSERT_EQ(hipMalloc(&device[g], span), hipSuccess);
    ASSERT_EQ(hipMemset(device[g], 0, span), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
    fragments[g] = Fragments(host_gpu, static_cast<char*>(device[g]));
  }
  char byte = 0;
  HsaCopyFragment stray{&byte, &byte, 1};

  // GPU 0, the unknown device, then the other GPUs.
  std::vector<HsaCopyBatch> batches;
  auto add = [&batches](int dst, const HsaCopyFragment* first, size_t count) {
    HsaCopyBatch& batch = batches.emplace_back();
    batch.src_device = -1;
    batch.dst_device = dst;
    batch.fragments = first;
    batch.count = count;
  };
  add(0, fragments[0].data(), fragments[0].size());
  add(9999, &stray, 1);
  for (int g = 1; g < gpus; ++g) add(g, fragments[g].data(), fragments[g].size());

  const uint64_t before = HsaBatchCopyCount();
  HsaBatchCopyMany(batches.data(), batches.size());
  EXPECT_EQ(HsaBatchCopyCount(), before + gpus);
  EXPECT_EQ(batches[1].status, HsaCopyStatus::kNotTaken);
  EXPECT_FALSE(batches[1].error.empty());
  std::vector<char> on_device(span);
  for (int g = 0; g < gpus; ++g) {
    const HsaCopyBatch& batch = batches[g == 0 ? 0 : g + 1];
    ASSERT_EQ(batch.status, HsaCopyStatus::kDone) << "GPU " << g << ": " << batch.error;
    EXPECT_GT(batch.seconds, 0.0);
    ASSERT_EQ(hipMemcpy(on_device.data(), device[g], span, hipMemcpyDeviceToHost), hipSuccess);
    ExpectFragments(on_device.data(), original.data(), 0, ("GPU " + std::to_string(g)).c_str());
  }
  for (void* d : device) (void)hipFree(d);
}

// Puts a variable of the environment back as it was.
class RestoreEnv {
 public:
  explicit RestoreEnv(const char* name = "UMBP_HBM_COPY_HSA") : name_(name) {
    const char* value = std::getenv(name);
    had_ = value != nullptr;
    if (had_) saved_ = value;
  }
  ~RestoreEnv() {
    if (had_) {
      ::setenv(name_, saved_.c_str(), 1);
    } else {
      ::unsetenv(name_);
    }
  }

 private:
  const char* const name_;
  bool had_ = false;
  std::string saved_;
};

// At least two fragments averaging 8 KiB, and no upper bound.
TEST(HsaBatchCopy, SizeRuleIsAFloorOfEightKiBAndNoCap) {
  EXPECT_FALSE(HsaShapeEligible(0, 0));
  EXPECT_FALSE(HsaShapeEligible(1, size_t{1} << 20));  // one fragment is hipMemcpy's case
  EXPECT_FALSE(HsaShapeEligible(6000, 6000 * 2048));   // the kernel is faster
  EXPECT_FALSE(HsaShapeEligible(2, 2 * kHsaMinMeanFragmentBytes - 2));
  EXPECT_TRUE(HsaShapeEligible(2, 2 * kHsaMinMeanFragmentBytes));
  EXPECT_TRUE(HsaShapeEligible(793, 793 * 8448));  // an indexer row of the KV pool
  EXPECT_TRUE(HsaShapeEligible(72, 72 * 786432));  // over the gather kernel's 128 KiB cap
}

// Asked of ROCr itself: when RocrHasBatchCopy() is wrong, the other tests only skip.
TEST(HsaBatchCopy, RocrHasBatchCopyAgreesWithRocr) {
#ifdef HSA_AMD_MEMORY_COPY_OP_VERSION
  EXPECT_EQ(mori::io::fabric::RocrHasBatchCopy(),
            ::dlsym(RTLD_DEFAULT, "hsa_amd_memory_async_batch_copy") != nullptr);
#else
  EXPECT_FALSE(mori::io::fabric::RocrHasBatchCopy());
#endif
}

// The standalone server decides by this test whether to put
// HSA_SDMA_LINEAR_B2B in the environment, and the engine decides by it whether
// to use the copy: a value that turns the copy off must not leave ROCr in
// back-to-back mode.
TEST(HsaBatchCopy, RequestedIgnoresEmptyZeroOffAndFalse) {
  RestoreEnv restore;
  const auto requested = [](const char* value) {
    if (value == nullptr) {
      ::unsetenv("UMBP_HBM_COPY_HSA");
    } else {
      ::setenv("UMBP_HBM_COPY_HSA", value, 1);
    }
    return HsaBatchCopyRequested();
  };
  if (!requested("1")) GTEST_SKIP() << "no ROCr batch copy in this build";
  EXPECT_TRUE(requested("on"));
  EXPECT_FALSE(requested(nullptr));
  EXPECT_FALSE(requested(""));
  EXPECT_FALSE(requested("0"));
  EXPECT_FALSE(requested("off"));
  EXPECT_FALSE(requested("false"));
}

// Which servers send the copies between host memory and their GPUs to the SDMA engines untold.
TEST(HbmSdmaByDefault, OnGfx1250InTheModeThatUsesAllEngines) {
  EXPECT_TRUE(HbmSdmaByDefault(true, nullptr, nullptr));
  EXPECT_TRUE(HbmSdmaByDefault(true, "1", "0"));
  EXPECT_FALSE(HbmSdmaByDefault(false, nullptr, nullptr));  // another GPU as well
  EXPECT_FALSE(HbmSdmaByDefault(true, "0", nullptr));       // ROCr is told to do without them
  EXPECT_FALSE(HbmSdmaByDefault(true, nullptr, "1"));
  EXPECT_FALSE(HbmSdmaByDefault(true, nullptr, ""));
}

// Which servers send their copies over the fabric to the SDMA engines untold.
TEST(FabricSdmaByDefault, OnGfx1250ForAServerThatCopiesOverTheFabric) {
  EXPECT_TRUE(FabricSdmaByDefault(true, "/k.hsaco", nullptr, nullptr));
  EXPECT_TRUE(FabricSdmaByDefault(true, "/k.hsaco", "1", "0"));
  EXPECT_FALSE(FabricSdmaByDefault(false, "/k.hsaco", nullptr, nullptr));  // another GPU as well
  EXPECT_FALSE(FabricSdmaByDefault(false, "/k.hsaco", nullptr, "0"));
  EXPECT_FALSE(FabricSdmaByDefault(true, nullptr, nullptr, nullptr));  // no copies over the fabric
  EXPECT_FALSE(FabricSdmaByDefault(true, "", nullptr, nullptr));
  // ROCr is told to do without the engines.
  EXPECT_FALSE(FabricSdmaByDefault(true, "/k.hsaco", "0", nullptr));
  EXPECT_FALSE(FabricSdmaByDefault(true, "/k.hsaco", "0", "0"));
  // ROCr is in a mode in which the engines are slower than the copy kernel.
  EXPECT_FALSE(FabricSdmaByDefault(true, "/k.hsaco", nullptr, "1"));
  EXPECT_FALSE(FabricSdmaByDefault(true, "/k.hsaco", nullptr, ""));
}

// By KFD's topology, as the server asks.  Not any other gfx12.5.
bool EveryGpuIsGfx1250() {
  bool any = false;
  for (int node = 0;; ++node) {
    std::ifstream properties("/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node) +
                             "/properties");
    if (!properties) return any;
    for (std::string line; std::getline(properties, line);) {
      if (line.rfind("gfx_target_version ", 0) != 0 || line == "gfx_target_version 0") continue;
      if (line != "gfx_target_version 120500") return false;
      any = true;
    }
  }
}

// Asked of this host: what the standalone server does at its start.
TEST(FabricSdmaByDefault, FollowsTheHostAndTheEnvironment) {
  RestoreEnv kernel("UMBP_FABRIC_KERNEL_PATH");
  RestoreEnv engines("HSA_ENABLE_SDMA");
  RestoreEnv mode("HSA_SDMA_LINEAR_B2B");
  ::setenv("UMBP_FABRIC_KERNEL_PATH", "/k.hsaco", 1);
  ::unsetenv("HSA_ENABLE_SDMA");
  ::unsetenv("HSA_SDMA_LINEAR_B2B");
  EXPECT_EQ(FabricSdmaByDefault(), mori::io::fabric::RocrHasBatchCopy() && EveryGpuIsGfx1250());
  ::setenv("HSA_ENABLE_SDMA", "0", 1);
  EXPECT_FALSE(FabricSdmaByDefault());
  ::unsetenv("HSA_ENABLE_SDMA");
  ::setenv("HSA_SDMA_LINEAR_B2B", "1", 1);
  EXPECT_FALSE(FabricSdmaByDefault());
  EXPECT_FALSE(HbmSdmaByDefault());
  ::setenv("HSA_SDMA_LINEAR_B2B", "0", 1);
  ::unsetenv("UMBP_FABRIC_KERNEL_PATH");
  EXPECT_FALSE(FabricSdmaByDefault());
  // The copies inside the node do not ask for the fabric.
  EXPECT_EQ(HbmSdmaByDefault(), mori::io::fabric::RocrHasBatchCopy() && EveryGpuIsGfx1250());
}

// What the server says it has turned on is what nobody else has said anything about.
TEST(FabricSdmaByDefault, NamesTheSwitchesThatAreNotSet) {
  RestoreEnv io("MORI_IO_FABRIC_COPY_SDMA");
  RestoreEnv l1("UMBP_L1_FABRIC_COPY_SDMA");
  ::unsetenv("MORI_IO_FABRIC_COPY_SDMA");
  ::unsetenv("UMBP_L1_FABRIC_COPY_SDMA");
  EXPECT_EQ(UnsetFabricSdmaSwitches(), "MORI_IO_FABRIC_COPY_SDMA and UMBP_L1_FABRIC_COPY_SDMA");
  ::setenv("MORI_IO_FABRIC_COPY_SDMA", "0", 1);
  EXPECT_EQ(UnsetFabricSdmaSwitches(), "UMBP_L1_FABRIC_COPY_SDMA");
  ::setenv("UMBP_L1_FABRIC_COPY_SDMA", "1", 1);
  EXPECT_EQ(UnsetFabricSdmaSwitches(), "");
}

TransferItem Item(const TransferRef& src, const TransferRef& dst, uint64_t offset, size_t tag,
                  size_t size = kFragment) {
  TransferItem item;
  item.src = src;
  item.src_offset = offset;
  item.dst = dst;
  item.dst_offset = offset;
  item.size = size;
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

// Fragments under the floor stay with the gather kernel: a copy engine batch of
// them is slower, so the batch copy is not used even when it is on.
TEST(HbmCopyEngineHsa, SmallFragmentsStayWithTheGatherKernel) {
  SKIP_UNLESS_READY()
  constexpr size_t kSmall = 2048;
  constexpr int kCount = 200;
  const size_t span = 2 * kSmall * kCount;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 9);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 0);
  std::vector<TransferItem> items;
  for (int i = 0; i < kCount; ++i) {
    items.push_back(Item(host_ref, gpu_ref, i * 2 * kSmall, i, kSmall));
  }
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());

  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  EXPECT_EQ(HsaBatchCopyCount(), before) << "2 KiB fragments are the kernel's";
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device", kCount, kSmall,
                  2 * kSmall);
  (void)hipFree(device);
}

// UMBP_HBM_COPY_HSA_FORCE drops the size rule: the same 2 KiB fragments, and a
// single fragment, take the batch copy; without it they do not.
TEST(HbmCopyEngineHsa, ForceTakesSmallFragmentsAndASingleOne) {
  SKIP_UNLESS_READY()
  constexpr size_t kSmall = 2048;
  constexpr int kCount = 200;
  const size_t span = 2 * kSmall * kCount;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 10);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 0);
  auto small_plans = [&](const TransferRef& src, const TransferRef& dst, int count) {
    std::vector<TransferItem> items;
    for (int i = 0; i < count; ++i) items.push_back(Item(src, dst, i * 2 * kSmall, i, kSmall));
    auto planned = engine.Plan(items);
    EXPECT_TRUE(planned.rejected_tags.empty());
    return std::move(planned.plans);
  };

  EXPECT_FALSE(HsaBatchCopyAnyShape());
  ::setenv("UMBP_HBM_COPY_HSA_FORCE", "1", 1);
  EXPECT_TRUE(HsaBatchCopyAnyShape());
  uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, small_plans(host_ref, gpu_ref, kCount));
  if (HsaBatchCopyCount() == before) {
    ::unsetenv("UMBP_HBM_COPY_HSA_FORCE");
    (void)hipFree(device);
    GTEST_SKIP() << "host region not registered on this device";
  }
  EXPECT_EQ(HsaBatchCopyCount(), before + 1) << "2 KiB fragments, forced";
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device", kCount, kSmall,
                  2 * kSmall);

  // A single fragment, back to the host.
  std::memset(host.data(), 0, span);
  before = HsaBatchCopyCount();
  SubmitAll(engine, small_plans(gpu_ref, host_ref, 1));
  EXPECT_EQ(HsaBatchCopyCount(), before + 1) << "one fragment, forced";
  EXPECT_EQ(std::memcmp(host.data(), original.data(), kSmall), 0);
  EXPECT_EQ(host.data()[kSmall], 0);

  ::setenv("UMBP_HBM_COPY_HSA_FORCE", "0", 1);
  EXPECT_FALSE(HsaBatchCopyAnyShape());
  ::unsetenv("UMBP_HBM_COPY_HSA_FORCE");
  before = HsaBatchCopyCount();
  SubmitAll(engine, small_plans(host_ref, gpu_ref, kCount));
  EXPECT_EQ(HsaBatchCopyCount(), before) << "without the switch they are the kernel's again";
  (void)hipFree(device);
}

// Over the gather kernel's 128 KiB cap the copy engine is the better way, in both
// directions: one batch, where hipMemcpy would be one call each.
TEST(HbmCopyEngineHsa, FragmentsAboveTheGatherCapTakeTheBatchCopy) {
  SKIP_UNLESS_READY()
  constexpr size_t kLarge = size_t{256} << 10;
  constexpr int kCount = 8;
  const size_t span = 2 * kLarge * kCount;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 10);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  void* device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&device, span), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, span), hipSuccess);
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  const auto gpu_ref = TransferRef::HostBytes(device, span, mori::io::MemoryLocationType::GPU, 0);

  std::vector<TransferItem> up, down;
  for (int i = 0; i < kCount; ++i) {
    up.push_back(Item(host_ref, gpu_ref, i * 2 * kLarge, i, kLarge));
    down.push_back(Item(gpu_ref, host_ref, i * 2 * kLarge, i, kLarge));
  }
  auto planned = engine.Plan(up);
  EXPECT_TRUE(planned.rejected_tags.empty());
  uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  if (HsaBatchCopyCount() == before) {
    (void)hipFree(device);
    GTEST_SKIP() << "host region not registered on this device";
  }
  EXPECT_EQ(HsaBatchCopyCount(), before + 1);
  std::vector<char> on_device(span);
  ASSERT_EQ(hipMemcpy(on_device.data(), device, span, hipMemcpyDeviceToHost), hipSuccess);
  ExpectFragments(on_device.data(), original.data(), 0, "to the device", kCount, kLarge,
                  2 * kLarge);

  std::memset(host.data(), 0, span);
  planned = engine.Plan(down);
  EXPECT_TRUE(planned.rejected_tags.empty());
  before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  EXPECT_EQ(HsaBatchCopyCount(), before + 1);
  ExpectFragments(host.data(), original.data(), 0, "from the device", kCount, kLarge, 2 * kLarge);
  (void)hipFree(device);
}

// A Submit has one plan for each pair of buffers it touches, a load from several
// pool regions for one.  The plans of one (source, destination) pair of devices
// are one batch, so the counter moves once for all of them.  4400 fragments are
// more than the 4096 an op carries.
TEST(HbmCopyEngineHsa, PlansOfOnePairShareOneBatchCopy) {
  SKIP_UNLESS_READY()
  constexpr int kPlans = 4;
  constexpr int kPerPlan = 1100;
  const size_t span = kStride * kPerPlan;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 5);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  void* device[kPlans] = {};
  std::vector<TransferItem> items;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  for (int plan = 0; plan < kPlans; ++plan) {
    ASSERT_EQ(hipMalloc(&device[plan], span), hipSuccess);
    ASSERT_EQ(hipMemset(device[plan], 0, span), hipSuccess);
    const auto gpu_ref =
        TransferRef::HostBytes(device[plan], span, mori::io::MemoryLocationType::GPU, 0);
    for (int i = 0; i < kPerPlan; ++i) {
      items.push_back(Item(host_ref, gpu_ref, i * kStride, plan * kPerPlan + i));
    }
  }
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  ASSERT_EQ(planned.plans.size(), static_cast<size_t>(kPlans));

  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  const uint64_t batches = HsaBatchCopyCount() - before;
  std::vector<char> on_device(span);
  for (int plan = 0; plan < kPlans; ++plan) {
    if (batches != 0) {
      ASSERT_EQ(hipMemcpy(on_device.data(), device[plan], span, hipMemcpyDeviceToHost), hipSuccess);
      ExpectFragments(on_device.data(), original.data(), 0, "to the device", kPerPlan);
    }
    (void)hipFree(device[plan]);
  }
  if (batches == 0) GTEST_SKIP() << "host region not registered on this device";
  EXPECT_EQ(batches, 1u) << "the plans of one pair of devices should go out as one batch";
}

// An engine that keeps one tensor per layer brings one plan of one fragment for
// each.  Over the gather kernel's cap they go out together as one batch, both
// ways; a single one is still hipMemcpy's, and small ones the kernel's.
TEST(HbmCopyEngineHsa, LargeSingleFragmentPlansShareOneBatchCopy) {
  SKIP_UNLESS_READY()
  constexpr int kTensors = 36;                          // K and V of 18 layers
  constexpr size_t kLarge = (size_t{484} << 10) + 512;  // over the kernel's 128 KiB cap
  constexpr size_t kSmall = size_t{64} << 10;           // under it
  const size_t span = kLarge * kTensors;
  HostBuffer host(span);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span, 11);
  const std::vector<char> original(host.data(), host.data() + span);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span);
  const auto host_ref = TransferRef::HostBytes(host.data(), span);
  void* device[kTensors] = {};
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  for (void*& tensor : device) {
    ASSERT_EQ(hipMalloc(&tensor, kLarge), hipSuccess);
    ASSERT_EQ(hipMemset(tensor, 0, kLarge), hipSuccess);
  }
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
  // One plan per tensor: tensor i against bytes [i * kLarge, i * kLarge + size) of the host.
  auto plans = [&](bool to_device, int count, size_t size) {
    std::vector<TransferItem> items;
    for (int i = 0; i < count; ++i) {
      TransferItem item;
      item.src = host_ref;
      item.src_offset = i * kLarge;
      item.dst = TransferRef::HostBytes(device[i], kLarge, mori::io::MemoryLocationType::GPU, 0);
      item.dst_offset = 0;
      if (!to_device) {
        std::swap(item.src, item.dst);
        std::swap(item.src_offset, item.dst_offset);
      }
      item.size = size;
      item.tag = i;
      items.push_back(std::move(item));
    }
    auto planned = engine.Plan(items);
    EXPECT_TRUE(planned.rejected_tags.empty());
    EXPECT_EQ(planned.plans.size(), static_cast<size_t>(count));
    return std::move(planned.plans);
  };

  uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, plans(/*to_device=*/true, kTensors, kLarge));
  const uint64_t batches = HsaBatchCopyCount() - before;
  std::vector<char> tensor(kLarge);
  for (int i = 0; i < kTensors; ++i) {
    ASSERT_EQ(hipMemcpy(tensor.data(), device[i], kLarge, hipMemcpyDeviceToHost), hipSuccess);
    ASSERT_EQ(std::memcmp(tensor.data(), original.data() + i * kLarge, kLarge), 0)
        << "tensor " << i;
  }
  if (batches != 0) {
    EXPECT_EQ(batches, 1u) << "to the device: one batch for all the tensors";
    std::memset(host.data(), 0, span);
    before = HsaBatchCopyCount();
    SubmitAll(engine, plans(/*to_device=*/false, kTensors, kLarge));
    EXPECT_EQ(HsaBatchCopyCount(), before + 1) << "from the device: one batch as well";
    EXPECT_EQ(std::memcmp(host.data(), original.data(), span), 0);

    before = HsaBatchCopyCount();
    SubmitAll(engine, plans(/*to_device=*/true, 1, kLarge));
    EXPECT_EQ(HsaBatchCopyCount(), before) << "one tensor alone is hipMemcpy's best case";
    SubmitAll(engine, plans(/*to_device=*/true, kTensors, kSmall));
    EXPECT_EQ(HsaBatchCopyCount(), before) << "64 KiB fragments are the kernel's";
  }
  for (void* t : device) (void)hipFree(t);
  if (batches == 0) GTEST_SKIP() << "host region not registered on this device";
}

// Plans of different pairs stay apart: host to GPU and GPU to host are two
// batches, each with its own data.
TEST(HbmCopyEngineHsa, PlansOfDifferentPairsAreSeparateBatches) {
  SKIP_UNLESS_READY()
  constexpr int kPerPlan = 300;
  const size_t span = kStride * kPerPlan;
  HostBuffer up(span), down(span);
  ASSERT_NE(up.data(), nullptr);
  ASSERT_NE(down.data(), nullptr);
  FillPattern(up.data(), span, 6);
  const std::vector<char> uploaded(up.data(), up.data() + span);
  std::vector<char> downloaded(span);
  FillPattern(downloaded.data(), span, 7);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(up.data(), span);
  engine.AddHostGatherRegion(down.data(), span);
  void *to_device = nullptr, *from_device = nullptr;
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  ASSERT_EQ(hipMalloc(&to_device, span), hipSuccess);
  ASSERT_EQ(hipMemset(to_device, 0, span), hipSuccess);
  ASSERT_EQ(hipMalloc(&from_device, span), hipSuccess);
  ASSERT_EQ(hipMemcpy(from_device, downloaded.data(), span, hipMemcpyHostToDevice), hipSuccess);

  const auto up_ref = TransferRef::HostBytes(up.data(), span);
  const auto down_ref = TransferRef::HostBytes(down.data(), span);
  const auto to_ref = TransferRef::HostBytes(to_device, span, mori::io::MemoryLocationType::GPU, 0);
  const auto from_ref =
      TransferRef::HostBytes(from_device, span, mori::io::MemoryLocationType::GPU, 0);
  std::vector<TransferItem> items;
  for (int i = 0; i < kPerPlan; ++i) {
    items.push_back(Item(up_ref, to_ref, i * kStride, i));
    items.push_back(Item(from_ref, down_ref, i * kStride, kPerPlan + i));
  }
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  ASSERT_EQ(planned.plans.size(), 2u);

  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  const uint64_t batches = HsaBatchCopyCount() - before;
  std::vector<char> on_device(span);
  if (batches != 0) {
    ASSERT_EQ(hipMemcpy(on_device.data(), to_device, span, hipMemcpyDeviceToHost), hipSuccess);
    ExpectFragments(on_device.data(), uploaded.data(), 0, "to the device", kPerPlan);
    ExpectFragments(down.data(), downloaded.data(), 0, "from the device", kPerPlan);
  }
  (void)hipFree(to_device);
  (void)hipFree(from_device);
  if (batches == 0) GTEST_SKIP() << "host regions not registered on this device";
  EXPECT_EQ(batches, 2u) << "host to GPU and GPU to host are two pairs of devices";
}

// A block spread over several GPUs: host to GPU 0..n-1 (up to four) in one
// Submit is one batch per GPU, and every GPU gets its own slice.
TEST(HbmCopyEngineHsa, PlansToSeveralGpusAreOneBatchEach) {
  SKIP_UNLESS_READY(2)
  int devices = 0;
  ASSERT_EQ(hipGetDeviceCount(&devices), hipSuccess);
  const int gpus = std::min(devices, 4);
  constexpr int kPerPlan = 300;
  const size_t span = kStride * kPerPlan;
  HostBuffer host(span * gpus);
  ASSERT_NE(host.data(), nullptr);
  FillPattern(host.data(), span * gpus, 9);
  const std::vector<char> original(host.data(), host.data() + span * gpus);

  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), span * gpus);
  const auto host_ref = TransferRef::HostBytes(host.data(), span * gpus);
  std::vector<void*> device(gpus, nullptr);
  std::vector<TransferItem> items;
  for (int g = 0; g < gpus; ++g) {
    ASSERT_EQ(hipSetDevice(g), hipSuccess);
    ASSERT_EQ(hipMalloc(&device[g], span), hipSuccess);
    ASSERT_EQ(hipMemset(device[g], 0, span), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);  // the copy waits for no stream
    const auto gpu_ref =
        TransferRef::HostBytes(device[g], span, mori::io::MemoryLocationType::GPU, g);
    for (int i = 0; i < kPerPlan; ++i) {
      TransferItem item = Item(host_ref, gpu_ref, i * kStride, g * kPerPlan + i);
      item.src_offset = g * span + i * kStride;  // GPU g gets slice g of the host buffer
      items.push_back(item);
    }
  }
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  ASSERT_EQ(planned.plans.size(), static_cast<size_t>(gpus));

  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  const uint64_t batches = HsaBatchCopyCount() - before;
  std::vector<char> on_device(span);
  for (int g = 0; g < gpus; ++g) {
    ASSERT_EQ(hipMemcpy(on_device.data(), device[g], span, hipMemcpyDeviceToHost), hipSuccess);
    ExpectFragments(on_device.data(), original.data() + g * span, 0,
                    ("GPU " + std::to_string(g)).c_str(), kPerPlan);
    (void)hipFree(device[g]);
  }
  if (batches == 0) GTEST_SKIP() << "host region not registered on these devices";
  EXPECT_EQ(batches, static_cast<uint64_t>(gpus)) << "one batch per destination GPU";
}

// The same between two GPUs: two plans, one batch.
TEST(HbmCopyEngineHsa, GpuToGpuPlansShareOneBatchCopy) {
  SKIP_UNLESS_READY(2)
  constexpr int kPlans = 2;
  constexpr int kPerPlan = 300;
  const size_t span = kStride * kPerPlan;
  std::vector<char> pattern(span);
  FillPattern(pattern.data(), span, 8);

  void *from[kPlans] = {}, *to[kPlans] = {};
  std::vector<TransferItem> items;
  for (int plan = 0; plan < kPlans; ++plan) {
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    ASSERT_EQ(hipMalloc(&from[plan], span), hipSuccess);
    ASSERT_EQ(hipMemcpy(from[plan], pattern.data(), span, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipSetDevice(1), hipSuccess);
    ASSERT_EQ(hipMalloc(&to[plan], span), hipSuccess);
    ASSERT_EQ(hipMemset(to[plan], 0, span), hipSuccess);
    const auto src_ref =
        TransferRef::HostBytes(from[plan], span, mori::io::MemoryLocationType::GPU, 0);
    const auto dst_ref =
        TransferRef::HostBytes(to[plan], span, mori::io::MemoryLocationType::GPU, 1);
    for (int i = 0; i < kPerPlan; ++i) {
      items.push_back(Item(src_ref, dst_ref, i * kStride, plan * kPerPlan + i));
    }
  }
  ASSERT_EQ(hipSetDevice(0), hipSuccess);

  HbmCopyEngine engine;
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  ASSERT_EQ(planned.plans.size(), static_cast<size_t>(kPlans));
  const uint64_t before = HsaBatchCopyCount();
  SubmitAll(engine, std::move(planned.plans));
  const uint64_t batches = HsaBatchCopyCount() - before;
  std::vector<char> landed(span);
  for (int plan = 0; plan < kPlans; ++plan) {
    if (batches != 0) {
      ASSERT_EQ(hipMemcpy(landed.data(), to[plan], span, hipMemcpyDeviceToHost), hipSuccess);
      ExpectFragments(landed.data(), pattern.data(), 0, "gpu to gpu", kPerPlan);
    }
    (void)hipFree(from[plan]);
    (void)hipFree(to[plan]);
  }
  if (batches == 0) GTEST_SKIP() << "no peer access between GPU 0 and GPU 1";
  EXPECT_EQ(batches, 1u) << "the plans of one pair of GPUs should go out as one batch";
}

}  // namespace
}  // namespace mori::umbp

int main(int argc, char** argv) {
  ::setenv("UMBP_HBM_COPY_HSA", "1", 1);
  ::setenv("HSA_SDMA_LINEAR_B2B", mori::umbp::HsaSdmaLinearB2bValue(), 1);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
