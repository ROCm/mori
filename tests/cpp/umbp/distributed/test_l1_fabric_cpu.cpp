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
// The FABRIC memory backend on CPU. HIP's virtual memory calls are replaced at
// link time by shared host memory, so that two imports of one allocation are
// two views of the same bytes and a view that is gone faults; the copy kernel
// and the SDMA engines by memcpy. Mapping, checks, locking and the order of the
// two copy paths are production code.
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "mori/utils/hip_compat.hpp"
#include "src/io/fabric/hsa_agents.hpp"
#include "src/io/fabric/sdma_copy.hpp"
#include "src/io/fabric/vpod_topology.hpp"
#include "umbp/l1/l1_fabric.h"

namespace {
namespace fabric = mori::io::fabric;
using fabric::SdmaCopy;

// An exportable allocation: the token's first byte names it.
struct Allocation {
  int file = -1;
  size_t bytes = 0;
};
std::map<unsigned char, Allocation> allocations;
std::atomic<int> mapped{0}, launches{0}, submits{0};
thread_local int current_device = 0;
SdmaCopy::State sdma_result = SdmaCopy::State::kDone;
std::function<void()> on_wait;    // while an SDMA copy is under way
std::function<void()> on_usable;  // once, between the planning of a copy and its start
int kernels[3];                   // what the three module functions are told by

hipError_t Remap(void* at, size_t bytes, int protection, int flags, int file) {
  return mmap(at, bytes, protection, flags | MAP_FIXED, file, 0) == MAP_FAILED ? hipErrorUnknown
                                                                               : hipSuccess;
}
template <int K>
void RunKernel(const void* params) {
  const auto& args = *static_cast<const fabric::FabricCopyArgs<K>*>(params);
  for (uint32_t i = 0; i < args.numSegs; ++i)
    std::memcpy(reinterpret_cast<void*>(args.dst[i]), reinterpret_cast<void*>(args.src[i]),
                args.size[i]);
}
}  // namespace

extern "C" {
hipError_t __wrap_hipGetDevice(int* device) {
  *device = current_device;
  return hipSuccess;
}
hipError_t __wrap_hipSetDevice(int device) {
  current_device = device;
  return hipSuccess;
}
hipError_t __wrap_hipMemImportFromShareableHandle(hipMemGenericAllocationHandle_t* handle,
                                                  void* token, hipMemAllocationHandleType) {
  const auto found = allocations.find(*static_cast<unsigned char*>(token));
  if (found == allocations.end()) return hipErrorInvalidValue;
  *handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(&found->second);
  return hipSuccess;
}
hipError_t __wrap_hipMemAddressReserve(void** at, size_t bytes, size_t, void*, unsigned long long) {
  *at = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  return *at == MAP_FAILED ? hipErrorOutOfMemory : hipSuccess;
}
hipError_t __wrap_hipMemAddressFree(void* at, size_t bytes) {
  return munmap(at, bytes) == 0 ? hipSuccess : hipErrorUnknown;
}
hipError_t __wrap_hipMemMap(void* at, size_t bytes, size_t, hipMemGenericAllocationHandle_t handle,
                            unsigned long long) {
  ++mapped;
  return Remap(at, bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
               reinterpret_cast<Allocation*>(handle)->file);
}
hipError_t __wrap_hipMemUnmap(void* at, size_t bytes) {
  --mapped;
  return Remap(at, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1);
}
hipError_t __wrap_hipMemSetAccess(void*, size_t, const hipMemAccessDesc*, size_t) {
  return hipSuccess;
}
hipError_t __wrap_hipMemRelease(hipMemGenericAllocationHandle_t) { return hipSuccess; }
hipError_t __wrap_hipModuleLoad(hipModule_t* module, const char*) {
  *module = reinterpret_cast<hipModule_t>(kernels);
  return hipSuccess;
}
hipError_t __wrap_hipModuleUnload(hipModule_t) { return hipSuccess; }
hipError_t __wrap_hipModuleGetFunction(hipFunction_t* function, hipModule_t, const char* name) {
  const std::string kernel(name);
  *function = reinterpret_cast<hipFunction_t>(kernels + (kernel == "fabricCopyKernelSingle"  ? 0
                                                         : kernel == "fabricCopyKernelSmall" ? 1
                                                                                             : 2));
  return hipSuccess;
}
hipError_t __wrap_hipStreamCreateWithFlags(hipStream_t* stream, unsigned int) {
  *stream = reinterpret_cast<hipStream_t>(1);
  return hipSuccess;
}
hipError_t __wrap_hipStreamDestroy(hipStream_t) { return hipSuccess; }
hipError_t __wrap_hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t __wrap_hipModuleLaunchKernel(hipFunction_t function, unsigned int, unsigned int,
                                        unsigned int, unsigned int, unsigned int, unsigned int,
                                        unsigned int, hipStream_t, void** params, void**) {
  ++launches;
  switch (reinterpret_cast<int*>(function) - kernels) {
    case 0:
      RunKernel<fabric::kSingleK>(params[0]);
      break;
    case 1:
      RunKernel<fabric::kSmallK>(params[0]);
      break;
    default:
      RunKernel<fabric::kLargeK>(params[0]);
  }
  return hipSuccess;
}
// Whatever ROCr this runs on: the engines are replaced below.
bool __wrap__ZN4mori2io6fabric16RocrHasBatchCopyEv() { return true; }
}

namespace mori::io::fabric {
bool DeviceSupportsFabric(int) { return true; }
VpodKey ReadVpodKey(int) { return {true, "test", 2, 4, {}}; }
bool VpodKeySame(const VpodKey& a, const VpodKey& b) {
  return a.valid && b.valid && a.vpodId == b.vpodId && a.ppodId == b.ppodId;
}

struct SdmaCopy::Impl {
  std::vector<CopySegment> segments;
  std::string error;
};
SdmaCopy::SdmaCopy(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SdmaCopy::~SdmaCopy() = default;
std::unique_ptr<SdmaCopy> SdmaCopy::Submit(int, const std::vector<CopySegment>& segments,
                                           std::string*, Stalled) {
  ++submits;
  auto impl = std::make_unique<Impl>();
  impl->segments = segments;
  return std::unique_ptr<SdmaCopy>(new SdmaCopy(std::move(impl)));
}
SdmaCopy::State SdmaCopy::Poll() { return Wait(); }
SdmaCopy::State SdmaCopy::Wait() {
  if (on_wait) on_wait();
  if (sdma_result != State::kDone) {
    impl_->error = "injected";
    return sdma_result;
  }
  for (const auto& s : impl_->segments)
    std::memcpy(reinterpret_cast<void*>(s.dst), reinterpret_cast<void*>(s.src), s.size);
  return State::kDone;
}
const std::string& SdmaCopy::error() const { return impl_->error; }
bool SdmaCopyUsable() {
  if (auto hook = std::exchange(on_usable, nullptr)) hook();
  return true;
}
std::string SdmaModeAdviceFor(int) { return {}; }
}  // namespace mori::io::fabric

namespace mori::umbp::l1 {
namespace {
using namespace std::chrono_literals;
constexpr uint64_t kAllocation = 1 << 20;

// L1FBR001: `bytes` from `offset` on of the allocation `name`.
std::string Handle(unsigned char name, uint64_t offset = 0, uint64_t bytes = kAllocation) {
  std::string out = "L1FBR001";
  out.append(64, static_cast<char>(name));
  for (uint64_t field : {kAllocation, offset, bytes, uint64_t{2}, uint64_t{4}})
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>(field >> (8 * i)));
  return out + "test";
}

class L1FabricCpuTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    unsetenv("HSA_ENABLE_SDMA");
    setenv("UMBP_L1_FABRIC_COPY_SDMA", GetParam() ? "1" : "0", 1);
    sdma_result = fabric::SdmaCopy::State::kDone;
    on_wait = on_usable = nullptr;
    launches = submits = 0;
    for (unsigned char name : {1, 2, 3}) {
      Allocation& allocation = allocations[name];
      allocation.bytes = kAllocation;
      allocation.file = memfd_create("l1-fabric", 0);
      ASSERT_GE(allocation.file, 0);
      ASSERT_EQ(ftruncate(allocation.file, kAllocation), 0);
    }
    api = MakeFabricMemoryApi("kernel");
  }
  void TearDown() override {
    api.reset();
    EXPECT_EQ(mapped, 0);
    for (auto& [name, allocation] : allocations) close(allocation.file);
    allocations.clear();
  }
  struct Mapped {
    char* base = nullptr;
    void* token = nullptr;
  };
  Mapped Import(int device, const std::string& handle, uint64_t offset = 0) {
    Mapped out;
    void* base = nullptr;
    std::string error;
    EXPECT_TRUE(api->Import(device, handle, offset, &base, &out.token, &error)) << error;
    out.base = static_cast<char*>(base);
    return out;
  }
  std::shared_ptr<MemoryApi> api;
};
INSTANTIATE_TEST_SUITE_P(Paths, L1FabricCpuTest, ::testing::Bool(),
                         [](const auto& info) { return info.param ? "Engines" : "Kernel"; });

TEST_P(L1FabricCpuTest, CopiesScatteredFragmentsInAnyOrder) {
  // A view that starts inside its allocation, attached at an offset into it.
  const Mapped dst = Import(0, Handle(1, 4096, kAllocation - 4096), 512);
  const Mapped src = Import(1, Handle(2, 8192, kAllocation - 8192), 256);
  constexpr uint64_t kPlaces = 700, kStep = 1024, kBytes = 777;
  std::mt19937 random(7);
  for (uint64_t i = 0; i < kPlaces * kStep; ++i) src.base[i] = static_cast<char>(random());
  for (bool ordered : {true, false}) {
    std::memset(dst.base, 0, kPlaces * kStep);
    std::vector<uint64_t> to(kPlaces), from(kPlaces);
    std::iota(to.begin(), to.end(), 0);
    std::iota(from.begin(), from.end(), 0);
    std::shuffle(from.begin(), from.end(), random);
    if (!ordered) std::shuffle(to.begin(), to.end(), random);
    std::vector<MemoryApi::Fragment> fragments;
    std::string expected(kPlaces * kStep, '\0');
    for (uint64_t i = 0; i < kPlaces; ++i) {
      fragments.push_back({dst.base + to[i] * kStep, src.base + from[i] * kStep, kBytes, 1});
      std::memcpy(expected.data() + to[i] * kStep, src.base + from[i] * kStep, kBytes);
      if (i % 100 == 0) fragments.push_back({dst.base, src.base, 0, 1});  // nothing to copy
    }
    const auto outcome = api->CopyBatchTracked(0, fragments);
    ASSERT_TRUE(outcome.ok) << outcome.error;
    EXPECT_TRUE(outcome.drained);
    EXPECT_EQ(std::memcmp(dst.base, expected.data(), expected.size()), 0);
  }
  EXPECT_EQ(submits, GetParam() ? 2 : 0);
  EXPECT_EQ(launches != 0, !GetParam());
  api->Unimport(0, dst.token);
  api->Unimport(1, src.token);
}

// ROCr would take the batch and run every fragment as a kernel of its own.
TEST_P(L1FabricCpuTest, KeepsTheKernelWhenRocrDoesWithoutTheEngines) {
  setenv("HSA_ENABLE_SDMA", "0", 1);
  api = MakeFabricMemoryApi("kernel");
  unsetenv("HSA_ENABLE_SDMA");
  const Mapped dst = Import(0, Handle(1)), src = Import(1, Handle(2));
  std::memset(src.base, 5, 128);
  const auto outcome =
      api->CopyBatchTracked(0, {{dst.base, src.base, 64, 1}, {dst.base + 256, src.base, 64, 1}});
  ASSERT_TRUE(outcome.ok) << outcome.error;
  EXPECT_EQ(std::memcmp(dst.base, src.base, 64), 0);
  EXPECT_EQ(std::memcmp(dst.base + 256, src.base, 64), 0);
  EXPECT_EQ(submits, 0);
  EXPECT_NE(launches, 0);
  api->Unimport(0, dst.token);
  api->Unimport(1, src.token);
}

TEST_P(L1FabricCpuTest, RefusesWhatMeetsAndWhatIsNotItsMemory) {
  const Mapped dst = Import(0, Handle(1)), src = Import(1, Handle(2));
  const Mapped again = Import(0, Handle(1, 65536, 65536));  // a second view of `dst`
  const Mapped other = Import(1, Handle(1));                // and a third, another GPU's
  std::memset(src.base, 5, kAllocation);
  const auto copy = [&](std::vector<MemoryApi::Fragment> fragments) {
    const auto outcome = api->CopyBatchTracked(0, fragments);
    EXPECT_TRUE(outcome.drained);
    return outcome.ok ? std::string("ok") : outcome.error;
  };
  EXPECT_EQ(copy({{dst.base, src.base, 64, 1}, {dst.base + 64, src.base, 64, 1}}), "ok");
  EXPECT_NE(copy({{dst.base + 64, src.base, 64, 1}, {dst.base, src.base, 65, 1}}).find("overlap"),
            std::string::npos);
  EXPECT_NE(copy({{dst.base, src.base, 64, 1}, {dst.base, src.base, 64, 1}}).find("overlap"),
            std::string::npos);
  // One allocation under two addresses.
  EXPECT_NE(copy({{dst.base + 65536 + 100, src.base, 64, 1}, {again.base + 163, src.base, 8, 1}})
                .find("alias"),
            std::string::npos);
  EXPECT_EQ(copy({{dst.base + 65536 + 100, src.base, 64, 1}, {again.base + 164, src.base, 8, 1}}),
            "ok");
  EXPECT_NE(copy({{dst.base + 200, dst.base + 263, 64, 0}}).find("source and destination"),
            std::string::npos);
  EXPECT_EQ(copy({{dst.base + 200, dst.base + 264, 64, 0}}), "ok");
  EXPECT_NE(
      copy({{dst.base + 65536, other.base + 65536 + 63, 64, 1}}).find("source and destination"),
      std::string::npos);
  EXPECT_EQ(copy({{dst.base + 65536, other.base + 65536 + 64, 64, 1}}), "ok");
  EXPECT_NE(
      copy({{dst.base + 65536 + 200, again.base + 263, 64, 0}}).find("source and destination"),
      std::string::npos);
  EXPECT_EQ(copy({{dst.base + 65536 + 200, again.base + 264, 64, 0}}), "ok");
  // Past the end of a view, somewhere else, and another GPU's memory.
  EXPECT_NE(copy({{again.base + 65535, src.base, 2, 1}}).find("outside"), std::string::npos);
  EXPECT_NE(copy({{dst.base, src.base + kAllocation - 1, 2, 1}}).find("outside"),
            std::string::npos);
  char elsewhere[8] = {};
  EXPECT_NE(copy({{dst.base, elsewhere, 8, 1}}).find("outside"), std::string::npos);
  EXPECT_NE(copy({{other.base, src.base, 8, 1}}).find("outside"), std::string::npos);
  for (const Mapped& view : {dst, src, again, other}) api->Unimport(0, view.token);
}

// Two loads: to two GPUs, or both to one. Neither waits for the other to end,
// and mappings come and go meanwhile.
TEST_P(L1FabricCpuTest, CopiesOnTheEnginesRunSideBySide) {
  if (!GetParam()) GTEST_SKIP() << "the kernel has one stream per GPU";
  const Mapped src = Import(2, Handle(1));
  std::memset(src.base, 9, kAllocation);
  for (int second : {0, 1}) {
    const Mapped a = Import(0, Handle(2)), b = Import(second, Handle(3));
    std::memset(a.base, 0, 128);
    std::memset(b.base, 0, 128);
    std::mutex mutex;
    std::condition_variable arrived;
    int under_way = 0;
    on_wait = [&] {
      std::unique_lock<std::mutex> lock(mutex);
      ++under_way;
      arrived.notify_all();
      EXPECT_TRUE(arrived.wait_for(lock, 10s, [&] { return under_way >= 3; }));
    };
    const auto copy = [&](int device, char* to) {
      return api->CopyBatchTracked(device, {{to, src.base, 128, 2}}).ok;
    };
    auto first = std::async(std::launch::async, copy, 0, a.base);
    auto other = std::async(std::launch::async, copy, second, b.base);
    {
      std::unique_lock<std::mutex> lock(mutex);
      EXPECT_TRUE(arrived.wait_for(lock, 10s, [&] { return under_way == 2; }));
    }
    const Mapped passing = Import(3, Handle(1));
    api->Unimport(3, passing.token);
    {
      std::lock_guard<std::mutex> lock(mutex);
      ++under_way;
    }
    arrived.notify_all();
    EXPECT_TRUE(first.get());
    EXPECT_TRUE(other.get());
    EXPECT_EQ(a.base[127], 9);
    EXPECT_EQ(b.base[127], 9);
    on_wait = nullptr;
    api->Unimport(0, a.token);
    api->Unimport(second, b.token);
  }
  api->Unimport(2, src.token);
}

TEST_P(L1FabricCpuTest, WhatTheEnginesDoNotFinishTheKernelDoesAgain) {
  if (!GetParam()) GTEST_SKIP();
  sdma_result = fabric::SdmaCopy::State::kFailed;
  const Mapped dst = Import(0, Handle(1)), src = Import(1, Handle(2));
  std::memset(src.base, 3, 64);
  const auto outcome = api->CopyBatchTracked(0, {{dst.base, src.base, 64, 1}});
  EXPECT_TRUE(outcome.ok) << outcome.error;
  EXPECT_EQ(submits, 1);
  EXPECT_EQ(launches, 1);
  EXPECT_EQ(dst.base[63], 3);
  api->Unimport(0, dst.token);
  api->Unimport(1, src.token);
}

TEST_P(L1FabricCpuTest, AfterAnUnknownCompletionNothingIsCopiedOrUnmapped) {
  if (!GetParam()) GTEST_SKIP();
  // What was mapped stays: in a process of its own.
  EXPECT_EXIT(([&] {
                const Mapped dst = Import(0, Handle(1)), src = Import(1, Handle(2));
                sdma_result = fabric::SdmaCopy::State::kUnknown;
                const auto lost = api->CopyBatchTracked(0, {{dst.base, src.base, 64, 1}});
                sdma_result = fabric::SdmaCopy::State::kDone;
                const auto next = api->CopyBatchTracked(0, {{dst.base + 64, src.base, 64, 1}});
                bool kept = false;
                try {
                  api->Unimport(1, src.token);
                } catch (const std::runtime_error&) {
                  kept = true;
                }
                std::string error;
                const bool settled = api->Synchronize(0, &error);
                const int views = mapped;  // `src` twice: on its GPU, and where it was read
                api.reset();
                _exit(!lost.ok && !lost.drained && !next.ok && !next.drained && kept && !settled &&
                              views == 3 && mapped == views && launches == 0
                          ? 0
                          : 1);
              }()),
              ::testing::ExitedWithCode(0), "");
}

TEST_P(L1FabricCpuTest, ACopyThatAnUnknownCompletionOvertakesDoesNotStart) {
  if (!GetParam()) GTEST_SKIP();
  EXPECT_EXIT(([&] {
                const Mapped dst = Import(0, Handle(1)), src = Import(1, Handle(2));
                const auto copy = [&](uint64_t at) {
                  return api->CopyBatchTracked(0, {{dst.base + at, src.base, 64, 1}});
                };
                on_usable = [&] {
                  sdma_result = fabric::SdmaCopy::State::kUnknown;
                  copy(64);
                  sdma_result = fabric::SdmaCopy::State::kDone;
                };
                const auto late = copy(0);
                _exit(!late.ok && !late.drained && submits == 1 ? 0 : 1);
              }()),
              ::testing::ExitedWithCode(0), "");
}
}  // namespace
}  // namespace mori::umbp::l1
