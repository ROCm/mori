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
#include <sys/mman.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <thread>
#include <vector>

#include "umbp/common/aligned_buffer.h"
#include "umbp/common/device_gather.h"
#include "umbp/common/host_registration.h"
#include "umbp/distributed/transfer/plan_builder.h"
#include "umbp/distributed/transfer/restore_scheduler.h"
#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {
namespace {

// Rejection tests never dereference these endpoint addresses or initialize HIP.
TransferPlan HostToDevicePlan(int destination = 0) {
  TransferPlan plan;
  plan.src = TransferRef::HostBytes(reinterpret_cast<void*>(0x1000), 8);
  plan.dst = TransferRef::HostBytes(reinterpret_cast<void*>(0x2000), 8,
                                    mori::io::MemoryLocationType::GPU, destination);
  plan.src_offsets = {0};
  plan.dst_offsets = {0};
  plan.sizes = {8};
  return plan;
}

// Adds one range to a plan the way HbmCopyEngine's plan builder does: cut where
// the host side crosses a registration piece. The scheduler depends on it, as
// no device alias covers two pieces, and the heap puts a buffer across such a
// boundary now and then.
void AppendRange(TransferPlan* plan, size_t src_offset, size_t dst_offset, size_t bytes) {
  AppendWithinHostPieces(plan, TransferItem{plan->src, src_offset, plan->dst, dst_offset, bytes, 0},
                         HostRegistrationChunkBytes());
}

void* UnexpectedMapping(const void*, size_t, int) {
  ADD_FAILURE() << "Rejected transfers must not map host memory or submit GPU work";
  return nullptr;
}

TEST(RestoreScheduler, RejectsEmptyOrDisabledTransfers) {
  EXPECT_FALSE(TryStripedRestore({}, UnexpectedMapping, 4));
  EXPECT_FALSE(TryStripedRestore({HostToDevicePlan()}, UnexpectedMapping, 0));
}

TEST(RestoreScheduler, RejectsDirectionsOtherThanHostToDevice) {
  auto plan = HostToDevicePlan();
  plan.dst.loc = mori::io::MemoryLocationType::CPU;
  EXPECT_FALSE(TryStripedRestore({plan}, UnexpectedMapping, 4));
  plan.src.loc = mori::io::MemoryLocationType::GPU;
  EXPECT_FALSE(TryStripedRestore({plan}, UnexpectedMapping, 4));
  plan.dst.loc = mori::io::MemoryLocationType::GPU;
  EXPECT_FALSE(TryStripedRestore({plan}, UnexpectedMapping, 4));
}

TEST(RestoreScheduler, RejectsBatchesWithMultipleDestinations) {
  EXPECT_FALSE(TryStripedRestore({HostToDevicePlan(0), HostToDevicePlan(1)}, UnexpectedMapping, 4));
}

TEST(RestoreScheduler, RejectsIncompleteRangeDescriptors) {
  auto plan = HostToDevicePlan();
  plan.src_offsets.clear();
  EXPECT_FALSE(TryStripedRestore({plan}, UnexpectedMapping, 4));
  plan = HostToDevicePlan();
  plan.dst_offsets.clear();
  EXPECT_FALSE(TryStripedRestore({plan}, UnexpectedMapping, 4));
}

TEST(RestoreScheduler, RejectsBatchesWithNoBytes) {
  auto plan = HostToDevicePlan();
  plan.sizes = {0};
  EXPECT_FALSE(TryStripedRestore({plan}, UnexpectedMapping, 4));
}

// Runs only with no GPU visible, which is what keeps the scheduler from
// starting; the umbp_restore_scheduler_no_gpu CTest entry hides them. Nothing
// is submitted, so the endpoint addresses are never dereferenced.
TEST(RestoreScheduler, DeclinesWhenSchedulerCannotStart) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) == hipSuccess && devices > 0)
    GTEST_SKIP() << "needs no visible GPU";
  (void)hipGetLastError();
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";

  bool restored = true;
  EXPECT_NO_THROW(restored = TryStripedRestore({HostToDevicePlan()}, UnexpectedMapping, 4));
  EXPECT_FALSE(restored);
  restored = true;
  EXPECT_NO_THROW(restored = TryStripedRestore({HostToDevicePlan()}, UnexpectedMapping, 4));
  EXPECT_FALSE(restored);
}

TEST(RestoreScheduler, RestoresHostDataIntoDestinationGpu) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);

  constexpr size_t kBytes = 1 << 20;
  constexpr size_t kHalf = kBytes / 2;
  AlignedBuffer source(kBytes);
  for (size_t i = 0; i < kBytes; ++i)
    source.data()[i] = static_cast<char>((i * 37 + i / 4096) % 251);
  HostTierRegistration registration(source.data(), source.size());
  if (!registration.GatherableOn(0)) GTEST_SKIP() << "host region not gatherable";

  void* ptr = nullptr;
  ASSERT_EQ(hipMalloc(&ptr, kBytes), hipSuccess);
  std::unique_ptr<void, decltype(&hipFree)> destination(ptr, hipFree);
  ASSERT_EQ(hipMemset(destination.get(), 0, kBytes), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  TransferPlan plan;
  plan.src = TransferRef::HostBytes(source.data(), source.size());
  plan.dst =
      TransferRef::HostBytes(destination.get(), kBytes, mori::io::MemoryLocationType::GPU, 0);
  // Swap the two halves to check that source and destination offsets are honored.
  AppendRange(&plan, 0, kHalf, kHalf);
  AppendRange(&plan, kHalf, 0, kHalf);
  auto map_host = [&](const void* host, size_t bytes, int device) {
    return registration.DeviceAddress(host, bytes, device);
  };
  // Call the striped path directly: there is no copy-engine fallback in this test.
  ASSERT_TRUE(TryStripedRestore({plan}, map_host, 64 << 10));

  std::vector<char> copied(kBytes);
  ASSERT_EQ(hipMemcpy(copied.data(), destination.get(), kBytes, hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(std::memcmp(copied.data(), source.data() + kHalf, kHalf), 0);
  EXPECT_EQ(std::memcmp(copied.data() + kHalf, source.data(), kHalf), 0);
}

// The source crosses a host registration piece inside a chunk. The heap puts a
// buffer there only by chance, so this one is placed.
TEST(RestoreScheduler, RestoresSourceAcrossRegistrationPieces) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);

  constexpr size_t kBytes = 1 << 20;
  constexpr size_t kChunk = 64 << 10;
  const size_t piece = HostRegistrationChunkBytes();
  if (piece > (size_t{1} << 30)) GTEST_SKIP() << "registration pieces too large to cross";

  // Address space only: two pieces' worth always holds a boundary with room on
  // both sides.
  struct Reservation {
    void* base;
    size_t bytes;
    ~Reservation() {
      if (base != MAP_FAILED) munmap(base, bytes);
    }
  } reservation{
      mmap(nullptr, 2 * piece, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0),
      2 * piece};
  ASSERT_NE(reservation.base, MAP_FAILED);
  uintptr_t boundary = (reinterpret_cast<uintptr_t>(reservation.base) / piece + 1) * piece;
  if (boundary - reinterpret_cast<uintptr_t>(reservation.base) < kBytes) boundary += piece;
  // One page past a chunk edge, so a chunk has bytes on both sides.
  constexpr size_t kBeforeBoundary = kBytes / 2 + 4096;
  char* source = reinterpret_cast<char*>(boundary - kBeforeBoundary);
  ASSERT_EQ(mprotect(source, kBytes, PROT_READ | PROT_WRITE), 0);
  for (size_t i = 0; i < kBytes; ++i) source[i] = static_cast<char>((i * 37 + i / 4096) % 251);
  HostTierRegistration registration(source, kBytes);
  if (!registration.GatherableOn(0)) GTEST_SKIP() << "host region not gatherable";

  void* ptr = nullptr;
  ASSERT_EQ(hipMalloc(&ptr, kBytes), hipSuccess);
  std::unique_ptr<void, decltype(&hipFree)> destination(ptr, hipFree);
  ASSERT_EQ(hipMemset(ptr, 0, kBytes), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  TransferPlan plan;
  plan.src = TransferRef::HostBytes(source, kBytes);
  plan.dst = TransferRef::HostBytes(ptr, kBytes, mori::io::MemoryLocationType::GPU, 0);
  AppendRange(&plan, 0, 0, kBytes);
  ASSERT_EQ(plan.sizes, (std::vector<size_t>{kBeforeBoundary, kBytes - kBeforeBoundary}));
  auto map_host = [&](const void* host, size_t bytes, int device) {
    return registration.DeviceAddress(host, bytes, device);
  };
  ASSERT_TRUE(TryStripedRestore({plan}, map_host, kChunk));

  std::vector<char> copied(kBytes);
  ASSERT_EQ(hipMemcpy(copied.data(), ptr, kBytes, hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(std::memcmp(copied.data(), source, kBytes), 0);
}

TEST(RestoreScheduler, PagedRestorePreservesShuffledPagesAndGaps) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  constexpr size_t kPage = 128 << 10, kBytes = 4 * kPage;
  AlignedBuffer host(kBytes);
  for (size_t i = 0; i < kBytes; ++i)
    host.data()[i] = static_cast<char>((i * 37 + i / kPage) % 251);
  HostTierRegistration registration(host.data(), host.size());
  if (!registration.GatherableOn(0)) GTEST_SKIP() << "host region not gatherable";
  void* ptr = nullptr;
  ASSERT_EQ(hipMalloc(&ptr, kBytes), hipSuccess);
  std::unique_ptr<void, decltype(&hipFree)> destination(ptr, hipFree);
  ASSERT_EQ(hipMemset(ptr, 0x5a, kBytes), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
  auto* dst = static_cast<char*>(ptr);
  const std::vector<const void*> pages{host.data() + 2 * kPage, host.data(),
                                       host.data() + 3 * kPage, host.data() + kPage};
  const std::vector<DeviceGatherRange> ranges{{dst + 7, 0, kPage - 17, kPage + 17},
                                              {dst + 2 * kPage + 65, 1, kPage - 13, 77},
                                              {dst, 0, 0, 0}};
  std::set<int> helpers;
  auto map_host = [&](const void* host_ptr, size_t bytes, int device) {
    helpers.insert(device);
    return registration.DeviceAddress(host_ptr, bytes, device);
  };
  const auto before = DeviceGatherLaunchCount();
  // Deliberately split inside pages and logical ranges; no fallback is available here.
  ASSERT_TRUE(TryStripedRestore({0, 2}, kPage, pages, ranges, 0, map_host, 1000));
  EXPECT_GT(DeviceGatherLaunchCount(), before + 1);
  if (devices > 1) EXPECT_GT(helpers.size(), 1u);
  std::vector<char> expected(kBytes, 0x5a), actual(kBytes);
  std::memcpy(expected.data() + 7, host.data() + 3 * kPage - 17, 17);
  std::memcpy(expected.data() + 24, host.data(), kPage);
  std::memcpy(expected.data() + 2 * kPage + 65, host.data() + 4 * kPage - 13, 13);
  std::memcpy(expected.data() + 2 * kPage + 78, host.data() + kPage, 64);
  ASSERT_EQ(hipMemcpy(actual.data(), ptr, kBytes, hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(actual, expected);
  EXPECT_FALSE(TryStripedRestore(
      {0, 2}, kPage, pages, ranges, 0, [](const void*, size_t, int) -> void* { return nullptr; },
      1000));
}

TEST(RestoreScheduler, PagedChunkMapsEachTouchedPageOnce) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  constexpr size_t kPage = 64 << 10;
  AlignedBuffer host(4 * kPage);
  for (size_t i = 0; i < host.size(); ++i) host.data()[i] = static_cast<char>(i % 251);
  HostTierRegistration registration(host.data(), host.size());
  if (!registration.GatherableOn(0)) GTEST_SKIP() << "host region not gatherable";
  void* ptr = nullptr;
  ASSERT_EQ(hipMalloc(&ptr, 512), hipSuccess);
  std::unique_ptr<void, decltype(&hipFree)> destination(ptr, hipFree);
  auto* dst = static_cast<char*>(ptr);
  const std::vector<const void*> pages{host.data(), host.data() + kPage, nullptr,
                                       host.data() + 3 * kPage};
  // Revisit page zero out of order, cross into page one and skip the unmapped gap.
  std::vector<DeviceGatherRange> ranges{{dst + 496, 0, 3 * kPage, 16},
                                        {dst + 480, 0, kPage - 8, 16}};
  for (size_t i = 0; i < 60; ++i) ranges.push_back({dst + i * 8, 0, i * 8, 8});
  size_t mappings = 0;
  auto map_host = [&](const void* p, size_t bytes, int device) -> void* {
    ++mappings;
    return p ? registration.DeviceAddress(p, bytes, device) : nullptr;
  };
  ASSERT_TRUE(TryStripedRestore({0}, kPage, pages, ranges, 0, map_host, 64 << 10));
  EXPECT_EQ(mappings, 3u);
  std::vector<char> actual(512);
  ASSERT_EQ(hipMemcpy(actual.data(), ptr, actual.size(), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(std::memcmp(actual.data(), host.data(), 480), 0);
  EXPECT_EQ(std::memcmp(actual.data() + 480, host.data() + kPage - 8, 16), 0);
  EXPECT_EQ(std::memcmp(actual.data() + 496, host.data() + 3 * kPage, 16), 0);
}

TEST(RestoreScheduler, PagedRestoreWritesAllDestinations) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 4) GTEST_SKIP() << "needs four GPUs";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  constexpr size_t kPage = 128 << 10, kBytes = 4 * kPage, kDestinationOffset = 16;
  constexpr size_t kChunkBytes = kPage / 4 + kDestinationOffset;
  AlignedBuffer host(kBytes);
  for (size_t i = 0; i < kBytes; ++i)
    host.data()[i] = static_cast<char>((i * 37 + i / kPage) % 251);
  HostTierRegistration registration(host.data(), host.size());
  std::unique_ptr<void, decltype(&hipFree)> destinations[] = {
      {nullptr, hipFree}, {nullptr, hipFree}, {nullptr, hipFree}, {nullptr, hipFree}};
  for (int device = 0; device < 4; ++device) {
    ASSERT_EQ(hipSetDevice(device), hipSuccess);
    void* ptr = nullptr;
    ASSERT_EQ(hipMalloc(&ptr, kBytes), hipSuccess);
    destinations[device].reset(ptr);
  }
  const std::vector<const void*> pages{host.data(), host.data() + kPage, host.data() + 2 * kPage,
                                       host.data() + 3 * kPage};
  auto map_host = [&](const void* ptr, size_t bytes, int device) {
    return registration.DeviceAddress(ptr, bytes, device);
  };
  for (bool unaligned_peer : {false, true}) {
    SCOPED_TRACE(unaligned_peer ? "only last destination unaligned" : "all destinations aligned");
    std::vector<void*> pointers, next_pointers;
    for (int device = 0; device < 4; ++device) {
      ASSERT_EQ(hipSetDevice(device), hipSuccess);
      ASSERT_EQ(hipMemset(destinations[device].get(), 0x5a, kBytes), hipSuccess);
      ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
      const size_t offset = kDestinationOffset + (device == 3 && unaligned_peer ? 1 : 0);
      pointers.push_back(static_cast<char*>(destinations[device].get()) + offset);
      next_pointers.push_back(static_cast<char*>(destinations[device].get()) + offset + kPage);
    }
    const std::vector<DeviceGatherRange> ranges{
        {pointers[0], 0, kPage / 2, kPage, pointers.data(), pointers.size()},
        {next_pointers[0], 1, kPage / 2, kPage, next_pointers.data(), next_pointers.size()}};
    // A non-divisor chunk size crosses both pages and the boundary between objects.
    const auto before = DeviceGatherLaunchCount();
    ASSERT_TRUE(TryStripedRestore({0, 2}, kPage, pages, ranges, 0, map_host, kChunkBytes));
    EXPECT_GT(DeviceGatherLaunchCount() - before, ranges.size());
    for (int device = 0; device < 4; ++device) {
      std::vector<char> actual(kBytes), expected(kBytes, 0x5a);
      const size_t offset = kDestinationOffset + (device == 3 && unaligned_peer ? 1 : 0);
      std::memcpy(expected.data() + offset, host.data() + kPage / 2, kPage);
      std::memcpy(expected.data() + offset + kPage, host.data() + 2 * kPage + kPage / 2, kPage);
      ASSERT_EQ(hipMemcpy(actual.data(), destinations[device].get(), kBytes, hipMemcpyDeviceToHost),
                hipSuccess);
      EXPECT_EQ(actual, expected) << "destination " << device;
    }
  }
}

TEST(RestoreScheduler, ConcurrentRestoresReachTheirOwnDestinations) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 2) GTEST_SKIP() << "needs two GPUs";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";

  constexpr size_t kBytes = 8 << 20;
  AlignedBuffer sources[] = {AlignedBuffer(kBytes), AlignedBuffer(kBytes)};
  for (int destination = 0; destination < 2; ++destination)
    for (size_t i = 0; i < kBytes; ++i)
      sources[destination].data()[i] = static_cast<char>((i + destination) % 251);
  HostTierRegistration registrations[] = {{sources[0].data(), kBytes}, {sources[1].data(), kBytes}};
  if (!registrations[0].GatherableOn(0) || !registrations[1].GatherableOn(1))
    GTEST_SKIP() << "host regions not gatherable";

  std::unique_ptr<void, decltype(&hipFree)> destinations[] = {{nullptr, hipFree},
                                                              {nullptr, hipFree}};
  TransferPlan plans[2];
  // Finish setup before starting either thread, so setup failures cannot strand a caller.
  for (int destination = 0; destination < 2; ++destination) {
    ASSERT_EQ(hipSetDevice(destination), hipSuccess);
    void* ptr = nullptr;
    ASSERT_EQ(hipMalloc(&ptr, kBytes), hipSuccess);
    destinations[destination].reset(ptr);
    ASSERT_EQ(hipMemset(ptr, 0, kBytes), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    auto& plan = plans[destination];
    plan.src = TransferRef::HostBytes(sources[destination].data(), kBytes);
    plan.dst = TransferRef::HostBytes(ptr, kBytes, mori::io::MemoryLocationType::GPU, destination);
    AppendRange(&plan, 0, 0, kBytes);
  }

  std::atomic<int> ready{0};
  auto restore = [&](int destination) {
    ready.fetch_add(1);
    while (ready.load() != 2) std::this_thread::yield();
    auto map_host = [&](const void* host, size_t bytes, int device) {
      return registrations[destination].DeviceAddress(host, bytes, device);
    };
    ASSERT_TRUE(TryStripedRestore({plans[destination]}, map_host, 64 << 10));
  };
  std::thread first(restore, 0);
  std::thread second(restore, 1);
  first.join();
  second.join();

  std::vector<char> copied(kBytes);
  for (int destination = 0; destination < 2; ++destination) {
    ASSERT_EQ(hipSetDevice(destination), hipSuccess);
    ASSERT_EQ(
        hipMemcpy(copied.data(), destinations[destination].get(), kBytes, hipMemcpyDeviceToHost),
        hipSuccess);
    EXPECT_EQ(std::memcmp(copied.data(), sources[destination].data(), kBytes), 0) << destination;
  }
}

TEST(RestoreScheduler, StripedRestoreDrainsBeforeDirectFallback) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 2) GTEST_SKIP() << "needs two GPUs";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);

  constexpr size_t kChunk = 64 << 10;
  AlignedBuffer source(kChunk), missing(kChunk);
  std::memset(source.data(), 0x31, kChunk);
  std::memset(missing.data(), 0x72, kChunk);
  HostTierRegistration registration(source.data(), source.size());
  if (!registration.GatherableOn(0)) GTEST_SKIP() << "host region not gatherable";

  void* ptr = nullptr;
  ASSERT_EQ(hipMalloc(&ptr, 2 * kChunk), hipSuccess);
  std::unique_ptr<void, decltype(&hipFree)> destination(ptr, hipFree);
  ASSERT_EQ(hipMemset(ptr, 0, 2 * kChunk), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  TransferPlan first;
  first.src = TransferRef::HostBytes(source.data(), kChunk);
  first.dst = TransferRef::HostBytes(ptr, 2 * kChunk, mori::io::MemoryLocationType::GPU, 0);
  AppendRange(&first, 0, 0, kChunk);
  // Not registered, so it has no pieces to be cut at.
  TransferPlan second;
  second.src = TransferRef::HostBytes(missing.data(), kChunk);
  second.dst = first.dst;
  second.src_offsets = {0};
  second.dst_offsets = {kChunk};
  second.sizes = {kChunk};

  const auto launches_before = DeviceGatherLaunchCount();
  bool failed_after_submission = false;
  auto map_host = [&](const void* host, size_t bytes, int device) {
    void* alias = registration.DeviceAddress(host, bytes, device);
    if (alias == nullptr) failed_after_submission = DeviceGatherLaunchCount() > launches_before;
    return alias;
  };
  // With at least two GPUs, the second chunk fails while the first is still
  // tracked as in flight. Assert that this cannot pass by rejecting all work.
  ASSERT_FALSE(TryStripedRestore({first, second}, map_host, kChunk));
  ASSERT_TRUE(failed_after_submission);
  EXPECT_EQ(DeviceGatherLaunchCount(), launches_before + 1);

  // Verify the submitted chunk completed; the unmapped chunk was not copied.
  std::vector<char> copied(2 * kChunk), expected(2 * kChunk, 0);
  std::memcpy(expected.data(), source.data(), kChunk);
  ASSERT_EQ(hipMemcpy(copied.data(), ptr, copied.size(), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(copied, expected);

  // The caller can now safely overwrite the destination via direct fallback.
  ASSERT_EQ(hipMemcpy(ptr, source.data(), kChunk, hipMemcpyHostToDevice), hipSuccess);
  ASSERT_EQ(
      hipMemcpy(static_cast<char*>(ptr) + kChunk, missing.data(), kChunk, hipMemcpyHostToDevice),
      hipSuccess);
  std::memcpy(expected.data() + kChunk, missing.data(), kChunk);
  ASSERT_EQ(hipMemcpy(copied.data(), ptr, copied.size(), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(copied, expected);
}

}  // namespace
}  // namespace mori::umbp
