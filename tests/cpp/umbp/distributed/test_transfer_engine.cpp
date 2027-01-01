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

// For fabric-backed MoriIoEngine transfers, see test_cross_node_smoke.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "umbp/common/aligned_buffer.h"
#include "umbp/common/device_gather.h"
#include "umbp/common/host_registration.h"
#include "umbp/common/hsa_batch_copy.h"
#include "umbp/distributed/peer/backend/page_backend.h"
#include "umbp/distributed/transfer/composite_transfer_engine.h"
#include "umbp/distributed/transfer/hbm_copy_engine.h"
#include "umbp/distributed/transfer/local_copy_engine.h"
#include "umbp/distributed/transfer/mori_io_engine.h"
#include "umbp/distributed/transfer/plan_builder.h"
#include "umbp/distributed/transfer/posix_engine.h"
#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {
namespace {

TransferItem MakeItem(const TransferRef& src, uint64_t src_off, const TransferRef& dst,
                      uint64_t dst_off, uint64_t size, size_t tag) {
  TransferItem item;
  item.src = src;
  item.src_offset = src_off;
  item.dst = dst;
  item.dst_offset = dst_off;
  item.size = size;
  item.tag = tag;
  return item;
}

// A ref that looks like a peer's memory: reachable only through mori-io, with
// an engine key that is not ours.
TransferRef RemoteRef(const std::string& engine_key, mori::io::MemoryUniqueId id, uint64_t size) {
  mori::io::MemoryDesc desc;
  desc.engineKey = engine_key;
  desc.id = id;
  desc.size = size;
  desc.loc = mori::io::MemoryLocationType::CPU;
  return TransferRef::Remote(std::move(desc));
}

// TransferPlanBuilder's rules: every non-empty item is rejected or planned, and
// the plans carry exactly the accepted bytes.
void ExpectPlanContract(const std::vector<TransferItem>& items, const TransferPlanSet& planned) {
  const std::set<size_t> rejected(planned.rejected_tags.begin(), planned.rejected_tags.end());
  std::set<size_t> carried;
  uint64_t planned_bytes = 0;
  for (const auto& plan : planned.plans) {
    carried.insert(plan.tags.begin(), plan.tags.end());
    planned_bytes += std::accumulate(plan.sizes.begin(), plan.sizes.end(), uint64_t{0});
  }
  uint64_t accepted_bytes = 0;
  for (const auto& item : items) {
    if (item.size == 0) continue;
    EXPECT_TRUE(rejected.count(item.tag) != 0 || carried.count(item.tag) != 0)
        << "item tag " << item.tag << " is neither rejected nor planned";
    if (rejected.count(item.tag) == 0) accepted_bytes += item.size;
  }
  EXPECT_EQ(accepted_bytes, planned_bytes);
}

TEST(LocalCopyEngine, CopiesEveryScatteredPage) {
  LocalCopyEngine engine;
  std::vector<char> src(4096), dst(4096, 0);
  std::iota(src.begin(), src.end(), 1);

  TransferRef s =
      engine.RegisterMemory(src.data(), src.size(), mori::io::MemoryLocationType::CPU, -1);
  TransferRef d =
      engine.RegisterMemory(dst.data(), dst.size(), mori::io::MemoryLocationType::CPU, -1);

  // Deliberately out of order and non-adjacent, so nothing coalesces.
  std::vector<TransferItem> items{
      MakeItem(s, 2048, d, 0, 1024, 0),
      MakeItem(s, 0, d, 2048, 1024, 1),
  };
  std::vector<size_t> failed;
  ASSERT_TRUE(engine.Transfer(items, &failed));
  EXPECT_TRUE(failed.empty());
  EXPECT_EQ(0, std::memcmp(dst.data(), src.data() + 2048, 1024));
  EXPECT_EQ(0, std::memcmp(dst.data() + 2048, src.data(), 1024));
}

TEST(LocalCopyEngine, CoalescesContiguousSegmentsIntoOnePlan) {
  LocalCopyEngine engine;
  std::vector<char> src(4096), dst(4096, 0);
  std::iota(src.begin(), src.end(), 7);
  TransferRef s = TransferRef::HostBytes(src.data(), src.size());
  TransferRef d = TransferRef::HostBytes(dst.data(), dst.size());

  // Four adjacent pages, same buffer pair: one plan, one segment.
  std::vector<TransferItem> items;
  for (size_t i = 0; i < 4; ++i) {
    items.push_back(MakeItem(s, i * 1024, d, i * 1024, 1024, i));
  }
  TransferPlanSet planned = engine.Plan(items);
  ASSERT_EQ(1u, planned.plans.size());
  EXPECT_TRUE(planned.rejected_tags.empty());
  EXPECT_EQ(1u, planned.plans[0].sizes.size());
  EXPECT_EQ(4096u, planned.plans[0].sizes[0]);
  // Every contributing key is still named, so a failure maps back to all four.
  EXPECT_EQ(std::vector<size_t>({0, 1, 2, 3}), planned.plans[0].tags);

  auto handle = engine.Submit(std::move(planned.plans));
  ASSERT_NE(nullptr, handle);
  std::vector<TransferFailure> failures;
  handle->Wait(&failures);
  EXPECT_TRUE(failures.empty());
  EXPECT_EQ(src, dst);
}

TEST(LocalCopyEngine, SeparatePlanPerBufferPair) {
  LocalCopyEngine engine;
  std::vector<char> a(1024, 'a'), b(1024, 'b'), out1(1024, 0), out2(1024, 0);
  TransferRef ra = TransferRef::HostBytes(a.data(), a.size());
  TransferRef rb = TransferRef::HostBytes(b.data(), b.size());
  TransferRef r1 = TransferRef::HostBytes(out1.data(), out1.size());
  TransferRef r2 = TransferRef::HostBytes(out2.data(), out2.size());

  std::vector<TransferItem> items{MakeItem(ra, 0, r1, 0, 1024, 0), MakeItem(rb, 0, r2, 0, 1024, 1)};
  TransferPlanSet planned = engine.Plan(items);
  EXPECT_EQ(2u, planned.plans.size());
}

TEST(LocalCopyEngine, RejectsOutOfBoundsWithoutCopying) {
  LocalCopyEngine engine;
  std::vector<char> src(1024, 'x'), dst(1024, 0);
  TransferRef s = TransferRef::HostBytes(src.data(), src.size());
  TransferRef d = TransferRef::HostBytes(dst.data(), dst.size());

  std::vector<TransferItem> items{
      MakeItem(s, 0, d, 0, 512, 0),      // fine
      MakeItem(s, 512, d, 512, 1024, 1)  // runs past the end of both
  };
  TransferPlanSet planned = engine.Plan(items);
  EXPECT_EQ(std::vector<size_t>({1}), planned.rejected_tags);
  ASSERT_EQ(1u, planned.plans.size());
  EXPECT_EQ(std::vector<size_t>({0}), planned.plans[0].tags);

  // Transfer() surfaces the rejection as a failure without touching the bytes
  // the rejected item would have written.
  std::vector<size_t> failed;
  EXPECT_FALSE(engine.Transfer(items, &failed));
  EXPECT_EQ(std::vector<size_t>({1}), failed);
  for (size_t i = 512; i < dst.size(); ++i) EXPECT_EQ(0, dst[i]) << "byte " << i;
}

TEST(LocalCopyEngine, RefusesAnEndpointItCannotAddress) {
  LocalCopyEngine engine;
  std::vector<char> local(1024, 'x');
  TransferRef host = TransferRef::HostBytes(local.data(), local.size());
  TransferRef remote = RemoteRef("some-peer", /*id=*/7, 1024);

  EXPECT_TRUE(engine.CanHandle(host, host));
  EXPECT_FALSE(engine.CanHandle(host, remote));
  EXPECT_FALSE(engine.CanHandle(remote, host));
  EXPECT_FALSE(engine.CanHandle(remote, remote));
}

// Interleaved pairs still merge within their own plans; empty items are dropped.
TEST(LocalCopyEngine, MergesWithinEachPairWhenPairsInterleave) {
  LocalCopyEngine engine;
  std::vector<char> a(256, 'a'), b(256, 'b'), out1(256, 0), out2(256, 0);
  auto ra = TransferRef::HostBytes(a.data(), a.size());
  auto rb = TransferRef::HostBytes(b.data(), b.size());
  auto r1 = TransferRef::HostBytes(out1.data(), out1.size());
  auto r2 = TransferRef::HostBytes(out2.data(), out2.size());
  const std::vector<TransferItem> items{
      MakeItem(ra, 0, r1, 0, 64, 0),     MakeItem(rb, 0, r2, 0, 32, 1),
      MakeItem(ra, 64, r1, 64, 64, 0),   MakeItem(rb, 32, r2, 64, 32, 1),
      MakeItem(ra, 200, r1, 200, 64, 2), MakeItem(ra, 128, r1, 128, 16, 3),
      MakeItem(ra, 0, r1, 0, 0, 4),
  };
  const auto built = engine.Plan(items);
  ExpectPlanContract(items, built);
  EXPECT_EQ(std::vector<size_t>({2}), built.rejected_tags);
  ASSERT_EQ(2u, built.plans.size());
  EXPECT_EQ(std::vector<size_t>({144}), built.plans[0].sizes);  // 0, 64, then 128 all abut
  EXPECT_EQ(std::vector<size_t>({0, 3}), built.plans[0].tags);
  EXPECT_EQ(std::vector<size_t>({32, 32}), built.plans[1].sizes);  // dst gap: two segments
  EXPECT_EQ(std::vector<size_t>({0, 64}), built.plans[1].dst_offsets);
}

TEST(HbmCopyEngine, BuilderMergesAdjacentRanges) {
  HbmCopyEngine engine;
  std::vector<char> src(64, 'x'), dst(64, 0);
  auto host = TransferRef::HostBytes(src.data(), src.size());
  // Planning uses descriptions only; these fake GPU endpoints are never submitted.
  auto gpu = TransferRef::HostBytes(dst.data(), dst.size(), mori::io::MemoryLocationType::GPU, 0);
  auto builder = engine.CreatePlanBuilder();
  builder->Add(MakeItem(host, 0, gpu, 0, 8, 1));
  builder->Add(MakeItem(host, 8, gpu, 8, 8, 1));
  builder->Add(MakeItem(host, 32, gpu, 40, 4, 2));
  auto planned = builder->Finish();
  EXPECT_TRUE(planned.rejected_tags.empty());
  ASSERT_EQ(1u, planned.plans.size());
  EXPECT_EQ(std::vector<size_t>({0, 32}), planned.plans[0].src_offsets);
  EXPECT_EQ(std::vector<size_t>({0, 40}), planned.plans[0].dst_offsets);
  EXPECT_EQ(std::vector<size_t>({16, 4}), planned.plans[0].sizes);
  EXPECT_EQ(std::vector<size_t>({1, 2}), planned.plans[0].tags);
}

TEST(HbmCopyEngine, BuilderCreatesPlanPerBufferPair) {
  HbmCopyEngine engine;
  std::vector<char> src(64, 'x'), dst(64, 0), other_dst(64, 0);
  auto host = TransferRef::HostBytes(src.data(), src.size());
  auto gpu = TransferRef::HostBytes(dst.data(), dst.size(), mori::io::MemoryLocationType::GPU, 0);
  auto other_gpu = TransferRef::HostBytes(other_dst.data(), other_dst.size(),
                                          mori::io::MemoryLocationType::GPU, 0);
  auto builder = engine.CreatePlanBuilder();
  builder->Add(MakeItem(host, 0, gpu, 0, 4, 1));
  builder->Add(MakeItem(host, 16, other_gpu, 2, 4, 2));
  auto planned = builder->Finish();

  ASSERT_EQ(2u, planned.plans.size());
  EXPECT_EQ(dst.data(), planned.plans[0].dst.host_ptr);
  EXPECT_EQ(other_dst.data(), planned.plans[1].dst.host_ptr);
}

TEST(HbmCopyEngine, BuilderRejectsOutOfBoundsRanges) {
  HbmCopyEngine engine;
  std::vector<char> src(64, 'x'), dst(64, 0);
  auto host = TransferRef::HostBytes(src.data(), src.size());
  auto gpu = TransferRef::HostBytes(dst.data(), dst.size(), mori::io::MemoryLocationType::GPU, 0);
  auto builder = engine.CreatePlanBuilder();
  builder->Add(MakeItem(host, 64, gpu, 0, 1, 1));
  builder->Add(MakeItem(host, 0, gpu, 64, 1, 2));
  builder->Add(MakeItem(host, 0, gpu, 0, 0, 3));
  auto planned = builder->Finish();

  EXPECT_EQ(std::vector<size_t>({1, 2}), planned.rejected_tags);
  EXPECT_TRUE(planned.plans.empty());
}

TEST(HbmCopyEngine, BuilderSplitsAtHostRegistrationPieces) {
  HbmCopyEngine engine;
  const uintptr_t piece = HostRegistrationChunkBytes();
  // Never dereferenced: planning reads addresses only.
  auto host = TransferRef::HostBytes(reinterpret_cast<void*>(piece - 4096), 65536);
  std::vector<char> stub(65536);
  auto gpu = TransferRef::HostBytes(stub.data(), stub.size(), mori::io::MemoryLocationType::GPU, 0);
  const std::vector<TransferItem> items{
      MakeItem(host, 0, gpu, 0, 8192, 1),        // straddles the boundary
      MakeItem(host, 8192, gpu, 8192, 4096, 2),  // continues the second piece
  };
  const auto planned = engine.Plan(items);
  ASSERT_EQ(1u, planned.plans.size());
  EXPECT_EQ(std::vector<size_t>({0, 4096}), planned.plans[0].src_offsets);
  EXPECT_EQ(std::vector<size_t>({4096, 8192}), planned.plans[0].sizes);
  EXPECT_EQ(std::vector<size_t>({1, 2}), planned.plans[0].tags);
  ExpectPlanContract(items, planned);
}

// With the loopback opt-in, a LARGE item between a host and a GPU buffer that
// are both registered with mori-io belongs to MoriIoEngine; anything else stays
// with the copy engine.  CanHandle keeps saying yes: the pair is servable.
TEST(HbmCopyEngine, YieldsLargeRegisteredHostGpuItemsOnlyWhenAsked) {
  HbmCopyEngine engine;
  std::vector<char> a(64), b(64);
  auto registered = [](TransferRef ref, mori::io::MemoryUniqueId id) {
    ref.mem.engineKey = "local";
    ref.mem.id = id;
    ref.mem.size = ref.size;
    ref.mem.loc = ref.loc;
    return ref;
  };
  const auto host = registered(TransferRef::HostBytes(a.data(), a.size()), 1);
  const auto gpu = registered(
      TransferRef::HostBytes(b.data(), b.size(), mori::io::MemoryLocationType::GPU, 0), 2);
  const auto gpu2 = registered(
      TransferRef::HostBytes(a.data(), a.size(), mori::io::MemoryLocationType::GPU, 1), 3);
  const auto unregistered_host = TransferRef::HostBytes(a.data(), a.size());

  EXPECT_TRUE(engine.CanHandleSized(host, gpu, 1 << 20));
  EXPECT_TRUE(engine.CanHandleSized(gpu, host, 1 << 20));

  engine.YieldRegisteredHostGpuPairs(true, /*min_item_bytes=*/32 << 10);
  EXPECT_TRUE(engine.CanHandle(host, gpu));                             // servable, size unknown
  EXPECT_TRUE(engine.CanHandleSized(host, gpu, (32 << 10) - 1));        // below the floor
  EXPECT_FALSE(engine.CanHandleSized(host, gpu, 32 << 10));             // at the floor
  EXPECT_FALSE(engine.CanHandleSized(gpu, host, 1 << 20));              // either direction
  EXPECT_TRUE(engine.CanHandleSized(unregistered_host, gpu, 1 << 20));  // one side unregistered
  EXPECT_TRUE(engine.CanHandleSized(gpu, gpu2, 1 << 20));               // GPU <-> GPU

  engine.YieldRegisteredHostGpuPairs(true, /*min_item_bytes=*/0);  // 0: every size
  EXPECT_FALSE(engine.CanHandleSized(host, gpu, 1));
  // Except an empty one: the RDMA planner drops a zero-size item, so yielding
  // it would lose the tag.  It stays a no-op copy here.
  EXPECT_TRUE(engine.CanHandleSized(host, gpu, 0));
}

// The blocking copy loop merges adjacent segments into one hipMemcpy, but not
// the two halves the builder cut at a host registration piece: that call is
// refused ("invalid argument"), and failed every put of a chunk that crossed a
// piece boundary.
TEST(HbmCopyEngine, CopyRunsStopAtHostRegistrationPieces) {
  HbmCopyEngine engine;
  const uintptr_t piece = HostRegistrationChunkBytes();
  auto host = TransferRef::HostBytes(reinterpret_cast<void*>(piece - 4096), 65536);
  std::vector<char> stub(65536);
  auto gpu = TransferRef::HostBytes(stub.data(), stub.size(), mori::io::MemoryLocationType::GPU, 0);
  // Host as the source (a get) and as the destination (a put).
  for (const bool host_is_src : {true, false}) {
    const std::vector<TransferItem> items{host_is_src ? MakeItem(host, 0, gpu, 0, 12288, 1)
                                                      : MakeItem(gpu, 0, host, 0, 12288, 1)};
    const auto planned = engine.Plan(items);
    ASSERT_EQ(1u, planned.plans.size());
    const TransferPlan& plan = planned.plans[0];
    ASSERT_EQ(std::vector<size_t>({4096, 8192}), plan.sizes);
    size_t bytes = 0;
    EXPECT_EQ(1u, CoalescedRunEnd(plan, 0, piece, &bytes));
    EXPECT_EQ(4096u, bytes);
    EXPECT_EQ(2u, CoalescedRunEnd(plan, 1, piece, &bytes));
    EXPECT_EQ(8192u, bytes);
  }

  // Adjacent segments inside one piece still merge.
  TransferPlan inside;
  inside.src = TransferRef::HostBytes(reinterpret_cast<void*>(piece + 4096), 65536);
  inside.dst = gpu;
  inside.src_offsets = {0, 4096, 16384};
  inside.dst_offsets = {0, 4096, 8192};
  inside.sizes = {4096, 4096, 4096};
  size_t bytes = 0;
  EXPECT_EQ(2u, CoalescedRunEnd(inside, 0, piece, &bytes));
  EXPECT_EQ(8192u, bytes);
  EXPECT_EQ(3u, CoalescedRunEnd(inside, 2, piece, &bytes));
  EXPECT_EQ(4096u, bytes);
}

// Gathers submitted from a succession of short-lived threads, the way the
// standalone server's gRPC pool retires and spawns threads under load, share a
// pooled stream.  A stream per thread grew until HIP could not create another.
// UMBP_DRAM_HOST_REGISTER_MAX_MB: unset, empty or 0 is no limit at all.
TEST(HostRegistrationLimit, UnsetOrZeroIsNoLimit) {
  EXPECT_EQ(ParseHostRegistrationMaxMb(nullptr), SIZE_MAX);
  EXPECT_EQ(ParseHostRegistrationMaxMb(""), SIZE_MAX);
  EXPECT_EQ(ParseHostRegistrationMaxMb("0"), SIZE_MAX);
  EXPECT_EQ(ParseHostRegistrationMaxMb("lots"), SIZE_MAX);
  EXPECT_EQ(ParseHostRegistrationMaxMb("12x"), SIZE_MAX);
  EXPECT_EQ(ParseHostRegistrationMaxMb("1048576"), size_t{1} << 40);

  HostRegistrationBudget unlimited(SIZE_MAX);
  EXPECT_FALSE(unlimited.limited());
  size_t bytes = 0;
  EXPECT_EQ(unlimited.Reserve({size_t{512} << 30, size_t{512} << 30, size_t{276} << 30}, &bytes),
            3u);
  EXPECT_EQ(bytes, size_t{1300} << 30);
}

// The limit is the process's, spent over the regions in the order they are
// declared: whole pieces from each region's start, none after the first that
// does not fit, and a region that goes gives its share back.
TEST(HostRegistrationLimit, IsSpentOverTheRegionsInTheOrderTheyAreDeclared) {
  constexpr size_t kPiece = size_t{1} << 30;
  HostRegistrationBudget budget(5 * kPiece);
  EXPECT_TRUE(budget.limited());
  size_t first = 0;
  EXPECT_EQ(budget.Reserve({kPiece, kPiece, kPiece}, &first), 3u);
  EXPECT_EQ(first, 3 * kPiece);
  // A region that starts inside a piece: its first piece is short. Two GiB
  // are left: the short piece and one whole one fit, the next does not, and
  // the smaller one behind it is not taken out of turn.
  size_t second = 0;
  EXPECT_EQ(budget.Reserve({kPiece / 2, kPiece, kPiece, kPiece / 4}, &second), 2u);
  EXPECT_EQ(second, kPiece + kPiece / 2);
  size_t third = 0;
  EXPECT_EQ(budget.Reserve({kPiece, kPiece}, &third), 0u);
  EXPECT_EQ(third, 0u);
  EXPECT_EQ(budget.reserved(), 4 * kPiece + kPiece / 2);
  budget.Release(first);
  size_t fourth = 0;
  EXPECT_EQ(budget.Reserve({kPiece, kPiece, kPiece, kPiece}, &fourth), 3u);
  EXPECT_EQ(fourth, 3 * kPiece);

  // A 1,300 GiB store in three buffers under a 1,024 GiB limit, in 1 GiB
  // pieces: the first two buffers whole, the third not at all.
  HostRegistrationBudget store(size_t{1024} << 30);
  size_t bytes = 0;
  EXPECT_EQ(store.Reserve(std::vector<size_t>(512, kPiece), &bytes), 512u);
  EXPECT_EQ(store.Reserve(std::vector<size_t>(512, kPiece), &bytes), 512u);
  EXPECT_EQ(store.Reserve(std::vector<size_t>(276, kPiece), &bytes), 0u);
  EXPECT_EQ(bytes, 0u);
}

// A region past the limit is not registered at all, and says so: no device
// address, so no gather kernel is ever pointed at it.
TEST(HostRegistrationLimit, ARegionPastTheLimitIsNotRegistered) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  constexpr size_t kBytes = 1 << 20;
  AlignedBuffer first(kBytes);
  AlignedBuffer second(kBytes);
  HostRegistrationBudget budget(kBytes);
  HostTierRegistration within(first.data(), kBytes, &budget);
  HostTierRegistration past(second.data(), kBytes, &budget);
  if (within.RegisteredBytes() == 0) GTEST_SKIP() << "host memory cannot be registered here";
  EXPECT_EQ(within.RegisteredBytes(), kBytes);
  EXPECT_EQ(within.BytesOverLimit(), 0u);
  EXPECT_EQ(past.RegisteredBytes(), 0u);
  EXPECT_EQ(past.BytesOverLimit(), kBytes);
  EXPECT_FALSE(past.GatherableOn(0));
  EXPECT_EQ(past.DeviceAddress(second.data(), 4096, 0), nullptr);
  if (within.GatherableOn(0)) {
    EXPECT_NE(within.DeviceAddress(first.data(), 4096, 0), nullptr);
  }
}

// A region registered in part: bytes copied to a GPU and back are right
// whether they sit in the registered piece, in the unregistered one, or in
// both, and only a plan that lies wholly in the registered piece is gathered.
TEST(HostRegistrationLimit, ARegionRegisteredInPartIsCopiedRightOnBothSidesOfTheLimit) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  // Two pieces need a region that crosses a multiple of the piece size: map
  // twice a piece of address space, untouched, and use the 4 MiB around the
  // multiple inside it.
  const size_t piece = HostRegistrationChunkBytes();
  if (piece > (size_t{1} << 32)) GTEST_SKIP() << "pieces too large to straddle one";
  constexpr size_t kHalf = size_t{2} << 20;
  constexpr size_t kFragment = 4096;
  void* const mapping = mmap(nullptr, 2 * piece, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  const uintptr_t boundary = (reinterpret_cast<uintptr_t>(mapping) / piece + 1) * piece;
  char* const host = reinterpret_cast<char*>(boundary - kHalf);
  for (size_t i = 0; i < 2 * kHalf; ++i) host[i] = static_cast<char>(i * 131 + 7);

  HostRegistrationBudget budget(kHalf);  // the first piece, and not the second
  {
    HbmCopyEngine engine;
    engine.AddHostGatherRegion(host, 2 * kHalf, &budget);
    EXPECT_EQ(budget.reserved(), kHalf);
    void* device = nullptr;
    ASSERT_EQ(hipMalloc(&device, 2 * kHalf), hipSuccess);
    ASSERT_EQ(hipMemset(device, 0, 2 * kHalf), hipSuccess);
    const auto host_ref = TransferRef::HostBytes(host, 2 * kHalf);
    const auto device_ref =
        TransferRef::HostBytes(device, 2 * kHalf, mori::io::MemoryLocationType::GPU, 0);
    const auto copy = [&](const TransferRef& src, const TransferRef& dst,
                          const std::vector<uint64_t>& offsets) {
      std::vector<TransferItem> items;
      for (size_t i = 0; i < offsets.size(); ++i) {
        items.push_back(MakeItem(src, offsets[i], dst, offsets[i], kFragment, i + 1));
      }
      auto planned = engine.Plan(items);
      EXPECT_TRUE(planned.rejected_tags.empty());
      std::vector<TransferFailure> failures;
      if (auto handle = engine.Submit(std::move(planned.plans))) handle->Wait(&failures);
      EXPECT_TRUE(failures.empty());
    };
    // Fragments far apart, so they stay fragments; the last one of the mixed
    // set lies across the limit itself.
    const std::vector<uint64_t> registered = {0, 64 * kFragment, 128 * kFragment};
    const std::vector<uint64_t> unregistered = {kHalf + 8 * kFragment, kHalf + 72 * kFragment};
    const std::vector<uint64_t> mixed = {16 * kFragment, kHalf + 200 * kFragment,
                                         kHalf - kFragment / 2};
    const bool gather = DeviceGatherEnabled();
    uint64_t launches = DeviceGatherLaunchCount();
    copy(host_ref, device_ref, registered);
    const bool gathered = DeviceGatherLaunchCount() != launches;
    launches = DeviceGatherLaunchCount();
    copy(host_ref, device_ref, unregistered);
    copy(host_ref, device_ref, mixed);
    EXPECT_EQ(DeviceGatherLaunchCount(), launches)
        << "a gather kernel was pointed at memory that is not registered";
    if (gather && !gathered) {
      std::printf(
          "the registered piece was not gathered here either: only the bytes are checked\n");
    }

    std::vector<char> on_device(2 * kHalf);
    ASSERT_EQ(hipMemcpy(on_device.data(), device, 2 * kHalf, hipMemcpyDeviceToHost), hipSuccess);
    std::vector<uint64_t> all = registered;
    all.insert(all.end(), unregistered.begin(), unregistered.end());
    all.insert(all.end(), mixed.begin(), mixed.end());
    for (const uint64_t offset : all) {
      EXPECT_EQ(std::memcmp(on_device.data() + offset, host + offset, kFragment), 0)
          << "to the device, offset " << offset;
    }
    // And back: the device's bytes into the host region, both sides of the limit.
    std::vector<char> expected(host, host + 2 * kHalf);
    std::memset(host, 0, 2 * kHalf);
    launches = DeviceGatherLaunchCount();
    copy(device_ref, host_ref, registered);
    copy(device_ref, host_ref, unregistered);
    copy(device_ref, host_ref, mixed);
    for (const uint64_t offset : all) {
      EXPECT_EQ(std::memcmp(host + offset, expected.data() + offset, kFragment), 0)
          << "from the device, offset " << offset;
    }
    (void)hipFree(device);
  }
  EXPECT_EQ(budget.reserved(), 0u) << "the region gave its share of the limit back";
  ASSERT_EQ(munmap(mapping, 2 * piece), 0);
}

TEST(HbmCopyEngine, GatherStreamsOutliveTheirThreads) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";

  constexpr size_t kBytes = 1 << 20;
  constexpr size_t kFragment = 4096;
  constexpr int kThreads = 16;
  AlignedBuffer host(kBytes);
  for (size_t i = 0; i < kBytes; ++i) host.data()[i] = static_cast<char>(i * 131 + 7);
  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), host.size());
  void* device = nullptr;
  ASSERT_EQ(hipMalloc(&device, kBytes), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, kBytes), hipSuccess);
  const auto src = TransferRef::HostBytes(host.data(), host.size());
  const auto dst = TransferRef::HostBytes(device, kBytes, mori::io::MemoryLocationType::GPU, 0);

  const uint64_t launches_before = DeviceGatherLaunchCount();
  const uint64_t streams_before = HbmCopyEngine::GatherStreamsCreated();
  for (int t = 0; t < kThreads; ++t) {
    std::thread([&, t] {
      // Two fragments far apart, so they stay two segments: one is hipMemcpy's case.
      const uint64_t first = t * 2 * kFragment;
      const uint64_t second = kBytes / 2 + first;
      auto planned = engine.Plan({MakeItem(src, first, dst, first, kFragment, 1),
                                  MakeItem(src, second, dst, second, kFragment, 2)});
      std::vector<TransferFailure> failures;
      if (auto handle = engine.Submit(std::move(planned.plans))) handle->Wait(&failures);
      EXPECT_TRUE(failures.empty());
    }).join();
  }
  if (DeviceGatherLaunchCount() == launches_before) {
    (void)hipFree(device);
    GTEST_SKIP() << "host region not gatherable on this device";
  }
  EXPECT_EQ(DeviceGatherLaunchCount(), launches_before + kThreads);
  EXPECT_LE(HbmCopyEngine::GatherStreamsCreated() - streams_before, 1u);

  std::vector<char> copied(kBytes);
  ASSERT_EQ(hipMemcpy(copied.data(), device, kBytes, hipMemcpyDeviceToHost), hipSuccess);
  for (int t = 0; t < kThreads; ++t) {
    for (const size_t offset : {t * 2 * kFragment, kBytes / 2 + t * 2 * kFragment}) {
      EXPECT_EQ(std::memcmp(copied.data() + offset, host.data() + offset, kFragment), 0)
          << "thread " << t << " offset " << offset;
    }
  }
  (void)hipFree(device);
}

TEST(HbmCopyEngine, GathersRunOnPrewarmedStreams) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";

  constexpr size_t kBytes = 1 << 20;
  constexpr size_t kFragment = 4096;
  constexpr size_t kPrewarmed = 3;
  AlignedBuffer host(kBytes);
  for (size_t i = 0; i < kBytes; ++i) host.data()[i] = static_cast<char>(i * 37 + 3);
  HbmCopyEngine engine;
  engine.AddHostGatherRegion(host.data(), host.size());
  void* device = nullptr;
  ASSERT_EQ(hipMalloc(&device, kBytes), hipSuccess);
  ASSERT_EQ(hipMemset(device, 0, kBytes), hipSuccess);
  const auto src = TransferRef::HostBytes(host.data(), host.size());
  const auto dst = TransferRef::HostBytes(device, kBytes, mori::io::MemoryLocationType::GPU, 0);

  const uint64_t streams_before = HbmCopyEngine::GatherStreamsCreated();
  HbmCopyEngine::Prewarm(kPrewarmed);
  const uint64_t streams_prewarmed = HbmCopyEngine::GatherStreamsCreated();
  EXPECT_LE(streams_prewarmed - streams_before, kPrewarmed * devices);

  // Twice as many gathers in flight on device 0 as were prewarmed there: the
  // extra ones wait for a stream rather than create one.
  constexpr size_t kGathers = 2 * kPrewarmed;
  const uint64_t launches_before = DeviceGatherLaunchCount();
  std::vector<std::thread> threads;
  for (size_t t = 0; t < kGathers; ++t) {
    threads.emplace_back([&, t] {
      const uint64_t first = t * 2 * kFragment;
      const uint64_t second = kBytes / 2 + first;
      auto planned = engine.Plan({MakeItem(src, first, dst, first, kFragment, 1),
                                  MakeItem(src, second, dst, second, kFragment, 2)});
      std::vector<TransferFailure> failures;
      if (auto handle = engine.Submit(std::move(planned.plans))) handle->Wait(&failures);
      EXPECT_TRUE(failures.empty());
    });
  }
  for (auto& thread : threads) thread.join();
  if (DeviceGatherLaunchCount() == launches_before) {
    (void)hipFree(device);
    GTEST_SKIP() << "host region not gatherable on this device";
  }
  EXPECT_EQ(DeviceGatherLaunchCount(), launches_before + kGathers);
  EXPECT_EQ(HbmCopyEngine::GatherStreamsCreated(), streams_prewarmed);

  std::vector<char> copied(kBytes);
  ASSERT_EQ(hipMemcpy(copied.data(), device, kBytes, hipMemcpyDeviceToHost), hipSuccess);
  for (size_t t = 0; t < kGathers; ++t) {
    for (const size_t offset : {t * 2 * kFragment, kBytes / 2 + t * 2 * kFragment}) {
      EXPECT_EQ(std::memcmp(copied.data() + offset, host.data() + offset, kFragment), 0)
          << "thread " << t << " offset " << offset;
    }
  }
  (void)hipFree(device);
}

// Two device buffers with a known pattern in the source, and what a batch of
// scattered fragments between them must leave behind.
class DevicePair {
 public:
  static constexpr size_t kBytes = 1 << 20;

  DevicePair(int src_device, int dst_device) : src_device_(src_device), dst_device_(dst_device) {
    pattern_.resize(kBytes);
    for (size_t i = 0; i < kBytes; ++i) pattern_[i] = static_cast<char>(i * 151 + 11);
    EXPECT_EQ(hipSetDevice(src_device), hipSuccess);
    EXPECT_EQ(hipMalloc(&src_, kBytes), hipSuccess);
    EXPECT_EQ(hipMemcpy(src_, pattern_.data(), kBytes, hipMemcpyHostToDevice), hipSuccess);
    EXPECT_EQ(hipSetDevice(dst_device), hipSuccess);
    EXPECT_EQ(hipMalloc(&dst_, kBytes), hipSuccess);
    EXPECT_EQ(hipMemset(dst_, 0, kBytes), hipSuccess);
    // The copies do not wait for work in any stream, so the zeroing must be done.
    EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_EQ(hipSetDevice(0), hipSuccess);
  }
  ~DevicePair() {
    (void)hipFree(src_);
    (void)hipFree(dst_);
  }

  TransferRef Src() const {
    return TransferRef::HostBytes(src_, kBytes, mori::io::MemoryLocationType::GPU, src_device_);
  }
  TransferRef Dst() const {
    return TransferRef::HostBytes(dst_, kBytes, mori::io::MemoryLocationType::GPU, dst_device_);
  }

  // Every fragment landed, and nothing between them was written.
  void ExpectCopied(const std::vector<TransferItem>& items) const {
    std::vector<char> expected(kBytes, 0), copied(kBytes);
    for (const auto& item : items) {
      std::memcpy(expected.data() + item.dst_offset, pattern_.data() + item.src_offset, item.size);
    }
    ASSERT_EQ(hipMemcpy(copied.data(), dst_, kBytes, hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(std::memcmp(copied.data(), expected.data(), kBytes), 0);
  }

 private:
  int src_device_;
  int dst_device_;
  void* src_ = nullptr;
  void* dst_ = nullptr;
  std::vector<char> pattern_;
};

// Fragments of a ranged read: scattered in the source, packed with gaps in the
// destination, one of them odd-sized so the kernel's byte loop runs too.
std::vector<TransferItem> ScatteredItems(const TransferRef& src, const TransferRef& dst) {
  std::vector<TransferItem> items;
  for (size_t i = 0; i < 48; ++i) {
    const size_t size = i == 7 ? 4093 : 4096;
    items.push_back(MakeItem(src, i * 16384 + 512, dst, i * 8192, size, i));
  }
  return items;
}

std::vector<TransferFailure> SubmitAndWait(HbmCopyEngine& engine,
                                           const std::vector<TransferItem>& items) {
  auto planned = engine.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  std::vector<TransferFailure> failures;
  if (auto handle = engine.Submit(std::move(planned.plans))) handle->Wait(&failures);
  return failures;
}

TEST(HbmCopyEngine, SameGpuFragmentsTakeOneGatherLaunch) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";

  DevicePair pair(0, 0);
  HbmCopyEngine engine;
  const auto items = ScatteredItems(pair.Src(), pair.Dst());
  const uint64_t launches_before = DeviceGatherLaunchCount();
  EXPECT_TRUE(SubmitAndWait(engine, items).empty());
  EXPECT_EQ(DeviceGatherLaunchCount(), launches_before + 1);
  pair.ExpectCopied(items);
}

TEST(HbmCopyEngine, PagedGatherCopiesShuffledPagesAndPreservesGaps) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  constexpr size_t kPageSize = 4096;
  AlignedBuffer host(4 * kPageSize);
  for (size_t i = 0; i < host.size(); ++i)
    host.data()[i] = static_cast<char>(i * 37 + i / kPageSize * 19);
  HostTierRegistration registration(host.data(), host.size());
  std::vector<const void*> pages;
  for (size_t page : {2u, 0u, 3u, 1u}) {
    const void* address = registration.DeviceAddress(host.data() + page * kPageSize, kPageSize, 0);
    if (!address) GTEST_SKIP() << "host region not gatherable on this device";
    pages.push_back(address);
  }
  void* gpu = nullptr;
  ASSERT_EQ(hipMalloc(&gpu, 256), hipSuccess);
  std::unique_ptr<void, decltype(&hipFree)> allocation(gpu, hipFree);
  ASSERT_EQ(hipMemset(gpu, 0x5a, 256), hipSuccess);
  auto* dst = static_cast<char*>(gpu);
  const std::vector<size_t> object_pages = {0, 2};
  const std::vector<DeviceGatherRange> ranges{{dst, 0, kPageSize - 16, 48},
                                              {dst + 65, 1, kPageSize - 17, 51},
                                              {dst + 144, 0, 100, 7},
                                              {dst + 192, 1, 0, 0}};
  const auto launches_before = DeviceGatherLaunchCount();
  ASSERT_TRUE(LaunchDevicePagedGather(object_pages.data(), object_pages.size(), kPageSize,
                                      pages.data(), pages.size(), ranges.data(), ranges.size(), 0,
                                      nullptr));
  ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);
  EXPECT_EQ(DeviceGatherLaunchCount(), launches_before + 1);
  std::vector<char> expected(256, 0x5a), actual(256);
  std::memcpy(expected.data(), host.data() + 3 * kPageSize - 16, 16);
  std::memcpy(expected.data() + 16, host.data(), 32);
  std::memcpy(expected.data() + 65, host.data() + 4 * kPageSize - 17, 17);
  std::memcpy(expected.data() + 82, host.data() + kPageSize, 34);
  std::memcpy(expected.data() + 144, host.data() + 2 * kPageSize + 100, 7);
  ASSERT_EQ(hipMemcpy(actual.data(), gpu, actual.size(), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(actual, expected);
}

TEST(HbmCopyEngine, PagedGatherLeavesSplitPagesForFallback) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";
  constexpr size_t kPage = 8192;
  constexpr size_t kReadBytes = 64;
  constexpr size_t kRegistrationSplit = kPage + kPage / 2;
  constexpr size_t kCrossPageOffset = kPage - kReadBytes / 2;
  constexpr size_t kLastPageOffset = 2 * kPage + 1;  // Exercise an unaligned read.
  AlignedBuffer host(3 * kPage);
  for (size_t i = 0; i < host.size(); ++i) host.data()[i] = static_cast<char>(i + i / kPage);
  PageBackend backend(TierType::DRAM, kPage,
                      PageBackend::TierConfig{{host.size()}, {{}}, {host.data()}},
                      std::chrono::seconds(30));
  HbmCopyEngine engine;
  // Object 0 reads across the split page; object 1 only reads its last page.
  engine.AddHostGatherRegion(host.data(), kRegistrationSplit);
  engine.AddHostGatherRegion(host.data() + kRegistrationSplit, host.size() - kRegistrationSplit);
  DevicePair pair(0, 0);
  auto* dst = static_cast<char*>(pair.Dst().host_ptr);
  std::vector<ResolvedEntry> resolved(2);
  resolved[0].pages = {{0, 0}, {0, 1}};
  resolved[1].pages = {{0, 0}, {0, 1}, {0, 2}};
  auto copy = [&](std::vector<size_t>& candidates) {
    return engine.CopyPagedRanges(backend, candidates, resolved, {{dst}, {dst + kReadBytes}},
                                  {{kReadBytes}, {kReadBytes}},
                                  {{kCrossPageOffset}, {kLastPageOffset}}, 0);
  };
  std::vector<size_t> candidates = {0, 1};
  const auto before = DeviceGatherLaunchCount();
  ASSERT_EQ(copy(candidates), std::optional<bool>{true});
  EXPECT_EQ(candidates, std::vector<size_t>({1}));
  EXPECT_EQ(DeviceGatherLaunchCount(), before + 1);
  std::vector<char> actual(2 * kReadBytes), expected(2 * kReadBytes, 0);
  std::memcpy(expected.data() + kReadBytes, host.data() + kLastPageOffset, kReadBytes);
  ASSERT_EQ(hipMemcpy(actual.data(), dst, actual.size(), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(actual, expected);
  candidates = {0};
  EXPECT_EQ(copy(candidates), std::nullopt);
  EXPECT_EQ(DeviceGatherLaunchCount(), before + 1);
}

TEST(HbmCopyEngine, EmptyPagedGatherDoesNotLaunch) {
  const auto launches_before = DeviceGatherLaunchCount();
  EXPECT_TRUE(LaunchDevicePagedGather(nullptr, 0, 4096, nullptr, 0, nullptr, 0, 0, nullptr));
  EXPECT_EQ(DeviceGatherLaunchCount(), launches_before);
}

// Reads from two source buffers into one destination are two plans, and still
// one launch: the bucket is the GPU, not the buffer pair.
TEST(HbmCopyEngine, SameGpuPlansShareOneGatherLaunch) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";

  DevicePair first(0, 0), second(0, 0);
  HbmCopyEngine engine;
  // One fragment per pair: neither plan has anything to gather on its own.
  const std::vector<TransferItem> items{MakeItem(first.Src(), 4096, first.Dst(), 0, 4096, 0),
                                        MakeItem(second.Src(), 8192, second.Dst(), 0, 4096, 1)};
  const uint64_t launches_before = DeviceGatherLaunchCount();
  EXPECT_TRUE(SubmitAndWait(engine, items).empty());
  EXPECT_EQ(DeviceGatherLaunchCount(), launches_before + 1);
  first.ExpectCopied({items[0]});
  second.ExpectCopied({items[1]});
}

// Between two GPUs the destination's kernel reads the source's memory through
// peer access, so the batch is still one launch. Either direction.
TEST(HbmCopyEngine, FragmentsBetweenTwoGpusTakeOneGatherLaunch) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 2) GTEST_SKIP() << "needs two GPUs";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";

  for (const auto& [src_device, dst_device] : {std::pair{0, 1}, std::pair{1, 0}}) {
    DevicePair pair(src_device, dst_device);
    HbmCopyEngine engine;
    const auto items = ScatteredItems(pair.Src(), pair.Dst());
    const uint64_t launches_before = DeviceGatherLaunchCount();
    EXPECT_TRUE(SubmitAndWait(engine, items).empty());
    pair.ExpectCopied(items);
    if (DeviceGatherLaunchCount() == launches_before) {
      GTEST_SKIP() << "no peer access between GPU " << src_device << " and " << dst_device;
    }
    EXPECT_EQ(DeviceGatherLaunchCount(), launches_before + 1);
  }
}

// With UMBP_HBM_COPY_HSA on, fragments of 8 KiB or more between two GPUs go to the
// SDMA batch copy and not to the kernel: the source's copy engine writes into the
// destination.  Nothing here enables peer access by hand, so a run with the batch
// copy on is the one that catches the engine enabling too few directions: the
// copy faults the GPU and ends the process.
TEST(HbmCopyEngine, LargeFragmentsBetweenTwoGpusTakeTheBatchCopy) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 2) GTEST_SKIP() << "needs two GPUs";
  if (!HsaBatchCopyEnabled()) GTEST_SKIP() << "the SDMA batch copy is off";

  constexpr size_t kFragment = 16384;
  constexpr size_t kCount = 24;
  for (const auto& [src_device, dst_device] : {std::pair{0, 1}, std::pair{1, 0}}) {
    DevicePair pair(src_device, dst_device);
    HbmCopyEngine engine;
    std::vector<TransferItem> items;
    for (size_t i = 0; i < kCount; ++i) {
      items.push_back(
          MakeItem(pair.Src(), i * 2 * kFragment + 512, pair.Dst(), i * kFragment, kFragment, i));
    }
    const uint64_t launches_before = DeviceGatherLaunchCount();
    const uint64_t batches_before = HsaBatchCopyCount();
    EXPECT_TRUE(SubmitAndWait(engine, items).empty());
    pair.ExpectCopied(items);
    const uint64_t batched = HsaBatchCopyCount() - batches_before;
    if (batched == 0 && DeviceGatherLaunchCount() == launches_before) {
      GTEST_SKIP() << "no peer access between GPU " << src_device << " and " << dst_device;
    }
    EXPECT_EQ(batched, 1u);
    EXPECT_EQ(DeviceGatherLaunchCount(), launches_before)
        << "the kernel should not take fragments this large when the batch copy is on";
  }
}

// The kernel copies all fragments at once, so a copy inside one buffer keeps
// hipMemcpy's one-after-another order.
TEST(HbmCopyEngine, FragmentsInsideOneBufferKeepHipMemcpy) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "no GPU";
  if (!DeviceGatherEnabled()) GTEST_SKIP() << "gather kernel disabled";

  constexpr size_t kBytes = 1 << 20;
  constexpr size_t kFragment = 4096;
  std::vector<char> pattern(kBytes);
  for (size_t i = 0; i < kBytes; ++i) pattern[i] = static_cast<char>(i * 59 + 5);
  void* device = nullptr;
  ASSERT_EQ(hipMalloc(&device, kBytes), hipSuccess);
  ASSERT_EQ(hipMemcpy(device, pattern.data(), kBytes, hipMemcpyHostToDevice), hipSuccess);
  const auto buffer = TransferRef::HostBytes(device, kBytes, mori::io::MemoryLocationType::GPU, 0);

  HbmCopyEngine engine;
  std::vector<TransferItem> items;
  for (size_t i = 0; i < 16; ++i) {
    items.push_back(
        MakeItem(buffer, i * 2 * kFragment, buffer, kBytes / 2 + i * 2 * kFragment, kFragment, i));
  }
  const uint64_t launches_before = DeviceGatherLaunchCount();
  EXPECT_TRUE(SubmitAndWait(engine, items).empty());
  EXPECT_EQ(DeviceGatherLaunchCount(), launches_before);

  std::vector<char> copied(kBytes);
  ASSERT_EQ(hipMemcpy(copied.data(), device, kBytes, hipMemcpyDeviceToHost), hipSuccess);
  for (const auto& item : items) {
    EXPECT_EQ(
        std::memcmp(copied.data() + item.dst_offset, pattern.data() + item.src_offset, item.size),
        0)
        << "fragment " << item.tag;
  }
  (void)hipFree(device);
}

// ---------------------------------------------------------------------------
//  MoriIoEngine (planning only: the engine is never Init()ed)
// ---------------------------------------------------------------------------

// Registered with this node's engine: the zero-copy local side.
TransferRef LocalRegistered(void* base, uint64_t size, mori::io::MemoryUniqueId id) {
  TransferRef ref = TransferRef::HostBytes(base, size);
  ref.mem.engineKey = "local";
  ref.mem.id = id;
  ref.mem.size = size;
  ref.mem.loc = mori::io::MemoryLocationType::CPU;
  return ref;
}

// Exportable HBM on another tray, in UALink vPOD `vpod`.
TransferRef ExportableRef(const std::string& engine_key, mori::io::MemoryUniqueId id, uint64_t size,
                          int vpod) {
  TransferRef ref = RemoteRef(engine_key, id, size);
  ref.loc = ref.mem.loc = mori::io::MemoryLocationType::GPU;
  ref.mem.fabricHandle[0] = 1;
  ref.mem.vpodId = vpod;
  return ref;
}

// Host memory in 4 KiB "registered pieces", each seen by a GPU in vPOD 1 at its
// own address, so a test can tell which piece and which offset a segment names.
struct FakeHostViews {
  static constexpr size_t kPiece = 4096;
  FakeHostViews(char* base, size_t pieces, bool required) {
    for (size_t i = 0; i < pieces; ++i) {
      auto view = std::make_shared<HostFabricView>();
      view->host_base = reinterpret_cast<uintptr_t>(base) + i * kPiece;
      view->bytes = kPiece;
      view->ref =
          TransferRef::HostBytes(reinterpret_cast<void*>(0x7000000000ull + i * (1ull << 30)),
                                 kPiece, mori::io::MemoryLocationType::GPU, 0);
      view->ref.mem.engineKey = "local";
      view->ref.mem.id = 100 + i;
      view->ref.mem.size = kPiece;
      view->ref.mem.loc = mori::io::MemoryLocationType::GPU;
      view->ref.mem.vpodId = 1;
      views.push_back(std::move(view));
    }
    api.find = [this](uintptr_t address) -> std::shared_ptr<const HostFabricView> {
      ++lookups;
      for (const auto& view : views)
        if (address >= view->host_base && address - view->host_base < view->bytes) return view;
      return nullptr;
    };
    api.required = required;
  }
  std::vector<std::shared_ptr<const HostFabricView>> views;
  size_t lookups = 0;
  HostFabricViews api;
};

TEST(MoriIoEngine, FabricReachesExportableHbmInTheSameVpodOnly) {
  mori::io::MemoryDesc local;
  local.loc = mori::io::MemoryLocationType::GPU;
  local.vpodId = 1;
  const auto remote = ExportableRef("peer", 2, 4096, 1).mem;
  EXPECT_TRUE(FabricReaches(local, remote));
  // Another vPOD, memory that was not allocated exportable, host memory on
  // either side, and a GPU that sits in no vPOD: none is a fabric pair.
  EXPECT_FALSE(FabricReaches(local, ExportableRef("peer", 2, 4096, 2).mem));
  auto plain = remote;
  plain.fabricHandle = {};
  EXPECT_FALSE(FabricReaches(local, plain));
  auto host = remote;
  host.loc = mori::io::MemoryLocationType::CPU;
  EXPECT_FALSE(FabricReaches(local, host));
  EXPECT_FALSE(FabricReaches(host, remote));
  auto nowhere = local;
  nowhere.vpodId = -1;
  EXPECT_FALSE(FabricReaches(nowhere, remote));
  // A vPOD named by UUID rather than id still has to match.
  local.vpodPpodId = "pod-a";
  auto named = remote;
  named.vpodPpodId = "pod-a";
  EXPECT_TRUE(FabricReaches(local, named));
  named.vpodPpodId = "pod-b";
  EXPECT_FALSE(FabricReaches(local, named));
}

// With several GPUs serving host endpoints, the planner asks for the view of
// the GPU that goes with the other end's device, so the copies for another
// tray's GPUs do not all run on one of this tray's.
TEST(MoriIoEngine, FabricPlannerAsksForTheHostViewOfThePeersDevice) {
  std::vector<char> host(FakeHostViews::kPiece);
  FakeHostViews views(host.data(), 1, /*required=*/true);
  // The same piece as GPU 1 and GPU 3 of this node see it.
  std::map<int, std::shared_ptr<HostFabricView>> per_device;
  std::vector<int> asked;
  views.api.find_for = [&](uintptr_t address,
                           int peer_device) -> std::shared_ptr<const HostFabricView> {
    asked.push_back(peer_device);
    auto& view = per_device[peer_device];
    if (view == nullptr) {
      view = std::make_shared<HostFabricView>(*views.views[0]);
      view->ref.device = peer_device;
      view->ref.mem.id = 500 + peer_device;
    }
    return address >= view->host_base && address - view->host_base < view->bytes ? view : nullptr;
  };
  const std::string key = "local";
  const TransferRef none;
  const auto local = TransferRef::HostBytes(host.data(), host.size());
  auto on_one = ExportableRef("peer", 2, 1 << 20, 1);
  on_one.device = 1;
  auto on_three = ExportableRef("peer", 3, 1 << 20, 1);
  on_three.device = 3;

  auto push = MakeFabricPlanBuilder(key, 0, none, /*fabric_strict=*/true, &views.api);
  push->Add(MakeItem(local, 0, on_one, 0, 100, 1));
  push->Add(MakeItem(local, 100, on_one, 100, 100, 2));  // same peer device: no new lookup
  push->Add(MakeItem(local, 200, on_three, 0, 100, 3));
  const auto planned = push->Finish();
  EXPECT_TRUE(planned.rejected_tags.empty());
  EXPECT_EQ(asked, (std::vector<int>{1, 3}));
  EXPECT_EQ(views.lookups, 0u) << "find is not used once find_for is set";
  ASSERT_EQ(planned.plans.size(), 2u);
  EXPECT_EQ(planned.plans[0].src.mem.id, 501u);
  EXPECT_EQ(planned.plans[0].sizes.size(), 1u) << "adjacent segments of one pair merge";
  EXPECT_EQ(planned.plans[1].src.mem.id, 503u);
}

TEST(MoriIoEngine, FabricPlannerCarriesHostEndpointsThroughDeviceViews) {
  std::vector<char> host(3 * FakeHostViews::kPiece);
  FakeHostViews views(host.data(), 3, /*required=*/true);
  const std::string key = "local";  // borrowed by every builder below
  const TransferRef none;
  const auto local = TransferRef::HostBytes(host.data(), host.size());
  const auto peer = ExportableRef("peer", 2, 1 << 20, 1);

  // A pull that starts inside piece 0 and ends inside piece 2: one segment per
  // piece, each at its offset inside that piece's device view.
  auto pull = MakeFabricPlanBuilder(key, 0, none, /*fabric_strict=*/true, &views.api);
  pull->Add(MakeItem(peer, 500, local, 4000, 5000, 7));
  const auto pulled = pull->Finish();
  EXPECT_TRUE(pulled.rejected_tags.empty());
  ASSERT_EQ(pulled.plans.size(), 3u);
  const uint64_t want_dst[] = {4000, 0, 0}, want_src[] = {500, 596, 4692},
                 want_size[] = {96, 4096, 808};
  for (size_t i = 0; i < 3; ++i) {
    const auto& plan = pulled.plans[i];
    EXPECT_EQ(plan.dir, TransferDirection::kPull);
    EXPECT_EQ(plan.dst.mem.id, views.views[i]->ref.mem.id);
    EXPECT_EQ(plan.dst.loc, mori::io::MemoryLocationType::GPU);
    EXPECT_FALSE(plan.uses_bounce);
    ASSERT_EQ(plan.sizes.size(), 1u);
    EXPECT_EQ(plan.dst_offsets[0], want_dst[i]);
    EXPECT_EQ(plan.src_offsets[0], want_src[i]);
    EXPECT_EQ(plan.sizes[0], want_size[i]);
    EXPECT_EQ(plan.tags, (std::vector<size_t>{7}));
  }

  // A push from host memory names the view as the source; adjacent ranges in
  // one piece still merge into one segment.
  auto push = MakeFabricPlanBuilder(key, 0, none, true, &views.api);
  push->Add(MakeItem(local, 4096, peer, 0, 1000, 1));
  push->Add(MakeItem(local, 5096, peer, 1000, 1000, 1));
  const auto pushed = push->Finish();
  ASSERT_EQ(pushed.plans.size(), 1u);
  EXPECT_EQ(pushed.plans[0].dir, TransferDirection::kPush);
  EXPECT_EQ(pushed.plans[0].src.mem.id, views.views[1]->ref.mem.id);
  EXPECT_EQ(pushed.plans[0].src_offsets, (std::vector<size_t>{0}));
  EXPECT_EQ(pushed.plans[0].sizes, (std::vector<size_t>{2000}));

  // Consecutive items in one piece ask the engine once.
  views.lookups = 0;
  auto many = MakeFabricPlanBuilder(key, 0, none, true, &views.api);
  for (size_t i = 0; i < 8; ++i) many->Add(MakeItem(peer, i * 64, local, i * 100, 64, i));
  EXPECT_EQ(many->Finish().rejected_tags.size(), 0u);
  EXPECT_EQ(views.lookups, 1u);
}

TEST(MoriIoEngine, FabricPlannerRejectsOrFallsBackWhenTheFabricCannotCarryAPair) {
  std::vector<char> host(3 * FakeHostViews::kPiece);
  const std::string key = "local";  // borrowed by every builder below
  const TransferRef none;
  const auto peer = ExportableRef("peer", 2, 1 << 20, 1);
  const auto elsewhere = ExportableRef("peer", 3, 1 << 20, 2);  // another vPOD
  const auto local = TransferRef::HostBytes(host.data(), host.size());

  // Strict: the last piece is not registered, so an item reaching into it is
  // rejected whole and leaves nothing behind for the pieces it did resolve.
  FakeHostViews strict(host.data(), 2, /*required=*/true);
  auto builder = MakeFabricPlanBuilder(key, 0, none, true, &strict.api);
  builder->Add(MakeItem(peer, 0, local, 4096, 8192, 3));
  builder->Add(MakeItem(peer, 0, local, 0, 4096, 4));
  auto out = builder->Finish();
  EXPECT_EQ(out.rejected_tags, (std::vector<size_t>{3}));
  ASSERT_EQ(out.plans.size(), 1u);
  EXPECT_EQ(out.plans[0].tags, (std::vector<size_t>{4}));

  // Strict: memory the fabric cannot reach has no other way across, whether
  // the local end is host memory or a registered GPU buffer.
  builder = MakeFabricPlanBuilder(key, 0, none, true, &strict.api);
  builder->Add(MakeItem(local, 0, elsewhere, 0, 4096, 5));
  TransferRef gpu = LocalRegistered(host.data(), host.size(), 9);
  gpu.loc = gpu.mem.loc = mori::io::MemoryLocationType::GPU;
  gpu.mem.vpodId = 1;
  builder->Add(MakeItem(gpu, 0, elsewhere, 0, 4096, 6));
  builder->Add(MakeItem(gpu, 0, RemoteRef("peer", 4, 1 << 20), 0, 4096, 7));  // a peer's DRAM
  builder->Add(MakeItem(gpu, 0, peer, 0, 4096, 8));
  out = builder->Finish();
  EXPECT_EQ(out.rejected_tags, (std::vector<size_t>{5, 6, 7}));
  ASSERT_EQ(out.plans.size(), 1u);
  EXPECT_EQ(out.plans[0].tags, (std::vector<size_t>{8}));

  // The answer for one peer's memory does not carry over to the next one read
  // through the same view, whichever comes first.
  for (const bool reachable_first : {true, false}) {
    builder = MakeFabricPlanBuilder(key, 0, none, true, &strict.api);
    for (const bool reachable : {reachable_first, !reachable_first})
      builder->Add(MakeItem(local, 0, reachable ? peer : elsewhere, 0, 4096, reachable ? 1 : 2));
    out = builder->Finish();
    EXPECT_EQ(out.rejected_tags, (std::vector<size_t>{2}));
    ASSERT_EQ(out.plans.size(), 1u);
    EXPECT_EQ(out.plans[0].tags, (std::vector<size_t>{1}));
  }

  // With RDMA beside the fabric the same host endpoint keeps its registered
  // path to a peer the fabric cannot reach...
  FakeHostViews mixed(host.data(), 3, /*required=*/false);
  const auto registered = LocalRegistered(host.data(), host.size(), 1);
  builder = MakeFabricPlanBuilder(key, 0, none, /*fabric_strict=*/false, &mixed.api);
  builder->Add(MakeItem(registered, 0, elsewhere, 0, 4096, 6));
  out = builder->Finish();
  EXPECT_TRUE(out.rejected_tags.empty());
  ASSERT_EQ(out.plans.size(), 1u);
  EXPECT_EQ(out.plans[0].src.mem.id, 1u);
  EXPECT_EQ(out.plans[0].src.loc, mori::io::MemoryLocationType::CPU);

  // ...and takes the fabric to one it can.
  builder = MakeFabricPlanBuilder(key, 0, none, false, &mixed.api);
  builder->Add(MakeItem(registered, 0, peer, 0, 4096, 6));
  out = builder->Finish();
  ASSERT_EQ(out.plans.size(), 1u);
  EXPECT_EQ(out.plans[0].src.mem.id, mixed.views[0]->ref.mem.id);
}

TEST(MoriIoEngine, GroupsZeroCopyByEndpointsAndCapsSegments) {
  MoriIoEngine engine("local", mori::io::IOEngineConfig{}, /*bounce_bytes=*/0);
  std::vector<char> buf(1 << 16);
  TransferRef local = LocalRegistered(buf.data(), buf.size(), 1);
  // Same buffer id on two peers: two plans.
  TransferRef peer_a = RemoteRef("peer-a", 5, 1 << 16);
  TransferRef peer_b = RemoteRef("peer-b", 5, 1 << 16);
  // Sizes only; never dereferenced.
  TransferRef big_local = LocalRegistered(buf.data(), 8ULL << 30, 2);
  TransferRef big_peer = RemoteRef("peer-a", 6, 8ULL << 30);
  const std::vector<TransferItem> items{
      MakeItem(local, 0, peer_a, 0, 4096, 0),        // push to A
      MakeItem(local, 0, peer_b, 0, 4096, 1),        // push to B: its own plan
      MakeItem(local, 4096, peer_a, 4096, 4096, 2),  // adjacent: merges into A's plan
      MakeItem(peer_a, 0, local, 8192, 4096, 3),     // a pull: its own plan
      MakeItem(peer_a, 0, peer_b, 0, 4096, 4),       // both remote
      MakeItem(local, 0, local, 0, 4096, 5),         // both local
      MakeItem(big_local, 0, big_peer, 0, 3ULL << 30, 6),
      MakeItem(big_local, 3ULL << 30, big_peer, 3ULL << 30, 3ULL << 30, 7),
  };
  const TransferPlanSet planned = engine.Plan(items);
  EXPECT_EQ(std::vector<size_t>({4, 5}), planned.rejected_tags);
  ASSERT_EQ(4u, planned.plans.size());
  EXPECT_EQ(std::vector<size_t>({8192}), planned.plans[0].sizes);
  EXPECT_EQ(std::vector<size_t>({0, 2}), planned.plans[0].tags);
  EXPECT_EQ("peer-b", planned.plans[1].dst.mem.engineKey);
  EXPECT_TRUE(planned.plans[2].dir == TransferDirection::kPull);
  // Merged, 6 GiB would overflow ibv_sge.length.
  EXPECT_EQ(std::vector<size_t>({3ULL << 30, 3ULL << 30}), planned.plans[3].sizes);
  ExpectPlanContract(items, planned);
}

// Local loopback: a registered host buffer and a registered GPU buffer of this
// same engine.  Off, the pair is "both local" and rejected.  On, the GPU is the
// initiator: host -> GPU pulls into it, GPU -> host pushes out of it.
TEST(MoriIoEngine, LocalLoopbackMakesTheGpuTheInitiator) {
  MoriIoEngine engine("local", mori::io::IOEngineConfig{}, /*bounce_bytes=*/0);
  std::vector<char> host_buf(1 << 16), gpu_buf(1 << 16);
  TransferRef host = LocalRegistered(host_buf.data(), host_buf.size(), 1);
  TransferRef gpu = LocalRegistered(gpu_buf.data(), gpu_buf.size(), 2);
  gpu.loc = mori::io::MemoryLocationType::GPU;  // planning only; never dereferenced
  gpu.mem.loc = mori::io::MemoryLocationType::GPU;
  TransferRef gpu_other = gpu;
  gpu_other.mem.id = 3;
  // Two PEER buffers, one host and one GPU: both remote, so loopback must not flip them.
  TransferRef peer_host = RemoteRef("peer-a", 7, 1 << 16);
  TransferRef peer_gpu = RemoteRef("peer-a", 8, 1 << 16);
  peer_gpu.loc = mori::io::MemoryLocationType::GPU;
  const std::vector<TransferItem> items{
      MakeItem(host, 0, gpu, 0, 4096, 0),            // H2D: a pull
      MakeItem(host, 4096, gpu, 8192, 4096, 1),      // H2D, same pair: joins that plan
      MakeItem(gpu, 0, host, 16384, 4096, 2),        // D2H: a push
      MakeItem(gpu, 0, gpu_other, 0, 4096, 3),       // GPU <-> GPU: never ours
      MakeItem(host, 0, host, 4096, 4096, 4),        // host <-> host: never ours
      MakeItem(peer_host, 0, peer_gpu, 0, 4096, 5),  // both remote: never ours
  };

  const TransferPlanSet off = engine.Plan(items);
  EXPECT_EQ(6u, off.rejected_tags.size());
  EXPECT_TRUE(off.plans.empty());

  engine.SetLocalLoopback(true, /*min_item_bytes=*/0);
  const TransferPlanSet on = engine.Plan(items);
  EXPECT_EQ(std::vector<size_t>({3, 4, 5}), on.rejected_tags);
  ASSERT_EQ(2u, on.plans.size());
  EXPECT_TRUE(on.plans[0].dir == TransferDirection::kPull);
  EXPECT_EQ(std::vector<size_t>({0, 1}), on.plans[0].tags);
  EXPECT_EQ(std::vector<size_t>({0, 4096}), on.plans[0].src_offsets);  // host side
  EXPECT_EQ(std::vector<size_t>({0, 8192}), on.plans[0].dst_offsets);  // GPU side
  EXPECT_TRUE(on.plans[1].dir == TransferDirection::kPush);
  EXPECT_EQ(std::vector<size_t>({2}), on.plans[1].tags);
  ExpectPlanContract(items, on);
}

TEST(MoriIoEngine, StagesUnregisteredMemoryThroughTheBouncePool) {
  constexpr uint64_t kPool = 1 << 20;
  constexpr uint64_t kItem = 384 << 10;
  MoriIoEngine engine("local", mori::io::IOEngineConfig{}, kPool);
  std::vector<char> host(4 << 20), gpu_stub(4096);
  TransferRef unregistered = TransferRef::HostBytes(host.data(), host.size());
  TransferRef gpu = TransferRef::HostBytes(gpu_stub.data(), gpu_stub.size(),
                                           mori::io::MemoryLocationType::GPU, 0);
  TransferRef peer = RemoteRef("peer-a", 5, 4 << 20);
  const std::vector<TransferItem> items{
      MakeItem(unregistered, 0, peer, 0, kItem, 0),
      MakeItem(unregistered, kItem, peer, kItem, kItem, 1),          // same pool
      MakeItem(unregistered, 2 * kItem, peer, 2 * kItem, kItem, 2),  // pool full
      MakeItem(peer, 0, unregistered, 3 << 20, 4096, 3),             // a pull
      MakeItem(unregistered, 0, peer, 0, kPool + 1, 4),              // bigger than the pool
      MakeItem(gpu, 0, peer, 0, 4096, 5),                            // GPU: not stageable
  };
  const TransferPlanSet planned = engine.Plan(items);
  EXPECT_EQ(std::vector<size_t>({4, 5}), planned.rejected_tags);
  ASSERT_EQ(3u, planned.plans.size());
  const TransferPlan& first = planned.plans[0];
  EXPECT_TRUE(first.uses_bounce);
  EXPECT_EQ(std::vector<size_t>({2 * kItem}), first.sizes);  // pool offsets 0, kItem
  ASSERT_EQ(2u, first.bounce_copies.size());
  EXPECT_EQ(static_cast<void*>(host.data() + kItem), first.bounce_copies[1].host);
  EXPECT_EQ(std::vector<size_t>({2}), planned.plans[1].tags);
  EXPECT_TRUE(planned.plans[2].dir == TransferDirection::kPull);
  ExpectPlanContract(items, planned);

  // No pool: rejected.
  MoriIoEngine no_pool("local", mori::io::IOEngineConfig{}, /*bounce_bytes=*/0);
  EXPECT_EQ(std::vector<size_t>({0}), no_pool.Plan({items[0]}).rejected_tags);
}

// ---------------------------------------------------------------------------
//  CompositeTransferEngine
// ---------------------------------------------------------------------------

// Records what it was asked to do; claims exactly the pairs it is told to.
class SpyEngine final : public TransferEngine {
 public:
  explicit SpyEngine(bool claims_remote) : claims_remote_(claims_remote) {}

  const char* Name() const override { return "SpyEngine"; }

  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    ++registrations;
    TransferRef ref = TransferRef::HostBytes(base, size, loc, device);
    // Pretend to be a transport that also produces a mori-io registration.
    ref.mem.engineKey = "spy";
    ref.mem.id = next_id_++;
    ref.mem.size = size;
    return ref;
  }
  void Deregister(const TransferRef&) override { ++deregistrations; }

  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    ++asked;
    const bool any_remote = (src.host_ptr == nullptr) || (dst.host_ptr == nullptr);
    return claims_remote_ == any_remote;
  }

  // One plan for all items; Finish() records the count.
  class Builder final : public TransferPlanBuilder {
   public:
    explicit Builder(const SpyEngine& spy) : spy_(spy) {}
    void Add(const TransferItem& item) override {
      plan_.src = item.src;
      plan_.dst = item.dst;
      plan_.sizes.push_back(item.size);
      plan_.src_offsets.push_back(item.src_offset);
      plan_.dst_offsets.push_back(item.dst_offset);
      plan_.tags.push_back(item.tag);
    }
    TransferPlanSet Finish() override {
      spy_.planned_batches.push_back(plan_.sizes.size());
      TransferPlanSet out;
      if (!plan_.sizes.empty()) out.plans.push_back(std::move(plan_));
      return out;
    }

   private:
    const SpyEngine& spy_;
    TransferPlan plan_;
  };
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t) const override {
    return std::make_unique<Builder>(*this);
  }

  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    submitted += plans.size();
    return nullptr;  // "posted nothing" — the composite must fail these tags
  }

  int registrations = 0;
  int deregistrations = 0;
  size_t submitted = 0;
  mutable size_t asked = 0;
  mutable std::vector<size_t> planned_batches;

 private:
  bool claims_remote_;
  mori::io::MemoryUniqueId next_id_ = 1;
};

TEST(CompositeTransferEngine, RegistrationFansOutAndMergesHandles) {
  auto composite = std::make_unique<CompositeTransferEngine>();
  // LocalCopyEngine contributes only a host pointer; the spy contributes a
  // mori-io registration.  A merged ref must carry BOTH — that is the whole
  // reason TransferRef is a struct of per-transport handles and not a variant.
  composite->AddEngine(std::make_unique<LocalCopyEngine>());
  auto spy_owned = std::make_unique<SpyEngine>(/*claims_remote=*/true);
  SpyEngine* spy = spy_owned.get();
  composite->AddEngine(std::move(spy_owned));

  std::vector<char> buf(256, 'z');
  TransferRef ref =
      composite->RegisterMemory(buf.data(), buf.size(), mori::io::MemoryLocationType::CPU, -1);
  EXPECT_EQ(1, spy->registrations);
  EXPECT_TRUE(ref.HasHostPtr());
  EXPECT_EQ(buf.data(), ref.host_ptr);
  EXPECT_TRUE(ref.HasMemoryDesc());
  EXPECT_EQ("spy", ref.mem.engineKey);

  composite->Deregister(ref);
  EXPECT_EQ(1, spy->deregistrations);
}

TEST(CompositeTransferEngine, SelectsPerPairAndPlansOncePerEngine) {
  auto composite = std::make_unique<CompositeTransferEngine>();
  composite->AddEngine(std::make_unique<LocalCopyEngine>());
  auto spy_owned = std::make_unique<SpyEngine>(/*claims_remote=*/true);
  SpyEngine* spy = spy_owned.get();
  composite->AddEngine(std::move(spy_owned));

  std::vector<char> src(2048, 'q'), dst(2048, 0);
  TransferRef s = TransferRef::HostBytes(src.data(), src.size());
  TransferRef d = TransferRef::HostBytes(dst.data(), dst.size());
  TransferRef remote = RemoteRef("peer", /*id=*/3, 2048);

  std::vector<TransferItem> items{
      MakeItem(s, 0, d, 0, 512, 0),         // local -> local: LocalCopyEngine
      MakeItem(s, 512, remote, 0, 512, 1),  // local -> remote: SpyEngine
      MakeItem(s, 1024, d, 1024, 512, 2),   // local -> local
  };

  TransferPlanSet planned = composite->Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  // Each engine gets ONE builder per call, fed all of its items.
  ASSERT_EQ(1u, spy->planned_batches.size());
  EXPECT_EQ(1u, spy->planned_batches[0]);
  // Every plan is tagged with the engine that produced it.
  ASSERT_FALSE(planned.plans.empty());
  for (const auto& plan : planned.plans) EXPECT_NE(nullptr, plan.engine);
}

// A block goes to a peer as hundreds of pieces between the same two
// registrations. The engines are asked about the pair, not about every piece:
// their answer can cost a lock that all threads planning a copy share.
TEST(CompositeTransferEngine, AsksTheEnginesOncePerPairOfEndpoints) {
  CompositeTransferEngine composite;
  auto local_owned = std::make_unique<SpyEngine>(/*claims_remote=*/false);
  auto remote_owned = std::make_unique<SpyEngine>(/*claims_remote=*/true);
  SpyEngine* local = local_owned.get();
  SpyEngine* remote = remote_owned.get();
  composite.AddEngine(std::move(local_owned));
  composite.AddEngine(std::move(remote_owned));

  std::vector<char> a(1 << 20), b(1 << 20);
  const auto host = TransferRef::HostBytes(a.data(), a.size());
  const auto other_host = TransferRef::HostBytes(b.data(), b.size());
  auto peer = [](const char* key, mori::io::MemoryUniqueId id) {
    mori::io::MemoryDesc desc;
    desc.engineKey = key;
    desc.id = id;
    desc.size = 1 << 20;
    desc.loc = mori::io::MemoryLocationType::GPU;
    desc.deviceId = 0;
    return TransferRef::Remote(desc);
  };
  const auto pool = peer("reader", 1);
  const auto other_pool = peer("reader", 2);
  const auto other_reader = peer("another", 1);  // ids are per engine, so this one repeats

  std::vector<TransferItem> items;
  size_t tag = 0;
  const auto pieces = [&](const TransferRef& src, const TransferRef& dst, size_t size, size_t n) {
    for (size_t i = 0; i < n; ++i)
      items.push_back(MakeItem(src, i * size, dst, i * size, size, tag));
    ++tag;
  };
  pieces(host, pool, 1024, 360);                // tag 0
  pieces(host, pool, 1024, 360);                // tag 1: the next block of the same pair
  pieces(host, other_host, 1024, 100);          // tag 2: a local copy in between
  pieces(host, other_pool, 1024, 100);          // tag 3
  pieces(host, other_reader, 1024, 100);        // tag 4
  pieces(host, other_reader, 2048, 100);        // tag 5: a size is asked about too
  pieces(other_host, other_reader, 2048, 100);  // tag 6
  const TransferPlanSet planned = composite.Plan(items);

  EXPECT_TRUE(planned.rejected_tags.empty());
  ExpectPlanContract(items, planned);
  std::map<size_t, std::set<const TransferEngine*>> by_tag;
  for (const auto& plan : planned.plans) {
    for (size_t t : plan.tags) by_tag[t].insert(plan.engine);
  }
  ASSERT_EQ(7u, by_tag.size());
  for (const auto& [t, engines] : by_tag) {
    ASSERT_EQ(1u, engines.size()) << "tag " << t;
    EXPECT_EQ(t == 2 ? local : remote, *engines.begin()) << "tag " << t;
  }
  EXPECT_EQ(6u, local->asked);  // one question for each change of the pair or the size
  EXPECT_EQ(5u, remote->asked);
}

// The answer is kept for the pair it was given for: a pair nobody carries does
// not take the next one down with it, nor the other way round.
TEST(CompositeTransferEngine, ARejectedPairLeavesTheOthersAlone) {
  CompositeTransferEngine composite;
  composite.AddEngine(std::make_unique<SpyEngine>(/*claims_remote=*/true));
  std::vector<char> a(4096), b(4096);
  const auto host = TransferRef::HostBytes(a.data(), a.size());
  const auto other_host = TransferRef::HostBytes(b.data(), b.size());
  mori::io::MemoryDesc desc;
  desc.engineKey = "reader";
  desc.id = 1;
  desc.size = 4096;
  const auto pool = TransferRef::Remote(desc);
  const TransferPlanSet planned = composite.Plan({
      MakeItem(host, 0, other_host, 0, 64, 0),
      MakeItem(host, 64, other_host, 64, 64, 0),
      MakeItem(host, 0, pool, 0, 64, 1),
      MakeItem(host, 64, pool, 64, 64, 1),
      MakeItem(host, 0, other_host, 0, 64, 2),
  });
  EXPECT_EQ(std::vector<size_t>({0, 0, 2}), planned.rejected_tags);
  ASSERT_EQ(1u, planned.plans.size());
  EXPECT_EQ(std::vector<size_t>({1, 1}), planned.plans[0].tags);
}

// An engine behind the copy engine that only takes large local items, the way
// MoriIoEngine's loopback does.
class FloorEngine final : public TransferEngine {
 public:
  explicit FloorEngine(uint64_t floor) : floor_(floor) {}
  const char* Name() const override { return "FloorEngine"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return TransferRef::HostBytes(base, size, loc, device);
  }
  void Deregister(const TransferRef&) override {}
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return src.HasMemoryDesc() && dst.HasMemoryDesc();
  }
  bool CanHandleSized(const TransferRef& src, const TransferRef& dst,
                      uint64_t item_bytes) const override {
    return CanHandle(src, dst) && item_bytes >= floor_;
  }
  class Builder final : public TransferPlanBuilder {
   public:
    void Add(const TransferItem& item) override {
      if (plan_.sizes.empty()) {
        plan_.src = item.src;
        plan_.dst = item.dst;
      }
      plan_.sizes.push_back(item.size);
      plan_.src_offsets.push_back(item.src_offset);
      plan_.dst_offsets.push_back(item.dst_offset);
      plan_.tags.push_back(item.tag);
    }
    TransferPlanSet Finish() override {
      TransferPlanSet out;
      if (!plan_.sizes.empty()) out.plans.push_back(std::move(plan_));
      return out;
    }

   private:
    TransferPlan plan_;
  };
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t) const override {
    return std::make_unique<Builder>();
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan>) override { return nullptr; }

 private:
  uint64_t floor_;
};

// The composite asks every engine about the item's size, so one batch can split
// across two engines by fragment size: small items to the copy engine, large to
// the NIC.  Without the size (CanHandle) the first engine still wins.
TEST(CompositeTransferEngine, RoutesALocalPairBySizeWhenAnEngineSetsAFloor) {
  constexpr uint64_t kFloor = 32 << 10;
  CompositeTransferEngine composite;
  auto hbm_owned = std::make_unique<HbmCopyEngine>();
  hbm_owned->YieldRegisteredHostGpuPairs(true, kFloor);
  HbmCopyEngine* hbm = hbm_owned.get();
  composite.AddEngine(std::move(hbm_owned));
  auto nic_owned = std::make_unique<FloorEngine>(kFloor);
  FloorEngine* nic = nic_owned.get();
  composite.AddEngine(std::move(nic_owned));

  std::vector<char> a(1 << 20), b(1 << 20);
  auto registered = [](TransferRef ref, mori::io::MemoryUniqueId id) {
    ref.mem.engineKey = "local";
    ref.mem.id = id;
    ref.mem.size = ref.size;
    ref.mem.loc = ref.loc;
    return ref;
  };
  const auto host = registered(TransferRef::HostBytes(a.data(), a.size()), 1);
  const auto gpu = registered(
      TransferRef::HostBytes(b.data(), b.size(), mori::io::MemoryLocationType::GPU, 0), 2);

  EXPECT_EQ(hbm, composite.SelectEngine(host, gpu));  // size unknown: first match
  EXPECT_EQ(hbm, composite.SelectEngine(host, gpu, kFloor - 1));
  EXPECT_EQ(nic, composite.SelectEngine(host, gpu, kFloor));
  EXPECT_EQ(nic, composite.SelectEngine(gpu, host, 1 << 20));

  std::vector<TransferItem> items{
      MakeItem(host, 0, gpu, 0, 4096, 0),
      MakeItem(host, 65536, gpu, 65536, kFloor, 1),
      MakeItem(host, 8192, gpu, 8192, kFloor - 1, 2),
  };
  const TransferPlanSet planned = composite.Plan(items);
  EXPECT_TRUE(planned.rejected_tags.empty());
  ExpectPlanContract(items, planned);
  size_t on_hbm = 0, on_nic = 0;
  for (const auto& plan : planned.plans) {
    ASSERT_TRUE(plan.engine == hbm || plan.engine == nic);
    (plan.engine == hbm ? on_hbm : on_nic) += plan.tags.size();
    if (plan.engine == nic) EXPECT_EQ(std::vector<size_t>({1}), plan.tags);
  }
  EXPECT_EQ(2u, on_hbm);
  EXPECT_EQ(1u, on_nic);
}

// Two floors that do not meet: the copy engine yields from 4 KiB up, the NIC
// takes from 64 KiB up, so nothing claims an 8 KiB item.  A yield says "someone
// behind me takes this", and when no one does the item must still be carried by
// an engine that can, not failed.
TEST(CompositeTransferEngine, FallsBackToAnEngineThatCanCarryTheSizeNobodyClaimed) {
  CompositeTransferEngine composite;
  auto hbm_owned = std::make_unique<HbmCopyEngine>();
  hbm_owned->YieldRegisteredHostGpuPairs(true, /*min_item_bytes=*/4 << 10);
  HbmCopyEngine* hbm = hbm_owned.get();
  composite.AddEngine(std::move(hbm_owned));
  composite.AddEngine(std::make_unique<FloorEngine>(/*floor=*/64 << 10));

  std::vector<char> a(1 << 20), b(1 << 20);
  auto registered = [](TransferRef ref, mori::io::MemoryUniqueId id) {
    ref.mem.engineKey = "local";
    ref.mem.id = id;
    ref.mem.size = ref.size;
    ref.mem.loc = ref.loc;
    return ref;
  };
  const auto host = registered(TransferRef::HostBytes(a.data(), a.size()), 1);
  const auto gpu = registered(
      TransferRef::HostBytes(b.data(), b.size(), mori::io::MemoryLocationType::GPU, 0), 2);

  EXPECT_EQ(nullptr, composite.SelectEngine(host, gpu, 8 << 10));  // the gap itself

  const TransferPlanSet planned = composite.Plan({MakeItem(host, 0, gpu, 0, 8 << 10, 7)});
  EXPECT_TRUE(planned.rejected_tags.empty());
  ASSERT_EQ(1u, planned.plans.size());
  EXPECT_EQ(hbm, planned.plans[0].engine);
  EXPECT_EQ(std::vector<size_t>({7}), planned.plans[0].tags);
}

TEST(CompositeTransferEngine, BuilderGroupsHbmAndBatchesOtherEngines) {
  CompositeTransferEngine composite;
  auto hbm = std::make_unique<HbmCopyEngine>();
  auto* hbm_ptr = hbm.get();
  composite.AddEngine(std::move(hbm));
  composite.AddEngine(std::make_unique<LocalCopyEngine>());
  auto spy_owned = std::make_unique<SpyEngine>(/*claims_remote=*/true);
  auto* spy = spy_owned.get();
  composite.AddEngine(std::move(spy_owned));
  std::vector<char> src(64, 'x'), dst(64, 0), gpu_bytes(64, 0);
  auto host = TransferRef::HostBytes(src.data(), src.size());
  auto cpu = TransferRef::HostBytes(dst.data(), dst.size());
  auto gpu = TransferRef::HostBytes(gpu_bytes.data(), gpu_bytes.size(),
                                    mori::io::MemoryLocationType::GPU, 0);
  auto remote = RemoteRef("peer", 3, 64);
  const std::vector<TransferItem> items{
      MakeItem(host, 0, gpu, 0, 4, 10),     MakeItem(host, 0, cpu, 0, 4, 20),
      MakeItem(host, 8, remote, 0, 4, 30),  MakeItem(host, 4, gpu, 4, 4, 11),
      MakeItem(host, 12, remote, 4, 4, 31), MakeItem(host, 64, gpu, 0, 1, 40),
  };
  auto builder = composite.CreatePlanBuilder();
  for (const auto& item : items) builder->Add(item);
  auto planned = builder->Finish();
  EXPECT_EQ(std::vector<size_t>({40}), planned.rejected_tags);
  EXPECT_EQ(std::vector<size_t>({2}), spy->planned_batches);
  ASSERT_EQ(3u, planned.plans.size());
  // Engines in first-seen order.
  EXPECT_EQ(hbm_ptr, planned.plans[0].engine);
  EXPECT_EQ(std::vector<size_t>({8}), planned.plans[0].sizes);
  EXPECT_EQ(std::vector<size_t>({10, 11}), planned.plans[0].tags);
  EXPECT_EQ(spy, planned.plans[2].engine);
  for (const auto& plan : planned.plans) EXPECT_NE(nullptr, plan.engine);
  EXPECT_EQ(0u, spy->submitted);
  EXPECT_EQ(std::vector<char>(64, 0), dst);
  ExpectPlanContract(items, planned);
}

TEST(CompositeTransferEngine, RejectsAPairNoEngineClaims) {
  auto composite = std::make_unique<CompositeTransferEngine>();
  composite->AddEngine(std::make_unique<LocalCopyEngine>());

  std::vector<char> src(512, 'r');
  TransferRef s = TransferRef::HostBytes(src.data(), src.size());
  TransferRef remote = RemoteRef("peer", /*id=*/9, 512);

  std::vector<TransferItem> items{MakeItem(s, 0, remote, 0, 512, 42)};
  TransferPlanSet planned = composite->Plan(items);
  EXPECT_TRUE(planned.plans.empty());
  EXPECT_EQ(std::vector<size_t>({42}), planned.rejected_tags);
}

TEST(CompositeTransferEngine, FailsTagsWhenASubEngineSubmitsNothing) {
  // A sub-engine that posts nothing must not silently drop keys: the caller
  // would wait for a completion that never comes and report success.
  auto composite = std::make_unique<CompositeTransferEngine>();
  auto spy_owned = std::make_unique<SpyEngine>(/*claims_remote=*/true);
  composite->AddEngine(std::move(spy_owned));

  std::vector<char> src(512, 'r');
  TransferRef s = TransferRef::HostBytes(src.data(), src.size());
  TransferRef remote = RemoteRef("peer", /*id=*/9, 512);

  std::vector<size_t> failed;
  EXPECT_FALSE(composite->Transfer({MakeItem(s, 0, remote, 0, 512, 5)}, &failed));
  EXPECT_EQ(std::vector<size_t>({5}), failed);
}

// ---------------------------------------------------------------------------
//  mori_umbp_transfer_seconds_total: Submit to settled
// ---------------------------------------------------------------------------

// A LocalCopyEngine that takes a known time in Submit and in Wait, so the
// composite's in-flight accounting can be checked against it.  A synchronous
// engine (HbmCopyEngine, LocalCopyEngine) spends all of it in Submit.
class TimedHostCopy final : public TransferEngine {
 public:
  TimedHostCopy(std::chrono::milliseconds in_submit, std::chrono::milliseconds in_wait)
      : in_submit_(in_submit), in_wait_(in_wait) {}
  const char* Name() const override { return "TimedHostCopy"; }
  TransferRef RegisterMemory(void* base, size_t size, mori::io::MemoryLocationType loc,
                             int device) override {
    return copy_.RegisterMemory(base, size, loc, device);
  }
  void Deregister(const TransferRef& ref) override { copy_.Deregister(ref); }
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return copy_.CanHandle(src, dst);
  }
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t expected_items) const override {
    return copy_.CreatePlanBuilder(expected_items);
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan> plans) override {
    std::this_thread::sleep_for(in_submit_);
    class DelayedHandle final : public TransferHandle {
     public:
      DelayedHandle(std::unique_ptr<TransferHandle> inner, std::chrono::milliseconds delay)
          : inner_(std::move(inner)), delay_(delay) {}
      void Wait(std::vector<TransferFailure>* failures) override {
        std::this_thread::sleep_for(delay_);
        inner_->Wait(failures);
      }

     private:
      std::unique_ptr<TransferHandle> inner_;
      std::chrono::milliseconds delay_;
    };
    return std::make_unique<DelayedHandle>(copy_.Submit(std::move(plans)), in_wait_);
  }

 private:
  LocalCopyEngine copy_;
  std::chrono::milliseconds in_submit_;
  std::chrono::milliseconds in_wait_;
};

// Label lookup by name: SampleMetrics() is free to order a sample's labels
// however it likes, so nothing here may depend on their position.
const std::string* LabelValue(const MetricLabels& labels, const char* key) {
  for (const std::pair<std::string, std::string>& kv : labels) {
    if (kv.first == key) {
      return &kv.second;
    }
  }
  return nullptr;
}

bool IsTransferSeconds(const MetricSample& s) {
  return std::string(s.name) == MORI_UMBP_METRIC_TRANSFER_SECONDS_TOTAL;
}

// True for the one series these tests charge: the TimedHostCopy engine carrying
// a host-to-host copy, which the composite labels direction="local".
bool IsTimedLocal(const MetricSample& s) {
  const std::string* engine = LabelValue(s.labels, "engine");
  const std::string* direction = LabelValue(s.labels, "direction");
  return engine != nullptr && *engine == "TimedHostCopy" && direction != nullptr &&
         *direction == "local";
}

// Seconds charged to engine="TimedHostCopy", direction="local" only.  Summing
// every series instead would let a double-charge on one series cancel against
// time that went missing from another.
double TimedLocalSeconds(const CompositeTransferEngine& engine) {
  double seconds = 0;
  for (const MetricSample& s : engine.SampleMetrics()) {
    if (IsTransferSeconds(s) && IsTimedLocal(s)) {
      seconds += static_cast<double>(s.value) * s.scale;
    }
  }
  return seconds;
}

// Seconds charged to any OTHER (engine, direction) of the same metric.  The
// filter above is only safe if this stays zero: on its own it would hide time
// booked to the wrong direction rather than catch it.
double OtherTransferSeconds(const CompositeTransferEngine& engine) {
  double seconds = 0;
  for (const MetricSample& s : engine.SampleMetrics()) {
    if (IsTransferSeconds(s) && !IsTimedLocal(s)) {
      seconds += static_cast<double>(s.value) * s.scale;
    }
  }
  return seconds;
}

// Copies 4 KiB through a TimedHostCopy and checks the bytes landed and that
// the charged time covers everything between Submit and the end of Wait.
void ExpectSubmitToSettledSeconds(std::chrono::milliseconds in_submit,
                                  std::chrono::milliseconds in_wait) {
  CompositeTransferEngine composite;
  composite.AddEngine(std::make_unique<TimedHostCopy>(in_submit, in_wait));

  std::vector<char> src(4096, 'v');
  std::vector<char> dst(4096, 0);
  TransferRef s = TransferRef::HostBytes(src.data(), src.size());
  TransferRef d = TransferRef::HostBytes(dst.data(), dst.size());
  TransferPlanSet planned = composite.Plan({MakeItem(s, 0, d, 0, src.size(), 1)});
  ASSERT_EQ(1u, planned.plans.size());

  const auto start = std::chrono::steady_clock::now();
  auto handle = composite.Submit(std::move(planned.plans));
  ASSERT_NE(nullptr, handle);
  std::vector<TransferFailure> failures;
  handle->Wait(&failures);
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

  EXPECT_TRUE(failures.empty());
  EXPECT_EQ(src, dst);
  const double seconds = TimedLocalSeconds(composite);
  const double floor = std::chrono::duration<double>(in_submit + in_wait).count();
  EXPECT_GE(seconds, floor) << "in_submit=" << in_submit.count() << "ms in_wait=" << in_wait.count()
                            << "ms";
  // Upper bound against the wall clock measured around Submit..Wait, which
  // catches an interval charged twice or charged from too early a start.  It
  // holds because this test drives a single engine and a single FanOutHandle
  // entry, so the accumulated seconds cannot exceed the wall time around Submit
  // through Wait; with overlapping handles they can, which is why the metric's
  // HELP says overlapping handles count separately.
  EXPECT_LE(seconds, elapsed) << "in_submit=" << in_submit.count()
                              << "ms in_wait=" << in_wait.count() << "ms";
  // The filter above only proves something if no time landed elsewhere: without
  // this, time booked to the wrong engine or direction would be filtered out
  // and silently pass.
  EXPECT_EQ(0.0, OtherTransferSeconds(composite));

  // A drained handle is a no-op: a second Wait must not charge time again.
  handle->Wait(&failures);
  EXPECT_EQ(seconds, TimedLocalSeconds(composite));
  EXPECT_EQ(0.0, OtherTransferSeconds(composite));
}

TEST(CompositeTransferEngine, TransferSecondsCountTimeSpentInSubmit) {
  // The HbmCopyEngine case: the copy is done before Submit returns.
  ExpectSubmitToSettledSeconds(std::chrono::milliseconds(20), std::chrono::milliseconds(0));
}

TEST(CompositeTransferEngine, TransferSecondsCountTimeSpentInWait) {
  // The MoriIoEngine case: Submit posts, Wait blocks on completion.
  ExpectSubmitToSettledSeconds(std::chrono::milliseconds(0), std::chrono::milliseconds(20));
}

TEST(CompositeTransferEngine, TransferSecondsCountSubmitAndWaitTogether) {
  ExpectSubmitToSettledSeconds(std::chrono::milliseconds(10), std::chrono::milliseconds(10));
}

// ---------------------------------------------------------------------------
//  File endpoints (GdsEngine's shape, without HIP)
// ---------------------------------------------------------------------------

// Stands in for GdsEngine: the only engine that registers and claims files.
class FakeFileEngine final : public TransferEngine {
 public:
  const char* Name() const override { return "FakeFileEngine"; }
  TransferRef RegisterMemory(void*, size_t, mori::io::MemoryLocationType, int) override {
    return TransferRef{};  // not a memory engine
  }
  TransferRef RegisterFile(int fd, uint64_t offset, uint64_t size) override {
    ++file_registrations;
    return TransferRef::File(fd, offset, size, reinterpret_cast<void*>(0xF11E));
  }
  void Deregister(const TransferRef& ref) override {
    if (ref.IsFile()) ++file_deregistrations;
  }
  bool CanHandle(const TransferRef& src, const TransferRef& dst) const override {
    return src.IsFile() && dst.loc == mori::io::MemoryLocationType::GPU;
  }
  // Plans nothing: only registration and selection are tested.
  class NoPlans final : public TransferPlanBuilder {
   public:
    void Add(const TransferItem&) override {}
    TransferPlanSet Finish() override { return {}; }
  };
  std::unique_ptr<TransferPlanBuilder> CreatePlanBuilder(size_t) const override {
    return std::make_unique<NoPlans>();
  }
  std::unique_ptr<TransferHandle> Submit(std::vector<TransferPlan>) override { return nullptr; }

  int file_registrations = 0;
  int file_deregistrations = 0;
};

TEST(TransferRef, FileEndpointIsValidAndIgnoredByMemoryEngines) {
  TransferRef f = TransferRef::File(/*fd=*/7, /*offset=*/4096, /*n=*/65536);
  EXPECT_TRUE(f.IsFile());
  EXPECT_TRUE(f.Valid());
  EXPECT_FALSE(f.HasHostPtr());
  EXPECT_FALSE(f.HasMemoryDesc());
  EXPECT_EQ(7, f.file_fd);
  EXPECT_EQ(4096u, f.file_offset);
  EXPECT_EQ(65536u, f.size);

  // A memory engine never claims a file endpoint, so per-pair selection leaves
  // it for the file engine.
  LocalCopyEngine mem;
  std::vector<char> stub(64);
  TransferRef gpu =
      TransferRef::HostBytes(stub.data(), stub.size(), mori::io::MemoryLocationType::GPU, 0);
  EXPECT_FALSE(mem.CanHandle(f, gpu));
}

TEST(CompositeTransferEngine, RegisterFileFansOutToTheFileEngine) {
  auto composite = std::make_unique<CompositeTransferEngine>();
  composite->AddEngine(std::make_unique<LocalCopyEngine>());
  auto file_owned = std::make_unique<FakeFileEngine>();
  FakeFileEngine* file = file_owned.get();
  composite->AddEngine(std::move(file_owned));

  TransferRef ref = composite->RegisterFile(/*fd=*/9, /*offset=*/8192, /*size=*/4096);
  EXPECT_EQ(1, file->file_registrations);
  ASSERT_TRUE(ref.IsFile());
  EXPECT_EQ(9, ref.file_fd);
  EXPECT_EQ(8192u, ref.file_offset);
  EXPECT_EQ(reinterpret_cast<void*>(0xF11E), ref.gds_handle);

  composite->Deregister(ref);
  EXPECT_EQ(1, file->file_deregistrations);
}

TEST(CompositeTransferEngine, RegisterFileIsInvalidWithoutAFileEngine) {
  auto composite = std::make_unique<CompositeTransferEngine>();
  composite->AddEngine(std::make_unique<LocalCopyEngine>());
  TransferRef ref = composite->RegisterFile(/*fd=*/3, /*offset=*/0, /*size=*/4096);
  EXPECT_FALSE(ref.IsFile());
  EXPECT_FALSE(ref.Valid());
}

// Scattered pages with an unaligned tail go to a file range and back, direct
// where the filesystem allows it; the tail's on-disk padding is zeroed.
TEST(PosixEngine, RoundTripsScatteredPagesThroughAFile) {
  constexpr size_t kPage = 4096;
  constexpr size_t kValue = 2 * kPage + 100;
  const std::string path = ::testing::TempDir() + "/umbp_posix_engine.bin";
  for (int flags : {O_DIRECT, 0}) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | flags, 0644);
    if (fd < 0) continue;  // no O_DIRECT here
    CompositeTransferEngine composite;
    composite.AddEngine(std::make_unique<LocalCopyEngine>());
    composite.AddEngine(std::make_unique<PosixEngine>());

    AlignedBuffer dram(4 * kPage);
    for (size_t i = 0; i < dram.size(); ++i) dram.data()[i] = static_cast<char>(i * 7 + 1);
    const TransferRef mem = TransferRef::HostBytes(dram.data(), dram.size());
    const TransferRef file = TransferRef::File(fd, kPage, 3 * kPage);
    EXPECT_STREQ("PosixEngine", composite.SelectEngine(mem, file)->Name());
    EXPECT_STREQ("PosixEngine", composite.SelectEngine(file, mem)->Name());

    // The value lives in pages {2, 0, 3}; it reads back into pages {1, 3, 0}.
    const size_t from[] = {2, 0, 3};
    const size_t to[] = {1, 3, 0};
    std::vector<TransferItem> put, get;
    for (size_t i = 0; i < 3; ++i) {
      const size_t n = std::min(kPage, kValue - i * kPage);
      put.push_back(MakeItem(mem, from[i] * kPage, file, i * kPage, n, i));
      get.push_back(MakeItem(file, i * kPage, mem, to[i] * kPage, n, i));
    }
    std::vector<char> want(kValue);
    for (size_t i = 0; i < 3; ++i) {
      std::memcpy(want.data() + i * kPage, dram.data() + from[i] * kPage,
                  std::min(kPage, kValue - i * kPage));
    }
    ASSERT_TRUE(composite.Transfer(put, nullptr));
    std::memset(dram.data(), 0, dram.size());
    ASSERT_TRUE(composite.Transfer(get, nullptr));
    for (size_t i = 0; i < 3; ++i) {
      const size_t n = std::min(kPage, kValue - i * kPage);
      EXPECT_EQ(0, std::memcmp(want.data() + i * kPage, dram.data() + to[i] * kPage, n));
    }

    AlignedBuffer tail(kPage);
    ASSERT_EQ(static_cast<ssize_t>(kPage), ::pread(fd, tail.data(), kPage, 3 * kPage));
    EXPECT_EQ(std::string(kPage - 100, '\0'), std::string(tail.data() + 100, kPage - 100));
    ::close(fd);
  }
  ::unlink(path.c_str());
}

// A read that runs past the end of the file fails with EIO, not with whatever
// errno was left from before.
TEST(PosixEngine, AReadPastTheEndOfTheFileFailsWithEio) {
  constexpr size_t kPage = 4096;
  const std::string path = ::testing::TempDir() + "/umbp_posix_engine_eof.bin";
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  ASSERT_GE(fd, 0);
  const std::vector<char> page(kPage, 'x');
  ASSERT_EQ(static_cast<ssize_t>(kPage), ::pwrite(fd, page.data(), kPage, 0));

  std::vector<char> dst(2 * kPage);
  const TransferRef file = TransferRef::File(fd, 0, 2 * kPage);
  const TransferRef mem = TransferRef::HostBytes(dst.data(), dst.size());
  PosixEngine engine;
  auto planned = engine.Plan({MakeItem(file, 0, mem, 0, 2 * kPage, 7)});
  ASSERT_TRUE(planned.rejected_tags.empty());
  errno = 0;
  std::vector<TransferFailure> failures;
  if (auto handle = engine.Submit(std::move(planned.plans))) handle->Wait(&failures);
  ASSERT_EQ(1u, failures.size());
  EXPECT_EQ(static_cast<uint32_t>(EIO), failures[0].code);
  ::close(fd);
  ::unlink(path.c_str());
}

TEST(CompositeTransferEngine, SelectsTheFileEngineForAFileToGpuPair) {
  auto composite = std::make_unique<CompositeTransferEngine>();
  composite->AddEngine(std::make_unique<LocalCopyEngine>());
  composite->AddEngine(std::make_unique<FakeFileEngine>());

  TransferRef src =
      TransferRef::File(/*fd=*/5, /*offset=*/0, /*n=*/4096, reinterpret_cast<void*>(0x1));
  std::vector<char> gpu(4096);
  TransferRef dst =
      TransferRef::HostBytes(gpu.data(), gpu.size(), mori::io::MemoryLocationType::GPU, 0);
  TransferEngine* sel = composite->SelectEngine(src, dst);
  ASSERT_NE(nullptr, sel);
  EXPECT_STREQ("FakeFileEngine", sel->Name());
}

}  // namespace
}  // namespace mori::umbp
