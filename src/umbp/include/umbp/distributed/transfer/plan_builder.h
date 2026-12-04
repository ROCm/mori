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
#pragma once

// Shared pieces for TransferPlanBuilders; the rules are on TransferPlanBuilder.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {

// [base, base + len) ends exactly at `next`, without overflow.
inline bool AdjacentNoOverflow(size_t base, size_t len, size_t next) {
  return len <= std::numeric_limits<size_t>::max() - base && base + len == next;
}

// [offset, offset + size) fits in `capacity` bytes.
inline bool RangeFits(uint64_t offset, uint64_t size, uint64_t capacity) {
  return size <= capacity && offset <= capacity - size;
}

// Both of `item`'s ranges fit their buffers.
inline bool ItemInBounds(const TransferItem& item) {
  return RangeFits(item.src_offset, item.size, item.src.size) &&
         RangeFits(item.dst_offset, item.size, item.dst.size);
}

inline size_t HashCombine(size_t seed, size_t value) {
  return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
}

// An empty plan between `item`'s endpoints.
inline TransferPlan PlanBetween(const TransferItem& item, TransferDirection dir) {
  TransferPlan plan;
  plan.src = item.src;
  plan.dst = item.dst;
  plan.dir = dir;
  return plan;
}

// Appends a segment, extending the last one when both sides are contiguous,
// `merge` allows it and the result stays <= max_merged; adds `tag` once.
inline void AppendSegment(TransferPlan* plan, size_t src_off, size_t dst_off, size_t size,
                          size_t tag, bool merge = true,
                          size_t max_merged = std::numeric_limits<size_t>::max()) {
  const bool extend = merge && !plan->sizes.empty() &&
                      AdjacentNoOverflow(plan->src_offsets.back(), plan->sizes.back(), src_off) &&
                      AdjacentNoOverflow(plan->dst_offsets.back(), plan->sizes.back(), dst_off) &&
                      size <= max_merged && plan->sizes.back() <= max_merged - size;
  if (extend) {
    plan->sizes.back() += size;
  } else {
    plan->src_offsets.push_back(src_off);
    plan->dst_offsets.push_back(dst_off);
    plan->sizes.push_back(size);
  }
  if (plan->tags.empty() || plan->tags.back() != tag) plan->tags.push_back(tag);
}

// File CPU I/O groups by memory/file range; GDS keeps one plan per GPU destination.
template <typename Engine>
class FilePlanBuilder final : public TransferPlanBuilder {
 public:
  FilePlanBuilder(const Engine& engine, size_t expected_items) : engine_(engine) {
    out_.plans.reserve(expected_items);
  }
  void Add(const TransferItem& item) override {
    if (item.size == 0) return;
    const bool gpu = item.dst.loc == mori::io::MemoryLocationType::GPU;
    if (!engine_.CanHandle(item.src, item.dst) ||
        !(gpu ? RangeFits(item.dst_offset, item.size, item.dst.size) : ItemInBounds(item))) {
      out_.rejected_tags.push_back(item.tag);
      return;
    }
    if (gpu) {
      auto plan = PlanBetween(item, TransferDirection::kLocal);
      AppendSegment(&plan, item.src_offset, item.dst_offset, item.size, item.tag);
      out_.plans.push_back(std::move(plan));
      return;
    }
    const bool write = item.dst.IsFile();
    const auto& file = write ? item.dst : item.src;
    const auto* mem = write ? item.src.host_ptr : item.dst.host_ptr;
    auto [it, fresh] = plan_of_.emplace(std::make_tuple(mem, file.file_fd, file.file_offset, write),
                                        out_.plans.size());
    if (fresh) out_.plans.push_back(PlanBetween(item, TransferDirection::kLocal));
    auto& plan = out_.plans[it->second];
    // Each item was checked against its own view; retain the widest valid view.
    plan.src.size = std::max(plan.src.size, item.src.size);
    plan.dst.size = std::max(plan.dst.size, item.dst.size);
    AppendSegment(&plan, item.src_offset, item.dst_offset, item.size, item.tag);
  }
  TransferPlanSet Finish() override { return std::move(out_); }

 private:
  const Engine& engine_;
  TransferPlanSet out_;
  std::map<std::tuple<const void*, int, uint64_t, bool>, size_t> plan_of_;
};

template <typename Engine>
std::unique_ptr<TransferPlanBuilder> MakeFilePlanBuilder(const Engine& engine,
                                                         size_t expected_items = 0) {
  return std::make_unique<FilePlanBuilder<Engine>>(engine, expected_items);
}

// The kinds of GPU copy HbmCopyEngine tells apart. Each goes to the gather
// kernel in launches of its own and has its own route (ChooseCopyRoute).
enum class CopyKind : uint8_t {
  kRestore,        // host memory into a GPU
  kStore,          // a GPU out to host memory
  kAcrossDevices,  // one GPU's buffer into another GPU's
  kWithinDevice,   // between two buffers of one GPU
};

// How HbmCopyEngine copies a plan's fragments.
enum class CopyRoute : uint8_t {
  kGatherKernel,    // one kernel launch for a device's plans of one kind
  kSdmaBatch,       // the SDMA batch copy (UMBP_HBM_COPY_HSA), one per pair of devices
  kHipBatch,        // one hipMemcpyBatchAsync for a device's plans of one kind
  kQueuedCopies,    // a hipMemcpyAsync per segment on a pooled stream, waited for once
  kBlockingCopies,  // a hipMemcpy per segment, each waited for in turn
};

// The batch copies a process has.
struct CopyBatches {
  bool sdma = false;  // HsaBatchCopyEnabled()
  bool hip = false;   // HbmCopyEngine::CopyBatchesEnabled()
};

// Fragments of at most `upto` bytes on average take `route`.
struct CopyRouteStep {
  size_t upto;
  CopyRoute route;
};

// For each kind of copy and mean fragment size, the route with the least copy
// time plus four times the compute time it takes from the GPU, measured on
// MI355X with a compute-bound kernel on every GPU that copies, one GPU copying
// and eight at once (fragments of 1 KiB to 19 MiB). Compute counts four times:
// in an ATOM DeepSeek-V4.1-Flash 4P4D run, moving the copies off the compute
// units (the SDMA batch copy instead of the gather kernel) gained 4.5%
// throughput, about four times what the kernel's measured compute share
// predicts.
// - Host <-> GPU and between two GPUs, the gather kernel copies 30-52 GB/s a GPU
//   beside the compute from 4 KiB on, and leaves it 58-93% of its throughput. A
//   hipMemcpy per segment leaves all of it but pays about 10 us a segment, and
//   between two GPUs up to 1 MiB the runtime copies with kernels that the
//   compute starves (13 GB/s): so without batches the kernel keeps restores up
//   to 256 KiB, stores up to 128 KiB and copies between two GPUs up to 1 MiB.
// - Within one GPU the kernel takes up to 13% of the compute and copies 190-300
//   GB/s from 4 KiB to 2 MiB. Above, the runtime's blocking copy is faster
//   (276-603 GB/s), 1.7-1.9x hipMemcpyAsync on a stream.
// - hipMemcpyBatchAsync takes no compute units host <-> GPU above 16 KiB
//   (45-56 GB/s), nor between two GPUs above 1 MiB (59 GB/s). Up to those sizes
//   the runtime copies with kernels of its own: host <-> GPU slower than the
//   gather kernel, between two GPUs level with it up to 16 KiB and ahead above.
//   Within one GPU it copies 260-310 GB/s from 512 KiB to 3.125 MiB and takes
//   at most 5% of the compute.
// - The SDMA batch copy takes no compute units and from 4 KiB on is the fastest
//   copy beside the compute host <-> GPU and between two GPUs (31-35 GB/s at
//   4 KiB, 47-59 GB/s from 8 KiB). Its cost per fragment makes it slower than
//   the kernel at 2 KiB (15-18 GB/s against 24-30). It does not copy within one
//   GPU.
// Real and simulated GPU copies share the routes.
inline constexpr size_t kAnySize = std::numeric_limits<size_t>::max();
inline constexpr CopyRouteStep kRestoreRoutes[] = {{256ULL << 10, CopyRoute::kGatherKernel},
                                                   {kAnySize, CopyRoute::kQueuedCopies}};
inline constexpr CopyRouteStep kStoreRoutes[] = {{128ULL << 10, CopyRoute::kGatherKernel},
                                                 {kAnySize, CopyRoute::kQueuedCopies}};
inline constexpr CopyRouteStep kAcrossDevicesRoutes[] = {{1ULL << 20, CopyRoute::kGatherKernel},
                                                         {kAnySize, CopyRoute::kQueuedCopies}};
inline constexpr CopyRouteStep kWithinDeviceRoutes[] = {{2ULL << 20, CopyRoute::kGatherKernel},
                                                        {kAnySize, CopyRoute::kBlockingCopies}};
// Restores, stores and copies between two GPUs, with hipMemcpyBatchAsync.
inline constexpr CopyRouteStep kHipBatchRoutes[] = {{16ULL << 10, CopyRoute::kGatherKernel},
                                                    {kAnySize, CopyRoute::kHipBatch}};
inline constexpr CopyRouteStep kWithinDeviceHipBatchRoutes[] = {
    {512ULL << 10, CopyRoute::kGatherKernel},
    {3200ULL << 10, CopyRoute::kHipBatch},
    {kAnySize, CopyRoute::kBlockingCopies}};
// Restores, stores and copies between two GPUs, with the SDMA batch copy.
inline constexpr CopyRouteStep kSdmaBatchRoutes[] = {{2ULL << 10, CopyRoute::kGatherKernel},
                                                     {kAnySize, CopyRoute::kSdmaBatch}};

// `steps` ends in a step of kAnySize.
inline CopyRoute RouteFor(const CopyRouteStep* steps, size_t mean) {
  while (mean > steps->upto) ++steps;
  return steps->route;
}

// A plan of no fragments has nothing to copy, and copies one at a time.
inline CopyRoute ChooseCopyRoute(CopyKind kind, size_t fragments, size_t bytes,
                                 CopyBatches batches) {
  if (fragments == 0) return CopyRoute::kBlockingCopies;
  const size_t mean = bytes / fragments;
  if (kind == CopyKind::kWithinDevice) {
    return RouteFor(batches.hip ? kWithinDeviceHipBatchRoutes : kWithinDeviceRoutes, mean);
  }
  if (batches.sdma) return RouteFor(kSdmaBatchRoutes, mean);
  if (batches.hip) return RouteFor(kHipBatchRoutes, mean);
  switch (kind) {
    case CopyKind::kRestore:
      return RouteFor(kRestoreRoutes, mean);
    case CopyKind::kStore:
      return RouteFor(kStoreRoutes, mean);
    default:
      return RouteFor(kAcrossDevicesRoutes, mean);
  }
}

// Merges adjacent ranges, but a segment never crosses a host registration piece.
inline void AppendWithinHostPieces(TransferPlan* plan, const TransferItem& item, size_t piece) {
  const bool host_is_src = item.src.loc != mori::io::MemoryLocationType::GPU;
  const bool host_is_dst = !host_is_src && item.dst.loc != mori::io::MemoryLocationType::GPU;
  const uintptr_t host_base = host_is_src   ? reinterpret_cast<uintptr_t>(item.src.host_ptr)
                              : host_is_dst ? reinterpret_cast<uintptr_t>(item.dst.host_ptr)
                                            : 0;
  const auto host_piece = [&](size_t src_offset, size_t dst_offset) {
    return (host_base + (host_is_src ? src_offset : dst_offset)) / piece;
  };
  size_t so = static_cast<size_t>(item.src_offset);
  size_t dof = static_cast<size_t>(item.dst_offset);
  size_t remaining = static_cast<size_t>(item.size);
  while (remaining > 0) {
    size_t sz = remaining;
    if (host_base != 0) {
      const uintptr_t host = host_base + (host_is_src ? so : dof);
      sz = std::min<size_t>(sz, piece - host % piece);
    }
    const bool same_piece =
        host_base == 0 || plan->sizes.empty() ||
        host_piece(plan->src_offsets.back(), plan->dst_offsets.back()) == host_piece(so, dof);
    AppendSegment(plan, so, dof, sz, item.tag, same_piece);
    so += sz;
    dof += sz;
    remaining -= sz;
  }
}

// One past the last segment of the run starting at `first` that a single memcpy
// may cover: every later segment adjacent on both sides, and none starting on a
// host registration piece boundary.  The builder cut the item there on purpose
// (AppendWithinHostPieces): hipMemcpy rejects a host range spanning two
// registrations, so a run must not put the two halves back together.  `bytes`
// receives the run's length.
inline size_t CoalescedRunEnd(const TransferPlan& plan, size_t first, size_t piece, size_t* bytes) {
  const bool host_is_src = plan.src.loc != mori::io::MemoryLocationType::GPU;
  const bool host_is_dst = !host_is_src && plan.dst.loc != mori::io::MemoryLocationType::GPU;
  const uintptr_t host_base = host_is_src   ? reinterpret_cast<uintptr_t>(plan.src.host_ptr)
                              : host_is_dst ? reinterpret_cast<uintptr_t>(plan.dst.host_ptr)
                                            : 0;
  const std::vector<size_t>& host_offsets = host_is_src ? plan.src_offsets : plan.dst_offsets;
  size_t run = plan.sizes[first];
  size_t next = first + 1;
  while (next < plan.sizes.size() && plan.src_offsets[next] == plan.src_offsets[first] + run &&
         plan.dst_offsets[next] == plan.dst_offsets[first] + run &&
         (host_base == 0 || piece == 0 || (host_base + host_offsets[next]) % piece != 0)) {
    run += plan.sizes[next];
    ++next;
  }
  *bytes = run;
  return next;
}

// Builder for engines with one plan per (src, dst) buffer pair.  Admits what
// CanHandle() and ItemInBounds() accept; `append(plan, item)` adds segments.
// `Engine` is the final class, so CanHandle() is not a virtual call.
template <typename Engine, typename AppendFn>
class PairPlanBuilder final : public TransferPlanBuilder {
 public:
  PairPlanBuilder(const Engine& engine, AppendFn append)
      : engine_(engine), append_(std::move(append)) {}

  void Add(const TransferItem& item) override {
    if (item.size == 0) return;
    if (!engine_.CanHandle(item.src, item.dst) || !ItemInBounds(item)) {
      out_.rejected_tags.push_back(item.tag);
      return;
    }
    const Pair pair{item.src.host_ptr, item.dst.host_ptr};
    // Consecutive items usually share a pair: skip the lookup.
    if (out_.plans.empty() || !(pair == last_pair_)) {
      last_index_ = plan_of_.try_emplace(pair, out_.plans.size()).first->second;
      last_pair_ = pair;
      if (last_index_ == out_.plans.size()) {
        out_.plans.push_back(PlanBetween(item, TransferDirection::kLocal));
      }
    }
    append_(&out_.plans[last_index_], item);
  }

  TransferPlanSet Finish() override { return std::move(out_); }

 private:
  struct Pair {
    const void* src;
    const void* dst;
    bool operator==(const Pair& o) const noexcept { return src == o.src && dst == o.dst; }
  };
  struct PairHash {
    size_t operator()(const Pair& p) const noexcept {
      return HashCombine(std::hash<const void*>{}(p.src), std::hash<const void*>{}(p.dst));
    }
  };

  const Engine& engine_;
  AppendFn append_;
  TransferPlanSet out_;
  std::unordered_map<Pair, size_t, PairHash> plan_of_;
  Pair last_pair_{nullptr, nullptr};
  size_t last_index_ = 0;
};

template <typename Engine, typename AppendFn>
std::unique_ptr<TransferPlanBuilder> MakePairPlanBuilder(const Engine& engine, AppendFn append) {
  return std::make_unique<PairPlanBuilder<Engine, AppendFn>>(engine, std::move(append));
}

}  // namespace mori::umbp
