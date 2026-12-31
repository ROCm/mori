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
#include "src/io/fabric/copy_plan.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mori::io::fabric {
namespace {
constexpr uint64_t kMax64 = std::numeric_limits<uint64_t>::max();
constexpr uint64_t kMax32 = std::numeric_limits<uint32_t>::max();
uint64_t CeilDiv(uint64_t n, uint64_t d) { return n / d + (n % d != 0); }
uint32_t ChunkShift(uint64_t bytes, uint32_t maxBlocks) {
  uint64_t target = std::max(kMinChunk, CeilDiv(bytes, maxBlocks));
  uint32_t shift = 12;
  // shift == 64 represents a conceptual 2^64-byte chunk (one chunk per segment).
  while (shift < 64 && (uint64_t{1} << shift) < target) ++shift;
  return shift;
}
uint64_t SegmentChunks(uint64_t size, uint32_t shift) {
  return shift == 64 ? 1 : CeilDiv(size, uint64_t{1} << shift);
}
template <int K>
CopyDispatch Dispatch(const std::vector<CopySegment>& segs, size_t begin, size_t end,
                      uint64_t bytes, uint32_t maxBlocks) {
  FabricCopyArgs<K> args{};
  args.numSegs = static_cast<uint32_t>(end - begin);
  if constexpr (K == kSingleK) {
    args.src[0] = segs[begin].src;
    args.dst[0] = segs[begin].dst;
    args.size[0] = segs[begin].size;
    // The flat path ignores chunkEnd and the multi-segment maxBlocks setting.
    uint64_t blocks = CeilDiv(CeilDiv(args.size[0], 16), 256);
    return {args, static_cast<uint32_t>(std::min<uint64_t>(65535, std::max<uint64_t>(1, blocks)))};
  }
  args.chunkShift = ChunkShift(bytes, maxBlocks);
  uint64_t chunks = 0;
  for (size_t i = begin; i < end; ++i) {
    size_t j = i - begin;
    args.src[j] = segs[i].src;
    args.dst[j] = segs[i].dst;
    args.size[j] = segs[i].size;
    chunks += SegmentChunks(segs[i].size, args.chunkShift);
    args.chunkEnd[j] = static_cast<uint32_t>(chunks);
  }
  return {args, static_cast<uint32_t>(std::min<uint64_t>(chunks, maxBlocks))};
}
}  // namespace

CopyPlan PlanCopy(std::vector<CopySegment> segments, uint32_t maxBlocks, bool kernelLoaded,
                  bool remoteIsSrc) {
  if (maxBlocks == 0) throw std::invalid_argument("Fabric maxBlocks must be positive");
  CopyPlan plan;
  plan.segments.reserve(segments.size());
  auto key = [remoteIsSrc](const CopySegment& s) { return remoteIsSrc ? s.src : s.dst; };
  segments.erase(std::remove_if(segments.begin(), segments.end(),
                                [](const CopySegment& s) { return s.size == 0; }),
                 segments.end());
  auto less = [&](const CopySegment& a, const CopySegment& b) { return key(a) < key(b); };
  if (!std::is_sorted(segments.begin(), segments.end(), less))
    std::sort(segments.begin(), segments.end(), less);
  for (const auto& s : segments) {
    if (!plan.segments.empty()) {
      auto& last = plan.segments.back();
      if (last.src <= kMax64 - last.size && last.dst <= kMax64 - last.size &&
          last.size <= kMax64 - s.size && last.src + last.size == s.src &&
          last.dst + last.size == s.dst) {
        last.size += s.size;
        continue;
      }
    }
    plan.segments.push_back(s);
  }
  if (!kernelLoaded) {
    for (const auto& s : plan.segments) {
      if (s.size >= 4ull * 1024 * 1024) {
        plan.error =
            "FABRIC: fabric_copy kernel not loaded; segments >= 4 MiB cannot fall back "
            "to hipMemcpyAsync (may livelock on imported fabric pointers). "
            "Load the fabric_copy module first.";
        break;
      }
    }
    return plan;
  }
  size_t begin = 0;
  while (begin < plan.segments.size()) {
    size_t end = begin;
    uint64_t bytes = 0;
    while (end < plan.segments.size() && end - begin < kLargeK &&
           bytes <= kMax64 - plan.segments[end].size) {
      bytes += plan.segments[end++].size;
    }
    // Normally one linear pass per group. Only extreme chunk-count inputs need
    // trimming and a new adaptive chunk calculation for the shortened dispatch.
    while (end - begin > 1) {
      uint32_t shift = ChunkShift(bytes, maxBlocks);
      uint64_t chunks = 0;
      size_t split = begin;
      for (; split < end; ++split) {
        chunks += SegmentChunks(plan.segments[split].size, shift);
        if (chunks > kMax32) break;
      }
      if (split == end) break;
      // A single segment uses the flat path, so it needs no uint32 chunk prefix.
      split = std::max(split, begin + 1);
      while (end > split) bytes -= plan.segments[--end].size;
    }
    if (end - begin == 1) {
      plan.dispatches.push_back(Dispatch<kSingleK>(plan.segments, begin, end, bytes, maxBlocks));
    } else if (end - begin <= kSmallK) {
      plan.dispatches.push_back(Dispatch<kSmallK>(plan.segments, begin, end, bytes, maxBlocks));
    } else {
      plan.dispatches.push_back(Dispatch<kLargeK>(plan.segments, begin, end, bytes, maxBlocks));
    }
    begin = end;
  }
  return plan;
}

std::vector<SdmaOp> PlanSdmaOps(const std::vector<CopySegment>& segments, size_t entriesPerOp,
                                uint64_t maxEntryBytes) {
  if (entriesPerOp == 0 || maxEntryBytes == 0)
    throw std::invalid_argument("SDMA op limits must be positive");
  std::vector<SdmaOp> ops;
  for (const auto& s : segments) {
    for (uint64_t done = 0; done < s.size;) {
      const uint64_t bytes = std::min(s.size - done, maxEntryBytes);
      if (ops.empty() || ops.back().size.size() == entriesPerOp) ops.emplace_back();
      SdmaOp& op = ops.back();
      op.src.push_back(reinterpret_cast<void*>(s.src + done));
      op.dst.push_back(reinterpret_cast<void*>(s.dst + done));
      op.size.push_back(static_cast<size_t>(bytes));
      done += bytes;
    }
  }
  return ops;
}

bool EnvAsks(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) return false;
  const std::string text(value);
  return !text.empty() && text != "0" && text != "off" && text != "false";
}

std::string SdmaObstacle(bool rocrHasBatchCopy) {
  if (!rocrHasBatchCopy) return "this ROCr has no hsa_amd_memory_async_batch_copy";
  const char* engines = std::getenv("HSA_ENABLE_SDMA");
  if (engines != nullptr && std::strcmp(engines, "0") == 0)
    return "HSA_ENABLE_SDMA=0 turns the SDMA engines off";
  return {};
}

std::string SdmaModeAdvice(const char* mode, const char* arch) {
  if (arch == nullptr || std::strncmp(arch, "gfx125", 6) != 0) return {};
  const std::string value = mode != nullptr ? mode : "";
  if (value == "0") return {};
  const std::string rest =
      " reaches about 40 % of the copy kernel's rate. Start the process with HSA_SDMA_LINEAR_B2B=0";
  if (value == "1")
    return "HSA_SDMA_LINEAR_B2B is 1 on gfx1250: an SDMA copy of many small segments" + rest;
  // ROCr takes any other value as unset.
  return "HSA_SDMA_LINEAR_B2B is not set to 0 or 1 on gfx1250: an SDMA copy of many segments of "
         "16 to 64 KiB" +
         rest;
}
}  // namespace mori::io::fabric
