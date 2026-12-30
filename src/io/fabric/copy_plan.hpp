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

#include <cstddef>
#include <string>
#include <variant>
#include <vector>

#include "src/io/kernels/fabric_copy_abi.hpp"

namespace mori::io::fabric {
struct CopySegment {
  uint64_t src;
  uint64_t dst;
  uint64_t size;
};
struct CopyDispatch {
  std::variant<FabricCopyArgs<kSingleK>, FabricCopyArgs<kSmallK>, FabricCopyArgs<kLargeK>> args;
  uint32_t grid;
};
struct CopyPlan {
  std::vector<CopySegment> segments;  // sorted, merged, nonzero; also used by memcpy fallback
  std::vector<CopyDispatch> dispatches;
  std::string error;
};
// remoteIsSrc selects the remote-address sort key, preserving read/write merge semantics.
// maxBlocks must be positive. No allocation addresses are dereferenced.
CopyPlan PlanCopy(std::vector<CopySegment> segments, uint32_t maxBlocks, bool kernelLoaded,
                  bool remoteIsSrc = false);

// One op of ROCr's batch copy: parallel arrays, an entry per contiguous copy.
struct SdmaOp {
  std::vector<void*> src;
  std::vector<void*> dst;
  std::vector<size_t> size;
};
// Entries one op carries, and the bytes one entry does: a longer segment is cut,
// so no entry depends on how a ROCr splits a copy beyond one SDMA packet.
// 4096: on MI455X, 20 KB segments, the copy kernel does 460-570 GB/s; with
// HSA_SDMA_LINEAR_B2B=0 ops of 1024 entries reach 400-450 and ops of 4096 to
// 16384 the kernel's rate. With HSA_SDMA_LINEAR_B2B=1 no op size passes 190.
inline constexpr size_t kSdmaEntriesPerOp = 4096;
inline constexpr uint64_t kSdmaMaxEntryBytes = 512ull << 20;
// A plan's segments as SDMA ops, in order. No address is dereferenced.
std::vector<SdmaOp> PlanSdmaOps(const std::vector<CopySegment>& segments,
                                size_t entriesPerOp = kSdmaEntriesPerOp,
                                uint64_t maxEntryBytes = kSdmaMaxEntryBytes);

// Whether the environment asks for `name`: set, and not "", "0", "off" or "false".
bool EnvAsks(const char* name);

// Why this process cannot send fabric copies to the SDMA engines; empty when it
// can. Either its ROCr has no batch copy (`rocrHasBatchCopy`, from
// RocrHasBatchCopy()), or it runs with HSA_ENABLE_SDMA=0: ROCr would then still
// accept a batch copy, run every segment as a kernel of its own, one after
// another, and report success.
std::string SdmaObstacle(bool rocrHasBatchCopy);

// What to tell a process that sends fabric copies to the SDMA engines of a GPU
// of `arch` (HIP's gcnArchName) about its HSA_SDMA_LINEAR_B2B, `mode` (nullptr
// when unset); empty when the mode suits the GPU. On gfx1250 a copy of
// thousands of small segments keeps the copy kernel's rate in mode 0 and
// reaches about 40 % of it in mode 1. With the variable unset ROCr chooses for
// each op: mode 1 when all its segments have 16 to 64 KiB, else mode 0. ROCr
// reads the variable once, at the process's first HIP call, so only the
// process's start can set it.
std::string SdmaModeAdvice(const char* mode, const char* arch);
}  // namespace mori::io::fabric
