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
// ---------------------------------------------------------------------------
// Host side of the kiwi kernels (internode_kernel="kiwi").
//
// Like AsyncLL, kiwi borrows the internode Request, Cfg and Args unchanged and
// adds only the kernel enum, the entry names and the geometry. One dispatch and
// one combine kernel, each a single launch over the whole grid; cross-node
// traffic goes through ccoProxy SPSC queues (one per wavefront), intra-node
// traffic through LSA stores. The probe is a one-shot construction check that
// every cross-node peer is reachable over the proxy.
//
// Host-only; the device TU must never include it.
// ---------------------------------------------------------------------------
#pragma once

#include <string>
#include <vector>

#include "mori/jit/v2/spec.hpp"
#include "mori/ops/dispatch_combine_v2/ep_internode_spec.hpp"

namespace mori {
namespace ops {
namespace v2 {

enum class EpKiwiKernel {
  Dispatch,
  Combine,
  Probe,
};

// The limits the kiwi bodies are written against. warpPerBlock is fixed because
// a block's wavefronts own SPSC queues blockId * kKiwiWarpPerBlock + warpId, and
// the host sizes the queue pool from it.
inline constexpr int kKiwiWarpPerBlock = 16;
inline constexpr int kKiwiMaxTopk = 16;
inline constexpr int kKiwiMaxWorldSize = 64;

// Builds the Cfg for one kiwi kernel and applies the gate (wave64, topk,
// worldSize, block shape, arch). Fields kiwi does not read are reset to their
// defaults so the module cache key does not move with them.
EpInterNodeCfg MakeEpKiwiCfg(const std::string& arch, const EpInterNodeRequest& request);

std::string EpKiwiEntryName(const EpInterNodeCfg& cfg, EpKiwiKernel kind);
std::string EpKiwiRenderSource(const EpInterNodeCfg& cfg, EpKiwiKernel kind);
mori::jit::v2::LaunchGeometry EpKiwiGeometry(const EpInterNodeCfg& cfg, EpKiwiKernel kind);

#define MORI_EP_KIWI_DECLARE_SPEC(ClassName, planName)                            \
  class ClassName : public mori::jit::v2::KernelSpec<ClassName, EpInterNodeCfg> { \
   public:                                                                        \
    using Args = EpInterNodeCcoArgs;                                              \
    static constexpr const char* kName = planName;                                \
    static std::string EntryName(const Cfg& cfg);                                 \
    static std::string RenderSource(const Cfg& cfg);                              \
    static mori::jit::v2::LaunchGeometry Geometry(const Cfg& cfg);                \
    static const std::vector<std::string>& SourceDeps();                          \
  }

MORI_EP_KIWI_DECLARE_SPEC(EpKiwiDispatchSpec, "ep_kiwi_dispatch");
MORI_EP_KIWI_DECLARE_SPEC(EpKiwiCombineSpec, "ep_kiwi_combine");
MORI_EP_KIWI_DECLARE_SPEC(EpKiwiProbeSpec, "ep_kiwi_probe");

#undef MORI_EP_KIWI_DECLARE_SPEC

}  // namespace v2
}  // namespace ops
}  // namespace mori
