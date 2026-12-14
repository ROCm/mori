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
// Host side of v2_sdma (ep_v2sdma_kernel.hpp): the kernel enum, entry names, rendering
// and launch geometry.
//
// The Request, the Cfg and the Args are the internode family's: the kernels are
// specialised on the same shape and launched against the same argument struct.
// MakeEpInterNodeCfg is told EpInterNodeFamily::V2Sdma, which checks one node.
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

// The entry points. The *Fold kinds are the combine passes built with the weight fold
// (MORI_V2SDMA_FOLD=1), so the plain ones keep their registers. Dispatch and DispatchSmall send on
// one queue per peer (MORI_V2SDMA_DUAL = FIELDQ = 0); DispatchDual on two (DUAL_MIN = FIELDQ_MIN =
// 0), which the host builds on gfx950 only.
enum class EpV2SdmaKernel {
  Dispatch,         // one launch: count, reserve, rows, fields, count trigger
  DispatchSmall,    // Dispatch for small rounds (MORI_V2SDMA_SMALL): few rows to a peer, one post
  DispatchDual,     // Dispatch on q and q ^ 1 for large rounds
  CombineSend,      // the pair combine's send
  CombineSendFold,  //
  CombineRecv,      // the pair combine's receive
  CombineRecvFold,  //
  CombineStream,    // the streamed combine: one launch
  CombineStreamFold,
};

std::string EpV2SdmaEntryName(const EpInterNodeCfg& cfg, EpV2SdmaKernel kind);
std::string EpV2SdmaRenderSource(const EpInterNodeCfg& cfg, EpV2SdmaKernel kind);
// Grids: the dispatches and CombineSend one block per peer (4 waves, 1 wave); CombineRecv and
// CombineStream blockNum blocks (at most mpCount) aligned down to worldSize, of warpPerBlock
// waves and 16 waves.
mori::jit::v2::LaunchGeometry EpV2SdmaGeometry(const EpInterNodeCfg& cfg, EpV2SdmaKernel kind);

#define MORI_EP_V2SDMA_DECLARE_SPEC(ClassName, planName)                          \
  class ClassName : public mori::jit::v2::KernelSpec<ClassName, EpInterNodeCfg> { \
   public:                                                                        \
    using Args = EpInterNodeCcoArgs;                                              \
    static constexpr const char* kName = planName;                                \
    static std::string EntryName(const Cfg& cfg);                                 \
    static std::string RenderSource(const Cfg& cfg);                              \
    static mori::jit::v2::LaunchGeometry Geometry(const Cfg& cfg);                \
    static const std::vector<std::string>& SourceDeps();                          \
  }

MORI_EP_V2SDMA_DECLARE_SPEC(EpV2SdmaDispatchSpec, "ep_v2sdma_dispatch");
MORI_EP_V2SDMA_DECLARE_SPEC(EpV2SdmaDispatchSmallSpec, "ep_v2sdma_dispatch_small");
MORI_EP_V2SDMA_DECLARE_SPEC(EpV2SdmaDispatchDualSpec, "ep_v2sdma_dispatch_dual");
MORI_EP_V2SDMA_DECLARE_SPEC(EpV2SdmaCombineSendSpec, "ep_v2sdma_combine_send");
MORI_EP_V2SDMA_DECLARE_SPEC(EpV2SdmaCombineSendFoldSpec, "ep_v2sdma_combine_send_fold");
MORI_EP_V2SDMA_DECLARE_SPEC(EpV2SdmaCombineRecvSpec, "ep_v2sdma_combine_recv");
MORI_EP_V2SDMA_DECLARE_SPEC(EpV2SdmaCombineRecvFoldSpec, "ep_v2sdma_combine_recv_fold");
MORI_EP_V2SDMA_DECLARE_SPEC(EpV2SdmaCombineStreamSpec, "ep_v2sdma_combine_stream");
MORI_EP_V2SDMA_DECLARE_SPEC(EpV2SdmaCombineStreamFoldSpec, "ep_v2sdma_combine_stream_fold");

#undef MORI_EP_V2SDMA_DECLARE_SPEC

}  // namespace v2
}  // namespace ops
}  // namespace mori
