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
// Host-only. Never includes the device kernel header -- that is what keeps this
// target compilable without hipcc.

#include "mori/ops/dispatch_combine_v2/ep_v2sdma_spec.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "mori/jit/v2/toolchain.hpp"

namespace mori {
namespace ops {
namespace v2 {

namespace {

struct V2SdmaDescriptor {
  const char* tag;     // goes in the entry name
  const char* body;    // the *_body function in ep_v2sdma_kernel.hpp
  bool fold;           // rendered with MORI_V2SDMA_FOLD=1
  bool small = false;  // rendered with MORI_V2SDMA_SMALL=1
  int queues = 0;      // dispatch: queues per peer, rendered as the DUAL/FIELDQ knobs
};

V2SdmaDescriptor DescriptorFor(EpV2SdmaKernel kind) {
  switch (kind) {
    case EpV2SdmaKernel::Dispatch:
      return {"dispatch", "EpV2SdmaDispatch_body", false, false, 1};
    case EpV2SdmaKernel::DispatchSmall:
      return {"dispatch_small", "EpV2SdmaDispatch_body", false, true, 1};
    case EpV2SdmaKernel::DispatchDual:
      return {"dispatch_dual", "EpV2SdmaDispatch_body", false, false, 2};
    case EpV2SdmaKernel::CombineSend:
      return {"combine_send", "EpV2SdmaCombineSend_body", false};
    case EpV2SdmaKernel::CombineSendFold:
      return {"combine_send_fold", "EpV2SdmaCombineSend_body", true};
    case EpV2SdmaKernel::CombineRecv:
      return {"combine_recv", "EpV2SdmaCombineRecv_body", false};
    case EpV2SdmaKernel::CombineRecvFold:
      return {"combine_recv_fold", "EpV2SdmaCombineRecv_body", true};
    case EpV2SdmaKernel::CombineStream:
      return {"combine_stream", "EpV2SdmaCombineStream_body", false};
    case EpV2SdmaKernel::CombineStreamFold:
      return {"combine_stream_fold", "EpV2SdmaCombineStream_body", true};
  }
  throw std::runtime_error("mori ep v2_sdma jit: unknown kernel");
}

// Same subtrees the internode family invalidates on: the kernel header includes
// ep_internode_kernel.hpp and the cco headers.
const std::vector<std::string>& EpV2SdmaSourceDeps() {
  static const std::vector<std::string> deps{"include/mori", "src/ops/dispatch_combine_v2",
                                             "src/cco"};
  return deps;
}

// Grids that split work per peer stay a multiple of worldSize.
int AlignGrid(int grid, int worldSize) {
  const int aligned = grid - (grid % worldSize);
  return aligned > 0 ? aligned : worldSize;
}

}  // namespace

std::string EpV2SdmaEntryName(const EpInterNodeCfg& cfg, EpV2SdmaKernel kind) {
  std::string name = "mori_ep_v2sdma_";
  name += DescriptorFor(kind).tag;
  name += '_';
  name += EpInterNodeDTypeTag(cfg.dtype);
  return name;
}

std::string EpV2SdmaRenderSource(const EpInterNodeCfg& cfg, EpV2SdmaKernel kind) {
  if (!EpInterNodeKernelCfgIsValid(cfg.kernelCfg)) {
    throw std::runtime_error("mori ep v2_sdma jit: unusable config " + Render(cfg.kernelCfg));
  }
  if (cfg.kernelCfg.worldSize != cfg.kernelCfg.gpuPerNode) {
    throw std::runtime_error("mori ep v2_sdma jit: one node only (worldSize == gpuPerNode)");
  }
  // Lane i holds peer i's count in one wavefront.
  if (cfg.waveSize > 0 && cfg.kernelCfg.worldSize > cfg.waveSize) {
    throw std::runtime_error("mori ep v2_sdma jit: worldSize " +
                             std::to_string(cfg.kernelCfg.worldSize) + " exceeds the wavefront (" +
                             std::to_string(cfg.waveSize) + " lanes)");
  }
  if (cfg.asyncLlMode != 0) {
    throw std::runtime_error("mori ep v2_sdma jit: asyncLlMode belongs to AsyncLL plans");
  }
  const V2SdmaDescriptor descriptor = DescriptorFor(kind);
  std::string source = "// mori jit — generated, do not edit.\n";
  source += "#define MORI_V2SDMA_FOLD " + std::string(descriptor.fold ? "1" : "0") + "\n";
  if (descriptor.small) source += "#define MORI_V2SDMA_SMALL 1\n";
  // The host picks the dispatch's queue count per round, so each plan fixes it.
  if (descriptor.queues == 1)
    source += "#define MORI_V2SDMA_DUAL 0\n#define MORI_V2SDMA_FIELDQ 0\n";
  else if (descriptor.queues == 2)
    source += "#define MORI_V2SDMA_DUAL_MIN 0\n#define MORI_V2SDMA_FIELDQ_MIN 0\n";
  source +=
      "#include \"src/ops/dispatch_combine_v2/ep_v2sdma_kernel.hpp\"\n"
      "constexpr ::mori::ops::v2::EpInterNodeKernelCfg kConfig = ";
  source += Render(cfg.kernelCfg);
  source += ";\nusing TokT = ";
  source += EpInterNodeDTypeName(cfg.dtype);
  source += ";\nMORI_EP_INTERNODE_CCO_ENTRY(";
  source += EpV2SdmaEntryName(cfg, kind);
  source += ", ";
  source += descriptor.body;
  source += ")\n";
  return source;
}

mori::jit::v2::LaunchGeometry EpV2SdmaGeometry(const EpInterNodeCfg& cfg, EpV2SdmaKernel kind) {
  mori::jit::v2::LaunchGeometry geometry;
  const int worldSize = cfg.kernelCfg.worldSize;
  geometry.sharedBytes = 0;
  switch (kind) {
    // Block p = peer p; four waves (wave 1 drains while wave 0 waits).
    case EpV2SdmaKernel::Dispatch:
    case EpV2SdmaKernel::DispatchSmall:
    case EpV2SdmaKernel::DispatchDual:
      geometry.gridX = static_cast<unsigned>(worldSize);
      geometry.blockX = static_cast<unsigned>(cfg.waveSize) * 4;
      break;
    // One wave per peer: more would only serialise on the queue's commit chain.
    case EpV2SdmaKernel::CombineSend:
    case EpV2SdmaKernel::CombineSendFold:
      geometry.gridX = static_cast<unsigned>(worldSize);
      geometry.blockX = static_cast<unsigned>(cfg.waveSize);
      break;
    // blockNum is the grid the host resolved (receive schedule, the fused-receive cap).
    case EpV2SdmaKernel::CombineRecv:
    case EpV2SdmaKernel::CombineRecvFold:
      geometry.gridX =
          static_cast<unsigned>(AlignGrid(std::min(cfg.blockNum, cfg.mpCount), worldSize));
      geometry.blockX = static_cast<unsigned>(EpInterNodeBlockThreads(cfg));
      break;
    case EpV2SdmaKernel::CombineStream:
    case EpV2SdmaKernel::CombineStreamFold:
      geometry.gridX =
          static_cast<unsigned>(AlignGrid(std::min(cfg.blockNum, cfg.mpCount), worldSize));
      geometry.blockX = static_cast<unsigned>(cfg.waveSize) * 16;
      break;
  }
  return geometry;
}

#define MORI_EP_V2SDMA_DEFINE_SPEC(ClassName, KIND)                   \
  std::string ClassName::EntryName(const Cfg& cfg) {                  \
    return EpV2SdmaEntryName(cfg, EpV2SdmaKernel::KIND);              \
  }                                                                   \
  std::string ClassName::RenderSource(const Cfg& cfg) {               \
    return EpV2SdmaRenderSource(cfg, EpV2SdmaKernel::KIND);           \
  }                                                                   \
  mori::jit::v2::LaunchGeometry ClassName::Geometry(const Cfg& cfg) { \
    return EpV2SdmaGeometry(cfg, EpV2SdmaKernel::KIND);               \
  }                                                                   \
  const std::vector<std::string>& ClassName::SourceDeps() { return EpV2SdmaSourceDeps(); }

MORI_EP_V2SDMA_DEFINE_SPEC(EpV2SdmaDispatchSpec, Dispatch)
MORI_EP_V2SDMA_DEFINE_SPEC(EpV2SdmaDispatchSmallSpec, DispatchSmall)
MORI_EP_V2SDMA_DEFINE_SPEC(EpV2SdmaDispatchDualSpec, DispatchDual)
MORI_EP_V2SDMA_DEFINE_SPEC(EpV2SdmaCombineSendSpec, CombineSend)
MORI_EP_V2SDMA_DEFINE_SPEC(EpV2SdmaCombineSendFoldSpec, CombineSendFold)
MORI_EP_V2SDMA_DEFINE_SPEC(EpV2SdmaCombineRecvSpec, CombineRecv)
MORI_EP_V2SDMA_DEFINE_SPEC(EpV2SdmaCombineRecvFoldSpec, CombineRecvFold)
MORI_EP_V2SDMA_DEFINE_SPEC(EpV2SdmaCombineStreamSpec, CombineStream)
MORI_EP_V2SDMA_DEFINE_SPEC(EpV2SdmaCombineStreamFoldSpec, CombineStreamFold)

#undef MORI_EP_V2SDMA_DEFINE_SPEC

}  // namespace v2
}  // namespace ops
}  // namespace mori

// ===========================================================================
// Plan registration: the internode Request, Cfg builder and Args schema.
// ===========================================================================

#include "mori/jit/v2/plan_api.hpp"

namespace {

mori::ops::v2::EpInterNodeCfg EpV2SdmaCfgFromFields(const mori::jit::v2::FieldBag& fields) {
  using namespace mori::ops::v2;
  EpInterNodeRequest request;
  const EpInterNodeRequest defaults{};
  VisitFields(request, defaults, [&fields](const char* name, auto& slot, const auto&) {
    using mori::jit::v2::WireAssign;
    if (fields.Has(name)) WireAssign(slot, fields.Get(name, 0));
  });
  // The kind only steers the internode geometry, which these specs replace.
  return MakeEpInterNodeCfg(mori::jit::v2::ActiveArch(), request, EpInterNodeKernel::Dispatch,
                            EpInterNodeFamily::V2Sdma);
}

int EpV2SdmaNoPrecompile(const std::string&) { return 0; }

}  // namespace

#define MORI_EP_V2SDMA_DEFINE_PLAN(planName, ClassName)                                  \
  MORI_JIT_DEFINE_PLAN(planName, mori::ops::v2::ClassName, EpV2SdmaCfgFromFields,        \
                       mori::ops::v2::EpInterNodeRequestSchema, mori::ops::v2::Describe, \
                       EpV2SdmaNoPrecompile, mori::ops::v2::EpInterNodeCcoArgs,          \
                       mori::ops::v2::EpInterNodeArgsSchema())

MORI_EP_V2SDMA_DEFINE_PLAN(ep_v2sdma_dispatch, EpV2SdmaDispatchSpec)
MORI_EP_V2SDMA_DEFINE_PLAN(ep_v2sdma_dispatch_small, EpV2SdmaDispatchSmallSpec)
MORI_EP_V2SDMA_DEFINE_PLAN(ep_v2sdma_dispatch_dual, EpV2SdmaDispatchDualSpec)
MORI_EP_V2SDMA_DEFINE_PLAN(ep_v2sdma_combine_send, EpV2SdmaCombineSendSpec)
MORI_EP_V2SDMA_DEFINE_PLAN(ep_v2sdma_combine_send_fold, EpV2SdmaCombineSendFoldSpec)
MORI_EP_V2SDMA_DEFINE_PLAN(ep_v2sdma_combine_recv, EpV2SdmaCombineRecvSpec)
MORI_EP_V2SDMA_DEFINE_PLAN(ep_v2sdma_combine_recv_fold, EpV2SdmaCombineRecvFoldSpec)
MORI_EP_V2SDMA_DEFINE_PLAN(ep_v2sdma_combine_stream, EpV2SdmaCombineStreamSpec)
MORI_EP_V2SDMA_DEFINE_PLAN(ep_v2sdma_combine_stream_fold, EpV2SdmaCombineStreamFoldSpec)
