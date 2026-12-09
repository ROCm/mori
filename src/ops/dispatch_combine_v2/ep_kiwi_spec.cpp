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

#include "mori/ops/dispatch_combine_v2/ep_kiwi_spec.hpp"

#include <stdexcept>
#include <string>

#include "mori/jit/v2/toolchain.hpp"

namespace mori {
namespace ops {
namespace v2 {

namespace {

struct KiwiDescriptor {
  const char* tag;   // goes in the entry name
  const char* body;  // the *_body function in ep_kiwi_kernel.hpp
};

KiwiDescriptor DescriptorFor(EpKiwiKernel kind) {
  switch (kind) {
    case EpKiwiKernel::Combine:
      return {"combine", "EpKiwiCombine_body"};
    case EpKiwiKernel::Probe:
      return {"probe", "EpKiwiProbe_body"};
    default:
      return {"dispatch", "EpKiwiDispatch_body"};
  }
}

const std::vector<std::string>& EpKiwiSourceDeps() {
  static const std::vector<std::string> deps{"include/mori", "src/ops/dispatch_combine_v2",
                                             "src/cco"};
  return deps;
}

bool KiwiArch(const std::string& arch) {
  return arch.rfind("gfx942", 0) == 0 || arch.rfind("gfx950", 0) == 0;
}

[[noreturn]] void Refuse(const std::string& why) {
  throw std::runtime_error("mori ep kiwi: " + why);
}

}  // namespace

EpInterNodeCfg MakeEpKiwiCfg(const std::string& arch, const EpInterNodeRequest& request) {
  if (!KiwiArch(arch)) Refuse("arch " + arch + " is unsupported; kiwi is built for gfx942/gfx950");
  if (request.warpPerBlock > 0 && request.warpPerBlock != kKiwiWarpPerBlock) {
    Refuse("warpPerBlock must be " + std::to_string(kKiwiWarpPerBlock) +
           "; each wavefront owns one SPSC queue and the host sizes the pool from it");
  }
  EpInterNodeRequest normalized = request;
  normalized.warpPerBlock = kKiwiWarpPerBlock;
  // Kiwi does not split its grid and sends on one QP per peer through the proxy;
  // the fields that select those things in v2 are pinned so that two ops whose
  // only difference is one of them share a module.
  normalized.rdmaBlockNum = 0;
  normalized.numQpPerPe = 1;
  normalized.numQpToDrain = 0;
  normalized.combineLoadFirst = false;
  normalized.noRdmaAtomics = false;
  normalized.proxyTransport = false;
  normalized.windowUncached = false;
  EpInterNodeCfg cfg = MakeEpInterNodeCfg(arch, normalized, EpInterNodeKernel::Dispatch,
                                          EpInterNodeFamily::Kiwi);
  const EpInterNodeKernelCfg& k = cfg.kernelCfg;
  if (k.numExpertPerToken > kKiwiMaxTopk) {
    Refuse("numExpertPerToken " + std::to_string(k.numExpertPerToken) + " exceeds " +
           std::to_string(kKiwiMaxTopk));
  }
  if (k.worldSize > kKiwiMaxWorldSize) {
    Refuse("worldSize " + std::to_string(k.worldSize) + " exceeds " +
           std::to_string(kKiwiMaxWorldSize) + "; the per-source counts are one wavefront wide");
  }
  if (k.worldSize <= k.gpuPerNode) {
    Refuse("kiwi is internode only; worldSize must exceed gpuPerNode");
  }
  // Slot fields follow the hidden payload; the 16 B vector copies and the 4 B
  // index stores need them aligned.
  if ((static_cast<size_t>(k.hiddenDim) * k.maxTokenTypeSize) % 16 != 0 ||
      (static_cast<size_t>(k.scaleDim) * k.scaleTypeSize) % 4 != 0) {
    Refuse("hiddenDim * maxTokenTypeSize must be a multiple of 16 and the scale bytes of 4");
  }
  if (k.quantType != EpQuantType::None) Refuse("quantized dispatch is unsupported");
  if (cfg.dtype == EpInterNodeDType::Fp4) Refuse("fp4 dispatch is unsupported");
  // Receive slots are srcRank * M + slot and the outputs are packed from them, so
  // the output must hold every slot a round can fill.
  const int recvCap = k.worldSize * k.maxNumInpTokenPerRank;
  if (k.maxTotalRecvTokens > 0 && k.maxTotalRecvTokens < recvCap) {
    Refuse("maxTotalRecvTokens " + std::to_string(k.maxTotalRecvTokens) +
           " is below worldSize * maxNumInpTokenPerRank (" + std::to_string(recvCap) + ")");
  }
  cfg.rdmaBlockNum = 0;
  cfg.mpCount = cfg.blockNum;
  return cfg;
}

std::string EpKiwiEntryName(const EpInterNodeCfg& cfg, EpKiwiKernel kind) {
  std::string name = "mori_ep_kiwi_";
  name += DescriptorFor(kind).tag;
  name += '_';
  name += EpInterNodeDTypeTag(cfg.dtype);
  return name;
}

std::string EpKiwiRenderSource(const EpInterNodeCfg& cfg, EpKiwiKernel kind) {
  if (!EpInterNodeKernelCfgIsValid(cfg.kernelCfg)) {
    throw std::runtime_error("mori ep kiwi jit: unusable config " + Render(cfg.kernelCfg));
  }
  if (kind == EpKiwiKernel::Combine && cfg.dtype != EpInterNodeDType::Bf16) {
    Refuse("combine is bf16 only");
  }
  std::string source = "// mori jit — generated, do not edit.\n";
  source +=
      "#include \"src/ops/dispatch_combine_v2/ep_kiwi_kernel.hpp\"\n"
      "constexpr ::mori::ops::v2::EpInterNodeKernelCfg kConfig = ";
  source += Render(cfg.kernelCfg);
  source += ";\nusing TokT = ";
  source += EpInterNodeDTypeName(cfg.dtype);
  source += ";\nMORI_EP_INTERNODE_CCO_ENTRY(";
  source += EpKiwiEntryName(cfg, kind);
  source += ", ";
  source += DescriptorFor(kind).body;
  source += ")\n";
  return source;
}

mori::jit::v2::LaunchGeometry EpKiwiGeometry(const EpInterNodeCfg& cfg, EpKiwiKernel kind) {
  mori::jit::v2::LaunchGeometry geometry;
  geometry.blockX = static_cast<unsigned>(EpInterNodeBlockThreads(cfg));
  geometry.sharedBytes = 0;
  // Dispatch and combine wait on a grid barrier, so every block must be resident:
  // the host caps blockNum at the usable CU count, one 1024-thread block per CU.
  geometry.gridX = kind == EpKiwiKernel::Probe ? 1u : static_cast<unsigned>(cfg.blockNum);
  return geometry;
}

#define MORI_EP_KIWI_DEFINE_SPEC(ClassName, KIND)                                             \
  std::string ClassName::EntryName(const Cfg& cfg) {                                          \
    return EpKiwiEntryName(cfg, EpKiwiKernel::KIND);                                          \
  }                                                                                           \
  std::string ClassName::RenderSource(const Cfg& cfg) {                                       \
    return EpKiwiRenderSource(cfg, EpKiwiKernel::KIND);                                       \
  }                                                                                           \
  mori::jit::v2::LaunchGeometry ClassName::Geometry(const Cfg& cfg) {                         \
    return EpKiwiGeometry(cfg, EpKiwiKernel::KIND);                                           \
  }                                                                                           \
  const std::vector<std::string>& ClassName::SourceDeps() { return EpKiwiSourceDeps(); }

MORI_EP_KIWI_DEFINE_SPEC(EpKiwiDispatchSpec, Dispatch)
MORI_EP_KIWI_DEFINE_SPEC(EpKiwiCombineSpec, Combine)
MORI_EP_KIWI_DEFINE_SPEC(EpKiwiProbeSpec, Probe)

#undef MORI_EP_KIWI_DEFINE_SPEC

}  // namespace v2
}  // namespace ops
}  // namespace mori

// ===========================================================================
// Plan registration: the internode Request and Args schema, kiwi's Cfg builder.
// ===========================================================================

#include "mori/jit/v2/plan_api.hpp"

namespace {

mori::ops::v2::EpInterNodeCfg EpKiwiCfgFromFields(const mori::jit::v2::FieldBag& fields) {
  using namespace mori::ops::v2;
  EpInterNodeRequest request;
  const EpInterNodeRequest defaults{};
  VisitFields(request, defaults, [&fields](const char* name, auto& slot, const auto&) {
    using mori::jit::v2::WireAssign;
    if (fields.Has(name)) WireAssign(slot, fields.Get(name, 0));
  });
  return MakeEpKiwiCfg(mori::jit::v2::ActiveArch(), request);
}

int EpKiwiNoPrecompile(const std::string&) { return 0; }

}  // namespace

#define MORI_EP_KIWI_DEFINE_PLAN(planName, ClassName)                                    \
  MORI_JIT_DEFINE_PLAN(planName, mori::ops::v2::ClassName, EpKiwiCfgFromFields,          \
                       mori::ops::v2::EpInterNodeRequestSchema, mori::ops::v2::Describe, \
                       EpKiwiNoPrecompile, mori::ops::v2::EpInterNodeCcoArgs,            \
                       mori::ops::v2::EpInterNodeArgsSchema())

MORI_EP_KIWI_DEFINE_PLAN(ep_kiwi_dispatch, EpKiwiDispatchSpec)
MORI_EP_KIWI_DEFINE_PLAN(ep_kiwi_combine, EpKiwiCombineSpec)
MORI_EP_KIWI_DEFINE_PLAN(ep_kiwi_probe, EpKiwiProbeSpec)
