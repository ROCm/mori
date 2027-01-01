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
#include <hip/hip_runtime_api.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cassert>
#include <random>

#include "mori/ops/dispatch_combine/launch.hpp"
#include "mori/ops/dispatch_combine/sim.hpp"
#include "mori/ops/ops.hpp"
#include "mori/pybind/profiler_registry.hpp"
#include "mori/shmem/internal.hpp"
#include "mori/utils/hip_helper.hpp"
#include "src/pybind/mori.hpp"

/* ---------------------------------------------------------------------------------------------- */
/*                                            Ops APIs                                            */
/* ---------------------------------------------------------------------------------------------- */
namespace {

namespace py = pybind11;

hipDataType IntToHipDataType(int dtype) {
  switch (dtype) {
    case 0:
      return HIP_R_32F;
    case 1:
      return HIP_R_16BF;
    case 2:
      return HIP_R_8F_E4M3;
    case 3:
      return HIP_R_8F_E4M3_FNUZ;
#if __has_include(<hip/hip_ext_ocp.h>)
    case 5:
      return HIP_R_4F_E2M1;
#endif
    default:
      throw std::runtime_error("Unsupported dtype int: " + std::to_string(dtype));
  }
}

void PrepareInferenceArgs(mori::moe::EpDispatchCombineHandle& handle, int64_t input_ptr,
                          int input_dtype, int64_t num_tokens, int64_t weight_ptr,
                          int64_t scale_ptr, int64_t indices_ptr) {
  handle.PrepareInference(IntToHipDataType(input_dtype), reinterpret_cast<void*>(input_ptr),
                          nullptr, weight_ptr ? reinterpret_cast<float*>(weight_ptr) : nullptr,
                          scale_ptr ? reinterpret_cast<uint8_t*>(scale_ptr) : nullptr,
                          reinterpret_cast<mori::moe::index_t*>(indices_ptr), num_tokens);
}

int64_t BuildArgs(mori::moe::EpDispatchCombineHandle& handle, int rdmaBlockNum, int hiddenDim,
                  int useExternalInpBuf) {
  thread_local mori::moe::EpDispatchCombineArgsRaw args;
  args = mori::moe::GetEpDispatchCombineArgsRaw(handle, rdmaBlockNum);
  // Runtime hidden_dim: dispatch/combine (send) calls pass hiddenDim from input tensor,
  // recv calls leave it as -1 and reuse the value cached by the prior send call.
  if (hiddenDim > 0) {
    args.config.hiddenDim = hiddenDim;
    handle.curHiddenDim = hiddenDim;
  } else if (handle.curHiddenDim > 0) {
    args.config.hiddenDim = handle.curHiddenDim;
  }
  assert(args.config.hiddenDim > 0 && args.config.hiddenDim <= handle.config.hiddenDim);
  if (useExternalInpBuf >= 0)
    args.config.useExternalInpBuffer = static_cast<bool>(useExternalInpBuf);
  return reinterpret_cast<int64_t>(&args);
}

// BuildArgs variant that reads routing from caller-owned tensors; replayMode toggles cache vs
// replay routing.
int64_t BuildArgsWithRouting(mori::moe::EpDispatchCombineHandle& handle, int rdmaBlockNum,
                             int hiddenDim, int useExternalInpBuf, bool replayMode,
                             int64_t disp_dest_tok_id_map_ptr,
                             int64_t inter_node_disp_dest_tok_id_map_ptr,
                             int64_t inter_node_disp_send_map_ptr, int64_t total_recv_token_num_ptr,
                             int64_t disp_tok_id_to_src_tok_id_local_ptr) {
  mori::moe::EpDispatchCombineRoutingPtrs routing;
  routing.dispDestTokIdMap = reinterpret_cast<mori::moe::index_t*>(disp_dest_tok_id_map_ptr);
  routing.interNodeDispDestTokIdMap =
      reinterpret_cast<mori::moe::index_t*>(inter_node_disp_dest_tok_id_map_ptr);
  routing.interNodeDispSendMap =
      reinterpret_cast<mori::moe::index_t*>(inter_node_disp_send_map_ptr);
  routing.totalRecvTokenNum = reinterpret_cast<mori::moe::index_t*>(total_recv_token_num_ptr);
  routing.dispTokIdToSrcTokIdLocal =
      reinterpret_cast<mori::moe::index_t*>(disp_tok_id_to_src_tok_id_local_ptr);
  routing.Validate();

  thread_local mori::moe::EpDispatchCombineArgsRaw args;
  args = mori::moe::GetEpDispatchCombineArgsRaw(handle, rdmaBlockNum, &routing, replayMode);
  if (hiddenDim > 0) {
    args.config.hiddenDim = hiddenDim;
    handle.curHiddenDim = hiddenDim;
  } else if (handle.curHiddenDim > 0) {
    args.config.hiddenDim = handle.curHiddenDim;
  }
  assert(args.config.hiddenDim > 0 && args.config.hiddenDim <= handle.config.hiddenDim);
  if (useExternalInpBuf >= 0)
    args.config.useExternalInpBuffer = static_cast<bool>(useExternalInpBuf);
  return reinterpret_cast<int64_t>(&args);
}

// Stream-ordered snapshot of the local view of dispTokIdToSrcTokIdMemObj into a caller tensor.
void SnapshotDispTokIdToSrcTokIdLocal(mori::moe::EpDispatchCombineHandle& handle, int64_t dst_ptr,
                                      int64_t stream) {
  if (!handle.dispTokIdToSrcTokIdMemObj.IsValid()) return;
  auto* src = handle.dispTokIdToSrcTokIdMemObj->template GetAs<mori::moe::index_t*>();
  const auto& cfg = handle.config;
  size_t nelem =
      static_cast<size_t>(cfg.MaxNumTokensToSend()) * static_cast<size_t>(cfg.numExpertPerRank);
  size_t nbytes = nelem * sizeof(mori::moe::index_t);
  HIP_RUNTIME_CHECK(hipMemcpyAsync(reinterpret_cast<void*>(dst_ptr), src, nbytes,
                                   hipMemcpyDeviceToDevice, reinterpret_cast<hipStream_t>(stream)));
}

// Backward-compatible helper for call sites that still want a merged API.
int64_t PrepareAndBuildArgs(mori::moe::EpDispatchCombineHandle& handle, int64_t input_ptr,
                            int input_dtype, int64_t num_tokens, int64_t weight_ptr,
                            int64_t scale_ptr, int64_t indices_ptr, int rdmaBlockNum, int hiddenDim,
                            int useExternalInpBuf) {
  PrepareInferenceArgs(handle, input_ptr, input_dtype, num_tokens, weight_ptr, scale_ptr,
                       indices_ptr);
  return BuildArgs(handle, rdmaBlockNum, hiddenDim, useExternalInpBuf);
}

py::tuple GetDispatchOutputPtrs(mori::moe::EpDispatchCombineHandle& handle, bool has_scales) {
  int64_t out_ptr = reinterpret_cast<int64_t>(handle.GetShmemDispatchOutTokMemObj()->Get());
  int64_t outW_ptr = reinterpret_cast<int64_t>(handle.shmemDispatchOutWeightsMemObj->Get());
  int64_t outS_ptr =
      (has_scales && handle.config.scaleDim > 0 && handle.shmemOutScalesMemObj.IsValid())
          ? reinterpret_cast<int64_t>(handle.shmemOutScalesMemObj->Get())
          : 0;
  int64_t outI_ptr = reinterpret_cast<int64_t>(handle.shmemOutIndicesMemObj->Get());
  int64_t total_ptr = reinterpret_cast<int64_t>(handle.totalRecvTokenNum);
  return py::make_tuple(out_ptr, outW_ptr, outS_ptr, outI_ptr, total_ptr);
}

py::tuple GetCombineOutputPtrs(mori::moe::EpDispatchCombineHandle& handle, bool has_weights) {
  int64_t out_ptr = reinterpret_cast<int64_t>(handle.GetShmemCombineOutTokMemObj()->Get());
  int64_t outW_ptr =
      has_weights ? reinterpret_cast<int64_t>(handle.shmemCombineOutWeightsMemObj->Get()) : 0;
  return py::make_tuple(out_ptr, outW_ptr);
}

py::dict GetHandleInfo(mori::moe::EpDispatchCombineHandle& handle) {
  py::dict info;
  info["multi_processor_count"] = static_cast<int>(handle.multiProcessorCount);
  info["max_threads"] = static_cast<int>(handle.maxThreads);
  info["world_size"] = handle.config.worldSize;
  info["hidden_dim"] = handle.config.hiddenDim;
  info["scale_dim"] = handle.config.scaleDim;
  info["scale_type_size"] = handle.config.scaleTypeSize;
  info["fp8_blockwise_combine_scale_dim"] = handle.Fp8BlockwiseCombineScaleDim();
  info["fp8_blockwise_combine_scale_type_size"] = handle.Fp8BlockwiseCombineScaleTypeSize();
  info["max_token_type_size"] = handle.config.maxTokenTypeSize;
  info["max_num_inp_token_per_rank"] = handle.config.maxNumInpTokenPerRank;
  info["num_expert_per_rank"] = handle.config.numExpertPerRank;
  info["num_expert_per_token"] = handle.config.numExpertPerToken;
  info["warp_num_per_block"] = handle.config.warpNumPerBlock;
  info["block_num"] = handle.config.blockNum;
  info["use_external_inp_buffer"] = handle.config.useExternalInpBuffer;
  info["kernel_type"] = static_cast<int>(handle.config.kernelType);
  info["disable_rdma_atomics"] = handle.disableRdmaAtomics;
  info["gpu_per_node"] = handle.config.gpuPerNode;
  info["rdma_block_num"] = handle.config.rdmaBlockNum;
  info["quant_type"] = static_cast<int>(handle.config.quantType);
  return info;
}

#ifdef ENABLE_STANDARD_MOE_ADAPT
void SetStandardMoeOutputBuffers(mori::moe::EpDispatchCombineHandle& handle,
                                 int64_t packedRecvX_ptr, int64_t packedRecvSrcInfo_ptr) {
  handle.SetStandardMoeOutputBuffers(reinterpret_cast<void*>(packedRecvX_ptr),
                                     handle.standardPackedRecvCount,
                                     reinterpret_cast<int*>(packedRecvSrcInfo_ptr), nullptr);
}

int64_t BuildConvertDispatchOutputArgs(mori::moe::EpDispatchCombineHandle& handle,
                                       int64_t dispatchOutX_ptr, int64_t dispatchOutTopkIdx_ptr,
                                       int64_t packedRecvX_ptr, int64_t packedRecvSrcInfo_ptr,
                                       int hiddenDim) {
  auto* args = new mori::moe::ConvertDispatchOutputArgs{};
  args->config = handle.config;
  if (hiddenDim > 0) args->config.hiddenDim = hiddenDim;
  args->dispatchOutX = reinterpret_cast<void*>(dispatchOutX_ptr);
  args->dispatchOutTopkIdx = reinterpret_cast<void*>(dispatchOutTopkIdx_ptr);
  args->dispatchSrcTokenPos =
      handle.dispTokIdToSrcTokIdMemObj->template GetAs<mori::moe::index_t*>();
  args->totalRecvTokenNum = handle.totalRecvTokenNum;
  args->dispatchGridBarrier = handle.dispatchGridBarrier;
  args->packedRecvX = reinterpret_cast<void*>(packedRecvX_ptr);
  args->packedRecvCount = handle.standardPackedRecvCount;
  args->packedRecvSrcInfo = reinterpret_cast<int*>(packedRecvSrcInfo_ptr);
  args->packedRecvLayoutRange = nullptr;
  args->dispTokToEpSlotMap = handle.dispTokToEpSlotMap;
  return reinterpret_cast<int64_t>(args);
}

int64_t BuildConvertCombineInputArgs(mori::moe::EpDispatchCombineHandle& handle,
                                     int64_t packedRecvX_ptr, int64_t packedRecvSrcInfo_ptr,
                                     int hiddenDim) {
  auto* args = new mori::moe::ConvertCombineInputArgs{};
  args->config = handle.config;
  if (hiddenDim > 0) args->config.hiddenDim = hiddenDim;
  args->packedRecvX = reinterpret_cast<void*>(packedRecvX_ptr);
  args->topkIdx = handle.shmemOutIndicesMemObj->Get();
  args->topkWeights = handle.shmemDispatchOutWeightsMemObj->Get();
  args->packedRecvSrcInfo = reinterpret_cast<void*>(packedRecvSrcInfo_ptr);
  args->packedRecvLayoutRange = nullptr;
  args->totalRecvTokenNum = handle.totalRecvTokenNum;
  args->combineInput = handle.GetShmemCombineInpTokMemObj()->Get();
  args->dispTokToEpSlotMap = handle.dispTokToEpSlotMap;
  args->packedRecvCount = handle.standardPackedRecvCount;
  args->shmemCombineInpTokMemObj = handle.GetShmemCombineInpTokMemObj();
  args->dispTokIdToSrcTokIdMemObj = handle.dispTokIdToSrcTokIdMemObj;
  return reinterpret_cast<int64_t>(args);
}

void FreeConvertArgs(int64_t ptr) { ::operator delete(reinterpret_cast<void*>(ptr)); }

int64_t GetStandardMoePackedRecvCountPtr(mori::moe::EpDispatchCombineHandle& handle) {
  return reinterpret_cast<int64_t>(handle.standardPackedRecvCount);
}

int64_t GetCombineInputPtr(mori::moe::EpDispatchCombineHandle& handle) {
  return reinterpret_cast<int64_t>(handle.GetShmemCombineInpTokMemObj()->Get());
}
#endif

void LaunchReset(mori::moe::EpDispatchCombineHandle& handle, int64_t stream) {
  handle.LaunchReset(reinterpret_cast<hipStream_t>(stream));
}

void SetPeerWaitTimeoutMs(mori::moe::EpDispatchCombineHandle& handle, uint64_t timeoutMs) {
  handle.SetPeerWaitTimeoutMs(timeoutMs);
}

void LaunchQueryPeerFaultMask(mori::moe::EpDispatchCombineHandle& handle, int64_t dstPtr,
                              int64_t stream) {
  handle.LaunchQueryPeerFaultMask(reinterpret_cast<uint32_t*>(dstPtr),
                                  reinterpret_cast<hipStream_t>(stream));
}

void LaunchUpdatePeerFaultMask(mori::moe::EpDispatchCombineHandle& handle, int rank, bool masked,
                               int64_t stream) {
  handle.LaunchUpdatePeerFaultMask(rank, masked, reinterpret_cast<hipStream_t>(stream));
}

void LaunchCleanPeerFaultMask(mori::moe::EpDispatchCombineHandle& handle, int64_t stream) {
  handle.LaunchCleanPeerFaultMask(reinterpret_cast<hipStream_t>(stream));
}

void LaunchFaultRecovery(mori::moe::EpDispatchCombineHandle& handle, int64_t stream) {
  handle.LaunchFaultRecovery(reinterpret_cast<hipStream_t>(stream));
}

void PyLaunchLocalExpertCount(const mori::moe::EpDispatchCombineConfig& config, int64_t indices_ptr,
                              int64_t total_recv_token_num_ptr, int64_t local_expert_count_ptr,
                              int block_num, int warp_per_block, int64_t stream) {
  mori::moe::LaunchLocalExpertCount(
      config, reinterpret_cast<const mori::moe::index_t*>(indices_ptr),
      reinterpret_cast<const mori::moe::index_t*>(total_recv_token_num_ptr),
      reinterpret_cast<int*>(local_expert_count_ptr), block_num, warp_per_block,
      reinterpret_cast<hipStream_t>(stream));
}

py::tuple GetDispatchSrcTokenId(mori::moe::EpDispatchCombineHandle& handle) {
  mori::moe::index_t recvNum = 0;
  HIP_RUNTIME_CHECK(
      hipMemcpy(&recvNum, handle.totalRecvTokenNum, sizeof(recvNum), hipMemcpyDeviceToHost));
  return py::make_tuple(
      reinterpret_cast<int64_t>(
          handle.dispTokIdToSrcTokIdMemObj->template GetAs<mori::moe::index_t*>()),
      static_cast<int64_t>(recvNum));
}

py::tuple GetDispatchSenderTokenIdxMap(mori::moe::EpDispatchCombineHandle& handle) {
  return py::make_tuple(
      reinterpret_cast<int64_t>(handle.dispSenderIdxMap),
      static_cast<int64_t>(handle.curRankNumToken * handle.config.numExpertPerToken));
}

py::tuple GetDispatchReceiverTokenIdxMap(mori::moe::EpDispatchCombineHandle& handle) {
  mori::moe::index_t counter = 0;
  HIP_RUNTIME_CHECK(
      hipMemcpy(&counter, handle.localPeTokenCounter, sizeof(counter), hipMemcpyDeviceToHost));
  return py::make_tuple(reinterpret_cast<int64_t>(handle.dispReceiverIdxMap),
                        static_cast<int64_t>(counter));
}

py::tuple GetRegisteredCombineInputBuffer(mori::moe::EpDispatchCombineHandle& handle,
                                          int hidden_dim = -1) {
  const int actual = (hidden_dim > 0) ? hidden_dim : static_cast<int>(handle.config.hiddenDim);
  return py::make_tuple(reinterpret_cast<int64_t>(handle.GetShmemCombineInpTokMemObj()->Get()),
                        static_cast<int64_t>(handle.config.MaxNumTokensToRecv()),
                        static_cast<int64_t>(actual));
}

#ifdef ENABLE_PROFILER
py::tuple GetDebugTimeBuf(mori::moe::EpDispatchCombineHandle& handle) {
  return py::make_tuple(reinterpret_cast<int64_t>(handle.profilerConfig.debugTimeBuf),
                        static_cast<int64_t>(MAX_DEBUG_TIME_SLOTS));
}

py::tuple GetDebugTimeOffset(mori::moe::EpDispatchCombineHandle& handle) {
  return py::make_tuple(reinterpret_cast<int64_t>(handle.profilerConfig.debugTimeOffset),
                        static_cast<int64_t>(PROFILER_WARPS_PER_RANK));
}
#endif

int GetCurDeviceWallClockFreqMhz() { return mori::GetCurDeviceWallClockFreqMhz(); }

void DeclareEpDispatchCombineHandle(pybind11::module& m) {
  pybind11::class_<mori::moe::EpDispatchCombineHandle>(m, "EpDispatchCombineHandle")
      .def(pybind11::init<mori::moe::EpDispatchCombineConfig>(),
           py::arg("config") = mori::moe::EpDispatchCombineConfig{});

  m.def("get_dispatch_output_ptrs", &GetDispatchOutputPtrs);
  m.def("get_combine_output_ptrs", &GetCombineOutputPtrs);
  m.def("get_handle_info", &GetHandleInfo);
  m.def("prepare_inference_args", &PrepareInferenceArgs, py::arg("handle"), py::arg("inp_ptr"),
        py::arg("dtype"), py::arg("num_tokens"), py::arg("weight_ptr"), py::arg("scale_ptr"),
        py::arg("indices_ptr"));
  m.def("build_args", &BuildArgs, py::arg("handle"), py::arg("rdma_block_num") = -1,
        py::arg("hidden_dim") = -1, py::arg("use_external_inp_buf") = -1);
  m.def("build_args_with_routing", &BuildArgsWithRouting, py::arg("handle"),
        py::arg("rdma_block_num") = -1, py::arg("hidden_dim") = -1,
        py::arg("use_external_inp_buf") = -1, py::arg("replay_mode") = false,
        py::arg("disp_dest_tok_id_map_ptr"), py::arg("inter_node_disp_dest_tok_id_map_ptr"),
        py::arg("inter_node_disp_send_map_ptr"), py::arg("total_recv_token_num_ptr"),
        py::arg("disp_tok_id_to_src_tok_id_local_ptr"));
  m.def("snapshot_disp_tok_id_to_src_tok_id_local", &SnapshotDispTokIdToSrcTokIdLocal,
        py::arg("handle"), py::arg("dst_ptr"), py::arg("stream") = 0);
  m.def("prepare_and_build_args", &PrepareAndBuildArgs, py::arg("handle"), py::arg("inp_ptr"),
        py::arg("dtype"), py::arg("num_tokens"), py::arg("weight_ptr"), py::arg("scale_ptr"),
        py::arg("indices_ptr"), py::arg("rdma_block_num") = -1, py::arg("hidden_dim") = -1,
        py::arg("use_external_inp_buf") = -1);

#ifdef ENABLE_STANDARD_MOE_ADAPT
  m.def("set_standard_moe_output_buffers", &SetStandardMoeOutputBuffers);
  m.def("build_convert_dispatch_output_args", &BuildConvertDispatchOutputArgs);
  m.def("build_convert_combine_input_args", &BuildConvertCombineInputArgs);
  m.def("free_convert_args", &FreeConvertArgs);
  m.def("get_standard_moe_packed_recv_count_ptr", &GetStandardMoePackedRecvCountPtr);
  m.def("get_combine_input_ptr", &GetCombineInputPtr);
#endif

  m.def("launch_reset", &LaunchReset);
  m.def("wall_clock_rate_khz", &mori::moe::WallClockRateKhz);
  m.def("set_peer_wait_timeout_ms", &SetPeerWaitTimeoutMs);
  m.def("launch_query_peer_fault_mask", &LaunchQueryPeerFaultMask);
  m.def("launch_update_peer_fault_mask", &LaunchUpdatePeerFaultMask);
  m.def("launch_clean_peer_fault_mask", &LaunchCleanPeerFaultMask);
  m.def("launch_fault_recovery", &LaunchFaultRecovery);

  namespace sim = mori::moe::sim;
  m.def("ep_sim_enabled", &sim::IsEnabled);
  m.def("ep_sim_runtime_available", &sim::Available);
  m.def("ep_sim_stats", &sim::Stats);
  m.def(
      "ep_sim_register_v1",
      [](mori::moe::EpDispatchCombineHandle& h) {
        const auto& c = h.config;
        const int64_t stride = c.MaxNumTokensToSend();
        std::vector<uintptr_t> keys{
            reinterpret_cast<uintptr_t>(h.dispatchGridBarrier),
            reinterpret_cast<uintptr_t>(h.shmemOutIndicesMemObj.cpu->localPtr)};
        // The op's ranks are those of shmem. They take the name that rank 0 draws.
        auto* boot = mori::shmem::ShmemStatesSingleton::GetInstance()->bootStates;
        if (boot->worldSize != c.worldSize)
          throw std::invalid_argument("EP sim: the op does not have the ranks of shmem");
        uint64_t mine = uint64_t{std::random_device{}()} << 32 | std::random_device{}();
        std::vector<uint64_t> names(c.worldSize);
        boot->bootNet->Allgather(&mine, names.data(), sizeof(mine));
        const std::string group = "v1." + std::to_string(names[0]);
        sim::Register({1, c.rank, c.worldSize, c.gpuPerNode, c.maxNumInpTokenPerRank,
                       c.numExpertPerToken, c.numExpertPerRank, c.MaxNumTokensToRecv(), stride,
                       stride, 0, 0, 0, 0, std::move(keys), group});
      },
      py::arg("handle"));
  m.def(
      "ep_sim_register_v2",
      [](const std::string& group, int rank, int world, int gpuPerNode, int maxTok, int topk,
         int expertsPerRank, int maxRecv, uintptr_t outIdx, uintptr_t srcMap,
         std::vector<uintptr_t> keys, double dispRowBytes, double combRowBytes) {
        // recv_to_src_token = src_rank * max_tok + token; tok_map = dest_rank * max_recv + slot
        sim::Register({2, rank, world, gpuPerNode, maxTok, topk, expertsPerRank, maxRecv, maxTok,
                       maxRecv, dispRowBytes, combRowBytes, outIdx, srcMap, std::move(keys),
                       group});
      },
      py::arg("group"), py::arg("rank"), py::arg("world_size"), py::arg("gpu_per_node"),
      py::arg("max_tokens"), py::arg("topk"), py::arg("experts_per_rank"), py::arg("max_recv"),
      py::arg("out_idx_ptr"), py::arg("src_map_ptr"), py::arg("keys"),
      py::arg("dispatch_row_bytes"), py::arg("combine_row_bytes"));

  m.def("get_cur_rank_num_token", &mori::moe::EpDispatchCombineHandle::GetCurRankNumToken);
  m.def("get_dispatch_src_token_pos", &GetDispatchSrcTokenId);
  m.def("get_dispatch_sender_token_idx_map", &GetDispatchSenderTokenIdxMap);
  m.def("get_dispatch_receiver_token_idx_map", &GetDispatchReceiverTokenIdxMap);
  m.def("get_registered_combine_input_buffer", &GetRegisteredCombineInputBuffer, py::arg("handle"),
        py::arg("hidden_dim") = -1);

#ifdef ENABLE_PROFILER
  m.def("get_debug_time_buf", &GetDebugTimeBuf);
  m.def("get_debug_time_offset", &GetDebugTimeOffset);
#endif
}

}  // namespace

namespace mori {
void RegisterMoriOps(py::module_& m) {
  pybind11::enum_<mori::moe::KernelType>(m, "EpDispatchCombineKernelType")
      .value("IntraNode", mori::moe::KernelType::IntraNode)
      .value("IntraNodeLL", mori::moe::KernelType::IntraNodeLL)
      .value("InterNode", mori::moe::KernelType::InterNode)
      .value("InterNodeV1", mori::moe::KernelType::InterNodeV1)
      .value("InterNodeV1LL", mori::moe::KernelType::InterNodeV1LL)
      .value("AsyncLL", mori::moe::KernelType::AsyncLL)
      .export_values();
  pybind11::enum_<mori::moe::QuantType>(m, "EpDispatchCombineQuantType")
      .value("None_", mori::moe::QuantType::None)
      .value("Fp8BlockwiseQuant", mori::moe::QuantType::Fp8BlockwiseQuant)
      .value("Fp4BlockwiseQuant", mori::moe::QuantType::Fp4BlockwiseQuant)
      .export_values();

  mori::pybind::RegisterAllProfilerSlots(m);

  pybind11::class_<mori::moe::EpDispatchCombineConfig>(m, "EpDispatchCombineConfig")
      .def(pybind11::init<int, int, int, int, int, int, int, int, int, int, int, int, bool,
                          mori::moe::KernelType, int, int, int, mori::moe::QuantType>(),
           py::arg("rank") = 0, py::arg("world_size") = 0, py::arg("hidden_dim") = 0,
           py::arg("scale_dim") = 0, py::arg("scale_type_size") = 0,
           py::arg("max_token_type_size") = 0, py::arg("max_num_inp_token_per_rank") = 0,
           py::arg("num_experts_per_rank") = 0, py::arg("num_experts_per_token") = 0,
           py::arg("max_total_recv_tokens") = 0, py::arg("warp_num_per_block") = 0,
           py::arg("block_num") = 0, py::arg("use_external_inp_buf") = true,
           py::arg("kernel_type") = mori::moe::KernelType::IntraNode, py::arg("gpu_per_node") = 8,
           py::arg("rdma_block_num") = 0, py::arg("num_qp_per_pe") = 1,
           py::arg("quant_type") = mori::moe::QuantType::None)
      .def_readwrite("rank", &mori::moe::EpDispatchCombineConfig::rank)
      .def_readwrite("world_size", &mori::moe::EpDispatchCombineConfig::worldSize)
      .def_readwrite("hidden_dim", &mori::moe::EpDispatchCombineConfig::hiddenDim)
      .def_readwrite("scale_dim", &mori::moe::EpDispatchCombineConfig::scaleDim)
      .def_readwrite("scale_type_size", &mori::moe::EpDispatchCombineConfig::scaleTypeSize)
      .def_readwrite("max_token_type_size", &mori::moe::EpDispatchCombineConfig::maxTokenTypeSize)
      .def_readwrite("max_num_inp_token_per_rank",
                     &mori::moe::EpDispatchCombineConfig::maxNumInpTokenPerRank)
      .def_readwrite("num_experts_per_rank", &mori::moe::EpDispatchCombineConfig::numExpertPerRank)
      .def_readwrite("num_experts_per_token",
                     &mori::moe::EpDispatchCombineConfig::numExpertPerToken)
      .def_readwrite("max_total_recv_tokens",
                     &mori::moe::EpDispatchCombineConfig::maxTotalRecvTokens)
      .def_readwrite("warp_num_per_block", &mori::moe::EpDispatchCombineConfig::warpNumPerBlock)
      .def_readwrite("block_num", &mori::moe::EpDispatchCombineConfig::blockNum)
      .def_readwrite("kernel_type", &mori::moe::EpDispatchCombineConfig::kernelType)
      .def_readwrite("gpu_per_node", &mori::moe::EpDispatchCombineConfig::gpuPerNode)
      .def_readwrite("rdma_block_num", &mori::moe::EpDispatchCombineConfig::rdmaBlockNum)
      .def_readwrite("num_qp_per_pe", &mori::moe::EpDispatchCombineConfig::numQpPerPe)
      .def_readwrite("quant_type", &mori::moe::EpDispatchCombineConfig::quantType)
      .def("to_packed_array", &mori::moe::EpDispatchCombineConfig::ToPackedI32Array)
      .def("max_num_tokens_to_recv", &mori::moe::EpDispatchCombineConfig::MaxNumTokensToRecv)
      .def("max_num_tokens_to_recv_per_rank",
           &mori::moe::EpDispatchCombineConfig::MaxNumTokensToRecvPerRank)
      .def("max_num_tokens_to_send", &mori::moe::EpDispatchCombineConfig::MaxNumTokensToSend)
      .def("max_num_tokens_to_send_per_rank",
           &mori::moe::EpDispatchCombineConfig::MaxNumTokensToSendPerRank);

  DeclareEpDispatchCombineHandle(m);

  m.def("get_cur_device_wall_clock_freq_mhz", &GetCurDeviceWallClockFreqMhz,
        "Returns clock frequency of current device's wall clock");

  m.def("launch_local_expert_count", &PyLaunchLocalExpertCount, py::arg("config"),
        py::arg("indices_ptr"), py::arg("total_recv_token_num_ptr"),
        py::arg("local_expert_count_ptr"), py::arg("block_num") = -1,
        py::arg("warp_per_block") = -1, py::arg("stream") = 0);
}

}  // namespace mori
