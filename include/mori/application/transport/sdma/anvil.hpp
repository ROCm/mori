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
/**
 * @acknowledgements:
 * - Original implementation by: Sidler, David
 * - Source: https://github.com/AARInternal/shader_sdma
 *
 * @note: This code is adapted/modified from the implementation by Sidler, David
 */
#pragma once

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "hsa/hsa_ext_amd.h"
#include "hsakmt/hsakmt.h"
#include "hsakmt/hsakmttypes.h"
#include "mori/core/transport/sdma/anvil_device.hpp"

namespace anvil {

class SdmaQueue {
 public:
  // hsakmtNodeId is libhsakmt's node id, not the sysfs one (see connect()).
  SdmaQueue(uint32_t hsakmtNodeId, uint32_t engineId);
  // Like the constructor, but null with `*status` set when KFD refuses the queue
  // (e.g. the engine has no free slot) instead of exiting.
  static std::unique_ptr<SdmaQueue> tryCreate(uint32_t hsakmtNodeId, uint32_t engineId,
                                              HSAKMT_STATUS* status);
  ~SdmaQueue();

  SdmaQueueDeviceHandle* deviceHandle() const;

  uint32_t engineId() const { return engineId_; }

  // Host address of the queue's doorbell (see KernelCanRingSdmaDoorbell).
  uintptr_t doorbellAddress() const {
    return reinterpret_cast<uintptr_t>(queue_.Queue_DoorBell_aql);
  }

 private:
  SdmaQueue() = default;
  void initDeviceHandle();

  uint64_t* cachedWptr_ = nullptr;
  uint64_t* committedWptr_ = nullptr;
  void* queueBuffer_ = nullptr;
  uint32_t engineId_ = 0;
  HsaQueueResource queue_{};
  SdmaQueueDeviceHandle* deviceHandle_ = nullptr;
};

class AnvilLib {
 private:
  // Make constructor private
  AnvilLib() = default;

 public:
  ~AnvilLib();
  // access to singleton
  static AnvilLib& getInstance();

  AnvilLib(const AnvilLib&) = delete;
  AnvilLib& operator=(const AnvilLib&) = delete;

 public:
  void init();
  // srcNode/dstNode are KFD sysfs node ids (N in /sys/class/kfd/kfd/topology/nodes/N),
  // a host-global GPU identity that depends neither on HIP_VISIBLE_DEVICES nor on
  // which GPUs a container exposes. libhsakmt numbers only the nodes this process
  // can open, so anvil reads topology from sysfs and translates the local node
  // only to create its queues. Channels for a pair are shared process-wide.
  bool connect(int srcNode, int dstNode, int numChannels = 1);

  // Get the SDMA queue for a given src/dst node pair and channel index.
  SdmaQueue* getSdmaQueue(int srcNode, int dstNode, int channelIdx = 0);

  // True where a GPU keeps one pool of queues for every peer instead of queues per peer link.
  bool usesQueuePool(int node) { return isGfx1250(node); }

  // Grow srcNode's queue pool to `count` queues (see the definition for where they go). Returns
  // the pool size: at least `count` unless every engine is full, then fewer, possibly 0.
  int ensureQueuePool(int srcNode, int count);

  // Queue `idx` of srcNode's pool, or null past its end.
  SdmaQueue* getPoolQueue(int srcNode, int idx);

  // Map a HIP device ordinal to its KFD sysfs node id. For single-process callers
  // (e.g. the examples) that only have HIP device ids; multi-process collectives
  // should exchange node ids out-of-band instead (see Context::KfdNodeId).
  static uint32_t nodeForHipDevice(int hipDev);

  // Resolve the KFD sysfs node id (the directory index under
  // /sys/class/kfd/kfd/topology/nodes) of the given HIP device WITHOUT initializing
  // HSA. It can differ from HSA_AGENT_INFO_NODE when this process cannot open every GPU.
  static int kfdNodeIdForHipDevice(int hipDev);

  // Map a HIP device ordinal to the libhsakmt node id SdmaQueue takes, for the
  // callers that pin a queue to one engine instead of going through connect().
  static uint32_t hsakmtNodeForHipDevice(int hipDev);

 private:
  /*
   * OAM MAP
   * src\dst    0  1 2 3 4 5 6 7
   * 0         0 7 6 1 2 4 5 3
   * 1         7 0 1 5 4 2 3 6
   * 2         5 1 0 6 7 3 2 4
   * 3         1 6 5 0 3 7 4 2
   * 4         2 4 7 3 0 5 6 1
   * 5         4 2 3 7 6 0 1 5
   * 6         5 3 2 4 6 1 0 7
   * 7         3 6 4 2 1 5 7 0
   */
  std::array<std::array<int, 8>, 8> mi300xOamMap = {{{0, 7, 6, 1, 2, 4, 5, 3},
                                                     {7, 0, 1, 5, 4, 2, 3, 6},
                                                     {5, 1, 0, 6, 7, 3, 2, 4},
                                                     {1, 6, 5, 0, 3, 7, 4, 2},
                                                     {2, 4, 7, 3, 0, 5, 6, 1},
                                                     {4, 2, 3, 7, 6, 0, 1, 5},
                                                     {5, 3, 2, 4, 6, 1, 0, 7},
                                                     {3, 6, 4, 2, 1, 5, 7, 0}}};

  // xGMI physical (OAM) id for a KFD node, read from the GPU's PCI sysfs.
  int getOamId(int node);

  int getSdmaEngineId(int srcNode, int dstNode);

  // Bitmask of SDMA engine ids KFD recommends for the src->dst xGMI link to
  // reach maximum bandwidth (sysfs recommended_sdma_engine_id_mask). Returns 0
  // if the link or property is unavailable, in which case callers fall back to
  // the static OAM map.
  uint32_t getRecommendedEngineMask(int srcNode, int dstNode);

  // Bitmask of the general (CPU-link, non-xGMI) SDMA engines. Zero if the node
  // reports no CPU link. Used to spread loopback channels on gfx1250.
  uint32_t getHostLinkEngineMask(int srcNode);

  // Union of the engines KFD recommends on any of the node's links. The loopback
  // fallback for a gfx1250 GPU that reports no CPU link.
  uint32_t getAnyLinkEngineMask(int srcNode);

  // True for gfx1250 (gfx12.5), the only arch that spreads loopback channels.
  bool isGfx1250(int node);

  // True for gfx942/gfx950, where a kernel can ring only some queues of an odd SDMA
  // engine on drivers without ee1379e6d7da (see sdma_doorbell.hpp).
  bool hasShaderDoorbellBlockRouting(int node);

  // A queue on `engineId` whose doorbell a kernel can ring, or null if the engine
  // cannot give one. With MORI_SDMA_ALIGN_DEVICE_DOORBELL=1 it moves the queues a
  // kernel cannot ring into `parked`, which the caller frees once the link has all its
  // channels (a freed one would hand its slot to the next queue on the engine).
  // Assumes channels_mutex_ is held.
  using SdmaQueueVector = std::vector<std::unique_ptr<SdmaQueue>>;
  std::unique_ptr<SdmaQueue> createKernelRingableQueue(int srcNode, uint32_t hsakmtNode,
                                                       uint32_t engineId, SdmaQueueVector& parked);

  // True for MI308X (PCI device_id 0x74A2), a 4-XCD harvest of the 8-XCD MI300X
  // whose odd-numbered SDMA engine ids are fused off. connect() folds selected
  // engine ids down to the backing even engine on this part and balances its
  // peer links over the xGMI engines.
  bool isMi308x(int deviceId);

  // MI308X only; see connect(). Both assume channels_mutex_ is held.
  uint32_t mi308xLinkEngine(int srcNode, int dstNode, const std::vector<uint32_t>& recommended);
  uint32_t mi308xQueueEngine(int srcNode, int dstNode);

  struct PairHash {
    std::size_t operator()(const std::pair<int, int>& p) const {
      return std::hash<int>()(p.first) ^ (std::hash<int>()(p.second) << 16);
    }
  };

  std::once_flag init_flag;
  std::mutex channels_mutex_;
  std::unordered_map<std::pair<int, int>, SdmaQueueVector, PairHash> sdma_channels_;
  // MI308X peer-link balancing state, guarded by channels_mutex_. Per source
  // node, the peer links and queues on each SDMA engine id; and per (src, dst)
  // link, the engine all of its queues were given.
  struct Mi308xEngineUse {
    std::array<int, 8> links{};
    std::array<int, 8> queues{};
  };
  std::unordered_map<int, Mi308xEngineUse> mi308x_engine_use_;
  std::unordered_map<std::pair<int, int>, uint32_t, PairHash> mi308x_link_engine_;

  // Per source node: the queue pool (ensureQueuePool), guarded by channels_mutex_.
  struct QueuePool {
    SdmaQueueVector queues;
    std::array<int, 32> onEngine{};  // pool queues per engine
    uint32_t full = 0;               // engines KFD refused a queue on
    int cursor = 0;                  // next position in the engine order
  };
  std::unordered_map<int, QueuePool> queue_pools_;
};

extern AnvilLib& anvil;

inline void checkHipError(hipError_t err, const char* msg, const char* file, int line) {
  if (err != hipSuccess) {
    std::cerr << "HIP error at " << file << ":" << line << " — " << msg << "\n"
              << "  Code: " << err << " (" << hipGetErrorString(err) << ")" << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

#define CHECK_HIP_ERROR(cmd) anvil::checkHipError((cmd), #cmd, __FILE__, __LINE__)
// Hardware cap on SDMA channels per GPU pair on CDNA (4 queues/engine ×
// 2 recommended engines). Requests above this are clamped, not failed.
inline constexpr int kMaxSdmaChannelsPerPair = 8;

inline int GetSdmaNumChannels(int defaultVal = 2) {
  const char* env = std::getenv("MORI_SDMA_NUM_CHANNELS");
  if (env != nullptr) {
    int val = std::atoi(env);
    if (val >= 1) return val < kMaxSdmaChannelsPerPair ? val : kMaxSdmaChannelsPerPair;
  }
  return defaultVal;
}

}  // namespace anvil
